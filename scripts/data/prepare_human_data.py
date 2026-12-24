"""Raw EgoDex/EgoVerse -> LeRobot data for the world model and the subtask predictor, using the released UID manifest.

No action preprocessing, model inference, or existing LeRobot export is needed.
See scripts/data/DATA_PREPARATION.md. Requires ffmpeg/ffprobe on PATH.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from download_human_raw import download
from egoverse_subtasks import subtask_columns

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

from make_psix_meta import write_json  # noqa: E402

from psi.psix_hlp.segments import EGO_VIDEO, speed_bin  # noqa: E402

FPS = 30
SIZE = (480, 270)
MIN_EPISODE_SECONDS = 3.0  # a whole episode at or below this is skipped


def text(value) -> str:
    return (value.decode('utf-8') if isinstance(value, bytes) else str(value)).strip()


def source_path(raw: Path, uid: str, source: str) -> Path:
    relative = uid if source == 'egodex' else uid.removeprefix('egoverse/')
    if Path(relative).is_absolute() or '..' in Path(relative).parts:
        raise ValueError(f'unsafe source UID: {uid}')
    path = raw / relative
    if source != 'egodex' and not path.exists() and path.with_suffix('.zarr').exists():
        path = path.with_suffix('.zarr')
    return path


def read_source(path: Path, source: str, expected: list):
    n, description_hash, _, expected_steps, _, _, segments = expected
    if len(segments) != expected_steps:
        raise ValueError(f'{path}: invalid frozen step count')
    if segments and (segments[0][0] != 0 or segments[-1][1] != n or
                     any(not (0 <= lo < hi <= n) or not label for lo, hi, label in segments) or
                     any(a[1] != b[0] for a, b in zip(segments, segments[1:]))):
        raise ValueError(f'{path}: invalid frozen step boundaries')
    if source == 'egodex':
        with h5py.File(path.with_suffix('.hdf5'), 'r') as handle:
            attrs = handle.attrs
            choice = text(attrs.get('which_llm_description', '1')) if 'llm_description2' in attrs else '1'
            if choice not in ('1', '2'):
                raise ValueError(f'{path}: invalid which_llm_description={choice!r}')
            original = text(attrs['llm_description2' if choice == '2' else 'llm_description'])
            if len(handle['transforms/camera']) < n:
                raise ValueError(f'{path}: fewer pose frames than the manifest requires ({n})')
        images = None
    else:
        import zarr
        store = zarr.open_group(str(path), mode='r')
        original = text(store.attrs.get('task_description', '')) or 'Everyday human activity.'
        if float(store.attrs.get('fps', FPS)) != FPS:
            raise ValueError(f'{path}: expected 30 fps; refusing to silently resample step timestamps')
        images = store['images.front_1']
        if images.shape[0] < n:
            raise ValueError(f'{path}: only {images.shape[0]} images, manifest requires {n}')
    if hashlib.sha256(original.encode()).hexdigest() != description_hash:
        raise ValueError(f'{path}: source description changed; refusing to reuse the frozen annotation')
    return original, segments, images


def encode_video(path: Path, images, dest: Path, n: int) -> None:
    # Letterbox without distorting the 4:3 Aria frames; all videos share one declared canvas.
    width, height = SIZE
    filters = (f'scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,'
               f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2')
    inputs = ['-i', str(path.with_suffix('.mp4'))] if images is None else [
        '-f', 'image2pipe', '-vcodec', 'mjpeg', '-framerate', '30', '-i', 'pipe:0']
    temporary = dest.with_suffix('.partial.mp4')
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-y', '-threads', '1', *inputs,
               '-map', '0:v:0', '-frames:v', str(n), '-vf', filters, '-an', '-c:v', 'libx264',
               '-threads', '1', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p',
               '-r', '30', '-vsync', '0', '-movflags', '+faststart', str(temporary)]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE if images is not None else subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=errors)
        try:
            if images is not None:
                for lo in range(0, n, 64):
                    # Slicing returns bytes; scalar indexing returns a zero-dimensional ndarray in Zarr 3.
                    for frame in images[lo:min(n, lo + 64)]:
                        frame = bytes(frame)
                        if not frame.startswith(b'\xff\xd8'):
                            raise ValueError(f'{path}: missing/invalid JPEG in frames {lo}:{lo + 64}')
                        process.stdin.write(frame)
                process.stdin.close()
            code = process.wait()
            if code:
                errors.seek(0)
                raise RuntimeError(errors.read().decode(errors='replace')[-2000:])
        except BaseException as exc:
            process.kill()
            process.wait()
            if isinstance(exc, BrokenPipeError):
                errors.seek(0)
                raise RuntimeError(errors.read().decode(errors='replace')[-2000:]) from exc
            raise
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries',
        'stream=nb_read_frames,width,height,r_frame_rate', '-of', 'json', str(temporary)]))['streams'][0]
    if (int(probe['nb_read_frames']), probe['width'], probe['height'], probe['r_frame_rate']) != (n, *SIZE, '30/1'):
        raise ValueError(f'{path}: encoded video does not match frame metadata: {probe}')
    temporary.replace(dest)


def convert(job: tuple) -> dict:
    raw, out, source, i, uid, expected, task_index, offset = job
    raw, out = Path(raw), Path(out)
    path = source_path(raw, uid, source)
    original, segments, images = read_source(path, source, expected)
    n, _, task, _, camera, skip, _ = expected
    relative = f'chunk-{i // 1000:03d}/episode_{i:06d}'
    video = out / 'videos' / f'chunk-{i // 1000:03d}' / EGO_VIDEO / f'episode_{i:06d}.mp4'
    parquet = out / 'data' / f'{relative}.parquet'
    video.parent.mkdir(parents=True, exist_ok=True)
    parquet.parent.mkdir(parents=True, exist_ok=True)
    encode_video(path, images, video, n)
    columns = {
        'frame_index': np.arange(n, dtype=np.int64), 'episode_index': np.full(n, i, np.int64),
        'index': np.arange(offset, offset + n, dtype=np.int64),
        'timestamp': (np.arange(n) / FPS).astype(np.float32), 'next.done': np.arange(n) == n - 1,
        'task_index': np.full(n, task_index, np.int64), 'task_description': [task] * n,
        **subtask_columns(segments, n, FPS, False),
    }
    temporary = parquet.with_suffix('.partial.parquet')
    pq.write_table(pa.table(columns), temporary)
    temporary.replace(parquet)
    return {'episode_index': i, 'episode_unique_id': uid, 'tasks': [task_index], 'length': n,
            'dataset_from_index': offset, 'dataset_to_index': offset + n - 1,
            'task_description': task, 'source_task_description': original,
            'n_subtasks': len(segments or []), 'camera': camera, 'skip_reason': skip,
            'embodiment_tag': 'egodex_human' if source == 'egodex' else 'egoverse_human'}


def finish(out: Path, manifest: dict, episodes: list[dict], tasks: dict) -> None:
    meta = out / 'meta'
    frames = sum(e['length'] for e in episodes)
    first = episodes[0]['episode_index']
    table = pq.read_table(out / f"data/chunk-{first // 1000:03d}/episode_{first:06d}.parquet")
    features = {f.name: {'dtype': {'float': 'float32', 'double': 'float64'}.get(str(f.type), str(f.type)),
                         'shape': [1], 'names': None} for f in table.schema}
    features[EGO_VIDEO] = {'dtype': 'video', 'shape': [SIZE[1], SIZE[0], 3], 'names': ['height', 'width', 'channel'],
                      'info': {'video.fps': FPS, 'video.codec': 'h264', 'video.pix_fmt': 'yuv420p'}}
    info = {'codebase_version': 'v2.1', 'robot_type': 'human', 'fps': FPS, 'chunks_size': 1000,
            'total_episodes': len(episodes), 'total_frames': frames, 'total_tasks': len(tasks),
            'total_videos': len(episodes), 'total_chunks': (len(episodes) + 999) // 1000,
            'splits': {manifest['split']: f'0:{len(episodes)}'}, 'features': features,
            'data_path': 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
            'video_path': 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4'}
    (meta / 'episodes.jsonl').write_text(''.join(json.dumps(e, ensure_ascii=False) + '\n' for e in episodes))
    task_rows = [{'task_index': i, 'task': task, 'description': task} for (task, camera), i in tasks.items()]
    (meta / 'tasks.jsonl').write_text(''.join(json.dumps(t, ensure_ascii=False) + '\n' for t in task_rows))
    write_json(info, meta / 'info.json')
    is_dex = manifest['source'] == 'egodex'
    default_camera = 'vision_pro' if is_dex else 'egocentric_cam'
    skipped = {str(e['episode_index']): e['skip_reason'] or 'short_episode' for e in episodes
               if e['skip_reason'] or e['length'] <= MIN_EPISODE_SECONDS * FPS}
    accepted = [e for e in episodes if str(e['episode_index']) not in skipped]
    annotated = sum(bool(e['n_subtasks']) for e in episodes)
    report = {'source': manifest['source'], 'split': manifest['split'], 'policy': manifest['policy'],
              'episodes_total': len(episodes), 'episodes_kept': len(accepted),
              'hours_kept': sum(e['length'] for e in accepted) / FPS / 3600,
              'annotated_episodes': annotated, 'manifest_episodes': len(manifest['episodes'])}
    write_json(report, meta / 'cleaning_report.json')
    # Last file is the completion marker consumed by both training readers.
    write_json({
        'format': 'psix-meta/1', 'name': f"{manifest['source']}/{manifest['split']}", 'agent': 'human',
        'embodiment_tag': 'egodex_human' if is_dex else 'egoverse_human',
        'camera': default_camera, 'control': 'natural', 'anchor_every': 8, 'min_episode_seconds': MIN_EPISODE_SECONDS,
        'task_cameras': {str(i): camera for (task, camera), i in tasks.items() if camera != default_camera},
        **manifest['training'],
        'episodes_total': len(episodes), 'episodes_annotated': annotated,
        'capabilities': {'imgwm_future': True, 'imgwm_goal': bool(annotated), 'hlp': bool(annotated)},
        'skipped_episodes': skipped,
        'episodes': {str(e['episode_index']): {'uid': e['episode_unique_id'],
                     'speed': speed_bin(e['length'], FPS),
                     'annotated': bool(e['n_subtasks'])} for e in episodes},
        'source': {'policy': manifest['policy']},
    }, meta / 'psix.json')
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=['egodex', 'egoverse_mecka', 'egoverse_scale', 'egoverse_scale_aria'],
                        required=True)
    parser.add_argument('--split', choices=['train', 'val'], default='train')
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--limit', type=int, default=0, help='first N frozen IDs for a small end-to-end check')
    parser.add_argument('--uid', action='append', help='only these source UIDs (repeatable, for a small check)')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--download', action='store_true', help='download missing raw files first')
    parser.add_argument('--egoverse-python', help='Python in the installed/authenticated official EgoVerse environment')
    args = parser.parse_args()
    if args.workers < 1 or args.limit < 0:
        parser.error('workers must be positive and limit nonnegative')
    repo = Path(__file__).resolve().parents[2]
    assets = repo / '.data/psix-data-assets'
    asset = assets / 'cleaning' / f'{args.source}_{args.split}.json.gz'
    if args.source == 'egodex' and args.split == 'val':
        parser.error('EgoDex validation is not provided')
    subprocess.run([sys.executable, str(repo / 'src/psi/data_assets.py'), '--out', str(assets)], check=True)
    if not asset.is_file():
        parser.error(f'no {args.split} manifest for {args.source} in {assets}')
    with gzip.open(asset, 'rt') as handle:
        manifest = json.load(handle)
    if manifest.get('format') != 'psix-raw/1':
        parser.error('unsupported raw manifest format')
    selected = list(manifest['episodes'].items())
    if args.uid:
        unknown = set(args.uid) - set(manifest['episodes'])
        if unknown:
            parser.error(f'UIDs absent from the frozen {args.split} split: {sorted(unknown)}')
        selected = [(uid, spec) for uid, spec in selected if uid in set(args.uid)]
    if args.limit:
        selected = selected[:args.limit]
    if not selected:
        parser.error('empty selection')
    if args.out.is_symlink():
        parser.error('output must not be a symlink')
    raw, out = args.raw.resolve(), args.out.resolve()
    if out == raw or raw in out.parents:
        parser.error('output must be outside the raw dataset')
    if out.exists() and not args.resume:
        parser.error('output already exists; choose a new output or pass --resume')
    if args.download:
        download(args.source, [uid for uid, _ in selected], raw, args.egoverse_python)
    missing = []
    for uid, _ in selected:
        p = source_path(raw, uid, args.source)
        required = [p.with_suffix('.hdf5'), p.with_suffix('.mp4')] if args.source == 'egodex' else [p / 'zarr.json']
        if not all(f.is_file() for f in required):
            missing.append(uid)
    if missing:
        parser.error(f'{len(missing)} raw episodes missing, e.g. {missing[:5]}; '
                     'use --download or provide matching raw files')
    signature = {'source': args.source, 'split': args.split, 'raw': str(raw),
                 'manifest_sha256': hashlib.sha256(asset.read_bytes()).hexdigest(),
                 'selection_sha256': hashlib.sha256(json.dumps(selected).encode()).hexdigest()}
    if out.exists():
        if not args.resume or not (out / 'meta/preparation.json').is_file():
            parser.error('output already exists; --resume is only for this converter\'s own output')
        if json.loads((out / 'meta/preparation.json').read_text()) != signature:
            parser.error('resume parameters or manifest differ; choose a new output directory')
    else:
        (out / 'meta').mkdir(parents=True)
        write_json(signature, out / 'meta/preparation.json')
    progress = out / 'meta/converted.jsonl'
    done = {}
    if progress.exists():
        content = progress.read_bytes()
        complete = content[:content.rfind(b'\n') + 1]
        if complete != content:  # a killed process may leave one incomplete JSON line
            progress.write_bytes(complete)
        for line in complete.splitlines():
            row = json.loads(line)
            i = row['episode_index']
            files = [out / f'data/chunk-{i // 1000:03d}/episode_{i:06d}.parquet',
                     out / f'videos/chunk-{i // 1000:03d}/{EGO_VIDEO}/episode_{i:06d}.mp4']
            if all(f.is_file() and f.stat().st_size for f in files):
                done[i] = row
    tasks, jobs, offset = {}, [], 0
    for i, (uid, expected) in enumerate(selected):
        task_index = tasks.setdefault((expected[2], expected[4]), len(tasks))
        if i not in done:
            jobs.append((str(raw), str(out), args.source, i, uid, expected, task_index, offset))
        offset += expected[0]
    with progress.open('a') as log, ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(convert, jobs, chunksize=1):
            log.write(json.dumps(row, ensure_ascii=False) + '\n')
            log.flush()
            done[row['episode_index']] = row
            if len(done) % 100 == 0 or len(done) == len(selected):
                print(f'{len(done)}/{len(selected)} episodes converted', flush=True)
    finish(out, manifest, [done[i] for i in range(len(selected))], tasks)


if __name__ == '__main__':
    main()
