"""Prepare the data root of the image world model and the subtask predictor with one command.

    python scripts/data/prepare_psix_data.py [--root .data/psix_lerobot] [--only robot,finetune,human]
        [--downloads dl] [--egoverse-python PYTHON] [--human-python PYTHON] [--workers N] [--limit N]
    python scripts/data/prepare_psix_data.py --check [--root ...]    # compare with the packs as trained on

robot     g1_sonic, h1_sonic, g1_sonic_neck: downloaded, unzipped, ``meta/psix.json`` written
finetune  pnp_steering, long_horizon_steering: the same
human     EgoDex and EgoVerse, converted from their official releases by ``prepare_human_data.py``, which
          downloads the raw episodes it needs. EgoVerse is read through its official environment
          (``--egoverse-python``, with its access set up); without it those packs are skipped.

A pack that has its ``meta/psix.json`` is finished and left alone, so a rerun continues. What cannot be
prepared is reported with what it lacks, and the rest still runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from make_psix_meta import make_meta, write_json  # noqa: E402

# The released robot packs: kind, zip in USC-PSI-Lab/psix-data, and how they were captured (all teleoperated).
ROBOT_PACKS = {
    "g1_sonic": ("robot", "psix-humanoid/g1_sonic.zip", "g1", "realsense", {}),
    "h1_sonic": ("robot", "psix-humanoid/h1_sonic.zip", "h1", "realsense", {}),
    "g1_sonic_neck": ("robot", "psix-humanoid/g1_sonic_neck.zip", "g1", "zed_mini_neck", {}),
    "pnp_steering": ("finetune", "finetune/pnp_steering.zip", "g1", "zed_mini_neck",
                     {"pick_place_standing_*": "zed_mini"}),
    "long_horizon_steering": ("finetune", "finetune/long_horizon_steering.zip", "g1", "zed_mini_neck", {}),
}
HUMAN_PACKS = [("egodex", "train"), ("egoverse_mecka", "train"), ("egoverse_mecka", "val"),
               ("egoverse_scale", "train"), ("egoverse_scale", "val"), ("egoverse_scale_aria", "train")]


def robot_pack(pack: str, root: Path, downloads: Path, workers: int) -> str:
    _, archive, agent, camera, camera_by_task = ROBOT_PACKS[pack]
    splits = [root / pack / split for split in ("train", "val")]
    if all((split / "meta" / "psix.json").is_file() for split in splits):
        return "already there"
    if not all((split / "meta" / "info.json").is_file() for split in splits):
        from huggingface_hub import hf_hub_download

        print(f"{pack}: downloading {archive}", flush=True)
        path = hf_hub_download("USC-PSI-Lab/psix-data", archive, repo_type="dataset", local_dir=downloads)
        staging = root / f".{pack}.partial"  # renamed when complete, so an interrupted unzip is redone
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(root / pack, ignore_errors=True)
        print(f"{pack}: unzipping", flush=True)
        with zipfile.ZipFile(path) as bundle:
            bundle.extractall(staging)
        (staging / pack).rename(root / pack)
        staging.rmdir()
    for split in splits:
        meta = make_meta(split, agent=agent, camera=camera, control="teleop", camera_by_task=camera_by_task,
                         workers=workers)
        write_json(meta, split / "meta" / "psix.json")
    return "ready"


def runs(command: list[str]) -> bool:
    try:
        return subprocess.run(command, capture_output=True).returncode == 0
    except OSError:
        return False


def human_packs(root: Path, downloads: Path, args: argparse.Namespace) -> dict[str, str]:
    """Each human pack's outcome. A missing requirement skips the packs that need it, and says what it is."""

    names = {(source, split): f"human/{source}/{split}" for source, split in HUMAN_PACKS}
    lacks = []
    if not runs([args.human_python, "-c", "import h5py, pandas, pyarrow, remotezip, zarr"]):
        lacks.append(f"a Python with scripts/data/human_data_requirements.txt (--human-python, now "
                     f"{args.human_python})")
    lacks += [f"{tool} on PATH" for tool in ("ffmpeg", "ffprobe") if not shutil.which(tool)]
    if lacks:
        return {name: "skipped: needs " + "; ".join(lacks) for name in names.values()}
    egoverse = None
    if not args.egoverse_python:
        egoverse = ("skipped: needs --egoverse-python, the Python of the official EgoVerse environment "
                    "(https://github.com/GaTech-RL2/EgoVerse) with its read access set up")
    elif not runs([args.egoverse_python, "-c", "import egomimic"]):
        egoverse = f"skipped: {args.egoverse_python} cannot import egomimic, the official EgoVerse package"
    outcome = {}
    for (source, split), name in names.items():
        out = root / "human" / source / split
        if (out / "meta" / "psix.json").is_file():
            outcome[name] = "already there"
        elif source != "egodex" and egoverse:
            outcome[name] = egoverse
        else:
            command = [args.human_python, str(REPO / "scripts/data/prepare_human_data.py"), "--source", source,
                       "--split", split, "--raw", str(downloads / ("egodex" if source == "egodex" else "egoverse")),
                       "--out", str(out), "--download", "--resume", "--workers", str(args.workers)]
            command += ["--egoverse-python", args.egoverse_python] if source != "egodex" else []
            command += ["--limit", str(args.limit)] if args.limit else []
            print(f"{name}: converting", flush=True)
            failed = subprocess.run(command).returncode
            outcome[name] = "FAILED: see the converter's message above; a rerun continues" if failed else "ready"
    return outcome


def check(root: Path, downloads: Path) -> bool:
    """Compare every pack under ``root`` with its metadata as it was trained on, one line per pack: for each
    episode, by its unique id, whether it is kept, its length, task text, speed and annotation."""

    from huggingface_hub import hf_hub_download

    def snapshot(name: str) -> Path:
        return Path(hf_hub_download("USC-PSI-Lab/psix-data", f"predictor/training_snapshot_20261031/{name}",
                                    repo_type="dataset", local_dir=downloads))

    def episodes(psix: bytes, rows: bytes) -> dict:
        meta = json.loads(psix)
        return {meta["episodes"][str(r["episode_index"])]["uid"]: (
            meta["skipped_episodes"].get(str(r["episode_index"]), "kept"), r["length"], r.get("task_description"),
            meta["episodes"][str(r["episode_index"])]["speed"], meta["episodes"][str(r["episode_index"])]["annotated"])
            for r in map(json.loads, rows.splitlines()) if r}

    archive, digest = snapshot("meta.tar.zst"), hashlib.sha256()
    with archive.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    if f"{digest.hexdigest()}  meta.tar.zst" not in snapshot("SHA256SUMS").read_text().splitlines():
        raise ValueError(f"{archive}: checksum mismatch; delete it and run again")
    if not shutil.which("zstd"):
        raise ValueError("--check reads the archive with zstd, which is not on PATH")
    same, compared, trained = True, 0, {}
    with subprocess.Popen(["zstd", "-dc", str(archive)], stdout=subprocess.PIPE) as stream, \
            tarfile.open(fileobj=stream.stdout, mode="r|") as members:
        for member in members:  # psix_lerobot/<pack>/meta/<file>, sorted by name
            pack, _, name = member.name.removeprefix("psix_lerobot/").rpartition("/meta/")
            meta = root / pack / "meta"
            if name not in ("psix.json", "episodes.jsonl"):
                continue
            if not (meta / "psix.json").is_file():
                if name == "psix.json":
                    print(f"{pack}: not prepared")
                continue
            files = trained.setdefault(pack, {})
            files[name] = members.extractfile(member).read()
            if len(files) < 2:
                continue
            before = episodes(files["psix.json"], files["episodes.jsonl"])
            now = episodes((meta / "psix.json").read_bytes(), (meta / "episodes.jsonl").read_bytes())
            # An episode that training skipped may be absent from a rebuilt pack.
            differ = [uid for uid, episode in before.items()
                      if episode != now.get(uid) and (uid in now or episode[0] == "kept")]
            result = f"{len(differ)} differ, e.g. {differ[:3]}" if differ else "ok"
            print(f"{pack}: {len(before)} episodes, {result}")
            same &= not differ
            compared += 1
            del trained[pack]
    if not compared:
        print(f"{root}: no prepared pack")
    return same and compared > 0


def main() -> None:
    kinds = ("robot", "finetune", "human")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=REPO / ".data/psix_lerobot")
    parser.add_argument("--only", default=",".join(kinds), help="kinds to prepare, comma-separated")
    parser.add_argument("--downloads", type=Path, default=Path("dl"), help="where the zips and the raw human data go")
    parser.add_argument("--human-python", default=str(REPO / ".venv-human-data/bin/python"),
                        help="a Python with scripts/data/human_data_requirements.txt installed")
    parser.add_argument("--egoverse-python", help="the Python of the official EgoVerse environment")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--check", action="store_true",
                        help="prepare nothing: compare the packs under --root with the ones that were trained on")
    parser.add_argument("--limit", type=int, default=0,
                        help="human: only the first N episodes of each pack, to try the access; use another --root")
    args = parser.parse_args()
    only = args.only.split(",")
    if set(only) - set(kinds):
        parser.error(f"--only takes {', '.join(kinds)}")
    root, downloads = args.root.resolve(), args.downloads.resolve()
    if args.check:
        sys.exit(not check(root, downloads))
    root.mkdir(parents=True, exist_ok=True)

    outcome = {}
    for pack, (kind, *_) in ROBOT_PACKS.items():
        if kind in only:
            try:
                outcome[pack] = robot_pack(pack, root, downloads, args.workers)
            except Exception as error:  # the other packs still get prepared
                outcome[pack] = f"FAILED: {error}"
    if "human" in only:
        outcome |= human_packs(root, downloads, args)
    print(f"\n{root}")
    for name, result in outcome.items():
        print(f"  {name:36s} {result}")
    sys.exit(any(result.startswith("FAILED") for result in outcome.values()))


if __name__ == "__main__":
    main()
