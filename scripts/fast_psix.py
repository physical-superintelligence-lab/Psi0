"""Fit the psix FAST tokenizer on normalized relative EgoDex actions (48D, relative to frame 0).

Usage (stats first, see scripts/data/calc_egodex_stats.py):
    python scripts/fast_psix.py --root-dir /mnt/beegfs/datasets/egodex --chunk-size 40 --upsample-rate 3 \
        --stat-path assets/stats/egodex_stat_all_10hz_40.json --name egodex-rel-10w --scale 10
    # variable-horizon fit: add --mix-t-min 10 --mix-t-max 40
"""
import argparse
import os
import shutil

import numpy as np
import tqdm
from transformers import AutoProcessor

ACTION_DIM = 48


def build_datasets(root_dir: str, chunk_size: int, upsample_rate: int):
    from psi.data.egodex.egodex_dataset import EgoDexDataset
    kwargs = dict(data_root=root_dir, upsample_rate=upsample_rate, chunk_size=chunk_size, use_relative_actions=True)
    return EgoDexDataset(val=False, **kwargs), EgoDexDataset(val=True, **kwargs)


def iter_normed_actions(dataset, norm, num_samples: int):
    for _ in range(num_samples):
        yield norm.normalize(dataset[np.random.randint(0, len(dataset))]["actions"])


def fit(train_dataset, norm, num_action_chunks: int, time_horizon: int, scale: int, vocab_size: int, name: str,
        mix_t: tuple[int, int] | None = None) -> str:
    cache_path = f"src/fast/batch_actions_{name}_{time_horizon}x{ACTION_DIM}.npy"
    if os.path.exists(cache_path):
        print(f"loading cached action chunks from {cache_path}")
        batch = np.load(cache_path)
        assert batch.shape[1:] == (time_horizon, ACTION_DIM), f"stale cache {cache_path}: {batch.shape}"
    else:
        batch = np.stack(list(tqdm.tqdm(
            iter_normed_actions(train_dataset, norm, num_action_chunks), total=num_action_chunks
        )))
        np.save(cache_path, batch)

    if mix_t is not None:
        # truncate each chunk to a random T so the BPE corpus matches the deployed horizon distribution
        rng = np.random.default_rng(0)
        ts = rng.integers(mix_t[0], mix_t[1] + 1, size=len(batch))
        fit_data = [chunk[:t] for chunk, t in zip(batch, ts)]
    else:
        fit_data = batch

    tokenizer = AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)
    tokenizer = tokenizer.fit(fit_data, scale=scale, vocab_size=vocab_size, time_horizon=time_horizon, action_dim=ACTION_DIM)
    pretrained_path = f"src/fast/{name}-{time_horizon}x{ACTION_DIM}-v{vocab_size}-s{scale}"
    tokenizer.save_pretrained(pretrained_path)
    shutil.copyfile(
        os.path.join(os.path.dirname(__file__), "../src/fast/pi/processing_action_tokenizer.py"),
        os.path.join(pretrained_path, "processing_action_tokenizer.py"),
    )
    print(f"tokenizer saved to {pretrained_path}")
    return pretrained_path


def validate(tokenizer, dataset, norm, add_token_noise: bool, truncate_t: int | None = None, num_samples: int = 100):
    action_min = np.array(norm.action_min, dtype=np.float32)
    action_max = np.array(norm.action_max, dtype=np.float32)
    errors, outliers, token_lens = [], [], []
    for actions in iter_normed_actions(dataset, norm, num_samples):
        if truncate_t is not None:
            actions = actions[:truncate_t]
        tokens = list(tokenizer(actions)[0])
        token_lens.append(len(tokens))
        if add_token_noise:
            n = max(1, int(len(tokens) * 0.2))
            for idx in np.random.choice(len(tokens), size=n, replace=False):
                tokens[idx] = int(tokens[idx]) + int(np.random.randint(-10, 10))
        try:
            # saved processor_config carries the full horizon; pass the actual T of a truncated chunk
            decoded = tokenizer.decode([tokens], time_horizon=actions.shape[0], action_dim=actions.shape[1])[0]
        except Exception:
            print("decode failed")
            continue
        err = np.clip(np.abs(decoded - actions).mean(0), 0, 2) * (action_max - action_min) / 2
        errors.append(err.mean())
        outliers.append((err > 0.1).sum())
    print(f"avg error: {np.mean(errors):.5f}  outliers(>0.1): {sum(outliers)}  "
          f"token len avg/min/max: {np.mean(token_lens):.1f}/{min(token_lens)}/{max(token_lens)}")


if __name__ == "__main__":
    import dotenv
    dotenv.load_dotenv(verbose=True)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", type=str, default="/mnt/beegfs/datasets/egodex")
    parser.add_argument("--chunk-size", type=int, default=40)
    parser.add_argument("--upsample-rate", type=int, default=3)
    parser.add_argument("--stat-path", type=str, default="assets/stats/egodex_stat_all_10hz_40.json")
    parser.add_argument("--num-action-chunks", type=int, default=100_000)
    parser.add_argument("--scale", type=int, default=10)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--name", type=str, default="egodex-rel-10w")
    parser.add_argument("--mix-t-min", type=int, default=None)
    parser.add_argument("--mix-t-max", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    assert (args.mix_t_min is None) == (args.mix_t_max is None), "--mix-t-min and --mix-t-max go together"

    from psi.config.transform import ActionStateTransform
    from psi.utils import seed_everything

    seed_everything(args.seed)
    norm = ActionStateTransform(stat_path=args.stat_path, stat_action_key="egodex", action_norm_type="bounds_q99")
    train_dataset, val_dataset = build_datasets(args.root_dir, args.chunk_size, args.upsample_rate)
    print("dataset lengths:", len(train_dataset), len(val_dataset))

    mix_t = (args.mix_t_min, args.mix_t_max) if args.mix_t_min is not None else None
    pretrained_path = f"src/fast/{args.name}-{args.chunk_size}x{ACTION_DIM}-v{args.vocab_size}-s{args.scale}"
    if os.path.exists(pretrained_path):
        print(f"{pretrained_path} exists, skipping fit")
    else:
        fit(train_dataset, norm, args.num_action_chunks, args.chunk_size, args.scale, args.vocab_size, args.name, mix_t)
        shutil.copyfile(args.stat_path, os.path.join(pretrained_path, os.path.basename(args.stat_path)))

    tokenizer = AutoProcessor.from_pretrained(pretrained_path, trust_remote_code=True)
    for split, dataset in (("train", train_dataset), ("val", val_dataset)):
        for noise in (False, True):
            print(f"\n{split}, token noise={noise}")
            validate(tokenizer, dataset, norm, add_token_noise=noise)
    if mix_t is not None:
        for t in sorted({mix_t[0], 20, 30, mix_t[1]}):
            if mix_t[0] <= t <= mix_t[1]:
                print(f"\nval, truncated to T={t}")
                validate(tokenizer, val_dataset, norm, add_token_noise=False, truncate_t=t)
