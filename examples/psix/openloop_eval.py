"""Open-loop (teacher-forced) evaluation of a psix checkpoint on one episode of its training pack.

Every ``--stride`` frames the model gets exactly what the training loader produced for that frame:
current image, state, "Task: ..." instruction and the goal image (the future frame pinned at the
repack's ``val_future_horizon``, 72 frames = 2.4 s for the sonic packs). It predicts one action chunk
and the L1 to the ground-truth chunk is denormalised per action part (hand_joints / body_token / neck).
With a checkpoint trained with ``--model.rtc`` the same frame is also re-denoised through
``predict_action_with_training_rtc_flow`` using the open-loop chunk as the previous chunk.

    python examples/psix/openloop_eval.py --run-dir .runs/psix_finetune/<run> [--ckpt-step 20000] [--eps-idx 0]
    # another pack (converted with scripts/data/raw_sonic_to_psix_lerobot.py; same embodiment tag as the run):
    python examples/psix/openloop_eval.py --run-dir <run> --data psix_g1_sonic_neck:/data/lerobot_humanoid/new_task/g1
"""
import argparse
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

project_root = Path(__file__).resolve().parent
while project_root != project_root.parent and not (project_root / "pyproject.toml").exists():
    project_root = project_root.parent
os.chdir(project_root)

from psi.deploy.rtc_inference import to_pil
from psi.models.psix import PsixModel
from psi.utils import load_launch_config, seed_everything


def parse_args():
    p = argparse.ArgumentParser(description="Open-loop eval for psix")
    p.add_argument("--run-dir", type=Path, required=True, help="run directory (argv.txt, run_config.json, checkpoints/)")
    p.add_argument("--ckpt-step", type=int, default=None, help="checkpoint step (default: latest)")
    p.add_argument("--data", type=str, default=None,
                   help="tag:path of the pack to evaluate (default: the run's own data.dataset_paths)")
    p.add_argument("--eps-idx", type=int, default=0, help="episode index inside the pack")
    p.add_argument("--dataset-index", type=int, default=0, help="which pack of the training mixture (ignored with --data)")
    p.add_argument("--stride", type=int, default=30, help="frame stride within the episode")
    p.add_argument("--num-inference-steps", type=int, default=10)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--output-dir", type=Path, default=Path("."))
    return p.parse_args()


def action_parts(sub_dataset) -> list[tuple[str, slice, np.ndarray, np.ndarray]]:
    """[(part, slice, min, max)] from the fitted action normaliser of one pack (same as PsixFinetuneTrainer)."""
    for t in sub_dataset.transforms.transforms:
        keys = list(getattr(t, "apply_to", []) or [])
        stats = getattr(t, "normalization_statistics", None)
        if keys and stats and all(k.startswith("action.") for k in keys):
            out, off = [], 0
            for key in keys:
                lo, hi = np.asarray(stats[key]["min"], np.float32), np.asarray(stats[key]["max"], np.float32)
                out.append((key.split(".")[-1], slice(off, off + len(lo)), lo, hi))
                off += len(lo)
            return out
    raise RuntimeError("no fitted action normaliser found on the dataset")


def part_l1(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor, parts) -> dict[str, float]:
    """Denormalised mean L1 per action part over one (Tp, Da) chunk; min_max normalisation -> scale 0.5*(max-min)."""
    l1 = ((pred - gt).abs() * mask).numpy()
    cnt = mask.numpy().sum(0)
    out = {}
    for name, sl, lo, hi in parts:
        valid = cnt[sl] > 0
        per_dim = l1[:, sl].sum(0) / np.maximum(cnt[sl], 1) * 0.5 * (hi - lo)
        out[name] = float(per_dim[valid].mean()) if valid.any() else float("nan")
    return out


def main():
    args = parse_args()
    run_dir = args.run_dir
    launch = load_launch_config(run_dir)
    seed_everything(launch.seed or 42)

    ckpt_step = args.ckpt_step
    if ckpt_step is None:
        ckpt_step = max(int(p.name.split("_")[1]) for p in (run_dir / "checkpoints").glob("ckpt_*"))
    device = f"cuda:{args.gpu}"
    print(f"Loading {run_dir} ckpt_{ckpt_step} on {device}")
    psi = PsixModel.from_pretrained(run_dir, ckpt_step, launch, device=device).to(device).eval()

    # the run's own training pack (or --data) through the training transforms, without image augmentation
    if args.data is not None:
        launch.data.dataset_paths, launch.data.dataset_weights, args.dataset_index = [args.data], None, 0
        launch.data.mixture_spec = launch.data.build_mixture_spec([args.data], None)
    print(f"evaluating on {launch.data.dataset_paths[args.dataset_index]}")
    dataset = launch.data(split="train", transform_kwargs=dict(vlm_processor=psi.vlm_processor, no_aug=True))
    dataset.transform_kwargs["is_training"] = False
    sub = dataset.raw_dataset.datasets[args.dataset_index]
    parts = action_parts(sub)
    tag = sub.tag.value
    use_rtc = bool(launch.model.rtc)
    max_delay = launch.model.max_delay

    def inputs(frame):
        goal = frame.get("subgoal")
        if goal is not None:  # (Tg, Tv, H, W, C) uint8 -> last goal as (C, H, W)
            h, w, c = goal.shape[-3:]
            goal = goal.reshape(-1, h, w, c)[-1].permute(2, 0, 1)
        return dict(
            observations=[to_pil(frame["observations"])],
            states=torch.as_tensor(frame["states"]).unsqueeze(0).to(device),
            instructions=[frame["instruction"]],
            num_inference_steps=args.num_inference_steps,
            traj2ds=None,
            goal_images=[to_pil(goal[None])] if goal is not None else None,
        )

    frames = list(dataset.iter_episode(args.eps_idx, stride=args.stride, dataset_index=args.dataset_index))
    print(f"{tag} episode {args.eps_idx}: {len(frames)} frames at stride {args.stride}, "
          f"goal={frames[0].get('goal_source')} instruction={frames[0]['instruction']!r}")
    with torch.no_grad():
        for _ in range(2):  # warm-up
            psi.predict_action(**inputs(frames[0]))

    errs, errs_rtc, times = [], [], []
    for frame in tqdm(frames, desc="frames"):
        gt = torch.as_tensor(frame["actions"]).float()
        mask = torch.as_tensor(frame["actions_mask"]).float() if "actions_mask" in frame else torch.ones_like(gt)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            pred = psi.predict_action(**inputs(frame))[0].float().cpu()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
        errs.append(part_l1(pred, gt, mask, parts))
        if use_rtc:
            delay = int(torch.randint(1, max_delay, (1,)))
            with torch.no_grad():
                pred_rtc = psi.predict_action_with_training_rtc_flow(
                    **inputs(frame), prev_actions=pred[None].to(device), inference_delay=delay, max_delay=max_delay,
                )[0].float().cpu()
            errs_rtc.append(part_l1(pred_rtc, gt, mask, parts))

    names = [p[0] for p in parts]
    curve = {n: np.array([e[n] for e in errs]) for n in names}
    curve_rtc = {n: np.array([e[n] for e in errs_rtc]) for n in names} if use_rtc else {}
    print(f"\n{'part':<20}{'openloop':>12}" + (f"{'rtc_flow':>12}" if use_rtc else ""))
    for n in names:
        print(f"{n:<20}{np.nanmean(curve[n]):>12.5f}" + (f"{np.nanmean(curve_rtc[n]):>12.5f}" if use_rtc else ""))
    print(f"\ninference {np.mean(times):.1f} ± {np.std(times):.1f} ms (n={len(times)})")

    fig, axes = plt.subplots(len(names), 1, figsize=(12, 3 * len(names)), sharex=True, squeeze=False)
    for ax, n in zip(axes[:, 0], names):
        ax.plot(curve[n], label=f"{n} openloop")
        if use_rtc:
            ax.plot(curve_rtc[n], "--", label=f"{n} rtc")
        ax.set_title(n)
        ax.set_ylabel("denormalised L1")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[-1, 0].set_xlabel(f"sample step in episode (stride={args.stride})")
    fig.suptitle(f"{tag} pack#{args.dataset_index} episode {args.eps_idx} | ckpt {ckpt_step} | {np.mean(times):.1f} ms", y=1.01)
    fig.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / f"openloop_eval_eps{args.eps_idx}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"plot saved to {out}")


if __name__ == "__main__":
    main()
