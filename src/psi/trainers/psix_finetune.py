from __future__ import annotations
import random
import textwrap

import numpy as np
import torch
import wandb
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from psi.config.model_psix import PsixModelConfig
from psi.models.psix import PsixModel
from psi.trainers.finetune import FinetuneTrainer
from psi.utils import batch_str_to_tensor, initialize_overwatch, shorten

overwatch = initialize_overwatch(__name__)


class PsixFinetuneTrainer(FinetuneTrainer):
    """FinetuneTrainer on the psix sharded mixture: PsixModel, state noise off on val,
    per-tag/per-part denormalized L1 with pad-gather (ranks see uneven batch counts),
    VLM config + processor saved next to each checkpoint."""

    model_class = PsixModel

    @property
    def model_cfg(self) -> PsixModelConfig:
        return self.cfg.model  # type: ignore

    @property
    def task_run_name(self):
        dataset_name = self.task_cfg.run_tag or shorten(self.data_cfg.transform.repack.dataset_name)
        return (
            f".{dataset_name}"
            f".{self.noise_scheduler_name}{self.train_diffusion_steps}"
            f".{shorten(self.task_cfg.lr_scheduler_type)}"
            f".lr{self.task_cfg.learning_rate:.1e}"
        )

    def create_datasets(self):
        transform_kwargs = dict(vlm_processor=self.vlm_processor)
        val_data_cfg = self.data_cfg.model_copy(deep=True)
        for name in val_data_cfg.transform.field.model_fields:
            sub = getattr(val_data_cfg.transform.field, name)
            if hasattr(sub, "state_noise_std"):
                sub.state_noise_std = 0.0
        self.train_dataset = self.data_cfg(split="train", transform_kwargs=transform_kwargs)
        self.val_dataset = val_data_cfg(split="val", transform_kwargs=transform_kwargs)
        return self.train_dataset, self.val_dataset

    def log_observations(self, batch):
        """GIF per sample: observation frame(s) with the instruction, then the goal image held for 3 s."""
        obs = batch["observations"].detach().cpu().numpy().transpose(0, 1, 3, 4, 2)  # (B, T, H, W, C)
        goals = batch["subgoal"].detach().cpu().numpy() if "subgoal" in batch else None
        font = ImageFont.load_default(size=14)
        seqs = []
        for i in range(min(4, len(obs))):
            text = "\n".join(textwrap.wrap(batch["instruction"][i], width=40))

            def annotate(frame, label):
                img = Image.fromarray(np.ascontiguousarray(frame))
                draw = ImageDraw.Draw(img)
                draw.rectangle([0, 0, img.width - 1, 17 * text.count("\n") + 21], fill=(0, 0, 0))
                draw.text((2, 2), text, fill=(255, 255, 255), font=font)
                draw.text((2, img.height - 16), label, fill=(255, 255, 255), font=font)
                return np.array(img)

            frames = [annotate(f, str(t)) for t, f in enumerate(obs[i])]
            if goals is not None:
                goal = goals[i].reshape(-1, *goals[i].shape[-3:])[-1]
                if goal.shape[:2] != frames[0].shape[:2]:
                    goal = np.array(Image.fromarray(goal).resize(frames[0].shape[1::-1]))
                frames += [annotate(goal, "goal")] * 12
            seqs.append(np.stack(frames))
        video = np.concatenate(seqs, axis=2).transpose(0, 3, 1, 2)  # (T, C, H, B*W)
        wandb.log({"observations": wandb.Video(video, fps=4, format="gif")}, step=self.global_step)

    def save_checkpoint(self, global_step: int) -> str | None:
        ckpt_dir = super().save_checkpoint(global_step)
        if self.accelerator.is_main_process:
            self.unwrap_model().vlm_model.config.save_pretrained(ckpt_dir)
            self.vlm_processor.save_pretrained(ckpt_dir)
        self.accelerator.wait_for_everyone()
        return ckpt_dir

    def evaluate(self) -> dict[str, float] | None:
        """Validation under its own seed; the training RNG streams are restored afterwards."""
        if getattr(self, "val_dataloader", None) is None:
            return None
        py_state, np_state = random.getstate(), np.random.get_state()
        seed = int(self.cfg.seed or 42) + 100_003 + self.accelerator.process_index
        try:
            with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                random.seed(seed)
                np.random.seed(seed % 2**32)
                torch.manual_seed(seed)
                return self._evaluate()
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)

    def _evaluate(self) -> dict[str, float] | None:
        accelerator = self.accelerator
        eval_model = self.unwrap_model()
        total = (
            self.len_val_dataloader
            if self.task_cfg.val_num_batches == -1
            else min(self.task_cfg.val_num_batches, self.len_val_dataloader)
        )
        progress = tqdm(self.val_dataloader, total=total, disable=not accelerator.is_local_main_process, position=1, leave=False)
        progress.set_description(f"Eval at global step {self.global_step}")

        losses, l1s, masks, names = [], [], [], []
        Tp = 1
        for step, batch in enumerate(progress):
            batch = batch_str_to_tensor(batch)
            gt = batch["actions"]
            B, Tp, Da = gt.shape
            with self.forward_autocast():
                losses.append(self.forward_and_loss(eval_model, batch)["loss"].detach())
                pred = self.inference(eval_model, batch)
            l1s.append((pred - gt).abs().reshape(-1, Da).float())
            mask = batch["actions_mask"].float() if "actions_mask" in batch else torch.ones_like(gt)
            masks.append(mask.reshape(-1, Da))
            names.extend(n for n in batch["dataset_name"] for _ in range(Tp))
            if step + 1 >= total:
                progress.close()
                self.val_dataloader.end()  # type: ignore
                break

        n_all = accelerator.gather(torch.tensor([sum(t.shape[0] for t in l1s)], device=accelerator.device))
        if int(n_all.min()) == 0:
            overwatch.warning("validation produced no batches on some rank; skipping val metrics")
            return None
        metrics = {"loss": accelerator.reduce(torch.stack(losses).mean(), reduction="mean").item()}

        l1 = self._pad_gather(torch.cat(l1s), n_all)
        mask = self._pad_gather(torch.cat(masks), n_all)
        names = np.asarray(self._gather_strings(names))
        for tag in sorted(set(names)):
            sel = names == tag
            l1_t, m_t = l1[sel], mask[sel]
            for part, sl, lo, hi in self.action_parts().get(tag, []):
                cnt = m_t[:, sl].sum(0)
                valid = cnt > 0
                if valid.any():
                    per_dim = (l1_t[:, sl] * m_t[:, sl]).sum(0) / np.maximum(cnt, 1) * 0.5 * (hi - lo)
                    metrics[f"{tag}/{part}"] = float(per_dim[valid].mean())
            metrics[f"{tag}/n_samples"] = float(sel.sum() / Tp)
        return metrics

    def action_parts(self) -> dict[str, list]:
        """{tag: [(part, slice, min, max)]} from the fitted action normalizer of each sub-dataset."""
        if getattr(self, "_action_parts", None) is None:
            parts = {}
            for sub in self.train_dataset.raw_dataset.datasets:
                tag = sub.tag.value
                if tag in parts:
                    continue
                for t in sub.transforms.transforms:
                    keys = list(getattr(t, "apply_to", []) or [])
                    stats = getattr(t, "normalization_statistics", None)
                    if not (keys and stats and all(k.startswith("action.") for k in keys)):
                        continue
                    out, off = [], 0
                    for key in keys:
                        lo = np.asarray(stats[key]["min"], dtype=np.float32)
                        hi = np.asarray(stats[key]["max"], dtype=np.float32)
                        out.append((key.split(".")[-1], slice(off, off + len(lo)), lo, hi))
                        off += len(lo)
                    parts[tag] = out
                    break
            self._action_parts = parts
        return self._action_parts

    def _pad_gather(self, x: torch.Tensor, n_all: torch.Tensor) -> np.ndarray:
        max_rows = int(n_all.max())
        if x.shape[0] < max_rows:
            x = torch.cat([x, x.new_zeros(max_rows - x.shape[0], x.shape[1])])
        g = self.accelerator.gather(x)
        world = self.accelerator.num_processes
        if world > 1:
            g = torch.cat([g.view(world, max_rows, -1)[i, : int(n_all[i])] for i in range(world)])
        return g.cpu().numpy()

    def _gather_strings(self, local: list[str]) -> list[str]:
        if self.accelerator.num_processes <= 1:
            return local
        import torch.distributed as dist
        per_rank: list[list[str]] = [[] for _ in range(self.accelerator.num_processes)]
        dist.all_gather_object(per_rank, local)
        return [s for rank in per_rank for s in rank]
