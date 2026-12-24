"""Fine-tune the subtask predictor: a Qwen3-VL answering in JSON what the robot should do next."""
from __future__ import annotations

import os
from typing import Any

import torch
from accelerate import Accelerator
from accelerate.utils import send_to_device
from torch.utils.data import DataLoader
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.optimization import get_scheduler

from psi.config.transform_psix_hlp import TASK_FORMS
from psi.psix_hlp.boundary import REGIONS
from psi.psix_hlp.checkpoint import save_serving_files
from psi.psix_hlp.collator import PsixHlpCollator
from psi.psix_hlp.evaluation import evaluate
from psi.psix_hlp.losses import hlp_loss
from psi.psix_hlp.spec import DECISIONS
from psi.trainers.trainer import Trainer
from psi.utils import initialize_overwatch

overwatch = initialize_overwatch(__name__)


def _tower(name: str) -> str:
    """Qwen3-VL nests the merger inside the vision encoder, so it is tested first."""

    return "merger" if "merger" in name else "vision" if "visual" in name else "language"


class PsixHlpFinetuneTrainer(Trainer):
    @property
    def task_run_name(self) -> str:
        return f".psix_hlp.lr{self.cfg.train.learning_rate:.0e}"

    def init_models(self):
        model_cfg = self.cfg.model
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_cfg.model_name_or_path, attn_implementation=model_cfg.attn_implementation, dtype=torch.bfloat16)
        self.vlm_processor = AutoProcessor.from_pretrained(model_cfg.model_name_or_path)
        self.tokenizer = self.vlm_processor.tokenizer
        for name, param in self.model.named_parameters():
            tower = _tower(name)
            param.requires_grad = not (tower == "vision" and not model_cfg.tune_vision_tower
                                       or tower == "merger" and not model_cfg.tune_merger)
        if model_cfg.gradient_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.config.use_cache = False
        # The decision word follows a quote in the answer, where each of the three is a single token.
        self.decision_token_ids = [self.tokenizer(word, add_special_tokens=False)["input_ids"][0] for word in DECISIONS]
        self._nonfinite = 0
        overwatch.info(f"trainable params: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")

    def create_optimizers(self):
        lr = self.cfg.train.learning_rate
        lrs = {"language": lr, "merger": lr, "vision": self.cfg.model.vision_lr}
        groups: dict[str, list[torch.nn.Parameter]] = {tower: [] for tower in lrs}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                groups[_tower(name)].append(param)
        self.optimizer = torch.optim.AdamW(
            [{"params": params, "lr": lrs[tower]} for tower, params in groups.items() if params],
            **self.cfg.train.lr_scheduler_kwargs)

    def create_lr_schedulers(self, num_training_steps: int | None = None, optimizer=None):
        self.lr_scheduler = get_scheduler(
            self.cfg.train.lr_scheduler_type, optimizer=self.optimizer,
            num_training_steps=num_training_steps * self.world_size,
            num_warmup_steps=self.num_warmup_steps * self.world_size,
            scheduler_specific_kwargs=self.cfg.train.scheduler_specific_kwargs)

    def create_optimizer_and_scheduler(self, num_training_steps: int | None = None):
        self.create_optimizers()
        self.create_lr_schedulers(num_training_steps)

    def create_datasets(self):
        kwargs = {"transform_kwargs": {"vlm_processor": self.vlm_processor}, "seed": self.cfg.seed}
        batch, val_batch = self.cfg.train.train_batch_size, self.cfg.train.val_batch_size
        self.train_dataset = self.data_cfg(split="train", batch_size=batch, **kwargs)
        self.val_dataset = self.data_cfg(split="val", batch_size=val_batch, **kwargs)
        self.len_train_dataset = self.train_dataset.steps_per_rank(self.world_size) * batch * self.world_size
        self.len_val_dataset = len(self.val_dataset)
        self.serving = self.train_dataset.sampler.serving()
        return self.train_dataset, self.val_dataset

    def create_dataloaders(self, train_dataset, val_dataset):
        collate = PsixHlpCollator(self.tokenizer.pad_token_id)
        workers, val_workers = self.data_cfg.num_workers, self.data_cfg.val_num_workers

        def loader(dataset, batch, n):
            return DataLoader(dataset, batch_size=batch, collate_fn=collate, drop_last=True, num_workers=n,
                              persistent_workers=n > 0, pin_memory=True)

        # Each worker yields whole blocks of one source, so a batch is exactly one.
        self.train_dataloader = loader(train_dataset, self.cfg.train.train_batch_size, workers)
        self.val_dataloader = loader(val_dataset, self.cfg.train.val_batch_size, val_workers)
        return self.train_dataloader, self.val_dataloader

    def prepare(self, accelerator: Accelerator) -> DataLoader:
        # The training stream is sharded by rank before decoding; Accelerate must not shard or dispatch it.
        accelerator.dataloader_config.dispatch_batches = False
        steps = self.train_dataset.steps_per_rank(accelerator.num_processes)
        if steps % self.gradient_accumulation_steps:
            raise ValueError(f"{steps} steps per epoch do not divide into gradient accumulation of "
                             f"{self.gradient_accumulation_steps}")
        self.model, self.optimizer, self.lr_scheduler = accelerator.prepare(
            self.model, self.optimizer, self.lr_scheduler)
        # Rank 0 decodes the generation eval alone, from the unsharded loader; the loss eval is sharded.
        self.val_dataloader_raw = self.val_dataloader
        self.val_dataloader = accelerator.prepare(self.val_dataloader)
        self.accelerator = accelerator
        return self.train_dataloader

    def _check_finite(self, loss: torch.Tensor) -> None:
        """Decided across ranks: a NaN on one rank alone must stop every rank, not hang the others."""

        bad = torch.tensor(float(not torch.isfinite(loss)), device=loss.device)
        if self.accelerator.num_processes > 1:
            bad = self.accelerator.reduce(bad, reduction="sum")
        self._nonfinite = self._nonfinite + 1 if bad.item() else 0
        if self._nonfinite >= self.cfg.train.max_nonfinite_steps:
            raise RuntimeError(f"loss non-finite for {self._nonfinite} steps in a row at step {self.global_step}")

    def training_step(self, batch: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        batch = send_to_device(batch, self.accelerator.device, non_blocking=True)
        with self.accelerator.accumulate(self.model):
            with self.accelerator.autocast():
                losses = hlp_loss(batch, self.model, decision_weight=self.cfg.train.decision_loss_weight,
                                  decision_token_ids=self.decision_token_ids)
            self._check_finite(losses["loss"])
            self.accelerator.backward(losses["loss"])
            grad_norm = 0.0
            if self.accelerator.sync_gradients and self.cfg.train.max_grad_norm is not None:
                grad_norm = float(self.accelerator.clip_grad_norm_(self.model.parameters(),
                                                                   self.cfg.train.max_grad_norm))
            self.optimizer.step()
            self.lr_scheduler.step()
            self.optimizer.zero_grad()
        forms = batch["task_form_id"]
        metrics = {"lr_act": self.lr, "grad_norm_act": grad_norm, "loss": float(losses["loss"].detach()),
                   "acc/decision": float(losses["acc/decision"]),
                   **{f"task_form_{name}": float(forms.eq(i).float().mean()) for i, name in enumerate(TASK_FORMS)}}
        return self.accelerator.sync_gradients, metrics

    def resume_from_checkpoint(self) -> tuple[int, str | None]:
        step, path = super().resume_from_checkpoint()
        if step and self.cfg.train.skip_resumed_steps:
            # The training loop would decode every batch it skips; the stream starts at the step instead.
            self.train_dataset.resume(step * self.gradient_accumulation_steps, self.world_size)
            self.cfg.train.skip_resumed_steps = False
        return step, path

    def next_epoch(self, epoch):
        super().next_epoch(epoch)
        self.train_dataset.set_epoch(epoch)

    def _validation_loss(self) -> float:
        totals = torch.zeros(2, device=self.accelerator.device, dtype=torch.float64)
        for step, batch in enumerate(self.val_dataloader):
            with self.accelerator.autocast():
                loss = hlp_loss(batch, self.unwrap_model(), decision_weight=self.cfg.train.decision_loss_weight,
                                decision_token_ids=self.decision_token_ids)["loss"]
            totals += torch.tensor([float(loss), 1.0], device=totals.device, dtype=torch.float64)
            if step + 1 >= self.cfg.train.val_num_batches:
                break
        totals = self.accelerator.reduce(totals, reduction="sum")
        return float(totals[0] / totals[1])

    def evaluate(self) -> dict[str, float]:
        metrics = {"loss": self._validation_loss()}
        train = self.cfg.train
        if self.global_step % train.generate_eval_steps and self.global_step != self.max_training_steps - 1:
            return metrics
        if self.accelerator.is_main_process:
            # Only the regions the stream has: a quota it can never fill would read the whole stream.
            drawn = {r for source in self.val_dataset.sampler.sources.values() for r in source.regions.base}
            torch.cuda.empty_cache()
            metrics |= evaluate(
                self.unwrap_model(), self.tokenizer, self.val_dataloader_raw,
                quotas={r: train.eval_rows for r in REGIONS if r in drawn}, device=self.accelerator.device,
                decode_batch=train.eval_decode_batch, output_dir=train.eval_output_dir, step=self.global_step)
        self.accelerator.wait_for_everyone()
        return metrics

    def save_checkpoint(self, global_step: int) -> str | None:
        saved = super().save_checkpoint(global_step)  # the state, and the retention of older checkpoints
        if self.accelerator.is_main_process:
            directory = os.path.join(self.project_dir, "checkpoints", f"ckpt_{global_step}")
            save_serving_files(directory, self.cfg, self.vlm_processor, self.accelerator.unwrap_model(self.model),
                               self.serving)
        self.accelerator.wait_for_everyone()
        return saved
