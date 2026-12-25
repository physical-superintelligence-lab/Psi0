"""Batch samples: left-pad tokens to the longest sample, batch images, keep text fields as lists.

Left padding ends every row with its answer, so the loss needs logits for the last few positions only."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

_TOKEN_FIELDS = {"input_ids": None, "labels": -100, "decision_loss_mask": False}  # None: the pad token
_SCALARS = {
    "target_decision_id": torch.long, "decision_class_pos": torch.long, "main_decision_id": torch.long,
    "alt_decision_id": torch.long, "progress": torch.long, "region_id": torch.long, "task_form_id": torch.long,
}
_TEXTS = ("source", "main_text", "prompt", "answer")


class PsixHlpCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        length = max(s["input_ids"].shape[-1] for s in samples)
        shift = [length - s["input_ids"].shape[-1] for s in samples]
        batch: dict[str, Any] = {}
        for name, pad in _TOKEN_FIELDS.items():
            value = self.pad_token_id if pad is None else pad
            batch[name] = torch.stack([F.pad(s[name][0], (k, 0), value=value) for s, k in zip(samples, shift)])
        batch["attention_mask"] = batch["input_ids"].ne(self.pad_token_id).long()
        shapes = {tuple(s["pixel_values"].shape) for s in samples}
        if len(shapes) != 1:
            raise ValueError(f"a batch must hold one image size (one source per block), got {sorted(shapes)}")
        batch["pixel_values"] = torch.stack([s["pixel_values"] for s in samples])
        batch["image_grid_thw"] = torch.cat([s["image_grid_thw"] for s in samples])
        for name, dtype in _SCALARS.items():
            batch[name] = torch.tensor([s[name] for s in samples], dtype=dtype)
        batch["decision_class_pos"] += torch.tensor(shift)
        for name in _TEXTS:
            batch[name] = [s[name] for s in samples]
        return batch
