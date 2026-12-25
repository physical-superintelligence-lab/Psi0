"""The subtask predictor's loss: next-token cross-entropy over the answer, the decision word weighted up.

Only the answer is supervised (the transform labels the prompt -100). The decision word's tokens, quotes
included, weigh ``decision_weight`` (``train.decision_loss_weight``): the decision is a couple of tokens in an
answer that is mostly JSON syntax and the step's text. The weighted sum is divided by the number of supervised
tokens, not by the weights.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def hlp_loss(batch: dict[str, Any], model: Any, *, decision_weight: float,
             decision_token_ids: list[int]) -> dict[str, torch.Tensor]:
    labels = batch["labels"][:, 1:]  # the logit at t predicts token t + 1
    # Logits only where some row predicts an answer token (the last few positions of a left-padded batch): a
    # full-vocabulary logit for every prompt token would be most of the step's memory.
    keep = labels.ne(-100).any(0).nonzero().squeeze(1)
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                pixel_values=batch["pixel_values"], image_grid_thw=batch["image_grid_thw"], logits_to_keep=keep,
                return_dict=True)
    logits, labels = out.logits, labels[:, keep]
    per_token = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100,
                                reduction="none").view(labels.shape)
    weight = torch.where(batch["decision_loss_mask"][:, 1:][:, keep], decision_weight, 1.0)
    supervised = labels.ne(-100).float()
    loss = (per_token * weight * supervised).sum() / supervised.sum().clamp_min(1.0)
    with torch.no_grad():
        # Decision accuracy from this same forward pass, without generation: the answer tokens before the
        # decision are the label's (teacher forcing). The largest of the three decision logits is compared with
        # the row's drawn label; unlike the generation eval's decision_acc, a boundary frame's other right answer
        # does not count.
        rows = torch.arange(logits.size(0), device=logits.device)
        # the position that predicts the decision word, as a column of `keep`
        position = torch.searchsorted(keep, batch["decision_class_pos"].clamp(min=1) - 1)
        choices = logits[rows, position][:, torch.tensor(decision_token_ids, device=logits.device)]
        accuracy = choices.argmax(-1).eq(batch["target_decision_id"]).float().mean()
    return {"loss": loss, "acc/decision": accuracy}
