from __future__ import annotations

from pydantic import model_validator
from typing_extensions import Self

from psi.config.config import TrainConfig


class PsixHlpTrainConfig(TrainConfig):
    name: str = "psix_hlp_finetune"
    decision_loss_weight: float = 8.0  # of the decision word's tokens in the answer loss

    # Every `generate_eval_steps` (a multiple of validation_steps), rank 0 decodes this many validation rows of
    # each region. A quota per region, not a plain walk, because the stream is mostly stable frames, where
    # "continue" is trivially right.
    generate_eval_steps: int = 500
    eval_rows: int = 64
    eval_decode_batch: int = 16  # prompts decoded together
    eval_output_dir: str | None = None  # predictions.jsonl and summary.json of each eval, when set
    max_nonfinite_steps: int = 5  # a diverged run aborts after this many non-finite losses in a row

    @model_validator(mode="after")
    def check_generate_eval_steps(self) -> Self:
        if self.generate_eval_steps <= 0 or self.generate_eval_steps % self.validation_steps:
            raise ValueError(f"generate_eval_steps={self.generate_eval_steps} must be a positive multiple of "
                             f"validation_steps={self.validation_steps}")
        return self
