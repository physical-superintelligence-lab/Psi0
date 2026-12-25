from __future__ import annotations

from pydantic import BaseModel


class PsixHlpQwen3VLModelConfig(BaseModel):
    """The subtask predictor: a Qwen3-VL fine-tuned to answer in JSON."""

    model_name_or_path: str = ""
    attn_implementation: str = "flash_attention_2"
    tune_vision_tower: bool = True
    tune_merger: bool = True
    # The vision encoder's learning rate; the language model and the merger use train.learning_rate. A
    # pretrained encoder moves less than the rest, as in the Qwen-VL fine-tuning recipe.
    vision_lr: float = 2e-6
    gradient_checkpointing: bool = True
