"""Launch configuration of the subtask predictor; scripts/train/psix/finetune-psix-hlp-base.sh launches it."""
from __future__ import annotations

from pydantic import Field

from psi.config.config import LaunchConfig, WandbConfig
from psi.config.data_psix_hlp import PsixHlpDataConfig
from psi.config.model_psix_hlp import PsixHlpQwen3VLModelConfig
from psi.config.train.psix_hlp_train_config import PsixHlpTrainConfig


class DynamicLaunchConfig(LaunchConfig):
    data: PsixHlpDataConfig = Field(default_factory=PsixHlpDataConfig)
    model: PsixHlpQwen3VLModelConfig = Field(default_factory=PsixHlpQwen3VLModelConfig)
    train: PsixHlpTrainConfig = Field(default_factory=PsixHlpTrainConfig)
    wandb: WandbConfig = Field(default_factory=lambda: WandbConfig(project="psi-psix-hlp"))
