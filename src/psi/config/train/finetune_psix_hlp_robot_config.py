"""Fine-tuning the released subtask predictor on your domain: `my_robot`, your datasets under data.root, plus the
humanoid sources of the base mix. scripts/train/psix/finetune-psix-hlp-robot.sh sets the schedule."""
from __future__ import annotations

from pydantic import Field

from psi.config.data_psix_hlp import HlpSource, PsixHlpDataConfig
from psi.config.train import finetune_psix_hlp_base_config

HUMANOID = ("he_g1", "psi0", "unifolm", "he_h1", "g1_neck")  # the sources of g1_sonic, h1_sonic and g1_sonic_neck


def _robot_sources() -> dict[str, HlpSource]:
    # 15 of 75 blocks, 20% of the draws; the humanoid sources keep their base weights, so the model keeps
    # its steps without the human video of the base mix.
    base = PsixHlpDataConfig().sources
    my_robot = HlpSource(path="my_robot/train", val_path="my_robot/val", weight=15)
    return {**{name: base[name] for name in HUMANOID}, "my_robot": my_robot}


class DynamicLaunchConfig(finetune_psix_hlp_base_config.DynamicLaunchConfig):
    data: PsixHlpDataConfig = Field(default_factory=lambda: PsixHlpDataConfig(sources=_robot_sources()))
