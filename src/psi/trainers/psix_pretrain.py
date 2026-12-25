from __future__ import annotations
from typing import TYPE_CHECKING

import torch

from psi.trainers.pretrain import PretrainTrainer

if TYPE_CHECKING:
    from psi.config.config import LaunchConfig


class PsixPretrainTrainer(PretrainTrainer):

    def __init__(self, cfg: "LaunchConfig", device: torch.device):
        super().__init__(cfg, device)
        # all per-tag field slots share the egodex stats; take the first dataset's slot for denormalization
        tag = self.cfg.data.dataset_paths[0].partition(":")[0]
        self.maxmin = getattr(self.cfg.data.transform.field, tag)

    @property
    def task_run_name(self):
        return (
            f".psix_pretrain.fast"
            f".c{self.data_cfg.chunk_size}"
            f".{self.train_cfg.lr_scheduler_type}"
            f".lr{self.train_cfg.learning_rate:.1e}"
        )
