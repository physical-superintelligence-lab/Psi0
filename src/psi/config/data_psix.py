from __future__ import annotations
import os
from pathlib import Path
from typing import Any, TYPE_CHECKING

from pydantic import Field, model_validator

from psi.config.config import DataConfig
from psi.config.transform_psix import MixedFieldTransform, MixedRepackTransform
from psi.data.gear.dataset.lerobot import MixtureSpecElement
from psi.data.gear.schema import EmbodimentTag

if TYPE_CHECKING:
    from psi.data.dataset import TransformableDataset

PSIX_G1_SONIC = EmbodimentTag.PSIX_G1_SONIC.value
PSIX_H1_SONIC = EmbodimentTag.PSIX_H1_SONIC.value
PSIX_G1_SONIC_NECK = EmbodimentTag.PSIX_G1_SONIC_NECK.value
EGODEX_PSIX = EmbodimentTag.EGODEX_PSIX.value


class PsixMixtureDataConfig(DataConfig):
    label: str = "psix"
    num_workers: int | None = 8
    # "tag:path" per pack; weights follow the same order (default 1.0 each)
    dataset_paths: list[str]
    dataset_weights: list[float] | None = None
    val_dataset_paths: list[str] | None = None  # falls back to dataset_paths
    val_no_aug: bool = True
    mixture_spec: list[MixtureSpecElement] = []

    mixture_kwargs: dict[str, Any] = Field(
        default_factory=lambda: {
            "balance_dataset_weights": False,
            "seed": 42,
            "shard_sampling_rate": 1.0,
            "allow_padding": True,
        }
    )
    dataset_kwargs: dict[str, Any] = Field(
        default_factory=lambda: {
            "video_backend": "decord",
            "video_backend_kwargs": {"num_threads": 1},
            "use_global_metadata": False,
            "relative_action": False,
            "shard_size": 2_000,
        }
    )
    metadata_versions: dict[str, str] = Field(
        default_factory=lambda: {
            PSIX_G1_SONIC: "0526",
            PSIX_H1_SONIC: "0526",
            PSIX_G1_SONIC_NECK: "0618",
            EGODEX_PSIX: "0726",
        }
    )
    fps: dict[str, int] = Field(
        default_factory=lambda: {
            PSIX_G1_SONIC: 30,
            PSIX_H1_SONIC: 30,
            PSIX_G1_SONIC_NECK: 30,
            EGODEX_PSIX: 30,
        }
    )

    @staticmethod
    def build_mixture_spec(dataset_paths: list[str], weights: list[float] | None) -> list[MixtureSpecElement]:
        weights = weights or [1.0] * len(dataset_paths)
        assert len(weights) == len(dataset_paths), "dataset_paths and dataset_weights must have the same length"
        psi_home = Path(os.environ.get("PSI_HOME", "/psi"))
        spec = []
        for entry, weight in zip(dataset_paths, weights):
            tag, _, path = entry.partition(":")
            path = Path(path)
            if not path.is_absolute() and (psi_home / path).exists():
                path = psi_home / path
            spec.append(MixtureSpecElement.model_construct(
                dataset_path={tag: [path]}, dataset_weight=weight, distribute_weights=True,
            ))
        return spec

    @model_validator(mode="after")
    def apply_dataset_paths(self):
        assert self.dataset_paths, "dataset_paths must not be empty"
        self.mixture_spec = self.build_mixture_spec(self.dataset_paths, self.dataset_weights)
        return self

    def __call__(self, split: str = "train", transform_kwargs={}, **kwargs) -> TransformableDataset:
        from psi.data.dataset import IterableDataset
        from psi.data.gear.dataset.lerobot_sharded import ShardedLeRobotMixtureDataset, ShardedLeRobotPsiX

        assert isinstance(self.transform.repack, MixedRepackTransform)
        assert isinstance(self.transform.field, MixedFieldTransform)
        training = split == "train"
        mixture_spec = self.mixture_spec
        if not training and self.val_dataset_paths:
            mixture_spec = self.build_mixture_spec(self.val_dataset_paths, None)
        dataset_names = [next(iter(spec.dataset_path)) for spec in mixture_spec]
        dataset = ShardedLeRobotMixtureDataset.from_mixture_spec(
            mixture_spec=mixture_spec,
            dataset_class=ShardedLeRobotPsiX,
            all_modality_configs=self.transform.repack.get_all_modality_configs(dataset_names),
            all_transforms=self.transform.field.get_all_transforms(self.transform.repack, dataset_names),
            metadata_versions=self.metadata_versions,
            fps=self.fps,
            dataset_kwargs=self.dataset_kwargs,
            mixture_kwargs={**self.mixture_kwargs, "training": training},
        )
        transform_kwargs = {**transform_kwargs, "is_training": training}
        if not training and self.val_no_aug:
            transform_kwargs["no_aug"] = True
        return IterableDataset(self, dataset, transform_kwargs=transform_kwargs)
