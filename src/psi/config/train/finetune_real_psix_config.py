from typing_extensions import Self
from pydantic import model_validator

from psi.config.config import LaunchConfig
from psi.config.data_psix import PsixMixtureDataConfig
from psi.config.model_psix import PsixModelConfig
from psi.config.transform import DataTransform
from psi.config import transform_psix as psix


class DynamicDataTransform(DataTransform):
    repack: psix.MixedRepackTransform
    field: psix.MixedFieldTransform
    model: psix.PsixModelTransform


class DynamicDataConfig(PsixMixtureDataConfig):
    transform: DynamicDataTransform


class DynamicLaunchConfig(LaunchConfig):
    data: DynamicDataConfig
    model: PsixModelConfig

    @model_validator(mode="after")
    def check_dims(self) -> Self:
        repack = self.data.transform.repack
        assert repack.pad_state_dim in (None, self.model.odim), "model.odim must equal repack.pad_state_dim"
        assert repack.pad_action_dim in (None, self.model.action_dim), "model.action_dim must equal repack.pad_action_dim"
        assert (self.model.min_pixels, self.model.max_pixels) == (
            self.data.transform.model.min_pixels, self.data.transform.model.max_pixels,
        ), "model.{min,max}_pixels must match transform.model.{min,max}_pixels"
        return self
