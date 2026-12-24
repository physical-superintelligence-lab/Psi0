from psi.config.config import LaunchConfig
from psi.config.data_psix import PsixMixtureDataConfig
from psi.config.model_qwen3vl import Qwen3VLModelConfig
from psi.config.transform import DataTransform
from psi.config import transform_psix as psix


class PsixPretrainMixtureDataConfig(PsixMixtureDataConfig):
    chunk_size: int = 40  # FAST tokenizer horizon (relative steps per chunk)


class DynamicDataTransform(DataTransform):
    repack: psix.PsixPretrainMixedRepackTransform
    field: psix.PsixPretrainMixedFieldTransform
    model: psix.PsixPretrainFastModelTransform


class DynamicDataConfig(PsixPretrainMixtureDataConfig):
    transform: DynamicDataTransform


class DynamicLaunchConfig(LaunchConfig):
    data: DynamicDataConfig
    model: Qwen3VLModelConfig
