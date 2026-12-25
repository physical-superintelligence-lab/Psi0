import json
import os

import torch
from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.utils import is_flash_attn_2_available

from psi.config.config import LaunchConfig
from psi.models.psi0 import Psi0Model, overwatch


def load_safetensors(ckpt_dir: str) -> dict[str, torch.Tensor]:
    """One model.safetensors or an accelerate sharded checkpoint."""
    from safetensors.torch import load_file

    single = os.path.join(ckpt_dir, "model.safetensors")
    if os.path.isfile(single):
        return load_file(single, device="cpu")
    with open(os.path.join(ckpt_dir, "model.safetensors.index.json")) as f:
        shards = sorted(set(json.load(f)["weight_map"].values()))
    state_dict = {}
    for shard in shards:
        state_dict.update(load_file(os.path.join(ckpt_dir, shard), device="cpu"))
    return state_dict


class PsixModel(Psi0Model):
    """Psi0 VLA on the psix data path: goal image after the instruction, states as action token 0,
    layerwise VLM fusion. Architecture and forward come from Psi0Model; only checkpoint loading differs:
    the VLM config/processor are read from the checkpoint dir itself, so any Qwen3-VL size works."""

    @classmethod
    def from_pretrained(cls, run_dir, ckpt_step, launch_config: LaunchConfig, device):
        ckpt_dir = os.path.join(os.fspath(run_dir), "checkpoints", f"ckpt_{ckpt_step}")
        state_dict = load_safetensors(ckpt_dir)

        base = os.fspath(launch_config.model.model_name_or_path)
        config_source = next(
            (d for d in (ckpt_dir, os.fspath(run_dir), base) if os.path.isfile(os.path.join(d, "config.json"))), base
        )
        vlm_config = AutoConfig.from_pretrained(config_source)
        vlm_config._attn_implementation = "flash_attention_2" if is_flash_attn_2_available() else "sdpa"
        for c in (vlm_config, vlm_config.vision_config, vlm_config.text_config):
            c.dtype = torch.bfloat16
        vlm_model = Qwen3VLForConditionalGeneration(vlm_config).to(dtype=torch.bfloat16)

        vlm_state_dict = {k[len("vlm_model."):]: v for k, v in state_dict.items() if k.startswith("vlm_model.")}
        embed = vlm_state_dict["model.language_model.embed_tokens.weight"]
        if embed.shape[0] != vlm_model.get_input_embeddings().weight.shape[0]:
            vlm_model.resize_token_embeddings(embed.shape[0], mean_resizing=False)
        if vlm_config.tie_word_embeddings:
            vlm_state_dict.setdefault("lm_head.weight", embed)
        vlm_model.load_state_dict(vlm_state_dict, strict=True)
        overwatch.info(f"loaded vlm backbone from {ckpt_dir} (config={config_source})")

        model = cls(model_cfg=launch_config.model, vlm_model=vlm_model)
        model.action_header.load_state_dict(
            {k[len("action_header."):]: v for k, v in state_dict.items() if k.startswith("action_header.")}, strict=True
        )
        overwatch.info("loaded action header")

        processor_source = ckpt_dir if os.path.isfile(os.path.join(ckpt_dir, "preprocessor_config.json")) else base
        model.vlm_processor = AutoProcessor.from_pretrained(processor_source)
        model.noise_scheduler = cls.build_noise_scheduler(launch_config.model)
        model.action_horizon = launch_config.model.action_chunk_size
        model.action_dim = launch_config.model.action_dim
        model.device = device
        return model

    @staticmethod
    def build_noise_scheduler(model_cfg):
        if model_cfg.noise_scheduler == "flow":
            from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
            return FlowMatchEulerDiscreteScheduler(num_train_timesteps=model_cfg.train_diffusion_steps)
        if model_cfg.noise_scheduler == "ddpm":
            from diffusers.schedulers.scheduling_ddim import DDIMScheduler
            return DDIMScheduler(
                num_train_timesteps=model_cfg.train_diffusion_steps, beta_start=0.0001, beta_end=0.02,
                beta_schedule="squaredcos_cap_v2", clip_sample=True, set_alpha_to_one=True, steps_offset=0,
                prediction_type="epsilon",
            )
        raise ValueError(f"Unsupported noise scheduler: {model_cfg.noise_scheduler}")
