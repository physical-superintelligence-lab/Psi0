"""Locate checkpoints, load them for inference, and save what serving needs beside the weights."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def resolve_checkpoint(path: str | Path) -> Path:
    """``path`` itself when it holds weights, else the newest ``checkpoints/ckpt_<step>`` under it."""

    path = Path(path).expanduser().resolve()
    if (path / "model.safetensors").is_file() or (path / "model.safetensors.index.json").is_file():
        return path
    steps = [p for p in (path / "checkpoints").glob("ckpt_*") if re.fullmatch(r"ckpt_\d+", p.name)]
    if not steps:
        raise FileNotFoundError(f"no subtask predictor checkpoint under {path}")
    return max(steps, key=lambda p: int(p.name[5:]))


def read_config(checkpoint: Path) -> dict[str, Any]:
    return json.loads((checkpoint / "run_config.json").read_text())


def load_model(path: str | Path, *, device: str = "cuda:0") -> tuple[Any, Any, dict[str, Any]]:
    """(model, processor, run config) of a checkpoint, in bf16 on ``device`` and in eval mode."""

    checkpoint = resolve_checkpoint(path)
    config = read_config(checkpoint)
    processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
    model, loading = Qwen3VLForConditionalGeneration.from_pretrained(
        str(checkpoint), attn_implementation=config["model"]["attn_implementation"], dtype=torch.bfloat16,
        local_files_only=True, output_loading_info=True)
    missing = [key for key in loading["missing_keys"] if key != "lm_head.weight"]  # tied to the embeddings
    if missing or loading["unexpected_keys"] or loading.get("mismatched_keys"):
        raise ValueError(f"{checkpoint}: weights do not match the model: {loading}")
    model.tie_weights()
    return model.eval().to(device), processor, config


def save_serving_files(directory: str | Path, cfg: Any, processor: Any, model: Any, hlp: dict[str, Any]) -> None:
    """The model config, the processor, the run's full configuration and ``hlp`` (what serving tells the
    subtask predictor: each source's robot and typical Speed), so the checkpoint serves alone."""

    directory = Path(directory)
    model.config.save_pretrained(directory)
    processor.save_pretrained(directory)
    partial = directory / ".run_config.json.partial"
    partial.write_text(json.dumps({**json.loads(cfg.model_dump_json()), "hlp": hlp}, indent=1))
    partial.replace(directory / "run_config.json")
