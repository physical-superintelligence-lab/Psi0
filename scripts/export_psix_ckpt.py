"""Split a psix accelerate checkpoint (run_dir/checkpoints/ckpt_N) for finetuning:
  <out>/action_header.safetensors                     -> --model.pretrained-action-header-path <out>
  <out>/model.safetensors + config/processor files    -> --model.model-name-or-path <out>   (unless --head-only)

Usage: python scripts/export_psix_ckpt.py <ckpt_dir> <out_dir> [--head-only] [--dtype fp32|bf16]
"""
import argparse
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from psi.models.psix import load_safetensors

HF_FILES = ("config.json", "generation_config.json", "preprocessor_config.json", "video_preprocessor_config.json",
            "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.json",
            "merges.txt", "chat_template.jinja")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ckpt_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--head-only", action="store_true")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    args = parser.parse_args()
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16

    state_dict = load_safetensors(str(args.ckpt_dir))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    head = {k[len("action_header."):]: v.contiguous() for k, v in state_dict.items() if k.startswith("action_header.")}
    save_file(head, str(args.out_dir / "action_header.safetensors"))
    print(f"action header: {len(head)} tensors -> {args.out_dir / 'action_header.safetensors'}")
    if not args.head_only:
        vlm = {k[len("vlm_model."):]: v.to(dtype).contiguous() for k, v in state_dict.items() if k.startswith("vlm_model.")}
        save_file(vlm, str(args.out_dir / "model.safetensors"), metadata={"format": "pt"})
        for name in HF_FILES:
            if (args.ckpt_dir / name).exists():
                shutil.copy2(args.ckpt_dir / name, args.out_dir / name)
        print(f"vlm: {len(vlm)} tensors ({args.dtype}) + processor files -> {args.out_dir}")
