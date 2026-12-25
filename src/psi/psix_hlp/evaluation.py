"""Free-generation evaluation: decode answers for validation rows and score them against their labels.

Rows are admitted from the validation stream by a quota per region and decoded greedily, as served. Over all
rows and per region:

* ``decision_acc``: the decision is a right answer of the row: its main label or, in a boundary window, the
  alternative;
* ``text_exact``: the next step equals the label;
* ``progress_mae``: progress error, in percentage points, of answers whose decision is right.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import torch
from transformers import GenerationConfig

from psi.psix_hlp.boundary import REGIONS
from psi.psix_hlp.spec import DECISIONS, MAX_ANSWER_TOKENS, parse_answer, text_key


@torch.no_grad()
def greedy_decode(model: Any, tokenizer: Any, prompts: list[torch.Tensor], pixel_values: torch.Tensor,
                  image_grid_thw: torch.Tensor) -> list[str]:
    """Left-padded batch greedy decoding with the KV cache, stopping at end of message."""

    pad = tokenizer.pad_token_id
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad, dtype=torch.long, device=prompts[0].device)
    mask = torch.zeros_like(ids)
    for i, prompt in enumerate(prompts):
        ids[i, width - len(prompt):], mask[i, width - len(prompt):] = prompt, 1
    stops = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")})
    config = GenerationConfig(max_new_tokens=MAX_ANSWER_TOKENS, do_sample=False, num_beams=1, eos_token_id=stops,
                              pad_token_id=pad)
    # The checkpoint's generation_config asks for sampling; none of it may leak into a greedy decode.
    with torch.autocast(device_type=ids.device.type, enabled=False):
        out = model.generate(input_ids=ids, attention_mask=mask, pixel_values=pixel_values,
                             image_grid_thw=image_grid_thw, generation_config=config, use_model_defaults=False)
    return [tokenizer.decode(row[width:], skip_special_tokens=True) for row in out]


def score(batch: dict[str, Any], index: int, answer: str) -> dict[str, Any]:
    right = {DECISIONS[int(batch["main_decision_id"][index])]}
    if int(batch["alt_decision_id"][index]) >= 0:
        right.add(DECISIONS[int(batch["alt_decision_id"][index])])
    try:
        parsed = parse_answer(answer)
    except ValueError:
        parsed = None
    row = {
        "source": batch["source"][index], "region": REGIONS[int(batch["region_id"][index])],
        "prompt": batch["prompt"][index], "answer": answer, "label": batch["answer"][index],
        "decision_acc": parsed is not None and parsed["decision"] in right,
        "text_exact": parsed is not None and text_key(parsed["next_step"]) == text_key(batch["main_text"][index]),
    }
    if row["decision_acc"]:
        row["progress_error"] = abs(parsed["progress"] - int(batch["progress"][index]))
    return row


def metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    """``generate/{metric}`` over all rows, ``generate/{region}/{metric}`` per region and
    ``generate/{source}/{metric}`` per source."""

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for name in ("generate", f"generate/{row['region']}", f"generate/{row['source']}"):
            groups[name].append(row)
    out = {}
    for name, members in groups.items():
        for flag in ("decision_acc", "text_exact"):
            out[f"{name}/{flag}"] = sum(r[flag] for r in members) / len(members)
        errors = [r["progress_error"] for r in members if "progress_error" in r]
        if errors:
            out[f"{name}/progress_mae"] = sum(errors) / len(errors)
    return out


def evaluate(model: Any, tokenizer: Any, batches: Iterable[dict[str, Any]], *, quotas: dict[str, int], device: Any,
             decode_batch: int, output_dir: str | None = None, step: int = 0) -> dict[str, float]:
    """``quotas`` maps a region to its row count; the first rows of each region in ``batches`` are decoded."""

    filled: dict[str, int] = defaultdict(int)
    rows: list[dict[str, Any]] = []
    for batch in batches:
        admitted = []
        for i in range(len(batch["region_id"])):
            region = REGIONS[int(batch["region_id"][i])]
            if filled[region] < quotas.get(region, 0):
                filled[region] += 1
                admitted.append(i)
        for start in range(0, len(admitted), decode_batch):
            part = admitted[start:start + decode_batch]
            prompts = [batch["input_ids"][i][batch["attention_mask"][i].bool() & batch["labels"][i].eq(-100)]
                       .to(device) for i in part]
            answers = greedy_decode(model, tokenizer, prompts, batch["pixel_values"][part].to(device),
                                    batch["image_grid_thw"][part].to(device))
            rows += [score(batch, i, answer) for i, answer in zip(part, answers)]
        if all(filled[region] >= count for region, count in quotas.items()):
            break
    result = metrics(rows)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, f"predictions_{step}.jsonl"), "w") as handle:
            handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        Path(output_dir, f"summary_{step}.json").write_text(
            json.dumps({"step": step, "metrics": result, "rows": dict(filled)}, indent=1))
    return result
