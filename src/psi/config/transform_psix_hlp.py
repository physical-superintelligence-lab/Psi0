"""Turn a sampled row and its frame into the tokens, labels and evaluation fields of one sample.

Training views of a row are augmented, each from the row's own seed so a resumed run renders exactly
what it would have: the Task and Memory lines are reworded in one paraphrase style (never mixing styles),
the row loses part or all of its Memory, and may show a shorter Task line. The answer keeps the dataset's
wording: the low-level policy was trained on it, and serving feeds it back as Memory. Validation renders
rows as they are.
"""
from __future__ import annotations

import json
import random
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from pydantic import BaseModel, Field
from qwen_vl_utils import process_vision_info

from psi.data_assets import ROOT, ensure_assets
from psi.psix_hlp.boundary import REGIONS
from psi.psix_hlp.spec import (
    DECISION_TO_ID,
    INSTRUCTIONS,
    MAX_ANSWER_TOKENS,
    render_answer,
    render_prompt,
    text_key,
)

TASK_FORMS = ("original", "short", "minimal")


def asset_path(path: str) -> Path:
    """``path`` itself when absolute, else that file of the data assets, downloaded if missing."""

    full = ROOT / path
    if not full.is_file() and not Path(path).is_absolute():
        ensure_assets()
    return full


def encode(processor: Any, picture: Image.Image, prompt: str, answer: str = "") -> tuple[str, dict[str, Any]]:
    """The chat-templated prompt and the processor inputs of ``prompt + answer``; serving passes no answer."""

    messages = [{"role": "system", "content": [{"type": "text", "text": INSTRUCTIONS}]},
                {"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image", "image": picture}]}]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info([messages], image_patch_size=16)
    return prompt_text, processor(text=[prompt_text + answer], images=images, videos=videos, padding=False,
                                  return_tensors="pt")


class PsixHlpTransform(BaseModel):
    # Augmentation of training rows, each from the row's own seed; validation rows are not augmented.
    # Paraphrase styles drawn per training row, by weight; "canonical" is the dataset's wording. Task and
    # Memory take the row's style when the library has every one of their sentences; the answer never does.
    paraphrase_styles: dict[str, float] = Field(
        default_factory=lambda: {"canonical": 1.0, "synonym": 1.0, "reorder": 1.0})
    # Text assets: relative paths are files of the data assets (psi.data_assets).
    paraphrases: str = "hlp/hlp_paraphrases.json"
    # Probability that a training row loses its Memory; `memory_wipe_share` of those lose all of it
    # (and must re-declare the subtask in progress), the rest keep only their newest items.
    memory_dropout: float = 0.3
    memory_wipe_share: float = 0.5
    # How often a training row's Task line is shown in its original, short or minimal form; a task without a
    # summary is shown in full.
    task_forms: dict[str, float] = Field(default_factory=lambda: {"original": 0.4, "short": 0.3, "minimal": 0.3})
    task_summaries: list[str] = Field(
        default_factory=lambda: ["hlp/hlp_task_summaries.json", "hlp/hlp_task_summaries_egoverse.json"])

    @cached_property
    def _styles(self) -> dict[str, dict[str, list[str]]]:
        """{canonical text key: {style: rewrites}}"""

        body = json.loads(asset_path(self.paraphrases).read_text())
        missing = set(self.paraphrase_styles) - {"canonical", *body["styles"]}
        if missing:
            raise ValueError(f"{self.paraphrases} has no style {sorted(missing)}")
        return {text_key(text): {s: [r for r in rewrites if r.strip()] for s, rewrites in entry["by_style"].items()}
                for text, entry in body["phrases"].items()}

    @cached_property
    def _summaries(self) -> dict[str, dict[str, str]]:
        """{task key: {"short": ..., "minimal": ...}}"""

        out = {}
        for path in self.task_summaries:
            for task, forms in json.loads(asset_path(path).read_text())["tasks"].items():
                out[text_key(task)] = {form: str(forms[form]).strip() for form in TASK_FORMS[1:]}
        return out

    def _augment(self, row, rng: random.Random) -> tuple[str, list[str], tuple[str, str], bool, str]:
        task, memory = row.task, list(row.memory)
        decision, text = row.target
        wiped = False
        feasible = {s: w for s, w in self.paraphrase_styles.items()
                    if w > 0 and (s == "canonical" or all(text_key(t) in self._styles for t in [task, *memory]))}
        style = rng.choices(list(feasible), weights=list(feasible.values()))[0] if feasible else "canonical"

        def reword(t: str) -> str:
            rewrites = self._styles.get(text_key(t), {}).get(style) if style != "canonical" else None
            return rng.choice(rewrites) if rewrites else t

        task = reword(task)
        if memory and not row.keep_memory and rng.random() < self.memory_dropout:
            if len(memory) < 2 or rng.random() < self.memory_wipe_share:
                memory = []
            else:
                memory = memory[:rng.randint(1, len(memory) - 1)]
        memory = [reword(t) for t in memory]
        if row.memory and not memory and decision != "done":  # no history left: re-declare the subtask
            decision, text, wiped = "switch", row.reset_text, True
        form_rng = random.Random(f"task-form:{row.seed}")
        form = form_rng.choices(list(self.task_forms), weights=list(self.task_forms.values()))[0]
        if form != "original" and text_key(row.task) in self._summaries:
            task = self._summaries[text_key(row.task)][form]
        else:
            form = "original"
        return task, memory, (decision, text), wiped, form

    def __call__(self, row, image: np.ndarray, *, processor: Any, training: bool) -> dict[str, Any]:
        if training:
            task, memory, target, wiped, form = self._augment(row, random.Random(row.seed))
        else:
            task, memory, target, wiped, form = row.task, list(row.memory), row.target, False, "original"
        decision, text = target
        prompt = render_prompt(task=task, initial=row.region == "initial" or wiped, memory=memory,
                               agent=row.agent, speed=row.speed)
        answer = render_answer(decision, text, row.progress)

        picture = Image.fromarray(image).convert("RGB").resize(row.canvas, Image.Resampling.BICUBIC)
        prompt_text, inputs = encode(processor, picture, prompt, answer)
        tokenizer = processor.tokenizer

        def length(text: str) -> int:
            return len(tokenizer(text, add_special_tokens=False)["input_ids"])

        input_ids = inputs["input_ids"]
        # Only the answer is supervised: the sequence ends with exactly the answer tokenized alone.
        answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
        if input_ids[0, -len(answer_ids):].tolist() != answer_ids:
            raise ValueError(f"answer tokens merged across the prompt boundary: {answer!r}")
        answer_start = input_ids.shape[1] - len(answer_ids)
        if input_ids.shape[1] - answer_start > MAX_ANSWER_TOKENS:
            raise ValueError(f"answer longer than {MAX_ANSWER_TOKENS} tokens: {answer!r}")
        labels = input_ids.clone()
        labels[:, :answer_start] = -100
        value = answer.index(f'"{decision}"')  # the decision word, quotes included, is weighted in the loss
        decision_start = answer_start + length(answer[:value])
        decision_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        decision_mask[:, decision_start:answer_start + length(answer[:value + len(decision) + 2])] = True

        main_decision, main_text = row.main
        alt_decision = row.alt[0] if row.alt else None
        return {
            **inputs,
            "labels": labels,
            "decision_loss_mask": decision_mask,
            "target_decision_id": DECISION_TO_ID[decision],
            "decision_class_pos": answer_start + length(answer[:value + 1]),
            "main_decision_id": DECISION_TO_ID[main_decision],
            "alt_decision_id": DECISION_TO_ID[alt_decision] if alt_decision else -1,
            "progress": row.progress,
            "region_id": REGIONS.index(row.region),
            "task_form_id": TASK_FORMS.index(form),
            "source": row.source,
            "main_text": main_text,
            "prompt": prompt,
            "answer": answer,
        }
