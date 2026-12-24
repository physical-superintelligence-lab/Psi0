"""Data of the subtask predictor: which datasets it samples, how often, and how each sample is labelled.

Every dataset is a LeRobot dataset with a ``meta/psix.json`` (scripts/data/make_psix_meta.py) under
``root``. A source samples one dataset, or the part of it whose tasks match its filter, and asks for the next
subtask of a recorded episode. The defaults are the base training mix: robots fill about 53% of the blocks and
people 47%.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from psi.config.config import DataConfig
from psi.config.transform_psix_hlp import PsixHlpTransform


class HlpSource(BaseModel):
    path: str  # under PsixHlpDataConfig.root
    val_path: str | None = None  # its held-out split, monitored during training
    weight: int  # blocks of this source per cycle of all sources
    # Keep only the tasks whose tasks.jsonl field matches one of the globs, e.g. {"category": ["Unifolm"]}.
    tasks: dict[str, list[str]] = Field(default_factory=dict)
    # A sample draws a family, then a task in it, then a segment. Families are the values of this
    # tasks.jsonl field, drawn uniformly unless weighted.
    families_by: str = "task"
    family_weights: dict[str, float] = Field(default_factory=dict)
    # Weight segments by 1/sqrt(frequency of their subtask text), for datasets that repeat a few phrases; a
    # weight stays within `balance_clip` times the median one.
    balance_phrases: bool = False
    balance_clip: tuple[float, float] = (0.25, 4.0)


class BoundaryWindows(BaseModel):
    """The most seconds from a step boundary at which a frame is labelled initial, transition or terminal."""

    initial: float
    transition: float
    terminal: float


_HE_FAMILY_WEIGHTS = {"Articulated": 0.17, "Basic": 0.14, "HRI": 0.145, "Locomanip": 0.24, "Precision": 0.065,
                      "Tool_use": 0.125, "deformable": 0.115}


def _sources() -> dict[str, HlpSource]:
    g1_sonic = {"path": "g1_sonic/train", "val_path": "g1_sonic/val"}
    return {
        "g1_neck": HlpSource(path="g1_sonic_neck/train", val_path="g1_sonic_neck/val", weight=8),
        "he_g1": HlpSource(**g1_sonic, weight=26, tasks={"category": list(_HE_FAMILY_WEIGHTS)},
                           families_by="category", family_weights=_HE_FAMILY_WEIGHTS),
        "psi0": HlpSource(**g1_sonic, weight=16, tasks={"category": [""]}),  # the tasks with no category
        "unifolm": HlpSource(**g1_sonic, weight=6, tasks={"category": ["Unifolm"]}, balance_phrases=True),
        "he_h1": HlpSource(path="h1_sonic/train", val_path="h1_sonic/val", weight=4, families_by="category",
                           family_weights=_HE_FAMILY_WEIGHTS),
        "egoverse_mecka": HlpSource(path="human/egoverse_mecka/train", val_path="human/egoverse_mecka/val", weight=31),
        "egoverse_scale": HlpSource(path="human/egoverse_scale/train", val_path="human/egoverse_scale/val", weight=23),
    }


class PsixHlpDataConfig(DataConfig):
    root: str = ".data/psix_lerobot"  # relative to the repo root unless absolute
    # Mix: the dataset each batch comes from.
    sources: dict[str, HlpSource] = Field(default_factory=_sources)

    # Labels: how often each boundary region is drawn, and the regions' windows (psix_hlp/boundary.py).
    region_weights: dict[str, int] = Field(
        default_factory=lambda: {"initial": 92, "stable": 700, "transition": 139, "terminal": 69})
    # Each window is this share of its step's length, at most `windows` seconds: a step of any length keeps
    # most of its frames as plain `continue`, and a long step does not learn to switch early.
    window_fraction: float = 0.1
    windows: BoundaryWindows = Field(
        default_factory=lambda: BoundaryWindows(initial=0.7, transition=0.7, terminal=1.0))
    # In a transition or terminal window the label is `switch` / `done` with a probability that falls from 1 at
    # the step's last frame to this at the window's edge, and `continue` otherwise.
    edge_probability: float = 0.5

    # Loading.
    samples_per_epoch: int = 102_400
    val_samples_per_epoch: int = 3_072
    num_workers: int = 16
    val_num_workers: int = 4
    video_backend: str = "decord"
    cache: str = ".cache/psix_hlp"  # segment indexes, built once per dataset; relative to the repo root
    transform: PsixHlpTransform = Field(default_factory=PsixHlpTransform)  # augmentation and tokenization

    def __call__(self, split: str = "train", transform_kwargs: dict[str, Any] | None = None, seed: int = 42,
                 batch_size: int = 64, **_: Any):
        from psi.psix_hlp.dataset import build_dataset

        return build_dataset(self, split=split, seed=seed, block_size=batch_size,
                             processor=transform_kwargs["vlm_processor"])
