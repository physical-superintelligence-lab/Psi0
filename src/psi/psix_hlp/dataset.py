"""The subtask predictor's training and validation streams.

Samples come in blocks of one source, so a batch never mixes image sizes. Every rank reads its own share
of every block before any video is decoded, all ranks read the same source at the same step, and each
epoch is a finite, seeded stream: a run resumed at step k sees exactly the batches it would have, and the
stream starts there without decoding the batches before it (``resume``).
"""
from __future__ import annotations

import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from psi.config.data_psix_hlp import PsixHlpDataConfig
from psi.data.gear.video_utils import get_frames_by_indices
from psi.psix_hlp.sampler import Row, Sampler
from psi.psix_hlp.segments import load_dataset

SPLIT_SEEDS = {"train": 0, "val": 1000}  # each split draws its own stream


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve(path: str) -> Path:
    return Path(path) if Path(path).is_absolute() else repo_root() / path


def rank_info() -> tuple[int, int]:
    """The process's rank and world size, read from the launcher's environment inside DataLoader workers."""

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return 0, 1


class HlpDataset(IterableDataset):
    def __init__(self, cfg: PsixHlpDataConfig, sampler: Sampler, *, processor: Any, split: str, block_size: int,
                 samples_per_epoch: int) -> None:
        super().__init__()
        self.cfg, self.sampler, self.processor = cfg, sampler, processor
        self.training = split == "train"
        self.block_size, self.samples_per_epoch = block_size, samples_per_epoch
        # Workers persist across epochs; shared tensors carry the epoch and the steps to skip into them.
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self._skip = torch.zeros((), dtype=torch.int64).share_memory_()
        self._resumed = (0, 0)  # (epochs, steps) already consumed when the run resumed

    def __len__(self) -> int:
        return self.samples_per_epoch

    def steps_per_rank(self, world_size: int) -> int:
        steps = self.samples_per_epoch // self.block_size // world_size
        if steps <= 0:
            raise ValueError(f"{self.samples_per_epoch} samples per epoch fill no block of {self.block_size} "
                             f"on each of {world_size} ranks")
        return steps

    def resume(self, microbatches: int, world_size: int) -> None:
        """Continue the stream after ``microbatches`` per rank; the trainer's epochs then count from there."""

        self._resumed = divmod(microbatches, self.steps_per_rank(world_size))

    def set_epoch(self, epoch: int) -> None:
        epochs, steps = self._resumed
        self._epoch.fill_(int(epoch) + epochs if self.training else 0)
        self._skip.fill_(steps if self.training and epoch == 0 else 0)

    def _blocks(self, rank: int, world: int, worker: int, workers: int) -> Iterator[tuple[str, int]]:
        """(source, first draw) of each block this worker reads. A training step reads one source on every
        rank, rank r taking the r-th block of it; validation is read whole by each process."""

        if not self.training:
            counts: Counter[str] = Counter()
            for block in range(-(-self.samples_per_epoch // self.block_size)):
                source = self.sampler.source_of_block(block)
                if block % workers == worker:
                    yield source, counts[source]
                counts[source] += self.block_size
            return
        steps = self.steps_per_rank(world)
        counts = Counter(self.sampler.source_of_block(step) for step in range(steps))
        seen: Counter[str] = Counter()
        epoch, skip = int(self._epoch.item()), int(self._skip.item())
        for step in range(steps):
            source = self.sampler.source_of_block(step)
            first = (epoch * counts[source] + seen[source]) * world * self.block_size + rank * self.block_size
            seen[source] += 1
            if step >= skip and (step - skip) % workers == worker:  # the loader asks workers in turn from 0
                yield source, first

    def rows(self, source: str, first: int) -> list[Row]:
        return [self.sampler.sample(source, first + k) for k in range(self.block_size)]

    def render(self, rows: list[Row]) -> list[dict[str, Any]]:
        """Decode the rows' frames, one pass per video, and transform each row."""

        by_video: dict[str, list[int]] = defaultdict(list)
        for k, row in enumerate(rows):
            by_video[row.video].append(k)
        frames: list[np.ndarray | None] = [None] * len(rows)
        for video, ks in by_video.items():
            decoded = get_frames_by_indices(video, [rows[k].frame for k in ks], video_backend=self.cfg.video_backend,
                                            video_backend_kwargs={"num_threads": 1})
            for k, frame in zip(ks, decoded):
                frames[k] = np.asarray(frame, dtype=np.uint8)
        return [self.cfg.transform(row, frame, processor=self.processor, training=self.training)
                for row, frame in zip(rows, frames)]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        info = get_worker_info()
        worker, workers = (0, 1) if info is None else (info.id, info.num_workers)
        rank, world = rank_info() if self.training else (0, 1)
        for source, first in self._blocks(rank, world, worker, workers):
            yield from self.render(self.rows(source, first))


def build_dataset(cfg: PsixHlpDataConfig, *, split: str, seed: int, block_size: int, processor: Any) -> HlpDataset:
    paths = {s.val_path if split == "val" else s.path for s in cfg.sources.values()} - {None}
    root = _resolve(cfg.root)
    datasets = {path: load_dataset(root / path, _resolve(cfg.cache), workers=cfg.num_workers) for path in sorted(paths)}
    seed += SPLIT_SEEDS[split]
    sampler = Sampler(cfg, datasets, split=split, seed=seed)
    samples = cfg.samples_per_epoch if split == "train" else cfg.val_samples_per_epoch
    return HlpDataset(cfg, sampler, processor=processor, split=split, block_size=block_size, samples_per_epoch=samples)
