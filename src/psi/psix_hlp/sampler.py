"""Which frame each sample shows and what the subtask predictor must answer there, decided from metadata alone.

A sample of a source draws ``family -> task -> segment``, then a boundary region from the source's exact
region cycle, then a frame in that region. Every label names the next step and how far the step in the image
has progressed.

Every draw is a pure function of ``(seed, source, draw index)``, so the stream does not depend on how
many ranks or workers read it, and a resumed run sees exactly the samples it would have seen. The ``train``
split samples each source's ``path``, ``val`` its ``val_path``.
"""
from __future__ import annotations

import fnmatch
import hashlib
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from psi.config.data_psix_hlp import HlpSource, PsixHlpDataConfig
from psi.psix_hlp.boundary import Windows, classify, is_main
from psi.psix_hlp.segments import Dataset, Segment, Task
from psi.psix_hlp.spec import DONE, progress_of, text_key


def stable_hash(*parts: object) -> int:
    payload = "\x1f".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


class ExactCycle:
    """Integer weights laid out in cycles of exactly those proportions, each cycle in a seeded order."""

    def __init__(self, weights: Mapping[Any, int], *, seed: int, label: str) -> None:
        if not weights or any(int(w) <= 0 for w in weights.values()):
            raise ValueError(f"{label}: weights must be positive, got {dict(weights)}")
        divisor = math.gcd(*(int(w) for w in weights.values()))
        self.base = tuple(key for key, w in weights.items() for _ in range(int(w) // divisor))
        self.seed, self.label = seed, label

    def order(self, cycle: int) -> list:
        order = list(self.base)
        random.Random(stable_hash(self.seed, self.label, cycle)).shuffle(order)
        return order

    def value(self, index: int) -> Any:
        cycle, offset = divmod(int(index), len(self.base))
        return self.order(cycle)[offset]


@dataclass(frozen=True)
class Row:
    """One sample before rendering."""

    source: str
    video: str
    frame: int  # in the video
    canvas: tuple[int, int]
    task: str
    memory: tuple[str, ...]  # newest first
    region: str  # the sampled region
    main: tuple[str, str]  # (decision, next step)
    alt: tuple[str, str] | None
    progress: int  # percent of the step in the image that is done
    branch: int  # 0: main, 1: alt, -1: no alternative
    agent: str
    speed: float
    reset_text: str  # what a frame whose memory is wiped must re-declare
    keep_memory: bool  # the last step keeps its memory: a wipe there would teach announcing it at the start
    seed: int  # of the transform's augmentations
    info: dict[str, Any] = field(default_factory=dict)  # where it came from, for inspection

    @property
    def target(self) -> tuple[str, str]:
        return self.alt if self.branch == 1 else self.main


def _augmentation_seed(seed: int, source: str, draw: int) -> int:
    return stable_hash(seed, "augmentation", source, draw) & ((1 << 63) - 1)


def _labels(region: str, current: str, following: str):
    if region == "initial":
        return ("switch", current), None
    if region == "terminal":
        return ("done", DONE), ("continue", DONE)
    if region == "transition":
        return ("switch", following), ("continue", following)
    return ("continue", following), None


_FIELDS = {"task": "name", "description": "description", "category": "category"}


def _matches(task: Task, patterns: Mapping[str, Sequence[str]]) -> bool:
    return all(any(fnmatch.fnmatchcase(str(getattr(task, _FIELDS[f])), p) for p in globs)
               for f, globs in patterns.items())


class Source:
    def __init__(self, name: str, source: HlpSource, dataset: Dataset, cfg: PsixHlpDataConfig, seed: int) -> None:
        self.name, self.source, self.dataset, self.cfg, self.seed = name, source, dataset, cfg, seed
        tasks = {i: t for i, t in dataset.tasks.items() if _matches(t, source.tasks)}
        by_family: dict[str, dict[int, list[Segment]]] = defaultdict(lambda: defaultdict(list))
        for segment in dataset.segments:
            task = dataset.episodes[segment.episode].task
            if task in tasks:
                by_family[str(getattr(tasks[task], _FIELDS[source.families_by]))][task].append(segment)
        self.by_family = {f: {t: tuple(rows) for t, rows in sorted(ts.items())} for f, ts in sorted(by_family.items())}
        self.phrase_count = Counter(text_key(s.text) for ts in self.by_family.values() for rows in ts.values()
                                    for s in rows)
        # A dataset whose episode ends are not annotated has no terminal frames: its region is left out.
        segments = [s for ts in self.by_family.values() for rows in ts.values() for s in rows]
        regions = {r: w for r, w in cfg.region_weights.items() if any(self.frame_range(s, r) for s in segments)}
        self.regions = ExactCycle(regions, seed=stable_hash(seed, name), label=f"boundary:{name}") \
            if regions else None  # None when no step can be labelled

    def windows(self, segment: Segment) -> Windows:
        """``segment``'s windows: ``window_fraction`` of its length, at most the configured seconds; only an
        episode's first step has an initial window."""

        share = self.cfg.window_fraction * (segment.last - segment.first + 1) / self.dataset.fps
        cap = self.cfg.windows
        return Windows(initial=min(cap.initial, share) if segment.is_first else 0.0,
                       transition=min(cap.transition, share), terminal=min(cap.terminal, share))

    def frame_range(self, segment: Segment, region: str) -> tuple[int, int] | None:
        if not segment.next:  # an episode end that is not annotated cannot be labelled
            return None
        fps, w = self.dataset.fps, self.windows(segment)
        initial_end = segment.first + math.floor(w.initial * fps + 1e-9) if segment.is_first else -1
        tail = w.terminal if segment.is_last else w.transition
        boundary = math.ceil(segment.last - tail * fps - 1e-9)
        if region == "initial":
            lo, hi = (segment.first, min(segment.last, initial_end)) if segment.is_first else (1, 0)
        elif region in ("transition", "terminal"):
            lo, hi = (max(segment.first, boundary, initial_end + 1), segment.last) \
                if segment.is_last == (region == "terminal") else (1, 0)
        else:  # stable
            lo, hi = max(segment.first, initial_end + 1), min(segment.last, boundary - 1)
        return (lo, hi) if lo <= hi else None

    def sample(self, draw: int, rng: random.Random) -> Row:
        families = list(self.by_family)
        weights = [self.source.family_weights.get(f, 0.0) for f in families] if self.source.family_weights else None
        family = rng.choices(families, weights=weights)[0] if weights and sum(weights) else rng.choice(families)
        region = self.regions.value(draw)
        tasks = self.by_family[family]
        task = rng.choice(list(tasks))
        candidates = [s for s in tasks[task] if self.frame_range(s, region)]
        if not candidates:  # this task has no such region (e.g. one subtask cannot transition): stay in the family
            eligible = [t for t, rows in tasks.items() if any(self.frame_range(s, region) for s in rows)]
            if not eligible:
                eligible_families = [f for f, ts in self.by_family.items()
                                     if any(self.frame_range(s, region) for rows in ts.values() for s in rows)]
                if not eligible_families:
                    raise RuntimeError(f"source {self.name} has no {region} frames")
                tasks = self.by_family[rng.choice(eligible_families)]
                eligible = [t for t, rows in tasks.items() if any(self.frame_range(s, region) for s in rows)]
            task = rng.choice(eligible)
            candidates = [s for s in tasks[task] if self.frame_range(s, region)]
        if self.source.balance_phrases:
            raw = [1.0 / math.sqrt(self.phrase_count[text_key(s.text)]) for s in candidates]
            median = statistics.median(raw)
            lo, hi = self.source.balance_clip
            segment = rng.choices(candidates, weights=[min(max(r / median, lo), hi) for r in raw])[0]
        else:
            segment = rng.choice(candidates)
        return self.row(segment, region, rng.randint(*self.frame_range(segment, region)), draw)

    def row(self, segment: Segment, region: str, frame: int, draw: int) -> Row:
        dataset, fps = self.dataset, self.dataset.fps
        episode = dataset.episodes[segment.episode]
        elapsed = (frame - segment.first) / fps if segment.is_first else math.inf
        boundary = classify((segment.last - frame) / fps, elapsed, segment.is_last, self.windows(segment))
        if boundary.region != region:
            raise AssertionError(f"{self.name} ep{segment.episode} frame {frame}: drew {region}, "
                                 f"labelled {boundary.region}")
        memory = () if region == "initial" else tuple(reversed(segment.history))
        main, alt = _labels(region, segment.text, segment.next)
        branch = -1 if alt is None else int(not is_main(segment.episode, frame, boundary.distance, boundary.window,
                                                        self.cfg.edge_probability))
        task = dataset.tasks[episode.task]
        return Row(
            source=self.name, video=episode.video, frame=frame, canvas=dataset.canvas,
            task=task.description, memory=memory, region=region, main=main, alt=alt,
            progress=progress_of((frame - segment.first) / max(1, segment.last - segment.first)),
            branch=0 if region == "initial" else branch,
            agent=dataset.agent, speed=episode.speed, reset_text=segment.text,
            keep_memory=segment.is_last,
            seed=_augmentation_seed(self.seed, self.name, draw),
            info={"episode": episode.uid, "segment": segment.index},
        )


class Sampler:
    """Every source of one split, and the source of each block of samples."""

    def __init__(self, cfg: PsixHlpDataConfig, datasets: Mapping[str, Dataset], *, split: str, seed: int) -> None:
        self.sources: dict[str, Source] = {}
        weights = {}
        for name, source in cfg.sources.items():
            path = source.val_path if split == "val" else source.path
            if path is None:
                continue
            found = Source(name, source, datasets[path], cfg, seed)
            if not found.by_family or found.regions is None:
                raise ValueError(f"source {name}: no labelled segment in {path} matches {source.tasks}")
            self.sources[name] = found
            # Validation monitors the held-out sources evenly.
            weights[name] = source.weight if split == "train" else 1
        if not weights:
            raise ValueError(f"{split}: no source has a labelled step")
        self.cycle = ExactCycle(weights, seed=seed, label="source")
        self.seed = seed

    def source_of_block(self, block: int) -> str:
        return self.cycle.value(block)

    def sample(self, source: str, draw: int) -> Row:
        return self.sources[source].sample(draw, random.Random(stable_hash(self.seed, "content", source, draw)))

    def serving(self, draws: int = 256) -> dict[str, Any]:
        """What serving tells the subtask predictor: each source's robot and median Speed."""

        rows = {name: [self.sample(name, d) for d in range(draws)] for name in self.sources}
        return {"agents": {name: r[0].agent for name, r in rows.items()},
                "speeds": {name: statistics.median(row.speed for row in r) for name, r in rows.items()}}
