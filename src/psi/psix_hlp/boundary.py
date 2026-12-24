"""Where a frame sits relative to its subtask boundaries, and which label it then gets.

One episode of three steps. The regions are windows at the start of the episode and at the end of each step;
everything else is ``stable``:

    <---- step A (first) -----><------- step B -------><--- step C (last) ---->
    |I|------ stable ------|TT|------ stable ------|TT|------ stable ------|EE|
    initial                transition              transition              terminal
    switch to A            switch to B             switch to C             done
    (Init: true)           or continue             or continue             or continue

Regions, by priority:

* ``initial``: within ``initial`` seconds of the episode start; the label is ``switch`` to the first step;
* ``terminal``: in the last subtask, within ``terminal`` seconds of its end;
* ``transition``: in any other subtask, within ``transition`` seconds of its end;
* ``stable``: everywhere else; the label is ``continue``.

The exact frame of a switch is uncertain, so in a transition or terminal window the label is drawn:
``switch`` (or ``done``) with the probability below, otherwise ``continue``. The draw is fixed per frame, and
evaluation accepts both answers.

    P(switch or done)
        1.0 |                      *    the subtask's last frame
            |                *
       edge |..........*                the window's edge; earlier frames are stable: continue
            +----------|-----------|
                   end - window   end

The sampler sizes each window from its subtask: a share of the subtask's length, capped in seconds
(``PsixHlpDataConfig.window_fraction``, ``windows``); ``edge`` is its ``edge_probability``.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

REGIONS = ("initial", "stable", "transition", "terminal")


@dataclass(frozen=True)
class Windows:
    initial: float
    transition: float
    terminal: float


@dataclass(frozen=True)
class Boundary:
    region: str
    distance: float  # seconds to the region's turning point (nan when stable)
    window: float  # the region's window (nan when stable)


def classify(seconds_left: float, elapsed: float, is_last: bool, windows: Windows) -> Boundary:
    """``seconds_left`` until the subtask ends; ``elapsed`` since the episode started."""

    if elapsed <= windows.initial:
        return Boundary("initial", elapsed, windows.initial)
    if is_last and seconds_left <= windows.terminal:
        return Boundary("terminal", seconds_left, windows.terminal)
    if not is_last and seconds_left <= windows.transition:
        return Boundary("transition", seconds_left, windows.transition)
    return Boundary("stable", math.nan, math.nan)


def main_probability(distance: float, window: float, edge: float) -> float:
    """1.0 at the turning point, falling linearly to ``edge`` at the window's edge."""

    if window <= 0.0:
        return 1.0
    return 1.0 - (1.0 - edge) * min(max(distance / window, 0.0), 1.0)


def is_main(episode_key: int, frame: int, distance: float, window: float, edge: float) -> bool:
    """Whether a boundary frame is labelled ``switch`` / ``done`` rather than ``continue``: a fixed draw per
    (episode, frame), so every view of it agrees."""

    seed = int.from_bytes(hashlib.blake2b(f"{int(episode_key)}:{int(frame)}".encode(), digest_size=4).digest(), "big")
    return float(np.random.default_rng(seed).random()) < main_probability(distance, window, edge)
