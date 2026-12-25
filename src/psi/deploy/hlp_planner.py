"""The server-owned episode state of the subtask predictor. Model inference stays in the caller:

    snap = planner.begin_poll(task, executed_revision=...)
    if snap.reply is not None: return snap.reply
    out = <model generate on snap.memory_items, snap.is_initial>
    reply = planner.finish_poll(snap, decision=..., text=..., progress=...)

It owns the episode's steps, newest last, and renders them as the prompt's Memory. The reply's
``instruction`` is the subtask to execute, the text the client sends to the world model;
it is null before a first step and once the episode is done.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field

from psi.psix_hlp.spec import DONE, text_key


@dataclass
class Plan:
    steps: list[str] = field(default_factory=list)  # oldest first
    done: bool = False

    @property
    def current(self) -> str | None:
        return self.steps[-1] if self.steps else None

    @property
    def instruction(self) -> str | None:
        return None if self.done else self.current

    @property
    def reason(self) -> str | None:
        return "episode_done" if self.done else "awaiting_first_step" if not self.steps else None


@dataclass
class Poll:
    reply: dict | None = None
    revision: int = -1
    memory_items: list = field(default_factory=list)  # newest first
    is_initial: bool = False


class HlpPlanner:
    """One episode of server-side planning. Not thread safe; callers serialize."""

    def __init__(self) -> None:
        self.task = ""
        self.revision = 0
        self.plan = Plan()
        self.model: dict = {}
        self._journal: list[Plan] = []
        self._executed: int | None = None

    def reset(self, task: str) -> dict:
        self.task = str(task)
        self.plan = Plan()
        self.model = {}
        self._journal.clear()
        self._advance()
        return self.view(committed="reset")

    def undo(self) -> dict:
        """Reopen the most recent executed step."""
        while self._journal:
            plan = self._journal.pop()
            if plan.instruction is not None:
                self.plan = plan
                self._advance()
                return self.view(committed="undo")
        return self.view(rejected="no_previous_instruction")

    def resume(self) -> dict:
        """Past a done latch: the episode is not finished, keep planning."""
        if not self.plan.done:
            return self.view(rejected="not_done")
        self._record()
        self.plan.done = False
        self._advance()
        return self.view(committed="resume")

    def override(self, text: str | None) -> dict:
        """Operator text becomes the current step."""
        text = str(text or "").strip()
        if not text:
            return self.view(rejected="empty_override")
        self._record()
        self._start(text)
        return self.view(committed="override")

    def begin_poll(self, task: str, *, executed_revision: int | None = None) -> Poll:
        if text_key(task) != text_key(self.task):
            return Poll(reply=self.view(rejected="task_changed"))
        if executed_revision == self.revision:
            self._executed = self.revision
        if self.plan.done:
            return Poll(reply=self.view())
        if self.plan.instruction is not None and self._executed != self.revision:
            # Planning the next step from a frame that predates the robot running the current one is what
            # produces loops.
            return Poll(reply=self.view(waiting="execution"))
        return Poll(revision=self.revision, memory_items=self.plan.steps[::-1],
                    is_initial=not self.plan.steps)

    def finish_poll(self, snap: Poll, *, decision: str, text: str | None, progress: int | None = None,
                    raw_text: str = "", timing_ms: dict | None = None) -> dict:
        self.model = {"decision": decision, "text": text, "progress": progress, "raw": raw_text,
                      "timing_ms": timing_ms or {}}
        if snap.revision != self.revision:
            # A control landed while the model was generating: the result is about a state that is gone.
            return self.view(rejected="stale_generation")
        if decision not in ("switch", "continue", "done"):
            return self.view(rejected="invalid_decision")
        text = text.strip() if isinstance(text, str) and text.strip() and text.strip() != DONE else None
        plan = self.plan
        if decision == "done":
            if not plan.steps:
                return self.view(rejected="premature_done")
            self._record()
            plan.done = True
            self._advance()
            return self.view(committed="episode_done")
        if text is None or decision != "switch":
            return self.view()  # "continue" names the step after the current one while it still runs
        if text_key(text) == text_key(plan.current):
            return self.view()
        if len(plan.steps) > 1 and text_key(text) == text_key(plan.steps[-2]):
            # Steps may recur later in a task, but never straight back to the one just finished.
            return self.view(rejected="backward_switch")
        self._record()
        self._start(text)
        return self.view(committed="switch")

    def _record(self) -> None:
        self._journal.append(deepcopy(self.plan))

    def _advance(self) -> None:
        """State changed: publish a new revision and require fresh proof that the robot runs it."""
        self._executed = None
        self.revision += 1

    def _start(self, text: str) -> None:
        self.plan.done = False
        self.plan.steps.append(text)
        self._advance()

    def view(self, **extra) -> dict:
        """The wire contract: what to execute, whether the episode is done, and the steps so far."""
        plan = self.plan
        return {
            "revision": self.revision,
            "instruction": plan.instruction,
            "task": self.task,
            "done": plan.done,
            "reason": plan.reason,
            "memory": list(plan.steps),
            "can_undo": any(entry.instruction is not None for entry in self._journal),
            "model": self.model,
            **extra,
        }
