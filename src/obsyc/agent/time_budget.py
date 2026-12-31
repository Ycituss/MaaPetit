"""Run-scoped wall-time accumulator for the developer-mode time-proportion summary.

Buckets are additive across a whole action run. `recognition` intentionally overlaps the
phase buckets (patrol / aim / bite / reel all spend time recognizing), so it is reported
separately as a cross-cutting measure instead of a partition member.

Design notes:

- The budget uses a pause-adjusted clock (``active_clock()`` by default) so a foreground
  pause does not inflate the denominator and skew every ratio.
- Same-bucket re-entrancy is collapsed: a ``recognition`` wrapper nested inside another
  ``recognition`` wrapper books the outer span only once.
- ``budget_scope`` owns the ``ContextVar`` lifetime so an early return cannot leak a stale
  budget into the next action on the same agent thread.
"""
from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
import functools
import random
import time as _wall_time
from typing import ParamSpec, TypeVar, cast

_Clock = Callable[[], float]

_BUDGET: ContextVar["TimeBudget | None"] = ContextVar("obsyc_time_budget", default=None)

_P = ParamSpec("_P")
_R = TypeVar("_R")


def _session_clock() -> _Clock:
    """Return the pause-adjusted session clock, falling back to the wall clock."""
    try:
        from obsyc.agent.task_control import active_clock
    except Exception:  # pragma: no cover - defensive: telemetry must never break a run
        return _wall_time.monotonic
    return cast(_Clock, active_clock())


class TimeBudget:
    """Accumulate named wall-time buckets for one action run."""

    def __init__(self, clock: _Clock | None = None) -> None:
        self._clock: _Clock = clock if clock is not None else _session_clock()
        self._started = self._now()
        self._buckets: dict[str, float] = {}
        self._counts: dict[str, int] = {}
        self._samples: dict[str, list[float]] = {}
        self._rng: random.Random | None = None
        self._depth: dict[str, int] = {}
        self._entered_at: dict[str, float] = {}

    def _now(self) -> float:
        return self._clock()

    def add(self, name: str, seconds: float) -> None:
        if seconds > 0.0:
            self._buckets[name] = self._buckets.get(name, 0.0) + float(seconds)
        self._counts[name] = self._counts.get(name, 0) + 1
        samples = self._samples.setdefault(name, [])
        if len(samples) < 256:
            samples.append(float(seconds))
        else:
            # Reservoir sampling keeps O(1) memory while representing the whole run,
            # not just the cold-start first 256 calls.
            if self._rng is None:
                self._rng = random.Random()
            j = self._rng.randrange(self._counts[name])
            if j < 256:
                samples[j] = float(seconds)

    def count(self, name: str) -> int:
        return self._counts.get(name, 0)

    def increment_count(self, name: str, delta: int = 1) -> None:
        self._counts[name] = self._counts.get(name, 0) + int(delta)

    def percentile(self, name: str, pct: float) -> float:
        samples = sorted(self._samples.get(name, ()))
        if not samples:
            return 0.0
        idx = int(round((len(samples) - 1) * max(0.0, min(1.0, pct))))
        return samples[idx]

    def stats(self, name: str) -> dict[str, float | int]:
        return {
            "count": self.count(name),
            "total_s": self.get(name),
            "p50_ms": self.percentile(name, 0.50) * 1000.0,
            "p95_ms": self.percentile(name, 0.95) * 1000.0,
        }


    def get(self, name: str) -> float:
        return self._buckets.get(name, 0.0)

    def total(self) -> float:
        return max(0.0, self._now() - self._started)

    def ratio(self, name: str) -> float:
        total = self.total()
        return (self.get(name) / total) if total > 0.0 else 0.0

    def enter(self, name: str) -> None:
        depth = self._depth.get(name, 0)
        if depth == 0:
            self._entered_at[name] = self._now()
        self._depth[name] = depth + 1

    def exit(self, name: str) -> None:
        depth = self._depth.get(name, 0)
        if depth <= 0:
            return
        self._depth[name] = depth - 1
        if self._depth[name] == 0:
            started = self._entered_at.pop(name, None)
            if started is not None:
                self.add(name, self._now() - started)


def start_budget(clock: _Clock | None = None) -> TimeBudget:
    """Create and activate a budget for the current agent thread."""
    budget = TimeBudget(clock=clock)
    _BUDGET.set(budget)
    return budget


def stop_budget() -> TimeBudget | None:
    budget = _BUDGET.get()
    _BUDGET.set(None)
    return budget


@contextmanager
def budget_scope(enabled: bool = True, clock: _Clock | None = None) -> Generator[TimeBudget | None]:
    """Activate a budget for the enclosed block and always reset it afterwards."""
    if not enabled:
        yield None
        return
    budget = start_budget(clock=clock)
    try:
        yield budget
    finally:
        stop_budget()


@contextmanager
def timed(name: str) -> Generator[None]:
    """Attribute the enclosed block's wall time to ``name`` when a budget is active."""
    budget = _BUDGET.get()
    if budget is None:
        yield
        return
    budget.enter(name)
    try:
        yield
    finally:
        budget.exit(name)


def count_event(name: str, delta: int = 1) -> None:
    """Increment an event counter on the active time budget, if any."""
    budget = _BUDGET.get()
    if budget is not None:
        budget.increment_count(name, delta)


def timed_fn(name: str) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Decorator: attribute a whole function's wall time to ``name`` when a budget is active."""

    def deco(fn: Callable[_P, _R]) -> Callable[_P, _R]:
        @functools.wraps(fn)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            budget = _BUDGET.get()
            if budget is None:
                return fn(*args, **kwargs)
            budget.enter(name)
            try:
                return fn(*args, **kwargs)
            finally:
                budget.exit(name)

        return wrapper

    return deco
