"""Offline checks for the developer-mode time budget accumulator."""
from __future__ import annotations

import random
import unittest

from obsyc.agent.time_budget import (
    TimeBudget,
    budget_scope,
    start_budget,
    stop_budget,
    timed,
    timed_fn,
)


class _FakeClock:
    """Deterministic clock so bucket arithmetic is exact and test-order independent."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestTimeBudget(unittest.TestCase):
    def setUp(self) -> None:
        stop_budget()  # isolate tests from each other
        self.clock = _FakeClock()

    def tearDown(self) -> None:
        stop_budget()

    def test_inactive_budget_has_no_side_effects(self):
        with timed("cast"):
            self.clock.now += 5.0
        self.assertIsNone(stop_budget())

    def test_timed_accumulates_and_exception_is_recorded(self):
        start_budget(clock=self.clock)
        with timed("cast"):
            self.clock.now += 2.5
        with self.assertRaises(RuntimeError):
            with timed("reel"):
                self.clock.now += 1.0
                raise RuntimeError("boom")
        budget = stop_budget()
        assert budget is not None
        self.assertAlmostEqual(budget.get("cast"), 2.5)
        self.assertAlmostEqual(budget.get("reel"), 1.0)

    def test_nested_same_bucket_counts_outer_span_once(self):
        budget = TimeBudget(clock=self.clock)

        budget.enter("recognition")
        self.clock.now += 1.0
        budget.enter("recognition")
        self.clock.now += 3.0
        budget.exit("recognition")
        self.clock.now += 1.0
        budget.exit("recognition")
        self.assertAlmostEqual(budget.get("recognition"), 5.0)

    def test_different_buckets_both_count_when_nested(self):
        budget = TimeBudget(clock=self.clock)
        budget.enter("cast")
        self.clock.now += 1.0
        budget.enter("capture")
        self.clock.now += 2.0
        budget.exit("capture")
        budget.exit("cast")
        self.assertAlmostEqual(budget.get("capture"), 2.0)
        self.assertAlmostEqual(budget.get("cast"), 3.0)

    def test_total_and_ratio_use_configured_clock(self):
        budget = start_budget(clock=self.clock)
        self.clock.now += 4.0
        with timed("walk"):
            self.clock.now += 1.0
        self.assertAlmostEqual(budget.total(), 5.0)
        self.assertAlmostEqual(budget.ratio("walk"), 0.2)
        stop_budget()

    def test_budget_scope_resets_budget_on_exit(self):
        with budget_scope(enabled=True, clock=self.clock) as budget:
            self.assertIsNotNone(budget)
            with timed("walk"):
                self.clock.now += 2.0
        self.assertIsNone(stop_budget())

    def test_budget_scope_disabled_yields_none(self):
        with budget_scope(enabled=False) as budget:
            self.assertIsNone(budget)
        self.assertIsNone(stop_budget())

    def test_timed_fn_keeps_signature_and_records_time(self):
        start_budget(clock=self.clock)

        @timed_fn("recognition")
        def detect(frame: str, *, scale: int = 1) -> str:
            self.clock.now += 1.5
            return f"{frame}:{scale}"

        self.assertEqual(detect("frame", scale=2), "frame:2")
        budget = stop_budget()
        assert budget is not None
        self.assertAlmostEqual(budget.get("recognition"), 1.5)
        self.assertEqual(detect.__name__, "detect")

    def test_nested_timed_fn_same_bucket_counts_outer_once(self):
        start_budget(clock=self.clock)

        @timed_fn("turn")
        def inner(*, flag: bool = False) -> bool:
            self.clock.now += 2.0
            return flag

        @timed_fn("turn")
        def outer() -> bool:
            self.clock.now += 1.0
            return inner(flag=True)

        self.assertTrue(outer())
        budget = stop_budget()
        assert budget is not None
        self.assertAlmostEqual(budget.get("turn"), 3.0)


    def test_stats_reports_counts_and_latency_percentiles(self):
        budget = TimeBudget(clock=self.clock)
        for seconds in (0.010, 0.020, 0.030, 0.040, 0.100):
            budget.add("recognition", seconds)
        stats = budget.stats("recognition")
        self.assertEqual(stats["count"], 5)
        self.assertAlmostEqual(stats["total_s"], 0.2)
        self.assertAlmostEqual(stats["p50_ms"], 30.0)
        self.assertAlmostEqual(stats["p95_ms"], 100.0)

    def test_stats_reservoir_caps_samples_at_256(self):
        state = random.getstate()
        self.addCleanup(random.setstate, state)
        budget = TimeBudget(clock=self.clock)
        for i in range(1000):
            budget.add("capture", 0.001 + (i % 10) * 0.001)
        stats = budget.stats("capture")
        self.assertEqual(stats["count"], 1000)
        self.assertEqual(len(budget._samples["capture"]), 256)
        self.assertEqual(random.getstate(), state)
        self.assertGreater(stats["p50_ms"], 0.0)
        self.assertGreaterEqual(stats["p95_ms"], stats["p50_ms"])


if __name__ == "__main__":
    unittest.main()
