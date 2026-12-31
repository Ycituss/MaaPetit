from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from obsyc.agent import task_control


class _CountingTasker:
    def __init__(self) -> None:
        self._stopping = False
        self.queries = 0
        self._handle = 1001

    @property
    def stopping(self) -> bool:
        self.queries += 1
        return self._stopping


class TestTaskControlStopCoalescing(unittest.TestCase):
    def test_default_session_coalesces_stop_queries_within_interval(self) -> None:
        tasker = _CountingTasker()
        context = SimpleNamespace(tasker=tasker, get_node_data=lambda _name: {})
        clock = [10.0]

        with patch("obsyc.agent.task_control.wall_time.monotonic", side_effect=lambda: clock[0]):
            session = task_control.ForegroundSession(context)
            self.assertGreater(session._stop_poll_interval, 0.0)

            self.assertFalse(session.stopped())
            self.assertEqual(tasker.queries, 1)

            # Repeated calls inside the default coalesce window reuse the cached result.
            clock[0] += session._stop_poll_interval * 0.5
            self.assertFalse(session.stopped())
            self.assertFalse(session.stopped())
            self.assertEqual(tasker.queries, 1)

            # Fresh queries bypass cache immediately.
            self.assertFalse(session.stopped(fresh=True))
            self.assertEqual(tasker.queries, 2)

            # Once the window expires, the next check queries IPC again and sees stopping=True.
            tasker._stopping = True
            clock[0] += session._stop_poll_interval + 0.01
            self.assertTrue(session.stopped())
            self.assertEqual(tasker.queries, 3)

    def test_task_session_resets_stop_cache_between_nodes(self) -> None:
        tasker = _CountingTasker()
        context = SimpleNamespace(tasker=tasker, get_node_data=lambda _name: {})
        clock = [50.0]

        with patch("obsyc.agent.task_control.wall_time.monotonic", side_effect=lambda: clock[0]):
            with task_control.task_session(context, task_id=42) as session1:
                self.assertFalse(session1.stopped())
                self.assertEqual(tasker.queries, 1)

            # Exiting task_session checks context.tasker.stopping once (query 2) and clears the cache.
            queries_after_first = tasker.queries
            with task_control.task_session(context, task_id=42) as session2:
                self.assertIs(session2, session1)
                self.assertFalse(session2.stopped())
                self.assertEqual(tasker.queries, queries_after_first + 1)


class TestForegroundSessionLifecycle(unittest.TestCase):
    def _make_context(self):
        tasker = _CountingTasker()
        tasker.post_stop = lambda: setattr(tasker, "_stopping", True)
        return SimpleNamespace(
            tasker=tasker,
            get_node_data=lambda _name: {},
            run_task=lambda *_args, **_kwargs: None,
        )

    def test_lifecycle_transitions_idle_running_paused_stopped(self) -> None:
        clock = [100.0]
        context = self._make_context()
        with (
            patch("obsyc.agent.task_control.wall_time.monotonic", side_effect=lambda: clock[0]),
            patch("obsyc.agent.task_control.write_message", return_value=True),
        ):
            session = task_control.ForegroundSession(context)
            self.assertFalse(session.started)
            self.assertFalse(session.waiting)
            self.assertIsNone(session.frame_failure)
            self.assertEqual(session.paused_seconds, 0.0)

            session.mark_started()
            self.assertTrue(session.started)
            self.assertFalse(session.waiting)

            # Non-committed pause (e.g. debounced focus flicker) does not add paused_seconds.
            started_at = session.begin_pause()
            self.assertEqual(started_at, 100.0)
            self.assertTrue(session.waiting)
            self.assertIsNone(session.begin_pause())
            clock[0] = 100.1
            session.end_pause(commit=False)
            self.assertFalse(session.waiting)
            self.assertEqual(session.paused_seconds, 0.0)

            # Committed pause accumulates paused_seconds once.
            clock[0] = 110.0
            self.assertEqual(session.begin_pause(), 110.0)
            clock[0] = 115.0
            session.end_pause()
            self.assertFalse(session.waiting)
            self.assertAlmostEqual(session.paused_seconds, 5.0)
            # Extra end_pause is a no-op.
            session.end_pause()
            self.assertAlmostEqual(session.paused_seconds, 5.0)

            # Frame validation failure transitions to terminal stopped state.
            with (
                patch(
                    "obsyc.agent.task_control.parse_game_frame",
                    side_effect=task_control.GameFrameSizeError("unsupported size"),
                ),
                self.assertRaises(task_control.TaskStopped),
            ):
                session.parse_frame(None)
            self.assertIsNotNone(session.frame_failure)
            self.assertIn("unsupported size", session.frame_failure or "")
            self.assertTrue(session.stopped())
            self.assertIsNone(session.begin_pause())

    def test_lifecycle_properties_are_read_only(self) -> None:
        session = task_control.ForegroundSession(self._make_context())
        for attr, value in (
            ("started", True),
            ("waiting", True),
            ("paused_seconds", 1.0),
            ("generation", 2),
            ("frame_failure", "boom"),
        ):
            with self.assertRaises(AttributeError):
                setattr(session, attr, value)

    def test_end_node_scope_clears_transient_handles_but_preserves_pause_accounting(self) -> None:
        clock = [20.0]
        context = self._make_context()
        with patch("obsyc.agent.task_control.wall_time.monotonic", side_effect=lambda: clock[0]):
            session = task_control.ForegroundSession(context)
            session.mark_started()
            session.set_allow_background(True)
            session.begin_pause()
            clock[0] = 25.0
            session.end_pause()
            self.assertFalse(session.stopped())

            session.end_node_scope()
            self.assertTrue(session.started)
            self.assertAlmostEqual(session.paused_seconds, 5.0)
            self.assertFalse(session._allow_background)
            self.assertIsNone(session._stop_cache)
            self.assertIsNone(session.context)


if __name__ == "__main__":
    unittest.main()
