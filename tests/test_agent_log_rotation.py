from __future__ import annotations

from datetime import datetime
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from obsyc.agent.log_rotation import AgentLogRotator


class TestAgentLogRotation(unittest.TestCase):
    def test_skips_when_under_threshold_and_respects_check_interval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            active = log_dir / "obsycfw.log"
            active.write_bytes(b"x" * 100)

            calls: list[str] = []
            clock = [100.0]
            rotator = AgentLogRotator(
                log_dir,
                calls.append,
                max_bytes=1024,
                check_interval_secs=60.0,
                clock=lambda: clock[0],
            )

            self.assertFalse(rotator.maybe_rotate())
            self.assertEqual(calls, [])

            # Grow over threshold inside the 60s throttle window -> should wait until interval expires.
            active.write_bytes(b"x" * 2048)
            clock[0] += 30.0
            self.assertFalse(rotator.maybe_rotate())
            self.assertEqual(calls, [])

            clock[0] += 31.0
            self.assertTrue(rotator.maybe_rotate())
            self.assertEqual(len(calls), 2)
            self.assertTrue(Path(calls[0]).name == ".rotate_staging")
            self.assertEqual(Path(calls[1]), log_dir)

    def test_rotates_oversized_log_and_rescues_non_obsycfw_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            active = log_dir / "obsycfw.log"
            active.write_bytes(b"a" * 2048)

            def fake_set_log_dir(target: str) -> None:
                target_dir = Path(target)
                target_dir.mkdir(parents=True, exist_ok=True)
                (target_dir / "obsycfw.log").write_bytes(b"fresh")
                if target_dir.name == ".rotate_staging":
                    err_dir = target_dir / "on_error"
                    err_dir.mkdir(parents=True, exist_ok=True)
                    (err_dir / "cap.jpg").write_bytes(b"jpg")

            rotator = AgentLogRotator(
                log_dir,
                fake_set_log_dir,
                max_bytes=1024,
                check_interval_secs=0.0,
                now_factory=lambda: datetime(2026, 12, 12, 1, 2, 3, 456000),
            )

            self.assertTrue(rotator.maybe_rotate())
            self.assertEqual((log_dir / "obsycfw.log").read_bytes(), b"fresh")
            backup = log_dir / "obsycfw.bak.2026.12.12-01.02.03.456.log"
            self.assertTrue(backup.is_file())
            self.assertEqual(backup.stat().st_size, 2048)
            self.assertFalse((log_dir / ".rotate_staging").exists())
            self.assertTrue((log_dir / "on_error" / "cap.jpg").is_file())

    def test_aborts_when_initial_set_log_dir_raises_or_returns_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            active = log_dir / "obsycfw.log"
            active.write_bytes(b"b" * 2048)

            def raising_set_log_dir(_target: str) -> None:
                raise RuntimeError("transient error")

            rotator_raise = AgentLogRotator(
                log_dir,
                raising_set_log_dir,
                max_bytes=1024,
                check_interval_secs=0.0,
            )
            self.assertFalse(rotator_raise.maybe_rotate())
            self.assertTrue(active.is_file())
            self.assertFalse((log_dir / ".rotate_staging").exists())

            calls: list[str] = []

            def returning_false(target: str) -> bool:
                calls.append(target)
                return False

            rotator_false = AgentLogRotator(
                log_dir,
                returning_false,
                max_bytes=1024,
                check_interval_secs=0.0,
            )
            self.assertFalse(rotator_false.maybe_rotate())
            self.assertEqual(calls, [str(log_dir / ".rotate_staging")])
            self.assertTrue(active.is_file())
            self.assertFalse((log_dir / ".rotate_staging").exists())

    def test_restores_log_dir_if_rename_fails_without_raising(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            active = log_dir / "obsycfw.log"
            active.write_bytes(b"b" * 2048)
            calls: list[str] = []

            def ok_set_log_dir(target: str) -> bool:
                calls.append(target)
                return True

            rotator = AgentLogRotator(
                log_dir,
                ok_set_log_dir,
                max_bytes=1024,
                check_interval_secs=0.0,
            )
            with patch.object(Path, "rename", side_effect=PermissionError("locked")):
                self.assertFalse(rotator.maybe_rotate())

            self.assertEqual(calls, [str(log_dir / ".rotate_staging"), str(log_dir)])
            self.assertTrue(active.is_file())
            self.assertFalse((log_dir / ".rotate_staging").exists())

    def test_preserves_staging_dir_if_restore_returns_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            active = log_dir / "obsycfw.log"
            active.write_bytes(b"c" * 2048)
            calls: list[str] = []

            def fail_on_restore(target: str) -> bool:
                calls.append(target)
                return Path(target) != log_dir

            rotator = AgentLogRotator(
                log_dir,
                fail_on_restore,
                max_bytes=1024,
                check_interval_secs=0.0,
            )
            self.assertTrue(rotator.maybe_rotate())
            self.assertEqual(calls, [str(log_dir / ".rotate_staging"), str(log_dir)])
            self.assertTrue((log_dir / ".rotate_staging").is_dir())


if __name__ == "__main__":
    unittest.main()
