"""Offline checks for the server clock shared by daily records and the client."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from obsyc.agent import account_state
from obsyc.agent.daily.clock import (
    get_daily_progress,
    next_daily_reset,
    record_module_result,
    server_day_key,
    server_week_key,
)


class TestDailyClock(unittest.TestCase):
    def test_saved_game_server_controls_daily_and_weekly_reset(self):
        with tempfile.TemporaryDirectory() as root, patch.dict("os.environ", OBSYC_DATA_DIR=root):
            config = Path(root) / "config" / "mxu-Obsyc.json"
            config.parent.mkdir()
            config.write_text('{"settings":{"gameServer":"us","aggregatorSource":"gameta_eu"}}')
            before = datetime.fromisoformat("2026-12-07T10:59:59Z")
            after = before + timedelta(seconds=1)
            self.assertEqual(server_day_key(before), "2026-12-06")
            self.assertEqual(server_week_key(before), "2026-W49")
            self.assertEqual(next_daily_reset(before), after)
            self.assertEqual(server_week_key(after), "2026-W50")

    def test_day_key_uses_server_reset_from_any_input_timezone(self):
        before = datetime.fromisoformat("2026-12-07T05:59:00+08:00")
        after = before + timedelta(minutes=1)
        for zone in (timezone.utc, timezone(timedelta(hours=-5)), before.tzinfo):
            with self.subTest(zone=zone):
                self.assertEqual(server_day_key(before.astimezone(zone)), "2026-12-06")
                self.assertEqual(server_day_key(after.astimezone(zone)), "2026-12-07")
                self.assertEqual(next_daily_reset(before.astimezone(zone)), after)

    def test_week_key_switches_at_monday_server_reset(self):
        monday_reset = datetime.fromisoformat("2026-12-06T22:00:00+00:00")
        self.assertEqual(server_week_key(monday_reset - timedelta(minutes=1)), "2026-W49")
        self.assertEqual(server_week_key(monday_reset), "2026-W50")

    def test_module_result_preserves_a_concurrent_account_update(self):
        day = "2026-12-07"
        uid = "CN:100000001"
        started = threading.Event()

        def record_mail():
            started.set()
            record_module_result("letter_box", "done", "collected", day_key=day)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(account_state, "STATE_PATH", account_state.account_state_path(Path(tmp))),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            account_state.save_account_state({"current_uid": uid, "accounts": {uid: {}}})
            with account_state.account_state_lock():
                pending = account_state.load_account_state()
                daily = pool.submit(record_mail)
                self.assertTrue(started.wait(5))
                # Give an unlocked daily writer a chance to finish before this writer commits.
                wait([daily], timeout=0.2)
                pending["accounts"][uid]["redeemed_codes"] = ["TEST"]
                account_state.save_account_state(pending)
            daily.result(timeout=5)

            saved = account_state.load_account_state()
            self.assertEqual(saved["accounts"][uid]["redeemed_codes"], ["TEST"])
            self.assertIn("letter_box", get_daily_progress(day))
            self.assertEqual(saved["tasks"]["petit_daily"]["items"]["letter_box"]["outcome"], "done")
