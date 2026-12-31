"""Unit tests for the shared typed daily quota state machine (`daily_quota.py`)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from obsyc.agent import daily_quota as dq


class TestDailyQuotaStore(unittest.TestCase):
    def test_current_and_normalize_app_version_truncation(self) -> None:
        long_ver = "  0.1.23-beta.123456789012345678901234567890  "
        self.assertEqual(dq.normalize_app_version(long_ver, max_len=32), "0.1.23-beta.12345678901234567890")
        self.assertEqual(dq.normalize_app_version(long_ver, max_len=24), "0.1.23-beta.123456789012")
        with patch.dict(os.environ, {"PI_OBSYC_APP_VERSION": long_ver}, clear=False):
            self.assertEqual(len(dq.current_app_version(max_len=32)), 32)
            self.assertEqual(len(dq.current_app_version(max_len=24)), 24)
        with patch.dict(os.environ, {"PI_OBSYC_APP_VERSION": "   "}, clear=False):
            self.assertEqual(dq.current_app_version(), "")
        env_without_ver = {k: v for k, v in os.environ.items() if k != "PI_OBSYC_APP_VERSION"}
        with patch.dict(os.environ, env_without_ver, clear=True):
            self.assertEqual(dq.current_app_version(), "")

    def test_json_schema_caps_and_once_flag_validation(self) -> None:
        with self.assertRaises(ValueError):
            dq.DailyQuotaStore(once_flag_key="foo")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            dq.DailyQuotaStore(once_flag_key="date")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            dq.DailyQuotaStore(once_flag_key="")  # type: ignore[arg-type]
        for bad_len in (0, -1):
            with self.subTest(bad_max_version_len=bad_len):
                with self.assertRaises(ValueError):
                    dq.DailyQuotaStore(max_version_len=bad_len)
                with self.assertRaises(ValueError):
                    dq.normalize_app_version("0.1.0", max_len=bad_len)
                with self.assertRaises(ValueError):
                    dq.current_app_version(max_len=bad_len)

        sample_store = dq.DailyQuotaStore(max_version_len=32)
        telemetry_store = dq.DailyQuotaStore(max_version_len=24, once_flag_key="env_sent")

        with tempfile.TemporaryDirectory() as td:
            sq = Path(td) / "coastal_sample_quota.json"
            tq = Path(td) / "telemetry_quota.json"

            with self.assertRaises(ValueError):
                sample_store.reserve(sq, version="0.1.0", limit=10, mark_once=True)

            # limit <= 0 must not create file
            self.assertIsNone(sample_store.reserve(sq, version="0.1.0", limit=0, today="2026-12-11"))
            self.assertIsNone(sample_store.reserve(sq, version="0.1.0", limit=-1, today="2026-12-11"))
            self.assertFalse(sq.exists())

            # 4 routine + 6 priority = full 10 capacity on shared counter
            cids = [sample_store.reserve(sq, version="0.1.0", limit=4, today="2026-12-11") for _ in range(4)]
            self.assertTrue(all(cid is not None and len(cid) == 12 for cid in cids))
            self.assertEqual(len(set(cids)), 1)
            self.assertIsNone(sample_store.reserve(sq, version="0.1.0", limit=4, today="2026-12-11"))

            for _ in range(6):
                self.assertEqual(sample_store.reserve(sq, version="0.1.0", limit=10, today="2026-12-11"), cids[0])
            self.assertIsNone(sample_store.reserve(sq, version="0.1.0", limit=10, today="2026-12-11"))

            saved_sq = json.loads(sq.read_text(encoding="utf-8"))
            self.assertEqual(set(saved_sq.keys()), {"date", "version", "count", "client_id"})
            self.assertEqual(saved_sq["count"], 10)

            # Telemetry 24 cap + env_sent once gate
            tcid = telemetry_store.reserve(tq, version="0.1.0", limit=24, mark_once=True, today="2026-12-11")
            self.assertIsNotNone(tcid)
            self.assertIsNone(
                telemetry_store.reserve(tq, version="0.1.0", limit=24, mark_once=True, today="2026-12-11")
            )
            for _ in range(23):
                self.assertEqual(
                    telemetry_store.reserve(tq, version="0.1.0", limit=24, today="2026-12-11"),
                    tcid,
                )
            self.assertIsNone(telemetry_store.reserve(tq, version="0.1.0", limit=24, today="2026-12-11"))

            saved_tq = json.loads(tq.read_text(encoding="utf-8"))
            self.assertEqual(set(saved_tq.keys()), {"date", "version", "count", "client_id", "env_sent"})
            self.assertEqual(saved_tq["count"], 24)
            self.assertIs(saved_tq["env_sent"], True)

    def test_day_rollover_version_bump_and_empty_version_preservation(self) -> None:
        store = dq.DailyQuotaStore(max_version_len=24, once_flag_key="env_sent")
        legacy_cid = "abcdef012345"

        with tempfile.TemporaryDirectory() as td:
            tq = Path(td) / "telemetry_quota.json"
            tq.write_text(
                json.dumps({"date": "2026-12-10", "version": "0.1.12", "count": 24, "env_sent": True, "client_id": legacy_cid}),
                encoding="utf-8",
            )
            # Day rollover resets count and env_sent while preserving client_id
            self.assertEqual(
                store.reserve(tq, version="0.1.12", limit=24, mark_once=True, today="2026-12-11"),
                legacy_cid,
            )
            # Empty version keeps same-day count and preserves stored version
            self.assertEqual(store.reserve(tq, version="", limit=24, today="2026-12-11"), legacy_cid)
            saved = json.loads(tq.read_text(encoding="utf-8"))
            self.assertEqual((saved["version"], saved["count"], saved["env_sent"]), ("0.1.12", 2, True))

            # Version bump resets count and env_sent while preserving client_id
            self.assertEqual(
                store.reserve(tq, version="0.1.13", limit=24, mark_once=True, today="2026-12-11"),
                legacy_cid,
            )
            saved2 = json.loads(tq.read_text(encoding="utf-8"))
            self.assertEqual((saved2["version"], saved2["count"], saved2["env_sent"]), ("0.1.13", 1, True))

            # Legacy file missing "version" key resets count and env_sent while preserving client_id
            tq_legacy = Path(td) / "legacy_no_version.json"
            tq_legacy.write_text(
                json.dumps({"date": "2026-12-11", "count": 5, "env_sent": True, "client_id": legacy_cid}),
                encoding="utf-8",
            )
            self.assertEqual(
                store.reserve(tq_legacy, version="0.1.13", limit=24, mark_once=True, today="2026-12-11"),
                legacy_cid,
            )
            saved_legacy = json.loads(tq_legacy.read_text(encoding="utf-8"))
            self.assertEqual(
                (saved_legacy["version"], saved_legacy["count"], saved_legacy["env_sent"]),
                ("0.1.13", 1, True),
            )

    def test_fallback_client_id_truthiness_and_lazy_read(self) -> None:
        store = dq.DailyQuotaStore(max_version_len=24, once_flag_key="env_sent")
        sample_cid = "0123456789ab"
        primary_cid = "fedcba987654"

        with tempfile.TemporaryDirectory() as td:
            sq = Path(td) / "coastal_sample_quota.json"
            sq.write_text(
                json.dumps({"date": "2026-12-11", "version": "0.1.0", "count": 1, "client_id": sample_cid}),
                encoding="utf-8",
            )

            # Missing primary file -> reuses sample_cid
            tq_missing = Path(td) / "missing.json"
            self.assertEqual(
                store.reserve(tq_missing, version="0.1.0", limit=24, today="2026-12-11", fallback_client_id_path=sq),
                sample_cid,
            )

            # Falsy client_id values -> reuse sample_cid (matching legacy `raw.get("client_id") or sample_client_id`)
            for idx, falsy_val in enumerate((None, "", 0, False, 0.0, [], {})):
                with self.subTest(falsy_val=falsy_val):
                    tq = Path(td) / f"falsy_{idx}.json"
                    tq.write_text(
                        json.dumps({"date": "2026-12-11", "version": "0.1.0", "count": 0, "client_id": falsy_val}),
                        encoding="utf-8",
                    )
                    self.assertEqual(
                        store.reserve(tq, version="0.1.0", limit=24, today="2026-12-11", fallback_client_id_path=sq),
                        sample_cid,
                    )

            # Truthy invalid client_id values (including whitespace) -> generate fresh random ID, not sample_cid
            for idx, invalid_truthy in enumerate(("   ", "\t", "zzz", "ABCDEF012345")):
                with self.subTest(invalid_truthy=invalid_truthy):
                    tq = Path(td) / f"invalid_{idx}.json"
                    tq.write_text(
                        json.dumps({"date": "2026-12-11", "version": "0.1.0", "count": 0, "client_id": invalid_truthy}),
                        encoding="utf-8",
                    )
                    got = store.reserve(tq, version="0.1.0", limit=24, today="2026-12-11", fallback_client_id_path=sq)
                    self.assertIsNotNone(got)
                    assert got is not None
                    self.assertEqual(len(got), 12)
                    self.assertNotEqual(got, sample_cid)

            # Fallback file missing / corrupt / non-dict / invalid client_id -> falls back to fresh 12-hex random ID
            fb_missing = Path(td) / "fb_missing.json"
            fb_corrupt = Path(td) / "fb_corrupt.json"
            fb_corrupt.write_text("{bad json", encoding="utf-8")
            fb_list = Path(td) / "fb_list.json"
            fb_list.write_text("[1, 2]", encoding="utf-8")
            fb_bad_cid = Path(td) / "fb_bad_cid.json"
            fb_bad_cid.write_text(json.dumps({"client_id": "NOT_HEX_ID!!"}), encoding="utf-8")
            for idx, fb_path in enumerate((fb_missing, fb_corrupt, fb_list, fb_bad_cid)):
                with self.subTest(fallback=fb_path.name):
                    tq_fb = Path(td) / f"tq_fb_{idx}.json"
                    got_fb = store.reserve(
                        tq_fb, version="0.1.0", limit=24, today="2026-12-11", fallback_client_id_path=fb_path
                    )
                    self.assertIsNotNone(got_fb)
                    assert got_fb is not None
                    self.assertEqual(len(got_fb), 12)
                    self.assertTrue(all(ch in "0123456789abcdef" for ch in got_fb))

            # Valid primary client_id -> does NOT read fallback file at all
            tq_valid = Path(td) / "valid.json"
            tq_valid.write_text(
                json.dumps({"date": "2026-12-11", "version": "0.1.0", "count": 0, "client_id": primary_cid}),
                encoding="utf-8",
            )
            with patch.object(dq, "read_valid_client_id", side_effect=AssertionError("fallback must not be read")):
                self.assertEqual(
                    store.reserve(tq_valid, version="0.1.0", limit=24, today="2026-12-11", fallback_client_id_path=sq),
                    primary_cid,
                )

    def test_malformed_json_and_write_failure_hardening(self) -> None:
        store = dq.DailyQuotaStore(max_version_len=24, once_flag_key="env_sent")
        valid_cid = "aabbccddeeff"
        sample_cid = "112233445566"

        with tempfile.TemporaryDirectory() as td:
            sq = Path(td) / "sample.json"
            sq.write_text(json.dumps({"client_id": sample_cid}), encoding="utf-8")

            # Corrupt JSON text & non-dict top-level -> recover cleanly using fallback
            for name, raw_text in (("corrupt.json", "{bad json"), ("list.json", "[1, 2, 3]")):
                p = Path(td) / name
                p.write_text(raw_text, encoding="utf-8")
                self.assertEqual(
                    store.reserve(p, version="0.1.0", limit=24, today="2026-12-11", fallback_client_id_path=sq),
                    sample_cid,
                )

            # Malformed count values (bool, negative, float, str) reset count to 0 without losing valid client_id
            for idx, bad_count in enumerate((True, -3, 1.9, "5", "bad")):
                with self.subTest(bad_count=bad_count):
                    p = Path(td) / f"bad_count_{idx}.json"
                    p.write_text(
                        json.dumps({"date": "2026-12-11", "version": "0.1.0", "count": bad_count, "client_id": valid_cid}),
                        encoding="utf-8",
                    )
                    self.assertEqual(store.reserve(p, version="0.1.0", limit=24, today="2026-12-11"), valid_cid)
                    self.assertEqual(json.loads(p.read_text(encoding="utf-8"))["count"], 1)

            # Combined edge case: invalid truthy client_id + malformed count -> fresh random ID + count reset to 1
            p_combo = Path(td) / "combo_invalid.json"
            p_combo.write_text(
                json.dumps({"date": "2026-12-11", "version": "0.1.0", "count": "bad", "client_id": "zzz"}),
                encoding="utf-8",
            )
            got_combo = store.reserve(p_combo, version="0.1.0", limit=24, today="2026-12-11", fallback_client_id_path=sq)
            self.assertIsNotNone(got_combo)
            assert got_combo is not None
            self.assertEqual(len(got_combo), 12)
            self.assertNotEqual(got_combo, sample_cid)
            self.assertEqual(json.loads(p_combo.read_text(encoding="utf-8"))["count"], 1)

            # Non-str version (1.0) treated as empty -> triggers version reset on non-empty cur_ver
            p_ver_type = Path(td) / "bad_version_type.json"
            p_ver_type.write_text(
                json.dumps({"date": "2026-12-11", "version": 1.0, "count": 5, "env_sent": True, "client_id": valid_cid}),
                encoding="utf-8",
            )
            self.assertEqual(
                store.reserve(p_ver_type, version="0.1.0", limit=24, mark_once=True, today="2026-12-11"),
                valid_cid,
            )
            saved_ver = json.loads(p_ver_type.read_text(encoding="utf-8"))
            self.assertEqual((saved_ver["version"], saved_ver["count"], saved_ver["env_sent"]), ("0.1.0", 1, True))

            # Non-boolean env_sent (1, "0") on same-day same-version treated as False -> mark_once succeeds & keeps count
            for idx, bad_env_sent in enumerate((1, "0")):
                with self.subTest(bad_env_sent=bad_env_sent):
                    p_env = Path(td) / f"env_nonbool_{idx}.json"
                    p_env.write_text(
                        json.dumps(
                            {
                                "date": "2026-12-11",
                                "version": "0.1.0",
                                "count": 2,
                                "env_sent": bad_env_sent,
                                "client_id": valid_cid,
                            }
                        ),
                        encoding="utf-8",
                    )
                    self.assertEqual(
                        store.reserve(p_env, version="0.1.0", limit=24, mark_once=True, today="2026-12-11"),
                        valid_cid,
                    )
                    saved_env = json.loads(p_env.read_text(encoding="utf-8"))
                    self.assertEqual((saved_env["count"], saved_env["env_sent"]), (3, True))

            # UTF-8 BOM is read cleanly
            p_bom = Path(td) / "bom.json"
            p_bom.write_bytes(
                b"\xef\xbb\xbf"
                + json.dumps({"date": "2026-12-11", "version": "0.1.0", "count": 3, "client_id": valid_cid}).encode("utf-8")
            )
            self.assertEqual(store.reserve(p_bom, version="0.1.0", limit=24, today="2026-12-11"), valid_cid)
            self.assertEqual(json.loads(p_bom.read_text(encoding="utf-8"))["count"], 4)

            # Write errors (both OSError and UnicodeEncodeError) return None silently
            p_err = Path(td) / "write_err.json"
            with patch.object(dq, "write_json", side_effect=OSError("disk full")):
                self.assertIsNone(store.reserve(p_err, version="0.1.0", limit=24, today="2026-12-11"))
            self.assertIsNone(store.reserve(p_err, version="1.0\ud800", limit=24, today="2026-12-11"))
            self.assertFalse(p_err.exists())

    def test_concurrent_reserve_enforces_exact_cap(self) -> None:
        store = dq.DailyQuotaStore(max_version_len=32)
        with tempfile.TemporaryDirectory() as td:
            qpath = Path(td) / "concurrent.json"
            with ThreadPoolExecutor(max_workers=16) as pool:
                results = list(
                    pool.map(
                        lambda _i: store.reserve(qpath, version="0.1.0", limit=5, today="2026-12-11"),
                        range(16),
                    )
                )
            ok = [r for r in results if r is not None]
            self.assertEqual(len(ok), 5)
            self.assertEqual(len(set(ok)), 1)
            self.assertEqual(json.loads(qpath.read_text(encoding="utf-8"))["count"], 5)


if __name__ == "__main__":
    unittest.main()
