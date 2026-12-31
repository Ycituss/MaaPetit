"""Offline unit tests for online redeem-code catalog, expiry, caching, and UID-scoped multi-account tracking."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from obsyc.agent.action import claim_tasks
from obsyc.agent.daily.clock import SERVER_TIMEZONE, get_daily_progress
from obsyc.agent import account_state, claim_assist, redeem_codes


class TestRedeemCatalogAndExpiry(unittest.TestCase):
    def test_parse_catalog_supports_api_objects_and_legacy_strings(self) -> None:
        api_payload = {
            "author": "MortalCat",
            "codes": [
                {
                    "code": "XBGD1204",
                    "reward": "奇物海哨*10",
                    "all_rewards": "",
                    "expires_at": "2027-01-03 10:00",
                },
                {
                    "code": "XBGD1204",
                    "reward": "duplicate",
                    "all_rewards": "",
                    "expires_at": "",
                },
                {
                    "code": "XBGD666",
                    "reward": "碎钱*50 木材*3",
                    "all_rewards": "",
                    "expires_at": "",
                },
            ],
        }
        author, entries = redeem_codes.parse_catalog_payload(api_payload)
        self.assertEqual(author, "MortalCat")
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].code, "XBGD1204")
        self.assertEqual(entries[0].reward, "奇物海哨*10")
        self.assertEqual(entries[0].expires_at, "2027-01-03 10:00")

        _, legacy_entries = redeem_codes.parse_catalog_payload({"codes": ["CODE1", "CODE2", "CODE1"]})
        self.assertEqual([e.code for e in legacy_entries], ["CODE1", "CODE2"])

    def test_is_code_expired_uses_utc8_server_clock(self) -> None:
        entry = redeem_codes.RedeemCodeEntry(code="XBGD1204", expires_at="2027-01-03 10:00")
        before = datetime(2027, 1, 3, 9, 59, 59, tzinfo=SERVER_TIMEZONE)
        after = datetime(2027, 1, 3, 10, 0, 1, tzinfo=SERVER_TIMEZONE)
        self.assertFalse(redeem_codes.is_code_expired(entry, now=before))
        self.assertTrue(redeem_codes.is_code_expired(entry, now=after))

        permanent = redeem_codes.RedeemCodeEntry(code="XBGD666", expires_at="")
        self.assertFalse(redeem_codes.is_code_expired(permanent, now=after))

    def test_load_active_redeem_codes_prefers_remote_and_falls_back_to_cache_and_builtin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            builtin_path = root / "resource" / "data" / "redeem_codes.json"
            builtin_path.parent.mkdir(parents=True, exist_ok=True)
            builtin_path.write_text(
                json.dumps(
                    {
                        "author": "MortalCat",
                        "codes": [
                            {"code": "BUILTIN1", "reward": "测试", "expires_at": ""},
                            {"code": "EXPIRED1", "reward": "过期", "expires_at": "2025-01-01 00:00"},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            now = datetime(2026, 12, 11, 22, 0, 0, tzinfo=SERVER_TIMEZONE)
            # 1. Remote unavailable, no cache -> falls back to bundled JSON & filters expired codes.
            with patch.object(redeem_codes, "fetch_remote_redeem_catalog", return_value=None):
                codes, catalog, expired_count = redeem_codes.load_active_redeem_codes(
                    allow_remote=True,
                    now=now,
                    root=root,
                )
            self.assertEqual(catalog.source, "builtin")
            self.assertEqual(codes, ["BUILTIN1"])
            self.assertEqual(expired_count, 1)

            # 2. Cached catalog takes precedence over builtin when remote fails.
            cache_path = redeem_codes.redeem_cache_path(root)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "author": "MortalCat",
                        "fetched_at": "2026-12-11T21:00:00+08:00",
                        "codes": [
                            {"code": "CACHED1", "reward": "奇物海哨*5", "expires_at": "2027-01-05 23:59"},
                            {"code": "CACHED_OLD", "reward": "过期", "expires_at": "2026-01-01 00:00"},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with patch.object(redeem_codes, "fetch_remote_redeem_catalog", return_value=None):
                codes, catalog, expired_count = redeem_codes.load_active_redeem_codes(
                    allow_remote=True,
                    now=now,
                    root=root,
                )
            self.assertEqual(catalog.source, "cache")
            self.assertEqual(codes, ["CACHED1"])
            self.assertEqual(expired_count, 1)

    def test_redeem_cache_path_respects_data_directory_and_custom_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fake_app_root = base / "readonly_app"
            custom_data_dir = base / "custom_data"
            fake_app_root.mkdir(parents=True)

            payload_bytes = json.dumps(
                {
                    "author": "MortalCat",
                    "codes": [
                        {"code": "REMOTE_DATA_DIR", "reward": "测试奖励", "expires_at": ""},
                    ],
                },
                ensure_ascii=False,
            ).encode("utf-8")

            class _FakeResponse:
                status = 200

                def __enter__(self) -> _FakeResponse:
                    return self

                def __exit__(self, *_a: object) -> bool:
                    return False

                def read(self, _n: int = -1) -> bytes:
                    return payload_bytes

            with (
                patch.dict(os.environ, {"OBSYC_DATA_DIR": str(custom_data_dir)}),
                patch.object(redeem_codes, "app_root", return_value=fake_app_root),
                patch.object(redeem_codes.urllib.request, "urlopen", return_value=_FakeResponse()),
            ):
                self.assertEqual(
                    redeem_codes.redeem_cache_path(),
                    custom_data_dir / "config" / "redeem_codes_cache.json",
                )
                self.assertEqual(
                    redeem_codes.builtin_redeem_codes_path(),
                    fake_app_root / "resource" / "data" / "redeem_codes.json",
                )
                remote = redeem_codes.fetch_remote_redeem_catalog()
                self.assertIsNotNone(remote)
                assert remote is not None
                self.assertEqual([e.code for e in remote.codes], ["REMOTE_DATA_DIR"])
                self.assertTrue((custom_data_dir / "config" / "redeem_codes_cache.json").is_file())
                self.assertFalse((fake_app_root / "config" / "redeem_codes_cache.json").exists())

                cached = redeem_codes.load_cached_redeem_catalog()
                self.assertIsNotNone(cached)
                assert cached is not None
                self.assertEqual(cached.source, "cache")
                self.assertEqual([e.code for e in cached.codes], ["REMOTE_DATA_DIR"])

    def test_redeem_cache_path_uses_application_support_inside_macos_app_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            explicit_root = Path(tmp) / "explicit"
            bundle_root = Path(tmp) / "Applications" / "Obsyc.app" / "Contents" / "Resources"
            with (
                patch.dict(os.environ, {"OBSYC_DATA_DIR": ""}, clear=False),
                patch.object(redeem_codes, "app_root", return_value=bundle_root),
                patch("obsyc.agent.runtime_paths.Path.home", return_value=fake_home),
            ):
                os.environ.pop("OBSYC_DATA_DIR", None)
                self.assertEqual(
                    redeem_codes.redeem_cache_path(),
                    fake_home / "Library/Application Support/MXU" / "config" / "redeem_codes_cache.json",
                )
                self.assertEqual(
                    redeem_codes.redeem_cache_path(explicit_root),
                    explicit_root / "config" / "redeem_codes_cache.json",
                )


class TestRedeemMultiAccountIsolation(unittest.TestCase):
    def test_migrating_codes_keeps_daily_and_footprints_progress(self) -> None:
        day = "2026-12-07"
        uid = "100000001"
        key = f"CN:{uid}"
        original = {
            "current_uid": uid,
            "accounts": {
                uid: {
                    "redeemed_codes": ["OLD"],
                    "daily_progress": {day: {"mail": {"status": "done"}, "shop": {"status": "failed"}}},
                    "fishing_footprints_scheduled_claim": {day: {"status": "done"}},
                },
                key: {"daily_progress": {day: {"shop": {"status": "done"}}}},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = account_state.account_state_path(root)
            path.parent.mkdir(parents=True)
            for action in ("activate", "record"):
                with self.subTest(action=action), patch.object(account_state, "STATE_PATH", path):
                    path.write_text(json.dumps(original), encoding="utf-8")
                    if action == "activate":
                        redeem_codes.set_active_account_key(key, root=root)
                    else:
                        redeem_codes.record_redeem_code_outcome("NEW", account_key=key, root=root)
                    self.assertEqual(
                        get_daily_progress(day), {"mail": {"status": "done"}, "shop": {"status": "done"}},
                    )
                    self.assertTrue(claim_assist.is_scheduled_footprints_claimed_today(day_key=day, root=root))
                    expected = {"OLD"} if action == "activate" else {"OLD", "NEW"}
                    self.assertEqual(redeem_codes.load_done_redeem_codes(root=root), expected)

    def test_redeemed_records_are_isolated_per_uid_and_merge_bare_digit_legacy_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_path = root / "config" / "account_state.json"
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(
                json.dumps(
                    {
                        "current_uid": "100000001",
                        "accounts": {
                            "100000001": {"redeemed_codes": ["LEGACY_A"]},
                            "default": {"redeemed_codes": ["DEFAULT_ONLY"]},
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            self.assertEqual(
                redeem_codes.load_done_redeem_codes("CN:100000001", root=root),
                {"LEGACY_A"},
            )
            self.assertEqual(
                redeem_codes.load_done_redeem_codes("CN:200000002", root=root),
                set(),
            )

            redeem_codes.record_redeem_code_outcome(
                "XBGD1204",
                account_key="CN:200000002",
                status="redeemed",
                message="兑换成功",
                root=root,
            )
            self.assertEqual(
                redeem_codes.load_done_redeem_codes("CN:200000002", root=root),
                {"XBGD1204"},
            )
            self.assertEqual(
                redeem_codes.load_done_redeem_codes("CN:100000001", root=root),
                {"LEGACY_A"},
            )
            self.assertEqual(
                redeem_codes.load_done_redeem_codes("default", root=root),
                {"DEFAULT_ONLY"},
            )

            # Recording on CN:100000001 migrates bare "100000001" into "CN:100000001".
            redeem_codes.record_redeem_code_outcome(
                "XBGD666",
                account_key="CN:100000001",
                status="invalid",
                message="兑换码已过期",
                root=root,
            )
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertNotIn("100000001", saved["accounts"])
            self.assertEqual(saved["current_uid"], "CN:100000001")
            self.assertIn("LEGACY_A", saved["accounts"]["CN:100000001"]["redeemed_codes"])
            self.assertIn("XBGD666", saved["accounts"]["CN:100000001"]["redeemed_codes"])
            self.assertEqual(
                saved["accounts"]["CN:100000001"]["redeemed_records"]["XBGD666"]["status"],
                "invalid",
            )

    def test_classify_redeem_message_distinguishes_redeemed_invalid_and_transient(self) -> None:
        self.assertEqual(redeem_codes.classify_redeem_message("兑换成功，奖励已发送至邮箱"), "redeemed")
        self.assertEqual(redeem_codes.classify_redeem_message("该兑换码已被使用"), "redeemed")
        self.assertEqual(redeem_codes.classify_redeem_message("兑换码已过期"), "invalid")
        self.assertEqual(redeem_codes.classify_redeem_message("兑换码不存在"), "invalid")
        self.assertEqual(redeem_codes.classify_redeem_message("操作过于频繁，请稍后再试"), "transient")
        self.assertEqual(redeem_codes.classify_redeem_message("兑换功能尚未开启"), "transient")

    def test_redeem_action_detects_uid_and_isolates_accounts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Pre-populate account A as already redeemed for CODE_A.
            redeem_codes.record_redeem_code_outcome(
                "CODE_A",
                account_key="CN:111111111",
                status="redeemed",
                message="兑换成功",
                root=root,
            )
            # Switch active_uid to account A, then run RedeemCodesAction while game shows account B.
            submitted: list[str] = []

            class _FakeController:
                def post_input_text(self, text: str) -> SimpleNamespace:
                    submitted.append(text)
                    return SimpleNamespace(wait=lambda: None)

            class _FakeRuntime:
                stopped = False

                def __init__(self, *_a: object, **_kw: object) -> None:
                    self.controller = _FakeController()

                def capture(self) -> np.ndarray:
                    return np.zeros((720, 1280, 3), dtype=np.uint8)

                def find_text(self, patterns: object, **_kw: object) -> SimpleNamespace | None:
                    return SimpleNamespace(text="请输入兑换码", box=(500, 200, 100, 30))

                def click(self, *_a: object, **_kw: object) -> bool:
                    return True

                def click_text(self, *_a: object, **_kw: object) -> None:
                    return None

                def wait_for_text(self, *_a: object, **_kw: object) -> SimpleNamespace:
                    return SimpleNamespace(text="请输入兑换码", box=(500, 200, 100, 30))

                def ocr(self, *, roi: object = None, **_kw: object) -> list[SimpleNamespace]:
                    if roi == claim_tasks.REDEEM_RESULT_TEXT_ROI:
                        return [SimpleNamespace(text="兑换成功", score=0.99, box=(450, 280, 100, 30))]
                    return [SimpleNamespace(text="UID: 222222222", score=0.99, box=(1050, 690, 180, 25))]

                def sleep(self, _s: float) -> None:
                    pass

                def log(self, _msg: str, **_kw: object) -> None:
                    pass

            argv = SimpleNamespace(
                custom_action_param="{}",
                node_name="obsyc.redeem_codes",
                task_detail=SimpleNamespace(task_id=1),
            )
            with (
                patch.object(claim_tasks, "Runtime", _FakeRuntime),
                patch.object(claim_tasks, "_load_builtin_redeem_codes", return_value=["CODE_A"]),
                patch.object(
                    claim_tasks,
                    "_load_done_redeem_codes",
                    side_effect=lambda account_key=None: redeem_codes.load_done_redeem_codes(
                        account_key=account_key, root=root
                    ),
                ),
                patch.object(
                    claim_tasks,
                    "_mark_redeem_code_done",
                    side_effect=lambda code, **kw: redeem_codes.record_redeem_code_outcome(
                        code,
                        account_key=kw.get("account_key"),
                        status="invalid" if kw.get("status") == "invalid" else "redeemed",
                        message=str(kw.get("message") or ""),
                        root=root,
                    ),
                ),
                patch.object(
                    claim_tasks,
                    "set_active_account_key",
                    side_effect=lambda key: redeem_codes.set_active_account_key(key, root=root),
                ),
                patch.object(claim_tasks, "_set_clipboard_text", return_value=False),
                patch.object(claim_tasks, "_get_clipboard_text", return_value=None),
                patch.object(claim_tasks, "_wait_redeem_submit_ready", return_value=True),
                patch.object(claim_tasks, "_finish_phone_subpage", return_value=True),
            ):
                ok = claim_tasks.RedeemCodesAction().run(object(), argv)

            self.assertTrue(ok)
            # Account B was NOT blocked by Account A's history and redeemed CODE_A independently.
            self.assertEqual(submitted, ["CODE_A"])
            self.assertEqual(
                redeem_codes.load_done_redeem_codes("CN:222222222", root=root),
                {"CODE_A"},
            )


if __name__ == "__main__":
    unittest.main()
