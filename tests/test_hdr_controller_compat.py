"""Unit tests for Issue #50 HDR CustomController compatibility in Python agent."""
from __future__ import annotations

import ctypes
from types import SimpleNamespace
import unittest
from unittest import mock

from obsyc.agent.action import close_game as cg_mod
from obsyc.agent.action import start_game as sg_mod
from obsyc.agent import fishing_vision as fv_mod
from obsyc.agent.navigation.controller import ForegroundInput, is_win32_controller_info
from obsyc.agent.navigation.models import NavigationError


class TestHdrControllerInfoCompat(unittest.TestCase):
    """Verify `is_win32_controller_info` and all 3 agent call sites accept `custom` + valid `hwnd`."""

    def test_is_win32_controller_info_validation(self) -> None:
        self.assertTrue(is_win32_controller_info({"type": "win32", "hwnd": 123456}))
        self.assertTrue(
            is_win32_controller_info(
                {"type": "custom", "hwnd": 123456, "screencap_method": 8, "hdr_tonemap": True}
            )
        )
        # Reject invalid types, bool (subclass of int), zero, negative, non-int, overflow, non-dict.
        ptr_limit = 2 ** (ctypes.sizeof(ctypes.c_void_p) * 8)
        for bad in (
            None,
            "win32",
            {},
            {"type": "custom"},
            {"type": "custom", "hwnd": 0},
            {"type": "custom", "hwnd": -1},
            {"type": "custom", "hwnd": True},
            {"type": "custom", "hwnd": "123456"},
            {"type": "custom", "hwnd": ptr_limit},
            {"type": "win32", "hwnd": 0},
            {"type": "adb", "hwnd": 123456},
        ):
            with self.subTest(info=bad):
                self.assertFalse(is_win32_controller_info(bad))

    def test_foreground_input_accepts_custom_proxy_and_rejects_invalid_custom(self) -> None:
        fake_win32_enum = SimpleNamespace(Foreground=1, DXGI_DesktopDup=2)
        fake_dll = mock.MagicMock()
        fake_dll.IsWindow.return_value = 1

        def _fake_cls(_hwnd, buf, _n):
            buf.value = "UnityWndClass"
            return len(buf.value)

        def _fake_title(_hwnd, buf, _n):
            buf.value = "星布谷地"
            return len(buf.value)

        fake_dll.GetClassNameW.side_effect = _fake_cls
        fake_dll.GetWindowTextLengthW.return_value = len("星布谷地")
        fake_dll.GetWindowTextW.side_effect = _fake_title
        ctrl_ok = SimpleNamespace(
            info={"type": "custom", "hwnd": 987654, "screencap_method": 2, "hdr_tonemap": True}
        )
        with (
            mock.patch.object(ctypes, "WinDLL", return_value=fake_dll, create=True),
            mock.patch("obsyc.agent.navigation.controller.os", SimpleNamespace(name="nt")),
            mock.patch.dict(
                "sys.modules",
                {"obsyc.define": SimpleNamespace(ObsycWin32ScreencapMethodEnum=fake_win32_enum)},
            ),
        ):
            fi = ForegroundInput(ctrl_ok, lambda: False)
            self.assertEqual(fi.hwnd, 987654)
            self.assertTrue(fi.capture_requires_foreground)

            with self.assertRaises(NavigationError):
                ForegroundInput(SimpleNamespace(info={"type": "custom"}), lambda: False)
            with self.assertRaises(NavigationError):
                ForegroundInput(SimpleNamespace(info={"type": "custom", "hwnd": 0}), lambda: False)

    def test_start_game_is_hwnd_alive_handles_custom_proxy(self) -> None:
        fake_u32 = SimpleNamespace(IsWindow=mock.Mock(return_value=0))
        rt_custom = SimpleNamespace(
            controller=SimpleNamespace(info={"type": "custom", "hwnd": 4242, "hdr_tonemap": True})
        )
        rt_invalid = SimpleNamespace(controller=SimpleNamespace(info={"type": "custom"}))
        with (
            mock.patch.object(sg_mod, "os", SimpleNamespace(name="nt")),
            mock.patch.object(ctypes, "WinDLL", return_value=fake_u32, create=True),
        ):
            # CustomController with valid hwnd MUST query IsWindow (returns False when closed).
            self.assertFalse(sg_mod._is_hwnd_alive(rt_custom))
            fake_u32.IsWindow.assert_called_once_with(4242)
            # CustomController without valid hwnd keeps legacy fallback (True, skip IsWindow).
            fake_u32.IsWindow.reset_mock()
            self.assertTrue(sg_mod._is_hwnd_alive(rt_invalid))
            fake_u32.IsWindow.assert_not_called()

    # Keep pathlib on the host OS when the action wrapper resolves its profiling paths.
    @mock.patch.object(cg_mod, "os", SimpleNamespace(name="nt"))
    @mock.patch.object(cg_mod, "sys", SimpleNamespace(platform="win32"))
    def test_close_game_accepts_custom_proxy_and_skips_invalid_custom(self) -> None:
        action = cg_mod.CloseGameAction()
        argv = SimpleNamespace(node_name="Obsyc_CloseGame", custom_action_param="{}")

        logs_bad: list[str] = []
        rt_bad = SimpleNamespace(
            controller=SimpleNamespace(info={"type": "custom", "hwnd": 0}),
            log=logs_bad.append,
        )
        with mock.patch.object(cg_mod, "Runtime", return_value=rt_bad):
            self.assertTrue(action.run(SimpleNamespace(), argv))
        self.assertTrue(any("跳过关闭" in m for m in logs_bad))

        # Valid custom+hwnd enters Win32 IsWindow check instead of skipping early.
        fake_u32 = mock.MagicMock()
        fake_u32.IsWindow.return_value = 0
        fake_k32 = mock.MagicMock()
        logs_ok: list[str] = []
        rt_ok = SimpleNamespace(
            controller=SimpleNamespace(info={"type": "custom", "hwnd": 7788, "hdr_tonemap": True}),
            log=logs_ok.append,
        )
        with (
            mock.patch.object(cg_mod, "Runtime", return_value=rt_ok),
            mock.patch.object(
                ctypes,
                "WinDLL",
                side_effect=lambda name, **_kw: fake_u32 if name == "user32" else fake_k32,
                create=True,
            ),
        ):
            self.assertTrue(action.run(SimpleNamespace(), argv))
        fake_u32.IsWindow.assert_called_once_with(7788)


class TestHdrTonemapHeartbeatExemption(unittest.TestCase):
    """Verify `fishing_vision` disables the HDR red-blind heartbeat only when `hdr_tonemap` is True."""

    def test_is_hdr_tonemap_active_and_detect_windows_hdr_active(self) -> None:
        ctrl_on = SimpleNamespace(info={"type": "custom", "hwnd": 100, "hdr_tonemap": True})
        ctrl_off = SimpleNamespace(info={"type": "custom", "hwnd": 100, "hdr_tonemap": False})
        ctrl_missing = SimpleNamespace(info={"type": "win32", "hwnd": 100})
        ctrl_truthy_str = SimpleNamespace(info={"type": "custom", "hwnd": 100, "hdr_tonemap": "yes"})

        class _BrokenCtrl:
            @property
            def info(self):
                raise RuntimeError("disconnected")

        self.assertTrue(fv_mod.is_hdr_tonemap_active(ctrl_on))
        self.assertFalse(fv_mod.is_hdr_tonemap_active(ctrl_off))
        self.assertFalse(fv_mod.is_hdr_tonemap_active(ctrl_missing))
        self.assertFalse(fv_mod.is_hdr_tonemap_active(ctrl_truthy_str))
        self.assertFalse(fv_mod.is_hdr_tonemap_active(None))
        self.assertFalse(fv_mod.is_hdr_tonemap_active(_BrokenCtrl()))

        with mock.patch("obsyc.agent.coastal_samples._is_windows_hdr_enabled", return_value=True):
            # Active GPU tonemap exempts HDR heartbeat even when OS DisplayConfig reports HDR.
            self.assertFalse(fv_mod._detect_windows_hdr_active(ctrl_on))
            # Inactive / missing / None preserves legacy OS HDR heartbeat fallback.
            self.assertTrue(fv_mod._detect_windows_hdr_active(ctrl_off))
            self.assertTrue(fv_mod._detect_windows_hdr_active(ctrl_missing))
            self.assertTrue(fv_mod._detect_windows_hdr_active())

    def test_run_reel_loop_respects_hdr_tonemap_flag(self) -> None:
        import numpy as np

        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        vision = SimpleNamespace(
            tool_tab_ready=False,
            rod_action_ready=False,
            detect_red_line=lambda _f, **_kw: None,
        )

        def _run_with_info(info: dict) -> list[bool]:
            now = {"t": 0.0}
            holds: list[bool] = []
            adapter = SimpleNamespace(
                controller=SimpleNamespace(info=info),
                buttons=set(),
                window_alive=lambda: True,
                foreground=lambda: True,
                capturable=lambda: True,
                mouse_down=lambda _b: holds.append(True),
                release_mouse=lambda _b: holds.append(False),
            )

            def _sleep(dt: float) -> bool:
                now["t"] += dt
                return now["t"] < 1.8

            with (
                mock.patch("obsyc.agent.coastal_samples._is_windows_hdr_enabled", return_value=True),
                mock.patch.object(fv_mod, "set_left_hold", side_effect=lambda _a, h, **_k: holds.append(h) or True),
            ):
                fv_mod.run_reel_loop(
                    adapter,
                    vision,
                    capture_frame=lambda: dummy_frame,
                    sleep_fn=_sleep,
                    is_stopped=lambda: now["t"] >= 1.8,
                    now_fn=lambda: now["t"],
                    reel_timeout=1.8,
                    initial_lift_s=0.1,
                    heartbeat_hold_s=0.25,
                    heartbeat_release_s=0.04,
                )
            return holds

        holds_tonemapped = _run_with_info({"type": "custom", "hwnd": 1, "hdr_tonemap": True})
        holds_raw_hdr = _run_with_info({"type": "custom", "hwnd": 1, "hdr_tonemap": False})
        # Under active tonemap, no mid-reel heartbeat releases occur (only final release on exit).
        self.assertEqual(holds_tonemapped.count(False), 1)
        # Without tonemap on an HDR display, heartbeat periodically releases LMB.
        self.assertGreaterEqual(holds_raw_hdr.count(False), 3)

    def test_detect_windows_hdr_active_three_tier_priority(self) -> None:
        # 1. hdr_tonemap=True -> always False even when hdr_monitor_active=True
        ctrl_tm = SimpleNamespace(
            info={"type": "custom", "hwnd": 1, "hdr_tonemap": True, "hdr_monitor_active": True}
        )
        # 2. hdr_tonemap=False + bool hdr_monitor_active -> trust per-monitor state without OS fallback
        ctrl_sdr_mon = SimpleNamespace(
            info={"type": "custom", "hwnd": 1, "hdr_tonemap": False, "hdr_monitor_active": False}
        )
        ctrl_hdr_mon = SimpleNamespace(
            info={"type": "custom", "hwnd": 1, "hdr_tonemap": False, "hdr_monitor_active": True}
        )
        # Non-bool hdr_monitor_active must be ignored and fall through to legacy OS probe
        ctrl_bad_mon = SimpleNamespace(
            info={"type": "custom", "hwnd": 1, "hdr_tonemap": False, "hdr_monitor_active": 0}
        )
        with mock.patch("obsyc.agent.coastal_samples._is_windows_hdr_enabled", return_value=True) as os_hdr:
            self.assertFalse(fv_mod._detect_windows_hdr_active(ctrl_tm))
            self.assertFalse(fv_mod._detect_windows_hdr_active(ctrl_sdr_mon))
            os_hdr.assert_not_called()

            self.assertTrue(fv_mod._detect_windows_hdr_active(ctrl_bad_mon))
            os_hdr.assert_called_once()

        with mock.patch("obsyc.agent.coastal_samples._is_windows_hdr_enabled", return_value=False) as os_hdr:
            self.assertTrue(fv_mod._detect_windows_hdr_active(ctrl_hdr_mon))
            os_hdr.assert_not_called()

    def test_run_reel_loop_passes_adapter_controller_for_dual_monitor_and_acm(self) -> None:
        import numpy as np

        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        vision = SimpleNamespace(
            tool_tab_ready=False,
            rod_action_ready=False,
            detect_red_line=lambda _f, **_kw: None,
        )
        ctrl = SimpleNamespace(
            info={
                "type": "custom",
                "hwnd": 1,
                "hdr_tonemap": False,
                "hdr_monitor_active": False,
                "hdr_acm_only": True,
            }
        )
        now = {"t": 0.0}
        holds: list[bool] = []
        adapter = SimpleNamespace(
            controller=ctrl,
            buttons=set(),
            window_alive=lambda: True,
            foreground=lambda: True,
            capturable=lambda: True,
            mouse_down=lambda _b: holds.append(True),
            release_mouse=lambda _b: holds.append(False),
        )

        def _sleep(dt: float) -> bool:
            now["t"] += dt
            return now["t"] < 1.8

        with (
            mock.patch("obsyc.agent.coastal_samples._is_windows_hdr_enabled", return_value=True) as os_hdr,
            mock.patch.object(
                fv_mod, "_detect_windows_hdr_active", wraps=fv_mod._detect_windows_hdr_active
            ) as spy_detect,
            mock.patch.object(fv_mod, "set_left_hold", side_effect=lambda _a, h, **_k: holds.append(h) or True),
        ):
            fv_mod.run_reel_loop(
                adapter,
                vision,
                capture_frame=lambda: dummy_frame,
                sleep_fn=_sleep,
                is_stopped=lambda: now["t"] >= 1.8,
                now_fn=lambda: now["t"],
                reel_timeout=1.8,
                initial_lift_s=0.1,
                heartbeat_hold_s=0.25,
                heartbeat_release_s=0.04,
            )
        spy_detect.assert_called_once_with(ctrl)
        os_hdr.assert_not_called()
        # Game on SDR/ACM monitor (while secondary display has HDR): no mid-reel heartbeat releases.
        self.assertEqual(holds.count(False), 1)


class TestHdrTelemetryMetadata(unittest.TestCase):
    """Verify `coastal_samples` records per-monitor `hdr` and `hdr_tonemap` when controller is passed."""

    def test_collect_environment_metadata_per_monitor_and_fallback(self) -> None:
        from obsyc.agent import coastal_samples as cs_mod

        ctrl_dual_sdr = SimpleNamespace(
            info={"type": "custom", "hwnd": 1, "hdr_monitor_active": False, "hdr_tonemap": False}
        )
        ctrl_tonemap = SimpleNamespace(
            info={"type": "custom", "hwnd": 1, "hdr_monitor_active": True, "hdr_tonemap": True}
        )
        ctrl_legacy = SimpleNamespace(info={"type": "win32", "hwnd": 1})

        with (
            mock.patch.object(cs_mod, "_read_game_graphics_settings", return_value={"preset": 2}),
            mock.patch.object(cs_mod, "_is_windows_hdr_enabled", return_value=True) as os_hdr,
        ):
            env_sdr = cs_mod.collect_environment_metadata(ctrl_dual_sdr)
            self.assertEqual(env_sdr, {"gfx": {"preset": 2}, "hdr": False, "hdr_tonemap": False})
            env_tm = cs_mod.collect_environment_metadata(controller=ctrl_tonemap)
            self.assertEqual(env_tm, {"gfx": {"preset": 2}, "hdr": True, "hdr_tonemap": True})
            os_hdr.assert_not_called()

            # Native/None controller falls back to OS DisplayConfig without adding hdr_tonemap.
            env_legacy = cs_mod.collect_environment_metadata(ctrl_legacy)
            self.assertEqual(env_legacy, {"gfx": {"preset": 2}, "hdr": True})
            env_none = cs_mod.collect_environment_metadata()
            self.assertEqual(env_none, {"gfx": {"preset": 2}, "hdr": True})
            self.assertEqual(os_hdr.call_count, 2)

    def test_sample_collector_propagates_and_refreshes_hdr_metadata(self) -> None:
        from pathlib import Path
        import tempfile
        import numpy as np
        from obsyc.agent import coastal_samples as cs_mod

        ctrl = SimpleNamespace(
            info={"type": "custom", "hwnd": 1, "hdr_monitor_active": False, "hdr_tonemap": False}
        )
        captured_envs: list[dict] = []

        class _ImmediateThread:
            def __init__(self, target, args, **_kw):
                self._target = target
                self._args = args

            def start(self):
                captured_envs.append(dict(self._args[7]))

        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(
                "os.environ",
                {
                    "PI_OBSYC_COASTAL_SAMPLES": "1",
                    "PI_OBSYC_DEV_MODE": "0",
                    "PI_OBSYC_COASTAL_UPLOAD_URL": "https://example.invalid/upload",
                    "PI_OBSYC_APP_VERSION": "0.1.0",
                },
                clear=False,
            ),
            mock.patch.object(cs_mod, "_read_game_graphics_settings", return_value=None),
            mock.patch.object(cs_mod, "_is_windows_hdr_enabled", return_value=True) as os_hdr,
            mock.patch.object(cs_mod.threading, "Thread", _ImmediateThread),
        ):
            collector = cs_mod.CoastalSampleCollector(
                mode="coastal", quota_path=Path(td) / "q.json", controller=ctrl
            )
            self.assertTrue(collector.submit(frame, "startup_ocean"))
            # Simulate dragging window onto HDR monitor with tonemap active.
            ctrl.info = {"type": "custom", "hwnd": 1, "hdr_monitor_active": True, "hdr_tonemap": True}
            self.assertTrue(collector.submit(frame, "gold_fish"))
            os_hdr.assert_not_called()

        self.assertEqual(
            captured_envs,
            [
                {"hdr": False, "hdr_tonemap": False},
                {"hdr": True, "hdr_tonemap": True},
            ],
        )

    def test_upload_masked_frame_embeds_hdr_tonemap(self) -> None:
        import numpy as np
        from obsyc.agent import coastal_samples as cs_mod

        embedded: list[dict] = []
        frame = np.full((180, 320, 3), 120, dtype=np.uint8)
        with (
            mock.patch.object(cs_mod, "diagnostic_image", return_value=(frame, [[0, 0, 10, 10]])),
            mock.patch.object(cs_mod.cv2, "imencode", return_value=(True, np.array([1, 2, 3], dtype=np.uint8))),
            mock.patch.object(
                cs_mod,
                "embed_sample_metadata",
                side_effect=lambda raw, meta: embedded.append(meta) or b"",
            ),
        ):
            cs_mod._upload_masked_frame(
                "https://example.invalid/u",
                frame,
                "startup_ocean",
                "day",
                "0.1.0",
                "abc123def456",
                env_cache={"hdr": True, "hdr_tonemap": True},
            )
        self.assertEqual(len(embedded), 1)
        self.assertIs(embedded[0]["env"]["hdr"], True)
        self.assertIs(embedded[0]["env"]["hdr_tonemap"], True)


if __name__ == "__main__":
    unittest.main()
