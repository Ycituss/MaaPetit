"""macOS host provider abstraction, MacGacha lifecycle, and provider extension tests."""
from __future__ import annotations

import json
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from obsyc.agent.mac import host, macgacha, window
from obsyc.agent.mac.host import MacGameHost, register_provider, resolve_host
from obsyc.agent.mac.macgacha import MacGachaHost


class TestMacGachaHost(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

        self.app = self.root / "MacGacha Test.app"
        binary = self.app / "Contents/MacOS/MacGacha"
        binary.parent.mkdir(parents=True)
        binary.touch()

        self.data_dir = self.root / "MacGacha Data"
        self.install_path = self.root / "Games/星布谷地"
        self.install_path.mkdir(parents=True)
        self._write_record("petit-planet-cn", self.install_path)

        self.host = MacGachaHost.resolve({
            "app": str(self.app),
            "data_dir": str(self.data_dir),
            "game_id": "",
        })

    def _write_record(self, game_id: str, install_dir: Path, executable: str = "PetitPlanet.exe"):
        folder = self.data_dir / "Games" / game_id
        folder.mkdir(parents=True, exist_ok=True)
        record = {
            "executable": executable,
            "installPath": install_dir.as_uri() + "/",
        }
        (folder / "record.json").write_text(json.dumps(record), encoding="utf-8")

    def test_auto_detects_unique_petit_planet_record_and_decodes_uri(self):
        self.assertEqual(self.host.game_id, "petit-planet-cn")
        self.assertEqual(self.host.install_path, self.install_path)
        self.assertEqual(self.host.play_url, "macgacha://play/petit-planet-cn")
        self.assertFalse(self.host.supports_launcher_ui)

    def test_rejects_ambiguous_editions_until_game_id_specified(self):
        global_dir = self.root / "Games/Petit Planet"
        global_dir.mkdir(parents=True)
        self._write_record("petit-planet-global", global_dir)

        with self.assertRaises(ValueError):
            MacGachaHost.resolve({"app": str(self.app), "data_dir": str(self.data_dir)})

        selected = MacGachaHost.resolve({
            "app": str(self.app),
            "data_dir": str(self.data_dir),
            "game_id": "petit-planet-global",
        })
        self.assertEqual(selected.game_id, "petit-planet-global")
        self.assertEqual(selected.install_path, global_dir)

    def test_rejects_invalid_game_id_and_traversal(self):
        for bad_id in ("../other", "petit planet", "petit?a=1", "a/b"):
            with self.assertRaises(ValueError):
                MacGachaHost.resolve({
                    "app": str(self.app),
                    "data_dir": str(self.data_dir),
                    "game_id": bad_id,
                })

    def test_resolve_program_and_launch_without_shell(self):
        shortcut = self.root / "Petit Planet.app"
        (shortcut / "Contents").mkdir(parents=True)
        (shortcut / "Contents/Info.plist").write_text("<plist/>", encoding="utf-8")

        self.assertIsNone(self.host.resolve_program(""))
        self.assertEqual(self.host.resolve_program("macgacha://play/petit-planet-cn"),
                         "macgacha://play/petit-planet-cn")
        self.assertEqual(self.host.resolve_program(str(shortcut)), shortcut)

        for invalid in ("macgacha://play/../bad", str(self.root / "random.sh")):
            with self.assertRaises(ValueError):
                self.host.resolve_program(invalid)

        with mock.patch.object(macgacha.subprocess, "Popen") as popen:
            self.host.launch_game()
            self.assertEqual(popen.call_args.args[0],
                             ["/usr/bin/open", "-a", str(self.app), "macgacha://play/petit-planet-cn"])
            self.assertNotIn("shell", popen.call_args.kwargs)

            self.host.launch_game(shortcut)
            self.assertEqual(popen.call_args.args[0], ["/usr/bin/open", "-a", str(shortcut)])

    def test_pid_ownership_enforces_exact_scope_and_protects_launcher_and_wineserver(self):
        with mock.patch.object(macgacha, "_process_command_name", return_value="wine64-preloader"):
            with mock.patch.object(macgacha.subprocess, "run",
                                   return_value=SimpleNamespace(stdout=f"p7\nn{self.install_path}/PetitPlanet.exe\n")):
                self.assertTrue(self.host.owns_pid(7))
            with mock.patch.object(macgacha.subprocess, "run",
                                   return_value=SimpleNamespace(stdout=f"p7\nn{self.data_dir}/Prefixes/p1/drive_c/game\n")):
                self.assertTrue(self.host.owns_pid(7))
            with mock.patch.object(macgacha.subprocess, "run",
                                   return_value=SimpleNamespace(stdout=f"p7\nn{self.data_dir}-other/drive_c/game\n")):
                self.assertFalse(self.host.owns_pid(7))
            with mock.patch.object(macgacha.subprocess, "run",
                                   return_value=SimpleNamespace(stdout=f"p7\nn{self.app}/Contents/MacOS/MacGacha\nn{self.data_dir}/Logs/macgacha.log\n")):
                self.assertFalse(self.host.owns_pid(7))

        for protected in ("macgacha", "wineserver"):
            with mock.patch.object(macgacha, "_process_command_name", return_value=protected):
                self.assertFalse(self.host.owns_pid(7))

    def test_game_window_filters_title_and_rejects_ambiguity(self):
        game = {"kCGWindowNumber": 42, "kCGWindowOwnerPID": 7, "kCGWindowName": "星布谷地", "kCGWindowLayer": 0}
        other = dict(game, kCGWindowNumber=43, kCGWindowOwnerPID=8)
        with mock.patch.object(window, "all_windows", return_value=[game, other]), \
             mock.patch.object(MacGachaHost, "owns_pid", side_effect=lambda pid: pid == 7):
            self.assertEqual(self.host.game_window(), (42, "MacOS"))
        with mock.patch.object(window, "all_windows", return_value=[game, other]), \
             mock.patch.object(MacGachaHost, "owns_pid", return_value=True):
            with self.assertRaises(RuntimeError):
                self.host.game_window()
        fullscreen = dict(game, kCGWindowLayer=26)
        with mock.patch.object(window, "all_windows", return_value=[fullscreen]), \
             mock.patch.object(MacGachaHost, "owns_pid", side_effect=lambda pid: pid == 7):
            self.assertEqual(self.host.game_window(), (42, "MacOS"))

    def test_close_rejects_wrong_owner_or_title_and_honors_stop(self):
        for title, owned in (("星布谷地", False), ("MacGacha", True)):
            identity = {"kCGWindowName": title, "kCGWindowOwnerPID": 7}
            with mock.patch.object(window, "window_info", return_value=identity), \
                 mock.patch.object(MacGachaHost, "owns_pid", return_value=owned), \
                 mock.patch.object(window, "close_window") as ax_close, \
                 mock.patch.object(macgacha.os, "kill") as kill:
                with self.assertRaises(RuntimeError):
                    self.host.close(42, force=True)
                ax_close.assert_not_called()
                kill.assert_not_called()

        identity = {"kCGWindowName": "星布谷地", "kCGWindowOwnerPID": 7}
        with mock.patch.object(window, "window_info", return_value=identity), \
             mock.patch.object(MacGachaHost, "owns_pid", return_value=True), \
             mock.patch.object(window, "close_window") as ax_close:
            with self.assertRaises(RuntimeError):
                self.host.close(42, stopped=lambda: True)
            ax_close.assert_not_called()

    def test_close_prefers_ax_close_then_falls_back_to_signals(self):
        identity = {"kCGWindowName": "星布谷地", "kCGWindowOwnerPID": 7}
        # Clean AXCloseButton exit never sends signals.
        with mock.patch.object(window, "window_info", side_effect=[identity, None]), \
             mock.patch.object(MacGachaHost, "owns_pid", return_value=True), \
             mock.patch.object(window, "close_window", return_value=True) as ax_close, \
             mock.patch.object(macgacha.os, "kill") as kill:
            self.assertTrue(self.host.close(42, force=True, graceful_wait=0.2))
            ax_close.assert_called_once_with(42)
            kill.assert_not_called()

        # When AXCloseButton fails and window stays open past graceful_wait, SIGTERM then SIGKILL on force=True.
        clock = iter([0.0, 0.1, 0.3, 0.3, 0.4, 0.5])
        states = [identity, identity, identity, identity, None]
        with mock.patch.object(window, "window_info", side_effect=states), \
             mock.patch.object(MacGachaHost, "owns_pid", return_value=True), \
             mock.patch.object(window, "close_window", return_value=False), \
             mock.patch.object(macgacha.time, "monotonic", side_effect=lambda: next(clock, 10.0)), \
             mock.patch.object(macgacha.time, "sleep"), \
             mock.patch.object(macgacha.os, "kill") as kill:
            self.assertTrue(self.host.close(42, force=True, graceful_wait=0.2))
            expected_sigkill = int(getattr(signal, "SIGKILL", signal.SIGTERM))
            self.assertEqual([call.args for call in kill.call_args_list],
                             [(7, signal.SIGTERM), (7, expected_sigkill)])


class TestMacHostRegistryAndExtensionPoint(unittest.TestCase):
    def test_default_provider_is_macgacha_and_unknown_provider_is_rejected(self):
        self.assertEqual(host.available_providers(), ("macgacha",))
        with self.assertRaises(ValueError):
            resolve_host({"provider": "unknown_host"})

    def test_custom_provider_can_be_registered_without_modifying_callers(self):
        class DummyHost(MacGameHost):
            name = "dummy_ext"
            supports_launcher_ui = True

            def __init__(self, marker: str):
                self.marker = marker

            @classmethod
            def resolve(cls, settings: dict) -> DummyHost:
                return cls(str(settings.get("marker", "ok")))

            def owns_pid(self, pid: int) -> bool:
                return pid == 99

            def launch_game(self, program=None):
                return program

            def close(self, window_id: int, *, force: bool = False, graceful_wait: float = 6.0,
                      stopped=lambda: False) -> bool:
                return True

        register_provider("dummy_ext", DummyHost, option_key="DummyExt")
        self.addCleanup(lambda: host.PROVIDERS.pop("dummy_ext", None))
        self.addCleanup(lambda: host.PROVIDER_OPTION_KEYS.pop("dummy_ext", None))

        resolved = resolve_host({"provider": "dummy_ext", "marker": "hello"})
        self.assertIsInstance(resolved, DummyHost)
        self.assertEqual(resolved.marker, "hello")

        fake_cfg = {
            "globalOptionValues": {
                "MacOSHost": {"type": "select", "caseName": "dummy_ext"},
                "DummyExt": {"type": "input", "values": {"marker": "from_config"}},
            }
        }
        with mock.patch("obsyc.agent.client_config.mxu_config", return_value=fake_cfg):
            configured = host.configure({})
            self.assertIsInstance(configured, DummyHost)
            self.assertEqual(configured.marker, "from_config")
            self.assertIs(host.active(), configured)


if __name__ == "__main__":
    unittest.main()
