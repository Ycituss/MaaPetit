"""Offline checks for interface JSON wiring, key defaults, and window title consistency."""
from __future__ import annotations

import json
from pathlib import Path
import re
import unittest

from obsyc.agent import game_keys
import incremental
import publish_release
from obsyc.agent import start_game

ROOT = Path(__file__).resolve().parents[1]


class TestConfigAndWindowConsistency(unittest.TestCase):
    def test_interface_imports_and_presets_valid(self) -> None:
        interface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
        all_tasks: set[str] = set()
        task_sources: list[tuple[str, dict]] = []
        pipeline_entries = {
            node
            for pipeline in (ROOT / "resource" / "pipeline").rglob("*.json")
            for node in json.loads(pipeline.read_text(encoding="utf-8"))
            if not node.startswith("$")
        }
        all_options: set[str] = set()
        presets: list[dict] = []

        for rel in interface.get("import", []):
            path = ROOT / rel
            self.assertTrue(path.is_file(), f"missing import {rel}")
            data = json.loads(path.read_text(encoding="utf-8"))
            for task in data.get("task", []):
                all_tasks.add(task["name"])
                task_sources.append((rel, task))
            all_options.update(data.get("option", {}).keys())
            presets.extend(data.get("preset", []))

        for rel, task in task_sources:
            context = f"{rel}: task {task['name']!r}"
            self.assertIn(task.get("entry"), pipeline_entries, f"{context} has an unknown entry")
            for option in task.get("option", []):
                self.assertIn(option, all_options, f"{context} references unknown option {option!r}")

        self.assertNotIn("fishing_spot", all_tasks)
        self.assertNotIn("Obsyc_Fishing", pipeline_entries)
        self.assertNotIn("Fishing", {p["name"] for p in presets})
        pond, = (p for p in presets if p["name"] == "InlandLakeFishing")
        self.assertEqual(pond["task"], [
            {"name": "fishing_inland_lake", "enabled": True},
            {"name": "close_game", "enabled": False},
        ])
        self.assertFalse(any(key.startswith("Fishing_") for key in all_options))
        self.assertIn("fishing_inland_lake", all_tasks)
        self.assertIn("fishing_bazaar_bridge", all_tasks)
        self.assertIn("fishing_coastal", all_tasks)
        self.assertIn("InlandLakeFishing_TargetQuality", all_options)
        self.assertIn("CoastalFishing_TargetQuality", all_options)
        self.assertIn("SixFishing_TargetQuality", all_options)

        for preset in presets:
            for item in preset.get("task", []):
                self.assertIn(
                    item["name"],
                    all_tasks,
                    f"preset {preset['name']!r} references unknown task {item['name']!r}",
                )

    def test_game_keys_option_defaults_match_agent_defaults(self) -> None:
        raw = json.loads((ROOT / "options" / "GameKeys.json").read_text(encoding="utf-8"))
        node_to_key = {node: key for key, node in game_keys.NODE_ALIASES.items()}
        for opt_name, opt_def in raw.get("option", {}).items():
            override = opt_def.get("pipeline_override", {})
            inputs = opt_def.get("inputs", [])
            if not inputs:
                continue
            default_val = inputs[0].get("default")
            for node_name in override:
                semantic = node_to_key.get(node_name)
                if semantic and semantic in game_keys.DEFAULTS:
                    expected_default = game_keys.DEFAULTS[semantic][0]
                    self.assertEqual(
                        default_val,
                        expected_default,
                        f"{opt_name} ({node_name}) default {default_val!r} != {expected_default!r}",
                    )

    def test_game_keys_skip_unconfigured_pipeline_lookups(self) -> None:
        called: list[str] = []

        class _FakeContext:
            def get_node_data(self, name: str):
                called.append(name)
                if name == "Obsyc_Key_Skip":
                    return {"action": {"param": {"custom_action_param": {"key": "space"}}}}
                return None

        keys = game_keys.GameKeys(context=_FakeContext())
        self.assertEqual(keys.get("forward"), game_keys.Binding("key", ord("W")))
        self.assertEqual(keys.get("food"), game_keys.Binding("key", ord("Z")))
        self.assertEqual(called, [])

        self.assertEqual(keys.get("skip"), game_keys.Binding("key", 32))
        self.assertEqual(called, ["Obsyc_Key_Skip"])

        pipeline_nodes = game_keys._pipeline_key_nodes()
        self.assertIsNotNone(pipeline_nodes)
        raw = json.loads((ROOT / "options" / "GameKeys.json").read_text(encoding="utf-8"))
        for opt_name, opt_def in raw.get("option", {}).items():
            if not opt_name.startswith("GameKey_"):
                continue
            for case in opt_def.get("cases", []):
                for node_name in case.get("pipeline_override", {}):
                    self.assertIn(node_name, pipeline_nodes)

    def test_a_cutscene_is_skipped_with_esc_whatever_goes_on_in_a_dialogue(self) -> None:
        class _FakeContext:
            def get_node_data(self, name: str):
                return {"action": {"param": {"custom_action_param": {"key": "space"}}}}

        keys = game_keys.GameKeys(context=_FakeContext())
        self.assertEqual(keys.get("skip"), game_keys.Binding("key", 32))
        self.assertEqual(keys.get("skip_cutscene"), game_keys.Binding("key", 27))

    def test_window_title_regex_consistent_across_repo(self) -> None:
        interface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
        iface_re = re.compile(interface["controller"][0]["win32"]["window_regex"])

        close_src = (ROOT / "src" / "obsyc" / "agent" / "action" / "close_game.py").read_text(encoding="utf-8")
        close_match = re.search(r'TITLE_PATTERN\s*=\s*re\.compile\(r"([^"]+)"\)', close_src)
        self.assertIsNotNone(close_match)
        close_re = re.compile(close_match.group(1))

        ctrl_src = (ROOT / "src" / "obsyc" / "agent" / "navigation" / "controller.py").read_text(encoding="utf-8")
        ctrl_match = re.search(r're\.fullmatch\(r"([^"]+)",\s*title\.value\)', ctrl_src)
        self.assertIsNotNone(ctrl_match)
        ctrl_re = re.compile(ctrl_match.group(1))

        good_titles = [
            "PetitPlanet",
            "Petit Planet",
            "  PetitPlanet  ",
            "Petit   Planet",
            "星布谷地",
            " 星布谷地 ",
        ]
        bad_titles = [
            "",
            "Obsyc",
            "PetitPlanet Launcher",
            "Petit Planet - Wiki",
            "星布谷地助手",
            "Notepad",
        ]

        patterns = {
            "interface.json": iface_re,
            "start_game.py": start_game.GAME_TITLE_PATTERN,
            "close_game.py": close_re,
            "controller.py": ctrl_re,
        }
        for name, pattern in patterns.items():
            for title in good_titles:
                self.assertIsNotNone(pattern.fullmatch(title), f"{name} rejected valid title {title!r}")
            for title in bad_titles:
                self.assertIsNone(pattern.fullmatch(title), f"{name} accepted invalid title {title!r}")

    def test_win32_screencap_fallbacks_include_print_window(self) -> None:
        interface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
        win32 = interface["controller"][0]["win32"]
        self.assertEqual(win32["screencap"], "FramePool")
        fallbacks = win32.get("screencap_fallbacks", [])
        self.assertIn("DXGI_DesktopDup_Window", fallbacks)
        self.assertIn("ScreenDC", fallbacks)
        self.assertIn("PrintWindow", fallbacks)

    def test_changelog_sections_parseable(self) -> None:
        content = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8-sig")
        matches = list(publish_release.SECTION_RE.finditer(content))
        self.assertGreaterEqual(len(matches), 1)
        self.assertTrue(publish_release.has_notes(matches[0][3]))

    def test_release_notes_prepend_full_package_download_guidance(self) -> None:
        import os

        prev_repo = os.environ.get("GITHUB_REPOSITORY")
        os.environ["GITHUB_REPOSITORY"] = "architect9331/Obsyc"
        try:
            notes = publish_release.release_notes("0.1.11", "v0.1.11", "deadbeef")
        finally:
            if prev_repo is None:
                os.environ.pop("GITHUB_REPOSITORY", None)
            else:
                os.environ["GITHUB_REPOSITORY"] = prev_repo
        self.assertIn("Obsyc-v0.1.11-win-x86_64.zip", notes)
        self.assertIn("| Windows |", notes)
        self.assertIn("releases/download/v0.1.11/Obsyc-v0.1.11-win-x86_64.zip", notes)
        self.assertIn(".patch.zip", notes)

    def test_tauri_startup_avoids_local_appdata_dependencies(self) -> None:
        import tomllib

        cargo_toml = tomllib.loads(
            (ROOT / "client" / "src-tauri" / "Cargo.toml").read_text(encoding="utf-8")
        )
        http_dep = cargo_toml["dependencies"]["tauri-plugin-http"]
        self.assertIsInstance(http_dep, dict)
        self.assertIs(http_dep.get("default-features"), False)
        self.assertNotIn("cookies", http_dep.get("features", []))

        tauri_conf = json.loads(
            (ROOT / "client" / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8")
        )
        main_windows = [
            w for w in tauri_conf.get("app", {}).get("windows", []) if w.get("label") == "main"
        ]
        self.assertEqual(len(main_windows), 1)
        self.assertIs(main_windows[0].get("create"), False)

    def test_incremental_baselines_support_prerelease_semver_ordering(self) -> None:
        import incremental

        ordered = ["0.1.16", "0.1.17-beta.1", "0.1.17-beta.2", "0.1.17-beta.10", "0.1.17"]
        keys = [incremental.parse_semver_key(v) for v in ordered]
        self.assertTrue(all(k is not None for k in keys))
        self.assertEqual(keys, sorted(keys))
        self.assertIsNone(incremental.parse_semver_key("not-a-version"))

        h_a = "a" * 64
        h_b = "b" * 64
        snap = incremental.validate_snapshot(
            {"version": "0.1.17-beta.1", "files": {"interface.json": h_a, "Obsyc.exe": h_b}}
        )
        self.assertEqual(snap["version"], "0.1.17-beta.1")

    def test_start_game_configure_obsycfw_dir_falls_back_when_unpacked(self) -> None:
        import os
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {"OBSYCFW_BINARY_PATH": str(root / "missing")}
            with mock.patch.dict(os.environ, env), mock.patch.object(
                start_game, "ROOT", root
            ), mock.patch.object(Path, "cwd", return_value=root):
                self.assertIsNone(start_game._configure_obsycfw_dir())
                self.assertNotIn("OBSYCFW_BINARY_PATH", os.environ)

                obsycfw_dir = root / "obsycfw"
                obsycfw_dir.mkdir()
                self.assertEqual(start_game._configure_obsycfw_dir(), obsycfw_dir)
                self.assertEqual(os.environ.get("OBSYCFW_BINARY_PATH"), str(obsycfw_dir))


    def test_incremental_checked_path_rejects_debug_exports(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid runtime file path"):
            incremental.checked_path("debug_exports/a.zip")

    def test_incremental_checked_path_rejects_screenshots(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid runtime file path"):
            incremental.checked_path("screenshots/fishing/a.png")


if __name__ == "__main__":
    unittest.main()
