"""Offline regression tests for fishing harvest OCR parsing, rod equip keys, and gold filtering."""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pytest

from obsyc.agent.action import coastal_fishing as cf_mod
from obsyc.agent.action.coastal_patrol import (
    casting as casting_mod,
    movement as movement_mod,
    recovery as recovery_mod,
    scan as scan_mod,
    steering as steering_mod,
    turn as turn_mod,
)
from obsyc.agent import coastal_vision as cv_mod
from obsyc.agent.coastal_vision import (
    COASTAL_CAST_STRATEGY_SPECS,
    DEFAULT_COASTAL_CAST_STRATEGY,
    CastReticle,
    FishShadow,
    normalize_coastal_cast_strategy,
    normalize_fish_target_quality,
    resolve_coastal_cast_strategy,
    select_fish_shadows,
)
from obsyc.agent import fishing_vision as fv_mod
from obsyc.agent.game_keys import Binding, GameKeys
from obsyc.agent.navigation import controller as nav_ctrl


def _fish(
    cx: float,
    cy: float,
    *,
    dist: float,
    is_gold: bool = False,
    source: str = "primary",
) -> FishShadow:
    return FishShadow(
        cx=cx,
        cy=cy,
        area_px=300,
        peak_contrast=40.0,
        box=(int(cx) - 15, int(cy) - 15, 30, 30),
        dist_to_player=dist,
        is_gold=is_gold,
        source=source,
    )


class _FakeJob:
    def __init__(self, ok: bool = True):
        self.succeeded = ok

    def wait(self):
        return self


class _FakeController:
    def __init__(self):
        self.downs: list[int] = []
        self.clicks: list[int] = []

    def post_key_down(self, vk: int):
        self.downs.append(vk)
        return _FakeJob(True)

    def post_click_key(self, vk: int):
        self.clicks.append(vk)
        return _FakeJob(True)

    def post_move(self, x: int, y: int):
        return _FakeJob(True)


class _FakeAdapter:
    def __init__(self, controller: _FakeController):
        self.controller = controller
        self.held: set[int] = set()
        self.buttons: set[int] = set()
        self.released: list[int] = []

    def foreground(self) -> bool:
        return True

    def bg_left_down(self) -> bool:
        return True

    def bg_left_up(self) -> bool:
        return True

    def check(self):
        pass

    def release(self):
        pass

    def release_key(self, vk: int):
        self.held.discard(vk)
        self.released.append(vk)


class TestFishingHarvestAndRodEquip(unittest.TestCase):
    def test_extract_catch_name_and_summary(self) -> None:
        self.assertEqual(fv_mod.extract_catch_info(["花鳉 ×1"]).name, "花鳉")
        self.assertEqual(fv_mod.extract_catch_info(["钓到了「红鲤鱼」！"], dialogue_only=True).name, "红鲤鱼")
        self.assertIsNone(fv_mod.extract_catch_info(["哇好大一条！"], dialogue_only=True).name)
        self.assertIsNone(fv_mod.extract_catch_info(["点击屏幕继续", "新纪录 28.5厘米"]).name)

        summary = fv_mod.format_harvest_summary(Counter({"花鳉": 3, "青鱼": 1}), total_catches=5)
        self.assertEqual(summary, "花鳉 ×3、青鱼 ×1（未识别名称 ×1）")

    def test_resolve_tool_ring_vk(self) -> None:
        self.assertEqual(fv_mod._resolve_tool_ring_vk(SimpleNamespace(game_keys=GameKeys())), fv_mod.VK_TAB)
        self.assertEqual(
            fv_mod._resolve_tool_ring_vk(SimpleNamespace(game_keys=SimpleNamespace(get=lambda _: Binding("key", ord("Q"))))),
            ord("Q"),
        )
        # Non-keyboard or invalid codes must fall back cleanly to VK_TAB.
        self.assertEqual(
            fv_mod._resolve_tool_ring_vk(SimpleNamespace(game_keys=SimpleNamespace(get=lambda _: Binding("mouse", 3)))),
            fv_mod.VK_TAB,
        )
        self.assertEqual(
            fv_mod._resolve_tool_ring_vk(SimpleNamespace(game_keys=SimpleNamespace(get=lambda _: Binding("key", 0)))),
            fv_mod.VK_TAB,
        )

    def test_ensure_fishing_rod_equipped_uses_configured_key(self) -> None:
        custom_vk = ord("Q")
        ctrl = _FakeController()
        adapter = _FakeAdapter(ctrl)
        badge_hits = iter([True, True, True])

        class _FakeRuntime:
            stopped = False
            capture_vertical_scale = 1.0
            controller = ctrl
            game_keys = SimpleNamespace(get=lambda name: Binding("key", custom_vk))

            def capture(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def sleep(self, _seconds):
                pass

            def find_text(self, texts, roi=None, frame=None):
                if "工具焕新" in texts:
                    return SimpleNamespace(text="工具焕新") if next(badge_hits, False) else None
                return None

            def click(self, x, y, post_delay=0.0):
                return True

            def log(self, msg, **kw):
                pass

        checks = iter([False, True])
        vision = SimpleNamespace(
            rod_action_ready=True,
            tool_tab_ready=False,
            is_fishing_rod_equipped=lambda _frame: next(checks, True),
            is_fishing_rod_active=lambda _frame: False,
            find_wheel_rod_slot=lambda _frame: (642, 206),
            is_wheel_slot_highlighted=lambda _frame, _xy: True,
        )

        with patch("obsyc.agent.navigation.controller.relative_camera", return_value=True):
            ok = fv_mod.ensure_fishing_rod_equipped(_FakeRuntime(), adapter, vision)
        self.assertTrue(ok)
        self.assertEqual(ctrl.downs, [custom_vk])
        self.assertEqual(adapter.released, [custom_vk])
        self.assertEqual(ctrl.clicks, [custom_vk])
        self.assertNotIn(fv_mod.VK_TAB, ctrl.downs)
        self.assertFalse(adapter.held)

    def test_is_fishing_rod_active_detects_shifted_slot_only_when_tab_hidden(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        vision = fv_mod.FishingVision()
        if not vision.rod_action_ready:
            self.skipTest("rod action template missing")

        mask = vision._load_gray("rod_action_icon.png")
        assert mask is not None
        th, tw = mask.shape[:2]

        # Blank dark frame: neither idle nor active slot matches.
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertFalse(vision.is_fishing_rod_equipped(blank))
        self.assertFalse(vision.is_fishing_rod_active(blank))

        # Place the white rod silhouette at the real shifted active coordinates (1203, 648)
        # with warm aiming halo behind it and Tab hidden.
        active = np.zeros((720, 1280, 3), dtype=np.uint8)
        active[632:712, 1188:1262] = (70, 210, 245)  # yellow-gold aiming halo (high S)
        patch = active[648 : 648 + th, 1203 : 1203 + tw]
        patch[mask > 0] = (248, 248, 248)  # crisp white rod silhouette
        self.assertFalse(vision.is_fishing_rod_equipped(active))
        self.assertTrue(vision.is_fishing_rod_active(active))

        # When Tab badge IS visible (idle HUD), active-slot detection must stay False.
        if vision.tool_tab_ready and vision._tool_tab is not None:
            with_tab = active.copy()
            tab_h, tab_w = vision._tool_tab.shape[:2]
            tx, ty, _, _ = fv_mod.TOOL_TAB_ROI
            with_tab[ty + 4 : ty + 4 + tab_h, tx + 4 : tx + 4 + tab_w] = vision._tool_tab
            self.assertTrue(vision.is_tool_visible(with_tab))
            self.assertFalse(vision.is_fishing_rod_active(with_tab))

        # Bordered-window vertical/horizontal HUD shift (-6, -25 px) must still recognize
        # an equipped idle fishing rod and Tab badge instead of falsely failing rod check.
        shifted = np.zeros((720, 1280, 3), dtype=np.uint8)
        sh_patch = shifted[623 : 623 + th, 1127 : 1127 + tw]
        sh_patch[mask > 0] = (248, 248, 248)
        if vision.tool_tab_ready and vision._tool_tab is not None:
            tab_h, tab_w = vision._tool_tab.shape[:2]
            shifted[561 : 561 + tab_h, 1193 : 1193 + tab_w] = vision._tool_tab
            self.assertTrue(vision.is_tool_visible(shifted))
        self.assertTrue(vision.is_fishing_rod_equipped(shifted))
        self.assertFalse(vision.is_fishing_rod_active(shifted))

    def test_dim_idle_rod_is_recognized_without_opening_the_wheel(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        vision = fv_mod.FishingVision()
        mask = vision._load_gray("rod_action_icon.png")
        tab = vision._tool_tab
        if mask is None or tab is None:
            self.skipTest("rod action and Tab templates required")

        bare = np.full((720, 1280, 3), (36, 59, 51), dtype=np.uint8)
        h, w = mask.shape
        bare[648:648 + h, 1133:1133 + w][mask > 0] = (165, 173, 179)
        self.assertLess(vision.rod_action_score(bare), fv_mod.ROD_ACTION_CC_THRESHOLD)
        self.assertFalse(vision.is_fishing_rod_equipped(bare))

        idle = bare.copy()
        th, tw = tab.shape[:2]
        idle[561:561 + th, 1193:1193 + tw] = tab
        self.assertTrue(vision.is_tool_visible(idle))
        self.assertTrue(vision.is_fishing_rod_equipped(idle))

        controller = _FakeController()
        adapter = _FakeAdapter(controller)
        runtime = SimpleNamespace(stopped=False, controller=controller)
        self.assertTrue(fv_mod.ensure_fishing_rod_equipped(runtime, adapter, vision, frame=idle))
        self.assertEqual(controller.downs, [])

        idle[648:648 + h, 1133:1133 + w] = (36, 59, 51)
        self.assertFalse(vision.is_fishing_rod_equipped(idle))

    def test_dim_active_rod_is_recognized_in_shifted_slot_when_tab_is_hidden(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        vision = fv_mod.FishingVision()
        mask = vision._load_gray("rod_action_icon.png")
        tab = vision._tool_tab
        if mask is None or tab is None:
            self.skipTest("rod action and Tab templates required")

        frame = np.full((720, 1280, 3), (36, 59, 51), dtype=np.uint8)
        h, w = mask.shape
        frame[648:648 + h, 1203:1203 + w][mask > 0] = (165, 173, 179)
        self.assertLess(
            vision.rod_action_score(frame, roi=fv_mod.ROD_ACTION_ACTIVE_ROI),
            fv_mod.ROD_ACTION_CC_THRESHOLD,
        )
        self.assertTrue(vision.is_fishing_rod_active(frame))
        self.assertFalse(vision.is_fishing_rod_equipped(frame))

        th, tw = tab.shape[:2]
        frame[561:561 + th, 1193:1193 + tw] = tab
        self.assertFalse(vision.is_fishing_rod_active(frame))

    def test_bright_snow_background_still_recognizes_rod_and_rejects_plain_snow(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        vision = fv_mod.FishingVision()
        mask = vision._load_gray("rod_action_icon.png")
        if mask is None:
            self.skipTest("rod action template required")

        # Bright winter snow (V~204, low S) floods the default V>=195 mask, but the white rod
        # stroke (V~242) must still be recognized while plain snow without the glyph stays False.
        snow = np.full((720, 1280, 3), (200, 206, 202), dtype=np.uint8)
        self.assertFalse(vision.is_fishing_rod_equipped(snow))

        h, w = mask.shape
        snow_with_rod = snow.copy()
        snow_with_rod[648 : 648 + h, 1133 : 1133 + w][mask > 0] = (242, 244, 243)
        self.assertGreaterEqual(vision.rod_action_score(snow_with_rod), fv_mod.ROD_ACTION_CC_THRESHOLD)
        self.assertTrue(vision.is_fishing_rod_equipped(snow_with_rod))

    def test_fullscreen_16x9_shifted_scaled_rod_is_recognized_without_fullscreen_flag(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        vision = fv_mod.FishingVision()
        mask = vision._load_gray("rod_action_icon.png")
        if mask is None:
            self.skipTest("rod action template required")

        scaled = cv_mod.cv2.resize(mask, None, fx=0.95, fy=0.95, interpolation=cv_mod.cv2.INTER_AREA)
        sh, sw = scaled.shape[:2]

        # Fullscreen 16:9 idle rod sits ~25 px further right (x~1158..1199) and slightly smaller
        # than bordered windowed mode even when Display Profile stays on default Windowed16x9.
        idle = np.zeros((720, 1280, 3), dtype=np.uint8)
        idle[649 : 649 + sh, 1158 : 1158 + sw][scaled > 127] = (248, 248, 248)
        self.assertTrue(vision.is_fishing_rod_equipped(idle))

        # Shifted active/cast rod at x~1203 must still stay outside idle ROD_ACTION_ROI.
        active = np.zeros((720, 1280, 3), dtype=np.uint8)
        active[648 : 648 + sh, 1203 : 1203 + sw][scaled > 127] = (248, 248, 248)
        self.assertFalse(vision.is_fishing_rod_equipped(active))
        self.assertTrue(vision.is_fishing_rod_active(active))

    def test_wheel_rod_slot_matches_scaled_normal_and_highlighted_icons(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        vision = fv_mod.FishingVision()
        mask = vision._load_gray("wheel_rod_icon.png")
        if mask is None:
            self.skipTest("wheel rod template required")

        self.assertIsNone(vision.find_wheel_rod_slot(np.zeros((720, 1280, 3), dtype=np.uint8)))

        for scale, center in ((0.90, (642, 191)), (1.05, (642, 182))):
            interp = cv_mod.cv2.INTER_AREA if scale < 1.0 else cv_mod.cv2.INTER_CUBIC
            scaled = cv_mod.cv2.resize(mask, None, fx=scale, fy=scale, interpolation=interp)
            sh, sw = scaled.shape[:2]
            frame = np.full((720, 1280, 3), (60, 80, 90), dtype=np.uint8)
            cx, cy = center
            cv_mod.cv2.circle(frame, (cx, cy), 34, (220, 232, 240), -1)
            x0, y0 = cx - sw // 2, cy - sh // 2
            frame[y0 : y0 + sh, x0 : x0 + sw][scaled > 127] = (30, 40, 50)
            hit = vision.find_wheel_rod_slot(frame)
            self.assertIsNotNone(hit, f"expected wheel rod hit at scale={scale}")
            assert hit is not None
            self.assertLessEqual(abs(hit[0] - cx), 3)
            self.assertLessEqual(abs(hit[1] - cy), 3)

    def test_toggle_wheel_without_refresh_badge_still_clicks_rod_slot_to_close(self) -> None:
        ctrl = _FakeController()
        adapter = _FakeAdapter(ctrl)
        clicks: list[tuple[int, int]] = []
        state = {"wheel_open": False, "equipped": False}

        class _ToggleRuntime:
            stopped = False
            capture_vertical_scale = 1.0
            controller = ctrl
            game_keys = SimpleNamespace(get=lambda _name: Binding("key", fv_mod.VK_TAB))

            def capture(self):
                return ("wheel" if state["wheel_open"] else "idle", state["equipped"])

            def sleep(self, _seconds):
                pass

            def find_text(self, *_args, **_kwargs):
                return None  # No "工具焕新" badge present

            def click(self, x, y, post_delay=0.0):
                clicks.append((int(x), int(y)))
                state["wheel_open"] = False
                state["equipped"] = True
                return True

            def move(self, _x, _y):
                pass

            def log(self, *_args, **_kwargs):
                pass

        orig_down = ctrl.post_key_down

        def _toggle_down(vk):
            state["wheel_open"] = True
            return orig_down(vk)

        ctrl.post_key_down = _toggle_down
        vision = SimpleNamespace(
            rod_action_ready=True,
            tool_tab_ready=False,
            is_fishing_rod_equipped=lambda f: bool(f[1]),
            is_fishing_rod_active=lambda _f: False,
            find_wheel_rod_slot=lambda f: (579, 528) if f[0] == "wheel" else None,
            is_wheel_slot_highlighted=lambda _f, _xy: True,
        )

        with patch("obsyc.agent.navigation.controller.relative_camera", return_value=True):
            ok = fv_mod.ensure_fishing_rod_equipped(_ToggleRuntime(), adapter, vision)
        self.assertTrue(ok)
        self.assertEqual(clicks, [(579, 528)])

    def test_ensure_fishing_rod_equipped_recovers_from_active_cast_without_tab(self) -> None:
        ctrl = _FakeController()
        adapter = _FakeAdapter(ctrl)
        adapter.buttons = {0}
        released_mouse: list[int] = []
        clicked_mouse: list[int] = []
        bg_ups: list[bool] = []
        adapter.release_mouse = lambda btn: (adapter.buttons.discard(btn), released_mouse.append(btn))
        adapter.bg_left_up = lambda: bg_ups.append(True)
        adapter.click_mouse = lambda btn, seconds=0.08: clicked_mouse.append(btn)

        states = iter(["active", "cast", "idle", "idle"])
        logs: list[str] = []

        class _FakeRuntime:
            stopped = False
            controller = ctrl

            def capture(self):
                return next(states, "idle")

            def sleep(self, _seconds):
                pass

            def log(self, msg, **kw):
                logs.append(msg)

        vision = SimpleNamespace(
            rod_action_ready=True,
            tool_tab_ready=True,
            is_fishing_rod_equipped=lambda st: st == "idle",
            is_fishing_rod_active=lambda st: st in ("active", "cast"),
            is_tool_visible=lambda st: st == "idle",
        )

        ok = fv_mod.ensure_fishing_rod_equipped(_FakeRuntime(), adapter, vision)
        self.assertTrue(ok)
        self.assertEqual(released_mouse, [0])
        self.assertTrue(bg_ups)
        self.assertEqual(clicked_mouse, [0])
        self.assertEqual(ctrl.downs, [])
        self.assertEqual(ctrl.clicks, [])
        self.assertTrue(any("收竿复位" in m for m in logs))

    def test_multiplayer_vitality_ocr_calls_use_center_toast_roi(self) -> None:
        from pathlib import Path
        import re

        root = Path(__file__).resolve().parents[1] / "src" / "obsyc" / "agent" / "action"
        for rel in ("inland_lake_fishing.py", "coastal_fishing.py", "bazaar_bridge_fishing.py"):
            src = (root / rel).read_text(encoding="utf-8")
            if rel == "inland_lake_fishing.py":
                src += "\n" + (root / "inland" / "overlays.py").read_text(encoding="utf-8")
            matches = re.findall(r"find_text\(\s*MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS[^)]*\)", src)
            self.assertTrue(matches, f"{rel} missing MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS find_text call")
            for call in matches:
                self.assertIn("roi=CENTER_TOAST_ROI", call, f"{rel}: {call}")


class TestCoastalCastStrategyOption(unittest.TestCase):
    def test_normalize_and_resolve_cast_strategy(self) -> None:
        self.assertEqual(DEFAULT_COASTAL_CAST_STRATEGY, "flick_cast")
        self.assertIn("flick_cast", COASTAL_CAST_STRATEGY_SPECS)
        self.assertIn("center_recheck", COASTAL_CAST_STRATEGY_SPECS)
        self.assertEqual(
            list(COASTAL_CAST_STRATEGY_SPECS),
            ["flick_cast", "center_recheck", "adaptive_flick", "independent_reticle"],
        )

        self.assertEqual(normalize_coastal_cast_strategy(None), "flick_cast")
        self.assertEqual(normalize_coastal_cast_strategy(""), "flick_cast")
        self.assertEqual(normalize_coastal_cast_strategy("unknown"), "flick_cast")
        self.assertEqual(normalize_coastal_cast_strategy(" CLASSIC "), "flick_cast")
        self.assertEqual(normalize_coastal_cast_strategy("Center_Recheck"), "center_recheck")
        self.assertEqual(normalize_coastal_cast_strategy("FLICK_CAST"), "flick_cast")

        flick = resolve_coastal_cast_strategy("flick_cast")
        self.assertTrue(flick.direct_first_move)
        self.assertTrue(flick.verify_fish_before_release)
        self.assertTrue(flick.predictive_lead)

        recheck = resolve_coastal_cast_strategy("center_recheck")
        self.assertFalse(recheck.direct_first_move)
        self.assertTrue(recheck.verify_fish_before_release)
        self.assertTrue(recheck.predictive_lead)

        independent = resolve_coastal_cast_strategy("independent_reticle")
        self.assertEqual(independent.aim_engine, "independent")
        self.assertTrue(independent.direct_first_move)
        self.assertTrue(independent.verify_fish_before_release)
        self.assertFalse(independent.predictive_lead)

        # Previously saved Classic / unknown selections fall back to the default strategy.
        self.assertEqual(resolve_coastal_cast_strategy("classic"), flick)
        fallback = resolve_coastal_cast_strategy("future_removed_strategy")
        self.assertEqual(fallback, flick)

    def test_coastal_cast_strategy_config_pipeline_and_i18n_wired(self) -> None:
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        fishing_cfg = json.loads((root / "tasks" / "Fishing.json").read_text(encoding="utf-8"))
        pipeline_cfg = json.loads((root / "resource" / "pipeline" / "common.json").read_text(encoding="utf-8"))
        zh_i18n = json.loads((root / "resource" / "i18n" / "zh_cn.json").read_text(encoding="utf-8"))
        en_i18n = json.loads((root / "resource" / "i18n" / "en_us.json").read_text(encoding="utf-8"))

        opt = fishing_cfg["option"]["CoastalFishing_CastStrategy"]
        self.assertEqual(opt["type"], "select")
        self.assertEqual(opt["default_case"], DEFAULT_COASTAL_CAST_STRATEGY)

        tasks_by_name = {task["name"]: task for task in fishing_cfg["task"]}
        self.assertIn("CoastalFishing_CastStrategy", tasks_by_name["fishing_coastal"]["option"])

        case_names: list[str] = []
        i18n_refs = [opt["label"], opt["description"]]
        for case in opt["cases"]:
            name = case["name"]
            case_names.append(name)
            self.assertIn(name, COASTAL_CAST_STRATEGY_SPECS)
            override = case["pipeline_override"]["Obsyc_CoastalFishing"]["custom_action_param"]
            self.assertEqual(override["cast_strategy"], name)
            i18n_refs.append(case["label"])
        self.assertEqual(case_names, list(COASTAL_CAST_STRATEGY_SPECS))

        for ref in i18n_refs:
            self.assertTrue(ref.startswith("$"), ref)
            key = ref[1:]
            self.assertTrue(zh_i18n.get(key), f"Missing zh_cn i18n key: {key}")
            self.assertTrue(en_i18n.get(key), f"Missing en_us i18n key: {key}")

        default_param = pipeline_cfg["Obsyc_CoastalFishing"]["custom_action_param"]
        self.assertEqual(default_param["cast_strategy"], DEFAULT_COASTAL_CAST_STRATEGY)

    def test_fishing_select_cases_override_only_their_own_parameter(self) -> None:
        import json
        import re
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        cfg = json.loads((root / "tasks" / "Fishing.json").read_text(encoding="utf-8"))
        alias = {
            "CoastalFishing_SprintMode": "always_sprint",
            "CoastalFishing_AutoClaimFootprintsInterval": "auto_claim_footprints_interval_minutes",
            "InlandLakeFishing_AutoClaimFootprintsInterval": "auto_claim_footprints_interval_minutes",
        }
        cast_strategy_owners = {"CoastalFishing_CastStrategy", "InlandLakeFishing_CastStrategy"}
        checked = 0
        for option_name, option in cfg["option"].items():
            if option.get("type") != "select" or "Test_" in option_name:
                continue
            suffix = option_name.split("Fishing_", 1)[-1]
            expected = alias.get(option_name) or re.sub(r"(?<!^)(?=[A-Z])", "_", suffix).lower()
            for case in option["cases"]:
                for node, override in case.get("pipeline_override", {}).items():
                    params = override.get("custom_action_param") if isinstance(override, dict) else None
                    if not isinstance(params, dict):
                        continue
                    self.assertEqual(
                        set(params), {expected},
                        f"{option_name}/{case['name']} overrides {node} with unrelated params: {params}",
                    )
                    checked += 1
        self.assertGreaterEqual(checked, 20)

        # A select for target quality or footprint scheduling must never take
        # over the cast strategy when it is selected.
        for option_name, option in cfg["option"].items():
            if option_name in cast_strategy_owners:
                continue
            for case in option.get("cases", []):
                for node, override in case.get("pipeline_override", {}).items():
                    params = override.get("custom_action_param") if isinstance(override, dict) else None
                    if isinstance(params, dict):
                        self.assertNotIn(
                            "cast_strategy", params,
                            f"{option_name}/{case['name']} unexpectedly overrides {node} cast_strategy",
                        )


class TestGoldFishTargetFiltering(unittest.TestCase):
    def test_normalize_and_select_fish_shadows(self) -> None:
        self.assertEqual(normalize_fish_target_quality(None), "all")
        self.assertEqual(normalize_fish_target_quality("invalid"), "all")
        self.assertEqual(normalize_fish_target_quality(" GOLD_ONLY "), "gold_only")
        self.assertEqual(normalize_fish_target_quality("gold_priority"), "gold_priority")

        n1 = _fish(400, 300, dist=120, is_gold=False)
        g1 = _fish(350, 280, dist=200, is_gold=True)
        n2 = _fish(420, 320, dist=240, is_gold=False)
        g2 = _fish(300, 260, dist=290, is_gold=True)
        mixed = [n1, g1, n2, g2]

        self.assertEqual(select_fish_shadows(mixed, "all"), [n1, g1, n2, g2])
        self.assertEqual(select_fish_shadows(mixed, "gold_priority"), [g1, g2, n1, n2])
        self.assertEqual(select_fish_shadows(mixed, "gold_only"), [g1, g2])
        self.assertEqual(select_fish_shadows([n1, n2], "gold_only"), [])

    def test_verify_fish_multi_angle_respects_target_quality(self) -> None:
        action = cf_mod.CoastalFishingAction()
        n1 = _fish(420, 300, dist=140, is_gold=False)
        g1 = _fish(360, 290, dist=230, is_gold=True)
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            sleep=lambda _s: None,
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
        )
        adapter = SimpleNamespace(check=lambda: None)

        moves: list[tuple[int, int]] = []
        with patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: (moves.append((dx, dy)), True)[1]):
            # gold_only: frame1 has gold, both frame2 & transient retry frame2b only have ordinary fish -> reject & restore yaw.
            with patch.object(casting_mod, "detect_fish_shadows", side_effect=[[g1], [n1], [n1]]):
                fish, yaw = action._verify_fish_multi_angle(rt, adapter, "left", g1, target_quality="gold_only", tracker=cf_mod.CoastalAdaptiveTracker())
            self.assertIsNone(fish)
            self.assertEqual(yaw, 0)
            self.assertEqual(moves, [(-65, 0), (65, 0)])

            # Transient surf-shimmer retry: frame2 misses once, frame2b recovers -> confirms without restoring yaw.
            moves.clear()
            with patch.object(casting_mod, "detect_fish_shadows", side_effect=[[g1], [], [g1]]):
                fish, yaw = action._verify_fish_multi_angle(rt, adapter, "left", g1, target_quality="gold_only", tracker=cf_mod.CoastalAdaptiveTracker())
            self.assertIsNotNone(fish)
            self.assertTrue(fish.is_gold)
            self.assertEqual(yaw, -65)
            self.assertEqual(moves, [(-65, 0)])

            moves.clear()
            with patch.object(casting_mod, "detect_fish_shadows", side_effect=[[n1, g1], [n1, g1]]):
                fish, yaw = action._verify_fish_multi_angle(rt, adapter, "right", g1, target_quality="gold_priority", tracker=cf_mod.CoastalAdaptiveTracker())
            self.assertIsNotNone(fish)
            self.assertTrue(fish.is_gold)
            self.assertEqual(yaw, 65)

            moves.clear()
            distant = _fish(810, 305, dist=206, is_gold=True)
            with patch.object(casting_mod, "detect_fish_shadows", side_effect=[[g1], [distant], [distant]]):
                fish, yaw = action._verify_fish_multi_angle(rt, adapter, "left", g1, target_quality="all", tracker=cf_mod.CoastalAdaptiveTracker())
            self.assertIsNone(fish)
            self.assertEqual(yaw, 0)
            self.assertEqual(moves, [(-65, 0), (65, 0)])

    def test_aim_gold_only_pass_through_and_flicker_guard(self) -> None:
        gold_target = _fish(250, 300, dist=300, is_gold=True)
        intervening_ordinary = _fish(500, 300, dist=140, is_gold=False)
        flickered_gold_body = _fish(255, 300, dist=295, is_gold=False)
        distant_ordinary = _fish(520, 420, dist=130, is_gold=False)

        fish_seq = iter([
            [intervening_ordinary, gold_target],
            [distant_ordinary, flickered_gold_body],
            [gold_target],
        ])
        ret_seq = iter([
            CastReticle("hit", 500, 300, 0.9, 0.9, 0, 100),
            CastReticle("miss", 380, 300, 0.9, 0.4, 8, 80),
            CastReticle("hit", 260, 300, 0.95, 0.95, 0, 120),
        ])

        coastal = SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(ret_seq, None))
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=lambda _s: None,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        moves: list[tuple[int, int]] = []

        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: (moves.append((dx, dy)), True)[1]),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "segment_open_ocean", return_value=np.ones((720, 1280), dtype=np.uint8) * 255),
            patch.object(cv_mod, "detect_fish_shadows", side_effect=lambda _f, **kw: next(fish_seq, [gold_target])),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal,
                fvision,
                mode="strict",
                initial_target=gold_target,
                ocean_side="left",
                target_quality="gold_only",
            )

        self.assertEqual(res.status, "hit_cast")
        self.assertEqual(res.drop_xy, (260, 300))
        self.assertEqual(len(moves), 2)
        self.assertLess(moves[0][0], 0)
        self.assertLess(moves[1][0], 0)

    def test_aim_reanchors_after_large_camera_shift_from_corner_to_center(self) -> None:
        pre_aim_corner = _fish(1043, 522, dist=416, is_gold=False, source="ai_fish")
        shifted_center = _fish(760, 380, dist=126, is_gold=False, source="ai_fish")

        ret_seq = iter([
            CastReticle("miss", 820, 420, 0.9, 0.4, 8, 80),
            CastReticle("miss", 910, 470, 0.9, 0.4, 8, 80),
            CastReticle("hit", 765, 382, 0.95, 0.95, 0, 120),
        ])
        coastal = SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(ret_seq, None))
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=lambda _s: None,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        moves: list[tuple[int, int]] = []

        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: (moves.append((dx, dy)), True)[1]),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "segment_open_ocean", return_value=np.ones((720, 1280), dtype=np.uint8) * 255),
            patch.object(cv_mod, "detect_fish_shadows", return_value=[shifted_center]),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal,
                fvision,
                mode="strict",
                initial_target=pre_aim_corner,
                ocean_side="right",
                target_quality="all",
            )

        self.assertEqual(res.status, "hit_cast")
        self.assertEqual(res.drop_xy, (765, 382))
        self.assertGreaterEqual(len(moves), 2)
        # Frame 1 still steps toward stale bottom-right; Frame 2 re-anchors onto (760, 380) and reverses left/up.
        self.assertGreater(moves[0][0], 0)
        self.assertGreater(moves[0][1], 0)
        self.assertLess(moves[1][0], 0)
        self.assertLess(moves[1][1], 0)

    def test_aim_camera_shift_reanchor_never_switches_gold_target_to_ordinary_fish(self) -> None:
        pre_aim_gold = _fish(1043, 522, dist=416, is_gold=True, source="ai_gold")
        shifted_ordinary = _fish(760, 380, dist=126, is_gold=False, source="ai_fish")

        ret_seq = iter([
            CastReticle("miss", 900, 470, 0.9, 0.4, 8, 80),
            CastReticle("miss", 900, 470, 0.9, 0.4, 8, 80),
            CastReticle("miss", 900, 470, 0.9, 0.4, 8, 80),
            CastReticle("miss", 900, 470, 0.9, 0.4, 8, 80),
            CastReticle("red", 500, 420, 0.2, 0.6, 0, 500),
        ])
        coastal = SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(ret_seq, None))
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=lambda _s: None,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        moves: list[tuple[int, int]] = []

        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: (moves.append((dx, dy)), True)[1]),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "segment_open_ocean", return_value=np.ones((720, 1280), dtype=np.uint8) * 255),
            patch.object(cv_mod, "detect_fish_shadows", return_value=[shifted_ordinary]),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal,
                fvision,
                mode="strict",
                initial_target=pre_aim_gold,
                ocean_side="right",
                target_quality="gold_only",
            )

        self.assertEqual(res.status, "cancelled")
        self.assertEqual(res.cancel_reason, "out_of_range")
        # Never steered left/up toward the shifted ordinary fish before cancelling.
        self.assertTrue(all(dx > 0 for dx, _ in moves[:3]))

    def test_glowing_blue_surf_band_excluded_from_ocean_and_fish_detection(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        # Synthetic night coastal scene: dark wet sand on left, bright electric-blue lacy
        # surf ribbon with dark enclosed pockets in middle, calm deep teal ocean + real
        # dark fish shadow on right.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :340] = (50, 56, 76)  # dark wet sand
        frame[:, 340:560] = (46, 52, 70)  # surf zone base
        frame[:, 560:] = (116, 84, 0)  # calm deep ocean (H~98, S=255, V=116, B-G=32)

        # Bright glowing blue surf band (H~104, V=225, B-G=75) with dark lacy pockets.
        cv_mod.cv2.rectangle(frame, (360, 120), (540, 620), (225, 150, 30), -1)
        for py in (250, 380, 490):
            cv_mod.cv2.ellipse(frame, (450, py), (28, 18), 15, 0, 360, (70, 52, 22), -1)

        # Real dark fish silhouette inside calm deep ocean on the right.
        cv_mod.cv2.ellipse(frame, (960, 360), (42, 18), 0, 0, 360, (68, 42, 6), -1)

        ocean = cv_mod.segment_open_ocean(frame, use_ai=False)
        fishes = cv_mod.detect_fish_shadows(frame, ocean_mask=ocean, use_ai=False, tracker=cv_mod.CoastalAdaptiveTracker())

        # Glowing surf band must not be swallowed into ocean or flagged as fish.
        self.assertEqual(int(ocean[380, 450]), 0)
        self.assertEqual(len(fishes), 1)
        self.assertGreater(fishes[0].cx, 850.0)

    def test_sunset_dusk_ocean_and_cool_chroma_fish_detection(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        # Synthetic sunset coastal scene: warm red sunset beach on left, pink surf band,
        # green shallow reef strip, dark slate-violet sunset ocean on right with a cooler,
        # more saturated steel-blue fish silhouette matching ocean brightness.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :360] = (68, 62, 138)  # warm red sunset beach (R >> B)
        frame[:, 360:430] = (145, 118, 138)  # bright pink-lavender sunset surf foam
        frame[:, 430:560] = (62, 92, 48)  # green shallow reef (G > B)
        frame[:, 560:] = (64, 52, 46)  # muted slate-violet sunset deep ocean (R/B ~ 0.72)

        # Real sunset fish: same/similar brightness V, stronger blue chroma & saturation.
        cv_mod.cv2.ellipse(frame, (920, 300), (36, 16), 0, 0, 360, (74, 56, 36), -1)

        ocean = cv_mod.segment_open_ocean(frame, use_ai=False)
        fishes = cv_mod.detect_fish_shadows(frame, ocean_mask=ocean, use_ai=False, tracker=cv_mod.CoastalAdaptiveTracker())

        self.assertEqual(int(ocean[360, 200]), 0)  # beach excluded
        self.assertEqual(int(ocean[360, 395]), 0)  # pink surf foam excluded
        self.assertEqual(int(ocean[360, 500]), 0)  # green reef excluded
        self.assertEqual(int(ocean[360, 920]), 255)  # dusk deep ocean segmented
        self.assertEqual(len(fishes), 1)
        self.assertAlmostEqual(fishes[0].cx, 920.0, delta=15.0)
        self.assertAlmostEqual(fishes[0].cy, 300.0, delta=15.0)

    def test_night_bright_rim_fish_detected_while_purple_surf_lace_rejected(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        # Dark night ocean (BGR=(70, 50, 24) -> H~103, S~167, V~70) with shore grass on bottom.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :] = (70, 50, 24)
        frame[500:, :] = (58, 108, 48)  # night grass shore

        # Real underwater night fish: neutral/cyan-shifted bright Fresnel rim (H~102, V~90).
        cv_mod.cv2.ellipse(frame, (620, 240), (24, 12), 0, 0, 360, (86, 62, 32), -1)
        cv_mod.cv2.ellipse(frame, (620, 240), (24, 12), 0, 0, 360, (96, 70, 36), 2)

        # Moonlight purple-indigo surf foam patch (H~107, dH=+4, V~94) -> must be rejected.
        cv_mod.cv2.ellipse(frame, (920, 240), (26, 14), 0, 0, 360, (94, 56, 34), -1)

        ocean = cv_mod.segment_open_ocean(frame, use_ai=False)
        fishes = cv_mod.detect_fish_shadows(frame, ocean_mask=ocean, use_ai=False, tracker=cv_mod.CoastalAdaptiveTracker())

        self.assertEqual(int(ocean[240, 620]), 255)
        self.assertEqual(len(fishes), 1)
        self.assertAlmostEqual(fishes[0].cx, 620.0, delta=15.0)
        self.assertAlmostEqual(fishes[0].cy, 240.0, delta=15.0)

    def test_peak_crimson_plum_sunset_ocean_and_inland_rejection(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        # Peak crimson-plum sunset reflection ocean on top + red sunset beach on bottom.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:380, :] = (50, 54, 78)  # muted low-sat plum sunset ocean (R-B=28, S~92, V=78)
        frame[380:, :] = (48, 62, 142)  # saturated red sunset sand (S~169, R-B=94)
        # Cool dark fish breaking red sky glare in plum sunset ocean.
        cv_mod.cv2.ellipse(frame, (720, 220), (30, 14), 0, 0, 360, (54, 48, 46), -1)

        ocean = cv_mod.segment_open_ocean(frame, use_ai=False)
        fishes = cv_mod.detect_fish_shadows(frame, ocean_mask=ocean, use_ai=False, tracker=cv_mod.CoastalAdaptiveTracker())

        self.assertEqual(int(ocean[220, 720]), 255)
        self.assertEqual(int(ocean[560, 720]), 0)  # red sand excluded
        self.assertEqual(len(fishes), 1)
        self.assertAlmostEqual(fishes[0].cx, 720.0, delta=15.0)

        # Inland beige tiled plaza must never trigger sunset ocean segmentation.
        plaza = np.full((720, 1280, 3), (85, 115, 135), dtype=np.uint8)
        self.assertEqual(int(np.count_nonzero(cv_mod.segment_open_ocean(plaza, use_ai=False))), 0)


class TestCoastalOnlineAdaptation(unittest.TestCase):
    def test_adaptive_tracker_reticle_closed_loop_and_bounds(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        self.assertEqual(tracker.branch_scale("primary"), 1.0)
        self.assertEqual(tracker.branch_scale("night_rim"), 1.0)

        # Confirmed on_target_miss tightens ONLY the offending branch, leaving others untouched.
        miss_res = cv_mod.AimResult(
            "cancelled",
            None,
            (500, 300),
            cancel_reason="on_target_miss",
            target_source="night_rim",
        )
        note = tracker.record_aim_outcome(miss_res, now=10.0)
        self.assertIsNotNone(note)
        self.assertGreater(tracker.branch_scale("night_rim"), 1.05)
        self.assertEqual(tracker.branch_scale("primary"), 1.0)
        self.assertEqual(tracker.branch_scale("dusk_chroma"), 1.0)

        # Out-of-range / timeout cancellations must NOT penalize detector thresholds.
        before_scale = tracker.branch_scale("night_rim")
        tracker.record_aim_outcome(
            cv_mod.AimResult("cancelled", None, (500, 300), cancel_reason="out_of_range", target_source="night_rim"),
            now=12.0,
        )
        tracker.record_aim_outcome(
            cv_mod.AimResult("cancelled", None, (500, 300), cancel_reason="timeout", target_source="night_rim"),
            now=14.0,
        )
        self.assertEqual(tracker.branch_scale("night_rim"), before_scale)

        # Repeated false positives stay strictly capped at MAX_SCALE (1.35).
        for i in range(10):
            tracker.record_aim_outcome(miss_res, now=20.0 + i)
        self.assertAlmostEqual(tracker.branch_scale("night_rim"), tracker.MAX_SCALE, places=4)

        # Confirmed hit_cast relaxes prior branch penalty gently.
        hit_res = cv_mod.AimResult("hit_cast", None, (500, 300), target_source="night_rim")
        tracker.record_aim_outcome(hit_res, now=35.0)
        self.assertLess(tracker.branch_scale("night_rim"), tracker.MAX_SCALE)

        # Prolonged zero-fish patrol over open ocean relaxes global_scale down to MIN_SCALE,
        # while gold respects its stricter GOLD_MIN_SCALE floor.
        t2 = cv_mod.CoastalAdaptiveTracker()
        self.assertIsNone(t2.record_patrol_tick(0.0, ocean_ratio=0.35, had_candidates=False))
        # Turning inland (ocean_ratio < 0.06) resets dry-spell timer and never relaxes.
        self.assertIsNone(t2.record_patrol_tick(25.0, ocean_ratio=0.02, had_candidates=False))
        self.assertEqual(t2.global_scale, 1.0)
        # Sustained ocean patrol without candidates steps global_scale down smoothly.
        for ts in (48.0, 63.0, 78.0, 93.0, 108.0):
            t2.record_patrol_tick(ts, ocean_ratio=0.35, had_candidates=False)
        self.assertAlmostEqual(t2.global_scale, t2.MIN_SCALE, places=4)
        self.assertAlmostEqual(t2.branch_scale("primary"), t2.MIN_SCALE, places=4)
        self.assertAlmostEqual(t2.branch_scale("gold"), t2.GOLD_MIN_SCALE, places=4)

        # A confirmed hit_cast under loosened global_scale retains the working loosened probe.
        t2.record_aim_outcome(cv_mod.AimResult("hit_cast", None, (400, 300), target_source="primary"), now=115.0)
        self.assertAlmostEqual(t2.global_scale, t2.MIN_SCALE, places=4)

        # A false positive immediately reels loosened global_scale back toward 1.0.
        t2.record_aim_outcome(
            cv_mod.AimResult("cancelled", None, (400, 300), cancel_reason="on_target_miss", target_source="primary"),
            now=120.0,
        )
        self.assertGreater(t2.global_scale, t2.MIN_SCALE)
        self.assertGreater(t2.branch_scale("primary"), t2.MIN_SCALE)

        # Mixed-branch rejections must not attribute earlier rejects to a different branch.
        t3 = cv_mod.CoastalAdaptiveTracker()
        cand_day = _fish(400, 300, dist=180, source="day_neutral")
        cand_rim = _fish(420, 310, dist=180, source="night_rim")
        self.assertIsNone(t3.record_verify_result(verified=False, candidate=cand_day, now=1.0))
        self.assertIsNone(t3.record_verify_result(verified=False, candidate=cand_day, now=2.0))
        self.assertIsNone(t3.record_verify_result(verified=False, candidate=cand_rim, now=3.0))
        self.assertEqual(t3.branch_scale("night_rim"), 1.0)
        self.assertEqual(t3.branch_scale("day_neutral"), 1.0)
        # 3 consecutive rejections from the same branch gently tighten only that branch.
        self.assertIsNone(t3.record_verify_result(verified=False, candidate=cand_rim, now=4.0))
        v_note = t3.record_verify_result(verified=False, candidate=cand_rim, now=5.0)
        self.assertIsNotNone(v_note)
        self.assertGreater(t3.branch_scale("night_rim"), 1.0)
        self.assertEqual(t3.branch_scale("primary"), 1.0)
        self.assertEqual(t3.branch_scale("day_neutral"), 1.0)

    def test_aim_and_cast_reticle_reports_cancel_reason_and_rejected_sources(self) -> None:
        clock = [0.0]

        def _sleep(seconds: float) -> None:
            clock[0] += max(0.0, float(seconds))

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=_sleep,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)

        # 1. Strict mode: reticle covers candidate and all 6 hex micro-probe offsets stay dashed -> on_target_miss.
        fake_fish = _fish(400, 300, dist=180, source="night_rim")
        ret_miss = iter([
            CastReticle("miss", 400, 300, 0.9, 0.4, 8, 50),
            CastReticle("miss", 442, 300, 0.9, 0.4, 8, 50),
            CastReticle("miss", 428, 268, 0.9, 0.4, 8, 50),
            CastReticle("miss", 372, 268, 0.9, 0.4, 8, 50),
            CastReticle("miss", 358, 300, 0.9, 0.4, 8, 50),
            CastReticle("miss", 372, 332, 0.9, 0.4, 8, 50),
            CastReticle("miss", 428, 332, 0.9, 0.4, 8, 50),
            CastReticle("red", 900, 300, 0.2, 0.6, 0, 500),
        ])
        coastal_miss = SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(ret_miss, None))
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "segment_open_ocean", return_value=np.ones((720, 1280), dtype=np.uint8) * 255),
            patch.object(cv_mod, "detect_fish_shadows", return_value=[fake_fish]),
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
        ):
            res_miss = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal_miss,
                fvision,
                mode="strict",
                initial_target=fake_fish,
                ocean_side="left",
            )
        self.assertEqual(res_miss.status, "cancelled")
        self.assertEqual(res_miss.cancel_reason, "on_target_miss")
        self.assertEqual(res_miss.target_source, "night_rim")

        # 2. Strict mode: reticle clamped at max radius without moving -> out_of_range.
        far_fish = _fish(120, 160, dist=540, source="primary")
        ret_clamp = iter([
            CastReticle("miss", 450, 320, 0.9, 0.4, 8, 50),
            CastReticle("miss", 450, 320, 0.9, 0.4, 8, 50),
            CastReticle("miss", 450, 320, 0.9, 0.4, 8, 50),
            CastReticle("miss", 450, 320, 0.9, 0.4, 8, 50),
            CastReticle("red", 900, 320, 0.2, 0.6, 0, 500),
        ])
        coastal_clamp = SimpleNamespace(detect_cast_reticle=lambda _f, **_kw: next(ret_clamp, None))
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "segment_open_ocean", return_value=np.ones((720, 1280), dtype=np.uint8) * 255),
            patch.object(cv_mod, "detect_fish_shadows", return_value=[far_fish]),
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
        ):
            res_clamp = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal_clamp,
                fvision,
                mode="strict",
                initial_target=far_fish,
                ocean_side="left",
            )
        self.assertEqual(res_clamp.status, "cancelled")
        self.assertEqual(res_clamp.cancel_reason, "out_of_range")

    def test_ema_ocean_tracks_midnight_and_twilight_gaps_without_land_drift(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # 1. Seed EMA on calm static dark-night ocean, then darken below static B-G/V floors.
        tracker = cv_mod.CoastalAdaptiveTracker()
        for bgr_water in ((62, 44, 10), (54, 38, 8), (46, 31, 6)):
            f = np.zeros((720, 1280, 3), dtype=np.uint8)
            f[:, :380] = (34, 38, 52)  # dark wet sand
            f[:, 380:] = bgr_water
            oc = cv_mod.segment_open_ocean(f, tracker=tracker, use_ai=False)
            self.assertEqual(int(oc[360, 900]), 255)
        self.assertTrue(tracker.ocean_ready)

        # Smoothly darken through dark-night static gaps (B-G < 14 and V < 30) down to V=26
        # with a realistic glowing blue surf ribbon present on every frame.
        for bgr_dark in ((40, 27, 5), (36, 25, 5), (32, 22, 4), (29, 20, 4), (26, 18, 4)):
            midnight = np.zeros((720, 1280, 3), dtype=np.uint8)
            midnight[:, :360] = (24, 28, 34)  # dark wet sand (dimmed with night lighting)
            midnight[:, 360:520] = (22, 26, 32)  # surf zone base
            midnight[:, 520:] = bgr_dark
            cv_mod.cv2.rectangle(midnight, (425, 120), (455, 600), (210, 140, 24), -1)

            static_only = cv_mod.segment_open_ocean(midnight, use_ai=False)
            self.assertEqual(int(static_only[360, 900]), 0)

            ema_ocean = cv_mod.segment_open_ocean(midnight, tracker=tracker, use_ai=False)
            self.assertEqual(tracker.last_ocean_mode, "ema_tracked")
            self.assertEqual(int(ema_ocean[360, 900]), 255)  # ocean smoothly rescued
            self.assertEqual(int(ema_ocean[360, 200]), 0)  # wet sand rejected
            self.assertEqual(int(ema_ocean[360, 440]), 0)  # glowing blue surf rejected

        # Hard anti-land guardrails: abrupt jump to plaza / red sand / grass must return 0.
        for land_bgr in ((85, 115, 135), (48, 62, 142), (58, 108, 48)):
            land = np.full((720, 1280, 3), land_bgr, dtype=np.uint8)
            self.assertEqual(int(np.count_nonzero(cv_mod.segment_open_ocean(land, tracker=tracker, use_ai=False))), 0)

        # 2. Bright transitional twilight gap (V=138 > bright_dusk 128, R/B=0.52 > muted 0.42).
        t_twilight = cv_mod.CoastalAdaptiveTracker()
        for _ in range(3):
            f_bd = np.zeros((720, 1280, 3), dtype=np.uint8)
            f_bd[:, :360] = (68, 62, 138)  # red sunset sand
            f_bd[:, 360:] = (122, 100, 62)  # bright_dusk static ocean (V=122)
            self.assertEqual(int(cv_mod.segment_open_ocean(f_bd, tracker=t_twilight, use_ai=False)[360, 900]), 255)

        gap = np.zeros((720, 1280, 3), dtype=np.uint8)
        gap[:, :360] = (72, 66, 145)  # red sunset sand
        gap[:, 360:430] = (176, 148, 168)  # bright pink surf foam
        gap[:, 430:] = (138, 114, 72)  # transitional twilight gap
        # Cool steel-blue fish silhouette inside the transitional twilight water.
        cv_mod.cv2.ellipse(gap, (920, 320), (36, 16), 0, 0, 360, (144, 110, 46), -1)

        self.assertEqual(int(np.count_nonzero(cv_mod.segment_open_ocean(gap, use_ai=False))), 0)
        gap_ocean = cv_mod.segment_open_ocean(gap, tracker=t_twilight, use_ai=False)
        self.assertEqual(int(gap_ocean[360, 900]), 255)
        self.assertEqual(int(gap_ocean[360, 200]), 0)
        self.assertEqual(int(gap_ocean[360, 395]), 0)
        gap_fishes = cv_mod.detect_fish_shadows(gap, ocean_mask=gap_ocean, tracker=t_twilight, use_ai=False)
        self.assertEqual(len(gap_fishes), 1)
        self.assertEqual(gap_fishes[0].source, "dusk_chroma")
        self.assertAlmostEqual(gap_fishes[0].cx, 920.0, delta=15.0)

    def test_closed_loop_sensitivity_recovers_faint_fish_and_decays_on_lighting_shift(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # Daytime ocean with a slightly faint neutral-hue fish (dv/V = 0.169: below default 0.19,
        # above loosened 0.80x = 0.152) plus a shore-attached shadow that stays rejected.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :340] = (150, 172, 186)  # bright sand
        frame[:, 340:] = (160, 130, 16)  # bright ocean (V=160, G=130)
        cv_mod.cv2.ellipse(frame, (880, 340), (38, 16), 0, 0, 360, (133, 106, 13), -1)
        # Shore-attached dark pier/boulder shadow touching the sand boundary at x=340.
        cv_mod.cv2.rectangle(frame, (340, 220), (430, 280), (90, 70, 8), -1)

        ocean = cv_mod.segment_open_ocean(frame, use_ai=False)
        self.assertEqual(len(cv_mod.detect_fish_shadows(frame, ocean_mask=ocean, use_ai=False, tracker=cv_mod.CoastalAdaptiveTracker())), 0)

        tracker = cv_mod.CoastalAdaptiveTracker(global_scale=0.80)
        found = cv_mod.detect_fish_shadows(frame, ocean_mask=ocean, tracker=tracker, use_ai=False)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].source, "day_neutral")
        self.assertAlmostEqual(found[0].cx, 880.0, delta=15.0)

        # Tighten day_neutral via simulated on_target_miss -> borderline patch suppressed again.
        tracker.record_aim_outcome(
            cv_mod.AimResult("cancelled", None, (880, 340), cancel_reason="on_target_miss", target_source="day_neutral"),
            now=10.0,
        )
        tracker.record_aim_outcome(
            cv_mod.AimResult("cancelled", None, (880, 340), cancel_reason="on_target_miss", target_source="day_neutral"),
            now=12.0,
        )
        self.assertGreater(tracker.branch_scale("day_neutral"), 1.0)
        self.assertEqual(len(cv_mod.detect_fish_shadows(frame, ocean_mask=ocean, tracker=tracker, use_ai=False)), 0)

        # Significant lighting shift (day V=160 -> night V=66) decays stale branch penalty halfway to 1.0.
        day_f = np.full((720, 1280, 3), (160, 130, 16), dtype=np.uint8)
        cv_mod.segment_open_ocean(day_f, tracker=tracker, use_ai=False)
        penalized_bias = tracker.branch_bias["day_neutral"]
        self.assertGreater(penalized_bias, 1.10)

        night_f = np.full((720, 1280, 3), (66, 46, 12), dtype=np.uint8)
        for _ in range(4):
            cv_mod.segment_open_ocean(night_f, tracker=tracker, use_ai=False)
        self.assertLess(tracker.branch_bias["day_neutral"], penalized_bias)
        self.assertGreaterEqual(tracker.branch_bias["day_neutral"], 1.0)


class TestFishingPerformanceAndReliability(unittest.TestCase):
    def test_detect_bite_fast_path_matches_all_scales(self) -> None:
        if not hasattr(fv_mod.cv2, "matchTemplate"):
            self.skipTest("requires real OpenCV runtime")
        vision = fv_mod.FishingVision()
        if not vision.bite_ready:
            self.skipTest("requires bite_icon.png resource")

        # Calm ocean + warm beach without bite icon -> None.
        bg = np.zeros((720, 1280, 3), dtype=np.uint8)
        bg[:, :420] = (90, 130, 185)  # warm sand
        bg[:, 420:] = (140, 110, 20)  # deep water
        self.assertIsNone(vision.detect_bite(bg))

        # Composite real bite_icon.png at every configured scale -> exact hit.
        bite_raw = fv_mod.cv2.imdecode(
            np.fromfile(str(fv_mod.RESOURCE / "image" / "fishing" / "bite_icon.png"), dtype=np.uint8),
            fv_mod.cv2.IMREAD_UNCHANGED,
        )
        bh, bw = bite_raw.shape[:2]
        for scale in fv_mod.BITE_SCALES:
            frame = bg.copy()
            sw = max(8, int(round(bw * scale)))
            sh = max(8, int(round(bh * scale)))
            interp = fv_mod.cv2.INTER_AREA if scale < 1.0 else fv_mod.cv2.INTER_CUBIC
            icon = fv_mod.cv2.resize(bite_raw, (sw, sh), interpolation=interp)
            alpha = icon[:, :, 3:4].astype(np.float32) / 255.0
            roi = frame[280 : 280 + sh, 640 : 640 + sw].astype(np.float32)
            frame[280 : 280 + sh, 640 : 640 + sw] = np.clip(
                icon[:, :, :3] * alpha + roi * (1.0 - alpha), 0, 255
            ).astype(np.uint8)
            hit = vision.detect_bite(frame)
            self.assertIsNotNone(hit, f"missed bite_icon at scale={scale}")
            self.assertLessEqual(abs(hit.box[0] - 640), 3)
            self.assertLessEqual(abs(hit.box[1] - 280), 3)

    def test_retract_cast_and_wait_polls_until_tool_visible(self) -> None:
        clicks: list[int] = []
        vis_seq = iter([False, False, True])
        rt = SimpleNamespace(
            stopped=False,
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=lambda _s: None,
        )
        adapter = SimpleNamespace(click_mouse=lambda btn, seconds=0.08: clicks.append(btn))
        vision = SimpleNamespace(tool_tab_ready=True, rod_action_ready=False, is_tool_visible=lambda _f: next(vis_seq, True))

        ok = fv_mod.retract_cast_and_wait(rt, adapter, vision, timeout_s=2.4, retries=2)
        self.assertTrue(ok)
        self.assertEqual(clicks, [0])

    def test_unfocused_release_mouse_posts_background_left_up(self) -> None:
        from obsyc.agent.navigation.controller import Win32ForegroundInput, _WM_LBUTTONUP

        posted: list[tuple[int, int, int, int]] = []
        forced: list[int] = []
        fi = object.__new__(Win32ForegroundInput)
        fi.buttons = {0}
        fi.hwnd = 12345
        fi._bg_left_lparam = (360 << 16) | 640
        fi.foreground = lambda: False
        fi.force_mouse_up = lambda btn: forced.append(btn)
        fi.user32 = SimpleNamespace(
            IsWindow=lambda _h: True,
            PostMessageW=lambda h, m, w, l: posted.append((h, m, w, l)) or 1,
        )

        fi.release_mouse(0)
        self.assertEqual(forced, [0])
        self.assertEqual(posted, [(12345, _WM_LBUTTONUP, 0, (360 << 16) | 640)])
        self.assertNotIn(0, fi.buttons)

    def test_dark_night_ocean_horizon_haze_expands_without_daytime_reef_bleed(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # 1. Deep-night ocean with nearshore R/B=0.21 (~102k px > 20k strict gate)
        #    and outer hazy deep ocean R/B=0.27 (~360k px) must not slice off the outer ocean.
        night = np.zeros((720, 1280, 3), dtype=np.uint8)
        night[420:, :] = (56, 86, 48)  # dark night shoreline grass
        night[340:420, :] = (72, 46, 15)  # nearshore deep ocean: R/B=0.208, V=72, B-G=26
        night[:340, :] = (82, 54, 22)  # outer hazy deep ocean: R/B=0.268, V=82, B-G=28
        oc_night = cv_mod.segment_open_ocean(night, use_ai=False)
        self.assertEqual(int(oc_night[180, 640]), 255)
        self.assertEqual(int(oc_night[380, 640]), 255)
        self.assertEqual(int(oc_night[560, 640]), 0)
        self.assertGreater(int(np.count_nonzero(oc_night)), 350000)

        # 2. Partial dark-night haze split (> 50% nearshore < 0.24, ~35% offshore 0.27)
        #    cannot reach 2x muted area, yet must still recover the dark deep-navy outer water.
        partial_night = np.zeros((720, 1280, 3), dtype=np.uint8)
        partial_night[:, :580] = (56, 86, 48)  # dark night shoreline grass
        partial_night[:, 580:980] = (80, 54, 15)  # nearshore deep ocean: R/B=0.188 (~288k px)
        partial_night[:, 980:] = (79, 50, 21)  # outer hazy deep ocean: R/B=0.266 (~216k px)
        oc_partial = cv_mod.segment_open_ocean(partial_night, use_ai=False)
        self.assertEqual(int(oc_partial[360, 1140]), 255)
        self.assertGreater(int(np.count_nonzero(oc_partial)), 450000)

        # 3a. Bright sunlit daytime ocean (V=168) extends smoothly into calm luminous turquoise
        #     nearshore water (V=174, R/B=0.282) so shallow daytime fish shadows stay visible.
        day = np.zeros((720, 1280, 3), dtype=np.uint8)
        day[460:, :] = (110, 155, 185)  # sunlit beach
        day[240:460, :] = (174, 156, 49)  # smooth sunlit turquoise nearshore water
        day[:240, :] = (168, 138, 24)  # deep sunlit ocean: V=168, R/B=0.143, B-G=30
        oc_day = cv_mod.segment_open_ocean(day, use_ai=False)
        self.assertEqual(int(oc_day[120, 640]), 255)
        self.assertEqual(int(oc_day[360, 640]), 255)

        # 3b. Dimmer overcast ocean (V=136) still rejects shallow turquoise reef bands so
        #     overcast seagrass/reef shadows are never swallowed into the ocean mask.
        overcast = np.zeros((720, 1280, 3), dtype=np.uint8)
        overcast[460:, :] = (100, 132, 150)
        overcast[240:460, :] = (138, 126, 44)  # overcast shallow reef: R/B=0.319
        overcast[:240, :] = (136, 110, 22)  # overcast deep ocean: V=136, R/B=0.162
        oc_ov = cv_mod.segment_open_ocean(overcast, use_ai=False)
        self.assertEqual(int(oc_ov[120, 640]), 255)
        self.assertEqual(int(oc_ov[360, 640]), 0)

        # 4. Bright glowing surf/reef crevice (+35 V above dark ocean median) must not trigger
        #    the dark-shadow primary branch even if darker than its bright turquoise surround.
        surf_pocket = np.zeros((720, 1280, 3), dtype=np.uint8)
        surf_pocket[:, :420] = (62, 68, 92)  # wet sand
        surf_pocket[:, 420:760] = (145, 122, 16)  # bright shallow turquoise band
        surf_pocket[:, 760:] = (76, 48, 12)  # dark night ocean (ocean_v_med ~ 76)
        cv_mod.cv2.ellipse(surf_pocket, (590, 320), (26, 16), 0, 0, 360, (118, 84, 14), -1)
        oc_sp = np.zeros((720, 1280), dtype=np.uint8)
        oc_sp[:, 420:] = 255
        self.assertEqual(len(cv_mod.detect_fish_shadows(surf_pocket, ocean_mask=oc_sp, use_ai=False, tracker=cv_mod.CoastalAdaptiveTracker())), 0)

        # 5. Isolated floating starlight specks and bright fish rim highlights must not get
        #    punched out of the ocean mask by glow_surf while real large surf bands stay excluded;
        #    neutral-hue dark fish shadows in dark-navy night ocean must also be detected.
        night_star = np.zeros((720, 1280, 3), dtype=np.uint8)
        night_star[:, :420] = (62, 68, 92)  # wet sand
        night_star[:, 420:] = (84, 54, 14)  # deep navy night ocean (V=84, G=54)
        # Real glowing blue surf ribbon near shore (large continuous band -> must be excluded).
        cv_mod.cv2.rectangle(night_star, (440, 120), (470, 620), (190, 115, 22), -1)
        # Small floating starlight speck in open ocean (must NOT punch a hole).
        cv_mod.cv2.circle(night_star, (820, 310), 4, (220, 175, 110), -1)
        # Neutral-hue dark night fish (V=60, G=38 -> 29% darker, same H ~ 104).
        cv_mod.cv2.ellipse(night_star, (960, 360), (34, 16), 0, 0, 360, (60, 38, 10), -1)
        oc_ns = cv_mod.segment_open_ocean(night_star, use_ai=False)
        self.assertEqual(int(oc_ns[360, 455]), 0)  # real glowing surf ribbon excluded
        self.assertEqual(int(oc_ns[310, 820]), 255)  # floating starlight speck stays ocean
        ns_fishes = cv_mod.detect_fish_shadows(night_star, ocean_mask=oc_ns, use_ai=False, tracker=cv_mod.CoastalAdaptiveTracker())
        self.assertTrue(any(abs(f.cx - 960) <= 20 and abs(f.cy - 360) <= 20 for f in ns_fishes))

    def test_strict_cancel_off_water_waits_for_flight_and_retracts_cleanly(self) -> None:
        fake_clock = [100.0]

        def _sleep(sec: float) -> None:
            fake_clock[0] += sec

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=_sleep,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        clicks: list[float] = []
        adapter = SimpleNamespace(
            release=lambda: None,
            check=lambda: None,
            click_mouse=lambda btn, seconds=0.08: clicks.append(fake_clock[0]),
        )
        # Simulate accidental empty cast: tool stays hidden during 1.05s flight + 1st poll after
        # retract click, then returns visible after retract animation finishes.
        vis_checks = {"n": 0}

        def _is_tool_vis(_frame) -> bool:
            vis_checks["n"] += 1
            return bool(clicks) and vis_checks["n"] >= len(clicks) + 8

        fvision = SimpleNamespace(tool_tab_ready=True, rod_action_ready=False, is_tool_visible=_is_tool_vis)
        far_fish = _fish(1020, 380, dist=400, source="night_rim")
        # Reticle stays clamped on water (never reaches "red" during cancel drag).
        coastal = SimpleNamespace(
            detect_cast_reticle=lambda _f, **kw: CastReticle("miss", 860, 380, 0.9, 0.4, 8, 50)
        )
        release_t = [0.0]

        def _set_hold(_adapter, down: bool, **_kw) -> bool:
            if not down:
                release_t[0] = fake_clock[0]
            return True

        with (
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: fake_clock[0]),
            patch.object(fv_mod, "set_left_hold", side_effect=_set_hold),
            patch.object(cv_mod, "segment_open_ocean", return_value=np.ones((720, 1280), dtype=np.uint8) * 255),
            patch.object(cv_mod, "detect_fish_shadows", return_value=[far_fish]),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal,
                fvision,
                mode="strict",
                initial_target=far_fish,
                ocean_side="right",
            )

        self.assertEqual(res.status, "cancelled")
        self.assertEqual(res.cancel_reason, "out_of_range")
        # Must wait >= 1.0s after LMB release before clicking retract (never mid-air at 0.45s),
        # and only click once since polling waits for the retract animation to complete.
        self.assertEqual(len(clicks), 1)
        self.assertGreaterEqual(clicks[0] - release_t[0], 1.0)

    def test_moonlit_teal_inland_grass_rejected_without_breaking_daytime_turquoise_ocean(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # 1. Moonlit night beach sand (cool purple-mauve, B > G) next to textured teal-blue
        #    inland grass (H ~ 94, B-G ~ 14, high-frequency grass blade micro-texture):
        #    must return 0 ocean both cold-start and with an active night-ocean EMA tracker.
        rng = np.random.default_rng(7)
        night_grass = np.zeros((720, 1280, 3), dtype=np.uint8)
        night_grass[:, :600] = (158, 125, 130)  # cool purple-mauve night sand
        blade_noise = rng.integers(-6, 7, size=(720, 680), dtype=np.int16)
        night_grass[:, 600:, 0] = np.clip(124 + blade_noise, 0, 255).astype(np.uint8)
        night_grass[:, 600:, 1] = np.clip(110 + blade_noise, 0, 255).astype(np.uint8)
        night_grass[:, 600:, 2] = 20  # H=94, B-G=14, R/B=0.16, textured blades
        self.assertEqual(int(np.count_nonzero(cv_mod.segment_open_ocean(night_grass, use_ai=False))), 0)

        tracker = cv_mod.CoastalAdaptiveTracker()
        night_ocean = np.zeros((720, 1280, 3), dtype=np.uint8)
        night_ocean[:, :520] = (145, 115, 120)
        night_ocean[:, 520:] = (88, 58, 16)  # deep navy night ocean (H=104, B-G=30)
        for _ in range(4):
            self.assertGreater(int(np.count_nonzero(cv_mod.segment_open_ocean(night_ocean, tracker=tracker, use_ai=False))), 300000)
        self.assertEqual(int(np.count_nonzero(cv_mod.segment_open_ocean(night_grass, tracker=tracker, use_ai=False))), 0)

        # 2. Sunlit daytime turquoise ocean (same H ~ 94, B-G ~ 14, smooth water next to warm
        #    golden beach sand R > B + 15) must remain fully segmented.
        day_turq = np.zeros((720, 1280, 3), dtype=np.uint8)
        day_turq[:, :600] = (80, 135, 175)  # warm sunlit golden sand (R > B + 15)
        day_turq[:, 600:] = (138, 124, 24)  # smooth sunlit turquoise ocean (H=94, B-G=14)
        oc_dt = cv_mod.segment_open_ocean(day_turq, use_ai=False)
        self.assertEqual(int(oc_dt[360, 960]), 255)
        self.assertGreater(int(np.count_nonzero(oc_dt)), 400000)

        # 3. Shallow underwater night seagrass (H ~ 96, B-G ~ 18, textured blades, next to cool
        #    night sand, yet water absorbs red so R ~ 1 and S ~ 252) must stay segmented as ocean.
        night_seagrass = np.zeros((720, 1280, 3), dtype=np.uint8)
        night_seagrass[:, :600] = (145, 118, 124)  # cool purple-mauve night sand
        sg_noise = rng.integers(-6, 7, size=(720, 680), dtype=np.int16)
        night_seagrass[:, 600:, 0] = np.clip(108 + sg_noise, 0, 255).astype(np.uint8)
        night_seagrass[:, 600:, 1] = np.clip(90 + sg_noise, 0, 255).astype(np.uint8)
        night_seagrass[:, 600:, 2] = 1  # underwater red absorption -> S ~ 253, R/B ~ 0.01
        oc_sg = cv_mod.segment_open_ocean(night_seagrass, use_ai=False)
        self.assertEqual(int(oc_sg[360, 960]), 255)
        self.assertGreater(int(np.count_nonzero(oc_sg)), 400000)

    def test_gold_branch_excludes_player_overhead_nameplate_and_night_rim_rejects_fireflies(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # Deep-night ocean covering the upper-right/center where the player wades in shallow water.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :] = (80, 52, 14)  # calm dark night ocean (V=80, S=210, H=104)
        oc = np.full((720, 1280), 255, dtype=np.uint8)

        # 1. Yellow floating overhead nameplate directly above player_xy=(640, 420) at (640, 298)
        #    must NOT trigger a false gold fish, while a real gold fish at (920, 220) MUST trigger.
        cv_mod.cv2.rectangle(frame, (628, 290), (652, 306), (170, 236, 220), -1)
        cv_mod.cv2.ellipse(frame, (920, 220), (26, 14), 0, 0, 360, (165, 224, 204), 3)

        # 2. Tiny isolated glowing firefly speck (< 45 px) at (320, 340) must NOT trigger night_rim.
        cv_mod.cv2.circle(frame, (320, 340), 3, (112, 82, 24), -1)

        # 3. Real crisp night_rim fish silhouette at (420, 240) must still be detected.
        cv_mod.cv2.ellipse(frame, (420, 240), (28, 12), 0, 0, 360, (108, 76, 22), 4)

        fishes = cv_mod.detect_fish_shadows(frame, ocean_mask=oc, use_ai=False, tracker=cv_mod.CoastalAdaptiveTracker())
        self.assertFalse(
            any(abs(f.cx - 640) <= 45 and abs(f.cy - 298) <= 30 for f in fishes),
            f"player nameplate falsely detected as fish: {fishes}",
        )
        self.assertTrue(
            any(f.is_gold and abs(f.cx - 920) <= 25 and abs(f.cy - 220) <= 25 for f in fishes),
            f"real gold fish missed: {fishes}",
        )
        self.assertFalse(
            any(abs(f.cx - 320) <= 20 and abs(f.cy - 340) <= 20 for f in fishes),
            f"tiny firefly speck falsely detected as night_rim fish: {fishes}",
        )
        self.assertTrue(
            any(f.source == "night_rim" and abs(f.cx - 420) <= 25 and abs(f.cy - 240) <= 25 for f in fishes),
            f"real night_rim fish missed: {fishes}",
        )

    def test_aim_reticle_solid_hit_immediate_no_self_chase_and_night_ring_classification(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # 1. Active glowing cast reticle on dark night water must be excluded when exclude_xy
        #    is provided so aim_and_cast_reticle never chases its own ring into empty water.
        night = np.full((720, 1280, 3), (78, 50, 14), dtype=np.uint8)
        oc = np.full((720, 1280), 255, dtype=np.uint8)
        cv_mod.cv2.ellipse(night, (500, 348), (58, 36), 0, 0, 360, (195, 175, 130), 3)
        cv_mod.cv2.circle(night, (500, 340), 10, (230, 220, 195), -1)
        cv_mod.cv2.ellipse(night, (500, 348), (64, 40), 0, 0, 360, (112, 80, 24), 4)
        self.assertEqual(cv_mod.detect_fish_shadows(night, ocean_mask=oc, exclude_xy=(500.0, 348.0), tracker=cv_mod.CoastalAdaptiveTracker()), [])

        # 2. A dashed ring over a faint translucent circular glow halo (~125) on dark night water
        #    must stay "miss" (never false "hit"), while a bright solid ring classifies as "hit".
        cv_vis = cv_mod.CoastalVision()
        solid_img = np.full((240, 240, 3), (78, 50, 14), dtype=np.uint8)
        cv_mod.cv2.ellipse(solid_img, (120, 120), (58, 36), 0, 0, 360, (220, 210, 185), 3)
        cv_mod.cv2.circle(solid_img, (120, 112), 8, (220, 215, 200), -1)
        solid_ret = cv_vis._classify_bobber_ring(
            cv_mod.cv2.cvtColor(solid_img, cv_mod.cv2.COLOR_BGR2HSV), 0, 0, 0.85, 1.0, 120, 112
        )
        self.assertIsNotNone(solid_ret)
        self.assertEqual(solid_ret.state, "hit")

        dashed_img = np.full((240, 240, 3), (78, 50, 14), dtype=np.uint8)
        # Faint translucent base halo connecting dashes (ring_map ~ 125 < 145) + bright dashes.
        cv_mod.cv2.ellipse(dashed_img, (120, 120), (58, 36), 0, 0, 360, (160, 142, 95), 3)
        for k in range(10):
            a0 = int(k * 36)
            cv_mod.cv2.ellipse(dashed_img, (120, 120), (58, 36), 0, a0, a0 + 16, (220, 210, 185), 3)
        cv_mod.cv2.circle(dashed_img, (120, 112), 8, (220, 215, 200), -1)
        dashed_ret = cv_vis._classify_bobber_ring(
            cv_mod.cv2.cvtColor(dashed_img, cv_mod.cv2.COLOR_BGR2HSV), 0, 0, 0.85, 1.0, 120, 112
        )
        self.assertIsNotNone(dashed_ret)
        self.assertEqual(dashed_ret.state, "miss")

        # 3. When a solid ring appears during aim, aim_and_cast_reticle must release immediately
        #    without calling detect_fish_shadows or moving away into empty water.
        fake_clock = [10.0]

        def _sleep(sec: float) -> None:
            fake_clock[0] += sec

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=_sleep,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        moves: list[tuple[int, int]] = []
        fish_calls = {"n": 0}
        ret_seq = iter([
            CastReticle("miss", 620, 340, 0.9, 0.45, 20, 120),
            CastReticle("hit", 540, 340, 0.95, 0.96, 0, 195),
        ])
        coastal = SimpleNamespace(detect_cast_reticle=lambda _f, **kw: next(ret_seq, None))

        def _count_fish(_f, **_kw):
            fish_calls["n"] += 1
            return [_fish(480, 340, dist=180)]

        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: (moves.append((dx, dy)), True)[1]),
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: fake_clock[0]),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "segment_open_ocean", return_value=oc),
            patch.object(cv_mod, "detect_fish_shadows", side_effect=_count_fish),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal,
                fvision,
                mode="strict",
                initial_target=_fish(480, 340, dist=180),
                ocean_side="left",
            )

        self.assertEqual(res.status, "hit_cast")
        self.assertEqual(res.drop_xy, (540, 340))
        self.assertEqual(res.ring_diag, (0.96, 0, 195))
        self.assertIsNotNone(res.aim_frame)
        self.assertEqual(len(moves), 1)
        self.assertEqual(fish_calls["n"], 1)  # Did NOT re-scan fish once solid hit arrived.

    def test_coastal_sample_jpeg_metadata_roundtrip_and_ground_truth_events(self) -> None:
        if not hasattr(cv_mod.cv2, "imencode"):
            self.skipTest("requires real OpenCV runtime")
        from obsyc.agent import coastal_samples as cs_mod

        img = np.full((120, 160, 3), (90, 60, 20), dtype=np.uint8)
        ok, buf = cv_mod.cv2.imencode(".jpg", img, [int(cv_mod.cv2.IMWRITE_JPEG_QUALITY), 85])
        self.assertTrue(ok)
        raw_jpg = buf.tobytes()
        self.assertIsNone(cs_mod.read_sample_metadata(raw_jpg))

        meta = {
            "event": "reticle_hit",
            "lighting": "night_bright",
            "target_xy": [265.0, 325.0],
            "box": [240, 305, 52, 40],
            "source": "night_rim",
            "is_gold": False,
            "ring": {"cov": 0.92, "tr": 4, "ib": 195},
        }
        tagged = cs_mod.embed_sample_metadata(raw_jpg, meta)
        self.assertTrue(tagged.startswith(b"\xff\xd8") and tagged.endswith(b"\xff\xd9"))
        self.assertEqual(cs_mod.read_sample_metadata(tagged), meta)

        decoded = cv_mod.cv2.imdecode(np.frombuffer(tagged, dtype=np.uint8), cv_mod.cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape, img.shape)

        for ev in ("reticle_hit", "reticle_miss", "reticle_timeout"):
            self.assertIn(ev, cs_mod._VALID_EVENTS)

        # Decode miHoYo bit-30 auto-default graphics preset flag and test shore biome palette summary.
        self.assertEqual(cs_mod._decode_preset_flag(0x40000002), (2, True))
        self.assertEqual(cs_mod._decode_preset_flag(1), (1, False))

        # Lush green coast (禾夏草滩-like) vs warm terracotta/sand coast (塔法/沙滩-like) vs snow.
        green_shore = np.zeros((360, 640, 3), dtype=np.uint8)
        green_shore[:, :320] = (170, 145, 20)   # deep ocean left
        green_shore[:, 320:] = (75, 165, 90)    # lush green meadow right
        p_green = cs_mod._scene_shore_palette(green_shore)
        self.assertIsNotNone(p_green)
        self.assertGreater(p_green["green_r"], 0.85)
        self.assertLess(p_green["warm_r"], 0.1)

        warm_shore = np.zeros((360, 640, 3), dtype=np.uint8)
        warm_shore[:, :320] = (170, 145, 20)    # deep ocean left
        warm_shore[:, 320:] = (70, 125, 185)    # warm ochre/terracotta sand right
        p_warm = cs_mod._scene_shore_palette(warm_shore)
        self.assertIsNotNone(p_warm)
        self.assertGreater(p_warm["warm_r"], 0.85)
        self.assertLess(p_warm["green_r"], 0.1)

        snow_shore = np.zeros((360, 640, 3), dtype=np.uint8)
        snow_shore[:, :320] = (170, 145, 20)    # deep ocean left
        snow_shore[:, 320:] = (232, 226, 220)   # bright snow right
        p_snow = cs_mod._scene_shore_palette(snow_shore)
        self.assertIsNotNone(p_snow)
        self.assertGreater(p_snow["snow_r"], 0.85)

    def test_night_reef_step_and_indigo_wave_lace_rejected_while_slate_sunset_fish_detected(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # 1. Night ocean with a 1D bright-shallow-to-dark-deep reef step and an indigo-shifted
        #    surface wave crest: neither may trigger primary or night_rim, while a real 2D
        #    dark fish silhouette and a real cyan-shifted night_rim fish MUST trigger.
        night = np.zeros((720, 1280, 3), dtype=np.uint8)
        night[:, :450] = (128, 108, 12)  # brighter shallow night shelf (left)
        night[:, 450:] = (84, 58, 12)    # deeper darker night ocean (right)
        oc_n = np.full((720, 1280), 255, dtype=np.uint8)
        # Indigo-shifted surface wave lace (H > bg_H) at (900, 180) must be rejected by night_rim.
        cv_mod.cv2.ellipse(night, (900, 180), (26, 12), 0, 0, 360, (112, 68, 22), 4)
        # Real cyan-shifted night_rim fish (H <= bg_H) at (760, 360) must be detected.
        cv_mod.cv2.ellipse(night, (760, 360), (26, 12), 0, 0, 360, (112, 82, 22), 4)
        # Real 2D dark primary fish at (260, 320) in shallow night water must be detected.
        cv_mod.cv2.ellipse(night, (260, 320), (24, 14), 0, 0, 360, (96, 56, 8), -1)

        dets_n = cv_mod.detect_fish_shadows(night, ocean_mask=oc_n, use_ai=False, tracker=cv_mod.CoastalAdaptiveTracker())
        self.assertFalse(
            any(420 <= f.cx <= 500 for f in dets_n),
            f"1D reef drop-off step falsely detected as fish: {dets_n}",
        )
        self.assertFalse(
            any(abs(f.cx - 900) <= 40 and abs(f.cy - 180) <= 35 for f in dets_n),
            f"indigo surface wave lace falsely detected as night_rim fish: {dets_n}",
        )
        self.assertTrue(
            any(f.source == "night_rim" and abs(f.cx - 760) <= 30 and abs(f.cy - 360) <= 30 for f in dets_n),
            f"real cyan night_rim fish missed: {dets_n}",
        )
        self.assertTrue(
            any(abs(f.cx - 260) <= 30 and abs(f.cy - 320) <= 30 for f in dets_n),
            f"real 2D dark night fish missed: {dets_n}",
        )

        # 2. Dark moonlit beach sand (H ~ 114, S ~ 28, V ~ 77, B - G ~ 6) must NOT pass dusk_ocean.
        dark_sand = np.full((720, 1280, 3), (77, 71, 63), dtype=np.uint8)
        self.assertEqual(int(np.count_nonzero(cv_mod.segment_open_ocean(dark_sand, use_ai=False))), 0)

        # 3. Slate-sunset ocean (R/B ~ 0.80, B - G ~ 9) MUST segment as ocean and detect a dark fish.
        slate = np.full((720, 1280, 3), (96, 87, 77), dtype=np.uint8)
        cv_mod.cv2.ellipse(slate, (640, 260), (22, 13), 0, 0, 360, (56, 49, 44), -1)
        oc_s = cv_mod.segment_open_ocean(slate, use_ai=False)
        self.assertGreater(int(np.count_nonzero(oc_s)), 500000)
        dets_s = cv_mod.detect_fish_shadows(slate, ocean_mask=oc_s, use_ai=False, tracker=cv_mod.CoastalAdaptiveTracker())
        self.assertTrue(
            any(f.source == "dusk_chroma" and abs(f.cx - 640) <= 30 and abs(f.cy - 260) <= 30 for f in dets_s),
            f"dark fish in slate-sunset ocean missed: {dets_s}",
        )


class TestBazaarCompetitionAvoidance(unittest.TestCase):
    def _make_bazaar_scene(self) -> np.ndarray:
        """Build a synthetic 1280x720 Galactic Bazaar royal-blue canal + right-side bridge scene."""
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[75:410, :] = (145, 95, 4)     # royal-blue artificial canal (H~100, S~248, R=4)
        frame[410:, :] = (165, 160, 175)    # stone plaza + curb below canal
        frame[:75, :] = (120, 130, 140)     # top plaza / HUD band
        # Periwinkle-indigo bridge deck on the right (H~116, S~155, V~205, R~80).
        frame[90:520, 960:1240] = (205, 110, 80)
        return frame

    def test_detect_bazaar_other_player_cast_vision_invariants(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        from obsyc.agent import bazaar_fishing_vision as bv_mod

        base = self._make_bazaar_scene()
        # 1. Clean canal with floating white nickname glyphs + dark UI toast must NOT trigger.
        clean = base.copy()
        # Three small disconnected white glyph boxes (simulating "总常哭" overhead nickname).
        for gx in (760, 780, 800):
            cv_mod.cv2.rectangle(clean, (gx, 210), (gx + 14, 226), (240, 240, 240), 1)
        # Dark pill toast banner with bright white text over canal water.
        cv_mod.cv2.rectangle(clean, (510, 165), (750, 205), (42, 42, 42), -1)
        cv_mod.cv2.line(clean, (535, 185), (725, 185), (242, 242, 242), 2)
        self.assertIsNone(bv_mod.detect_bazaar_other_player_cast(clean, active_side="left"))

        # 2. Another player's curved pure-white fishing line on the active side triggers "line".
        with_line = base.copy()
        pts = np.array([[360, 175], [415, 225], [480, 255], [525, 248]], dtype=np.int32)
        cv_mod.cv2.polylines(with_line, [pts], False, (248, 248, 248), 2, cv_mod.cv2.LINE_AA)
        hit_line = bv_mod.detect_bazaar_other_player_cast(with_line, active_side="left")
        self.assertIsNotNone(hit_line)
        self.assertEqual(hit_line.kind, "line")

        # 3. Cast strictly on the opposite side of the bridge is ignored when active_side="left".
        opp_side = base.copy()
        opp_side[90:520, 740:980] = (205, 110, 80)  # place bridge in mid-right, canal on both sides
        opp_side[90:410, 980:1260] = (145, 95, 4)
        cv_mod.cv2.line(opp_side, (1040, 170), (1180, 270), (248, 248, 248), 2, cv_mod.cv2.LINE_AA)
        self.assertIsNone(bv_mod.detect_bazaar_other_player_cast(opp_side, active_side="left"))
        self.assertIsNotNone(bv_mod.detect_bazaar_other_player_cast(opp_side, active_side="right"))

        # 4. Coral-red floating bobber triggers "bobber" even when line checking is disabled.
        with_bob = base.copy()
        cv_mod.cv2.circle(with_bob, (470, 235), 7, (70, 90, 235), -1)
        hit_bob = bv_mod.detect_bazaar_other_player_cast(
            with_bob, active_side="left", allow_line_check=False
        )
        self.assertIsNotNone(hit_bob)
        self.assertEqual(hit_bob.kind, "bobber")

        # 5. Our own aiming reticle + aim corridor is cleanly masked out (zero self-trigger),
        #    while another player's line outside our reticle still triggers immediately.
        own_aim = base.copy()
        rx, ry = 520, 245
        cv_mod.cv2.ellipse(own_aim, (rx, ry), (64, 42), 0, 0, 360, (245, 245, 245), 3)
        cv_mod.cv2.line(own_aim, (640, 385), (rx, ry), (245, 245, 245), 2)
        aim_cache = bv_mod.build_bazaar_other_cast_cache(own_aim, active_side="left", aiming=True)
        self.assertIsNotNone(aim_cache)
        self.assertIsNone(
            bv_mod.detect_bazaar_other_player_cast(
                own_aim,
                active_side="left",
                exclude_reticle_xy=(float(rx), float(ry)),
                cache=aim_cache,
            )
        )
        # With allow_line_check=False (transient ret is None), own white reticle never self-triggers.
        self.assertIsNone(
            bv_mod.detect_bazaar_other_player_cast(
                own_aim,
                active_side="left",
                allow_line_check=False,
                cache=aim_cache,
            )
        )
        # Adding another player's cast line on the left (outside top-left quest panel) triggers during aiming.
        both_aim = own_aim.copy()
        cv_mod.cv2.line(both_aim, (395, 160), (505, 260), (248, 248, 248), 2, cv_mod.cv2.LINE_AA)
        hit_during_aim = bv_mod.detect_bazaar_other_player_cast(
            both_aim,
            active_side="left",
            exclude_reticle_xy=(float(rx), float(ry)),
            cache=aim_cache,
        )
        self.assertIsNotNone(hit_during_aim)
        self.assertEqual(hit_during_aim.kind, "line")

        # Left-side quest tracker icons / yellow progress text (inside x<384, y<270) must never
        # trigger false gold-fish or other-player bobber detections.
        quest_hud = base.copy()
        cv_mod.cv2.circle(quest_hud, (314, 231), 7, (40, 145, 240), -1)  # orange quest bag icon
        cv_mod.cv2.rectangle(quest_hud, (300, 192), (370, 212), (95, 225, 235), -1)  # yellow quest text
        self.assertIsNone(bv_mod.detect_bazaar_other_player_cast(quest_hud, active_side="left"))
        self.assertEqual(
            [f for f in bv_mod.detect_bazaar_canal_fish(quest_hud, active_side="left") if f.is_gold],
            [],
        )

    def test_aim_and_cast_reticle_abort_check_cancels_without_opportunistic_hit(self) -> None:
        target = _fish(480, 260, dist=200, source="primary")
        # Even though the reticle starts on "hit" AND crosses another "hit" while dragging down,
        # abort_check must cancel strictly onto "red" dry land without ever casting.
        ret_seq = iter([
            CastReticle("hit", 480, 260, 0.95, 0.96, 0, 200),
            CastReticle("hit", 480, 340, 0.95, 0.94, 0, 190),
            CastReticle("red", 480, 440, 0.20, 0.65, 0, 500),
        ])
        coastal = SimpleNamespace(detect_cast_reticle=lambda _f, **kw: next(ret_seq, None))
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=lambda _s: None,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=True, rod_action_ready=False, is_tool_visible=lambda _f: True)
        moves: list[tuple[int, int]] = []
        holds: list[bool] = []

        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=lambda _c, dx, dy, **_kw: (moves.append((dx, dy)), True)[1]),
            patch.object(fv_mod, "set_left_hold", side_effect=lambda _a, h, **_kw: (holds.append(h), True)[1]),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal,
                fvision,
                mode="strict",
                initial_target=target,
                ocean_side="left",
                cancel_direction="down",
                abort_check=lambda _frame, _ret: "other_player_cast",
            )

        self.assertEqual(res.status, "cancelled")
        self.assertEqual(res.cancel_reason, "other_player_cast")
        self.assertEqual(moves, [(0, 240), (0, 240)])
        self.assertEqual(holds, [True, False])

    def test_bazaar_spot_abandons_before_and_during_aim_on_other_player_cast(self) -> None:
        from obsyc.agent.action import bazaar_bridge_fishing as bf_mod
        from obsyc.agent.bazaar_fishing_vision import BazaarOtherCastHit

        action = bf_mod.BazaarBridgeFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        logs: list[str] = []
        rt = SimpleNamespace(
            stopped=False,
            capture=lambda: frame,
            sleep=lambda _s: None,
            find_text=lambda *a, **kw: None,
            press_key=lambda *a, **kw: None,
            log=lambda msg, **kw: logs.append(msg),
        )
        adapter = SimpleNamespace(check=lambda: None, release=lambda: None)
        coastal = SimpleNamespace()
        fvision = SimpleNamespace(tool_tab_ready=True, rod_action_ready=False, is_tool_visible=lambda _f: True)
        detector = SimpleNamespace(detect=lambda _f: None)
        food_vision = SimpleNamespace(ready=False)
        submitted: list[str] = []
        sampler = SimpleNamespace(
            maybe_capture_lighting_shift=lambda _f: None,
            submit=lambda _f, ev: submitted.append(ev),
        )

        stats_tracker = SimpleNamespace(
            new_catches=0,
            try_detect_account=lambda *_a, **_kw: "default",
            note_catch_rarity=lambda *_a, **_kw: None,
            note_catch_radiant=lambda *_a, **_kw: None,
            note_last_catch=lambda *_a, **_kw: None,
            sync=lambda *_a, **_kw: None,
            flush=lambda *_a, **_kw: False,
        )
        network_guard = SimpleNamespace(
            check_and_recover=lambda *_a, **_kw: bf_mod.NetworkOk(
                frame=np.zeros((1, 1, 3), dtype=np.uint8)
            ),
        )

        # Case 1: Pre-aim detection immediately abandons spot without aiming.
        aim_called = {"n": 0}
        with (
            patch.object(
                bf_mod,
                "detect_bazaar_other_player_cast",
                return_value=BazaarOtherCastHit("line", 460.0, 220.0, 120.0),
            ),
            patch.object(
                bf_mod,
                "aim_and_cast_reticle",
                side_effect=lambda *a, **kw: aim_called.__setitem__("n", aim_called["n"] + 1),
            ),
        ):
            spot_res = action._fish_current_spot(
                rt,
                adapter,
                coastal,
                fvision,
                detector,
                food_vision,
                sampler,
                side="left",
                spot_label="南岸西角",
                max_catches=0,
                catches=0,
                casts=0,
                bite_timeout=18.0,
                reel_timeout=45.0,
                auto_eat=True,
                record_harvest=True,
                avoid_competition=True,
                harvest_counts=Counter(),
                stats=Counter(),
                stats_tracker=stats_tracker,
                network_guard=network_guard,
            )
        self.assertEqual(spot_res, bf_mod.SpotAvoided(0, 0, 0))
        self.assertEqual(aim_called["n"], 0)
        self.assertEqual(submitted, [])

        # Case 2: Mid-aim abort returns "avoided" immediately without retrying or submitting cast_escape.
        fish = _fish(600, 280, dist=170, source="primary")
        with (
            patch.object(bf_mod, "detect_bazaar_other_player_cast", return_value=None),
            patch.object(bf_mod, "detect_bazaar_canal_fish", return_value=[fish]),
            patch.object(
                bf_mod,
                "aim_and_cast_reticle",
                return_value=cv_mod.AimResult("cancelled", frame, (600, 280), cancel_reason="other_player_cast"),
            ) as mock_aim,
        ):
            spot_res2 = action._fish_current_spot(
                rt,
                adapter,
                coastal,
                fvision,
                detector,
                food_vision,
                sampler,
                side="left",
                spot_label="南岸西角",
                max_catches=0,
                catches=0,
                casts=0,
                bite_timeout=18.0,
                reel_timeout=45.0,
                auto_eat=True,
                record_harvest=True,
                avoid_competition=True,
                harvest_counts=Counter(),
                stats=Counter(),
                stats_tracker=stats_tracker,
                network_guard=network_guard,
            )
        self.assertEqual(spot_res2, bf_mod.SpotAvoided(0, 0, 0))
        self.assertEqual(mock_aim.call_count, 1)
        self.assertIsNotNone(mock_aim.call_args.kwargs.get("abort_check"))
        self.assertEqual(submitted, [])


class TestCoastalEndRecoveryAndNavigation(unittest.TestCase):
    def test_analyze_coastline_front_and_inland_ocean_ratios(self) -> None:
        if not hasattr(cv_mod.cv2, "connectedComponentsWithStats"):
            self.skipTest("requires real OpenCV runtime")
        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)

        # 1. Clean straight left-side ocean (x < 500): low front_ocean_ratio and zero inland_ocean_ratio.
        straight_left = np.zeros((720, 1280), dtype=np.uint8)
        straight_left[90:650, :500] = 255
        st_clean = cv_mod.analyze_coastline(dummy, "left", ocean_mask=straight_left)
        self.assertTrue(st_clean.has_ahead_coast)
        self.assertIsNotNone(st_clean.steer_err_x)
        self.assertLess(abs(st_clean.steer_err_x), 15.0)
        self.assertLess(st_clean.front_ocean_ratio, 0.15)
        self.assertEqual(st_clean.inland_ocean_ratio, 0.0)

        # 2. Shallow-shoal cape / transparent end AirWall: deep ocean fills top-center ahead.
        cape = np.zeros((720, 1280), dtype=np.uint8)
        cape[90:290, :] = 255
        cape[290:650, :480] = 255
        st_cape = cv_mod.analyze_coastline(dummy, "left", ocean_mask=cape)
        self.assertGreater(st_cape.front_ocean_ratio, 0.75)

        # 3. Mid-turnaround view rotated only ~70-100 deg: ocean still covers both halves -> high inland_ocean_ratio.
        mid_turn = np.zeros((720, 1280), dtype=np.uint8)
        mid_turn[100:520, 150:1130] = 255
        st_mid = cv_mod.analyze_coastline(dummy, "right", ocean_mask=mid_turn)
        self.assertGreater(st_mid.inland_ocean_ratio, 0.30)

    def test_turn_around_rejects_premature_airwall_lock_and_holds_to_verify(self) -> None:
        action = cf_mod.CoastalFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        yaw_moves: list[int] = []
        key_events: list[tuple[str, object]] = []

        class _TurnAdapter:
            bindings = {"backward": "S", "left": "A", "right": "D", "forward": "W"}

            def release(self):
                key_events.append(("release", None))

            def check(self):
                pass

            def _down(self, b):
                key_events.append(("down", b))

            def _up(self, b):
                key_events.append(("up", b))

            def wait(self, s, restore=False):
                key_events.append(("wait", round(s, 2)))

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: frame,
            sleep=lambda _s: None,
            log=lambda *a, **kw: None,
        )

        # Sequence of CoastlineState returned starting at step=4:
        # - step 4: looks aligned by steer_err_x alone, but inland_ocean_ratio=0.35 (still facing ocean/AirWall!) -> REJECT
        # - step 5: front_ocean_ratio=0.65 (still staring into open ocean ahead!) -> REJECT
        # - step 6: clean reverse coastline + hold-to-verify frame -> ACCEPT WITHOUT EXTRA BLIND STEP!
        states = iter([
            cv_mod.CoastlineState(0.45, 780.0, 780.0, 0.0, True, front_ocean_ratio=0.30, inland_ocean_ratio=0.35),
            cv_mod.CoastlineState(0.50, 780.0, 780.0, 0.0, True, front_ocean_ratio=0.65, inland_ocean_ratio=0.05),
            cv_mod.CoastlineState(0.35, 790.0, 780.0, 7.2, True, front_ocean_ratio=0.18, inland_ocean_ratio=0.02),
            cv_mod.CoastlineState(0.35, 795.0, 785.0, 12.0, True, front_ocean_ratio=0.20, inland_ocean_ratio=0.03),
        ])

        with (
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: (yaw_moves.append(dx) if dy == 0 else None, True)[1]),
            patch.object(turn_mod, "segment_open_ocean", return_value=np.zeros((720, 1280), dtype=np.uint8)) as segment_ocean,
            patch.object(movement_mod, "segment_open_ocean", segment_ocean),
            patch.object(turn_mod, "analyze_coastline", side_effect=lambda *a, **kw: next(states)),
        ):
            new_side = action._turn_around(
                rt,
                _TurnAdapter(),
                "left",
                desired_offset_px=140.0,
                recovery_level=0,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )

        self.assertEqual(new_side, "right")
        # Exactly 6 steps of -175 (stopped immediately on step 6 after hold-to-verify, zero overshoot!)
        self.assertEqual(yaw_moves, [-175] * 6)
        # Level 0 backs straight ("S") then briefly sidesteps inland ("D" when old ocean was left).
        self.assertIn(("down", "S"), key_events)
        self.assertIn(("down", "D"), key_events)

    def test_turn_around_rewinds_to_best_heading_and_escalates_recovery(self) -> None:
        action = cf_mod.CoastalFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        yaw_moves: list[int] = []
        held_keys: list[str] = []

        class _TurnAdapter:
            bindings = {"backward": "S", "left": "A", "right": "D", "forward": "W"}

            def release(self):
                pass

            def check(self):
                pass

            def _down(self, b):
                held_keys.append(b)

            def _up(self, b):
                pass

            def wait(self, s, restore=False):
                pass

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: frame,
            sleep=lambda _s: None,
            log=lambda *a, **kw: None,
        )

        # Case 1: Strict lock never triggers (e.g. inland_ocean_ratio stays 0.22), best heading occurs at step 9.
        # Full sweep is 18 steps, so it must rewind exactly 18 - 9 = 9 steps in the opposite direction!
        step_counter = {"n": 0}

        def _fake_analyze(*_a, **_kw):
            step_counter["n"] += 1
            step = step_counter["n"] + 3  # checked starting at step 4
            err = 12.0 if step == 9 else 240.0
            return cv_mod.CoastlineState(0.35, 500.0, 500.0, err, True, front_ocean_ratio=0.35, inland_ocean_ratio=0.22)

        with (
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: (yaw_moves.append(dx) if dy == 0 else None, True)[1]),
            patch.object(turn_mod, "segment_open_ocean", return_value=np.zeros((720, 1280), dtype=np.uint8)) as segment_ocean,
            patch.object(movement_mod, "segment_open_ocean", segment_ocean),
            patch.object(turn_mod, "analyze_coastline", side_effect=_fake_analyze),
        ):
            new_side = action._turn_around(rt, _TurnAdapter(), "right", desired_offset_px=140.0, recovery_level=0, tracker=cf_mod.CoastalAdaptiveTracker())

        self.assertEqual(new_side, "left")
        self.assertEqual(yaw_moves, [175] * 18 + [-175] * 9)

        # Case 2: Escalation level 2 walks forward ("W") inland out of a persistent pocket before reversing.
        held_keys.clear()
        yaw_moves.clear()
        ok_state = cv_mod.CoastlineState(0.35, 780.0, 780.0, 0.0, True, front_ocean_ratio=0.15, inland_ocean_ratio=0.02)
        with (
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: (yaw_moves.append(dx) if dy == 0 else None, True)[1]),
            patch.object(turn_mod, "segment_open_ocean", return_value=np.zeros((720, 1280), dtype=np.uint8)) as segment_ocean,
            patch.object(movement_mod, "segment_open_ocean", segment_ocean),
            patch.object(turn_mod, "analyze_coastline", return_value=ok_state),
        ):
            action._turn_around(rt, _TurnAdapter(), "left", desired_offset_px=140.0, recovery_level=2, tracker=cf_mod.CoastalAdaptiveTracker())

        self.assertIn("W", held_keys)
        self.assertIn("D", held_keys)
        # Rotated inland (+175 x 7) before locking on reverse coast (-175 x 1)
        self.assertEqual(yaw_moves[:7], [175] * 7)

    def test_reacquire_lost_coast_stops_on_boulder_sidesteps_and_safely_aborts_if_inland(self) -> None:
        action = cf_mod.CoastalFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        empty_oc = np.zeros((720, 1280), dtype=np.uint8)
        empty_pr = np.zeros((720, 1280), dtype=np.uint8)
        found_oc = np.zeros((720, 1280), dtype=np.uint8)
        found_oc[:, :400] = 255  # ocean on left (> 20%)

        key_events: list[tuple[str, str]] = []

        class _WalkAdapter:
            bindings = {"forward": "W", "backward": "S", "left": "A", "right": "D"}

            def release(self):
                pass

            def check(self):
                pass

            def _down(self, b):
                key_events.append(("down", b))

            def _up(self, b):
                key_events.append(("up", b))

            def wait(self, _s, restore=False):
                pass

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: frame,
            sleep=lambda _s: None,
            log=lambda *a, **kw: None,
            find_text=lambda *a, **kw: None,
            click_text=lambda *a, **kw: None,
            press_key=lambda *a, **kw: False,
            click=lambda *a, **kw: False,
            ocr=lambda *a, **kw: [],
        )

        # Case 1: Ocean is simply behind the camera -> in-place 360 scan recovers with ZERO forward steps.
        scan_calls = {"n": 0}

        def _seg_scan(_f, **_kw):
            scan_calls["n"] += 1
            return (found_oc, empty_pr) if scan_calls["n"] == 5 else (empty_oc, empty_pr)

        with (
            patch.object(nav_ctrl, "relative_camera", return_value=True),
            patch.object(scan_mod, "segment_coastal_scene", side_effect=_seg_scan),
            patch.object(scan_mod, "detect_ocean_side", return_value="left"),
        ):
            side, ok = action._reacquire_lost_coast(rt, _WalkAdapter(), "left", desired_offset_px=140.0, tracker=cf_mod.CoastalAdaptiveTracker())
        self.assertEqual((side, ok), ("left", True))
        self.assertEqual(key_events, [])

        # Case 2: Blocked by a boulder on probe 0 (mot=0.0 -> stalled) -> must back off ("S") and
        # sidestep ("D"), then recover when ocean appears on the next clear leg.
        key_events.clear()
        walk_calls = {"n": 0}

        def _fake_walk(_rt, _ad, keys, _dur, **kw):
            key_events.append(("walk", "+".join(keys)))
            walk_calls["n"] += 1
            if walk_calls["n"] == 1:
                return "stalled"
            if walk_calls["n"] == 4:
                return "ocean"
            return "done"

        seg_after_hit = {"hit": False}

        def _seg_case2(_f, **_kw):
            if walk_calls["n"] >= 4:
                return (found_oc, empty_pr)
            return (empty_oc, empty_pr)

        with (
            patch.object(nav_ctrl, "relative_camera", return_value=True),
            patch.object(scan_mod, "segment_coastal_scene", side_effect=_seg_case2),
            patch.object(scan_mod, "detect_ocean_side", return_value="left"),
            patch.object(action, "_walk_guarded", side_effect=_fake_walk),
        ):
            side2, ok2 = action._reacquire_lost_coast(rt, _WalkAdapter(), "left", desired_offset_px=140.0, tracker=cf_mod.CoastalAdaptiveTracker())
        self.assertEqual((side2, ok2), ("left", True))
        self.assertEqual(key_events, [("walk", "forward"), ("walk", "backward"), ("walk", "right"), ("walk", "forward")])

        # Case 3: Completely inland with zero ocean in every direction -> terminates cleanly as (None, False).
        key_events.clear()
        with (
            patch.object(nav_ctrl, "relative_camera", return_value=True),
            patch.object(scan_mod, "segment_coastal_scene", return_value=(empty_oc, empty_pr)),
            patch.object(movement_mod, "segment_coastal_scene", return_value=(empty_oc, empty_pr)),
            patch.object(movement_mod, "coastal_scene_motion", return_value=0.0),
        ):
            side3, ok3 = action._reacquire_lost_coast(rt, _WalkAdapter(), "left", desired_offset_px=140.0, tracker=cf_mod.CoastalAdaptiveTracker())
        self.assertEqual((side3, ok3), (None, False))
        # Every pressed key must be cleanly released.
        downs = [k for op, k in key_events if op == "down"]
        ups = [k for op, k in key_events if op == "up"]
        self.assertEqual(len(downs), len(ups))
        self.assertGreater(len(downs), 0)

        # Case 4: _walk_guarded with stop_if_ocean_lost aborts immediately if an inland sidestep
        # would push the ocean out of view (preventing snow-cliff / boulder-crack wedging).
        key_events.clear()
        with patch.object(movement_mod, "segment_open_ocean", return_value=empty_oc):
            res_lost = action._walk_guarded(
                rt,
                _WalkAdapter(),
                ("right",),
                1.0,
                ocean_side="left",
                stop_if_ocean_lost=True,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertEqual(res_lost, "ocean_lost")
        self.assertEqual(key_events, [("down", "D"), ("up", "D")])

        # Case 5: _walk_guarded ignores the first ~0.25s character turn-around animation
        # (2 zero-motion startup steps followed by normal motion -> completes cleanly as "done").
        key_events.clear()
        mot_seq = iter([0.0, 0.2, 0.4, 3.5, 4.0, 3.8, 3.6, 3.9])
        with patch.object(movement_mod, "coastal_scene_motion", side_effect=lambda *_a, **_kw: next(mot_seq, 3.5)):
            res_turn = action._walk_guarded(rt, _WalkAdapter(), ("backward",), 0.95, ocean_side="left", tracker=cf_mod.CoastalAdaptiveTracker())
        self.assertEqual(res_turn, "done")
        self.assertEqual(key_events, [("down", "S"), ("up", "S")])

        # Case 6: _walk_guarded with stop_on_ocean stops immediately once a wide-shoal seaward probe
        # pulls open ocean back into view, cleanly releasing the forward key.
        key_events.clear()
        seg_steps = iter([(empty_oc, empty_pr), (found_oc, empty_pr)])
        with (
            patch.object(movement_mod, "segment_coastal_scene", side_effect=lambda *_a, **_kw: next(seg_steps, (found_oc, empty_pr))),
            patch.object(movement_mod, "coastal_scene_motion", return_value=3.5),
        ):
            res_sea = action._walk_guarded(rt, _WalkAdapter(), ("forward",), 0.85, ocean_side=None, stop_on_ocean=True, tracker=cf_mod.CoastalAdaptiveTracker())
        self.assertEqual(res_sea, "ocean")
        self.assertEqual(key_events, [("down", "W"), ("up", "W")])

    def test_extend_ocean_with_surf_attaches_bright_foam_without_bleeding_onto_sand_or_snow(self) -> None:
        if not hasattr(cv_mod.cv2, "connectedComponentsWithStats"):
            self.skipTest("requires real OpenCV runtime")
        # Build a 1280x720 sunlit beach:
        # - x in [0, 300): disconnected bright cool snow bank (must NOT be attached)
        # - x in [300, 720): warm sunlit dry sand (BGR=135,180,205 -> B-R=-70, must NOT be attached)
        # - x in [720, 920): bright cool-white surf foam connected to ocean (BGR=225,232,220 -> MUST attach)
        # - x in [920, 1280): deep ocean mask
        bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
        bgr[:, :300] = (235, 225, 215)      # disconnected cool snow
        bgr[:, 300:720] = (135, 180, 205)   # warm sunlit dry sand
        bgr[:, 720:920] = (225, 232, 220)   # connected cool-white surf foam
        bgr[:, 920:] = (200, 195, 130)      # deep turquoise ocean
        oc = np.zeros((720, 1280), dtype=np.uint8)
        oc[:, 920:] = 255

        raw_coast = cv_mod.analyze_coastline(bgr, "right", desired_offset_px=140.0, ocean_mask=oc)
        ext = cv_mod.extend_ocean_with_surf(bgr, oc)
        surf_coast = cv_mod.analyze_coastline(bgr, "right", desired_offset_px=140.0, ocean_mask=ext)

        # Without surf extension, edge sits at x=920 -> err=+140 (would steer right into the water wall).
        self.assertIsNotNone(raw_coast.steer_err_x)
        self.assertGreater(raw_coast.steer_err_x, 100.0)
        # With surf extension, connected surf foam pulls edge back to ~720-760 -> steers inland!
        self.assertIsNotNone(surf_coast.steer_err_x)
        self.assertLess(surf_coast.steer_err_x, 0.0)
        # Zero bleed onto disconnected snow (x < 300) or warm dry sand (x in 300..700).
        self.assertEqual(int(np.count_nonzero(ext[:, :300])), 0)
        self.assertEqual(int(np.count_nonzero(ext[:, 300:700])), 0)

    def test_strict_solid_releases_without_lead_nudge_and_graded_cancel_cooldown(self) -> None:
        from obsyc.agent.navigation import controller as nav_ctrl
        from obsyc.agent import task_control as tc_mod

        self.assertEqual(cf_mod._cancel_fish_cooldown_s("no_reticle"), 0.35)
        self.assertEqual(cf_mod._cancel_fish_cooldown_s("on_target_miss"), 1.5)
        self.assertEqual(cf_mod._cancel_fish_cooldown_s("out_of_range"), 2.4)
        self.assertEqual(cf_mod._cancel_fish_cooldown_s("timeout"), 2.4)

        # In strict coastal mode, even if a fast swimming fish built up velocity (>= 32 px/s)
        # across earlier frames, the first solid ring ("hit") must release immediately with NO
        # extra lead_nudge camera move.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        oc = np.full((720, 1280), 255, dtype=np.uint8)
        moves: list[tuple[int, int]] = []
        t_val = {"now": 10.0}

        def _sleep(sec: float):
            t_val["now"] += sec

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=_sleep,
            log=lambda *a, **kw: None,
            find_text=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(check=lambda: None, release=lambda: None, buttons=set())
        fvision = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False, is_tool_visible=lambda _f: True)

        reticles = [
            cv_mod.CastReticle("miss", 400, 340, 0.90, 0.50, 16, 40),
            cv_mod.CastReticle("miss", 440, 340, 0.90, 0.52, 16, 40),
            cv_mod.CastReticle("miss", 500, 340, 0.90, 0.54, 16, 40),
            cv_mod.CastReticle("hit", 560, 340, 0.95, 0.96, 0, 190),
        ]
        fish_frames = [
            [_fish(510, 340, dist=180)],
            [_fish(523, 340, dist=180)],
            [_fish(536, 340, dist=180)],
        ]
        third_tracking_moves = {}
        for predictive_lead in (True, False):
            moves.clear()
            coastal = SimpleNamespace(reticle_ready=True, detect_cast_reticle=Mock(side_effect=reticles))
            with (
                patch.object(cv_mod, "segment_open_ocean", return_value=oc),
                patch.object(cv_mod, "detect_fish_shadows", side_effect=fish_frames),
                patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: (moves.append((dx, dy)), True)[1]),
                patch.object(fv_mod, "set_left_hold", return_value=True),
                patch.object(tc_mod.task_time, "monotonic", side_effect=lambda: t_val["now"]),
            ):
                res = cv_mod.aim_and_cast_reticle(
                    rt,
                    adapter,
                    coastal,
                    fvision,
                    mode="strict",
                    initial_target=_fish(480, 340, dist=180),
                    ocean_side="left",
                    predictive_lead=predictive_lead,
                )
            self.assertEqual(res.status, "hit_cast")
            self.assertEqual(res.drop_xy, (560, 340))
            # Exactly 3 tracking moves and no extra movement after the hit.
            self.assertEqual(len(moves), 3)
            third_tracking_moves[predictive_lead] = moves[2][0]
        self.assertGreater(third_tracking_moves[True], third_tracking_moves[False])

    def test_tropical_teal_morning_ocean_fish_detected_and_grass_rejected(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        # 1. Sunlit tropical-teal beach: bright smooth turquoise water (BGR=(148, 166, 48) -> H~85,
        #    S~181, V~166, B-G=-18, R/B=0.32) on left, white surf strip, warm sand on right.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :620] = (148, 166, 48)     # tropical teal morning ocean
        frame[:, 620:632] = (210, 214, 212) # white breaking surf foam
        frame[:, 632:] = (88, 148, 198)     # sunlit warm beach sand
        # Dark same-hue teal fish silhouette at (320, 360) inside tropical teal water (below HUD mask).
        cv_mod.cv2.ellipse(frame, (320, 360), (26, 13), 0, 0, 360, (92, 104, 30), -1)

        ocean = cv_mod.segment_open_ocean(frame, use_ai=False)
        self.assertGreater(int(np.count_nonzero(ocean)), 200000)
        self.assertEqual(cv_mod.detect_ocean_side(frame, ocean_mask=ocean), "left")
        fishes = cv_mod.detect_fish_shadows(frame, ocean_mask=ocean, use_ai=False, tracker=cv_mod.CoastalAdaptiveTracker())
        self.assertTrue(
            any(abs(f.cx - 320) <= 30 and abs(f.cy - 360) <= 30 for f in fishes),
            f"shallow tropical-teal fish missed: {fishes}",
        )

        # 2. Dark moonlit teal-green inland grass (no white surf foam, low brightness) must be rejected.
        grass = np.zeros((720, 1280, 3), dtype=np.uint8)
        grass[:, :620] = (96, 110, 32)
        grass[:, 620:] = (74, 70, 62)
        self.assertEqual(int(np.count_nonzero(cv_mod.segment_open_ocean(grass, use_ai=False))), 0)

        # 3. Left quest-tracker yellow badge at (199, 278) must be masked out by HUD mask.
        hud = cv_mod.build_hud_mask(720, 1280)
        self.assertEqual(int(hud[278, 199]), 255)


class TestReelLoopOptimalStrategy(unittest.TestCase):
    class _FakeClockAdapter:
        def __init__(self, *, fg: bool = True) -> None:
            self.buttons: set[int] = set()
            self.controller = None
            self._fg = fg
            self.alive = True
            self.events: list[tuple[float, str]] = []
            self.now = 0.0

        def window_alive(self) -> bool:
            return self.alive

        def foreground(self) -> bool:
            return self._fg

        def capturable(self) -> bool:
            return True

        def bg_left_down(self) -> bool:
            return True

        def bg_left_up(self) -> bool:
            return True

        def mouse_down(self, btn: int) -> None:
            self.buttons.add(btn)
            self.events.append((self.now, "down"))

        def release_mouse(self, btn: int) -> None:
            self.buttons.discard(btn)
            self.events.append((self.now, "up"))

    def _reel_until_visible(self, adapter, visible_at, detect_red, *, hdr_guard=False):
        def sleep(seconds):
            adapter.now += seconds
            return True

        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: adapter.now >= visible_at,
            detect_red_line=detect_red,
        )
        return fv_mod.run_reel_loop(
            adapter,
            vision,
            capture_frame=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
            sleep_fn=sleep,
            is_stopped=lambda: False,
            now_fn=lambda: adapter.now,
            reel_timeout=10.0,
            hdr_guard=hdr_guard,
        )

    def test_pond_reel_requires_positive_catch_evidence_before_counting_success(self) -> None:
        """Returning to idle is shared by a landed fish and a broken line.

        Pond fishing must not turn the latter into ``CastCaught`` merely because the
        Tab HUD came back.  A toast/dialogue is the positive harvest evidence; this
        test exercises the no-toast path used by a line-break return.
        """
        adapter = self._FakeClockAdapter()

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: adapter.now >= 3.00,
            detect_red_line=lambda _f, region=None: None,
        )

        res = fv_mod.run_reel_loop(
            adapter,
            vision,
            capture_frame=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: adapter.now,
            reel_timeout=10.0,
            hdr_guard=False,
            require_catch_evidence=True,
        )

        self.assertEqual(res.outcome, "line_snapped")
        self.assertFalse(res.toast_detected)
        self.assertNotIn(0, adapter.buttons)

    def test_pond_reel_accepts_idle_return_with_catch_toast_evidence(self) -> None:
        adapter = self._FakeClockAdapter()

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: adapter.now >= 3.00,
            detect_red_line=lambda _f, region=None: None,
        )

        with patch.object(
            fv_mod,
            "score_catch_toast_frame",
            side_effect=lambda _frame, *, center_y: 100.0 if adapter.now >= 1.5 else 0.0,
        ):
            res = fv_mod.run_reel_loop(
                adapter,
                vision,
                capture_frame=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
                sleep_fn=_sleep,
                is_stopped=lambda: False,
                now_fn=lambda: adapter.now,
                reel_timeout=10.0,
                hdr_guard=False,
                require_catch_evidence=True,
            )

        self.assertEqual(res.outcome, "caught")
        self.assertTrue(res.toast_detected)
        self.assertNotIn(0, adapter.buttons)

    def test_reel_popup_cue_rechecks_state_before_pressing_again(self) -> None:
        # #1756: the first idle frame may coincide with the cue, or arrive
        # while the popup handler is checking text with the mouse released.
        for scenario in ("idle_at_cue", "idle_during_ocr", "stopped_during_ocr", "still_reeling"):
            with self.subTest(scenario=scenario):
                adapter = self._FakeClockAdapter()
                checks = []
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)

                def sleep(_seconds):
                    # Align the 1 s visual probe with the first idle frame.
                    adapter.now += 0.5
                    return True

                def dismiss(_frame):
                    self.assertNotIn(0, adapter.buttons)
                    checks.append(adapter.now)
                    adapter.now += 0.25
                    return False

                def idle(_frame):
                    if scenario == "idle_at_cue":
                        return adapter.now >= 3.0
                    if scenario == "idle_during_ocr":
                        return bool(checks)
                    return adapter.now >= 4.0

                vision = SimpleNamespace(
                    tool_tab_ready=True,
                    rod_action_ready=False,
                    is_tool_visible=idle,
                    detect_red_line=lambda *_a, **_kw: None,
                )
                with (
                    patch.object(fv_mod, "has_fishing_blocking_popup_cue", side_effect=lambda _f: adapter.now >= 3.0),
                    patch.object(
                        fv_mod, "score_catch_toast_frame",
                        side_effect=lambda *_a, **_kw: 100.0 if adapter.now >= 1.5 else 0.0,
                    ),
                ):
                    res = fv_mod.run_reel_loop(
                        adapter, vision, capture_frame=lambda: frame, sleep_fn=sleep,
                        is_stopped=lambda: scenario == "stopped_during_ocr" and bool(checks),
                        now_fn=lambda: adapter.now, reel_timeout=10,
                        hdr_guard=False, dismiss_blocking_popup=dismiss, require_catch_evidence=True,
                    )
                self.assertEqual(res.outcome, "stopped" if scenario == "stopped_during_ocr" else "caught")
                expected = ["down", "up"] * (2 if scenario == "still_reeling" else 1)
                self.assertEqual([event for _, event in adapter.events], expected)
                self.assertEqual(len(checks), 0 if scenario == "idle_at_cue" else 1)

    def test_pond_reel_accepts_a_delayed_catch_toast_during_idle_grace(self) -> None:
        adapter = self._FakeClockAdapter()

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: adapter.now >= 3.00,
            detect_red_line=lambda _f, region=None: None,
        )

        def _score(frame: np.ndarray, *, center_y: int) -> float:
            self.assertEqual(frame.shape[1], round(1280 / 0.75))
            # Simulate the game showing the catch toast just after the idle HUD.
            return 100.0 if adapter.now >= 3.10 and center_y == fv_mod.CATCH_TOAST_UPPER_BADGE_CY else 0.0

        with patch.object(fv_mod, "score_catch_toast_frame", side_effect=_score):
            res = fv_mod.run_reel_loop(
                adapter,
                vision,
                capture_frame=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
                sleep_fn=_sleep,
                is_stopped=lambda: False,
                now_fn=lambda: adapter.now,
                reel_timeout=10.0,
                hdr_guard=False,
                horizontal_scale=0.75,
                require_catch_evidence=True,
            )

        self.assertEqual(res.outcome, "caught")
        self.assertTrue(res.toast_detected)
        self.assertGreaterEqual(adapter.now, 3.10)
        self.assertNotIn(0, adapter.buttons)

    def test_pond_hdr_reticle_path_keeps_existing_toast_as_success(self) -> None:
        adapter = self._FakeClockAdapter()

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: False,
            detect_red_line=lambda _f, region=None: None,
        )
        with patch.object(fv_mod, "score_catch_toast_frame", side_effect=lambda _f, *, center_y: 100.0 if adapter.now >= 1.0 else 0.0):
            res = fv_mod.run_reel_loop(
                adapter, vision,
                capture_frame=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
                sleep_fn=_sleep, is_stopped=lambda: False, now_fn=lambda: adapter.now,
                detect_reticle=lambda _f: object(), reel_timeout=10.0, hdr_guard=True,
                require_catch_evidence=True,
            )

        self.assertEqual(res.outcome, "caught")
        self.assertTrue(res.toast_detected)
        self.assertEqual([kind for _, kind in adapter.events], ["down", "up"])

    def test_pond_hdr_reticle_path_waits_for_delayed_toast(self) -> None:
        adapter = self._FakeClockAdapter()

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: False,
            detect_red_line=lambda _f, region=None: None,
        )
        with patch.object(fv_mod, "score_catch_toast_frame", side_effect=lambda _f, *, center_y: 100.0 if adapter.now >= 1.2 else 0.0):
            res = fv_mod.run_reel_loop(
                adapter, vision,
                capture_frame=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
                sleep_fn=_sleep, is_stopped=lambda: False, now_fn=lambda: adapter.now,
                detect_reticle=lambda _f: object(), reel_timeout=10.0, hdr_guard=True,
                require_catch_evidence=True,
            )

        self.assertEqual(res.outcome, "caught")
        self.assertTrue(res.toast_detected)
        self.assertEqual(len([kind for _, kind in adapter.events if kind == "down"]), 1)

    def test_pond_hdr_reticle_path_marks_line_snapped_after_grace_without_toast(self) -> None:
        adapter = self._FakeClockAdapter()

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: False,
            detect_red_line=lambda _f, region=None: None,
        )
        res = fv_mod.run_reel_loop(
            adapter, vision,
            capture_frame=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep_fn=_sleep, is_stopped=lambda: False, now_fn=lambda: adapter.now,
            detect_reticle=lambda _f: object(), reel_timeout=10.0, hdr_guard=True,
            require_catch_evidence=True,
        )

        self.assertEqual(res.outcome, "line_snapped")
        self.assertFalse(res.toast_detected)
        self.assertEqual(len([kind for _, kind in adapter.events if kind == "down"]), 1)

    def test_pond_reel_accepts_delayed_new_catch_dialogue_during_idle_grace(self) -> None:
        adapter = self._FakeClockAdapter()

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: adapter.now >= 3.00,
            detect_red_line=lambda _f, region=None: None,
        )
        dialogue_frame = np.full((720, 1280, 3), 17, dtype=np.uint8)
        with patch.object(
            fv_mod,
            "score_catch_toast_frame",
            return_value=0.0,
        ):
            res = fv_mod.run_reel_loop(
                adapter, vision,
                capture_frame=lambda: dialogue_frame,
                sleep_fn=_sleep, is_stopped=lambda: False, now_fn=lambda: adapter.now,
                detect_dialogue=lambda _f: object() if adapter.now >= 3.10 else None,
                reel_timeout=10.0, hdr_guard=False, require_catch_evidence=True,
            )

        self.assertEqual(res.outcome, "new_catch")
        self.assertIs(res.dialogue_frame, dialogue_frame)
        self.assertEqual(len([kind for _, kind in adapter.events if kind == "down"]), 1)

    def test_sdr_high_duty_red_pulse_flushes_promptly_and_resumes_immediately(self) -> None:
        adapter = self._FakeClockAdapter()
        # Red segment active during t in [1.40, 2.40); catch completes at t >= 3.00.
        seg = (500, 300, 620, 420)

        def _detect_red(_frame, region=None):
            return seg if 1.40 <= adapter.now < 2.40 else None

        res = self._reel_until_visible(adapter, 3.00, _detect_red)

        self.assertEqual(res.outcome, "caught")
        self.assertEqual(res.red_events, 1)
        self.assertNotIn(0, adapter.buttons)

        # Compute held/released intervals from recorded mouse events.
        releases: list[tuple[float, float]] = []
        holds_during_red: list[float] = []
        down_at: float | None = None
        up_at: float | None = None
        for ts, kind in adapter.events:
            if kind == "down":
                if up_at is not None:
                    releases.append((up_at, ts - up_at))
                    up_at = None
                down_at = ts
            elif kind == "up" and down_at is not None:
                if down_at >= 1.40 and ts <= 2.60:
                    holds_during_red.append(ts - down_at)
                up_at = ts
                down_at = None

        # Zero releases before red starts (100% hold during white/yellow), and zero releases after red ends!
        self.assertTrue(all(1.38 <= t_up <= 2.45 for t_up, _ in releases), f"unexpected release timing: {releases}")
        self.assertGreaterEqual(len(releases), 4)
        # Every crisp flush spans >= 40ms (covers >=1 frame at 30 FPS and >=2 frames at 60 FPS) and <= 50ms.
        for t_up, dur in releases:
            self.assertAlmostEqual(dur, fv_mod.RED_RELEASE_S, delta=1e-6)
        # During red, every continuous hold stays strictly well below the 0.80s game snap threshold
        # while maintaining high duty cycle (~75-82% instead of legacy 28%).
        self.assertTrue(holds_during_red)
        self.assertLess(max(holds_during_red), 0.25)
        total_red_rel = sum(dur for t_up, dur in releases if 1.40 <= t_up < 2.40)
        red_duty = 1.0 - total_red_rel / 1.0
        self.assertGreater(red_duty, 0.70)

    def test_hdr_guard_caps_continuous_hold_when_red_detection_is_blind(self) -> None:
        adapter = self._FakeClockAdapter()

        res = self._reel_until_visible(adapter, 3.20, lambda _f, region=None: None, hdr_guard=True)

        self.assertEqual(res.outcome, "caught")
        self.assertEqual(res.red_events, 0)
        self.assertNotIn(0, adapter.buttons)

        # Verify heartbeat micro-releases occur after initial_lift_s, capping continuous hold < 0.60s (< 0.80s snap).
        holds_after_lift: list[float] = []
        rels_after_lift: list[float] = []
        down_at: float | None = None
        up_at: float | None = None
        for ts, kind in adapter.events:
            if kind == "down":
                if up_at is not None and up_at >= fv_mod.INITIAL_LIFT_HOLD_S:
                    rels_after_lift.append(ts - up_at)
                up_at = None
                down_at = ts
            elif kind == "up" and down_at is not None:
                if down_at >= fv_mod.INITIAL_LIFT_HOLD_S:
                    holds_after_lift.append(ts - down_at)
                up_at = ts
                down_at = None

        self.assertGreaterEqual(len(rels_after_lift), 3)
        for dur in rels_after_lift:
            self.assertAlmostEqual(dur, fv_mod.HDR_HEARTBEAT_RELEASE_S, delta=1e-6)
        self.assertTrue(holds_after_lift)
        self.assertLess(max(holds_after_lift), 0.56)

    def test_red_flicker_is_debounced_without_double_flush(self) -> None:
        adapter = self._FakeClockAdapter()
        seg = (500, 300, 620, 420)
        frame_idx = 0

        def _detect_red(_frame, region=None):
            nonlocal frame_idx
            if 1.40 <= adapter.now < 2.00:
                frame_idx += 1
                # Drop 1 frame right after entry to simulate brief splash/flicker.
                return None if frame_idx == 2 else seg
            return None

        res = self._reel_until_visible(adapter, 2.30, _detect_red)
        self.assertGreaterEqual(frame_idx, 3)
        self.assertEqual(res.outcome, "caught")
        self.assertEqual(res.red_events, 1)
        self.assertNotIn(0, adapter.buttons)

    def test_round_2_shifted_red_line_recovers_after_round_1_lock(self) -> None:
        """Regression test for Issue #30: Round 2/3 red line moved out of Round 1 lock box."""
        adapter = self._FakeClockAdapter()
        seg_r1 = (780, 220, 980, 300)
        seg_r2 = (300, 440, 390, 510)  # Shifted to opposite side & closer inshore in round 2

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        def _seg_in_region(seg: tuple[int, int, int, int], region: tuple[int, int, int, int] | None) -> bool:
            if region is None:
                return True
            rx, ry, rw, rh = region
            x1, y1, x2, y2 = seg
            return rx <= min(x1, x2) and max(x1, x2) <= rx + rw and ry <= min(y1, y2) and max(y1, y2) <= ry + rh

        def _detect_red(_frame, region=None):
            if 1.30 <= adapter.now < 2.00:
                return seg_r1 if _seg_in_region(seg_r1, region) else None
            if 2.80 <= adapter.now < 3.60:
                return seg_r2 if _seg_in_region(seg_r2, region) else None
            return None

        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: adapter.now >= 4.00,
            detect_red_line=_detect_red,
        )

        res = fv_mod.run_reel_loop(
            adapter,
            vision,
            capture_frame=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: adapter.now,
            reel_timeout=10.0,
            hdr_guard=False,
        )

        self.assertEqual(res.outcome, "caught")
        self.assertEqual(res.red_events, 2)
        self.assertNotIn(0, adapter.buttons)

        # Verify Round 2 ALSO pulsed properly (no continuous hold >= 0.25s during [2.80, 3.60]).
        r2_holds: list[float] = []
        down_at: float | None = None
        for ts, kind in adapter.events:
            if kind == "down":
                down_at = ts
            elif kind == "up" and down_at is not None:
                if down_at >= 2.80 and ts <= 3.70:
                    r2_holds.append(ts - down_at)
                down_at = None
        self.assertGreaterEqual(len(r2_holds), 3)
        self.assertLess(max(r2_holds), 0.25)

    def test_short_close_range_red_line_detected_and_sdr_stays_pure_hold(self) -> None:
        # 1. Close-range 107px red line near lower water band (y=470..535) must be detected (< old 130px floor).
        canvas = np.full((720, 1280, 3), (180, 120, 20), dtype=np.uint8)
        cv_mod.cv2.line(canvas, (640, 470), (725, 535), (30, 30, 245), thickness=2)
        seg = fv_mod.FishingVision.detect_red_line(canvas)
        self.assertIsNotNone(seg)

        # 2. Default SDR run_reel_loop (HDR off, no red line) keeps 100% pure continuous hold (1 down, 1 up).
        adapter = self._FakeClockAdapter()

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: adapter.now >= 3.00,
            detect_red_line=lambda _f, region=None: None,
        )
        with patch.object(fv_mod, "_detect_windows_hdr_active", return_value=False):
            res = fv_mod.run_reel_loop(
                adapter,
                vision,
                capture_frame=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
                sleep_fn=_sleep,
                is_stopped=lambda: False,
                now_fn=lambda: adapter.now,
                reel_timeout=10.0,
            )
        self.assertEqual(res.outcome, "caught")
        self.assertEqual([kind for _, kind in adapter.events], ["down", "up"])

    def test_heartbeat_never_represses_lmb_when_idle_returns_before_or_during_flush(self) -> None:
        """Regression test: HDR heartbeat micro-release must never start a fresh cast from idle."""
        # Case 1: Idle HUD appears right as initial_lift_s ends (1st frame of Tab visible at 1.10s).
        adapter1 = self._FakeClockAdapter()

        def _sleep1(sec: float) -> bool:
            adapter1.now += sec
            return True

        vision1 = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: adapter1.now >= 1.10,
            detect_red_line=lambda _f, region=None: None,
        )
        res1 = fv_mod.run_reel_loop(
            adapter1,
            vision1,
            capture_frame=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
            sleep_fn=_sleep1,
            is_stopped=lambda: False,
            now_fn=lambda: adapter1.now,
            reel_timeout=10.0,
            hdr_guard=True,
        )
        self.assertEqual(res1.outcome, "caught")
        downs1 = [ts for ts, kind in adapter1.events if kind == "down"]
        self.assertEqual(len(downs1), 1, f"must never re-press LMB once idle returns: {adapter1.events}")

        # Case 2: Idle HUD returns right during the 45ms micro-release inside _flush_and_rehold.
        adapter2 = self._FakeClockAdapter()

        def _sleep2(sec: float) -> bool:
            adapter2.now += sec
            return True

        # Idle appears at t=1.13s (after flush released LMB at ~1.10s, before 45ms release finishes at ~1.145s).
        vision2 = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: adapter2.now >= 1.13,
            detect_red_line=lambda _f, region=None: None,
        )
        res2 = fv_mod.run_reel_loop(
            adapter2,
            vision2,
            capture_frame=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
            sleep_fn=_sleep2,
            is_stopped=lambda: False,
            now_fn=lambda: adapter2.now,
            reel_timeout=10.0,
            hdr_guard=True,
        )
        self.assertEqual(res2.outcome, "caught")
        downs2 = [ts for ts, kind in adapter2.events if kind == "down"]
        self.assertEqual(len(downs2), 1, f"must exit inside flush without re-holding on idle: {adapter2.events}")

    def test_pond_idle_during_heartbeat_flush_waits_without_reholding_and_can_stop(self) -> None:
        for stop, expected in ((False, "line_snapped"), (True, "stopped")):
            with self.subTest(stop=stop):
                adapter = self._FakeClockAdapter()
                frame = np.zeros((4, 4, 3), dtype=np.uint8)

                def sleep(sec: float) -> bool:
                    adapter.now += sec
                    return True

                # Idle first becomes visible on the capture taken with LMB released.
                vision = SimpleNamespace(
                    tool_tab_ready=True,
                    rod_action_ready=False,
                    is_tool_visible=lambda _f: 0 not in adapter.buttons,
                    detect_red_line=lambda _f, region=None: None,
                )
                result = fv_mod.run_reel_loop(
                    adapter, vision,
                    capture_frame=lambda: frame,
                    sleep_fn=sleep,
                    is_stopped=lambda: stop and adapter.now >= 1.5,
                    now_fn=lambda: adapter.now,
                    hdr_guard=True,
                    require_catch_evidence=True,
                )
                self.assertEqual(result.outcome, expected)
                self.assertEqual([kind for _, kind in adapter.events], ["down", "up"])
                if stop:
                    self.assertLess(adapter.now, 1.6)
                else:
                    self.assertGreaterEqual(adapter.now - adapter.events[1][0], fv_mod.CATCH_EVIDENCE_GRACE_S)

    def test_accidental_aim_reticle_aborts_reel_loop_immediately(self) -> None:
        """If a cast-aiming reticle appears while holding LMB in run_reel_loop, abort immediately."""
        adapter = self._FakeClockAdapter()

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: False,  # Aiming hides Tab!
            detect_red_line=lambda _f, region=None: None,
        )
        ret_obj = object()
        res = fv_mod.run_reel_loop(
            adapter,
            vision,
            capture_frame=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: adapter.now,
            detect_reticle=lambda _f: ret_obj if adapter.now >= 1.10 else None,
            reel_timeout=45.0,
            hdr_guard=True,
        )
        self.assertEqual(res.outcome, "caught")
        self.assertLess(adapter.now, 2.0)
        self.assertEqual(len([ts for ts, kind in adapter.events if kind == "down"]), 1)
        self.assertNotIn(0, adapter.buttons)

    def test_detect_red_line_rejects_wet_shore_purple_bridge_and_red_outfit(self) -> None:
        """True vivid red lines pass while dull wet sand, purple bridge edges, orange lines, and solid red outfits fail."""
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # 1. Real game danger red (direct sRGB & gamma-encoded pure red) over water must pass.
        for bgr in ((45, 45, 255), (115, 115, 255)):
            canvas = np.full((720, 1280, 3), (150, 125, 50), dtype=np.uint8)
            cv_mod.cv2.line(canvas, (480, 380), (650, 270), bgr, thickness=3, lineType=cv_mod.cv2.LINE_AA)
            self.assertIsNotNone(fv_mod.FishingVision.detect_red_line(canvas))

        # 2. Dull wet mauve-brown beach shoreline edge (H~168, S~68, V~115) must be rejected.
        wet_shore = np.full((720, 1280, 3), (150, 125, 50), dtype=np.uint8)
        shore_bgr = tuple(int(x) for x in cv_mod.cv2.cvtColor(np.uint8([[[168, 68, 115]]]), cv_mod.cv2.COLOR_HSV2BGR)[0, 0])
        cv_mod.cv2.line(wet_shore, (350, 440), (580, 420), shore_bgr, thickness=3)
        self.assertIsNone(fv_mod.FishingVision.detect_red_line(wet_shore))

        # 3. Starry Bazaar purple-lavender bridge edge (H~155, S~78, V~160) must be rejected.
        bazaar = np.full((720, 1280, 3), (160, 130, 60), dtype=np.uint8)
        purple_bgr = tuple(int(x) for x in cv_mod.cv2.cvtColor(np.uint8([[[155, 78, 160]]]), cv_mod.cv2.COLOR_HSV2BGR)[0, 0])
        cv_mod.cv2.line(bazaar, (400, 440), (620, 445), purple_bgr, thickness=3)
        self.assertIsNone(fv_mod.FishingVision.detect_red_line(bazaar))

        # 4. Non-danger orange warning line (RGB 255,132,42 -> BGR 42,132,255) must be rejected.
        orange = np.full((720, 1280, 3), (150, 125, 50), dtype=np.uint8)
        cv_mod.cv2.line(orange, (480, 380), (680, 260), (42, 132, 255), thickness=3)
        self.assertIsNone(fv_mod.FishingVision.detect_red_line(orange))

        # 5. Solid red outfit with white dorsal stripe (flanks filled with red) must be rejected.
        outfit = np.full((720, 1280, 3), (150, 125, 50), dtype=np.uint8)
        cv_mod.cv2.rectangle(outfit, (620, 290), (660, 440), (20, 30, 230), -1)
        cv_mod.cv2.line(outfit, (640, 295), (640, 435), (240, 240, 240), thickness=4)
        self.assertIsNone(fv_mod.FishingVision.detect_red_line(outfit))

        # 6. Close-range 45-degree diagonal (~85px) thin AA red lines blended over bright sunlit
        # turquoise shallow water and white surf foam must still be detected (regression for
        # HoughLinesP Chebyshev cutoff & high-brightness AA saturation dip).
        for bg in ((175, 165, 30), (240, 235, 220)):
            bg_arr = np.array(bg, dtype=np.float32)
            blended = tuple(int(round(np.array((115, 115, 255))[c] * 0.75 + bg_arr[c] * 0.25)) for c in range(3))
            diag = np.full((720, 1280, 3), bg, dtype=np.uint8)
            cv_mod.cv2.line(diag, (500, 380), (560, 320), blended, thickness=2, lineType=cv_mod.cv2.LINE_AA)
            self.assertIsNotNone(fv_mod.FishingVision.detect_red_line(diag))

        # 7. Smooth sunset beach gradient (where binary HSV slices a thin H=6..8 isocontour out of
        # orange sand whose flanks have near-identical continuous redness) must be rejected by the
        # two-sided continuous redness ridge check, while a real glowing ACES sunset red line
        # (RGB 254,98,44) crossing sunset water/sand passes cleanly.
        sunset_grad = np.full((720, 1280, 3), (54, 82, 182), dtype=np.uint8)
        cv_mod.cv2.line(sunset_grad, (100, 455), (220, 415), (52, 79, 185), thickness=3)
        self.assertIsNone(fv_mod.FishingVision.detect_red_line(sunset_grad))

        sunset_real = np.full((720, 1280, 3), (65, 85, 110), dtype=np.uint8)
        cv_mod.cv2.line(sunset_real, (420, 330), (600, 450), (44, 98, 254), thickness=3, lineType=cv_mod.cv2.LINE_AA)
        self.assertIsNotNone(fv_mod.FishingVision.detect_red_line(sunset_real))

        # 8. Sunset neon-pink beach filling a huge band of the ROI must NOT trigger false positives,
        # AND must NOT starve out a real red fishing line crossing near/over the pink beach via
        # hundreds of long interior Hough chords.
        pink_beach = np.full((720, 1280, 3), (70, 90, 125), dtype=np.uint8)
        pink_bgr = tuple(int(x) for x in cv_mod.cv2.cvtColor(np.uint8([[[172, 130, 215]]]), cv_mod.cv2.COLOR_HSV2BGR)[0, 0])
        cv_mod.cv2.rectangle(pink_beach, (460, 230), (1240, 440), pink_bgr, -1)
        self.assertIsNone(fv_mod.FishingVision.detect_red_line(pink_beach))

        pink_with_line = pink_beach.copy()
        cv_mod.cv2.line(pink_with_line, (580, 420), (840, 305), (45, 50, 255), thickness=3, lineType=cv_mod.cv2.LINE_AA)
        self.assertIsNotNone(fv_mod.FishingVision.detect_red_line(pink_with_line))

        # 9. Thin red fishing lines blended over bright cyan-blue ocean water (720p low graphics
        # without bloom: H~150..157, S~98..134, V~180..198; and 1080p high peak crimson: H~163,
        # S~165, V~230) must be detected, while solid vivid magenta props remain rejected.
        for h_val, s_val, v_val in ((151, 102, 182), (156, 130, 196), (163, 165, 230)):
            cyan_water = np.full((720, 1280, 3), (180, 135, 25), dtype=np.uint8)
            cool_bgr = tuple(
                int(x) for x in cv_mod.cv2.cvtColor(np.uint8([[[h_val, s_val, v_val]]]), cv_mod.cv2.COLOR_HSV2BGR)[0, 0]
            )
            cv_mod.cv2.line(cyan_water, (460, 220), (740, 390), cool_bgr, thickness=2, lineType=cv_mod.cv2.LINE_AA)
            self.assertIsNotNone(fv_mod.FishingVision.detect_red_line(cyan_water))

        solid_magenta = np.full((720, 1280, 3), (180, 135, 25), dtype=np.uint8)
        mag_bgr = tuple(int(x) for x in cv_mod.cv2.cvtColor(np.uint8([[[155, 140, 210]]]), cv_mod.cv2.COLOR_HSV2BGR)[0, 0])
        cv_mod.cv2.rectangle(solid_magenta, (520, 240), (760, 400), mag_bgr, -1)
        self.assertIsNone(fv_mod.FishingVision.detect_red_line(solid_magenta))

    def test_run_reel_loop_adapts_idle_sleep_for_slow_capture(self) -> None:
        """Slow screencap latency reduces redundant idle sleep so red-line polling stays responsive."""
        adapter = self._FakeClockAdapter()
        sleeps: list[float] = []

        def _capture() -> np.ndarray:
            adapter.now += 0.20  # simulate 200ms slow FramePool capture
            return np.zeros((4, 4, 3), dtype=np.uint8)

        def _sleep(sec: float) -> bool:
            sleeps.append(sec)
            adapter.now += sec
            return True

        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: adapter.now >= 2.00,
            detect_red_line=lambda _f, region=None: None,
        )

        res = fv_mod.run_reel_loop(
            adapter,
            vision,
            capture_frame=_capture,
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: adapter.now,
            reel_timeout=10.0,
            hdr_guard=False,
        )
        self.assertEqual(res.outcome, "caught")
        # After initial_lift_s (1.10s), polling sleeps must shrink to minimal yield (0.005s), not 0.055s.
        self.assertIn(0.005, sleeps)
        self.assertNotIn(0.055, sleeps)

    def test_run_reel_loop_suppresses_static_background_red_feature_from_white_lift(self) -> None:
        """Static background red features visible during the initial white-line lift never trigger releases,
        while a real red fishing line appearing later at a different position still pulses cleanly."""
        adapter = self._FakeClockAdapter()
        static_bg_seg = (180, 260, 290, 245)  # e.g. static red outfit/railing visible from t=0
        real_line_seg = (420, 330, 600, 450)  # real danger red line appearing at t=1.60..2.10s

        def _sleep(sec: float) -> bool:
            adapter.now += sec
            return True

        def _detect_red(_frame, region=None, ignore_segments=()):
            del region
            candidates = [static_bg_seg]
            if 1.60 <= adapter.now < 2.10:
                candidates.append(real_line_seg)
            for seg in candidates:
                if any(fv_mod._segments_match_static_bg(seg, bg) for bg in ignore_segments):
                    continue
                return seg
            return None

        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _f: adapter.now >= 2.50,
            detect_red_line=_detect_red,
        )

        res = fv_mod.run_reel_loop(
            adapter,
            vision,
            capture_frame=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
            sleep_fn=_sleep,
            is_stopped=lambda: False,
            now_fn=lambda: adapter.now,
            reel_timeout=10.0,
            hdr_guard=False,
        )
        self.assertEqual(res.outcome, "caught")
        # Only the real red line burst at 1.60..2.10s triggers red_events (1 event); static bg is ignored!
        self.assertEqual(res.red_events, 1)
        # Zero releases during the non-red period [1.10, 1.59] despite static_bg_seg persisting!
        early_ups = [ts for ts, kind in adapter.events if kind == "up" and 1.00 <= ts < 1.58]
        self.assertEqual(early_ups, [])

    def test_reel_background_model_suppresses_shifted_multi_red_clutter_without_hiding_real_line(self) -> None:
        """Camera-aligned dual-snapshot delta-redness eliminates multiple static red props even
        after camera drift, while preserving real red lines and failing open on untextured scenes."""
        if not hasattr(cv_mod.cv2, "phaseCorrelate"):
            self.skipTest("requires real OpenCV runtime")

        rng = np.random.default_rng(42)
        base_scene = rng.integers(55, 135, size=(720, 1280, 3), dtype=np.uint8)
        base_scene[:, :, 2] = np.clip(base_scene[:, :, 2], 45, 95)

        def _render_scene(dx: int, dy: int, *, draw_real_red: bool = False) -> np.ndarray:
            canvas = np.roll(np.roll(base_scene, dy, axis=0), dx, axis=1).copy()
            # Two distinct bright-red architectural features: a horizontal pier beam and a vertical post.
            cv_mod.cv2.line(canvas, (710 + dx, 185 + dy), (840 + dx, 188 + dy), (35, 35, 245), thickness=3)
            cv_mod.cv2.line(canvas, (280 + dx, 155 + dy), (282 + dx, 245 + dy), (35, 35, 245), thickness=3)
            if draw_real_red:
                cv_mod.cv2.line(
                    canvas, (320, 310), (590, 485), (42, 42, 255), thickness=3, lineType=cv_mod.cv2.LINE_AA
                )
            return canvas

        # Without bg_model, single-frame detection hits the static red beam/post.
        static_0 = _render_scene(0, 0, draw_real_red=False)
        self.assertIsNotNone(fv_mod.FishingVision.detect_red_line(static_0))

        model = fv_mod.ReelBackgroundModel()
        self.assertTrue(model.observe_safe(0.55, static_0))
        self.assertTrue(model.observe_safe(0.90, _render_scene(8, 12, draw_real_red=False)))

        # Camera drifts further (+20, +16) during white/yellow line: BOTH beam & post are suppressed!
        shifted_safe = _render_scene(20, 16, draw_real_red=False)
        self.assertIsNone(fv_mod.FishingVision.detect_red_line(shifted_safe, bg_model=model))

        # Real danger red line appears on the same shifted scene: detected cleanly at the fishing line!
        shifted_danger = _render_scene(20, 16, draw_real_red=True)
        seg = fv_mod.FishingVision.detect_red_line(shifted_danger, bg_model=model)
        self.assertIsNotNone(seg)
        assert seg is not None
        self.assertGreater(seg[3] - seg[1], 40)

        # Dual-snapshot min protection: if a recent frame briefly had a transient orange/red artifact
        # at the fishing line while the older snapshot (>=0.30s ago) was clean, the real red line stays visible.
        self.assertTrue(model.observe_safe(1.10, shifted_danger))
        seg_after_transient = fv_mod.FishingVision.detect_red_line(shifted_danger, bg_model=model)
        self.assertIsNotNone(seg_after_transient)

        # Fail-open safety: on a flat untextured scene where phaseCorrelate has ~0 confidence,
        # aligned_bg returns None so single-frame detection still catches a real red line.
        flat = np.full((720, 1280, 3), (150, 125, 50), dtype=np.uint8)
        cv_mod.cv2.line(flat, (480, 380), (650, 270), (45, 45, 255), thickness=3, lineType=cv_mod.cv2.LINE_AA)
        self.assertIsNone(model.aligned_bg(flat))
        self.assertIsNotNone(fv_mod.FishingVision.detect_red_line(flat, bg_model=model))

    def test_is_cast_line_active_prevents_retract_loop_on_eating_or_fading_tab(self) -> None:
        """Never treat hidden Tab during eating or half-faded retract HUD as an active cast line."""
        vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=True,
            is_tool_visible=lambda f: f == "idle_full",
            is_fishing_rod_equipped=lambda f: f in ("idle_full", "idle_rod_only"),
            is_fishing_rod_active=lambda f: f == "cast_in_water",
        )
        # Idle with both Tab and rod icon -> idle, NOT cast
        self.assertTrue(fv_mod.is_idle_hud(vision, "idle_full"))
        self.assertFalse(fv_mod.is_cast_line_active(vision, "idle_full"))
        # Tab still fading in while idle rod icon already returned -> idle, NOT cast
        self.assertTrue(fv_mod.is_idle_hud(vision, "idle_rod_only"))
        self.assertFalse(fv_mod.is_cast_line_active(vision, "idle_rod_only"))
        # Eating animation hides both Tab and rod icons (not active cast) -> NOT cast
        self.assertFalse(fv_mod.is_idle_hud(vision, "eating_anim"))
        self.assertFalse(fv_mod.is_cast_line_active(vision, "eating_anim"))
        # Shifted active-cast rod icon present -> actively cast!
        self.assertFalse(fv_mod.is_idle_hud(vision, "cast_in_water"))
        self.assertTrue(fv_mod.is_cast_line_active(vision, "cast_in_water"))

        # retract_cast_and_wait must settle until Tab finishes fading in when rod_equipped arrives first
        frames = iter(["cast_in_water", "idle_rod_only", "idle_rod_only", "idle_full"])
        clicks: list[int] = []
        runtime = SimpleNamespace(
            stopped=False,
            capture=lambda: next(frames, "idle_full"),
            sleep=lambda _s: True,
        )
        adapter = SimpleNamespace(click_mouse=lambda btn, seconds=0.08: clicks.append(btn))
        ok = fv_mod.retract_cast_and_wait(runtime, adapter, vision, timeout_s=2.0, retries=1)
        self.assertTrue(ok)
        self.assertEqual(len(clicks), 1)
        # Iterator should have consumed through idle_full during the brief settle window.
        self.assertEqual(next(frames, "exhausted"), "exhausted")


@pytest.mark.parametrize(("steps", "yaws"), [
    pytest.param(["done", "done", "ocean_lost"], [-55, 55], id="lost-ocean"),
    pytest.param(["done", "done", "stalled"] * 3, [-55, -55, 110], id="three-stalled-stages"),
])
def test_inland_edge_nudge_unwinds_yaw_and_returns_to_shore_on_forward_failure(steps, yaws):
    action = cf_mod.CoastalFishingAction()
    runtime = SimpleNamespace(stopped=False, controller=object(), sleep=lambda _s: True)
    adapter = SimpleNamespace(release=lambda: None)
    with (
        patch.object(action, "_walk_guarded", side_effect=[*steps, "ocean"]) as walk,
        patch.object(nav_ctrl, "relative_camera") as camera,
    ):
        stage = action._try_inland_edge_nudge(runtime, adapter, "right", tracker=cf_mod.CoastalAdaptiveTracker())
    assert stage == 0
    assert [call.args[1:3] for call in camera.call_args_list] == [(yaw, 0) for yaw in yaws]
    # A low ocean ratio must not abort recovery before the shore lane.
    assert walk.call_args.args[2] == ("right",)
    assert not walk.call_args.kwargs.get("stop_on_ocean")
    assert walk.call_args.kwargs["stop_on_shore_lane"]


@pytest.mark.parametrize(("shape", "regions", "duration", "step", "flags", "expected"), [
    pytest.param(
        (100, 200), [None], 0.8, 0.10,
        dict(stop_on_front_ocean=True, stop_if_ocean_lost=True, min_ocean_ratio=0.035),
        "ocean_lost", id="lost-despite-front-probe",
    ),
    pytest.param(
        (100, 200), [np.s_[58:, :50], np.s_[:50, 130:]], 1.0, 0.12,
        dict(stop_on_ocean=True), "ocean", id="ignore-opposite-sand-then-stop-at-right-water",
    ),
    pytest.param(
        (100, 200), [np.s_[65:, 155:], np.s_[:45, 50:150]], 1.35, 0.12,
        dict(stop_on_front_ocean=True), "ocean", id="ignore-far-side-then-stop-at-front-rim",
    ),
    pytest.param(
        (720, 1280), [np.s_[:, 760:]] * 3, 0.30, 0.10,
        dict(stop_on_front_ocean=True), "done", id="side-shore-leaves-front-clear",
    ),
])
def test_walk_guarded_ocean_boundaries(shape, regions, duration, step, flags, expected):
    masks = []
    for region in regions:
        ocean = np.zeros(shape, dtype=np.uint8)
        if region is not None:
            ocean[region] = 255
        masks.append((ocean, np.zeros_like(ocean)))

    captured = 0

    def capture():
        nonlocal captured
        captured += 1
        return np.full((*shape, 3), captured * 25, dtype=np.uint8)

    forward = Binding("key", ord("W"))
    pressed = set()
    held_during_steps = []

    def sleep(_s):
        held_during_steps.append(pressed.copy())
        return True

    runtime = SimpleNamespace(stopped=False, capture=capture, sleep=sleep)
    adapter = SimpleNamespace(bindings={"forward": forward}, _down=pressed.add, _up=pressed.remove)
    with (
        patch.object(movement_mod, "segment_coastal_scene", side_effect=masks),
        patch.object(movement_mod, "coastal_scene_motion", return_value=8.0),
    ):
        result = cf_mod.CoastalFishingAction._walk_guarded(
            runtime, adapter, ("forward",), duration, ocean_side="right",
            step_s=step, tracker=cf_mod.CoastalAdaptiveTracker(), **flags,
        )
    assert result == expected
    assert captured == 1 + len(regions)  # initial frame + one per step
    assert held_during_steps == [{forward}] * len(regions)
    assert not pressed


class TestCoastalInlandEdgeNudge(unittest.TestCase):
    def test_inland_edge_nudge_succeeds_for_both_ocean_sides(self) -> None:
        action = cf_mod.CoastalFishingAction()
        for ocean_side, inland_key, expected_yaw in (("left", "right", 55), ("right", "left", -55)):
            calls: list[tuple[tuple[str, ...], float, bool]] = []
            yaws: list[tuple[int, int]] = []
            released = []
            blank_f = np.zeros((10, 10, 3), dtype=np.uint8)
            empty_m = np.zeros((10, 10), dtype=np.uint8)
            runtime = SimpleNamespace(
                stopped=False,
                controller=object(),
                capture=lambda: blank_f,
                sleep=lambda _s: True,
            )
            adapter = SimpleNamespace(release=lambda: released.append(True))

            def _fake_walk(_rt, _ad, keys, duration, *, ocean_side=None, tracker=None, stop_if_ocean_lost=False, **kw):
                del _rt, _ad, ocean_side, tracker, kw
                calls.append((tuple(keys), duration, stop_if_ocean_lost))
                return "done"

            with (
                patch.object(action, "_walk_guarded", side_effect=_fake_walk),
                patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: yaws.append((dx, dy))),
                patch.object(recovery_mod, "segment_coastal_scene", return_value=(empty_m, empty_m)),
                patch.object(recovery_mod, "extend_ocean_with_surf", return_value=empty_m),
                patch.object(recovery_mod, "analyze_coastline", return_value=SimpleNamespace(ocean_ratio=0.30, steer_err_x=0.0)),
            ):
                stage = action._try_inland_edge_nudge(runtime, adapter, ocean_side, tracker=cf_mod.CoastalAdaptiveTracker())

            self.assertEqual(stage, 1)
            self.assertEqual(len(released), 1)
            self.assertEqual(
                calls,
                [
                    (("backward", inland_key), 0.30, True),
                    ((inland_key,), 0.35, True),
                    (("forward",), 0.90, True),
                ],
            )
            # Stage 1 applies inland yaw to clear the bump, then unwinds it so patrol stays shore-parallel.
            self.assertEqual(yaws, [(expected_yaw, 0), (-expected_yaw, 0)])

    def test_inland_edge_nudge_aborts_immediately_on_inland_block_or_ocean_lost(self) -> None:
        action = cf_mod.CoastalFishingAction()
        for fail_step, reason, expect_seaward in (
            (0, "stalled", False),
            (0, "ocean_lost", True),
            (1, "ocean_lost", True),
            (1, "stalled", True),
        ):
            calls: list[tuple[tuple[str, ...], bool]] = []
            yaws: list[tuple[int, int]] = []
            runtime = SimpleNamespace(stopped=False, controller=object(), sleep=lambda _s: True)
            adapter = SimpleNamespace(release=lambda: None)

            def _fake_walk(_rt, _ad, keys, _dur, **kw):
                del _rt, _ad, _dur
                idx = len(calls)
                calls.append((tuple(keys), bool(kw.get("stop_on_shore_lane"))))
                return reason if idx == fail_step else "done"

            with (
                patch.object(action, "_walk_guarded", side_effect=_fake_walk),
                patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: yaws.append((dx, dy))),
            ):
                stage = action._try_inland_edge_nudge(runtime, adapter, "left", tracker=cf_mod.CoastalAdaptiveTracker())

            self.assertEqual(stage, 0)
            self.assertEqual(yaws, [])
            if expect_seaward:
                self.assertEqual(len(calls), fail_step + 2)
                self.assertEqual(calls[-1], (("left",), True))
            else:
                self.assertEqual(len(calls), fail_step + 1)

    def test_inland_edge_nudge_escalates_around_deep_concave_cove_and_returns_seaward(self) -> None:
        action = cf_mod.CoastalFishingAction()
        # Simulate a Tier-3 concave cove ("尖峰"): stage 0 & stage 1 forward hit the slanted cove
        # wall, stage 2 clears the apex cleanly, unwinds half yaw, and glides back seaward.
        calls: list[tuple[tuple[str, ...], float]] = []
        results = iter([
            "done", "done", "stalled",        # stage 0
            "done", "done", "ocean",          # stage 1 hits cove water ahead
            "done", "done", "done",           # stage 2 clears apex!
        ])
        yaws: list[tuple[int, int]] = []
        seaward_returns: list[tuple[str, float]] = []
        runtime = SimpleNamespace(stopped=False, controller=object(), sleep=lambda _s: True)
        adapter = SimpleNamespace(release=lambda: None)

        def _fake_walk(_rt, _ad, keys, duration, **kw):
            del _rt, _ad, kw
            calls.append((tuple(keys), duration))
            return next(results)

        with (
            patch.object(action, "_walk_guarded", side_effect=_fake_walk),
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: yaws.append((dx, dy))),
            patch.object(
                action,
                "_return_seaward_after_bypass",
                side_effect=lambda _rt, _ad, side, *, desired_offset_px, tracker=None: seaward_returns.append(
                    (side, desired_offset_px)
                ),
            ),
        ):
            stage = action._try_inland_edge_nudge(runtime, adapter, "right", desired_offset_px=45.0, tracker=cf_mod.CoastalAdaptiveTracker())

        self.assertEqual(stage, 3)
        self.assertEqual(seaward_returns, [("right", 45.0)])
        # Two inland nudges (-55, -55) during escalation + full unwind (+110) before seaward return.
        self.assertEqual(yaws, [(-55, 0), (-55, 0), (110, 0)])
        self.assertEqual(calls[-1], (("forward",), 1.70))

    def test_inland_edge_nudge_threads_corridor_when_deep_inland_boulder_blocks_further_strafe(self) -> None:
        action = cf_mod.CoastalFishingAction()
        # Stage 0 moved inland once, then Stage 1 inland hits a boulder beside the cove apex:
        # still tests forward through the gap and succeeds without aborting prematurely.
        results = iter([
            "done", "done", "stalled",   # stage 0: cleared initial edge, forward stalled on cove wall
            "done", "stalled", "done",   # stage 1: inland hit coral boulder, forward gap is open!
        ])
        runtime = SimpleNamespace(stopped=False, controller=object(), sleep=lambda _s: True)
        adapter = SimpleNamespace(release=lambda: None)
        with (
            patch.object(action, "_walk_guarded", side_effect=lambda *_a, **_kw: next(results)),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(action, "_return_seaward_after_bypass") as mock_ret,
        ):
            stage = action._try_inland_edge_nudge(runtime, adapter, "right", tracker=cf_mod.CoastalAdaptiveTracker())
        self.assertEqual(stage, 2)
        mock_ret.assert_called_once()

    def test_inland_nudge_budget_turns_around_at_tier2_dead_end_and_blocks_repeat_loop(self) -> None:
        # 1. Repeat stall within 20s walking time skips inland nudge immediately (breaks Tier-2 repeat loop).
        stages, _ = cf_mod._select_inland_nudge_budget(
            use_contour_2d=True,
            quick_stall_streak=0,
            ocean_ratio=0.30,
            walk_time=25.0,
            last_inland_nudge_walk=10.0,
            ahead_corridor_ratio=0.02,
            player_ocean_dist_px=65.0,
        )
        self.assertEqual(stages, 0)

        # 2. In 2D contour mode facing a solid land barrier / Tier-2 cliff dead-end (dry ahead corridor
        #    and pushed away from waterline >= 95px), skip inland nudge immediately on first stall.
        stages, _ = cf_mod._select_inland_nudge_budget(
            use_contour_2d=True,
            quick_stall_streak=0,
            ocean_ratio=0.35,
            walk_time=40.0,
            last_inland_nudge_walk=0.0,
            ahead_corridor_ratio=0.01,
            player_ocean_dist_px=148.0,
        )
        self.assertEqual(stages, 0)

        # 3. In 2D contour mode with tight waterline bump (< 95px) and plenty of ocean (>= 14%),
        #    cap to single-stage nudge (never Stage 2/3 deep inland escalation) with tightened 0.14 guardrail.
        stages, min_oc = cf_mod._select_inland_nudge_budget(
            use_contour_2d=True,
            quick_stall_streak=0,
            ocean_ratio=0.25,
            walk_time=40.0,
            last_inland_nudge_walk=0.0,
            ahead_corridor_ratio=0.02,
            player_ocean_dist_px=65.0,
        )
        self.assertEqual(stages, 1)
        self.assertGreaterEqual(min_oc, 0.14)

        # 4. In 2D contour mode when ocean is already scarce (< 14%), skip nudge instead of drifting inland.
        stages, _ = cf_mod._select_inland_nudge_budget(
            use_contour_2d=True,
            quick_stall_streak=0,
            ocean_ratio=0.11,
            walk_time=40.0,
            last_inland_nudge_walk=0.0,
            ahead_corridor_ratio=0.02,
            player_ocean_dist_px=65.0,
        )
        self.assertEqual(stages, 0)

    def test_inland_edge_nudge_respects_max_stages_cap_and_tight_min_ocean_ratio(self) -> None:
        action = cf_mod.CoastalFishingAction()
        walk_calls: list[tuple[tuple[str, ...], float | None]] = []
        results = iter(["done", "done", "stalled", "ocean"])  # stage 0 forward stalls -> immediate abort
        runtime = SimpleNamespace(stopped=False, controller=object(), sleep=lambda _s: True)
        adapter = SimpleNamespace(release=lambda: None)

        def _fake_walk(_rt, _ad, keys, _dur, **kw):
            walk_calls.append((tuple(keys), kw.get("min_ocean_ratio")))
            return next(results)

        with (
            patch.object(action, "_walk_guarded", side_effect=_fake_walk),
            patch.object(nav_ctrl, "relative_camera"),
        ):
            stage = action._try_inland_edge_nudge(
                runtime, adapter, "left", max_stages=1, min_ocean_ratio=0.14,
                tracker=cf_mod.CoastalAdaptiveTracker(),
            )
        self.assertEqual(stage, 0)
        # Only ran Stage 0 (3 steps) + abort seaward return (1 step); never escalated to Stage 2/3!
        self.assertEqual(len(walk_calls), 4)
        self.assertEqual(walk_calls[0][1], 0.14)
        self.assertEqual(walk_calls[1][1], 0.14)
        self.assertEqual(walk_calls[2][1], 0.14)

    def test_unwind_yaw_splits_large_accumulated_turn_into_safe_chunks(self) -> None:
        runtime = SimpleNamespace(stopped=False, controller=object(), sleep=lambda _s: True)
        steps: list[int] = []
        with patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, _dy, **_kw: steps.append(dx)):
            cf_mod.CoastalFishingAction._unwind_yaw(runtime, 620)
        self.assertEqual(sum(steps), -620)
        self.assertTrue(all(abs(s) <= 240 for s in steps))

    def test_coastal_patrol_only_skips_rod_fish_scan_and_stats(self) -> None:
        action = cf_mod.CoastalFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        ocean = np.zeros((720, 1280), dtype=np.uint8)
        ocean[:, :420] = 255
        empty = np.zeros((720, 1280), dtype=np.uint8)
        logs: list[str] = []
        downs: list[object] = []
        ticks = {"n": 0}

        class _FakeAdapter:
            bindings = {"forward": Binding("key", ord("W"))}

            def check(self) -> None:
                pass

            def foreground(self) -> bool:
                return True

            def _down(self, b: object) -> None:
                downs.append(b)

            def _up(self, _b: object) -> None:
                pass

            def release(self) -> None:
                pass

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            display_profile=cf_mod.DisplayProfile.WINDOWED,
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _s: None,
            log=lambda msg, **_kw: logs.append(str(msg)),
            ocr=lambda *_a, **_kw: (),
            find_text=lambda *_a, **_kw: None,
            _foreground_input=lambda: _FakeAdapter(),
        )

        def _fake_analyze(_f, _side, **_kw):
            ticks["n"] += 1
            if ticks["n"] >= 2:
                rt.stopped = True
            return SimpleNamespace(
                ocean_ratio=0.30,
                front_ocean_ratio=0.05,
                ahead_x=None,
                side_x=None,
                steer_err_x=10.0,
                has_ahead_coast=True,
                inland_ocean_ratio=0.0,
            )

        argv = SimpleNamespace(
            node_name="Obsyc_CoastalPatrolTest",
            custom_action_param='{"patrol_only": true, "coast_offset_px": 140}',
        )
        with (
            patch.object(cf_mod, "Runtime", return_value=rt),
            patch.object(
                cf_mod,
                "FishingVision",
                return_value=SimpleNamespace(bite_ready=False, tool_tab_ready=False, rod_action_ready=False),
            ),
            patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=False)),
            patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
            patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
            patch.object(cf_mod, "CoastalSampleCollector", return_value=SimpleNamespace(submit=lambda *a, **kw: None, maybe_capture_lighting_shift=lambda _f: None)),
            patch.object(cf_mod, "ensure_fishing_rod_equipped", side_effect=AssertionError("should not equip rod")),
            patch.object(cf_mod, "detect_fish_shadows", side_effect=AssertionError("should not scan fish")),
            patch.object(cf_mod, "FishingSessionTracker", side_effect=AssertionError("should not record fishing stats")),
            patch.object(cf_mod, "segment_open_ocean", return_value=ocean),
            patch.object(cf_mod, "segment_coastal_scene", return_value=(ocean, empty)),
            patch.object(cf_mod, "detect_ocean_side", return_value="left"),
            patch.object(cf_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(cf_mod, "analyze_coastline", side_effect=_fake_analyze),
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(cf_mod, "pitch_to_top_down"),
        ):
            ok = action.run(object(), argv)

        self.assertTrue(ok)
        self.assertGreaterEqual(len(downs), 1)
        self.assertTrue(any("跑图测试" in m for m in logs))

    def test_concave_bay_steering_and_sprint_brake_pivot_in_place_around_90deg_cove(self) -> None:
        # 1. Straight coast: untouched steering, sprint allowed.
        self.assertAlmostEqual(
            cf_mod._apply_concave_bay_steering(
                "left", 32.0, front_ocean_ratio=0.04, ahead_x=532.0, side_x=530.0, ahead_corridor_ratio=0.0
            ),
            32.0,
        )
        self.assertTrue(
            cf_mod._should_patrol_sprint(
                walking=True, err_x=32.0, ocean_ratio=0.30, ahead_corridor_ratio=0.0
            )
        )
        # 2. Normal angled shore-hugging (distant top-band fr=0.67, feet-ahead corridor clear cor=0.10):
        #    MUST leave raw steer_err_x untouched and NOT force an inland arc or sprint flicker!
        self.assertAlmostEqual(
            cf_mod._apply_concave_bay_steering(
                "right", -8.0, front_ocean_ratio=0.67, ahead_x=400.0, side_x=817.0, ahead_corridor_ratio=0.10
            ),
            -8.0,
        )
        self.assertTrue(
            cf_mod._should_patrol_sprint(
                walking=True, err_x=-8.0, ocean_ratio=0.35, ahead_corridor_ratio=0.10
            )
        )
        # 3. Distant horizon fr>=0.68 with clear feet corridor (cor=0.12): gentle walking bias (165px < 215px), no full-stop pivot.
        gentle = cf_mod._apply_concave_bay_steering(
            "left", 20.0, front_ocean_ratio=0.72, ahead_x=580.0, side_x=450.0, ahead_corridor_ratio=0.12
        )
        self.assertAlmostEqual(gentle, 165.0)
        # 4. Real 90-deg dead-end concave bay blocking feet-ahead corridor (cor=0.43..0.52, fr>=0.58):
        #    brakes sprint and overrides err_x to +/-230px so patrol pivots inland in place.
        self.assertFalse(
            cf_mod._should_patrol_sprint(
                walking=True, err_x=38.0, ocean_ratio=0.38, ahead_corridor_ratio=0.43
            )
        )
        piv_left = cf_mod._apply_concave_bay_steering(
            "left", 38.4, front_ocean_ratio=0.66, ahead_x=705.0, side_x=403.0, ahead_corridor_ratio=0.52
        )
        self.assertGreaterEqual(piv_left, 230.0)
        piv_right = cf_mod._apply_concave_bay_steering(
            "right", -81.7, front_ocean_ratio=0.592, ahead_x=616.0, side_x=910.0, ahead_corridor_ratio=0.36
        )
        self.assertLessEqual(piv_right, -230.0)

    def test_return_seaward_after_bypass_does_not_abort_inland_when_ocean_briefly_out_of_view(self) -> None:
        action = cf_mod.CoastalFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        empty = np.zeros((720, 1280), dtype=np.uint8)
        held_seq: list[set[str]] = []
        cur_held: set[str] = set()

        class _FakeAdapter:
            bindings = {"forward": "W", "left": "A", "right": "D"}

            def _down(self, b: str) -> None:
                cur_held.add(b)
                held_seq.append(set(cur_held))

            def _up(self, b: str) -> None:
                cur_held.discard(b)
                held_seq.append(set(cur_held))

            def release(self) -> None:
                cur_held.clear()

        # First 2 frames deep inland (ocean_ratio=0.01 < 0.03): MUST NOT abort; switches to pure seaward ("D").
        # Frame 3 back on shoreline lane (ocean_ratio=0.22, err=10): cleanly exits!
        states = iter([
            SimpleNamespace(ocean_ratio=0.01, front_ocean_ratio=0.0, steer_err_x=None),
            SimpleNamespace(ocean_ratio=0.04, front_ocean_ratio=0.0, steer_err_x=-180.0),
            SimpleNamespace(ocean_ratio=0.22, front_ocean_ratio=0.05, steer_err_x=10.0),
        ])
        calls = {"n": 0}
        t_now = [0.0]

        def _fake_mono() -> float:
            t_now[0] += 0.10
            return t_now[0]

        def _fake_analyze(*_a, **_kw):
            calls["n"] += 1
            return next(states)

        rt = SimpleNamespace(stopped=False, capture=lambda: frame, sleep=lambda _s: None)
        with (
            patch.object(recovery_mod, "segment_coastal_scene", return_value=(empty, empty)),
            patch.object(recovery_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
            patch.object(recovery_mod, "analyze_coastline", side_effect=_fake_analyze),
            patch.object(recovery_mod, "coastal_scene_motion", return_value=8.0),
            patch.object(cf_mod.task_time, "monotonic", side_effect=_fake_mono),
        ):
            action._return_seaward_after_bypass(rt, _FakeAdapter(), "right", desired_offset_px=140.0, tracker=cf_mod.CoastalAdaptiveTracker())

        self.assertEqual(calls["n"], 3)
        self.assertIn({"D"}, held_seq)

    def test_stage1_inland_edge_nudge_returns_seaward_when_off_lane_inland(self) -> None:
        action = cf_mod.CoastalFishingAction()
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        empty = np.zeros((100, 200), dtype=np.uint8)
        for ocean_ratio, steer_err_x, expect_ret in (
            (0.08, -140.0, True),   # off-lane inland -> brief seaward return (1.2s)
            (0.28, -20.0, False),   # already on shore lane -> skip return
        ):
            ret_calls: list[float] = []
            runtime = SimpleNamespace(
                stopped=False,
                controller=object(),
                capture=lambda: frame,
                sleep=lambda _s: True,
            )
            adapter = SimpleNamespace(release=lambda: None)
            with (
                patch.object(action, "_walk_guarded", return_value="done"),
                patch.object(nav_ctrl, "relative_camera"),
                patch.object(recovery_mod, "segment_coastal_scene", return_value=(empty, empty)),
                patch.object(recovery_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
                patch.object(
                    recovery_mod,
                    "analyze_coastline",
                    return_value=SimpleNamespace(ocean_ratio=ocean_ratio, steer_err_x=steer_err_x),
                ),
                patch.object(
                    action,
                    "_return_seaward_after_bypass",
                    side_effect=lambda *_a, max_duration_s=2.8, **_kw: ret_calls.append(max_duration_s),
                ),
            ):
                stage = action._try_inland_edge_nudge(runtime, adapter, "left", desired_offset_px=45.0, tracker=cf_mod.CoastalAdaptiveTracker())
            self.assertEqual(stage, 1)
            if expect_ret:
                self.assertEqual(ret_calls, [1.2])
            else:
                self.assertEqual(ret_calls, [])

    def test_ahead_horizon_ocean_ratio_detects_top_band_ocean_on_wide_beach(self) -> None:
        empty = np.zeros((720, 1280), dtype=np.uint8)
        self.assertEqual(cf_mod._ahead_horizon_ocean_ratio(empty), 0.0)
        top_ocean = np.zeros((720, 1280), dtype=np.uint8)
        top_ocean[:140, 200:1080] = 255
        self.assertGreater(cf_mod._ahead_horizon_ocean_ratio(top_ocean), 0.50)

    def test_red_reticle_detects_wide_aspect_and_sunset_warm_sand_via_tophat(self) -> None:
        import cv2 as _cv2

        cv_vis = cv_mod.CoastalVision()
        fake_ai = SimpleNamespace(
            classify=lambda *_a, **_kw: SimpleNamespace(label="red", confidence=0.95)
        )

        # Case 1: Slightly wider elliptical red reticle (~1.57 aspect) on cool dark ground.
        img_wide = np.full((720, 1280, 3), (75, 110, 45), dtype=np.uint8)
        _cv2.ellipse(img_wide, (640, 320), (35, 22), 0, 0, 360, (25, 30, 235), 2)
        _cv2.circle(img_wide, (640, 320), 5, (25, 30, 235), -1)
        with patch.object(cv_mod, "get_reticle_classifier", return_value=fake_ai):
            res_wide = cv_vis.detect_cast_reticle(img_wide)
        self.assertIsNotNone(res_wide)
        assert res_wide is not None
        self.assertEqual(res_wide.state, "red")
        self.assertLess(abs(res_wide.cx - 640), 6)
        self.assertLess(abs(res_wide.cy - 320), 6)

        # Case 2: Warm orange-red sunset beach (triggers global HSV red mask across the entire sand)
        # with a thin bright crimson reticle ring -> isolated via local red-prominence top-hat.
        sunset_sand = np.full((720, 1280, 3), (62, 92, 192), dtype=np.uint8)
        with patch.object(cv_mod, "get_reticle_classifier", return_value=fake_ai):
            self.assertIsNone(cv_vis.detect_cast_reticle(sunset_sand))

        sunset_with_ret = sunset_sand.copy()
        _cv2.ellipse(sunset_with_ret, (610, 290), (32, 22), 0, 0, 360, (20, 22, 245), 2)
        _cv2.circle(sunset_with_ret, (610, 290), 5, (20, 22, 245), -1)
        with patch.object(cv_mod, "get_reticle_classifier", return_value=fake_ai):
            res_sun = cv_vis.detect_cast_reticle(sunset_with_ret)
        self.assertIsNotNone(res_sun)
        assert res_sun is not None
        self.assertEqual(res_sun.state, "red")
        self.assertLess(abs(res_sun.cx - 610), 6)
        self.assertLess(abs(res_sun.cy - 290), 6)

    def test_curved_forward_progress_recovers_arc_walk_while_keeping_wall_slide_sensitivity(self) -> None:
        # Smooth left-curving coast walk (dy=+88, dx=-146, angle=+60deg): true progress > 145px (~18+ px/s -> not stalled!).
        self.assertGreater(cf_mod._curved_forward_progress_px(88.0, -146.0, 60.0), 145.0)
        # Smooth right-curving coast walk (dy=+88, dx=+146, angle=-60deg): symmetric.
        self.assertGreater(cf_mod._curved_forward_progress_px(88.0, 146.0, -60.0), 145.0)
        # Straight diagonal wall sliding with zero camera rotation: stays at pure dy (5px -> stalled!).
        self.assertAlmostEqual(cf_mod._curved_forward_progress_px(5.0, 140.0, 0.0), 5.0, places=3)
        # Rotating in place with zero ground translation: stays near 0px (stalled!).
        self.assertLess(abs(cf_mod._curved_forward_progress_px(1.0, -1.0, 60.0)), 2.0)

    def test_patrol_steer_step_pivots_early_on_seaward_bend_and_boosts_sustained_curve_gain(self) -> None:
        # Seaward bend > 165px pivots in place instead of charging off the beach.
        piv, sea, dx = cf_mod._patrol_steer_step("right", 180.0, 120.0)
        self.assertTrue(piv)
        self.assertTrue(sea)
        self.assertEqual(dx, 90)

        piv_l, sea_l, dx_l = cf_mod._patrol_steer_step("left", -180.0, -120.0)
        self.assertTrue(piv_l)
        self.assertTrue(sea_l)
        self.assertEqual(dx_l, -90)

        # Inland bend at 180px stays walking (only pivots inland above 215px) with boosted 0.42 gain.
        piv_in, sea_in, dx_in = cf_mod._patrol_steer_step("right", -120.0, -100.0)
        self.assertFalse(piv_in)
        self.assertFalse(sea_in)
        self.assertEqual(dx_in, -50)

        # Sign-flip oscillation stays damped at 0.20 gain.
        piv_osc, _, dx_osc = cf_mod._patrol_steer_step("right", 120.0, -80.0)
        self.assertFalse(piv_osc)
        self.assertEqual(dx_osc, 24)

    def test_reacquire_lost_coast_walks_toward_distant_ocean_sliver_before_aligning(self) -> None:
        action = cf_mod.CoastalFishingAction()
        h, w = 100, 200
        # 6% distant ocean sliver on first scan step -> must walk forward toward it before resuming.
        distant = np.zeros((h, w), dtype=np.uint8)
        distant[:12, :100] = 255  # 1200 / 20000 = 6%
        close = np.zeros((h, w), dtype=np.uint8)
        close[:, :60] = 255  # 30%
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        seg_seq = iter([(distant, np.zeros_like(distant)), (close, np.zeros_like(close))])
        walk_calls: list[tuple[str, ...]] = []

        rt = SimpleNamespace(stopped=False, controller=object(), capture=lambda: frame, sleep=lambda _s: True)
        ad = SimpleNamespace(release=lambda: None)
        with (
            patch.object(nav_ctrl, "relative_camera"),
            patch.object(scan_mod, "segment_coastal_scene", side_effect=lambda *_a, **_kw: next(seg_seq)),
            patch.object(scan_mod, "detect_ocean_side", return_value="left"),
            patch.object(
                action,
                "_walk_guarded",
                side_effect=lambda _rt, _ad, keys, *_a, **_kw: walk_calls.append(tuple(keys)) or "ocean",
            ),
        ):
            side, ok = action._reacquire_lost_coast(rt, ad, "right", desired_offset_px=140.0, allow_map_return=False, tracker=cf_mod.CoastalAdaptiveTracker())
        self.assertTrue(ok)
        self.assertEqual(side, "left")
        self.assertEqual(walk_calls, [("forward",)])

    def test_coastal_patrol_profile_v0117_and_no_sprint_disable_sprint_and_use_legacy_steering(self) -> None:
        self.assertEqual(cf_mod._normalize_patrol_profile("current"), "current")
        self.assertEqual(cf_mod._normalize_patrol_profile("no_sprint"), "no_sprint")
        self.assertEqual(cf_mod._normalize_patrol_profile("v0118"), "v0118")
        self.assertEqual(cf_mod._normalize_patrol_profile("v0117"), "v0117")
        self.assertEqual(cf_mod._normalize_patrol_profile("unknown"), "contour_2d")

        for profile, expected_tag in (
            ("no_sprint", "关闭自动奔跑"),
            ("v0118", "v0.1.18 规则"),
            ("v0117", "v0.1.17 原版"),
        ):
            action = cf_mod.CoastalFishingAction()
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            ocean = np.zeros((720, 1280), dtype=np.uint8)
            ocean[:, :400] = 255
            empty = np.zeros((720, 1280), dtype=np.uint8)
            logs: list[str] = []
            downs: list[object] = []

            class _FakeAdapter:
                bindings = {"forward": "W", "left": "A", "right": "D", "backward": "S"}

                def check(self) -> None:
                    pass

                def foreground(self) -> bool:
                    return True

                def _down(self, b: object) -> None:
                    downs.append(b)

                def _up(self, _b: object) -> None:
                    pass

                def release(self) -> None:
                    pass

            rt = SimpleNamespace(
                stopped=False,
                controller=object(),
                display_profile=cf_mod.DisplayProfile.WINDOWED,
                capture_vertical_scale=1.0,
                capture=lambda: frame,
                sleep=lambda _s: None,
                ocr=lambda *_a, **_kw: (),
                find_text=lambda *a, **kw: None,
                log=lambda msg, **kw: logs.append(msg),
                _foreground_input=lambda: _FakeAdapter(),
            )
            ticks = {"n": 0}

            offsets_seen: list[float] = []

            def _fake_analyze(_f, _side, **kw):
                offsets_seen.append(float(kw.get("desired_offset_px", -1.0)))
                ticks["n"] += 1
                if ticks["n"] >= 4:
                    rt.stopped = True
                return SimpleNamespace(
                    ocean_ratio=0.30,
                    front_ocean_ratio=0.05,
                    ahead_x=None,
                    side_x=None,
                    steer_err_x=10.0,
                    has_ahead_coast=True,
                    inland_ocean_ratio=0.0,
                )

            # Simulate ObsycFramework pipeline_override replacing custom_action_param with only patrol_profile:
            # Obsyc_CoastalPatrolTest must STILL stay patrol_only=True (no rod/fish) and use 45px offset.
            argv = SimpleNamespace(
                node_name="Obsyc_CoastalPatrolTest",
                custom_action_param=f'{{"patrol_profile": "{profile}"}}',
            )
            with (
                patch.object(cf_mod, "Runtime", return_value=rt),
                patch.object(
                    cf_mod,
                    "FishingVision",
                    return_value=SimpleNamespace(bite_ready=False, tool_tab_ready=False, rod_action_ready=False),
                ),
                patch.object(cf_mod, "CoastalVision", return_value=SimpleNamespace(reticle_ready=False)),
                patch.object(cf_mod, "DialogueDetector", return_value=SimpleNamespace(detect=lambda _f: None)),
                patch.object(cf_mod, "FoodVision", return_value=SimpleNamespace(ready=False)),
                patch.object(
                    cf_mod,
                    "CoastalSampleCollector",
                    return_value=SimpleNamespace(submit=lambda *a, **kw: None, maybe_capture_lighting_shift=lambda _f: None),
                ),
                patch.object(cf_mod, "ensure_fishing_rod_equipped", side_effect=AssertionError("must not equip rod")),
                patch.object(cf_mod, "detect_fish_shadows", side_effect=AssertionError("must not scan fish")),
                patch.object(steering_mod, "_ensure_patrol_sprint", side_effect=AssertionError("sprint must stay disabled")),
                patch.object(cf_mod, "segment_open_ocean", return_value=ocean),
                patch.object(cf_mod, "segment_coastal_scene", return_value=(ocean, empty)),
                patch.object(cf_mod, "detect_ocean_side", return_value="left"),
                patch.object(cf_mod, "extend_ocean_with_surf", side_effect=lambda _f, oc, **_kw: oc),
                patch.object(cf_mod, "analyze_coastline", side_effect=_fake_analyze),
                patch.object(nav_ctrl, "relative_camera"),
                patch.object(cf_mod, "pitch_to_top_down"),
            ):
                ok = action.run(object(), argv)
            self.assertTrue(ok)
            self.assertGreaterEqual(len(downs), 1)
            self.assertTrue(all(abs(x - 45.0) < 1e-6 for x in offsets_seen), offsets_seen)
            self.assertTrue(any(expected_tag in m for m in logs), f"missing {expected_tag} in {logs}")

    def test_analyze_coastline_ignores_opposite_side_peninsula_ocean_and_eliminates_jitter(self) -> None:
        h, w = 720, 1280
        dummy = np.zeros((h, w, 3), dtype=np.uint8)

        # 1. Rounded peninsula tip (ocean_side="right"): ocean wraps across top (y<120) connecting
        #    left-side sea (x=120..420, y=120..260) and right-side sea (x=820..1279, y=120..500)
        #    into ONE connected component. Must trace right edge (820), NEVER snap left to 120!
        pen_r = np.zeros((h, w), dtype=np.uint8)
        pen_r[:120, :] = 255
        pen_r[120:260, 120:420] = 255
        pen_r[120:500, 820:] = 255
        st_r = cv_mod.analyze_coastline(dummy, "right", ocean_mask=pen_r, desired_offset_px=45.0)
        self.assertIsNotNone(st_r.ahead_x)
        assert st_r.ahead_x is not None
        self.assertGreaterEqual(st_r.ahead_x, 815.0)
        self.assertGreater(st_r.steer_err_x, 100.0)

        # 2. Mirror peninsula tip (ocean_side="left"): must trace left edge (459), NEVER snap right to 1160!
        pen_l = np.zeros((h, w), dtype=np.uint8)
        pen_l[:120, :] = 255
        pen_l[120:500, :460] = 255
        pen_l[120:260, 860:1160] = 255
        st_l = cv_mod.analyze_coastline(dummy, "left", ocean_mask=pen_l, desired_offset_px=45.0)
        self.assertIsNotNone(st_l.ahead_x)
        assert st_l.ahead_x is not None
        self.assertLessEqual(st_l.ahead_x, 465.0)
        self.assertLess(st_l.steer_err_x, -100.0)

        # 3. Genuine unbroken 90-deg concave bay dead ahead on right (x=0..1279 at y=140..330):
        #    must still report ahead_x=0 so patrol steers inland (left).
        bay_r = np.zeros((h, w), dtype=np.uint8)
        bay_r[:340, :] = 255
        bay_r[340:500, 820:] = 255
        st_bay = cv_mod.analyze_coastline(dummy, "right", ocean_mask=bay_r, desired_offset_px=45.0)
        self.assertEqual(st_bay.ahead_x, 0.0)
        self.assertLess(st_bay.steer_err_x, -300.0)

        # 4. Offshore rock (60px wide) inside active right sea: must keep near shore (760), not jump to 900.
        rock_r = np.zeros((h, w), dtype=np.uint8)
        rock_r[120:500, 760:840] = 255
        rock_r[120:500, 900:] = 255
        rock_r[:120, 760:] = 255
        st_rock = cv_mod.analyze_coastline(dummy, "right", ocean_mask=rock_r, desired_offset_px=45.0)
        self.assertEqual(st_rock.ahead_x, 760.0)

    def test_plan_coastal_contour_2d_handles_straight_peninsula_cove_and_pier(self) -> None:
        h, w = 720, 1280

        # 1. Straight right-side ocean (x >= 700): target straight ahead (~0 deg), straight sprint allowed.
        straight_r = np.zeros((h, w), dtype=np.uint8)
        straight_r[:, 700:] = 255
        p_str = cv_mod.plan_coastal_contour_2d(straight_r, "right", desired_offset_px=55.0)
        self.assertIsNotNone(p_str)
        assert p_str is not None
        self.assertLess(abs(p_str.bearing_deg), 8.0)
        self.assertLess(abs(p_str.preview_bearing_deg), 10.0)
        self.assertTrue(
            cf_mod._should_contour_2d_sprint(
                walking=True, plan=p_str, ocean_ratio=0.40, ahead_corridor_ratio=0.0, straight_patrol_ticks=5
            )
        )

        # 2. Rounded peninsula tip (ocean on top, top-left, and top-right; land disk at bottom-center):
        #    keeping ocean on the RIGHT goes counter-clockwise smoothly over the top (negative bearing,
        #    NEVER spinning right into the dead-end tip or oscillating).
        pen = np.full((h, w), 255, dtype=np.uint8)
        cv_mod.cv2.circle(pen, (640, 520), 340, 0, -1)
        p_pen = cv_mod.plan_coastal_contour_2d(pen, "right", desired_offset_px=55.0)
        self.assertIsNotNone(p_pen)
        assert p_pen is not None
        self.assertLess(p_pen.bearing_deg, -5.0)
        self.assertGreater(p_pen.bearing_deg, -95.0)

        # 3. 90-deg concave bay on left (ocean covers left x < 580 AND top y < 350):
        #    2D contour bends sharply right (inland, bearing > +45 deg), pivoting cleanly & braking sprint.
        cove_l = np.zeros((h, w), dtype=np.uint8)
        cove_l[:, :580] = 255
        cove_l[:350, :] = 255
        p_cove = cv_mod.plan_coastal_contour_2d(cove_l, "left", desired_offset_px=55.0)
        self.assertIsNotNone(p_cove)
        assert p_cove is not None
        self.assertGreater(p_cove.bearing_deg, 45.0)
        piv, sea, dx = cf_mod._contour_2d_steer_step("left", p_cove.bearing_deg, 0.0)
        self.assertTrue(piv)
        self.assertFalse(sea)
        self.assertGreater(dx, 150)
        self.assertFalse(
            cf_mod._should_contour_2d_sprint(
                walking=True, plan=p_cove, ocean_ratio=0.50, ahead_corridor_ratio=0.0, straight_patrol_ticks=8
            )
        )

        # 4. Pier sticking inland from the right ocean (x=540..700, y=180..320):
        #    contour automatically bows left (negative bearing) around the pier!
        pier = np.zeros((h, w), dtype=np.uint8)
        pier[180:320, 540:710] = 255
        p_pier = cv_mod.plan_coastal_contour_2d(straight_r, "right", pier_mask=pier, desired_offset_px=55.0)
        self.assertIsNotNone(p_pier)
        assert p_pier is not None
        self.assertLess(p_pier.bearing_deg, -12.0)

        # 5. Isolated inland false-positive ocean puddle near the player must be ignored (does not touch
        #    screen border), preventing backward reversal onto an inland ring!
        with_puddle = straight_r.copy()
        cv_mod.cv2.circle(with_puddle, (460, 460), 65, 255, -1)
        p_pud = cv_mod.plan_coastal_contour_2d(with_puddle, "right", desired_offset_px=55.0)
        self.assertIsNotNone(p_pud)
        assert p_pud is not None
        self.assertLess(abs(p_pud.bearing_deg), 12.0)

        # 6. Profile normalization includes both contour_2d profiles.
        self.assertEqual(cf_mod._normalize_patrol_profile("contour_2d"), "contour_2d")
        self.assertEqual(cf_mod._normalize_patrol_profile("contour_2d_walk"), "contour_2d_walk")

    def test_shore_odometry_rejects_single_floating_beacon_while_tracking_real_terrain(self) -> None:
        h, w = 720, 1280
        ocean = np.zeros((h, w), dtype=np.uint8)
        ocean[:, :380] = 255

        # 1. Smooth featureless beach with only a single high-contrast floating quest beacon
        #    (`◎▸`, ~45x45px) shifting slightly: must NEVER spoof a stationary ground match.
        def _draw_beacon(img: np.ndarray, cx: int, cy: int) -> None:
            cv_mod.cv2.circle(img, (cx, cy), 18, (80, 235, 255), -1)
            cv_mod.cv2.circle(img, (cx, cy), 10, (30, 35, 45), -1)
            cv_mod.cv2.circle(img, (cx, cy), 5, (235, 245, 255), -1)
            pts = np.array([[cx + 22, cy - 8], [cx + 34, cy], [cx + 22, cy + 8]], dtype=np.int32)
            cv_mod.cv2.fillConvexPoly(img, pts, (80, 235, 255))

        smooth1 = np.full((h, w, 3), (120, 100, 130), dtype=np.uint8)
        smooth2 = smooth1.copy()
        _draw_beacon(smooth1, 1010, 225)
        _draw_beacon(smooth2, 1014, 214)
        f_s1 = cv_mod.extract_shore_features(smooth1, ocean_mask=ocean)
        f_s2 = cv_mod.extract_shore_features(smooth2, ocean_mask=ocean)
        matched_b, _, _, _, _ = cv_mod.match_shore_progress(f_s1, f_s2)
        self.assertFalse(matched_b)

        # 2. Genuinely textured shore: stationary scene triggers stall match (`dy ≈ 0`), while
        #    scrolling +80px downward accurately reports forward walking progress (`dy > 60`).
        rng = np.random.default_rng(7)
        textured = np.full((h, w, 3), (110, 115, 118), dtype=np.uint8)
        for _ in range(180):
            rx = int(rng.integers(450, 1200))
            ry = int(rng.integers(140, 580))
            rr = int(rng.integers(6, 16))
            col = tuple(int(c) for c in rng.integers(35, 230, size=3))
            cv_mod.cv2.circle(textured, (rx, ry), rr, col, -1)
            cv_mod.cv2.rectangle(textured, (rx - 4, ry - 4), (rx + 4, ry + 4), (20, 25, 30), 1)
        f_t1 = cv_mod.extract_shore_features(textured, ocean_mask=ocean)
        f_t_same = cv_mod.extract_shore_features(np.roll(textured, 2, axis=0), ocean_mask=ocean)
        m_stall, n_in_s, dy_s, _, _ = cv_mod.match_shore_progress(f_t1, f_t_same)
        self.assertTrue(m_stall)
        self.assertGreaterEqual(n_in_s, 14)
        self.assertLess(abs(dy_s), 10.0)

        f_t_walk = cv_mod.extract_shore_features(np.roll(textured, 80, axis=0), ocean_mask=ocean)
        m_walk, _, dy_w, _, _ = cv_mod.match_shore_progress(f_t1, f_t_walk)
        self.assertTrue(m_walk)
        self.assertGreater(dy_w, 60.0)


if __name__ == "__main__":
    unittest.main()
