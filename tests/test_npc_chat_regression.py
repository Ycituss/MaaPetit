"""Regression tests for real-game `[F]` capsule false positive & two-level NPC menu."""
from __future__ import annotations

import pathlib
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
TESTS_DIR = ROOT / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import test_npc_chat as base  # noqa: E402

npc_chat = base.npc_chat
FakeClock = base.FakeClock
FakeDetector = base.FakeDetector
FakeFrame = base.FakeFrame
FakeNavigator = base.FakeNavigator
FakeOCRHit = base.FakeOCRHit
ScriptedRuntime = base.ScriptedRuntime


class TestNpcChatRealGameRegressions(unittest.TestCase):
    def test_overworld_f_capsule_without_bubble_not_treated_as_dialogue(self):
        # 复现实机 bug：主界面 `[F] 萨飞里` 深色胶囊（BGR=[43,46,54]）落在 CHOICE_ROI 内但无暖米白气泡，
        # 必须先按 interact(F)，绝不能误判为 in_dialogue 后空转。
        clock = FakeClock()
        f_pill = (862, 420, 210, 44)
        submenu_pill = (880, 310, 220, 46)
        exit1_pill = (880, 370, 220, 46)
        chat_pill = (880, 300, 220, 46)
        exit2_pill = (880, 360, 220, 46)
        stage = {"name": "world"}

        def current_frame() -> FakeFrame:
            s = stage["name"]
            if s == "world":
                return FakeFrame(
                    name="world",
                    has_bubble=False,
                    pills=[f_pill],
                    nearby_npcs={"萨飞里"},
                    choice_ocr=[FakeOCRHit("萨飞里", (891, 429, 70, 30))],
                    main_hud=True,
                )
            if s == "menu1":
                return FakeFrame(
                    name="menu1",
                    has_bubble=True,
                    pills=[submenu_pill, exit1_pill],
                    choice_ocr=[
                        FakeOCRHit("找你有点事。", submenu_pill),
                        FakeOCRHit("晚点再聊。", exit1_pill),
                    ],
                )
            if s == "menu2":
                return FakeFrame(
                    name="menu2",
                    has_bubble=True,
                    pills=[chat_pill, exit2_pill],
                    choice_ocr=[
                        FakeOCRHit("找你聊天。", chat_pill),
                        FakeOCRHit("现在没事了……", exit2_pill),
                    ],
                )
            if s == "talking":
                return FakeFrame(name="talking", has_bubble=True, hit_kind="teardrop")
            return FakeFrame(name="done", has_bubble=False, main_hud=True)

        def on_action(kind: str, payload):
            if kind == "press_key" and payload == "interact" and stage["name"] == "world":
                stage["name"] = "menu1"
            elif kind == "click_box" and payload == submenu_pill and stage["name"] == "menu1":
                stage["name"] = "menu2"
            elif kind == "click_box" and payload == chat_pill and stage["name"] == "menu2":
                stage["name"] = "talking"
            elif kind == "press_key" and payload == "skip" and stage["name"] == "talking":
                stage["name"] = "done"

        runtime = ScriptedRuntime(current_frame, clock, on_action=on_action)
        tracker_calls: list[str] = []
        cfg = npc_chat.parse_npc_chat_params({"target_mode": "萨飞里", "max_rounds": 1, "nav_mode": "auto"})
        res = npc_chat.run_npc_chat(
            runtime, cfg, navigator=FakeNavigator(), detector=FakeDetector(),
            tracker=lambda rt, name, category="友邻": tracker_calls.append(name) or True,
            clock=clock,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.completed_rounds, 1)
        self.assertIn("interact", runtime.keys)
        self.assertEqual(runtime.clicks, [submenu_pill, chat_pill])
        self.assertEqual(tracker_calls, [])

    def test_overworld_f_capsule_fallback_when_f_template_misses(self):
        # 当 `interact_f.png` 模板因阴影/自定义按键漏检时，胶囊 OCR 兜底仍可识别 `[F] 萨飞里` 并按交互键。
        clock = FakeClock()
        f_pill = (862, 420, 210, 44)
        world = FakeFrame(
            name="world_shadow",
            has_bubble=False,
            pills=[f_pill],
            nearby_npcs=set(),
            choice_ocr=[FakeOCRHit("萨飞里", (891, 429, 70, 30))],
            main_hud=True,
        )
        opened = {"ok": False}

        def provider() -> FakeFrame:
            if opened["ok"]:
                return FakeFrame(name="opened", has_bubble=True, hit_kind="teardrop")
            return world

        def on_action(kind: str, payload):
            if kind == "press_key" and payload == "interact":
                opened["ok"] = True

        runtime = ScriptedRuntime(provider, clock, on_action=on_action)
        status = npc_chat._try_open_nearby_dialogue(
            runtime, FakeNavigator(), FakeDetector(), ("萨飞里", "萨菲里"), wait_s=1.0, clock=clock,
        )
        self.assertEqual(status, "in_dialogue")
        self.assertEqual(runtime.keys, ["interact"])

    def test_waiting_dots_without_bubble_is_ignored(self):
        clock = FakeClock()
        frame = FakeFrame(name="ground_noise", has_bubble=False, waiting_dots=True, main_hud=True)
        runtime = ScriptedRuntime(lambda: frame, clock)
        state = npc_chat._inspect_frame(runtime, FakeDetector(), frame, allow_choice_ocr=True)
        self.assertFalse(state.in_dialogue)
        self.assertFalse(state.waiting_dots)

    def test_two_level_menu_two_rounds_with_stale_submenu_and_two_step_exit(self):
        # 完整二级菜单两轮循环：
        # 1) 一级菜单点「找你有点事。」(停留 1 帧防连点) -> 二级点「找你聊天。」-> 对白推进
        # 2) 退回一级菜单(计第 1 轮完成) -> 再点「找你有点事。」-> 二级点「找你聊天。」-> 对白推进
        # 3) 停在二级菜单(达标 2/2) -> 点「现在没事了……」-> 退回一级菜单自动补点「晚点再聊。」-> 告别语 skip -> 主界面
        clock = FakeClock()
        sub = (880, 310, 220, 46)
        exit1 = (880, 370, 220, 46)
        chat = (880, 300, 220, 46)
        exit2 = (880, 360, 220, 46)
        st = {"phase": "m1_r1", "stale": 1}

        def provider() -> FakeFrame:
            p = st["phase"]
            if p in ("m1_r1", "m1_r1_stale", "m1_r2", "m1_exit"):
                if p == "m1_r1_stale":
                    if st["stale"] > 0:
                        st["stale"] -= 1
                    else:
                        st["phase"] = "m2_r1"
                        return provider()
                return FakeFrame(
                    name=p,
                    has_bubble=True,
                    pills=[sub, exit1],
                    choice_ocr=[FakeOCRHit("找你有点事。", sub), FakeOCRHit("晚点再聊。", exit1)],
                )
            if p in ("m2_r1", "m2_r2", "m2_done"):
                return FakeFrame(
                    name=p,
                    has_bubble=True,
                    pills=[chat, exit2],
                    choice_ocr=[FakeOCRHit("找你聊天。", chat), FakeOCRHit("现在没事了……", exit2)],
                )
            if p in ("talk_r1", "talk_r2", "bye"):
                return FakeFrame(name=p, has_bubble=True, hit_kind="teardrop")
            return FakeFrame(name="world", has_bubble=False, main_hud=True)

        def on_action(kind: str, payload):
            p = st["phase"]
            if kind == "click_box" and payload == sub and p == "m1_r1":
                st["phase"] = "m1_r1_stale"
            elif kind == "click_box" and payload == chat and p == "m2_r1":
                st["phase"] = "talk_r1"
            elif kind == "press_key" and payload == "skip" and p == "talk_r1":
                st["phase"] = "m1_r2"
            elif kind == "click_box" and payload == sub and p == "m1_r2":
                st["phase"] = "m2_r2"
            elif kind == "click_box" and payload == chat and p == "m2_r2":
                st["phase"] = "talk_r2"
            elif kind == "press_key" and payload == "skip" and p == "talk_r2":
                st["phase"] = "m2_done"
            elif kind == "click_box" and payload == exit2 and p == "m2_done":
                st["phase"] = "m1_exit"
            elif kind == "click_box" and payload == exit1 and p == "m1_exit":
                st["phase"] = "bye"
            elif kind == "press_key" and payload == "skip" and p == "bye":
                st["phase"] = "world"

        runtime = ScriptedRuntime(provider, clock, on_action=on_action)
        cfg = npc_chat.parse_npc_chat_params({"target_mode": "萨飞里", "max_rounds": 2, "nav_mode": "nearby_only"})
        res = npc_chat.run_npc_chat(
            runtime, cfg, navigator=FakeNavigator(), detector=FakeDetector(),
            tracker=lambda *a, **k: False, clock=clock,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.completed_rounds, 2)
        self.assertEqual(runtime.clicks, [sub, chat, sub, chat, exit2, exit1])
        self.assertEqual(st["phase"], "world")

    def test_opening_greeting_reply_does_not_stall(self):
        reply = npc_chat.ChoiceItem("早上好！", (880, 320, 200, 44), is_pill=True)
        dec = npc_chat.select_dialogue_choice(
            [reply], chat_option_clicked=False, progressed_after_choice=False, need_more_rounds=True,
        )
        self.assertEqual(dec.action, "click_reply")
        self.assertEqual(dec.choice, reply)

    def test_randomized_real_game_variants_and_submenu_chat_fallback(self):
        # 复现实机日志中的随机轮换文案：「有点事找你。」「下次聊。」「聊点什么吗？」「闲聊一下。」「还是下次再说吧」
        d1 = npc_chat.select_dialogue_choice(
            [npc_chat.ChoiceItem("有点事找你。", (880, 362, 115, 28)), npc_chat.ChoiceItem("下次聊。", (880, 419, 79, 33))],
            chat_option_clicked=False, progressed_after_choice=False, need_more_rounds=True,
        )
        self.assertEqual(d1.action, "enter_submenu")

        d2 = npc_chat.select_dialogue_choice(
            [npc_chat.ChoiceItem("聊点什么吗？", (878, 364, 118, 24)), npc_chat.ChoiceItem("现在没事了……", (882, 420, 138, 26))],
            chat_option_clicked=False, progressed_after_choice=False, need_more_rounds=True, submenu_clicked=True,
        )
        self.assertEqual(d2.action, "click_chat")

        d3 = npc_chat.select_dialogue_choice(
            [npc_chat.ChoiceItem("闲聊一下。", (874, 361, 108, 32)), npc_chat.ChoiceItem("还是下次再说吧", (884, 423, 136, 20))],
            chat_option_clicked=False, progressed_after_choice=False, need_more_rounds=True, submenu_clicked=True,
        )
        self.assertEqual(d3.action, "click_chat")

        # 未知随机聊天变体（含「聊/谈/说」且在二级菜单与退出项并列）也可兜底识别，但「下次聊。」仍为退出项
        d4 = npc_chat.select_dialogue_choice(
            [npc_chat.ChoiceItem("谈点近况吧。", (880, 362, 120, 28)), npc_chat.ChoiceItem("还是下次再说吧", (884, 423, 136, 20))],
            chat_option_clicked=False, progressed_after_choice=False, need_more_rounds=True, submenu_clicked=True,
        )
        self.assertEqual(d4.action, "click_chat")

        d5 = npc_chat.select_dialogue_choice(
            [npc_chat.ChoiceItem("下次聊。", (880, 419, 79, 33))],
            chat_option_clicked=False, progressed_after_choice=False, need_more_rounds=True,
        )
        self.assertEqual(d5.action, "exit_unavailable")

    def test_fade_overlap_npc_name_capsule_is_ignored(self):
        # 复现实机 01:33:41：气泡淡出与 `[F] 萨飞里` 淡入重叠帧，绝不能把「萨飞里」当成回复选项点击。
        dec = npc_chat.select_dialogue_choice(
            [npc_chat.ChoiceItem("萨飞里", (891, 429, 70, 30), is_pill=True)],
            chat_option_clicked=True, progressed_after_choice=True, need_more_rounds=True,
            ignored_names=("萨飞里", "萨菲里"),
        )
        self.assertEqual(dec.action, "none")

    def test_map_selected_name_roi_covers_friendship_and_service_npcs(self):
        # 复现实机地图追踪：有亲密度栏的友邻名字被顶至 y≈315..365，功能 NPC 名字在 y≈444..482。
        from obsyc.agent.navigation import map_session
        rx, ry, rw, rh = map_session.MAP_SELECTED_NAME_ROI
        self.assertLessEqual(rx, 1000)
        self.assertGreaterEqual(rx + rw, 1240)
        self.assertLessEqual(ry, 300)
        self.assertGreaterEqual(ry + rh, 490)

    def test_slow_bubble_fade_in_2_4s_after_interact_without_map(self):
        # 1) 按 F 后气泡 2.4s 慢淡入成功进入对话，不开地图。
        clock = FakeClock(start=100.0)
        pressed_at = {"t": None}
        chat_pill = (880, 300, 220, 46)
        exit_pill = (880, 360, 220, 46)
        world_near = FakeFrame(name="near", nearby_npcs={"云果"}, main_hud=True)
        world_wait = FakeFrame(name="wait", nearby_npcs=set(), main_hud=True)
        menu = FakeFrame(
            name="menu",
            has_bubble=True,
            pills=[chat_pill, exit_pill],
            choice_ocr=[FakeOCRHit("找你聊天。", chat_pill), FakeOCRHit("现在没事了……", exit_pill)],
        )
        done = FakeFrame(name="done", main_hud=True)
        stage = {"chat_done": False}

        def provider() -> FakeFrame:
            if stage["chat_done"]:
                return done
            if pressed_at["t"] is None:
                return world_near
            if (clock() - pressed_at["t"]) < 2.4:
                return world_wait
            return menu

        def on_action(kind: str, payload):
            if kind == "press_key" and payload == "interact":
                pressed_at["t"] = clock()
            elif kind == "click_box" and payload == chat_pill:
                stage["chat_done"] = True

        runtime = ScriptedRuntime(provider, clock, on_action=on_action)
        tracker_calls: list[str] = []
        cfg = npc_chat.parse_npc_chat_params({"target_mode": "云果", "max_rounds": 1, "reacquire_wait_s": 0.5})
        res = npc_chat.run_npc_chat(
            runtime, cfg, navigator=FakeNavigator(), detector=FakeDetector(),
            tracker=lambda rt, name, **kw: tracker_calls.append(name) or False,
            clock=clock,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.completed_rounds, 1)
        self.assertEqual(tracker_calls, [])
        self.assertEqual(runtime.keys, ["interact"])

    def test_camera_transition_5_2s_after_interact_extends_wait(self):
        # 2) 按 F 后 main_hud 由 True -> False 转场，5.2s 后气泡弹出仍等待成功，不开地图。
        clock = FakeClock(start=200.0)
        pressed_at = {"t": None}
        world_near = FakeFrame(name="near", nearby_npcs={"萨飞里"}, main_hud=True)
        cutscene = FakeFrame(name="cutscene", nearby_npcs=set(), main_hud=False)
        bubble = FakeFrame(name="bubble", has_bubble=True, hit_kind="teardrop")

        def provider() -> FakeFrame:
            if pressed_at["t"] is None:
                return world_near
            if (clock() - pressed_at["t"]) < 5.2:
                return cutscene
            return bubble

        def on_action(kind: str, payload):
            if kind == "press_key" and payload == "interact":
                pressed_at["t"] = clock()

        runtime = ScriptedRuntime(provider, clock, on_action=on_action)
        status = npc_chat._try_open_nearby_dialogue(
            runtime, FakeNavigator(), FakeDetector(), ("萨飞里", "萨菲里"), wait_s=0.5, clock=clock,
        )
        self.assertEqual(status, "in_dialogue")
        self.assertEqual(runtime.keys, ["interact"])
        self.assertGreaterEqual(clock() - pressed_at["t"], 5.2)

    def test_press_interact_happens_before_runtime_log(self):
        # 3) press_key("interact") 必须先于 runtime.log 调用，避免同步 IPC 延迟。
        clock = FakeClock()
        events: list[str] = []
        opened = {"ok": False}

        class OrderingRuntime(ScriptedRuntime):
            def press_key(self, target: str, *, post_delay: float = 0.4, **kwargs) -> bool:
                events.append(f"key:{target}")
                opened["ok"] = True
                return super().press_key(target, post_delay=post_delay, **kwargs)

            def log(self, text: str, **kwargs) -> None:
                if "按交互键发起对话" in text:
                    events.append("log:interact")
                super().log(text, **kwargs)

        world = FakeFrame(name="near", nearby_npcs={"云果"}, main_hud=True)
        bubble = FakeFrame(name="bubble", has_bubble=True, hit_kind="teardrop")
        runtime = OrderingRuntime(lambda: bubble if opened["ok"] else world, clock)
        status = npc_chat._try_open_nearby_dialogue(
            runtime, FakeNavigator(), FakeDetector(), ("云果",), wait_s=1.0, clock=clock,
        )
        self.assertEqual(status, "in_dialogue")
        self.assertEqual(events, ["key:interact", "log:interact"])

    def test_dialogue_guard_before_map_and_after_failed_nav(self):
        # 4a) 开地图前补检命中对话：直接进对话，不调用 tracker。
        chat_pill = (880, 300, 220, 46)
        exit_pill = (880, 360, 220, 46)
        empty = FakeFrame(name="empty", main_hud=True)
        menu = FakeFrame(
            name="menu",
            has_bubble=True,
            pills=[chat_pill, exit_pill],
            choice_ocr=[FakeOCRHit("找你聊天。", chat_pill), FakeOCRHit("现在没事了……", exit_pill)],
        )
        done = FakeFrame(name="done", main_hud=True)

        clock1 = FakeClock()
        captures1 = {"n": 0, "done": False}

        def provider1() -> FakeFrame:
            if captures1["done"]:
                return done
            captures1["n"] += 1
            # wait_s=0.0 时首检第 1 帧返回 empty -> not_found；开地图前补检第 2 帧已是 menu。
            return empty if captures1["n"] == 1 else menu

        tracker1: list[str] = []
        rt1 = ScriptedRuntime(
            provider1, clock1,
            on_action=lambda k, p: captures1.__setitem__("done", True) if (k == "click_box" and p == chat_pill) else None,
        )
        cfg1 = npc_chat.parse_npc_chat_params({"target_mode": "云果", "max_rounds": 1, "reacquire_wait_s": 0.0})
        res1 = npc_chat.run_npc_chat(
            rt1, cfg1, navigator=FakeNavigator(), detector=FakeDetector(),
            tracker=lambda rt, name, **kw: tracker1.append(name) or False,
            clock=clock1,
        )
        self.assertTrue(res1.succeeded)
        self.assertEqual(res1.completed_rounds, 1)
        self.assertEqual(tracker1, [])
        self.assertEqual(res1.nav_attempts, 0)

        # 4b) 寻路返回 False 后补检命中对话（模拟 open_map 对话保护）：直接进对话且不计失败。
        clock2 = FakeClock()
        st2 = {"in_menu": False, "done": False}

        def tracker_dialog_opened(rt, name, **kw):
            del rt, name, kw
            st2["in_menu"] = True
            return False

        rt2 = ScriptedRuntime(
            lambda: done if st2["done"] else (menu if st2["in_menu"] else empty),
            clock2,
            on_action=lambda k, p: st2.__setitem__("done", True) if (k == "click_box" and p == chat_pill) else None,
        )
        cfg2 = npc_chat.parse_npc_chat_params({"target_mode": "云果", "max_rounds": 1, "reacquire_wait_s": 0.0})
        res2 = npc_chat.run_npc_chat(
            rt2, cfg2, navigator=FakeNavigator(), detector=FakeDetector(),
            tracker=tracker_dialog_opened,
            clock=clock2,
        )
        self.assertTrue(res2.succeeded)
        self.assertEqual(res2.completed_rounds, 1)
        self.assertEqual(res2.nav_attempts, 1)

    def test_format_summary_with_indoor_nav_hint_has_no_double_period(self):
        # 5) _format_summary(..., _indoor_nav_hint(...)) 不得出现「。。」。
        cfg = npc_chat.parse_npc_chat_params({"target_mode": "云果", "max_rounds": 5})
        hint = npc_chat._indoor_nav_hint(cfg.target_name)
        self.assertFalse(hint.endswith("。"))
        summary = npc_chat._format_summary(cfg, 0, hint)
        self.assertNotIn("。。", summary)
        self.assertTrue(summary.endswith("。"))
        self.assertNotIn("。。", npc_chat._format_summary(cfg, 1, "已手动停止。。"))

    def test_nav_true_but_opened_not_found_stops_after_two_failures(self):
        # 6) navigate_to=True 但 opened="not_found" 连续 2 次安全停机，且第 2 轮跳过重复 reacquire_wait_s 空等。
        clock = FakeClock()
        empty = FakeFrame(name="empty", main_hud=True)
        rt = ScriptedRuntime(lambda: empty, clock)
        nav = FakeNavigator(navigate_fn=lambda name, timeout_s: True)
        cfg = npc_chat.parse_npc_chat_params({"target_mode": "萨飞里", "max_rounds": 3, "reacquire_wait_s": 2.5})
        res = npc_chat.run_npc_chat(
            rt, cfg, navigator=nav, detector=FakeDetector(),
            tracker=lambda rt, name, **kw: True,
            clock=clock,
        )
        self.assertFalse(res.succeeded)
        self.assertEqual(res.completed_rounds, 0)
        self.assertEqual(res.nav_attempts, 2)
        self.assertEqual(len(nav.navigate_calls), 2)
        self.assertNotIn("。。", res.exit_reason)
        # 首轮 2.5s + 第 1 次寻路后 2.5s + 第 2 轮首检 0.0s（跳过）+ 第 2 次寻路后 2.5s < 9.0s（原逻辑约 10s+）。
        self.assertLess(clock() - 100.0, 9.0)

    def test_beacon_nav_start_align_and_settle_overshoot_guard(self):
        # 9) 起步朝向门限（err_x=-200 先转向不按 W）与停稳防过冲（松 W 后 [F] 消失不误返 True 且抑冲）。
        from obsyc.agent.navigation import beacon_nav

        class FakeAdapter:
            def __init__(self):
                self.downs: list[int] = []
                self.ups: list[int] = []
                self.releases = 0

            def foreground(self) -> bool:
                return True

            def _down(self, binding) -> None:
                self.downs.append(binding.code)

            def _up(self, binding) -> None:
                self.ups.append(binding.code)

            def release(self) -> None:
                self.releases += 1

        class FakeNavRuntime:
            def __init__(self, frames, adapter):
                self._frames = frames
                self._idx = 0
                self._adapter = adapter
                self.stopped = False
                self.controller = object()
                self.logs: list[str] = []

            def _foreground_guard(self, *, require_foreground: bool = False) -> None:
                del require_foreground

            def _foreground_input(self):
                return self._adapter

            def capture(self):
                idx = min(self._idx, len(self._frames) - 1)
                self._idx += 1
                return self._frames[idx]

            def log(self, text: str) -> None:
                self.logs.append(text)

            def find_text(self, *args, **kwargs):
                del args, kwargs
                return None

        # 9a) 静止时 err_x = -200（bx = 440）> BEACON_START_WALK_ERR_X (95)：必须原地左转 dx=-120 且不按 W。
        clock_a = FakeClock(start=10.0)
        adapter_a = FakeAdapter()
        frames_a = [{"tag": "misaligned"}, {"tag": "arrived"}]
        rt_a = FakeNavRuntime(frames_a, adapter_a)
        nav_a = beacon_nav.BeaconNavigator.__new__(beacon_nav.BeaconNavigator)
        nav_a.runtime = rt_a
        nav_a._beacon_tpl = np.zeros((8, 8, 3), dtype=np.uint8)
        nav_a._beacon_mask = None
        nav_a._f_tpl = None
        nav_a.detect_target_interact = lambda f, name: f["tag"] == "arrived" and name == "萨菲里"
        nav_a.detect_beacon = lambda f: (440, 235, 0.95) if f["tag"] == "misaligned" else None

        cam_moves_a: list[tuple[int, int]] = []
        with (
            mock.patch.object(beacon_nav, "shows_dialogue", return_value=False),
            mock.patch.object(beacon_nav, "_has_jump_prompt", return_value=False),
            mock.patch.object(beacon_nav, "_compute_pitch_dy", return_value=0),
            mock.patch.object(
                beacon_nav, "relative_camera", side_effect=lambda ctrl, dx, dy, **_kw: cam_moves_a.append((dx, dy)),
            ),
            mock.patch.object(beacon_nav.wall_time, "monotonic", side_effect=clock_a),
            mock.patch.object(beacon_nav.wall_time, "sleep", side_effect=clock_a.advance),
            mock.patch.object(beacon_nav.task_time, "monotonic", side_effect=clock_a),
        ):
            ok_a = nav_a.navigate_to("萨飞里", aliases=("萨菲里",))

        self.assertTrue(ok_a)
        self.assertEqual(adapter_a.downs, [])
        self.assertEqual(cam_moves_a, [(-120, 0)])

        # 9b) 行进中擦边命中 [F]，松 W 停稳 0.16s 后 [F] 消失 -> 不误返 True，且后续 4.5s 内抑制 LShift 冲刺。
        clock_b = FakeClock(start=50.0)
        adapter_b = FakeAdapter()
        frames_b = [
            {"tag": "walk_start"},      # 对准起步按 W（此时刚起步 < 1.1s 也不开冲刺）
            {"tag": "graze_f"},         # 行进中擦边命中 [F] -> release + sleep(0.16)
            {"tag": "overshot_lost"},   # 停稳复检丢了 [F] -> suppress_sprint_until = now + 4.5
            {"tag": "reapproach_1"},    # 慢走重靠按 W
            {"tag": "reapproach_2"},    # 即便已走满 >1.1s，因处于 4.5s 抑冲期仍禁止 LShift
            {"tag": "final_f"},         # 再次命中 [F]
            {"tag": "final_settled"},   # 停稳复检仍在 -> return True
        ]
        rt_b = FakeNavRuntime(frames_b, adapter_b)
        nav_b = beacon_nav.BeaconNavigator.__new__(beacon_nav.BeaconNavigator)
        nav_b.runtime = rt_b
        nav_b._beacon_tpl = np.zeros((8, 8, 3), dtype=np.uint8)
        nav_b._beacon_mask = None
        nav_b._f_tpl = None
        nav_b.detect_target_interact = lambda f, name: f["tag"] in ("graze_f", "final_f", "final_settled")
        nav_b.detect_beacon = lambda f: (640, 230, 0.95)
        tapped_vks: list[int] = []
        nav_b._tap_key = lambda adapter, vk, hold_s=0.05: tapped_vks.append(vk)

        orig_sleep = clock_b.advance

        def custom_sleep(dt: float) -> None:
            # 在 reapproach_1 之后把时钟推进 1.5s（满足 SPRINT_MIN_WALK_S=1.1s，但仍在 4.5s 抑冲期内）。
            if rt_b._idx == 4 and abs(dt - 0.10) < 1e-6:
                orig_sleep(1.5)
            else:
                orig_sleep(dt)

        with (
            mock.patch.object(beacon_nav, "shows_dialogue", return_value=False),
            mock.patch.object(beacon_nav, "_has_jump_prompt", return_value=False),
            mock.patch.object(beacon_nav, "_is_sprinting", return_value=False),
            mock.patch.object(beacon_nav, "_compute_pitch_dy", return_value=0),
            mock.patch.object(beacon_nav, "_scene_motion", return_value=6.0),
            mock.patch.object(beacon_nav, "_shoreline_water_metrics", return_value=(0.0, 0.0, 0.0)),
            mock.patch.object(beacon_nav, "_water_side_bias", return_value=0),
            mock.patch.object(beacon_nav, "relative_camera"),
            mock.patch.object(beacon_nav.wall_time, "monotonic", side_effect=clock_b),
            mock.patch.object(beacon_nav.wall_time, "sleep", side_effect=custom_sleep),
            mock.patch.object(beacon_nav.task_time, "monotonic", side_effect=clock_b),
        ):
            ok_b = nav_b.navigate_to("萨飞里")

        self.assertTrue(ok_b)
        self.assertEqual(rt_b._idx, len(frames_b))
        self.assertEqual(adapter_b.downs.count(beacon_nav.VK_W), 2)
        self.assertNotIn(beacon_nav.VK_LSHIFT, tapped_vks)

    def test_text_input_modal_clicks_cancel_and_continues_same_round(self):
        # 复现实机 02:12:45：点击回复「最近看过」后弹出居中「请输入」弹窗（底部无对话气泡），
        # 应点击「取消」继续本轮对话，不误判退回主界面、不开地图、不误按 skip。
        clock = FakeClock()
        chat_box = (875, 360, 105, 31)
        exit_box = (884, 423, 134, 20)
        reply_box = (880, 360, 110, 30)
        cancel_box = (488, 481, 42, 25)
        confirm_box = (777, 481, 44, 27)
        stage = {"cur": "menu"}
        tracker_calls: list[str] = []

        def modal_frame() -> FakeFrame:
            f = FakeFrame(
                name="input_modal",
                has_bubble=False,
                main_hud=False,
                ocr_by_roi={
                    npc_chat.TEXT_INPUT_BUTTONS_ROI: [
                        FakeOCRHit("取消", cancel_box),
                        FakeOCRHit("确认", confirm_box),
                    ],
                },
            )
            f.text_input_modal = True
            return f

        def provider() -> FakeFrame:
            c = stage["cur"]
            if c == "menu":
                return FakeFrame(
                    name="menu",
                    has_bubble=True,
                    pills=[chat_box, exit_box],
                    choice_ocr=[FakeOCRHit("和你聊聊。", chat_box), FakeOCRHit("现在没事了……", exit_box)],
                )
            if c == "reply":
                return FakeFrame(
                    name="reply",
                    has_bubble=True,
                    pills=[reply_box],
                    choice_ocr=[FakeOCRHit("最近看过", reply_box)],
                )
            if c == "modal":
                return modal_frame()
            if c == "after_cancel":
                return FakeFrame(name="after_cancel", has_bubble=True, hit_kind="teardrop")
            return FakeFrame(name="world", has_bubble=False, main_hud=True)

        def on_action(kind: str, payload):
            c = stage["cur"]
            if kind == "click_box" and payload == chat_box and c == "menu":
                stage["cur"] = "reply"
            elif kind == "click_box" and payload == reply_box and c == "reply":
                stage["cur"] = "modal"
            elif kind == "click_box" and payload == cancel_box and c == "modal":
                stage["cur"] = "after_cancel"
            elif kind == "press_key" and payload == "skip" and c == "after_cancel":
                stage["cur"] = "world"

        rt = ScriptedRuntime(provider, clock, on_action=on_action)
        cfg = npc_chat.parse_npc_chat_params({"target_mode": "萨飞里", "max_rounds": 1, "nav_mode": "auto"})
        res = npc_chat.run_npc_chat(
            rt, cfg, navigator=FakeNavigator(), detector=FakeDetector(),
            tracker=lambda r, n, **kw: tracker_calls.append(n) or True, clock=clock,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.completed_rounds, 1)
        self.assertEqual(rt.clicks, [chat_box, reply_box, cancel_box])
        self.assertEqual(rt.keys, ["skip"])
        self.assertEqual(tracker_calls, [])

    def test_text_input_modal_header_confirmation_and_residual_recovery(self):
        # 1) 漏检「确认」时凭顶部「请输入」确认；既无「确认」也无「输入」标题则拒绝误点。
        # 2) 任务启动/重检时停留在残留输入弹窗上，自动点「取消」后直接恢复对话。
        clock = FakeClock()
        cancel_box = (488, 481, 42, 25)

        unconfirmed = FakeFrame(
            name="no_confirm_no_hdr",
            ocr_by_roi={
                npc_chat.TEXT_INPUT_BUTTONS_ROI: [FakeOCRHit("取消", cancel_box)],
                npc_chat.TEXT_INPUT_HEADER_ROI: [FakeOCRHit("其他标题", (600, 170, 80, 30))],
            },
        )
        unconfirmed.text_input_modal = True
        self.assertIsNone(npc_chat._find_text_input_cancel_box(ScriptedRuntime(lambda: unconfirmed, clock), unconfirmed))

        hdr_only = FakeFrame(
            name="hdr_only",
            ocr_by_roi={
                npc_chat.TEXT_INPUT_BUTTONS_ROI: [FakeOCRHit("取消", cancel_box)],
                npc_chat.TEXT_INPUT_HEADER_ROI: [FakeOCRHit("请输入", (608, 173, 62, 42))],
            },
        )
        hdr_only.text_input_modal = True
        state = {"dismissed": False}
        rt = ScriptedRuntime(
            lambda: FakeFrame(name="bubble", has_bubble=True, hit_kind="teardrop") if state["dismissed"] else hdr_only,
            clock,
            on_action=lambda k, p: state.__setitem__("dismissed", True) if (k == "click_box" and p == cancel_box) else None,
        )
        status = npc_chat._try_open_nearby_dialogue(
            rt, FakeNavigator(), FakeDetector(), ("萨飞里",), wait_s=1.0, clock=clock,
        )
        self.assertEqual(status, "in_dialogue")
        self.assertEqual(rt.clicks, [cancel_box])

    def test_text_input_modal_body_numpy_detection(self):
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("numpy not installed")
        modal_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        modal_img[190:500, 360:920] = (214, 235, 233)
        self.assertTrue(npc_chat._has_text_input_modal_body(modal_img))

        bottom_bubble_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        bottom_bubble_img[535:680, 360:920] = (214, 235, 233)
        self.assertFalse(npc_chat._has_text_input_modal_body(bottom_bubble_img))

    def test_preference_prompts_pick_non_input_option_for_both_families(self):
        # 家族 A（首次询问，含 PaddleOCR 丢末尾省略号）：默认选第 2 项避开「请输入」。
        for first, second in (
            ("最近看过……", "最近没看电影。"),
            ("最近看过", "最近没看电影。"),
            ("最近看过", "最近没看书。"),
            ("最近看过", "最近没看动画。"),
            ("我最喜欢……", "还没有想好。"),
            ("有一家常去的店", "暂时没有。"),
        ):
            c1 = npc_chat.ChoiceItem(first, (880, 310, 200, 44), is_pill=True)
            c2 = npc_chat.ChoiceItem(second, (880, 370, 200, 44), is_pill=True)
            dec = npc_chat.select_dialogue_choice(
                [c1, c2], chat_option_clicked=True, progressed_after_choice=True, need_more_rounds=True,
            )
            self.assertEqual(dec.action, "click_reply", (first, second))
            self.assertEqual(dec.choice, c2, (first, second))

        # 家族 B（已有记忆复核，实机日志）：第 2 项才是改写输入，应保留第 1 项安全确认。
        for first, second in (
            ("对，我听了。", "最近有听其他歌曲。"),
            ("对，我喜欢。", "我喜欢喝其他饮料。"),
        ):
            c1 = npc_chat.ChoiceItem(first, (880, 310, 200, 44), is_pill=True)
            c2 = npc_chat.ChoiceItem(second, (880, 370, 200, 44), is_pill=True)
            dec = npc_chat.select_dialogue_choice(
                [c1, c2], chat_option_clicked=True, progressed_after_choice=True, need_more_rounds=True,
            )
            self.assertEqual(dec.action, "click_reply", (first, second))
            self.assertEqual(dec.choice, c1, (first, second))

    def test_unseen_input_prompt_self_learns_after_cancel_and_switches_to_second_option(self):
        # 未收录的新文案：首次误点第 1 项触发「请输入」-> 点「取消」记住第 1 项 -> 退回同组选项后自动改选第 2 项。
        clock = FakeClock()
        chat_box = (875, 360, 105, 31)
        exit_box = (884, 423, 134, 20)
        opt1 = (880, 310, 180, 44)
        opt2 = (880, 370, 180, 44)
        cancel_box = (488, 481, 42, 25)
        confirm_box = (777, 481, 44, 27)
        stage = {"cur": "menu", "returns": 0}

        def provider() -> FakeFrame:
            c = stage["cur"]
            if c == "menu":
                return FakeFrame(
                    name="menu",
                    has_bubble=True,
                    pills=[chat_box, exit_box],
                    choice_ocr=[FakeOCRHit("我们聊天吧？", chat_box), FakeOCRHit("我想好再找你……", exit_box)],
                )
            if c == "prompt":
                # 首次带省略号模拟 OCR 波动，退回时无省略号，验证 _reply_key 归一化避坑。
                t1 = "当然有啦" if stage["returns"] > 0 else "当然有啦。"
                return FakeFrame(
                    name="prompt",
                    has_bubble=True,
                    pills=[opt1, opt2],
                    choice_ocr=[FakeOCRHit(t1, opt1), FakeOCRHit("换个话题吧。", opt2)],
                )
            if c == "modal":
                f = FakeFrame(
                    name="modal",
                    has_bubble=False,
                    ocr_by_roi={
                        npc_chat.TEXT_INPUT_BUTTONS_ROI: [
                            FakeOCRHit("取消", cancel_box),
                            FakeOCRHit("确认", confirm_box),
                        ],
                    },
                )
                f.text_input_modal = True
                return f
            if c == "after":
                return FakeFrame(name="after", has_bubble=True, hit_kind="teardrop")
            return FakeFrame(name="world", has_bubble=False, main_hud=True)

        def on_action(kind: str, payload):
            c = stage["cur"]
            if kind == "click_box" and payload == chat_box and c == "menu":
                stage["cur"] = "prompt"
            elif kind == "click_box" and payload == opt1 and c == "prompt":
                stage["cur"] = "modal"
            elif kind == "click_box" and payload == cancel_box and c == "modal":
                stage["returns"] += 1
                stage["cur"] = "prompt"
            elif kind == "click_box" and payload == opt2 and c == "prompt":
                stage["cur"] = "after"
            elif kind == "press_key" and payload == "skip" and c == "after":
                stage["cur"] = "world"

        rt = ScriptedRuntime(provider, clock, on_action=on_action)
        cfg = npc_chat.parse_npc_chat_params({"target_mode": "萨飞里", "max_rounds": 1, "nav_mode": "nearby_only"})
        res = npc_chat.run_npc_chat(
            rt, cfg, navigator=FakeNavigator(), detector=FakeDetector(),
            tracker=lambda *a, **k: False, clock=clock,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.completed_rounds, 1)
        self.assertEqual(rt.clicks, [chat_box, opt1, cancel_box, opt2])

    def test_new_real_game_menu2_variants_recognized(self):
        # 复现实机日志 02:35:30：「我们聊天吧？」与「我想好再找你……」必须直接识别为聊天入口与退出项。
        c_chat = npc_chat.ChoiceItem("我们聊天吧？", (878, 360, 120, 30), is_pill=True)
        c_exit = npc_chat.ChoiceItem("我想好再找你……", (880, 420, 150, 30), is_pill=True)
        d_enter = npc_chat.select_dialogue_choice(
            [c_chat, c_exit], chat_option_clicked=False, progressed_after_choice=False, need_more_rounds=True,
        )
        self.assertEqual(d_enter.action, "click_chat")
        self.assertEqual(d_enter.choice, c_chat)
        d_exit = npc_chat.select_dialogue_choice(
            [c_chat, c_exit], chat_option_clicked=True, progressed_after_choice=True, need_more_rounds=False,
        )
        self.assertEqual(d_exit.action, "complete_and_exit")
        self.assertEqual(d_exit.choice, c_exit)

    def test_unresponsive_modal_cancel_does_not_extend_timeout_infinitely(self):
        # HIGH-1a：文本输入弹窗「取消」无响应时，不得无限重置 round_deadline，连续 3 次后安全停止。
        cancel_box = (440, 470, 120, 40)
        confirm_box = (660, 470, 120, 40)
        chat_box = (860, 260, 240, 44)
        menu = FakeFrame(
            "menu",
            has_bubble=True,
            hit_kind="choice",
            pills=[chat_box],
            choice_ocr=[FakeOCRHit("找你聊天。", chat_box)],
        )
        stuck_modal = FakeFrame(
            "stuck_modal",
            ocr_by_roi={
                npc_chat.TEXT_INPUT_BUTTONS_ROI: [
                    FakeOCRHit("取消", cancel_box),
                    FakeOCRHit("确认", confirm_box),
                ],
            },
        )
        stuck_modal.text_input_modal = True  # type: ignore[attr-defined]
        stage = {"cur": "menu"}

        def on_action(kind, payload):
            if kind == "click_box" and payload == chat_box:
                stage["cur"] = "stuck_modal"

        clock = FakeClock(100.0)
        rt = ScriptedRuntime(
            lambda: menu if stage["cur"] == "menu" else stuck_modal,
            clock,
            on_action=on_action,
        )
        cfg = npc_chat.parse_npc_chat_params({"target_mode": "云果", "max_rounds": 1, "round_timeout_s": 30.0})
        prog = npc_chat._run_dialogue_session(
            rt, FakeDetector(), cfg, completed_rounds=0, consecutive_unavailable=0, clock=clock,
        )
        self.assertTrue(prog.stop)
        self.assertFalse(prog.succeeded)
        self.assertEqual(rt.clicks.count(cancel_box), npc_chat.MAX_MODAL_CANCEL_RETRIES)
        self.assertIn("取消", prog.exit_reason)

    def test_wait_dialogue_exit_caps_unresponsive_exit_clicks_and_hard_deadline(self):
        # HIGH-1b：固定退出菜单点击无响应时，受连续同按钮上限与硬超时约束，绝不无限点击。
        exit_box = (860, 320, 240, 44)
        stuck_exit = FakeFrame(
            "stuck_exit",
            has_bubble=True,
            hit_kind="choice",
            pills=[exit_box],
            choice_ocr=[FakeOCRHit("现在没事了……", exit_box)],
        )
        clock = FakeClock(200.0)
        rt = ScriptedRuntime(lambda: stuck_exit, clock)
        ok = npc_chat._wait_dialogue_exit(rt, FakeDetector(), clock=clock, timeout_s=3.5)
        self.assertFalse(ok)
        self.assertEqual(rt.clicks.count(exit_box), npc_chat.MAX_CONSECUTIVE_SAME_EXIT_CLICKS)
        self.assertLessEqual(clock() - 200.0, npc_chat.EXIT_WAIT_HARD_TIMEOUT_S)

    def test_rejects_other_resident_open_dialogue_without_taking_over(self):
        # HIGH-2a：启动时已开非目标友邻对话，禁止盲目接管或计轮；退出失败中止，退出成功则切回目标友邻。
        chat_box = (860, 260, 240, 44)
        exit_box = (860, 320, 240, 44)
        other_menu_stuck = FakeFrame(
            "other_stuck",
            has_bubble=True,
            hit_kind="choice",
            pills=[chat_box, exit_box],
            choice_ocr=[FakeOCRHit("找你聊天。", chat_box), FakeOCRHit("再见", exit_box)],
            ocr_by_roi={npc_chat.DIALOGUE_SPEAKER_ROI: [FakeOCRHit("莫白", (360, 495, 80, 32))]},
        )
        clock_a = FakeClock(100.0)
        rt_a = ScriptedRuntime(lambda: other_menu_stuck, clock_a)
        cfg = npc_chat.parse_npc_chat_params({"target_mode": "云果", "max_rounds": 1, "nav_mode": "nearby_only"})
        res_a = npc_chat.run_npc_chat(
            rt_a, cfg, navigator=FakeNavigator(), detector=FakeDetector(),
            tracker=lambda *a, **k: False, clock=clock_a,
        )
        self.assertFalse(res_a.succeeded)
        self.assertEqual(res_a.completed_rounds, 0)
        self.assertNotIn(chat_box, rt_a.clicks)
        self.assertIn("非目标友邻", res_a.exit_reason)

        # 子用例 B：先安全退出「莫白」对话（不计轮），随后正常与「云果」完成 1 轮。
        hud_yunguo = FakeFrame("hud_yunguo", main_hud=True, nearby_npcs={"云果"})
        yunguo_menu = FakeFrame(
            "yunguo_menu",
            has_bubble=True,
            hit_kind="choice",
            pills=[chat_box, exit_box],
            choice_ocr=[FakeOCRHit("找你聊天。", chat_box), FakeOCRHit("再见", exit_box)],
            ocr_by_roi={npc_chat.DIALOGUE_SPEAKER_ROI: [FakeOCRHit("云果", (360, 495, 80, 32))]},
        )
        yunguo_bubble = FakeFrame("yunguo_bubble", has_bubble=True, hit_kind="teardrop")
        stage = {"cur": "other"}

        def on_action_b(kind, payload):
            if stage["cur"] == "other" and kind == "click_box" and payload == exit_box:
                stage["cur"] = "hud"
            elif stage["cur"] == "hud" and kind == "press_key" and payload == "interact":
                stage["cur"] = "yunguo_menu"
            elif stage["cur"] == "yunguo_menu" and kind == "click_box" and payload == chat_box:
                stage["cur"] = "yunguo_bubble"
            elif stage["cur"] == "yunguo_bubble" and kind == "press_key" and payload == "skip":
                stage["cur"] = "hud"

        clock_b = FakeClock(100.0)
        frames_b = {
            "other": other_menu_stuck,
            "hud": hud_yunguo,
            "yunguo_menu": yunguo_menu,
            "yunguo_bubble": yunguo_bubble,
        }
        rt_b = ScriptedRuntime(lambda: frames_b[stage["cur"]], clock_b, on_action=on_action_b)
        res_b = npc_chat.run_npc_chat(
            rt_b, cfg, navigator=FakeNavigator(), detector=FakeDetector(),
            tracker=lambda *a, **k: False, clock=clock_b,
        )
        self.assertTrue(res_b.succeeded)
        self.assertEqual(res_b.completed_rounds, 1)
        self.assertEqual(rt_b.clicks, [exit_box, chat_box])

    def test_beacon_nav_rejects_other_resident_open_dialogue(self):
        # HIGH-2b：BeaconNavigator 遇已开对话时，名牌为非目标友邻必须松键返回 False；目标或空 OCR 返回 True。
        from obsyc.agent.navigation import beacon_nav

        class FakeAdapter:
            def __init__(self):
                self.released = 0

            def release(self):
                self.released += 1

        def run_case(ocr_texts):
            adapter = FakeAdapter()
            logs = []

            class FakeRT:
                stopped = False
                controller = object()

                def _foreground_guard(self, require_foreground=True):
                    del require_foreground

                def _foreground_input(self):
                    return adapter

                def capture(self):
                    return np.zeros((720, 1280, 3), dtype=np.uint8)

                def ocr(self, *, roi=None, frame=None):
                    del frame
                    if tuple(roi) == beacon_nav.DIALOGUE_SPEAKER_ROI:
                        return [FakeOCRHit(t, (360, 495, 80, 32)) for t in ocr_texts]
                    return []

                def log(self, msg):
                    logs.append(msg)

            nav = beacon_nav.BeaconNavigator.__new__(beacon_nav.BeaconNavigator)
            nav.runtime = FakeRT()
            nav._beacon_tpl = np.zeros((8, 8, 3), dtype=np.uint8)
            nav._beacon_mask = None
            nav._f_tpl = None
            with mock.patch.object(beacon_nav, "shows_dialogue", return_value=True):
                ok = nav.navigate_to("萨飞里", aliases=("萨菲里",))
            return ok, adapter.released, logs

        ok_other, rel_other, logs_other = run_case(["莫白"])
        self.assertFalse(ok_other)
        self.assertGreaterEqual(rel_other, 1)
        self.assertTrue(any("莫白" in m for m in logs_other))

        ok_alias, rel_alias, _ = run_case(["萨菲里"])
        self.assertTrue(ok_alias)
        self.assertGreaterEqual(rel_alias, 1)

        ok_empty, _, _ = run_case([])
        self.assertTrue(ok_empty)

    def test_empty_pill_ocr_retries_without_skip_and_stops_safely(self):
        # MEDIUM-1：检测到选项胶囊但 OCR 全空时，严禁发 skip（防 MouseLeft 盲点），重试 3 次后安全停止。
        blank_pill_frame = FakeFrame(
            "blank_pills",
            has_bubble=True,
            hit_kind="choice",
            pills=[(860, 260, 240, 44), (860, 320, 240, 44)],
            choice_ocr=[],
        )
        clock_s = FakeClock(100.0)
        rt_s = ScriptedRuntime(lambda: blank_pill_frame, clock_s)
        cfg = npc_chat.parse_npc_chat_params({"target_mode": "云果", "max_rounds": 1})
        prog = npc_chat._run_dialogue_session(
            rt_s, FakeDetector(), cfg, completed_rounds=0, consecutive_unavailable=0, clock=clock_s,
        )
        self.assertTrue(prog.stop)
        self.assertFalse(prog.succeeded)
        self.assertEqual(rt_s.keys, [])
        self.assertEqual(rt_s.clicks, [])
        self.assertEqual(len(rt_s.sleeps), npc_chat.MAX_EMPTY_PILL_OCR_RETRIES)

        clock_e = FakeClock(200.0)
        rt_e = ScriptedRuntime(lambda: blank_pill_frame, clock_e)
        exited = npc_chat._wait_dialogue_exit(rt_e, FakeDetector(), clock=clock_e, timeout_s=5.0)
        self.assertFalse(exited)
        self.assertEqual(rt_e.keys, [])
        self.assertEqual(rt_e.clicks, [])
        self.assertEqual(len(rt_e.sleeps), npc_chat.MAX_EMPTY_PILL_OCR_RETRIES)

    def test_stopped_during_ocr_skips_click_and_round_increment(self):
        # MEDIUM-2a：OCR 执行期间收到停止信号时，点击前复查拦截，不补发点击也不递增轮次。
        chat_box = (860, 260, 240, 44)
        menu = FakeFrame(
            "menu",
            has_bubble=True,
            hit_kind="choice",
            pills=[chat_box],
            choice_ocr=[FakeOCRHit("找你聊天。", chat_box)],
        )
        clock = FakeClock(100.0)
        rt = ScriptedRuntime(lambda: menu, clock)
        orig_ocr = rt.ocr

        def stopping_ocr(*, roi=None, frame=None, **kwargs):
            hits = orig_ocr(roi=roi, frame=frame, **kwargs)
            rt.stopped = True
            return hits

        rt.ocr = stopping_ocr  # type: ignore[method-assign]
        cfg = npc_chat.parse_npc_chat_params({"target_mode": "云果", "max_rounds": 2})
        prog = npc_chat._run_dialogue_session(
            rt, FakeDetector(), cfg, completed_rounds=0, consecutive_unavailable=0, clock=clock,
        )
        self.assertTrue(prog.stop)
        self.assertFalse(prog.succeeded)
        self.assertEqual(prog.completed_rounds, 0)
        self.assertEqual(rt.clicks, [])
        self.assertEqual(rt.keys, [])

    def test_beacon_nav_tap_key_releases_key_on_exception(self):
        # MEDIUM-2b：_tap_key 在按住等待期间抛异常时，finally 仍必须抬起按键且保留原始异常。
        from obsyc.agent.navigation import beacon_nav

        events = []

        class FakeJob:
            def __init__(self, label):
                self.label = label

            def wait(self):
                events.append(self.label)

        class FakeCtrl:
            def post_key_down(self, vk):
                return FakeJob(("down", vk))

            def post_key_up(self, vk):
                return FakeJob(("up", vk))

        class FakeAdapter:
            def foreground(self):
                return True

        nav = beacon_nav.BeaconNavigator.__new__(beacon_nav.BeaconNavigator)
        nav.runtime = mock.Mock(stopped=False, controller=FakeCtrl())
        with mock.patch.object(beacon_nav.wall_time, "sleep", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                nav._tap_key(FakeAdapter(), beacon_nav.VK_LSHIFT, hold_s=0.05)
        self.assertEqual(events, [("down", beacon_nav.VK_LSHIFT), ("up", beacon_nav.VK_LSHIFT)])

    def test_beacon_nav_cancels_active_sprint_before_walking_in_suppress_window(self):
        # MEDIUM-3：过冲进入抑冲窗口后若仍处于冲刺态，重新按 W 前必须先轻点 Shift 解除冲刺。
        from obsyc.agent.navigation import beacon_nav

        order = []

        class FakeAdapter:
            def foreground(self):
                return True

            def _down(self, binding):
                order.append(("down", binding.code))

            def _up(self, binding):
                order.append(("up", binding.code))

            def release(self):
                order.append(("release", 0))

        clock = FakeClock(50.0)
        adapter = FakeAdapter()
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        # 1: 看到信标按 W; 2: 行进中命中 [F] -> 松键停稳; 3: settled 丢 [F] 触发抑冲;
        # 4: 仍处于冲刺态 -> 先轻点 Shift 解除冲刺再按 W; 5: 命中 [F] -> 停稳; 6: settled 仍在 [F] -> 返回 True。
        f_seq = iter([False, True, False, False, True, True])
        sprint_state = {"active": True}

        class FakeRT:
            stopped = False
            controller = object()

            def _foreground_guard(self, require_foreground=True):
                del require_foreground

            def _foreground_input(self):
                return adapter

            def capture(self):
                return blank

            def find_text(self, *a, **k):
                del a, k
                return None

        nav = beacon_nav.BeaconNavigator.__new__(beacon_nav.BeaconNavigator)
        nav.runtime = FakeRT()
        nav._beacon_tpl = np.zeros((8, 8, 3), dtype=np.uint8)
        nav._beacon_mask = None
        nav._f_tpl = None
        nav.detect_target_interact = lambda frame, name: next(f_seq)
        nav.detect_beacon = lambda frame: (640, 220, 0.95)

        def fake_tap(ad, vk, hold_s=0.05):
            del ad, hold_s
            order.append(("tap", vk))
            if vk == beacon_nav.VK_LSHIFT:
                sprint_state["active"] = not sprint_state["active"]

        nav._tap_key = fake_tap

        with (
            mock.patch.object(beacon_nav, "shows_dialogue", return_value=False),
            mock.patch.object(beacon_nav, "_has_jump_prompt", return_value=False),
            mock.patch.object(beacon_nav, "_is_sprinting", side_effect=lambda f, **_kw: sprint_state["active"]),
            mock.patch.object(beacon_nav, "_compute_pitch_dy", return_value=0),
            mock.patch.object(beacon_nav, "_scene_motion", return_value=6.0),
            mock.patch.object(beacon_nav, "_shoreline_water_metrics", return_value=(0.0, 0.0, 0.0)),
            mock.patch.object(beacon_nav, "_water_side_bias", return_value=0),
            mock.patch.object(beacon_nav, "relative_camera"),
            mock.patch.object(beacon_nav.wall_time, "monotonic", side_effect=clock),
            mock.patch.object(beacon_nav.wall_time, "sleep", side_effect=clock.advance),
            mock.patch.object(beacon_nav.task_time, "monotonic", side_effect=clock),
        ):
            self.assertTrue(nav.navigate_to("云果"))

        shift_indices = [i for i, ev in enumerate(order) if ev == ("tap", beacon_nav.VK_LSHIFT)]
        w_indices = [i for i, ev in enumerate(order) if ev == ("down", beacon_nav.VK_W)]
        self.assertEqual(len(shift_indices), 1)
        self.assertEqual(len(w_indices), 2)
        self.assertLess(w_indices[0], shift_indices[0])
        self.assertLess(shift_indices[0], w_indices[1])

    def test_blacklist_sync_blocks_service_npc_options_and_tightens_submenu_fallback(self):
        # 评审 2：同步 DEFAULT_DIALOGUE_CHOICE_BLACKLIST 功能项与退出变体，并收紧二级菜单「谈」兜底。
        from obsyc.agent.daily.catalog import DEFAULT_DIALOGUE_CHOICE_BLACKLIST

        # 1) 所有评审指出的功能 NPC 危险选项即使在 progressed_after_choice=True 时也绝不落入 reply_items。
        service_options = (
            "送份礼物", "送你礼物", "礼物请收下", "友邻服饰", "开石",
            "扩建", "卖东西", "星海旅行", "斗虫", "聚餐", "谈钱吧", "有其他的事",
        )
        for text in service_options:
            item = npc_chat.ChoiceItem(text, (880, 300, 180, 42), is_pill=True)
            dec_no_exit = npc_chat.select_dialogue_choice(
                [item], chat_option_clicked=True, progressed_after_choice=True, need_more_rounds=True,
            )
            self.assertEqual(dec_no_exit.action, "none", text)
            self.assertIsNone(dec_no_exit.choice, text)

            exit_item = npc_chat.ChoiceItem("我随便逛逛", (880, 360, 180, 42), is_pill=True)
            dec_with_exit = npc_chat.select_dialogue_choice(
                [item, exit_item], chat_option_clicked=True, progressed_after_choice=True, need_more_rounds=True,
            )
            self.assertEqual(dec_with_exit.action, "complete_and_exit", text)
            self.assertEqual(dec_with_exit.choice, exit_item, text)

        # 2) 新增退出变体必须识别为退出项。
        for exit_text in ("我随便逛逛", "先不了", "下次再来", "暂时没事", "我再想想", "让我再想想", "晚点再出发"):
            ex = npc_chat.ChoiceItem(exit_text, (880, 400, 160, 40), is_pill=True)
            dec = npc_chat.select_dialogue_choice(
                [ex], chat_option_clicked=False, progressed_after_choice=False, need_more_rounds=True,
            )
            self.assertEqual(dec.action, "exit_unavailable", exit_text)
            self.assertEqual(dec.choice, ex, exit_text)

        # 3) 二级子菜单兜底：保留「谈点近况吧。」，严禁命中「谈钱吧」「谈价钱」「说说价格」。
        exit_opt = npc_chat.ChoiceItem("先不了", (880, 420, 140, 36), is_pill=True)
        for bad_text in ("谈钱吧", "谈价钱", "说说价格"):
            bad_opt = npc_chat.ChoiceItem(bad_text, (880, 360, 140, 36), is_pill=True)
            dec = npc_chat.select_dialogue_choice(
                [bad_opt, exit_opt],
                chat_option_clicked=False,
                progressed_after_choice=False,
                need_more_rounds=True,
                submenu_clicked=True,
            )
            self.assertNotEqual(dec.action, "click_chat", bad_text)
            self.assertEqual(dec.action, "exit_unavailable", bad_text)

        # 4) DEFAULT_DIALOGUE_CHOICE_BLACKLIST 全量词条均被 npc_chat 四大分类覆盖（除用于防误杀的泛词「聊天」）。
        for kw in DEFAULT_DIALOGUE_CHOICE_BLACKLIST:
            if kw == "聊天":
                continue
            covered = (
                npc_chat._is_chat_text(kw)
                or npc_chat._is_submenu_text(kw)
                or npc_chat._is_exit_text(kw)
                or npc_chat._is_skip_text(kw)
            )
            self.assertTrue(covered, f"blacklist keyword not covered by npc_chat: {kw}")

    def test_npc_chat_public_detector_api_and_non_16x9_scaling(self):
        # 评审 3：仅使用 DialogueDetector 公开方法、传递缩放函数、并适配非 16:9 ROI。
        import types
        import cv2
        from obsyc.agent.daily import catalog
        from obsyc.agent.shared.dialogue import DIALOGUE_INTERACT_F_ROI, DialogueDetector, QUOTE_ROI

        # 1) 仅暴露公开 detect/find_choice_pills 的严格检测器可完整驱动 _inspect_frame 与 _match_nearby_interact。
        class PublicOnlyDetector:
            def __init__(self):
                self.include_waiting_calls: list[bool] = []

            def detect(self, frame, *, include_waiting: bool = False):
                self.include_waiting_calls.append(include_waiting)
                if not frame.has_bubble:
                    return None
                if frame.pills:
                    return types.SimpleNamespace(kind="choice", choice_boxes=tuple(frame.pills))
                if frame.waiting_dots and include_waiting:
                    return types.SimpleNamespace(kind="waiting", choice_boxes=())
                return types.SimpleNamespace(kind="typing", choice_boxes=())

            def find_choice_pills(self, frame):
                return list(frame.pills)

        pub = PublicOnlyDetector()
        clock = FakeClock()
        wait_frame = FakeFrame("wait", has_bubble=True, waiting_dots=True)
        rt = ScriptedRuntime(lambda: wait_frame, clock)
        st_wait = npc_chat._inspect_frame(rt, pub, wait_frame, allow_choice_ocr=True)
        self.assertTrue(st_wait.in_dialogue)
        self.assertTrue(st_wait.waiting_dots)
        self.assertEqual(pub.include_waiting_calls, [True])

        # 2) 21:9 超宽屏（h_scale=0.744）下：居中弹窗、交互兜底胶囊与名牌 ROI 均正确缩放，且拒绝纯白雪地。
        h_scale = 0.744
        rt.capture_horizontal_scale = h_scale  # type: ignore[attr-defined]
        rt.capture_vertical_scale = 1.0  # type: ignore[attr-defined]
        modal_roi_uw = npc_chat._scale_centered_roi(
            npc_chat.TEXT_INPUT_MODAL_ROI, vertical_scale=1.0, horizontal_scale=h_scale,
        )
        self.assertGreater(modal_roi_uw[0], npc_chat.TEXT_INPUT_MODAL_ROI[0])
        self.assertLess(modal_roi_uw[2], npc_chat.TEXT_INPUT_MODAL_ROI[2])

        uw_modal = np.zeros((720, 1280, 3), dtype=np.uint8)
        mx, my, mw, mh = modal_roi_uw
        uw_modal[my : my + mh, mx : mx + mw] = (214, 235, 233)
        self.assertTrue(npc_chat._has_text_input_modal_body(uw_modal, horizontal_scale=h_scale))
        snow = np.full((720, 1280, 3), (255, 255, 255), dtype=np.uint8)
        self.assertFalse(npc_chat._has_text_input_modal_body(snow, horizontal_scale=h_scale))

        uw_pill_x = npc_chat._scale_panel_x(870, h_scale)
        uw_pill = (uw_pill_x, 420, 72, 38)  # 21:9 压缩后宽度 < 85px，缩放后应仍被识别
        uw_world = FakeFrame(
            "uw_world",
            has_bubble=False,
            pills=[uw_pill],
            choice_ocr=[FakeOCRHit("云果", uw_pill)],
        )
        matched = npc_chat._match_nearby_interact(
            FakeNavigator(), uw_world, ("云果",), runtime=rt, detector=pub,
        )
        self.assertEqual(matched, "云果")

        speaker_roi_uw = catalog.dialogue_speaker_roi(rt)
        self.assertGreater(speaker_roi_uw[0], catalog.DIALOGUE_SPEAKER_ROI[0])
        self.assertLess(speaker_roi_uw[2], catalog.DIALOGUE_SPEAKER_ROI[2])

        # 3) 真实 DialogueDetector 接入 _inspect_frame：16:10 帧命中且 [F] 淡出重影被抑制。
        real_det = DialogueDetector(vertical_scale_fn=lambda: 0.9, horizontal_scale_fn=lambda: 1.0)
        if real_det.ready and real_det._quote_template is not None:
            frame16x9 = np.full((720, 1280, 3), (60, 90, 70), dtype=np.uint8)
            frame16x9[520:685, 350:938] = (212, 234, 236)
            frame16x9[570:595, 420:760] = (55, 65, 80)
            _, bgr, alpha = real_det._quote_template
            qx, qy, _, _ = QUOTE_ROI
            af = (alpha.astype(np.float32) / 255.0)[:, :, None]
            dst = frame16x9[qy + 10 : qy + 10 + bgr.shape[0], qx + 16 : qx + 16 + bgr.shape[1]].astype(np.float32)
            frame16x9[qy + 10 : qy + 10 + bgr.shape[0], qx + 16 : qx + 16 + bgr.shape[1]] = np.clip(
                bgr.astype(np.float32) * af + dst * (1.0 - af), 0, 255
            ).astype(np.uint8)
            ui_h = round(720 * 0.9)
            ui = cv2.resize(frame16x9, (1152, ui_h), interpolation=cv2.INTER_AREA)
            raw16x10 = np.full((720, 1152, 3), (60, 90, 70), dtype=np.uint8)
            raw16x10[720 - ui_h : 720, :] = ui
            norm16x10 = cv2.resize(raw16x10, (1280, 720), interpolation=cv2.INTER_LINEAR)
            st_16x10 = npc_chat._inspect_frame(rt, real_det, norm16x10, allow_choice_ocr=False)
            self.assertTrue(st_16x10.in_dialogue)

            if real_det._interact_f_template is not None:
                fading = frame16x9.copy()
                ft = real_det._interact_f_template
                fx, fy, _, _ = DIALOGUE_INTERACT_F_ROI
                fading[fy + 20 : fy + 20 + ft.shape[0], fx + 10 : fx + 10 + ft.shape[1]] = ft
                st_fading = npc_chat._inspect_frame(
                    rt, DialogueDetector(), fading, allow_choice_ocr=False,
                )
                self.assertFalse(st_fading.in_dialogue)

        # 4) NpcChatAction.run() 正确向 DialogueDetector 注入缩放回调，并传入 cancel_map_tracking。
        captured_det_kwargs: dict[str, object] = {}
        captured_run_kwargs: dict[str, object] = {}
        fake_rt = types.SimpleNamespace(
            capture_vertical_scale=0.9,
            capture_horizontal_scale=0.75,
            log=lambda msg: None,
        )

        def fake_detector_ctor(**kwargs):
            captured_det_kwargs.update(kwargs)
            return pub

        def fake_run_npc_chat(runtime, config, **kwargs):
            captured_run_kwargs.update(kwargs)
            return npc_chat.NpcChatResult(True, config.target_name, 1, "done")

        from obsyc.agent.daily import runtime as rt_mod
        from obsyc.agent.navigation import beacon_nav

        with (
            mock.patch.object(rt_mod, "Runtime", return_value=fake_rt),
            mock.patch.object(npc_chat, "DialogueDetector", side_effect=fake_detector_ctor),
            mock.patch.object(beacon_nav, "BeaconNavigator", return_value=FakeNavigator()),
            mock.patch.object(npc_chat, "run_npc_chat", side_effect=fake_run_npc_chat),
        ):
            argv = types.SimpleNamespace(
                node_name="Obsyc_NpcChat",
                custom_action_param='{"target_mode":"云果","max_rounds":1}',
            )
            ok = npc_chat.NpcChatAction().run(object(), argv)
        self.assertTrue(ok)
        self.assertTrue(callable(captured_det_kwargs.get("vertical_scale_fn")))
        self.assertTrue(callable(captured_det_kwargs.get("horizontal_scale_fn")))
        self.assertAlmostEqual(captured_det_kwargs["vertical_scale_fn"](), 0.9)  # type: ignore[operator]
        self.assertAlmostEqual(captured_det_kwargs["horizontal_scale_fn"](), 0.75)  # type: ignore[operator]
        self.assertIs(captured_run_kwargs.get("canceler"), beacon_nav.cancel_map_tracking)

    def test_default_clock_is_task_time_and_nav_failure_cancels_tracking(self):
        # 评审 4：默认时钟为 task_time.monotonic（切窗暂停冻表不误超时）；寻路失败/超时/异常必清信标，成功/停机/窗口关闭不误清。
        from obsyc.agent.navigation.models import GameWindowClosed, NavigationError
        from obsyc.agent.task_control import task_time

        # 4.0) 未显式传 clock 时必须读取 task_time.monotonic；即使墙钟跳变超过 round_timeout_s 也不误判超时。
        chat_box = (875, 360, 105, 31)
        exit_box = (884, 423, 134, 20)
        stage = {"cur": "menu", "ticks": 0}

        def frozen_task_clock() -> float:
            stage["ticks"] += 1
            # 模拟切窗暂停 200s 期间 task_time 仅缓慢推进 0.5s，不触发 round_timeout_s=5.0。
            return 100.0 + stage["ticks"] * 0.05

        def provider_clock() -> FakeFrame:
            if stage["cur"] == "menu":
                return FakeFrame(
                    "menu",
                    has_bubble=True,
                    pills=[chat_box, exit_box],
                    choice_ocr=[FakeOCRHit("找你聊天。", chat_box), FakeOCRHit("再见", exit_box)],
                )
            if stage["cur"] == "talk":
                return FakeFrame("talk", has_bubble=True, hit_kind="teardrop")
            return FakeFrame("hud", main_hud=True)

        def on_action_clock(kind: str, payload) -> None:
            if kind == "click_box" and payload == chat_box:
                stage["cur"] = "talk"
            elif kind == "press_key" and payload == "skip":
                stage["cur"] = "hud"

        wall_jump_clock = FakeClock(1000.0)
        rt_clock = ScriptedRuntime(provider_clock, wall_jump_clock, on_action=on_action_clock)
        cfg_clock = npc_chat.parse_npc_chat_params(
            {"target_mode": "云果", "max_rounds": 1, "nav_mode": "nearby_only", "round_timeout_s": 5.0}
        )
        with mock.patch.object(task_time, "monotonic", side_effect=frozen_task_clock) as mock_task_mono:
            res_clock = npc_chat.run_npc_chat(
                rt_clock,
                cfg_clock,
                navigator=FakeNavigator(),
                detector=FakeDetector(),
                tracker=lambda *a, **k: False,
            )
        self.assertTrue(res_clock.succeeded)
        self.assertEqual(res_clock.completed_rounds, 1)
        self.assertGreaterEqual(mock_task_mono.call_count, 3)

        cfg = npc_chat.parse_npc_chat_params({"target_mode": "萨飞里", "max_rounds": 1, "nav_mode": "auto"})

        # 4a) navigate_to 返回 False（超时/失败）-> 必须调用 canceler 清理信标（带别名）。
        canceled: list[tuple[str, str, tuple[str, ...]]] = []

        def fake_canceler(rt, *, target_name=None, category="友邻", aliases=()):
            del rt
            canceled.append((str(target_name), category, tuple(aliases)))
            return True

        rt_fail = ScriptedRuntime(lambda: FakeFrame("hud", main_hud=True), FakeClock())
        ok_fail = npc_chat._track_and_navigate(
            rt_fail,
            FakeNavigator(navigate_fn=lambda *a, **k: False),
            lambda *a, **k: True,
            cfg,
            canceler=fake_canceler,
        )
        self.assertFalse(ok_fail)
        self.assertEqual(canceled, [("萨飞里", "友邻", ("萨菲里",))])

        # 4b) navigate_to 抛 NavigationError -> 记录日志并清理信标。
        canceled.clear()

        def raise_nav_err(*a, **k):
            del a, k
            raise NavigationError("nav timeout")

        ok_err = npc_chat._track_and_navigate(
            rt_fail,
            FakeNavigator(navigate_fn=raise_nav_err),
            lambda *a, **k: True,
            cfg,
            canceler=fake_canceler,
        )
        self.assertFalse(ok_err)
        self.assertEqual(canceled, [("萨飞里", "友邻", ("萨菲里",))])

        # 4c) navigate_to 返回 True（到达）-> 不调用 canceler。
        canceled.clear()
        ok_arrived = npc_chat._track_and_navigate(
            rt_fail,
            FakeNavigator(navigate_fn=lambda *a, **k: True),
            lambda *a, **k: True,
            cfg,
            canceler=fake_canceler,
        )
        self.assertTrue(ok_arrived)
        self.assertEqual(canceled, [])

        # 4d) navigate_to 期间收到停止信号 -> 不再按键开地图取消。
        canceled.clear()
        rt_stop = ScriptedRuntime(lambda: FakeFrame("hud", main_hud=True), FakeClock())

        def nav_sets_stop(*a, **k):
            del a, k
            rt_stop.stopped = True
            return False

        ok_stop = npc_chat._track_and_navigate(
            rt_stop,
            FakeNavigator(navigate_fn=nav_sets_stop),
            lambda *a, **k: True,
            cfg,
            canceler=fake_canceler,
        )
        self.assertFalse(ok_stop)
        self.assertEqual(canceled, [])

        # 4e) GameWindowClosed 向上传播且不触发 canceler。
        canceled.clear()

        def raise_closed(*a, **k):
            del a, k
            raise GameWindowClosed("closed")

        with self.assertRaises(GameWindowClosed):
            npc_chat._track_and_navigate(
                rt_fail,
                FakeNavigator(navigate_fn=raise_closed),
                lambda *a, **k: True,
                cfg,
                canceler=fake_canceler,
            )
        self.assertEqual(canceled, [])

    def test_shared_speaker_helper_and_session_tail_stop_progress(self):
        # 评审 5：说话人校验/ROI 抽至 daily/catalog.py 复用，且 _run_dialogue_session 末尾停止统一走 _stopped_progress。
        from obsyc.agent.daily import catalog
        from obsyc.agent.navigation import beacon_nav

        self.assertIs(npc_chat.DIALOGUE_SPEAKER_ROI, catalog.DIALOGUE_SPEAKER_ROI)
        self.assertIs(beacon_nav.DIALOGUE_SPEAKER_ROI, catalog.DIALOGUE_SPEAKER_ROI)

        clock = FakeClock(100.0)
        empty_frame = FakeFrame("empty", has_bubble=False, main_hud=False)
        rt = ScriptedRuntime(lambda: empty_frame, clock)

        class StoppingUI:
            def is_main_hud(self, frame=None) -> bool:
                del frame
                rt.stopped = True
                return False

        rt.ui = StoppingUI()  # type: ignore[assignment]
        cfg_loop = npc_chat.parse_npc_chat_params({"target_mode": "云果", "max_rounds": 0})
        prog = npc_chat._run_dialogue_session(
            rt,
            FakeDetector(),
            cfg_loop,
            completed_rounds=2,
            consecutive_unavailable=0,
            clock=clock,
        )
        self.assertTrue(prog.stop)
        self.assertTrue(prog.succeeded)
        self.assertEqual(prog.exit_reason, "收到手动停止信号")
        self.assertEqual(prog.completed_rounds, 2)

    def test_indoor_map_open_failed_stops_immediately_without_second_retry(self):
        # Issue #1281：室内无法打开地图时，auto 模式必须在第 1 次开图失败后立即停止重试，
        # 绝不发起第 2 次徒劳的 8 秒开图尝试，并给出清晰的室内/仅原地聊天提示。
        from obsyc.agent.navigation import beacon_nav

        clock = FakeClock(100.0)
        empty_frame = FakeFrame("indoor_empty", main_hud=True)
        open_map_calls = 0

        class IndoorRuntime(ScriptedRuntime):
            def find_text(self, *args, **kwargs):
                del args, kwargs
                return None

            def click_text(self, *args, **kwargs):
                del args, kwargs
                return None

        rt = IndoorRuntime(lambda: empty_frame, clock)
        nav = FakeNavigator()

        orig_open_map = beacon_nav.open_map

        def failing_open_map(runtime):
            nonlocal open_map_calls
            open_map_calls += 1
            return orig_open_map(runtime)

        with (
            mock.patch.object(beacon_nav, "open_map", side_effect=failing_open_map),
            mock.patch.object(beacon_nav, "_is_dialogue_open_for_runtime", return_value=False),
            mock.patch.object(beacon_nav, "_is_map_open", return_value=False),
        ):
            cfg = npc_chat.parse_npc_chat_params(
                {"target_mode": "缇卡", "max_rounds": 5, "nav_mode": "auto", "reacquire_wait_s": 0.2}
            )
            res = npc_chat.run_npc_chat(
                rt,
                cfg,
                navigator=nav,
                detector=FakeDetector(),
                tracker=beacon_nav.start_map_tracking,
                clock=clock,
            )

        self.assertFalse(res.succeeded)
        self.assertEqual(res.completed_rounds, 0)
        self.assertEqual(res.nav_attempts, 1)
        self.assertEqual(open_map_calls, 1)
        self.assertEqual(nav.navigate_calls, [])
        self.assertIn("未能打开地图界面", res.exit_reason)
        self.assertIn("室内", res.exit_reason)
        self.assertIn("仅原地聊天", res.exit_reason)
        summary = npc_chat._format_summary(cfg, res.completed_rounds, res.exit_reason)
        self.assertNotIn("。。", summary)

        # 不支持 aliases 的旧式/包装 tracker 遇到 map_open_failed 时，同样不得继续重试第二个别名。
        legacy_calls: list[str] = []

        class _LegacyMapFailTracker:
            last_failure_reason = "map_open_failed"

            def __call__(self, runtime, name, *, category="友邻"):
                del runtime, category
                legacy_calls.append(name)
                return False

        rt_legacy = ScriptedRuntime(lambda: empty_frame, FakeClock(200.0))
        cfg_alias = npc_chat.parse_npc_chat_params(
            {"target_mode": "萨飞里", "max_rounds": 3, "nav_mode": "auto", "reacquire_wait_s": 0.0}
        )
        res_legacy = npc_chat.run_npc_chat(
            rt_legacy,
            cfg_alias,
            navigator=FakeNavigator(),
            detector=FakeDetector(),
            tracker=_LegacyMapFailTracker(),
            clock=FakeClock(200.0),
        )
        self.assertFalse(res_legacy.succeeded)
        self.assertEqual(res_legacy.nav_attempts, 1)
        self.assertEqual(legacy_calls, ["萨飞里"])

    def test_non_map_open_nav_failures_still_retry_twice(self):
        # 非「无法打开地图」原因（如地图已打开但未找到目标、信标寻路超时、通用伪 tracker 返回 False）
        # 仍保持 MAX_CONSECUTIVE_NAV_FAILURES = 2 的正常重试行为。
        from obsyc.agent.navigation import beacon_nav

        empty_frame = FakeFrame("outdoor_empty", main_hud=True)

        # Case A：start_map_tracking 正常开图但 target_not_found -> 重试 2 次。
        class OutdoorRuntime(ScriptedRuntime):
            def find_text(self, *args, **kwargs):
                del args, kwargs
                return None

        select_calls = 0

        def fake_select_miss(*args, **kwargs):
            nonlocal select_calls
            del args, kwargs
            select_calls += 1
            return False

        rt_a = OutdoorRuntime(lambda: empty_frame, FakeClock(100.0))
        with (
            mock.patch.object(beacon_nav, "open_map", return_value=True),
            mock.patch.object(beacon_nav, "_select_map_target", side_effect=fake_select_miss),
            mock.patch.object(beacon_nav, "_close_map_safe", return_value=True),
        ):
            cfg_a = npc_chat.parse_npc_chat_params(
                {"target_mode": "云果", "max_rounds": 3, "nav_mode": "auto", "reacquire_wait_s": 0.0}
            )
            res_a = npc_chat.run_npc_chat(
                rt_a,
                cfg_a,
                navigator=FakeNavigator(),
                detector=FakeDetector(),
                tracker=beacon_nav.start_map_tracking,
                clock=FakeClock(100.0),
            )
        self.assertFalse(res_a.succeeded)
        self.assertEqual(res_a.nav_attempts, 2)
        self.assertEqual(select_calls, 2)
        self.assertIn("连续 2 次", res_a.exit_reason)

        # Case B：地图追踪成功，但 navigate_to 超时失败（last_failure_reason="timeout"）-> 重试 2 次。
        rt_b = ScriptedRuntime(lambda: empty_frame, FakeClock(200.0))
        nav_b = FakeNavigator(navigate_fn=lambda _name, _timeout: False)
        nav_b.last_failure_reason = "timeout"  # type: ignore[attr-defined]
        res_b = npc_chat.run_npc_chat(
            rt_b,
            cfg_a,
            navigator=nav_b,
            detector=FakeDetector(),
            tracker=lambda *a, **k: True,
            clock=FakeClock(200.0),
        )
        self.assertFalse(res_b.succeeded)
        self.assertEqual(res_b.nav_attempts, 2)
        self.assertEqual(len(nav_b.navigate_calls), 2)
        self.assertIn("连续 2 次", res_b.exit_reason)

        # Case C：上下文中残留上一次的 map_open_failed 不得串扰后续普通伪 tracker 的 2 次重试。
        beacon_nav._LAST_MAP_TRACKING_FAILURE_VAR.set("map_open_failed")
        rt_c = ScriptedRuntime(lambda: empty_frame, FakeClock(300.0))
        calls_c: list[str] = []
        res_c = npc_chat.run_npc_chat(
            rt_c,
            cfg_a,
            navigator=FakeNavigator(),
            detector=FakeDetector(),
            tracker=lambda _rt, name, **_kw: (calls_c.append(name), False)[1],
            clock=FakeClock(300.0),
        )
        self.assertFalse(res_c.succeeded)
        self.assertEqual(res_c.nav_attempts, 2)
        self.assertEqual(len(calls_c), 2)

    def test_indoor_nearby_target_succeeds_without_opening_map(self):
        # 室内但目标友邻的 [F] 提示已在面前可见时，auto 模式直接交互完成聊天，绝不调用 open_map。
        from obsyc.agent.navigation import beacon_nav

        clock = FakeClock(100.0)
        chat_box = (860, 260, 260, 44)
        exit_box = (860, 320, 260, 44)
        hud_near = FakeFrame("indoor_near", main_hud=True, nearby_npcs={"云果"})
        menu = FakeFrame(
            "menu",
            has_bubble=True,
            hit_kind="choice",
            pills=[chat_box, exit_box],
            choice_ocr=[FakeOCRHit("找你聊天。", chat_box), FakeOCRHit("现在没事了……", exit_box)],
        )
        bubble = FakeFrame("bubble", has_bubble=True, hit_kind="teardrop")
        stage = {"cur": "near"}

        def on_action(kind, payload):
            if kind == "press_key" and payload == "interact":
                stage["cur"] = "menu"
            elif kind == "click_box" and payload == chat_box:
                stage["cur"] = "bubble"
            elif kind == "press_key" and payload == "skip":
                stage["cur"] = "near"

        rt = ScriptedRuntime(
            lambda: {"near": hud_near, "menu": menu, "bubble": bubble}[stage["cur"]],
            clock,
            on_action=on_action,
        )
        with mock.patch.object(beacon_nav, "open_map", return_value=False) as m_open_map:
            cfg = npc_chat.parse_npc_chat_params(
                {"target_mode": "云果", "max_rounds": 1, "nav_mode": "auto"}
            )
            res = npc_chat.run_npc_chat(
                rt,
                cfg,
                navigator=FakeNavigator(),
                detector=FakeDetector(),
                tracker=beacon_nav.start_map_tracking,
                clock=clock,
            )

        self.assertTrue(res.succeeded)
        self.assertEqual(res.completed_rounds, 1)
        self.assertEqual(res.nav_attempts, 0)
        m_open_map.assert_not_called()

    def test_open_map_dialogue_guard_enters_dialogue_instead_of_fast_failing(self):
        # open_map 命中对话保护返回 dialogue_open 时，补检应正常进入对话并完成本轮，而非误报室内打不开地图。
        from obsyc.agent.navigation import beacon_nav

        clock = FakeClock(100.0)
        chat_box = (860, 260, 260, 44)
        exit_box = (860, 320, 260, 44)
        empty = FakeFrame("empty", main_hud=True)
        menu = FakeFrame(
            "menu",
            has_bubble=True,
            hit_kind="choice",
            pills=[chat_box, exit_box],
            choice_ocr=[FakeOCRHit("找你聊天。", chat_box), FakeOCRHit("现在没事了……", exit_box)],
        )
        done = FakeFrame("done", main_hud=True)
        stage = {"cur": "empty"}

        class DialogGuardRuntime(ScriptedRuntime):
            def find_text(self, *args, **kwargs):
                del args, kwargs
                return None

        def on_action(kind, payload):
            if kind == "click_box" and payload == chat_box:
                stage["cur"] = "done"

        def provider():
            return {"empty": empty, "menu": menu, "done": done}[stage["cur"]]

        rt = DialogGuardRuntime(provider, clock, on_action=on_action)

        orig_open_map = beacon_nav.open_map

        def dialogue_appears_on_open_map(runtime):
            stage["cur"] = "menu"
            with mock.patch.object(beacon_nav, "_is_dialogue_open_for_runtime", return_value=True):
                return orig_open_map(runtime)

        with mock.patch.object(beacon_nav, "open_map", side_effect=dialogue_appears_on_open_map):
            cfg = npc_chat.parse_npc_chat_params(
                {"target_mode": "云果", "max_rounds": 1, "nav_mode": "auto", "reacquire_wait_s": 0.0}
            )
            res = npc_chat.run_npc_chat(
                rt,
                cfg,
                navigator=FakeNavigator(),
                detector=FakeDetector(),
                tracker=beacon_nav.start_map_tracking,
                clock=clock,
            )

        self.assertTrue(res.succeeded)
        self.assertEqual(res.completed_rounds, 1)
        self.assertEqual(res.nav_attempts, 1)


if __name__ == "__main__":
    unittest.main()
