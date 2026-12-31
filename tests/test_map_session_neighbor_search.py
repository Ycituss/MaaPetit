"""大地图分类页签切换校验重试、底部友邻列表横向翻页与诊断日志离线单测。"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np

from obsyc.agent.game_view import GameViewport
from obsyc.agent.navigation import beacon_nav, map_session


@dataclass
class _FakeHit:
    text: str
    box: tuple[int, int, int, int] = (100, 520, 60, 28)
    score: float = 0.99

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.box
        return (x + w // 2, y + h // 2)


def _make_map_frame(
    occupied_count: int = 9,
    *,
    portrait_color: tuple[int, int, int] = (180, 150, 120),
    page_seed: int = 0,
    horizontal_scale: float = 1.0,
) -> np.ndarray:
    """构造含底栏纯灰背景与指定数量头像块的大地图合成帧。"""
    frame = np.full((720, 1280, 3), (59, 64, 65), dtype=np.uint8)
    scale = min(1.0, max(0.4, float(horizontal_scale)))
    half_x = max(8, int(round(18 * scale)))
    for idx, sx in enumerate(map_session.MAP_PORTRAIT_XS[:occupied_count]):
        cx = int(round(sx * scale))
        c0 = min(255, portrait_color[0] + ((idx + page_seed * 7) * 11) % 60)
        c1 = min(255, portrait_color[1] + ((idx + page_seed * 5) * 13) % 60)
        c2 = min(255, portrait_color[2] + ((idx + page_seed * 3) * 17) % 60)
        frame[
            map_session.MAP_PORTRAIT_Y - 18 : map_session.MAP_PORTRAIT_Y + 18,
            cx - half_x : cx + half_x,
        ] = (c0, c1, c2)
    return frame


class TestJapaneseMapTracking(unittest.TestCase):
    def test_confirmed_labels_and_no_blind_click(self):
        class Runtime:
            def __init__(self, *labels):
                self.labels = set(labels)
                self.clicks = []
            def find_text(self, expected, **kwargs):
                if isinstance(expected, str):
                    expected = (expected,)
                return next((_FakeHit(x) for x in expected if x in self.labels), None)
            def click_text(self, expected, **kwargs):
                self.clicks.append(expected)
                return self.find_text(expected, **kwargs)
            def log(self, _message):
                pass
        frame = _make_map_frame()
        for labels, result, clicks in (
            (("エリア負荷表示", "探しにいく"), True, ["探しにいく"]),
            (("ご近所さん", "キャンセル"), True, []),
            (("建築・インフラ",), False, ["探しにいく"]),
            (("家",), None, []),
            (("区域负荷显示",), None, []),
        ):
            with self.subTest(labels=labels):
                rt = Runtime(*labels)
                self.assertIs(map_session.japanese_tracking_start(rt, frame), result)
                self.assertEqual(rt.clicks, clicks)
        self.assertTrue(map_session.is_map_open(Runtime("エリア負荷表示"), frame))
        self.assertFalse(map_session.is_map_open(Runtime("家"), frame))
        self.assertIn("エササーニ", map_session.dedupe_target_names("艾莎莎尼"))
        self.assertIn("エササーニ", beacon_nav._dedupe_target_names("艾莎莎尼"))


class _ScriptedMapRuntime:
    """模拟大地图页签状态、分页头像栏、右侧名牌/追踪按钮与滑动行为的可编程 Runtime。"""

    def __init__(
        self,
        *,
        initial_tab: str = "友邻",
        tab_pages: dict[str, list[list[str]]] | None = None,
        visible_tabs_schedule: list[tuple[str, ...]] | None = None,
        swallow_tab_clicks: int = 0,
        bounce_same_names_on_swipe: bool = False,
        highlight_selected_slot: bool = False,
        allow_swipe: bool = True,
        horizontal_scale: float = 1.0,
    ) -> None:
        self.stopped = False
        self.map_open = True
        self.current_tab = initial_tab
        self.tab_pages: dict[str, list[list[str]]] = tab_pages or {
            "友邻": [["莫白", "格连", "墨尔斯", "云果", "幻雪", "巴彦", "绵朵莉", "伊佐奇", "萨飞里"]],
            "设施": [["星海驿站", "广场商店", "工坊"]],
            "房屋": [["玩家的家", "艾莎莎尼的家"]],
        }
        self.page_index = 0
        self.selected_name: str | None = None
        self.selected_tab: str | None = None
        self.selected_slot_idx: int | None = None
        self.visible_tabs_schedule = list(visible_tabs_schedule or [])
        self._tab_ocr_reads = 0
        self.swallow_tab_clicks = swallow_tab_clicks
        self.bounce_same_names_on_swipe = bounce_same_names_on_swipe
        self.highlight_selected_slot = highlight_selected_slot
        if horizontal_scale < 0.999:
            w = int(round(1280.0 / float(horizontal_scale)))
            self.frame_viewport = GameViewport(frame_size=(w, 720), top=0, height=720)
        else:
            self.frame_viewport = GameViewport(frame_size=(1280, 720), top=0, height=720)
        self.capture_horizontal_scale = self.frame_viewport.horizontal_scale

        self.tab_clicks: list[tuple[str, str]] = []
        self.portrait_clicks: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int]] = []
        self.sleeps: list[float] = []
        self.logs: list[tuple[str, bool]] = []
        self.keys: list[int | str] = []
        self.track_started = False

        if not allow_swipe:
            self.swipe = None  # type: ignore[assignment]

    def _current_visible_tabs(self) -> tuple[str, ...]:
        if not self.visible_tabs_schedule:
            return ("友邻", "设施", "房屋")
        idx = min(self._tab_ocr_reads, len(self.visible_tabs_schedule) - 1)
        return self.visible_tabs_schedule[idx]

    def _current_page_items(self) -> list[str]:
        pages = self.tab_pages.get(self.current_tab, [[]])
        idx = min(self.page_index, len(pages) - 1)
        return pages[idx]

    def capture(self) -> np.ndarray:
        if not self.map_open:
            return np.full((720, 1280, 3), (120, 180, 220), dtype=np.uint8)
        items = self._current_page_items()
        base_color = {
            "友邻": (180, 150, 120),
            "设施": (120, 180, 190),
            "房屋": (190, 130, 170),
        }.get(self.current_tab, (160, 160, 160))
        seed = self.page_index + (10 if self.current_tab == "设施" else 20 if self.current_tab == "房屋" else 0)
        frame = _make_map_frame(
            len(items),
            portrait_color=base_color,
            page_seed=seed,
            horizontal_scale=self.capture_horizontal_scale,
        )
        if (
            self.highlight_selected_slot
            and self.selected_slot_idx is not None
            and self.selected_tab == self.current_tab
            and 0 <= self.selected_slot_idx < len(map_session.MAP_PORTRAIT_XS)
        ):
            # 模拟点击选中某槽位后底部头像栏高亮框带来的显著像素变化（足以超过翻页 diff 阈值）。
            scale = min(1.0, max(0.4, float(self.capture_horizontal_scale)))
            cx = int(round(map_session.MAP_PORTRAIT_XS[self.selected_slot_idx] * scale))
            half_x = max(12, int(round(36 * scale)))
            frame[
                map_session.MAP_PORTRAIT_Y - 26 : map_session.MAP_PORTRAIT_Y + 26,
                max(0, cx - half_x) : min(1280, cx + half_x),
            ] = (255, 255, 255)
        return frame

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))

    def log(self, text: str, *, detail: bool = False) -> None:
        self.logs.append((text, detail))

    def press_key(self, key: int | str, *, post_delay: float = 0.0) -> bool:
        del post_delay
        self.keys.append(key)
        if key == map_session.VK_M:
            self.map_open = not self.map_open
        return True

    def ocr(self, *, roi: tuple[int, int, int, int], frame: Any = None) -> list[_FakeHit]:
        del frame
        if not self.map_open:
            return []
        if roi == map_session.MAP_HEADER_ROI:
            return [_FakeHit("区域负荷显示", (950, 30, 140, 28))]
        if roi == map_session.MAP_TABS_ROI:
            tabs = self._current_visible_tabs()
            self._tab_ocr_reads += 1
            return [_FakeHit(t, (80 + i * 110, 520, 70, 30)) for i, t in enumerate(tabs)]
        if roi == map_session.MAP_SELECTED_NAME_ROI:
            if not self.selected_name:
                return []
            return [_FakeHit("亲密度", (1020, 290, 80, 24)), _FakeHit(self.selected_name, (1020, 340, 140, 32))]
        if roi == map_session.MAP_TRACK_BTN_ROI:
            if not self.selected_name:
                return []
            if self.selected_tab == "房屋" and self.selected_name == "玩家的家":
                return []  # 自家房屋无追踪按钮
            label = {
                "友邻": "寻找友邻",
                "设施": "寻找设施",
                "房屋": "寻找房屋",
            }.get(self.selected_tab or self.current_tab, "寻找")
            return [_FakeHit(label, (1090, 515, 110, 30))]
        return []

    def find_text(self, patterns: str | tuple[str, ...], *, roi: tuple[int, int, int, int], frame: Any = None) -> _FakeHit | None:
        pats = (patterns,) if isinstance(patterns, str) else tuple(patterns)
        for hit in self.ocr(roi=roi, frame=frame):
            if any(p in hit.text for p in pats):
                return hit
        return None

    def click_text(
        self,
        patterns: str | tuple[str, ...],
        *,
        roi: tuple[int, int, int, int],
        post_delay: float = 0.0,
        frame: Any = None,
    ) -> _FakeHit | None:
        del post_delay
        hit = self.find_text(patterns, roi=roi, frame=frame)
        if hit is None:
            return None
        if roi == map_session.MAP_TABS_ROI:
            target_tab = {
                "Neighbors": "友邻",
                "Facilities": "设施",
                "Houses": "房屋",
            }.get(hit.text, hit.text)
            if self.swallow_tab_clicks > 0:
                self.swallow_tab_clicks -= 1
                self.tab_clicks.append((target_tab, "swallowed"))
            else:
                self.current_tab = target_tab
                self.page_index = 0
                self.tab_clicks.append((target_tab, "switched"))
            return hit
        if roi == map_session.MAP_TRACK_BTN_ROI:
            self.track_started = True
            return hit
        return hit

    def click(self, x: int, y: int, *, post_delay: float = 0.0) -> bool:
        del post_delay
        if y == map_session.MAP_PORTRAIT_Y:
            self.portrait_clicks.append((x, y))
            scale = min(1.0, max(0.4, float(self.capture_horizontal_scale)))
            ref_x = x / scale
            nearest_idx = min(
                range(len(map_session.MAP_PORTRAIT_XS)),
                key=lambda i: abs(map_session.MAP_PORTRAIT_XS[i] - ref_x),
            )
            items = self._current_page_items()
            if nearest_idx < len(items):
                self.selected_name = items[nearest_idx]
                self.selected_tab = self.current_tab
                self.selected_slot_idx = nearest_idx
            else:
                self.selected_name = None
                self.selected_tab = None
                self.selected_slot_idx = None
            return True
        if (x, y) == map_session.MAP_CLOSE_PT:
            self.map_open = False
        return True

    def click_hud(self, x: int, y: int, *, post_delay: float = 0.0) -> bool:
        return self.click(x, y, post_delay=post_delay)

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        duration_ms: int = 360,
        end_hold_ms: int = 120,
        post_delay: float = 0.45,
    ) -> bool:
        del duration_ms, end_hold_ms, post_delay
        self.swipes.append((x1, y1, x2, y2))
        pages = self.tab_pages.get(self.current_tab, [[]])
        if x1 > x2:
            if self.page_index + 1 < len(pages):
                self.page_index += 1
            elif self.bounce_same_names_on_swipe:
                # 模拟列表已到底但轻微回弹导致像素微变、名称不变。
                self.tab_pages[self.current_tab].append(list(pages[-1]))
                self.page_index += 1
        return True


class MapSessionNeighborSearchTests(unittest.TestCase):
    def test_tab_switch_retries_until_ocr_sees_tab_and_supports_english_alias(self) -> None:
        # 1) 前 2 次淡入阶段未识别到「友邻」，第 3 次成功识别并切换。
        rt = _ScriptedMapRuntime(
            initial_tab="设施",
            visible_tabs_schedule=[(), ("设施", "房屋"), ("友邻", "设施", "房屋")],
        )
        res = map_session.switch_map_category_tab(rt, "友邻")
        self.assertTrue(res.clicked)
        self.assertEqual(res.attempts, 3)
        self.assertTrue(res.portrait_bar_changed)
        self.assertEqual(rt.current_tab, "友邻")
        self.assertEqual(len(rt.sleeps), 2)

        # 2) 英文界面通过别名 Neighbors 成功点击切换。
        rt_en = _ScriptedMapRuntime(
            initial_tab="设施",
            visible_tabs_schedule=[("Neighbors", "Facilities", "Houses")],
        )
        res_en = map_session.switch_map_category_tab(rt_en, "友邻")
        self.assertTrue(res_en.clicked)
        self.assertEqual(rt_en.current_tab, "友邻")

        # 3) 连续 3 次均未识别到「友邻」，返回 clicked=False 并记录可见页签供诊断。
        rt_miss = _ScriptedMapRuntime(
            initial_tab="设施",
            visible_tabs_schedule=[("设施", "房屋")],
        )
        res_miss = map_session.switch_map_category_tab(rt_miss, "友邻")
        self.assertFalse(res_miss.clicked)
        self.assertEqual(res_miss.attempts, 3)
        self.assertEqual(res_miss.tab_texts, ("设施", "房屋"))

    def test_swallowed_tab_click_recovers_via_card_category_detection(self) -> None:
        # 首次点击「友邻」被动画吞掉停留在「设施」，扫到第 1 个槽位即检出「寻找设施」并中止错页签扫描，重切「友邻」命中目标。
        rt = _ScriptedMapRuntime(
            initial_tab="设施",
            swallow_tab_clicks=1,
            tab_pages={
                "设施": [["星海驿站", "广场商店", "工坊", "灯塔", "码头", "花店", "茶馆", "菜市", "书店"]],
                "友邻": [["莫白", "艾莎莎尼"]],
            },
        )
        with patch.object(map_session, "_default_load_bgr", return_value=None):
            found, diag = map_session.select_map_target(rt, "艾莎莎尼", category="友邻")
        self.assertTrue(found)
        self.assertEqual(diag.tab_reswitches, 1)
        self.assertTrue(diag.tab_confirmed)
        self.assertEqual(rt.current_tab, "友邻")
        # 设施页仅点 1 槽即中止，绝不傻扫完整 9 槽！
        self.assertEqual(diag.slots_scanned, 3)  # 1 slot on 设施 + 2 slots on 友邻

    def test_house_tab_rejects_target_house_name_and_reswitches_to_neighbor(self) -> None:
        # 停留在「房屋」页签且出现「艾莎莎尼的家」（以及无追踪按钮的「玩家的家」）时，绝不误匹配「艾莎莎尼」，并重切至「友邻」。
        rt = _ScriptedMapRuntime(
            initial_tab="房屋",
            swallow_tab_clicks=1,
            tab_pages={
                "房屋": [["玩家的家", "艾莎莎尼的家"]],
                "友邻": [["莫白", "艾莎莎尼"]],
            },
        )
        with patch.object(map_session, "_default_load_bgr", return_value=None):
            found, diag = map_session.select_map_target(rt, "艾莎莎尼", category="友邻")
        self.assertTrue(found)
        self.assertEqual(rt.current_tab, "友邻")
        self.assertEqual(rt.selected_name, "艾莎莎尼")
        self.assertEqual(diag.tab_reswitches, 1)

    def test_persistent_tab_mismatch_stops_with_clear_diagnostic_log(self) -> None:
        # 连续重切均未能离开「设施」页签 -> 有界停机并输出清晰诊断日志。
        rt = _ScriptedMapRuntime(
            initial_tab="设施",
            swallow_tab_clicks=10,
            tab_pages={"设施": [["星海驿站", "广场商店"]], "友邻": [["艾莎莎尼"]]},
        )
        with patch.object(beacon_nav, "_load_bgr", return_value=None):
            ok = beacon_nav.start_map_tracking(rt, "艾莎莎尼", category="友邻", map_already_open=True)  # type: ignore[arg-type]
        self.assertFalse(ok)
        focus_logs = [msg for msg, detail in rt.logs if not detail]
        self.assertTrue(any("未在地图「友邻」列表中找到「艾莎莎尼」" in m for m in focus_logs))
        self.assertTrue(any("页签=停留在「设施」" in m and "停止=页签未切换" in m for m in focus_logs))

    def test_horizontal_paging_finds_target_on_second_page_via_ocr_and_template(self) -> None:
        page1 = ["莫白", "格连", "墨尔斯", "云果", "幻雪", "巴彦", "绵朵莉", "伊佐奇", "萨飞里"]
        page2 = ["伊佐奇", "萨飞里", "多杰朗", "艾莎莎尼", "热贝尔"]

        # 1) 槽位 OCR 翻页查找命中第 2 页的「艾莎莎尼」。
        rt = _ScriptedMapRuntime(initial_tab="友邻", tab_pages={"友邻": [page1, page2]})
        with patch.object(beacon_nav, "_load_bgr", return_value=None):
            ok = beacon_nav.start_map_tracking(rt, "艾莎莎尼", category="友邻", map_already_open=True)  # type: ignore[arg-type]
        self.assertTrue(ok)
        self.assertTrue(rt.track_started)
        self.assertEqual(len(rt.swipes), 1)
        self.assertEqual(rt.swipes[0], (880, map_session.MAP_PORTRAIT_Y, 180, map_session.MAP_PORTRAIT_Y))
        self.assertEqual(rt.selected_name, "艾莎莎尼")

        # 2) 第 2 页翻出后直接走头像模板快径命中，无需扫描第 2 页全部槽位。
        rt_tpl = _ScriptedMapRuntime(initial_tab="友邻", tab_pages={"友邻": [page1, page2]})

        def _fake_match(_fr: Any, _tpl: Any, _roi: Any, *, threshold: float = 0.80, scale_x: float = 1.0):
            del threshold, scale_x
            if rt_tpl.page_index == 1:
                return (map_session.MAP_PORTRAIT_XS[3], map_session.MAP_PORTRAIT_Y, 0.93)
            return None

        with (
            patch.object(beacon_nav, "_load_bgr", return_value=np.zeros((20, 20, 3), dtype=np.uint8)),
            patch.object(beacon_nav, "_match_template", side_effect=_fake_match),
        ):
            ok_tpl = beacon_nav.start_map_tracking(rt_tpl, "艾莎莎尼", category="友邻", map_already_open=True)  # type: ignore[arg-type]
        self.assertTrue(ok_tpl)
        self.assertEqual(len(rt_tpl.swipes), 1)
        # 仅点击第 1 页 9 槽 + 第 2 页模板命中 1 槽
        self.assertEqual(len(rt_tpl.portrait_clicks), 10)

    def test_horizontal_paging_boundary_stops_and_short_list_skips_swipe(self) -> None:
        full_page = ["莫白", "格连", "墨尔斯", "云果", "幻雪", "巴彦", "绵朵莉", "伊佐奇", "萨飞里"]

        # 1) 只有 1 页（满 9 槽）：左滑 1 次后画面无变化 -> boundary_unchanged 停机。
        rt_end = _ScriptedMapRuntime(initial_tab="友邻", tab_pages={"友邻": [full_page]})
        with patch.object(map_session, "_default_load_bgr", return_value=None):
            found, diag = map_session.select_map_target(rt_end, "艾莎莎尼", category="友邻")
        self.assertFalse(found)
        self.assertEqual(diag.stop_reason, "boundary_unchanged")
        self.assertEqual(diag.pages_scanned, 1)
        self.assertEqual(diag.slots_scanned, 9)
        self.assertEqual(len(rt_end.swipes), 1)
        summary = diag.format_summary()
        self.assertIn("页签=已确认", summary)
        self.assertIn("停止=列表已到底", summary)
        self.assertIn("已见=莫白/格连", summary)

        # 2) 左滑后像素略有回弹变化但 OCR 名称全部已见过 -> no_new_names 停机。
        rt_dup = _ScriptedMapRuntime(
            initial_tab="友邻",
            tab_pages={"友邻": [list(full_page)]},
            bounce_same_names_on_swipe=True,
        )
        with patch.object(map_session, "_default_load_bgr", return_value=None):
            found_dup, diag_dup = map_session.select_map_target(rt_dup, "艾莎莎尼", category="友邻")
        self.assertFalse(found_dup)
        self.assertEqual(diag_dup.stop_reason, "no_new_names")
        self.assertEqual(diag_dup.pages_scanned, 2)

        # 3) 短列表（仅 4 个友邻，尾槽无头像）-> 直接停机不触发多余滑动。
        rt_short = _ScriptedMapRuntime(initial_tab="友邻", tab_pages={"友邻": [["莫白", "格连", "云果", "幻雪"]]})
        with patch.object(map_session, "_default_load_bgr", return_value=None):
            found_s, diag_s = map_session.select_map_target(rt_short, "艾莎莎尼", category="友邻")
        self.assertFalse(found_s)
        self.assertEqual(diag_s.stop_reason, "bar_not_full")
        self.assertEqual(rt_short.swipes, [])

    def test_ultrawide_horizontal_swipe_scales_x_coordinates(self) -> None:
        hs = 1280.0 / 1720.0
        page1 = ["莫白", "格连", "墨尔斯", "云果", "幻雪", "巴彦", "绵朵莉", "伊佐奇", "萨飞里"]
        page2 = ["萨飞里", "艾莎莎尼"]
        rt = _ScriptedMapRuntime(
            initial_tab="友邻",
            tab_pages={"友邻": [page1, page2]},
            horizontal_scale=hs,
        )
        with patch.object(map_session, "_default_load_bgr", return_value=None):
            found, _ = map_session.select_map_target(rt, "艾莎莎尼", category="友邻")
        self.assertTrue(found)
        self.assertEqual(len(rt.swipes), 1)
        actual_hs = rt.capture_horizontal_scale
        self.assertEqual(
            rt.swipes[0],
            (
                int(round(880 * actual_hs)),
                map_session.MAP_PORTRAIT_Y,
                int(round(180 * actual_hs)),
                map_session.MAP_PORTRAIT_Y,
            ),
        )

    def test_name_matching_ocr_tolerance_and_house_guard(self) -> None:
        names = ("艾莎莎尼",)
        self.assertTrue(map_session._name_matches_target("艾莎莎尼", names, category="友邻"))
        self.assertTrue(map_session._name_matches_target("艾 莎 莎 尼", names, category="友邻"))
        self.assertTrue(map_session._name_matches_target("莎莎尼", names, category="友邻"))
        self.assertTrue(map_session._name_matches_target("艾莎莎泥", names, category="友邻"))
        self.assertTrue(map_session._name_matches_target("艾莎尼", names, category="友邻"))
        self.assertFalse(map_session._name_matches_target("艾莎莎尼的家", names, category="友邻"))
        self.assertTrue(map_session._name_matches_target("艾莎莎尼的家", names, category="房屋"))
        self.assertFalse(map_session._name_matches_target("莫白", names, category="友邻"))
        self.assertFalse(map_session._name_matches_target("绵朵莉", names, category="友邻"))

        # 短名（2 字）不放宽 1 字模糊匹配，但兼容繁体归一。
        self.assertTrue(map_session._name_matches_target("雲果", ("云果",), category="友邻"))
        self.assertFalse(map_session._name_matches_target("云", ("云果",), category="友邻"))
        self.assertFalse(map_session._name_matches_target("云果的家", ("云果",), category="友邻"))

        # 英文/ASCII 目标名走大小写不敏感词边界匹配，禁用 3 字母子串模糊匹配。
        self.assertTrue(map_session._name_matches_target("Alice", ("Alice",), category="友邻"))
        self.assertTrue(map_session._name_matches_target("alice", ("Alice",), category="友邻"))
        self.assertTrue(map_session._name_matches_target("[ALICE]", ("Alice",), category="友邻"))
        self.assertFalse(map_session._name_matches_target("Ali", ("Alice",), category="友邻"))
        self.assertFalse(map_session._name_matches_target("lic", ("Alice",), category="友邻"))
        self.assertFalse(map_session._name_matches_target("Alicia", ("Alice",), category="友邻"))
        self.assertFalse(map_session._name_matches_target("Malice", ("Alice",), category="友邻"))

        # 「房屋」分类下 4 字房屋名不得因共享「X的家」后缀互相误判。
        self.assertTrue(map_session._name_matches_target("小白的家", ("小白的家",), category="房屋"))
        self.assertFalse(map_session._name_matches_target("大白的家", ("小白的家",), category="房屋"))
        self.assertFalse(map_session._name_matches_target("阿白的家", ("小白的家",), category="房屋"))

        # 长无关句中含有目标 3 字片段时，因长度差距 > 1 不得误匹配。
        self.assertFalse(map_session._name_matches_target("今天在海边见到艾莎莎在钓鱼", names, category="友邻"))

    def test_map_session_start_map_tracking_rejects_mismatched_template_and_logs_diag(self) -> None:
        # 复核 map_session.start_map_tracking：模板误点邻近居民（名牌为「莫白」但按钮有「寻找友邻」）必须拒绝！
        rt = _ScriptedMapRuntime(initial_tab="友邻", tab_pages={"友邻": [["莫白", "格连"]]})
        ok = map_session.start_map_tracking(
            rt,
            "艾莎莎尼",
            category="友邻",
            prefer_vk_m_close=True,
            open_map_fn=lambda _rt: True,
            load_bgr_fn=lambda _rel: np.zeros((20, 20, 3), dtype=np.uint8),
            match_template_fn=lambda _fr, _tpl, _roi, *, threshold=0.80: (map_session.MAP_PORTRAIT_XS[0], map_session.MAP_PORTRAIT_Y, 0.90),
        )
        self.assertFalse(ok)
        focus_logs = [msg for msg, detail in rt.logs if not detail]
        self.assertTrue(any("模板=命中但名牌不符" in m and "已见=莫白/格连" in m for m in focus_logs))
        self.assertFalse(rt.map_open)

    def test_switch_tab_immediately_retries_when_existing_card_shows_wrong_category(self) -> None:
        # 点击「友邻」被吞且右侧已打开「设施」详情卡片时，switch_map_category_tab 立即复核并重试切换。
        rt = _ScriptedMapRuntime(initial_tab="设施", swallow_tab_clicks=1)
        rt.selected_name = "星海驿站"
        rt.selected_tab = "设施"
        res = map_session.switch_map_category_tab(rt, "友邻")
        self.assertTrue(res.clicked)
        self.assertEqual(res.attempts, 2)
        self.assertTrue(res.portrait_bar_changed)
        self.assertEqual(rt.current_tab, "友邻")
        self.assertEqual(rt.tab_clicks, [("友邻", "swallowed"), ("友邻", "switched")])

    def test_diagnostic_masks_house_names_and_respects_task_stopped(self) -> None:
        diag = map_session.TargetSearchDiagnostic(
            category="友邻",
            target_name="艾莎莎尼",
            found=False,
            tab_clicked=True,
            tab_attempts=2,
            tab_confirmed=False,
            tab_reswitches=1,
            detected_category="房屋",
            tab_texts=(),
            template_attempted=True,
            template_matched=False,
            template_rejected=False,
            pages_scanned=1,
            slots_scanned=2,
            stop_reason="tab_mismatch",
            seen_names=("某玩家的家", "艾莎莎尼的家"),
        )
        summary = diag.format_summary()
        self.assertIn("页签=停留在「房屋」", summary)
        self.assertIn("已见=<房屋>/<房屋>", summary)
        self.assertNotIn("某玩家", summary)

        rt = _ScriptedMapRuntime(initial_tab="友邻", tab_pages={"友邻": [["莫白", "格连"]]})
        rt.stopped = True
        with patch.object(beacon_nav, "_load_bgr", return_value=None):
            ok = beacon_nav.start_map_tracking(rt, "艾莎莎尼", category="友邻", map_already_open=True)  # type: ignore[arg-type]
        self.assertFalse(ok)
        self.assertEqual(rt.logs, [])

    def test_selection_highlight_on_full_last_page_does_not_false_trigger_scroll_moved(self) -> None:
        # 满 9 槽且列表已到底时，扫到第 9 槽会留下高亮框；翻页对比必须基于最新 last_check 而非扫描前的 scan_frame。
        full_page = ["莫白", "格连", "墨尔斯", "云果", "幻雪", "巴彦", "绵朵莉", "伊佐奇", "萨飞里"]
        rt = _ScriptedMapRuntime(
            initial_tab="友邻",
            tab_pages={"友邻": [full_page]},
            highlight_selected_slot=True,
        )
        # 校验合成帧中高亮前后相对 scan_frame 的像素差确实 >= 翻页阈值（旧实现会误判 moved=True）。
        pre_frame = rt.capture()
        rt.click(map_session.MAP_PORTRAIT_XS[8], map_session.MAP_PORTRAIT_Y)
        post_select_frame = rt.capture()
        self.assertGreaterEqual(
            map_session._roi_mean_abs_diff(pre_frame, post_select_frame, map_session.MAP_PORTRAIT_DIFF_ROI),
            map_session.MAP_PORTRAIT_SCROLL_MIN_DIFF,
        )
        rt.selected_name = None
        rt.selected_tab = None
        rt.selected_slot_idx = None
        rt.portrait_clicks.clear()

        with patch.object(map_session, "_default_load_bgr", return_value=None):
            found, diag = map_session.select_map_target(rt, "艾莎莎尼", category="友邻")
        self.assertFalse(found)
        self.assertEqual(diag.stop_reason, "boundary_unchanged")
        self.assertEqual(diag.pages_scanned, 1)
        self.assertEqual(diag.slots_scanned, 9)
        self.assertEqual(len(rt.swipes), 1)

    def test_confirmed_wrong_tab_skips_template_and_slot_scanning_with_zero_clicks(self) -> None:
        # switch_map_category_tab 耗尽重试且确认停留在「设施」时，直接收敛为 tab_mismatch，零模板匹配与零槽位点击。
        rt = _ScriptedMapRuntime(
            initial_tab="设施",
            swallow_tab_clicks=10,
            tab_pages={"设施": [["星海驿站", "广场商店", "工坊"]], "友邻": [["艾莎莎尼"]]},
        )
        rt.selected_name = "星海驿站"
        rt.selected_tab = "设施"
        with (
            patch.object(map_session, "_default_load_bgr", return_value=np.zeros((20, 20, 3), dtype=np.uint8)),
            patch.object(map_session, "_default_match_template") as m_tpl,
        ):
            found, diag = map_session.select_map_target(rt, "艾莎莎尼", category="友邻")
        self.assertFalse(found)
        self.assertEqual(diag.stop_reason, "tab_mismatch")
        self.assertEqual(diag.detected_category, "设施")
        self.assertEqual(diag.pages_scanned, 0)
        self.assertEqual(diag.slots_scanned, 0)
        self.assertFalse(diag.template_attempted)
        self.assertEqual(rt.portrait_clicks, [])
        m_tpl.assert_not_called()

    def test_ocr_roi_texts_none_vs_empty_distinguishes_find_text_fallback(self) -> None:
        frame = _make_map_frame(1)
        # 1) 无 ocr 方法的 Runtime -> _ocr_roi_texts 返回 None，回退调用 find_text。
        ft_calls_no_ocr: list[tuple[Any, Any]] = []
        rt_no_ocr = SimpleNamespace(
            find_text=lambda kw, roi=None, frame=None: (
                ft_calls_no_ocr.append((kw, roi)),
                _FakeHit("艾莎莎尼"),
            )[1],
        )
        self.assertIsNone(map_session._ocr_roi_texts(rt_no_ocr, map_session.MAP_SELECTED_NAME_ROI, frame))
        matched, disp, _ = map_session._read_selected_card(rt_no_ocr, frame, ("艾莎莎尼",), category="友邻")
        self.assertTrue(matched)
        self.assertEqual(disp, "艾莎莎尼")
        self.assertEqual(len(ft_calls_no_ocr), 1)

        # 2) 有 ocr 方法但返回空列表 -> _ocr_roi_texts 返回 []，不再重复调用 find_text。
        ft_calls_empty_ocr: list[tuple[Any, Any]] = []
        rt_empty_ocr = SimpleNamespace(
            ocr=lambda roi=None, frame=None: [],
            find_text=lambda kw, roi=None, frame=None: (
                ft_calls_empty_ocr.append((kw, roi)),
                _FakeHit("寻找友邻"),
            )[1],
        )
        self.assertEqual(map_session._ocr_roi_texts(rt_empty_ocr, map_session.MAP_SELECTED_NAME_ROI, frame), [])
        matched2, disp2, _ = map_session._read_selected_card(rt_empty_ocr, frame, ("艾莎莎尼",), category="友邻")
        self.assertFalse(matched2)
        self.assertIsNone(disp2)
        cat = map_session.detect_selected_card_category(rt_empty_ocr, frame, expected_category="友邻")
        self.assertIsNone(cat)
        self.assertEqual(ft_calls_empty_ocr, [])

    def test_unrecognized_tab_with_empty_portrait_bar_reports_tab_not_found(self) -> None:
        # 页签 OCR 始终未识别到「友邻」且底部无头像槽位时，停止原因归类为 tab_not_found 而非 bar_not_full。
        rt = _ScriptedMapRuntime(
            initial_tab="设施",
            tab_pages={"设施": [[]], "友邻": [["艾莎莎尼"]]},
            visible_tabs_schedule=[("设施", "房屋")],
        )
        with patch.object(map_session, "_default_load_bgr", return_value=None):
            found, diag = map_session.select_map_target(rt, "艾莎莎尼", category="友邻")
        self.assertFalse(found)
        self.assertFalse(diag.tab_clicked)
        self.assertEqual(diag.slots_scanned, 0)
        self.assertEqual(diag.stop_reason, "tab_not_found")
        summary = diag.format_summary()
        self.assertIn("停止=未识别到页签", summary)
        self.assertNotIn("单页未满", summary)

    def test_open_map_and_start_map_tracking_failure_reasons_and_reset(self) -> None:
        # 1) 室内无法打开地图：open_map 与 start_map_tracking 均记录 map_open_failed。
        rt_indoor = _ScriptedMapRuntime(initial_tab="友邻")
        rt_indoor.map_open = False
        rt_indoor.press_key = lambda key, *, post_delay=0.0: True  # type: ignore[method-assign]
        with patch.object(beacon_nav, "_is_dialogue_open_for_runtime", return_value=False):
            ok = beacon_nav.start_map_tracking(rt_indoor, "缇卡", category="友邻")  # type: ignore[arg-type]
        self.assertFalse(ok)
        self.assertEqual(beacon_nav.get_last_open_map_failure(), "map_open_failed")
        self.assertEqual(beacon_nav.get_last_map_tracking_failure(), "map_open_failed")
        self.assertTrue(any("未能打开地图界面" in msg for msg, _ in rt_indoor.logs))

        # 2) 对话已打开触发保护：open_map 与 start_map_tracking 记为 dialogue_open（非 map_open_failed）。
        rt_dlg = _ScriptedMapRuntime(initial_tab="友邻")
        rt_dlg.map_open = False
        with patch.object(beacon_nav, "_is_dialogue_open_for_runtime", return_value=True):
            ok_dlg = beacon_nav.start_map_tracking(rt_dlg, "缇卡", category="友邻")  # type: ignore[arg-type]
        self.assertFalse(ok_dlg)
        self.assertEqual(beacon_nav.get_last_open_map_failure(), "dialogue_open")
        self.assertEqual(beacon_nav.get_last_map_tracking_failure(), "dialogue_open")
        self.assertFalse(any("未能打开地图界面" in msg for msg, _ in rt_dlg.logs))

        # 3) 地图正常打开但列表找不到目标：记为 target_not_found。
        rt_miss = _ScriptedMapRuntime(initial_tab="友邻", tab_pages={"友邻": [["莫白", "云果"]]})
        with patch.object(beacon_nav, "_load_bgr", return_value=None):
            ok_miss = beacon_nav.start_map_tracking(
                rt_miss, "缇卡", category="友邻", map_already_open=True,  # type: ignore[arg-type]
            )
        self.assertFalse(ok_miss)
        self.assertEqual(beacon_nav.get_last_map_tracking_failure(), "target_not_found")

        # 4) 后续成功启动追踪后，失败原因必须清零为 None。
        rt_ok = _ScriptedMapRuntime(initial_tab="友邻", tab_pages={"友邻": [["莫白", "缇卡"]]})
        with patch.object(beacon_nav, "_load_bgr", return_value=None):
            ok_hit = beacon_nav.start_map_tracking(
                rt_ok, "缇卡", category="友邻", map_already_open=True,  # type: ignore[arg-type]
            )
        self.assertTrue(ok_hit)
        self.assertIsNone(beacon_nav.get_last_map_tracking_failure())

        # 5) stopped 状态记为 stopped 且不输出错误日志。
        rt_stop = _ScriptedMapRuntime(initial_tab="友邻")
        rt_stop.map_open = False
        rt_stop.stopped = True
        self.assertFalse(beacon_nav.start_map_tracking(rt_stop, "缇卡", category="友邻"))  # type: ignore[arg-type]
        self.assertEqual(beacon_nav.get_last_map_tracking_failure(), "stopped")
        self.assertEqual(rt_stop.logs, [])

    def test_beacon_navigator_records_and_resets_last_failure_reason(self) -> None:
        class _FakeAdapter:
            def foreground(self) -> bool:
                return True

            def release(self) -> None:
                pass

        class _FakeNavRT:
            def __init__(self, *, stopped: bool = False) -> None:
                self.stopped = stopped
                self.controller = object()
                self.logs: list[str] = []

            def _foreground_guard(self, *, require_foreground: bool = True) -> None:
                del require_foreground

            def _foreground_input(self) -> _FakeAdapter:
                return _FakeAdapter()

            def capture(self) -> np.ndarray:
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def find_text(self, *args: Any, **kwargs: Any) -> Any:
                del args, kwargs
                return None

            def log(self, text: str) -> None:
                self.logs.append(text)

        # 1) 缺少信标模板 -> missing_beacon_template
        nav = beacon_nav.BeaconNavigator.__new__(beacon_nav.BeaconNavigator)
        nav.runtime = _FakeNavRT()  # type: ignore[assignment]
        nav._beacon_tpl = None
        nav._beacon_mask = None
        nav._f_tpl = None
        self.assertFalse(nav.navigate_to("缇卡"))
        self.assertEqual(nav.last_failure_reason, "missing_beacon_template")

        # 2) 超时退出 -> timeout
        nav._beacon_tpl = np.zeros((8, 8, 3), dtype=np.uint8)
        t_seq = iter([100.0, 200.0])
        with (
            patch.object(beacon_nav.task_time, "monotonic", side_effect=lambda: next(t_seq)),
            patch.object(beacon_nav.wall_time, "monotonic", return_value=100.0),
        ):
            self.assertFalse(nav.navigate_to("缇卡", timeout_s=15.0))
        self.assertEqual(nav.last_failure_reason, "timeout")

        # 3) 收到停止信号 -> stopped
        nav.runtime = _FakeNavRT(stopped=True)  # type: ignore[assignment]
        self.assertFalse(nav.navigate_to("缇卡"))
        self.assertEqual(nav.last_failure_reason, "stopped")

        # 4) 后续到达成功 -> last_failure_reason 重置为 None
        nav.runtime = _FakeNavRT(stopped=False)  # type: ignore[assignment]
        nav.detect_target_interact = lambda _frame, _name: True  # type: ignore[method-assign]
        with (
            patch.object(beacon_nav, "_is_dialogue_open_for_runtime", return_value=False),
            patch.object(beacon_nav.task_time, "monotonic", return_value=100.0),
            patch.object(beacon_nav.wall_time, "monotonic", return_value=100.0),
        ):
            self.assertTrue(nav.navigate_to("缇卡"))
        self.assertIsNone(nav.last_failure_reason)


if __name__ == "__main__":
    unittest.main()
