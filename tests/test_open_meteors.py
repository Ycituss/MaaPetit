"""Unit tests for automatic Flying/Drifting Meteor opening (`obsyc.open_meteors`)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest

from obsyc.agent.action import open_meteors
from obsyc.agent.action.open_meteors import (
    BAG_CLOSE_X_PT,
    BAG_CONSUMABLES_TAB_PT,
    BAG_GRID_ROI,
    BLOCKING_CONFIRM_ROI,
    BLOCKING_PROMPT_ROI,
    DETAIL_OPEN_BTN_ROI,
    DETAIL_TITLE_ROI,
    DRIFTING_TEMPLATE_PATH,
    FLYING_TEMPLATE_PATH,
    PHONE_CLOSE_X_PT,
    POSTCARD_CLAIM_BTN_ROI,
    MeteorKind,
    OpenMeteorsAction,
    _dismiss_exit_dialog,
    detect_meteors,
    run_open_meteors,
)
from obsyc.agent.claim_assist import load_resource_bgr
from obsyc.agent.game_view import GameViewport, REFERENCE_VIEWPORT, hud_x, panel_x
from obsyc.agent.vision import anisotropic_scale
from obsyc.agent.zh_text import zh_text_matches

from tests._reads import read_in_place

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _stand_ins_read_in_place(monkeypatch):
    read_in_place(monkeypatch)


@dataclass(frozen=True)
class _Hit:
    text: str
    box: tuple[int, int, int, int]


@dataclass
class _Slot:
    cx: int
    cy: int
    visual_kind: MeteorKind | None
    ocr_title: str


def _paste_icon(
    canvas: np.ndarray,
    tpl: np.ndarray,
    cx: int,
    cy: int,
    *,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> None:
    scaled = anisotropic_scale(tpl, scale_x=scale_x, scale_y=scale_y)
    sh, sw = scaled.shape[:2]
    x0 = cx - sw // 2
    y0 = cy - sh // 2
    canvas[y0 : y0 + sh, x0 : x0 + sw] = scaled


def _build_grid_frame(
    slots: Sequence[_Slot],
    fly_tpl: np.ndarray,
    dri_tpl: np.ndarray,
    *,
    viewport: GameViewport = REFERENCE_VIEWPORT,
    bg_seed: int = 0,
) -> np.ndarray:
    canvas = np.full((720, 1280, 3), (216, 234, 239), dtype=np.uint8)
    # Paint a subtle per-page pattern in the bottom grid area so empty pages still differ across scrolls.
    if bg_seed:
        cv2.rectangle(canvas, (900, 560), (960, 610), (140 + (bg_seed * 23) % 80, 180, 210), -1)
    for slot in slots:
        if slot.visual_kind is None:
            cv2.circle(canvas, (slot.cx, slot.cy), 22, (200, 212, 215), -1)
            continue
        tpl = fly_tpl if slot.visual_kind == "flying" else dri_tpl
        _paste_icon(
            canvas,
            tpl,
            slot.cx,
            slot.cy,
            scale_x=viewport.horizontal_scale,
            scale_y=viewport.vertical_scale,
        )
    return canvas


def _roi_overlaps(a: Sequence[int], b: Sequence[int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


@dataclass
class _MeteorBagSimRuntime:
    """Protocol-compatible state-machine simulator driving real meteor templates."""

    pages: list[list[_Slot]]
    fly_tpl: np.ndarray
    dri_tpl: np.ndarray
    screen: str = "main_hud"
    page_idx: int = 0
    frame_viewport: GameViewport = REFERENCE_VIEWPORT
    background: bool = False
    zh_tw: bool = False
    postcard_fade_polls: int = 1
    drop_first_open_click: bool = False
    drop_all_open_clicks: bool = False
    hide_open_button: bool = False
    require_brief_focus_for_bag: bool = False
    backpack_full_after: int | None = None
    scroll_works: bool = True
    custom_modal_hits: list[_Hit] = field(default_factory=list)

    stopped: bool = False
    now_s: float = 0.0
    selected_slot: _Slot | None = None
    _fade_remaining: int = 0
    _open_clicks_on_slot: int = 0
    opened_titles: list[str] = field(default_factory=list)
    open_button_clicks: int = 0
    clicks: list[tuple[int, int]] = field(default_factory=list)
    keys: list[str | int] = field(default_factory=list)
    key_calls: list[tuple[str | int, bool]] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)

    def _use_background_input(self) -> bool:
        return self.background

    def capture(self) -> np.ndarray:
        if self.screen in ("bag_consumables", "sell_page"):  # where 格连商店 buys, the cells look the same
            return _build_grid_frame(
                self.pages[self.page_idx],
                self.fly_tpl,
                self.dri_tpl,
                viewport=self.frame_viewport,
                bg_seed=self.page_idx + 1,
            )
        if self.screen == "postcard_fading":
            if self._fade_remaining > 0:
                self._fade_remaining -= 1
            else:
                self.screen = "postcard_ready"
        return np.full((720, 1280, 3), (60, 75, 95), dtype=np.uint8)

    def _screen_hits(self) -> list[_Hit]:
        if self.screen == "custom_modal":
            return list(self.custom_modal_hits)
        if self.screen == "phone":
            return [_Hit("奇物商城", (140, 200, 90, 28)), _Hit("星订单", (140, 400, 60, 28))]
        if self.screen == "main_hud":
            return [_Hit("背包", (1200, 32, 48, 24)), _Hit("星灣" if self.zh_tw else "星湾", (1000, 32, 48, 24))]
        if self.screen == "bag_other_tab":
            return [
                _Hit("種植及材料" if self.zh_tw else "种植及材料", (900, 20, 120, 28)),
                _Hit("默認順序" if self.zh_tw else "默认顺序", (1010, 670, 90, 24)),
                _Hit("便攜餐食包" if self.zh_tw else "便携餐食包", (90, 650, 110, 26)),
            ]
        if self.screen == "album":
            return [_Hit("万象收藏", (40, 30, 90, 28)), _Hit("默认顺序/", (1010, 645, 90, 24))]
        if self.screen == "sell_page":
            return [_Hit("格连商店", (57, 14, 84, 22)), _Hit("消耗品", (900, 20, 80, 28))]
        if self.screen == "bag_consumables":
            hits = [
                _Hit("消耗品", (900, 20, 80, 28)),
                _Hit("默認順序" if self.zh_tw else "默认顺序", (1010, 670, 90, 24)),
                _Hit("便攜餐食包" if self.zh_tw else "便携餐食包", (90, 650, 110, 26)),
            ]
            if self.selected_slot is not None:
                hits.append(_Hit(self.selected_slot.ocr_title, (705, 226, 95, 28)))
                if not self.hide_open_button:
                    hits.append(_Hit("打開" if self.zh_tw else "打开", (710, 446, 90, 34)))
            return hits
        if self.screen == "postcard_fading":
            return [_Hit("Loomix Co.", (580, 460, 120, 30))]
        if self.screen == "postcard_ready":
            return [_Hit("領取" if self.zh_tw else "领取", (590, 560, 100, 36))]
        if self.screen == "backpack_full_modal":
            return [
                _Hit("背包已滿，請先清理背包" if self.zh_tw else "背包已满，请先清理背包", (480, 250, 300, 32)),
                _Hit("確認" if self.zh_tw else "确认", (595, 430, 90, 34)),
            ]
        return []

    def ocr(
        self,
        *,
        roi: Sequence[int] = (0, 0, 1280, 720),
        frame: np.ndarray | None = None,
        anchor: str = "auto",
    ) -> list[_Hit]:
        del frame, anchor
        return [h for h in self._screen_hits() if _roi_overlaps(h.box, roi)]

    def find_text(
        self,
        patterns: str | Sequence[str],
        *,
        roi: Sequence[int] = (0, 0, 1280, 720),
        frame: np.ndarray | None = None,
        exact: bool = False,
        anchor: str = "auto",
    ) -> _Hit | None:
        del frame, anchor
        pats = (patterns,) if isinstance(patterns, str) else tuple(patterns)
        for hit in self.ocr(roi=roi):
            for pat in pats:
                if zh_text_matches(hit.text, pat, exact=exact):
                    return hit
        return None

    def click(self, x: int, y: int, *, post_delay: float = 0.0) -> bool:
        self.clicks.append((x, y))
        self.sleep(post_delay)
        vp = self.frame_viewport
        tab_x = hud_x(BAG_CONSUMABLES_TAB_PT[0], vp.horizontal_scale)
        tab_y = round(360 + (BAG_CONSUMABLES_TAB_PT[1] - 360) * vp.vertical_scale)
        close_x = hud_x(BAG_CLOSE_X_PT[0], vp.horizontal_scale)
        close_y = round(BAG_CLOSE_X_PT[1] * vp.vertical_scale)
        phone_close_x = panel_x(PHONE_CLOSE_X_PT[0], vp.horizontal_scale)
        phone_close_y = PHONE_CLOSE_X_PT[1]

        if self.screen == "phone" and abs(x - phone_close_x) <= 8 and abs(y - phone_close_y) <= 8:
            self.screen = "main_hud"
            return True

        if self.screen == "bag_other_tab" and abs(x - tab_x) <= 22 and abs(y - tab_y) <= 22:
            self.screen = "bag_consumables"
            return True

        if self.screen in ("bag_consumables", "bag_other_tab") and abs(x - close_x) <= 22 and abs(y - close_y) <= 22:
            self.screen = "main_hud"
            self.selected_slot = None
            return True

        if self.screen == "backpack_full_modal" and _roi_overlaps((x - 1, y - 1, 2, 2), BLOCKING_CONFIRM_ROI):
            self.screen = "bag_consumables"
            self.selected_slot = None
            return True

        if self.screen == "postcard_ready" and _roi_overlaps((x - 1, y - 1, 2, 2), POSTCARD_CLAIM_BTN_ROI):
            if self.selected_slot is not None:
                self.opened_titles.append(self.selected_slot.ocr_title)
                self.selected_slot.visual_kind = None
                self.selected_slot.ocr_title = ""
                self.selected_slot = None
            self.screen = "bag_consumables"
            return True

        if self.screen == "bag_consumables":
            if self.selected_slot is not None and _roi_overlaps((x - 1, y - 1, 2, 2), DETAIL_OPEN_BTN_ROI):
                self.open_button_clicks += 1
                self._open_clicks_on_slot += 1
                if self.backpack_full_after is not None and len(self.opened_titles) >= self.backpack_full_after:
                    self.screen = "backpack_full_modal"
                    return True
                if self.drop_all_open_clicks:
                    return True
                if self.drop_first_open_click and self._open_clicks_on_slot == 1:
                    return True
                self._fade_remaining = self.postcard_fade_polls
                self.screen = "postcard_fading" if self.postcard_fade_polls > 0 else "postcard_ready"
                return True

            for slot in self.pages[self.page_idx]:
                if abs(x - slot.cx) <= 24 and abs(y - slot.cy) <= 24:
                    self.selected_slot = slot
                    self._open_clicks_on_slot = 0
                    return True
        return True

    def click_box(self, box: tuple[int, int, int, int], *, post_delay: float = 0.0) -> bool:
        return self.click(box[0] + box[2] // 2, box[1] + box[3] // 2, post_delay=post_delay)

    def click_text(
        self,
        patterns: str | Sequence[str],
        *,
        roi: Sequence[int] = (0, 0, 1280, 720),
        post_delay: float = 0.0,
        exact: bool = False,
        anchor: str = "auto",
    ) -> _Hit | None:
        hit = self.find_text(patterns, roi=roi, exact=exact, anchor=anchor)
        if hit is not None:
            self.click_box(hit.box, post_delay=post_delay)
        return hit

    def press_key(
        self,
        target: str | int,
        *,
        post_delay: float = 0.0,
        allow_brief_focus: bool = False,
    ) -> bool:
        self.keys.append(target)
        self.key_calls.append((target, allow_brief_focus))
        self.sleep(post_delay)
        if target == "backpack" and self.screen == "main_hud":
            if not self.require_brief_focus_for_bag or allow_brief_focus:
                self.screen = "bag_other_tab"
        elif target == "menu":
            if self.screen in ("bag_consumables", "bag_other_tab", "backpack_full_modal", "album", "sell_page"):
                self.screen = "main_hud"
                self.selected_slot = None
        return True

    def scroll(
        self,
        x: int,
        y: int,
        *,
        dy: int = -120,
        steps: int = 1,
        post_delay: float = 0.0,
    ) -> bool:
        del x, y, steps
        self.sleep(post_delay)
        if not self.scroll_works:
            return False
        if dy < 0 and self.page_idx + 1 < len(self.pages):
            self.page_idx += 1
            self.selected_slot = None
        elif dy > 0 and self.page_idx > 0:
            self.page_idx -= 1
            self.selected_slot = None
        return True

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        duration_ms: int = 160,
        end_hold_ms: int = 300,
        post_delay: float = 0.0,
    ) -> bool:
        del x1, x2, duration_ms, end_hold_ms
        self.sleep(post_delay)
        if y2 < y1 and self.page_idx + 1 < len(self.pages):
            self.page_idx += 1
            self.selected_slot = None
        elif y2 > y1 and self.page_idx > 0:
            self.page_idx -= 1
            self.selected_slot = None
        return True

    def sleep(self, seconds: float) -> None:
        self.now_s += max(0.0, float(seconds))

    def log(self, message: str, *, detail: bool = False) -> None:
        del detail
        self.logs.append(message)


@pytest.mark.parametrize(
    ("name", "viewport"),
    [
        ("16x9", REFERENCE_VIEWPORT),
        ("16x10", GameViewport((2560, 1600), 0, 1600)),
        ("21x9", GameViewport((3440, 1440), 0, 1440)),
    ],
)
def test_detect_meteors_anisotropic_scales_wta_and_nms(name: str, viewport: GameViewport) -> None:
    fly_tpl = load_resource_bgr(FLYING_TEMPLATE_PATH)
    dri_tpl = load_resource_bgr(DRIFTING_TEMPLATE_PATH)
    assert fly_tpl is not None and fly_tpl.shape == (40, 40, 3), name
    assert dri_tpl is not None and dri_tpl.shape == (40, 40, 3), name

    col_xs = [hud_x(930, viewport.horizontal_scale), hud_x(1070, viewport.horizontal_scale)]
    slots = [
        _Slot(col_xs[0], 150, "flying", "飞流星"),
        _Slot(col_xs[1], 150, "drifting", "漂流星"),
        _Slot(col_xs[0], 290, "drifting", "漂流星"),
        _Slot(col_xs[1], 290, None, ""),
    ]
    frame = _build_grid_frame(slots, fly_tpl, dri_tpl, viewport=viewport)

    all_hits = detect_meteors(
        frame,
        flying_template=fly_tpl,
        drifting_template=dri_tpl,
        meteor_types="all",
        horizontal_scale=viewport.horizontal_scale,
        vertical_scale=viewport.vertical_scale,
    )
    assert [(h.kind, h.center) for h in all_hits] == [
        ("flying", (col_xs[0], 150)),
        ("drifting", (col_xs[1], 150)),
        ("drifting", (col_xs[0], 290)),
    ]

    only_flying = detect_meteors(
        frame,
        flying_template=fly_tpl,
        drifting_template=dri_tpl,
        meteor_types="flying",
        horizontal_scale=viewport.horizontal_scale,
        vertical_scale=viewport.vertical_scale,
    )
    assert [h.kind for h in only_flying] == ["flying"]

    only_drifting = detect_meteors(
        frame,
        flying_template=fly_tpl,
        drifting_template=dri_tpl,
        meteor_types="drifting",
        horizontal_scale=viewport.horizontal_scale,
        vertical_scale=viewport.vertical_scale,
    )
    assert [h.kind for h in only_drifting] == ["drifting", "drifting"]


def test_full_end_to_end_flow_multi_page_and_close_bag() -> None:
    fly_tpl = load_resource_bgr(FLYING_TEMPLATE_PATH)
    dri_tpl = load_resource_bgr(DRIFTING_TEMPLATE_PATH)
    assert fly_tpl is not None and dri_tpl is not None

    rt = _MeteorBagSimRuntime(
        pages=[
            [
                _Slot(930, 150, "flying", "飞流星"),
                _Slot(1070, 150, "drifting", "漂流星"),
            ],
            [
                _Slot(930, 150, "flying", "飞流星"),
            ],
        ],
        fly_tpl=fly_tpl,
        dri_tpl=dri_tpl,
        screen="main_hud",
        postcard_fade_polls=2,
    )

    with mock.patch.object(open_meteors.task_time, "monotonic", side_effect=lambda: rt.now_s):
        result = run_open_meteors(rt, meteor_types="all", max_open=0)

    assert result.succeeded is True
    assert result.opened_flying == 2
    assert result.opened_drifting == 1
    assert result.stop_reason == "completed"
    assert rt.opened_titles == ["飞流星", "漂流星", "飞流星"]
    assert rt.screen == "main_hud"
    assert "backpack" in rt.keys


@pytest.mark.parametrize("page", ["album", "sell_page"])
def test_a_page_that_looks_like_the_backpack_is_closed_first(page: str) -> None:
    """The album has the same button at its foot. Where 格连商店 buys there is the whole panel, and a click on a meteor puts it up
    for sale."""
    fly_tpl = load_resource_bgr(FLYING_TEMPLATE_PATH)
    dri_tpl = load_resource_bgr(DRIFTING_TEMPLATE_PATH)
    assert fly_tpl is not None and dri_tpl is not None
    rt = _MeteorBagSimRuntime(pages=[[_Slot(930, 150, "flying", "飞流星")]], fly_tpl=fly_tpl, dri_tpl=dri_tpl, screen=page)
    clicked_there = []
    click = rt.click

    def watched(x: int, y: int, *, post_delay: float = 0.0) -> bool:
        if rt.screen == page:
            clicked_there.append((x, y))
        return click(x, y, post_delay=post_delay)

    with mock.patch.object(open_meteors.task_time, "monotonic", side_effect=lambda: rt.now_s), mock.patch.object(rt, "click", watched):
        result = run_open_meteors(rt, meteor_types="all", max_open=0)
    assert clicked_there == [] and rt.keys[0] == "menu"
    assert result.succeeded is True and rt.opened_titles == ["飞流星"]


def test_ocr_safety_guard_never_opens_unconfirmed_item() -> None:
    fly_tpl = load_resource_bgr(FLYING_TEMPLATE_PATH)
    dri_tpl = load_resource_bgr(DRIFTING_TEMPLATE_PATH)
    assert fly_tpl is not None and dri_tpl is not None

    # First slot looks visually identical to a flying meteor, but OCR reports a non-meteor consumable.
    rt = _MeteorBagSimRuntime(
        pages=[
            [
                _Slot(930, 150, "flying", "星辰瓶"),
                _Slot(1070, 150, "drifting", "漂流星"),
            ]
        ],
        fly_tpl=fly_tpl,
        dri_tpl=dri_tpl,
        screen="bag_consumables",
    )

    with mock.patch.object(open_meteors.task_time, "monotonic", side_effect=lambda: rt.now_s):
        result = run_open_meteors(rt, meteor_types="all", max_open=0)

    assert result.succeeded is True
    assert result.opened_flying == 0
    assert result.opened_drifting == 1
    assert rt.opened_titles == ["漂流星"]
    assert rt.open_button_clicks == 1


@pytest.mark.parametrize(
    ("meteor_types", "max_open", "expected_flying", "expected_drifting", "expected_reason"),
    [
        ("flying", 0, 2, 0, "completed"),
        ("drifting", 0, 0, 2, "completed"),
        ("all", 2, 2, 0, "max_open_reached"),
    ],
)
def test_type_filter_and_max_open_limit(
    meteor_types: str,
    max_open: int,
    expected_flying: int,
    expected_drifting: int,
    expected_reason: str,
) -> None:
    fly_tpl = load_resource_bgr(FLYING_TEMPLATE_PATH)
    dri_tpl = load_resource_bgr(DRIFTING_TEMPLATE_PATH)
    assert fly_tpl is not None and dri_tpl is not None

    rt = _MeteorBagSimRuntime(
        pages=[
            [
                _Slot(930, 150, "flying", "飞流星"),
                _Slot(1070, 150, "flying", "飞流星"),
                _Slot(930, 290, "drifting", "漂流星"),
                _Slot(1070, 290, "drifting", "漂流星"),
            ]
        ],
        fly_tpl=fly_tpl,
        dri_tpl=dri_tpl,
        screen="bag_consumables",
    )

    with mock.patch.object(open_meteors.task_time, "monotonic", side_effect=lambda: rt.now_s):
        result = run_open_meteors(rt, meteor_types=meteor_types, max_open=max_open)  # type: ignore[arg-type]

    assert result.succeeded is True
    assert result.opened_flying == expected_flying
    assert result.opened_drifting == expected_drifting
    assert result.stop_reason == expected_reason
    assert rt.screen == "main_hud"


def test_zh_tw_ocr_open_retry_and_backpack_full_graceful_stop() -> None:
    fly_tpl = load_resource_bgr(FLYING_TEMPLATE_PATH)
    dri_tpl = load_resource_bgr(DRIFTING_TEMPLATE_PATH)
    assert fly_tpl is not None and dri_tpl is not None

    # 1. Traditional Chinese OCR + dropped first 「打開」 click retries once and succeeds.
    rt_retry = _MeteorBagSimRuntime(
        pages=[[_Slot(930, 150, "flying", "飛流星"), _Slot(1070, 150, "drifting", "漂流星")]],
        fly_tpl=fly_tpl,
        dri_tpl=dri_tpl,
        screen="bag_consumables",
        zh_tw=True,
        drop_first_open_click=True,
        postcard_fade_polls=1,
    )
    with mock.patch.object(open_meteors.task_time, "monotonic", side_effect=lambda: rt_retry.now_s):
        res_retry = run_open_meteors(rt_retry)
    assert res_retry.succeeded is True
    assert res_retry.opened_flying == 1
    assert res_retry.opened_drifting == 1
    assert rt_retry.open_button_clicks == 4  # 2 slots * (1 dropped + 1 retry)
    assert rt_retry.screen == "main_hud"

    # 2. Backpack full modal stops cleanly without looping and closes bag.
    rt_full = _MeteorBagSimRuntime(
        pages=[[_Slot(930, 150, "flying", "飛流星"), _Slot(1070, 150, "drifting", "漂流星")]],
        fly_tpl=fly_tpl,
        dri_tpl=dri_tpl,
        screen="bag_consumables",
        zh_tw=True,
        backpack_full_after=1,
    )
    with mock.patch.object(open_meteors.task_time, "monotonic", side_effect=lambda: rt_full.now_s):
        res_full = run_open_meteors(rt_full)
    assert res_full.succeeded is True
    assert res_full.opened_flying == 1
    assert res_full.opened_drifting == 0
    assert res_full.stop_reason == "backpack_full"
    assert rt_full.screen == "main_hud"


def test_routine_pipeline_and_agent_registration_consistency() -> None:
    routine = json.loads((ROOT / "tasks" / "Routine.json").read_text(encoding="utf-8"))
    common = json.loads((ROOT / "resource" / "pipeline" / "common.json").read_text(encoding="utf-8"))
    main_src = (ROOT / "src" / "obsyc" / "agent" / "main.py").read_text(encoding="utf-8")

    task = next(item for item in routine["task"] if item["name"] == "open_meteors")
    assert task["entry"] == "Obsyc_OpenMeteors"
    assert task["group"] == ["routine"]
    assert task["default_check"] is False
    assert task["option"] == ["Meteor_Types", "Meteor_MaxOpen"]

    node = common["Obsyc_OpenMeteors"]
    assert node["action"] == "Custom"
    assert node["custom_action"] == "obsyc.open_meteors"
    assert node["custom_action_param"] == {"meteor_types": "all", "max_open": 0}
    assert node["timeout"] >= 300000

    for opt_name in ("Meteor_Types", "Meteor_MaxOpen"):
        cases = routine["option"][opt_name]["cases"]
        assert cases
        for case in cases:
            assert "Obsyc_OpenMeteors" in case["pipeline_override"]

    assert "import obsyc.agent.action.open_meteors" in main_src
    assert isinstance(OpenMeteorsAction(), OpenMeteorsAction)


def test_background_open_bag_escalates_to_brief_focus_when_hud_click_swallowed() -> None:
    fly_tpl = load_resource_bgr(FLYING_TEMPLATE_PATH)
    dri_tpl = load_resource_bgr(DRIFTING_TEMPLATE_PATH)
    assert fly_tpl is not None and dri_tpl is not None

    # Background mode on 3D HUD: attempt 0 invisible key is swallowed, attempt 1 HUD click hits
    # OCR 「背包」 but is also swallowed by 3D mouse-lock, so attempt 2 must escalate to brief focus.
    rt = _MeteorBagSimRuntime(
        pages=[[_Slot(930, 150, "flying", "飞流星")]],
        fly_tpl=fly_tpl,
        dri_tpl=dri_tpl,
        screen="main_hud",
        background=True,
        require_brief_focus_for_bag=True,
    )

    with mock.patch.object(open_meteors.task_time, "monotonic", side_effect=lambda: rt.now_s):
        result = run_open_meteors(rt)

    assert result.succeeded is True
    assert result.opened_flying == 1
    assert ("backpack", False) in rt.key_calls
    assert ("backpack", True) in rt.key_calls
    assert (1224, 44) in rt.clicks  # attempt 1 clicked HUD 「背包」 box center before escalating


def test_background_phone_close_uses_panel_coordinates_on_ultrawide() -> None:
    fly_tpl = load_resource_bgr(FLYING_TEMPLATE_PATH)
    dri_tpl = load_resource_bgr(DRIFTING_TEMPLATE_PATH)
    assert fly_tpl is not None and dri_tpl is not None

    ultrawide = GameViewport((3440, 1440), 0, 1440)
    expected_close = (panel_x(PHONE_CLOSE_X_PT[0], ultrawide.horizontal_scale), PHONE_CLOSE_X_PT[1])
    assert expected_close != PHONE_CLOSE_X_PT

    rt = _MeteorBagSimRuntime(
        pages=[[_Slot(hud_x(930, ultrawide.horizontal_scale), 150, "flying", "飞流星")]],
        fly_tpl=fly_tpl,
        dri_tpl=dri_tpl,
        screen="phone",
        background=True,
        frame_viewport=ultrawide,
    )

    with mock.patch.object(open_meteors.task_time, "monotonic", side_effect=lambda: rt.now_s):
        result = run_open_meteors(rt)

    assert result.succeeded is True
    assert result.opened_flying == 1
    assert expected_close in rt.clicks
    assert PHONE_CLOSE_X_PT not in rt.clicks


@pytest.mark.parametrize(
    ("sim_kwargs", "expected_reason", "expected_log_substr"),
    [
        ({"drop_all_open_clicks": True}, "postcard_timeout", "等待明信片超时"),
        ({"hide_open_button": True}, "open_button_missing", "「打开」按钮"),
    ],
)
def test_failure_exit_logs_failure_reason_without_completed_wording(
    sim_kwargs: dict[str, object],
    expected_reason: str,
    expected_log_substr: str,
) -> None:
    fly_tpl = load_resource_bgr(FLYING_TEMPLATE_PATH)
    dri_tpl = load_resource_bgr(DRIFTING_TEMPLATE_PATH)
    assert fly_tpl is not None and dri_tpl is not None

    rt = _MeteorBagSimRuntime(
        pages=[
            [
                _Slot(930, 150, "flying", "飞流星"),
                _Slot(1070, 150, "flying", "飞流星"),
                _Slot(930, 290, "drifting", "漂流星"),
            ]
        ],
        fly_tpl=fly_tpl,
        dri_tpl=dri_tpl,
        screen="bag_consumables",
        **sim_kwargs,  # type: ignore[arg-type]
    )

    with mock.patch.object(open_meteors.task_time, "monotonic", side_effect=lambda: rt.now_s):
        result = run_open_meteors(rt)

    assert result.succeeded is False
    assert result.stop_reason == expected_reason
    summary_log = rt.logs[-1]
    assert "完成" not in summary_log
    assert "失败" in summary_log
    assert expected_log_substr in summary_log


@pytest.mark.parametrize(
    ("hits", "should_dismiss"),
    [
        (
            [
                _Hit("网络异常，请重新登录(2001/4)", (450, 250, 380, 36)),
                _Hit("退出游戏", (460, 420, 110, 36)),
                _Hit("重新连接", (700, 420, 110, 36)),
            ],
            False,
        ),
        (
            [
                _Hit("網路波動，請重新登入", (450, 250, 340, 36)),
                _Hit("返回登入", (460, 420, 110, 36)),
                _Hit("重新連線", (700, 420, 110, 36)),
            ],
            False,
        ),
        (
            [
                _Hit("确定退出游戏吗？", (490, 250, 260, 36)),
                _Hit("取消", (470, 420, 90, 36)),
                _Hit("确认", (710, 420, 90, 36)),
            ],
            True,
        ),
    ],
)
def test_network_disconnect_modal_is_not_dismissed_as_exit_dialog(
    hits: list[_Hit],
    should_dismiss: bool,
) -> None:
    fly_tpl = load_resource_bgr(FLYING_TEMPLATE_PATH)
    dri_tpl = load_resource_bgr(DRIFTING_TEMPLATE_PATH)
    assert fly_tpl is not None and dri_tpl is not None

    rt = _MeteorBagSimRuntime(
        pages=[[]],
        fly_tpl=fly_tpl,
        dri_tpl=dri_tpl,
        screen="custom_modal",
        custom_modal_hits=hits,
    )
    dismissed = _dismiss_exit_dialog(rt, rt.capture())

    assert dismissed is should_dismiss
    if should_dismiss:
        assert rt.clicks == [(515, 438)]
        assert rt.keys == []
    else:
        assert rt.clicks == []
        assert rt.keys == []
