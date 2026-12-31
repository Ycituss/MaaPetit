"""Offline regression tests for StartGameAction daily pass and post-entry popup handling (#1055)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from obsyc.agent import network_recovery as nr_mod
from obsyc.agent import ui_overlays as ov_mod
from obsyc.agent.action import start_game as sg_mod
from obsyc.agent.daily.runtime import OCRHit
from obsyc.agent.network_recovery import NetworkOk
from obsyc.agent.ui_overlays import REWARD_BLANK_POINT
from obsyc.agent.zh_text import zh_text_matches

from tests._reads import read_in_place


@pytest.fixture(autouse=True)
def _stand_ins_read_in_place(monkeypatch):
    read_in_place(monkeypatch)


def _box_inside(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> bool:
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    return ix >= ox and iy >= oy and (ix + iw) <= (ox + ow) and (iy + ih) <= (oy + oh)


def _roi_contains_hit(hit: OCRHit, roi: tuple[int, int, int, int]) -> bool:
    rx, ry, rw, rh = roi
    bx, by, bw, bh = hit.box
    # Strict containment reflects real PaddleOCR ROI cropping: a box clipped by the ROI
    # boundary (like y=682..699 cropped at y=690) is dropped/garbled in real captures.
    return bx >= rx and by >= ry and (bx + bw) <= (rx + rw) and (by + bh) <= (ry + rh)


class _StartGameStageRuntime:
    """ROI-enforcing fake Runtime for StartGameAction startup & popup sequences."""

    capture_vertical_scale = 1.0
    capture_horizontal_scale = 1.0

    def __init__(self, stages: list[str], ocr_by_stage: dict[str, list[OCRHit]], *, on_action=None):
        self._stages = list(stages)
        self._ocr_by_stage = ocr_by_stage
        self._on_action = on_action
        self._idx = 0
        self.stopped = False
        self.clicks: list[tuple[int, int, bool]] = []
        self.clicked_boxes: list[tuple[int, int, int, int]] = []
        self.logs: list[str] = []
        self._frames = {
            name: np.full((720, 1280, 3), (i + 1) * 15 % 250, dtype=np.uint8)
            for i, name in enumerate(dict.fromkeys(stages))
        }
        self._frame_to_stage = {id(img): name for name, img in self._frames.items()}

    def _current_stage(self) -> str:
        return self._stages[min(self._idx, len(self._stages) - 1)]

    def advance(self) -> None:
        if self._idx < len(self._stages) - 1:
            self._idx += 1

    def capture(self, *, stop_on_bad_frame: bool = True) -> np.ndarray:
        del stop_on_bad_frame
        return self._frames[self._current_stage()]

    def sleep(self, _seconds: float) -> None:
        return None

    def log(self, text: str, *, detail: bool = False) -> None:
        del detail
        self.logs.append(text)

    def diagnostic(self, *_args, **_kwargs):
        return None

    def ocr(self, *, roi=(0, 0, 1280, 720), frame=None) -> list[OCRHit]:
        stage = self._frame_to_stage[id(frame)] if frame is not None else self._current_stage()
        rx, ry, rw, rh = (int(v) for v in roi)
        return [
            hit for hit in self._ocr_by_stage.get(stage, ())
            if _roi_contains_hit(hit, (rx, ry, rw, rh))
        ]

    def find_text(self, patterns, *, roi=(0, 0, 1280, 720), frame=None, ignore_case: bool = False) -> OCRHit | None:
        hits = self.ocr(roi=roi, frame=frame)
        pats = (patterns,) if isinstance(patterns, str) else tuple(patterns)
        for pat in pats:
            for hit in hits:
                if zh_text_matches(hit.text, pat, ignore_case=ignore_case):
                    return hit
        return None

    def click(self, x: int, y: int, *, post_delay: float = 0.45, hold_alt: bool = False) -> bool:
        del post_delay
        stage = self._current_stage()
        self.clicks.append((x, y, hold_alt))
        if self._on_action is not None:
            self._on_action("click", stage, (x, y, hold_alt), self)
        else:
            self.advance()
        return True

    def click_box(self, box, *, post_delay: float = 0.45) -> bool:
        del post_delay
        stage = self._current_stage()
        self.clicked_boxes.append(tuple(box))
        if self._on_action is not None:
            self._on_action("click_box", stage, tuple(box), self)
        else:
            self.advance()
        return True


def _run_start_game_action(rt: _StartGameStageRuntime, *, timeout: int = 40):
    t_val = {"t": 100.0}
    fake_tasker = SimpleNamespace(stopping=False, post_stop=Mock())
    fake_ctx = SimpleNamespace(tasker=fake_tasker, get_node_data=lambda _n: None)

    def _ok_guard(_rt, frame, **_kw):
        return NetworkOk(frame=frame)

    def _sleep(dt: float) -> None:
        t_val["t"] += float(dt)

    with (
        patch.object(sg_mod, "Runtime", return_value=rt),
        patch.object(
            sg_mod.NetworkReconnectGuard,
            "from_context",
            return_value=SimpleNamespace(check_and_recover_or_handback=_ok_guard),
        ),
        patch.object(sg_mod.time, "monotonic", side_effect=lambda: t_val["t"]),
        patch.object(sg_mod.time, "sleep", side_effect=_sleep),
    ):
        ok = sg_mod.StartGameAction().run(
            fake_ctx,
            SimpleNamespace(node_name="Obsyc_StartGame", custom_action_param=f'{{"timeout": {timeout}}}'),
        )
    return ok, fake_tasker


def test_popup_rois_cover_real_combined_monthly_and_season_pass_coordinates():
    # Real 1280x720 game OCR measurements from combined monthly + season pass popups:
    zh_prompt = (567, 682, 146, 17)      # y=682..699 (previously sliced by y<690)
    vi_prompt = (516, 696, 368, 23)      # y=696..719 (previously outside y<690 & clipped by y<715)
    right_season_l1 = (958, 238, 199, 22)
    right_season_l2 = (1106, 258, 52, 23)

    for roi in (sg_mod.POPUP_DISMISS_ROI, nr_mod.POPUP_DISMISS_ROI, ov_mod.BLOCKING_PROMPT_ROI):
        assert _box_inside(zh_prompt, roi), f"{zh_prompt} not inside {roi}"
        assert _box_inside(vi_prompt, roi), f"{vi_prompt} not inside {roi}"
    assert _box_inside(right_season_l1, ov_mod.BLOCKING_MODAL_ROI)
    assert _box_inside(right_season_l2, ov_mod.BLOCKING_MODAL_ROI)


def test_start_game_dismisses_combined_monthly_and_season_pass_popup_issue_1055():
    stages = ["title_start", "title_enter", "dual_pass", "reward_summary", "main_hud"]
    ocr_by_stage = {
        "title_start": [OCRHit("开始游戏", (560, 575, 160, 34))],
        "title_enter": [OCRHit("进入游戏", (560, 575, 160, 34))],
        "dual_pass": [
            OCRHit("欢迎进入游戏", (520, 95, 180, 26)),
            OCRHit("种星月卡每日福利", (360, 220, 210, 30)),
            OCRHit("季卡每日赠礼", (828, 271, 143, 27)),
            OCRHit("点击任意处领取奖励", (567, 682, 146, 17)),
        ],
        "reward_summary": [
            OCRHit("获得物品", (555, 180, 170, 34)),
            OCRHit("点击屏幕继续", (555, 650, 170, 28)),
        ],
        "main_hud": [
            OCRHit("活动中心", (900, 40, 80, 26)),
            OCRHit("星海唤舟", (990, 40, 80, 26)),
            OCRHit("络米足迹", (1080, 40, 80, 26)),
            OCRHit("显示鼠标", (20, 650, 80, 24)),
        ],
    }
    rt = _StartGameStageRuntime(stages, ocr_by_stage)
    ok, tasker = _run_start_game_action(rt)
    assert ok is True
    tasker.post_stop.assert_not_called()
    assert rt.clicked_boxes == [(560, 575, 160, 34), (560, 575, 160, 34)]
    assert rt.clicks == [(*REWARD_BLANK_POINT, False), (*REWARD_BLANK_POINT, False)]


@pytest.mark.parametrize(
    "pass_hits",
    [
        pytest.param(
            [
                ("种星月卡每日福利", (460, 220, 210, 30)),
                ("剩余 3 天可前往续费", (450, 340, 260, 28)),
                ("点击任意处领取奖励", (567, 682, 146, 17)),
            ],
            id="monthly_with_renewal_reminder",
        ),
        pytest.param(
            [
                ("季卡每日赠礼", (828, 271, 143, 27)),
                ("点击任意处领取奖励", (567, 682, 146, 17)),
            ],
            id="season_pass_only",
        ),
        pytest.param(
            [
                ("种星月卡每日福利 季卡每日赠礼", (360, 220, 560, 30)),
                ("点击任意处领取奖励", (567, 682, 146, 17)),
            ],
            id="merged_dual_title_line",
        ),
        pytest.param(
            [
                ("Season Pass Daily Gift", (780, 230, 280, 28)),
                ("Tap anywhere to collect", (500, 660, 260, 26)),
            ],
            id="english_season_pass",
        ),
        pytest.param(
            [
                ("Phúc Li Mi Ngày Thė", (458, 236, 223, 19)),
                ("Tháng Uom Sao", (528, 256, 153, 19)),
                ("Quà Mồi Ngày Thė", (958, 238, 199, 22)),
                ("Mùa", (1106, 258, 52, 23)),
                ("Nhn vào ch bt k đ nhân thưng", (516, 696, 368, 23)),
            ],
            id="vietnamese_side_by_side_dual_pass",
        ),
    ],
)
def test_start_game_dismisses_single_and_localized_daily_pass_variants(pass_hits):
    stages = ["title_enter", "pass_popup", "main_hud"]
    ocr_by_stage = {
        "title_enter": [OCRHit("进入游戏", (560, 575, 160, 34))],
        "pass_popup": [OCRHit(text, box) for text, box in pass_hits],
        "main_hud": [OCRHit("络米足迹", (1080, 40, 80, 26))],
    }
    rt = _StartGameStageRuntime(stages, ocr_by_stage)
    ok, _ = _run_start_game_action(rt)
    assert ok is True
    assert rt.clicks == [(*REWARD_BLANK_POINT, False)]


def test_start_game_escalates_alt_click_and_closes_item_detail_after_card():
    # First blank click on dual pass is swallowed; Alt+click opens item detail; next click clears detail -> HUD.
    stages = ["title_enter", "dual_pass", "dual_pass_retry", "item_detail", "reward", "main_hud"]
    dual_hits = [
        OCRHit("种星月卡每日福利", (360, 220, 210, 30)),
        OCRHit("季卡每日赠礼", (828, 271, 143, 27)),
        OCRHit("点击任意处领取奖励", (567, 682, 146, 17)),
    ]
    ocr_by_stage = {
        "title_enter": [OCRHit("进入游戏", (560, 575, 160, 34))],
        "dual_pass": dual_hits,
        "dual_pass_retry": dual_hits,
        "item_detail": [OCRHit("持有 12", (845, 275, 58, 24))],
        "reward": [OCRHit("获得物品", (555, 180, 170, 34)), OCRHit("点击屏幕继续", (555, 650, 170, 28))],
        "main_hud": [OCRHit("活动中心", (900, 40, 80, 26))],
    }
    rt = _StartGameStageRuntime(stages, ocr_by_stage)
    ok, _ = _run_start_game_action(rt)
    assert ok is True
    assert rt.clicks == [
        (*REWARD_BLANK_POINT, False),
        (*REWARD_BLANK_POINT, True),
        (*REWARD_BLANK_POINT, True),
        (*REWARD_BLANK_POINT, False),
    ]


def test_start_game_dismisses_stacked_guide_over_daily_pass():
    stages = ["title_enter", "stacked_guide", "dual_pass", "main_hud"]
    dual_hits = [
        OCRHit("种星月卡每日福利", (360, 220, 210, 30)),
        OCRHit("季卡每日赠礼", (828, 271, 143, 27)),
        OCRHit("点击任意处领取奖励", (567, 682, 146, 17)),
    ]
    ocr_by_stage = {
        "title_enter": [OCRHit("进入游戏", (560, 575, 160, 34))],
        "stacked_guide": [*dual_hits, OCRHit("跳过", (1110, 642, 48, 25))],
        "dual_pass": dual_hits,
        "main_hud": [OCRHit("络米足迹", (1080, 40, 80, 26))],
    }
    rt = _StartGameStageRuntime(stages, ocr_by_stage)
    ok, _ = _run_start_game_action(rt)
    assert ok is True
    assert rt.clicks == [(1134, 654, False), (*REWARD_BLANK_POINT, False)]


def test_start_game_handles_already_open_named_daily_pass_before_click_enter():
    # Game was already inside the 3D world when 06:00 popup appeared (`clicked_enter == False`).
    stages = ["dual_pass", "reward_summary", "main_hud"]
    ocr_by_stage = {
        "dual_pass": [
            OCRHit("种星月卡每日福利", (360, 220, 210, 30)),
            OCRHit("季卡每日赠礼", (828, 271, 143, 27)),
            OCRHit("点击任意处领取奖励", (567, 682, 146, 17)),
        ],
        "reward_summary": [
            OCRHit("获得物品", (555, 180, 170, 34)),
            OCRHit("点击屏幕继续", (555, 650, 170, 28)),
        ],
        "main_hud": [OCRHit("活动中心", (900, 40, 80, 26))],
    }
    rt = _StartGameStageRuntime(stages, ocr_by_stage)
    ok, _ = _run_start_game_action(rt)
    assert ok is True
    assert rt.clicked_boxes == []
    assert rt.clicks == [(*REWARD_BLANK_POINT, False), (*REWARD_BLANK_POINT, False)]


@pytest.mark.parametrize(
    ("clicked_enter", "modal_hits", "expect_login_log"),
    [
        pytest.param(
            False,
            [
                ("密码登录", (560, 240, 160, 30)),
                ("验证码", (560, 320, 120, 28)),
                ("点击继续", (560, 620, 140, 28)),
            ],
            True,
            id="login_modal_before_enter",
        ),
        pytest.param(
            True,
            [
                ("扫码登录", (560, 240, 160, 30)),
                ("点击空白处关闭", (540, 660, 180, 26)),
            ],
            True,
            id="login_modal_after_enter",
        ),
        pytest.param(
            True,
            [
                ("用户协议与隐私政策", (490, 230, 300, 32)),
                ("点击任意位置继续", (530, 640, 200, 26)),
            ],
            False,
            id="privacy_agreement_after_enter",
        ),
        pytest.param(
            True,
            [
                ("种星月卡每日福利", (460, 220, 210, 30)),
                ("立即续费", (560, 420, 140, 32)),
                ("点击任意处领取奖励", (567, 682, 146, 17)),
            ],
            False,
            id="immediate_renewal_risk",
        ),
        pytest.param(
            True,
            [
                ("种星月卡每日福利", (460, 220, 210, 30)),
                ("立即购买", (560, 420, 140, 32)),
                ("点击空白处关闭", (540, 660, 180, 26)),
            ],
            False,
            id="purchase_modal_with_close_prompt",
        ),
        pytest.param(
            False,
            [
                ("点击任意处领取奖励", (567, 682, 146, 17)),
            ],
            False,
            id="generic_claim_without_named_pass_before_enter",
        ),
        pytest.param(
            False,
            [
                ("跳过", (600, 640, 80, 28)),
            ],
            False,
            id="generic_skip_before_enter",
        ),
    ],
)
def test_start_game_never_blind_clicks_login_privacy_purchase_or_pre_enter_generic_prompts(
    clicked_enter, modal_hits, expect_login_log
):
    stages = ["title_enter", "unsafe_modal"] if clicked_enter else ["unsafe_modal"]
    ocr_by_stage = {
        "title_enter": [OCRHit("进入游戏", (560, 575, 160, 34))],
        "unsafe_modal": [OCRHit(text, box) for text, box in modal_hits],
    }
    rt = _StartGameStageRuntime(stages, ocr_by_stage)
    ok, tasker = _run_start_game_action(rt, timeout=30)
    assert ok is False
    tasker.post_stop.assert_called()
    assert rt.clicks == []
    assert rt.clicked_boxes == ([(560, 575, 160, 34)] if clicked_enter else [])
    if expect_login_log:
        assert any("检测到账号登录弹窗" in msg for msg in rt.logs)


def test_start_game_dismisses_post_entry_close_prompt_at_bottom_edge():
    close_box = (540, 684, 180, 24)
    stages = ["title_enter", "announcement", "main_hud"]
    ocr_by_stage = {
        "title_enter": [OCRHit("进入游戏", (560, 575, 160, 34))],
        "announcement": [OCRHit("活动预告", (560, 180, 160, 32)), OCRHit("点击空白处关闭", close_box)],
        "main_hud": [OCRHit("络米足迹", (1080, 40, 80, 26))],
    }
    rt = _StartGameStageRuntime(stages, ocr_by_stage)
    ok, _ = _run_start_game_action(rt)
    assert ok is True
    assert rt.clicked_boxes == [(560, 575, 160, 34), close_box]
