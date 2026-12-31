"""Reusable UI state guards, phone navigation, and reward-claim helpers."""
from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Generator, Sequence

from obsyc.agent.game_view import scales_of
from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.navigation.models import GameWindowClosed
from obsyc.agent.shared.phone import shows_phone
from obsyc.agent.shared.world_hud import shows_world
from obsyc.agent.task_control import TaskStopped
from obsyc.agent.zh_text import normalize_zh_ocr
from .catalog import PHONE_APPS
from .runtime import FULL_ROI, OCRHit, Runtime


@contextmanager
def ensure_main_hud_on_exit(runtime: Runtime, *, max_escapes: int = 4) -> Generator[None, None, None]:
    """Return to main HUD on normal exit or recoverable errors, but skip when stopped/closed."""
    aborted = False
    try:
        yield
    except (TaskStopped, GameWindowClosed):
        aborted = True
        raise
    finally:
        if not aborted and not runtime.stopped:
            runtime.ui.ensure_main_hud(max_escapes=max_escapes)


EXIT_DIALOG_KEYWORDS = ("退出游戏", "返回登录", "确定退出", "离开游戏")
CANCEL_KEYWORDS = ("取消", "继续游戏", "返回")
POPUP_DISMISS_KEYWORDS = (
    "点击任意处领取奖励",
    "点击任意位置领取奖励",
    "点击任意区域领取奖励",
    "点击空白处领取奖励",
    "点击屏幕领取奖励",
    "点击任意处领取",
    "点击任意位置领取",
    "点击任意区域领取",
    "点击空白处领取",
    "点击屏幕领取",
    "点击空白处继续",
    "点击任意位置继续",
    "点击任意处继续",
    "点击任意区域继续",
    "点击屏幕继续",
    "点击继续",
    "我知道了",
    "知道了",
    "确定",
    "确认",
    "跳过",
    "关闭",
)
REWARD_CLAIM_KEYWORDS = (
    "一键领取",
    "全部领取",
    "立即领取",
    "免费领取",
    "领取奖励",
    "领取",
    "签到",
)
SAFE_EMPTY_POINT = (640, 680)


class GameUI:
    def __init__(self, runtime: Runtime):
        self.runtime = runtime

    def is_main_hud(self, frame: Frame | None = None) -> bool:
        image = self.runtime.capture() if frame is None else frame
        return shows_world(image, scales_of(self.runtime), RuntimeOps(self.runtime).read)

    def is_phone_open(self, frame: Frame | None = None) -> bool:
        image = self.runtime.capture() if frame is None else frame
        return shows_phone(image, scales_of(self.runtime), RuntimeOps(self.runtime).read)

    def _dismiss_exit_dialog(self, hits: Sequence[OCRHit]) -> bool:
        norm_hits = [(normalize_zh_ocr(hit.text), hit) for hit in hits]
        joined = "".join(text for text, _ in norm_hits)
        if any(kw in joined for kw in ("重新连接", "网络异常", "网络波动", "请重新登录")):
            return False
        if any(any(kw in text for kw in EXIT_DIALOG_KEYWORDS) for text, _ in norm_hits):
            for kw in CANCEL_KEYWORDS:
                for text, hit in norm_hits:
                    if kw in text:
                        self.runtime.click_box(hit.box, post_delay=0.5)
                        return True
            self.runtime.press_key("menu", post_delay=0.5)
            return True
        return False

    def dismiss_popups(self, *, max_attempts: int = 5, allow_claim: bool = False) -> int:
        """Dismiss modal popups / reward confirmation overlays without exiting the game."""
        dismissed = 0
        keywords = (
            ("领取", *POPUP_DISMISS_KEYWORDS) if allow_claim else POPUP_DISMISS_KEYWORDS
        )
        for _ in range(max_attempts):
            if self.runtime.stopped:
                break
            frame = self.runtime.capture()
            hits = self.runtime.ocr(frame=frame)
            if self._dismiss_exit_dialog(hits):
                dismissed += 1
                continue
            norm_hits = [(normalize_zh_ocr(hit.text), hit) for hit in hits]
            clicked = False
            for kw in keywords:
                for text, hit in norm_hits:
                    if kw in text:
                        # Avoid clicking makeup sign-in or destructive buttons.
                        if any(danger in text for danger in ("补签", "购买", "充值", "支付", "续费", "退出")):
                            continue
                        if kw in (
                            "点击任意处领取奖励",
                            "点击任意位置领取奖励",
                            "点击任意区域领取奖励",
                            "点击空白处领取奖励",
                            "点击屏幕领取奖励",
                            "点击任意处领取",
                            "点击任意位置领取",
                            "点击任意区域领取",
                            "点击空白处领取",
                            "点击屏幕领取",
                            "点击空白处继续",
                            "点击任意位置继续",
                            "点击任意处继续",
                            "点击任意区域继续",
                            "点击屏幕继续",
                            "点击继续",
                        ):
                            self.runtime.click(*SAFE_EMPTY_POINT, post_delay=0.55)
                        else:
                            self.runtime.click_box(hit.box, post_delay=0.55)
                        dismissed += 1
                        clicked = True
                        break
                if clicked:
                    break
            if not clicked:
                break
        return dismissed

    def ensure_main_hud(self, *, max_escapes: int = 6) -> bool:
        """Attempt to return safely to the overworld main HUD."""
        if self.runtime.stopped:
            return False
        if self.is_main_hud():
            return True
        self.dismiss_popups(max_attempts=3, allow_claim=False)
        for _ in range(max_escapes):
            if self.runtime.stopped:
                return False
            frame = self.runtime.capture()
            if self.is_main_hud(frame=frame):
                return True
            hits = self.runtime.ocr(frame=frame)
            if self._dismiss_exit_dialog(hits):
                continue
            if self.runtime.stopped:
                return False
            self.runtime.press_key("menu", post_delay=0.65)
            if self.runtime.stopped:
                return False
            frame_after = self.runtime.capture()
            hits_after = self.runtime.ocr(frame=frame_after)
            if self._dismiss_exit_dialog(hits_after):
                # Esc opened the exit confirmation dialog: we are already on main HUD.
                return False if self.runtime.stopped else self.is_main_hud()
            if self.is_main_hud(frame=frame_after):
                return True
        return False if self.runtime.stopped else self.is_main_hud()

    def open_phone(self, *, timeout: float = 4.0) -> bool:
        """Open the in-game mobile phone menu via configured shortcut or HUD OCR."""
        if self.runtime.stopped:
            return False
        if self.is_phone_open():
            return True
        # Try configured phone shortcut first.
        self.runtime.press_key("phone", post_delay=0.7)
        if self.runtime.stopped:
            return False
        if self.is_phone_open():
            return True
        # Fallback: click HUD text "手机" if visible.
        if self.runtime.click_text(("手机",), post_delay=0.8) is not None:
            if self.runtime.stopped:
                return False
            if self.is_phone_open():
                return True
        # Wait briefly in case of animation delay.
        deadline_checks = max(1, int(timeout / 0.5))
        for _ in range(deadline_checks):
            if self.runtime.stopped:
                return False
            if self.is_phone_open():
                return True
            self.runtime.sleep(0.5)
        return False

    def open_phone_app(
        self,
        app_id: str,
        *,
        extra_aliases: Sequence[str] = (),
        post_delay: float = 0.9,
    ) -> bool:
        """Open a phone App by its canonical catalog ID."""
        if self.runtime.stopped:
            return False
        labels = tuple(PHONE_APPS.get(app_id, ())) + tuple(extra_aliases)
        if not labels:
            raise ValueError(f"未知手机应用标识：{app_id}")
        # Check if already on HUD shortcut before opening phone (some apps have direct HUD icons).
        if not self.is_phone_open():
            if self.runtime.stopped:
                return False
            if self.runtime.click_text(labels, post_delay=post_delay) is not None:
                return True
            if not self.open_phone():
                return False
        if self.runtime.stopped:
            return False
        hit = self.runtime.click_text(labels, post_delay=post_delay)
        if hit is not None:
            return True
        if self.runtime.stopped:
            return False
        # Phone desktop may have a second page; try one horizontal swipe.
        self.runtime.swipe(960, 360, 320, 360, duration_ms=350, end_hold_ms=0, post_delay=0.6)
        if self.runtime.stopped:
            return False
        return self.runtime.click_text(labels, post_delay=post_delay) is not None

    def close_page(self, steps: int = 1) -> None:
        for _ in range(max(1, steps)):
            if self.runtime.stopped:
                break
            self.runtime.press_key("menu", post_delay=0.55)
            frame = self.runtime.capture()
            hits = self.runtime.ocr(frame=frame)
            if self._dismiss_exit_dialog(hits):
                break

    def claim_visible_rewards(
        self,
        *,
        keywords: Sequence[str] = REWARD_CLAIM_KEYWORDS,
        roi: Sequence[int] = FULL_ROI,
        max_clicks: int = 8,
        forbid_keywords: Sequence[str] = ("补签", "已领取", "已签到", "购买", "前往", "充值"),
    ) -> int:
        """Repeatedly click visible claim/sign-in buttons and clear reward popups."""
        claimed = 0
        for _ in range(max_clicks):
            if self.runtime.stopped:
                break
            frame = self.runtime.capture()
            hits = self.runtime.ocr(roi=roi, frame=frame)
            norm_hits = [(normalize_zh_ocr(hit.text), hit) for hit in hits]
            target: OCRHit | None = None
            for kw in keywords:
                norm_kw = normalize_zh_ocr(kw)
                for text, hit in norm_hits:
                    if norm_kw not in text:
                        continue
                    if any(normalize_zh_ocr(bad) in text for bad in forbid_keywords):
                        continue
                    target = hit
                    break
                if target is not None:
                    break
            if target is None:
                break
            self.runtime.click_box(target.box, post_delay=0.75)
            claimed += 1
            self.dismiss_popups(max_attempts=2, allow_claim=False)
        return claimed
