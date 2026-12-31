"""Game-wide overlay guards and safe, named popup recovery."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import re
import time
import unicodedata
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np

from obsyc.agent.daily.runtime import FULL_ROI, OCRHit, PopupCooldowns
from obsyc.agent.fish_rarity import normalize_english_ocr_text
from obsyc.agent.game_view import panel_roi
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation import map_session
from obsyc.agent.zh_text import normalize_zh_ocr

if TYPE_CHECKING:
    from obsyc.agent.daily.runtime import Runtime
    from obsyc.agent.protocols import RuntimeProtocol
    from obsyc.agent.stamina.vision import OCRHitLike


_ENGLISH_OVERLAY_PROMPT_RE = re.compile(r"\b(?:click|tap) anywhere to (?:close|continue|claim|collect)\b")
_ENGLISH_OVERLAY_FORBID_RE = re.compile(
    r"\b(?:buy|purchase|renew|pay|payment|top up|subscribe|log out|logout|sign out|"
    r"(?:exit|quit)(?: the)? game)\b"
)
_ENGLISH_REWARD_TITLES = ("items obtained", "obtained items", "rewards obtained", "rewards received")
MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS = ("联机生机值已耗尽",)
NO_STAMINA_KEYWORDS = (
    "没有力气时无法使用工具", "out of strength",
    "スタミナがないときは道具が使えません", "スタミナがない時は道具が使えません",
)
_PASS_TRADITIONAL = str.maketrans(
    "種贈禮點擊處領獎勵購買續費儲值離開遊戲兌換刪棄賣過獲該確認",
    "种赠礼点击处领奖励购买续费充值离开游戏兑换删弃卖过获该确认",
)
_PASS_VI_FORBIDDEN = re.compile(
    r"\b(?:mua|gia hạn|thanh toán|nạp|hủy|huỷ|tiêu hao|đổi|bán|thoát|xóa|xoá|bỏ qua)\b"
)
_PASS_EN_TITLES = {
    "planetnurturingpassdailyreward", "planetnurturingpassdailyrewards",
    "seasonpassdailygift", "seasonpassdailyrewards",
}
_PASS_EN_PROMPT = re.compile(r"(?:click|tap) anywhere to (?:claim|collect)(?: rewards?)?")
_PASS_VI_PROMPT = "nhan vao cho bat ky de nhan thuong".split()
_PASS_VI_TITLE = re.compile(
    r"phuc(?: [a-z]+){0,2} ngay the thang(?: [a-z]+)? sao"
    r"|qua(?: [a-z]+)? ngay the mua"
)
_DAILY_CARD_MAX_CLICKS = 2
_MONTHLY_CARD_TITLES = (
    "种星月卡每日福利",
    "月卡每日福利",
    "每日月卡福利",
)
_SEASON_CARD_TITLES = (
    "季卡每日赠礼",
    "季卡每日福利",
    "每日季卡赠礼",
    "每日季卡福利",
)
_NAMED_DAILY_CARD_TITLES = _MONTHLY_CARD_TITLES + _SEASON_CARD_TITLES
_DAILY_CARD_TITLES = _NAMED_DAILY_CARD_TITLES + ("每日福利领取",)
_SPLIT_DAILY_CARD_TITLE_PAIRS = (
    frozenset(("种星月卡", "每日福利")),
    frozenset(("月卡", "每日福利")),
    frozenset(("季卡", "每日赠礼")),
    frozenset(("季卡", "每日福利")),
)
_COMBINED_DAILY_CARD_TITLES = frozenset(
    pair
    for monthly in _MONTHLY_CARD_TITLES
    for season in _SEASON_CARD_TITLES
    for pair in (monthly + season, season + monthly)
)
STARTUP_OVERLAY_FORBID_KEYWORDS = (
    "验证码",
    "密码登录",
    "扫码登录",
    "手机登录",
    "账号登录",
    "找回密码",
    "忘记密码",
    "用户协议",
    "隐私政策",
    "隐私保护",
    "服务协议",
    "发现新版本",
    "资源更新",
    "需要更新",
    "下载更新",
    "更新资源",
    "重新启动",
    "重启游戏",
    "需要重启",
    "请重启",
)
_STARTUP_OVERLAY_EXACT_FORBID = frozenset((
    "开始游戏",
    "进入游戏",
    "点击进入",
    "点击开始游戏",
    "点击进入游戏",
    "点击屏幕开始游戏",
    "点击屏幕进入游戏",
    "log in",
    "sign in",
    "login",
    "start game",
    "enter game",
    "tap to enter",
    "click to enter",
))
_STARTUP_OVERLAY_ENGLISH_FORBID_RE = re.compile(
    r"\b(?:verification code|password|qr code login|scan to log in|privacy policy|"
    r"terms of service|user agreement|update available|new version|restart game)\b"
)
_DAILY_CARD_PROMPTS = (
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
    "点击领取奖励",
    "领取今日奖励",
)
_REWARD_CONTINUE_PROMPTS = (
    "点击屏幕继续",
    "点击空白处继续",
    "点击任意位置继续",
    "点击任意处继续",
    "点击任意区域继续",
    "点击继续",
)
BLOCKING_OVERLAY_PROMPT_KEYWORDS = _DAILY_CARD_PROMPTS + _REWARD_CONTINUE_PROMPTS
BLOCKING_MONTHLY_CARD_CLAIM_KEYWORDS = _DAILY_CARD_TITLES + _DAILY_CARD_PROMPTS
BLOCKING_PURCHASE_FORBID_KEYWORDS = ("购买", "充值", "支付")
BLOCKING_OVERLAY_FORBID_KEYWORDS = ("购买", "续费", "充值", "支付", "前往", "退出游戏", "确定退出")
BLOCKING_EXIT_FORBID_KEYWORDS = ("退出游戏", "确定退出")
FRIEND_SUMMARY_KEYWORDS = ("好友互动总结", "难忘的互动记录", "更多卫星待解锁")
PHONE_MENU_APP_KEYWORDS = (
    "奇物商城",
    "星海唤舟",
    "活动中心",
    "络米足迹",
    "万象收藏",
    "友呼",
    "星湾",
    "问田",
    "星订单",
    "备忘录",
    "小街角",
)
QUICK_FOOD_PANEL_KEYWORDS = ("力气耗尽时可依次食用",)
# Feature-guide dialogs (e.g. 「什么是「印象灯塔」？」) end in a single safe acknowledgement pill.
# Matched as a whole OCR line (never as a substring) so ordinary body text can never trigger it.
GUIDE_CONFIRM_BUTTON_KEYWORDS = (
    "学会了",
    "知道了",
    "我知道了",
    "明白了",
    "好的",
    "gotit",
)
# Any of these next to an acknowledgement pill means the dialog is not a read-only guide.
GUIDE_CONFIRM_FORBID_KEYWORDS = (
    "购买", "续费", "充值", "支付", "前往", "退出游戏", "确定退出",
    "取消", "消耗", "分解", "删除", "放弃",
)

CENTER_TOAST_ROI = (260, 110, 760, 250)
BLOCKING_PROMPT_ROI = (300, 540, 680, 180)
BLOCKING_MODAL_ROI = (120, 90, 1040, 480)
BLOCKING_DISMISS_POINT = (640, 675)
# Avoid item icons in the middle of the daily card and its reward grid.
REWARD_BLANK_POINT = (160, 540)
_ITEM_OWNED_ROI = (740, 210, 220, 150)
_ITEM_DETAIL_MAX_CLICKS = 2
FRIEND_SUMMARY_TITLE_ROI = (190, 80, 450, 155)
FRIEND_SUMMARY_CLOSE_ROI = (1010, 78, 114, 130)
FRIENDSHIP_STARS_ROI = (530, 120, 220, 136)
FRIENDSHIP_TITLE_ROI = (386, 309, 508, 104)
FRIENDSHIP_PROMPT_ROI = (365, 550, 550, 148)
# Centered feature-guide acknowledgement pill (1280x720): measured at x 535..746, y 565..615.
GUIDE_CONFIRM_ROI = (440, 500, 400, 160)
GUIDE_CONFIRM_BUTTON_POINT = (640, 590)
MAX_EAT_ATTEMPTS = 2


def has_no_stamina_toast(runtime: RuntimeProtocol, frame: Frame) -> bool:
    return runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True) is not None



# Top-right incoming friend call cream capsule ROI (1280x720 normalized).
INCOMING_CALL_CAPSULE_ROI: tuple[int, int, int, int] = (884, 120, 353, 82)


def detect_incoming_call_popup(bgr: Frame) -> tuple[int, int] | None:
    """Detect the top-right incoming friend-call popup and return its 1280x720 red hang-up center."""
    if bgr.ndim != 3 or bgr.size == 0 or bgr.shape[2] < 3:
        return None
    fh, fw = bgr.shape[:2]
    if fh < 120 or fw < 160:
        return None
    rx, ry, rw, rh = INCOMING_CALL_CAPSULE_ROI
    if fh == 720 and fw == 1280:
        cap_bgr = bgr[ry : ry + rh, rx : rx + rw]
    else:
        sx = fw / 1280.0
        sy = fh / 720.0
        x0 = max(0, min(fw - 1, int(round(rx * sx))))
        y0 = max(0, min(fh - 1, int(round(ry * sy))))
        x1 = max(x0 + 1, min(fw, int(round((rx + rw) * sx))))
        y1 = max(y0 + 1, min(fh, int(round((ry + rh) * sy))))
        cap_bgr = cv2.resize(bgr[y0:y1, x0:x1], (rw, rh), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(cap_bgr, cv2.COLOR_BGR2HSV)
    cream_ratio = float(np.mean((hsv[:, :, 1] <= 48) & (hsv[:, :, 2] >= 205)))
    if cream_ratio < 0.35:
        return None

    # Red hang-up button window (1120, 134, 52, 52) -> capsule-relative (236:288, 14:66)
    rr = hsv[14:66, 236:288]
    red_mask = ((rr[:, :, 0] <= 12) | (rr[:, :, 0] >= 172)) & (rr[:, :, 1] >= 115) & (rr[:, :, 2] >= 175)
    red_px = int(np.count_nonzero(red_mask))
    if not (400 <= red_px <= 1600):
        return None

    # Green answer button window (1178, 134, 52, 52) -> capsule-relative (294:346, 14:66)
    gg = hsv[14:66, 294:346]
    green_mask = (gg[:, :, 0] >= 28) & (gg[:, :, 0] <= 58) & (gg[:, :, 1] >= 115) & (gg[:, :, 2] >= 130)
    green_px = int(np.count_nonzero(green_mask))
    if not (380 <= green_px <= 1600):
        return None

    rys, rxs = np.nonzero(red_mask)
    gys, gxs = np.nonzero(green_mask)
    rcx = 1120.0 + float(rxs.mean())
    rcy = 134.0 + float(rys.mean())
    gcx = 1178.0 + float(gxs.mean())
    gcy = 134.0 + float(gys.mean())
    if not (42.0 <= (gcx - rcx) <= 72.0 and abs(gcy - rcy) <= 10.0):
        return None
    return (int(round(rcx)), int(round(rcy)))


def locate_friend_summary_close_button(bgr: Frame) -> tuple[int, int] | None:
    """Locate the top-right dark-disc white `X` close button of the friend summary modal in 1280x720."""
    if bgr.ndim != 3 or bgr.size == 0 or bgr.shape[2] < 3:
        return None
    fh, fw = bgr.shape[:2]
    if fh < 120 or fw < 160:
        return None
    rx, ry, rw, rh = FRIEND_SUMMARY_CLOSE_ROI
    if fh == 720 and fw == 1280:
        sub = bgr[ry : ry + rh, rx : rx + rw]
    else:
        sx = fw / 1280.0
        sy = fh / 720.0
        x0 = max(0, min(fw - 1, int(round(rx * sx))))
        y0 = max(0, min(fh - 1, int(round(ry * sy))))
        x1 = max(x0 + 1, min(fw, int(round((rx + rw) * sx))))
        y1 = max(y0 + 1, min(fh, int(round((ry + rh) * sy))))
        interp = cv2.INTER_AREA if (x1 - x0 >= rw and y1 - y0 >= rh) else cv2.INTER_LINEAR
        sub = cv2.resize(bgr[y0:y1, x0:x1], (rw, rh), interpolation=interp)

    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    white_mask = ((hsv[:, :, 1] <= 85) & (hsv[:, :, 2] >= 155)).astype(np.uint8)
    num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(white_mask)
    if num_lbl <= 1:
        return None
    gy, gx = np.indices((rh, rw))
    best: tuple[float, int, int] | None = None
    for idx in range(1, num_lbl):
        x, y, w, h, area = (int(v) for v in stats[idx])
        if not (10 <= w <= 38 and 10 <= h <= 38 and 60 <= area <= 850):
            continue
        aspect = w / float(max(1, h))
        if not (0.58 <= aspect <= 1.72):
            continue
        # The round-ended X has four white diagonal arms and notches on both axes.
        glyph = (labels[y:y + h, x:x + w] == idx).astype(np.float32)
        grid = cv2.resize(glyph, (5, 5), interpolation=cv2.INTER_AREA)
        corners = grid[::4, ::4]
        notches = (grid[0, 2], grid[4, 2], grid[2, 0], grid[2, 4])
        if grid[2, 2] < 0.6 or corners.min() < 0.22 or corners.mean() - np.mean(notches) < 0.15:
            continue
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        span = max(w, h)
        r_in = max(7.5, span * 0.52)
        r_out = max(r_in + 3.5, span * 0.78)
        if cx - r_out < -2 or cx + r_out > rw + 2 or cy - r_out < -2 or cy + r_out > rh + 2:
            continue
        dist = np.hypot(gx - cx, gy - cy)
        ring = (dist >= r_in) & (dist <= r_out)
        if int(np.count_nonzero(ring)) < 40:
            continue
        ring_v = hsv[:, :, 2][ring]
        ring_med = float(np.median(ring_v))
        ring_p75 = float(np.percentile(ring_v, 75))
        glyph_med = float(np.median(hsv[:, :, 2][labels == idx]))
        if ring_med > 120.0 or ring_p75 > 138.0 or (glyph_med - ring_med) < 75.0:
            continue
        score = glyph_med - ring_med
        if best is None or score > best[0]:
            best = (score, int(round(rx + cx)), int(round(ry + cy)))
    return (best[1], best[2]) if best is not None else None


def detect_friend_summary_popup(bgr: Frame) -> tuple[int, int] | None:
    """Return the verified X on a bordered summary book, in 1280x720 coordinates."""
    if bgr.ndim != 3 or bgr.size == 0 or bgr.shape[2] < 3:
        return None
    fh, fw = bgr.shape[:2]
    if fh < 120 or fw < 160:
        return None

    def _crop_norm(rx: int, ry: int, rw: int, rh: int, *, step: int = 4) -> Frame:
        if fh == 720 and fw == 1280:
            return bgr[ry : ry + rh : step, rx : rx + rw : step]
        sx = fw / 1280.0
        sy = fh / 720.0
        x0 = max(0, min(fw - 1, int(round(rx * sx))))
        y0 = max(0, min(fh - 1, int(round(ry * sy))))
        x1 = max(x0 + 1, min(fw, int(round((rx + rw) * sx))))
        y1 = max(y0 + 1, min(fh, int(round((ry + rh) * sy))))
        st_x = max(1, int(round(step * sx)))
        st_y = max(1, int(round(step * sy)))
        return bgr[y0:y1:st_y, x0:x1:st_x]

    # 1. Right warm-cream summary card interior (safe across 16:9 and 16:10 vertical scaling).
    card = _crop_norm(500, 245, 515, 250, step=4)
    if card.size == 0:
        return None
    card_hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
    if float(np.mean((card_hsv[:, :, 1] <= 75) & (card_hsv[:, :, 2] >= 150))) < 0.62:
        return None

    # 2. Dark navy-blue book header band above the cream card.
    hdr = _crop_norm(460, 125, 490, 65, step=3)
    if hdr.size == 0:
        return None
    hb = hdr[:, :, 0].astype(np.int16)
    hr = hdr[:, :, 2].astype(np.int16)
    hdr_hsv = cv2.cvtColor(hdr, cv2.COLOR_BGR2HSV)
    navy_hdr = (
        (hb - hr >= 12)
        & (hdr_hsv[:, :, 1] >= 60)
        & (hdr_hsv[:, :, 2] >= 20)
        & (hdr_hsv[:, :, 2] <= 170)
    )
    if float(np.mean(navy_hdr)) < 0.55:
        return None

    # 3. Right dark navy-blue book border bounding the cream card (rejects open right-side beach sand).
    # Anchor the edge to the detected X, not the screen: window cropping shifts both.
    close = locate_friend_summary_close_button(bgr)
    if close is None:
        return None
    rb = _crop_norm(close[0] - 6, 245, 38, 250, step=3)
    if rb.size == 0:
        return None
    rbb = rb[:, :, 0].astype(np.int16)
    rbr = rb[:, :, 2].astype(np.int16)
    rb_v = np.maximum(np.maximum(rb[:, :, 0], rb[:, :, 1]), rb[:, :, 2])
    if float(np.mean((rbb - rbr >= 10) & (rb_v >= 18) & (rb_v <= 190))) < 0.55:
        return None

    return close


def is_map_overlay_frame(bgr: Frame) -> bool:
    return map_session.is_map_overlay_frame(bgr)


def _is_map_blocking(runtime: RuntimeProtocol, frame: Frame) -> bool:
    """Return True when `frame` is the full-screen `M` world map overlay."""
    return map_session.is_map_blocking(runtime, frame, overlay_fn=is_map_overlay_frame)


def _normalize_guide_button_line(text: str) -> str:
    """Strip OCR punctuation/space noise so an acknowledgement pill reads as one comparable token."""
    return re.sub(r"[\s·・.,，。！!？?「」『』【】()（）\-—_~]", "", normalize_zh_ocr(text)).casefold()


def _matches_guide_confirm_lines(texts: Iterable[str]) -> bool:
    """Return True when a whole OCR line is a safe read-only acknowledgement pill label."""
    lines = [normalize_zh_ocr(t.strip()) for t in texts if t.strip()]
    if not lines:
        return False
    joined = "".join(lines)
    if any(bad in joined for bad in GUIDE_CONFIRM_FORBID_KEYWORDS):
        return False
    return any(_normalize_guide_button_line(line) in GUIDE_CONFIRM_BUTTON_KEYWORDS for line in lines)


def _is_english_daily_pass_text(english: str) -> bool:
    return (
        ("planet nurturing pass" in english and "daily reward" in english)
        or ("season pass" in english and ("daily gift" in english or "daily reward" in english))
    )


def _has_left_phone_menu(hits: Sequence[OCRHit]) -> bool:
    left = normalize_zh_ocr("".join(hit.text for hit in hits if hit.box[0] < 560))
    return sum(kw in left for kw in PHONE_MENU_APP_KEYWORDS) >= 2


def has_startup_unsafe_overlay_text(texts: Iterable[str]) -> bool:
    """Return True if OCR contains login, agreement, update, or exact title-button text."""
    lines = [normalize_zh_ocr(t.strip()) for t in texts if t.strip()]
    if not lines:
        return False
    compact = "".join("".join(lines).split())
    if any(kw in compact for kw in STARTUP_OVERLAY_FORBID_KEYWORDS):
        return True
    labels = [_overlay_label(line) for line in lines]
    if _STARTUP_OVERLAY_ENGLISH_FORBID_RE.search(" ".join(labels)):
        return True
    for label in labels:
        if label in _STARTUP_OVERLAY_EXACT_FORBID or label.replace(" ", "") in _STARTUP_OVERLAY_EXACT_FORBID:
            return True
    return False


def _matches_blocking_overlay_texts(texts: Iterable[str], *, allow_phone_menu: bool = True) -> str | None:
    """Return overlay kind ('monthly_card' | 'reward_overlay' | 'friend_summary' | 'phone_menu' | 'quick_food_panel' | 'guide_confirm') if OCR matches a safe AFK blocking popup."""
    lines = [normalize_zh_ocr(t.strip()) for t in texts if t.strip()]
    if not lines:
        return None
    joined = "".join(lines)
    compact = "".join(joined.split())
    if any(bad in compact for bad in BLOCKING_EXIT_FORBID_KEYWORDS):
        return None
    if any(kw in compact for kw in FRIEND_SUMMARY_KEYWORDS):
        return "friend_summary"
    if allow_phone_menu and sum(1 for kw in PHONE_MENU_APP_KEYWORDS if kw in joined) >= 2:
        return "phone_menu"
    if any(kw in joined for kw in QUICK_FOOD_PANEL_KEYWORDS):
        return "quick_food_panel"
    if _matches_guide_confirm_lines(lines):
        return "guide_confirm"
    if any(bad in compact for bad in BLOCKING_PURCHASE_FORBID_KEYWORDS):
        return None
    # Explicit daily-claim cues (e.g. 种星月卡每日福利 / 季卡每日赠礼 / 点击空白处领取奖励) stay claimable
    # even when a low-days renewal reminder ("续费"/"前往") also appears on the card.
    if any(kw in compact for kw in BLOCKING_MONTHLY_CARD_CLAIM_KEYWORDS):
        return "monthly_card"
    if any(bad in compact for bad in BLOCKING_OVERLAY_FORBID_KEYWORDS):
        return None
    if any(kw in joined for kw in ("种星月卡", "每日福利")) or (
        "季卡" in compact and ("每日赠礼" in compact or "每日福利" in compact)
    ):
        return "monthly_card"
    if any(kw in joined for kw in BLOCKING_OVERLAY_PROMPT_KEYWORDS) or any(
        kw in joined for kw in ("获得物品", "恭喜获得")
    ):
        return "reward_overlay"
    english_lines = [normalize_english_ocr_text(line) for line in lines]
    english = " ".join(english_lines)
    if _ENGLISH_OVERLAY_FORBID_RE.search(english):
        return None
    if _ENGLISH_OVERLAY_PROMPT_RE.search(english):
        if _is_english_daily_pass_text(english):
            return "monthly_card"
        if any(title in english_lines for title in _ENGLISH_REWARD_TITLES):
            return "reward_overlay"
    if english and not _PASS_VI_FORBIDDEN.search(english):
        folded_lines = [_fold_vi(line) for line in english_lines]
        if any(_is_vi_claim_prompt(line) for line in folded_lines) and _PASS_VI_TITLE.search(" ".join(folded_lines)):
            return "monthly_card"
    return None


def _classify_blocking_overlay_hits(
    hits: Sequence[OCRHit],
    texts: Sequence[str] | None = None,
) -> str | None:
    """Hit-aware classifier that distinguishes left-side phone menu from top-right gameplay HUD."""
    src_texts = [hit.text for hit in hits] if texts is None else texts
    return _matches_blocking_overlay_texts(src_texts, allow_phone_menu=_has_left_phone_menu(hits))


def _has_friendship_completion_cue(frame: Frame) -> bool:
    """Find the paired golden-yellow stars on the dimmed friendship completion overlay."""
    if frame.ndim != 3 or frame.shape[:2] != (720, 1280) or frame.shape[2] < 3:
        return False
    x, y, w, h = FRIENDSHIP_STARS_ROI
    hsv = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
    # Keep hue inside warm-gold/yellow (18..34) for connectivity, require a dimmed
    # modal surround, and verify each candidate component's interior is bright golden
    # yellow (median H >= 21.5, median V >= 215) so sunlit orange-brown pond cliff
    # walls (H≈19, V≈198) never masquerade as the paired friendship stars.
    yellow = cv2.inRange(hsv, np.array((18, 140, 180), dtype=np.uint8), np.array((34, 255, 255), dtype=np.uint8))
    if cv2.countNonZero(yellow) < 1800:
        return False
    bg_mask = yellow == 0
    if not np.any(bg_mask) or float(np.median(hsv[:, :, 2][bg_mask])) > 135.0:
        return False
    _, labels, components, _ = cv2.connectedComponentsWithStats(yellow)
    for label, (left, top, width, height, area) in enumerate(components[1:], start=1):
        if not (72 <= width <= 170 and 40 <= height <= 106 and 1800 <= area <= 9000):
            continue
        comp_mask = labels == label
        if float(np.median(hsv[:, :, 0][comp_mask])) < 21.5 or float(np.median(hsv[:, :, 2][comp_mask])) < 215.0:
            continue
        # The paired stars are centered. Sloping banks can enter from two adjacent
        # edges of this ROI without the dense, flat top of a horizontal bank.
        # A horizontal bank can also end before reaching the center line.
        touches_side = left == 0 or left + width == w
        clipped_vertically = top == 0 or top + height == h
        if touches_side and (clipped_vertically or width <= w // 2):
            continue
        # Sunlit scenery can enter from above/below with a thin strip crossing
        # the center (#1756). A vertically clipped pair of stars still has a
        # substantial share of its gold pixels on both sides of the center.
        if clipped_vertically:
            left_area = np.count_nonzero(comp_mask[:, :w // 2])
            if min(left_area, area - left_area) < area / 4:
                continue
        # A pond bank over dark water can look gold and dense like overlapping stars.
        # Unlike the star tips, its flat upper edge fills nearly the entire top fifth (#845).
        if area >= 0.75 * width * height:
            upper = labels[top : top + height // 5, left : left + width]
            if np.count_nonzero(upper == label) >= 0.90 * upper.size:
                continue
        return True
    return False


def has_fishing_social_popup(frame: Frame) -> bool:
    """Gate OCR for the two social popups that can cover the fishing HUD."""
    return _social_popup_cue(frame) is not None


def _social_popup_cue(frame: Frame) -> str | None:
    if detect_friend_summary_popup(frame) is not None:
        return "友邻摘要"
    return "好友完成星标" if _has_friendship_completion_cue(frame) else None


def _guide_pill_box(bgr: Frame) -> tuple[int, int, int, int] | None:
    """Detect a centered feature-guide dialog; return its 1280x720 pill bounds.

    Only reports the bright cream acknowledgement pill sitting on a dimmed modal backdrop, so open
    scenery, reeling water and ordinary HUD toasts never trigger the OCR pass. Callers must still
    confirm the pill text through OCR before clicking anything.
    """
    if bgr.ndim != 3 or bgr.size == 0 or bgr.shape[2] < 3:
        return None
    fh, fw = bgr.shape[:2]
    if fh < 120 or fw < 160:
        return None

    def _crop_norm(rx: int, ry: int, rw: int, rh: int) -> Frame:
        if fh == 720 and fw == 1280:
            return bgr[ry : ry + rh, rx : rx + rw]
        sx = fw / 1280.0
        sy = fh / 720.0
        x0 = max(0, min(fw - 1, int(round(rx * sx))))
        y0 = max(0, min(fh - 1, int(round(ry * sy))))
        x1 = max(x0 + 1, min(fw, int(round((rx + rw) * sx))))
        y1 = max(y0 + 1, min(fh, int(round((ry + rh) * sy))))
        crop = bgr[y0:y1, x0:x1]
        interp = cv2.INTER_AREA if (x1 - x0 >= rw and y1 - y0 >= rh) else cv2.INTER_LINEAR
        return cv2.resize(crop, (rw, rh), interpolation=interp)

    rx, ry, rw, rh = GUIDE_CONFIRM_ROI
    win = _crop_norm(rx, ry, rw, rh)
    if win.size == 0:
        return None
    win_hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
    cream = ((win_hsv[:, :, 1] <= 60) & (win_hsv[:, :, 2] >= 200)).astype(np.uint8)
    num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(cream)
    if num_lbl <= 1:
        return None

    best: tuple[float, int, int, int, int] | None = None
    for idx in range(1, num_lbl):
        bx, by, bw, bh, area = (int(v) for v in stats[idx])
        if not (140 <= bw <= 300 and 28 <= bh <= 80 and area >= 5000):
            continue
        aspect = bw / float(max(1, bh))
        if not (2.2 <= aspect <= 7.0):
            continue
        cx = rx + bx + bw // 2
        cy = ry + by + bh // 2
        # The pill is horizontally centered; reject off-center bright panels.
        if abs(cx - 640) > 70:
            continue
        # The pill interior must be uniformly bright (a flat capsule, not a bright scenery patch).
        pill_v = win_hsv[by : by + bh, bx : bx + bw, 2]
        if float(np.median(pill_v)) < 200.0:
            continue
        # Every side of the pill must be a dimmed modal backdrop, never bright open scenery.
        px0, py0 = rx + bx, ry + by
        px1, py1 = px0 + bw, py0 + bh
        surrounds = (
            _crop_norm(px0 - 110, py0, 90, bh),      # left
            _crop_norm(px1 + 20, py0, 90, bh),       # right
            _crop_norm(px0, py0 - 70, bw, 55),       # above
            _crop_norm(px0, py1 + 15, bw, 55),       # below
        )
        dimmed = True
        for band in surrounds:
            if band.size == 0:
                dimmed = False
                break
            if float(np.median(cv2.cvtColor(band, cv2.COLOR_BGR2HSV)[:, :, 2])) > 115.0:
                dimmed = False
                break
        if not dimmed:
            continue
        score = float(area) * float(np.median(pill_v))
        if best is None or score > best[0]:
            best = (score, px0, py0, bw, bh)
    return best[1:] if best is not None else None


def detect_guide_confirm_popup(bgr: Frame) -> tuple[int, int] | None:
    box = _guide_pill_box(bgr)
    if box is None:
        return None
    x, y, w, h = box
    return x + w // 2, y + h // 2


def has_fishing_guide_popup(frame: Frame) -> bool:
    """Gate OCR for the centered feature-guide dialogs that can cover the fishing HUD."""
    return detect_guide_confirm_popup(frame) is not None


def has_blocking_popup_cue(frame: Frame) -> bool:
    """Zero-OCR gate for every popup kind that can cover the fishing HUD.

    Used by the cast / bite-wait / reel loops to decide when the OCR-backed
    `dismiss_blocking_popup(...)` pass is worth its cost.
    """
    return blocking_popup_cue(frame) is not None


def blocking_popup_cue(frame: Frame) -> str | None:
    """First matching visual cue, not an OCR-confirmed dialog."""
    return _social_popup_cue(frame) or ("功能引导按钮" if has_fishing_guide_popup(frame) else None)


def confirm_blocking_popup(
    runtime: RuntimeProtocol,
    frame: Frame,
    *,
    cue: str | None = None,
) -> bool:
    """Read-only OCR confirmation for a visual `blocking_popup_cue(frame)` hit.

    Never clicks, presses keys, mutates cooldowns, or triggers recovery flows.
    Returns ``True`` when the visual cue is confirmed as a real blocking popup
    (even if it cannot be auto-dismissed or contains unsafe buttons), and
    ``False`` when the visual cue is a false positive (such as a gold-star hat
    cosmetic matching the friendship-completion cue).
    """
    detected_cue = blocking_popup_cue(frame) if cue is None else cue
    if detected_cue is None:
        return False
    if detected_cue == "好友完成星标":
        return _matches_friendship_completion(runtime, frame)
    if detected_cue == "友邻摘要":
        modal_texts = _summary_texts(runtime.ocr(roi=BLOCKING_MODAL_ROI, frame=frame))
        prompt_texts = _summary_texts(runtime.ocr(roi=BLOCKING_PROMPT_ROI, frame=frame))
        texts = [*modal_texts, *prompt_texts]
        if _matches_blocking_overlay_texts(texts) == "friend_summary":
            return True
        if _unknown_overlay_unsafe([_overlay_label(t) for t in texts]) or _matches_guide_confirm_lines(prompt_texts):
            return True
        title_texts = _summary_texts(runtime.ocr(roi=FRIEND_SUMMARY_TITLE_ROI, frame=frame))
        texts.extend(title_texts)
        return (
            _matches_blocking_overlay_texts(texts) == "friend_summary"
            or _unknown_overlay_unsafe([_overlay_label(t) for t in texts])
        )
    if detected_cue == "功能引导按钮":
        prompt_hits = runtime.ocr(roi=BLOCKING_PROMPT_ROI, frame=frame)
        modal_hits = runtime.ocr(roi=BLOCKING_MODAL_ROI, frame=frame)
        hits = [*prompt_hits, *modal_hits]
        texts = [h.text for h in hits]
        if _unknown_overlay_unsafe([_overlay_label(t) for t in texts]) or _has_summary_text(texts):
            return True
        return _classify_blocking_overlay_hits(hits, texts) is not None
    return False


def _matches_friendship_completion(runtime: RuntimeProtocol, frame: Frame) -> bool:
    def letters(roi: tuple[int, int, int, int]) -> str:
        hits = runtime.ocr(roi=roi, frame=frame)
        return re.sub(r"[^a-z]", "", "".join(hit.text for hit in hits).casefold())

    title = letters(FRIENDSHIP_TITLE_ROI)
    if not any(phrase in title for phrase in ("yourenowfriends", "youarenowfriends")):
        return False
    footer = letters(FRIENDSHIP_PROMPT_ROI)
    return any(phrase in footer for phrase in ("clickanywheretoclose", "tapanywheretoclose"))


def _dismiss_friendship_completion(runtime: RuntimeProtocol, frame: Frame, *, max_attempts: int) -> tuple[bool, Frame]:
    """Click the confirmation's empty lower band and verify that its text has cleared."""
    latest = frame
    for attempt in range(max(1, max_attempts)):
        if runtime.stopped:
            break
        runtime.click(*BLOCKING_DISMISS_POINT, hold_alt=attempt > 0, post_delay=0.75)
        latest = runtime.capture()
        if not _matches_friendship_completion(runtime, latest):
            runtime.log("已关闭「成为好友」遮罩，继续自动钓鱼。", detail=True)
            return True, latest
    return False, latest


def _find_guide_confirm_click_xy(frame: Frame, hits: Sequence[OCRHitLike]) -> tuple[int, int] | None:
    """Require a unique acknowledgement label centered on the detected pill."""
    pill = _guide_pill_box(frame)
    if pill is None:
        return None
    px, py, pw, ph = pill
    candidates: set[tuple[int, int]] = set()
    for hit in hits:
        text = hit.text.strip()
        if not text:
            continue
        if _normalize_guide_button_line(text) not in GUIDE_CONFIRM_BUTTON_KEYWORDS:
            continue
        bx, by, bw, bh = hit.box
        if bw <= 0 or bh <= 0:
            continue
        cx, cy = bx + bw // 2, by + bh // 2
        if (abs(cx - (px + pw // 2)) <= pw // 4 and abs(cy - (py + ph // 2)) <= ph // 3
                and bw <= pw + 8 and bh <= ph + 8):
            candidates.add((cx, cy))
    return next(iter(candidates)) if len(candidates) == 1 else None


def _fishing_menu_kind(hits: Sequence[OCRHit]) -> str | None:
    kind = _classify_blocking_overlay_hits(hits)
    return kind if kind in ("phone_menu", "quick_food_panel") else None


def _dismiss_fishing_menu(runtime: RuntimeProtocol, kind: str, frame: Frame) -> tuple[bool, Frame]:
    """Esc toggles the phone on an idle HUD. Never repeat it from a closing animation."""
    def current_menu(img: Frame) -> str | None:
        if _is_map_blocking(runtime, img):
            return None
        modal = runtime.ocr(roi=BLOCKING_MODAL_ROI, frame=img)
        prompt = runtime.ocr(roi=BLOCKING_PROMPT_ROI, frame=img)
        return _fishing_menu_kind([*modal, *prompt])

    # An external menu may have been opened manually. Confirm it on fresh frames,
    # without charging it to an automated food press.
    from obsyc.agent.stamina import FoodBagGuard
    guard = FoodBagGuard() if kind == "quick_food_panel" else None
    live = frame
    if guard:
        guard.should_close(True, 0.0)
    for _ in range(2 if guard else 1):
        runtime.sleep(guard.POLL_S if guard else 0.25)
        if runtime.stopped:
            return False, live
        live = runtime.capture()
        if current_menu(live) != kind or runtime.stopped:
            return False, live
        if guard is None or guard.should_close(True, 0.0):
            break
    else:
        return False, live
    label = "手机菜单" if kind == "phone_menu" else "快捷食物/背包栏"
    if not runtime.press_key("menu", post_delay=0.0):
        runtime.log(f"{label}关闭按键发送失败。", detail=True)
        return False, live
    # FramePool can still return the pre-Esc frame after 600 ms. Observe only, even if
    # the next frame looks like a different overlay. Never chain Esc in this pass.
    absent = 0
    for _ in range(7):
        runtime.sleep(0.30)
        if runtime.stopped:
            return False, live
        live = runtime.capture()
        observed = current_menu(live)
        absent = absent + 1 if observed is None else 0
        if absent >= 2:
            runtime.log(f"已按 Esc，连续两帧未见{label}，恢复钓鱼。", detail=True)
            return True, live
    runtime.log(f"按 Esc 后仍未确认{label}消失，本轮不再按键。", detail=True)
    return False, live


_POPUP_LABELS = {
    "friend_summary": "「好友互动总结」", "guide_confirm": "功能引导",
    "monthly_card": "月卡/季卡", "reward_overlay": "物品奖励", "item_detail": "物品详情",
}
_POPUP_FAILURES = {
    "ocr_unconfirmed": "文字未确认，已停止点击",
    "guide_unverified": "引导文字与按钮位置未能同时确认，跳过操作",
    "transition_unconfirmed": "弹窗画面仍相似，无法确认关闭",
    "input_failed": "操作指令发送失败",
    "close_unverified": "未能验证右上角关闭按钮，跳过操作",
    "popup_still_visible": "重试后弹窗仍在",
    "steps_exhausted": "达到本轮操作上限，仍有其他遮挡",
}
_POPUP_DIAGNOSTIC_COOLDOWN = 60.0
_POPUP_ACTION_COOLDOWN = 5.0


def _popup_cooldowns(runtime: RuntimeProtocol) -> PopupCooldowns:
    state = getattr(runtime, "popup_cooldowns", None)
    if isinstance(state, PopupCooldowns):
        return state
    # Lightweight adapters can implement the input protocol without inheriting Runtime.
    state = PopupCooldowns()
    if hasattr(runtime, "__dict__"):
        setattr(runtime, "popup_cooldowns", state)
    return state


def _popup_cooling(runtime: RuntimeProtocol, kind: str) -> bool:
    return time.monotonic() < _popup_cooldowns(runtime).retry_after.get(kind, 0.0)


def _popup_log(runtime: RuntimeProtocol, message: str, *, detail: bool = True) -> None:
    log = getattr(runtime, "log", None)
    if callable(log):
        log(f"[弹窗恢复] {message}", detail=detail)


@dataclass
class _PopupTrace:
    """Keep one frame reference per recovery, never OCR text or a capture history."""
    kind: str
    before: Frame
    attempt: int = 0
    action: str = "none"
    target: tuple[int, int] | None = None
    source: str = "none"

    def start(self, runtime: RuntimeProtocol, attempt: int, limit: int, action: str,
              target: tuple[int, int] | None, source: str) -> None:
        self.attempt, self.action, self.target, self.source = attempt, action, target, source
        where = f"，标准坐标={target}" if target else ""
        _popup_log(runtime, f"{_POPUP_LABELS[self.kind]}弹窗 OCR 已确认，第 {attempt}/{limit} 次：{action}{where}，来源={source}。")

    def fail(self, runtime: RuntimeProtocol, reason: str, after: Frame | None = None) -> None:
        if runtime.stopped:
            return
        # Limit per task and kind, not globally across independent instances.
        cooldowns = _popup_cooldowns(runtime)
        now = time.monotonic()
        if self.attempt:
            cooldowns.retry_after[self.kind] = now + _POPUP_ACTION_COOLDOWN
        key = (self.kind, reason)
        if now - cooldowns.failure_times.get(key, -float("inf")) < _POPUP_DIAGNOSTIC_COOLDOWN:
            return
        cooldowns.failure_times[key] = now
        _popup_log(runtime, f"{_POPUP_LABELS[self.kind]}弹窗：{_POPUP_FAILURES[reason]}（{reason}），"
                   f"已尝试 {self.attempt} 次。", detail=False)
        save = getattr(runtime, "diagnostic", None)
        if not callable(save):
            return
        viewport = getattr(runtime, "frame_viewport", None)
        details = {
            "popup": self.kind, "attempts": self.attempt, "action": self.action,
            "target_1280x720": self.target, "target_source": self.source, "event": time.monotonic_ns(),
            "frame_size": list(self.before.shape[1::-1]), "capture_size": getattr(viewport, "frame_size", None),
            "horizontal_scale": getattr(runtime, "capture_horizontal_scale", 1.0),
            "vertical_scale": getattr(runtime, "capture_vertical_scale", 1.0),
        }
        for phase, image in (("before", self.before), ("after", after)):
            if image is None or not image.size or runtime.stopped:
                continue
            # Runtime.diagnostic masks the UID. Also hide both player labels on the left page.
            if self.kind == "friend_summary":
                image = image.copy()
                h, w = image.shape[:2]
                image[h * 26 // 100:h * 76 // 100, w // 8:w * 37 // 100] = 0
            try:
                record = save(f"popup_{self.kind}_{phase}", reason, image=image, details={**details, "phase": phase})
            except (OSError, ValueError, cv2.error) as error:
                _popup_log(runtime, f"{phase} 诊断截图保存失败：{type(error).__name__}")
                continue
            if isinstance(record, dict):
                status = record.get("image") if record.get("image_status") == "saved" else "未保存"
                _popup_log(runtime, f"{phase} 诊断截图：{status}")


def _has_summary_text(texts: Iterable[str]) -> bool:
    """A partial summary can veto other actions, but never authorize a click."""
    compact = "".join(normalize_zh_ocr("".join(texts)).split())
    return any(word in compact for word in (*FRIEND_SUMMARY_KEYWORDS, "结成挚友"))


def _summary_texts(hits: Sequence[OCRHit]) -> list[str]:
    # Ignore player names only on a verified book. Keep lines spanning the centre.
    return [
        hit.text for hit in hits
        if not (hit.box[0] < 450 and 260 <= hit.box[1] <= 545 and hit.box[0] + hit.box[2] < 640)
    ]


def _popup_still_visible(runtime: RuntimeProtocol, frame: Frame, *, summary: bool) -> bool:
    if summary:
        if detect_friend_summary_popup(frame) is not None:
            return True
        modal = runtime.ocr(roi=BLOCKING_MODAL_ROI, frame=frame)
        return _has_summary_text(h.text for h in modal)
    return has_fishing_guide_popup(frame) or _matches_guide_confirm_lines(
        h.text for h in runtime.ocr(roi=BLOCKING_PROMPT_ROI, frame=frame)
    )


def _same_popup_layout(before: Frame, after: Frame) -> bool:
    """Veto apparent disappearance when the panel only faded. Never authorizes input."""
    def thumbnail(frame: Frame) -> Frame:
        h, w = frame.shape[:2]
        panel = frame[h // 8:7 * h // 8, w // 8:7 * w // 8]
        return cv2.cvtColor(cv2.resize(panel, (96, 54), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    first, current = thumbnail(before), thumbnail(after)
    if first.std() < 5 or current.std() < 5:
        return False
    return float(cv2.matchTemplate(current, first, cv2.TM_CCOEFF_NORMED)[0, 0]) >= 0.94


def dismiss_blocking_popup(
    runtime: RuntimeProtocol,
    frame: Frame | None = None,
    *,
    max_steps: int = 6,
    defer_monthly_card_with_skip: bool = False,
    ignore_cooldown: bool = False,
) -> tuple[bool, Frame]:
    """Safely claim/dismiss daily-reset monthly card, item-reward, friend-summary, overeat, phone-menu, quick-food, or feature-guide popups.

    Intended to be called only when the normal fishing HUD is missing/blocked or when a fast visual
    popup detector triggers, so normal gameplay incurs 0 OCR cost. Only the final line-loss
    recovery may ignore the action cooldown. It still observes all checks and attempt limits.
    """
    from obsyc.agent.stamina import dismiss_overeat_confirm
    from obsyc.agent.stamina.vision import VK_ESCAPE

    curr = runtime.capture() if frame is None else frame

    dismissed_any = False
    traces: dict[str, _PopupTrace] = {}
    steps_left = max(1, int(max_steps))
    while steps_left > 0:
        steps_left -= 1
        if runtime.stopped:
            break
        if _is_map_blocking(runtime, curr):
            runtime.log("检测到当前处于 M 大地图界面，跳过弹窗点击避免误点地图。", detail=True)
            break

        visual_close_xy = detect_friend_summary_popup(curr)
        guide_click_xy = None
        if visual_close_xy is not None:
            kind = "friend_summary"
            if not ignore_cooldown and _popup_cooling(runtime, kind):
                return False, curr
            trace = traces.setdefault(kind, _PopupTrace(kind, curr, target=visual_close_xy))
            _popup_log(runtime, f"疑似「好友互动总结」，关闭按钮标准坐标={visual_close_xy}，复核标题和遮挡。")
            texts = _summary_texts(runtime.ocr(roi=BLOCKING_MODAL_ROI, frame=curr))
            prompt = _summary_texts(runtime.ocr(roi=BLOCKING_PROMPT_ROI, frame=curr))
            texts.extend(prompt)
            # The modal usually includes the title. Retry its tighter crop only on a miss.
            confirmed = _matches_blocking_overlay_texts(texts) == kind
            if not confirmed:
                title = runtime.ocr(roi=FRIEND_SUMMARY_TITLE_ROI, frame=curr)
                texts.extend(_summary_texts(title))
                confirmed = _matches_blocking_overlay_texts(texts) == kind
            if _unknown_overlay_unsafe([_overlay_label(t) for t in texts]) or _matches_guide_confirm_lines(prompt):
                _popup_log(runtime, "好友总结上有其他确认选项，跳过操作。")
                return False, curr
            if not confirmed:
                trace.fail(runtime, "ocr_unconfirmed", curr if trace.attempt else None)
                return False, curr
        else:
            prompt_hits = runtime.ocr(roi=BLOCKING_PROMPT_ROI, frame=curr)
            modal_hits = runtime.ocr(roi=BLOCKING_MODAL_ROI, frame=curr)
            hits = [*prompt_hits, *modal_hits]
            texts = [h.text for h in hits]
            if _has_summary_text(texts):
                if _unknown_overlay_unsafe([_overlay_label(t) for t in texts]):
                    _popup_log(runtime, "好友总结文字与不安全选项重叠，跳过操作。")
                    return False, curr
                _PopupTrace("friend_summary", curr).fail(runtime, "close_unverified")
                return False, curr
            if _has_friendship_completion_cue(curr) and _matches_friendship_completion(runtime, curr):
                closed, curr = _dismiss_friendship_completion(runtime, curr, max_attempts=min(steps_left + 1, 2))
                if not closed:
                    return False, curr
                dismissed_any = True
                continue
            if dismiss_overeat_confirm(runtime, curr):
                dismissed_any = True
                curr = runtime.capture()
                continue
            kind = _classify_blocking_overlay_hits(hits, texts)
            if kind == "guide_confirm":
                if not ignore_cooldown and _popup_cooling(runtime, kind):
                    return False, curr
                if _unknown_overlay_unsafe([_overlay_label(t) for t in texts]):
                    _popup_log(runtime, "引导弹窗存在不安全选项，跳过操作。")
                    return False, curr
                guide_click_xy = _find_guide_confirm_click_xy(curr, prompt_hits)
                if guide_click_xy is None:
                    _popup_log(runtime, "引导文字与按钮位置未能同时确认，跳过操作。")
                    prior = traces.get("guide_confirm")
                    if prior:
                        prior.fail(runtime, "guide_unverified", curr)
                    return False, curr
            if kind in ("phone_menu", "quick_food_panel"):
                kind = _fishing_menu_kind(hits)
            if kind is None:
                if detect_guide_confirm_popup(curr) is None:
                    break
                if _unknown_overlay_unsafe([_overlay_label(t) for t in texts]):
                    _popup_log(runtime, "检测到不安全选项，跳过点击。")
                else:
                    _popup_log(runtime, "未识别到安全的确认按钮文字或标题，跳过点击。")
                    prior = traces.get("guide_confirm")
                    trace = prior or _PopupTrace("guide_confirm", curr)
                    trace.fail(runtime, "ocr_unconfirmed", curr if prior else None)
                return False, curr

        if kind in ("phone_menu", "quick_food_panel"):
            closed, curr = _dismiss_fishing_menu(runtime, kind, curr)
            return dismissed_any or closed, curr

        if kind in ("guide_confirm", "friend_summary"):
            is_summary = kind == "friend_summary"
            target_xy = visual_close_xy if is_summary else guide_click_xy
            if target_xy is None or runtime.stopped:
                return False, curr
            trace = traces.setdefault(kind, _PopupTrace(kind, curr))
            attempt = trace.attempt
            if attempt >= 3:
                trace.fail(runtime, "steps_exhausted", curr)
                return False, curr
            source = "verified_x" if is_summary else "verified_pill_ocr"
            trace.start(runtime, attempt + 1, min(3, attempt + 1 + steps_left),
                        ("普通点击", "Alt+点击", "Esc")[attempt], target_xy if attempt < 2 else None,
                        source if attempt < 2 else "keyboard")
            delay = 0.55 if is_summary else 0.60
            if attempt < 2:
                sent = runtime.click(*target_xy, post_delay=delay, hold_alt=attempt == 1)
            else:
                sent = runtime.press_key(VK_ESCAPE, post_delay=delay)
            if sent is False or runtime.stopped:
                trace.fail(runtime, "input_failed")
                return False, curr
            # A clear-looking transition is not enough. Observe twice, without sending
            # another input in between, even on the last permitted attempt.
            label = _POPUP_LABELS[kind]
            for check in range(2):
                if check:
                    runtime.sleep(0.20)
                    if runtime.stopped:
                        return False, curr
                curr = runtime.capture()
                if runtime.stopped or _is_map_blocking(runtime, curr):
                    _popup_log(runtime, "任务已停止或进入地图，本轮不再操作。")
                    return False, curr
                visible = _popup_still_visible(runtime, curr, summary=is_summary)
                if runtime.stopped:
                    return False, curr
                if visible:
                    _popup_log(runtime, f"{label}操作已发送，复查弹窗仍存在。")
                    if not steps_left or trace.attempt >= 3:
                        trace.fail(runtime, "popup_still_visible", curr)
                        return False, curr
                    break  # Revalidate text and geometry at the top of the next attempt.
                if _same_popup_layout(trace.before, curr):
                    trace.fail(runtime, "transition_unconfirmed", curr)
                    return False, curr
            if visible:
                dismissed_any = False
                continue
            dismissed_any = True
            traces.pop(kind, None)
            _popup_log(runtime, f"已确认{label}弹窗关闭。", detail=False)
            continue

        # A stacked guide is handled by the full-screen recovery loop, not by a blind click.
        hits = runtime.ocr(roi=FULL_ROI, frame=curr)
        budget = steps_left + 1
        outcome = _dismiss_reward_layers_inner(
            runtime, curr, hits, max_steps=budget, card_policy="strict" if defer_monthly_card_with_skip else "relaxed",
            ignore_cooldown=ignore_cooldown,
        )
        curr = outcome.frame
        if outcome.cleared:
            _popup_log(runtime, "已点击侧边空白处并复核月卡/季卡或物品奖励弹窗。", detail=False)
            return True, curr
        if (
            outcome.clicks > 0
            and outcome.steps_used < budget
            and not outcome.unsafe_or_stopped
            and outcome.handoff_kind in ("guide_confirm", "friend_summary", "phone_menu", "quick_food_panel")
        ):
            dismissed_any = True
            steps_left = budget - outcome.steps_used
            continue
        return False, curr
    return (dismissed_any, curr)


_OVERLAY_SKIP_BUTTONS = frozenset(("跳过", "skip"))
# For click-to-dismiss overlays, use the OCR prompt itself as the click target rather
# than guessing an unrelated blank coordinate.
_UNKNOWN_OVERLAY_DISMISS_PROMPTS = frozenset(("点击空白处关闭",))
_UNKNOWN_OVERLAY_ACTIONS = _OVERLAY_SKIP_BUTTONS | _UNKNOWN_OVERLAY_DISMISS_PROMPTS | {
    "继续", "下一个", "下一步", "continue", "next",
}
_UNKNOWN_OVERLAY_FORBIDDEN = GUIDE_CONFIRM_FORBID_KEYWORDS + (
    "付款", "付费", "抽卡", "抽奖", "兑换", "使用道具", "丢弃", "出售", "注销", "登出",
)
_UNKNOWN_OVERLAY_ENGLISH_FORBIDDEN_RE = re.compile(
    r"\b(?:cancel|discard|delete|sell|redeem|consume|destroy|spend|gacha)\b"
)


def _overlay_label(text: str) -> str:
    """Fold OCR gaps in a whole Skip label without joining other English words."""
    label = normalize_english_ocr_text(normalize_zh_ocr(text))
    compact = label.replace(" ", "")
    return compact if compact in _OVERLAY_SKIP_BUTTONS else label


def _unknown_overlay_unsafe(labels: Sequence[str]) -> bool:
    joined = " ".join(labels)
    compact = joined.replace(" ", "")
    return bool(
        any(word in compact for word in _UNKNOWN_OVERLAY_FORBIDDEN)
        or _ENGLISH_OVERLAY_FORBID_RE.search(joined)
        or _UNKNOWN_OVERLAY_ENGLISH_FORBIDDEN_RE.search(joined)
    )


def _unknown_overlay_button_xy(
    hits: Sequence[OCRHit], labels: Sequence[str], allowed: frozenset[str],
) -> tuple[int, int] | None:
    """Choose a single bounded button or dismiss prompt, never a substring in surrounding text."""
    candidates: set[tuple[int, int]] = set()
    for hit, label in zip(hits, labels):
        if label not in allowed or hit.score < 0.70:
            continue
        x, y, w, h = hit.box
        if 0 <= x < x + w <= 1280 and 380 <= y < y + h <= 720 and w <= 240 and h <= 80:
            candidates.add((x + w // 2, y + h // 2))
    return next(iter(candidates)) if len(candidates) == 1 else None


def _card_titles(hits: Sequence[OCRHit], compact: Sequence[str]) -> set[str]:
    x, y, w, h = BLOCKING_MODAL_ROI
    return {
        re.sub(r"^loomix?co", "", label) for hit, label in zip(hits, compact)
        if hit.score >= 0.70 and x <= hit.center[0] < x + w and y <= hit.center[1] < y + h
    }


def _has_zh_daily_card_title(titles: set[str], *, allow_generic: bool = True) -> bool:
    allowed = _DAILY_CARD_TITLES if allow_generic else _NAMED_DAILY_CARD_TITLES
    if titles.intersection(allowed):
        return True
    if any(re.sub(r"loomix?co", "", t) in _COMBINED_DAILY_CARD_TITLES for t in titles):
        return True
    return any(pair <= titles for pair in _SPLIT_DAILY_CARD_TITLE_PAIRS)


def _can_claim_daily_card(hits: Sequence[OCRHit], labels: Sequence[str]) -> bool:
    compact = [label.replace(" ", "") for label in labels]
    titles = _card_titles(hits, compact)
    titled = _has_zh_daily_card_title(titles, allow_generic=True)
    # Only a time-left notice on a verified card can be ignored, never a renewal action.
    checked = [
        label for label, key in zip(labels, compact)
        if not (titled and re.fullmatch(r"(?:有效期|当前)?剩余[0-9]+天可?(?:前往)?续费", key))
    ]
    if _unknown_overlay_unsafe(checked):
        return False
    renewal_hint = len(checked) != len(labels)
    english = " ".join(labels)
    if _PASS_VI_FORBIDDEN.search(english):
        return False
    english_card = _is_english_daily_pass_text(english)
    prompts = [
        hit for hit, label, key in zip(hits, labels, compact)
        if key in _DAILY_CARD_PROMPTS or (english_card and _ENGLISH_OVERLAY_PROMPT_RE.fullmatch(label))
    ]
    if prompts:
        return _valid_claim_prompt(prompts)
    if titled and not renewal_hint:
        return True
    folded = [_fold_vi(label) for label in labels]
    vi_prompts = [hit for hit, text in zip(hits, folded) if _is_vi_claim_prompt(text)]
    return _valid_claim_prompt(vi_prompts) and _has_vi_pass_title(hits, folded)


def _valid_claim_prompt(prompts: Sequence[OCRHit]) -> bool:
    if len(prompts) != 1:
        return False
    hit = prompts[0]
    x, y, w, h = BLOCKING_PROMPT_ROI
    bx, by, bw, bh = hit.box
    return (
        hit.score >= 0.70 and 0 < bw <= w and 0 < bh <= 80
        and 0 <= bx < bx + bw <= 1280 and 0 <= by < by + bh <= 720
        and x <= hit.center[0] < x + w and y <= hit.center[1] < y + h
    )


def _has_reward_item_detail(
    hits: Sequence[OCRHit],
    *,
    roi: tuple[int, int, int, int] = _ITEM_OWNED_ROI,
) -> bool:
    """Only meaningful after a reward click. Never classify an inventory by 持有 alone."""
    x, y, w, h = roi
    return any(
        re.fullmatch(r"持有[:：]?[0-9,，]*", "".join(hit.text.split()))
        and hit.score >= 0.70
        and x <= hit.center[0] < x + w and y <= hit.center[1] < y + h
        for hit in hits
    )


def is_reward_blocking_overlay(texts: Iterable[str]) -> bool:
    """Return True when OCR texts match a daily card or item-reward popup."""
    return _matches_blocking_overlay_texts(texts) in ("monthly_card", "reward_overlay")


@dataclass(frozen=True)
class _RewardDismissOutcome:
    cleared: bool
    frame: Frame
    clicks: int
    steps_used: int
    handoff_kind: str | None = None
    handoff_xy: tuple[int, int] | None = None
    unsafe_or_stopped: bool = False


def _fold_vi(label: str) -> str:
    # Check purchase actions before folding: "mua" (buy) and "mùa" (season) become identical.
    return "".join(c for c in unicodedata.normalize("NFD", label) if not unicodedata.combining(c)).replace("đ", "d")


def _is_vi_claim_prompt(text: str) -> bool:
    # Allow one missing vowel per word without accepting a different action or word order.
    words = text.split()
    if len(words) != len(_PASS_VI_PROMPT):
        return False
    for word, expected in zip(words, _PASS_VI_PROMPT):
        if word != expected and not any(
            word == expected[:i] + expected[i + 1:] for i, c in enumerate(expected) if c in "aeiouy"
        ):
            return False
    return True


def _has_vi_pass_title(hits: Sequence[OCRHit], labels: Sequence[str]) -> bool:
    x, y, w, h = BLOCKING_MODAL_ROI
    for hit, label in zip(hits, labels):
        cx, cy = hit.center
        if hit.score < 0.70 or not (x <= cx < x + w and y <= cy < y + h):
            continue
        if _PASS_VI_TITLE.fullmatch(label):
            return True
        if not label.startswith(("phuc ", "qua ")):
            continue
        # The cards sit side by side. Join only adjacent, right-aligned lines on the same card.
        right = hit.box[0] + hit.box[2]
        tolerance = min(45, 2 * hit.box[3])
        if any(
            other.score >= 0.70 and 0 < other.center[1] - cy <= tolerance
            and abs(other.box[0] + other.box[2] - right) <= tolerance
            and _PASS_VI_TITLE.fullmatch(f"{label} {line}")
            for other, line in zip(hits, labels)
        ):
            return True
    return False


def _can_claim_named_pass(hits: Sequence[OCRHit], labels: Sequence[str]) -> bool:
    """Only a named pass can interrupt auto-eating. A generic claim prompt is insufficient."""
    compact = [label.replace(" ", "") for label in labels]
    titles = _card_titles(hits, compact)
    if _has_zh_daily_card_title(titles, allow_generic=False):
        traditional = any(
            any(token in h.text for token in ("種星月卡", "季卡每日贈禮", "每日贈禮"))
            for h in hits
        )
        if traditional and not any(key in _DAILY_CARD_PROMPTS for key in compact):
            return False
        return _can_claim_daily_card(hits, labels)
    if _unknown_overlay_unsafe(labels):
        return False
    if (
        titles & _PASS_EN_TITLES
        or ("planetnurturingpass" in titles and titles & {"dailyreward", "dailyrewards"})
        or ("seasonpass" in titles and titles & {"dailygift", "dailyreward", "dailyrewards"})
    ):
        return _valid_claim_prompt([hit for hit, label in zip(hits, labels) if _PASS_EN_PROMPT.fullmatch(label)])
    folded = [_fold_vi(label) for label in labels]
    prompts = [hit for hit, text in zip(hits, folded) if _is_vi_claim_prompt(text)]
    return _valid_claim_prompt(prompts) and _has_vi_pass_title(hits, folded)


def _dismiss_reward_layers_inner(
    runtime: RuntimeProtocol, frame: Frame, hits: Sequence[OCRHit], *,
    max_steps: int = 6, card_policy: Literal["strict", "relaxed", "named"] = "strict",
    is_blocked: Callable[[Frame], bool] | None = None,
    ignore_cooldown: bool = False,
    extra_unsafe_fn: Callable[[Sequence[str]], bool] | None = None,
) -> _RewardDismissOutcome:
    """Recheck each click. Full-screen recovery also requires the HUD to return."""
    attempts: Counter[str] = Counter()
    raw_hscale = getattr(runtime, "capture_horizontal_scale", 1.0)
    owned_roi = (
        panel_roi(_ITEM_OWNED_ROI, float(raw_hscale))
        if isinstance(raw_hscale, (int, float))
        else _ITEM_OWNED_ROI
    )
    settled_after_click = False
    trace: _PopupTrace | None = None
    for step in range(max_steps + 1):
        if runtime.stopped:
            return _RewardDismissOutcome(False, frame, sum(attempts.values()), step, unsafe_or_stopped=True)
        texts = [hit.text for hit in hits]
        if card_policy == "named":
            texts = [text.translate(_PASS_TRADITIONAL) for text in texts]
        labels = [_overlay_label(text) for text in texts]
        kind = _classify_blocking_overlay_hits(hits, texts)
        unsafe = _unknown_overlay_unsafe(labels) or (extra_unsafe_fn is not None and extra_unsafe_fn(texts))
        if card_policy == "named":
            if _PASS_VI_FORBIDDEN.search(" ".join(labels)):
                return _RewardDismissOutcome(False, frame, sum(attempts.values()), step, unsafe_or_stopped=True)
            if kind in (None, "monthly_card") and _can_claim_named_pass(hits, labels):
                kind = "monthly_card"
            elif not attempts or kind == "monthly_card":
                return _RewardDismissOutcome(False, frame, sum(attempts.values()), step)
        has_detail = bool(attempts) and _has_reward_item_detail(hits, roi=owned_roi)
        if detect_friend_summary_popup(frame) is not None or _has_summary_text(texts):
            return _RewardDismissOutcome(
                False, frame, sum(attempts.values()), step, handoff_kind="friend_summary", unsafe_or_stopped=unsafe,
            )
        if trace is not None:
            observed = "item_detail" if has_detail else kind
            _popup_log(runtime, f"{_POPUP_LABELS[trace.kind]}操作已发送，复查结果：{observed or '未识别到已知弹窗'}。")
        if _OVERLAY_SKIP_BUTTONS.intersection(labels):
            handoff_xy = (
                _unknown_overlay_button_xy(hits, labels, _OVERLAY_SKIP_BUTTONS)
                if is_blocked is not None and attempts and not unsafe and not has_detail
                else None
            )
            return _RewardDismissOutcome(
                False, frame, sum(attempts.values()), step,
                handoff_kind="skip_overlay", handoff_xy=handoff_xy, unsafe_or_stopped=unsafe,
            )
        if has_detail:
            if unsafe or kind not in (None, "monthly_card", "reward_overlay"):
                return _RewardDismissOutcome(
                    False, frame, sum(attempts.values()), step,
                    handoff_kind=None if unsafe else kind, unsafe_or_stopped=unsafe,
                )
            kind = "item_detail"
        elif kind == "monthly_card":
            if card_policy != "named" and (card_policy == "strict" or unsafe) and not _can_claim_daily_card(hits, labels):
                return _RewardDismissOutcome(False, frame, sum(attempts.values()), step, unsafe_or_stopped=unsafe)
        elif unsafe:
            return _RewardDismissOutcome(False, frame, sum(attempts.values()), step, unsafe_or_stopped=True)
        elif kind != "reward_overlay":
            if is_blocked is not None and attempts and not hits and not settled_after_click and step < max_steps:
                settled_after_click = True
                runtime.sleep(0.45)
                if runtime.stopped:
                    return _RewardDismissOutcome(False, frame, sum(attempts.values()), step + 1, unsafe_or_stopped=True)
                frame = runtime.capture()
                if runtime.stopped or _is_map_blocking(runtime, frame):
                    return _RewardDismissOutcome(False, frame, sum(attempts.values()), step + 1, unsafe_or_stopped=True)
                if not is_blocked(frame):
                    return _RewardDismissOutcome(True, frame, sum(attempts.values()), step + 1)
                hits = runtime.ocr(roi=FULL_ROI, frame=frame)
                continue
            cleared = is_blocked is None and bool(attempts) and kind is None
            handoff_xy = (
                _unknown_overlay_button_xy(hits, labels, _UNKNOWN_OVERLAY_ACTIONS)
                if is_blocked is not None and attempts and kind is None
                else None
            )
            return _RewardDismissOutcome(
                cleared, frame, sum(attempts.values()), step,
                handoff_kind=kind, handoff_xy=handoff_xy,
            )
        limit = _ITEM_DETAIL_MAX_CLICKS if kind == "item_detail" else _DAILY_CARD_MAX_CLICKS
        if step >= max_steps or attempts[kind] >= limit:
            if trace is not None and not unsafe:
                trace.fail(runtime, "popup_still_visible" if trace.kind == kind else "steps_exhausted", frame)
            return _RewardDismissOutcome(False, frame, sum(attempts.values()), step)
        if kind == "item_detail":
            runtime.log("领奖后检测到「持有」，点击侧边空白关闭物品详情。", detail=True)
        delay = 0.45 if is_blocked is not None else 0.75
        hold_alt = is_blocked is not None or kind == "item_detail" or attempts[kind] > 0
        if trace is None or trace.kind != kind:
            trace = _PopupTrace(kind, frame)
        if not ignore_cooldown and _popup_cooling(runtime, kind):
            return _RewardDismissOutcome(False, frame, sum(attempts.values()), step, unsafe_or_stopped=True)
        trace.start(runtime, attempts[kind] + 1, limit, "Alt+点击" if hold_alt else "普通点击",
                    REWARD_BLANK_POINT, "reward_blank")
        clicked = runtime.click(
            *REWARD_BLANK_POINT, post_delay=0.50 if kind == "item_detail" else delay, hold_alt=hold_alt,
        )
        if not clicked or runtime.stopped:
            trace.fail(runtime, "input_failed")
            return _RewardDismissOutcome(False, frame, sum(attempts.values()), step, unsafe_or_stopped=runtime.stopped)
        attempts[kind] += 1
        settled_after_click = False
        frame = runtime.capture()
        if runtime.stopped or _is_map_blocking(runtime, frame):
            return _RewardDismissOutcome(False, frame, sum(attempts.values()), step + 1, unsafe_or_stopped=True)
        if is_blocked is not None and not is_blocked(frame):
            return _RewardDismissOutcome(True, frame, sum(attempts.values()), step + 1)
        hits = runtime.ocr(roi=FULL_ROI, frame=frame)
    return _RewardDismissOutcome(False, frame, sum(attempts.values()), max_steps)


def dismiss_reward_layers(
    runtime: RuntimeProtocol, frame: Frame, hits: Sequence[OCRHit], *,
    max_steps: int = 6, strict_card: bool = True,
    is_blocked: Callable[[Frame], bool] | None = None,
) -> tuple[bool, Frame]:
    """Recheck each click. Full-screen recovery also requires the HUD to return."""
    outcome = _dismiss_reward_layers_inner(
        runtime, frame, hits, max_steps=max_steps, card_policy="strict" if strict_card else "relaxed",
        is_blocked=is_blocked,
    )
    return outcome.cleared, outcome.frame


def dismiss_line_loss_reward(runtime: RuntimeProtocol, frame: Frame) -> tuple[bool, Frame]:
    """Last-chance OCR only: never use generic acknowledgement or blank prompts here."""
    if runtime.stopped or _is_map_blocking(runtime, frame) or detect_friend_summary_popup(frame) is not None:
        return False, frame
    hits = runtime.ocr(roi=FULL_ROI, frame=frame)
    labels = [_overlay_label(hit.text) for hit in hits]
    kind = _classify_blocking_overlay_hits(hits)
    if kind == "reward_overlay":
        if not any(hit.score >= 0.70 and label in ("获得物品", "恭喜获得", *_ENGLISH_REWARD_TITLES)
                   for hit, label in zip(hits, labels)):
            return False, frame
    elif kind != "monthly_card":
        return False, frame
    outcome = _dismiss_reward_layers_inner(runtime, frame, hits, card_policy="strict", ignore_cooldown=True)
    return outcome.cleared, outcome.frame


def recover_pre_eat_daily_card(runtime: RuntimeProtocol, frame: Frame) -> bool:
    """Only initiate reward recovery from a confirmed daily card at the eating timeout."""
    if runtime.stopped or _is_map_blocking(runtime, frame):
        return False
    hits = runtime.ocr(roi=FULL_ROI, frame=frame)
    return _dismiss_reward_layers_inner(runtime, frame, hits, card_policy="named").cleared


def try_dismiss_daily_reward_popup(
    runtime: RuntimeProtocol, frame: Frame, hits: Sequence[OCRHit],
) -> Literal["cleared", "blocked", "fallback"]:
    """Attempt blank-click daily reward dismissal without blocking legacy fallbacks on unclicked screens."""
    if _classify_blocking_overlay_hits(hits) not in ("monthly_card", "reward_overlay"):
        return "fallback"
    outcome = _dismiss_reward_layers_inner(runtime, frame, hits)
    if outcome.cleared:
        return "cleared"
    if outcome.clicks > 0 or outcome.unsafe_or_stopped:
        return "blocked"
    return "fallback"


def _hit_center_in_roi(hit: OCRHit, roi: tuple[int, int, int, int]) -> bool:
    x, y, w, h = roi
    return x <= hit.center[0] < x + w and y <= hit.center[1] < y + h


def dismiss_startup_reward_popup(
    runtime: RuntimeProtocol,
    frame: Frame,
    *,
    clicked_enter: bool,
    max_steps: int = 6,
) -> tuple[Literal["cleared", "blocked", "none"], Frame]:
    """Safely claim/dismiss daily pass (monthly/season card) and reward layers during game startup.

    Returns:
        - `"cleared"`: a verified daily pass, stacked guide over a card, or item-reward popup was dismissed.
        - `"blocked"`: unsafe startup/purchase/exit screen detected, or a daily pass failed/cooling; callers
          must NOT fall through to generic continue/skip clicking.
        - `"none"`: no daily pass / reward popup and no unsafe screen detected.
    """
    if runtime.stopped or _is_map_blocking(runtime, frame) or detect_friend_summary_popup(frame) is not None:
        return "blocked", frame
    hits = list(runtime.ocr(roi=FULL_ROI, frame=frame))
    if not hits or runtime.stopped:
        return "none", frame
    texts = [hit.text for hit in hits]
    labels = [_overlay_label(text) for text in texts]
    if (
        has_startup_unsafe_overlay_text(texts)
        or _has_summary_text(texts)
        or _PASS_VI_FORBIDDEN.search(" ".join(labels))
    ):
        return "blocked", frame
    kind = _classify_blocking_overlay_hits(hits, texts)
    # Full-frame OCR can occasionally drop the small 17px bottom claim prompt; supplement from
    # BLOCKING_PROMPT_ROI only when a card title is already present and the prompt ROI is empty.
    if kind == "monthly_card" and not any(_hit_center_in_roi(hit, BLOCKING_PROMPT_ROI) for hit in hits):
        extra_prompt_hits = [
            hit for hit in runtime.ocr(roi=BLOCKING_PROMPT_ROI, frame=frame)
            if _hit_center_in_roi(hit, BLOCKING_PROMPT_ROI)
        ]
        if extra_prompt_hits:
            hits.extend(extra_prompt_hits)
            texts = [hit.text for hit in hits]
            labels = [_overlay_label(text) for text in texts]
            if has_startup_unsafe_overlay_text(texts) or _PASS_VI_FORBIDDEN.search(" ".join(labels)):
                return "blocked", frame
            kind = _classify_blocking_overlay_hits(hits, texts)

    if clicked_enter:
        if kind not in ("monthly_card", "reward_overlay"):
            return ("blocked" if _unknown_overlay_unsafe(labels) else "none"), frame
        card_policy: Literal["strict", "named"] = "strict"
    else:
        translated = [text.translate(_PASS_TRADITIONAL) for text in texts]
        translated_labels = [_overlay_label(text) for text in translated]
        if kind not in (None, "monthly_card") or not _can_claim_named_pass(hits, translated_labels):
            return ("blocked" if _unknown_overlay_unsafe(labels) else "none"), frame
        card_policy = "named"

    outcome = _dismiss_reward_layers_inner(
        runtime,
        frame,
        hits,
        max_steps=max_steps,
        card_policy=card_policy,
        extra_unsafe_fn=has_startup_unsafe_overlay_text,
    )
    if outcome.cleared:
        _popup_log(runtime, "启动阶段已自动处理月卡/季卡或物品奖励弹窗。", detail=False)
        return "cleared", outcome.frame
    if (
        clicked_enter
        and outcome.handoff_kind == "skip_overlay"
        and outcome.clicks == 0
        and not runtime.stopped
        and (not _unknown_overlay_unsafe(labels) or _can_claim_daily_card(hits, labels))
    ):
        skip_xy = _unknown_overlay_button_xy(hits, labels, _OVERLAY_SKIP_BUTTONS)
        if skip_xy is not None and runtime.click(*skip_xy, post_delay=0.6, hold_alt=False):
            _popup_log(runtime, "启动阶段检测到月卡/季卡叠加引导，已先点击跳过。", detail=False)
            return "cleared", runtime.capture()
    if outcome.clicks > 0 or outcome.unsafe_or_stopped or kind == "monthly_card":
        return "blocked", outcome.frame
    return "none", outcome.frame


def recover_unknown_fishing_overlay(
    runtime: Runtime,
    frame: Frame,
    *,
    is_blocked: Callable[[Frame], bool],
) -> bool:
    """Recheck the HUD after at most five OCR rounds; never click without a safe label."""
    step = 0
    while step < 5:
        if runtime.stopped:
            return False
        if not is_blocked(frame):
            return True
        xy = None
        if detect_friend_summary_popup(frame) is not None:
            return False  # Only the validated X handler may interact with the summary.
        if not is_map_overlay_frame(frame):
            hits = runtime.ocr(roi=FULL_ROI, frame=frame)
            labels = [_overlay_label(hit.text) for hit in hits]
            kind = _classify_blocking_overlay_hits(hits)
            unsafe = _unknown_overlay_unsafe(labels)
            if _has_summary_text(hit.text for hit in hits):
                return False
            if kind == "monthly_card" and _OVERLAY_SKIP_BUTTONS.intersection(labels):
                # Only the guide can be skipped while it still obscures the card.
                if not unsafe or _can_claim_daily_card(hits, labels):
                    xy = _unknown_overlay_button_xy(hits, labels, _OVERLAY_SKIP_BUTTONS)
            elif kind == "monthly_card" or (
                kind == "reward_overlay" and any(
                    title in labels for title in ("获得物品", "恭喜获得", *_ENGLISH_REWARD_TITLES)
                )
            ):
                outcome = _dismiss_reward_layers_inner(
                    runtime, frame, hits, max_steps=5 - step, is_blocked=is_blocked,
                )
                if outcome.cleared:
                    return True
                if outcome.unsafe_or_stopped or outcome.handoff_xy is None or step + outcome.steps_used >= 5:
                    return False
                step += outcome.steps_used
                frame = outcome.frame
                xy = outcome.handoff_xy
            elif not unsafe:
                xy = _unknown_overlay_button_xy(hits, labels, _UNKNOWN_OVERLAY_ACTIONS)
        if runtime.stopped:
            return False
        if xy is None or not runtime.click(*xy, post_delay=0.45, hold_alt=True):
            runtime.sleep(0.45)
        if runtime.stopped:
            return False
        frame = runtime.capture()
        step += 1
    return not runtime.stopped and not is_blocked(frame)
