"""Network disconnect / fluctuation modal detection and bounded auto-reconnect recovery.

Detects the in-game centered network error dialog (e.g. ``提示 / 网络异常，请重新登录(2001/4)``
with ``退出游戏`` on the left and ``重新连接`` on the right), retries clicking ONLY the safe
reconnect button to re-enter the 3D world, and fails cleanly when:
- auto-reconnect is disabled in settings,
- disconnects exceed ``max_retries`` within a short sliding window,
- re-entering the playable main world exceeds ``max_wait_seconds``, or
- manual account login / CAPTCHA intervention is required.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.client_config import node_action_params
from obsyc.agent.game_view import clamp_hs, horizontal_scale_of, ocr_roi, panel_x
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.shared.world_hud import shows_world
from obsyc.agent.task_control import task_time
from obsyc.agent.zh_text import normalize_zh_ocr

if TYPE_CHECKING:
    from obsyc.agent.daily.runtime import OCRHit
    from obsyc.agent.protocols import FishingVisionProtocol


class _NodeDataContext(Protocol):
    def get_node_data(self, name: str) -> Any: ...


class _Releasable(Protocol):
    def release(self) -> object: ...


class _NetworkRuntime(Protocol):
    @property
    def stopped(self) -> bool: ...
    @property
    def capture_vertical_scale(self) -> float: ...
    def capture(self) -> Frame: ...
    def ocr(
        self,
        *,
        roi: Sequence[int],
        frame: Frame | None = None,
    ) -> Sequence[OCRHit]: ...
    def find_text(
        self,
        patterns: str | Iterable[str],
        *,
        roi: Sequence[int],
        frame: Frame | None = None,
    ) -> OCRHit | None: ...
    def click(
        self,
        x: int,
        y: int,
        *,
        post_delay: float = 0.45,
        hold_alt: bool = False,
    ) -> bool: ...
    def sleep(self, seconds: float) -> None: ...
    def log(self, text: str, *, detail: bool = False) -> None: ...
    def diagnostic(
        self,
        category: str,
        reason: str,
        image: Frame | None = None,
        details: dict[str, Any] | None = None,
    ) -> object: ...


NETWORK_RECONNECT_NODE = "Obsyc_NetworkReconnect"
DEFAULT_RECONNECT_ENABLED = True
DEFAULT_RECONNECT_MAX_RETRIES = 3
DEFAULT_RECONNECT_MAX_WAIT_SECONDS = 90.0
DEFAULT_RECONNECT_WINDOW_SECONDS = 600.0

NETWORK_MODAL_ROI = (340, 160, 600, 360)
TITLE_BTN_ROI = (480, 545, 320, 95)
CENTER_DIALOG_ROI = (320, 180, 640, 380)
LOGIN_TOAST_ROI = (380, 70, 520, 140)
POPUP_DISMISS_ROI = (300, 520, 680, 200)
RIGHT_RECONNECT_FALLBACK_XY = (752, 454)

NETWORK_DISCONNECT_TEXT_KEYWORDS = (
    "网络异常",
    "网络波动",
    "网络连接异常",
    "网络连接失败",
    "网络连接中断",
    "网络连接已断开",
    "网络断开",
    "网络中断",
    "网络错误",
    "连接异常",
    "连接已断开",
    "连接断开",
    "连接中断",
    "连接超时",
    "连接失败",
    "与服务器断开",
    "服务器连接失败",
    "服务器断开",
    "请重新登录",
    "重新登录(",
    "请检查网络",
)
NETWORK_EXPLICIT_RECONNECT_BUTTON_KEYWORDS = (
    "重新连接",
    "重连",
)
NETWORK_GENERIC_RECONNECT_BUTTON_KEYWORDS = (
    "重新登录",
    "重试",
)
NETWORK_CONFIRM_FALLBACK_KEYWORDS = ("确定", "确认")
PAYMENT_KEYWORDS = (
    "购买",
    "充值",
    "支付",
    "续费",
    "付款",
)
NETWORK_BUTTON_FORBID_KEYWORDS = (
    "退出游戏",
    "退出",
    "离开",
    "关闭游戏",
    "取消",
    *PAYMENT_KEYWORDS,
)
PURE_EXIT_MODAL_KEYWORDS = ("确定退出游戏", "确认退出游戏", "是否退出游戏", "是否确认退出")

TITLE_START_KEYWORDS = ("开始游戏",)
TITLE_ENTER_KEYWORDS = ("进入游戏", "点击进入")
MANUAL_LOGIN_KEYWORDS = ("验证码", "密码登录", "扫码登录")
UPDATE_OR_RESTART_KEYWORDS = (
    "重新启动",
    "重启游戏",
    "需要重启",
    "请重启",
    "发现新版本",
    "资源更新",
    "需要更新",
    "下载更新",
    "更新资源",
)
CONTINUE_POPUP_KEYWORDS = (
    "点击任意处领取奖励",
    "点击任意位置领取奖励",
    "点击任意区域领取奖励",
    "点击空白处领取奖励",
    "点击屏幕领取奖励",
    "点击任意处领取",
    "点击空白处领取",
    "点击屏幕领取",
    "点击屏幕继续",
    "点击空白处继续",
    "点击任意位置继续",
    "点击任意处继续",
    "点击继续",
    "跳过",
)


@dataclass(frozen=True)
class NetworkReconnectConfig:
    enabled: bool = DEFAULT_RECONNECT_ENABLED
    max_retries: int = DEFAULT_RECONNECT_MAX_RETRIES
    max_wait_seconds: float = DEFAULT_RECONNECT_MAX_WAIT_SECONDS
    window_seconds: float = DEFAULT_RECONNECT_WINDOW_SECONDS


@dataclass(frozen=True)
class NetworkModalMatch:
    kind: str
    click_xy: tuple[int, int]
    text: str


type NetworkFatalReason = Literal[
    "disabled",
    "too_many_disconnects",
    "reconnect_timeout",
    "manual_login_required",
]


@dataclass(frozen=True)
class NetworkOk:
    frame: Frame


@dataclass(frozen=True)
class NetworkRecovered:
    frame: Frame
    retries_in_window: int


@dataclass(frozen=True)
class NetworkFatal:
    reason: NetworkFatalReason
    message: str
    frame: Frame


@dataclass(frozen=True)
class NetworkStopped:
    frame: Frame


@dataclass(frozen=True)
class NetworkHandback:
    frame: Frame


type NetworkRecoveryOutcome = NetworkOk | NetworkRecovered | NetworkFatal | NetworkStopped
type StartupNetworkRecoveryOutcome = NetworkRecoveryOutcome | NetworkHandback


def _coerce_bool(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _coerce_int(value, default: int, *, low: int, high: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(str(value).strip()) if isinstance(value, str) else int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if parsed <= 0:
        return default
    return max(low, min(high, parsed))


def _coerce_float(value, default: float, *, low: float, high: float) -> float:
    if isinstance(value, bool):
        return default
    try:
        parsed = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(parsed) or parsed <= 0:
        return default
    return max(low, min(high, parsed))


def load_network_reconnect_config(
    context: _NodeDataContext | None = None,
    params: Mapping[str, object] | None = None,
) -> NetworkReconnectConfig:
    """Load global network-reconnect policy from ``Obsyc_NetworkReconnect`` with optional overrides."""
    raw: dict[str, object] = {}
    if context is not None:
        try:
            raw.update(node_action_params(context, NETWORK_RECONNECT_NODE))
        except Exception:
            pass
    if isinstance(params, Mapping):
        if "network_reconnect_enabled" in params:
            raw["enabled"] = params["network_reconnect_enabled"]
        if "network_reconnect_max_retries" in params:
            raw["max_retries"] = params["network_reconnect_max_retries"]
        if "network_reconnect_max_wait_seconds" in params:
            raw["max_wait_seconds"] = params["network_reconnect_max_wait_seconds"]
        if "network_reconnect_window_seconds" in params:
            raw["window_seconds"] = params["network_reconnect_window_seconds"]

    enabled = _coerce_bool(raw.get("enabled"), DEFAULT_RECONNECT_ENABLED)
    max_retries = _coerce_int(raw.get("max_retries"), DEFAULT_RECONNECT_MAX_RETRIES, low=1, high=20)
    max_wait_seconds = _coerce_float(
        raw.get("max_wait_seconds"),
        DEFAULT_RECONNECT_MAX_WAIT_SECONDS,
        low=10.0,
        high=600.0,
    )
    window_seconds = _coerce_float(
        raw.get("window_seconds"),
        DEFAULT_RECONNECT_WINDOW_SECONDS,
        low=30.0,
        high=3600.0,
    )
    return NetworkReconnectConfig(
        enabled=enabled,
        max_retries=max_retries,
        max_wait_seconds=max_wait_seconds,
        window_seconds=window_seconds,
    )


def network_reconnect_override_from_mxu_config(config: dict[str, object] | None) -> dict[str, object]:
    """Resolve ``Obsyc_NetworkReconnect`` custom_action_param from saved MXU ``globalOptionValues``."""
    raw_global = (config or {}).get("globalOptionValues")
    global_vals = raw_global if isinstance(raw_global, dict) else {}
    switch_val = global_vals.get("NetworkReconnect")
    enabled = DEFAULT_RECONNECT_ENABLED
    if isinstance(switch_val, dict):
        if "value" in switch_val:
            enabled = _coerce_bool(switch_val.get("value"), DEFAULT_RECONNECT_ENABLED)
        elif "caseName" in switch_val:
            enabled = str(switch_val.get("caseName") or "").strip().lower() in {"yes", "y", "true", "1"}

    limits_val = global_vals.get("NetworkReconnectLimits")
    values = limits_val.get("values") if isinstance(limits_val, dict) else {}
    if not isinstance(values, dict):
        values = {}
    max_retries = _coerce_int(values.get("max_retries"), DEFAULT_RECONNECT_MAX_RETRIES, low=1, high=20)
    max_wait_seconds = int(
        round(
            _coerce_float(
                values.get("max_wait_seconds"),
                DEFAULT_RECONNECT_MAX_WAIT_SECONDS,
                low=10.0,
                high=600.0,
            )
        )
    )
    return {
        "enabled": enabled,
        "max_retries": max_retries,
        "max_wait_seconds": max_wait_seconds,
    }


def _clamp_vscale(vertical_scale: float) -> float:
    if isinstance(vertical_scale, bool):
        return 1.0
    try:
        value = float(vertical_scale)
    except (TypeError, ValueError):
        return 1.0
    if math.isfinite(value) and value > 0:
        return max(0.65, min(1.35, value))
    return 1.0


def _clamp_hscale(horizontal_scale: float) -> float:
    if isinstance(horizontal_scale, bool):
        return 1.0
    try:
        value = float(horizontal_scale)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(value) or value <= 0:
        return 1.0
    return clamp_hs(value)


def _runtime_horizontal_scale(runtime: object) -> float:
    raw = getattr(runtime, "capture_horizontal_scale", None)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return _clamp_hscale(raw)
    return _clamp_hscale(horizontal_scale_of(runtime))


def _scale_x_center(x: float, hscale: float) -> float:
    return 640.0 + (x - 640.0) * hscale


def _scale_y_center(y: float, vscale: float) -> float:
    return 360.0 + (y - 360.0) * vscale


def _crop_modal_band(
    bgr: Frame,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    vscale: float = 1.0,
    hscale: float = 1.0,
    step: int = 2,
) -> Frame:
    fh, fw = bgr.shape[:2]
    sx = fw / 1280.0
    sy = fh / 720.0
    sx1 = _scale_x_center(x1, hscale)
    sx2 = _scale_x_center(x2, hscale)
    sy1 = _scale_y_center(y1, vscale)
    sy2 = _scale_y_center(y2, vscale)
    rx1 = max(0, min(fw - 1, int(round(sx1 * sx))))
    rx2 = max(rx1 + 1, min(fw, int(round(sx2 * sx))))
    ry1 = max(0, min(fh - 1, int(round(sy1 * sy))))
    ry2 = max(ry1 + 1, min(fh, int(round(sy2 * sy))))
    return bgr[ry1:ry2:step, rx1:rx2:step]


def _detect_center_prompt_modal_at_scale(
    bgr: Frame,
    vscale: float,
    hscale: float = 1.0,
) -> bool:
    # 1. Two uniform warm-cream body bands above & below the message line.
    c1 = _crop_modal_band(bgr, 415, 232, 865, 292, vscale=vscale, hscale=hscale, step=3)
    c2 = _crop_modal_band(bgr, 415, 376, 865, 412, vscale=vscale, hscale=hscale, step=3)
    if c1.size == 0 or c2.size == 0:
        return False
    cream_pixels = np.concatenate([c1.reshape(-1, 3), c2.reshape(-1, 3)], axis=0)
    cb = cream_pixels[:, 0].astype(np.int16)
    cg = cream_pixels[:, 1].astype(np.int16)
    cr = cream_pixels[:, 2].astype(np.int16)
    c_max = np.maximum(np.maximum(cb, cg), cr)
    c_min = np.minimum(np.minimum(cb, cg), cr)
    c_sat = np.where(c_max > 0, (c_max - c_min) * 255 / np.maximum(c_max, 1), 0)
    c_gray = (cb + 2 * cg + cr) // 4
    cream_ok = (c_max >= 145) & (c_sat <= 60) & (cr >= cb - 4) & ((cr - cb) <= 55)
    if float(np.mean(cream_ok)) < 0.88:
        return False
    if float(np.std(c_gray)) > 14.0:
        return False
    body_med = float(np.median(c_gray))

    # 2. Dark charcoal header bar flanks (avoiding centered white title text).
    h1 = _crop_modal_band(bgr, 420, 178, 565, 208, vscale=vscale, hscale=hscale, step=2)
    h2 = _crop_modal_band(bgr, 715, 178, 860, 208, vscale=vscale, hscale=hscale, step=2)
    if h1.size == 0 or h2.size == 0:
        return False
    hdr = np.concatenate([h1.reshape(-1, 3), h2.reshape(-1, 3)], axis=0)
    hb = hdr[:, 0].astype(np.int16)
    hg = hdr[:, 1].astype(np.int16)
    hr = hdr[:, 2].astype(np.int16)
    h_max = np.maximum(np.maximum(hb, hg), hr)
    h_min = np.minimum(np.minimum(hb, hg), hr)
    h_sat = np.where(h_max > 0, (h_max - h_min) * 255 / np.maximum(h_max, 1), 0)
    h_gray = (hb + 2 * hg + hr) // 4
    hdr_ok = (h_gray >= 25) & (h_gray <= 135) & (h_sat <= 55)
    if float(np.mean(hdr_ok)) < 0.82:
        return False
    if float(np.std(h_gray)) > 20.0:
        return False
    hdr_med = float(np.median(h_gray))
    if (body_med - hdr_med) < 75.0:
        return False

    # 3. Dark button pill(s) near the bottom of the dialog.
    btn = _crop_modal_band(bgr, 435, 434, 845, 474, vscale=vscale, hscale=hscale, step=2)
    if btn.size == 0:
        return False
    b_gray = (
        btn[:, :, 0].astype(np.int16)
        + 2 * btn[:, :, 1].astype(np.int16)
        + btn[:, :, 2].astype(np.int16)
    ) // 4
    dark_btn_ratio = float(np.mean(b_gray <= min(125.0, body_med - 70.0)))
    return dark_btn_ratio >= 0.30


def detect_center_prompt_modal(
    bgr: Frame,
    *,
    vertical_scale: float | None = None,
    horizontal_scale: float = 1.0,
) -> bool:
    """Fast (<0.3ms) OpenCV detector for the centered dark-header + flat-cream prompt dialog.

    Required because the blurred bottom-right Tab icon behind the modal can still satisfy
    ``is_idle_hud(...)``. Triggers an OCR confirmation pass without ever clicking blindly.
    """
    if bgr.ndim != 3 or bgr.size == 0:
        return False
    fh, fw = bgr.shape[:2]
    if fh < 360 or fw < 640:
        return False
    hscale = _clamp_hscale(horizontal_scale)
    if vertical_scale is not None:
        return _detect_center_prompt_modal_at_scale(bgr, _clamp_vscale(vertical_scale), hscale)
    if _detect_center_prompt_modal_at_scale(bgr, 1.0, hscale):
        return True
    # Only probe 16:10 vertical scale (0.9) when the shared inner cream band looks flat & bright.
    probe = _crop_modal_band(bgr, 430, 250, 850, 290, vscale=1.0, hscale=hscale, step=4)
    if probe.size == 0:
        return False
    p_gray = (
        probe[:, :, 0].astype(np.int16)
        + 2 * probe[:, :, 1].astype(np.int16)
        + probe[:, :, 2].astype(np.int16)
    ) // 4
    if float(np.median(p_gray)) >= 145.0 and float(np.std(p_gray)) <= 14.0:
        return _detect_center_prompt_modal_at_scale(bgr, 0.9, hscale)
    return False


def _has_dark_right_pill(
    bgr: Frame,
    *,
    vertical_scale: float = 1.0,
    horizontal_scale: float = 1.0,
) -> bool:
    if bgr.ndim != 3 or bgr.size == 0:
        return False
    pill = _crop_modal_band(
        bgr,
        655,
        434,
        850,
        474,
        vscale=_clamp_vscale(vertical_scale),
        hscale=_clamp_hscale(horizontal_scale),
        step=2,
    )
    if pill.size == 0:
        return False
    gray = (
        pill[:, :, 0].astype(np.int16)
        + 2 * pill[:, :, 1].astype(np.int16)
        + pill[:, :, 2].astype(np.int16)
    ) // 4
    return float(np.mean(gray <= 125)) >= 0.40


def _valid_hit_center(hit: OCRHit) -> tuple[int, int] | None:
    _, _, bw, bh = hit.box
    return hit.center if bw > 0 and bh > 0 else None


class _AnchoredFindText(Protocol):
    def __call__(
        self,
        patterns: str | Iterable[str],
        *,
        roi: Sequence[int],
        frame: Frame | None = None,
        anchor: str = ...,
    ) -> OCRHit | None: ...


def _find_text_roi(
    runtime: _NetworkRuntime,
    patterns: str | Iterable[str],
    *,
    roi: tuple[int, int, int, int],
    frame: Frame,
    anchor: str,
) -> OCRHit | None:
    """Call `runtime.find_text` with an explicit ROI anchor, tolerating older stubs."""
    find_text = cast(_AnchoredFindText, runtime.find_text)
    try:
        return find_text(patterns, roi=roi, frame=frame, anchor=anchor)
    except TypeError:
        return runtime.find_text(patterns, roi=roi, frame=frame)


def classify_network_disconnect_hits(
    hits: Sequence[OCRHit],
    *,
    frame: Frame | None = None,
    vertical_scale: float = 1.0,
    horizontal_scale: float = 1.0,
) -> NetworkModalMatch | None:
    """Classify OCR hits in ``NETWORK_MODAL_ROI`` and return the safe reconnect click point.

    Strictly refuses to click ``退出游戏`` / ``退出`` / ``离开`` / ``取消`` or pure exit-game modals.
    """
    vscale = _clamp_vscale(vertical_scale)
    hscale = _clamp_hscale(horizontal_scale)
    parsed: list[tuple[str, tuple[int, int] | None]] = []
    for hit in hits:
        text = normalize_zh_ocr(hit.text.strip())
        if not text:
            continue
        parsed.append((text, _valid_hit_center(hit)))
    if not parsed:
        return None

    joined = "".join(t for t, _ in parsed)
    button_min_y = int(round(_scale_y_center(390.0, vscale)))
    button_split_x = panel_x(620, hscale)
    right_button_min_x = panel_x(635, hscale)
    forbidden_min_dx = max(1, int(round(100.0 * hscale)))

    # Collect ALL forbidden button hits so no candidate or fallback can ever overlap them.
    forbidden_centers: list[tuple[int, int]] = []
    left_exit_cx: int | None = None
    for text, center in parsed:
        if center is None or center[1] < button_min_y:
            continue
        if any(bad in text for bad in NETWORK_BUTTON_FORBID_KEYWORDS):
            forbidden_centers.append(center)
            if (
                left_exit_cx is None
                and center[0] < button_split_x
                and any(bad in text for bad in ("退出游戏", "退出", "离开"))
            ):
                left_exit_cx = center[0]

    def _safe_from_forbidden(center: tuple[int, int]) -> bool:
        if any(abs(center[0] - fx) < forbidden_min_dx for fx, _ in forbidden_centers):
            return False
        if left_exit_cx is not None and center[0] < right_button_min_x:
            return False
        return True

    has_network_body = any(kw in joined for kw in NETWORK_DISCONNECT_TEXT_KEYWORDS)
    is_pure_exit = any(kw in joined for kw in PURE_EXIT_MODAL_KEYWORDS)
    has_payment_body = any(bad in joined for bad in PAYMENT_KEYWORDS)
    has_manual_login = any(kw in joined for kw in MANUAL_LOGIN_KEYWORDS)
    # Never click any button on exit-confirmation, payment/recharge, or manual-login/CAPTCHA modals.
    if is_pure_exit or has_payment_body or has_manual_login:
        return None

    # Primary search: explicit reconnect button in the bottom button band.
    # Generic buttons ("重试" / "重新登录") are only eligible when body text confirms a network error.
    explicit_btn: tuple[str, tuple[int, int]] | None = None
    generic_btn: tuple[str, tuple[int, int]] | None = None
    for text, center in parsed:
        if center is None or center[1] < button_min_y:
            continue
        if any(bad in text for bad in NETWORK_BUTTON_FORBID_KEYWORDS):
            continue
        if any(kw in text for kw in NETWORK_EXPLICIT_RECONNECT_BUTTON_KEYWORDS):
            if _safe_from_forbidden(center):
                explicit_btn = (text, center)
                break
        elif generic_btn is None and any(kw in text for kw in NETWORK_GENERIC_RECONNECT_BUTTON_KEYWORDS):
            if _safe_from_forbidden(center):
                generic_btn = (text, center)

    if explicit_btn is not None:
        return NetworkModalMatch(
            kind="network_disconnect",
            click_xy=explicit_btn[1],
            text=joined[:120],
        )

    if not has_network_body:
        return None

    if generic_btn is not None:
        return NetworkModalMatch(
            kind="network_disconnect",
            click_xy=generic_btn[1],
            text=joined[:120],
        )

    # Secondary search: clean confirm button ("确定" / "确认") — network body is guaranteed above.
    for text, center in parsed:
        if center is None or center[1] < button_min_y:
            continue
        if any(bad in text for bad in NETWORK_BUTTON_FORBID_KEYWORDS):
            continue
        clean_text = "".join(ch for ch in text if "\u4e00" <= ch <= "\u9fff")
        if clean_text in NETWORK_CONFIRM_FALLBACK_KEYWORDS and _safe_from_forbidden(center):
            return NetworkModalMatch(
                kind="network_disconnect",
                click_xy=center,
                text=joined[:120],
            )

    # Guarded right-pill fallback ONLY when network body text (guaranteed above) + left "退出游戏"
    # are both confirmed, NO forbidden/unrelated button text occupies the right pill, and the right pill is visually dark.
    right_pill_has_forbidden = any(fx >= button_split_x for fx, _ in forbidden_centers)
    if (
        left_exit_cx is not None
        and not right_pill_has_forbidden
        and (frame is None or _has_dark_right_pill(frame, vertical_scale=vscale, horizontal_scale=hscale))
    ):
        fx, fy = RIGHT_RECONNECT_FALLBACK_XY
        return NetworkModalMatch(
            kind="network_disconnect",
            click_xy=(panel_x(fx, hscale), int(round(_scale_y_center(float(fy), vscale)))),
            text=joined[:120],
        )

    return None


def detect_network_disconnect_modal(
    runtime: _NetworkRuntime,
    frame: Frame,
    *,
    require_visual_hint: bool = False,
) -> NetworkModalMatch | None:
    """Detect a network disconnect modal on ``frame`` and locate its safe reconnect button."""
    vscale = _clamp_vscale(runtime.capture_vertical_scale)
    hscale = _runtime_horizontal_scale(runtime)
    if require_visual_hint and not detect_center_prompt_modal(
        frame, vertical_scale=vscale, horizontal_scale=hscale
    ):
        return None
    hits = ocr_roi(runtime.ocr, roi=NETWORK_MODAL_ROI, frame=frame, anchor="panel")
    return classify_network_disconnect_hits(
        hits, frame=frame, vertical_scale=vscale, horizontal_scale=hscale
    )


def _is_main_world_ready(
    runtime: _NetworkRuntime,
    frame: Frame,
    *,
    fishing_vision: FishingVisionProtocol | None = None,
) -> bool:
    vscale = _clamp_vscale(runtime.capture_vertical_scale)
    hscale = _runtime_horizontal_scale(runtime)
    if detect_center_prompt_modal(frame, vertical_scale=vscale, horizontal_scale=hscale):
        return False
    if shows_world(frame, (hscale, vscale), RuntimeOps(runtime).read):
        return True
    if fishing_vision is not None:
        from obsyc.agent.fishing_vision import is_idle_hud

        if is_idle_hud(fishing_vision, frame):
            return True
    return False


class NetworkReconnectGuard:
    """Tracks short-window disconnects and manages bounded reconnect + world re-entry."""

    def __init__(
        self,
        config: NetworkReconnectConfig = NetworkReconnectConfig(),
        *,
        now_fn: Callable[[], float] | None = None,
    ) -> None:
        self._config = config
        self._now_fn = now_fn
        self._retry_timestamps: list[float] = []

    def _now(self) -> float:
        return float(self._now_fn() if self._now_fn is not None else task_time.monotonic())

    @classmethod
    def from_context(
        cls,
        context: _NodeDataContext | None,
        params: Mapping[str, object],
    ) -> NetworkReconnectGuard:
        return cls(load_network_reconnect_config(context, params=params))

    def _prune_window(self, now: float) -> None:
        cutoff = now - max(1.0, float(self._config.window_seconds))
        self._retry_timestamps = [ts for ts in self._retry_timestamps if ts >= cutoff]

    def _fail(
        self,
        runtime: _NetworkRuntime,
        reason: NetworkFatalReason,
        category: str,
        message: str,
        *,
        frame: Frame,
        retries: int = 0,
    ) -> NetworkFatal:
        runtime.log(message)
        runtime.diagnostic(
            category,
            message,
            image=frame,
            details={
                "status": reason,
                "retries_in_window": retries,
                "max_retries": self._config.max_retries,
                "max_wait_seconds": self._config.max_wait_seconds,
                "window_seconds": self._config.window_seconds,
            },
        )
        return NetworkFatal(
            reason=reason,
            message=message,
            frame=frame,
        )

    def check_and_recover(
        self,
        runtime: _NetworkRuntime,
        frame: Frame,
        *,
        fishing_vision: FishingVisionProtocol | None = None,
        adapter: _Releasable | None = None,
        require_visual_hint: bool = False,
        force_ocr: bool = False,
        dismiss_overlay_fn: Callable[[Frame], bool] | None = None,
        max_wait_override: float | None = None,
    ) -> NetworkRecoveryOutcome:
        """Detect a network disconnect modal and attempt bounded reconnect back into the 3D world."""
        outcome = self._check_and_recover_impl(
            runtime,
            frame,
            fishing_vision=fishing_vision,
            adapter=adapter,
            require_visual_hint=require_visual_hint,
            force_ocr=force_ocr,
            dismiss_overlay_fn=dismiss_overlay_fn,
            max_wait_override=max_wait_override,
            handback_on_update=False,
        )
        if isinstance(outcome, NetworkHandback):
            raise AssertionError("NetworkHandback is unreachable when handback_on_update=False")
        return outcome

    def check_and_recover_or_handback(
        self,
        runtime: _NetworkRuntime,
        frame: Frame,
        *,
        fishing_vision: FishingVisionProtocol | None = None,
        adapter: _Releasable | None = None,
        require_visual_hint: bool = False,
        force_ocr: bool = False,
        dismiss_overlay_fn: Callable[[Frame], bool] | None = None,
        max_wait_override: float | None = None,
    ) -> StartupNetworkRecoveryOutcome:
        """Startup variant that hands back to launch flow if a hot-update / restart prompt appears."""
        return self._check_and_recover_impl(
            runtime,
            frame,
            fishing_vision=fishing_vision,
            adapter=adapter,
            require_visual_hint=require_visual_hint,
            force_ocr=force_ocr,
            dismiss_overlay_fn=dismiss_overlay_fn,
            max_wait_override=max_wait_override,
            handback_on_update=True,
        )

    def _check_and_recover_impl(
        self,
        runtime: _NetworkRuntime,
        frame: Frame,
        *,
        fishing_vision: FishingVisionProtocol | None = None,
        adapter: _Releasable | None = None,
        require_visual_hint: bool = False,
        force_ocr: bool = False,
        dismiss_overlay_fn: Callable[[Frame], bool] | None = None,
        max_wait_override: float | None = None,
        handback_on_update: bool = False,
    ) -> StartupNetworkRecoveryOutcome:
        curr = frame

        modal = detect_network_disconnect_modal(
            runtime,
            curr,
            require_visual_hint=(require_visual_hint and not force_ocr),
        )
        if modal is None:
            return NetworkOk(frame=curr)

        if adapter is not None:
            adapter.release()

        if not self._config.enabled:
            return self._fail(
                runtime,
                "disabled",
                "network_disconnect_disabled",
                "检测到网络波动/断线弹窗，但当前已关闭断线自动重连，任务已报错停止。",
                frame=curr,
                retries=0,
            )

        now = self._now()
        self._prune_window(now)
        if len(self._retry_timestamps) >= self._config.max_retries:
            return self._fail(
                runtime,
                "too_many_disconnects",
                "network_disconnect_limit",
                f"短时间内连续出现网络波动/断线超过 {self._config.max_retries} 次，已放弃重连并报错停止。",
                frame=curr,
                retries=len(self._retry_timestamps) + 1,
            )

        max_wait_s = float(self._config.max_wait_seconds)
        if max_wait_override is not None:
            max_wait_s = max(1.0, min(max_wait_s, float(max_wait_override)))

        self._retry_timestamps.append(now)
        attempt_no = len(self._retry_timestamps)
        deadline = now + max_wait_s
        min_settle_s = min(1.2, max_wait_s * 0.20)
        ready_interval_s = min(0.5, max_wait_s * 0.08)

        runtime.log(
            f"检测到网络波动/断线弹窗，正在尝试点击「重新连接」返回世界"
            f"（短时间第 {attempt_no}/{self._config.max_retries} 次，最长等待 {int(round(max_wait_s))} 秒）……"
        )
        # Always hold Alt when clicking the disconnect dialog so a locked 3D camera cursor never
        # swallows the first click and every reconnect click is strictly counted against max_retries.
        last_modal_click_at = now
        runtime.click(modal.click_xy[0], modal.click_xy[1], post_delay=0.65, hold_alt=True)
        last_title_click_at = -1e9
        title_click_attempts = 0
        last_popup_click_at = -1e9
        ready_streak = 0
        last_ready_at = -1e9

        def _timeout_result(latest_frame: Frame) -> NetworkFatal:
            return self._fail(
                runtime,
                "reconnect_timeout",
                "network_reconnect_timeout",
                f"网络断线重连等待超过 {int(round(max_wait_s))} 秒仍未回到游戏主界面，已放弃并报错停止。",
                frame=latest_frame,
                retries=len(self._retry_timestamps),
            )

        while not runtime.stopped:
            now = self._now()
            if now >= deadline:
                return _timeout_result(curr)

            curr = runtime.capture()
            now = self._now()
            if now >= deadline:
                return _timeout_result(curr)

            # 1. Check whether a network disconnect modal is still present or re-appeared.
            modal_again = detect_network_disconnect_modal(runtime, curr, require_visual_hint=False)
            now = self._now()
            if now >= deadline:
                return _timeout_result(curr)
            if modal_again is not None:
                ready_streak = 0
                if (now - last_modal_click_at) >= 2.2:
                    self._prune_window(now)
                    if len(self._retry_timestamps) >= self._config.max_retries:
                        return self._fail(
                            runtime,
                            "too_many_disconnects",
                            "network_disconnect_limit",
                            f"短时间内连续出现网络波动/断线超过 {self._config.max_retries} 次，已放弃重连并报错停止。",
                            frame=curr,
                            retries=len(self._retry_timestamps) + 1,
                        )
                    self._retry_timestamps.append(now)
                    attempt_no = len(self._retry_timestamps)
                    runtime.log(
                        f"重连期间再次出现网络波动/断线弹窗，继续尝试「重新连接」"
                        f"（短时间第 {attempt_no}/{self._config.max_retries} 次）……"
                    )
                    last_modal_click_at = now
                    runtime.click(
                        modal_again.click_xy[0],
                        modal_again.click_xy[1],
                        post_delay=min(0.65, max(0.0, deadline - now)),
                        hold_alt=True,
                    )
                    continue
                runtime.sleep(min(0.4, max(0.05, deadline - now)))
                continue

            # 2. Manual account login / CAPTCHA cannot be automated -> fail immediately.
            if (
                _find_text_roi(
                    runtime, MANUAL_LOGIN_KEYWORDS, roi=CENTER_DIALOG_ROI, frame=curr, anchor="panel"
                )
                is not None
                and _find_text_roi(
                    runtime, ("欢迎进入游戏",), roi=LOGIN_TOAST_ROI, frame=curr, anchor="panel"
                )
                is None
            ):
                return self._fail(
                    runtime,
                    "manual_login_required",
                    "network_reconnect_manual_login",
                    "网络断线重连时出现账号登录或验证弹窗，无法自动重连，任务已报错停止。",
                    frame=curr,
                    retries=len(self._retry_timestamps),
                )

            # 3. Hand back to StartGameAction if a hot-update / restart prompt appears during launch.
            if handback_on_update and (
                _find_text_roi(
                    runtime, UPDATE_OR_RESTART_KEYWORDS, roi=CENTER_DIALOG_ROI, frame=curr, anchor="panel"
                )
                is not None
            ):
                return NetworkHandback(frame=curr)

            # 4. Title screen re-entry (`开始游戏` / `进入游戏`).
            title_hit = _find_text_roi(
                runtime, TITLE_START_KEYWORDS, roi=TITLE_BTN_ROI, frame=curr, anchor="panel"
            )
            if title_hit is None:
                title_hit = _find_text_roi(
                    runtime, TITLE_ENTER_KEYWORDS, roi=TITLE_BTN_ROI, frame=curr, anchor="panel"
                )
            now = self._now()
            if now >= deadline:
                return _timeout_result(curr)
            if title_hit is not None:
                ready_streak = 0
                if (now - last_title_click_at) >= 2.0:
                    center = _valid_hit_center(title_hit) or (640, 590)
                    title_click_attempts += 1
                    runtime.log(f"断线重连已回到标题界面，正在点击「{title_hit.text or '进入游戏'}」返回世界……")
                    last_title_click_at = now
                    runtime.click(
                        center[0],
                        center[1],
                        post_delay=min(1.2, max(0.0, deadline - now)),
                        hold_alt=(title_click_attempts >= 2),
                    )
                    continue
                runtime.sleep(min(0.5, max(0.05, deadline - now)))
                continue
            title_click_attempts = 0

            # 5. Confirm return to playable 3D main world (requires 2 consecutive clean frames after settle).
            if (now - last_modal_click_at) >= min_settle_s and _is_main_world_ready(
                runtime, curr, fishing_vision=fishing_vision
            ):
                now = self._now()
                if now >= deadline:
                    return _timeout_result(curr)
                if ready_streak == 0 or (now - last_ready_at) >= ready_interval_s:
                    ready_streak += 1
                    last_ready_at = now
                if ready_streak >= 2:
                    runtime.log("网络断线已重新连接并成功回到游戏主界面，继续执行任务。")
                    return NetworkRecovered(
                        frame=curr,
                        retries_in_window=len(self._retry_timestamps),
                    )
                runtime.sleep(min(0.45, max(0.05, min(ready_interval_s, deadline - now))))
                continue

            ready_streak = 0

            # 6. Clear post-entry reward / monthly-card / continue overlays blocking main HUD.
            now = self._now()
            if now >= deadline:
                return _timeout_result(curr)
            if (now - last_popup_click_at) >= 1.0:
                if dismiss_overlay_fn is not None:
                    if dismiss_overlay_fn(curr):
                        last_popup_click_at = self._now()
                        if last_popup_click_at >= deadline:
                            return _timeout_result(curr)
                        continue
                else:
                    cont_hit = _find_text_roi(
                        runtime, CONTINUE_POPUP_KEYWORDS, roi=POPUP_DISMISS_ROI, frame=curr, anchor="panel"
                    )
                    now = self._now()
                    if now >= deadline:
                        return _timeout_result(curr)
                    if cont_hit is not None:
                        center = _valid_hit_center(cont_hit) or (640, 660)
                        last_popup_click_at = now
                        runtime.click(
                            center[0],
                            center[1],
                            post_delay=min(0.75, max(0.0, deadline - now)),
                            hold_alt=False,
                        )
                        continue

            now = self._now()
            if now >= deadline:
                return _timeout_result(curr)
            runtime.sleep(min(0.5, max(0.05, deadline - now)))

        return NetworkStopped(frame=curr)
