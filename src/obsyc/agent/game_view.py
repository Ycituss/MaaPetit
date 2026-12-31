"""Shared capture geometry for game recognition and input coordinates.

The reference coordinate system is 1280x720. `GameViewport` describes the content
rectangle inside the raw capture and the residual anisotropic scale left over after
`normalize()` squeezes that rectangle back to 1280x720.

Two independent residual scales exist because the game keeps its UI readable on both
taller-than-16:9 and wider-than-16:9 screens:

* 16:10 fullscreen (Unity MatchWidth, bottom anchored) keeps the UI full width and
  shortens it, so the residual distortion is vertical -> `vertical_scale < 1`.
* 21:9 ultrawide keeps the UI height and pins HUD elements to the screen edges, so the
  residual distortion is horizontal -> `horizontal_scale < 1`.

At most one of the two is below 1 for any real frame, so call sites that only care
about the vertical axis (ROI anchoring, dialogue bubbles) keep using
`vertical_scale` unchanged.

Anchor model on ultrawide
-------------------------
`normalize()` squeezes the *whole* content width into 1280 px, so a 21:9 frame arrives
horizontally compressed by `horizontal_scale` (0.744 for 21:9). Two different layouts
live inside that squeezed frame:

* **Centred panels** (dish detail card, dialogs and confirmation modals) are laid out
  inside a centred 16:9 band. In the squeezed frame they land at `panel_x(x)`, which
  pulls them *towards the centre* (ref 830 -> 781, ref 326 -> 406).
* **Edge-anchored UI** (the left recipe grid, bottom-right cook button, right-side
  ingredient slots, top-right buttons, close icons, the sprint icon) keeps its distance
  to the nearest screen edge. It lands at `hud_x(x)` on both sides, which pushes it
  *towards the edge* (ref 1202 -> 1222; ref 24 -> 18 on 21:9).
* **World** content (3D scene, fishing water, beacons) fills the whole screen and is a
  plain anisotropic squeeze, so reference coordinates are unchanged.

`to_capture` / `to_reference` stay exact inverses of `normalize`, which keeps
"detect a box, then click its centre" correct for every anchor. Hard-coded reference
points, which have no detection to anchor them, must say which layout they belong to:
use `to_capture_panel` / `to_capture_hud`. For search ROIs use `anchor_roi`, which
returns the union of all three interpretations so a mis-guessed anchor can only widen
the search area, never lose the target.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Callable, Protocol

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.client_config import node_action_params
from obsyc.agent.navigation.models import NavigationError


DISPLAY_PROFILE_NODE = "Obsyc_DisplayProfile"
REFERENCE_SIZE = (1280, 720)
REFERENCE_ASPECT = REFERENCE_SIZE[0] / REFERENCE_SIZE[1]

# Aspect tolerance for the "plain 16:9" and "16:10" families. Wide enough to absorb
# odd window chrome (e.g. 1920x1200), narrow enough to stay unambiguous.
RATIO_TOLERANCE = 0.04
# 16:10 expressed as a deviation from the 16:9 reference aspect.
FULLSCREEN_RATIO_DEV = (16 / 10) / REFERENCE_ASPECT
# A frame is treated as ultrawide once it is clearly wider than 16:9.
ULTRAWIDE_MIN_ASPECT = 1.95
# 21:9 is 2.370..2.400 depending on the exact panel (2560x1080, 3440x1440, 3840x1600).
# Leave headroom for captures that include a little window chrome, but stay well below
# 32:9 (3.556) so a super-ultrawide window reports an actionable message instead of
# silently producing wrong coordinates.
ULTRAWIDE_MAX_ASPECT = 2.62
# A side bar must be at least this wide (in reference pixels) to count as a real bar
# rather than a dark scene edge.
_MIN_SIDE_BAR = 8


class DisplayProfile(StrEnum):
    WINDOWED = "Windowed16x9"
    FULLSCREEN = "Fullscreen16x10"
    ULTRAWIDE = "Ultrawide"


class GameFrameSizeError(NavigationError):
    pass


class _NodeDataContext(Protocol):
    def get_node_data(self, name: str) -> Any: ...


def display_profile(context: _NodeDataContext) -> DisplayProfile:
    value = node_action_params(context, DISPLAY_PROFILE_NODE).get("profile")
    try:
        return DisplayProfile(value)
    except (ValueError, TypeError):
        return DisplayProfile.WINDOWED


@dataclass(frozen=True)
class GameViewport:
    frame_size: tuple[int, int]
    top: int
    height: int
    left: int = 0
    width: int | None = None

    def __post_init__(self) -> None:
        if self.width is None:
            object.__setattr__(self, "width", max(1, self.frame_size[0] - self.left))

    @property
    def content_size(self) -> tuple[int, int]:
        return (int(self.width or 0), int(self.height))

    @property
    def aspect_dev(self) -> float:
        """Content aspect divided by 16:9. >1 is wider than 16:9, <1 is taller."""
        width, height = self.content_size
        if height <= 0 or width <= 0:
            return 1.0
        return (width / height) / REFERENCE_ASPECT

    @property
    def vertical_scale(self) -> float:
        """Residual vertical UI scale after `normalize()`; 1.0 on ultrawide frames."""
        dev = self.aspect_dev
        return dev if dev < 1.0 else 1.0

    @property
    def horizontal_scale(self) -> float:
        """Residual horizontal UI scale after `normalize()`; 1.0 on 16:9 and 16:10."""
        dev = self.aspect_dev
        return 1.0 / dev if dev > 1.0 else 1.0

    @property
    def is_ultrawide(self) -> bool:
        return self.horizontal_scale < 1.0

    @property
    def detected_profile(self) -> DisplayProfile:
        """The display profile this capture actually belongs to.

        `parse_game_frame` derives the geometry from the frame itself, so this is the
        authoritative answer even when the configured option disagrees.
        """
        if self.is_ultrawide:
            return DisplayProfile.ULTRAWIDE
        if self.aspect_dev < 1.0 - RATIO_TOLERANCE / 2:
            return DisplayProfile.FULLSCREEN
        return DisplayProfile.WINDOWED

    @property
    def ui_scale(self) -> float:
        """Pixel scale the game renders its UI at on this capture.

        Ultrawide support in this game keeps the UI height and pins HUD elements to the
        screen edges, so UI pixels scale with height only.
        """
        return self.height / REFERENCE_SIZE[1]

    @property
    def band_left(self) -> int:
        """Left edge, in capture space, of the centred 16:9 UI band.

        Panels, dialogs and menus are laid out inside this band; HUD elements are pinned
        to the screen edges outside it.
        """
        width, _ = self.content_size
        band = round(REFERENCE_SIZE[0] * self.ui_scale)
        return self.left + (width - band) // 2

    def panel_x(self, x: int) -> int:
        """Where a centred-panel reference x lands inside the normalized frame."""
        return panel_x(x, self.horizontal_scale)

    def hud_x(self, x: int) -> int:
        """Where an edge-anchored HUD reference x lands inside the normalized frame."""
        return hud_x(x, self.horizontal_scale)

    def panel_roi(self, roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """Map a 1280x720 centred-panel ROI onto the normalized frame."""
        return panel_roi(roi, self.horizontal_scale)

    def hud_roi(self, roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """Map a 1280x720 edge-anchored HUD ROI onto the normalized frame."""
        return hud_roi(roi, self.horizontal_scale)

    def anchor_roi(self, roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """Widen a 1280x720 ROI to cover the panel, HUD and world interpretations."""
        return anchor_roi(roi, self.horizontal_scale)

    def to_capture_panel(self, x: int, y: int) -> tuple[int, int]:
        """Map a centred-panel 1280x720 point to a raw capture coordinate."""
        if not self.is_ultrawide:
            return self.to_capture(x, y)
        width, height = self.content_size
        cx = self.band_left + round(max(0, min(REFERENCE_SIZE[0] - 1, int(x))) * self.ui_scale)
        cy = self.top + round(max(0, min(REFERENCE_SIZE[1] - 1, int(y))) * self.ui_scale)
        return (max(self.left, min(self.left + width - 1, cx)),
                max(self.top, min(self.top + height - 1, cy)))

    def to_capture_hud(self, x: int, y: int) -> tuple[int, int]:
        """Map an edge-anchored 1280x720 HUD point to a raw capture coordinate.

        HUD elements keep their distance to the nearest screen edge, scaled by
        `ui_scale`, instead of stretching with the full frame width.
        """
        if not self.is_ultrawide:
            return self.to_capture(x, y)
        width, height = self.content_size
        x = max(0, min(REFERENCE_SIZE[0] - 1, int(x)))
        y = max(0, min(REFERENCE_SIZE[1] - 1, int(y)))
        if x < REFERENCE_SIZE[0] / 2:
            cx = x * self.ui_scale
        else:
            cx = width - (REFERENCE_SIZE[0] - x) * self.ui_scale
        cy = y * self.ui_scale
        return (self.left + max(0, min(width - 1, round(cx))),
                self.top + max(0, min(height - 1, round(cy))))

    def normalize(self, frame: Frame) -> Frame:
        if self == REFERENCE_VIEWPORT:
            return frame
        top, height = self.top, self.height
        left, width = int(self.left), int(self.width or 0)
        content = frame[top:top + height, left:left + width]
        shrink = width >= REFERENCE_SIZE[0] and height >= REFERENCE_SIZE[1]
        return cv2.resize(content, REFERENCE_SIZE, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)

    def to_capture(self, x: int, y: int) -> tuple[int, int]:
        """Map a 1280x720 point in the normalized frame to a raw capture coordinate.

        This is the exact inverse of `normalize`, so boxes returned by recognition map
        back to the pixel they were found at regardless of how the UI is anchored.
        """
        ref_width, ref_height = REFERENCE_SIZE
        width, height = self.content_size
        x = min(ref_width - 1, max(0, int(x)))
        y = min(ref_height - 1, max(0, int(y)))
        return (self.left + min(width - 1, round(x * width / ref_width)),
                self.top + min(height - 1, round(y * height / ref_height)))

    def to_reference(self, x: int, y: int) -> tuple[int, int]:
        """Inverse of `to_capture`, for mapping raw detections back to 1280x720."""
        ref_width, ref_height = REFERENCE_SIZE
        width, height = self.content_size
        cx = min(max(0, int(x) - self.left), width - 1)
        cy = min(max(0, int(y) - self.top), height - 1)
        return (round(cx * ref_width / width), round(cy * ref_height / height))


REFERENCE_VIEWPORT = GameViewport(REFERENCE_SIZE, 0, REFERENCE_SIZE[1])


def _clamp_scale(horizontal_scale: float) -> float:
    return min(1.0, max(0.4, float(horizontal_scale)))


def panel_x(x: int, horizontal_scale: float = 1.0) -> int:
    """Map a centred-panel reference x into a horizontally squeezed frame.

    Centred modals/cards are laid out inside the 16:9 band, so ultrawide pulls them
    *towards* the centre (ref 830 -> 781). Edge-anchored controls must use `hud_x`.
    """
    scale = _clamp_scale(horizontal_scale)
    if scale >= 0.999:
        return int(x)
    centre = REFERENCE_SIZE[0] / 2
    return round(centre + (x - centre) * scale)


def hud_x(x: int, horizontal_scale: float = 1.0) -> int:
    """Map an edge-anchored HUD reference x into a horizontally squeezed frame.

    HUD elements keep their distance to the nearest screen edge, so ultrawide pushes
    them *outwards* (ref 1202 -> 1222, ref 1222 -> 1237).
    """
    scale = _clamp_scale(horizontal_scale)
    if scale >= 0.999:
        return int(x)
    if x < REFERENCE_SIZE[0] / 2:
        return round(x * scale)
    return round(REFERENCE_SIZE[0] - (REFERENCE_SIZE[0] - x) * scale)


def panel_roi(
    roi: tuple[int, int, int, int], horizontal_scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """Map a 1280x720 centred-panel ROI into a horizontally squeezed frame."""
    x, y, w, h = roi
    left = panel_x(x, horizontal_scale)
    right = panel_x(x + w, horizontal_scale)
    return (left, y, max(1, right - left), h)


def hud_roi(
    roi: tuple[int, int, int, int], horizontal_scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """Map a 1280x720 edge-anchored HUD ROI into a horizontally squeezed frame."""
    x, y, w, h = roi
    left = hud_x(x, horizontal_scale)
    right = hud_x(x + w, horizontal_scale)
    return (left, y, max(1, right - left), h)


def anchor_roi(
    roi: tuple[int, int, int, int], horizontal_scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """Widen a 1280x720 ROI to cover the panel, HUD and world interpretations.

    Call sites cannot always tell which layout an ROI belongs to, and guessing wrong
    would silently drop the target. The union is a superset of every interpretation, so
    a wrong guess only costs a little extra search area.
    """
    if _clamp_scale(horizontal_scale) >= 0.999:
        return roi
    x, _y, _w, _h = roi
    candidates = (roi, panel_roi(roi, horizontal_scale), hud_roi(roi, horizontal_scale))
    left = min(0 if x <= 0 else c[0] for c in candidates)
    right = max(c[0] + c[2] for c in candidates)
    left = max(0, min(REFERENCE_SIZE[0] - 1, left))
    right = max(left + 1, min(REFERENCE_SIZE[0], right))
    return (left, roi[1], right - left, roi[3])


def scale_bottom_anchored_roi(
    roi: tuple[int, int, int, int],
    vertical_scale: float,
    *,
    pad_y: int = 0,
) -> tuple[int, int, int, int]:
    """Map a bottom-anchored 1280x720 UI ROI under a non-unit normalized vertical scale."""
    return scale_vertical_roi(roi, vertical_scale, anchor_y=REFERENCE_SIZE[1], pad_y=pad_y)


def scale_vertical_roi(
    roi: tuple[int, int, int, int],
    vertical_scale: float,
    *,
    anchor_y: int,
    pad_y: int = 0,
) -> tuple[int, int, int, int]:
    """Map a 1280x720 UI ROI relative to its vertical anchor in the normalized frame."""
    scale = float(vertical_scale)
    if abs(scale - 1.0) < 1e-6:
        return roi
    scale = max(0.5, min(1.5, scale))
    ref_h = REFERENCE_SIZE[1]
    x, y, w, h = roi
    pad = max(0, int(pad_y))
    y0 = max(0, min(ref_h - 1, round(anchor_y + (y - anchor_y) * scale) - pad))
    y1 = max(y0 + 1, min(ref_h, round(anchor_y + (y + h - anchor_y) * scale) + pad))
    return (x, y0, w, y1 - y0)


def resolve_display_scales(
    vertical_scale_fn: Callable[[], float] | None,
    horizontal_scale_fn: Callable[[], float] | None,
) -> tuple[float, float]:
    """Resolve the current ``(vertical, horizontal)`` residual squeeze of normalized frames.

    Callbacks are allowed to propagate control-flow exceptions such as ``TaskStopped``;
    do not wrap them in a broad ``except Exception``.
    """
    vertical = 1.0 if vertical_scale_fn is None else float(vertical_scale_fn())
    horizontal = 1.0 if horizontal_scale_fn is None else float(horizontal_scale_fn())
    return min(1.0, max(0.5, vertical)), min(1.0, max(0.4, horizontal))


def _dark_bar(band: Frame) -> bool:
    height, width = band.shape[:2]
    if height <= 0 or width <= 0:
        return False
    sample = band[::max(1, height // 8), ::max(1, width // 48), :3]
    bright = np.any(sample > 16, axis=2)
    if np.count_nonzero(bright) <= bright.size // 100:
        return True
    # 兼容落在黑边局部的 FPS/显卡驱动叠层（如 DXVK/Mesa/MangoHUD）：
    # 绝大多数采样列整列全黑（>= 70%）且存在连续纯黑段（>= 1/3 宽）时，仍视为黑边。
    dark_cols = ~np.any(bright, axis=0)
    total_cols = int(dark_cols.size)
    if total_cols == 0 or int(np.count_nonzero(dark_cols)) * 10 < total_cols * 7:
        return False
    padded = np.concatenate(([False], dark_cols, [False]))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    max_dark_run = int((changes[1::2] - changes[::2]).max()) if changes.size else 0
    return max_dark_run * 3 >= total_cols


def _strip_pillarbox(frame: Frame) -> tuple[int, int]:
    """Locate symmetric dark side bars so a 16:9 render in a wide window still works.

    Returns ``(left, right)`` in raw capture space, or ``(0, 0)`` when there is no
    pillarbox. The frame is deliberately left untouched: ``GameViewport.normalize``
    performs the single crop, so the viewport keeps the raw ``frame_size`` needed by
    background clicks. Only symmetric bars are accepted; a one-sided dark region is
    scene content, not a pillarbox.
    """
    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        return 0, 0
    min_px = max(_MIN_SIDE_BAR, round(width * _MIN_SIDE_BAR / REFERENCE_SIZE[0]))
    step = max(1, width // 160)
    limit = width // 2 - min_px
    left = 0
    while left < limit and _dark_bar(frame[:, left:left + step]):
        left += step
    if left < min_px:
        return 0, 0
    # `_dark_bar` tolerates a few bright columns (local HUD overlays), so the coarse scan
    # can stop a step inside the content. Back off that step and refine column by column,
    # otherwise a bar width that is not a multiple of `step` eats real pixels.
    left = max(0, left - step)
    while left < limit and _dark_bar(frame[:, left:left + 1]):
        left += 1
    right = width
    while right > width - limit and _dark_bar(frame[:, max(0, right - step):right]):
        right -= step
    if width - right < min_px:
        return 0, 0
    right = min(width, right + step)
    while right > left and _dark_bar(frame[:, right - 1:right]):
        right -= 1
    stripped = right - left
    if stripped < min_px * 4:
        return 0, 0
    # Only accept bars that leave a known UI aspect behind. A night scene, a tunnel or a
    # vignette also darkens both edges, and cropping those would shift every coordinate.
    stripped_dev = (stripped / height) / REFERENCE_ASPECT
    if min(abs(stripped_dev - 1.0), abs(stripped_dev - FULLSCREEN_RATIO_DEV)) > RATIO_TOLERANCE:
        return 0, 0
    return left, right


def _unsupported_hint(width: int, height: int) -> str:
    aspect = width / height
    if aspect > ULTRAWIDE_MAX_ASPECT:
        return (
            f"当前游戏截图为 {width}×{height}（{aspect:.2f}:1），超出了 21:9 超宽屏的范围。"
            "暂不支持 32:9 及更宽的画面，请改用 21:9（例如 2560×1080 或 3440×1440）"
            "或 16:9 窗口模式。"
        )
    if ULTRAWIDE_MIN_ASPECT <= aspect:
        return "请将游戏设为 21:9 超宽屏（例如 2560×1080 或 3440×1440），或改回 16:9 窗口模式。"
    return "请将游戏设为 16:9 窗口模式（推荐 1920×1080 或 1280×720），或 16:10 全屏。"


def _uniform_titlebar(band: Frame) -> bool:
    """Detect a flat OS window titlebar (e.g. macOS ScreenCaptureKit windowed capture)."""
    height, width = band.shape[:2]
    if height < 8 or width < 64:
        return False
    # Trim top border highlight and bottom separator/blend rows, then sample left/right
    # blank shoulders (15%-35% and 65%-85%) to skip traffic-light buttons, centered
    # macOS window titles (e.g. "Petit Planet" / "星布谷地"), and right-edge controls.
    inner = band[2 : height - 2, :, :3]
    x1, x2 = round(width * 0.15), round(width * 0.35)
    x3, x4 = round(width * 0.65), round(width * 0.85)
    if x2 <= x1 or x4 <= x3:
        return False
    shoulders = np.concatenate((inner[:, x1:x2], inner[:, x3:x4]), axis=1).astype(np.float32)
    return float(shoulders.std(axis=1).mean()) < 8.0 and float(shoulders.std(axis=(0, 1)).mean()) < 12.0


def parse_game_frame(
    frame: Frame | None, profile: DisplayProfile = DisplayProfile.WINDOWED,
) -> tuple[GameViewport, Frame]:
    """Resolve the capture geometry from the frame itself.

    The configured `profile` is treated as a hint only: the frame's own aspect ratio
    decides which layout is in play, so a stale or wrong option no longer stops a task.
    `profile` still shapes the error message when no known layout matches.
    """
    if frame is None or frame.size == 0:
        raise NavigationError("未获取到游戏画面。")
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise NavigationError("游戏截图的颜色格式无效。")
    height, width = frame.shape[:2]
    if (width, height) == REFERENCE_SIZE:
        return (REFERENCE_VIEWPORT, frame)

    size = (width, height)
    left, right = _strip_pillarbox(frame)
    content_width = right - left if right else width
    if content_width == REFERENCE_SIZE[0] and height == REFERENCE_SIZE[1] and left == 0:
        return (REFERENCE_VIEWPORT, frame)
    aspect = content_width / height
    ratio_dev = aspect / REFERENCE_ASPECT

    # Windowed 16:9 capture that includes a top OS titlebar (e.g. macOS
    # ScreenCaptureKit includes the 28-32pt titlebar, turning 1280x720 into
    # 1280x748/1280x752 -> 1232x720/1226x720). Keep the lower bound strictly above
    # the 16:10 tolerance band (0.90 + 0.04 = 0.94) so 16:10 frames are never touched.
    if 0.945 <= ratio_dev <= 0.985:
        inner_height = round(content_width * 9 / 16)
        top = height - inner_height
        content = frame[:, left:right] if right else frame
        if 8 <= top <= round(height * 0.08) and _uniform_titlebar(content[:top]):
            return (GameViewport(size, top, inner_height, left, content_width), frame)

    # Native 16:9 (windowed or a borderless 16:9 render). Keep the raw frame and the
    # raw frame_size here: normalize() is the only place that crops, otherwise a
    # pillarbox would be cut twice and background clicks would use the wrong width.
    if abs(ratio_dev - 1.0) <= RATIO_TOLERANCE:
        return (GameViewport(size, 0, height, left, content_width), frame)

    # 16:10 content: either a native 16:10 fullscreen render, or a 16:9 render
    # letterboxed inside a 16:10 window. MatchWidth keeps the UI full width and shortens
    # it, which is what `vertical_scale` describes.
    if abs(ratio_dev - FULLSCREEN_RATIO_DEV) <= RATIO_TOLERANCE:
        inner_height = round(content_width * 9 / 16)
        top = (height - inner_height) // 2
        bottom = top + inner_height
        content = frame[:, left:right] if right else frame
        if (
            top >= 2 and bottom + 1 < height
            and _dark_bar(content[:top - 1]) and _dark_bar(content[bottom + 1:])
        ):
            return (GameViewport(size, top, inner_height, left, content_width), frame)
        return (GameViewport(size, 0, height, left, content_width), frame)

    # 21:9 ultrawide: UI is height-scaled, HUD pinned to the left/right edges.
    if ULTRAWIDE_MIN_ASPECT <= aspect <= ULTRAWIDE_MAX_ASPECT:
        return (GameViewport(size, 0, height, left, content_width), frame)

    raise GameFrameSizeError(
        f"当前游戏截图为 {width}×{height}，与所选画面配置不符。{_unsupported_hint(width, height)}"
    )


def require_game_frame(
    frame: Frame | None, profile: DisplayProfile = DisplayProfile.WINDOWED,
) -> GameViewport:
    return parse_game_frame(frame, profile)[0]


def _runtime_viewport(runtime: Any) -> GameViewport:
    """Best-effort geometry for a runtime-like object, defaulting to the 16:9 reference."""
    viewport = getattr(runtime, "frame_viewport", None)
    return viewport if isinstance(viewport, GameViewport) else REFERENCE_VIEWPORT


def search_roi(runtime: Any, roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Resolve a 1280x720 search ROI against the runtime's current capture geometry."""
    helper = getattr(runtime, "anchor_roi", None)
    if callable(helper):
        x, y, w, h = (int(v) for v in helper(roi))
        return (x, y, w, h)
    return _runtime_viewport(runtime).anchor_roi(roi)


def panel_point(runtime: Any, x: int, y: int) -> tuple[int, int]:
    """Map a centred-panel reference point onto the runtime's normalized frame."""
    return (_runtime_viewport(runtime).panel_x(x), y)


def hud_point(runtime: Any, x: int, y: int) -> tuple[int, int]:
    """Map an edge-anchored HUD reference point onto the runtime's normalized frame."""
    return (_runtime_viewport(runtime).hud_x(x), y)


def horizontal_scale_of(runtime: Any) -> float:
    """Horizontal squeeze of the runtime's current capture (1.0 when untouched)."""
    return _runtime_viewport(runtime).horizontal_scale


def scales_of(runtime: Any) -> tuple[float, float]:
    """Both squeezes of the runtime's current capture, across and down (1.0 when untouched), as an ``Observation`` has them."""
    viewport = _runtime_viewport(runtime)
    return viewport.horizontal_scale, viewport.vertical_scale


def click_panel(runtime: Any, x: int, y: int, *, post_delay: float = 0.45) -> bool:
    """Click a hard-coded reference point that lives in the centred 16:9 panel band.

    Detected boxes never need this: they are already in the normalized frame and
    `Runtime.click` maps them back exactly. Hard-coded points are the ones that must
    declare their layout, otherwise ultrawide shifts them by hundreds of pixels (the
    phone's mail icon at x=368 lands at 1176, not at the stretched 989).
    """
    # A real Runtime can capture a frame on demand when none exists yet; the
    # module-level fallback would silently assume 16:9 in that case.
    handler = getattr(runtime, "click_panel", None)
    if callable(handler) and hasattr(runtime, "_click_capture"):
        return bool(handler(x, y, post_delay=post_delay))
    px, py = panel_point(runtime, x, y)
    return bool(runtime.click(px, py, post_delay=post_delay))


def desquash_frame(frame: Frame, horizontal_scale: float = 1.0) -> Frame:
    """Stretch a squeezed normalized frame back to natural UI proportions.

    The returned frame keeps the reference pixel scale on both axes (1 px == 1 px of a
    16:9 1280x720 reference), so calibrated pixel thresholds stay valid; its width grows
    to ``width / horizontal_scale`` (1720 for 3440x1440).
    """
    scale = _clamp_scale(horizontal_scale)
    if scale >= 0.999 or frame is None or getattr(frame, "size", 0) == 0:
        return frame
    height, width = frame.shape[:2]
    return cv2.resize(
        frame, (max(1, int(round(width / scale))), height), interpolation=cv2.INTER_LINEAR,
    )


def squash_x(x: float, horizontal_scale: float = 1.0) -> float:
    """Map a natural-frame x coordinate back into the squeezed normalized frame."""
    return float(x) * _clamp_scale(horizontal_scale)


def unsquash_x(x: float, horizontal_scale: float = 1.0) -> float:
    """Map a squeezed normalized-frame x coordinate into the natural frame."""
    return float(x) / _clamp_scale(horizontal_scale)


def natural_width(width: int, horizontal_scale: float = 1.0) -> int:
    """Width of the natural (de-squeezed) frame for a squeezed frame of ``width``."""
    return max(1, int(round(width / _clamp_scale(horizontal_scale))))


def natural_roi(
    roi: tuple[int, int, int, int],
    horizontal_scale: float = 1.0,
    *,
    anchor: str = "anchor",
    width: int | None = None,
) -> tuple[int, int, int, int]:
    """Map a 1280x720 reference ROI into a de-squeezed (natural-aspect) frame.

    In a natural frame the UI keeps its reference pixel scale, so the ultrawide anchor
    families become: ``"left"`` (edge-pinned HUD on the left) unchanged, ``"right"``
    (edge-pinned HUD on the right) shifted by the extra width, ``"panel"`` (centred 16:9
    band) shifted by half of it, ``"stretch"`` (full-bleed panels such as the M-map
    viewport) pinned to both edges. ``"anchor"`` returns the union of all interpretations
    so a wrong guess only widens the search area.
    """
    x, y, w, h = (int(v) for v in roi)
    scale = _clamp_scale(horizontal_scale)
    if scale >= 0.999:
        return (x, y, w, h)
    nat_w = int(width) if width is not None else int(round(REFERENCE_SIZE[0] / scale))
    extra = nat_w - REFERENCE_SIZE[0]
    if anchor == "left":
        box = (x, y, w, h)
    elif anchor == "right":
        box = (x + extra, y, w, h)
    elif anchor == "panel":
        box = (x + extra // 2, y, w, h)
    elif anchor == "stretch":
        box = (x, y, max(1, nat_w - (REFERENCE_SIZE[0] - (x + w)) - x), h)
    else:
        left = min(x, x + extra // 2, x + extra)
        right = max(
            x + w, x + extra // 2 + w, x + extra + w,
            nat_w - (REFERENCE_SIZE[0] - (x + w)),
        )
        left = max(0, min(nat_w - 1, left))
        right = max(left + 1, min(nat_w, right))
        box = (left, y, right - left, h)
    bx, by, bw, bh = box
    bx = max(0, min(nat_w - 1, bx))
    bw = max(1, min(nat_w - bx, bw))
    return (bx, by, bw, bh)


def natural_viewport_roi(
    roi: tuple[int, int, int, int],
    horizontal_scale: float = 1.0,
    *,
    width: int | None = None,
) -> tuple[int, int, int, int]:
    """Map a full-bleed M-map viewport (pinned to both screen edges) into a natural frame."""
    return natural_roi(roi, horizontal_scale, anchor="stretch", width=width)


def click_natural(runtime: Any, x: float, y: float, *, post_delay: float = 0.45) -> bool:
    """Click a point expressed in a natural (de-squeezed) frame's pixel coordinates."""
    sx = int(round(squash_x(x, horizontal_scale_of(runtime))))
    return bool(runtime.click(sx, int(round(y)), post_delay=post_delay))


def click_hud(runtime: Any, x: int, y: int, *, post_delay: float = 0.45) -> bool:
    """Click a hard-coded reference point anchored to the nearest screen edge."""
    handler = getattr(runtime, "click_hud", None)
    if callable(handler) and hasattr(runtime, "_click_capture"):
        return bool(handler(x, y, post_delay=post_delay))
    px, py = hud_point(runtime, x, y)
    return bool(runtime.click(px, py, post_delay=post_delay))


def ocr_roi(
    ocr_fn: Any,
    *,
    roi: tuple[int, int, int, int],
    frame: Frame,
    anchor: str = "world",
) -> Any:
    """Call an OCR callback with an explicit ROI anchor, tolerating older callbacks.

    `Runtime.ocr` defaults to ``anchor="auto"``, which unions the panel/HUD/world
    interpretations of a reference ROI. A ROI that is *already* in normalized
    squeezed-frame coordinates (e.g. a detected nameplate) must use ``"world"``:
    re-anchoring it shifts it again and widens it up to 3x. Callbacks without
    an `anchor` parameter keep working via the fallback.
    """
    try:
        return ocr_fn(roi=roi, frame=frame, anchor=anchor)
    except TypeError:
        return ocr_fn(roi=roi, frame=frame)


def clamp_hs(horizontal_scale: Any) -> float:
    """Normalize a 21:9 horizontal squeeze factor to [0.4, 1.0] (1.0 when invalid)."""
    try:
        value = float(horizontal_scale)
    except (TypeError, ValueError):
        return 1.0
    return min(1.0, max(0.4, value))


def squash_box(
    box: tuple[int, int, int, int] | None, horizontal_scale: float,
) -> tuple[int, int, int, int] | None:
    """Map an `(x, y, w, h)` box from the natural frame back into the squeezed frame."""
    if box is None:
        return None
    hs = clamp_hs(horizontal_scale)
    x, y, w, h = box
    return (int(round(x * hs)), y, max(1, int(round(w * hs))), h)


def squash_xy(
    xy: tuple[float, float] | None, horizontal_scale: float,
) -> tuple[float, float] | None:
    """Map a natural-frame point back into the squeezed normalized frame."""
    if xy is None:
        return None
    hs = clamp_hs(horizontal_scale)
    return (round(xy[0] * hs, 2), xy[1])


def left_scaled_roi(
    roi: tuple[int, int, int, int], horizontal_scale: float,
) -> tuple[int, int, int, int]:
    """Map a left-anchored reference ROI into the squeezed normalized frame."""
    hs = clamp_hs(horizontal_scale)
    x, y, w, h = (int(v) for v in roi)
    left = int(round(x * hs))
    right = max(left + 1, int(round((x + w) * hs)))
    return (left, y, right - left, h)


def scale_swipe_x(
    coords: tuple[int, int, int, int], horizontal_scale: float,
) -> tuple[int, int, int, int]:
    """Compress a reference-frame swipe horizontally around the screen centre x=640."""
    hs = clamp_hs(horizontal_scale)
    if hs >= 0.999:
        return coords
    x1, y1, x2, y2 = coords
    return (
        int(round(640.0 + (x1 - 640.0) * hs)), y1,
        int(round(640.0 + (x2 - 640.0) * hs)), y2,
    )
