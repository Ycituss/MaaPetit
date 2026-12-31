"""Focused unit tests for the low-level M-map player locator and closed-loop controller."""
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from obsyc.agent.navigation import beacon_nav as _bn
from obsyc.agent.navigation.map_player_locator import (
    MapPlayerLocateState,
    _make_runtime_ocr_reader,
    _pan_map,
    locate_map_player,
    locate_player_on_map_closed_loop,
    plan_pan_direction,
    to_normalized_1280x720,
)

_LAND_BGR = (58, 98, 62)
_SNOW_BGR = (242, 245, 248)
_PLATE_FILL_BGR = (232, 244, 250)
_PLATE_STROKE_BGR = (24, 48, 86)
_ORANGE_BGR = (10, 118, 255)


def _blank_map(width: int = 1920, height: int = 1080) -> np.ndarray:
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:] = _LAND_BGR
    return img


def _draw_nameplate(
    img: np.ndarray,
    center_x: int,
    center_y: int,
    *,
    glyph_count: int = 4,
    scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """Draw a synthetic cream-white + dark-brown-stroke UI nameplate."""
    gw = max(6, int(round(12 * scale)))
    gh = max(10, int(round(18 * scale)))
    gap = max(3, int(round(5 * scale)))
    total_w = glyph_count * gw + (glyph_count - 1) * gap
    x0 = int(round(center_x - total_w / 2))
    y0 = int(round(center_y - gh / 2))
    stroke_t = max(2, int(round(3 * scale)))

    for idx in range(glyph_count):
        gx = x0 + idx * (gw + gap)
        cv2.rectangle(
            img,
            (gx - stroke_t, y0 - stroke_t),
            (gx + gw + stroke_t, y0 + gh + stroke_t),
            _PLATE_STROKE_BGR,
            -1,
        )
        cv2.rectangle(img, (gx, y0), (gx + gw, y0 + gh), _PLATE_FILL_BGR, -1)

    return (x0, y0, total_w, gh)


def _draw_triangle(
    img: np.ndarray,
    center: tuple[float, float],
    angle_deg: float,
    *,
    tip_len: float,
    base_half: float,
    fill_bgr: tuple[int, int, int],
    stroke_bgr: tuple[int, int, int] | None = None,
    stroke_thickness: int = 3,
) -> np.ndarray:
    rad = math.radians(angle_deg)
    fx, fy = math.cos(rad), math.sin(rad)
    px, py = -fy, fx
    cx, cy = center
    tip = (cx + fx * tip_len, cy + fy * tip_len)
    back_cx = cx - fx * (tip_len * 0.55)
    back_cy = cy - fy * (tip_len * 0.55)
    left = (back_cx + px * base_half, back_cy + py * base_half)
    right = (back_cx - px * base_half, back_cy - py * base_half)
    pts = np.array([tip, left, right], dtype=np.int32)
    if stroke_bgr is not None:
        cv2.polylines(img, [pts], isClosed=True, color=stroke_bgr, thickness=stroke_thickness)
    cv2.fillPoly(img, [pts], fill_bgr)
    return pts


def _draw_in_view_player(
    img: np.ndarray,
    player_x: int,
    player_y: int,
    *,
    facing_screen_deg: float = -90.0,
    scale: float = 1.0,
    with_nameplate: bool = True,
    blur_sigma: float = 0.0,
    darken: float = 1.0,
) -> None:
    if with_nameplate:
        _draw_nameplate(img, player_x, int(round(player_y - 47 * scale)), scale=scale)

    rad = math.radians(facing_screen_deg)
    orbit = 16.0 * scale
    ax = player_x + math.cos(rad) * orbit
    ay = player_y + math.sin(rad) * orbit
    orange: tuple[int, int, int] = (
        int(round(_ORANGE_BGR[0] * darken)),
        int(round(_ORANGE_BGR[1] * darken)),
        int(round(_ORANGE_BGR[2] * darken)),
    )
    # Real M-map orange chevron is wider along its base than its tip-to-base height.
    _draw_triangle(
        img,
        (ax, ay),
        facing_screen_deg,
        tip_len=13.0 * scale,
        base_half=20.0 * scale,
        fill_bgr=orange,
    )

    if blur_sigma > 0.0:
        r = int(round(48 * scale))
        x0 = max(0, int(round(ax - r)))
        y0 = max(0, int(round(ay - r)))
        x1 = min(img.shape[1], int(round(ax + r)))
        y1 = min(img.shape[0], int(round(ay + r)))
        k = max(3, int(round(blur_sigma * 4)) | 1)
        img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (k, k), blur_sigma)


def _draw_off_screen_marker(
    img: np.ndarray,
    plate_cx: int,
    plate_cy: int,
    *,
    arrow_offset: tuple[int, int],
    arrow_angle_deg: float,
    scale: float = 1.0,
) -> None:
    _draw_nameplate(img, plate_cx, plate_cy, scale=scale)
    ax = plate_cx + arrow_offset[0] * scale
    ay = plate_cy + arrow_offset[1] * scale
    _draw_triangle(
        img,
        (ax, ay),
        arrow_angle_deg,
        tip_len=16.0 * scale,
        base_half=11.0 * scale,
        fill_bgr=_PLATE_FILL_BGR,
        stroke_bgr=_PLATE_STROKE_BGR,
        stroke_thickness=max(3, int(round(5 * scale))),
    )


@pytest.mark.parametrize(
    ("screen_deg", "expected_compass"),
    [
        (-90.0, 0.0),    # North
        (0.0, 90.0),     # East
        (90.0, 180.0),   # South
        (180.0, 270.0),  # West
    ],
)
def test_in_view_nameplate_anchor_and_compass_heading(
    screen_deg: float,
    expected_compass: float,
) -> None:
    frame = _blank_map(1920, 1080)
    # Add large snow distractor patches without dark-brown UI stroke.
    cv2.rectangle(frame, (320, 260), (490, 350), _SNOW_BGR, -1)
    cv2.rectangle(frame, (1300, 400), (1460, 500), _SNOW_BGR, -1)

    _draw_in_view_player(frame, 960, 460, facing_screen_deg=screen_deg, scale=1.0)
    res = locate_map_player(frame)

    assert res.state == MapPlayerLocateState.IN_VIEW
    assert res.primary is not None
    assert res.primary.source == "nameplate_anchor"
    assert res.primary.orange_arrow is not None
    assert not res.primary.orange_arrow.is_blurred
    assert abs(res.primary.player_pos[0] - 960.0) <= 22.0
    assert abs(res.primary.player_pos[1] - 460.0) <= 22.0

    diff = abs((res.primary.orange_arrow.compass_heading_deg - expected_compass + 180.0) % 360.0 - 180.0)
    assert diff <= 18.0


def test_vignetted_blurred_edge_arrow_triggers_centering_plan() -> None:
    frame = _blank_map(1920, 1080)
    _draw_in_view_player(
        frame,
        1680,
        460,
        facing_screen_deg=0.0,
        scale=1.0,
        blur_sigma=3.2,
        darken=0.72,
    )
    res = locate_map_player(frame)
    assert res.state == MapPlayerLocateState.IN_VIEW
    assert res.primary is not None
    assert res.primary.orange_arrow is not None

    direction, hold_ms, reason = plan_pan_direction(res)
    assert direction == "east"
    assert hold_ms > 0
    assert reason in ("center_player", "deblur_center")


def test_off_screen_white_arrow_and_diagonal_alternation() -> None:
    frame = _blank_map(1920, 1080)
    # Bottom-right corner off-screen marker pointing down-right.
    _draw_off_screen_marker(
        frame,
        1660,
        760,
        arrow_offset=(54, 24),
        arrow_angle_deg=35.0,
        scale=1.0,
    )
    res = locate_map_player(frame)
    assert res.state == MapPlayerLocateState.OFF_SCREEN
    assert res.primary is not None
    assert res.primary.white_arrow is not None

    dir1, hold1, reason1 = plan_pan_direction(res, last_dir=None)
    assert dir1 in ("east", "south")
    assert hold1 > 0
    assert reason1 == "pull_off_screen"

    # Follow-up step after panning east should alternate to south.
    dir2, _, _ = plan_pan_direction(res, last_dir="east")
    assert dir2 == "south"


def test_hud_exclusion_and_global_orange_fallback() -> None:
    frame = _blank_map(1280, 720)
    scale = 720.0 / 1080.0
    # Draw orange distractor inside bottom HUD avatar dock (must be ignored).
    _draw_in_view_player(frame, 640, 640, facing_screen_deg=-90.0, scale=scale, with_nameplate=False)
    # Draw real player in open map without nameplate to verify global fallback.
    _draw_in_view_player(frame, 640, 320, facing_screen_deg=0.0, scale=scale, with_nameplate=False)

    res = locate_map_player(frame)
    assert res.state == MapPlayerLocateState.IN_VIEW
    assert res.primary is not None
    assert res.primary.source == "global_orange_fallback"
    nx, ny = to_normalized_1280x720(res.primary.player_pos, res.frame_width, res.frame_height)
    assert abs(nx - 640.0) <= 25.0
    assert abs(ny - 320.0) <= 25.0


def test_crop_only_ocr_selects_matching_target_name() -> None:
    frame = _blank_map(1920, 1080)
    _draw_in_view_player(frame, 600, 440, facing_screen_deg=-90.0, scale=1.0)
    _draw_in_view_player(frame, 1320, 440, facing_screen_deg=90.0, scale=1.0)

    def fake_ocr(_img: np.ndarray, roi: tuple[int, int, int, int]) -> str:
        cx = roi[0] + roi[2] * 0.5
        return "FriendA" if cx < 960 else "Sonder"

    res = locate_map_player(frame, target_name="Sonder", ocr_reader=fake_ocr)
    assert res.state == MapPlayerLocateState.IN_VIEW
    assert res.primary is not None
    assert res.primary.name_text == "Sonder"
    assert abs(res.primary.player_pos[0] - 1320.0) <= 30.0


class _FakeJob:
    def wait(self) -> "_FakeJob":
        return self


class _FakeController:
    def __init__(self) -> None:
        self.events: list[tuple[str, int]] = []

    def post_key_down(self, vk: int) -> _FakeJob:
        self.events.append(("down", vk))
        return _FakeJob()

    def post_key_up(self, vk: int) -> _FakeJob:
        self.events.append(("up", vk))
        return _FakeJob()


class _FakeRuntime:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames
        self._idx = 0
        self.stopped = False
        self.logs: list[str] = []
        self.controller = _FakeController()
        self.pressed_keys: list[int] = []

    def capture(self) -> np.ndarray:
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return frame

    def sleep(self, _seconds: float) -> None:
        return None

    def log(self, message: str) -> None:
        self.logs.append(message)

    def press_key(self, vk: int, post_delay: float = 0.0) -> None:
        del post_delay
        self.pressed_keys.append(vk)


def test_closed_loop_converges_from_off_screen_to_centered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_bn, "_is_map_open", lambda _rt, _frame: True)

    f_off = _blank_map(1280, 720)
    scale = 720.0 / 1080.0
    _draw_off_screen_marker(f_off, 1110, 310, arrow_offset=(54, 0), arrow_angle_deg=0.0, scale=scale)
    # Add high-contrast landmass shifts between frames so MAD check sees real map motion.
    cv2.rectangle(f_off, (260, 140), (540, 420), (140, 180, 110), -1)

    f_edge = _blank_map(1280, 720)
    _draw_in_view_player(f_edge, 1080, 300, facing_screen_deg=0.0, scale=scale, blur_sigma=2.0)
    cv2.rectangle(f_edge, (170, 140), (450, 420), (140, 180, 110), -1)

    f_center = _blank_map(1280, 720)
    _draw_in_view_player(f_center, 640, 302, facing_screen_deg=-90.0, scale=scale)
    cv2.rectangle(f_center, (100, 140), (380, 420), (140, 180, 110), -1)

    # Sequence: ensure_map_open capture + step0 capture + after_pan0 + step1 capture + after_pan1 + step2 capture
    rt = _FakeRuntime([f_off, f_off, f_edge, f_edge, f_center, f_center])
    summary = locate_player_on_map_closed_loop(rt, max_steps=6, settle_s=0.0)

    assert summary.succeeded
    assert summary.final_state == MapPlayerLocateState.IN_VIEW
    assert summary.pan_steps == 2
    assert not summary.reached_boundary
    # Every key_down must be paired with a matching key_up.
    downs = [vk for kind, vk in rt.controller.events if kind == "down"]
    ups = [vk for kind, vk in rt.controller.events if kind == "up"]
    assert downs == ups
    assert len(downs) == 2


def test_closed_loop_detects_boundary_stall(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_bn, "_is_map_open", lambda _rt, _frame: True)

    f_edge = _blank_map(1280, 720)
    scale = 720.0 / 1080.0
    _draw_in_view_player(f_edge, 1140, 302, facing_screen_deg=0.0, scale=scale)

    # Identical frame on every capture -> MAD == 0 -> immediate stall on east.
    rt = _FakeRuntime([f_edge] * 10)
    summary = locate_player_on_map_closed_loop(rt, max_steps=6, settle_s=0.0)

    assert summary.succeeded
    assert summary.reached_boundary
    assert summary.pan_steps <= 2


def test_closed_loop_not_found_unhides_south_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_bn, "_is_map_open", lambda _rt, _frame: True)

    f_empty = _blank_map(1280, 720)
    cv2.rectangle(f_empty, (300, 220), (460, 360), (90, 120, 80), -1)

    f_center = _blank_map(1280, 720)
    _draw_in_view_player(f_center, 640, 302, facing_screen_deg=-90.0, scale=720.0 / 1080.0)
    cv2.rectangle(f_center, (300, 160), (460, 300), (90, 120, 80), -1)

    rt = _FakeRuntime([f_empty, f_empty, f_center, f_center])
    summary = locate_player_on_map_closed_loop(rt, max_steps=4, settle_s=0.0)

    assert summary.succeeded
    assert summary.pan_steps == 1
    # First pan from NOT_FOUND must be south (VK_S = 0x53) to unhide behind bottom bar.
    assert rt.controller.events[0] == ("down", 0x53)


@pytest.mark.parametrize(
    ("tip_len", "base_half"),
    [
        (20.0, 12.4),  # Slender b/h ≈ 0.80 (< 2/sqrt(3) critical boundary)
        (18.0, 14.0),  # Near-square b/h ≈ 1.00 (2.5D East/West foreshortening)
        (16.0, 14.3),  # Near-equilateral b/h ≈ 1.155 (covariance degeneracy)
        (13.0, 20.0),  # Wide chevron b/h ≈ 1.98
    ],
)
@pytest.mark.parametrize(
    ("screen_deg", "expected_compass"),
    [
        (-90.0, 0.0),
        (-35.0, 55.0),
        (0.0, 90.0),
        (90.0, 180.0),
        (180.0, 270.0),
    ],
)
def test_dual_axis_skewness_eliminates_90deg_flip_across_aspect_ratios(
    tip_len: float,
    base_half: float,
    screen_deg: float,
    expected_compass: float,
) -> None:
    frame = _blank_map(1920, 1080)
    px, py = 960, 460
    _draw_nameplate(frame, px, py - 47, scale=1.0)
    rad = math.radians(screen_deg)
    ax, ay = px + math.cos(rad) * 16.0, py + math.sin(rad) * 16.0
    _draw_triangle(
        frame,
        (ax, ay),
        screen_deg,
        tip_len=tip_len,
        base_half=base_half,
        fill_bgr=_ORANGE_BGR,
    )

    res = locate_map_player(frame)
    assert res.state == MapPlayerLocateState.IN_VIEW
    assert res.primary is not None
    assert res.primary.orange_arrow is not None
    diff = abs((res.primary.orange_arrow.compass_heading_deg - expected_compass + 180.0) % 360.0 - 180.0)
    assert diff <= 18.0


def test_runtime_ocr_reader_supports_ocrhit_objects_and_dicts() -> None:
    class _FakeOCRHit:
        def __init__(self, text: str) -> None:
            self.text = text

    class _HitRuntime:
        def __init__(self) -> None:
            self.seen_rois: list[tuple[int, int, int, int]] = []

        def ocr(self, *, roi: tuple[int, int, int, int], frame: np.ndarray):
            del frame
            self.seen_rois.append(roi)
            return [_FakeOCRHit("Son"), _FakeOCRHit("der")]

    rt = _HitRuntime()
    reader = _make_runtime_ocr_reader(rt)
    assert reader is not None
    frame = _blank_map(1920, 1080)
    assert reader(frame, (960, 360, 192, 54)) == "Sonder"
    assert rt.seen_rois == [(640, 240, 128, 36)]


def test_pan_map_prefers_semantic_hold_key_and_passes_duration_ms_to_swipe() -> None:
    class _SemanticKeyRuntime:
        def __init__(self) -> None:
            self.holds: list[tuple[str, float]] = []

        def hold_key(self, action: str, duration_s: float) -> None:
            self.holds.append((action, duration_s))

    sem_rt = _SemanticKeyRuntime()
    _pan_map(sem_rt, "east", 220)
    assert len(sem_rt.holds) == 1
    assert sem_rt.holds[0][0] == "right"
    assert abs(sem_rt.holds[0][1] - 0.22) < 1e-6

    class _SwipeOnlyRuntime:
        def __init__(self) -> None:
            self.swipes: list[tuple[int, int, int, int, int, float]] = []

        def swipe(
            self,
            x1: int,
            y1: int,
            x2: int,
            y2: int,
            *,
            duration_ms: int = 300,
            post_delay: float = 0.0,
        ) -> bool:
            self.swipes.append((x1, y1, x2, y2, duration_ms, post_delay))
            return True

    sw_rt = _SwipeOnlyRuntime()
    _pan_map(sw_rt, "west", 240)
    assert sw_rt.swipes == [(280, 320, 960, 320, 240, 0.05)]


def test_reprobe_player_on_map_uses_pure_cv_white_arrow_fallback_without_ocr() -> None:
    from contextlib import contextmanager
    from obsyc.agent.navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
    from obsyc.agent.navigation.map_rectify import build_trapezoid_homography
    from obsyc.agent.navigation.pose_fusion import reprobe_player_on_map

    rng = np.random.default_rng(77)
    world = cv2.GaussianBlur(rng.integers(60, 175, size=(720, 1800, 3), dtype=np.uint8), (7, 7), 1.4)
    cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
    cache._set_pano_images(world)
    cache.meta = {
        "west_x": 10.0,
        "east_x": 1790.0,
        "tile_w": 1120,
        "tile_h": 398,
        "canvas_w": 1800,
        "canvas_h": 720,
        "scale": 1.0,
    }
    h_eye = build_trapezoid_homography(1120, 398, top_width_ratio=1.0)

    def _make_view(ox: int, oy: int) -> np.ndarray:
        fr = np.full((720, 1280, 3), (45, 58, 48), dtype=np.uint8)
        vx, vy, vw, vh = cache.viewport_roi
        fr[vy : vy + vh, vx : vx + vw] = world[oy : oy + vh, ox : ox + vw]
        return fr

    scale720 = 720.0 / 1080.0
    f_off = _make_view(120, 140)
    _draw_off_screen_marker(f_off, 1080, 310, arrow_offset=(48, 0), arrow_angle_deg=0.0, scale=scale720)

    f_hit = _make_view(460, 140)
    _draw_in_view_player(f_hit, 640, 290, facing_screen_deg=0.0, scale=scale720)

    class _Session:
        @contextmanager
        def open(self, _rt):
            yield f_off

        @staticmethod
        def is_visible(fr, *, runtime=None) -> bool:
            del runtime
            return fr is not None

    class _SwipeSeqRuntime:
        stopped = False

        def __init__(self) -> None:
            self.swipes: list[tuple[int, int, int, int]] = []

        def swipe(self, x1: int, y1: int, x2: int, y2: int, **kwargs) -> bool:
            del kwargs
            self.swipes.append((x1, y1, x2, y2))
            return True

        def capture(self) -> np.ndarray:
            return f_hit

    rt = _SwipeSeqRuntime()
    anchor = reprobe_player_on_map(rt, cache, h_eye, zoom_mode="keep", map_session=_Session())
    assert anchor is not None
    assert anchor.swipes_used == 1
    assert anchor.yaw_known
    assert abs((anchor.yaw_deg - 90.0 + 180.0) % 360.0 - 180.0) <= 18.0


def test_plan_pan_direction_bounds_min_zoom_and_damps_reversals() -> None:
    """zoom=0.0 离屏拉回/盲扫时长受控防乒乓，且所有缩放层级均启用反转阻尼。"""
    from obsyc.agent.navigation.map_player_locator import (
        MapPlayerDetection,
        MapPlayerLocateFrameResult,
        MapWhiteArrowInfo,
        plan_pan_direction,
    )

    off_det = MapPlayerDetection(
        state=MapPlayerLocateState.OFF_SCREEN,
        player_pos=(1160.0, 320.0),
        white_arrow=MapWhiteArrowInfo(
            bbox=(1170, 305, 30, 30),
            centroid=(1185.0, 320.0),
            direction_vec=(1.0, 0.0),
            direction_angle_deg=0.0,
            cardinal_direction="east",
            area=260,
            solidity=0.85,
            stroke_ratio=0.45,
            confidence=0.9,
        ),
        confidence=0.9,
    )
    off_res = MapPlayerLocateFrameResult(
        state=MapPlayerLocateState.OFF_SCREEN,
        primary=off_det,
        all_detections=(off_det,),
        candidate_plate_count=0,
        frame_width=1280,
        frame_height=720,
    )
    d_same, h_same, reason_same = plan_pan_direction(off_res, zoomed_max=False, last_dir="east")
    d_rev, h_rev, _ = plan_pan_direction(off_res, zoomed_max=False, last_dir="west")
    assert d_same == "east" and d_rev == "east"
    assert reason_same == "pull_off_screen"
    assert h_same <= 230
    assert h_rev <= int(round(h_same * 0.65))

    nf_res = MapPlayerLocateFrameResult(
        state=MapPlayerLocateState.NOT_FOUND,
        primary=None,
        all_detections=(),
        candidate_plate_count=0,
        frame_width=1280,
        frame_height=720,
    )
    d_mem, h_mem, reason_mem = plan_pan_direction(
        nf_res,
        zoomed_max=False,
        not_found_step=0,
        last_offscreen_dir="west",
    )
    assert d_mem == "west"
    assert reason_mem == "not_found_memory_continue"
    assert h_mem <= 240


def test_closed_loop_remembers_last_offscreen_dir_across_transient_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """离屏追寻途中短暂滑入遮挡变为 NOT_FOUND 时，应沿记忆方向续追而非重头盲扫。"""
    monkeypatch.setattr(_bn, "_is_map_open", lambda _rt, _frame: True)
    scale = 720.0 / 1080.0

    f_off = _blank_map(1280, 720)
    _draw_off_screen_marker(f_off, 210, 310, arrow_offset=(-48, 0), arrow_angle_deg=180.0, scale=scale)
    cv2.rectangle(f_off, (260, 140), (540, 420), (140, 180, 110), -1)

    f_occluded = _blank_map(1280, 720)
    cv2.rectangle(f_occluded, (420, 140), (700, 420), (140, 180, 110), -1)

    f_center = _blank_map(1280, 720)
    cv2.rectangle(f_center, (100, 140), (380, 420), (140, 180, 110), -1)
    _draw_in_view_player(f_center, 640, 302, facing_screen_deg=-90.0, scale=scale)

    rt = _FakeRuntime([f_off, f_off, f_occluded, f_occluded, f_center, f_center])
    summary = locate_player_on_map_closed_loop(rt, max_steps=6, settle_s=0.0)
    assert summary.succeeded
    assert summary.final_state == MapPlayerLocateState.IN_VIEW
    # 两步按键都应保持向西（VK_A = 0x41），未因中间遮挡帧重置为盲扫向南。
    downs = [vk for kind, vk in rt.controller.events if kind == "down"]
    assert downs == [0x41, 0x41]


def test_snow_background_bidirectional_orange_and_nameplate_recovery() -> None:
    """纯白雪地泛光吞没铭牌白底并压低橙箭头饱和度至 S~130 时，双向兜底须零漏检且找回 nameplate_bbox。"""
    # 模拟冬季纯白高光雪地 (BGR ≈ 238, 244, 240)
    snow_frame = np.full((720, 1280, 3), (238, 244, 240), dtype=np.uint8)
    scale = 720.0 / 1080.0
    # 绘制深棕描边文字铭牌（紧邻纯白雪地会粘连进 cream_mask 导致正向铭牌通道漏检）
    _draw_nameplate(snow_frame, 640, 326, scale=scale)
    # 绘制雪地泛光下饱和度略降的亮橙色箭头 (BGR=(115, 168, 246) -> H≈15, S≈136, V=246, Lab_a≈144)
    _draw_triangle(
        snow_frame,
        (640.0, 372.0),
        90.0,
        tip_len=14.0 * scale,
        base_half=11.0 * scale,
        fill_bgr=(115, 168, 246),
    )
    res = locate_map_player(snow_frame)
    assert res.state == MapPlayerLocateState.IN_VIEW
    assert res.primary is not None
    assert res.primary.orange_arrow is not None
    assert res.primary.nameplate_bbox is not None
    assert math.hypot(res.primary.player_pos[0] - 640.0, res.primary.player_pos[1] - 360.0) <= 22.0


def test_north_facing_occluded_arrow_falls_back_to_nameplate() -> None:
    """zoom=0.0 角色面朝正北导致橙箭头完全被头顶铭牌遮挡时，仍须借铭牌识别 IN_VIEW 而非误报 NOT_FOUND。"""
    frame = _blank_map(1280, 720)
    scale = 720.0 / 1080.0
    # 仅绘制玩家头顶深描边铭牌，不绘制橙色箭头（模拟朝北 100% 遮挡）
    _draw_nameplate(frame, 320, 340, scale=scale)
    res = locate_map_player(frame)
    assert res.state == MapPlayerLocateState.IN_VIEW
    assert res.primary is not None
    assert res.primary.source == "nameplate_only_arrow_occluded"
    assert res.primary.nameplate_bbox is not None
    assert abs(res.primary.player_pos[0] - 320.0) <= 12.0


def test_north_facing_on_bright_snow_detects_nameplate_without_orange_arrow() -> None:
    """纯白高光雪地 + 角色朝北遮死橙箭头（0 橙像素）时，深描边孤岛通道仍须精准检出铭牌并进入 IN_VIEW。"""
    snow_frame = np.full((720, 1280, 3), (236, 243, 240), dtype=np.uint8)
    scale = 720.0 / 1080.0
    _draw_nameplate(snow_frame, 440, 326, scale=scale)
    res = locate_map_player(snow_frame)
    assert res.state == MapPlayerLocateState.IN_VIEW
    assert res.primary is not None
    assert res.primary.nameplate_bbox is not None
    assert abs(res.primary.player_pos[0] - 440.0) <= 12.0


@pytest.mark.parametrize(
    ("screen_deg", "expected_compass"),
    [
        (-45.0, 45.0),
        (135.0, 225.0),
    ],
)
def test_16x10_normalized_frame_desquashes_position_heading_ocr_and_closed_loop(
    monkeypatch: pytest.MonkeyPatch,
    screen_deg: float,
    expected_compass: float,
) -> None:
    """16:10 全屏原始帧经 parse_game_frame 归一化（vertical_scale=0.90）后，去纵向压扁须还原精确坐标、斜向航向与 OCR ROI。"""
    from obsyc.agent.game_view import DisplayProfile, parse_game_frame

    raw_16x10 = _blank_map(1920, 1200)
    # 16:10 MatchWidth 下 UI 与 1920x1080 同像素尺度 (scale=1.0)
    raw_px, raw_py = 960, 540
    _draw_in_view_player(raw_16x10, raw_px, raw_py, facing_screen_deg=screen_deg, scale=1.0)
    # 底部 HUD 友邻栏放入干扰橙箭头（必须被纵向适配后的 HUD 排除区屏蔽）
    _draw_in_view_player(raw_16x10, 960, 1080, facing_screen_deg=-90.0, scale=1.0, with_nameplate=False)

    vp, _ = parse_game_frame(raw_16x10, DisplayProfile.FULLSCREEN)
    assert vp.horizontal_scale == pytest.approx(1.0, abs=1e-6)
    assert vp.vertical_scale == pytest.approx(0.90, abs=1e-6)
    norm_720 = vp.normalize(raw_16x10)
    assert norm_720.shape == (720, 1280, 3)

    expected_nx = raw_px * (1280.0 / 1920.0)
    expected_ny = raw_py * (720.0 / 1200.0)

    seen_rois: list[tuple[int, int, int, int]] = []

    def _fake_ocr(img: np.ndarray, roi: tuple[int, int, int, int]) -> str:
        assert img.shape == (720, 1280, 3)
        seen_rois.append(roi)
        return "Sonder"

    res = locate_map_player(
        norm_720,
        target_name="Sonder",
        ocr_reader=_fake_ocr,
        horizontal_scale=vp.horizontal_scale,
        vertical_scale=vp.vertical_scale,
    )
    assert res.state == MapPlayerLocateState.IN_VIEW
    assert res.primary is not None
    assert res.primary.source == "nameplate_anchor"
    assert res.primary.orange_arrow is not None
    assert res.primary.name_text == "Sonder"
    assert abs(res.primary.player_pos[0] - expected_nx) <= 22.0
    assert abs(res.primary.player_pos[1] - expected_ny) <= 22.0
    diff = abs((res.primary.orange_arrow.compass_heading_deg - expected_compass + 180.0) % 360.0 - 180.0)
    assert diff <= 16.0
    assert seen_rois
    # OCR ROI 必须已映射回 1280x720 归一化坐标系
    rx, ry, rw, rh = seen_rois[0]
    assert 0 <= rx < 1280 and 0 <= ry < 720 and ry + rh <= 720
    assert abs((ry + rh * 0.5) - (expected_ny - 47.0 * (720.0 / 1080.0) * vp.vertical_scale)) <= 16.0

    # 闭环入口自动从 runtime.frame_viewport 读取 vertical_scale 并定位成功
    monkeypatch.setattr(_bn, "_is_map_open", lambda _rt, _frame: True)
    rt = _FakeRuntime([norm_720, norm_720])
    rt.frame_viewport = vp  # type: ignore[attr-defined]
    summary = locate_player_on_map_closed_loop(rt, max_steps=3, settle_s=0.0)
    assert summary.succeeded
    assert summary.final_state == MapPlayerLocateState.IN_VIEW
    assert summary.detection is not None
    assert abs(summary.detection.player_pos[0] - expected_nx) <= 22.0
    assert abs(summary.detection.player_pos[1] - expected_ny) <= 22.0
