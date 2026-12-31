"""Offline geometry checks for the resident and navigation jump-prompt detector."""
from __future__ import annotations

import cv2
import numpy as np

from obsyc.agent.game_view import DisplayProfile, hud_x, require_game_frame
from obsyc.agent.jump_vision import has_jump_prompt


YELLOW = (51, 191, 242)
SCENE = (46, 92, 117)


def _frame() -> np.ndarray:
    return np.full((720, 1280, 3), SCENE, dtype=np.uint8)


def _add_prompt(frame: np.ndarray) -> None:
    cv2.circle(frame, (1220, 502), 27, YELLOW, -1, lineType=cv2.LINE_AA)
    # A dark keycap and light space glyph mimic the prompt's internal detail.
    cv2.rectangle(frame, (1208, 490), (1232, 514), (32, 32, 32), -1)
    cv2.line(frame, (1212, 507), (1228, 507), (235, 235, 235), 2)


def _yellow_scene_with_old_ratio(target_ratio: float) -> np.ndarray:
    """Build a non-edge, notched yellow scene in the former ratio-only ROI."""
    frame = _frame()
    x0, y0, width, height = 1170, 420, 100, 110
    mask = np.zeros((height, width), dtype=np.uint8)
    # A broad, asymmetric block remains far from the ROI edges and has no prompt-like
    # compact circular component. Remove a notch, then tune its area to the target.
    block_width = 78
    left, top = 11, 10
    notch_area = 30 * 11
    block_height = round((width * height * target_ratio + notch_area) / block_width)
    mask[top:top + block_height, left:left + block_width] = 1
    mask[top + block_height // 3:top + block_height // 3 + 11, left:left + 30] = 0
    actual_ratio = float(mask.mean())
    if abs(actual_ratio - target_ratio) > 0.025:
        raise AssertionError(f"scene ratio {actual_ratio:.3f} misses target {target_ratio:.2f}")
    frame[y0:y0 + height, x0:x0 + width][mask.astype(bool)] = YELLOW
    return frame


def test_detects_round_prompt_in_16x9_and_normalized_16x10() -> None:
    frame = _frame()
    _add_prompt(frame)
    assert has_jump_prompt(frame)

    capture = cv2.warpAffine(
        frame, np.float32([[2, 0, 0], [0, 2, 160]]), (2560, 1600),
        borderMode=cv2.BORDER_REPLICATE,
    )
    viewport = require_game_frame(capture, DisplayProfile.FULLSCREEN)
    normalized = viewport.normalize(capture)
    assert normalized.shape[:2] == (720, 1280)
    assert has_jump_prompt(normalized, vertical_scale=viewport.vertical_scale)


def test_rejects_solid_yellow_wall_touching_roi_edges() -> None:
    frame = _frame()
    frame[390:560, 1150:1290] = YELLOW
    assert not has_jump_prompt(frame)


def test_rejects_irregular_yellow_scenes_that_old_ratio_logic_accepted() -> None:
    for target_ratio in (0.29, 0.47, 0.58):
        frame = _yellow_scene_with_old_ratio(target_ratio)
        roi = frame[420:530, 1170:1270]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        yellow = ((hsv[:, :, 0] >= 18) & (hsv[:, :, 0] <= 32)
                  & (hsv[:, :, 1] >= 130) & (hsv[:, :, 2] >= 170))
        old_ratio = float(np.mean(yellow))
        old_logic = 0.15 <= old_ratio <= 0.72
        assert old_logic
        assert not has_jump_prompt(frame)


def test_detects_prompt_radius_boundaries_and_scaled_prompts() -> None:
    for radius in (19, 30):
        frame = _frame()
        cv2.circle(frame, (1220, 502), radius, YELLOW, -1, lineType=cv2.LINE_AA)
        cv2.rectangle(frame, (1212, 494), (1228, 510), (32, 32, 32), -1)
        assert has_jump_prompt(frame), f"radius {radius} at 1x"

        for scale_x, scale_y in ((0.7, 1.0), (1.0, 0.7), (0.67, 1.0), (1.0, 0.67)):
            center_x = hud_x(1220, scale_x)
            center_y = round(720 + (502 - 720) * scale_y)
            scaled = cv2.warpAffine(
                frame,
                np.float32([[scale_x, 0, center_x - 1220 * scale_x],
                            [0, scale_y, center_y - 502 * scale_y]]),
                (1280, 720), borderMode=cv2.BORDER_REPLICATE,
            )
            assert has_jump_prompt(
                scaled, horizontal_scale=scale_x, vertical_scale=scale_y,
            ), f"radius {radius} at {scale_x}x/{scale_y}y"


def test_prompt_connected_to_solid_yellow_background_is_rejected() -> None:
    frame = _frame()
    frame[390:560, 1140:1280] = YELLOW
    _add_prompt(frame)
    # A prompt connected to the scene becomes one oversized component. This is a known
    # limitation until a reliable ring/keycap cue is available from real captures.
    assert not has_jump_prompt(frame)


def test_rejects_textured_yellow_grass_and_flower_clusters() -> None:
    grass = _frame()
    grass[390:560, 1150:1290] = YELLOW
    for y in range(394, 560, 9):
        cv2.line(grass, (1150, y), (1289, y + 4), SCENE, 2)
    assert not has_jump_prompt(grass)

    flowers = _frame()
    for y in range(397, 558, 17):
        for x in range(1156 + (y % 3) * 5, 1287, 17):
            cv2.circle(flowers, (x, y), 4, YELLOW, -1)
    assert not has_jump_prompt(flowers)



# --- Real-sized prompt (issue #862) ---------------------------------------------------
# Captures of the current game show a ~83x77 yellow disc (centre ~(1225, 462) in the
# normalized frame) with a light glyph in the middle whose bottom is bitten by the space
# keycap. The detector previously capped the span at 72px and measured the perimeter in
# raw coordinates while the area was in reference coordinates, so it missed every one.
PROMPT_CENTER = (1225, 462)
LIGHT = (245, 245, 245)
KEYCAP = (28, 28, 28)


def _add_large_prompt(
    frame: np.ndarray,
    center: tuple[int, int] = PROMPT_CENTER,
    *,
    radius: int = 40,
    glyph: bool = True,
    keycap: bool = True,
    color: tuple[int, int, int] = YELLOW,
) -> None:
    cx, cy = center
    cv2.circle(frame, center, radius, color, -1, lineType=cv2.LINE_AA)
    if glyph:
        # Light centre glyph (~29x32, ~11% of the disc).
        cv2.rectangle(frame, (cx - 14, cy - 18), (cx + 14, cy + 13), LIGHT, -1)
        cv2.rectangle(frame, (cx - 6, cy - 6), (cx + 6, cy + 3), color, -1)
    if keycap:
        # Dark spacebar keycap that bites the bottom of the disc, with a light outline.
        cv2.rectangle(frame, (cx - 22, cy + radius - 7), (cx + 22, cy + radius + 2), KEYCAP, -1)
        cv2.rectangle(frame, (cx - 22, cy + radius - 7), (cx + 22, cy + radius + 2), LIGHT, 1)


def _squeeze_prompt_frame(frame: np.ndarray, scale_x: float, scale_y: float) -> np.ndarray:
    """Squeeze a 1280x720 render the way a normalized 16:10 / 21:9 capture is."""
    translate_x = hud_x(PROMPT_CENTER[0], scale_x) - PROMPT_CENTER[0] * scale_x
    translate_y = 720 * (1 - scale_y)
    return cv2.warpAffine(
        frame, np.float32([[scale_x, 0, translate_x], [0, scale_y, translate_y]]),
        (1280, 720), borderMode=cv2.BORDER_REPLICATE,
    )


def _native_16x10_capture(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Native 16:10 MatchWidth render: UI scaled by width, bottom anchored, world on top."""
    ui_height = round(width * 9 / 16)
    ui = cv2.resize(frame, (width, ui_height), interpolation=cv2.INTER_AREA)
    capture = np.full((height, width, 3), SCENE, dtype=np.uint8)
    capture[height - ui_height:] = ui
    return capture


def test_detects_real_sized_prompt_in_normalized_16x9_frame() -> None:
    frame = _frame()
    _add_large_prompt(frame)
    assert has_jump_prompt(frame)


def test_detects_real_sized_prompt_over_position_tolerance() -> None:
    for center in ((1222, 456), (1225, 462), (1228, 470), (1224, 500), (1218, 506)):
        frame = _frame()
        _add_large_prompt(frame, center)
        assert has_jump_prompt(frame), f"prompt at {center}"


def test_detects_real_sized_prompt_in_native_16x10_captures() -> None:
    for width, height in ((1920, 1200), (1680, 1050)):
        frame = _frame()
        _add_large_prompt(frame)
        capture = _native_16x10_capture(frame, width, height)
        viewport = require_game_frame(capture, DisplayProfile.FULLSCREEN)
        assert viewport.vertical_scale < 1.0
        normalized = viewport.normalize(capture)
        assert normalized.shape[:2] == (720, 1280)
        assert has_jump_prompt(
            normalized,
            vertical_scale=viewport.vertical_scale,
            horizontal_scale=viewport.horizontal_scale,
        ), f"{width}x{height}"


def test_detects_real_sized_prompt_under_horizontal_and_vertical_squeeze() -> None:
    frame = _frame()
    _add_large_prompt(frame)
    for scale_x, scale_y in ((0.744, 1.0), (0.67, 1.0), (1.0, 0.9), (1.0, 0.8)):
        squeezed = _squeeze_prompt_frame(frame, scale_x, scale_y)
        assert has_jump_prompt(
            squeezed, horizontal_scale=scale_x, vertical_scale=scale_y,
        ), f"{scale_x}x/{scale_y}y"


def test_rejects_large_yellow_disc_without_glyph() -> None:
    plain = _frame()
    _add_large_prompt(plain, glyph=False, keycap=False)
    assert not has_jump_prompt(plain)
    with_keycap_only = _frame()
    _add_large_prompt(with_keycap_only, glyph=False)
    assert not has_jump_prompt(with_keycap_only)


def test_rejects_large_yellow_disc_with_only_a_highlight_or_rim_speck() -> None:
    highlight = _frame()
    _add_large_prompt(highlight, glyph=False, keycap=False)
    cv2.circle(highlight, (PROMPT_CENTER[0] - 14, PROMPT_CENTER[1] - 16), 3, LIGHT, -1)
    assert not has_jump_prompt(highlight)

    rim = _frame()
    _add_large_prompt(rim, glyph=False, keycap=False)
    # A light patch hugging the rim is a reflection, not the centred glyph.
    cv2.rectangle(rim, (PROMPT_CENTER[0] - 36, PROMPT_CENTER[1] - 22),
                  (PROMPT_CENTER[0] - 28, PROMPT_CENTER[1] + 14), LIGHT, -1)
    assert not has_jump_prompt(rim)


def test_rejects_large_non_disc_yellow_shapes_even_with_a_light_pattern() -> None:
    cx, cy = PROMPT_CENTER
    glyph = ((cx - 14, cy - 18), (cx + 14, cy + 13))

    square = _frame()
    cv2.rectangle(square, (cx - 41, cy - 38), (cx + 41, cy + 38), YELLOW, -1)
    cv2.rectangle(square, *glyph, LIGHT, -1)
    assert not has_jump_prompt(square)

    flat_oval = _frame()
    cv2.ellipse(flat_oval, PROMPT_CENTER, (46, 31), 0, 0, 360, YELLOW, -1, lineType=cv2.LINE_AA)
    cv2.rectangle(flat_oval, *glyph, LIGHT, -1)
    assert not has_jump_prompt(flat_oval)

    notched = _frame()
    cv2.rectangle(notched, (cx - 41, cy - 38), (cx + 41, cy + 38), YELLOW, -1)
    notched[cy - 38:cy + 5, cx - 41:cx - 10] = SCENE
    notched[cy + 10:cy + 38, cx + 15:cx + 41] = SCENE
    cv2.rectangle(notched, *glyph, LIGHT, -1)
    assert not has_jump_prompt(notched)


def test_rejects_large_disc_in_nearby_non_yellow_hues() -> None:
    for name, color in (("orange", (30, 120, 245)), ("lime", (40, 215, 160))):
        frame = _frame()
        _add_large_prompt(frame, color=color)
        assert not has_jump_prompt(frame), name


def test_large_prompt_against_yellow_green_grass_requires_glyph() -> None:
    # Grass on the uphill side joins the right rim at H=32, deforming the disc.
    grass = tuple(int(v) for v in cv2.cvtColor(
        np.uint8([[[32, 204, 190]]]), cv2.COLOR_HSV2BGR,
    )[0, 0])
    for glyph in (False, True):
        frame = _frame()
        frame[445:513, 1258:1280] = grass
        _add_large_prompt(frame, glyph=glyph)
        for sx, sy in ((1.0, 1.0), (1.0, 0.9), (0.76, 1.0)):
            assert has_jump_prompt(
                _squeeze_prompt_frame(frame, sx, sy),
                horizontal_scale=sx, vertical_scale=sy,
            ) == glyph, (glyph, sx, sy)


def test_grass_removal_does_not_turn_scenery_into_compact_prompt() -> None:
    frame = _frame()
    frame[445:513, 1245:1280] = (38, 190, 180)
    cv2.circle(frame, PROMPT_CENTER, 26, YELLOW, -1)
    assert not has_jump_prompt(frame)


def test_rejects_large_prompt_fused_with_yellow_scene() -> None:
    frame = _frame()
    frame[440:560, 1140:1280] = YELLOW
    _add_large_prompt(frame)
    assert not has_jump_prompt(frame)

    touching = _frame()
    _add_large_prompt(touching, (1268, 462))
    assert not has_jump_prompt(touching)


def test_perimeter_uses_reference_coordinates_under_squeeze() -> None:
    """A yellow plus sign must stay rejected when the frame is anisotropically squeezed.

    Area was measured in reference coordinates but the perimeter in squeezed pixels, so
    horizontal/vertical squeezing shrank the perimeter and inflated circularity from
    ~0.47 to above the 0.58 gate.
    """
    def plus(length: int, thickness: int) -> np.ndarray:
        frame = _frame()
        cx, cy = PROMPT_CENTER
        cv2.rectangle(frame, (cx - length // 2, cy - thickness // 2),
                      (cx + length // 2, cy + thickness // 2), YELLOW, -1)
        cv2.rectangle(frame, (cx - thickness // 2, cy - length // 2),
                      (cx + thickness // 2, cy + length // 2), YELLOW, -1)
        return frame

    assert not has_jump_prompt(plus(60, 22))
    for scale_x, scale_y in ((0.744, 1.0), (0.67, 1.0), (1.0, 0.75)):
        squeezed = _squeeze_prompt_frame(plus(60, 22), scale_x, scale_y)
        assert not has_jump_prompt(
            squeezed, horizontal_scale=scale_x, vertical_scale=scale_y,
        ), f"plus {scale_x}x/{scale_y}y"
    squeezed_16x10 = _squeeze_prompt_frame(plus(60, 26), 1.0, 0.9)
    assert not has_jump_prompt(squeezed_16x10, vertical_scale=0.9)


# --- Compact candidates must be discs, not merely roundish (issue #862 follow-up) ------
# The compact path used to accept anything with circularity >= 0.58 and fill >= 0.48. A
# solid square (circ 0.785, fill ~0.95) or a dense flower patch (circ ~0.67, fill ~0.88)
# passes that, and lowering the centre-y floor from 0.42 to 0.30 of the ROI let such
# objects at e.g. (1225, 450) reach it. They must be rejected wherever they sit.
COMPACT_POSITIONS = (
    (1225, 450), (1225, 442), (1225, 470), (1225, 502), (1225, 520), (1190, 480), (1240, 480),
)


def _compact_square(center: tuple[int, int], half: int = 19) -> np.ndarray:
    frame = _frame()
    cx, cy = center
    cv2.rectangle(frame, (cx - half, cy - half), (cx + half, cy + half), YELLOW, -1)
    return frame


def _compact_flower_patch(center: tuple[int, int]) -> np.ndarray:
    frame = _frame()
    cx, cy = center
    for dy in range(-18, 19, 9):
        for dx in range(-18, 19, 9):
            cv2.circle(frame, (cx + dx, cy + dy), 4, YELLOW, -1)
    return frame


def _compact_diamond(center: tuple[int, int]) -> np.ndarray:
    frame = _frame()
    cx, cy = center
    points = np.array([[cx, cy - 27], [cx + 27, cy], [cx, cy + 27], [cx - 27, cy]], np.int32)
    cv2.fillPoly(frame, [points], YELLOW)
    return frame


def _compact_plus(center: tuple[int, int]) -> np.ndarray:
    frame = _frame()
    cx, cy = center
    cv2.rectangle(frame, (cx - 24, cy - 11), (cx + 24, cy + 11), YELLOW, -1)
    cv2.rectangle(frame, (cx - 11, cy - 24), (cx + 11, cy + 24), YELLOW, -1)
    return frame


def test_rejects_compact_squares_flower_patches_and_polygons_at_any_prompt_position() -> None:
    builders = {
        "square": _compact_square,
        "big square": lambda c: _compact_square(c, 24),
        "flower patch": _compact_flower_patch,
        "diamond": _compact_diamond,
        "plus": _compact_plus,
    }
    for name, build in builders.items():
        for center in COMPACT_POSITIONS:
            assert not has_jump_prompt(build(center)), f"{name} at {center}"


def test_rejects_compact_non_discs_under_independent_squeeze() -> None:
    for scale_x, scale_y in ((0.744, 1.0), (1.0, 0.8), (0.67, 0.9)):
        for name, build in (("square", _compact_square), ("flower patch", _compact_flower_patch)):
            squeezed = _squeeze_prompt_frame(build((1225, 450)), scale_x, scale_y)
            assert not has_jump_prompt(
                squeezed, horizontal_scale=scale_x, vertical_scale=scale_y,
            ), f"{name} {scale_x}x/{scale_y}y"


def test_still_detects_compact_discs_across_prompt_positions() -> None:
    for center in COMPACT_POSITIONS:
        for radius in (17, 24, 30):
            frame = _frame()
            cv2.circle(frame, center, radius, YELLOW, -1, lineType=cv2.LINE_AA)
            cv2.rectangle(
                frame, (center[0] - 8, center[1] - 8), (center[0] + 8, center[1] + 8),
                (32, 32, 32), -1,
            )
            assert has_jump_prompt(frame), f"disc r{radius} at {center}"