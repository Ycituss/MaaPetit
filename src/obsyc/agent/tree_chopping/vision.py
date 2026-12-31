"""Registration-free OpenCV vision, tile-preset segmentation, and tool-wheel helpers for tree chopping.

Designed for top-down (`最低俯视视角`) player-laid tile routes in 《星布谷地》(Petit Planet):
- Decouples floor-tile color/channel profiles (`TilePreset` / `TILE_PRESETS`) from the 2D grid
  navigation state machine so default tiles can be swapped or extended via configuration without
  touching movement or chopping logic.
- Evaluates the player's current grid cell `(640, 455)` and 4 cardinal neighbor cells (`100 px` X
  pitch, `75 px` Y pitch in normalized `1280x720`), distinguishing path tiles, chop-marker tiles,
  and tree-canopy foliage occlusion (disjoint in HSV from lawn grass and bare dirt).
- Provides `Tab` radial tool-wheel detection & automatic axe equipping (`ensure_axe_equipped`),
  plus tile-edge horizontal skew estimation (`estimate_grid_skew_deg`) for startup camera alignment.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, cast

import cv2
import numpy as np

from obsyc.agent import video_annotations
from obsyc.agent.daily.runtime import RESOURCE
from obsyc.agent.fishing_vision import (
    DIM_ROD_CC_THRESHOLD,
    DIM_ROD_MIN_BRIGHTNESS,
    ROD_ACTION_SCALES,
    ROD_ACTION_ROI,
    TOOL_TAB_CC_THRESHOLD,
    TOOL_TAB_ROI,
    TOOL_TAB_SQ_THRESHOLD,
    WHEEL_BADGE_ROI,
    WHEEL_CENTER_XY,
    WHEEL_ROD_SCALES,
    WHEEL_SEARCH_ROI,
    dismiss_fishing_blocking_popup,
)
from obsyc.agent.frame_cache import FrameCache, freeze_masks
from obsyc.agent.game_view import DisplayProfile, scale_bottom_anchored_roi
from obsyc.agent.img_types import Frame, MaskBool


# Canonical 1280x720 top-down tile grid geometry calibrated on real screenshots:
# - Player's standing tile center sits at `(640, 455)`.
# - Horizontal 1x1 grid pitch at y~455 is `100 px`; vertical pitch under top-down foreshortening is `75 px`.
PLAYER_TILE_CENTER_XY: tuple[int, int] = (640, 450)
GRID_STEP_X: int = 100
GRID_STEP_Y: int = 75

CENTER_CELL_HALF_SIZE: tuple[int, int] = (46, 34)
NEIGHBOR_CELL_HALF_SIZE: tuple[int, int] = (43, 29)
OWN_TILE_TOP_DY: int = 62  # Feet near the lower edge of their tile: its top edge reaches up to `oy-60`.
HOMING_SEARCH_HALF_SIZE: tuple[int, int] = (62, 46)

# 360-degree annular pursuit radii around `PLAYER_TILE_CENTER_XY` (1280x720).
STAND_CHOP_RADIUS_PX: float = 58.0
STAND_CHOP_MIN_PIXELS: int = 550
PURSUIT_INNER_RADIUS_PX: float = 48.0
PURSUIT_OUTER_RADIUS_PX: float = 152.0
FAR_LOOKAHEAD_INNER_PX: float = 112.0
FAR_LOOKAHEAD_OUTER_PX: float = 185.0
FORWARD_MIN_COS: float = -0.35  # Rejects rear 140-deg cone (`cos < -0.35`), allows straight + 90-deg turns.

# Detection thresholds inside cell windows (verified 0.000 false positives on grass/dirt/canopy).
CENTER_CHOP_MIN_RATIO: float = 0.16
CENTER_PATH_MIN_RATIO: float = 0.16
NEIGHBOR_CHOP_MIN_RATIO: float = 0.20
NEIGHBOR_PATH_MIN_RATIO: float = 0.10
FAR_AHEAD_PATH_MIN_RATIO: float = 0.10
CANOPY_OCCLUSION_MIN_RATIO: float = 0.32

AXE_ACTION_CC_THRESHOLD: float = 0.62
WHEEL_AXE_CC_THRESHOLD: float = 0.62
WHEEL_AXE_DEFAULT_XY: tuple[int, int] = (784, 444)
AXE_CONFIRM_RECHECKS: int = 2
AXE_CONFIRM_DELAY_S: float = 0.15
VK_TAB: int = 0x09

CARDINAL_DIRS: tuple[str, ...] = ("north", "east", "south", "west")
OPPOSITE_DIR: dict[str, str] = {
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
}
DIR_TO_KEY_NAME: dict[str, str] = {
    "north": "forward",
    "south": "backward",
    "west": "left",
    "east": "right",
}
DIR_GRID_DELTA: dict[str, tuple[int, int]] = {
    "north": (0, -1),
    "south": (0, 1),
    "west": (-1, 0),
    "east": (1, 0),
}

# Tree canopy emerald/teal foliage HSV bounds across midday & sunset (0.000 on lawn grass & dirt).
_CANOPY_H_MIN = 44
_CANOPY_H_MAX = 98
_CANOPY_S_MIN = 50
_LAWN_MIN_G_MINUS_R = 66
_CANOPY_S_MAX = 176
_CANOPY_V_MIN = 20
_CANOPY_V_MAX = 168


TILE_LIGHTING_ANY = "any"
TILE_LIGHTING_DAY = "day"
TILE_LIGHTING_NIGHT = "night"


@dataclass(frozen=True)
class TileColorRange:
    """Single HSV (+ optional G-R channel guard) color rule for a floor tile style.

    `lighting` marks a rule that only describes the tile under one light (`"day"` / `"night"`); `"any"` rules
    always apply. When a path style has both kinds, the live lighting is read from the road under the feet
    (see `detect_path_lighting`) and the other light's rules are switched off: at night the task tile can
    look exactly like the path tile does by day.
    """

    h_min: int
    h_max: int
    s_min: int
    s_max: int
    v_min: int
    v_max: int
    min_g_minus_r: int | None = None
    max_g_minus_r: int | None = None
    min_b_minus_r: int | None = None
    max_b_minus_g: int | None = None
    min_b_minus_g: int | None = None
    lighting: str = TILE_LIGHTING_ANY

    def match(
        self,
        hsv: Frame,
        bgr: Frame,
    ) -> MaskBool:
        lower = np.array((self.h_min, self.s_min, self.v_min), dtype=np.float64)
        upper = np.array((self.h_max, self.s_max, self.v_max), dtype=np.float64)
        if self.h_min <= self.h_max:
            mask = cv2.inRange(hsv, lower, upper) != 0
        else:
            # Red can span both ends of the hue channel.
            high = cv2.inRange(hsv, lower, np.array((255, self.s_max, self.v_max), dtype=np.float64))
            low = cv2.inRange(hsv, np.array((0, self.s_min, self.v_min), dtype=np.float64), upper)
            mask = cv2.bitwise_or(high, low) != 0
        if self.min_g_minus_r is not None or self.max_g_minus_r is not None:
            g_minus_r = bgr[:, :, 1].astype(np.int16) - bgr[:, :, 2].astype(np.int16)
            if self.min_g_minus_r is not None:
                mask = mask & (g_minus_r >= int(self.min_g_minus_r))
            if self.max_g_minus_r is not None:
                mask = mask & (g_minus_r <= int(self.max_g_minus_r))
        if self.min_b_minus_r is not None:
            b_minus_r = bgr[:, :, 0].astype(np.int16) - bgr[:, :, 2].astype(np.int16)
            mask = mask & (b_minus_r >= int(self.min_b_minus_r))
        if self.max_b_minus_g is not None or self.min_b_minus_g is not None:
            b_minus_g = bgr[:, :, 0].astype(np.int16) - bgr[:, :, 1].astype(np.int16)
            if self.max_b_minus_g is not None:
                mask = mask & (b_minus_g <= int(self.max_b_minus_g))
            if self.min_b_minus_g is not None:
                mask = mask & (b_minus_g >= int(self.min_b_minus_g))
        return mask


@dataclass(frozen=True)
class SingleTileStyle:
    """Visual color signature for a single floor-tile style (usable as path or task-spot tile)."""

    name: str
    label_zh: str
    ranges: tuple[TileColorRange, ...]
    # Live CIE Lab anchor tolerances when this style is the path tile (see `TilePreset`).
    lab_a_tol: int = 17
    lab_b_tol: int = 17
    lab_b_gate: int = 25


@dataclass(frozen=True)
class TilePreset:
    """Configurable visual signature pair for `(path_tile, chop_tile)`.

    `lab_a_tol` / `lab_b_tol` bound the Lab extension around the live under-foot anchor, and `lab_b_gate` is
    how far from the anchor's `b` an HSV path match may still sit before it is dropped as a cross-time match.
    """

    name: str
    label_zh: str
    path_ranges: tuple[TileColorRange, ...]
    chop_ranges: tuple[TileColorRange, ...]
    chop_min_component_area: int = 320
    chop_max_component_area: int = 16000
    lab_a_tol: int = 17
    lab_b_tol: int = 17
    lab_b_gate: int = 25


DEFAULT_PATH_TILE_NAME = "square_stone"
DEFAULT_CHOP_TILE_NAME = "tan_square"
DEFAULT_TILE_PRESET_NAME = "fan_stone_tan"

# Independently selectable single-tile catalog (calibrated across 24h Day, Sunset & Night on Island & Home Planet):
# - `fan_stone` (build menu "扇形拼砖路"): cool blue-grey fan stone in daylight (`H in [36, 118], S in [10, 76], V in [92, 228]`)
#   plus slate-blue / lavender / moonlit blue stone at sunset & night (`H in [100, 168], S in [18, 196], V in [82, 228]`).
# - `tan_square` (build menu "原始沙土路"): golden-tan square in daylight (`H in [15, 25], S in [98, 232], V in [92, 238], G - R <= -25`),
#   sunset & lantern-lit warm tan (`H in [7, 16], S in [88, 166], V in [88, 188], G - R <= -24`),
#   and cold-moonlit mocha/grey-brown tan at night (`H in [173..179, 0..8], S in [40, 72], V in [66, 96]`).
# - `square_stone`: the build menu's grey "四方砖路" (swatch `S 6-17, V 136-191, G - R ~ -3, B - R ~ -8`).
#   In game (12-11 daytime run) the same stone reads two ways: in tree shade a cool blue-grey (`H 80-99,
#   S 15-34, V 76-130, G - R 8..14, B - R 3..16`), in direct sun a warm beige (`H 23-27, S 56-67, V 160-207,
#   G - R -12..-5, B - R -50..-40`). Lab `a` stays at `122..127` in both, so its Lab extension is kept tight
#   (`a +-6`, `b +-10`: the wide default caught the pond rim), and the `b` gate is widened to span both lights.
#   At dusk and night (12-11 evening runs) it turns a saturated dark blue (`H 105-110, S 130-185, V 48-158,
#   B - R >= 43, B - G >= 26`) while the tan task tile turns the grey-green of its daytime shade (`H 42-80, S 21-46`), so the
#   grey and beige rules are day-only and a night-only blue rule takes over (see `TileColorRange.lighting`).
# In-game build-menu icons for the selectable styles live in `resource/icons/tree_chopping/<name>.png`.
TILE_STYLES: dict[str, SingleTileStyle] = {
    "square_stone": SingleTileStyle(
        name="square_stone",
        label_zh="四方砖路",
        ranges=(
            # Neutral / shaded cool grey (also the build-menu swatch).
            TileColorRange(
                h_min=0,
                h_max=179,
                s_min=0,
                s_max=50,
                v_min=70,
                v_max=226,
                min_g_minus_r=-18,
                max_g_minus_r=16,
                min_b_minus_r=-32,
                lighting=TILE_LIGHTING_DAY,
            ),
            # Sunlit warm beige. Kept off the tan task tile (`S 127-145, G - R -37..-27`) and the peach beach
            # sand (`H 12-14, S 119-127, G - R ~ -66`).
            TileColorRange(
                h_min=18,
                h_max=32,
                s_min=36,
                s_max=80,
                v_min=135,
                v_max=230,
                min_g_minus_r=-16,
                max_g_minus_r=-1,
                min_b_minus_r=-62,
                lighting=TILE_LIGHTING_DAY,
            ),
            # Moonlit dark blue (`H 105-110, B - G 26-47`). Night grass (`B - R <= 6`), the pond (`B - G <= 5`) and
            # the dark teal conifer crowns of the 17:57 dusk run (`H 97-99, S ~210, B - G ~10`) stay off it.
            TileColorRange(
                h_min=100,
                h_max=120,
                s_min=70,
                s_max=215,
                v_min=36,
                v_max=200,
                min_b_minus_r=30,
                min_b_minus_g=20,
                lighting=TILE_LIGHTING_NIGHT,
            ),
        ),
        lab_a_tol=6,
        lab_b_tol=10,
        lab_b_gate=30,
    ),
    "fan_stone": SingleTileStyle(
        name="fan_stone",
        label_zh="扇形拼砖路",
        ranges=(
            TileColorRange(
                h_min=36,
                h_max=118,
                s_min=10,
                s_max=76,
                v_min=92,
                v_max=228,
                min_g_minus_r=-4,
                min_b_minus_r=-4,
            ),
            TileColorRange(
                h_min=112,
                h_max=168,
                s_min=18,
                s_max=115,
                v_min=114,
                v_max=228,
                min_g_minus_r=-22,
            ),
            TileColorRange(
                h_min=103,
                h_max=122,
                s_min=35,
                s_max=248,
                v_min=96,
                v_max=255,  # Low evening sun blows the cyan stone up to `V=233..255`.
                min_g_minus_r=10,
            ),
        ),
    ),
    "tan_square": SingleTileStyle(
        name="tan_square",
        label_zh="原始沙土路",
        ranges=(
            TileColorRange(
                h_min=15,
                h_max=25,
                s_min=98,
                s_max=232,
                v_min=92,
                v_max=238,
                max_g_minus_r=-25,
            ),
            TileColorRange(
                h_min=7,
                h_max=16,
                s_min=88,
                s_max=166,
                v_min=88,
                v_max=188,
                max_g_minus_r=-24,
            ),
            TileColorRange(
                h_min=173,
                h_max=8,
                s_min=40,
                s_max=72,
                v_min=66,
                v_max=96,
                min_g_minus_r=-25,
                max_g_minus_r=-11,
            ),
            TileColorRange(
                h_min=168,
                h_max=92,
                s_min=12,
                s_max=54,
                v_min=46,
                v_max=138,
                min_g_minus_r=-18,
                max_g_minus_r=14,
                max_b_minus_g=4,
            ),
        ),
    ),
}

TILE_PRESETS: dict[str, TilePreset] = {
    "fan_stone_tan": TilePreset(
        name="fan_stone_tan",
        label_zh="扇形拼砖路（路径）+ 原始沙土路（任务点）",
        path_ranges=TILE_STYLES["fan_stone"].ranges,
        chop_ranges=TILE_STYLES["tan_square"].ranges,
    ),
    "square_stone_tan": TilePreset(
        name="square_stone_tan",
        label_zh="四方砖路（路径）+ 原始沙土路（任务点）",
        path_ranges=TILE_STYLES["square_stone"].ranges,
        chop_ranges=TILE_STYLES["tan_square"].ranges,
        lab_a_tol=TILE_STYLES["square_stone"].lab_a_tol,
        lab_b_tol=TILE_STYLES["square_stone"].lab_b_tol,
        lab_b_gate=TILE_STYLES["square_stone"].lab_b_gate,
    ),
}


def parse_custom_hsv_ranges(spec: str | None) -> tuple[TileColorRange, ...]:
    """Parse user custom HSV text like `'38-108, 14-68, 135-226'` (supports `;` for multi-range)."""
    text = str(spec or "").strip()
    if not text:
        return ()
    parsed: list[TileColorRange] = []
    for group in text.split(";"):
        group = group.strip()
        if not group:
            continue
        parts = [p.strip() for p in group.split(",")]
        if len(parts) != 3:
            raise ValueError(f"HSV 色域格式无效（应为 'H最小-H最大, S最小-S最大, V最小-V最大'）：{group}")
        bounds: list[tuple[int, int]] = []
        for idx, token in enumerate(parts):
            max_cap = 179 if idx == 0 else 255
            if "-" not in token:
                val = max(0, min(max_cap, int(token)))
                bounds.append((val, val))
            else:
                lo_s, hi_s = token.split("-", 1)
                lo = max(0, min(max_cap, int(lo_s.strip())))
                hi = max(0, min(max_cap, int(hi_s.strip())))
                if idx > 0 and lo > hi:
                    lo, hi = hi, lo
                bounds.append((lo, hi))
        parsed.append(
            TileColorRange(
                h_min=bounds[0][0],
                h_max=bounds[0][1],
                s_min=bounds[1][0],
                s_max=bounds[1][1],
                v_min=bounds[2][0],
                v_max=bounds[2][1],
            )
        )
    return tuple(parsed)


def build_tile_preset(
    *,
    path_tile: str | None = None,
    chop_tile: str | None = None,
    custom_path_hsv: str | None = None,
    custom_chop_hsv: str | None = None,
    fallback_preset: str | TilePreset | Mapping[str, Any] | None = None,
) -> TilePreset:
    """Compose a `TilePreset` from independent `path_tile` & `chop_tile` selections or custom HSV."""
    if not path_tile and not chop_tile and not custom_path_hsv and not custom_chop_hsv:
        return resolve_tile_preset(fallback_preset)

    p_key = str(path_tile or DEFAULT_PATH_TILE_NAME).strip()
    c_key = str(chop_tile or DEFAULT_CHOP_TILE_NAME).strip()

    lab_style: SingleTileStyle | None = None
    if p_key == "custom":
        p_ranges = parse_custom_hsv_ranges(custom_path_hsv)
        if not p_ranges:
            lab_style = TILE_STYLES[DEFAULT_PATH_TILE_NAME]
            p_ranges = lab_style.ranges
        p_label = f"自定义({str(custom_path_hsv or '').strip() or '默认'})"
    else:
        lab_style = TILE_STYLES.get(p_key, TILE_STYLES[DEFAULT_PATH_TILE_NAME])
        p_ranges = lab_style.ranges
        p_label = lab_style.label_zh
    # A custom HSV range keeps the generic Lab tolerances; a built-in style brings its own.
    lab_kwargs = (
        {"lab_a_tol": lab_style.lab_a_tol, "lab_b_tol": lab_style.lab_b_tol, "lab_b_gate": lab_style.lab_b_gate}
        if lab_style is not None
        else {}
    )

    if c_key == "custom":
        c_ranges = parse_custom_hsv_ranges(custom_chop_hsv) or TILE_STYLES[DEFAULT_CHOP_TILE_NAME].ranges
        c_label = f"自定义({str(custom_chop_hsv or '').strip() or '默认'})"
    else:
        c_style = TILE_STYLES.get(c_key, TILE_STYLES[DEFAULT_CHOP_TILE_NAME])
        c_ranges = c_style.ranges
        c_label = c_style.label_zh

    return TilePreset(
        name=f"{p_key}__{c_key}",
        label_zh=f"{p_label}（寻路）+ {c_label}（任务点）",
        path_ranges=p_ranges,
        chop_ranges=c_ranges,
        **lab_kwargs,
    )


def _parse_color_range_dict(raw: Mapping[str, Any]) -> TileColorRange:
    return TileColorRange(
        h_min=int(raw.get("h_min", 0)),
        h_max=int(raw.get("h_max", 179)),
        s_min=int(raw.get("s_min", 0)),
        s_max=int(raw.get("s_max", 255)),
        v_min=int(raw.get("v_min", 0)),
        v_max=int(raw.get("v_max", 255)),
        min_g_minus_r=(None if raw.get("min_g_minus_r") is None else int(raw["min_g_minus_r"])),
        max_g_minus_r=(None if raw.get("max_g_minus_r") is None else int(raw["max_g_minus_r"])),
    )


def resolve_tile_preset(
    preset_spec: str | TilePreset | Mapping[str, Any] | None = None,
) -> TilePreset:
    """Resolve a `TilePreset` by name, instance, or custom dict override from `custom_action_param`."""
    if isinstance(preset_spec, TilePreset):
        return preset_spec
    if isinstance(preset_spec, Mapping):
        spec = cast(Mapping[str, Any], preset_spec)
        base_name = str(spec.get("base", DEFAULT_TILE_PRESET_NAME))
        base = TILE_PRESETS.get(base_name, TILE_PRESETS[DEFAULT_TILE_PRESET_NAME])
        raw_path = spec.get("path_ranges")
        raw_chop = spec.get("chop_ranges")
        path_ranges = (
            tuple(_parse_color_range_dict(cast(Mapping[str, Any], item)) for item in raw_path if isinstance(item, Mapping))
            if isinstance(raw_path, (list, tuple)) and raw_path
            else base.path_ranges
        )
        chop_ranges = (
            tuple(_parse_color_range_dict(cast(Mapping[str, Any], item)) for item in raw_chop if isinstance(item, Mapping))
            if isinstance(raw_chop, (list, tuple)) and raw_chop
            else base.chop_ranges
        )
        return TilePreset(
            name=str(spec.get("name", "custom")),
            label_zh=str(spec.get("label_zh", "自定义地砖配色")),
            path_ranges=path_ranges,
            chop_ranges=chop_ranges,
            chop_min_component_area=int(
                spec.get("chop_min_component_area", base.chop_min_component_area)
            ),
            chop_max_component_area=int(
                spec.get("chop_max_component_area", base.chop_max_component_area)
            ),
            lab_a_tol=base.lab_a_tol,
            lab_b_tol=base.lab_b_tol,
            lab_b_gate=base.lab_b_gate,
        )
    key = str(preset_spec or DEFAULT_TILE_PRESET_NAME).strip()
    return TILE_PRESETS.get(key, TILE_PRESETS[DEFAULT_TILE_PRESET_NAME])


def build_chop_hud_mask(h: int, w: int) -> Frame:
    """Return uint8 mask (`255` = static HUD corner to ignore) for normalized `1280x720` frames."""
    hud = np.zeros((h, w), dtype=np.uint8)
    sy = h / 720.0
    sx = w / 1280.0
    hud[: max(1, int(round(92 * sy))), :] = 255
    hud[: max(1, int(round(270 * sy))), : max(1, int(round(384 * sx)))] = 255
    hud[min(h, int(round(615 * sy))) :, : max(1, int(round(225 * sx)))] = 255
    hud[min(h, int(round(520 * sy))) :, min(w, int(round(955 * sx))) :] = 255
    return hud


def build_player_sprite_mask(h: int, w: int) -> Frame:
    """Return uint8 mask (`255` = 3D character head/torso/boots silhouette) in normalized `1280x720`.

    Prevents yellow/tan/orange player outfits (e.g. dinosaur costume at sunset) from ever generating
    false task-spot (`chop`) tile detections around the character's head or feet while preserving the
    outer left/right/bottom perimeter of any real chop tile under the player's feet.
    """
    mask = np.zeros((h, w), dtype=np.uint8)
    sy = h / 720.0
    sx = w / 1280.0
    mask[
        max(0, int(round(306 * sy))) : min(h, int(round(395 * sy))),
        max(0, int(round(609 * sx))) : min(w, int(round(679 * sx))),
    ] = 255
    mask[
        max(0, int(round(395 * sy))) : min(h, int(round(459 * sy))),
        max(0, int(round(607 * sx))) : min(w, int(round(664 * sx))),
    ] = 255
    return mask


@dataclass(frozen=True)
class CellObservation:
    """Classification and pixel geometry of a single 1x1 grid cell window."""

    kind: str  # "none" | "path" | "chop"
    path_ratio: float
    chop_ratio: float
    canopy_ratio: float
    window_center_xy: tuple[int, int]
    centroid_xy: tuple[float, float] | None


@dataclass(frozen=True)
class TileGridSnapshot:
    """Full 2D neighborhood observation around the player's standing tile `(640, 455)`."""

    center: CellObservation
    neighbors: dict[str, CellObservation]
    far_ahead_tile_ratio: dict[str, float]
    horizontal_ribbon_y: float | None
    vertical_ribbon_x: float | None
    nearest_chop_xy: tuple[float, float] | None
    nearest_chop_dist: float | None
    branch_reach_px: dict[str, int] | None = None

    @property
    def any_tile_visible(self) -> bool:
        if self.center.kind != "none":
            return True
        if self.nearest_chop_dist is not None and self.nearest_chop_dist <= 150.0:
            return True
        return any(obs.kind != "none" for obs in self.neighbors.values())


@dataclass(frozen=True)
class TileWaypoint:
    """360-degree continuous pursuit target around `PLAYER_TILE_CENTER_XY`."""

    kind: str  # "chop" | "path" | "canopy"
    target_xy: tuple[float, float]
    dir_xy: tuple[float, float]
    distance_px: float
    area_px: int
    far_ahead: bool = True


CALIBRATION_NEAREST_PX: int = 1500
# Lighting vote: path-rule pixels of each light inside this disc around the feet. The night rule is specific
# (<= 26 px of it by day, 12-11 runs) while the day rules also catch grey things at night: the task tiles (left out
# of the day vote: at a start right beside a chop pair they outnumbered the short road in view), rocks, the
# costume. So night wins on a plain majority and day only when the night rule is nearly absent.
LIGHTING_VOTE_RADIUS_PX: int = 175
LIGHTING_VOTE_MIN_PX: int = 300
LIGHTING_DAY_MAX_NIGHT_SHARE: float = 0.125


@dataclass(frozen=True)
class TileLabCalibration:
    """Dynamic CIE Lab under-foot anchor sampled from the live main-road tile at current time-of-day."""

    l_ref: int
    a_ref: int
    b_ref: int
    enable_relative_tan_chop: bool = True
    # `"day"` / `"night"` when the path style has light-specific rules and the road under the feet decided it.
    lighting: str | None = None


def _uses_default_fan_tan_pair(resolved: TilePreset) -> bool:
    return (
        resolved.path_ranges == TILE_STYLES["fan_stone"].ranges
        and resolved.chop_ranges == TILE_STYLES["tan_square"].ranges
    )


def _has_lighting_rules(ranges: tuple[TileColorRange, ...]) -> bool:
    return any(rng.lighting != TILE_LIGHTING_ANY for rng in ranges)


def active_path_ranges(resolved: TilePreset, lighting: str | None) -> tuple[TileColorRange, ...]:
    """Path rules in force under `lighting` (all of them while the lighting is unknown)."""
    if lighting is None:
        return resolved.path_ranges
    return tuple(rng for rng in resolved.path_ranges if rng.lighting in (TILE_LIGHTING_ANY, lighting))


def _detect_path_lighting_hsv(
    hsv: Frame,
    bgr: Frame,
    resolved: TilePreset,
    origin_xy: tuple[int, int],
) -> str | None:
    if not _has_lighting_rules(resolved.path_ranges):
        return None
    h, w = hsv.shape[:2]
    sx = w / 1280.0
    sy = h / 720.0
    ox = int(round(origin_xy[0] * sx))
    oy = int(round(origin_xy[1] * sy))
    r = int(round(LIGHTING_VOTE_RADIUS_PX * max(sx, sy)))
    y0, y1 = max(0, oy - r), min(h, oy + r + 1)
    x0, x1 = max(0, ox - r), min(w, ox + r + 1)
    if y1 <= y0 or x1 <= x0:
        return None
    hsv_w = hsv[y0:y1, x0:x1]
    bgr_w = bgr[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    usable = (build_chop_hud_mask(h, w) == 0) & (build_player_sprite_mask(h, w) == 0)
    usable = usable[y0:y1, x0:x1] & (((xx - ox) ** 2 + (yy - oy) ** 2) <= r * r)
    task_tile = np.zeros(usable.shape, dtype=bool)
    for rng in resolved.chop_ranges:
        task_tile |= rng.match(hsv_w, bgr_w)
    votes: dict[str, int] = {}
    for light in (TILE_LIGHTING_DAY, TILE_LIGHTING_NIGHT):
        hit = np.zeros(usable.shape, dtype=bool)
        for rng in resolved.path_ranges:
            if rng.lighting == light:
                hit |= rng.match(hsv_w, bgr_w)
        if light == TILE_LIGHTING_DAY:
            hit &= ~task_tile
        votes[light] = int(np.count_nonzero(hit & usable))
    min_px = max(1, int(round(LIGHTING_VOTE_MIN_PX * sx * sy)))
    day, night = votes[TILE_LIGHTING_DAY], votes[TILE_LIGHTING_NIGHT]
    if night >= min_px and night >= day:
        return TILE_LIGHTING_NIGHT
    if day >= min_px and night <= LIGHTING_DAY_MAX_NIGHT_SHARE * day:
        return TILE_LIGHTING_DAY
    return None


def detect_path_lighting(
    frame: Frame | None,
    preset: TilePreset | str | Mapping[str, Any] | None = None,
    *,
    origin_xy: tuple[int, int] = PLAYER_TILE_CENTER_XY,
) -> str | None:
    """Read `"day"` / `"night"` off the road around the feet, for path styles with light-specific rules.

    Returns `None` when the style has no such rules, or when neither light clearly wins (dusk, no road in
    view): then every rule stays on, as before.
    """
    if frame is None or frame.ndim != 3 or not frame.size:
        return None
    resolved = resolve_tile_preset(preset)
    bgr = frame[:, :, :3]
    return _detect_path_lighting_hsv(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), bgr, resolved, origin_xy)


def calibrate_path_lab_anchor(
    frame: Frame | None,
    preset: TilePreset | str | Mapping[str, Any] | None = None,
    *,
    origin_xy: tuple[int, int] = PLAYER_TILE_CENTER_XY,
    column_half_width: int | None = None,
) -> TileLabCalibration | None:
    """Sample live CIE Lab `(L, a, b)` of the main-road (`path`) tile near the player's feet.

    Only the `CALIBRATION_NEAREST_PX` road-colored pixels closest to the feet vote: the character stands on
    the road, so a large look-alike area a tile or more away (e.g. lavender beach sand matching the
    night-stone rule) can never outvote the road just by covering more of the disc.
    With `column_half_width`, only the vertical road column `|x - origin_x| <= column_half_width` is sampled.
    """
    if frame is None or frame.ndim != 3 or not frame.size:
        return None
    resolved = resolve_tile_preset(preset)
    h, w = frame.shape[:2]
    bgr = frame[:, :, :3]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hud_ok = build_chop_hud_mask(h, w) == 0
    player_ok = build_player_sprite_mask(h, w) == 0
    lighting = _detect_path_lighting_hsv(hsv, bgr, resolved, origin_xy)

    seed = np.zeros((h, w), dtype=bool)
    for rng in active_path_ranges(resolved, lighting):
        seed |= rng.match(hsv, bgr)
    seed &= hud_ok & player_ok

    sx = w / 1280.0
    sy = h / 720.0
    ox = int(round(origin_xy[0] * sx))
    oy = int(round(origin_xy[1] * sy))
    yy, xx = np.ogrid[:h, :w]
    near = ((xx - ox) ** 2 + (yy - oy) ** 2) <= float((175.0 * max(sx, sy)) ** 2)
    if column_half_width is not None:
        near = near & (np.abs(xx - ox) <= int(round(float(column_half_width) * sx)))
    pts = seed & near
    if int(np.count_nonzero(pts)) < (120 if column_half_width is not None else 180):
        return None

    ys, xs = np.nonzero(pts)
    keep = max(1, int(round(CALIBRATION_NEAREST_PX * sx * sy)))
    if ys.size > keep:
        d2 = (xs.astype(np.int64) - ox) ** 2 + (ys.astype(np.int64) - oy) ** 2
        nearest = np.argpartition(d2, keep - 1)[:keep]
        ys, xs = ys[nearest], xs[nearest]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    samples = lab[ys, xs]
    l_med = int(round(float(np.median(samples[:, 0]))))
    a_med = int(round(float(np.median(samples[:, 1]))))
    b_med = int(round(float(np.median(samples[:, 2]))))
    return TileLabCalibration(
        l_ref=l_med,
        a_ref=a_med,
        b_ref=b_med,
        enable_relative_tan_chop=_uses_default_fan_tan_pair(resolved),
        lighting=lighting,
    )


_SEGMENT_CACHE = FrameCache[tuple[Frame, Frame, Frame]](capacity=3)


def segment_tiles_and_canopy(
    frame: Frame,
    preset: TilePreset | str | Mapping[str, Any] | None = None,
    *,
    calibration: TileLabCalibration | None = None,
) -> tuple[Frame, Frame, Frame]:
    """Return `(path_mask, chop_mask, canopy_mask)` as read-only `uint8` (`0`/`255`) arrays.

    Results for the last few frames are cached, so the several per-frame analyses in one loop iteration
    share a single (~100 ms) segmentation. The cache key is a checksum of every pixel (~1 ms at 720p):
    capture buffers are reused between frames, so neither the buffer address nor a sparse pixel sample
    can tell a new frame from the previous one.
    """
    resolved = resolve_tile_preset(preset)
    return _SEGMENT_CACHE.get_or_compute(
        frame,
        (resolved, calibration),
        lambda: _segment_tiles_and_canopy_uncached(frame, resolved, calibration=calibration),
    )


def _segment_tiles_and_canopy_uncached(
    frame: Frame,
    preset: TilePreset | str | Mapping[str, Any] | None = None,
    *,
    calibration: TileLabCalibration | None = None,
) -> tuple[Frame, Frame, Frame]:
    """Return `(path_mask, chop_mask, canopy_mask)` as `uint8` (`0`/`255`) arrays."""
    resolved = resolve_tile_preset(preset)
    h, w = frame.shape[:2]
    bgr = frame[:, :, :3]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hud = build_chop_hud_mask(h, w) == 0
    player_free = build_player_sprite_mask(h, w) == 0

    lighting = calibration.lighting if calibration is not None else None
    if lighting is None:
        lighting = _detect_path_lighting_hsv(hsv, bgr, resolved, PLAYER_TILE_CENTER_XY)
    path_bool = np.zeros((h, w), dtype=bool)
    for rng in active_path_ranges(resolved, lighting):
        path_bool |= rng.match(hsv, bgr)
    path_bool &= hud

    chop_bool = np.zeros((h, w), dtype=bool)
    for rng in resolved.chop_ranges:
        chop_bool |= rng.match(hsv, bgr)

    hh, ss, vv = cv2.split(hsv)
    g_minus_r = np.subtract(bgr[:, :, 1], bgr[:, :, 2], dtype=np.int16)
    active_cal = calibration
    if active_cal is None and _uses_default_fan_tan_pair(resolved) and int(np.count_nonzero(path_bool)) >= 320:
        active_cal = calibrate_path_lab_anchor(frame, preset=resolved)

    if active_cal is not None:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.int16)
        l_ch, a_ch, b_ch = cv2.split(lab)
        # Reject out-of-time-of-day cross-matches (e.g. daytime low-S grey rule matching silver axe at night).
        path_bool &= np.abs(b_ch - int(active_cal.b_ref)) <= int(resolved.lab_b_gate)
        path_lab = (
            (np.abs(a_ch - int(active_cal.a_ref)) <= int(resolved.lab_a_tol))
            & (np.abs(b_ch - int(active_cal.b_ref)) <= int(resolved.lab_b_tol))
            & (np.abs(l_ch - int(active_cal.l_ref)) <= 58)
            & (a_ch >= 113)
            & hud
        )
        path_bool |= path_lab
        if active_cal.enable_relative_tan_chop:
            # Across all 24h lighting (dawn, noon, sunset, dusk, night, midnight), `tan_square.b - fan_stone.b`
            # stays invariantly in `[+22, +68]` with warm/neutral `b >= 128` and `B - G <= 4` (excluding trunks/beach).
            db = b_ch - int(active_cal.b_ref)
            b_minus_g = bgr[:, :, 0].astype(np.int16) - bgr[:, :, 1].astype(np.int16)
            warm_hi = (ss >= 58) & (a_ch >= 126) & ((hh <= 24) | (hh >= 169)) & (g_minus_r <= -12)
            cool_lo = (
                (ss < 58)
                & (a_ch >= 119)
                & ((hh <= 92) | (hh >= 168))
                & (g_minus_r >= -18)
                & (g_minus_r <= 14)
            )
            chop_lab = (
                (db >= 22)
                & (db <= 68)
                & (l_ch >= 42)
                & (b_ch >= 128)
                & (b_minus_g <= 4)
                & (warm_hi | cool_lo)
            )
            chop_bool |= chop_lab

    chop_bool &= hud & player_free & (~path_bool)

    # Sunlit lawn shares the canopy's hue/saturation but is far greener than red (`G - R 74..87`, crowns `32..63`):
    # without this guard most of the open grass read as canopy and steered the end-of-route peek (12-11 run).
    lawn_green = g_minus_r >= _LAWN_MIN_G_MINUS_R
    # Separate emerald/teal tree canopies across 24h from nighttime (`H=42..50`) and deep-midnight (`H=60..72, V<62`) grass.
    canopy_bool = (
        (
            (
                (vv >= 62) & (vv <= 178) & (hh >= 51) & (hh <= _CANOPY_H_MAX) & (ss >= _CANOPY_S_MIN) & (ss <= 185)
                & ~lawn_green
            )
            | ((vv >= 108) & (vv <= 178) & (hh >= 45) & (hh <= 50) & (ss >= 75) & (ss <= 142))
            | ((vv >= 22) & (vv < 62) & (hh >= 51) & (hh <= 59) & (ss >= 80) & (ss <= 185))
            | ((vv >= 18) & (vv < 62) & (hh >= 73) & (hh <= 104) & (ss >= _CANOPY_S_MIN) & (ss <= 210))
        )
        & hud
        & (~path_bool)
        & (~chop_bool)
    )

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    raw_path = cv2.morphologyEx(path_bool.astype(np.uint8) * 255, cv2.MORPH_OPEN, k_open)
    raw_path = cv2.morphologyEx(raw_path, cv2.MORPH_CLOSE, k_close)
    num_p, labels_p, stats_p, _ = cv2.connectedComponentsWithStats(raw_path)
    path_mask = np.zeros_like(raw_path)
    for lp in range(1, num_p):
        if int(stats_p[lp, cv2.CC_STAT_AREA]) >= 220:
            path_mask[labels_p == lp] = 255

    raw_chop = cv2.morphologyEx(chop_bool.astype(np.uint8) * 255, cv2.MORPH_OPEN, k_open)
    raw_chop = cv2.morphologyEx(raw_chop, cv2.MORPH_CLOSE, k_close)

    sx = w / 1280.0
    sy = h / 720.0
    ox = int(round(PLAYER_TILE_CENTER_XY[0] * sx))
    oy = int(round(PLAYER_TILE_CENTER_XY[1] * sy))
    has_path = int(np.count_nonzero(path_mask)) >= 500
    if has_path:
        inv_path = np.where(path_mask > 0, np.uint8(0), np.uint8(255))
        near_zone = cv2.distanceTransform(inv_path, cv2.DIST_L2, 3) <= float(75.0 * max(sx, sy))
        yy, xx = np.ogrid[:h, :w]
        near_zone = near_zone | (((xx - ox) ** 2 + (yy - oy) ** 2) <= float(84 ** 2))
    else:
        near_zone = None

    # Filter chop components by 1x1 tile area bounds and reject one-sided held axe-blade silhouettes.
    num, labels, stats, cents = cv2.connectedComponentsWithStats(raw_chop)
    chop_mask = np.zeros_like(raw_chop)
    base_min_a = max(40, int(resolved.chop_min_component_area))
    max_a = max(base_min_a + 1, int(resolved.chop_max_component_area))

    candidates: list[tuple[int, int, int, int, float, float]] = []
    for lbl in range(1, num):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        ccx, ccy = float(cents[lbl][0]), float(cents[lbl][1])
        in_player_column = (
            abs(ccx - float(ox)) <= 84.0 * sx
            and (float(oy) - 145.0 * sy) <= ccy <= (float(oy) + 48.0 * sy)
        )
        eff_min_a = min(base_min_a, 135) if in_player_column else base_min_a
        if eff_min_a <= area <= max_a and bw <= 165 and bh <= 145:
            comp = labels == lbl
            if near_zone is not None and not np.any(comp & near_zone):
                continue
            candidates.append((lbl, area, bw, bh, ccx, ccy))

    for lbl, area, bw, _bh, ccx, ccy in candidates:
        # Held grey axe blade sticks out on only ONE side of the character head (`x=570..609` or `679..714`).
        in_weapon_zone = (
            566.0 * sx <= ccx <= 716.0 * sx
            and 308.0 * sy <= ccy <= 406.0 * sy
            and area < int(920 * sx * sy)
            and bw <= int(46 * sx)
        )
        if in_weapon_zone:
            has_opposite_flank = any(
                other_lbl != lbl
                and abs(other_cy - ccy) <= 32.0 * sy
                and (other_cx - float(ox)) * (ccx - float(ox)) < -100.0 * (sx ** 2)
                for other_lbl, _oa, _obw, _obh, other_cx, other_cy in candidates
            )
            if not has_opposite_flank:
                continue
        chop_mask[labels == lbl] = 255

    canopy_mask = canopy_bool.astype(np.uint8) * 255
    freeze_masks(path_mask, chop_mask, canopy_mask)
    return (path_mask, chop_mask, canopy_mask)


def _mask_centroid_in_box(
    mask: Frame,
    cx: int,
    cy: int,
    half_w: int,
    half_h: int,
    *,
    min_pixels: int = 40,
) -> tuple[float, float] | None:
    h, w = mask.shape[:2]
    x0, x1 = max(0, cx - half_w), min(w, cx + half_w)
    y0, y1 = max(0, cy - half_h), min(h, cy + half_h)
    if x1 <= x0 or y1 <= y0:
        return None
    ys, xs = np.nonzero(mask[y0:y1, x0:x1])
    if xs.size < min_pixels:
        return None
    return (float(x0) + float(np.mean(xs)), float(y0) + float(np.mean(ys)))


def _mask_bbox_center_in_box(
    mask: Frame,
    cx: int,
    cy: int,
    half_w: int,
    half_h: int,
    *,
    min_pixels: int = 40,
) -> tuple[float, float] | None:
    """Estimate geometric center of a 1x1 tile using 5th/95th percentile outer bounds.

    Unlike raw pixel-mass `mean()`, outer percentile bounds remain centered on `(cx, cy)` even when
    the player sprite mask or overhanging tree canopy occludes the upper-middle interior of the tile.
    """
    h, w = mask.shape[:2]
    x0, x1 = max(0, cx - half_w), min(w, cx + half_w)
    y0, y1 = max(0, cy - half_h), min(h, cy + half_h)
    if x1 <= x0 or y1 <= y0:
        return None
    ys, xs = np.nonzero(mask[y0:y1, x0:x1])
    if xs.size < min_pixels:
        return None
    px5, px95 = np.percentile(xs, [5, 95])
    py5, py95 = np.percentile(ys, [5, 95])
    return (float(x0) + 0.5 * float(px5 + px95), float(y0) + 0.5 * float(py5 + py95))


def _observe_cell(
    path_mask: Frame,
    chop_mask: Frame,
    canopy_mask: Frame,
    cx: int,
    cy: int,
    half_w: int,
    half_h: int,
    *,
    chop_min_ratio: float,
    path_min_ratio: float,
) -> CellObservation:
    h, w = path_mask.shape[:2]
    x0, x1 = max(0, cx - half_w), min(w, cx + half_w)
    y0, y1 = max(0, cy - half_h), min(h, cy + half_h)
    area = float(max(1, (x1 - x0) * (y1 - y0)))
    p_cnt = int(np.count_nonzero(path_mask[y0:y1, x0:x1]))
    c_cnt = int(np.count_nonzero(chop_mask[y0:y1, x0:x1]))
    f_cnt = int(np.count_nonzero(canopy_mask[y0:y1, x0:x1]))
    p_ratio = p_cnt / area
    c_ratio = c_cnt / area
    f_ratio = f_cnt / area

    if c_ratio >= chop_min_ratio and c_ratio >= p_ratio * 0.75:
        kind = "chop"
        centroid = _mask_bbox_center_in_box(
            chop_mask,
            cx,
            cy,
            max(half_w, HOMING_SEARCH_HALF_SIZE[0]),
            max(half_h, HOMING_SEARCH_HALF_SIZE[1]),
        )
    elif p_ratio >= path_min_ratio:
        kind = "path"
        centroid = _mask_centroid_in_box(path_mask, cx, cy, half_w + 6, half_h + 6)
    else:
        kind = "none"
        centroid = None

    return CellObservation(
        kind=kind,
        path_ratio=p_ratio,
        chop_ratio=c_ratio,
        canopy_ratio=f_ratio,
        window_center_xy=(cx, cy),
        centroid_xy=centroid,
    )


def _observe_cardinal_corridor(
    path_mask: Frame,
    chop_mask: Frame,
    canopy_mask: Frame,
    d_name: str,
    ox: int,
    oy: int,
    step_x: int,
    step_y: int,
) -> CellObservation:
    """Scan a continuous gap-free 4-way cardinal corridor (`36..148 px`) from `(ox, oy)`."""
    h, w = path_mask.shape[:2]
    gx, gy = DIR_GRID_DELTA[d_name]
    nom_cx = ox + gx * step_x
    nom_cy = oy + gy * step_y

    if d_name == "east":
        x0, x1 = min(w, ox + 46), min(w, ox + 136)
        y0, y1 = max(0, oy - 34), min(h, oy + 32)
    elif d_name == "west":
        x0, x1 = max(0, ox - 136), max(0, ox - 46)
        y0, y1 = max(0, oy - 34), min(h, oy + 32)
    elif d_name == "south":
        x0, x1 = max(0, ox - 52), min(w, ox + 52)
        y0, y1 = min(h, oy + 38), min(h, oy + 112)
    else:  # "north"
        x0, x1 = max(0, ox - 54), min(w, ox + 54)
        y0, y1 = max(0, oy - 112), max(0, oy - 40)

    area = float(max(1, (x1 - x0) * (y1 - y0)))
    if x1 <= x0 or y1 <= y0:
        return CellObservation("none", 0.0, 0.0, 0.0, (nom_cx, nom_cy), None)

    p_sub = path_mask[y0:y1, x0:x1]
    c_sub = chop_mask[y0:y1, x0:x1]
    f_sub = canopy_mask[y0:y1, x0:x1]
    p_cnt = int(np.count_nonzero(p_sub))
    c_cnt = int(np.count_nonzero(c_sub))
    f_cnt = int(np.count_nonzero(f_sub))
    p_ratio = p_cnt / area
    c_ratio = c_cnt / area
    f_ratio = f_cnt / area

    # 1. Check if a distinct chop-tile component lies ahead along this cardinal corridor.
    # For 'north', allow >= 180 px because the player head mask covers the middle of the north tile.
    min_c_cnt = 180 if d_name == "north" else 260
    if c_cnt >= min_c_cnt:
        ys_c, xs_c = np.nonzero(c_sub)
        px5, px95 = np.percentile(xs_c, [5, 95])
        py5, py95 = np.percentile(ys_c, [5, 95])
        ccx = float(x0) + 0.5 * float(px5 + px95)
        ccy = float(y0) + 0.5 * float(py5 + py95)
        along = (ccx - ox) * gx + (ccy - oy) * gy
        if along >= 48.0 and c_cnt >= int(p_cnt * 0.42):
            refined = _mask_bbox_center_in_box(
                chop_mask,
                int(round(ccx)),
                int(round(ccy)),
                HOMING_SEARCH_HALF_SIZE[0],
                HOMING_SEARCH_HALF_SIZE[1],
            )
            final_cxy = refined or (ccx, ccy)
            perp_err_c = (
                abs(final_cxy[1] - float(oy))
                if d_name in ("east", "west")
                else abs(final_cxy[0] - float(ox))
            )
            max_perp_c = 28.0 if d_name in ("east", "west") else (48.0 if d_name == "north" else 36.0)
            if perp_err_c <= max_perp_c:
                return CellObservation(
                    kind="chop",
                    path_ratio=p_ratio,
                    chop_ratio=max(c_ratio, NEIGHBOR_CHOP_MIN_RATIO),
                    canopy_ratio=f_ratio,
                    window_center_xy=(nom_cx, nom_cy),
                    centroid_xy=final_cxy,
                )

    # 2. Check if a path tile extends into the true neighbor cell (>= 68 px X or >= 58 px Y beyond origin),
    # preventing the top/bottom edge (`y=400..450`) of an east-west tile from faking a north/south branch!
    # For 'north', also include `oy - 215 .. oy - 40` so a vertical road emerging above a wide dinosaur hood is seen.
    p_path_sub = path_mask[max(0, oy - 215) : y1, x0:x1] if d_name == "north" else p_sub
    p_path_y0 = max(0, oy - 215) if d_name == "north" else y0
    p_path_cnt = int(np.count_nonzero(p_path_sub))
    if p_path_cnt >= 260:
        ys_p, xs_p = np.nonzero(p_path_sub)
        pcx = float(x0) + float(np.mean(xs_p))
        pcy = float(p_path_y0) + float(np.mean(ys_p))
        if d_name == "east":
            reach = (float(x0) + float(np.percentile(xs_p, 92))) - float(ox)
            min_reach = 68.0
            along_p = pcx - float(ox)
            min_along_p = 56.0
        elif d_name == "west":
            reach = float(ox) - (float(x0) + float(np.percentile(xs_p, 8)))
            min_reach = 68.0
            along_p = float(ox) - pcx
            min_along_p = 56.0
        elif d_name == "south":
            reach = (float(p_path_y0) + float(np.percentile(ys_p, 92))) - float(oy)
            min_reach = 58.0
            along_p = pcy - float(oy)
            min_along_p = 48.0
        else:
            reach = float(oy) - (float(p_path_y0) + float(np.percentile(ys_p, 8)))
            min_reach = 58.0
            along_p = float(oy) - pcy
            min_along_p = 48.0

        if reach >= min_reach and along_p >= min_along_p:
            perp_err_p = (
                abs(pcy - float(oy))
                if d_name in ("east", "west")
                else abs(pcx - float(ox))
            )
            max_perp_p = 28.0 if d_name in ("east", "west") else (50.0 if d_name == "north" else 42.0)
            if perp_err_p <= max_perp_p:
                eff_p_ratio = max(p_ratio, float(p_path_cnt) / float(max(1, p_path_sub.size)), NEIGHBOR_PATH_MIN_RATIO)
                return CellObservation(
                    kind="path",
                    path_ratio=eff_p_ratio,
                    chop_ratio=c_ratio,
                    canopy_ratio=f_ratio,
                    window_center_xy=(nom_cx, nom_cy),
                    centroid_xy=(pcx, pcy),
                )

    return CellObservation(
        kind="none",
        path_ratio=p_ratio,
        chop_ratio=c_ratio,
        canopy_ratio=f_ratio,
        window_center_xy=(nom_cx, nom_cy),
        centroid_xy=None,
    )


def analyze_tile_grid(
    frame: Frame,
    preset: TilePreset | str | Mapping[str, Any] | None = None,
    *,
    origin_xy: tuple[int, int] = PLAYER_TILE_CENTER_XY,
    step_x: int = GRID_STEP_X,
    step_y: int = GRID_STEP_Y,
    calibration: TileLabCalibration | None = None,
) -> TileGridSnapshot:
    """Classify the player's current cell and 4 cardinal neighbors in normalized `1280x720`."""
    path_mask, chop_mask, canopy_mask = segment_tiles_and_canopy(
        frame,
        preset=preset,
        calibration=calibration,
    )
    ox, oy = int(origin_xy[0]), int(origin_xy[1])
    # The held axe blade beside the sprite must not read as a road tile north of the feet either.
    path_kept = drop_sprite_debris(path_mask > 0, (ox, oy))
    if np.count_nonzero(path_kept) != np.count_nonzero(path_mask):
        path_mask = np.where(path_kept, path_mask, 0).astype(path_mask.dtype)
    union_mask = cv2.bitwise_or(path_mask, chop_mask)
    h, w = union_mask.shape[:2]

    center_obs = _observe_cell(
        path_mask,
        chop_mask,
        canopy_mask,
        ox,
        oy,
        CENTER_CELL_HALF_SIZE[0],
        CENTER_CELL_HALF_SIZE[1],
        chop_min_ratio=CENTER_CHOP_MIN_RATIO,
        path_min_ratio=CENTER_PATH_MIN_RATIO,
    )
    # Reinforce standing chop-tile detection when player costume covers the inner center pixels.
    if center_obs.kind != "chop":
        on_chop, stand_xy = inspect_standing_chop_tile(
            frame,
            preset=preset,
            origin_xy=origin_xy,
            calibration=calibration,
        )
        if on_chop:
            center_obs = CellObservation(
                kind="chop",
                path_ratio=center_obs.path_ratio,
                chop_ratio=max(center_obs.chop_ratio, CENTER_CHOP_MIN_RATIO),
                canopy_ratio=center_obs.canopy_ratio,
                window_center_xy=(ox, oy),
                centroid_xy=stand_xy,
            )

    # Exclude the entire connected component(s) of the player's own standing chop tile from neighbor
    # corridor checks so a shifted standing tile's outer edge never masquerades as a new neighbor chop tile.
    neighbor_chop_mask = chop_mask
    if center_obs.kind == "chop":
        yy_f, xx_f = np.ogrid[:h, :w]
        stand_disk = ((xx_f - ox) ** 2 + (yy_f - oy) ** 2) <= float(52.0 ** 2)
        num_sc, labels_sc = cv2.connectedComponents(chop_mask)
        neighbor_chop_mask = chop_mask.copy()
        for lbl_sc in range(1, num_sc):
            comp_sc = labels_sc == lbl_sc
            if np.any(comp_sc & stand_disk):
                neighbor_chop_mask[comp_sc] = 0

    neighbors: dict[str, CellObservation] = {}
    far_ahead: dict[str, float] = {}
    branch_reach: dict[str, int] = {}
    for d_name, (gx, gy) in DIR_GRID_DELTA.items():
        neighbors[d_name] = _observe_cardinal_corridor(
            path_mask,
            neighbor_chop_mask,
            canopy_mask,
            d_name,
            ox,
            oy,
            step_x,
            step_y,
        )
        # Far-ahead check (~1.45 grid cells ahead) for zero-overshoot corner & endpoint deceleration.
        fx = int(round(ox + gx * step_x * 1.45))
        fy = int(round(oy + gy * step_y * 1.45))
        fx0, fx1 = max(0, fx - 34), min(w, fx + 34)
        fy0, fy1 = max(0, fy - 24), min(h, fy + 24)
        f_area = float(max(1, (fx1 - fx0) * (fy1 - fy0)))
        far_ahead[d_name] = (
            float(np.count_nonzero(union_mask[fy0:fy1, fx0:fx1])) / f_area
            if fx1 > fx0 and fy1 > fy0
            else 0.0
        )
        # Extended corridor reach (`0.8..3.8` cells out) to tie-break startup direction on mid-route starts.
        if d_name == "east":
            bx0, bx1 = min(w, ox + 42), min(w, ox + int(round(step_x * 3.8)))
            by0, by1 = max(0, oy - 40), min(h, oy + 40)
        elif d_name == "west":
            bx0, bx1 = max(0, ox - int(round(step_x * 3.8))), max(0, ox - 42)
            by0, by1 = max(0, oy - 40), min(h, oy + 40)
        elif d_name == "south":
            bx0, bx1 = max(0, ox - 50), min(w, ox + 50)
            by0, by1 = min(h, oy + 32), min(h, oy + int(round(step_y * 3.8)))
        else:
            bx0, bx1 = max(0, ox - 50), min(w, ox + 50)
            by0, by1 = max(0, oy - int(round(step_y * 3.8))), max(0, oy - 32)
        branch_reach[d_name] = (
            int(np.count_nonzero(union_mask[by0:by1, bx0:bx1]))
            if bx1 > bx0 and by1 > by0
            else 0
        )

    # In game the feet stand near the lower edge of their own tile, whose top edge reaches `oy-60`: a road
    # band only along the bottom of the north window is the player's own row (a horizontal road / corner leg
    # under the feet), not a road continuing north. A real north tile also fills the window's upper rows.
    north_obs = neighbors.get("north")
    if north_obs is not None and north_obs.kind == "path":
        ncx = int(round(north_obs.centroid_xy[0])) if north_obs.centroid_xy is not None else ox
        ux0, ux1 = max(0, ncx - NEIGHBOR_CELL_HALF_SIZE[0]), min(w, ncx + NEIGHBOR_CELL_HALF_SIZE[0])
        uy0 = max(0, oy - step_y - NEIGHBOR_CELL_HALF_SIZE[1])
        uy1 = max(uy0, oy - OWN_TILE_TOP_DY)
        upper_area = float(max(1, (ux1 - ux0) * (uy1 - uy0)))
        upper_ratio = (
            float(np.count_nonzero(path_mask[uy0:uy1, ux0:ux1])) / upper_area if ux1 > ux0 and uy1 > uy0 else 0.0
        )
        if upper_ratio < NEIGHBOR_PATH_MIN_RATIO:
            neighbors["north"] = CellObservation(
                kind="none",
                path_ratio=north_obs.path_ratio,
                chop_ratio=north_obs.chop_ratio,
                canopy_ratio=north_obs.canopy_ratio,
                window_center_xy=north_obs.window_center_xy,
                centroid_xy=None,
            )

    # The north window lies over the character's head and body. Hair or a costume in road colors must not alone
    # read as the road going on north (12-11 tester run: light-blue hair matched the night road, so at a corner
    # and at the route end the character kept walking onto the grass). Only a veto: the road must also show
    # off the sprite, so a north road hidden behind a wide hood (seen beside it) still counts.
    north_obs = neighbors.get("north")
    if north_obs is not None and north_obs.kind == "path":
        sprite = build_player_sprite_mask(h, w) > 0
        clear_obs = _observe_cardinal_corridor(
            np.where(sprite, 0, path_mask).astype(path_mask.dtype),
            neighbor_chop_mask,
            canopy_mask,
            "north",
            ox,
            oy,
            step_x,
            step_y,
        )
        if clear_obs.kind == "none":
            neighbors["north"] = CellObservation(
                kind="none",
                path_ratio=north_obs.path_ratio,
                chop_ratio=north_obs.chop_ratio,
                canopy_ratio=north_obs.canopy_ratio,
                window_center_xy=north_obs.window_center_xy,
                centroid_xy=None,
            )

    # Local lateral centerline estimates around `(ox, oy)` using pure `path_mask` on the unoccluded left/right
    # wings (`|x - ox| in [58, 185]`) first so bulky player costumes never bias `horizontal_ribbon_y` downward!
    hy0, hy1 = max(0, oy - 52), min(h, oy + 52)
    wl_x0, wl_x1 = max(0, ox - 185), max(0, ox - 58)
    wr_x0, wr_x1 = min(w, ox + 58), min(w, ox + 185)
    ys_wl, _ = np.nonzero(path_mask[hy0:hy1, wl_x0:wl_x1]) if wl_x1 > wl_x0 else (np.empty(0, dtype=np.intp), None)
    ys_wr, _ = np.nonzero(path_mask[hy0:hy1, wr_x0:wr_x1]) if wr_x1 > wr_x0 else (np.empty(0, dtype=np.intp), None)
    ys_wings = np.concatenate([ys_wl, ys_wr]) if (ys_wl.size + ys_wr.size) > 0 else np.empty(0, dtype=np.intp)
    if ys_wings.size >= 160:
        horizontal_ribbon_y = float(hy0) + float(np.median(ys_wings))
    else:
        hx0, hx1 = max(0, ox - 74), min(w, ox + 74)
        ys_hp, _ = np.nonzero(path_mask[hy0:hy1, hx0:hx1])
        if ys_hp.size >= 140:
            horizontal_ribbon_y = float(hy0) + float(np.median(ys_hp))
        else:
            ys_hu, _ = np.nonzero(union_mask[hy0:hy1, hx0:hx1])
            horizontal_ribbon_y = float(hy0) + float(np.median(ys_hu)) if ys_hu.size >= 140 else None

    # Reinforce standing path-tile classification when a wide costume covers the inner center box.
    if (
        center_obs.kind == "none"
        and horizontal_ribbon_y is not None
        and abs(horizontal_ribbon_y - float(oy)) <= 24.0
    ):
        fx0, fx1 = max(0, ox - 72), min(w, ox + 72)
        fy0, fy1 = max(0, oy - 36), min(h, oy + 42)
        foot_p = int(np.count_nonzero(path_mask[fy0:fy1, fx0:fx1]))
        if foot_p >= 180 or (neighbors["west"].kind == "path" or neighbors["east"].kind == "path"):
            center_obs = CellObservation(
                kind="path",
                path_ratio=max(center_obs.path_ratio, CENTER_PATH_MIN_RATIO),
                chop_ratio=center_obs.chop_ratio,
                canopy_ratio=center_obs.canopy_ratio,
                window_center_xy=(ox, oy),
                centroid_xy=(float(ox), float(horizontal_ribbon_y)),
            )

    vx0, vx1 = max(0, ox - 64), min(w, ox + 64)
    vy0, vy1 = max(0, oy - 62), min(h, oy + 52)
    _, xs_vp = np.nonzero(path_mask[vy0:vy1, vx0:vx1])
    if xs_vp.size >= 140:
        vertical_ribbon_x = float(vx0) + float(np.median(xs_vp))
    else:
        _, xs_vu = np.nonzero(union_mask[vy0:vy1, vx0:vx1])
        vertical_ribbon_x = float(vx0) + float(np.median(xs_vu)) if xs_vu.size >= 140 else None

    # Nearest distinct 1x1 chop-tile center within 1.5 grid steps for precision homing.
    nearest_chop_xy: tuple[float, float] | None = None
    nearest_chop_dist: float | None = None
    if center_obs.kind == "chop" and center_obs.centroid_xy is not None:
        nearest_chop_xy = center_obs.centroid_xy
        nearest_chop_dist = math.hypot(nearest_chop_xy[0] - ox, nearest_chop_xy[1] - oy)
    num_c, _, stats_c, cents_c = cv2.connectedComponentsWithStats(chop_mask)
    for lbl in range(1, num_c):
        if int(stats_c[lbl, cv2.CC_STAT_AREA]) < 240:
            continue
        ccx, ccy = float(cents_c[lbl][0]), float(cents_c[lbl][1])
        dist = math.hypot(ccx - ox, ccy - oy)
        if dist <= 155.0 and (nearest_chop_dist is None or dist < nearest_chop_dist):
            refined_xy = _mask_bbox_center_in_box(
                chop_mask,
                int(round(ccx)),
                int(round(ccy)),
                HOMING_SEARCH_HALF_SIZE[0],
                HOMING_SEARCH_HALF_SIZE[1],
            )
            c_xy = refined_xy or (ccx, ccy)
            c_dist = math.hypot(c_xy[0] - ox, c_xy[1] - oy)
            if nearest_chop_dist is None or c_dist < nearest_chop_dist:
                nearest_chop_dist = c_dist
                nearest_chop_xy = c_xy

    return TileGridSnapshot(
        center=center_obs,
        neighbors=neighbors,
        far_ahead_tile_ratio=far_ahead,
        horizontal_ribbon_y=horizontal_ribbon_y,
        vertical_ribbon_x=vertical_ribbon_x,
        nearest_chop_xy=nearest_chop_xy,
        nearest_chop_dist=nearest_chop_dist,
        branch_reach_px=branch_reach,
    )


def estimate_grid_skew_deg(
    frame: Frame,
    preset: TilePreset | str | Mapping[str, Any] | None = None,
    *,
    calibration: TileLabCalibration | None = None,
) -> float | None:
    """Estimate signed horizontal camera yaw skew (`[-45, +45]` deg) via 4-fold polygon-edge circular mean.

    Uses the smooth continuous `path_mask` main rail as the primary datum (falling back to `path | chop`
    only when `< 420` path pixels are visible) so side `chop` spurs never perturb the rail edge angle.
    """
    path_mask, chop_mask, _ = segment_tiles_and_canopy(
        frame,
        preset=preset,
        calibration=calibration,
    )
    h, w = path_mask.shape[:2]
    ox, oy = PLAYER_TILE_CENTER_XY
    foreshorten = float(GRID_STEP_Y) / float(GRID_STEP_X)  # 0.75

    y0, y1 = max(0, int(round(h * 0.16))), min(h, int(round(h * 0.98)))
    x0, x1 = max(0, int(round(w * 0.06))), min(w, int(round(w * 0.92)))
    band = np.zeros_like(path_mask)
    band[y0:y1, x0:x1] = path_mask[y0:y1, x0:x1]
    if int(np.count_nonzero(band)) < 420:
        union = cv2.bitwise_or(path_mask, chop_mask)
        band[y0:y1, x0:x1] = union[y0:y1, x0:x1]
    if int(np.count_nonzero(band)) < 420:
        return None

    contours, _ = cv2.findContours(band, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    sum_cos4 = 0.0
    sum_sin4 = 0.0
    total_len = 0.0
    for cnt in contours:
        if float(cv2.contourArea(cnt)) < 400.0:
            continue
        pts = cnt.reshape(-1, 2).astype(np.float32)
        g_pts = np.empty_like(pts)
        g_pts[:, 0] = pts[:, 0] - float(ox)
        g_pts[:, 1] = (pts[:, 1] - float(oy)) / foreshorten
        poly = cv2.approxPolyDP(g_pts, epsilon=4.5, closed=True).reshape(-1, 2)
        if len(poly) < 3:
            continue
        for idx in range(len(poly)):
            p0 = poly[idx]
            p1 = poly[(idx + 1) % len(poly)]
            dx = float(p1[0] - p0[0])
            dy = float(p1[1] - p0[1])
            seg_len = math.hypot(dx, dy)
            if seg_len < 24.0:
                continue
            ang4 = 4.0 * math.atan2(dy, dx)
            sum_cos4 += seg_len * math.cos(ang4)
            sum_sin4 += seg_len * math.sin(ang4)
            total_len += seg_len

    if total_len < 30.0 or math.hypot(sum_cos4, sum_sin4) < 0.15 * total_len:
        return None
    return float(math.degrees(0.25 * math.atan2(sum_sin4, sum_cos4)))


def detect_cardinal_tree_direction(
    frame: Frame,
    grid: TileGridSnapshot | None = None,
    *,
    origin_xy: tuple[int, int] = PLAYER_TILE_CENTER_XY,
    preset: TilePreset | str | Mapping[str, Any] | None = None,
) -> str:
    """Identify which of the 4 cardinal directions (`north`/`west`/`east`/`south`) holds the tree trunk.

    Excludes cardinal neighbors occupied by a path/chop tile so the character always turns cleanly
    onto the tree trunk after camera yaw has snapped to the 4-way tile grid (defaults to `'north'`).
    """
    trunk_xy = detect_adjacent_tree_trunk_xy(frame, origin_xy=origin_xy, preset=preset)
    if trunk_xy is not None:
        ox, oy = float(origin_xy[0]), float(origin_xy[1])
        foreshorten = float(GRID_STEP_Y) / float(GRID_STEP_X)
        gx = trunk_xy[0] - ox
        gy = (trunk_xy[1] - oy) / foreshorten
        candidates: list[tuple[float, str]] = [
            (-gy, "north"),
            (gy, "south"),
            (-gx, "west"),
            (gx, "east"),
        ]
        for proj, d_name in sorted(candidates, reverse=True):
            if proj <= 8.0:
                continue
            if grid is not None and grid.neighbors[d_name].kind != "none":
                continue
            return d_name
    # Fallback when dark/low-hanging foliage covers the trunk: face the non-tile cardinal cell with most canopy.
    if grid is not None:
        non_tile_dirs = [d for d in CARDINAL_DIRS if grid.neighbors[d].kind == "none"]
        if non_tile_dirs:
            best_can_dir = max(non_tile_dirs, key=lambda d: grid.neighbors[d].canopy_ratio)
            if grid.neighbors[best_can_dir].canopy_ratio >= 0.14:
                return best_can_dir
            if "north" in non_tile_dirs:
                return "north"
            return non_tile_dirs[0]
    return "north"


def choose_next_grid_direction(
    snapshot: TileGridSnapshot,
    last_move_dir: str | None,
    *,
    extra_forbidden_dirs: set[str] | tuple[str, ...] = (),
) -> str | None:
    """Pick the next cardinal step along a single-line unbranched tile route without turning back."""
    forbidden = set(extra_forbidden_dirs)
    reverse_dir = OPPOSITE_DIR.get(last_move_dir or "")
    if reverse_dir:
        forbidden.add(reverse_dir)
    candidates = [
        d for d in CARDINAL_DIRS
        if d not in forbidden and snapshot.neighbors[d].kind != "none"
    ]
    if not candidates:
        return None
    if last_move_dir in candidates:
        return last_move_dir
    # Prefer stepping onto an adjacent chop neighbor if one sits right next to the start tile.
    chop_candidates = [d for d in candidates if snapshot.neighbors[d].kind == "chop"]
    if len(chop_candidates) == 1:
        return chop_candidates[0]
    # If started 1-2 tiles inside the route (multiple open branches at startup), follow the longer branch.
    reach = snapshot.branch_reach_px
    if last_move_dir is None and len(candidates) > 1 and reach:
        best_dir = max(candidates, key=lambda d: int(reach.get(d, 0)))
        if int(reach.get(best_dir, 0)) > 0:
            return best_dir
    if chop_candidates:
        return chop_candidates[0]
    return candidates[0]


def rotate_cardinal_dir(direction: str | None, camera_quarter_turns_cw: int) -> str | None:
    """Transform a screen-space cardinal direction when the camera rotates by `k * 90 deg` clockwise.

    When the camera turns RIGHT (`+90 deg`, `camera_quarter_turns_cw = +1`), a fixed world vector
    that was pointing `'north'` on screen shifts counter-clockwise on screen to `'west'`.
    When the camera turns LEFT (`-90 deg`, `camera_quarter_turns_cw = -1`), `'north'` shifts to `'east'`.
    """
    if direction not in CARDINAL_DIRS:
        return direction
    idx = CARDINAL_DIRS.index(direction)  # ("north", "east", "south", "west") -> 0, 1, 2, 3
    new_idx = (idx - int(camera_quarter_turns_cw)) % 4
    return CARDINAL_DIRS[new_idx]


@dataclass(frozen=True)
class CardinalViewVisibility:
    """Occlusion & road-visibility metrics for the current orthogonal 4-way camera orientation."""

    near_tile_px: int
    foreground_canopy_ratio: float
    center_canopy_ratio: float
    east_canopy_ratio: float
    west_canopy_ratio: float
    north_canopy_ratio: float

    @property
    def is_occluded(self) -> bool:
        # Only declare occlusion when near-player tiles are genuinely hidden (< 1800 px) behind canopy!
        if self.near_tile_px >= 1800:
            return False
        return self.foreground_canopy_ratio >= 0.14 or self.center_canopy_ratio >= 0.18

    @property
    def quality_score(self) -> float:
        # Higher is better: reward exposed near-player tile pixels and penalize foreground/center canopy.
        return (
            float(min(self.near_tile_px, 14000))
            - 11000.0 * self.foreground_canopy_ratio
            - 8000.0 * self.center_canopy_ratio
        )


FORWARD_SIDE_MIN_DX: float = 50.0
# A spur beside the road sits one column out (`~100 px` from the road column; 132 live approaches: median 98,
# max 136). At a corner the spurs of the crossing leg two columns out read `~170-180 px` and were walked to and
# chopped from the wrong side (10:07 and 14:29 runs), then chopped again from the new leg.
FORWARD_SIDE_MAX_DX: float = 155.0
# Pieces of one chop tile cut apart by an occluder (a cactus arm, the sprite's shadow) lie closer than any two
# distinct tiles (`>= ~90 px` across, `>= ~60 px` along the road): merged back so one tile is chopped once
# (14:27 run chopped one cactus three times, each time taking the leftover piece for a new tile).
CHOP_FRAGMENT_MAX_DX: float = 55.0
CHOP_FRAGMENT_MAX_DY: float = 40.0
FORWARD_TILE_MIN_DY: float = -185.0
# Hidden-corner probe band: about one row ahead of / behind the feet, beyond the west/east neighbor cells (the
# walk can stop up to a row short of or past a corner whose own tiles hide under a canopy).
SIDE_FAR_ROW_TOP_DY: int = 100
SIDE_FAR_ROW_BOTTOM_DY: int = 80
SIDE_FAR_MIN_DX: int = 120
SIDE_FAR_COL_MIN_PX: int = 24  # Columns crossed by a road strip (~60-75 px tall on screen), not stray specks.
FORWARD_TILE_MAX_DY: float = 95.0
AHEAD_ROW_TOP_DY: int = 130
AHEAD_ROW_BOTTOM_DY: int = 68
AHEAD_STRONG_PX: int = 1200  # A real road tile filling the next row reads >= ~1600 px beside the sprite.
# Held-tool debris: the blue-grey axe blade beside the sprite (left hand x 585-602, right hand x 679-695,
# y 321-371) segments as road. Real road pixels there always connect beyond this box (to the road under
# the feet / further ahead), so an isolated small blob entirely inside it is the character's own tool.
SPRITE_DEBRIS_HALF_W: int = 75
SPRITE_DEBRIS_TOP_DY: int = 160
SPRITE_DEBRIS_BOTTOM_DY: int = 50
SPRITE_DEBRIS_MAX_AREA: int = 1400


def drop_sprite_debris(path_free: MaskBool, origin_xy: tuple[int, int] = PLAYER_TILE_CENTER_XY) -> MaskBool:
    """Return `path_free` without isolated small road-colored blobs hugging the character sprite.

    Live 23:48 run: at the route end the axe blade flickered in and out of the "road ahead" window
    (0 / ~250 px every other frame), so the character walked four tiles past the last road tile.
    """
    h, w = path_free.shape[:2]
    ox, oy = int(origin_xy[0]), int(origin_xy[1])
    bx0, bx1 = max(0, ox - SPRITE_DEBRIS_HALF_W), min(w, ox + SPRITE_DEBRIS_HALF_W)
    by0, by1 = max(0, oy - SPRITE_DEBRIS_TOP_DY), min(h, oy - SPRITE_DEBRIS_BOTTOM_DY)
    if bx1 <= bx0 or by1 <= by0 or not np.any(path_free[by0:by1, bx0:bx1]):
        return path_free
    # Label a region well beyond the box, so a component reaching outside it is visibly not debris.
    rx0, rx1 = max(0, bx0 - 60), min(w, bx1 + 60)
    ry0, ry1 = max(0, by0 - 60), min(h, by1 + 90)
    region = path_free[ry0:ry1, rx0:rx1].astype(np.uint8)
    # Bridge 1-2 px gaps so a thin real road sliver beside the sprite is not split into "isolated" bits.
    bridged = cv2.dilate(region, np.ones((3, 3), np.uint8))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    out = path_free
    for lbl in range(1, num):
        x0 = rx0 + int(stats[lbl, cv2.CC_STAT_LEFT])
        y0 = ry0 + int(stats[lbl, cv2.CC_STAT_TOP])
        x1 = x0 + int(stats[lbl, cv2.CC_STAT_WIDTH])
        y1 = y0 + int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if x0 < bx0 or x1 > bx1 or y0 < by0 or y1 > by1:
            continue
        blob = (labels == lbl) & (region > 0)
        if int(np.count_nonzero(blob)) > SPRITE_DEBRIS_MAX_AREA:
            continue
        if out is path_free:
            out = path_free.copy()
        out[ry0:ry1, rx0:rx1][blob] = False
    return out


@dataclass(frozen=True)
class ForwardChopTile:
    """Chop-marker tile observed while the main road runs vertically (`W` = forward along the road).

    `dx` / `dy` are measured from the player's feet `PLAYER_TILE_CENTER_XY`; `side` is classified from
    the tile's offset to the road column (`rail_x`): `'west'` / `'east'` for spurs beside the road (`A` / `D`),
    `'ahead'` for an inline tile further up the road, and `'center'` for a tile under/near the player.
    """

    center_xy: tuple[float, float]
    dx: float
    dy: float
    side: str
    area_px: int
    x0: int
    x1: int


@dataclass(frozen=True)
class ForwardView:
    """Single-segmentation snapshot for the `W`-forward road-following loop."""

    tiles: tuple[ForwardChopTile, ...]
    rail_x: float | None
    ahead_path_px: int
    far_ahead_path_px: int = 0
    # Road seen beyond the west/east neighbor cells within about one row of the feet, per side:
    # `(side, road_columns, row_dy)` where `row_dy` is the road strip's vertical offset from the feet. A corner
    # leg whose first tiles hide under a tree canopy still shows further out.
    side_far_paths: tuple[tuple[str, int, int | None], ...] = ()

    def side_far_cols(self, side: str) -> int:
        return next((n for s, n, _ in self.side_far_paths if s == side), 0)

    def side_far_dy(self, side: str) -> int | None:
        return next((dy for s, _, dy in self.side_far_paths if s == side), None)

    def side_tiles(self) -> list[ForwardChopTile]:
        return [t for t in self.tiles if t.side in ("west", "east")]


def observe_forward_view(
    frame: Frame,
    preset: TilePreset | str | Mapping[str, Any] | None = None,
    *,
    calibration: TileLabCalibration | None = None,
    origin_xy: tuple[int, int] = PLAYER_TILE_CENTER_XY,
) -> ForwardView:
    """Observe chop tiles, the vertical road column (`rail_x`) and road-ahead pixels in one segmentation.

    The road column is estimated only from rows behind the feet (`oy+40..oy+82`) and far ahead above the
    character's head (`oy-215..oy-125`), so bulky costumes covering the road at the player's row never bias it.
    """
    path_mask, chop_mask, _ = segment_tiles_and_canopy(
        frame,
        preset=preset,
        calibration=calibration,
    )
    h, w = path_mask.shape[:2]
    ox, oy = int(origin_xy[0]), int(origin_xy[1])
    sprite = build_player_sprite_mask(h, w) > 0
    path_free = drop_sprite_debris((path_mask > 0) & (~sprite), (ox, oy))

    # 1. Road column from unoccluded rows: per row, take the path run nearest the player column
    #    (skipping rows where a corner/side branch widens the run beyond one tile), then the median.
    #    Rows just behind the feet (the road already walked) are preferred; far-ahead rows above the head
    #    are only a fallback right after a corner turn, since corners/canopies ahead can bias them.
    c0, c1 = max(0, ox - 170), min(w, ox + 170)
    band_centers: list[list[float]] = []
    for r0, r1 in ((oy + 40, oy + 82), (oy - 215, oy - 125)):
        run_centers: list[float] = []
        for row in range(max(0, r0), min(h, r1), 2):
            xs_row = np.flatnonzero(path_free[row, c0:c1])
            if xs_row.size < 12:
                continue
            splits = np.flatnonzero(np.diff(xs_row) > 3) + 1
            best_c: float | None = None
            best_d = 1e9
            for run in np.split(xs_row, splits):
                if run.size < 12:
                    continue
                # A run cut by the search window has an unknown true width: it is the edge of some wide
                # area (e.g. beach sand), not a 1-tile road column.
                if int(run[0]) <= 0 or int(run[-1]) >= (c1 - c0) - 1:
                    continue
                width = float(run[-1] - run[0] + 1)
                if width > 140.0:
                    continue
                center = float(c0) + 0.5 * float(run[0] + run[-1])
                dist = abs(center - float(ox))
                if dist < best_d:
                    best_c, best_d = center, dist
            if best_c is not None:
                run_centers.append(best_c)
        band_centers.append(run_centers)
    rail_x: float | None = None
    for centers in band_centers:
        if len(centers) >= 6:
            rail_x = float(np.median(centers))
            break

    # 2. Road pixels in the next row ahead (detects a continuing straight or a corner tile 1 cell ahead).
    #    In game the feet stand near the lower edge of their own tile, whose top edge reaches up to `oy-60`;
    #    the window starts above it so a horizontal road / corner leg under the feet never reads as "ahead".
    ax0, ax1 = max(0, ox - 150), min(w, ox + 150)
    ay0, ay1 = max(0, oy - AHEAD_ROW_TOP_DY), max(0, oy - AHEAD_ROW_BOTTOM_DY)
    ahead_path_px = int(np.count_nonzero(path_free[ay0:ay1, ax0:ax1])) if ax1 > ax0 and ay1 > ay0 else 0

    # 2b. Road column further ahead, above the character's head (robust to bulky costumes hiding the next tile).
    fref = float(rail_x) if rail_x is not None else float(ox)
    fx0, fx1 = max(0, int(round(fref - 60.0))), min(w, int(round(fref + 60.0)))
    fy0, fy1 = max(0, oy - 215), max(0, oy - 120)
    far_ahead_path_px = int(np.count_nonzero(path_free[fy0:fy1, fx0:fx1])) if fx1 > fx0 and fy1 > fy0 else 0

    # 3. Chop tiles classified against the road column. Re-join the two halves of a tile split by the
    #    character sprite column so an inline tile is never mistaken for two side spurs.
    ref_x = float(rail_x) if rail_x is not None else float(ox)
    chop_join = chop_mask.copy()
    jx0, jx1 = max(0, ox - 66), min(w, ox + 66)
    if jx1 > jx0:
        chop_join[:, jx0:jx1] = cv2.morphologyEx(
            chop_mask[:, jx0:jx1],
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (79, 9)),
        )
    tiles: list[ForwardChopTile] = []
    num, labels, stats, _ = cv2.connectedComponentsWithStats(chop_join)
    # Each entry: (component labels, robust center x / y, area, bbox x0, x1, y0, y1).
    pieces: list[tuple[list[int], float, float, int, int, int, int, int]] = []
    for lbl in range(1, num):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if area < 60 or bw > 170 or bh > 130:
            continue
        ys_c, xs_c = np.nonzero(labels == lbl)
        px5, px95 = np.percentile(xs_c, [5, 95])
        py5, py95 = np.percentile(ys_c, [5, 95])
        x0_c = int(stats[lbl, cv2.CC_STAT_LEFT])
        y0_c = int(stats[lbl, cv2.CC_STAT_TOP])
        pieces.append(
            ([lbl], 0.5 * float(px5 + px95), 0.5 * float(py5 + py95), area, x0_c, x0_c + bw, y0_c, y0_c + bh)
        )
    merged = True
    while merged:
        merged = False
        for i in range(len(pieces)):
            for j in range(i + 1, len(pieces)):
                a, b = pieces[i], pieces[j]
                bx0, bx1 = min(a[4], b[4]), max(a[5], b[5])
                by0, by1 = min(a[6], b[6]), max(a[7], b[7])
                if (
                    abs(a[1] - b[1]) <= CHOP_FRAGMENT_MAX_DX
                    and abs(a[2] - b[2]) <= CHOP_FRAGMENT_MAX_DY
                    and bx1 - bx0 <= 170
                    and by1 - by0 <= 130
                ):
                    lbls = a[0] + b[0]
                    ys_c, xs_c = np.nonzero(np.isin(labels, lbls))
                    px5, px95 = np.percentile(xs_c, [5, 95])
                    py5, py95 = np.percentile(ys_c, [5, 95])
                    pieces[i] = (
                        lbls, 0.5 * float(px5 + px95), 0.5 * float(py5 + py95), a[3] + b[3], bx0, bx1, by0, by1
                    )
                    del pieces[j]
                    merged = True
                    break
            if merged:
                break
    tile_boxes = []
    for _lbls, cx, cy, area, x0, x1, y0, y1 in pieces:
        if area < 200:
            continue
        dx = cx - float(ox)
        dy = cy - float(oy)
        if not (FORWARD_TILE_MIN_DY <= dy <= FORWARD_TILE_MAX_DY):
            continue
        side_dx = cx - ref_x
        if FORWARD_SIDE_MIN_DX <= abs(side_dx) <= FORWARD_SIDE_MAX_DX:
            side = "east" if side_dx > 0.0 else "west"
        elif abs(side_dx) < FORWARD_SIDE_MIN_DX:
            side = "ahead" if dy <= -45.0 else "center"
        else:
            continue
        tile_boxes.append((x0, y0, x1 - x0, y1 - y0))
        tiles.append(
            ForwardChopTile(
                center_xy=(cx, cy),
                dx=dx,
                dy=dy,
                side=side,
                area_px=area,
                x0=x0,
                x1=x1,
            )
        )
    video_annotations.publish_frame_boxes(
        frame, tile_boxes, label=video_annotations.Label.TILE, scores=(t.area_px for t in tiles),
    )
    tiles.sort(key=lambda t: abs(t.dy))

    # 4. Road within about one row of the feet further out than the neighbor cells (hidden-corner evidence).
    sy0, sy1 = max(0, oy - SIDE_FAR_ROW_TOP_DY), min(h, oy + SIDE_FAR_ROW_BOTTOM_DY)
    side_paths: list[tuple[str, int, int | None]] = []
    for side_name, (sx0, sx1) in (
        ("west", (0, max(0, ox - SIDE_FAR_MIN_DX))),
        ("east", (min(w, ox + SIDE_FAR_MIN_DX), w)),
    ):
        n_cols, row_dy = 0, None
        if sx1 > sx0 and sy1 > sy0:
            band = path_free[sy0:sy1, sx0:sx1] > 0
            col_mask = np.count_nonzero(band, axis=0) >= SIDE_FAR_COL_MIN_PX
            n_cols = int(np.count_nonzero(col_mask))
            if n_cols:
                row_dy = int(np.median(np.nonzero(band[:, col_mask])[0])) + sy0 - oy
        side_paths.append((side_name, n_cols, row_dy))
    return ForwardView(
        tiles=tuple(tiles),
        rail_x=rail_x,
        ahead_path_px=ahead_path_px,
        far_ahead_path_px=far_ahead_path_px,
        side_far_paths=tuple(side_paths),
    )


def path_ratio_under_feet(
    frame: Frame,
    preset: TilePreset | str | Mapping[str, Any] | None = None,
    *,
    calibration: TileLabCalibration | None = None,
    origin_xy: tuple[int, int] = PLAYER_TILE_CENTER_XY,
) -> float:
    """Raw share of road pixels in the player's own cell (no costume / neighbor-based reinforcement).

    `analyze_tile_grid` promotes the center to `path` when a neighbor is road, which also fires while the
    character stands on grass right beside the road; this measure does not.
    """
    path_mask, _, _ = segment_tiles_and_canopy(frame, preset=preset, calibration=calibration)
    h, w = path_mask.shape[:2]
    ox, oy = int(origin_xy[0]), int(origin_xy[1])
    hw, hh = CENTER_CELL_HALF_SIZE
    box = path_mask[max(0, oy - hh) : min(h, oy + hh), max(0, ox - hw) : min(w, ox + hw)]
    return float(np.count_nonzero(box)) / float(max(1, box.size))


def choose_forward_quarter_turns(
    grid: TileGridSnapshot,
    view: ForwardView | None = None,
) -> int:
    """Return camera quarter-turns so the main road runs UP the screen (`W` = forward along the road).

    Hardware convention (`relative_camera(dx, 0)`): `+1` moves screen `East -> North`, `-1` moves
    `West -> North`, `2` flips `South -> North`.
    """
    side_path = any(grid.neighbors[d].kind == "path" for d in ("east", "west"))
    ahead_px = view.ahead_path_px if view is not None else 0
    # With a side road and no north tile, a few hundred "ahead" pixels are the character's own sprite
    # (live 21:00 run: the blue-grey axe head above the head read 378 px), not a road continuing up.
    if grid.neighbors["north"].kind == "path" or ahead_px >= (AHEAD_STRONG_PX if side_path else 300):
        return 0
    cands = [d for d in ("east", "west", "south") if grid.neighbors[d].kind == "path"]
    if not cands:
        cands = [d for d in ("east", "west", "south") if grid.neighbors[d].kind != "none"]
    if not cands:
        return 0
    reach = grid.branch_reach_px or {}
    best = max(cands, key=lambda d: int(reach.get(d, 0)))
    return {"east": 1, "west": -1, "south": 2}[best]


def evaluate_view_visibility(
    frame: Frame,
    preset: TilePreset | str | Mapping[str, Any] | None = None,
    *,
    origin_xy: tuple[int, int] = PLAYER_TILE_CENTER_XY,
    calibration: TileLabCalibration | None = None,
) -> CardinalViewVisibility:
    """Measure tile exposure and foreground/side tree-canopy occlusion in `1280x720`."""
    path_mask, chop_mask, canopy_mask = segment_tiles_and_canopy(
        frame,
        preset=preset,
        calibration=calibration,
    )
    union = cv2.bitwise_or(path_mask, chop_mask)
    h, w = union.shape[:2]
    ox, oy = int(origin_xy[0]), int(origin_xy[1])
    yy, xx = np.ogrid[:h, :w]
    near_disk = ((xx - ox) ** 2 + (yy - oy) ** 2) <= float(185 ** 2)
    near_tile_px = int(np.count_nonzero((union > 0) & near_disk))

    def _box_ratio(x0: int, y0: int, x1: int, y1: int) -> float:
        bx0, bx1 = max(0, x0), min(w, x1)
        by0, by1 = max(0, y0), min(h, y1)
        area = max(1, (bx1 - bx0) * (by1 - by0))
        return float(np.count_nonzero(canopy_mask[by0:by1, bx0:bx1])) / float(area)

    fg_canopy = _box_ratio(ox - 210, oy + 10, ox + 210, min(h, oy + 250))
    center_canopy = _box_ratio(ox - 70, oy - 65, ox + 70, oy + 45)
    east_canopy = _box_ratio(ox + 75, oy - 150, min(w, ox + 360), min(h, oy + 180))
    west_canopy = _box_ratio(max(0, ox - 360), oy - 150, ox - 75, min(h, oy + 180))
    north_canopy = _box_ratio(ox - 200, max(95, oy - 290), ox + 200, oy - 55)

    return CardinalViewVisibility(
        near_tile_px=near_tile_px,
        foreground_canopy_ratio=fg_canopy,
        center_canopy_ratio=center_canopy,
        east_canopy_ratio=east_canopy,
        west_canopy_ratio=west_canopy,
        north_canopy_ratio=north_canopy,
    )


def preferred_quarter_turn_for_open_foreground(vis: CardinalViewVisibility) -> int:
    """Choose `-1` (turn camera LEFT -90 deg so open East moves to South foreground) or `+1` (turn RIGHT +90 deg)."""
    # Camera lens sits at South (6 o'clock). Turning LEFT (-90 deg) puts East (3 o'clock) at South;
    # turning RIGHT (+90 deg) puts West (9 o'clock) at South.
    return -1 if vis.east_canopy_ratio <= vis.west_canopy_ratio else 1


def _normalize_vec(dx: float, dy: float) -> tuple[float, float] | None:
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return None
    return (dx / norm, dy / norm)


def any_tile_near_player(
    frame: Frame,
    preset: TilePreset | str | Mapping[str, Any] | None = None,
    *,
    origin_xy: tuple[int, int] = PLAYER_TILE_CENTER_XY,
    radius_px: float = 168.0,
    calibration: TileLabCalibration | None = None,
) -> bool:
    """Return True if any path or chop tile is visible within `radius_px` in any 360-deg direction."""
    path_mask, chop_mask, _ = segment_tiles_and_canopy(
        frame,
        preset=preset,
        calibration=calibration,
    )
    union = cv2.bitwise_or(path_mask, chop_mask)
    h, w = union.shape[:2]
    ox, oy = int(origin_xy[0]), int(origin_xy[1])
    yy, xx = np.ogrid[:h, :w]
    near = ((xx - ox) ** 2 + (yy - oy) ** 2) <= float(radius_px * radius_px)
    return int(np.count_nonzero((union > 0) & near)) >= 260


def inspect_standing_chop_tile(
    frame: Frame,
    preset: TilePreset | str | Mapping[str, Any] | None = None,
    *,
    origin_xy: tuple[int, int] = PLAYER_TILE_CENTER_XY,
    calibration: TileLabCalibration | None = None,
) -> tuple[bool, tuple[float, float] | None]:
    """Check whether the player is standing on a chop-marker tile (rotation-invariant) and return its center."""
    path_mask, chop_mask, _ = segment_tiles_and_canopy(
        frame,
        preset=preset,
        calibration=calibration,
    )
    h, w = chop_mask.shape[:2]
    ox, oy = int(origin_xy[0]), int(origin_xy[1])
    yy, xx = np.ogrid[:h, :w]
    foot_disk = ((xx - ox) ** 2 + (yy - oy) ** 2) <= float(STAND_CHOP_RADIUS_PX ** 2)
    inner_disk = ((xx - ox) ** 2 + (yy - oy) ** 2) <= float(46.0 ** 2)

    chop_foot_px = int(np.count_nonzero((chop_mask > 0) & foot_disk))
    chop_inner_px = int(np.count_nonzero((chop_mask > 0) & inner_disk))
    path_foot_px = int(np.count_nonzero((path_mask > 0) & foot_disk))

    if chop_foot_px < int(path_foot_px * 0.55):
        return (False, None)
    if chop_foot_px < 360 and chop_inner_px < 220:
        return (False, None)

    center_xy = _mask_bbox_center_in_box(
        chop_mask,
        ox,
        oy,
        HOMING_SEARCH_HALF_SIZE[0],
        HOMING_SEARCH_HALF_SIZE[1],
        min_pixels=160,
    )
    if center_xy is None:
        return (False, None)
    if math.hypot(center_xy[0] - ox, center_xy[1] - oy) > 48.0:
        return (False, None)
    return (True, center_xy)


def detect_adjacent_tree_trunk_xy(
    frame: Frame,
    *,
    origin_xy: tuple[int, int] = PLAYER_TILE_CENTER_XY,
    preset: TilePreset | str | Mapping[str, Any] | None = None,
) -> tuple[float, float] | None:
    """Locate the nearest adjacent dark brown / sunset-burgundy tree trunk centroid `(tx, ty)` in 360 deg."""
    h, w = frame.shape[:2]
    bgr = frame[:, :, :3]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hud_ok = build_chop_hud_mask(h, w) == 0
    player_ok = build_player_sprite_mask(h, w) == 0
    _, chop_mask, _ = segment_tiles_and_canopy(frame, preset=preset)

    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    gg = bgr[:, :, 1].astype(np.int16)
    rr = bgr[:, :, 2].astype(np.int16)

    ox, oy = int(origin_xy[0]), int(origin_xy[1])
    yy, xx = np.ogrid[:h, :w]
    dist_sq = (xx - ox) ** 2 + (yy - oy) ** 2

    trunk_bool = (
        ((hh <= 16) | (hh >= 166))
        & (ss >= 44)
        & (ss <= 248)
        & (vv >= 16)
        & (vv <= 112)
        & ((rr - gg) >= 6)
        & hud_ok
        & player_ok
        & (chop_mask == 0)
        & (dist_sq >= 22 ** 2)
        & (dist_sq <= 178 ** 2)
        & (yy <= oy + 52)
    )
    trunk_mask = cv2.morphologyEx(
        trunk_bool.astype(np.uint8) * 255,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )
    num, _, stats, cents = cv2.connectedComponentsWithStats(trunk_mask)
    best_xy: tuple[float, float] | None = None
    best_score = 0.0
    for lbl in range(1, num):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 160:
            continue
        tx, ty = float(cents[lbl][0]), float(cents[lbl][1])
        dist = max(40.0, math.hypot(tx - ox, ty - oy))
        score = float(area) / dist
        if score > best_score:
            best_score = score
            best_xy = (tx, ty)
    return best_xy


def find_next_tile_waypoint(
    frame: Frame,
    preset: TilePreset | str | Mapping[str, Any] | None = None,
    travel_dir_xy: tuple[float, float] | None = None,
    *,
    origin_xy: tuple[int, int] = PLAYER_TILE_CENTER_XY,
    exclude_standing_chop: bool = False,
    blocked_trunk_dir_xy: tuple[float, float] | None = None,
) -> TileWaypoint | None:
    """Find the next 360-degree waypoint along a 1-wide tile route without turning backward."""
    path_mask, chop_mask, canopy_mask = segment_tiles_and_canopy(frame, preset=preset)
    union_mask = cv2.bitwise_or(path_mask, chop_mask)
    h, w = path_mask.shape[:2]
    ox, oy = int(origin_xy[0]), int(origin_xy[1])

    yy, xx = np.ogrid[:h, :w]
    dx_map = (xx - ox).astype(np.float32)
    dy_map = (yy - oy).astype(np.float32)
    dist_map = np.hypot(dx_map, dy_map)

    norm_travel = _normalize_vec(travel_dir_xy[0], travel_dir_xy[1]) if travel_dir_xy is not None else None
    if norm_travel is not None:
        vx, vy = norm_travel
        cos_map = (dx_map * vx + dy_map * vy) / np.maximum(1.0, dist_map)
    else:
        cos_map = np.ones_like(dist_map, dtype=np.float32)

    # 1. Check for an upcoming distinct chop-marker tile in the forward hemisphere.
    foot_inner = dist_map <= 50.0
    num_c, labels_c, stats_c, cents_c = cv2.connectedComponentsWithStats(chop_mask)
    best_chop: TileWaypoint | None = None
    best_chop_dist = 1e9
    for lbl in range(1, num_c):
        area = int(stats_c[lbl, cv2.CC_STAT_AREA])
        if area < 240:
            continue
        if exclude_standing_chop and int(np.count_nonzero((labels_c == lbl) & foot_inner)) >= 240:
            continue
        ccx, ccy = float(cents_c[lbl][0]), float(cents_c[lbl][1])
        cdx, cdy = ccx - ox, ccy - oy
        cdist = math.hypot(cdx, cdy)
        if not (46.0 <= cdist <= PURSUIT_OUTER_RADIUS_PX + 8.0):
            continue
        u_vec = _normalize_vec(cdx, cdy)
        if u_vec is None:
            continue
        if norm_travel is not None:
            c_cos = u_vec[0] * norm_travel[0] + u_vec[1] * norm_travel[1]
            if c_cos < FORWARD_MIN_COS:
                continue
        if cdist < best_chop_dist:
            best_chop_dist = cdist
            best_chop = TileWaypoint(
                kind="chop",
                target_xy=(ccx, ccy),
                dir_xy=u_vec,
                distance_px=cdist,
                area_px=area,
                far_ahead=True,
            )
    if best_chop is not None:
        return best_chop

    # 2. Find the outgoing path-tile ribbon inside the 360-deg forward annular band.
    fwd_ring = (
        (dist_map >= PURSUIT_INNER_RADIUS_PX)
        & (dist_map <= PURSUIT_OUTER_RADIUS_PX)
        & (cos_map >= FORWARD_MIN_COS)
    )
    ann_path = ((path_mask > 0) & fwd_ring).astype(np.uint8) * 255
    num_p, _, stats_p, cents_p = cv2.connectedComponentsWithStats(ann_path)
    best_path: TileWaypoint | None = None
    best_path_score = -1.0
    for lbl in range(1, num_p):
        area = int(stats_p[lbl, cv2.CC_STAT_AREA])
        if area < 180:
            continue
        pcx, pcy = float(cents_p[lbl][0]), float(cents_p[lbl][1])
        pdx, pdy = pcx - ox, pcy - oy
        pdist = math.hypot(pdx, pdy)
        u_vec = _normalize_vec(pdx, pdy)
        if u_vec is None:
            continue
        align_bonus = 1.0
        if norm_travel is not None:
            p_cos = u_vec[0] * norm_travel[0] + u_vec[1] * norm_travel[1]
            if p_cos < FORWARD_MIN_COS:
                continue
            align_bonus = 1.0 + 0.65 * max(0.0, p_cos)
        score = float(area) * align_bonus
        if score > best_path_score:
            best_path_score = score
            far_cone = (
                (dist_map >= FAR_LOOKAHEAD_INNER_PX)
                & (dist_map <= FAR_LOOKAHEAD_OUTER_PX)
                & (((dx_map * u_vec[0] + dy_map * u_vec[1]) / np.maximum(1.0, dist_map)) >= 0.72)
            )
            has_far = int(np.count_nonzero((union_mask > 0) & far_cone)) >= 130
            best_path = TileWaypoint(
                kind="path",
                target_xy=(pcx, pcy),
                dir_xy=u_vec,
                distance_px=pdist,
                area_px=area,
                far_ahead=has_far,
            )
    if best_path is not None:
        return best_path

    # 3. Canopy occlusion bridge: check forward direction first, then non-reverse side sectors.
    norm_trunk = (
        _normalize_vec(blocked_trunk_dir_xy[0], blocked_trunk_dir_xy[1])
        if blocked_trunk_dir_xy is not None
        else None
    )
    candidate_dirs: list[tuple[float, float]] = []
    if norm_travel is not None:
        candidate_dirs.append(norm_travel)
        if not exclude_standing_chop:
            # Also allow 90-deg left/right turns under an overhanging canopy from a path corner.
            candidate_dirs.append((-norm_travel[1], norm_travel[0]))
            candidate_dirs.append((norm_travel[1], -norm_travel[0]))

    for ux, uy in candidate_dirs:
        if norm_trunk is not None and (ux * norm_trunk[0] + uy * norm_trunk[1]) >= 0.60:
            continue
        cone = (
            (dist_map >= PURSUIT_INNER_RADIUS_PX)
            & (dist_map <= 132.0)
            & (((dx_map * ux + dy_map * uy) / np.maximum(1.0, dist_map)) >= 0.68)
        )
        cone_total = int(np.count_nonzero(cone))
        if cone_total < 100:
            continue
        can_cnt = int(np.count_nonzero((canopy_mask > 0) & cone))
        if (can_cnt / float(cone_total)) >= CANOPY_OCCLUSION_MIN_RATIO:
            return TileWaypoint(
                kind="canopy",
                target_xy=(float(ox) + ux * 88.0, float(oy) + uy * 72.0),
                dir_xy=(ux, uy),
                distance_px=80.0,
                area_px=can_cnt,
                far_ahead=False,
            )

    return None


def _resolve_tool_ring_vk(runtime) -> int:
    game_keys = getattr(runtime, "game_keys", None)
    if game_keys is not None and callable(getattr(game_keys, "get", None)):
        try:
            binding = game_keys.get("tool_ring")
            if getattr(binding, "kind", None) == "key":
                return int(binding.code)
        except Exception:
            pass
    return VK_TAB


class TreeChoppingVision:
    """Fast OpenCV HUD & tool-wheel matcher for the axe tool in normalized `1280x720`."""

    def __init__(
        self,
        image_root: Path = RESOURCE / "image" / "exploration",
        fishing_image_root: Path = RESOURCE / "image" / "fishing",
        profile: DisplayProfile = DisplayProfile.WINDOWED,
    ):
        self._image_root = image_root
        self._fishing_image_root = fishing_image_root
        self._fullscreen = profile == DisplayProfile.FULLSCREEN
        self._tool_tab: Frame | None = None
        self._axe_action_templates: list[Frame] = []
        self._wheel_axe_mask: Frame | None = None
        self._wheel_axe_templates: list[Frame] = []
        self._load_templates()

    @staticmethod
    def _load_bgr_path(path: Path) -> Frame | None:
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3:
            return None
        return np.ascontiguousarray(raw[:, :, :3])

    @staticmethod
    def _load_gray_path(path: Path) -> Frame | None:
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if raw is None or raw.ndim != 2:
            return None
        return np.ascontiguousarray(raw)

    def _load_templates(self) -> None:
        self._tool_tab = self._load_bgr_path(self._fishing_image_root / "tool_tab.png")
        axe_action = self._load_gray_path(self._image_root / "axe_action_icon.png")
        if axe_action is not None:
            # Always match across fullscreen/borderless 16:9 HUD scales too (DisplayProfile
            # stays Windowed16x9 on 2560x1440 borderless, matching FishingVision #181).
            self._axe_action_templates = [
                axe_action
                if scale == 1.0
                else cv2.resize(axe_action, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                for scale in ROD_ACTION_SCALES
            ]
        wheel_axe = self._load_gray_path(self._image_root / "wheel_axe_icon.png")
        self._wheel_axe_mask = wheel_axe
        if wheel_axe is not None:
            self._wheel_axe_templates = [
                wheel_axe
                if scale == 1.0
                else cv2.resize(
                    wheel_axe,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
                )
                for scale in WHEEL_ROD_SCALES
            ]

    @property
    def tool_tab_ready(self) -> bool:
        return self._tool_tab is not None

    @property
    def axe_action_ready(self) -> bool:
        return bool(self._axe_action_templates)

    @property
    def wheel_axe_ready(self) -> bool:
        return self._wheel_axe_mask is not None

    def is_tool_visible(self, frame: Frame | None, runtime=None) -> bool:
        """Confirm bottom-right `Tab` tool badge is visible (3D idle HUD active)."""
        if frame is None or frame.ndim != 3:
            return False
        v_scale = float(getattr(runtime, "capture_vertical_scale", 1.0)) if runtime is not None else 1.0
        rx, ry, rw, rh = scale_bottom_anchored_roi(TOOL_TAB_ROI, v_scale, pad_y=16)
        crop = frame[ry : ry + rh, rx : rx + rw]
        if crop.size and self._tool_tab is not None:
            th, tw = self._tool_tab.shape[:2]
            if crop.shape[0] >= th and crop.shape[1] >= tw:
                cc_map = cv2.matchTemplate(crop, self._tool_tab, cv2.TM_CCOEFF_NORMED)
                _, cc_val, _, max_loc = cv2.minMaxLoc(cc_map)
                if float(cc_val) >= TOOL_TAB_CC_THRESHOLD:
                    lx, ly = int(max_loc[0]), int(max_loc[1])
                    patch = crop[ly : ly + th, lx : lx + tw]
                    sq = 1.0 - float(cv2.matchTemplate(patch, self._tool_tab, cv2.TM_SQDIFF_NORMED)[0, 0])
                    if sq >= TOOL_TAB_SQ_THRESHOLD:
                        return True
        if runtime is not None and callable(getattr(runtime, "ocr", None)):
            for hit in runtime.ocr(roi=(rx, ry, rw, rh), frame=frame):
                if "tab" in getattr(hit, "text", "").lower():
                    return True
        return False

    def axe_action_score(
        self,
        frame: Frame | None,
        *,
        roi: tuple[int, int, int, int] = ROD_ACTION_ROI,
        min_brightness: int = 195,
    ) -> float:
        """Match the bottom-right white axe action silhouette."""
        if frame is None or frame.ndim != 3 or not self._axe_action_templates:
            return 0.0
        rx, ry, rw, rh = roi
        crop = frame[ry : ry + rh, rx : rx + rw]
        if not crop.size:
            return 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        s = hsv[:, :, 1]
        h, w = v.shape

        def _match(mask: Frame) -> float:
            if int(np.count_nonzero(mask)) < 80:
                return 0.0
            return max(
                (
                    float(cv2.matchTemplate(mask, tpl, cv2.TM_CCOEFF_NORMED).max())
                    for tpl in self._axe_action_templates
                    if tpl.shape[0] <= h and tpl.shape[1] <= w
                ),
                default=0.0,
            )

        white_mask = ((v >= min_brightness) & (s <= 60)).astype(np.uint8) * 255
        nz = int(np.count_nonzero(white_mask))
        best = _match(white_mask) if nz >= 80 else 0.0
        if best >= AXE_ACTION_CC_THRESHOLD:
            return best

        fill_ratio = float(nz) / float(max(1, white_mask.size))
        if fill_ratio >= 0.14:
            hi_v = max(int(min_brightness) + 30, 225)
            hi_mask = ((v >= hi_v) & (s <= 55)).astype(np.uint8) * 255
            best = max(best, _match(hi_mask))
            if best < AXE_ACTION_CC_THRESHOLD:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                tophat = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, kernel)
                th_mask = ((tophat >= 12) & (v >= min_brightness) & (s <= 65)).astype(np.uint8) * 255
                best = max(best, _match(th_mask))
        return best

    def is_axe_equipped(self, frame: Frame | None, runtime=None) -> bool:
        """Return True when the bottom-right HUD shows the axe as the active tool."""
        if frame is None:
            return False
        if self.axe_action_score(frame) >= AXE_ACTION_CC_THRESHOLD:
            return True
        return (
            self.is_tool_visible(frame, runtime=runtime)
            and self.axe_action_score(frame, min_brightness=DIM_ROD_MIN_BRIGHTNESS) >= DIM_ROD_CC_THRESHOLD
        )

    def find_wheel_axe_slot(self, frame: Frame | None) -> tuple[int, int] | None:
        """Locate the axe slot center `(x, y)` inside an open `Tab` radial tool wheel."""
        if frame is None or frame.ndim != 3:
            return None
        templates = self._wheel_axe_templates
        if not templates:
            if self._wheel_axe_mask is None:
                return None
            templates = [self._wheel_axe_mask]
        rx, ry, rw, rh = WHEEL_SEARCH_ROI
        crop = frame[ry : ry + rh, rx : rx + rw]
        if not crop.size:
            return None
        ch, cw = crop.shape[:2]
        if not any(ch >= tpl.shape[0] and cw >= tpl.shape[1] for tpl in templates):
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        bright_bg = (hsv[:, :, 2] >= 170).astype(np.uint8) * 255
        bright_dil = cv2.dilate(bright_bg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        glyph_mask = ((hsv[:, :, 2] < 135) & (bright_dil > 0)).astype(np.uint8) * 255
        if int(np.count_nonzero(glyph_mask)) < 120:
            return None
        best_val = -1.0
        best_center: tuple[int, int] | None = None
        for tpl in templates:
            th, tw = tpl.shape[:2]
            if ch < th or cw < tw:
                continue
            res = cv2.matchTemplate(glyph_mask, tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            score = float(max_val)
            if score > best_val:
                best_val = score
                best_center = (rx + int(max_loc[0]) + tw // 2, ry + int(max_loc[1]) + th // 2)
        if best_center is None or best_val < WHEEL_AXE_CC_THRESHOLD:
            return None
        return best_center

    @staticmethod
    def is_wheel_slot_highlighted(frame: Frame | None, slot_xy: tuple[int, int]) -> bool:
        """Return True when the `Tab` wheel slot at `slot_xy` shows golden hover selection fill."""
        if frame is None or frame.ndim != 3:
            return False
        h, w = frame.shape[:2]
        cx, cy = int(slot_xy[0]), int(slot_xy[1])
        x0, y0 = max(0, cx - 48), max(0, cy - 48)
        x1, y1 = min(w, cx + 48), min(h, cy + 48)
        if x1 <= x0 or y1 <= y0:
            return False
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        gold = (
            (hsv[:, :, 0] >= 14)
            & (hsv[:, :, 0] <= 36)
            & (hsv[:, :, 1] >= 95)
            & (hsv[:, :, 2] >= 185)
        )
        return int(np.count_nonzero(gold)) >= 900


def ensure_axe_equipped(
    runtime,
    adapter,
    vision: TreeChoppingVision,
    *,
    frame: Frame | None = None,
    max_attempts: int = 3,
    confirm_rechecks: int = AXE_CONFIRM_RECHECKS,
    confirm_delay_s: float = AXE_CONFIRM_DELAY_S,
) -> bool:
    """Auto-switch to the axe via the `Tab` radial tool wheel if not currently holding an axe."""
    if not vision.axe_action_ready:
        return True

    curr = runtime.capture() if frame is None else frame
    if vision.is_axe_equipped(curr, runtime=runtime):
        return True

    def _clear_popup_and_recheck(img: Frame | None) -> tuple[bool, Frame | None]:
        if (
            img is not None
            and vision.tool_tab_ready
            and not vision.is_tool_visible(img, runtime=runtime)
            and callable(getattr(runtime, "ocr", None))
        ):
            cleared, refreshed = dismiss_fishing_blocking_popup(runtime, img)
            if cleared and refreshed is not None:
                if vision.is_axe_equipped(refreshed, runtime=runtime):
                    return (True, refreshed)
                return (False, refreshed)
        return (False, img)

    equipped, curr = _clear_popup_and_recheck(curr)
    if equipped:
        return True

    # Confirm across fresh captures before touching the tool wheel so a single transient
    # frame (e.g. post-walk HUD transition) never triggers a spurious Tab+click.
    rechecks = max(0, int(confirm_rechecks))
    delay_s = max(0.0, float(confirm_delay_s))
    for _ in range(rechecks):
        if runtime.stopped:
            return False
        if delay_s > 0.0:
            runtime.sleep(delay_s)
        if runtime.stopped:
            return False
        fresh = runtime.capture()
        if fresh is None:
            continue
        curr = fresh
        if vision.is_axe_equipped(curr, runtime=runtime):
            return True
        equipped, curr = _clear_popup_and_recheck(curr)
        if equipped:
            return True

    from obsyc.agent.navigation.controller import relative_camera

    tool_vk = _resolve_tool_ring_vk(runtime)
    attempts = max(1, int(max_attempts))

    def _wheel_open(img: Frame | None) -> bool:
        if img is None:
            return False
        if callable(getattr(runtime, "find_text", None)):
            if runtime.find_text(("工具焕新", "工具换新"), roi=WHEEL_BADGE_ROI, frame=img) is not None:
                return True
        return vision.find_wheel_axe_slot(img) is not None

    def _axe_highlighted(img: Frame | None, slot_xy: tuple[int, int]) -> bool:
        if img is None:
            return False
        if vision.is_wheel_slot_highlighted(img, slot_xy):
            return True
        if callable(getattr(runtime, "find_text", None)):
            sx, sy = slot_xy
            label_roi = (max(0, sx - 75), max(0, sy - 95), 150, 68)
            if runtime.find_text(("斧头", "斧子", "伐木斧"), roi=label_roi, frame=img) is not None:
                return True
        return False

    for attempt in range(attempts):
        if runtime.stopped:
            return False
        fg_fn = getattr(adapter, "foreground", None)
        was_fg = bool(fg_fn()) if callable(fg_fn) else True
        adapter.check()
        if not was_fg:
            runtime.sleep(0.18)

        tab_held = False
        wheel_opened = False
        slot_xy = WHEEL_AXE_DEFAULT_XY
        try:
            if adapter.controller.post_key_down(tool_vk).wait().succeeded:
                adapter.held.add(tool_vk)
                tab_held = True
            runtime.sleep(0.28)
            wheel_frame = runtime.capture()
            if not _wheel_open(wheel_frame):
                runtime.sleep(0.22)
                wheel_frame = runtime.capture()
                wheel_opened = _wheel_open(wheel_frame)
            else:
                wheel_opened = True

            if wheel_opened:
                detected_slot = vision.find_wheel_axe_slot(wheel_frame)
                if detected_slot is not None:
                    slot_xy = detected_slot

                vx = int(slot_xy[0] - WHEEL_CENTER_XY[0])
                vy = round((slot_xy[1] - WHEEL_CENTER_XY[1]) / getattr(runtime, "capture_vertical_scale", 1.0))
                relative_camera(runtime.controller, vx, vy)
                runtime.sleep(0.15)
                sel_frame = runtime.capture()
                if not _axe_highlighted(sel_frame, slot_xy):
                    relative_camera(runtime.controller, int(round(vx * 1.4)), int(round(vy * 1.4)))
                    runtime.sleep(0.12)
                    sel_frame = runtime.capture()
                if not _axe_highlighted(sel_frame, slot_xy):
                    runtime.move(*slot_xy)
                    runtime.sleep(0.14)
        finally:
            if tab_held:
                adapter.release_key(tool_vk)

        if not wheel_opened:
            if attempt + 1 < attempts and not runtime.stopped:
                runtime.sleep(0.18)
                retry_frame = runtime.capture()
                if retry_frame is not None:
                    if vision.is_axe_equipped(retry_frame, runtime=runtime):
                        return True
                    if (
                        vision.tool_tab_ready
                        and not vision.is_tool_visible(retry_frame, runtime=runtime)
                        and callable(getattr(runtime, "ocr", None))
                    ):
                        cleared, refreshed = dismiss_fishing_blocking_popup(runtime, retry_frame)
                        if cleared and refreshed is not None and vision.is_axe_equipped(refreshed, runtime=runtime):
                            return True
            continue

        runtime.sleep(0.42)
        after_frame = runtime.capture()

        # Toggle-wheel fallback: click axe slot directly if wheel stays open after releasing Tab.
        if _wheel_open(after_frame):
            runtime.click(int(slot_xy[0]), int(slot_xy[1]), post_delay=0.42)
            after_frame = runtime.capture()
            if _wheel_open(after_frame):
                runtime.controller.post_click_key(tool_vk).wait()
                runtime.sleep(0.25)
                after_frame = runtime.capture()

        if vision.is_axe_equipped(after_frame, runtime=runtime):
            runtime.log("检测到当前未手持斧头，已自动通过工具轮盘切换为斧头。")
            return True

        if attempt + 1 < attempts and not runtime.stopped:
            runtime.sleep(0.22)
            recheck = runtime.capture()
            if vision.is_axe_equipped(recheck, runtime=runtime):
                runtime.log("检测到当前未手持斧头，已自动通过工具轮盘切换为斧头。")
                return True

    runtime.log("未能自动切换为斧头，请确认工具轮盘中已有斧头或手动手持斧头后重试。")
    return False
