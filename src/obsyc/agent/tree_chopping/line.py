"""White-line route vision for auto tree chopping.

The route is laid as 耕种土路 (tilled soil) with a white printed line along the middle of every road tile
(it turns with the road at corners). Following that line replaces reading the road by tile colors:

* the line is thin, much brighter than everything around it, and has dark soil on both sides, so it needs no
  color calibration for day or night (at night it reads pale blue: H 104-108, V 180-240 against soil at V ~45);
* hair or a costume in road colors is a blob, not a thin bright stripe on soil;
* the line under the feet gives the lateral offset (`rail_x`) and its direction gives the camera yaw.

Frames are normalized `1280x720`, top-down camera, player tile centered at `PLAYER_TILE_CENTER_XY`, like the
rest of the tree-chopping vision. Screen `y` grows downward; "ahead" is up the screen.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
from typing import Any

import cv2
import numpy as np
from obsyc.agent import video_annotations
from obsyc.agent.daily.clock import server_now
from obsyc.agent.frame_cache import FrameCache, freeze_masks
from obsyc.agent.img_types import Frame, MaskBool

from .vision import (
    GRID_STEP_X,
    GRID_STEP_Y,
    PLAYER_TILE_CENTER_XY,
    ForwardChopTile,
    build_chop_hud_mask,
    build_player_sprite_mask,
)

# --- Line pixels -----------------------------------------------------------------------------------------
LINE_V_MIN = 160  # Bright.
# Daylight white in a crown's shadow reads cyan-grey (V ~140, hue ~85): white short of the night blue only has
# to clear this. Anything bluer keeps `LINE_V_MIN`: at night a white beach lounger reads that blue, as dim.
LINE_SHADE_V_MIN = 125
LINE_WHITE_S_MAX = 70  # Daylight: white.
LINE_BLUE_H = (96, 116)  # Night: pale blue.
LINE_BLUE_S_MAX = 185
# At dusk (`LineLight.dusk`) the shaded line is pale blue (17:01, H 114-118, S 68-75, V 120-157 on soil at V ~45).
# The usual brightness floor misses the whole leg. The line stays dim under crowns early in the night
# (19:34, V 126-147), so the lower floor holds from sunset to sunrise. The striped beach lounger that once
# passed for the line reads brighter than 160 anyway (80% of its blue): this floor never kept it out.
LINE_DUSK_BLUE_V_MIN = 110
# Thin: at least this much brighter than the darkest-bright surroundings (white top-hat) over a window wider
# than the line (~20 px across in the top-down view) but narrower than a road tile.
LINE_TOPHAT_KERNEL_PX = 41
LINE_TOPHAT_MIN = 60
# 耕种土路: dark and unsaturated at night (21:04, V 25-64, S 0-54), brown (H 10-20) by day. Grass
# (teal / yellow-green) is neither. The lavender beach sand is unsaturated too but far brighter at night
# (V 140-161) and purple (H 131-143), so neither rule takes it: read as soil, it let the white-and-blue deck
# chair standing on it pass as the line, and the walk left the route onto the beach. In its shade the sand is
# dark (V ~100) but still purple (H ~132, S ~90): purple with some saturation is never soil.
# In full sun the far road turns a pale grey (23:57, V 99-113, S mostly 15-36, hue all round): too
# bright for the dark rule and too grey for the brown one, so unsaturated up to V 125 is soil too (shaded grass
# keeps S 69 and more). The night beach sand by the deck chair is just as grey and bright (V 109-121) but keeps
# one hue (H 140-160) at S 40 and more: that is never grey soil.
SOIL_DARK_V_MAX = 90
SOIL_DARK_S_MAX = 120
SOIL_GREY_V_MAX = 125
SOIL_GREY_S_MAX = 50
SOIL_SAND_H = (138, 160)
SOIL_SAND_S_MIN = 40
SOIL_PURPLE_H = (112, 158)
SOIL_PURPLE_S_MIN = 60
SOIL_BROWN_V_MAX = 170
SOIL_BROWN_S_MIN = 60
SOIL_BROWN_H_MAX = 25
SOIL_RED_H_MIN = 165
# Soil must show within this many px on both sides of a line pixel (across the line). In a crown's shade the
# line reads ~18 px wide with a blue glow along each edge, soil ~42 px apart (00:13). With an 18 px search
# no line pixel had soil on both sides and the leg under the feet went unread (steps back, blind walks).
LINE_FLANK_PX = 24
LINE_MIN_EXTENT_PX = 50
LINE_MIN_AREA_PX = 250

# --- Route geometry ---------------------------------------------------------------------------------------
LINE_RUN_MIN_W = 3
LINE_RUN_MAX_W = 46  # A wider run on one row is a stretch running sideways, not the leg ahead.
LEG_SEARCH_HALF_W = 170  # Where the leg under the feet may be, from the screen center.
# Rows (from `oy`) used to fit the leg under the feet: up to the top of the view, so a leg whose near part a
# crown hides is still fitted from where it shows again further on.
LEG_FIT_ROWS = (-360, 160)
LEG_INLIER_PX = 7.0
LEG_MIN_INLIER_ROWS = 14
# Leg choice: a leg passing within this of the feet beats any further one, however many more rows it shows. With
# the AI line a parallel road two tiles aside can show more rows than the player's own leg, half hidden by the
# sprite and crowns (17:06 yellow-grass case: the leg 200 px aside won on rows alone). Off the line by more than
# this (recentering reads up to ~120 px), the nearest leg still wins on the row score below.
LEG_NEAR_PX = 100.0
LEG_TRACK_TOL_PX = 14.0
LEG_MAX_GAP_ROWS = 30  # Open (not under the sprite) rows without line before the leg counts as ended.
LEG_MAX_START_GAP_ROWS = 110  # Open rows between the sprite and the first sight of the leg.
BRANCH_MIN_REACH_PX = 40  # A sideways stretch must leave the leg by this much.
BRANCH_TOUCH_PX = 16  # ...and start at the leg (or at the sprite edge hiding the joint).
BRANCH_MIN_ROWS = 4
BRANCH_AT_SPRITE_MIN_W = 28  # A leg's line is ~14-20 px wide on a row.
# In a Z bend (noon, 12:00), the line steps one tile sideways and continues up the screen beside the first leg.
# Its sideways stretch is about a tile (~80 px far up the screen, ~105 px at the feet with the line's width).
JOG_MAX_REACH_PX = 150
JOG_ONWARD_TOL_PX = 22  # The next leg starts this close to the stretch's far end (inside its line width).
BEND_ACROSS_MIN_RATIO = 0.6  # Line share of the open pixels from one leg over to the next, on the stretch's rows.
UNDER_FEET_ROWS = 22  # Rows right below the sprite that show the line while standing on a road tile.
# Where the route really ends, its last soil tile shows past the line's end (the line stops at the tile's
# middle). A tree crown cuts line and soil alike, so nothing but foliage shows there.
END_CAP_SOIL_MIN_RATIO = 0.45
# ...and past that last tile is grass. Soil further on (0.6-1.1 tile past the line's end) means the road goes on
# and only the line is covered. Under ginkgo leaves near noon (11:48) the soil fraction is 0.19-0.31, compared
# with 0.0 at a real end.
END_BEYOND_SOIL_MAX = 0.15
RESUME_MIN_ROWS = 8  # Rows of line seen again past a gap (a crown) for the leg to count as going on.
RESUME_LOOSE_BELOW_PX = 150  # A leg stopping this close ahead is also looked for with soil on one side only.

# --- Task tiles (原始沙土路) beside the road ----------------------------------------------------------------
# Daylight: tan, brighter and less saturated than the brown soil. Night: pale grey, far brighter than the soil.
TASK_DAY_H = (7, 25)
TASK_DAY_S = (70, 155)  # Sand S 113-149 (10th-90th); sunlit soil runs S 150-180.
TASK_DAY_V_MIN = 130  # Sand reads V ~150 in weaker sunlight, ~175 in full sun.
TASK_NIGHT_S_MAX = 40
TASK_NIGHT_V = (96, 175)
# Sand keeps some warmth early in the night or near a lamp (21:03, H 9-21, S 35-70, V 100-140)...
TASK_NIGHT_WARM_H_MAX = 30
TASK_NIGHT_WARM_S_MAX = 70
# ...and under a crown it is a dim teal-grey (19:34, H 87-101, S 26-50, V 45-80) that night grass and
# leaves never are (S 170 and more).
TASK_NIGHT_SHADE_H = (75, 104)
TASK_NIGHT_SHADE_S_MAX = 55
TASK_NIGHT_SHADE_V = (42, 96)
# A grey plaza or cobbles beside the road read as pale as night sand but cool (blue to lilac: median H 112-150
# per patch); night sand stays at H 101 or under, dusk sand red to pink (H 165 and over, or under 15). Hue means little on a nearly grey pixel: only pixels this
# saturated count, and only when they are most of the patch (a grey night tile reads S ~13, hue anywhere).
TASK_NIGHT_COOL_H = (106, 160)
TASK_NIGHT_HUE_S_MIN = 20
# At dusk the dark cobbles down the middle of a stone path (石板路) beside the road read as warm and grey as sand in
# a crown's shade (16:32, H 5-15, S 45-80, V 64-99), but as a strip along the road: 24-38 px wide and
# 1.8-3.4 times as tall, and mostly taken by that grey-pink rule alone (`SAND_DUSK_SOIL_S_RATIO`). A tile seen at
# dusk was never narrower than 36 px or taller than 1.64 times its width, except a sliver of one in a crown's
# shade (18:38, 32x66 px), and that one the sand windows took most of.
TASK_DUSK_STRIP_MAX_W = 40
TASK_DUSK_STRIP_RATIO = 1.75
TASK_MIN_AREA_PX = 1200
# A crown can hide most of a tile beside the road. At night (01:45), four rows showed only 460-1060 px pieces,
# 28-56 px wide and 31-47 px tall. Beside the road such a piece still counts, flagged
# partial (`area_px` under `TASK_MIN_AREA_PX`): the route waits for a second sight before stepping off for one.
# Not at dusk: there the grey-pink rule relative to the road also takes stone-path cobbles, yellow grass and shaded
# soil in pieces this size (case library: 57 such pieces across the dusk cases, no tile among them).
TASK_PARTIAL_MIN_AREA_PX = 450
TASK_PARTIAL_MIN_SIDE_PX = 22  # Narrower or flatter is a sliver of grass edge or flower, not a tile's corner.
TASK_PARTIAL_MIN_FILL = 0.45  # Of its box: a tile's piece is a solid patch, not a ragged speckle.
# AI chop-tile segmentation suppresses background noise far better than HSV colour rules, so smaller exposed
# corners under dense crowns or winter snow can still be retained without flooding the route with false sparks.
TASK_AI_PARTIAL_MIN_AREA_PX = 280
TASK_AI_PARTIAL_MIN_SIDE_PX = 16
TASK_AI_PARTIAL_MIN_FILL = 0.36
TASK_AI_TRUST_AREA_PX = 650
# Only ahead of and at the feet row, where the route still looks for tiles; further behind the pieces are lit
# plaza stones and the like (at 21:03, two such ~670 px pieces 250 px behind the feet).
TASK_PARTIAL_MAX_DY = 80.0
# One tile shows at most ~90x70 px: a bigger blob is sunlit bare ground or sky the weaker-sun floor lets in.
TASK_MAX_BOX_PX = (130, 100)
TASK_SIDE_DX = (45.0, 170.0)  # A spur's center sits about one tile (100 px) beside the line.
TASK_INLINE_DX = 40.0

# --- Light through the game's day (server time) ------------------------------------------------
# Sunrise and sunset are each player's own setting (气象钟 → 日照; a change takes effect the next
# day at 06:00), 07:00 and 16:00 unless changed. All lighting thresholds below use the default clock.
# `model_hour` maps other settings onto it by scaling daylight to 07:00-16:00, shifting evening with sunset
# and shifting the hours before dawn with sunrise. For a player on 06:00-18:00, dusk at 18:38 corresponds to
# 16:38 on the default clock.
GAME_DEFAULT_SUNRISE_H = 7.0
GAME_DEFAULT_SUNSET_H = 16.0
# The game keeps day and night each at least this long, so a setting outside it is a typo (with a shorter
# day, `model_hour` would wrap the small hours back into dusk or day).
GAME_MIN_DAY_PART_H = 6.0
# Hours after sunset that follow the sunset: dusk and the early night. Past them the hours count back from the
# sunrise, so a setting other than the default jumps at that hour, from one dark hour to another.
EVENING_SPAN_H = 6.0
# The sun follows the clock: `sun_level` is the height of its arc, 0 from SUNSET_H to SUNRISE_H, 1 midway.
# On the default clock it is down by about 17:00 (dusk, 16:57-17:06), an hour after the set sunset;
# sunrise is not measured (no frames between 01:00 and 09:00): taken as an hour before the set sunrise.
SUNRISE_H = 6.0
SUNSET_H = 17.0
# Sunlit soil beside the line (98th percentile V) climbs toward noon: 09:24 173, 10:23 178, 11:14 186,
# ~11:32 189, i.e. V = 116 + 74 * sun. The brown-soil ceiling keeps a 12 px margin over that, and never drops
# below `SOIL_BROWN_V_MAX` (checked over every case, day and night).
SUN_SOIL_V = (128.0, 74.0)
# ...but above `SOIL_BROWN_V_MAX` only the soil's own deep orange-brown counts (H 14-20, S >= 126): sunlit
# ginkgo leaves (H 22-28) and sand (S <= 147, H 19-21) are as bright.
SOIL_SUNLIT_H = (12, 20)
SOIL_SUNLIT_S_MIN = 150
# Sand dims toward sunrise and sunset (the tile route's sunset tan read V 88-188): below `SUN_FULL` its floor
# slides from `TASK_DAY_V_MIN` down to `TASK_TWILIGHT_V_MIN` at the horizon.
SUN_FULL = 0.75
TASK_TWILIGHT_V_MIN = 100
# ...and turns a deeper orange: at 16:07 (sun 0.25) the sand read S 143-174 (10th-90th, H 16-19), up from
# 113-149 at noon, so every tile fell over the noon cap and none was chopped. The soil beside it rose as well
# (S 176-197 in the sun, H 13-15). Below `SUN_FULL` the cap climbs with the same dimming: +18 at 16:07, the
# hour this was measured at (from there `SAND_AFTERNOON` takes over).
TASK_LOW_SUN_S_RISE = 27
# Toward the evening the sand's hue drops as well (16:07 H 16-19, 16:57 H 8-11): between the rows of
# `SAND_AFTERNOON` (`hour, H lo, H hi, S max, V min`) each limit runs on a straight line. In between it is at
# its deepest: at 16:32 the sand read H 12-18, S 161-188, V 103-198 (lower down in a crown's shade), the
# soil beside it S 198-218, so the cap peaks there.
SAND_AFTERNOON: tuple[tuple[float, int, int, int, int], ...] = (
    (16.10, 7, 25, 173, 119),
    (16.55, 6, 19, 192, 100),
    (16.95, 6, 13, 160, 122),
)
# Dusk (from the sun's setting, `SUNSET_H`): the yellow flower grass (H 15-24,
# S 128-172) is what the day window then catches, while the sand turns red-pink, two ways (server time):
#   still lit    16:57 H 8-11 S 147-157 V 133-172;  17:04 H 7-10 S 130-146 V 113-178
#   in shade     17:01 H 4-6  S 102-110 V 112-126;  17:06 H 4-7  S 89-101  V 82-122
# The road beside it: lit H 3-8 S 124-169 V 85-136, in shade H 1-4 S 114-180 V 55-96. Lit sand is less
# saturated than lit soil but brighter; shaded sand both less saturated and brighter than shaded soil.
# Windows `(H lo, H hi, S lo, S hi, V min)`, either one counts. They hold until `DUSK_END_H`.
# Once the sun is gone the light goes flat and the sand turns back toward tan (17:18 H 12-14, S 106-114,
# V 108-119, soil beside it V <= 94); where some player still has sun on it at 17:20 it reads the same tan, paler
# (H 11-13, S 77-87, V 141-163). The yellow flower grass (H 15-25) and the ginkgo crowns (S >= 137) stay out.
SAND_DUSK: tuple[tuple[int, int, int, int, int], ...] = (
    (6, 12, 118, 160, 125),  # Still lit.
    (2, 12, 80, 118, 80),  # In shade.
    (10, 16, 65, 118, 105),  # Flat light / pale.
)
# In a crown's shadow the sand goes grey-pink, and by how much depends on the player's scene, not the clock: at
# 17:16 one read S 55-84 (V 64-109) beside a road of S ~120; at 17:23 another S 15-30 (V ~82) beside a road of
# S ~79. Only in the same frame is it always plain: far less saturated than the road the player walks on
# (`SAND_DUSK_SOIL_S_RATIO` of its median S), red to grey in hue, not too dark to be anything.
SAND_DUSK_SOIL_S_RATIO = 0.72
# Under the heaviest crowns (17:18) the road goes nearly black (V ~37, S ~78) and the sand beside it only a little
# greyer (S ~59) but twice as bright (V ~78): no more saturated than the road and this much brighter counts too.
SAND_DUSK_SOIL_V_RATIO = 1.6
SAND_DUSK_GREY_H = (14, 165)  # Hue outside this (wrapping through red) or saturation under the floor below.
SAND_DUSK_GREY_S_ANY_H = 35
SAND_DUSK_GREY_V = (60, 130)  # A grey plaza across the road reads V ~150.
SAND_DUSK_SOIL_BAND = (6, 40)  # Soil this far beside the line (px) is the road under the player...
SAND_DUSK_SOIL_ROWS = (-260, 220)  # ...over these rows around the feet...
SAND_DUSK_SOIL_MIN_PX = 400  # ...enough of it to trust its median.
# From the sun's setting the line in shade reads pale blue like at night, but the sand is the dusk pink, not
# the night grey: tasks follow the clock (`lighting = "dusk"`), not the line's color. At 18:25 the line
# read night blue (V 120-154) and the sand still dusk grey-pink (S 72-77, V 70-92 beside soil at V ~33). Where
# dusk turns into night is not measured on the default clock: until `DUSK_END_H` the night's sand (every night
# window) counts too, so reading dusk a little too long misses nothing. A 06:00-18:00 player at 19:34 (17:34 on
# the default clock) already had night sand.
# Dusk starts half an hour after the set sunset: the 06:00-18:00 player had dusk-pink sand at 18:38 (16:38 on
# the default clock, where no frames between 16:10 and 16:55 say otherwise). While the sun is still up the
# afternoon window counts as well.
DUSK_START_H = 16.5
DUSK_END_H = 19.0


@dataclass(frozen=True)
class LineLight:
    """Color limits for one moment of the game's day (`sun` = `sun_level`, `None` = time unknown)."""

    soil_brown_v_max: int = SOIL_BROWN_V_MAX
    task_day_v_min: int = TASK_DAY_V_MIN
    task_day_s_max: int = TASK_DAY_S[1]
    task_day_h: tuple[int, int] = TASK_DAY_H
    sun: float | None = None
    dusk: bool = False  # Between the sun's setting and night: sand by the dusk window whatever the line's color.


def parse_clock_hour(value: object, default: float) -> float:
    """Hour of day from an option value: `"07:00"`, `"7"`, `7` or `7.5`; `default` when unreadable or out of
    range (hours 0-23, minutes 0-59: `"07:90"` is a typo, not 08:30)."""
    try:
        if isinstance(value, str) and ":" in value:
            hh, mm = (int(part) for part in value.strip().split(":", 1))
            if not (0 <= hh < 24 and 0 <= mm < 60):
                return default
            hour = hh + mm / 60.0
        elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
            hour = float(value)
        else:
            return default
    except ValueError:
        return default
    return hour if 0.0 <= hour < 24.0 else default


def parse_sun_hours(sunrise: object, sunset: object) -> tuple[float, float, bool]:
    """`(sunrise, sunset, ok)` from the task option; the game default (and `ok = False`) when unreadable, or
    when day or night would be shorter than `GAME_MIN_DAY_PART_H` (sunset before sunrise included). Missing
    values (an old config) are the default, not an error."""
    default = (GAME_DEFAULT_SUNRISE_H, GAME_DEFAULT_SUNSET_H, True)
    if sunrise in (None, "") and sunset in (None, ""):
        return default
    rise = parse_clock_hour(sunrise, -1.0)
    set_ = parse_clock_hour(sunset, -1.0)
    if rise < 0.0 or set_ < 0.0 or not _sun_hours_valid(rise, set_):
        return GAME_DEFAULT_SUNRISE_H, GAME_DEFAULT_SUNSET_H, False
    return rise, set_, True


def _sun_hours_valid(sunrise: float, sunset: float) -> bool:
    day = sunset - sunrise
    return 0.0 <= sunrise < sunset < 24.0 and GAME_MIN_DAY_PART_H <= day <= 24.0 - GAME_MIN_DAY_PART_H


def model_hour(
    hour: float, sunrise: float = GAME_DEFAULT_SUNRISE_H, sunset: float = GAME_DEFAULT_SUNSET_H
) -> float:
    """`hour` (server time) moved onto the default 07:00-16:00 clock the light model is measured on."""
    h = hour % 24.0
    if not _sun_hours_valid(sunrise, sunset):  # Not a setting the game allows: read it as the default.
        return h
    if sunrise <= h <= sunset:
        span = (GAME_DEFAULT_SUNSET_H - GAME_DEFAULT_SUNRISE_H) / (sunset - sunrise)
        return GAME_DEFAULT_SUNRISE_H + (h - sunrise) * span
    since_set = (h - sunset) % 24.0
    if since_set <= EVENING_SPAN_H:
        return (GAME_DEFAULT_SUNSET_H + since_set) % 24.0
    return (GAME_DEFAULT_SUNRISE_H - (sunrise - h) % 24.0) % 24.0


def game_hour_now(now: datetime | None = None) -> float:
    """Server time of day in hours, whatever time zone the device is set to."""
    t = server_now(now or datetime.now(timezone.utc))
    return t.hour + t.minute / 60.0 + t.second / 3600.0


def sun_level(hour: float) -> float:
    """Height of the sun's arc at `hour` (server time): 0 outside sunrise..sunset, 1 midway."""
    h = hour % 24.0
    if not SUNRISE_H < h < SUNSET_H:
        return 0.0
    return math.sin(math.pi * (h - SUNRISE_H) / (SUNSET_H - SUNRISE_H))


def line_light(
    hour: float | None, sunrise: float = GAME_DEFAULT_SUNRISE_H, sunset: float = GAME_DEFAULT_SUNSET_H
) -> LineLight:
    """Brightness limits at `hour` (server time) for a player whose game sets the sun to rise and set at
    `sunrise` / `sunset`. They only ever widen the time-free defaults; at night (and with no time) the defaults
    stand, and the line's own color picks the night rules."""
    if hour is None:
        return LineLight()
    h = model_hour(hour, sunrise, sunset)
    dusk = DUSK_START_H <= h < DUSK_END_H
    sun = sun_level(h)
    if sun <= 0.0:
        return LineLight(sun=0.0, dusk=dusk)
    soil_v = max(SOIL_BROWN_V_MAX, round(SUN_SOIL_V[0] + SUN_SOIL_V[1] * sun))
    dim = max(0.0, (SUN_FULL - sun) / SUN_FULL)
    task_v = round(TASK_DAY_V_MIN - (TASK_DAY_V_MIN - TASK_TWILIGHT_V_MIN) * dim)
    task_s = round(TASK_DAY_S[1] + TASK_LOW_SUN_S_RISE * dim)
    task_h = TASK_DAY_H
    if SAND_AFTERNOON[0][0] <= h:
        h_lo, h_hi, task_s, task_v = _sand_afternoon_at(h)
        task_h = (h_lo, h_hi)
    return LineLight(
        soil_brown_v_max=int(min(255, soil_v)),
        task_day_v_min=int(task_v),
        task_day_s_max=int(min(255, task_s)),
        task_day_h=(int(task_h[0]), int(task_h[1])),
        sun=sun,
        dusk=dusk,
    )


def _sand_afternoon_at(h: float) -> tuple[int, int, int, int]:
    """`(H lo, H hi, S max, V min)` of `SAND_AFTERNOON` at `h`, each on the straight line between its rows."""
    rows = SAND_AFTERNOON
    for a, b in zip(rows, rows[1:]):
        if a[0] <= h <= b[0]:
            t = (h - a[0]) / (b[0] - a[0])
            lo, hi, s_max, v_min = (int(round(x + (y - x) * t)) for x, y in zip(a[1:], b[1:]))
            return lo, hi, s_max, v_min
    _, lo, hi, s_max, v_min = rows[-1]
    return lo, hi, s_max, v_min


_light = LineLight()


def set_line_light(light: LineLight) -> None:
    """Use `light` for every following read (the route sets it from the server clock as it goes)."""
    global _light
    _light = light


def current_line_light() -> LineLight:
    return _light


@dataclass(frozen=True)
class LineBranch:
    """A stretch of line leaving the leg sideways: a corner (or a junction) at screen row `oy + dy`."""

    side: str  # "west" / "east"
    dy: float
    reach_px: int
    # The stretch is one tile long and the line runs on up the screen from its far end: a sideways step onto
    # the next leg, not a turn.
    jog: bool = False
    # As above, but the line runs down the screen from there: a Z bend already passed, it leads back.
    back: bool = False
    band_rows: int = 0
    wide_rows: int = 0
    onward_rows: int = 0


@dataclass(frozen=True)
class LineRouteView:
    """What the white line says about the route around the player."""

    rail_x: float | None  # Line `x` at the feet row; `None` when no leg runs through the player's column.
    skew_deg: float | None  # Camera yaw off the leg (same convention as `estimate_grid_skew_deg`).
    ahead_px: float  # How far up the screen the leg is seen, from the feet row (0 = nothing seen ahead).
    behind_px: float  # How far down the screen the leg is seen, from the feet row.
    branches: tuple[LineBranch, ...]
    end_ahead: bool  # The leg stops where the road visibly ends (its last soil tile shows), no branch there.
    hidden_ahead: bool  # The leg stops under something else (a tree crown): the road may go on.
    line_px: int
    under_feet: bool = False  # The leg reaches the feet (seen right below the sprite): not walked past its end.
    lighting: str = "day"  # "night" when the line reads pale blue; "dusk" by the clock (`LineLight.dusk`).
    tiles: tuple[ForwardChopTile, ...] = ()  # Task tiles, `side` relative to the leg.
    leg_rows: int = 0  # Rows the leg was fitted from (a short leg gives a rough `skew_deg`).
    # Rows from the feet down to the first sight of the leg below the sprite (`None`: not seen below it).
    # Walked past the route's end, this is how far back its last tile's center is.
    gap_behind_px: float | None = None
    # Soil (not foliage) shows between the feet and that first sight: past the end of the road rather than
    # under a crown hiding the line. Also true when the sprite covers all of it (nothing to tell).
    behind_capped: bool = True
    # The leg shows again further up past a gap (a crown over the road): distance to where it resumes.
    resume_ahead_px: float | None = None
    # Open (not under the sprite) rows between the head and the first sight of the leg ahead. With a corner at the
    # feet, a line that only starts past open ground is another stretch beyond the turn, not this leg going on.
    ahead_gap_px: float = 0.0

    def side_tiles(self) -> list[ForwardChopTile]:
        return [t for t in self.tiles if t.side in ("west", "east")]

    def branch(self, side: str, *, max_abs_dy: float | None = None) -> LineBranch | None:
        found = [b for b in self.branches if b.side == side and (max_abs_dy is None or abs(b.dy) <= max_abs_dy)]
        return min(found, key=lambda b: abs(b.dy)) if found else None


@dataclass(frozen=True, eq=False)
class _LineScene:
    """Read-only segmentation and its lazy route view share one cache entry."""

    masks: tuple[Frame, Frame, Frame]
    light: LineLight
    # The classic line mask when `masks` carries the AI one: chop tiles keep reading their road reference
    # beside this narrower line (the AI ribbon takes in the line's glow and the road right beside it).
    tile_line: Frame | None = None
    # Optional AI chop-point mask (`ChopTileSegmenterAI`); `None` uses the classic HSV colour-window rules.
    tile_mask: Frame | None = None
    # Whether `_ai_tile_segmenter` has already been evaluated for this frame (allows line-only calls such as
    # camera alignment / startup / recentering to skip `chop_tile_seg.onnx` while sharing the line cache).
    tile_seg_evaluated: bool = True

    @cached_property
    def view(self) -> LineRouteView:
        return _observe_line_route(*self.masks, self.light, tile_line=self.tile_line, tile_mask=self.tile_mask)

    @cached_property
    def line_only_view(self) -> LineRouteView:
        return _observe_line_route(
            *self.masks, self.light, tile_line=self.tile_line, tile_mask=None, include_tiles=False
        )


_LINE_CACHE = FrameCache[_LineScene](capacity=4)
_ai_segmenter: Any | None = None
_ai_tile_segmenter: Any | None = None


def set_line_segmenter(segmenter: Any | None) -> None:
    """Opt into an AI semantic segmenter (4-class `inland_seg.onnx`) for white-line & soil masks.

    Pass `None` to restore the default classic OpenCV HSV pipeline.
    """
    global _ai_segmenter
    _ai_segmenter = segmenter
    _LINE_CACHE.clear()


def set_tile_segmenter(segmenter: Any | None) -> None:
    """Opt into an AI semantic segmenter (`chop_tile_seg.onnx`) for chop-point (原始沙土路) masks.

    Pass `None` to restore the classic OpenCV HSV colour-window rules.
    """
    global _ai_tile_segmenter
    _ai_tile_segmenter = segmenter
    _LINE_CACHE.clear()


def _filter_line_components(mask: Frame) -> Frame:
    h, w = mask.shape[:2]
    cleaned = mask.copy()
    cleaned[build_chop_hud_mask(h, w) > 0] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats((cleaned > 0).astype(np.uint8), connectivity=8)
    out = np.zeros((h, w), np.uint8)
    for i in range(1, n):
        if max(stats[i, 2], stats[i, 3]) >= LINE_MIN_EXTENT_PX and stats[i, 4] >= LINE_MIN_AREA_PX:
            out[labels == i] = 255
    return out


def _segment_line_route_with_ai(
    frame: Frame, light: LineLight, segmenter: Any
) -> tuple[tuple[Frame, Frame, Frame], Frame | None]:
    """`(line, soil, hsv)` with the AI line added to the classic one, and the classic line alone for chop tiles.

    The AI line alone misses what the classic reading holds (case library: short stretches between crowns and
    beside the feet, so a road going on read as its end), while it keeps lines the classic colour windows lose
    to the light. Together the route sees both; soil stays the classic mask the chop-tile rules were measured on.

    Once the AI sees the line, the classic one only counts between soil the AI takes for road as well. A chop tile
    in the shade and a tree trunk have the soil's color, so the snow between one of them and the road passed for the
    line: the leg was read leaning over to it (6-10 deg with the camera straight) or ~50 px aside (live 12-27 11:17).
    """
    seg_res = segmenter.segment(frame)
    if seg_res is None:
        return _segment_line_route_uncached(frame, light), None
    cv_line, soil, hsv = _segment_line_route_uncached(frame, light, seg_res.soil_mask if seg_res.white_line_px else None)
    line = _filter_line_components(cv2.bitwise_or(cv_line, seg_res.white_line_mask))
    return (line, soil, hsv), cv_line


def segment_line_route(frame: Frame, *, light: LineLight | None = None) -> tuple[Frame, Frame, Frame]:
    """Return read-only masks (line, soil) and the HSV frame."""
    return _line_scene(frame, light=light, include_tiles=False).masks


def _line_scene(frame: Frame, light: LineLight | None = None, *, include_tiles: bool = True) -> _LineScene:
    eff_light = _light if light is None else light
    seg = _ai_segmenter
    tile_seg = _ai_tile_segmenter
    seg_tag = 0 if seg is None else id(seg)
    tile_seg_tag = 0 if tile_seg is None else id(tile_seg)
    base = _LINE_CACHE.get_or_compute(
        frame,
        (eff_light, seg_tag, 0),
        lambda: _build_line_base(frame, eff_light, seg, tile_seg_evaluated=tile_seg is None),
    )
    if not include_tiles or tile_seg is None:
        return base
    return _LINE_CACHE.get_or_compute(
        frame,
        (eff_light, seg_tag, tile_seg_tag),
        lambda: _attach_tile_mask(frame, base, tile_seg),
    )


def _build_line_base(
    frame: Frame, eff_light: LineLight, seg: Any | None, *, tile_seg_evaluated: bool
) -> _LineScene:
    tile_line: Frame | None = None
    if seg is not None:
        masks, tile_line = _segment_line_route_with_ai(frame, eff_light, seg)
    else:
        masks = _segment_line_route_uncached(frame, eff_light)
    freeze_masks(*masks, tile_line)
    return _LineScene(masks, eff_light, tile_line, None, tile_seg_evaluated=tile_seg_evaluated)


def _attach_tile_mask(frame: Frame, base: _LineScene, tile_seg: Any) -> _LineScene:
    tile_mask: Frame | None = None
    if int(np.count_nonzero(base.masks[0])) > 0:
        tile_res = tile_seg.segment(frame)
        if tile_res is not None:
            tile_mask = tile_res.tile_mask.copy()
    freeze_masks(tile_mask)
    return _LineScene(base.masks, base.light, base.tile_line, tile_mask, tile_seg_evaluated=True)


def detect_route_line(frame: Frame) -> Frame:
    """Return a read-only `uint8` mask (`255` = white route line) for a `1280x720` frame."""
    return segment_line_route(frame)[0]


def _line_candidates(hsv: Frame, light: LineLight) -> MaskBool:
    """Bool mask of thin white / pale-blue pixels: the line's colors, before any check of the road around them."""
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    whiteish = (sat <= LINE_WHITE_S_MAX) & ((val >= LINE_V_MIN) | ((val >= LINE_SHADE_V_MIN) & (hue < LINE_BLUE_H[0])))
    blue_v_min = LINE_DUSK_BLUE_V_MIN if light.dusk or light.sun == 0.0 else LINE_V_MIN
    blueish = (hue >= LINE_BLUE_H[0]) & (hue <= LINE_BLUE_H[1]) & (sat <= LINE_BLUE_S_MAX) & (val >= blue_v_min)
    tophat = cv2.morphologyEx(
        val, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (LINE_TOPHAT_KERNEL_PX,) * 2)
    )
    return (whiteish | blueish) & (tophat >= LINE_TOPHAT_MIN)


def _line_beside_soil(hsv: Frame, soil: Frame, light: LineLight) -> Frame:
    """`uint8` mask of line-colored stretches with soil on at least one side (left or right).

    Between two crowns only a sliver of the road shows: the line in it has soil on one side and leaves on the
    other (ginkgo at 19:34), so the main mask (soil on both sides) drops it. Only good for telling whether
    a hidden leg goes on, along the leg's own column.
    """
    h, w = soil.shape[:2]
    cand = _line_candidates(hsv, light)
    s8 = (soil > 0).astype(np.uint8)
    k = LINE_FLANK_PX
    left = cv2.dilate(s8, np.ones((1, k), np.uint8), anchor=(k - 1, 0))
    right = cv2.dilate(s8, np.ones((1, k), np.uint8), anchor=(0, 0))
    seed = (cand & (cv2.bitwise_or(left, right) > 0)).astype(np.uint8)
    seed[build_chop_hud_mask(h, w) > 0] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    out = np.zeros((h, w), np.uint8)
    for i in range(1, n):
        if max(stats[i, 2], stats[i, 3]) >= LINE_MIN_EXTENT_PX and stats[i, 4] >= LINE_MIN_AREA_PX:
            out[labels == i] = 255
    return out


def _segment_line_route_uncached(
    frame: Frame, light: LineLight, road: Frame | None = None
) -> tuple[Frame, Frame, Frame]:
    """`(line, soil, hsv)` by color; with `road` given, the line only counts between soil that lies on it."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    cand = _line_candidates(hsv, light)

    purple = (hue >= SOIL_PURPLE_H[0]) & (hue <= SOIL_PURPLE_H[1]) & (sat >= SOIL_PURPLE_S_MIN)
    sand = (hue >= SOIL_SAND_H[0]) & (hue <= SOIL_SAND_H[1]) & (sat >= SOIL_SAND_S_MIN)
    grey_soil = (val <= SOIL_GREY_V_MAX) & (sat <= SOIL_GREY_S_MAX) & ~sand
    dark_soil = (((val <= SOIL_DARK_V_MAX) & (sat <= SOIL_DARK_S_MAX)) | grey_soil) & ~purple
    brown_soil = (
        (val <= SOIL_BROWN_V_MAX)
        & (sat >= SOIL_BROWN_S_MIN)
        & ((hue <= SOIL_BROWN_H_MAX) | (hue >= SOIL_RED_H_MIN))
    )
    if light.soil_brown_v_max > SOIL_BROWN_V_MAX:  # Strong sun: the soil's own brown, brighter.
        brown_soil |= (
            (val > SOIL_BROWN_V_MAX)
            & (val <= light.soil_brown_v_max)
            & (sat >= SOIL_SUNLIT_S_MIN)
            & (hue >= SOIL_SUNLIT_H[0])
            & (hue <= SOIL_SUNLIT_H[1])
        )
    soil = (dark_soil | brown_soil).astype(np.uint8)
    beside = soil if road is None else cv2.bitwise_and(soil, (road > 0).astype(np.uint8))
    k = LINE_FLANK_PX
    left = cv2.dilate(beside, np.ones((1, k), np.uint8), anchor=(k - 1, 0))
    right = cv2.dilate(beside, np.ones((1, k), np.uint8), anchor=(0, 0))
    up = cv2.dilate(beside, np.ones((k, 1), np.uint8), anchor=(0, k - 1))
    down = cv2.dilate(beside, np.ones((k, 1), np.uint8), anchor=(0, 0))
    flanked = cv2.bitwise_or(cv2.bitwise_and(left, right), cv2.bitwise_and(up, down)) > 0

    cand_u8 = cand.astype(np.uint8)
    seed = (cand & flanked).astype(np.uint8)
    # A corner joint has line (not soil) on two sides: grow the accepted line back into touching candidates.
    kernel = np.ones((5, 5), np.uint8)
    for _ in range(4):
        grown = cv2.bitwise_and(cv2.dilate(seed, kernel), cand_u8)
        if np.array_equal(grown, seed):
            break
        seed = grown
    seed[build_chop_hud_mask(h, w) > 0] = 0

    n, labels, stats, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    out = np.zeros((h, w), np.uint8)
    for i in range(1, n):
        if max(stats[i, 2], stats[i, 3]) >= LINE_MIN_EXTENT_PX and stats[i, 4] >= LINE_MIN_AREA_PX:
            out[labels == i] = 255
    return out, soil * 255, hsv


def line_lighting(hsv: Frame, line: Frame) -> str:
    """`"night"` when the line reads pale blue, else `"day"` (white)."""
    sel = line > 0
    if int(np.count_nonzero(sel)) < 200:
        return "day"
    sat = float(np.median(hsv[..., 1][sel]))
    hue = float(np.median(hsv[..., 0][sel]))
    return "night" if sat > LINE_WHITE_S_MAX and LINE_BLUE_H[0] <= hue <= LINE_BLUE_H[1] else "day"


def _night_sand(hue: Frame, sat: Frame, val: Frame, *, warm: bool = True) -> MaskBool:
    """Night sand: pale grey, warm early in the night or by a lamp (`warm`), dim teal-grey under a crown.

    At dusk the warm window would take the shaded edge of a ginkgo crown (17:22, H ~14, S ~65, V ~100).
    """
    lit = (val >= TASK_NIGHT_V[0]) & (val <= TASK_NIGHT_V[1])
    pale = sat <= TASK_NIGHT_S_MAX
    if warm:
        pale |= (sat <= TASK_NIGHT_WARM_S_MAX) & (hue <= TASK_NIGHT_WARM_H_MAX)
    m = lit & pale
    m |= (
        (hue >= TASK_NIGHT_SHADE_H[0]) & (hue <= TASK_NIGHT_SHADE_H[1]) & (sat <= TASK_NIGHT_SHADE_S_MAX)
        & (val >= TASK_NIGHT_SHADE_V[0]) & (val < TASK_NIGHT_SHADE_V[1])
    )
    return m


def detect_task_tiles(
    hsv: Frame, lighting: str, light: LineLight | None = None, *, soil_sv: tuple[float, float] | None = None
) -> Frame:
    """`uint8` mask of 原始沙土路 task tiles under the given lighting (HUD and the player sprite removed).

    `soil_sv`: median saturation and brightness of the road under the player, for the dusk grey-pink sand
    (`SAND_DUSK_SOIL_S_RATIO`, `SAND_DUSK_SOIL_V_RATIO`).
    """
    return _task_masks(hsv, lighting, light, soil_sv)[0]


def _task_masks(
    hsv: Frame, lighting: str, light: LineLight | None, soil_sv: tuple[float, float] | None
) -> tuple[Frame, MaskBool]:
    """`detect_task_tiles` and, apart, where a color window took the pixel (not only the dusk grey-pink rule)."""
    h, w = hsv.shape[:2]
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if lighting == "night":
        m = _night_sand(hue, sat, val)
        windowed = m
    else:
        light = light or _light
        day = (light.task_day_h[0], light.task_day_h[1], TASK_DAY_S[0], light.task_day_s_max, light.task_day_v_min)
        # At dusk while the sun is still up (`DUSK_START_H` to sunset) the afternoon window counts as well.
        windows = ((*SAND_DUSK, day) if light.sun else SAND_DUSK) if light.dusk else (day,)
        m = np.zeros(hue.shape, bool)
        for h_lo, h_hi, s_lo, s_hi, v_min in windows:
            m |= (hue >= h_lo) & (hue <= h_hi) & (sat >= s_lo) & (sat <= s_hi) & (val >= v_min)
        if light.dusk:  # Where in the scene night has already fallen: its sand.
            m |= _night_sand(hue, sat, val, warm=False)
        windowed = m.copy()
        if light.dusk and soil_sv is not None:
            soil_s, soil_v = soil_sv
            reddish = (hue <= SAND_DUSK_GREY_H[0]) | (hue >= SAND_DUSK_GREY_H[1]) | (sat <= SAND_DUSK_GREY_S_ANY_H)
            paler = (sat <= SAND_DUSK_SOIL_S_RATIO * soil_s) | (
                (sat <= soil_s) & (val >= SAND_DUSK_SOIL_V_RATIO * soil_v)
            )
            m |= reddish & paler & (val >= SAND_DUSK_GREY_V[0]) & (val <= SAND_DUSK_GREY_V[1])
    mask = m.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask[build_chop_hud_mask(h, w) > 0] = 0
    mask[build_player_sprite_mask(h, w) > 0] = 0
    return mask, windowed


def _row_runs(row: Frame, x_off: int) -> list[tuple[int, int]]:
    """`[x0, x1)` runs of nonzero pixels in one mask row (`x_off` added)."""
    if not cv2.countNonZero(row):
        return []
    # A zero at each end closes runs touching either edge of the search window.
    padded = np.zeros(row.size + 2, dtype=np.bool_)
    padded[1:-1] = row
    edges = (padded[1:] != padded[:-1]).nonzero()[0].tolist()
    return [(a + x_off, b + x_off) for a, b in zip(edges[::2], edges[1::2])]


def _skew_from_slope(slope: float) -> float:
    """Yaw (deg) of a leg running `x = a + slope * (y - oy)` on screen, as `estimate_grid_skew_deg` reports it."""
    foreshorten = float(GRID_STEP_Y) / float(GRID_STEP_X)
    ang4 = 4.0 * math.atan2(1.0 / foreshorten, slope)
    return float(math.degrees(0.25 * math.atan2(math.sin(ang4), math.cos(ang4))))


def _fit_leg(points: list[tuple[int, float]], ox: int, oy: int) -> tuple[float, float, int] | None:
    """Robust `x = a + b * (y - oy)` through `(y, x)` run centers; prefers the leg closest to the center."""
    if len(points) < LEG_MIN_INLIER_ROWS:
        return None
    ys = np.array([p[0] for p in points], dtype=np.float64) - float(oy)
    xs = np.array([p[1] for p in points], dtype=np.float64)
    order = np.argsort(ys)
    ys, xs = ys[order], xs[order]
    best: tuple[float, float, float] | None = None
    near: tuple[float, float, float] | None = None  # The best one that passes close to the feet.
    n = len(ys)
    step = max(1, n // 40)
    for i in range(0, n, step):
        for j in range(i + max(1, n // 6), n, step):
            dy = ys[j] - ys[i]
            if abs(dy) < 20.0:
                continue
            b = float((xs[j] - xs[i]) / dy)
            if abs(b) > 0.6:  # Steeper than ~24 deg yaw: not a leg running up the screen.
                continue
            a = float(xs[i] - b * ys[i])
            inl = np.abs(xs - (a + b * ys)) <= LEG_INLIER_PX
            cnt = int(np.count_nonzero(inl))
            if cnt < LEG_MIN_INLIER_ROWS:
                continue
            score = cnt - abs(a - float(ox)) / 20.0
            if best is None or score > best[2]:
                best = (a, b, score)
            if abs(a - float(ox)) <= LEG_NEAR_PX and (near is None or score > near[2]):
                near = (a, b, score)
    if best is None:
        # All points on one row band (or a single short leg): a vertical leg straight through them.
        a = float(np.median(xs))
        cnt = int(np.count_nonzero(np.abs(xs - a) <= LEG_INLIER_PX))
        if cnt < LEG_MIN_INLIER_ROWS:
            return None
        return (a, 0.0, cnt)
    if near is not None and near != best:
        on_best = np.abs(xs - (best[0] + best[1] * ys)) <= LEG_TRACK_TOL_PX
        if np.any(on_best & (np.abs(xs - (near[0] + near[1] * ys)) <= LEG_INLIER_PX)):
            # Only leaning over from that longer leg to the feet: a near one has to show rows of its own.
            own = _fit_leg([(int(y) + oy, float(x)) for y, x in zip(ys[~on_best], xs[~on_best])], ox, oy)
            if own is not None and abs(own[0] - ox) <= LEG_NEAR_PX:
                return own
            near = None
    a, b, _ = near or best
    for _ in range(2):  # Least-squares refine on the inliers.
        inl = np.abs(xs - (a + b * ys)) <= LEG_INLIER_PX
        if int(np.count_nonzero(inl)) < LEG_MIN_INLIER_ROWS or np.ptp(ys[inl]) < 10.0:
            break
        b, a = np.polyfit(ys[inl], xs[inl], 1)
    cnt = int(np.count_nonzero(np.abs(xs - (a + b * ys)) <= LEG_INLIER_PX))
    return (float(a), float(b), cnt)


def _resume_ahead(
    visible: Frame, leg_x: Callable[[float], float], oy: int, y_start: int, ahead: float
) -> float | None:
    """Rows to where the leg shows again further up, past a gap longer than `extent` bridges (a crown)."""
    h, w = visible.shape[:2]
    run_rows = 0
    first_seen: int | None = None
    y = y_start
    while y > 92:
        x = leg_x(y)
        xa = int(max(0, x - LEG_TRACK_TOL_PX - LINE_RUN_MAX_W))
        xb = int(min(w, x + LEG_TRACK_TOL_PX + LINE_RUN_MAX_W))
        hit = any(
            r0 - LEG_TRACK_TOL_PX <= x <= r1 - 1 + LEG_TRACK_TOL_PX and r1 - r0 <= LINE_RUN_MAX_W
            for r0, r1 in _row_runs(visible[y, xa:xb], xa)
        ) if 0 <= y < h else False
        if hit:
            first_seen = y if first_seen is None else first_seen
            run_rows += 1
            if run_rows >= RESUME_MIN_ROWS:
                found = float(oy - first_seen)
                return None if found <= ahead + LEG_MAX_GAP_ROWS else found
        else:
            run_rows, first_seen = 0, None
        y -= 1
    return None


def observe_line_route(frame: Frame, *, include_tiles: bool = True) -> LineRouteView:
    """Read the route around the player from the white line.

    The character's sprite hides the line from its head down to its feet (`build_player_sprite_mask`): the
    leg through the player's column is fitted from what shows above the head and below the feet, and rows
    under the sprite never count as a gap.

    Pass `include_tiles=False` on control-only frames (camera yaw alignment, startup check, recentering,
    chop-lunge polls, end probes) to skip `chop_tile_seg` inference and task-tile scanning while keeping
    the white-line segmentation cached for any subsequent full read of the same frame.
    """
    scene = _line_scene(frame, include_tiles=include_tiles)
    return scene.view if include_tiles else scene.line_only_view


def _observe_line_route(
    line: Frame,
    soil: Frame,
    hsv: Frame,
    light: LineLight,
    *,
    tile_line: Frame | None = None,
    tile_mask: Frame | None = None,
    include_tiles: bool = True,
) -> LineRouteView:
    h, w = line.shape[:2]
    tl_mask = line if tile_line is None else tile_line
    ox, oy = PLAYER_TILE_CENTER_XY
    line_px = int(np.count_nonzero(line))
    lighting = "dusk" if light.dusk else line_lighting(hsv, line)
    sprite = build_player_sprite_mask(h, w) > 0
    visible = line.copy()
    visible[sprite] = 0
    sprite_rows = np.flatnonzero(sprite.any(axis=1))
    sprite_cols = np.flatnonzero(sprite.any(axis=0))
    sy0, sy1 = (int(sprite_rows[0]), int(sprite_rows[-1]) + 1) if sprite_rows.size else (oy, oy)
    sx0, sx1 = (int(sprite_cols[0]), int(sprite_cols[-1]) + 1) if sprite_cols.size else (ox, ox)

    if line_px == 0:
        return LineRouteView(None, None, 0.0, 0.0, (), False, False, 0, lighting=lighting)

    # 1. The leg through the player's column: narrow runs near the center, robustly fitted.
    x0w, x1w = max(0, ox - LEG_SEARCH_HALF_W), min(w, ox + LEG_SEARCH_HALF_W)
    points: list[tuple[int, float]] = []
    y_lo, y_hi = max(0, oy + LEG_FIT_ROWS[0]), min(h, oy + LEG_FIT_ROWS[1])
    for y in range(y_lo, y_hi):
        for a, b in _row_runs(visible[y, x0w:x1w], x0w):
            if LINE_RUN_MIN_W <= b - a <= LINE_RUN_MAX_W:
                points.append((y, 0.5 * (a + b - 1)))
    fit = _fit_leg(points, ox, oy)
    if fit is None:
        branches = _find_branches(visible, None, oy, sx0, sx1, sy0, sy1)
        tiles = _task_tiles(hsv, lighting, light, soil, tl_mask, None, tile_mask=tile_mask) if include_tiles else ()
        # Just turned onto a leg whose near part the sprite covers and a crown the rest: the line straight up
        # the player's column further on still says it goes on.
        resume = _resume_ahead(visible, lambda y: float(ox), oy, sy0 - 1, 0.0)
        return LineRouteView(
            None, None, 0.0, 0.0, branches, False, resume is not None, line_px,
            lighting=lighting, tiles=tiles, resume_ahead_px=resume,
        )
    a, b, leg_rows = fit
    jog_row = _jog_row_below(visible, points, (a, b), ox, oy, sx0, sx1, sy0, sy1)
    if jog_row is not None:
        # The leg fitted runs on past a Z bend a tile aside; the player's own leg is the one up to the bend.
        own = _fit_leg([p for p in points if p[0] > jog_row + JOG_ONWARD_TOL_PX], ox, oy)
        beside = a + (GRID_STEP_X if a < ox else -GRID_STEP_X)
        if own is not None and abs(own[0] - ox) < abs(a - ox):
            a, b, leg_rows = own
        elif own is None and abs(beside - ox) < abs(a - ox) and _open_share(
            (visible > 0) | (soil > 0),
            sprite,
            (jog_row + 0.3 * GRID_STEP_Y, oy - 0.3 * GRID_STEP_Y),
            (beside - 0.4 * GRID_STEP_X, beside + 0.4 * GRID_STEP_X),
        ) >= END_CAP_SOIL_MIN_RATIO:
            a = beside  # The sprite hides its line, not the road beside it.
    a = _leg_past_bend(visible, soil, sprite, points, (a, b), ox, oy, sy0)

    def leg_x(y: float) -> float:
        return a + b * (y - oy)

    def hidden(y: int) -> bool:
        x = leg_x(y)
        return sy0 <= y < sy1 and sx0 - 6 <= x <= sx1 + 6

    def seen(y: int) -> bool:
        if y < 0 or y >= h:
            return False
        x = leg_x(y)
        # Any line pixel within tolerance counts here, regardless of run width.
        xa = max(0, math.ceil(x - LEG_TRACK_TOL_PX))
        xb = min(w, math.floor(x + LEG_TRACK_TOL_PX) + 1)
        return xa < xb and bool(cv2.countNonZero(visible[y, xa:xb]))

    def extent(direction: int) -> tuple[float, int]:
        """Rows from the feet along the leg (`-1` = up/ahead, `+1` = down/behind) up to its last seen row, and the
        open rows before its first sight.

        The leg may start a little away from the sprite (walked past the route's end, or a crown right above
        the head); once seen, a longer gap than `LEG_MAX_GAP_ROWS` ends it.
        """
        last = None
        gap = 0
        start_gap = 0
        y = oy
        limit = 92 if direction < 0 else h - 1  # Top HUD strip.
        while (y > limit) if direction < 0 else (y < limit):
            y += direction
            if hidden(y):
                continue
            if seen(y):
                if last is None:
                    start_gap = gap
                last = y
                gap = 0
            else:
                gap += 1
                if gap > (LEG_MAX_GAP_ROWS if last is not None else LEG_MAX_START_GAP_ROWS):
                    break
        return (float(abs(last - oy)), start_gap) if last is not None else (0.0, 0)

    ahead, ahead_gap = extent(-1)
    behind, _ = extent(+1)
    under_feet = any(seen(y) for y in range(sy1, min(h, sy1 + UNDER_FEET_ROWS)))
    first_below = next((y for y in range(sy1, min(h, sy1 + 4 * GRID_STEP_Y)) if seen(y)), None)

    def soil_cap(y0: int, y1: int, x: float) -> float | None:
        """Soil share of the open (non-sprite) pixels in a box over the leg; `None` when none are open."""
        cx0, cx1 = int(max(0, x - 30)), int(min(w, x + 30))
        y0, y1 = max(0, y0), min(h, y1)
        if cx1 <= cx0 or y1 <= y0:
            return None
        open_px = ~sprite[y0:y1, cx0:cx1]
        n_open = int(np.count_nonzero(open_px))
        if n_open < 60:
            return None
        return float(np.count_nonzero((soil[y0:y1, cx0:cx1] > 0) & open_px)) / float(n_open)

    behind_capped = True
    if first_below is not None:
        cap = soil_cap(int(first_below - 0.4 * GRID_STEP_Y), first_below - 4, leg_x(first_below))
        behind_capped = cap is None or cap >= END_CAP_SOIL_MIN_RATIO

    resume_from = int(oy - ahead) - 1 if ahead > 0.0 else sy0 - 1
    resume_ahead = _resume_ahead(visible, leg_x, oy, resume_from, ahead)
    if resume_ahead is None and ahead < RESUME_LOOSE_BELOW_PX:
        # The leg stops close ahead: a sliver of it between crowns, soil on one side only, still says it goes on.
        loose = _line_beside_soil(hsv, soil, light)
        loose[sprite] = 0
        resume_ahead = _resume_ahead(loose, leg_x, oy, resume_from, ahead)
    branches = _find_branches(visible, leg_x, oy, sx0, sx1, sy0, sy1)

    hidden_ahead = False
    end_ahead = False
    if ahead > 0.0:
        y_top = oy - ahead
        at_top = [br for br in branches if abs((oy + br.dy) - y_top) <= 0.5 * GRID_STEP_Y]
        # Running off the top of the view is neither an end nor hidden.
        if not at_top and y_top > 92 + LEG_MAX_GAP_ROWS:
            xt = leg_x(y_top)
            cx0, cx1 = int(max(0, xt - 30)), int(min(w, xt + 30))
            cy0, cy1 = int(max(0, y_top - 0.4 * GRID_STEP_Y)), int(max(0, y_top - 6))
            cap = (
                float(np.count_nonzero(soil[cy0:cy1, cx0:cx1])) / float((cx1 - cx0) * (cy1 - cy0))
                if cx1 > cx0 and cy1 > cy0
                else 0.0
            )
            by0, by1 = int(max(0, y_top - 1.1 * GRID_STEP_Y)), int(max(0, y_top - 0.6 * GRID_STEP_Y))
            beyond = (
                float(np.count_nonzero(soil[by0:by1, cx0:cx1])) / float((cx1 - cx0) * (by1 - by0))
                if cx1 > cx0 and by1 > by0
                else 0.0
            )
            end_ahead = cap >= END_CAP_SOIL_MIN_RATIO and beyond <= END_BEYOND_SOIL_MAX and resume_ahead is None
            hidden_ahead = not end_ahead
    elif resume_ahead is not None:
        hidden_ahead = True

    if ahead > 0:
        y = oy - min(ahead, 140)
        video_annotations.publish_route(
            (ox, oy), (leg_x(y), y), (leg_x(oy - ahead), oy - ahead),
            lane=((leg_x(oy), oy), (leg_x(oy - ahead), oy - ahead)),
        )
    else:
        video_annotations.publish("path", ())
    return LineRouteView(
        rail_x=float(leg_x(oy)),
        skew_deg=_skew_from_slope(b),
        ahead_px=ahead,
        behind_px=behind,
        branches=branches,
        end_ahead=end_ahead,
        hidden_ahead=hidden_ahead,
        line_px=line_px,
        under_feet=under_feet,
        lighting=lighting,
        tiles=_task_tiles(hsv, lighting, light, soil, tl_mask, leg_x, tile_mask=tile_mask) if include_tiles else (),
        leg_rows=int(leg_rows),
        gap_behind_px=None if first_below is None else float(first_below - oy),
        behind_capped=behind_capped,
        resume_ahead_px=resume_ahead,
        ahead_gap_px=float(ahead_gap),
    )


# --- Yaw at any angle -----------------------------------------------------------------------------------------
YAW_ROAD_NEAR_PX = 45  # Soil this close to the line is the road tile it is printed on.
YAW_MIN_COHERENCE = 0.35


def estimate_route_yaw_deg(frame: Frame, *, light: LineLight | None = None) -> float | None:
    """Camera yaw off the route grid at any angle (modulo 90 deg), from the line and the road tiles under it.

    A leg is only fitted within ~24 deg of straight up the screen. At the start the camera may face any way, so
    this reads the edges of the line and of the soil squares right beside it (they all run along or across the
    grid): edge directions folded four ways, with the ground's foreshortening undone. Same sign as
    `LineRouteView.skew_deg`. `None` without enough line, or when the edges do not agree on a grid.
    Pass `light` explicitly to avoid reading module-global `_light`.
    """
    h, w = frame.shape[:2]
    line, soil, _ = segment_line_route(frame, light=light)
    if int(np.count_nonzero(line)) < LINE_MIN_AREA_PX:
        return None
    k = 2 * YAW_ROAD_NEAR_PX + 1
    near = cv2.dilate(line, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    road = cv2.bitwise_or(line, cv2.bitwise_and(soil, near))
    # Cutting the sprite / HUD boxes out of the mask would add straight screen-aligned edges: drop the edges
    # there instead.
    ignore = cv2.dilate(
        cv2.bitwise_or(build_chop_hud_mask(h, w), build_player_sprite_mask(h, w)), np.ones((15, 15), np.uint8)
    )
    foreshorten = float(GRID_STEP_Y) / float(GRID_STEP_X)
    flat_h = int(round(h / foreshorten))
    flat = cv2.GaussianBlur(road.astype(np.float32), (0, 0), 3.0)
    flat = cv2.resize(flat, (w, flat_h), interpolation=cv2.INTER_LINEAR)
    gx = cv2.Sobel(flat, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(flat, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    mag[cv2.resize(ignore, (w, flat_h), interpolation=cv2.INTER_NEAREST) > 0] = 0.0
    sel = mag > 0.1 * float(mag.max()) if float(mag.max()) > 0.0 else None
    if sel is None or int(np.count_nonzero(sel)) < 200:
        return None
    phi = np.arctan2(gy[sel], gx[sel])
    wgt = mag[sel]
    c = float(np.sum(wgt * np.cos(4.0 * phi)))
    s4 = float(np.sum(wgt * np.sin(4.0 * phi)))
    if math.hypot(c, s4) < YAW_MIN_COHERENCE * float(np.sum(wgt)):
        return None
    return float(math.degrees(0.25 * math.atan2(s4, c)))


def _soil_sv_near(hsv: Frame, soil: Frame, line: Frame, leg_x) -> tuple[float, float] | None:
    """Median (S, V) of the road beside the line around the player's feet; `None` off dusk or too little."""
    h, w = hsv.shape[:2]
    ox, oy = PLAYER_TILE_CENTER_XY
    y0, y1 = max(0, oy + SAND_DUSK_SOIL_ROWS[0]), min(h, oy + SAND_DUSK_SOIL_ROWS[1])
    ys = np.arange(y0, y1)
    xs = np.array([leg_x(float(y)) if leg_x is not None else float(ox) for y in ys])[:, None]
    off = np.abs(np.arange(w)[None, :] - xs)
    band = (off >= SAND_DUSK_SOIL_BAND[0]) & (off <= SAND_DUSK_SOIL_BAND[1])
    sel = band & (soil[y0:y1] > 0) & (line[y0:y1] == 0) & (build_player_sprite_mask(h, w)[y0:y1] == 0)
    if int(np.count_nonzero(sel)) < SAND_DUSK_SOIL_MIN_PX:
        return None
    return float(np.median(hsv[y0:y1, :, 1][sel])), float(np.median(hsv[y0:y1, :, 2][sel]))


def _split_oversized_ai_blobs(mask: Frame) -> Frame:
    """Split adjacent AI chop-tile blobs that slightly touch (`> TASK_MAX_BOX_PX`) via local erosion."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    oversized = [
        i
        for i in range(1, n)
        if (int(stats[i, 2]) > TASK_MAX_BOX_PX[0] or int(stats[i, 3]) > TASK_MAX_BOX_PX[1])
        and int(stats[i, 2]) <= 2 * TASK_MAX_BOX_PX[0]
        and int(stats[i, 3]) <= 2 * TASK_MAX_BOX_PX[1]
    ]
    if not oversized:
        return mask
    out = mask.copy()
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for i in oversized:
        bx, by, bw, bh = (int(stats[i, j]) for j in range(4))
        comp = (labels[by : by + bh, bx : bx + bw] == i).astype(np.uint8) * 255
        eroded = comp
        split_ok = False
        for _ in range(3):
            eroded = cv2.erode(eroded, k5, iterations=1)
            sn, _, sstats, _ = cv2.connectedComponentsWithStats(eroded, connectivity=8)
            valid_subs = [
                j
                for j in range(1, sn)
                if int(sstats[j, 4]) >= TASK_AI_PARTIAL_MIN_AREA_PX
                and int(sstats[j, 2]) <= TASK_MAX_BOX_PX[0]
                and int(sstats[j, 3]) <= TASK_MAX_BOX_PX[1]
            ]
            if len(valid_subs) >= 2:
                out[by : by + bh, bx : bx + bw][comp > 0] = 0
                out[by : by + bh, bx : bx + bw][eroded > 0] = 255
                split_ok = True
                break
        if not split_ok:
            # Leave oversized blob untouched so downstream max-box filter rejects genuine huge regions.
            pass
    return out


def _task_tiles(
    hsv: Frame,
    lighting: str,
    light: LineLight,
    soil: Frame,
    line: Frame,
    leg_x,
    *,
    tile_mask: Frame | None = None,
) -> tuple[ForwardChopTile, ...]:
    h, w = hsv.shape[:2]
    ox, oy = PLAYER_TILE_CENTER_XY
    using_ai = tile_mask is not None
    if tile_mask is not None:
        ai_m = (
            tile_mask
            if tile_mask.shape[:2] == (h, w)
            else cv2.resize(tile_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        )
        mask = (ai_m > 0).astype(np.uint8) * 255
        mask[build_chop_hud_mask(h, w) > 0] = 0
        mask[build_player_sprite_mask(h, w) > 0] = 0
        mask = _split_oversized_ai_blobs(mask)
        windowed: MaskBool | None = None
    else:
        soil_sv = _soil_sv_near(hsv, soil, line, leg_x) if light.dusk else None
        mask, windowed = _task_masks(hsv, lighting, light, soil_sv)
    min_partial_area = TASK_AI_PARTIAL_MIN_AREA_PX if using_ai else TASK_PARTIAL_MIN_AREA_PX
    min_partial_side = TASK_AI_PARTIAL_MIN_SIDE_PX if using_ai else TASK_PARTIAL_MIN_SIDE_PX
    min_partial_fill = TASK_AI_PARTIAL_MIN_FILL if using_ai else TASK_PARTIAL_MIN_FILL
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out: list[ForwardChopTile] = []
    tile_boxes = []
    for i in range(1, n):
        area = int(stats[i, 4])
        if area < min_partial_area or stats[i, 2] > TASK_MAX_BOX_PX[0] or stats[i, 3] > TASK_MAX_BOX_PX[1]:
            continue
        partial = area < TASK_MIN_AREA_PX
        if partial and (
            (not using_ai and lighting == "dusk")
            or min(int(stats[i, 2]), int(stats[i, 3])) < min_partial_side
            or area < min_partial_fill * int(stats[i, 2]) * int(stats[i, 3])
        ):
            continue
        if not using_ai and lighting in ("night", "dusk"):
            bx, by, bw, bh = (int(v) for v in stats[i, :4])
            blob = labels[by : by + bh, bx : bx + bw] == i
            px = hsv[by : by + bh, bx : bx + bw][blob]
            tinted = px[px[:, 1] >= TASK_NIGHT_HUE_S_MIN, 0]
            if 2 * tinted.size >= area and TASK_NIGHT_COOL_H[0] <= float(np.median(tinted)) <= TASK_NIGHT_COOL_H[1]:
                continue  # Paving or cobbles, not sand.
            if lighting == "dusk" and bw <= TASK_DUSK_STRIP_MAX_W and bh >= TASK_DUSK_STRIP_RATIO * bw:
                if (
                    windowed is not None
                    and 2 * int(np.count_nonzero(windowed[by : by + bh, bx : bx + bw][blob])) < area
                ):
                    continue  # The dark middle of a stone path, not a tile.
        cx, cy = float(cents[i][0]), float(cents[i][1])
        if partial and cy - float(oy) > TASK_PARTIAL_MAX_DY:
            continue
        x_line = leg_x(cy) if leg_x is not None else float(ox)
        off = cx - x_line
        if abs(off) <= TASK_INLINE_DX:
            if partial:
                continue  # On the road itself only a whole tile counts (a piece there is sunlit soil or a prop).
            side = "ahead" if cy < oy - 0.5 * GRID_STEP_Y else "center"
        elif TASK_SIDE_DX[0] <= abs(off) <= TASK_SIDE_DX[1]:
            side = "west" if off < 0 else "east"
        else:
            continue  # Beside some other stretch of road, not this leg.
        x0 = int(stats[i, 0])
        tile_boxes.append(stats[i, :4])
        out.append(ForwardChopTile((cx, cy), cx - float(ox), cy - float(oy), side, area, x0, x0 + int(stats[i, 2])))
    video_annotations.publish_frame_boxes(
        hsv, tile_boxes, label=video_annotations.Label.TILE, scores=(t.area_px for t in out),
    )
    return tuple(sorted(out, key=lambda t: t.dy))


def _find_branches(visible, leg_x, oy: int, sx0: int, sx1: int, sy0: int, sy1: int) -> tuple[LineBranch, ...]:
    """Sideways stretches that start at the leg (or at the sprite edge where the sprite hides the joint)."""
    h, w = visible.shape[:2]
    rows: dict[str, list[tuple[int, int, bool]]] = {"west": [], "east": []}
    for y in range(93, h):
        x_leg = leg_x(y) if leg_x is not None else float(PLAYER_TILE_CENTER_XY[0])
        in_sprite_rows = sy0 <= y < sy1
        for r0, r1 in _row_runs(visible[y], 0):
            # Joint hidden by the sprite: the stretch ends at the sprite's edge on this row.
            ends_at_sprite = in_sprite_rows and (abs(r1 - sx0) <= BRANCH_TOUCH_PX or abs(r0 - sx1) <= BRANCH_TOUCH_PX)
            wide = r1 - r0 > LINE_RUN_MAX_W
            # Only the far part of a stretch shows past the sprite: a Z bend's one tile can show narrower than
            # a stretch in the open (still wider than a leg's line). Kept below only if it is one.
            if not (wide or (ends_at_sprite and r1 - r0 > BRANCH_AT_SPRITE_MIN_W)):
                continue
            touches_leg = r0 - BRANCH_TOUCH_PX <= x_leg <= r1 - 1 + BRANCH_TOUCH_PX
            if not (touches_leg or ends_at_sprite):
                continue
            if x_leg - r0 >= BRANCH_MIN_REACH_PX:
                rows["west"].append((y, int(round(x_leg - r0)), wide))
            if r1 - 1 - x_leg >= BRANCH_MIN_REACH_PX:
                rows["east"].append((y, int(round(r1 - 1 - x_leg)), wide))
    out: list[LineBranch] = []
    for side, items in rows.items():
        band: list[tuple[int, int, bool]] = []
        for y, reach, wide in items + [(10**9, 0, False)]:
            if band and y - band[-1][0] > 4:
                if len(band) >= BRANCH_MIN_ROWS:
                    ys = [r[0] for r in band]
                    wide_rows = sum(1 for r in band if r[2])
                    br = LineBranch(side, float(np.mean(ys)) - float(oy), max(r[1] for r in band))
                    onward_rows = _runs_on_rows(visible, leg_x, oy, br, -1)
                    br = LineBranch(
                        br.side,
                        br.dy,
                        br.reach_px,
                        onward_rows >= RESUME_MIN_ROWS,
                        _runs_on(visible, leg_x, oy, br, 1),
                        band_rows=len(band),
                        wide_rows=wide_rows,
                        onward_rows=onward_rows,
                    )
                    # A narrow piece beside the sprite with no leg going on from it: a task tile's pale edge at
                    # night, say, not a stretch of line.
                    if br.jog or wide_rows >= BRANCH_MIN_ROWS:
                        out.append(br)
                band = []
            band.append((y, reach, wide))
    return tuple(sorted(out, key=lambda br: (br.side, br.dy)))


def _runs_on_rows(visible: Frame, leg_x, oy: int, br: LineBranch, direction: int) -> int:
    """Count rows where the line runs on up (`-1`) or down (`+1`) from a one-tile sideways stretch."""
    if br.reach_px > JOG_MAX_REACH_PX:
        return 0
    y_br = int(round(oy + br.dy))
    x_leg = leg_x(y_br) if leg_x is not None else float(PLAYER_TILE_CENTER_XY[0])
    x_far = x_leg + (br.reach_px if br.side == "east" else -br.reach_px)
    hits = 0
    # Past the stretch's own rows (it is the line's width tall), over the next tile.
    for y in range(y_br + direction * JOG_ONWARD_TOL_PX, y_br + direction * GRID_STEP_Y, direction):
        if 92 < y < visible.shape[0] and any(
            r1 - r0 <= LINE_RUN_MAX_W and r0 - JOG_ONWARD_TOL_PX <= x_far <= r1 - 1 + JOG_ONWARD_TOL_PX
            for r0, r1 in _row_runs(visible[y], 0)
        ):
            hits += 1
    return hits


def _runs_on(visible: Frame, leg_x, oy: int, br: LineBranch, direction: int) -> bool:
    """The line runs on up (`-1`) or down (`+1`) the screen from the far end of a one-tile sideways stretch."""
    return _runs_on_rows(visible, leg_x, oy, br, direction) >= RESUME_MIN_ROWS


def _jog_row_below(
    visible: Frame,
    points: list[tuple[int, float]],
    fit: tuple[float, float],
    ox: int,
    oy: int,
    sx0: int,
    sx1: int,
    sy0: int,
    sy1: int,
) -> int | None:
    """Screen row of a Z bend when the leg fitted is the one past it, a tile aside of the player's column.

    Walking up to a Z bend, the next leg shows above the head over more rows than the player's own leg (the
    sprite hides most of that), so it wins the fit and reads as the player standing a tile off the line. It is
    the next leg when it starts at a one-tile stretch that comes from the player's column, and nothing of it
    runs below that stretch.
    """
    a, b = fit
    if abs(a - ox) < BRANCH_MIN_REACH_PX:
        return None
    side = "east" if a > ox else "west"
    for br in _find_branches(visible, None, oy, sx0, sx1, sy0, sy1):
        if br.side != side or br.reach_px > JOG_MAX_REACH_PX or br.dy > 0.5 * GRID_STEP_Y:
            continue  # With the bend behind, the leg past it is the player's own.
        y_br = oy + br.dy
        if abs(abs(a + b * br.dy - ox) - br.reach_px) > JOG_ONWARD_TOL_PX:
            continue  # The stretch does not end at the fitted leg.
        below = sum(1 for y, x in points if y > y_br + JOG_ONWARD_TOL_PX and abs(x - (a + b * (y - oy))) <= LEG_INLIER_PX)
        if below < LEG_MIN_INLIER_ROWS // 2:
            return int(round(y_br))
    return None


def _open_share(mask: MaskBool, sprite: MaskBool, rows: tuple[float, float], cols: tuple[float, float]) -> float:
    """Share of `mask` among the pixels of a box that the sprite does not hide."""
    y0, y1, x0, x1 = (max(0, int(v)) for v in (*rows, *sorted(cols)))
    seen = ~sprite[y0:y1, x0:x1]
    return float(np.count_nonzero(mask[y0:y1, x0:x1] & seen)) / float(max(1, np.count_nonzero(seen)))


def _leg_past_bend(
    visible: Frame,
    soil: Frame,
    sprite: MaskBool,
    points: list[tuple[int, float]],
    fit: tuple[float, float],
    ox: int,
    oy: int,
    sy0: int,
) -> float:
    """Where the leg passes the feet: the one fitted, or the player's own if that is the one before a Z bend passed.

    Right past the bend the sprite hides most of a short next leg, and the one left behind, a tile aside, shows over
    more rows: it wins the fit and reads as the player standing a tile off the line. It is that one when it ends at the
    feet or behind them, a stretch of line leads from there to the player's column and no further, and the road (its
    soil shows beside the sprite) goes on up from there.
    """
    a, b = fit
    side = 1.0 if a < ox else -1.0  # From that leg toward the player's column.
    if abs(a + side * GRID_STEP_X - ox) >= abs(a - ox):
        return a

    def leg_x(y: float) -> float:
        return a + b * (y - oy)

    def share(mask: MaskBool, y0: float, y1: float, dx0: float, dx1: float) -> float:
        """`_open_share` of a box whose columns count from that leg toward the player's."""
        x = leg_x(0.5 * (y0 + y1))
        return _open_share(mask, sprite, (y0, y1), (x + side * dx0, x + side * dx1))

    line = visible > 0
    end: int | None = None
    for y in range(min(line.shape[0] - 1, oy + 2 * GRID_STEP_Y), 92, -1):
        x = leg_x(y)
        if line[y, max(0, int(x - LEG_TRACK_TOL_PX)) : max(0, int(x + LEG_TRACK_TOL_PX) + 1)].any():
            end = y
        elif end is not None and end - y > LEG_MAX_GAP_ROWS:
            break
    if end is None or end < oy - 0.5 * GRID_STEP_Y:
        return a
    across = end + 3, end + 13
    if (
        share(line, *across, LEG_TRACK_TOL_PX, GRID_STEP_X - LEG_TRACK_TOL_PX) < BEND_ACROSS_MIN_RATIO
        or share(line, *across, 1.3 * GRID_STEP_X, 1.8 * GRID_STEP_X) >= BEND_ACROSS_MIN_RATIO  # A corner.
        or share(line | (soil > 0), end - 1.3 * GRID_STEP_Y, end - 0.5 * GRID_STEP_Y, 0.6 * GRID_STEP_X, 1.4 * GRID_STEP_X)
        < END_CAP_SOIL_MIN_RATIO
    ):
        return a
    own = a + side * GRID_STEP_X
    # It runs beside the one left behind: what shows above the head tells where, too short to tell its angle.
    seen = [x - b * (y - oy) for y, x in points if y < sy0 and abs(x - b * (y - oy) - own) <= 0.5 * GRID_STEP_X]
    return float(np.median(seen)) if len(seen) >= LEG_MIN_INLIER_ROWS else own
