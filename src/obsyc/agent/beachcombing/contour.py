"""Top-down coastal patrol with stationary surveys of the tidal flats."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from obsyc.agent.beachcombing_ai import SEG_BEACH_SAND, SEG_DEEP_OCEAN, SEG_OTHER, SEG_SHALLOW_SHOAL, BeachDetection
from obsyc.agent.img_types import Frame, MaskBool


@dataclass
class SurveyClock:
    """Charge only intervals of forward travel with visible ground motion."""

    elapsed: float = 0.0
    since: float | None = None

    def observe(self, now: float, motion: float) -> None:
        if self.since is not None and motion >= 2.0:
            self.elapsed += max(0.0, min(0.45, now - self.since))
        self.since = None

    @property
    def due(self) -> bool:
        return self.elapsed >= 5.0


def survey_yaw(side: str, hint: BeachDetection | None) -> float:
    if hint is None:
        # The fishing contour runs on the OUTER edge of the flats.
        return -90.0 if side == "right" else 90.0
    x, y = hint.center
    return max(-105.0, min(105.0, math.degrees(math.atan2(x - 640, 420 - y))))


def clear_of_pier(target: BeachDetection, pier: Frame | None, *, level: bool) -> bool:
    """Reject a target on the deck or separated from the player by the pier."""
    if pier is None or not pier.size:
        return True
    h, w = pier.shape[:2]
    # Check a corridor from the player to the target, including its footprint.
    lane = np.zeros((h, w), np.uint8)
    x, y = target.center
    cv2.line(lane, (w // 2, round((540 if level else 420) * h / 720)),
             (round(x * w / 1280), round(y * h / 720)), (1,), max(1, round(44 * w / 1280)))
    return not np.any((pier > 0) & (lane > 0))


def _snow_cover(patch: Frame) -> float:
    """Bright, low-chroma ground. Sampling keeps the chase check cheap."""
    if not patch.size:
        return 0.0
    hsv = cv2.cvtColor(patch[::4, ::4], cv2.COLOR_BGR2HSV)
    return float(np.mean((hsv[:, :, 1] <= 54) & (hsv[:, :, 2] >= 165)))


def snow_ahead(frame: Frame, feet_y: float) -> bool:
    """Require a wide snow field on both sides of the avatar, not one foam streak."""
    y = int(feet_y)
    if frame.shape[:2] != (720, 1280) or not 285 <= y <= 680:
        return False
    return all(_snow_cover(frame[y - 238:y - 95, x:x + 105]) >= .62 for x in (436, 739))


def dry_search_lane(ground: Frame) -> bool:
    """A lost runner is heading inland when the full lane has become dry sand."""
    h, w = ground.shape[:2]
    lane = ground[round(h * .18):round(h * .49), round(w * .23):round(w * .77)]
    if not lane.size:
        return False
    return bool(
        np.mean(lane == SEG_BEACH_SAND) >= .80
        and np.mean((lane == SEG_SHALLOW_SHOAL) | (lane == SEG_DEEP_OCEAN)) < .05
    )


def on_snow(frame: Frame, center: tuple[float, float]) -> bool:
    """Inspect ground beside a candidate rather than the animal itself."""
    x, y = map(round, center)
    if frame.shape[:2] != (720, 1280) or not (72 <= x <= 1208 and 108 <= y <= 680):
        return False
    return all(_snow_cover(frame[y - 12:y + 38, a:a + 42]) >= .73 for a in (x - 70, x + 28))


def level_sand_ahead(ground: Frame | None) -> bool:
    """Check the near beach below the horizon, excluding the avatar's feet."""
    if ground is None or not ground.size:
        return False
    h, w = ground.shape[:2]
    lane = ground[round(h * 0.36):round(h * 0.51), round(w * 0.33):round(w * 0.63)]
    return bool(lane.size and np.mean(lane == SEG_BEACH_SAND) >= 0.45)


def level_coast_from_sand(frame: Frame, ocean: Frame, pier: Frame | None, ground: Frame | None) -> bool:
    """Pick a bearing across dry sand when only the top of the coast is visible."""
    if ground is None or not level_sand_ahead(ground):
        return False
    if pier is not None and np.any(pier[8:500, 390:860]):
        return False
    h, w = ground.shape[:2]
    lane = ground[round(h * .18):round(h * .51), round(w * .34):round(w * .66)]
    if not lane.size or np.mean((lane == SEG_BEACH_SAND) | (lane == SEG_SHALLOW_SHOAL)) < .90:
        return False
    far = lane[:len(lane) // 2]
    if all(part.size and np.mean(part == SEG_SHALLOW_SHOAL) >= .45 for part in np.array_split(far, 3, axis=1)):
        return True
    # From the snowy inland edge the surf may end above row 65. Require
    # agreement of both models, water colour and sand directly beneath it.
    if frame.shape[:2] != (720, 1280) or ocean.shape[:2] != (720, 1280):
        return False
    full = cv2.resize(ground, (1280, 720), interpolation=cv2.INTER_NEAREST)
    strip = np.s_[8:115, 390:750]
    hsv = cv2.cvtColor(frame[strip], cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, np.array([90, 75, 50], np.uint8), np.array([119, 255, 232], np.uint8))
    sea = (blue > 0) & (ocean[strip] > 0)
    return (
        float(np.mean(sea & (full[strip] == SEG_DEEP_OCEAN))) >= 0.06
        and all(np.mean(part) >= 0.08 for part in np.array_split(sea, 3, axis=1))
        and all(np.mean(part == SEG_BEACH_SAND) >= 0.75 for part in np.array_split(full[115:260, 390:750], 3, axis=1))
    )


def level_pier_exit_ahead(
    frame: Frame, ocean: Frame, pier: Frame | None, ground: Frame | None, side: str | None,
) -> bool:
    """Look past the ramp on the locked sea side, with a clear sandy lane straight ahead."""
    if side not in ("left", "right") or pier is None or ground is None or not level_sand_ahead(ground):
        return False
    if any(mask.shape[:2] != (720, 1280) for mask in (frame, ocean, pier)):
        return False
    left = np.count_nonzero(pier[45:465, 100:520])
    right = np.count_nonzero(pier[45:465, 760:1180])
    flank, opposite = (right, left) if side == "right" else (left, right)
    if flank < max(3200, 2 * opposite) or np.any(pier[224:500, 520:760]):
        return False
    if _snow_cover(frame[220:320, 520:760]) > .25:
        return False
    full = cv2.resize(ground, (1280, 720), interpolation=cv2.INTER_NEAREST)
    if any(np.mean(band == SEG_BEACH_SAND) < .75 for band in np.hsplit(full[224:300, 520:760], 3)):
        return False
    strip = np.s_[35:224, 520:760]
    hsv = cv2.cvtColor(frame[strip], cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, np.array([90, 75, 50], np.uint8), np.array([119, 255, 232], np.uint8))
    sea = (blue > 0) & (ocean[strip] > 0) & (full[strip] == SEG_DEEP_OCEAN)
    # Boats beyond the surf share the ramp label. Every obstructed column
    # must have water on the near side of its lowest pier pixel.
    bottom = np.max((pier[8:224, 520:760] > 0) * np.arange(8, 224)[:, None], axis=0)
    near_water = (sea & (np.arange(35, 224)[:, None] > bottom)).sum(axis=0) >= 12
    if np.any((bottom > 0) & ~near_water):
        return False
    return np.count_nonzero(near_water[20:-20]) >= 125


def sunset_water_ahead(frame: Frame, pier: Frame | None, ground: Frame | None) -> bool:
    """Recovery only. Sunset can turn the distant sea orange and erase both sea masks."""
    if frame.shape[:2] != (720, 1280) or ground is None or not ground.size:
        return False
    if pier is not None and np.any(pier[6:500, 465:815]):
        return False
    # Shallow pools reflect the red sky and can look like isolated sand.
    # Reject a sandbank across the lane, then check both wings and centre.
    full = cv2.resize(ground, (1280, 720), interpolation=cv2.INTER_NEAREST)
    if np.any((full[85:280, 400:820] == SEG_BEACH_SAND).mean(axis=1) >= 0.90):
        return False
    shoal = full[135:280, 400:820] == SEG_SHALLOW_SHOAL
    if np.mean(shoal) < 0.65 or any(np.mean(part) < 0.45 for part in np.array_split(shoal, 3, axis=1)):
        return False
    # The last strip of open water can be above y=60. A smooth sky or one
    # beach edge cannot supply repeated horizontal ripples across all thirds.
    horizon = frame[6:156, 330:870]
    hsv = cv2.cvtColor(horizon, cv2.COLOR_BGR2HSV)
    # Glints on grass beside a red sandbank can resemble wave crests.
    pink = ((hsv[:, :, 0] > 166) | (hsv[:, :, 0] < 4)) & (hsv[:, :, 1] > 65)
    if any(np.mean(part) >= 0.16 for part in np.array_split(pink, 3, axis=1)):
        return False
    strip = horizon[:, 70:430]
    hue, saturation, value = cv2.split(hsv[:, 70:430])
    warm = (hue >= 4) & (hue <= 24) & (saturation > 90) & (value > 100)
    if np.mean(warm) < 0.58:
        return False
    return _has_water_ripples(strip, warm)


def _has_water_ripples(strip: Frame, water: MaskBool) -> bool:
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    dx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
    dy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    ripples = water & (dy > 12) & (dy > 2 * dx)
    return (
        float(dy.mean()) > 1.65 * float(dx.mean())
        and np.count_nonzero(ripples.mean(axis=1) > 0.15) >= 32
        and all(np.mean(part) > 0.10 for part in np.array_split(ripples, 3, axis=1))
    )


def distant_shoal_water_ahead(frame: Frame, ocean: Frame, pier: Frame | None, ground: Frame | None) -> bool:
    """On a retry, look for a narrow band of waves beyond a wide, clear shoal."""
    if ground is None or not ground.size or frame.shape[:2] != (720, 1280) or ocean.shape != frame.shape[:2]:
        return False
    if pier is not None and np.any(pier[45:500, 400:820]):
        return False
    full = cv2.resize(ground, (1280, 720), interpolation=cv2.INTER_NEAREST)
    if np.any(np.mean(full[90:300, 400:820] == SEG_BEACH_SAND, axis=1) >= 0.50):
        return False
    shoal = full[170:300, 400:820] == SEG_SHALLOW_SHOAL
    if any(np.mean(part) < 0.80 for part in np.hsplit(shoal, 3)):
        return False
    band = np.s_[45:180, 400:820]
    hsv = cv2.cvtColor(frame[band], cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, np.array([86, 70, 52], np.uint8), np.array([117, 255, 232], np.uint8))
    water = (ocean[band] > 0) & (blue > 0)
    if np.count_nonzero(water.mean(axis=1) > 0.60) < 20:
        return False
    return _has_water_ripples(frame[band], water)


def level_water_ahead(frame: Frame, ocean: Frame, pier: Frame | None, ground: Frame | None) -> bool:
    """Require a broad, central patch of open sea below the sky, not just a blue horizon."""
    if ground is None or not ground.size or not ocean.size:
        return False
    if pier is not None and np.any(pier[42:500, 480:800]):
        return False
    # A level view can label distant reflections as sand. Only reject inland
    # vegetation here. Confirm the actual walking surface after pitching down.
    ground_full = cv2.resize(ground, (1280, 720), interpolation=cv2.INTER_NEAREST)
    # Across very wide grassy flats the deep-water strip can sit entirely above
    # the usual mid-distance band. Exclude the top-right HUD and bright sky.
    far = np.s_[42:148, 290:760]
    far_ratio = float(np.mean(ocean[far] > 0))
    if far_ratio >= 0.30:
        # Daylight washes out the sea. Require a broad ocean mask or a
        # confirmed sandy approach before accepting less saturated blue.
        sand = level_sand_ahead(ground)
        coast = ground_full == SEG_SHALLOW_SHOAL
        if sand:
            coast |= ground_full == SEG_BEACH_SAND
        hsv = cv2.cvtColor(frame[far], cv2.COLOR_BGR2HSV)
        lower = (95, 64, 52) if sand or far_ratio >= 0.60 else (97, 128, 52)
        blue = cv2.inRange(hsv, np.array(lower, np.uint8), np.array([121, 255, 227], np.uint8))
        sea = (blue > 0) & (ocean[far] > 0)
        if (
            np.mean(coast[115:172, 420:760]) >= 0.65
            and np.mean(coast[165:278, 420:830]) >= 0.55
            and all(np.mean(part) >= 0.24 for part in np.array_split(sea, 3, axis=1))
        ):
            return True
    band = np.s_[190:380, 380:900]
    water = ocean[band] > 0
    if np.mean(water) < 0.10:
        return False
    hsv = cv2.cvtColor(frame[band], cv2.COLOR_BGR2HSV)
    sky = cv2.inRange(hsv, np.array([92, 0, 210], np.uint8), np.array([122, 115, 255], np.uint8))
    water &= sky == 0
    ground_band = ground_full[band]
    if not water.any() or np.mean(ground_band[water] == SEG_OTHER) >= 0.25:
        return False
    water &= ground_band != SEG_OTHER
    # A blue rock or UI speck cannot bridge enough of the center of the view.
    return float(np.mean(water[:, 110:410])) >= 0.08 and np.count_nonzero(water.sum(axis=0) >= 12) >= 180


def shoal_lane_clear(ground: Frame | None, *, allow_sand: bool = False) -> bool:
    """Test the two strips beside the avatar and the lane immediately ahead from above."""
    if ground is None or not ground.size:
        return False
    if ground.shape != (192, 320):
        ground = cv2.resize(ground, (320, 192), interpolation=cv2.INTER_NEAREST)
    if np.mean(ground[54:102, 135:185] == SEG_DEEP_OCEAN) >= 0.05:
        return False
    walkable = ground == SEG_SHALLOW_SHOAL
    if allow_sand:
        walkable |= ground == SEG_BEACH_SAND
        # Tree crowns behind the player can cover the lower corners of a
        # dry beach. Check the full width ahead and keep the deep-water veto.
        if np.mean(ground[54:106, 113:207] == SEG_DEEP_OCEAN) >= 0.02:
            return False
        return all(np.mean(chunk) >= 0.55 for chunk in np.array_split(walkable[54:88, 113:207], 3, axis=1))
    return all(np.mean(walkable[58:106, x:x + 24]) >= 0.50 for x in (113, 183))
