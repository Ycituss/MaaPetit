"""Built-in starting points for the independent cast-aim calibration.

The values are a snapshot from the maintainer's latest 1280x720 measurements.
They are only used when a fresh calibration cannot be completed (or when a
cache has no reachable-range record yet); a successful calibration always
takes precedence.  The local points let the aim keep its per-position mouse
gains without a local cache file.

Speed thresholds are not measured by the initial reticle calibration.  Their
snapshot therefore seeds the self-learning controller directly instead of
pretending that a fresh calibration recorded them.  The snapshot below is the
final 2026-12-19 overnight learning result (already safety-adjusted); no second
5% shrink is applied.  The collapsed predictive tiers for right/up_right were
kept at the previous conservative value rather than being learned away.
"""
from __future__ import annotations

from typing import Literal

CastAimMode = Literal["coastal", "pond"]
ContentSize = tuple[int, int]

# mouse counts per reference screen pixel (the "global gain")
DEFAULT_GAINS: dict[tuple[CastAimMode, ContentSize], tuple[float, float]] = {
    ("pond", (1280, 720)): (5.714285714285714, 7.2727272727272725),
    ("coastal", (1280, 720)): (6.4323, 7.75),
}

# (x, y, mouse_per_screen_px_x, mouse_per_screen_px_y, confidence, samples)
DEFAULT_LOCAL_POINTS: dict[tuple[CastAimMode, ContentSize], tuple[tuple[float, ...], ...]] = {
    ("pond", (1280, 720)): (
        (389.0, 481.0, 5.0, 6.153846153846154, 0.8, 4.0),
        (430.0, 379.0, 5.714285714285714, 7.636363636363637, 0.8, 4.0),
        (443.0, 473.0, 5.714285714285714, 6.666666666666667, 0.8, 4.0),
        (491.0, 356.0, 5.714285714285714, 7.2727272727272725, 0.8, 4.0),
        (492.0, 342.0, 5.714285714285714, 7.636363636363637, 0.8, 4.0),
        (560.0, 496.0, 5.166666666666666, 8.080808080808081, 0.8, 4.0),
    ),
    ("coastal", (1280, 720)): (
        (436.0, 364.0, 6.190476190476191, 8.88888888888889, 0.8, 4.0),
        (453.0, 307.0, 6.666666666666667, 7.636363636363637, 0.8, 4.0),
        (490.0, 333.0, 6.153846153846154, 8.0, 0.8, 4.0),
        (559.0, 276.0, 5.714285714285714, 8.0, 0.8, 4.0),
        (657.0, 285.0, 5.934065934065934, 8.0, 0.8, 4.0),
        (659.0, 283.0, 6.410256410256411, 9.444444444444445, 0.8, 4.0),
    ),
}

# A fan measured around the player's centre.  `anchor` also lies on the
# measured inner edge, which is used to exclude the unreachable centre hole.
DEFAULT_REACH: dict[tuple[CastAimMode, ContentSize], dict[str, object]] = {
    ("pond", (1280, 720)): {
        "player_center": (640.0, 420.0),
        "anchor": (804.0, 537.0),
        "endpoints": (
            ("up", 821.0, 251.0),
            ("up_right", 922.0, 424.0),
            ("right", 996.0, 396.0),
            ("down_right", 912.0, 616.0),
            ("down", 772.0, 708.0),
            ("down_left", 721.0, 622.0),
            ("left", 565.0, 508.0),
            ("up_left", 725.0, 346.0),
        ),
        "source": "builtin-maintainer-pond",
    },
    ("coastal", (1280, 720)): {
        "player_center": (640.0, 420.0),
        "anchor": (638.0, 283.0),
        "endpoints": (
            ("up", 641.0, 210.0),
            ("up_right", 834.0, 259.0),
            ("right", 960.0, 411.0),
            ("left", 322.0, 410.0),
            ("up_left", 442.0, 262.0),
        ),
        "source": "builtin-maintainer-coastal",
    },
}

# Final pond self-learning snapshot recorded overnight on 2026-12-19.  The
# values already include the earlier 5% safety adjustment.  right/up_right had
# their predictive ceiling tightened down to the direct ceiling by a tiny
# sample; they are kept at the previous conservative predictive value so the
# learned snapshot does not silently remove the whole prediction tier.
DEFAULT_SPEED_SNAPSHOT: dict[tuple[str, ContentSize, str], tuple[float, float]] = {
    ("pond", (1280, 720), "right"): (38.0, 95.0),
    ("pond", (1280, 720), "down_right"): (38.0, 95.0),
    ("pond", (1280, 720), "down"): (38.0, 95.0),
    ("pond", (1280, 720), "down_left"): (38.0, 95.0),
    ("pond", (1280, 720), "left"): (31.1195, 35.8982),
    ("pond", (1280, 720), "up_left"): (18.0, 25.5588),
    ("pond", (1280, 720), "up"): (40.0, 42.8008),
    ("pond", (1280, 720), "up_right"): (32.0449, 95.0),
    ("pond", (1280, 720), ""): (38.0, 95.0),
}
DEFAULT_SPEED_SHRINK_RATIO = 1.0
DEFAULT_SPEED_CEILINGS: tuple[float, float] = (38.0, 95.0)

# Learning guards.  A band may tighten only after several positive failures at
# speeds near its current boundary, and may not collapse below a relative floor
# derived from this build's own defaults.  Predictive ceilings keep a small
# usable gap above the direct ceiling.
SPEED_HARD_FLOOR_PX_S = 18.0
SPEED_FLOOR_RATIO = 0.75
SPEED_DIRECT_FLOOR_RATIO = 0.90
SPEED_DIRECT_CEILING_RATIO = 1.10
SPEED_MIN_PREDICT_GAP_PX_S = 2.5


def default_speed_ceilings(
    mode: str, content_size: tuple[int, int] | None, sector: str | None
) -> tuple[float, float]:
    """Return this build's shipped per-view speed bounds."""
    raw = DEFAULT_SPEED_SNAPSHOT.get((mode, content_size, sector or ""))
    if raw is None:
        return DEFAULT_SPEED_CEILINGS
    direct = round(raw[0] * DEFAULT_SPEED_SHRINK_RATIO, 4)
    predicted = round(raw[1] * DEFAULT_SPEED_SHRINK_RATIO, 4)
    return direct, max(direct, predicted)


def default_speed_floors(
    mode: str, content_size: tuple[int, int] | None, sector: str | None
) -> tuple[float, float]:
    """Return conservative lower bounds for long-term learning."""
    direct, predicted = default_speed_ceilings(mode, content_size, sector)
    direct_floor = max(
        SPEED_HARD_FLOOR_PX_S,
        round(direct * SPEED_DIRECT_FLOOR_RATIO, 4),
    )
    predict_floor = max(
        round(predicted * SPEED_FLOOR_RATIO, 4),
        round(direct_floor + SPEED_MIN_PREDICT_GAP_PX_S, 4),
    )
    return direct_floor, predict_floor


def default_gain(mode: str, content_size: tuple[int, int] | None) -> tuple[float, float] | None:
    if content_size is None or mode not in ("coastal", "pond"):
        return None
    return DEFAULT_GAINS.get((mode, content_size))


def default_local_points(
    mode: str, content_size: tuple[int, int] | None
) -> tuple[tuple[float, ...], ...]:
    if content_size is None:
        return ()
    return DEFAULT_LOCAL_POINTS.get((mode, content_size), ())


def default_reach_spec(mode: str, content_size: tuple[int, int] | None) -> dict[str, object] | None:
    if content_size is None or mode not in ("coastal", "pond"):
        return None
    return DEFAULT_REACH.get((mode, content_size))
