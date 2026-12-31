"""Secondary fish detection for a stationary pond."""

import math

import numpy as np

from obsyc.agent import inland_fishing_vision as iv
from obsyc.agent.coastal_ai import get_fish_detector


def shadow(d):
    return iv.FishShadow(
        cx=d.cx,
        cy=d.cy,
        box=d.box,
        area_px=d.area_px,
        dist_to_player=d.dist_to_player,
        is_gold=d.is_gold,
        peak_contrast=round(d.confidence * 100, 1),
        source="edge_hint",
    )


def marginal(frame, water, ordinary=(), *, fixed_pond=False):
    """Supplement idle counts. A hint is never enough to release a cast."""
    if water is None:
        return []
    h, w = water.shape
    detector = get_fish_detector()
    if not detector:
        return []
    hits = detector.detect(
        frame,
        conf_fish=0.53,
        conf_gold=0.55,
        min_y=65 if fixed_pond else 115,
        max_y=580,
        hud_mask=iv._fish_hud_mask(frame),
        player_xy=iv.PLAYER_SCREEN_CENTER,
    )
    extra = []
    for d in hits:
        x, y = round(d.cx), round(d.cy)
        if fixed_pond:
            if not (75 < x < w - 75 and 65 < y < 450):
                continue
        elif not (220 < x < w - 195 and 115 < y < h - 126 and d.dist_to_player < 515):
            continue
        if any(math.hypot(d.cx - f.cx, d.cy - f.cy) < 38 for f in (*ordinary, *extra)):
            continue
        if 615 < x < 669 and 321 < y < 458:
            continue
        x0, y0, bw, bh = map(int, d.box)
        wet = water[max(0, y0 - 5) : y0 + bh + 5, max(0, x0 - 5) : x0 + bw + 5]
        if not wet.size or np.count_nonzero(wet) < 0.25 * wet.size:
            continue
        if not np.any(water[y - 17 : y + 18, x - 17 : x + 18]):
            continue
        extra.append(d)
    return extra
