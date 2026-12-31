"""Registration-free OpenCV vision helpers for Galactic Bazaar H-shaped bridge fishing.

Optimized specifically for the arched blue-gold canal bridge in 《星布谷地》星空街市
(`Scene 13`) under maximum top-down camera pitch (`最低视角`) with part of the bridge
deck retained in frame as a stable geometric reference:

1. `segment_bazaar_canal`: Segments the uniform royal-blue artificial canal water
   (`R <= 22`, `S >= 190`, `H in [92, 110]`), filling interior fish/reticle holes.
2. `segment_bazaar_bridge`: Segments the periwinkle-indigo bridge mosaic tiles, curved
   railings, and stair risers (`H in [112, 123]`, `R >= 48`), completely disjoint from
   both the canal water and the plaza stone tiles.
3. `analyze_bazaar_bridge`: Extracts closed-loop visual-servoing landmarks — bridge edge
   anchors (`bridge_left_x` / `bridge_right_x`), water ratios, top-edge bridge coverage,
   and stone curb distance (`curb_water_y`) — enabling drift-free H-shaped 4-spot patrol.
4. `detect_bazaar_canal_fish`: Detects 3D canal fish meshes via their teal hue shift
   (`water_h_med - H >= 1.4`) and luminance drop (`peak_dv >= 24`) relative to the
   uncontaminated canal-floor water baseline, plus a gold-rimmed fish branch, while
   physically rejecting pool-floor cast shadows, far wall seams, and bridge arch piers.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np

from obsyc.agent import video_annotations
from obsyc.agent.img_types import Frame
from obsyc.agent.coastal_ai import get_fish_detector
from obsyc.agent.coastal_vision import FishShadow, PLAYER_SCREEN_CENTER
from obsyc.agent.daily.runtime import RESOURCE


# Bazaar top-down red-line bounds (canal water spans y ~ 95..460 across the upper half).
BAZAAR_RED_LINE_ROI = (80, 95, 1120, 460)

# Calibrated from live maximum-cast-arc screenshots at the Galactic Bazaar canal curb:
# Under oblique top-down perspective, the maximum cast arc covers roughly the near half of
# the canal (~232 px center reach + ~16 px outer lock halo = 248 px vertically from player
# feet (640, 445), and ~345 px laterally along the curb). Fish in the far half of the canal
# are skipped from this bank and caught cleanly at close range after crossing the bridge.
BAZAAR_CAST_ORIGIN = (640.0, 445.0)
BAZAAR_CAST_RX = 345.0
BAZAAR_CAST_RY = 248.0


def measure_far_wall_bottom_y(bgr: Frame, water_mask: Frame) -> float | None:
    """Measure the bottom Y of the bright cobalt far underwater wall along the canal top."""
    water = water_mask
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh = hsv[:, :, 0]
    vv = hsv[:, :, 2]
    wall_ys: list[int] = []
    w = bgr.shape[1]
    for xx in range(180, w - 180, 30):
        col = (water[65:225, xx] > 0) & (hh[65:225, xx] >= 104) & (vv[65:225, xx] >= 162)
        ys = np.nonzero(col)[0]
        if ys.size >= 10:
            wall_ys.append(65 + int(ys[-1]))
    return float(np.median(wall_ys)) if len(wall_ys) >= 4 else None


def bazaar_cast_ellipse_ratio(
    cx: float,
    cy: float,
    *,
    origin: tuple[float, float] = BAZAAR_CAST_ORIGIN,
    rx: float = BAZAAR_CAST_RX,
    ry: float = BAZAAR_CAST_RY,
) -> float:
    """Return normalized squared elliptical distance `<= 1.0` when inside the single-spot cast arc."""
    dx = (cx - origin[0]) / rx
    dy = (cy - origin[1]) / ry
    return float(dx * dx + dy * dy)


@dataclass(frozen=True)
class BazaarBridgeState:
    bridge_visible: bool
    bridge_left_x: int | None
    bridge_right_x: int | None
    water_left_ratio: float
    water_right_ratio: float
    curb_water_y: float | None
    top_edge_bridge_px: int = 0


def build_bazaar_hud_mask(h: int, w: int) -> Frame:
    """Mask static HUD corners in 1280x720 Galactic Bazaar without clipping canal fish."""
    hud = np.zeros((h, w), dtype=np.uint8)
    hud[:92, :] = 255
    # Left memo/quest panel spans y<270, x<384 (multi-line active quest text like "5000碎钱",
    # "(0/5000)", "简木栈桥 (0/1)", and orange bag icons extend past x=300, y=226); this
    # entire top-left corner sits outside the reachable Bazaar cast ellipse.
    hud[:270, :384] = 255
    hud[615:, :215] = 255
    hud[520:, 960:] = 255
    return hud


def segment_bazaar_canal(bgr: Frame) -> Frame:
    """Return binary uint8 mask (0/255) of Galactic Bazaar canal water."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh = hsv[:, :, 0]
    ss = hsv[:, :, 1]
    vv = hsv[:, :, 2]
    rr = bgr[:, :, 2]

    raw = (
        (hh >= 92)
        & (hh <= 110)
        & (ss >= 190)
        & (rr <= 22)
        & (vv >= 48)
    ).astype(np.uint8) * 255
    raw[:72, :] = 0
    raw = cv2.morphologyEx(
        raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )

    num, labels, stats, _ = cv2.connectedComponentsWithStats(raw)
    water = np.zeros_like(raw)
    for lbl in range(1, num):
        if stats[lbl, cv2.CC_STAT_AREA] >= 5500:
            water[labels == lbl] = 255

    water = cv2.morphologyEx(
        water, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    )

    # Fill enclosed interior holes (fish shadows, gold rims, cast reticles).
    inv = cv2.bitwise_not(water)
    num_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(inv)
    for lbl in range(1, num_h):
        x, y, bw, bh, area = st_h[lbl]
        if area <= 22000 and x > 0 and y > 0 and x + bw < w and y + bh < h:
            water[lbl_h == lbl] = 255
    return water


def segment_bazaar_bridge(bgr: Frame) -> Frame:
    """Return binary uint8 mask (0/255) of the arched purple-blue Bazaar bridge deck & railings."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh = hsv[:, :, 0]
    ss = hsv[:, :, 1]
    vv = hsv[:, :, 2]
    rr = bgr[:, :, 2]

    # Periwinkle-indigo bridge tiles, railings, and stair risers have distinct H in [112, 123]
    # with substantial red channel (R >= 48), cleanly separated from canal water (H<=109, R<=22)
    # and stone plaza tiles (S <= 65 or warm terracotta H < 30).
    raw = (
        (hh >= 112)
        & (hh <= 123)
        & (ss >= 68)
        & (ss <= 208)
        & (vv >= 142)
        & (rr >= 48)
    ).astype(np.uint8) * 255
    raw[:85, :] = 0
    raw = cv2.morphologyEx(
        raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    )
    raw = cv2.morphologyEx(
        raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )

    num, labels, stats, _ = cv2.connectedComponentsWithStats(raw)
    bridge = np.zeros_like(raw)
    for lbl in range(1, num):
        x, y, bw, bh, area = stats[lbl]
        if area >= 6000:
            # Reject small bottom-left UNO card table or bottom-right carpet edges when they
            # sit exclusively below y=450 and are much smaller than the bridge arch.
            if y >= 470 and area < 15000:
                continue
            bridge[labels == lbl] = 255
    return bridge


def analyze_bazaar_bridge(
    bgr: Frame,
    *,
    water_mask: Frame | None = None,
    bridge_mask: Frame | None = None,
) -> BazaarBridgeState:
    """Compute bridge reference bounds, water ratios, and curb distance."""
    water = segment_bazaar_canal(bgr) if water_mask is None else water_mask
    bridge = segment_bazaar_bridge(bgr) if bridge_mask is None else bridge_mask

    _, w = bgr.shape[:2]
    mid_x = w // 2
    w_top = water[90:430, :]
    water_left = float(np.mean(w_top[:, :mid_x] > 0))
    water_right = float(np.mean(w_top[:, mid_x:] > 0))

    # Measure stone curb distance directly ahead of player (bottom edge of canal water at x in [520, 760]).
    center_w_ys: list[int] = []
    for xx in range(520, 761, 15):
        ys = np.nonzero(water[90:460, xx])[0]
        if ys.size >= 20:
            center_w_ys.append(90 + int(ys[-1]))
    curb_water_y = float(np.median(center_w_ys)) if len(center_w_ys) >= 4 else None

    # Check the HUD-free top-center strip (x in [180, 840], y in [0, 115]) for purple bridge
    # railing pixels: detects the bridge even when a building behind the player pushes the
    # third-person camera inward during a 180-degree turnaround.
    top_bgr = bgr[:115, 180:840]
    top_hsv = cv2.cvtColor(top_bgr, cv2.COLOR_BGR2HSV)
    top_mask = (
        (top_hsv[:, :, 0] >= 112)
        & (top_hsv[:, :, 0] <= 123)
        & (top_hsv[:, :, 1] >= 68)
        & (top_hsv[:, :, 1] <= 208)
        & (top_hsv[:, :, 2] >= 142)
        & (top_bgr[:, :, 2] >= 48)
    )
    top_edge_bridge_px = int(np.count_nonzero(top_mask))

    # Find the primary bridge component touching the upper/mid viewport (y < 460).
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bridge)
    upper_lbl = -1
    upper_area = 0
    for lbl in range(1, num):
        _, y, _, _, area = stats[lbl]
        if y < 440 and area >= 10000 and area > upper_area:
            upper_area = int(area)
            upper_lbl = lbl

    if upper_lbl < 0:
        return BazaarBridgeState(
            bridge_visible=False,
            bridge_left_x=None,
            bridge_right_x=None,
            water_left_ratio=water_left,
            water_right_ratio=water_right,
            curb_water_y=curb_water_y,
            top_edge_bridge_px=top_edge_bridge_px,
        )

    main = (labels == upper_lbl).astype(np.uint8) * 255
    x0, y0, bw, bh, _ = stats[upper_lbl]
    x1, y1 = int(x0 + bw), int(y0 + bh)

    # Measure clean railing left/right edges across the main deck band (y in [130, 420])
    # so top-edge side wings or right-corner HUD never skew the geometric centerline.
    row_lefts: list[int] = []
    row_rights: list[int] = []
    for yy in range(max(120, int(y0) + 10), min(int(y1) - 10, 430), 10):
        xs = np.nonzero(main[yy, :])[0]
        if xs.size >= 40:
            row_lefts.append(int(xs[0]))
            row_rights.append(int(xs[-1]))

    bridge_left_x = int(np.percentile(row_lefts, 15)) if row_lefts else int(x0)
    bridge_right_x = int(np.percentile(row_rights, 85)) if row_rights else x1

    return BazaarBridgeState(
        bridge_visible=True,
        bridge_left_x=bridge_left_x,
        bridge_right_x=bridge_right_x,
        water_left_ratio=water_left,
        water_right_ratio=water_right,
        curb_water_y=curb_water_y,
        top_edge_bridge_px=top_edge_bridge_px,
    )


@video_annotations.show_fish
def detect_bazaar_canal_fish(
    bgr: Frame,
    *,
    water_mask: Frame | None = None,
    active_side: str | None = None,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    use_ai: bool = True,
) -> list[FishShadow]:
    """Detect 3D fish meshes (and gold-rimmed fish) in the Galactic Bazaar canal.

    Uses physical invariants verified on the artificial royal-blue canal:
    - Canal floor water is uniform royal-blue (`H ~ 100..101`, `S ~ 255`, `R ~ 0`, `V ~ 135..155`).
    - Real 3D fish meshes drop sharply in luminance (`peak_dv >= 24`, surrounding 25th-percentile
      margin `>= 16`) AND shift toward teal (`water_h_med - H in [1.4, 5.0]`), which physically
      separates them from directional sun shadows projected onto the pool floor (`dH <= 0.5`,
      `dv <= 24`) and shaded pool wall corners (`dH ~ 0`).
    - Bridge arch support piers (`y <= 150` within `92 px` of the bridge arch) are excluded.
    - When `active_side` is `"left"` (bridge on right) or `"right"` (bridge on left), fish on the
      opposite side of the bridge railing are filtered out.
    """
    h, w = bgr.shape[:2]
    water = segment_bazaar_canal(bgr) if water_mask is None else water_mask
    bridge = segment_bazaar_bridge(bgr)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_u8 = hsv[:, :, 0]
    v_u8 = hsv[:, :, 2]

    # Uncontaminated canal-floor water baseline (excludes bright cobalt vertical walls H>=104, V>=162).
    floor_water = (
        (water > 0)
        & (v_u8 >= 105)
        & (v_u8 <= 165)
        & (h_u8 >= 98)
        & (h_u8 <= 104)
    )
    if int(np.count_nonzero(floor_water)) < 2000:
        return []

    hud = build_bazaar_hud_mask(h, w)
    dist_water_edge = cv2.distanceTransform(water, cv2.DIST_L2, 5)
    if int(np.count_nonzero(bridge)) > 0:
        dist_bridge = cv2.distanceTransform(cv2.bitwise_not(bridge), cv2.DIST_L2, 5)
    else:
        dist_bridge = np.full((h, w), 999.0, dtype=np.float32)

    # Measure far vertical underwater wall waterline (zoom-invariant across normal & held-LMB aim views).
    far_wall_y = measure_far_wall_bottom_y(bgr, water_mask=water)
    pier_y_cut = int(round(far_wall_y + 32.0)) if far_wall_y is not None else 152

    # Exclude bridge structure clearance (24px) and the vertical arch support piers under the
    # bridge overhang along the far underwater wall (works in both normal and 1.7x zoomed aim view).
    arch_pier_zone = np.zeros((h, w), dtype=bool)
    arch_pier_zone[: min(h, pier_y_cut), :] = dist_bridge[: min(h, pier_y_cut), :] <= 145.0

    search_u8 = (
        (dist_water_edge >= 6.0)
        & (dist_bridge >= 24.0)
        & (~arch_pier_zone)
        & (hud == 0)
    ).astype(np.uint8) * 255
    # Exclude unreachable strip hugging the far vertical underwater wall (fish there are outside
    # the maximum cast arc from this bank and will be right in front of us from the opposite bank).
    if far_wall_y is not None:
        wall_cut = max(92, int(round(far_wall_y - 2.0)))
        search_u8[:wall_cut, :] = 0
    # Exclude player head/body and fixed own-nickname strip directly above the player's hat
    # (keep y >= 332 open outside the head circle so near-curb fish beside the player stay visible).
    px_i, py_i = int(round(player_xy[0])), int(round(player_xy[1]))
    cv2.circle(search_u8, (px_i, py_i), 56, (0,), -1)
    search_u8[max(0, py_i - 128) : max(0, py_i - 90), max(0, px_i - 72) : min(w, px_i + 72)] = 0
    search_u8[520:, :] = 0

    # Restrict to the active side of the bridge when fishing at a corner spot.
    bridge_state = analyze_bazaar_bridge(bgr, water_mask=water, bridge_mask=bridge) if active_side else None
    if bridge_state is not None and bridge_state.bridge_visible:
        if active_side == "left" and bridge_state.bridge_left_x is not None:
            cut_x = max(0, bridge_state.bridge_left_x - 16)
            search_u8[:, cut_x:] = 0
        elif active_side == "right" and bridge_state.bridge_right_x is not None:
            cut_x = min(w, bridge_state.bridge_right_x + 16)
            search_u8[:, :cut_x] = 0

    if use_ai:
        fish_ai = get_fish_detector()
        if fish_ai is not None:
            ai_hits = fish_ai.detect(
                bgr,
                conf_fish=0.25,
                conf_gold=0.35,
                min_y=75,
                max_y=470,
                hud_mask=hud,
                water_mask=search_u8,
                max_water_dist_px=None,
                player_xy=player_xy,
            )
            return [
                FishShadow(
                    cx=d.cx,
                    cy=d.cy,
                    area_px=d.area_px,
                    peak_contrast=round(d.confidence * 100.0, 1),
                    box=d.box,
                    dist_to_player=d.dist_to_player,
                    is_gold=d.is_gold,
                    source="ai_gold" if d.is_gold else "ai_fish",
                )
                for d in ai_hits
            ]

    hh = h_u8.astype(np.float32)
    ss = hsv[:, :, 1].astype(np.float32)
    vv = v_u8.astype(np.float32)
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)

    water_h_med = float(np.median(hh[floor_water]))
    water_v_med = float(np.median(vv[floor_water]))

    w_f = floor_water.astype(np.float32)
    den = cv2.GaussianBlur(w_f, (0, 0), sigmaX=28.0, sigmaY=28.0)
    bg_v = np.where(
        den > 0.05,
        cv2.GaussianBlur(vv * w_f, (0, 0), sigmaX=28.0, sigmaY=28.0) / np.maximum(den, 1e-4),
        water_v_med,
    )
    v_drop = bg_v - vv
    h_teal = water_h_med - hh

    search = search_u8 > 0

    fish_px = (
        search
        & (v_drop >= 14.0)
        & (h_teal >= 1.0)
        & (hh >= water_h_med - 6.0)
        & (hh <= water_h_med - 1.0)
        & (ss >= 195.0)
        & (r <= 18.0)
    ).astype(np.uint8) * 255
    fish_px = cv2.morphologyEx(
        fish_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    # 19x19 grouping bridges a glowing white cast reticle line crossing over a fish body
    # without merging distinct fish silhouettes.
    grouped = cv2.dilate(
        fish_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    )
    nf, lf, stf, _ = cv2.connectedComponentsWithStats(grouped)

    ring_th = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False, dtype=np.float32)
    rcos = np.cos(ring_th)
    rsin = np.sin(ring_th)
    px0, py0 = player_xy

    candidates: list[FishShadow] = []
    for lbl in range(1, nf):
        x, y, bw, bh, _ = stf[lbl]
        if max(bw, bh) > 195 or min(bw, bh) < 12:
            continue
        sub = (fish_px[y : y + bh, x : x + bw] > 0) & (lf[y : y + bh, x : x + bw] == lbl)
        raw_px = int(np.sum(sub))
        if raw_px < 55 or raw_px > 4500:
            continue
        # Reject dark anti-aliased halos around floating yellow player nicknames over water
        # (bright yellow text has R>=185, G>=185, B<=175, cleanly disjoint from cyan-white
        # cast reticle rings so fish underneath reticle trails stay visible while aiming).
        box_b = b[y : y + bh, x : x + bw]
        box_g = g[y : y + bh, x : x + bw]
        box_r = r[y : y + bh, x : x + bw]
        if int(np.count_nonzero((box_r >= 185.0) & (box_g >= 185.0) & (box_b <= 175.0))) >= 8:
            continue
        ys, xs = np.nonzero(sub)
        cx = x + float(np.mean(xs))
        cy = y + float(np.mean(ys))
        peak_dv = float(np.percentile(v_drop[y + ys, x + xs], 90))
        med_dh = float(np.median(h_teal[y + ys, x + xs]))
        med_v = float(np.median(vv[y + ys, x + xs]))
        if peak_dv < 24.0 or med_dh < 1.4 or med_dh > 4.4:
            continue

        pad_r = max(24, int(max(bw, bh) * 0.55) + 10)
        rxs = np.clip(np.round(cx + pad_r * rcos).astype(int), 0, w - 1)
        rys = np.clip(np.round(cy + pad_r * rsin).astype(int), 0, h - 1)
        water_ring = water[rys, rxs] > 0
        if float(np.mean(water_ring)) < 0.55:
            continue
        ring_vs = vv[rys[water_ring], rxs[water_ring]]
        dv_p25 = float(np.percentile(ring_vs, 25)) - med_v
        if dv_p25 < 16.0:
            continue

        dist = float(np.hypot(cx - px0, cy - py0))
        candidates.append(
            FishShadow(
                cx=cx,
                cy=cy,
                area_px=raw_px,
                peak_contrast=peak_dv,
                box=(int(x), int(y), int(bw), int(bh)),
                dist_to_player=dist,
                is_gold=False,
            )
        )

    # Merge small split tail/fin fragments (e.g. a glowing white reticle ring crossing over
    # a fish body during aiming) back into their adjacent primary fish silhouette.
    if len(candidates) > 1:
        candidates.sort(key=lambda c: c.area_px, reverse=True)
        merged_dark: list[FishShadow] = []
        for cand in candidates:
            if cand.area_px < 220 and any(
                float(np.hypot(cand.cx - keep.cx, cand.cy - keep.cy)) <= 65.0
                for keep in merged_dark
            ):
                continue
            merged_dark.append(cand)
        candidates = merged_dark

    # Secondary branch: glowing gold-rimmed high-quality fish inside the cool royal-blue canal.
    # Emissive golden rims blended over royal-blue water produce chartreuse-gold hues
    # (H in [24, 56], G >= R, moderate saturation), cleanly rejecting orange-brown rod tips
    # (H ~ 18..20, R >> G) and yellow left-side quest tracker text (R > G, high saturation).
    rb_diff = r - b
    gb_diff = g - b
    gold_px = (
        search
        & (hh >= 24.0)
        & (hh <= 56.0)
        & (ss >= 24.0)
        & (vv >= np.maximum(bg_v + 24.0, 145.0))
        & (rb_diff >= 8.0)
        & (gb_diff >= 12.0)
    ).astype(np.uint8) * 255
    if int(np.count_nonzero(gold_px)) >= 36:
        gold_grouped = cv2.dilate(
            gold_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        )
        gn, gl, gst, _ = cv2.connectedComponentsWithStats(gold_grouped)
        for lbl in range(1, gn):
            x, y, bw, bh, _ = gst[lbl]
            if max(bw, bh) > 200:
                continue
            sub = (gold_px[y : y + bh, x : x + bw] > 0) & (gl[y : y + bh, x : x + bw] == lbl)
            raw_px = int(np.sum(sub))
            if raw_px < 36 or raw_px > 4200:
                continue
            ys, xs = np.nonzero(sub)
            cx = x + float(np.mean(xs))
            cy = y + float(np.mean(ys))
            med_s = float(np.median(ss[y + ys, x + xs]))
            if med_s > 105.0:
                continue
            peak_gold = float(np.percentile(rb_diff[y + ys, x + xs], 90))
            peak_gb = float(np.percentile(gb_diff[y + ys, x + xs], 90))
            if peak_gold < 22.0 or peak_gb < 28.0 or peak_gb < peak_gold - 4.0:
                continue
            pad_r = max(28, int(max(bw, bh) * 0.58) + 12)
            rxs = np.clip(np.round(cx + pad_r * rcos).astype(int), 0, w - 1)
            rys = np.clip(np.round(cy + pad_r * rsin).astype(int), 0, h - 1)
            if float(np.mean(water[rys, rxs] > 0)) < 0.65:
                continue
            # Reject floating yellow player nicknames hovering directly above the curb/player head:
            # real swimming gold fish remain surrounded by water underneath as well.
            bottom_arc = rsin >= 0.55
            if float(np.mean(water[rys[bottom_arc], rxs[bottom_arc]] > 0)) < 0.60:
                continue
            if float(np.mean(rb_diff[rys, rxs])) > -30.0:
                continue
            merged = False
            for idx, existing in enumerate(candidates):
                if float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 45.0:
                    ex0, ey0, ebw, ebh = existing.box
                    nx0 = min(ex0, int(x))
                    ny0 = min(ey0, int(y))
                    nx1 = max(ex0 + ebw, int(x + bw))
                    ny1 = max(ey0 + ebh, int(y + bh))
                    candidates[idx] = FishShadow(
                        cx=existing.cx,
                        cy=existing.cy,
                        area_px=existing.area_px + raw_px,
                        peak_contrast=max(existing.peak_contrast, peak_gold),
                        box=(nx0, ny0, nx1 - nx0, ny1 - ny0),
                        dist_to_player=existing.dist_to_player,
                        is_gold=True,
                    )
                    merged = True
                    break
            if not merged:
                dist = float(np.hypot(cx - px0, cy - py0))
                candidates.append(
                    FishShadow(
                        cx=cx,
                        cy=cy,
                        area_px=raw_px,
                        peak_contrast=peak_gold,
                        box=(int(x), int(y), int(bw), int(bh)),
                        dist_to_player=dist,
                        is_gold=True,
                    )
                )

    # Prefer gold-rimmed fish first, then closest & easiest to cast cleanly.
    candidates.sort(
        key=lambda c: (0 if c.is_gold else 1, c.dist_to_player - min(c.area_px, 1600) * 0.03)
    )
    return candidates


def is_bazaar_canal_water(bgr: Frame, water_mask: Frame) -> bool:
    """Return True when the frame shows Galactic Bazaar's artificial royal-blue pool/canal.

    Distinguishes Galactic Bazaar's saturated royal-blue pools (H_med >= 99.5, S_med >= 230,
    R_med <= 10 — where real fish shift teal and lamppost/wall shadows shift deep indigo)
    from natural coastal ocean water (H_med <= 98.5 — where real fish shift indigo).
    """
    wpx = water_mask > 0
    if float(np.mean(wpx)) < 0.12:
        return False
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_med = float(np.median(hsv[:, :, 0][wpx]))
    s_med = float(np.median(hsv[:, :, 1][wpx]))
    r_med = float(np.median(bgr[:, :, 2][wpx]))
    return h_med >= 99.5 and s_med >= 230.0 and r_med <= 10.0


def bazaar_scene_motion(prev: Frame | None, curr: Frame) -> float:
    """Measure static plaza/bridge ground translation between consecutive frames."""
    if prev is None or prev.shape != curr.shape:
        return 99.0
    p_roi = prev[140:590, 220:1060]
    c_roi = curr[140:590, 220:1060]
    hsv = cv2.cvtColor(c_roi, cv2.COLOR_BGR2HSV)
    # Exclude canal water (high saturation pure blue) and player center box.
    non_water = ~((hsv[:, :, 0] >= 92) & (hsv[:, :, 0] <= 110) & (hsv[:, :, 1] >= 190))
    non_water[190:360, 340:500] = False
    diff = cv2.absdiff(p_roi, c_roi).mean(axis=2)
    if int(np.count_nonzero(non_water)) >= 3000:
        return float(np.mean(diff[non_water]))
    return float(np.mean(diff))


def detect_bazaar_bobber(
    bgr: Frame,
    *,
    water_mask: Frame,
) -> tuple[float, float] | None:
    """Locate the floating coral-red fishing bobber on the royal-blue Bazaar canal.

    Because the canal water has virtually zero red channel (`R ~ 0`) while the bobber cap
    is bright coral-red (`R >= 150`, `R - B >= 45`, `R - G >= 15`), this gives the exact
    post-cast bobber position in normal top-down coordinates without aim-zoom mismatch,
    and cleanly ignores yellow player nicknames (`R ~ G`) and gold fish rims (`G > R`).
    """
    h, w = bgr.shape[:2]
    water = water_mask
    hud = build_bazaar_hud_mask(h, w)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)

    dist_edge = cv2.distanceTransform(water, cv2.DIST_L2, 5)
    red_px = (
        (dist_edge >= 10.0)
        & (hud == 0)
        & (r >= 150.0)
        & ((r - b) >= 45.0)
        & ((r - g) >= 15.0)
        & (hsv[:, :, 2] >= 150)
    ).astype(np.uint8) * 255
    red_px[:95, :] = 0
    red_px[490:, :] = 0
    if int(np.count_nonzero(red_px)) < 15:
        return None

    grouped = cv2.dilate(red_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(grouped)
    ring_th = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False, dtype=np.float32)
    rcos = np.cos(ring_th)
    rsin = np.sin(ring_th)

    best: tuple[float, float, int] | None = None
    for lbl in range(1, num):
        x, y, bw, bh, _ = stats[lbl]
        if max(bw, bh) > 48:
            continue
        raw_px = int(
            np.sum((red_px[y : y + bh, x : x + bw] > 0) & (labels[y : y + bh, x : x + bw] == lbl))
        )
        if not (15 <= raw_px <= 500):
            continue
        cx = float(centroids[lbl][0])
        cy = float(centroids[lbl][1])
        rxs = np.clip(np.round(cx + 28.0 * rcos).astype(int), 0, w - 1)
        rys = np.clip(np.round(cy + 28.0 * rsin).astype(int), 0, h - 1)
        if float(np.mean(water[rys, rxs] > 0)) < 0.75:
            continue
        if best is None or raw_px > best[2]:
            best = (cx, cy, raw_px)
    return (best[0], best[1]) if best is not None else None


@dataclass(frozen=True)
class BazaarOtherCastHit:
    """Detected fishing cast belonging to another player in the active Bazaar canal."""

    kind: str  # "bobber" | "line"
    cx: float
    cy: float
    strength: float


@dataclass(frozen=True)
class BazaarOtherCastCache:
    """Static canal/bridge mask cache reused across frames on a locked aiming camera."""

    water: Frame
    dist_water: Frame
    base_valid_u8: Frame
    min_reach_y: float


def build_bazaar_other_cast_cache(
    bgr: Frame,
    *,
    active_side: str,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    aiming: bool = False,
) -> BazaarOtherCastCache | None:
    """Precompute static canal, bridge, and active-side masks for fast other-cast checks."""
    h, w = bgr.shape[:2]
    water = segment_bazaar_canal(bgr)
    if int(np.count_nonzero(water)) < 12000:
        return None
    bridge = segment_bazaar_bridge(bgr)
    hud = build_bazaar_hud_mask(h, w)
    dist_water = cv2.distanceTransform(water, cv2.DIST_L2, 5)
    if int(np.count_nonzero(bridge)) > 0:
        dist_bridge = cv2.distanceTransform(cv2.bitwise_not(bridge), cv2.DIST_L2, 5)
    else:
        dist_bridge = np.full((h, w), 999.0, dtype=np.float32)

    valid_u8 = ((dist_water >= 6.0) & (dist_bridge >= 16.0) & (hud == 0)).astype(np.uint8) * 255

    # Exclude our own character, raised rod, and overhead nameplate strip at screen center.
    px_i, py_i = int(round(player_xy[0])), int(round(player_xy[1]))
    if aiming:
        cv2.ellipse(valid_u8, (px_i, py_i + 8), (82, 108), 0.0, 0.0, 360.0, (0,), -1)
    else:
        cv2.circle(valid_u8, (px_i, py_i), 62, (0,), -1)
    valid_u8[max(0, py_i - 135) : max(0, py_i - 80), max(0, px_i - 82) : min(w, px_i + 82)] = 0
    valid_u8[520:, :] = 0

    if active_side:
        bridge_state = analyze_bazaar_bridge(bgr, water_mask=water, bridge_mask=bridge)
        if bridge_state.bridge_visible:
            if active_side == "left" and bridge_state.bridge_left_x is not None:
                valid_u8[:, max(0, bridge_state.bridge_left_x - 16) :] = 0
            elif active_side == "right" and bridge_state.bridge_right_x is not None:
                valid_u8[:, : min(w, bridge_state.bridge_right_x + 16)] = 0

    far_wall_y = measure_far_wall_bottom_y(bgr, water_mask=water)
    min_reach_y = max(135.0, far_wall_y + 8.0) if far_wall_y is not None else 140.0
    return BazaarOtherCastCache(
        water=water,
        dist_water=dist_water,
        base_valid_u8=valid_u8,
        min_reach_y=min_reach_y,
    )


def detect_bazaar_other_player_cast(
    bgr: Frame,
    *,
    active_side: str,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    exclude_reticle_xy: tuple[float, float] | None = None,
    allow_line_check: bool = True,
    cache: BazaarOtherCastCache | None = None,
) -> BazaarOtherCastHit | None:
    """Detect another player's active cast (floating bobber or cast line) in the active canal.

    Designed to run while we are idle (pre-aim) or aiming (`exclude_reticle_xy` set):
    1. Coral-red floating bobber cap in royal-blue canal water (`R >= 150`, `R - B >= 45`,
       `R - G >= 15`) below the far underwater wall — cleanly disjoint from white aim reticles.
    2. Continuous thin pure-white cast fishing line (`V >= 200`, `S <= 85`, `R >= 165`,
       height `>= 28 px`, diagonal `>= 48 px`, thickness `p90 <= 2.6 px`) directly flanked by
       royal-blue canal water — catches all rod/bobber skins while rejecting idle players,
       white overhead nicknames (tiny disconnected glyphs), chat bubbles, and UI toasts.
    """
    h, w = bgr.shape[:2]
    ctx = cache
    if ctx is None:
        ctx = build_bazaar_other_cast_cache(
            bgr,
            active_side=active_side,
            player_xy=player_xy,
            aiming=exclude_reticle_xy is not None,
        )
    if ctx is None:
        return None

    water = ctx.water
    dist_water = ctx.dist_water
    bob_valid = ctx.base_valid_u8 > 0
    min_reach_y = ctx.min_reach_y

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    bb = bgr[:, :, 0].astype(np.float32)
    gg = bgr[:, :, 1].astype(np.float32)
    rr = bgr[:, :, 2].astype(np.float32)
    ss = hsv[:, :, 1]
    vv = hsv[:, :, 2]

    # 1. Floating coral-red bobber cap inside the active canal basin (never masked by white reticle).
    red_px = (
        bob_valid
        & (dist_water >= 8.0)
        & (rr >= 150.0)
        & ((rr - bb) >= 45.0)
        & ((rr - gg) >= 15.0)
        & (vv >= 150)
    ).astype(np.uint8) * 255
    red_px[:95, :] = 0
    red_px[490:, :] = 0
    if int(np.count_nonzero(red_px)) >= 12:
        grouped_r = cv2.dilate(red_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        nr, lr, str_, cent_r = cv2.connectedComponentsWithStats(grouped_r)
        ring_th = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False, dtype=np.float32)
        rcos = np.cos(ring_th)
        rsin = np.sin(ring_th)
        best_bob: BazaarOtherCastHit | None = None
        for lbl in range(1, nr):
            x, y, bw, bh, _ = str_[lbl]
            if max(bw, bh) > 48:
                continue
            raw_px = int(
                np.sum((red_px[y : y + bh, x : x + bw] > 0) & (lr[y : y + bh, x : x + bw] == lbl))
            )
            if not (12 <= raw_px <= 500):
                continue
            cx = float(cent_r[lbl][0])
            cy = float(cent_r[lbl][1])
            if cy < min_reach_y:
                continue
            rxs = np.clip(np.round(cx + 28.0 * rcos).astype(int), 0, w - 1)
            rys = np.clip(np.round(cy + 28.0 * rsin).astype(int), 0, h - 1)
            if float(np.mean(water[rys, rxs] > 0)) < 0.70:
                continue
            if best_bob is None or raw_px > best_bob.strength:
                best_bob = BazaarOtherCastHit(kind="bobber", cx=cx, cy=cy, strength=float(raw_px))
        if best_bob is not None:
            return best_bob

    if not allow_line_check:
        return None

    # 2. Continuous thin pure-white cast fishing line suspended directly over royal-blue water.
    if exclude_reticle_xy is not None:
        line_valid_u8 = ctx.base_valid_u8.copy()
        rx_i, ry_i = int(round(exclude_reticle_xy[0])), int(round(exclude_reticle_xy[1]))
        px_i, py_i = int(round(player_xy[0])), int(round(player_xy[1]))
        cv2.ellipse(line_valid_u8, (rx_i, ry_i), (112, 88), 0.0, 0.0, 360.0, (0,), -1)
        cv2.line(line_valid_u8, (px_i, max(0, py_i - 35)), (rx_i, ry_i), (0,), thickness=76)
        line_valid = line_valid_u8 > 0
    else:
        line_valid = bob_valid

    white = (
        line_valid
        & (vv >= 200)
        & (ss <= 85)
        & (rr >= 165.0)
        & (gg >= 175.0)
        & (bb >= 175.0)
    ).astype(np.uint8) * 255
    if int(np.count_nonzero(white)) < 36:
        return None

    canal_blue = (water > 0) & (rr <= 32.0) & ((bb - rr) >= 70.0) & (ss >= 170)
    # Minimal 3x3 dilation bridges 1-px diagonal anti-aliasing along a real fishing line
    # without ever fusing separate character glyphs of floating white player nicknames.
    dil = cv2.dilate(white, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    nl, ll, stl, _ = cv2.connectedComponentsWithStats(dil)
    best_line: BazaarOtherCastHit | None = None
    for lbl in range(1, nl):
        x, y, bw, bh, _ = stl[lbl]
        diag = float(math.hypot(bw, bh))
        if diag < 48.0 or bh < 28:
            continue
        if (y + bh) < min_reach_y:
            continue
        sub = (white[y : y + bh, x : x + bw] > 0) & (ll[y : y + bh, x : x + bw] == lbl)
        raw_px = int(np.sum(sub))
        if raw_px < 36 or raw_px > 2600:
            continue
        dt_sub = cv2.distanceTransform(sub.astype(np.uint8) * 255, cv2.DIST_L2, 3)
        p90_r = float(np.percentile(dt_sub[sub], 90))
        if p90_r > 2.6:
            continue
        if (raw_px / max(diag, 1.0)) > 6.5:
            continue

        pad = 12
        x0, y0 = max(0, int(x) - pad), max(0, int(y) - pad)
        x1, y1 = min(w, int(x + bw) + pad), min(h, int(y + bh) + pad)
        comp_patch = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        comp_patch[int(y) - y0 : int(y) - y0 + int(bh), int(x) - x0 : int(x) - x0 + int(bw)][sub] = 255
        outer = cv2.dilate(comp_patch, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        inner = cv2.dilate(comp_patch, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        collar = (outer > 0) & (inner == 0)
        if int(np.count_nonzero(collar)) < 70:
            continue
        if float(np.mean(canal_blue[y0:y1, x0:x1][collar])) < 0.58:
            continue

        ys, xs = np.nonzero(sub)
        cx = float(x) + float(np.mean(xs))
        cy = float(y) + float(np.mean(ys))
        if best_line is None or diag > best_line.strength:
            best_line = BazaarOtherCastHit(kind="line", cx=cx, cy=cy, strength=diag)
    return best_line


@dataclass(frozen=True)
class BazaarPose:
    """Metric 2D rigid pose `(x, y, yaw_deg)` of the player in unified bridge coordinates.

    Coordinate convention (Bird's-Eye ground units, ~70 px per meter):
    - Origin `(0, 0)`: geometric center of the arched Galactic Bazaar canal bridge.
    - `+X`: East (right when facing North); `-X`: West.
    - `+Y`: North (toward Wild Coffee); `-Y`: South (toward UNO plaza).
    - `yaw_deg` in `[-180, 180]`: `0` = facing North, `+90` = East, `+-180` = South, `-90` = West.
    """

    x: float
    y: float
    yaw_deg: float
    inliers: int
    keyframe: str


def wrap_angle_deg(angle_deg: float) -> float:
    """Wrap any angle in degrees into `[-180, 180]`."""
    return ((angle_deg + 180.0) % 360.0) - 180.0


def world_delta_to_camera(
    dx_w: float,
    dy_w: float,
    yaw_deg: float,
) -> tuple[float, float]:
    """Project a world displacement `(dx_w, dy_w)` into camera axes `(move_right, move_forward)`."""
    rad = math.radians(yaw_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    move_right = dx_w * c - dy_w * s
    move_forward = dx_w * s + dy_w * c
    return (move_right, move_forward)


class BazaarBridgeLocalizer:
    """Bird's-Eye IPM + CLAHE-SIFT 3-DOF visual pose estimator around the Bazaar bridge."""

    def __init__(self, atlas_path: Path = RESOURCE / "data" / "bazaar_bridge_atlas.npz"):
        self._atlas_path = atlas_path
        self._h_ipm: Frame | None = None
        self._p_be: tuple[float, float] = (402.7, 323.5)
        self._keyframes: list[tuple[str, tuple[float, float, float], Frame, Frame]] = []
        self._sift = cv2.SIFT.create(nfeatures=750, contrastThreshold=0.025, edgeThreshold=12)
        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self._bf = cv2.BFMatcher(cv2.NORM_L2)
        self._load_atlas()

    def _load_atlas(self) -> None:
        if not self._atlas_path.is_file():
            return
        with np.load(str(self._atlas_path), allow_pickle=False) as data:
            self._h_ipm = np.asarray(data["h_ipm"], dtype=np.float32)
            p_be = np.asarray(data["p_be"], dtype=np.float32).reshape(-1)
            self._p_be = (float(p_be[0]), float(p_be[1]))
            names = [str(n) for n in data["names"]]
            poses = np.asarray(data["poses"], dtype=np.float32)
            for idx, name in enumerate(names):
                pts = np.asarray(data[f"pts_{name}"], dtype=np.float32)
                desc = np.asarray(data[f"desc_{name}"], dtype=np.uint8).astype(np.float32)
                pose = (float(poses[idx, 0]), float(poses[idx, 1]), float(poses[idx, 2]))
                if len(pts) >= 10:
                    self._keyframes.append((name, pose, pts, desc))

    @property
    def ready(self) -> bool:
        return self._h_ipm is not None and bool(self._keyframes)

    def _extract_bev_features(self, bgr: Frame, h_ipm: Frame) -> tuple[Frame, Frame | None]:
        im = bgr if (bgr.shape[1] == 1280 and bgr.shape[0] == 720) else cv2.resize(bgr, (1280, 720))
        mask = np.full((720, 1280), 255, dtype=np.uint8)
        mask[:92, :180] = 0
        mask[:230, :205] = 0
        mask[:92, 830:] = 0
        mask[610:, :220] = 0
        mask[515:, 955:] = 0
        cv2.circle(mask, (640, 410), 84, (0,), -1)
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        water = (
            (hsv[:, :, 0] >= 92)
            & (hsv[:, :, 0] <= 110)
            & (hsv[:, :, 1] >= 190)
            & (im[:, :, 2] <= 25)
        )
        mask[water] = 0
        bev = cv2.warpPerspective(im, h_ipm, (800, 600), flags=cv2.INTER_LINEAR)
        m_bev = cv2.warpPerspective(mask, h_ipm, (800, 600), flags=cv2.INTER_NEAREST)
        m_bev = cv2.erode(m_bev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        gray = self._clahe.apply(cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY))
        kps, desc = self._sift.detectAndCompute(gray, m_bev)
        if not kps or desc is None:
            return (np.zeros((0, 2), dtype=np.float32), None)
        pts = np.asarray([k.pt for k in kps], dtype=np.float32)
        return (pts, np.asarray(desc, dtype=np.float32))

    def _match_keyframe(
        self,
        qpts: Frame,
        qdesc: Frame,
        kf: tuple[str, tuple[float, float, float], Frame, Frame],
        *,
        min_inliers: int,
    ) -> BazaarPose | None:
        name, (xk, yk, yawk), rpts, rdesc = kf
        matches = self._bf.knnMatch(qdesc, rdesc, k=2)
        good = [m[0] for m in matches if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
        if len(good) < max(8, min_inliers):
            return None
        p1 = qpts[[m.queryIdx for m in good]].reshape(-1, 1, 2)
        p2 = rpts[[m.trainIdx for m in good]].reshape(-1, 1, 2)
        M, inl = cv2.estimateAffinePartial2D(
            p1, p2, method=cv2.RANSAC, ransacReprojThreshold=5.5, maxIters=500
        )
        if M is None or inl is None:
            return None
        n_in = int(np.sum(inl))
        sc = float(math.hypot(M[0, 0], M[0, 1]))
        # Overhead structures (such as the South-East umbrella tent canopy) can push the
        # third-person camera inward (~1.5-2.0x zoom), reducing query->ref BEV scale to
        # ~0.50-0.68 while still yielding 25-40+ valid RANSAC inliers. Require slightly
        # stronger consensus in that zoomed regime so unrelated frames stay rejected.
        req_inliers = max(min_inliers, 14) if sc < 0.72 else min_inliers
        if n_in < req_inliers or not (0.45 <= sc <= 1.45):
            return None

        qx0, qy0 = self._p_be
        rx0 = float(M[0, 0] * qx0 + M[0, 1] * qy0 + M[0, 2])
        ry0 = float(M[1, 0] * qx0 + M[1, 1] * qy0 + M[1, 2])
        rx1 = float(M[0, 0] * qx0 + M[0, 1] * (qy0 - 50.0) + M[0, 2])
        ry1 = float(M[1, 0] * qx0 + M[1, 1] * (qy0 - 50.0) + M[1, 2])

        du = rx0 - qx0
        dfwd = -(ry0 - qy0)
        rel_yaw = float(math.degrees(math.atan2(rx1 - rx0, -(ry1 - ry0))))
        rad = math.radians(yawk)
        wx = xk + du * math.cos(rad) + dfwd * math.sin(rad)
        wy = yk - du * math.sin(rad) + dfwd * math.cos(rad)
        wyaw = wrap_angle_deg(yawk + rel_yaw)
        # Sanity bound within the Bazaar bridge plaza neighborhood.
        if abs(wx) > 950.0 or abs(wy) > 950.0:
            return None
        return BazaarPose(x=wx, y=wy, yaw_deg=wyaw, inliers=n_in, keyframe=name)

    def estimate_pose(
        self,
        bgr: Frame,
        *,
        hint_xy: tuple[float, float] | None = None,
        min_inliers: int = 10,
    ) -> BazaarPose | None:
        """Estimate exact player world pose `(x, y, yaw_deg)` in unified bridge coordinates."""
        h_ipm = self._h_ipm
        if h_ipm is None or not self._keyframes:
            return None
        qpts, qdesc = self._extract_bev_features(bgr, h_ipm)
        if qdesc is None or len(qpts) < min_inliers:
            return None

        ordered = self._keyframes
        if hint_xy is not None:
            hx, hy = hint_xy
            ordered = sorted(
                self._keyframes,
                key=lambda k: (k[1][0] - hx) ** 2 + (k[1][1] - hy) ** 2,
            )

        best: BazaarPose | None = None
        for idx, kf in enumerate(ordered):
            cand = self._match_keyframe(qpts, qdesc, kf, min_inliers=min_inliers)
            if cand is not None and (best is None or cand.inliers > best.inliers):
                best = cand
            # Fast early exit when a nearby hinted keyframe already locks strongly (~25 ms).
            if hint_xy is not None and idx >= 3 and best is not None and best.inliers >= 22:
                break
        return best
