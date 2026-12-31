"""Coastal fishing shadow detector."""

from __future__ import annotations

from dataclasses import field
import math

import cv2
import numpy as np

from obsyc.agent.img_types import Frame, MaskBool
from obsyc.agent.coastal_ai import get_fish_detector
from obsyc.agent import video_annotations
from obsyc.agent.time_budget import timed_fn

from .models import PLAYER_SCREEN_CENTER, coastal_reference_frame, FishShadow
from .adaptive_tracker import CoastalAdaptiveTracker
from .ocean_mask import _fish_hud_mask, segment_coastal_scene


_BEACON_THETAS = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False, dtype=np.float32)
_BEACON_COS = np.cos(_BEACON_THETAS)
_BEACON_SIN = np.sin(_BEACON_THETAS)


def _masked_local_means(
    fields: tuple[Frame, ...],
    weight: Frame,
    *,
    sigma: float = 30.0,
    scale: int = 4,
) -> tuple[Frame, ...]:
    """Compute smooth masked local Gaussian means for multiple fields sharing one weight mask."""
    h, w = weight.shape[:2]
    sw = max(8, w // scale)
    sh = max(8, h // scale)
    s_small = sigma / float(scale)
    w_small = cv2.resize(weight, (sw, sh), interpolation=cv2.INTER_AREA)
    den = cv2.GaussianBlur(w_small, (0, 0), sigmaX=s_small, sigmaY=s_small)
    den_up = cv2.resize(den, (w, h), interpolation=cv2.INTER_LINEAR)
    valid = den_up > 0.05
    inv_den = np.where(valid, 1.0 / np.maximum(den_up, 1e-4), 0.0)
    results: list[Frame] = []
    for field in fields:
        f_small = cv2.resize(field * weight, (sw, sh), interpolation=cv2.INTER_AREA)
        num = cv2.GaussianBlur(f_small, (0, 0), sigmaX=s_small, sigmaY=s_small)
        num_up = cv2.resize(num, (w, h), interpolation=cv2.INTER_LINEAR)
        results.append(np.where(valid, num_up * inv_den, field))
    return tuple(results)


def _masked_local_mean(
    field: Frame,
    weight: Frame,
    *,
    sigma: float = 30.0,
    scale: int = 4,
) -> Frame:
    """Compute a smooth masked local Gaussian mean via 1/scale downsampling (~10x faster)."""
    return _masked_local_means((field,), weight, sigma=sigma, scale=scale)[0]


def _has_nearby_bullseye_beacon(
    hh: Frame,
    ss: Frame,
    vv: Frame,
    cx: float,
    cy: float,
    *,
    search_radius: int = 68,
    min_max_dist: float = 36.0,
    dist_scale: float = 2.45,
) -> bool:
    """Detect whether (cx, cy) sits next to a floating 「寻找友邻」 cyan bullseye beacon (`◎`).

    `◎` has a unique scale-invariant 3-layer concentric profile (white center dot ->
    dark charcoal ring -> vivid bright cyan outer ring) that natural water/fish never match.
    Used to reject the attached solid yellow off-screen arrow (`▸`) in both AI and CV gold-fish
    branches without masking real dark fish swimming nearby.
    """
    h, w = vv.shape[:2]
    x0 = max(0, int(round(cx)) - search_radius)
    x1 = min(w, int(round(cx)) + search_radius + 1)
    y0 = max(0, int(round(cy)) - search_radius)
    y1 = min(h, int(round(cy)) + search_radius + 1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return False
    ph = hh[y0:y1, x0:x1]
    ps = ss[y0:y1, x0:x1]
    pv = vv[y0:y1, x0:x1]
    dk = ((pv <= 105.0) & (ps <= 95.0)).astype(np.uint8)
    if int(np.count_nonzero(dk)) < 25:
        return False
    n, _, stats, _ = cv2.connectedComponentsWithStats(dk)
    pw, ph_h = pv.shape[1], pv.shape[0]
    for lbl in range(1, n):
        bx, by, bw, bh, area = stats[lbl]
        if area < 35 or area > 480 or bw < 8 or bh < 8 or bw > 28 or bh > 28:
            continue
        if max(bw, bh) / max(1, min(bw, bh)) > 1.45:
            continue
        pcx = bx + bw * 0.5
        pcy = by + bh * 0.5
        pr = max(bw, bh) * 0.5
        beacon_r = pr * 1.85
        if math.hypot((x0 + pcx) - cx, (y0 + pcy) - cy) > max(min_max_dist, beacon_r * dist_scale):
            continue
        cx_i, cy_i = int(round(pcx)), int(round(pcy))
        center_v = float(
            np.max(pv[max(0, cy_i - 2) : min(ph_h, cy_i + 3), max(0, cx_i - 2) : min(pw, cx_i + 3)])
        )
        if center_v < 155.0:
            continue
        rd = max(3.0, pr * 0.68)
        rxd = np.round(pcx + rd * _BEACON_COS).astype(int)
        ryd = np.round(pcy + rd * _BEACON_SIN).astype(int)
        okd = (rxd >= 0) & (rxd < pw) & (ryd >= 0) & (ryd < ph_h)
        if int(okd.sum()) < 14:
            continue
        if float(np.mean((pv[ryd[okd], rxd[okd]] <= 115.0) & (ps[ryd[okd], rxd[okd]] <= 105.0))) < 0.75:
            continue
        for sc in (1.32, 1.50):
            rc = max(6.5, pr * sc)
            rxc = np.round(pcx + rc * _BEACON_COS).astype(int)
            ryc = np.round(pcy + rc * _BEACON_SIN).astype(int)
            okc = (rxc >= 0) & (rxc < pw) & (ryc >= 0) & (ryc < ph_h)
            if int(okc.sum()) < 14:
                continue
            frac = float(
                np.mean(
                    (ph[ryc[okc], rxc[okc]] >= 80.0)
                    & (ph[ryc[okc], rxc[okc]] <= 108.0)
                    & (ps[ryc[okc], rxc[okc]] >= 90.0)
                    & (pv[ryc[okc], rxc[okc]] >= 195.0)
                )
            )
            if frac >= 0.80:
                return True
    return False


@timed_fn("recognition")
@video_annotations.show_fish
def detect_fish_shadows(
    bgr: Frame,
    *,
    ocean_mask: Frame | None = None,
    max_y: int = 575,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    tracker: CoastalAdaptiveTracker,
    exclude_xy: tuple[float, float] | None = None,
    pier_mask: Frame | None = None,
    use_ai: bool = True,
    horizontal_scale: float = 1.0,
) -> list[FishShadow]:
    """Detect fish shadows, schools, and gold-rimmed fish across all weather/lighting modes.

    Defaults to the bundled ONNX YOLOv8n detector (`FishDetectorAI`) paired with the
    coastal ocean/pier segmentation guardrail when available, falling back to legacy
    multi-branch OpenCV contrast/hue heuristics when `use_ai=False` or weights are absent.
    `ocean_mask` / `pier_mask` are expected in the centred 16:9 reference view when
    `horizontal_scale < 1`; returned coordinates use that same view.
    """
    bgr = coastal_reference_frame(bgr, horizontal_scale)
    h, w = bgr.shape[:2]
    if ocean_mask is not None:
        ocean = ocean_mask
    else:
        ocean, seg_pier = segment_coastal_scene(bgr, tracker=tracker, use_ai=use_ai)
        if pier_mask is None:
            pier_mask = seg_pier

    hud = _fish_hud_mask(bgr)
    if use_ai:
        fish_ai = get_fish_detector()
        if fish_ai is not None:
            # Gate detections tightly to segmented open ocean (22px nearshore buffer covers
            # 100% of real shallow-edge fish while rejecting wet-sand beach creatures such as
            # sea urchins, starfish, shells, crabs, and inland traps).
            ocean_gate = ocean if int(np.count_nonzero(ocean)) >= 8000 else np.zeros((h, w), dtype=np.uint8)
            s_fish = tracker.branch_scale("ai_fish")
            s_gold = tracker.branch_scale("ai_gold")
            conf_fish = max(0.16, min(0.45, 0.20 * s_fish))
            conf_gold = max(0.20, min(0.55, 0.26 * s_gold))
            ai_hits = fish_ai.detect(
                bgr,
                conf_fish=conf_fish,
                conf_gold=conf_gold,
                min_y=65,
                max_y=max_y,
                hud_mask=hud,
                exclude_xy=exclude_xy,
                water_mask=ocean_gate,
                max_water_dist_px=22.0,
                pier_mask=pier_mask,
                player_xy=player_xy,
            )
            # Lazily convert HSV only when compact AI gold candidates exist, filtering out the
            # yellow off-screen arrow `▸` attached to a floating 「寻找友邻」 cyan bullseye beacon (`◎`)
            # without suppressing larger real gold fish swimming nearby.
            hsv_ai = (
                cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                if any(d.is_gold and max(d.box[2], d.box[3]) <= 45 for d in ai_hits)
                else None
            )
            filtered_ai: list[FishShadow] = []
            for d in ai_hits:
                if (
                    d.is_gold
                    and hsv_ai is not None
                    and max(d.box[2], d.box[3]) <= 45
                    and _has_nearby_bullseye_beacon(
                        hsv_ai[:, :, 0], hsv_ai[:, :, 1], hsv_ai[:, :, 2], d.cx, d.cy
                    )
                ):
                    continue
                filtered_ai.append(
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
                )
            return filtered_ai

    s_pri = tracker.branch_scale("primary")
    s_day = tracker.branch_scale("day_neutral")
    s_gold = tracker.branch_scale("gold")
    s_dusk = tracker.branch_scale("dusk_chroma")
    s_rim = tracker.branch_scale("night_rim")
    if exclude_xy is not None:
        # Mask the active cast reticle & its outer glow halo during aiming so the bright
        # aiming ring on dark night water is never self-detected as a moving fish shadow.
        cv2.ellipse(
            hud,
            (int(round(exclude_xy[0])), int(round(exclude_xy[1]))),
            (78, 54),
            0.0,
            0.0,
            360.0,
            (255,),
            -1,
        )
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    hh = hsv[:, :, 0].astype(np.float32)
    ss = hsv[:, :, 1].astype(np.float32)
    vv = hsv[:, :, 2].astype(np.float32)

    # Only treat desaturated pixels outside the segmented ocean as shore sand;
    # otherwise emissive pale-gold fish outlines in deep water self-mask as sand.
    sand_like = ((ocean == 0) & (ss <= 85.0) & (vv <= 220.0)).astype(np.uint8) * 255
    sand_like = cv2.morphologyEx(
        sand_like, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )

    dist_from_shore = cv2.distanceTransform(ocean, cv2.DIST_L2, 5)
    dist_from_sand = cv2.distanceTransform(cv2.bitwise_not(sand_like), cv2.DIST_L2, 5)

    search = (dist_from_shore >= 8.0) & (dist_from_sand >= 46.0) & (hud == 0)
    search[:105, :] = False
    if max_y < h:
        search[max_y:, :] = False

    # Adaptive local water baseline covering dark night through bright sunlit/moonlit/overcast water.
    r_ratio = r / np.maximum(b, 1.0)
    bg_diff = b - g
    ocean_px = ocean > 0
    ocean_px_s = ocean[::4, ::4] > 0
    if np.any(ocean_px_s):
        ocean_r_med = float(np.median(r_ratio[::4, ::4][ocean_px_s]))
        ocean_v_med = float(np.median(vv[::4, ::4][ocean_px_s]))
        ocean_h_med = float(np.median(hh[::4, ::4][ocean_px_s]))
        ocean_bg_med = float(np.median(bg_diff[::4, ::4][ocean_px_s]))
    else:
        ocean_r_med = float(np.median(r_ratio[ocean_px])) if np.any(ocean_px) else 0.12
        ocean_v_med = float(np.median(vv[ocean_px])) if np.any(ocean_px) else 120.0
        ocean_h_med = float(np.median(hh[ocean_px])) if np.any(ocean_px) else 98.0
        ocean_bg_med = float(np.median(bg_diff[ocean_px])) if np.any(ocean_px) else 20.0
    is_tropical_teal = ocean_h_med < 92.0 and ocean_v_med >= 120.0
    w_r_cap = max(0.20, min(0.46, ocean_r_med + 0.08))
    w_h_min = max(78.0, ocean_h_med - 5.0) if is_tropical_teal else 89.0
    w_f = (
        ocean_px
        & (vv >= 28.0)
        & (vv <= 220.0)
        & (r_ratio <= w_r_cap)
        & (hh >= w_h_min)
        & (hh <= 118.0)
    ).astype(np.float32)
    if int(np.count_nonzero(w_f)) < 2000 and np.any(ocean_px):
        w_f = ocean_px.astype(np.float32)
    bg_g, bg_v, bg_h = _masked_local_means((g, vv, hh), w_f, sigma=30.0)

    # Bioluminescent / bright cyan breaking surf strips used to reject dark cavities
    # sandwiched inside glowing surf ribbons without harming open-water fish shadows
    # or calm shallow shelves.
    glow_surf_mask = (
        (hh >= 92.0)
        & (hh <= 122.0)
        & (ss >= 120.0)
        & (vv >= max(ocean_v_med + 42.0, 135.0))
        & (bg_diff >= 22.0)
    )
    has_glow_surf = ocean_v_med >= 70.0 and int(np.count_nonzero(glow_surf_mask)) >= 300
    glow_ray_thetas = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False, dtype=np.float32)
    glow_ray_rs = np.arange(8.0, 61.0, 4.0, dtype=np.float32)
    glow_ray_dx = np.outer(np.cos(glow_ray_thetas), glow_ray_rs)
    glow_ray_dy = np.outer(np.sin(glow_ray_thetas), glow_ray_rs)

    def _glow_surf_enclosure(
        cx_f: float, cy_f: float, bx: int, by: int, bbw: int, bbh: int
    ) -> tuple[float, int]:
        if not has_glow_surf:
            return 0.0, 0
        ex0, ey0 = max(0, bx - 24), max(0, by - 24)
        ex1, ey1 = min(w, bx + bbw + 24), min(h, by + bbh + 24)
        near_ratio = float(np.mean(glow_surf_mask[ey0:ey1, ex0:ex1]))
        if near_ratio < 0.025:
            return near_ratio, 0
        rxs_g = np.clip(np.round(cx_f + glow_ray_dx).astype(int), 0, w - 1)
        rys_g = np.clip(np.round(cy_f + glow_ray_dy).astype(int), 0, h - 1)
        dirs = int(np.count_nonzero(np.any(glow_surf_mask[rys_g, rxs_g], axis=1)))
        return near_ratio, dirs

    g_drop = bg_g - g
    g_rel_drop = g_drop / np.maximum(bg_g, 1.0)
    v_drop = bg_v - vv
    h_shift = hh - bg_h
    dark_scale = float(np.clip(ocean_v_med / 110.0, 0.55, 1.0))
    min_bg_diff = np.maximum(10.0 * dark_scale, 0.17 * bg_v)

    fish_px = (
        search
        & (g_drop >= 8.5 * dark_scale * s_pri)
        & (g_rel_drop >= 0.17 * s_pri)
        & (v_drop >= 7.0 * dark_scale * s_pri)
        & (h_shift >= 2.2)
        & (hh >= 99.0)
        & (hh <= 130.0)
        & ((b - g) >= min_bg_diff)
        & (r >= 2.0)
        & (r_ratio <= 0.44)
    ).astype(np.uint8) * 255

    fish_px = cv2.morphologyEx(
        fish_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    grouped = cv2.dilate(
        fish_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    )
    num, labels, stats, _ = cv2.connectedComponentsWithStats(grouped)

    # Compute unclipped dark silhouettes across the entire ocean (without shore-distance
    # cropping) so shadows cast from curbs, lampposts, planters, piers, or boulders remain
    # visibly attached to the water boundary instead of getting severed into fake "fish".
    # Use a 16-unit drop threshold and query the candidate's own pixels (`sub_raw`) so gentle
    # reef drop-off brightness gradients near glowing surf don't falsely merge offshore fish.
    unclipped_dark = ocean_px & ((v_drop >= 16.0) | (g_drop >= 16.0))
    _, dark_labels, _, _ = cv2.connectedComponentsWithStats(unclipped_dark.astype(np.uint8))
    shore_edge_mask = dist_from_shore <= 3.0
    shore_touch_cache: dict[int, bool] = {}

    def _is_shore_attached_shadow(
        bx: int,
        by: int,
        bbw: int,
        bbh: int,
        raw_mask: MaskBool,
    ) -> bool:
        patch = dark_labels[by : by + bbh, bx : bx + bbw]
        nonzero = patch[raw_mask & (patch > 0)]
        if nonzero.size == 0:
            return False
        u_lbls, counts = np.unique(nonzero, return_counts=True)
        dom = int(u_lbls[int(np.argmax(counts))])
        cached = shore_touch_cache.get(dom)
        if cached is not None:
            return cached
        attached = int(np.count_nonzero((dark_labels == dom) & shore_edge_mask)) >= 12
        shore_touch_cache[dom] = attached
        return attached

    px0, py0 = player_xy
    ring_thetas = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False, dtype=np.float32)
    ring_cos = np.cos(ring_thetas)
    ring_sin = np.sin(ring_thetas)
    candidates: list[FishShadow] = []
    for lbl in range(1, num):
        x, y, bw, bh, _ = stats[lbl]
        if max(bw, bh) > 200:
            continue
        sub_lbl = labels[y : y + bh, x : x + bw] == lbl
        sub_raw = (fish_px[y : y + bh, x : x + bw] > 0) & sub_lbl
        raw_px = int(np.sum(sub_raw))
        if raw_px < 75 or raw_px > 4500:
            continue
        if _is_shore_attached_shadow(int(x), int(y), int(bw), int(bh), sub_raw):
            continue
        ys, xs = np.nonzero(sub_raw)
        cx = x + float(np.mean(xs))
        cy = y + float(np.mean(ys))
        peak_dg = float(np.percentile(g_drop[y + ys, x + xs], 90))
        peak_rel = float(np.percentile(g_rel_drop[y + ys, x + xs], 90))
        med_dh = float(np.median(h_shift[y + ys, x + xs]))
        if peak_dg < 11.0 * dark_scale * s_pri or peak_rel < 0.22 * s_pri or med_dh < 3.0:
            continue
        # A dark aquatic silhouette cannot sit inside a glowing surf/shallow pocket far
        # brighter than the open ocean itself.
        body_v_vals = vv[y + ys, x + xs]
        body_g_vals = g[y + ys, x + xs]
        body_v_med = float(np.median(body_v_vals))
        if body_v_med > ocean_v_med + 25.0:
            continue
        shore_d = float(dist_from_shore[int(round(cy)), int(round(cx))])
        if shore_d < 18.0 and med_dh < 4.2:
            continue
        pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
        rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
        rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
        oc_ring = ocean[rys, rxs] > 0
        if float(np.mean(oc_ring)) < 0.50:
            continue
        # True 2D dark-island check against the 360-deg surrounding ocean ring: rejects
        # 1D bright-shallow-to-dark-deep reef drop-off steps and diffuse dark wave troughs
        # where the seaward side of the ring is just as dark or bluer than the candidate.
        ring_v_p25 = float(np.percentile(vv[rys[oc_ring], rxs[oc_ring]], 25))
        ring_g_p25 = float(np.percentile(g[rys[oc_ring], rxs[oc_ring]], 25))
        ring_h_p75 = float(np.percentile(hh[rys[oc_ring], rxs[oc_ring]], 75))
        body_v_dark = float(np.percentile(body_v_vals, 15))
        body_g_dark = float(np.percentile(body_g_vals, 15))
        body_h_med = float(np.median(hh[y + ys, x + xs]))
        if (
            (ring_v_p25 - body_v_med) < 3.5 * s_pri
            or (ring_v_p25 - body_v_dark) < 7.5 * s_pri
            or (ring_g_p25 - body_g_dark) < 6.0 * s_pri
            or (body_h_med - ring_h_p75) < -0.5
        ):
            continue
        # Reject bright-pocket "dark" cavities sandwiched between glowing cyan surf ribbons:
        # a surf trough only appears darker relative to blinding adjacent surf foam (V~160..210),
        # while its own luminance stays at or above calm open ocean (or washed out in saturation),
        # whereas genuine submerged dark fish shadows remain darker than the open ocean itself.
        if has_glow_surf:
            near_glow, glow_dirs = _glow_surf_enclosure(cx, cy, int(x), int(y), int(bw), int(bh))
            if near_glow >= 0.025 and glow_dirs >= 4:
                if body_v_med >= ocean_v_med + 2.0 or (
                    body_v_med >= ocean_v_med - 4.0 and float(np.median(ss[y + ys, x + xs])) < 216.0
                ):
                    continue
        dist = float(np.hypot(cx - px0, cy - py0))
        candidates.append(
            FishShadow(
                cx=cx,
                cy=cy,
                area_px=raw_px,
                peak_contrast=peak_dg,
                box=(int(x), int(y), int(bw), int(bh)),
                dist_to_player=dist,
                source="primary",
            )
        )

    # Secondary branch A: neutral-hue / daytime dark aquatic silhouettes surrounded 360deg
    # by brighter open ocean (including morning/shallow tropical-teal beaches where fish
    # retain the water's turquoise hue while dropping sharply in luminance).
    # Requiring the 25th percentile of the 24-point surrounding ocean ring to remain clearly
    # brighter than the fish body separates real fish islands from wave troughs & shore edges.
    v_rel_drop = v_drop / np.maximum(bg_v, 1.0)
    search_day = (dist_from_shore >= 12.0) & (dist_from_sand >= 46.0) & (hud == 0)
    search_day[:105, :] = False
    if max_y < h:
        search_day[max_y:, :] = False
    dn_h_min = max(78.0, ocean_h_med - 5.0) if is_tropical_teal else 85.0
    dn_bg_min = min(2.0, ocean_bg_med - 14.0) if is_tropical_teal else 2.0
    day_px = (
        search_day
        & (v_drop >= 16.0 * dark_scale * s_day)
        & (v_rel_drop >= 0.15 * s_day)
        & (g_drop >= 10.0 * dark_scale * s_day)
        & (g_rel_drop >= 0.14 * s_day)
        & (hh >= dn_h_min)
        & (hh <= 130.0)
        & (bg_diff >= dn_bg_min)
        & (r_ratio <= 0.48)
    ).astype(np.uint8) * 255
    day_px = cv2.morphologyEx(
        day_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    if int(np.count_nonzero(day_px)) >= 95:
        day_grouped = cv2.dilate(
            day_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        )
        d_num, d_labels, d_stats, _ = cv2.connectedComponentsWithStats(day_grouped)
        for lbl in range(1, d_num):
            x, y, bw, bh, _ = d_stats[lbl]
            if max(bw, bh) > 220:
                continue
            sub_lbl = d_labels[y : y + bh, x : x + bw] == lbl
            sub_raw = (day_px[y : y + bh, x : x + bw] > 0) & sub_lbl
            raw_px = int(np.sum(sub_raw))
            if raw_px < 95 or raw_px > 5000:
                continue
            if _is_shore_attached_shadow(int(x), int(y), int(bw), int(bh), sub_raw):
                continue
            ys, xs = np.nonzero(sub_raw)
            cx = x + float(np.mean(xs))
            cy = y + float(np.mean(ys))
            body_v = float(np.median(vv[y + ys, x + xs]))
            body_g = float(np.median(g[y + ys, x + xs]))
            pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
            rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
            rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
            if float(np.mean(ocean[rys, rxs] > 0)) < 0.65:
                continue
            # Reject shoreline boulders and surf-edge dark pockets enclosed by bright cyan surf.
            if has_glow_surf:
                near_glow_d, glow_dirs_d = _glow_surf_enclosure(
                    cx, cy, int(x), int(y), int(bw), int(bh)
                )
                if near_glow_d >= 0.03 and glow_dirs_d >= 4:
                    continue
            ring_v_p25 = float(np.percentile(vv[rys, rxs], 25))
            ring_g_p25 = float(np.percentile(g[rys, rxs], 25))
            dv25 = ring_v_p25 - body_v
            dg25 = ring_g_p25 - body_g
            min_dg25 = min(20.0 * dark_scale, max(8.0, 0.17 * ring_g_p25)) * s_day
            if (
                dv25 < 22.0 * dark_scale * s_day
                or dg25 < min_dg25
                or (dv25 / max(ring_v_p25, 1.0)) < 0.19 * s_day
                or (dg25 / max(ring_g_p25, 1.0)) < 0.17 * s_day
            ):
                continue
            if any(float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 45.0 for existing in candidates):
                continue
            dist = float(np.hypot(cx - px0, cy - py0))
            candidates.append(
                FishShadow(
                    cx=cx,
                    cy=cy,
                    area_px=raw_px,
                    peak_contrast=dv25,
                    box=(int(x), int(y), int(bw), int(bh)),
                    dist_to_player=dist,
                    source="day_neutral",
                )
            )

    # Secondary branch B: gold-rimmed high-quality fish silhouettes inside cool deep ocean.
    # Open ocean has B > G >> R (r - b << 0), while an emissive golden rim blended over cool
    # cyan-blue water produces a yellow/chartreuse-gold outline (H in [24, 60], S in [42, 98]
    # median, G >= R) rather than desaturated white sun-glint ripples (S ~ 26..33), red-orange
    # bobber floats (H ~ 13..20, R >> G), or hyper-saturated opaque UI waypoint/buff icons
    # (S > 105, R > G).
    search_gold = (dist_from_shore >= 10.0) & (dist_from_sand >= 50.0) & (hud == 0)
    search_gold[:105, :] = False
    if max_y < h:
        search_gold[max_y:, :] = False
    # Exclude the player's own body and floating yellow overhead nameplate/title directly
    # above player_xy (default (640, 420); nameplate sits around y ~ 285..310) when wading
    # into shallow underwater seagrass surrounded by ocean_mask.
    px_i, py_i = int(round(px0)), int(round(py0))
    search_gold[
        max(0, py_i - 145) : min(h, py_i + 45),
        max(0, px_i - 48) : min(w, px_i + 48),
    ] = False
    rb_diff = r - b
    gb_diff = g - b
    gold_px = (
        search_gold
        & (
            (
                (hh >= 24.0)
                & (hh <= 60.0)
                & (ss >= 34.0)
                & (vv >= np.maximum(bg_v + 24.0 * s_gold, 115.0))
                & (rb_diff >= 4.0 * s_gold)
                & (gb_diff >= 18.0 * s_gold)
            )
            | (
                (hh >= 45.0)
                & (hh <= 67.0)
                & (ss >= 32.0)
                & (vv >= np.maximum(bg_v + 65.0 * s_gold, 200.0))
                & (rb_diff >= 1.5 * s_gold)
                & (gb_diff >= 28.0 * s_gold)
            )
        )
    ).astype(np.uint8) * 255

    if int(np.count_nonzero(gold_px)) >= 12:
        gold_grouped = cv2.dilate(
            gold_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        )
        g_num, g_labels, g_stats, _ = cv2.connectedComponentsWithStats(gold_grouped)
        for lbl in range(1, g_num):
            x, y, bw, bh, _ = g_stats[lbl]
            if max(bw, bh) > 210:
                continue
            sub_lbl = g_labels[y : y + bh, x : x + bw] == lbl
            sub_raw = (gold_px[y : y + bh, x : x + bw] > 0) & sub_lbl
            raw_px = int(np.sum(sub_raw))
            if raw_px < 12 or raw_px > 4500:
                continue
            ys, xs = np.nonzero(sub_raw)
            cx = x + float(np.mean(xs))
            cy = y + float(np.mean(ys))
            # Player nameplates & shore-edge sparkles sit within ~35px of non-ocean shore/avatar.
            if float(dist_from_shore[int(round(cy)), int(round(cx))]) < 38.0:
                continue
            med_s = float(np.median(ss[y + ys, x + xs]))
            p90_s = float(np.percentile(ss[y + ys, x + xs], 90))
            if med_s < 35.0 or med_s > 98.0 or p90_s < 46.0:
                continue
            peak_gold = float(np.percentile(rb_diff[y + ys, x + xs], 90))
            peak_gb = float(np.percentile(gb_diff[y + ys, x + xs], 90))
            peak_v = float(np.percentile(vv[y + ys, x + xs], 90))
            ok_classic = peak_gold >= 6.0 * s_gold and peak_gb >= 40.0 * s_gold
            ok_bright_chartreuse = peak_v >= 210.0 and peak_gold >= 2.5 * s_gold and peak_gb >= 32.0 * s_gold
            if not (ok_classic or ok_bright_chartreuse) or peak_gb < peak_gold - 6.0:
                continue
            raw_span = max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
            if raw_px <= 280 and raw_span <= 38 and _has_nearby_bullseye_beacon(hh, ss, vv, cx, cy):
                continue
            pad_r = max(30, int(max(bw, bh) * 0.58) + 14)
            rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
            rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
            if float(np.mean(ocean[rys, rxs] > 0)) < 0.85:
                continue
            # Ensure the surrounding ring is genuinely cool blue/cyan water, not warm sunset shore/sand.
            if float(np.median(rb_diff[rys, rxs])) > -18.0:
                continue

            # Merge with an overlapping dark-body fish shadow if both interior and gold rim matched.
            merged = False
            for idx, existing in enumerate(candidates):
                if float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 55.0:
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
                        source=existing.source,
                    )
                    merged = True
                    break
            if not merged:
                if raw_px < 40:
                    continue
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
                        source="gold",
                    )
                )

    # Secondary branch C: dusk/sunset cool-chroma & plum-contrast fish silhouettes in warm-reflected water.
    # Under dusk/sunset lighting, red/magenta sky reflection mutes the ocean surface
    # (ocean R/B >= 0.48, S ~ 30..95), while underwater fish silhouettes suppress sky glare
    # and stand out as noticeably more saturated, cooler steel-blue islands (`S - bg_S`,
    # `(B - R) - bg_(B - R)`) or darkened cool-contrast shapes against crimson-plum water.
    if ocean_r_med >= 0.48 and int(np.count_nonzero(ocean_px)) >= 15000:
        br = b - r
        w_dusk = (ocean_px & (vv >= 30.0) & (vv <= 125.0)).astype(np.float32)
        if int(np.count_nonzero(w_dusk)) < 2000:
            w_dusk = ocean_px.astype(np.float32)
        bg_s_d = _masked_local_mean(ss, w_dusk, sigma=30.0)
        bg_br_d = _masked_local_mean(br, w_dusk, sigma=30.0)
        s_boost = ss - bg_s_d
        br_boost = br - bg_br_d
        dusk_v_cap = max(105.0, min(160.0, ocean_v_med + 12.0))

        search_dusk = (dist_from_shore >= 10.0) & (hud == 0)
        search_dusk[:95, :] = False
        if max_y < h:
            search_dusk[max_y:, :] = False
        dusk_cool_px = (
            search_dusk
            & (hh >= 97.0)
            & (hh <= 118.0)
            & (ss >= 58.0)
            & (vv >= 40.0)
            & (vv <= dusk_v_cap)
            & (s_boost >= 16.0 * s_dusk)
            & (br_boost >= 7.0 * s_dusk)
            & ((b - g) >= 11.0)
        )
        dusk_dark_px = (
            search_dusk
            & (ocean_r_med >= 0.68)
            & (v_drop >= 10.0 * s_dusk)
            & ((br_boost >= 10.0 * s_dusk) | (v_drop >= 16.0 * s_dusk))
            & (vv >= 30.0)
            & (vv <= 95.0)
            & ((r - b) <= 18.0)
        )
        dusk_px = (dusk_cool_px | dusk_dark_px).astype(np.uint8) * 255
        dusk_px = cv2.morphologyEx(
            dusk_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        if int(np.count_nonzero(dusk_px)) >= 75:
            dusk_grouped = cv2.dilate(
                dusk_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
            )
            dk_num, dk_labels, dk_stats, _ = cv2.connectedComponentsWithStats(dusk_grouped)
            for lbl in range(1, dk_num):
                x, y, bw, bh, _ = dk_stats[lbl]
                if max(bw, bh) > 200:
                    continue
                sub_raw = (dusk_px[y : y + bh, x : x + bw] > 0) & (
                    dk_labels[y : y + bh, x : x + bw] == lbl
                )
                raw_px = int(np.sum(sub_raw))
                if raw_px < 75 or raw_px > 4500:
                    continue
                ys, xs = np.nonzero(sub_raw)
                cx = x + float(np.mean(xs))
                cy = y + float(np.mean(ys))
                peak_s = float(np.percentile(s_boost[y + ys, x + xs], 90))
                peak_br = float(np.percentile(br_boost[y + ys, x + xs], 90))
                peak_dv = float(np.percentile(v_drop[y + ys, x + xs], 90))
                if not (
                    (peak_s >= 24.0 * s_dusk and peak_br >= 10.0 * s_dusk)
                    or (ocean_r_med >= 0.90 and peak_br >= 14.0 * s_dusk and peak_dv >= 12.0 * s_dusk)
                    or (ocean_r_med >= 0.68 and peak_dv >= 18.0 * s_dusk)
                ):
                    continue
                pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
                rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
                rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
                oc_ring_mask = ocean[rys, rxs] > 0
                if float(np.mean(oc_ring_mask)) < 0.70:
                    continue
                body_s = float(np.median(ss[y + ys, x + xs]))
                body_br = float(np.median(br[y + ys, x + xs]))
                body_v = float(np.median(vv[y + ys, x + xs]))
                ring_s_p75 = float(np.percentile(ss[rys[oc_ring_mask], rxs[oc_ring_mask]], 75))
                ring_br_p75 = float(np.percentile(br[rys[oc_ring_mask], rxs[oc_ring_mask]], 75))
                ring_v_p25 = float(np.percentile(vv[rys[oc_ring_mask], rxs[oc_ring_mask]], 25))
                ok_cool = (body_s - ring_s_p75) >= 14.0 * s_dusk and (body_br - ring_br_p75) >= 6.0 * s_dusk
                ok_plum = (
                    ocean_r_med >= 0.90
                    and (body_br - ring_br_p75) >= 10.0 * s_dusk
                    and (ring_v_p25 - body_v) >= 8.0 * s_dusk
                )
                ok_slate_dark = ocean_r_med >= 0.68 and (
                    ((ring_v_p25 - body_v) >= 15.0 * s_dusk and (body_br - ring_br_p75) >= 2.0)
                    or (ring_v_p25 - body_v) >= 20.0 * s_dusk
                )
                if not (ok_cool or ok_plum or ok_slate_dark):
                    continue
                if any(float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 45.0 for existing in candidates):
                    continue
                dist = float(np.hypot(cx - px0, cy - py0))
                candidates.append(
                    FishShadow(
                        cx=cx,
                        cy=cy,
                        area_px=raw_px,
                        peak_contrast=max(peak_s, peak_br),
                        box=(int(x), int(y), int(bw), int(bh)),
                        dist_to_player=dist,
                        source="dusk_chroma",
                    )
                )

    # Secondary branch D: dark blue-hour / night bright-rim fish & fish schools.
    # In deep dark night or blue-hour ocean (ocean_v_med <= 88, ocean R/B < 0.72), underwater
    # fish lose dark-shadow contrast and instead appear via a crisp pale-cyan/blue Fresnel rim
    # (+6..+42 V above local dark water). Underwater Fresnel rims stay neutral or slightly
    # cyan-shifted (`H - bg_H <= +1.0`) with sharp silhouette gradients (`Sobel grad p90 >= 26`),
    # cleanly separating real fish from purple-indigo moonlight surf foam (`H - bg_H >= +1.8`)
    # and smooth rolling wave swells (`grad p90 < 22`).
    if ocean_v_med <= 88.0 and ocean_r_med < 0.72 and int(np.count_nonzero(ocean_px)) >= 15000:
        if int(np.count_nonzero(w_f)) < int(np.count_nonzero(ocean_px)) // 2:
            w_rim = ocean_px.astype(np.float32)
            bg_v_rim, bg_b_rim, bg_h_rim = _masked_local_means((vv, b, hh), w_rim, sigma=30.0)
        else:
            bg_v_rim = bg_v
            bg_b_rim = _masked_local_mean(b, w_f, sigma=30.0)
            bg_h_rim = bg_h
        v_boost = vv - bg_v_rim
        b_boost = b - bg_b_rim
        h_shift_rim = hh - bg_h_rim
        gx = cv2.Sobel(vv, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(vv, cv2.CV_32F, 0, 1, ksize=3)
        v_grad = np.hypot(gx, gy)
        rim_r_cap = max(0.48, ocean_r_med + 0.08)
        search_rim = (dist_from_shore >= 20.0) & (dist_from_sand >= 46.0) & (hud == 0)
        search_rim[:95, :] = False
        if max_y < h:
            search_rim[max_y:, :] = False
        rim_px = (
            search_rim
            & (v_boost >= 6.0 * s_rim)
            & (b_boost >= 6.0 * s_rim)
            & (v_boost <= 42.0)
            & (vv <= 124.0)
            & (h_shift_rim <= 1.2)
            & (h_shift_rim >= -4.5)
            & (hh >= 95.0)
            & (hh <= 112.0)
            & (ss >= 95.0)
            & (ss <= 215.0)
            & ((b - g) >= 8.0)
            & (r_ratio <= rim_r_cap)
        ).astype(np.uint8) * 255
        rim_px = cv2.morphologyEx(
            rim_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        if int(np.count_nonzero(rim_px)) >= 45:
            rim_grouped = cv2.dilate(
                rim_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
            )
            rm_num, rm_labels, rm_stats, _ = cv2.connectedComponentsWithStats(rim_grouped)
            for lbl in range(1, rm_num):
                x, y, bw, bh, _ = rm_stats[lbl]
                if max(bw, bh) > 190:
                    continue
                sub_raw = (rim_px[y : y + bh, x : x + bw] > 0) & (
                    rm_labels[y : y + bh, x : x + bw] == lbl
                )
                raw_px = int(np.sum(sub_raw))
                if raw_px < 45 or raw_px > 3800:
                    continue
                ys, xs = np.nonzero(sub_raw)
                span_x = float(xs.max() - xs.min() + 1)
                span_y = float(ys.max() - ys.min() + 1)
                aspect = max(span_x, span_y) / max(min(span_x, span_y), 1.0)
                if aspect > 4.0:
                    continue
                cx = x + float(np.mean(xs))
                cy = y + float(np.mean(ys))
                if cx < 40.0 or cx > w - 40.0:
                    continue
                peak_dv = float(np.percentile(v_boost[y + ys, x + xs], 90))
                peak_db = float(np.percentile(b_boost[y + ys, x + xs], 90))
                if peak_dv < 10.0 * s_rim or peak_db < 10.0 * s_rim:
                    continue
                # Keep gradient floor strictly above smooth wave swells (< 22) even when loosened;
                # sparse thin wave-ripple streaks (< 6% fill inside the dilated box) also lack the
                # crisp Fresnel silhouette edge (>= 56) of a thin-rim underwater fish.
                grad_p90 = float(np.percentile(v_grad[y + ys, x + xs], 90))
                if grad_p90 < 26.0 * max(0.86, s_rim):
                    continue
                if (raw_px / max(float(bw * bh), 1.0)) < 0.06 and grad_p90 < 56.0:
                    continue
                # Underwater fish Fresnel rims shift cyan/neutral (H - bg_H <= +0.05), whereas
                # moonlight-lit surface wave lace & swells reflect indigo sky (H - bg_H >= +0.07).
                if float(np.median(h_shift_rim[y + ys, x + xs])) > 0.05:
                    continue
                if float(np.median(ss[y + ys, x + xs])) < 105.0:
                    continue
                # Reject smooth diffuse swells and tiny bobber/ripple specks on brighter moonlit
                # night water (ocean_v_med >= 70) that lack the area, deep-indigo hue, and crisp
                # high-pass rim contrast of an underwater fish silhouette.
                if ocean_v_med >= 70.0:
                    if ocean_v_med > 72.0 and raw_px < 110:
                        continue
                    sub_vg_box = v_grad[y : y + bh, x : x + bw]
                    if float(np.percentile(sub_vg_box, 95)) < 35.0 * s_rim:
                        continue
                    py0_b, py1_b = max(0, y - 8), min(h, y + bh + 8)
                    px0_b, px1_b = max(0, x - 8), min(w, x + bw + 8)
                    v_blur = cv2.GaussianBlur(vv[py0_b:py1_b, px0_b:px1_b], (0, 0), 3.0)
                    v_hp = vv[y : y + bh, x : x + bw] - v_blur[y - py0_b : y - py0_b + bh, x - px0_b : x - px0_b + bw]
                    if float(np.percentile(v_hp, 98)) < 7.0 * s_rim:
                        continue
                pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
                rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
                rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
                oc_ring_mask = ocean[rys, rxs] > 0
                if float(np.mean(oc_ring_mask)) < 0.80:
                    continue
                ring_v = vv[rys[oc_ring_mask], rxs[oc_ring_mask]]
                ring_v_p75 = float(np.percentile(ring_v, 75))
                body_v_p90 = float(np.percentile(vv[y + ys, x + xs], 90))
                body_v_p50 = float(np.percentile(vv[y + ys, x + xs], 50))
                if ring_v_p75 > ocean_v_med + 16.0:
                    continue
                if (body_v_p90 - ring_v_p75) < 8.5 * s_rim or (body_v_p50 - float(np.median(ring_v))) < 4.5 * s_rim:
                    continue
                if any(float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 45.0 for existing in candidates):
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
                        source="night_rim",
                    )
                )

    # Prefer closer, well-positioned targets within castable range.
    candidates.sort(key=lambda c: c.dist_to_player - min(c.area_px, 1800) * 0.04)
    return candidates
