"""Coastal fishing ocean mask."""

from __future__ import annotations

import cv2
import numpy as np

from obsyc.agent.img_types import Frame, MaskBool
from obsyc.agent.coastal_ai import get_coastal_segmenter
from obsyc.agent.time_budget import timed_fn

from .models import coastal_reference_frame
from .adaptive_tracker import CoastalAdaptiveTracker


def build_hud_mask(h: int, w: int) -> Frame:
    """Mask static HUD corners in 1280x720 (Esc/top bar, quest tracker, Q/C/Enter, Z/Tab)."""
    hud = np.zeros((h, w), dtype=np.uint8)
    hud[:90, :] = 255
    # Left-top quest tracker (title + multi-line yellow objectives & counters + 'V 切换追踪' hint).
    hud[:272, :420] = 255
    hud[272:318, :245] = 255
    hud[615:, :215] = 255
    hud[520:, 960:] = 255
    return hud


def _cast_hud_mask(h: int, w: int) -> Frame:
    """Mask the opaque controls without cutting into water beside them."""
    hud = np.zeros((h, w), dtype=np.uint8)
    hud[:90, :] = 255
    hud[633:, :192] = 255  # Q / C / Enter
    hud[515:, 1150:] = 255  # Tab / equipped tool and actions
    return hud


def _fish_hud_mask(bgr: Frame) -> Frame:
    hud = _cast_hud_mask(*bgr.shape[:2])
    quest = bgr[90:318, :420]
    if quest.size:
        # The tracker is drawn over the scene. Mask its warm glyphs and their outlines.
        hsv = cv2.cvtColor(quest, cv2.COLOR_BGR2HSV)
        glyphs = cv2.inRange(hsv, np.array((13, 30, 155), dtype=np.uint8), np.array((45, 255, 255), dtype=np.uint8))
        glyphs[182:, 245:] = 0
        hud[90:318, :420] = cv2.dilate(glyphs, np.ones((5, 7), dtype=np.uint8))
    return hud


def whiteness_highpass(hsv: Frame) -> Frame:
    """Extract sharp white outlines invariant to cyan surf waves and deep-water gradients."""
    v = hsv[:, :, 2].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    wmap = np.clip(v - 0.45 * s, 0.0, 255.0)
    h, w = wmap.shape[:2]
    # 0.5x downsampled Gaussian blur for sigma=5.0 matches full-res to <1 gray level at ~4x speed.
    small = cv2.resize(wmap, (max(8, w // 2), max(8, h // 2)), interpolation=cv2.INTER_AREA)
    bg_small = cv2.GaussianBlur(small, (0, 0), sigmaX=2.5, sigmaY=2.5)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(wmap - bg, 0.0, 255.0).astype(np.uint8)


def _fast_morph_close(mask: Frame, ksize: int) -> Frame:
    """Run large elliptical MORPH_CLOSE at 0.5x resolution (~8x faster than full 720p)."""
    h, w = mask.shape[:2]
    if h < 120 or w < 120 or ksize < 15:
        return cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)),
        )
    hk = max(3, (ksize // 2) | 1)
    small = cv2.resize(mask, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    closed = cv2.morphologyEx(
        small,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (hk, hk)),
    )
    return cv2.resize(closed, (w, h), interpolation=cv2.INTER_NEAREST)


def _segment_open_ocean_static(
    b: Frame,
    g: Frame,
    r: Frame,
    hh: Frame,
    ss: Frame,
    vv: Frame,
    r_ratio: Frame,
    fh: int,
    fw: int,
) -> Frame:
    """Static multi-tier coastal ocean segmentation (strict / muted / dusk / bright-dusk / plum)."""
    def _extract_ocean(seed_mask: MaskBool, s_min: int, r_cap: float) -> Frame:
        bg = b - g
        seed_vs = vv[seed_mask]
        seed_bgs = bg[seed_mask]
        if seed_vs.size >= 3000:
            med_v = float(np.median(seed_vs))
            med_bg = float(np.median(seed_bgs))
            v_floor = max(32.0, min(95.0, med_v * 0.65))
            # Reject glowing bioluminescent/electric-blue breaking surf crests that are
            # simultaneously much brighter and far more blue-excessive than calm deep ocean.
            glow_surf = (
                (hh >= 95)
                & (hh <= 118)
                & (ss >= 140)
                & (vv >= med_v + 38.0)
                & (bg >= med_bg + 16.0)
            )
        else:
            v_floor = 48.0
            glow_surf = np.zeros((fh, fw), dtype=bool)

        if int(np.count_nonzero(glow_surf)) >= 400:
            # Strip tiny 2-6px floating fireflies/starlight dots and isolated bright-rim fish
            # highlights before dilating real glowing surf ribbons (large continuous bands).
            surf_clean = cv2.morphologyEx(
                glow_surf.astype(np.uint8) * 255,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            )
            n_sf, lbl_sf, st_sf, _ = cv2.connectedComponentsWithStats(surf_clean)
            surf_bands = np.zeros_like(surf_clean)
            for s_lbl in range(1, n_sf):
                if st_sf[s_lbl, cv2.CC_STAT_AREA] >= 250:
                    surf_bands[lbl_sf == s_lbl] = 255
            if np.any(surf_bands):
                surf_u8 = cv2.dilate(
                    surf_bands,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
                )
                not_surf = surf_u8 == 0
            else:
                not_surf = np.ones((fh, fw), dtype=bool)
        else:
            not_surf = np.ones((fh, fw), dtype=bool)

        core = (
            (hh >= 92)
            & (hh <= 122)
            & (ss >= s_min)
            & (vv >= v_floor)
            & (r_ratio <= r_cap)
            & (bg >= 10.0)
            & not_surf
        ).astype(np.uint8) * 255

        core = cv2.morphologyEx(
            core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        )

        num, labels, stats, _ = cv2.connectedComponentsWithStats(core)
        ocean = np.zeros_like(core)
        for lbl in range(1, num):
            if stats[lbl, cv2.CC_STAT_AREA] >= 8000:
                ocean[labels == lbl] = 255

        if not np.any(ocean):
            return ocean

        ocean = _fast_morph_close(ocean, 31)
        # Never let MORPH_CLOSE bridge back across glowing surf foam ribbons.
        ocean[~not_surf] = 0

        # Fill enclosed interior holes (fish shadows, reticles, small wave foam / moon spots),
        # but never swallow dark lacy pockets enclosed by glowing surf bands.
        inv = cv2.bitwise_not(ocean)
        num_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(inv)
        for lbl in range(1, num_h):
            if st_h[lbl, cv2.CC_STAT_AREA] <= 28000:
                x, y, bw, bh, _ = st_h[lbl]
                if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                    if float(np.mean(~not_surf[lbl_h == lbl])) < 0.25:
                        ocean[lbl_h == lbl] = 255

        # Reject moonlit teal-blue inland grass (H ~ 94, B-G ~ 11..18, S ~ 198..223 reflecting
        # ambient moonlight red, textured grass blades) under cool night ambient lighting (no
        # sunlit warm sand or sunlit green grass in the surrounding scene), while keeping
        # daytime sunlit turquoise ocean (surrounded by warm golden sand/green grass), genuine
        # deep-blue night ocean (H >= 98, B-G >= 24), and shallow underwater night seagrass
        # (water absorbs red light so S >= 235, R/B <= 0.08).
        num_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(ocean)
        suspicious: list[int] = []
        for c_lbl in range(1, num_c):
            if st_c[c_lbl, cv2.CC_STAT_AREA] < 8000:
                continue
            cm = lbl_c == c_lbl
            if (
                float(np.median(hh[cm])) < 98.0
                and float(np.median(bg[cm])) < 20.0
                and float(np.median(ss[cm])) < 230.0
            ):
                suspicious.append(c_lbl)
        if suspicious:
            hud_m = build_hud_mask(fh, fw)
            non_oc = (ocean == 0) & (hud_m == 0)
            non_oc_n = int(np.count_nonzero(non_oc))
            if non_oc_n >= 120000:
                day_land = non_oc & (
                    ((r > b + 15.0) & (vv >= 70.0)) | ((g > b + 15.0) & (vv >= 70.0))
                )
                if (float(np.count_nonzero(day_land)) / float(non_oc_n)) < 0.25:
                    lap_v = np.abs(cv2.Laplacian(vv, cv2.CV_32F, ksize=3))
                    er_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                    for c_lbl in suspicious:
                        cm_u8 = (lbl_c == c_lbl).astype(np.uint8) * 255
                        er = cv2.erode(cm_u8, er_k) > 0
                        if int(np.count_nonzero(er)) >= 500 and float(np.median(lap_v[er])) >= 2.5:
                            ocean[lbl_c == c_lbl] = 0
        return ocean

    # Clear/sunlit/night ocean has high blue purity (R/B <= 0.24, S >= 165). Under snow,
    # overcast mist, or deep-navy twilight, atmospheric haze lifts open-ocean R/B to
    # ~0.27..0.38; fall back to the adaptive muted-ocean pass whenever the strict pass fails
    # to produce a full open-ocean component (avoiding the case where a small 3k-7k px strip
    # satisfied strict_seed yet got discarded by the 8k component filter).
    strict_seed = (
        (hh >= 93)
        & (hh <= 122)
        & (ss >= 165)
        & (vv >= 32)
        & (r_ratio <= 0.24)
        & ((b - g) >= 14.0)
    )
    ocean = (
        _extract_ocean(strict_seed, 165, 0.24)
        if int(np.count_nonzero(strict_seed)) >= 3000
        else np.zeros((fh, fw), dtype=np.uint8)
    )
    strict_area = int(np.count_nonzero(ocean))
    # Bright sunlit ocean (median V > 125) has R/B <= 0.24 everywhere in deep water;
    # returning early avoids creeping into bright turquoise shallow reefs (R/B ~ 0.25..0.32).
    # In dark night/overcast ocean (median V <= 125), atmospheric horizon haze often lifts
    # outer deep ocean R/B from ~0.23 nearshore to ~0.26..0.32 offshore while nearshore strict
    # water still exceeds 20k px; allow the muted pass to recover the full deep ocean when it
    # expands the ocean area by >= 2x.
    def _extend_sunlit_teal_shelf(base_ocean: Frame) -> Frame:
        """Geodesically extend bright sunlit open ocean (median V >= 150) into adjacent smooth
        turquoise/cyan-teal nearshore water where daytime coastal fish swim, stopping cleanly
        before surf foam, sand, grass, and darker overcast/night seagrass reefs."""
        if int(np.count_nonzero(base_ocean)) < 12000:
            return base_ocean
        if float(np.median(vv[base_ocean > 0])) < 150.0:
            return base_ocean
        white_foam = ((ss <= 52.0) & (vv >= 168.0)).astype(np.uint8) * 255
        white_foam = cv2.morphologyEx(
            white_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        not_foam = white_foam == 0
        rg_ratio = r / np.maximum(g, 1.0)
        shelf = (
            (hh >= 78.0)
            & (hh <= 97.0)
            & (ss >= 145.0)
            & (vv >= 118.0)
            & (vv <= 235.0)
            & (r_ratio <= 0.42)
            & (rg_ratio <= 0.37)
            & ((b - g) >= -32.0)
            & ((b - g) <= 22.0)
            & not_foam
        ).astype(np.uint8) * 255
        shelf = cv2.morphologyEx(
            shelf, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        if int(np.count_nonzero(shelf)) < 4000:
            return base_ocean
        merged = _fast_morph_close(cv2.bitwise_or(base_ocean, shelf), 21)
        merged[~not_foam] = 0
        merged_anchor = cv2.bitwise_or(base_ocean, merged)
        num_s, lbl_s, _, _ = cv2.connectedComponentsWithStats(merged_anchor)
        ext = np.zeros_like(base_ocean)
        for s_lbl in range(1, num_s):
            cm = lbl_s == s_lbl
            if np.any(base_ocean[cm] > 0):
                ext[cm] = 255
        added = (ext > 0) & (base_ocean == 0)
        if int(np.count_nonzero(added)) < 4000:
            return base_ocean
        vv_f = vv.astype(np.float32)
        vv_hf_s = np.abs(vv_f - cv2.GaussianBlur(vv_f, (0, 0), 2.0))
        if float(np.median(vv_hf_s[added])) > 1.45 or float(np.median(vv_f[added])) < 128.0:
            return base_ocean
        inv_s = cv2.bitwise_not(ext)
        nh_s, lh_s, sh_s, _ = cv2.connectedComponentsWithStats(inv_s)
        for h_lbl in range(1, nh_s):
            if sh_s[h_lbl, cv2.CC_STAT_AREA] <= 28000:
                x, y, bw, bh, _ = sh_s[h_lbl]
                if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                    if float(np.mean(~not_foam[lh_s == h_lbl])) < 0.30:
                        ext[lh_s == h_lbl] = 255
        return ext

    strict_med_v = float(np.median(vv[strict_seed])) if strict_area >= 20000 else 0.0
    if strict_area >= 20000 and strict_med_v > 125.0:
        return _extend_sunlit_teal_shelf(ocean)

    muted_seed = (
        (hh >= 93)
        & (hh <= 122)
        & (ss >= 140)
        & (vv >= 32)
        & (r_ratio <= 0.42)
        & ((b - g) >= 14.0)
    )
    muted_seed_count = int(np.count_nonzero(muted_seed))
    if muted_seed_count >= max(3000, int(strict_area * 1.6)):
        s_min = max(135, int(np.percentile(ss[muted_seed], 10)) - 10)
        r_cap = min(0.44, float(np.median(r_ratio[muted_seed])) + 0.09)
        muted_ocean = _extract_ocean(muted_seed, s_min, r_cap)
        if int(np.count_nonzero(muted_ocean)) >= max(20000, strict_area * 2):
            return _extend_sunlit_teal_shelf(muted_ocean)
        if strict_area == 0:
            return _extend_sunlit_teal_shelf(muted_ocean)

    # When a dark night/overcast ocean already covers >= 50% of visible water in strict_seed,
    # muted_ocean cannot reach 2x area even if 25-45% of the offshore deep-navy ocean is sliced
    # off by horizon haze (R/B ~ 0.24..0.34). Recover connected dark deep-navy water
    # (V <= strict_med_v + 10) without pulling in brighter nearshore surf/shallow shelves.
    if strict_area >= 20000 and strict_med_v <= 125.0:
        dark_haze_ext = (
            (ocean == 0)
            & (hh >= 100)
            & (hh <= 122)
            & (ss >= 165)
            & (vv >= 32)
            & (vv <= min(105.0, strict_med_v + 10.0))
            & (r_ratio <= 0.34)
            & ((b - g) >= 20.0)
        )
        if int(np.count_nonzero(dark_haze_ext)) >= 25000:
            merged_seed = strict_seed | dark_haze_ext
            r_cap_dh = min(0.36, max(0.30, float(np.median(r_ratio[merged_seed])) + 0.08))
            dh_ocean = _extract_ocean(merged_seed, 165, r_cap_dh)
            if int(np.count_nonzero(dh_ocean)) >= max(strict_area + 25000, int(strict_area * 1.25)):
                return dh_ocean

    # Sunset/dusk fallback: warm magenta/amber sky reflection lifts ocean R/B to 0.60..1.15
    # and drops saturation to 18..110 while deep water remains cool-slate relative to green
    # (B - G >= 4, H >= 95, V in [30, 108]), cleanly separated from red sunset sand (R >> B,
    # B < G), green shallow reef/grass (G >= B), and bright pink/white sunset surf foam.
    if strict_area < 20000:
        dusk_core = (
            (hh >= 95)
            & (ss >= 14)
            & (ss <= 155)
            & (vv >= 30.0)
            & (vv <= 108.0)
            & ((b - g) >= 4.0)
            & ((r - b) <= 18.0)
        ).astype(np.uint8) * 255
        dusk_foam = ((vv >= 106.0) & (ss <= 135) & ((b - g) >= 0.0)).astype(np.uint8) * 255
        # Remove tiny 2-4px floating firefly/petal specks before dilating real surf foam bands.
        dusk_foam = cv2.morphologyEx(
            dusk_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        if int(np.count_nonzero(dusk_foam)) >= 200:
            dusk_foam = cv2.dilate(
                dusk_foam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            )
            dusk_core[dusk_foam > 0] = 0
        dusk_core = cv2.morphologyEx(
            dusk_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        num_d, lbl_d, st_d, _ = cv2.connectedComponentsWithStats(dusk_core)
        dusk_ocean = np.zeros_like(dusk_core)
        for lbl in range(1, num_d):
            if st_d[lbl, cv2.CC_STAT_AREA] >= 12000:
                cm = lbl_d == lbl
                # True sunset/dusk water stays distinctly cooler than neutral night sand
                # (median B - G >= 7.5 vs ~6.0 on dark moonlit sand beaches).
                if float(np.median((b - g)[cm])) >= 7.5:
                    dusk_ocean[cm] = 255
        if int(np.count_nonzero(dusk_ocean)) >= max(20000, strict_area * 2):
            dusk_ocean = cv2.morphologyEx(
                dusk_ocean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            )
            dusk_ocean[dusk_foam > 0] = 0
            inv_d = cv2.bitwise_not(dusk_ocean)
            nh_d, lh_d, sh_d, _ = cv2.connectedComponentsWithStats(inv_d)
            for lbl in range(1, nh_d):
                if sh_d[lbl, cv2.CC_STAT_AREA] <= 20000:
                    x, y, bw, bh, _ = sh_d[lbl]
                    if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                        if float(np.mean(dusk_foam[lh_d == lbl] > 0)) < 0.25:
                            dusk_ocean[lh_d == lbl] = 255
            return dusk_ocean

        # Brighter cool-slate sunset ocean fallback (V up to 128, edge-touching large water body).
        bright_dusk_core = (
            (hh >= 95)
            & (ss >= 14)
            & (ss <= 155)
            & (vv >= 30.0)
            & (vv <= 128.0)
            & ((b - g) >= 4.0)
            & ((r - b) <= 18.0)
        ).astype(np.uint8) * 255
        bright_foam = ((vv >= 132.0) & (ss <= 125) & ((b - g) >= -4.0)).astype(np.uint8) * 255
        bright_foam = cv2.morphologyEx(
            bright_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        if int(np.count_nonzero(bright_foam)) >= 200:
            bright_foam = cv2.dilate(
                bright_foam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            )
            bright_dusk_core[bright_foam > 0] = 0
        bright_dusk_core = cv2.morphologyEx(
            bright_dusk_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        num_bd, lbl_bd, st_bd, _ = cv2.connectedComponentsWithStats(bright_dusk_core)
        bright_dusk_ocean = np.zeros_like(bright_dusk_core)
        for lbl in range(1, num_bd):
            x, y, bw, bh, area = st_bd[lbl]
            if area >= 20000 and (x <= 4 or y <= 4 or x + bw >= fw - 4 or y + bh >= fh - 4):
                cm = lbl_bd == lbl
                if float(np.median((b - g)[cm])) >= 7.5:
                    bright_dusk_ocean[cm] = 255
        if int(np.count_nonzero(bright_dusk_ocean)) >= max(25000, strict_area * 2):
            bright_dusk_ocean = cv2.morphologyEx(
                bright_dusk_ocean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            )
            bright_dusk_ocean[bright_foam > 0] = 0
            return bright_dusk_ocean

        # Peak crimson/plum sunset reflection fallback: intense warm sky reflection turns
        # calm deep ocean into muted low-saturation plum/mauve (S in [18, 105], V in [40, 122],
        # |B - G| <= 10, R - B in [-5, 38], R - G in [8, 35], low spatial variance), staying
        # separated from saturated red sunset sand (S >= 120, R - B >= 50), green grass (G > R),
        # and beige inland plazas (G - B >= 15).
        plum_core = (
            (ss >= 18)
            & (ss <= 105)
            & (vv >= 40.0)
            & (vv <= 122.0)
            & ((g - b) <= 10.0)
            & ((b - g) >= -10.0)
            & ((r - b) >= -5.0)
            & ((r - b) <= 38.0)
            & ((r - g) >= 8.0)
            & ((r - g) <= 35.0)
        ).astype(np.uint8) * 255
        plum_foam = ((vv >= 125.0) & (ss <= 120)).astype(np.uint8) * 255
        plum_foam = cv2.morphologyEx(
            plum_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        if int(np.count_nonzero(plum_foam)) >= 200:
            plum_foam = cv2.dilate(
                plum_foam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            )
            plum_core[plum_foam > 0] = 0
        plum_core = cv2.morphologyEx(
            plum_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        num_p, lbl_p, st_p, _ = cv2.connectedComponentsWithStats(plum_core)
        plum_ocean = np.zeros_like(plum_core)
        for lbl in range(1, num_p):
            x, y, bw, bh, area = st_p[lbl]
            if area >= 25000 and (x <= 4 or y <= 4 or x + bw >= fw - 4 or y + bh >= fh - 4):
                sub_mask = lbl_p == lbl
                if float(np.std(vv[sub_mask])) <= 22.0:
                    plum_ocean[sub_mask] = 255
        if int(np.count_nonzero(plum_ocean)) >= max(30000, strict_area * 2):
            plum_ocean = cv2.morphologyEx(
                plum_ocean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            )
            plum_ocean[plum_foam > 0] = 0
            inv_p = cv2.bitwise_not(plum_ocean)
            nh_p, lh_p, sh_p, _ = cv2.connectedComponentsWithStats(inv_p)
            for lbl in range(1, nh_p):
                if sh_p[lbl, cv2.CC_STAT_AREA] <= 20000:
                    x, y, bw, bh, _ = sh_p[lbl]
                    if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                        if float(np.mean(plum_foam[lh_p == lbl] > 0)) < 0.25:
                            plum_ocean[lh_p == lbl] = 255
            return plum_ocean

        # Sunlit morning / shallow tropical-teal coastal ocean fallback: under dawn or
        # tropical coastal lighting, open ocean shifts from deep royal blue (B - G >= 10)
        # into bright turquoise/emerald-teal (H in [78, 96], S >= 140, B - G in [-36, +16])
        # while remaining strongly red-absorbed (R/B <= 0.46, R/G <= 0.43), optically smooth,
        # and bordered by sunlit beach sand and white breaking surf foam — separating true
        # tropical beaches from textured moonlit grass, sunlit lawns, and inland town plazas.
        teal_seed = (
            (hh >= 75.0)
            & (hh <= 96.0)
            & (ss >= 140.0)
            & (vv >= 85.0)
            & (vv <= 235.0)
            & (r_ratio <= 0.48)
            & ((r / np.maximum(g, 1.0)) <= 0.43)
            & ((b - g) >= -38.0)
            & ((b - g) <= 18.0)
        ).astype(np.uint8) * 255
        teal_seed = cv2.morphologyEx(
            teal_seed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        )
        num_t, lbl_t, st_t, _ = cv2.connectedComponentsWithStats(teal_seed)
        if num_t > 1:
            teal_ocean = np.zeros_like(teal_seed)
            vv_hf: Frame | None = None
            beach_masks: tuple[MaskBool, MaskBool, Frame] | None = None
            for lbl in range(1, num_t):
                if st_t[lbl, cv2.CC_STAT_AREA] < 18000:
                    continue
                cm = lbl_t == lbl
                cm_v = vv[cm]
                med_v = float(np.median(cm_v))
                p90_v = float(np.percentile(cm_v, 90))
                if med_v < 100.0 or p90_v < 110.0:
                    continue
                if vv_hf is None:
                    vv_f_t = vv.astype(np.float32)
                    vv_hf = np.abs(vv_f_t - cv2.GaussianBlur(vv_f_t, (0, 0), 2.0))
                med_hf = float(np.median(vv_hf[cm]))
                if beach_masks is None:
                    beach_masks = (
                        (hh >= 6.0) & (hh <= 35.0) & (vv >= 55.0) & ((r - b) >= 15.0),
                        (ss <= 55.0) & (vv >= 160.0),
                        build_hud_mask(fh, fw),
                    )
                wet_sand_all, white_foam_all, hud_t = beach_masks
                cm_u8 = cm.astype(np.uint8) * 255
                border_raw = (
                    cv2.dilate(cm_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
                ) & (~cm)
                if not np.any(border_raw):
                    continue
                if med_v < 120.0 or p90_v < 134.0:
                    # Lower-luminance warm-morning teal beach requires genuine non-HUD beach sand
                    # and breaking surf foam directly along its border so shaded inland meadows
                    # near corner HUD buttons can never pass.
                    border_clean = border_raw & (hud_t == 0)
                    if int(np.count_nonzero(border_clean)) < 400:
                        continue
                    sand_r = float(np.mean(wet_sand_all[border_clean]))
                    foam_r = float(np.mean(white_foam_all[border_clean]))
                    if sand_r < 0.09 or foam_r < 0.08 or med_hf > 0.70:
                        continue
                else:
                    sand_r = float(np.mean(wet_sand_all[border_raw]))
                    foam_r = float(np.mean(white_foam_all[border_raw]))
                    if sand_r < 0.06 or foam_r < 0.04:
                        continue
                    hf_cap = 1.05 if (sand_r >= 0.12 and foam_r >= 0.08) else 0.78
                    if med_hf > hf_cap:
                        continue
                teal_ocean[cm] = 255
            if int(np.count_nonzero(teal_ocean)) >= 18000:
                teal_ocean = _fast_morph_close(teal_ocean, 31)
                inv_t = cv2.bitwise_not(teal_ocean)
                nh_t, lh_t, sh_t, _ = cv2.connectedComponentsWithStats(inv_t)
                for lbl in range(1, nh_t):
                    if sh_t[lbl, cv2.CC_STAT_AREA] <= 28000:
                        x, y, bw, bh, _ = sh_t[lbl]
                        if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                            teal_ocean[lh_t == lbl] = 255
                return teal_ocean
    return _extend_sunlit_teal_shelf(ocean)


def _extract_ema_tracked_ocean(
    b: Frame,
    g: Frame,
    r: Frame,
    hh: Frame,
    ss: Frame,
    vv: Frame,
    tracker: CoastalAdaptiveTracker,
    *,
    min_area: int = 22000,
) -> Frame | None:
    """Continuity fallback using the session's confirmed ocean EMA during lighting transitions.

    Never overrides successful static tiers; enforces hard anti-surf/anti-sand/anti-grass/
    anti-plaza guardrails, edge-touching large-body calm uniformity, and a bounded anchor
    drift envelope so EMA tracking can bridge dusk/midnight gaps without drifting onto land.
    """
    if not tracker.ocean_ready:
        return None
    ocean = tracker._ocean
    fh, fw = b.shape[:2]
    vf = vv.astype(np.float32)
    bg = b - g
    rb = r - b

    # Hard anti-surf & anti-land physical guardrails (never relaxed by EMA).
    glow_surf = (
        (hh >= 95)
        & (hh <= 118)
        & (ss >= 140)
        & (vf >= ocean.ema_v + 38.0)
        & (bg >= ocean.ema_bg + 16.0)
    )
    bright_foam = (vf >= max(ocean.ema_v + 34.0, 118.0)) & (ss <= 135)
    foam_u8 = (glow_surf | bright_foam).astype(np.uint8) * 255
    foam_u8 = cv2.morphologyEx(
        foam_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    if int(np.count_nonzero(foam_u8)) >= 200:
        foam_u8 = cv2.dilate(
            foam_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        )
        not_foam = foam_u8 == 0
    else:
        not_foam = np.ones((fh, fw), dtype=bool)

    not_red_sand = ~((ss >= 115) & (rb >= 40.0))
    not_green_land = (g - b) < 12.0
    not_beige_plaza = ~(((g - b) >= 10.0) & ((r - g) >= 8.0))

    tol_b = max(22.0, min(36.0, 3.2 * ocean.ema_b_std))
    tol_g = max(22.0, min(36.0, 3.2 * ocean.ema_g_std))
    tol_r = max(22.0, min(36.0, 3.2 * ocean.ema_r_std))
    tol_bg = max(16.0, min(28.0, 2.8 * ocean.ema_bg_std))
    tol_rb = max(24.0, min(36.0, 3.0 * ocean.ema_rb_std))

    ema_core = (
        (np.abs(b - ocean.ema_b) <= tol_b)
        & (np.abs(g - ocean.ema_g) <= tol_g)
        & (np.abs(r - ocean.ema_r) <= tol_r)
        & (np.abs(bg - ocean.ema_bg) <= tol_bg)
        & (np.abs(rb - ocean.ema_rb) <= tol_rb)
        & (vf >= max(14.0, ocean.ema_v - 30.0))
        & (vf <= min(235.0, ocean.ema_v + 30.0))
        & not_foam
        & not_red_sand
        & not_green_land
        & not_beige_plaza
    ).astype(np.uint8) * 255

    ema_core = cv2.morphologyEx(
        ema_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    num_e, lbl_e, st_e, _ = cv2.connectedComponentsWithStats(ema_core)
    ema_ocean = np.zeros_like(ema_core)
    lap_vf: Frame | None = None
    for lbl in range(1, num_e):
        x, y, bw, bh, area = st_e[lbl]
        if area >= 22000 and (x <= 4 or y <= 4 or x + bw >= fw - 4 or y + bh >= fh - 4):
            sub_mask = lbl_e == lbl
            if float(np.std(vf[sub_mask])) <= 24.0 and float(np.std(bg[sub_mask])) <= 18.0:
                # Reject high-frequency tufted night grass blades under tree/cliff shadows
                # (median |Laplacian(V)| ~ 4.0 vs smooth calm twilight/night water <= 2.0).
                if lap_vf is None:
                    lap_vf = np.abs(cv2.Laplacian(vf, cv2.CV_32F, ksize=3))
                if float(np.median(lap_vf[sub_mask])) <= 3.0:
                    ema_ocean[sub_mask] = 255

    if int(np.count_nonzero(ema_ocean)) < min_area:
        return None

    ema_ocean = cv2.morphologyEx(
        ema_ocean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    )
    ema_ocean[~not_foam] = 0
    inv_e = cv2.bitwise_not(ema_ocean)
    nh_e, lh_e, sh_e, _ = cv2.connectedComponentsWithStats(inv_e)
    for lbl in range(1, nh_e):
        if sh_e[lbl, cv2.CC_STAT_AREA] <= 22000:
            x, y, bw, bh, _ = sh_e[lbl]
            if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                if float(np.mean(~not_foam[lh_e == lbl])) < 0.25:
                    ema_ocean[lh_e == lbl] = 255

    mask_s = ema_ocean[::8, ::8] > 0
    if int(np.count_nonzero(mask_s)) < 300:
        return None
    new_b = float(np.median(b[::8, ::8][mask_s]))
    new_g = float(np.median(g[::8, ::8][mask_s]))
    new_r = float(np.median(r[::8, ::8][mask_s]))
    new_v = float(np.median(vf[::8, ::8][mask_s]))
    new_s = float(np.median(ss[::8, ::8][mask_s]))
    new_bg = new_b - new_g
    new_rb = new_r - new_b

    # Enforce bounded drift envelope relative to the last static-confirmed ocean anchor.
    if (
        abs(new_v - ocean.anchor_v) > 45.0
        or abs(new_bg - ocean.anchor_bg) > 28.0
        or abs(new_rb - ocean.anchor_rb) > 45.0
    ):
        return None

    tracker.observe_ema_ocean(new_b, new_g, new_r, new_v, new_s, new_bg, new_rb)
    return ema_ocean


@timed_fn("recognition")
def segment_coastal_scene(
    bgr: Frame,
    *,
    tracker: CoastalAdaptiveTracker,
    use_ai: bool = True,
    horizontal_scale: float = 1.0,
) -> tuple[Frame, Frame | None]:
    """Return `(ocean_mask, pier_mask)` using AI coastal segmentation when available.

    When `CoastalSegmenterAI` is ready and `use_ai=True`, performs a single lightweight
    ONNX forward pass (`~20 ms` CPU) yielding both lighting-invariant open ocean
    (including morning shallow-teal water while rejecting inland grass/snow/plazas)
    and wooden coastal piers/ramps for proactive obstacle bypass. Falls back cleanly
    to legacy OpenCV segmentation when `use_ai=False` or weights are absent.

    Masks are returned in the centred 16:9 reference view when `horizontal_scale < 1`.
    """
    bgr = coastal_reference_frame(bgr, horizontal_scale)
    if use_ai:
        seg_ai = get_coastal_segmenter()
        if seg_ai is not None:
            res = seg_ai.segment(bgr, ocean_thr=0.50, pier_thr=0.50)
            if res is not None:
                tracker.observe_ai_ocean(has_ocean=res.ocean_px >= 15000)
                return res.ocean_mask, res.pier_mask
    return segment_open_ocean(bgr, tracker=tracker, use_ai=False), None


@timed_fn("recognition")
def segment_open_ocean(
    bgr: Frame,
    *,
    tracker: CoastalAdaptiveTracker | None = None,
    use_ai: bool = True,
    horizontal_scale: float = 1.0,
) -> Frame:
    """Return binary uint8 mask (0/255) of deep fish-bearing ocean water across lighting modes.

    Defaults to the bundled ONNX coastal segmentation model (`CoastalSegmenterAI`) when
    available, falling back to multi-tier OpenCV optical rules + cross-frame EMA tracking
    when `use_ai=False` or ONNX weights are unavailable. The mask is in the centred 16:9
    reference view when `horizontal_scale < 1`.
    """
    bgr = coastal_reference_frame(bgr, horizontal_scale)
    if use_ai:
        seg_ai = get_coastal_segmenter()
        if seg_ai is not None:
            res = seg_ai.segment(bgr, ocean_thr=0.50, pier_thr=0.50)
            if res is not None:
                if tracker is not None:
                    tracker.observe_ai_ocean(has_ocean=res.ocean_px >= 15000)
                return res.ocean_mask

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    hh = hsv[:, :, 0]
    ss = hsv[:, :, 1]
    vv = hsv[:, :, 2]

    r_ratio = r / np.maximum(b, 1.0)
    fh, fw = bgr.shape[:2]

    ocean = _segment_open_ocean_static(b, g, r, hh, ss, vv, r_ratio, fh, fw)
    if tracker is None:
        return ocean

    static_area = int(np.count_nonzero(ocean))
    if static_area >= 20000:
        tracker.observe_static_ocean(b, g, r, ss, vv, ocean)
        return ocean

    ema_ocean = _extract_ema_tracked_ocean(
        b, g, r, hh, ss, vv, tracker, min_area=max(22000, static_area * 2)
    )
    if ema_ocean is not None:
        return ema_ocean

    tracker.observe_ocean_lost()
    return ocean
