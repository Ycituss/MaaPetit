"""Device-specific camera and casting calibration for the six-pond task."""

import json
import math
import os
import tempfile
from dataclasses import replace
from statistics import median
from uuid import uuid4

import cv2
import numpy as np

from obsyc.agent import fishing_vision as fv
from obsyc.agent.action import inland_lake_fishing as lake
from obsyc.agent.action.pond_pair import pair_grid as grid_yaw
from obsyc.agent.action.pond_route import (
    BASE_PPD,
    Lost,
    polar,
    shift,
    unwrap,
)
from obsyc.agent.coastal.reticle_detector import detect_runtime_reticle
from obsyc.agent.flick_calibration import (
    FlickCalibration,
    FlickModel,
    Sample,
    plan_z,
)
from obsyc.agent.navigation.line_route import ensure_walk_mode
from obsyc.agent.task_control import TaskStopped

RATE = 0.10
SEED_KEY = ("pond", 1280, 720)
CHECK_PX = 18
SOFT_CHECK_PX = 21
MAX_PROBES = 16


class SampleUnavailable(Lost):
    """A bounded fresh attempt is possible after confirming the same bank again."""


class LightSample(Sample):
    @property
    def quality(self):
        return super().quality * RATE


class StableModel(FlickModel):
    """Slow down normal learning without changing the stock aim or its quality gates."""

    def __init__(self, model, anchor):
        super().__init__(*model.axes)
        self.anchor = anchor

    def commit(self, trial, success):
        before = list(self.axes)
        samples = [
            LightSample(**vars(s)) if s is not None and a.weight >= 2 else s
            for s, a in zip(trial.best, before)
        ]
        reports = super().commit(replace(trial, best=samples), success)
        if self.anchor is None:
            return reports
        for i, (axis, base, detector) in enumerate(
            zip(self.axes, self.anchor.axes, self.detectors)
        ):
            # A deliberate device change belongs in calibration, never promote
            # a transient candidate into the next cast's frozen coefficients.
            detector.candidate = None
            if axis is before[i]:
                continue
            for z in (0.0,) if not i else (-0.25, 0.0, 0.25):
                if abs(base.predict(z)[0] / axis.predict(z)[0] - 1) > 0.03:
                    self.axes[i] = before[i]
                    reports.append("XY"[i] + " 达到六池倍率保护范围，保留上次参数")
                    break
        return reports


def profile_path(key):
    return FlickCalibration(key, prefix="six-device-").path


def profile_key(rt):
    size = getattr(getattr(rt, "frame_viewport", None), "content_size", None)
    if isinstance(size, (tuple, list)) and len(size) == 2:
        return ("pond", int(size[0]), int(size[1]))
    return None


def numeric(value):
    if isinstance(value, (np.floating, np.integer)):
        return float(value)
    return value


def valid_number(value, lo, hi):
    value = numeric(value)
    return type(value) in (int, float) and math.isfinite(value) and lo <= value <= hi


def valid_aim(entry):
    if not isinstance(entry, dict):
        return False
    label = entry.get("id")
    return (
        valid_number(entry.get("x"), 0.30, 3.0)
        and valid_number(entry.get("y"), 0.30, 3.0)
        and isinstance(label, str)
        and len(label) == 12
        and all(c in "0123456789abcdef" for c in label)
    )


def valid_profile(data, key):
    if (
        not isinstance(data, dict)
        or type(data.get("version")) is not int
        or data.get("size") != list(key[1:])
    ):
        return False
    if "ppd" in data and not valid_number(data["ppd"], 1.5, 60.0):
        return False
    if data["version"] == 1:
        return (
            valid_aim(data)
            if any(k in data for k in ("x", "y", "id"))
            else "ppd" in data
        )
    pools = data.get("pools")
    return (
        data["version"] == 2
        and isinstance(pools, dict)
        and all(n in ("1", "2", "3") and valid_aim(v) for n, v in pools.items())
        and ("legacy" not in data or valid_aim(data["legacy"]))
        and bool(pools or "ppd" in data or "legacy" in data)
    )


def upgraded(data, key):
    if data.get("version") == 2:
        return data
    new = {"version": 2, "size": list(key[1:]), "pools": {}}
    if "ppd" in data:
        new["ppd"] = data["ppd"]
    if "id" in data:
        new["legacy"] = {k: data[k] for k in ("x", "y", "id")}
    return new


def load_profile(key):
    if key is None:
        return {}
    try:
        data = json.loads(profile_path(key).read_text("utf8"))
        return upgraded(data, key) if valid_profile(data, key) else {}
    except (OSError, ValueError, RecursionError):
        return {}


def save_profile(key, data):
    if not valid_profile(data, key):
        raise Lost("请检查校准参数与分辨率，数据无效，原文件已保留")
    # OpenCV yields numpy.float64 for real frames; serialize native scalars
    # before checking the exact representation the game will load.
    payload = upgraded(data, key)
    cooked = {"version": 2, "size": [int(key[1]), int(key[2])], "pools": {}}
    if "ppd" in payload:
        cooked["ppd"] = float(payload["ppd"])

    def entry(v):
        return {"x": float(v["x"]), "y": float(v["y"]), "id": v["id"]}

    if "legacy" in payload:
        cooked["legacy"] = entry(payload["legacy"])
    cooked["pools"] = {n: entry(v) for n, v in payload["pools"].items()}
    path = profile_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf8", delete=False
        ) as stream:
            tmp = stream.name
            json.dump(cooked, stream, allow_nan=False, indent=2)
        with open(tmp, encoding="utf8") as stream:
            check = json.load(stream)
        if not valid_profile(check, key) or check != cooked:
            raise Lost("校准文件回读校验失败，原文件已保留")
        os.replace(tmp, path)
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)


def for_pool(profile, number):
    return profile.get("pools", {}).get(str(number), profile.get("legacy", {}))


def apply_profile(route):
    profile = load_profile(profile_key(route.rt))
    route.calibrated_ppd = profile.get("ppd")
    route.ppd = route.calibrated_ppd or BASE_PPD
    route.device_scales = {}
    for number in "123":
        entry = for_pool(profile, number)
        route.device_scales[number] = (entry.get("x", 1.0), entry.get("y", 1.0))
    route.event(
        f"device ppd={route.ppd:.3f} dx90={round(route.ppd * 90)} pools={route.device_scales}"
    )


def open_model(key, number, seed_model):
    profile = for_pool(load_profile(key), number)
    token = profile.get("id", "")
    suffix = f"{token}-" if token else ""
    cache = FlickCalibration(key, prefix=f"six-v16-{suffix}{number}-")
    anchor = seed_model(SEED_KEY if token else key, number)
    if anchor is not None and token:
        # Scale response and perspective moments together, retaining the
        # fitted height dependence, effective sample count and X coupling.
        for axis, scale in zip(anchor.axes, (profile["x"], profile["y"])):
            axis.b /= scale
            axis.bz /= scale
            axis.residual_scale /= scale
            if axis.x_second:
                axis.az /= scale
                axis.azz /= scale**2
                axis.bz /= scale
                axis.x_second /= scale**2
    model = cache.load()
    source = "learned"
    if model is None:
        model = anchor or FlickModel()
        source = ("calibrated" if token else "seed") if anchor else "native"
    return cache, StableModel(model, anchor), source


def partial_red_reticle(img, vertical_scale):
    """Recover a clipped invalid-cast ring from its center and separated arc fragments."""
    from obsyc.agent.coastal.models import CastReticle
    from obsyc.agent.coastal_ai import get_reticle_classifier

    if img.shape[:2] != (720, 1280) or not 0.65 <= vertical_scale <= 1.5:
        return None
    roi = img[86:605, 105:1175]
    hue, sat, val = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV))
    red = (
        ((hue <= 9) | (hue >= 160))
        & (sat >= 88)
        & (val >= 148)
        & (roi[:, :, 2].astype(np.int16) - roi[:, :, 1] > 45)
    ).astype(np.uint8)
    n, _, stats, centers = cv2.connectedComponentsWithStats(red)
    hits = []
    for i in range(1, n):
        _, _, w, h, area = stats[i]
        if not (
            9 <= w <= 26
            and 6 <= h / vertical_scale <= 24
            and 48 <= area / vertical_scale <= 370
        ):
            continue
        x, y = map(round, centers[i])
        if x < 48 or y < 45 or x + 48 >= red.shape[1] or y + 45 >= red.shape[0]:
            continue
        if x < 175 and y < 145:
            continue
        # Use angular coverage rather than connected width. The waterfall
        # can hide an entire half of a dashed ellipse.
        yy, xx = np.nonzero(red[y - 45 : y + 46, x - 48 : x + 49])
        u = (xx - 48) / 32.0
        v = (yy - 45) / (24.0 * vertical_scale)
        radius = np.hypot(u, v)
        arc = (radius >= 0.76) & (radius <= 1.24)
        if (
            arc.sum() < 65
            or ((radius > 0.44) & (radius < 0.70)).sum() > 0.25 * arc.sum()
        ):
            continue
        bins = (np.arctan2(v[arc], u[arc]) * 8 / np.pi + 8).astype(int) % 16
        occupied = np.bincount(bins, minlength=16) >= 3
        if occupied.sum() < 5 or np.ptp(v[arc]) < 1.15 or np.ptp(u[arc]) < 0.65:
            continue
        hits.append((int(occupied.sum()), x + 105, y + 86))
    if not hits:
        return None
    classifier = get_reticle_classifier()
    if classifier is None:
        return None
    for sectors, cx, cy in sorted(hits, reverse=True)[:3]:
        result = classifier.classify(img, cx, cy, vertical_scale=vertical_scale)
        if result is not None and result.label == "red" and result.confidence >= 0.75:
            return CastReticle(
                state="red",
                cx=cx,
                cy=cy,
                score=result.confidence,
                coverage=sectors / 16.0,
                transitions=0,
                inner_bright=0,
            )
    return None


def bank_map(img, ring):
    # Long aligned edges are more reliable than individual corners in
    # animated water. Mask the HUD, avatar and ring after differentiation.
    small = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0.9)
    out = []
    for ix, iy in ((1, 0), (0, 1)):
        edge = cv2.Sobel(gray, cv2.CV_32F, ix, iy)
        edge = cv2.blur(edge, (1, 7) if ix else (9, 1))
        edge = np.sign(edge) * np.clip(np.abs(edge) - 15, 0, 110)
        edge[:25] = 0
        edge[:53, :70] = 0
        edge[137:, :54] = 0
        edge[129:, 266:] = 0
        edge[96:, 94:193] = 0
        edge[167:] = 0
        if ring is not None:
            cv2.circle(edge, (round(ring.cx / 4), round(ring.cy / 4)), 22, (0,), -1)
        out.append(edge)
    return cv2.merge(out)


def bank_fit(src, dst, center, *, scales=(1.0, 0.98, 1.02, 0.96, 1.04, 0.94, 1.06)):
    # A small scale change is normal as the aiming camera follows a cast.
    x, y = center
    best = None
    for scale in scales:
        matrix = cv2.getRotationMatrix2D((x / 4, y / 4), 0, scale)
        obj = cv2.warpAffine(src, matrix, (320, 180))[29:151, 38:282]
        scores = cv2.matchTemplate(dst, obj, cv2.TM_CCORR_NORMED)
        _, peak, _, (u, v) = cv2.minMaxLoc(scores)
        if u in (0, scores.shape[1] - 1) or v in (0, scores.shape[0] - 1):
            continue
        target = dst[v : v + obj.shape[0], u : u + obj.shape[1]]
        both = (obj * target).sum(axis=(0, 1)) / np.sqrt(
            np.maximum(1.0, (obj**2).sum(axis=(0, 1)) * (target**2).sum(axis=(0, 1)))
        )

        def subpixel(left, mid, right):
            d = 2 * mid - left - right
            return 0.5 * (right - left) / d if d > 1e-6 else 0.0

        dx = 4 * (u - 38 + subpixel(*scores[v, u - 1 : u + 2]))
        dy = 4 * (v - 29 + subpixel(*scores[v - 1 : v + 2, u]))
        scores[max(v - 3, 0) : v + 4, max(u - 3, 0) : u + 4] = 0
        margin = peak - float(scores.max())
        if peak < 0.52 or min(both) < 0.39 or margin < 0.075:
            continue
        candidate = (peak, float(min(both)), margin, scale, float(dx), float(dy))
        if best is None or peak > best[0]:
            best = candidate
    return best


def scene_shift(before, after, reticle, current=None, *, info=None):
    """Estimate a camera shift at the ring. Never substitute zero for an unknown shift."""
    if info is None:
        info = {}
    if before.shape != after.shape or before.shape[:2] != (720, 1280):
        info["method"] = "size_mismatch"
        return None
    center = (float(reticle.cx), float(reticle.cy))
    src = bank_map(before, reticle)
    dst = bank_map(after, current)
    forward = bank_fit(src, dst, center)
    reverse = bank_fit(dst, src, center)
    if forward is not None and reverse is not None:
        score, _, _, scale, dx, dy = forward
        back_score, _, _, back_scale, bx, by = reverse
        err = math.hypot(dx * back_scale + bx, dy * back_scale + by)
        info.update(
            method="bank",
            score=round(min(score, back_score), 3),
            reverse_error=round(err, 2),
        )
        if (
            abs(scale * back_scale - 1) <= 0.036
            and err <= 5.5
            and math.hypot(dx, dy) <= 150
        ):
            return (dx - bx / back_scale) * 0.5, (dy - by / back_scale) * 0.5
        if 0.005 <= abs(scale * back_scale - 1) <= 0.036 and 5.5 < err <= 10:
            # A zoom halfway between our scale bins can give two individually
            # strong but inconsistent matches. Retest at reciprocal scales.
            mid = (scale + 1 / back_scale) * 0.5
            f = bank_fit(src, dst, center, scales=(mid,))
            r = bank_fit(dst, src, center, scales=(1 / mid,))
            if f is not None and r is not None:
                refined = math.hypot(f[4] / mid + r[4], f[5] / mid + r[5])
                if (
                    refined <= 2
                    and min(f[0], r[0]) >= min(score, back_score)
                    and math.hypot(f[4] - dx, f[5] - dy) <= 5.5
                    and math.hypot(r[4] - bx, r[5] - by) <= 5.5
                    and math.hypot(f[4], f[5]) <= 150
                ):
                    info.update(
                        method="bank_refined",
                        reverse_error=round(refined, 2),
                        score=round(min(f[0], r[0]), 3),
                    )
                    return (f[4] - r[4] * mid) * 0.5, (f[5] - r[5] * mid) * 0.5
        info["method"] = "bank_disagreement"
        return None
    # On a weak bank, retain the feature tracker with a reverse check.
    direct = feature_shift(before, after, reticle)
    if direct is not None:
        inv = feature_shift(after, before, current if current is not None else reticle)
        if inv is not None and math.hypot(direct[0] + inv[0], direct[1] + inv[1]) <= 5:
            info["method"] = "flow"
            return direct
    info["method"] = "no_alignment"
    return None


def calibration_failure(samples, checks, missing_bg, rejected, rebased):
    """Describe only a measurement that actually reached the validation stage."""
    if samples < 4:
        if missing_bg and missing_bg >= max(rejected, rebased):
            return f"背景位移未能可靠匹配 {missing_bg} 次，有效抛竿样本 {samples}/4，未保存"
        return f"有效抛竿样本不足 {samples}/4，位移无效 {rejected} 次，重新定位 {rebased} 次，未保存"
    if not checks:
        return f"已有 {samples} 个拟合样本，未取得有效复核结果，背景匹配失败 {missing_bg} 次，未保存"
    if any(err > CHECK_PX for err in checks):
        return f"未取得两次合格复核，最大误差 {max(checks):.1f} 像素，需一次不超过 {CHECK_PX}、另一次不超过 {SOFT_CHECK_PX} 像素，未保存"
    return f"有效复核 {len(checks)} 次，未连续通过两次有效复核，背景匹配失败 {missing_bg} 次，未保存"


def feature_shift(before, after, reticle):
    """Measure background motion near the aim point, excluding the HUD and ring."""
    a, b = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in (before, after))
    mask = np.zeros_like(a)
    mask[110:590, 140:1140] = 255
    mask[110:242, :320] = 0
    cv2.circle(mask, (int(reticle.cx), int(reticle.cy)), 80, (0,), -1)
    pts = cv2.goodFeaturesToTrack(a, 250, 0.008, 16, mask=mask)
    if pts is None or len(pts) < 10:
        return None
    moved, status, err = cv2.calcOpticalFlowPyrLK(
        a, b, pts, np.empty_like(pts), winSize=(31, 31), maxLevel=4
    )
    if moved is None or status is None or err is None:
        return None
    good = (status.ravel() == 1) & (err.ravel() < 18)
    if good.sum() < 8:
        return None
    src = pts[good, 0]
    dst = moved[good, 0]
    mat, valid = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=3.5)
    if mat is None or valid is None or valid.sum() < max(7, 0.40 * len(src)):
        return None
    support = src[valid.ravel() > 0]
    if (
        np.ptp(support[:, 0]) < 160
        or np.ptp(support[:, 1]) < 75
        or not 0.95 <= mat[0, 0] <= 1.05
        or abs(mat[0, 1]) > 0.035
    ):
        return None
    xy = np.array([reticle.cx, reticle.cy], dtype=float)
    delta = mat[:, :2] @ xy + mat[:, 2] - xy
    if not np.isfinite(delta).all() or np.linalg.norm(delta) > 155:
        return None
    return float(delta[0]), float(delta[1])


def divider_candidates(frame, *, strength=None):
    """Locate the nearly vertical waterfall separating pools 3 and 2 at aim height."""
    y = np.arange(172, 453, 3)
    x = np.arange(340, 901)
    cols = np.rint(
        640 + (x[None, :] - 640) * (1 + 0.00076 * (y[:, None] - 285))
    ).astype(np.int32)
    roi = frame[y[:, None], cols]
    h, s, v = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV))
    foam = (v > 137) & (((h >= 76) & (h <= 125) & (s < 186)) | (s < 58))
    profile = foam.mean(axis=0)
    peaks = np.flatnonzero(profile >= 0.43)
    if not len(peaks):
        return []
    candidates = []
    for part in np.split(peaks, np.flatnonzero(np.diff(peaks) > 14) + 1):
        # A clipped stripe at the crop edge can be the outer bank.
        if part[0] == 0 or part[-1] == len(x) - 1:
            continue
        if len(part) < 8 or np.ptp(part) > 73:
            continue
        mid = round(float(np.median(part)))
        band = slice(max(0, mid - 17), mid + 18)
        seen = foam[:, band].sum(axis=1) >= 5
        if seen.mean() >= 0.52 and np.ptp(np.flatnonzero(seen)) >= len(y) * 0.56:
            mark = int(x[mid])
            candidates.append(mark)
            if strength is not None:
                # A ring and its ripples can light up a few rows of a dim
                # reflection. A waterfall has a bright core along its height.
                bright = foam[:, band] & (v[:, band] >= 190)
                strength[mark] = float(np.mean(bright.sum(axis=1) >= 6))
    return candidates


def divider_x(frame, water=None, *, previous=None, info=None):
    """A bright outer bank can resemble foam. Verify water on both sides."""
    strength = {}
    marks = divider_candidates(frame, strength=strength)
    if info is not None:
        info["candidates"] = marks
        if len(marks) > 1:
            info["bright_rows"] = {m: round(v, 3) for m, v in strength.items()}
    if not marks:
        return None
    if water is None or water.shape != (720, 1280):
        return marks[0] if len(marks) == 1 else None
    rows = np.arange(212, 398, 4)[:, None]
    offsets = np.arange(74, 167, 4)[None, :]
    scores = {}
    for mark in marks:
        mid = 640 + (mark - 640) * (1 + 0.00076 * (rows - 285))
        sides = []
        for side in (-1, 1):
            cols = np.rint(mid + side * offsets).astype(np.int32)
            sides.append(float(np.mean(water[rows, cols] > 0)))
        scores[mark] = sides
    if info is not None:
        info["water"] = {
            m: tuple(round(s, 2) for s in sides) for m, sides in scores.items()
        }
    # A dry side rules out the exterior stripe. A partial mask alone is
    # inconclusive: accept only unambiguous results or local continuity.
    supported = [m for m in marks if min(scores[m]) >= 0.58]
    if previous is not None:
        # Resolve a nearby reflection only if independent signals agree.
        # Never guess between two comparable falls or skip a bank check.
        if len(marks) == len(supported) == 2 and abs(marks[0] - marks[1]) <= 120:
            bright, dim = sorted(marks, key=strength.__getitem__, reverse=True)
            if (
                strength[bright] >= 0.70
                and strength[dim] <= 0.25
                and abs(bright - previous) <= 100
                and abs(bright - previous) + 15 <= abs(dim - previous)
            ):
                if info is not None:
                    info["method"] = "foam_continuity"
                return bright
        near = [m for m in supported if abs(m - previous) <= 145]
        if len(near) == 1 and all(
            m == near[0] or abs(m - previous) >= 230 or min(scores[m]) <= 0.2
            for m in marks
        ):
            return near[0]
    if len(supported) == 1:
        only = supported[0]
        if all(m == only or min(scores[m]) <= 0.2 for m in marks) and (
            previous is None or abs(only - previous) <= 175
        ):
            return only
    return None


def usable_pools(mode, station):
    visible = ("3", "2") if station.double else ("1",)
    if mode == "auto_all":
        if station.name != "a1":
            raise Lost("一键校准请从 a1 双池钓位开始，正对双池分界")
        return ("3", "2", "1")
    if mode == "camera":
        return ()
    if mode in ("both", "aim"):
        return visible
    if mode not in ("pool1", "pool2", "pool3"):
        raise Lost("未知校准模式")
    number = mode[-1]
    if number not in visible:
        place = "a2 或 b2，正对高处单池" if number == "1" else "a1 或 b1，正对双池分界"
        raise Lost(f"校准 {number} 号池请站在 {place}")
    return (number,)


def pool_zone(frame, number, water=None, *, previous=None, info=None):
    """Crop water by the moving divider, not by the original center pixel."""
    cols = np.arange(1280)[None, :]
    rows = np.arange(720)[:, None]
    if number == "1":
        return (cols < 724) & (rows < 403)
    mark = divider_x(frame, water, previous=previous, info=info)
    if info is not None:
        info["selected"] = mark
    if mark is None:
        return None
    cutoff = 640 + (mark - 640) * (1 + 0.00076 * (rows - 285))
    perspective = 1 + 0.00076 * (rows - 285)
    if number == "3":
        return (cols < cutoff - 44) & (cols > cutoff - 345 * perspective)
    return (cols > cutoff + 32) & (cols < cutoff + 445 * perspective)


def choose_target(water, ret, step, *, weak=False, number=None):
    """Pick a visible, virtual target away from the shore. Alternate directions."""
    if water is None or water.shape[:2] != (720, 1280):
        return None
    clear = cv2.distanceTransform((water > 0).astype("uint8"), cv2.DIST_L2, 3)
    # Reduce the next movement on registration failure, and also test
    # the other diagonal instead of repeating the same pair of targets.
    spans = ((148, 80), (105, 126), (175, 105), (130, 65), (155, 108), (118, 120))
    span_x, span_y = (88, 64) if weak else spans[step % len(spans)]
    prefer_x, prefer_y = ((1, -1), (-1, 1), (-1, -1), (1, 1))[step % 4]
    # A water mask extends into the shallow lip of the bank. Leave room
    # for the whole ring and for the camera to follow a long move.
    minimum = 64 if number == "3" else 54
    candidates = []
    for dx in (
        span_x,
        -span_x,
        175,
        -175,
        148,
        -148,
        105,
        -105,
        88,
        -88,
        66,
        -66,
        48,
        -48,
    ):
        for dy in (span_y, -span_y, 126, -126, 105, -105, 80, -80, 64, -64, 48, -48):
            x, y = int(ret.cx) + dx, int(ret.cy) + dy
            if not (166 <= x <= 1114 and 115 <= y <= 455 and clear[y, x] >= minimum):
                continue
            score = (
                abs(abs(dx) - span_x)
                + abs(abs(dy) - span_y)
                + 0.10 * abs(x - 640)
                + 0.22 * abs(y - (321 if number == "3" else 286))
                + 0.62 * max(0.0, 95 - float(clear[y, x]))
            )
            score += 32 * (dx * prefer_x < 0) + 32 * (dy * prefer_y < 0)
            candidates.append((score, x, y))
    return min(candidates)[1:] if candidates else None


def recovery_target(water, double, red, attempt, number=None):
    """Pick open water near the circle, avoiding the divider, HUD and near bank."""
    if water is None or water.shape != (720, 1280):
        return None
    clear = cv2.distanceTransform((water > 0).astype("uint8"), cv2.DIST_L2, 3)
    if red is None:
        # No center estimate. Verify water in the expected direction before
        # attempting a short probe from the casting origin.
        x0, y0 = 640, 300
        side = -1 if number == "3" else (1 if double else -1)
        dx, dy = ((86, -30), (48, -58), (98, 0))[min(attempt, 2)]
        if attempt >= 2 and double and number is None:
            side = -1
        prefer_x, prefer_y = x0 + side * dx, y0 + dy
    else:
        x0, y0 = int(red.cx), int(red.cy)
        if not (95 <= x0 <= 1185 and 75 <= y0 <= 595):
            return None
        side = 1 if number == "2" or (number is None and double and x0 >= 550) else -1
        prefer_x, prefer_y = (806 if side == 1 else 456), 268
    ys, xs = np.mgrid[142:427:6, 185:1096:6]
    distance = np.hypot(xs - x0, ys - y0)
    if red is not None and red.state == "red":
        # Prefer the open interior of the selected pond over a fixed
        # coordinate next to the upper bank. A second attempt goes deeper.
        prefer_y = 330 if number == "3" else 302
    interior = clear[ys, xs]
    valid = (interior >= (68 if number == "3" else 54)) & (distance >= 60)
    valid &= (abs(xs - 640) > 60) | (ys < 327)
    if not double:
        valid &= xs < 690
    if red is None:
        valid &= ((xs - x0) * side >= 40) & (distance <= (285 if number else 152))
    else:
        valid &= distance <= (565 if number else 315)
    if not np.any(valid):
        return None
    score = np.hypot(xs - prefer_x, ys - prefer_y) - 0.32 * np.minimum(interior, 110)
    if red is not None:
        if red.state == "red":
            score += 0.20 * distance - (0.6 + 0.30 * attempt) * np.minimum(
                interior, 145
            )
        else:
            score += 0.60 * distance
    j, k = np.unravel_index(np.argmin(np.where(valid, score, np.inf)), xs.shape)
    return int(xs[j, k]), int(ys[j, k])


def robust_scale(values, minimum):
    if len(values) < minimum:
        return None
    center = median(values)
    good = [v for v in values if abs(v / center - 1) <= 0.16]
    if len(good) < max(minimum, math.ceil(0.65 * len(values))):
        return None
    return float(median(good))


def exceeds_step_limit(dx: int, dy: int) -> bool:
    return abs(dx) > 1700 or abs(dy) > 1800


def response(trial, ret, target, vertical, scales):
    x, y = target
    trial.z = plan_z(ret.cy, y, 720)
    gx, gy = trial.gain(0), trial.gain(1)
    dy = round((y - ret.cy) * gy * scales[1] / vertical)
    # The trial's perspective is expressed in image pixels, not input units.
    slope = ((ret.cx + x) / 2560 - 0.5) * trial.frozen[0].coupling
    dx = round(((x - ret.cx) - slope * (y - ret.cy)) * gx * scales[0])
    return dx, dy, gx, gy, slope


def measurement(ret, current, target, shift_xy, sent, vertical):
    dx, dy, gx, gy, slope = sent
    mx = current.cx - ret.cx - shift_xy[0]
    my = current.cy - ret.cy - shift_xy[1]
    active = mx - slope * my
    if abs(active) < 14 or abs(my) < 14 or dx * active <= 0 or dy * my <= 0:
        return None
    rx, ry = dx / (gx * active), dy * vertical / (gy * my)
    if not (0.30 <= rx <= 3 and 0.30 <= ry <= 3):
        return None
    return rx, ry, math.hypot(ret.cx + mx - target[0], ret.cy + my - target[1])


class Calibrator:
    def __init__(self, route, stations, seed_model, segmenter):
        self.p = route
        self.rt = route.rt
        self.a = route.adapter
        self.stations = stations
        self.seed_model = seed_model
        self.segmenter = segmenter
        self.generation = self.a.generation
        self.key = None
        self.number = None
        self.located = None
        self.last_divider = None
        self.guides = 0
        self.guides_since_sample = 0
        self.interrupted = False
        self.ring_images = {}

    def guard(self):
        if self.rt.stopped:
            raise TaskStopped("任务已停止。")
        if (
            self.a.generation != self.generation
            or not self.a.foreground()
            or (self.key and profile_key(self.rt) != self.key)
        ):
            raise Lost("校准期间失焦或画面尺寸变化，未保存")
        self.a.check()

    def frame(self, wait=0.0):
        self.guard()
        if wait:
            self.rt.sleep(wait)
        self.guard()
        img = self.p.capture()
        self.guard()
        if img.shape[:2] != (720, 1280):
            raise Lost("校准需要 1280×720 的识别画面")
        return img

    def bank(self):
        previous = None
        for _ in range(6):
            img = self.frame(0.11)
            station = None
            if fv.is_idle_hud(self.fv, img):
                for st in self.stations[:2]:
                    if self.p.verify(st, img):
                        station = st
                        break
            if (
                station is not None
                and previous is not None
                and station == previous[0]
                and img is not previous[1]
            ):
                return station
            previous = (station, img)
        raise Lost("请站在六池钓位，正对双池分界或单池，保持游戏界面空闲")

    def heading(self):
        prev = None
        for _ in range(7):
            f = self.frame(0.08)
            yaw = grid_yaw(f)
            if (
                yaw is not None
                and prev is not None
                and prev[0] is not f
                and abs(yaw - prev[1]) < 0.65
            ):
                return f, (yaw + prev[1]) / 2
            prev = (f, yaw) if yaw is not None else None
        raise Lost("镜头角度未稳定")

    def camera(self):
        # Unwrap each sub-turn independently. A single 90 degree probe
        # would be ambiguous on this orthogonal grid.
        readings = []

        def probe(dx):
            start, a = self.heading()
            self.guard()
            if not fv.is_idle_hud(self.fv, start):
                raise Lost("镜头校准时界面被遮挡")
            before = polar(start)
            self.p.burst(dx)
            self.rt.sleep(0.12)
            end, b = self.heading()
            measured, quality = shift(before, polar(end))
            delta = float(unwrap(a, b, measured, 90))
            self.p.event(
                f"cal_yaw dx={dx} degrees={delta:.3f} polar={measured} quality={quality:.3f}"
            )
            if (
                not 0.45 <= math.copysign(1, dx) * delta <= 41
                or abs(delta - measured) > 4
                or quality < 0.25
            ):
                raise Lost("镜头响应不明确，请确认鼠标已锁定游戏")
            if abs(delta) >= 4:
                readings.append(dx / delta)
            return delta

        small = probe(54)
        back = probe(-54)
        if abs(small + back) > 2.5:
            raise Lost("镜头初测未回到原方向")
        estimate = 108 / (small - back)
        medium = round(np.clip(estimate * 16, 25, 960))
        out = probe(medium)
        rev = probe(-medium)
        if abs(out + rev) > 2.5:
            raise Lost("镜头往返偏差过大，未保存")
        estimate = 2 * medium / (out - rev)
        self.p.ppd = float(estimate)
        self.guard()
        self.p.turn(0)
        # Sweep to both sides of the original bank and return after each.
        for side in (1, -1):
            count = round(np.clip(30 * estimate, 45, 1800))
            arc = 0.0
            for direction in (side, -side):
                for _ in range(3):
                    arc += probe(direction * count)
                    self.p.event(f"cal_sweep side={side} arc={arc:.2f}")
                if direction == side and not 77 <= side * arc <= 103:
                    raise Lost("大角度转向未达到预期，请检查镜头灵敏度")
            if abs(arc) > 8:
                raise Lost("大角度往返后朝向偏差过大，未保存")
            estimate = median(readings)
            self.p.ppd = float(estimate)
            self.guard()
            self.p.turn(0)
        value = robust_scale(readings, 10)
        if value is None or not 1.5 <= value <= 60:
            raise Lost("转向测量波动过大，未保存")
        if sum(abs(v / value - 1) < 0.07 for v in readings) < 10:
            raise Lost("转向测量一致性不足，未保存")
        self.p.ppd = float(value)
        return float(value)

    def move(self, dx, dy):
        if exceeds_step_limit(dx, dy):
            raise Lost("校准步长超出限制")
        count = max(1, math.ceil(abs(dy) / 260), math.ceil(abs(dx) / 520))
        for i in range(count):
            self.guard()
            if 0 not in self.a.buttons:
                raise Lost("校准期间鼠标已松开")
            x = round(dx * (i + 1) / count) - round(dx * i / count)
            y = round(dy * (i + 1) / count) - round(dy * i / count)
            if not self.rt.move_camera(x, y):
                raise Lost("发送瞄准位移失败")
            if i + 1 < count:
                self.rt.sleep(0.02)

    def save_ring_evidence(self, *, divider_only=False, attempt=None):
        if not self.p.params.get("six_debug"):
            return
        # Capture before release. The standard failure frame is taken after
        # retracting the line, when the ring has disappeared.
        from obsyc.agent.diagnostics import diagnostic_image

        for label, frame in self.ring_images.items():
            if divider_only and not label.startswith("divider_"):
                continue
            try:
                masked, _ = diagnostic_image(frame, full_frame=True)
                ok, encoded = cv2.imencode(".png", masked)
                if not ok:
                    raise OSError("诊断截图编码失败。")
                data = encoded.tobytes()
                (self.p.folder / f"cal_ring_{label}.png").write_bytes(data)
                if attempt is not None and label.startswith("divider_"):
                    (self.p.folder / f"cal_ring_{label}_try{attempt}.png").write_bytes(
                        data
                    )
            except (OSError, ValueError, cv2.error) as exc:
                self.p.event(f"cal_image_error {type(exc).__name__}")

    def locate_pool(self, img):
        """Use one segmentation and the same divider for the check and the next move."""
        if self.located is not None and self.located[0] is img:
            return self.located[1:]
        seg = self.p.seg.segment(img, refine_white_line_cv=False)
        water = seg.water_mask if seg is not None else None
        zone = None
        if water is not None and self.number is not None:
            info = {}
            zone = pool_zone(
                img, self.number, water, previous=self.last_divider, info=info
            )
            if self.number in ("2", "3"):
                marks = info.get("candidates", [])
                if len(marks) > 1 or zone is None:
                    self.p.event(
                        f"cal_divider pool={self.number} previous={self.last_divider} detail={info}"
                    )
                    label = f"divider_{self.number}_first"
                    if label not in self.ring_images:
                        self.ring_images[label] = img.copy()
                if zone is not None:
                    self.last_divider = info["selected"]
            water = np.where(zone, water, 0) if zone is not None else None
        self.located = (img, zone, water)
        return zone, water

    def guide(self, img, red, attempt):
        _, water = self.locate_pool(img)
        target = recovery_target(water, self.double, red, attempt, self.number)
        if target is None:
            self.p.event("cal_guide no_open_water")
            return False
        x0, y0 = (red.cx, red.cy) if red is not None else (640, 300)
        sx, sy = self.scales
        vertical = float(self.rt.capture_vertical_scale)
        dx = (target[0] - x0) * self.trial.gain(0) * sx
        dy = (target[1] - y0) * self.trial.gain(1) * sy / vertical
        # No valid sensitivity yet. Stay within one bounded probe and
        # observe its result before issuing the next one.
        factor = min(1.0, 520 / max(1, abs(dx)), 350 / max(1, abs(dy)))
        dx, dy = round(dx * factor), round(dy * factor)
        self.guard()
        if 0 not in self.a.buttons or fv.is_idle_hud(self.fv, img):
            return False
        self.move(dx, dy)
        self.guides += 1
        self.guides_since_sample += 1
        reason = (
            ("red" if red.state == "red" else "pool") if red is not None else "missing"
        )
        self.p.event(
            f"cal_guide reason={reason} target={target} dx={dx} dy={dy} count={self.guides}"
        )
        return True

    def ring(self, *, initial=False):
        """Only stable water rings can be measured. Red is a navigation cue."""
        prev = None
        wait = 0.35 if initial else 0.20
        streak = attempts = 0
        divider_failures = outside = 0
        self.red_only = False
        counts = {"red": 0, "white": 0, "missing": 0, "idle": 0}
        limit = 24 if initial else 18
        for i in range(limit):
            img = self.frame(wait)
            wait = 0.085
            if 0 not in self.a.buttons:
                raise Lost("校准时失去按键状态")
            ret = detect_runtime_reticle(self.cv, self.rt, img)
            idle = fv.is_idle_hud(self.fv, img)
            if ret is None and not idle:
                ret = partial_red_reticle(img, float(self.rt.capture_vertical_scale))
                if ret is not None:
                    self.p.event(
                        f"cal_red_partial xy={(ret.cx, ret.cy)} score={ret.score:.3f}"
                    )
            state = getattr(ret, "state", None)
            if idle:
                kind = "idle"
            elif state in ("hit", "miss"):
                kind = "white"
            elif state == "red":
                kind = "red"
            else:
                kind = "missing"
            xy = (int(ret.cx), int(ret.cy)) if ret is not None else None
            counts[kind] += 1
            self.p.event(
                f"cal_ring initial={int(initial)} frame={i + 1} state={state} xy={xy} idle={int(idle)}"
            )
            self.ring_images[kind] = img.copy()
            if prev is not None and (
                prev[0] is img
                or (
                    kind in ("red", "missing")
                    and prev[1] == kind
                    and np.array_equal(prev[0], img)
                )
            ):
                continue
            same = prev is not None and kind == prev[1]
            streak = streak + 1 if same else 1
            jitter = (
                math.dist(xy, prev[2])
                if same and xy is not None and prev is not None and prev[2] is not None
                else math.inf
            )
            prev = (img, kind, xy)
            if kind == "white":
                if ret is None or jitter > 7:
                    continue
                self.red_only = (
                    attempts == 1
                    and counts["red"] >= 2
                    and not (
                        outside
                        or divider_failures
                        or counts["missing"]
                        or counts["idle"]
                    )
                )
                if self.number is None:
                    return img, ret
                zone, _ = self.locate_pool(img)
                if zone is None:
                    divider_failures += 1
                    self.p.event(f"cal_divider_missing pool={self.number}")
                    continue
                if zone[int(ret.cy), int(ret.cx)]:
                    return img, ret
                outside += 1
                # A white target in the neighbor is valid for casting, but not
                # for this calibration. Reposition without training on the hop.
                self.interrupted = True
            elif kind == "red":
                self.interrupted = True
                if jitter > 12:
                    continue
            elif (
                kind != "missing"
                or streak < 3
                or not self.fv.is_fishing_rod_active(img)
            ):
                continue
            if attempts >= 3 or i >= limit - 2:
                continue
            if self.guides_since_sample >= 6 or self.guides >= 12:
                self.p.event(
                    f"cal_guide_limit total={self.guides} since_sample={self.guides_since_sample}"
                )
                raise SampleUnavailable("落点连续纠偏后仍不稳定，已停止本池试抛")
            if self.guide(img, ret if kind in ("red", "white") else None, attempts):
                self.interrupted = True
                attempts += 1
                prev = None
                streak = 0
                wait = 0.23
        self.p.event(f"cal_ring_failed counts={counts} guides={self.guides}")
        if divider_failures and divider_failures >= outside:
            raise SampleUnavailable(
                "白圈已稳定，但未能确认双池分界"
                if self.double
                else "白圈已稳定，但水面不明确"
            )
        if outside:
            raise SampleUnavailable(f"白圈已稳定，但未能移入 {self.number} 号池")
        if counts["red"] >= 2:
            raise SampleUnavailable("发现红色禁抛圈，未能转移到稳定水面，本次未保存")
        if counts["white"] and self.number is not None:
            raise SampleUnavailable(
                f"未确认 {self.number} 号池内的稳定白圈，请检查分界和朝向"
            )
        if counts["white"]:
            raise SampleUnavailable("水上落点未能连续两帧稳定，未保存")
        if counts["idle"] >= limit // 2:
            raise Lost("游戏未稳定进入瞄准状态，请检查鱼竿与体力")
        raise SampleUnavailable("未检测到落点指示圈，未保存")

    def settle(self):
        f = self.frame(1.12)
        if not fv.is_idle_hud(self.fv, f) and self.fv.is_fishing_rod_active(f):
            second = self.frame(0.18)
            if not fv.is_idle_hud(self.fv, second) and self.fv.is_fishing_rod_active(
                second
            ):
                self.guard()
                fv.retract_cast_and_wait(self.rt, self.a, self.fv, retries=1)
        for _ in range(12):
            if fv.is_idle_hud(self.fv, self.frame(0.14)):
                return
        raise Lost("试抛后未确认收竿，未保存")

    def aim(self, station, profile):
        if not self.fv.rod_action_ready or not self.fv.is_fishing_rod_equipped(
            self.frame()
        ):
            raise Lost("请先装备鱼竿，确认右下角鱼竿图标可见")
        self.cv = lake.CoastalVision()
        if not self.cv.reticle_ready:
            raise Lost("未加载落点识别模板")
        number = self.number or ("2" if station.double else "1")
        ref = self.seed_model(SEED_KEY, number)
        if ref is None:
            raise Lost("缺少六池默认倍率文件")
        trial = ref.snapshot()
        v = float(self.rt.capture_vertical_scale)
        settings = for_pool(profile, number)
        scales = (settings.get("x", 1.0), settings.get("y", 1.0))
        self.double = station.double
        self.located = None
        self.last_divider = None
        self.trial = trial
        self.scales = scales
        self.guides_since_sample = 0
        xs, ys = [], []
        previous_check = None
        validation_errors = []
        missing_bg = rejected = rebased = 0
        fit_ready = False
        weak = False
        self.guard()
        if not fv.set_left_hold(self.a, True):
            raise Lost("未能开始试抛")
        sample_failed = stopped = False
        try:
            frame, ring = self.ring(initial=True)
            for i in range(MAX_PROBES):
                _, water = self.locate_pool(frame)
                target = choose_target(water, ring, i, weak=weak, number=number)
                if target is None:
                    raise SampleUnavailable("落点附近没有足够的可用水面")
                sent = response(trial, ring, target, v, scales)
                if exceeds_step_limit(*sent[:2]):
                    # A high input multiplier can put a distant test beyond
                    # the controller cap. Plan a closer target, never clip a
                    # command while keeping the old target in the fit.
                    target = choose_target(
                        water,
                        ring,
                        i,
                        weak=True,
                        number=number,
                    )
                    if target is None:
                        raise SampleUnavailable("当前池内缺少安全的短距离落点")
                    sent = response(trial, ring, target, v, scales)
                    if exceeds_step_limit(*sent[:2]):
                        # Saved factors may come from a different sensitivity.
                        self.scales = scales = (1.0, 1.0)
                        previous_check = None
                        fit_ready = False
                        xs.clear()
                        ys.clear()
                        sent = response(trial, ring, target, v, scales)
                        if exceeds_step_limit(*sent[:2]):
                            raise SampleUnavailable("默认倍率下短距离试抛仍超出安全步长")
                self.p.event(
                    f"cal_probe pool={number} step={i + 1} start={(ring.cx, ring.cy)} target={target} sent={sent[:2]} scales={scales}"
                )
                self.move(*sent[:2])
                self.interrupted = False
                self.red_only = False
                self.scales = scales
                new, current = self.ring()
                if self.interrupted:
                    # Never train on a red ring or on a move that includes
                    # an extra recovery input. Rebase at the new white ring.
                    frame, ring = new, current
                    # Skip one red-only interruption when both measurements
                    # used the same frozen response and the same pond. Nothing
                    # collected during guidance is fitted or validated.
                    if not (
                        self.red_only
                        and previous_check is not None
                        and previous_check[0] == i - 1
                    ):
                        previous_check = None
                    weak = True
                    rebased += 1
                    self.p.event(
                        f"cal_rebase discarded=1 kept_check={int(previous_check is not None)}"
                    )
                    continue
                alignment = {}
                delta = scene_shift(frame, new, ring, current, info=alignment)
                weak = delta is None
                obs = (
                    measurement(ring, current, target, delta, sent, v)
                    if delta is not None
                    else None
                )
                self.p.event(
                    f"cal_aim step={i + 1} pool={number} start={(ring.cx, ring.cy)} target={target} sent={sent[:2]} actual={(current.cx, current.cy)} bg={delta} result={obs} alignment={alignment}"
                )
                if obs is None:
                    if delta is None:
                        missing_bg += 1
                    else:
                        rejected += 1
                    # A single synchronized pair is sufficient to debug an
                    # alignment rejection, unlike the last ring of each color.
                    self.ring_images["pair_before"] = frame.copy()
                    self.ring_images["pair_after"] = new.copy()
                    # One missing registration has no measured error. Preserve a
                    # frozen check across it, never across an invalid response.
                    if (
                        delta is not None
                        or previous_check is None
                        or previous_check[0] != i - 1
                    ):
                        previous_check = None
                    self.p.event(
                        f"cal_pair step={i + 1} reason={'background' if delta is None else 'response'} "
                        f"kept_check={int(previous_check is not None)}"
                    )
                    frame, ring = new, current
                    continue
                frame, ring = new, current
                self.guides_since_sample = 0
                x, y, error = obs
                if fit_ready:
                    validation_errors.append(error)
                    self.p.event(
                        f"cal_validate step={i + 1} error={error:.2f} limit={SOFT_CHECK_PX} strict={CHECK_PX}"
                    )
                    if error <= SOFT_CHECK_PX:
                        if previous_check is not None:
                            prior, old_scales, old_error = previous_check
                            if (
                                old_scales == scales
                                and i - prior in (1, 2)
                                and min(old_error, error) <= CHECK_PX
                            ):
                                self.guard()
                                self.p.event(
                                    f"cal_pass pool={number} steps={prior + 1},{i + 1} scales={scales}"
                                )
                                self.rt.log(
                                    f"试抛复核通过，两次有效误差为 {old_error:.1f}、{error:.1f} 像素。"
                                )
                                return scales
                        previous_check = (i, scales, error)
                        continue
                    previous_check = None
                xs.append(x)
                ys.append(y)
                sx = robust_scale(xs, min(3, len(xs)))
                sy = robust_scale(ys, min(3, len(ys)))
                fit_ready = len(xs) >= 4 and sx is not None and sy is not None
                if sx is not None and sy is not None and len(xs) >= 2:
                    scales = (sx, sy)
                elif len(xs) >= 6:
                    raise SampleUnavailable("抛竿响应不稳定，未保存")
            self.p.event(
                f"cal_summary samples={len(xs)} validation={len(validation_errors)} bg_failed={missing_bg} rejected={rejected} rebased={rebased}"
            )
            raise SampleUnavailable(
                calibration_failure(
                    len(xs), validation_errors, missing_bg, rejected, rebased
                )
            )
        except TaskStopped:
            stopped = True
            raise
        except SampleUnavailable:
            sample_failed = True
            raise
        finally:
            fv.set_left_hold(self.a, False)
            if self.rt.stopped:
                raise TaskStopped("任务已停止。")
            if not stopped and self.a.generation == self.generation and self.a.foreground():
                try:
                    self.settle()
                except Lost as exc:
                    if not sample_failed:
                        raise
                    # calibrate_pool rechecks focus, input and two idle bank
                    # frames before allowing another trial after a missed sample.
                    self.p.event(f"cal_settle_failed {exc}")

    def save_verified(self, data, part):
        self.guard()
        save_profile(self.key, data)
        self.p.event(f"cal_saved part={part} data={data}")

    def travel_view(self, frame):
        self.guard()
        if (
            self.a.buttons
            or frame.shape[:2] != (720, 1280)
            or lake.has_fishing_blocking_popup_cue(frame)
            or not fv.is_idle_hud(self.fv, frame)
            or not self.fv.is_fishing_rod_equipped(frame)
        ):
            raise Lost("校准换位时未确认空闲鱼竿和游戏界面，已暂停移动")

    def go_to_a2(self):
        """Use the patrol's calibrated right turn and two-frame arrival detection once."""
        p = self.p
        if p.leg != 0 or p.station != self.stations[0] or self.a.held or self.a.buttons:
            raise Lost("一键校准换位前状态异常")
        self.rt.log("正在从 a1 右转前往 a2，站稳后校准 A1 池。")
        self.travel_view(self.frame())
        ensure_walk_mode(self.rt, self.a, self.frame())
        if self.bank() != self.stations[0]:
            raise Lost("未确认 a1 双池钓位，停止换位")
        p.event("cal_transfer from=a1 to=a2")
        p.calibration_guard = self.travel_view
        try:
            self.frame()
            p.start_running()
            p.advance()
        finally:
            try:
                p.movement_keys.close()
            finally:
                self.a.release()
            p.hold_generation = None
            p.calibration_guard = None
        self.guard()
        self.travel_view(self.frame(0.18))
        if (
            self.a.held
            or p.leg != 1
            or p.station != self.stations[1]
            or self.bank() != self.stations[1]
        ):
            raise Lost("未确认 a2 单池钓位，未开始 A1 校准")
        p.event("cal_arrived station=a2")
        return self.stations[1]

    def calibrate_pool(self, station, data, number, *, auto):
        if number not in usable_pools("aim", station):
            raise Lost(f"当前钓位不匹配 {number} 号池")
        self.number = number
        self.rt.log(f"正在独立校准 {number} 号池，进行多方向、远近落点复核。")
        for attempt in range(1, 3 if auto else 2):
            self.guides = 0
            self.interrupted = False
            self.ring_images.clear()
            self.p.event(f"cal_pool_begin pool={number} attempt={attempt}")
            try:
                x, y = self.aim(station, data)
            except SampleUnavailable as exc:
                self.save_ring_evidence(attempt=attempt)
                if not auto:
                    raise
                self.guard()
                if self.a.held or self.a.buttons or self.bank() != station:
                    raise Lost("试抛后未确认原钓位，停止后续校准") from exc
                self.p.event(
                    f"cal_sample_failed pool={number} attempt={attempt} reason={exc}"
                )
                if attempt == 1:
                    self.rt.log(f"{number} 号池样本不足，已确认站位，重新试抛一次。")
                    continue
                self.rt.log(f"{number} 号池未通过，保留已有配置。{exc}")
                return False
            except Lost:
                self.save_ring_evidence(attempt=attempt)
                raise
            if self.bank() != station:
                raise Lost("试抛后未确认原钓位")
            data["pools"][number] = {
                "x": float(x),
                "y": float(y),
                "id": uuid4().hex[:12],
            }
            self.save_verified(data, number)
            self.save_ring_evidence(divider_only=True)
            self.rt.log(f"{number} 号池已保存，横向系数 {x:.4f}，纵向系数 {y:.4f}。")
            return True

    def run(self):
        mode = self.p.params.get("calibration", "auto_all")
        auto = mode == "auto_all"
        try:
            self.frame()
            self.key = profile_key(self.rt)
            if self.key is None:
                raise Lost("未获得画面尺寸")
            data = upgraded(load_profile(self.key), self.key)
            self.p.seg = self.segmenter()
            if not self.p.seg or not self.p.seg.ready:
                raise Lost("未加载水面模型")
            self.fv = lake.FishingVision(
                fullscreen=self.rt.display_profile == lake.DisplayProfile.FULLSCREEN,
                horizontal_scale_fn=lambda: self.rt.capture_horizontal_scale,
            )
            self.guard()
            if (
                self.a.held
                or self.a.buttons
                or not fv.is_idle_hud(self.fv, self.frame())
            ):
                raise Lost("开始校准前请松开按键并回到空闲界面")
            self.p.top(initial=True)
            station = self.bank()
            numbers = usable_pools(mode, station)
            self.p.event(f"cal_start mode={mode} size={self.key[1:]} pools={numbers}")
            if auto and not self.fv.is_fishing_rod_equipped(self.frame()):
                raise Lost("一键校准开始前请先装备鱼竿")
            if mode in ("camera", "both", "auto_all"):
                self.rt.log("正在原地分段往返转镜，左右各测到约 90°。")
                ppd = self.camera()
                if self.bank() != station:
                    raise Lost("校准后未回到原钓位")
                data["ppd"] = float(ppd)
                self.p.calibrated_ppd = self.p.ppd = float(ppd)
                self.save_verified(data, "camera")
                self.rt.log(
                    f"转向已保存，每度 {ppd:.3f}，右转 90° 约 {round(90 * ppd)} 个输入单位。"
                )
            failed = []
            for number in numbers:
                if auto and number == "1":
                    station = self.go_to_a2()
                try:
                    if not self.calibrate_pool(station, data, number, auto=auto):
                        failed.append(number)
                except Lost as exc:
                    raise Lost(
                        f"{number} 号池未通过，{exc}。已保存的其他项目不受影响"
                    ) from exc
            if failed:
                raise Lost(
                    f"校准部分完成，{'、'.join(failed)} 号池未通过，其余项目已独立保存"
                )
            self.rt.log("本次六池校准已完成，下次巡回自动使用。")
            return True
        except OSError as exc:
            raise Lost(f"校准文件读写失败（{type(exc).__name__}）") from exc
        finally:
            self.a.release()
