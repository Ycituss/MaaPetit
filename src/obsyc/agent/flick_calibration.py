"""Fish-relative, per-device flick response. All positions are recognition pixels."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import math
import os
from pathlib import Path
from statistics import median
import tempfile
from typing import Literal, cast

from obsyc.paths import app_root
from obsyc.agent.pond_response import PondResponse

XY = tuple[float, float]
_CACHE_VERSION = 5
# Adaptive v2 keyed on resized captures and v3 could learn camera-follow speed.
_ADAPTIVE_VERSION = 4
ADAPTIVE_GAIN_MAX = 40.0
GainPair = tuple[float | None, float | None]
_Y_SHAPE = -0.55
_X_COUPLING = 0.5


def normalized_z(y_norm: float) -> float:
    return 0.5 - min(1.0, max(0.0, y_norm))


def plan_z(start_y: float, aim_y: float, frame_h: float) -> float:
    return normalized_z((start_y + aim_y) / (2 * frame_h))


@dataclass(frozen=True)
class FlickObservation:
    frame_id: int
    captured_at: float
    track_epoch: int
    reticle_xy: XY
    fish_xy: XY
    reticle_state: str
    association_valid: bool


@dataclass(frozen=True)
class MotionContext:
    before: FlickObservation
    sent: tuple[int, int]
    aim_y: float
    frame_h: int
    vertical_scale: float
    expected: XY
    direct: bool
    probing: bool = False
    retry: bool = False
    speed: XY = (0.0, 0.0)
    perspective: float = 0.0


@dataclass(frozen=True)
class Sample:
    u: int
    d: float
    z: float
    expected: float
    sigma: float
    direct: bool
    frame_span: float = 720.0
    perspective: float = 0.0

    @property
    def quality(self) -> float:
        return self.expected ** 2 / (self.expected ** 2 + self.sigma ** 2)


@dataclass
class Axis:
    # Normal equations for D/u on [1,z]. Input leverage is normalized to
    # expected travel in units of measurement noise and saturates at one.
    weight: float = 0.0
    weight_sq: float = 0.0
    az: float = 0.0
    azz: float = 0.0
    b: float = 0.0
    bz: float = 0.0
    residual_scale: float = 0.0
    accepted_casts: int = 0
    # X uses z=p/u, value=D/u. Its second response moment sets the
    # ridge scale in pixels²/count² and permits a joint PSD check.
    x_second: float = 0.0

    @property
    def coupling(self) -> float:
        if not self.x_second:
            return _X_COUPLING
        mean = self.az / self.weight
        spread = max(0.0, self.azz - mean * self.az)
        prior = self.x_second / (12 * self.accepted_casts)
        # Centering eliminates the unpenalized device response. The ridge
        # damps the correction to the prior when p and u are collinear.
        delta = (self.bz - mean * self.b - _X_COUPLING * spread) / (spread + prior)
        return min(2.5, max(-0.5, _X_COUPLING + delta))

    @property
    def effective(self) -> float:
        return self.weight ** 2 / self.weight_sq if self.weight_sq else 0.0

    def predict(self, z: float) -> tuple[float, float]:
        if not self.weight:
            return 1 / 3.2, math.inf
        mean = self.az / self.weight
        center = self.b / self.weight
        spread = max(0.0, self.azz - mean * self.az)
        if self.x_second:
            bx = center - self.coupling * mean
            leverage = mean ** 2 / (spread + self.x_second / (12 * self.accepted_casts))
            return bx, self.residual_scale * math.sqrt(1 / self.weight + leverage)
        dz = z - mean
        # Ridge is one observation of uniform height variance, in normalized
        # units. Prediction leverage damps extrapolation outside the data.
        unit = self.weight / self.accepted_casts
        information = spread + unit / 12
        leverage = unit * dz * dz / information
        # At the observed mean, b(mean)=b(0)*(1+k*mean). Preserve
        # b(mean) exactly, even with only one observed height.
        prior_slope = _Y_SHAPE * center / (1 + _Y_SHAPE * mean)
        slope = (self.bz - mean * self.b + unit / 12 * prior_slope) / information
        response = center + slope * dz / math.sqrt(1 + leverage)
        uncertainty = self.residual_scale * math.sqrt(1 / self.weight + leverage)
        return (response if response > 0 else center), uncertainty

    def confidence(self, z: float) -> int:
        prediction, error = self.predict(z)
        if self.effective < 2 or self.weight < 1 or error > prediction / 4:
            return 0
        return 2 if self.effective >= 3 and self.weight >= 2 and error < prediction / 10 else 1

    def update(self, sample: Sample, z: float, *, horizontal: bool = False) -> float:
        pred, uncertainty = self.predict(z)
        if horizontal:
            z = sample.perspective / sample.u
            pred += self.coupling * z
        value = sample.d / sample.u
        noise = sample.sigma / abs(sample.u)
        residual = abs(value - pred) if self.weight else noise
        scale = math.hypot(max(noise, self.residual_scale), uncertainty) if self.weight else noise
        # Standard normal Huber tuning (95% efficiency). Never reject a
        # correction just because it differs from the current sensitivity.
        huber = min(1.0, 1.345 * scale / residual) if residual and self.effective >= 2 else 1.0
        # Weighted forward regression: u² / (u² + u_ref²). Convert both
        # measurement resolution and frame extent to counts using the frozen
        # response. Their geometric mean places the knee midway on a log
        # scale, independent of DPI. A single long command contributes <= 1.
        travel_sq = sample.expected ** 2
        leverage = travel_sq / (travel_sq + sample.frame_span * sample.sigma)
        w = sample.quality * huber * leverage
        if horizontal:
            self.x_second += w * value * value
        self.weight += w
        self.weight_sq += w * w
        self.az += w * z
        self.azz += w * z * z
        self.b += w * value
        self.bz += w * value * z
        self.residual_scale += w / self.weight * (max(noise, residual * huber) - self.residual_scale)
        self.accepted_casts += 1
        return w

    def rescaled(self, ratio: float) -> Axis:
        # Keep one observation worth of old shape. Scale both moments of
        # the weights consistently, gating confidence on total mass too.
        f = 1 / max(1.0, self.weight)
        # p/u and D/u scale together under a DPI change, so c_xy is invariant.
        r = ratio if self.x_second else 1.0
        return Axis(self.weight * f, self.weight_sq * f * f, self.az * f * r, self.azz * f * r * r,
                    self.b * f * ratio, self.bz * f * ratio * r, self.residual_scale * ratio,
                    self.accepted_casts, self.x_second * f * r * r)

    @classmethod
    def decode(cls, data: object, vertical: bool) -> Axis:
        if data is None:
            return cls()
        if not isinstance(data, dict) or set(data) != set(cls.__annotations__):
            raise ValueError
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in data.values()):
            raise ValueError
        values = cast(dict[str, float | int], data)
        count = values["accepted_casts"]
        if type(count) is not int:
            raise ValueError
        obj = cls(*(float(values[k]) for k in ("weight", "weight_sq", "az", "azz", "b", "bz", "residual_scale")),
                  accepted_casts=count, x_second=float(values["x_second"]))
        w = obj.weight
        if (obj.accepted_casts < 1
                or not 0 < w <= obj.accepted_casts or not 0 < obj.weight_sq <= w
                or not 1 - 1e-10 <= obj.effective <= obj.accepted_casts * (1 + 1e-10)
                or obj.azz < 0 or obj.az ** 2 > w * obj.azz * (1 + 1e-12)
                or obj.residual_scale <= 0):
            raise ValueError
        if vertical:
            if obj.x_second or obj.azz > w / 4 or obj.b <= 0 or abs(obj.bz) > obj.b * (0.5 + 1e-12):
                raise ValueError
        else:
            spread = obj.azz - obj.az ** 2 / w
            variance = obj.x_second - obj.b ** 2 / w
            cov = obj.bz - obj.az * obj.b / w
            if (obj.x_second <= 0 or not all(map(math.isfinite, (spread, variance, cov, obj.azz * obj.x_second)))
                    or variance < -1e-12 * obj.x_second
                    or cov ** 2 > max(0.0, spread * variance) + 1e-12 * obj.azz * obj.x_second
                    or obj.predict(0)[0] <= 0):
                raise ValueError
        if (math.isclose(obj.az * obj.az, w * obj.azz, rel_tol=1e-12)
                and not math.isclose(obj.bz, obj.b * (obj.az / w), rel_tol=1e-10, abs_tol=1e-14 * obj.b)):
            raise ValueError
        for z in (-0.5, 0.0, 0.5):
            pred, err = obj.predict(z)
            if not all(math.isfinite(v) for v in (pred, err, 1 / pred, 1280 * pred, 1280 / pred)):
                raise ValueError
        return obj


@dataclass
class FlickChangeDetector:
    # Each entry is an independent cast, before robust weighting.
    evidence: list[tuple[float, float, int]] = field(default_factory=list)
    candidate: Axis | None = None

    def observe(self, axis: Axis, sample: Sample, z: float, success: bool) -> str:
        if axis.effective < 2:
            return "cold"
        pred, err = axis.predict(z)
        measured = (sample.d - axis.coupling * sample.perspective) / sample.u
        if measured <= 0:
            return "suspect"
        q = math.log(measured / pred)
        tolerance = 3 * math.hypot(sample.sigma / abs(sample.u), err, axis.residual_scale) / pred
        if self.candidate is not None:
            proposed, _ = self.candidate.predict(z)
            if success and abs(math.log(measured / proposed)) <= tolerance and abs(q) > tolerance:
                return "confirmed"
            if not success and abs(math.log(measured / proposed)) <= tolerance:
                return "candidate"
            self.candidate = None
        if abs(q) <= tolerance:
            self.evidence.clear()
            return "stable"
        if self.evidence and abs(q - median(e[0] for e in self.evidence)) > tolerance:
            self.evidence.clear()
        self.evidence.append((q, sample.z, sample.u))
        del self.evidence[:-6]
        heights = [e[1] for e in self.evidence]
        # A local bias (even if approached from both directions) cannot
        # establish a global change. Require coverage beyond tracking jitter.
        directions = {u > 0 for _, _, u in self.evidence}
        if len(heights) >= 3 and len(directions) == 2 and max(heights) - min(heights) >= 0.1:
            self.candidate = axis.rescaled(math.exp(median(e[0] for e in self.evidence)))
            self.evidence.clear()
            return "candidate"
        return "suspect"


class FlickModel:
    def __init__(self, x: Axis | None = None, y: Axis | None = None):
        self.axes = [x or Axis(), y or Axis()]
        self.detectors = [FlickChangeDetector(), FlickChangeDetector()]

    def snapshot(self) -> FlickTrial:
        return FlickTrial(tuple(replace(d.candidate or a) for a, d in zip(self.axes, self.detectors)),
                          tuple(bool(d.evidence or d.candidate) for d in self.detectors))

    def commit(self, trial: FlickTrial, success: bool) -> list[str]:
        reports = []
        for i, sample in enumerate(trial.best):
            if sample is None:
                continue
            axis, detector = self.axes[i], self.detectors[i]
            z = sample.z if i else 0.0
            state = detector.observe(axis, sample, z, success)
            if state == "confirmed" and detector.candidate is not None:
                axis = self.axes[i] = detector.candidate
                detector.candidate = None
            w = 0.0
            if success and state != "candidate":
                updated = replace(axis)
                w = updated.update(sample, z, horizontal=i == 0)
                if updated.predict(z)[0] > 0:
                    self.axes[i] = updated
                else:
                    w = 0.0
            reports.append(f"{'XY'[i]} {state} w={w:.4f} N_eff={axis.effective:.2f}")
        return reports


# Approximate ranges for ordinary river paths (distance / speed) and pauses.
# No size classifier: give each profile the same prior, not a fixed cycle.
_SWIM_SECONDS = ((0.8 / 0.50, 1.0 / 0.33), (0.8 / 0.40, 1.0 / 0.20), (2 / 0.30, 4 / 0.30))
_REST_SECONDS = ((2.0, 4.0), (3.0, 6.0), (2.0, 3.0))
POND_MAX_SPEED = 220.0
POND_MAX_INTERVAL = 0.60


def _remaining_fraction(ranges: tuple[XY, ...], elapsed: float, horizon: float) -> float:
    """Mean fraction of the next interval still in this state, given survival so far.

    Approximate durations as uniform within each range. Elapsed time is only
    the observed part of a run, so this is a prior, never a forced transition.
    """
    mass = travel = 0.0
    for low, high in ranges:
        start = max(low, elapsed)
        if start >= high:
            continue
        weight = (high - start) / (high - low)
        mass += weight
        # Integrate min(1, (duration - elapsed) / horizon) over surviving durations.
        end = min(high, max(start, elapsed + horizon))
        travel += (high - end + (end - start) * ((start + end) / 2 - elapsed) / horizon) / (high - low)
    if not mass:
        # A longer uninterrupted swim disproves the assumed single leg.
        # Trust the measured velocity again. An overdue pause still needs
        # an observed restart before we can use its direction.
        return 1.0 if ranges == _SWIM_SECONDS else 0.0
    return min(1.0, max(0.0, travel / mass))


@dataclass
class PondMotion:
    """One aiming sequence. Track measured fish positions, never the commanded intercept."""

    last: FlickObservation | None = None
    velocity: XY | None = None
    ahead: XY = (0.0, 0.0)
    swimming_s: float = 0.0
    resting_s: float = 0.0
    device: PondResponse | None = None
    first_at: float | None = None
    first_feedback: float | None = None
    horizon: float = 0.0
    pre_hold_velocity: XY | None = None

    def forecast_time(self, dt: float, speed: float, *, opening: bool) -> float:
        # Reserve at most the measured lock radius for the movement after
        # release. Slow fish also cannot travel beyond the remaining swim.
        base = self.device.delay(dt) if opening and self.device else dt
        margin = self.device.margin() if self.device and speed else 0.0
        span = base + min(base, margin / speed) if speed else base
        self.horizon = span * _remaining_fraction(_SWIM_SECONDS, self.swimming_s, span)
        return self.horizon

    def carry(self, velocity: XY, swimming_s: float, dt: float, max_lead: float) -> None:
        """A single pre-zoom speed is evidence for this push only, never a new measurement."""
        self.swimming_s = swimming_s + dt
        speed = math.hypot(*velocity)
        if not speed:
            self.ahead = (0.0, 0.0)
            return
        self.pre_hold_velocity = velocity
        horizon = min(self.forecast_time(dt, speed, opening=True), max_lead / speed)
        self.ahead = velocity[0] * horizon, velocity[1] * horizon

    def observe(
        self, trial: FlickTrial, obs: FlickObservation | None, shift: XY, *, min_speed: float, max_lead: float,
    ) -> None:
        prev = self.last
        initial_velocity, self.pre_hold_velocity = self.pre_hold_velocity, None
        self.last = None
        self.ahead = (0.0, 0.0)
        if obs is not None and obs.association_valid and obs.reticle_state in ("hit", "miss"):
            self.last = obs
            if prev is not None and prev.track_epoch == obs.track_epoch and prev.frame_id + 1 == obs.frame_id:
                origin = prev.fish_xy[0] + shift[0], prev.fish_xy[1] + shift[1]
                self.advance(trial, origin, obs.fish_xy, obs.captured_at - prev.captured_at,
                             min_speed=min_speed, max_lead=max_lead, patrol_velocity=initial_velocity)
                return
        self.velocity = None
        self.swimming_s = self.resting_s = 0.0

    def advance(
        self, trial: FlickTrial, origin: XY, current: XY, dt: float, *,
        min_speed: float, max_lead: float, patrol_velocity: XY | None = None, opening: bool = False,
    ) -> None:
        """Measure a displacement after projecting the old point into the current camera."""
        old_v, self.velocity = self.velocity, None
        self.ahead = (0.0, 0.0)
        x0, y0 = origin
        x, y = current
        dx, dy = x - x0, y - y0
        limit = POND_MAX_INTERVAL
        if self.device and trial.pending and trial.pending.before.captured_at == self.first_at:
            # A single uninterrupted first push includes command splitting
            # and camera settling. It is not a gap in the patrol track.
            limit = max(limit, 2 * self.device.delay(POND_MAX_INTERVAL))
        if not 0.04 <= dt <= limit or math.hypot(dx, dy) > POND_MAX_SPEED * dt:
            self.swimming_s = self.resting_s = 0.0
            return
        if math.hypot(dx, dy) < min_speed * dt:
            self.resting_s += dt
            self.swimming_s = 0.0
            return

        # Invert the same midpoint response used to plan a flick. Express local
        # displacement in centre-screen pixels, not absolute world coordinates.
        # Device sensitivity cancels in the ratio. Cold axes use identity.
        ax, ay = trial.frozen
        z = plan_z(y0, y, trial.frame_h)
        use_y = not trial.uncertain[1] and ay.confidence(z) > 0
        coupling = ax.coupling if use_y and ax.confidence(0) and not trial.uncertain[0] else 0.0
        shear = coupling * ((x0 + x) / (2 * trial.frame_w) - 0.5)
        center = ay.predict(0)[0] if use_y else 1.0
        vx = (dx - shear * dy) / dt
        vertical = center / ay.predict(z)[0] if use_y else 1.0
        vy = dy / dt * vertical
        if patrol_velocity is not None:
            px, py = patrol_velocity
            old_v = px - shear * py, py * vertical
        self.velocity = (vx, vy)
        # With just one displacement the midpoint minimizes worst-case error
        # between stopping now and swimming for one more observation interval.
        # Then keep only the speed supported by both intervals along the new
        # heading. A reversal cancels lead immediately.
        if old_v is None:
            # Never invent a heading while stopped. Once actual movement is
            # seen, a long preceding pause makes a restart more plausible.
            fraction = 1.0 - 0.5 * _remaining_fraction(_REST_SECONDS, self.resting_s, dt)
        else:
            fraction = min(1.0, max(0.0, (old_v[0] * vx + old_v[1] * vy) / (vx * vx + vy * vy)))
        self.swimming_s = self.swimming_s + dt if fraction else dt
        self.resting_s = 0.0
        horizon = fraction * self.forecast_time(dt, math.hypot(dx, dy) / dt, opening=opening)
        ly = vy * horizon
        if use_y:
            ly *= ay.predict(plan_z(y, y + ly, trial.frame_h))[0] / center
        # Solve lx = vx*t + coupling*((x + lx/2)/width - .5)*ly.
        denom = 1 - coupling * ly / (2 * trial.frame_w)
        if denom <= 0:
            return
        lx = (vx * horizon + coupling * (x / trial.frame_w - 0.5) * ly) / denom
        length = math.hypot(lx, ly)
        if length > 0 and math.isfinite(length):
            scale = min(1.0, max_lead / length)
            self.ahead = lx * scale, ly * scale


@dataclass
class FlickTrial:
    frozen: tuple[Axis, ...]
    uncertain: tuple[bool, ...]
    best: list[Sample | None] = field(default_factory=lambda: [None, None])
    pending: MotionContext | None = None
    current: FlickObservation | None = None
    epoch: int = 0
    frame_id: int = 0
    frame_h: int = 720
    frame_w: int = 1280
    z: float = 0.0
    pond_motion: PondMotion | None = None

    def perspective(self, start_x: float, aim_x: float, dy: int, scale: float) -> float:
        if not dy or not all(axis.weight for axis in self.frozen):
            return 0.0
        return ((start_x + aim_x) / (2 * self.frame_w) - 0.5) * dy * scale / self.gain(1)

    def gain(self, axis: int) -> float:
        return 1 / self.frozen[axis].predict(self.z if axis else 0.0)[0]

    def confidence(self, axis: int) -> int:
        return 0 if self.uncertain[axis] else self.frozen[axis].confidence(self.z if axis else 0.0)

    def settle(self, after: FlickObservation | None, reason: str = "") -> str:
        m, self.pending = self.pending, None
        self.current = after
        if m is None:
            return ""
        a = m.before
        origin = f"r={a.reticle_xy} f={a.fish_xy} sent={m.sent}"
        if reason or after is None:
            return f"{origin} 跳过：{reason or '无同帧鱼影'}"
        dt = after.captured_at - a.captured_at
        if (not a.association_valid or not after.association_valid or a.track_epoch != after.track_epoch
                or dt <= 0 or after.frame_id <= a.frame_id):
            return f"{origin} 跳过：匹配歧义或目标不连续"
        if a.reticle_state == "red" or after.reticle_state == "red" or m.probing or m.retry:
            return f"{origin} 跳过：红圈/微扫/重试"
        z = plan_z(a.reticle_xy[1], m.aim_y, m.frame_h)
        details = [f"r={a.reticle_xy}->{after.reticle_xy} f={a.fish_xy}->{after.fish_xy} "
                   f"sent={m.sent} dt={dt:.3f} z={z:.4f}"]
        for i, u in enumerate(m.sent):
            if not u:
                continue
            scale = m.vertical_scale if i else 1.0
            d = ((after.reticle_xy[i] - after.fish_xy[i]) - (a.reticle_xy[i] - a.fish_xy[i])) / scale
            # Four independent coordinate readings. Include only speed known
            # before the move, never estimate swimming from this same pair.
            sigma = math.hypot(2.0, m.speed[i] * dt) / scale
            p = m.perspective if not i and m.sent[1] else 0.0
            sample = Sample(u, d, z, m.expected[i] / scale, sigma, m.direct, m.frame_h / scale, p)
            pred = u * self.frozen[i].predict(z if i else 0.0)[0]
            passive = self.frozen[i].coupling * p
            pred += passive
            details.append(f"{'XY'[i]} pred={pred:.2f} D={d:.2f} residual={d-pred:.2f} quality={sample.quality:.4f}")
            if (d - passive) * u <= 0 or not math.isfinite(d) or not sample.quality:
                details.append("无有效同向响应")
                continue
            old = self.best[i]
            if old is None or (sample.direct, sample.quality) > (old.direct, old.quality):
                self.best[i] = sample
        return " ".join(details)


class _CalibrationFile:
    def __init__(self, key: tuple[Literal["coastal", "pond"], int, int], prefix: str = ""):
        from obsyc.agent.runtime_paths import data_directory

        self.key = key
        mode, width, height = key
        self.path = data_directory(app_root()) / "config" / "flick_calibration" / f"{prefix}{mode}-{width}x{height}.json"

    def _write(self, payload: dict[str, object]) -> bool:
        tmp: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=self.path.parent, mode="w", encoding="utf-8", delete=False,
            ) as stream:
                tmp = Path(stream.name)
                json.dump(payload, stream, allow_nan=False)
            os.replace(tmp, self.path)
            tmp = None
            return True
        except (OSError, ValueError):
            return False
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass


class FlickCalibration(_CalibrationFile):
    def metadata(self) -> dict[str, object]:
        return dict(version=_CACHE_VERSION, observer="fish_relative_v1", model="response_affine_xy_v1",
                    mode=self.key[0], content_size=list(self.key[1:]))

    def load(self) -> FlickModel | None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or any(data[k] != v for k, v in self.metadata().items()):
                return None
            if type(data["version"]) is not int or any(type(n) is not int for n in data["content_size"]):
                return None
            if data["x"] is None and data["y"] is None:
                return None
            return FlickModel(Axis.decode(data["x"], False), Axis.decode(data["y"], True))
        except (OSError, ValueError, KeyError, TypeError, RecursionError, ArithmeticError):
            return None

    def save(self, model: FlickModel) -> bool:
        x, y = (asdict(axis) if axis.weight else None for axis in model.axes)
        return self._write(dict(self.metadata(), x=x, y=y))


class AdaptiveCalibration(_CalibrationFile):
    """Persist only confirmed per-axis gains, separately from the fish-relative model."""

    def __init__(self, key: tuple[Literal["coastal", "pond"], int, int]):
        super().__init__(key, "adaptive_")
        self._saved: GainPair = (None, None)

    def load(self) -> GainPair | None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("version") != _ADAPTIVE_VERSION:
                return None
            x, y = data["x"], data["y"]
            for value in (x, y):
                if value is not None and (type(value) not in (float, int) or not 0.5 <= value <= ADAPTIVE_GAIN_MAX):
                    return None
            if x is None and y is None:
                return None
            self._saved = (None if x is None else float(x), None if y is None else float(y))
            return self._saved
        except (OSError, ValueError, KeyError, RecursionError):
            return None

    def save(self, gain: tuple[float, float], observed: tuple[bool, bool]) -> bool:
        # Never promote a default or a previous cancelled cast on an unobserved axis.
        x = gain[0] if observed[0] else self._saved[0]
        y = gain[1] if observed[1] else self._saved[1]
        if any(
            v is not None and not 0.5 <= v <= ADAPTIVE_GAIN_MAX for v in (x, y)
        ):
            return False
        if (x, y) == self._saved:
            return True
        if not self._write(dict(version=_ADAPTIVE_VERSION, x=x, y=y)):
            return False
        self._saved = (x, y)
        return True
