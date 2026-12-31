"""Learned apparent-speed bands for casting at moving fish.

The measured value is the fish shadow's apparent speed in screen pixels, not
its real swimming speed, water depth or a game stat.  Two ceilings are learned
from cast outcomes:

* ``direct_max_speed_px_s`` (<=): the reticle may be released directly without
  any screen-space lead;
* ``predict_max_speed_px_s`` (<=, and only when the separate lead switch is on):
  the reticle may lead the target by a bounded amount derived from the range;
* faster than both (or the switch is off): keep aiming/following the shadow at
  its current position and wait until a fresh measurement slows down.

Failures tighten the ceiling of the band that was actually used.  Clean catches
can raise it again by a small step.  The optional multi-frame lead is therefore
bounded by the learned range instead of being applied to every moving shadow.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Literal, cast

from obsyc.agent.cast_aim_defaults import (
    DEFAULT_SPEED_CEILINGS,
    SPEED_DIRECT_CEILING_RATIO,
    SPEED_DIRECT_FLOOR_RATIO,
    SPEED_HARD_FLOOR_PX_S,
    SPEED_MIN_PREDICT_GAP_PX_S,
    default_speed_ceilings,
    default_speed_floors,
)

# _TrackedFish discards single-frame velocity samples above 220 px/s.
INITIAL_DIRECT_SPEED_MAX_PX_S, INITIAL_SPEED_MAX_PX_S = DEFAULT_SPEED_CEILINGS
SPEED_HARD_MAX_PX_S = 220.0
MIN_SPEED_RANGE_PX_S = SPEED_HARD_FLOOR_PX_S
# A single cast never changes a threshold.  Confirmed losses must repeat at
# speeds close to the active boundary; cautious catches need a longer streak.
SPEED_TIGHTEN_STEP_PX_S = 4.0
SPEED_MAX_TIGHTEN_STEP_PX_S = 8.0
SPEED_TIGHTEN_MIN_FAILURES = 3
SPEED_TIGHTEN_BAND_MARGIN_RATIO = 0.20
SPEED_TIGHTEN_MIN_BAND_MARGIN_PX_S = 6.0
SPEED_RELAX_STEP_PX_S = 2.0
SPEED_RELAX_MIN_SUCCESSES = 3
# Do not promote a band from far below its current ceiling: a slow fish cannot
# prove that a much faster shadow can be released safely.
SPEED_RELAX_MARGIN_PX_S = 10.0
MAX_LEAD_S = 0.36
MAX_LEAD_PX = 46.0
# The adaptive lead uses a physical delay estimate instead of the legacy
# gap-derived value.  The first tier keeps a narrow learning range so this
# delay remains a stable per-machine scale.
LEAD_BASE_TIME_S = 0.30
LEAD_MIN_TIME_S = 0.20
LEAD_MAX_TIME_S = 0.50
LEAD_MAX_USABLE_RATIO = 0.85
_EPS = 1e-6
SPEED_CACHE_VERSION = 1
SpeedBand = Literal["unknown", "direct", "predict", "follow"]


@dataclass
class MovingSpeedRange:
    """Per-view learned speed tiers and accumulated evidence."""

    direct_max_speed_px_s: float = INITIAL_DIRECT_SPEED_MAX_PX_S
    predict_max_speed_px_s: float = INITIAL_SPEED_MAX_PX_S
    direct_accepted: int = 0
    predict_accepted: int = 0
    direct_escapes: int = 0
    predict_escapes: int = 0
    direct_near_successes: int = 0
    predict_near_successes: int = 0
    last_direct_speed_px_s: float | None = None
    last_predict_speed_px_s: float | None = None
    last_rejected_speed_px_s: float | None = None
    # Recent positively-confirmed failures near this band's boundary.  A
    # threshold is only allowed to move after several independent records.
    direct_failure_speeds: list[float] = field(default_factory=list)
    predict_failure_speeds: list[float] = field(default_factory=list)
    direct_floor_px_s: float = MIN_SPEED_RANGE_PX_S
    predict_floor_px_s: float = MIN_SPEED_RANGE_PX_S
    # The direct release threshold is intentionally kept near its per-view
    # starting value.  It is the reference for the per-machine delay estimate.
    reference_direct_px_s: float = INITIAL_DIRECT_SPEED_MAX_PX_S
    # Maximum reliable screen lead for this view/direction.  Zero means it has
    # not been measured yet; a probe is then required before predictive casts.
    lead_max_px: float = 0.0
    lead_boundary_px: float = 0.0

    def __post_init__(self) -> None:
        self.direct_floor_px_s = max(
            MIN_SPEED_RANGE_PX_S, float(self.direct_floor_px_s)
        )
        self.predict_floor_px_s = max(
            self.direct_floor_px_s + SPEED_MIN_PREDICT_GAP_PX_S,
            float(self.predict_floor_px_s),
        )
        self.direct_max_speed_px_s = max(
            self.direct_floor_px_s, float(self.direct_max_speed_px_s)
        )
        self.predict_max_speed_px_s = min(
            SPEED_HARD_MAX_PX_S,
            max(
                self.direct_max_speed_px_s + SPEED_MIN_PREDICT_GAP_PX_S,
                self.predict_floor_px_s,
                float(self.predict_max_speed_px_s),
            ),
        )
        self.direct_max_speed_px_s = min(
            self.direct_max_speed_px_s,
            self.predict_max_speed_px_s - SPEED_MIN_PREDICT_GAP_PX_S,
        )
        self.direct_max_speed_px_s = max(
            self.direct_floor_px_s, self.direct_max_speed_px_s
        )
        # The predictive floor is anchored to the direct *learning* floor, the
        # same reference ``apply_learning_floors`` uses.  Tying it to the current
        # direct ceiling made the two entry points disagree after every reload.
        self.predict_floor_px_s = min(
            SPEED_HARD_MAX_PX_S,
            max(self.predict_floor_px_s, self.direct_floor_px_s + SPEED_MIN_PREDICT_GAP_PX_S),
        )
        reference = float(self.reference_direct_px_s)
        if not math.isfinite(reference) or reference <= 0.0:
            reference = self.direct_max_speed_px_s
        self.reference_direct_px_s = max(MIN_SPEED_RANGE_PX_S, reference)
        self.lead_boundary_px = max(0.0, min(MAX_LEAD_PX, float(self.lead_boundary_px)))
        self.lead_max_px = max(0.0, min(MAX_LEAD_PX, float(self.lead_max_px)))
        if self.lead_boundary_px > 0.0:
            self.lead_max_px = min(self.lead_max_px, self.lead_boundary_px)
        # A restored state may carry an old predictive ceiling next to an
        # already-measured lead.  The lead is authoritative, so mirror it now.
        self._sync_predict_track()

    @staticmethod
    def _speed(vx: float, vy: float) -> float | None:
        speed = math.hypot(vx, vy)
        return speed if math.isfinite(speed) else None

    @property
    def predict_ceiling_px_s(self) -> float:
        """Authoritative predictive speed ceiling for steering and learning.

        Once a lead ceiling has been measured it is the single source of truth:
        the largest speed whose required screen lead still fits inside
        ``lead_max_px``.  Until then the learnable ``predict_max_speed_px_s``
        prior stands in.  The legacy ``predict_max_speed_px_s`` field mirrors
        this property whenever the lead ceiling is known.
        """
        if self.lead_max_known:
            ceiling = self.direct_max_speed_px_s + self.lead_max_px / self.lead_time_s
            return min(SPEED_HARD_MAX_PX_S, ceiling)
        return self.predict_max_speed_px_s

    @property
    def probe_max_speed_px_s(self) -> float:
        """Upper bound of the first-probe window while no lead is known yet.

        A probe measures how much screen lead the reticle can hold, so it is
        worth running up to the fastest speed a full, usable lead could
        release.  Faster fish stay in follow and never open a probe that could
        not yield a releasable ceiling.  This keeps the initial window
        independent of a learned predictive prior that may have collapsed to
        only a few px/s above the direct tier.
        """
        usable_lead = MAX_LEAD_PX * LEAD_MAX_USABLE_RATIO
        return min(
            SPEED_HARD_MAX_PX_S,
            self.direct_max_speed_px_s + usable_lead / self.lead_time_s,
        )

    @property
    def max_speed_px_s(self) -> float:
        """Compatibility alias: the absolute ceiling when lead is enabled."""
        return self.predict_ceiling_px_s

    def allows_lead_probe(
        self, vx: float, vy: float, *, lead_enabled: bool = True
    ) -> bool:
        """Whether this measurement should open the first lead probe.

        The probe trigger previously reused the predictive speed prior, which
        could sit only a few px/s above the direct tier and left medium-speed
        fish permanently in follow.  The probe window now spans the whole
        range a fully usable lead could release.
        """
        if not lead_enabled or self.lead_max_known:
            return False
        speed = self._speed(vx, vy)
        if speed is None:
            return False
        return self.direct_max_speed_px_s < speed <= self.probe_max_speed_px_s + _EPS

    def band(self, vx: float, vy: float, *, lead_enabled: bool) -> SpeedBand:
        """Classify a fresh measurement into direct / predict / follow."""
        speed = self._speed(vx, vy)
        if speed is None:
            return "unknown"
        if speed <= self.direct_max_speed_px_s + _EPS:
            return "direct"
        if lead_enabled and speed <= self.predict_ceiling_px_s + _EPS:
            return "predict"
        return "follow"

    @property
    def lead_max_known(self) -> bool:
        return self.lead_max_px > _EPS

    @property
    def lead_time_s(self) -> float:
        """Per-machine lead delay estimate, kept near the direct tier's value."""
        reference = max(MIN_SPEED_RANGE_PX_S, float(self.reference_direct_px_s))
        current = max(MIN_SPEED_RANGE_PX_S, float(self.direct_max_speed_px_s))
        raw = LEAD_BASE_TIME_S * reference / current
        return min(LEAD_MAX_TIME_S, max(LEAD_MIN_TIME_S, raw))

    def _clamp_predict_ceiling(
        self, ceiling: float, *, apply_floor: bool = True
    ) -> float:
        floor = self.direct_max_speed_px_s + SPEED_MIN_PREDICT_GAP_PX_S
        if apply_floor:
            floor = max(floor, self.predict_floor_px_s)
        return round(
            min(SPEED_HARD_MAX_PX_S, max(floor, float(ceiling))), 4
        )

    def _sync_predict_track(self) -> None:
        """Mirror the authoritative predictive ceiling into the legacy field."""
        self.predict_max_speed_px_s = self._clamp_predict_ceiling(
            self.predict_ceiling_px_s
        )

    def _set_predict_ceiling(self, ceiling: float) -> None:
        """Write the authoritative predictive ceiling to whichever track owns it.

        With a measured lead the ceiling is converted back into ``lead_max_px``
        so steering, learning and the legacy speed field cannot drift apart.
        The learning floor still bounds the mirrored prior, but a measured lead
        smaller than that floor is not silently widened by a failed cast.
        """
        if self.lead_max_known:
            ceiling = self._clamp_predict_ceiling(ceiling, apply_floor=False)
            max_lead = MAX_LEAD_PX
            if self.lead_boundary_px > 0.0:
                max_lead = min(max_lead, self.lead_boundary_px)
            lead = (ceiling - self.direct_max_speed_px_s) * self.lead_time_s
            self.lead_max_px = round(max(0.0, min(max_lead, lead)), 4)
            self._sync_predict_track()
            return
        self.predict_max_speed_px_s = self._clamp_predict_ceiling(ceiling)

    def adaptive_band(
        self, vx: float, vy: float, *, lead_enabled: bool
    ) -> SpeedBand:
        """Classify with the measured lead ceiling when it is available.

        Until the first lead ceiling is measured, speeds inside the probe
        window (``direct < speed <= probe_max``) count as predictive so a
        medium-speed fish reaches verification and can open the probe.  The
        narrow learned prior must not park those fish in follow: follow never
        spends a release attempt or a probe, so the ceiling would never be
        measured.  Speeds above the usable full-lead range still follow.
        """
        if (
            lead_enabled
            and not self.lead_max_known
            and self.allows_lead_probe(vx, vy, lead_enabled=True)
        ):
            return "predict"
        return self.band(vx, vy, lead_enabled=lead_enabled)

    def adaptive_offset(
        self, vx: float, vy: float, *, lead_enabled: bool = True
    ) -> tuple[float, float]:
        """Lead from ``(speed - direct) * delay``, bounded by the probed max.

        While a fish is only followable (required lead above the measured
        ceiling), keep half of the maximum lead on the reticle so it remains
        ahead without chasing a target that is still too fast to release.
        """
        speed = self._speed(vx, vy)
        if speed is None or not lead_enabled or speed <= self.direct_max_speed_px_s + _EPS:
            return 0.0, 0.0
        required = max(0.0, speed - self.direct_max_speed_px_s) * self.lead_time_s
        if self.lead_max_known:
            distance = min(self.lead_max_px, required)
        else:
            # Unknown ceiling: follow without inventing a persistent lead.
            return 0.0, 0.0
        if required > self.lead_max_px + _EPS:
            distance = self.lead_max_px * 0.5
        if distance <= _EPS:
            return 0.0, 0.0
        return vx / speed * distance, vy / speed * distance

    def apply_probed_lead_max(self, boundary_px: float) -> None:
        """Record a measured solid-lock boundary with a small safety margin."""
        self.lead_boundary_px = max(0.0, min(MAX_LEAD_PX, float(boundary_px)))
        self.lead_max_px = round(
            min(MAX_LEAD_PX, self.lead_boundary_px * LEAD_MAX_USABLE_RATIO), 4
        )
        self._sync_predict_track()

    def restore_lead_state(self, lead_max_px: float, lead_boundary_px: float) -> None:
        """Restore a per-cast lead snapshot and refresh the mirrored prior."""
        self.lead_max_px = max(0.0, min(MAX_LEAD_PX, float(lead_max_px)))
        self.lead_boundary_px = max(0.0, min(MAX_LEAD_PX, float(lead_boundary_px)))
        if self.lead_boundary_px > 0.0:
            self.lead_max_px = min(self.lead_max_px, self.lead_boundary_px)
        self._sync_predict_track()

    def within_range(self, vx: float, vy: float, *, lead_enabled: bool = True) -> bool:
        """Whether this speed may be released rather than only followed."""
        return self.band(vx, vy, lead_enabled=lead_enabled) in ("direct", "predict")

    def record_solid(
        self,
        vx: float,
        vy: float,
        *,
        band: SpeedBand | None = None,
        lead_enabled: bool = True,
    ) -> SpeedBand:
        """Count a verified solid release and remember which learned tier it used."""
        band = band or self.band(vx, vy, lead_enabled=lead_enabled)
        speed = self._speed(vx, vy)
        if speed is None or band not in ("direct", "predict"):
            return band
        if band == "direct":
            self.direct_accepted += 1
            self.last_direct_speed_px_s = speed
        else:
            self.predict_accepted += 1
            self.last_predict_speed_px_s = speed
        return band

    def record_caught(
        self,
        vx: float,
        vy: float,
        *,
        band: SpeedBand | None = None,
        lead_enabled: bool = True,
    ) -> float | None:
        """Promote the used band after a real catch, requiring repeated success."""
        used = band or self.band(vx, vy, lead_enabled=lead_enabled)
        speed = self._speed(vx, vy)
        if speed is None or used not in ("direct", "predict"):
            return None
        if used == "direct":
            if speed < self.direct_max_speed_px_s - SPEED_RELAX_MARGIN_PX_S:
                self.direct_near_successes = 0
                return self.direct_max_speed_px_s
            self.direct_near_successes += 1
            self.predict_near_successes = 0
            if self.direct_near_successes < SPEED_RELAX_MIN_SUCCESSES:
                return self.direct_max_speed_px_s
            old = self.direct_max_speed_px_s
            ceiling = min(
                max(old, self.predict_ceiling_px_s - SPEED_MIN_PREDICT_GAP_PX_S),
                self.reference_direct_px_s * SPEED_DIRECT_CEILING_RATIO,
            )
            promoted = round(min(ceiling, old + SPEED_RELAX_STEP_PX_S), 4)
            promoted = max(self.direct_floor_px_s, promoted)
            if promoted == old:
                return None
            self.direct_max_speed_px_s = promoted
            self._sync_predict_track()
            self.direct_near_successes = 0
            return self.direct_max_speed_px_s
        self.direct_near_successes = 0
        old = self.predict_ceiling_px_s
        if speed < old - SPEED_RELAX_MARGIN_PX_S:
            self.predict_near_successes = 0
            return self.predict_max_speed_px_s
        self.predict_near_successes += 1
        if self.predict_near_successes < SPEED_RELAX_MIN_SUCCESSES:
            return self.predict_max_speed_px_s
        # A caught prediction may be promoted above the initial 95 px/s ceiling,
        # but never beyond the tracker's hard sample ceiling (220 px/s).
        promoted = round(min(SPEED_HARD_MAX_PX_S, old + SPEED_RELAX_STEP_PX_S), 4)
        if promoted <= old + _EPS:
            return None
        self._set_predict_ceiling(promoted)
        if self.predict_ceiling_px_s <= old + _EPS:
            return None
        self.predict_near_successes = 0
        return self.predict_max_speed_px_s

    @staticmethod
    def _near_boundary(
        speed: float, limit: float, *, require_above: float | None = None
    ) -> bool:
        """Only label failures near the active boundary as a speed problem."""
        if require_above is not None and speed <= require_above + _EPS:
            return False
        margin = max(
            SPEED_TIGHTEN_MIN_BAND_MARGIN_PX_S,
            limit * SPEED_TIGHTEN_BAND_MARGIN_RATIO,
        )
        return speed >= limit - margin - _EPS

    def tighten(
        self,
        vx: float,
        vy: float,
        *,
        band: SpeedBand | None = None,
        lead_enabled: bool = True,
    ) -> bool:
        """Record a positively-confirmed escape; move a threshold only after 3.

        Failures far below the active boundary are ignored because they are not
        evidence that the speed tier itself is unsafe.  Each real failure adds
        one observation; three recent near-boundary failures are required before
        the ceiling moves, and one update is limited to a small step.
        """
        speed = self._speed(vx, vy)
        if speed is None:
            return False
        used = band or self.band(vx, vy, lead_enabled=lead_enabled)
        self.last_rejected_speed_px_s = speed
        if used == "direct":
            self.direct_escapes += 1
            self.direct_near_successes = 0
            if not self._near_boundary(speed, self.direct_max_speed_px_s):
                return False
            failures = self.direct_failure_speeds
            failures.append(round(speed, 4))
            del failures[:-SPEED_TIGHTEN_MIN_FAILURES]
            if len(failures) < SPEED_TIGHTEN_MIN_FAILURES:
                return False
            median_failure = statistics.median(failures)
            old = self.direct_max_speed_px_s
            candidate = min(
                old - SPEED_TIGHTEN_STEP_PX_S,
                median_failure - SPEED_TIGHTEN_STEP_PX_S,
            )
            tightened = max(
                self.direct_floor_px_s,
                old - SPEED_MAX_TIGHTEN_STEP_PX_S,
                candidate,
            )
            tightened = min(old, round(tightened, 4))
            self.direct_max_speed_px_s = tightened
            if self.lead_max_known:
                self._sync_predict_track()
            else:
                self.predict_max_speed_px_s = max(
                    self.predict_max_speed_px_s,
                    tightened + SPEED_MIN_PREDICT_GAP_PX_S,
                )
            changed = tightened < old - _EPS
            if changed:
                failures.clear()
            self.last_rejected_speed_px_s = round(median_failure, 4)
            return changed
        if used == "predict":
            self.predict_escapes += 1
            self.predict_near_successes = 0
            old = self.predict_ceiling_px_s
            if not self._near_boundary(
                speed,
                old,
                require_above=self.direct_max_speed_px_s,
            ):
                return False
            failures = self.predict_failure_speeds
            failures.append(round(speed, 4))
            del failures[:-SPEED_TIGHTEN_MIN_FAILURES]
            if len(failures) < SPEED_TIGHTEN_MIN_FAILURES:
                return False
            median_failure = statistics.median(failures)
            candidate = min(
                old - SPEED_TIGHTEN_STEP_PX_S,
                median_failure - SPEED_TIGHTEN_STEP_PX_S,
            )
            floor = max(
                self.predict_floor_px_s,
                self.direct_max_speed_px_s + SPEED_MIN_PREDICT_GAP_PX_S,
            )
            tightened = max(floor, old - SPEED_MAX_TIGHTEN_STEP_PX_S, candidate)
            tightened = min(old, round(tightened, 4))
            self._set_predict_ceiling(tightened)
            changed = self.predict_ceiling_px_s < old - _EPS
            if changed:
                failures.clear()
            self.last_rejected_speed_px_s = round(median_failure, 4)
            return changed
        return False

    def apply_learning_floors(
        self, direct_floor: float, predict_floor: float
    ) -> None:
        """Enforce this build's relative floors and minimum predictive gap."""
        reference = max(MIN_SPEED_RANGE_PX_S, float(self.reference_direct_px_s))
        self.direct_floor_px_s = max(
            MIN_SPEED_RANGE_PX_S,
            float(direct_floor),
            reference * SPEED_DIRECT_FLOOR_RATIO,
        )
        self.predict_floor_px_s = max(
            self.direct_floor_px_s + SPEED_MIN_PREDICT_GAP_PX_S,
            float(predict_floor),
        )
        self.direct_max_speed_px_s = max(
            self.direct_floor_px_s, self.direct_max_speed_px_s
        )
        self.predict_max_speed_px_s = min(
            SPEED_HARD_MAX_PX_S,
            max(
                self.predict_max_speed_px_s,
                self.direct_max_speed_px_s + SPEED_MIN_PREDICT_GAP_PX_S,
                self.predict_floor_px_s,
            ),
        )
        self.direct_max_speed_px_s = min(
            self.direct_max_speed_px_s,
            self.predict_max_speed_px_s - SPEED_MIN_PREDICT_GAP_PX_S,
            reference * SPEED_DIRECT_CEILING_RATIO,
        )
        self.direct_max_speed_px_s = max(
            self.direct_floor_px_s, round(self.direct_max_speed_px_s, 4)
        )
        self.predict_max_speed_px_s = round(self.predict_max_speed_px_s, 4)
        self.predict_floor_px_s = round(self.predict_floor_px_s, 4)
        if self.lead_max_known:
            self._sync_predict_track()

    @property
    def lead_s(self) -> float:
        """Compatibility alias for the physical per-machine lead delay."""
        return self.lead_time_s

    def offset(
        self, vx: float, vy: float, *, lead_enabled: bool = True
    ) -> tuple[float, float]:
        """Compatibility alias for the bounded physical lead offset."""
        return self.adaptive_offset(vx, vy, lead_enabled=lead_enabled)

    def lead_px(self, vx: float, vy: float, *, lead_enabled: bool = True) -> float:
        dx, dy = self.offset(vx, vy, lead_enabled=lead_enabled)
        return math.hypot(dx, dy)

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["version"] = SPEED_CACHE_VERSION
        return cast(dict[str, object], data)

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> MovingSpeedRange | None:
        if raw.get("version") != SPEED_CACHE_VERSION:
            return None
        try:
            direct = float(str(raw["direct_max_speed_px_s"]))
            predict = float(str(raw["predict_max_speed_px_s"]))
        except (KeyError, TypeError, ValueError):
            return None
        if not (math.isfinite(direct) and math.isfinite(predict)):
            return None
        if not (MIN_SPEED_RANGE_PX_S <= direct <= predict <= 220.0):
            return None
        def integer(name: str) -> int:
            value = raw.get(name, 0)
            return int(value) if isinstance(value, (int, float)) and math.isfinite(value) else 0
        def optional(name: str) -> float | None:
            value = raw.get(name)
            return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None
        def number(name: str, default: float) -> float:
            value = raw.get(name)
            if isinstance(value, (int, float)) and math.isfinite(value):
                return float(value)
            return default
        def speeds(name: str) -> list[float]:
            value = raw.get(name)
            if not isinstance(value, list):
                return []
            result: list[float] = []
            for item in value:
                if isinstance(item, (int, float)) and math.isfinite(item):
                    result.append(round(float(item), 4))
            return result[-SPEED_TIGHTEN_MIN_FAILURES:]
        return cls(
            direct_max_speed_px_s=direct,
            predict_max_speed_px_s=predict,
            direct_accepted=max(0, integer("direct_accepted")),
            predict_accepted=max(0, integer("predict_accepted")),
            direct_escapes=max(0, integer("direct_escapes")),
            predict_escapes=max(0, integer("predict_escapes")),
            direct_near_successes=max(0, integer("direct_near_successes")),
            predict_near_successes=max(0, integer("predict_near_successes")),
            last_direct_speed_px_s=optional("last_direct_speed_px_s"),
            last_predict_speed_px_s=optional("last_predict_speed_px_s"),
            last_rejected_speed_px_s=optional("last_rejected_speed_px_s"),
            direct_failure_speeds=speeds("direct_failure_speeds"),
            predict_failure_speeds=speeds("predict_failure_speeds"),
            direct_floor_px_s=number("direct_floor_px_s", MIN_SPEED_RANGE_PX_S),
            predict_floor_px_s=number("predict_floor_px_s", MIN_SPEED_RANGE_PX_S),
            reference_direct_px_s=number("reference_direct_px_s", direct),
            lead_max_px=number("lead_max_px", 0.0),
            lead_boundary_px=number("lead_boundary_px", 0.0),
        )


class MovingSpeedStore:
    """Per-view atomic persistence under ``config/cast_aim_v2``."""

    def __init__(
        self,
        mode: str,
        content_size: tuple[int, int],
        *,
        sector: str | None = None,
        path: Path | None = None,
    ) -> None:
        if mode not in ("coastal", "pond"):
            raise ValueError(f"Unsupported cast-aim mode: {mode}")
        width, height = content_size
        if width <= 0 or height <= 0:
            raise ValueError("cast-aim content size must be positive")
        self.mode = mode
        self.content_size = (int(width), int(height))
        self.sector = sector
        if path is None:
            from obsyc.agent.runtime_paths import data_directory
            from obsyc.paths import app_root

            suffix = f"-{sector}" if sector else ""
            path = (
                data_directory(app_root())
                / "config"
                / "cast_aim_v2"
                / f"speed-{mode}-{width}x{height}{suffix}.json"
            )
        self.path = Path(path)
        self._saved: MovingSpeedRange | None = None

    def load(self) -> MovingSpeedRange | None:
        self._saved = None
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, Mapping):
            return None
        state = MovingSpeedRange.from_dict(raw)
        if state is not None:
            self._saved = MovingSpeedRange.from_dict(state.to_dict())
        return state

    def default_state(self) -> MovingSpeedRange:
        """Start from the shipped per-view speed bounds for this setup."""
        direct, predicted = default_speed_ceilings(self.mode, self.content_size, self.sector)
        direct_floor, predict_floor = default_speed_floors(
            self.mode, self.content_size, self.sector
        )
        return MovingSpeedRange(
            direct_max_speed_px_s=direct,
            predict_max_speed_px_s=predicted,
            direct_floor_px_s=direct_floor,
            predict_floor_px_s=predict_floor,
            reference_direct_px_s=direct,
        )

    def load_or_default(self) -> MovingSpeedRange:
        """Load learned bounds, or seed them from the shipped snapshot.

        Older files are kept, but are brought up to this build's relative
        floors and minimum predictive gap before they can train further.
        """
        state = self.load()
        if state is None:
            return self.default_state()
        direct, _predicted = default_speed_ceilings(
            self.mode, self.content_size, self.sector
        )
        direct_floor, predict_floor = default_speed_floors(
            self.mode, self.content_size, self.sector
        )
        # The shipped direct threshold is the per-machine reference; learned
        # values remain in a narrow band around it.
        state.reference_direct_px_s = direct
        state.apply_learning_floors(direct_floor, predict_floor)
        return state

    def save(self, state: MovingSpeedRange) -> bool:
        import os
        import tempfile

        if self._saved is not None and self._saved.to_dict() == state.to_dict():
            return True
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(state.to_dict(), ensure_ascii=False, indent=2)
            fd, temporary = tempfile.mkstemp(
                prefix=self.path.name + ".", suffix=".tmp", dir=str(self.path.parent)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                os.replace(temporary, self.path)
            finally:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
            self._saved = MovingSpeedRange.from_dict(state.to_dict())
            return True
        except OSError:
            return False
