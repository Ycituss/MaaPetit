"""Private persistence for the independent cast-aim entry.

The legacy flick cache is deliberately never written here.  A new entry can
read the legacy cache as a one-time seed, but all values learned by the new
entry live under ``config/cast_aim_v2``.
"""
from __future__ import annotations

import math

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Literal, Protocol

from obsyc.agent.flick_calibration import FlickCalibration
from obsyc.paths import app_root

CastAimMode = Literal["coastal", "pond"]
AimGainCacheKey = (
    tuple[CastAimMode, int, int] | tuple[CastAimMode, int, int, str]
)
# Mouse counts per reticle screen pixel depend on the player's DPI, in-game
# sensitivity and display scaling. The legacy flick cache stays capped at 10,
# but the independent entry must accept high-DPI setups too.
CAST_AIM_GAIN_MIN = 0.5
CAST_AIM_GAIN_MAX = 40.0


class AimGainCache(Protocol):
    """Per-mode cache adapter used by the shared per-cast trial lifecycle."""

    @property
    def key(self) -> AimGainCacheKey: ...

    def save(self, gain: tuple[float, float], observed: tuple[bool, bool]) -> bool: ...


def normalize_cast_aim_mode(mode: str) -> CastAimMode:
    if mode not in ("coastal", "pond"):
        raise ValueError(f"Unsupported cast-aim calibration mode: {mode}")
    return mode

CACHE_VERSION = 1
OBSERVER_VERSION = "cast_reticle_v1"


@dataclass(frozen=True)
class GainSeed:
    x: float
    y: float
    observed_x: bool
    observed_y: bool
    source: str


@dataclass(frozen=True)
class GainCacheState:
    x: float | None
    y: float | None
    observed_x: bool
    observed_y: bool
    needs_local: bool = True

    @property
    def complete(self) -> bool:
        """A production-ready cache needs both axes; one-axis fallback is not ready."""
        return self.x is not None and self.y is not None


class CastAimGainStore:
    """Atomic per-mode/viewport gain storage for the new production entry."""

    def __init__(
        self,
        mode: CastAimMode,
        content_size: tuple[int, int],
        *,
        path: Path | None = None,
    ) -> None:
        width, height = content_size
        if mode not in ("coastal", "pond"):
            raise ValueError(f"Unsupported cast-aim calibration mode: {mode}")
        if width <= 0 or height <= 0:
            raise ValueError("cast-aim content size must be positive")
        self.mode = mode
        self.content_size = (int(width), int(height))
        if path is None:
            from obsyc.agent.runtime_paths import data_directory

            path = (
                data_directory(app_root())
                / "config"
                / "cast_aim_v2"
                / f"{mode}-{int(width)}x{int(height)}.json"
            )
        self.path = Path(path)
        self._saved: tuple[float | None, float | None] | None = None
        self._saved_observed: tuple[bool, bool] = (False, False)
        self._saved_needs_local = True

    def load_state(self) -> GainCacheState | None:
        self._saved = None
        self._saved_observed = (False, False)
        self._saved_needs_local = True
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return None
            if type(data.get("version")) is not int or data.get("version") != CACHE_VERSION:
                return None
            if data.get("observer") != OBSERVER_VERSION:
                return None
            if data.get("mode") not in (None, self.mode):
                return None
            if data.get("content_size") not in (None, list(self.content_size)):
                return None
            x, y = data.get("x"), data.get("y")
            observed = data.get("observed", [True, True])
            if not isinstance(observed, list) or len(observed) != 2:
                observed = [True, True]
            observed_x, observed_y = bool(observed[0]), bool(observed[1])
            needs_local = data.get("needs_local", True)
            if not isinstance(needs_local, bool):
                needs_local = True
            for value in (x, y):
                if value is not None and (
                    type(value) not in (int, float)
                    or not CAST_AIM_GAIN_MIN <= float(value) <= CAST_AIM_GAIN_MAX
                ):
                    return None
            if x is None and y is None:
                return None
            self._saved = (None if x is None else float(x), None if y is None else float(y))
            self._saved_observed = (observed_x, observed_y)
            self._saved_needs_local = needs_local
            return GainCacheState(
                self._saved[0], self._saved[1], observed_x, observed_y, needs_local
            )
        except (OSError, ValueError, KeyError, RecursionError):
            return None

    def load(self) -> tuple[float, float] | None:
        """Load complete cached gains; partial caches are reported by load_state."""
        state = self.load_state()
        if state is None or state.x is None or state.y is None:
            return None
        return (state.x, state.y)

    def load_legacy_seed(self) -> GainSeed | None:
        """Read the legacy flick cache without importing or changing its state."""
        try:
            legacy = FlickCalibration((self.mode, *self.content_size)).load()
        except (OSError, ValueError, KeyError):
            return None
        if legacy is None:
            return None
        if isinstance(legacy, tuple):
            x, y = legacy
        else:
            trial = legacy.snapshot()
            try:
                x, y = trial.gain(0), trial.gain(1)
            except (ArithmeticError, IndexError, AttributeError):
                return None
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return None
        x_value, y_value = float(x), float(y)
        if not (math.isfinite(x_value) and math.isfinite(y_value)):
            return None
        if not (0.5 <= x_value <= 10.0 and 0.5 <= y_value <= 10.0):
            return None
        return GainSeed(x_value, y_value, True, True, "legacy_flick_readonly")

    def load_seed(self) -> GainSeed | None:
        state = self.load_state()
        if state is not None:
            return GainSeed(
                state.x if state.x is not None else 3.2,
                state.y if state.y is not None else 3.2,
                state.observed_x,
                state.observed_y,
                "cast_aim_v2",
            )
        return self.load_legacy_seed()

    def save(
        self,
        gain: tuple[float, float],
        *,
        observed: tuple[bool, bool] = (True, True),
        needs_local: bool | None = None,
    ) -> bool:
        if self._saved is None:
            self.load_state()
            if (
                self._saved is None
                and self.path.exists()
                and not (observed[0] and observed[1])
            ):
                # Never overwrite an unreadable existing cache with a one-axis
                # merge that has no loaded value to preserve.
                return False
        previous = self._saved or (None, None)
        previous_observed = self._saved_observed
        local_expected = self._saved_needs_local if needs_local is None else bool(needs_local)
        x = float(gain[0]) if observed[0] else previous[0]
        y = float(gain[1]) if observed[1] else previous[1]
        observed_x = bool(observed[0]) or (previous[0] is not None and previous_observed[0])
        observed_y = bool(observed[1]) or (previous[1] is not None and previous_observed[1])
        if x is not None and not (CAST_AIM_GAIN_MIN <= x <= CAST_AIM_GAIN_MAX):
            return False
        if y is not None and not (CAST_AIM_GAIN_MIN <= y <= CAST_AIM_GAIN_MAX):
            return False
        if x is None and y is None:
            return False
        if (
            self._saved == (x, y)
            and self._saved_observed == (observed_x, observed_y)
            and self._saved_needs_local == local_expected
        ):
            return True
        tmp: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=self.path.parent, mode="w", encoding="utf-8", delete=False,
            ) as stream:
                tmp = Path(stream.name)
                json.dump(
                    {
                        "version": CACHE_VERSION,
                        "observer": OBSERVER_VERSION,
                        "mode": self.mode,
                        "content_size": list(self.content_size),
                        "x": x,
                        "y": y,
                        "observed": [observed_x, observed_y],
                        "needs_local": local_expected,
                    },
                    stream,
                    allow_nan=False,
                )
            os.replace(tmp, self.path)
            tmp = None
            self._saved = (x, y)
            self._saved_observed = (observed_x, observed_y)
            self._saved_needs_local = local_expected
            return True
        except (OSError, ValueError):
            return False
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
