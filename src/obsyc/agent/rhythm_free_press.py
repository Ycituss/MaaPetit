"""Free-press heartbeat for 阿莱舞台「节奏挑战」(Petit Planet).

Before a song starts the stage shows the bottom-centre key hints (「按W键，做向上动作」 and
its A/D siblings) and lets the player press A/W/D freely; the hints disappear once the
first LISTEN bar begins. The resident loop watches for them
(``RhythmVision.detect_free_press``) and, while they stay on screen, taps random keys at
a random interval so the user can see auto-rhythm is active. A gesture is one to three
keys: a single tap, a same-key repeat (A-A), or a short combo (W-A-D) whose keys follow
``FREE_PRESS_COMBO_GAP_SEC`` apart. First keys of gestures are drawn from a shuffled bag
of A/W/D, so every key (W included) shows up within every three gestures.
This module is the timing state machine only: no vision, input, or threading dependencies.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
import random

FREE_PRESS_KEYS: tuple[str, ...] = ("A", "W", "D")
# Random gap between heartbeat gestures while the free-press hints stay on screen (s).
FREE_PRESS_INTERVAL_SEC = (0.6, 1.4)
# Delay before the first tap once the phase is confirmed (s).
FREE_PRESS_FIRST_DELAY_SEC = (0.2, 0.5)
# Gap between the keys of one gesture (s): short, like consecutive presses.
FREE_PRESS_COMBO_GAP_SEC = (0.10, 0.18)
# Consecutive matched polls before the phase counts as active (0.1 s polls -> 0.2 s).
FREE_PRESS_CONFIRM_POLLS = 2
# A phase with no matched poll for this long is over (s); a shorter miss streak (an
# animation frame or a transient mismatch) keeps it active.
FREE_PRESS_EXIT_SEC = 1.5
# Gesture length: single key, two keys (same-key repeat or two keys), or three keys.
FREE_PRESS_SINGLE_CHANCE = 0.55
FREE_PRESS_TRIPLE_CHANCE = 0.18
# Within a multi-key gesture, chance the next key repeats the previous one.
FREE_PRESS_REPEAT_CHANCE = 0.5


class RhythmFreePress:
    """Tracks the free-press phase and schedules random heartbeat gestures."""

    def __init__(
        self,
        rng: random.Random | None = None,
        *,
        keys: Sequence[str] = FREE_PRESS_KEYS,
        interval: tuple[float, float] = FREE_PRESS_INTERVAL_SEC,
        first_delay: tuple[float, float] = FREE_PRESS_FIRST_DELAY_SEC,
        combo_gap: tuple[float, float] = FREE_PRESS_COMBO_GAP_SEC,
        confirm_polls: int = FREE_PRESS_CONFIRM_POLLS,
        exit_sec: float = FREE_PRESS_EXIT_SEC,
    ) -> None:
        if not keys:
            raise ValueError("自由按键阶段至少需要一个按键。")
        for name, span in (("间隔", interval), ("首次延迟", first_delay), ("连按间隔", combo_gap)):
            if span[0] <= 0.0 or span[1] < span[0]:
                raise ValueError(f"自由按键{name}必须为正数。")
        self._rng = rng if rng is not None else random.Random()
        self._keys = tuple(keys)
        self._interval = (float(interval[0]), float(interval[1]))
        self._first_delay = (float(first_delay[0]), float(first_delay[1]))
        self._combo_gap = (float(combo_gap[0]), float(combo_gap[1]))
        self._confirm_polls = max(1, int(confirm_polls))
        self._exit_sec = max(0.0, float(exit_sec))
        self._streak = 0
        self._active = False
        self._last_hit_at = 0.0
        self._next_tap_at = 0.0
        self._last_key: str | None = None
        self._bag: list[str] = []
        self._queue: deque[str] = deque()

    @property
    def active(self) -> bool:
        return self._active

    def observe(self, hit: bool, now: float) -> bool:
        """Record one poll (``hit``: free-press hints matched) at ``now``.

        Returns the active state after the poll. Entering the phase schedules the first
        tap after a short delay; a short miss streak does not leave it.
        """
        if hit:
            self._streak += 1
            self._last_hit_at = now
            if not self._active and self._streak >= self._confirm_polls:
                self._active = True
                self._queue.clear()
                self._next_tap_at = now + self._rng.uniform(*self._first_delay)
            return self._active
        self._streak = 0
        if self._active and now - self._last_hit_at >= self._exit_sec:
            self.reset()
        return self._active

    def due(self, now: float) -> bool:
        return self._active and now >= self._next_tap_at

    def pick_key(self) -> str:
        """The next key of the current gesture (starts a new random gesture if idle)."""
        if not self._queue:
            self._queue.extend(self._next_gesture())
        return self._queue[0]

    def mark_tapped(self, now: float, key: str) -> None:
        if self._queue and self._queue[0] == key:
            self._queue.popleft()
        elif key in self._queue:
            self._queue.remove(key)
        self._last_key = key
        if self._queue:
            self._next_tap_at = now + self._rng.uniform(*self._combo_gap)
        else:
            self._next_tap_at = now + self._delay()

    def reset(self) -> None:
        self._streak = 0
        self._active = False
        self._last_hit_at = 0.0
        self._next_tap_at = 0.0
        self._last_key = None
        self._bag.clear()
        self._queue.clear()

    def _delay(self) -> float:
        return self._rng.uniform(*self._interval)

    def _next_gesture(self) -> list[str]:
        roll = self._rng.random()
        if roll < FREE_PRESS_SINGLE_CHANCE:
            length = 1
        elif roll < 1.0 - FREE_PRESS_TRIPLE_CHANCE:
            length = 2
        else:
            length = 3
        keys: list[str] = [self._draw_key(avoid=self._last_key)]
        while len(keys) < length:
            if self._rng.random() < FREE_PRESS_REPEAT_CHANCE:
                keys.append(keys[-1])
            else:
                keys.append(self._rng.choice(self._keys))
        return keys

    def _draw_key(self, avoid: str | None = None) -> str:
        """Draw from a shuffled bag of all keys so each key appears once per cycle."""
        if not self._bag:
            self._bag = list(self._keys)
            self._rng.shuffle(self._bag)
        for index, key in enumerate(self._bag):
            if key != avoid:
                self._bag.pop(index)
                return key
        # Only the avoided key is left: use it rather than bias the bag.
        return self._bag.pop(0)
