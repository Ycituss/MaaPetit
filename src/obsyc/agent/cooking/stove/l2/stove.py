"""L2 for the stove: what its screen has besides 开始烹饪 and what follows that (``StartVision``). That is the batch
quantity and what the game says of the selected dish.

The detectors are those of ``cooking.vision.CookingVision``, called unchanged. This module
only binds them to one ``Observation`` at a time and turns the input of the earlier auto-cook
loop (``action/cooking.py`` at d1327e0e, since deleted) into closed-loop actions: ``maximize``
ports ``_maximize_batch_quantity``, with the same timings.

``batch`` tells the three states of the batch controls apart on one picture: a count that
reads, controls that are there but do not read, and no control at all, as for a dish below
掌握, which cooks 1 at a time.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import unicodedata

from obsyc.agent.cooking.vision.batch import MAX_BATCH, BarState, Batch
from obsyc.agent.cooking.screen.l2.selected_dish import DishStatus, dish_status, selected_dish
from obsyc.agent.cooking.start.l2.start import StartVision
from obsyc.agent.cooking.vision import CookStartButton, Question
from obsyc.agent.game_view import hud_x
from obsyc.agent.layers.l1 import NOT_SENT, REPEAT_INTERVAL, Command, Observation, Sent
from obsyc.agent.layers.l2.closed_loop import STALE_LOOKS
import cv2
import numpy as np

QUANTITY_MAX_ACTIONS = 6
QUANTITY_CLICK_DELAY = 0.12
QUANTITY_PARK_DX = 84
QUANTITY_DRAG_MS = 180
QUANTITY_DRAG_HOLD_MS = 80
QUANTITY_MIN_DRAG_PX = 12
# The batch bar left of 开始烹饪 (recorded 2026-12-18): − at the left end, + at the right end,
# and the current count in a yellow bubble above the knob ("MAX" above it at the top).
QUANTITY_MINUS_HUD_X = 752
QUANTITY_PLUS_HUD_X = 986
QUANTITY_BAR_LEFT_HUD_X, QUANTITY_BAR_RIGHT_HUD_X = 766, 978
QUANTITY_BUBBLE_DY = (-54, -18)  # bubble rows relative to the button's centre row
# ``set_quantity`` clicks − or + in runs at one point (``BasicOps.click_repeat``), this far apart.
QUANTITY_STEP_DELAY = REPEAT_INTERVAL
# Clicks of − and + in one ``set_quantity``: the blind walk (down to 1, then up) needs at most
# 5 + 4, and the bar is read only within 1 to ``MAX_BATCH``, so from a reading at most 4 are
# needed. A reading never decides more clicks than this.
QUANTITY_MAX_CLICKS = 12
QUANTITY_PASSES = 3  # runs of clicks in one ``set_quantity``
# Batch controls that may be on the cooking screen. A dish below 掌握 (proficiency 0 or 1) has
# none: 开始烹饪 alone, and each cook makes 1 (seen 2026-12-19). Yellow pixels in the band above
# the bar that make the count bubble there, though it may not read:
COUNT_BUBBLE_MIN_AREA = 40
COUNT_BUBBLE_READ_AREA = 120
COUNT_BUBBLE_MAX_WIDTH = 90
BAR_FILL_MIN = 0.3  # share of the track row that is the bar's yellow fill
BAR_BUTTON_MIN = 0.35  # share of the − button's disc that is its bright face
# The pale 可烹饪N份 bubble right above 开始烹饪, shown while a slot list is open (the bar hidden
# then): px above the button searched, and its least width, height and area at 1280x720
# (recorded 2026-12-19: 103x52, 3515 px with its pointer).
PORTION_BUBBLE_ABOVE = 62
PORTION_BUBBLE_MIN = (60, 24, 1200)


@dataclass(frozen=True)
class Quantity:
    """After ``maximize`` or ``set_quantity``: the last observation, its button, the adjustments
    sent, what the game asks if it did on the way, and the batch read off the bar.
    ``state`` is what ``set_quantity`` found on the last picture (``Batch.state``); None from
    ``maximize``, or when a modal ended it."""

    observation: Observation
    button: CookStartButton | None
    actions: int
    warning: Question | None
    count: int | None = None
    state: BarState | None = None


class CookingStoveVision(StartVision):
    """L2 for the cooking screen of the selected dish."""

    # ── detections ──────────────────────────────────────────────────────
    def dish_status(self, observation: Observation, button: CookStartButton | None) -> DishStatus | None:
        """What the game says of the selected dish (``screen.l2.selected_dish``)."""
        return dish_status(self._ops, observation, button)

    def selected_dish(self, observation: Observation, names: Collection[str]) -> str | None:
        """Which of ``names`` the cooking screen says is selected; None when that does not read."""
        return selected_dish(self._ops, observation, names)

    def _count_bubble(self, observation: Observation, button: CookStartButton) -> tuple[int, int, int, int, int] | None:
        """Locate the bright yellow count bubble, retaining faint controls as evidence of a bar."""
        sx = observation.scales[0]
        cy = button.click_point[1]
        x0, x1 = hud_x(QUANTITY_BAR_LEFT_HUD_X, sx), hud_x(QUANTITY_BAR_RIGHT_HUD_X, sx)
        y0, y1 = max(0, cy + QUANTITY_BUBBLE_DY[0]), max(0, cy + QUANTITY_BUBBLE_DY[1])
        band = observation.frame[y0:y1, x0:x1]
        if band.size == 0:
            return None
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        # At the low end of the slider the brown scenery can join the bubble to the left
        # edge of the band. Prefer the saturated fill before admitting dimmer yellows.
        bubble = None
        hue = (hsv[..., 0] >= 15) & (hsv[..., 0] <= 35)
        for saturation, value in ((120, 210), (90, 170)):
            yellow = (hue & (hsv[..., 1] >= saturation) & (hsv[..., 2] >= value)).astype(np.uint8)
            count, _, stats, _ = cv2.connectedComponentsWithStats(yellow)
            if count <= 1:
                continue
            best = max(range(1, count), key=lambda i: stats[i, cv2.CC_STAT_AREA])
            bx, by, bw, bh, area = (int(v) for v in stats[best, :5])
            bubble = x0 + bx, y0 + by, bw, bh, area
            if area >= COUNT_BUBBLE_READ_AREA and bw <= COUNT_BUBBLE_MAX_WIDTH:
                break
        return bubble

    def quantity(self, observation: Observation, button: CookStartButton) -> int | None:
        """The batch size in the bubble above the bar's knob, or None when it cannot be read.
        Only 1 to ``MAX_BATCH`` reads as a count: the bar goes no further, so anything else is a
        misread and counts as unknown."""
        bubble = self._count_bubble(observation, button)
        if bubble is None:
            return None
        bx, by, bw, bh, area = bubble
        if area < COUNT_BUBBLE_READ_AREA or bw > COUNT_BUBBLE_MAX_WIDTH:
            return None
        # Inside the bubble's outline (and above its pointer), which OCR otherwise reads as ⑤.
        inner = (bx + 6, by + 2, max(8, bw - 12), max(8, bh - 9))
        outer = (max(0, bx - 4), max(0, by - 2), bw + 8, bh + 4)
        for roi in (inner, outer):
            for hit in self._ops.read(observation.frame, roi, zoom=2.0, min_score=0.3):
                digits = "".join(ch for ch in unicodedata.normalize("NFKC", hit.text) if ch.isdecimal())
                if digits and 1 <= int(digits) <= MAX_BATCH:
                    return int(digits)
        return None

    def _portion_bubble(self, observation: Observation, button: CookStartButton) -> bool:
        """The pale 可烹饪N份 bubble right above 开始烹饪 (by its shape: a filled pale patch the
        size of the bubble; text alone is too thin to pass)."""
        frame = observation.frame
        sx, sy = observation.scales
        x, y, w, _ = button.box
        top = max(0, y - round(PORTION_BUBBLE_ABOVE * sy))
        x0, x1 = max(0, x - round(20 * sx)), min(frame.shape[1], x + w + round(20 * sx))
        region = frame[top:max(top, y - 2), x0:x1]
        if region.size == 0:
            return False
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        pale = ((hsv[..., 1] <= 60) & (hsv[..., 2] >= 200)).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(pale)
        min_w, min_h, min_area = PORTION_BUBBLE_MIN
        return any(stats[i, cv2.CC_STAT_WIDTH] >= min_w * sx and stats[i, cv2.CC_STAT_HEIGHT] >= min_h * sy
                   and stats[i, cv2.CC_STAT_AREA] >= min_area * sx * sy for i in range(1, count))

    def batch(self, observation: Observation, button: CookStartButton) -> Batch:
        """What the batch controls show on ``observation`` (``Batch``): the count when the bubble
        reads; ``none`` only on positive evidence that there is no control at all (an active
        开始烹饪, no modal, and none of the count bubble, ``+`` and 可烹饪N份). Anything in
        between is ``unread``. Nothing is clicked; the bubble is read only when it is there."""
        count = self.quantity(observation, button)
        if count is not None:
            return Batch("read", count)
        if not button.enabled or self.warning(observation) is not None:
            return Batch("unread")
        bubble = self._count_bubble(observation, button)
        if bubble is not None and bubble[4] >= COUNT_BUBBLE_MIN_AREA:
            return Batch("unread")
        if self.vision.detect_quantity_plus_button(observation.frame, button) is not None:
            return Batch("unread")
        if self._portion_bubble(observation, button):
            return Batch("unread")
        if self._bar_shown(observation, button):
            return Batch("unread")
        return Batch("none", 1)

    def _bar_shown(self, observation: Observation, button: CookStartButton) -> bool:
        """The batch bar itself: its yellow fill along the track, or its bright − button. At the
        most (5, or what the ingredients allow) its + is greyed out, so with the count bubble
        hidden only these tell the bar from none (review of #955; recorded frames: fill 0.96 and
        button 0.65 with the bar, 0 and 0 without it)."""
        sx = observation.scales[0]
        cy = button.click_point[1]
        minus, plus = hud_x(QUANTITY_MINUS_HUD_X, sx), hud_x(QUANTITY_PLUS_HUD_X, sx)
        margin = round(30 * sx)
        frame = observation.frame
        track = frame[max(0, cy - 4):cy + 5, minus + margin:max(minus + margin, plus - margin)]
        disc = frame[max(0, cy - 16):cy + 17, max(0, minus - 16):minus + 17]
        if track.size == 0 or disc.size == 0:
            return False
        hsv = cv2.cvtColor(track, cv2.COLOR_BGR2HSV)
        fill = ((hsv[..., 0] >= 15) & (hsv[..., 0] <= 35) & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 150)).mean()
        disc_hsv = cv2.cvtColor(disc, cv2.COLOR_BGR2HSV)
        bright = ((disc_hsv[..., 2] >= 210) & (disc_hsv[..., 1] <= 70)).mean()
        return bool(fill >= BAR_FILL_MIN or bright >= BAR_BUTTON_MIN)

    # ── commands and closed-loop actions ───────────────────────────────
    # The closed-loop actions below look again themselves when L1 refuses an input as stale, at most
    # ``STALE_LOOKS`` times, and never resend old coordinates.
    def save_screenshot(self, observation: Observation, path: Path, *, mask_uid: bool = True) -> None:
        self._ops.save_screenshot(observation, path, mask_uid=mask_uid)

    def diagnostic(self, reason: str, observation: Observation, details: dict[str, object]) -> None:
        self._ops.diagnostic("cooking_slots", reason, observation, dict(details))

    def _park(self, observation: Observation, plus_point: tuple[int, int]) -> Command:
        """Move the cursor off ``+`` without clicking, so its sprite never hides ``+``."""
        if not self._ops.can_move:
            return NOT_SENT
        scale = min(1.0, max(0.4, float(self.vision.horizontal_scale())))
        return self._ops.move(max(0, plus_point[0] - int(round(QUANTITY_PARK_DX * scale))), plus_point[1],
                              basis=observation)

    def _after_adjust(self, plus_point: tuple[int, int], rest: float) -> Observation | None:
        """The picture after an adjustment. With a cursor to move (foreground input only), it is
        first moved off ``+``, aimed from a picture taken after the click."""
        if self._ops.can_move:
            self._park(self.observe(), plus_point)
            if rest > 0:
                self._ops.wait(rest)
            self._check_stop()
        return self.observe()

    def maximize(self, observation: Observation, button: CookStartButton, *,
                 delay: float = QUANTITY_CLICK_DELAY, budget: int = QUANTITY_MAX_ACTIONS) -> Quantity:
        """Raise the batch to the most the ingredients allow (up to 5): one drag of the slider
        knob to the end of its track, then ``+`` clicks until ``+`` dims or the button changes.
        Each input is aimed from the picture taken after the one before; a stale one (nothing
        sent) is aimed again from a new picture, at most ``STALE_LOOKS`` times."""
        done = 0
        looks = STALE_LOOKS
        delay = max(0.0, delay)
        self._check_stop()
        if budget <= 0 or not button.enabled:
            return Quantity(observation, button, 0, None)
        self._use(observation)
        plus = self.vision.detect_quantity_plus_button(observation.frame, button)
        if plus is None:
            return Quantity(observation, button, 0, None)
        first_rest = min(0.03, delay) if self._ops.can_move else delay
        rest = delay - first_rest
        current: CookStartButton | None = button

        knob = self.vision.detect_quantity_slider_knob(observation.frame, button, plus)
        if knob is not None and knob.drag_end[0] - knob.center[0] >= QUANTITY_MIN_DRAG_PX:
            dragged = self._ops.drag(knob.center, knob.drag_end, duration_ms=QUANTITY_DRAG_MS,
                                     end_hold_ms=QUANTITY_DRAG_HOLD_MS, post_delay=first_rest, basis=observation)
            self._check_stop()
            # Sent or uncertain: look again before pressing +. Not sent: go on with + on this
            # picture. Stale (not sent, the picture out of date): look again too.
            if dragged.stale or dragged.state is not Sent.NOT_SENT:
                if dragged.stale:
                    looks -= 1
                    fresh = self.observe()
                else:
                    done += 1
                    fresh = self._after_adjust(plus.click_point, rest)
                if fresh is None:
                    return Quantity(observation, current, done, None)
                observation = fresh
                warning = self.warning(observation)
                if warning is not None:
                    return Quantity(observation, None, done, warning)
                current = self.button(observation)
                if current is None or not current.enabled:
                    return Quantity(observation, current, done, None)
                plus = self.vision.detect_quantity_plus_button(observation.frame, current)

        while done < budget and plus is not None:
            self._check_stop()
            if current is None or not current.enabled:
                break
            pressed = self._ops.click(*plus.click_point, post_delay=first_rest, basis=observation)
            self._check_stop()
            if pressed.stale:
                if looks <= 0:
                    break  # the picture keeps going out of date: stop here, the layer above looks again
                looks -= 1
                fresh = self.observe()
            else:
                done += 1
                fresh = self._after_adjust(plus.click_point, rest)
            if fresh is None:
                break
            observation = fresh
            warning = self.warning(observation)
            if warning is not None:
                return Quantity(observation, None, done, warning)
            current = self.button(observation)
            if current is None or not current.enabled:
                break
            plus = self.vision.detect_quantity_plus_button(observation.frame, current)
        return Quantity(observation, current, done, None)

    def set_quantity(self, observation: Observation, button: CookStartButton, target: int, *,
                     delay: float = QUANTITY_STEP_DELAY) -> Quantity:
        """Bring the batch to ``target`` with − and +. Each pass works out the difference from the
        count the bubble reads, clicks − or + that many times in one run at one point
        (``click_repeat``, ``delay`` apart, aimed from the picture the count was read on), and
        reads the bubble after the run; one that fell short (a click the game dropped) is
        made up by the next pass, at most ``QUANTITY_PASSES`` in all. When the ingredients allow
        fewer, it ends at the most they allow (+ that no longer moves the bar). An unreadable
        count gets a fresh look before any more input. Only an unreadable initial count can
        start a blind walk down to 1 and back up, at most once in each direction.
        ``count`` is what the bar finally shows, None when it could not be read: this
        only reports, the layer above decides whether that batch may be cooked.

        When ``observation`` shows no batch control at all (``Batch`` ``none``), nothing is
        clicked: it returns at once with ``count`` 1 and ``state`` ``none``.

        At most ``QUANTITY_MAX_CLICKS`` clicks in all; a stale run (nothing sent) is aimed again
        from a new picture, at most ``STALE_LOOKS`` times."""
        target = max(1, min(MAX_BATCH, target))
        done = passes = 0
        looks = STALE_LOOKS
        current: CookStartButton | None = button
        first = self.batch(observation, button)
        if first.state == "none":
            return Quantity(observation, button, 0, None, 1, "none")
        count = first.count
        blind_steps = 0
        while passes < QUANTITY_PASSES and done < QUANTITY_MAX_CLICKS:
            self._check_stop()
            if current is None or not current.enabled or count == target:
                break
            if count is None:
                self._ops.wait(QUANTITY_CLICK_DELAY)
                self._check_stop()
                observation = self.observe()
                warning = self.warning(observation)
                if warning is not None:
                    return Quantity(observation, None, done, warning)
                current = self.button(observation)
                if current is None or not current.enabled:
                    break
                seen = self.batch(observation, current)
                if seen.state == "none":
                    break  # the bar disappeared: let the caller recheck before cooking
                count = seen.count
                if count == target:
                    break
            sx, cy = observation.scales[0], current.click_point[1]
            minus, plus = (hud_x(QUANTITY_MINUS_HUD_X, sx), cy), (hud_x(QUANTITY_PLUS_HUD_X, sx), cy)
            if count is not None:
                point, times = (plus, target - count) if count < target else (minus, count - target)
                if passes:
                    # The last run fell short (a click the game did not take): say so, for the pace.
                    self._ops.log(f"数量条连点后显示 {count} 份，目标 {target} 份，补点第 {passes + 1} 轮。")
            elif not passes:
                point, times = minus, MAX_BATCH
            elif blind_steps:
                point, times = plus, blind_steps
            else:
                break  # never repeat a run on the strength of a count from before that run
            times = min(times, QUANTITY_MAX_CLICKS - done)
            command = self._ops.click_repeat(*point, times=times, interval=delay, basis=observation)
            if command.stale:
                if looks <= 0:
                    break
                looks -= 1
                fresh = self.observe()
            else:
                passes += 1
                done += times  # an uncertain run counts whole: the clicks are bounded either way
                blind_steps = target - 1 if count is None and point == minus and command.sent else 0
                fresh = self._after_adjust(plus, 0.0)
            if fresh is None:
                break
            observation = fresh
            warning = self.warning(observation)
            if warning is not None:
                return Quantity(observation, None, done, warning, None)
            current = self.button(observation)
            if current is None:
                break
            before, count = count, self.quantity(observation, current)
            if command.stale:
                continue
            if command.sent and point == plus and before is not None and count == before and count < target:
                break  # + no longer moves it: the ingredients allow no more
        return Quantity(observation, current, done, None, count, "read" if count is not None else "unread")
