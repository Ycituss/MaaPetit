"""L2 for the faces above the neighbors' pages: which one is chosen, choosing another, and moving them.

They are a list that lies on its side and begins at the left, so ``Walk`` (``layers.l3.coverage``) goes through them as
through any other that shows a part at a time. Two things are particular to it. A face says nothing, its page does, and that
opens only for the chosen one. And the ring round the chosen face goes along with it, so it tells best how far they all went.

Everything is measured on a recording, on the picture without the capture's squeeze, from its middle.
"""

from __future__ import annotations

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l1 import BasicOps, Command, Observation
from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l2.paging import RESTING, Fit, Move, PagedList, Settled, Sign, Way, push, until_still
from obsyc.agent.task_control import TaskStopped

FACE_PITCH, FACE_Y = 63.75, 40
FIRST_FACE, LAST_FACE = -171.5, 166  # where the first one comes to rest, and the last one of more than fit
WHOLE, HALF = 180, 212  # as far right as one is seen whole, and as far as its left half still shows
STRIP, EDGE = (-205, 215), 208  # of the picture, and from where on it fades out
RING = (54, 66)    # its size as it pulses
MOVED = 6.0        # difference of the strip
ALIKE = 14.0       # recorded: up to 12 where the same faces lie over each other, 17 or more where others do
DRAG, DRAG_OFF = 4.5 * FACE_PITCH, FACE_PITCH / 2  # the last one that was in sight stays there: it is the chosen one
WHEEL_TICKS, WHEEL_STEP = 3, 60  # how far a tick goes was not measured here; on other lists it is about that

FACE_TRIES, FACE_LOOKS = 2, 3
LOOK_AGAIN = 0.15
NOT_CHOSEN = "点了友邻的头像，但没有切换过去。"


def ring_place(picture: Frame) -> float | None:
    """Where the middle of the yellow ring round the chosen face is, or None when it is out of sight."""
    left = picture.shape[1] // 2 + STRIP[0] - 25
    blue, green, red = cv2.split(picture[:FACE_Y + 70, left:left + STRIP[1] - STRIP[0] + 50].astype(np.int16))
    yellow = (red > 200) & (green > 165) & (green < 235) & (blue < 140) & (red - blue > 95)
    count, _, stats, _ = cv2.connectedComponentsWithStats(yellow.astype(np.uint8), connectivity=8)
    for x, y, width, height, _ in stats[1:count].tolist():
        if width >= RING[0] and height >= RING[0] and abs(y + 30 - FACE_Y) <= 8:
            # The cursor is yellow, too, and can lie on its lower right part.
            return float(left + x + (width / 2 if width <= RING[1] else 30))
    return None


def face_at(picture: Frame, x: float) -> bool:
    """Whether there is a face around ``x``. Its disc is a little darker than the gaps, or bright."""
    rows = np.r_[FACE_Y - 27:FACE_Y - 20, FACE_Y + 21:FACE_Y + 28]

    def green(near: float, far: float) -> float:
        left, right = round(x + near), round(x + far)
        return float(np.median(picture[rows, left:right, 1])) if 0 <= left < right <= picture.shape[1] else 0.0

    gaps = (green(-34, -29) + green(30, 35)) / 2
    return abs(green(-8, 9) - gaps) >= 2.5


def bare(picture: Frame, x: float) -> bool:
    """Whether nobody's portrait shows around ``x``, nor its left half at the edge. Recorded: its colours are 150 and more off
    each other, those of an empty place 10 at most."""
    part = picture[FACE_Y - 18:FACE_Y + 18, round(x) - 20:min(round(x) + 20, picture.shape[1] // 2 + EDGE)].astype(np.int16)
    return bool(np.percentile(np.abs(part - np.median(part.reshape(-1, 3), axis=0)).max(axis=2), 90) < 40)


def places_beside(picture: Frame, ring: float, step: float, *, right: float = WHOLE) -> list[float]:
    """Where faces can be every ``step`` from the ring, the nearest first, as far ``right`` as that."""
    middle = picture.shape[1] / 2
    return [place for number in range(1, 8)
            if FIRST_FACE - FACE_PITCH / 4 < (place := ring + number * step) - middle <= right]


def without_gap(ring: float, seen: list[float]) -> list[float]:
    """Those of the faces ``seen`` beside the ring that follow it one after the other. The strip has no gaps:
    a face beyond an empty place shows that one there does not stand out, unless it only looks like a face."""
    return [x for number, x in enumerate(seen, 1) if abs(x - ring) < (number + 0.5) * FACE_PITCH]


def strip(picture: Frame) -> Frame:
    middle = picture.shape[1] // 2
    return picture[FACE_Y - 24:FACE_Y + 24, middle + STRIP[0]:middle + STRIP[1]].astype(np.float32)


def moved(before: Frame, after: Frame) -> bool:
    """Whether the strip shows other faces. One of them turns bright under the cursor, so a part of it
    may differ."""
    parts = np.abs(before - after).mean(axis=(0, 2)).reshape(-1, 30).mean(axis=1)
    return bool(np.quantile(parts, 0.7) >= MOVED)


def laid_over(before: Frame, after: Frame) -> list[Fit]:
    """Every way that the faces of two strips can have gone, by how these look laid over each other. Two faces, and half of
    those on both, have to look the same: the cursor may be over one, and the ring round another."""
    width, looks = before.shape[1], dict[int, list[float]]()
    reach = width - round(2 * FACE_PITCH)
    for by in range(-reach, reach + 1):
        off = cv2.absdiff(before[:, max(0, by):width + min(0, by)], after[:, max(0, -by):width - max(0, by)])
        off = cv2.reduce(off, 0, cv2.REDUCE_AVG).mean(axis=(0, 2))
        looks[by] = [float(face.mean()) for face in np.array_split(off, round(off.size / FACE_PITCH))]
    unlike = {by: sorted(each)[max(1, (len(each) - 1) // 2)] for by, each in looks.items()}
    near = range(-round(FACE_PITCH / 4), round(FACE_PITCH / 4) + 1)
    return [Fit(round(by / FACE_PITCH), by, tuple(int(off >= ALIKE) for off in looks[by]), still=abs(by) <= RESTING)
            for by, least in unlike.items() if least < ALIKE and least == min(unlike.get(by + step, least) for step in near)]


class FaceRow(PagedList[Frame]):
    """The faces. Holds only an L1 ``BasicOps``. A page is the whole picture."""

    def __init__(self, ops: BasicOps):
        self._ops = ops
        self._wheel = False  # the wheel moved them when a drag did not

    def check(self) -> None:
        if self._ops.stopped:
            raise TaskStopped("友邻喜好扫描已停止。")

    # ── the row, a part at a time ───────────────────────────────────────
    def scroll(self, seen: Observation, *, upward: bool, other_way: bool, half: bool) -> Move:
        usual, other = (self._way(-1 if upward else 1, half, wheel=wheel) for wheel in (self._wheel, not self._wheel))
        return push(self._ops, seen, (other, usual) if other_way else (usual, other), action="翻动友邻头像")

    def _way(self, on: int, half: bool, *, wheel: bool) -> Way:
        """``on``: 1 to later faces, -1 back to the first."""
        length, ticks = (DRAG / 2, WHEEL_TICKS // 2) if half else (DRAG, WHEEL_TICKS)

        def send(seen: Observation) -> Command:
            self.check()
            middle = seen.uniform().shape[1] / 2
            if wheel:
                return self._ops.wheel(*seen.uniform_point(middle, FACE_Y), dy=-120 * on, ticks=ticks, basis=seen)
            start, end = (seen.uniform_point(middle + side * on * length / 2, FACE_Y) for side in (1, -1))
            return self._ops.drag(start, end, duration_ms=450, end_hold_ms=260, post_delay=0.3, basis=seen)

        turned = ticks * WHEEL_STEP
        return Way(send, Move.about(on * turned, turned / 3) if wheel else Move.about(on * length, DRAG_OFF))

    def prefer_other_way(self) -> None:
        self._wheel = not self._wheel

    def settle(self) -> Settled:
        return until_still(self._ops.observe(), self._next_look, lambda seen: strip(seen.uniform()),
                           lambda before, after: not moved(before, after), most=12)

    def _next_look(self) -> Observation:
        self._ops.wait(LOOK_AGAIN)
        self.check()
        return self._ops.observe()

    def page(self, seen: Observation) -> Frame:
        return seen.uniform()

    def fits(self, before: Frame, after: Frame) -> tuple[Fit, ...]:
        was, now = ring_place(before), ring_place(after)
        if was is None or now is None:
            return tuple(laid_over(strip(before), strip(after)))
        return (Fit(round((was - now) / FACE_PITCH), was - now, still=abs(was - now) <= RESTING),)

    def sign(self, seen: Observation, page: Frame, *, top: bool) -> Sign:
        ring = ring_place(page)
        if ring is None:
            return Sign.NONE
        later = places_beside(page, ring, FACE_PITCH, right=HALF)
        if later and bare(page, later[-1]):
            return Sign.PROOF  # room for one more after the last, and nobody there: all of them are in sight
        off = (ring - page.shape[1] / 2 - (FIRST_FACE if top else LAST_FACE)) % FACE_PITCH
        return Sign.CHANCE if min(off, FACE_PITCH - off) <= RESTING else Sign.NONE

    # ── the chosen one ──────────────────────────────────────────────────
    def choose_first(self) -> bool | None:
        """Choose the first of the faces in sight. False when nothing had to be clicked for it. None when the picture was out
        of date by the time of the click: nothing was sent."""
        observation, ring, before = self._beside(-FACE_PITCH)
        first = observation.uniform().shape[1] / 2 + FIRST_FACE
        if ring is None:
            x = first
        elif before and before[-1] < first + FACE_PITCH / 4:
            x = before[-1]
        elif run := without_gap(ring, before):  # a few faces may stand further right
            x = run[-1]
        else:
            return False
        chosen = self._choose(observation, x)
        if chosen is False:
            raise DetectionFailed(NOT_CHOSEN)
        return chosen

    def choose_next(self) -> int | None:
        """Choose the face after the chosen one. Returns how much further it is: more than 1 when one between them does not
        stand out, and 0 when none is in sight. None as in ``choose_first``."""
        observation, ring, after = self._beside(FACE_PITCH)
        if ring is None:
            raise DetectionFailed("没有找到当前选中的友邻头像。")
        if not after:
            return 0
        chosen = self._choose(observation, after[0])
        if chosen:
            return round((after[0] - ring) / FACE_PITCH)
        if chosen is False and without_gap(ring, after):
            raise DetectionFailed(NOT_CHOSEN)
        return None if chosen is None else 0  # beyond an empty place something may only look like a face

    def _beside(self, step: float) -> tuple[Observation, float | None, list[float]]:
        """A picture, where the ring is in it (None when it is out of sight), and the faces on one side of
        it, the nearest first. A look may miss a face: while a place looks empty it takes more of them,
        and the one that shows most counts."""
        best: tuple[Observation, float | None, list[float]] | None = None
        for _ in range(FACE_LOOKS):
            self.check()
            observation = self._ops.observe()
            picture = observation.uniform()
            ring = ring_place(picture)
            places = [] if ring is None else places_beside(picture, ring, step)
            seen = [place for place in places if face_at(picture, place)]
            if best is None or best[1] is None or len(seen) > len(best[2]):
                best = observation, ring, seen
            if ring is not None and len(seen) == len(places):
                break
            self._ops.wait(LOOK_AGAIN)
        assert best is not None
        return best

    def _choose(self, observation: Observation, x: float) -> bool | None:
        """Click the face at ``x`` of this picture until the ring is round it. False when that does not
        help. None when a click is refused because the picture is out of date: the face has to be found
        in a new one."""
        for _ in range(FACE_TRIES):
            self.check()
            if self._ops.click(*observation.uniform_point(x, FACE_Y), post_delay=0.25, basis=observation).stale:
                return None
            for _ in range(6):
                self.check()
                observation = self._ops.observe()
                ring = ring_place(observation.uniform())
                if ring is not None and abs(ring - x) <= FACE_PITCH / 4:
                    return True
                self._ops.wait(LOOK_AGAIN)
        return False
