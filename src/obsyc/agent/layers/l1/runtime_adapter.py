"""The L1 adapter over a ``Runtime``: the way into the common parts, for every task of the agent.

A task that has a ``Runtime`` of its own (``action/``) puts it over that, and hands it to what it wants to use:

    panel = BackpackPanel(RuntimeOps(runtime))

It goes on using its ``Runtime`` as well. A picture that the common parts took is out of date after any input that went
through there, theirs or the task's own (``Runtime.inputs``), so nothing is aimed from it any more. What goes past the
``Runtime`` nobody counts, such as walking, the camera, or a key held by the input adapter itself: say so with
``invalidate``.

In the packages only ``wiring`` constructs it (``runtime_ops``), once per callback, and hands the same instance to every L2
component of that callback. It is not re-exported from ``obsyc.agent.layers.l1``.

``native_click`` and ``native_wheel`` go through ``native_input``, the foreground Win32 path. They exist on
Windows only; elsewhere both report ``NOT_SENT`` and the caller goes on with its next way.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
import sys
from typing import Any

import cv2

from obsyc.agent.game_view import GameViewport, ocr_roi
from obsyc.agent.img_types import Frame
from obsyc.agent.task_control import TaskStopped, active_session

from .native_input import native_input
from .ops import NOT_SENT, REPEAT_INTERVAL, STALE, Command, Observation, Sent, TextHit

STOPPED = "任务已停止"
WINDOWS = sys.platform == "win32"


def runtime_ops(context: Any) -> "RuntimeOps":
    """The one adapter of a callback, over a ``Runtime`` built from its context."""
    from obsyc.agent.daily.runtime import Runtime

    return RuntimeOps(Runtime(context))


class RuntimeOps:
    """``BasicOps`` backed by a ``Runtime``.

    Observation validity is (host focus generation, inputs of the ``Runtime``, this adapter's invalidation version).
    The first two are read where they are counted and never changed here. The version goes up with every command
    that may have reached the game, sent or uncertain, however it went there.

    An aimed command checks its ``basis`` right before sending (after the stop check) and
    sends nothing when it is no longer current. A focus loss that ``Runtime`` itself waits out
    inside the input call happens after that check: the command then reports ``focus_lost``."""

    def __init__(self, runtime: Any):
        self._rt = runtime
        self._version = 0

    # ── validity ────────────────────────────────────────────────────────
    @staticmethod
    def _focus_generation() -> int:
        session = active_session()
        return session.generation if session is not None else 0

    def _validity(self) -> tuple[int, int, int]:
        return self._focus_generation(), int(getattr(self._rt, "inputs", 0)), self._version

    def is_current(self, observation: Observation) -> bool:
        """No input, focus change or unseen work since ``observation`` was taken. True says
        only that nothing was recorded, not that the picture is unchanged."""
        return observation.validity is not None and bool(observation.validity == self._validity())

    def invalidate(self) -> None:
        """Something L1 cannot see may have changed the screen (a nested call, an interruption, a walk)."""
        self._version += 1

    def _send(self, send: Callable[[], Any], *, held: bool = False, basis: Observation | None = None) -> Command:
        if self.stopped:
            raise TaskStopped(STOPPED)
        if basis is not None and not self.is_current(basis):
            return STALE  # aimed from a picture that no longer holds: nothing goes out
        generation = self._focus_generation()
        try:
            succeeded = bool(send())
        finally:
            # Sent, refused midway or raised: whatever happened, look again before trusting a picture.
            self._version += 1
        focus_lost = self._focus_generation() != generation
        state = Sent.SENT if succeeded else Sent.UNCERTAIN
        return Command(state, released=(succeeded or None) if held else None, focus_lost=focus_lost)

    # ── observation ─────────────────────────────────────────────────────
    @property
    def stopped(self) -> bool:
        return bool(self._rt.stopped)

    def observe(self) -> Observation:
        frame = self._rt.capture()  # waits out a pause or focus loss first, so read validity after it
        viewport = getattr(self._rt, "frame_viewport", None)
        scales = (viewport.horizontal_scale, viewport.vertical_scale) if isinstance(viewport, GameViewport) else (1.0, 1.0)
        return Observation(frame, scales, validity=self._validity())

    # ── commands ────────────────────────────────────────────────────────
    def click(self, x: int, y: int, *, post_delay: float = 0.45, basis: Observation) -> Command:
        return self._send(lambda: self._rt.click(x, y, post_delay=post_delay), basis=basis)

    def click_repeat(self, x: int, y: int, *, times: int, interval: float = REPEAT_INTERVAL,
                     basis: Observation) -> Command:
        """``times`` clicks at one point, each followed by ``interval`` (``BasicOps.click_repeat``).
        The stop and ``basis`` are checked before the first click; a stop between clicks raises
        ``TaskStopped`` (the clicks before it may have landed). A refused click or a focus change
        ends the run early, and the run is then uncertain."""
        if self.stopped:
            raise TaskStopped(STOPPED)
        if not self.is_current(basis):
            return STALE  # aimed from a picture that no longer holds: nothing goes out
        if times <= 0:
            return NOT_SENT
        def tap() -> Any:  # the runtime's answer for one click, true when it went out
            return self._rt.click(x, y, post_delay=interval)

        generation = self._focus_generation()
        sent = 0
        try:
            for index in range(times):
                if index and self.stopped:
                    raise TaskStopped(STOPPED)
                if not tap():
                    break
                sent += 1
                if self._focus_generation() != generation:
                    break  # the game may have seen only some of them, or none: stop and look
        finally:
            self._version += 1
        focus_lost = self._focus_generation() != generation
        state = Sent.SENT if sent == times and not focus_lost else Sent.UNCERTAIN
        return Command(state, focus_lost=focus_lost)

    def click_panel(self, x: int, y: int, *, post_delay: float = 0.45,
                    basis: Observation) -> Command:
        """A hard-coded point in the centred 16:9 panel band (``game_view.click_panel``)."""
        from obsyc.agent.game_view import click_panel

        return self._send(lambda: click_panel(self._rt, x, y, post_delay=post_delay), basis=basis)

    def press(self, key: int | str, *, post_delay: float = 0.08) -> Command:
        return self._send(lambda: self._rt.press_key(key, post_delay=post_delay))

    def _native(self, x: int, y: int, *, wheel: int = 0, basis: Observation) -> Command:
        """Foreground Win32 click or wheel with a borrowed cursor; the retry path.

        The Linux and macOS controllers already send everything to the foreground, so there is no
        second path to retry with: not sent (a stop and a stale ``basis`` still come first)."""
        if not WINDOWS and not self.stopped and self.is_current(basis):
            return NOT_SENT
        return self._send(lambda: native_input(self._rt, x, y, wheel=wheel), basis=basis)

    def native_click(self, x: int, y: int, *, basis: Observation) -> Command:
        return self._native(x, y, basis=basis)

    def wheel(self, x: int, y: int, *, dy: int, ticks: int, basis: Observation) -> Command:
        return self._send(lambda: self._rt.scroll(x, y, dy=dy, steps=ticks, step_interval=0.04, post_delay=0.23),
                          basis=basis)

    def native_wheel(self, x: int, y: int, *, delta: int, basis: Observation) -> Command:
        return self._native(x, y, wheel=delta, basis=basis)

    def drag(self, start: tuple[int, int], end: tuple[int, int], *, duration_ms: int,
             end_hold_ms: int = 0, post_delay: float = 0.22, basis: Observation) -> Command:
        swipe = getattr(self._rt, "swipe", None)
        if not callable(swipe):
            return NOT_SENT
        return self._send(lambda: swipe(*start, *end, duration_ms=duration_ms, end_hold_ms=end_hold_ms,
                                        post_delay=post_delay), held=True, basis=basis)

    @property
    def can_move(self) -> bool:
        """Whether the foreground cursor can be moved without a click (never in background input)."""
        return callable(getattr(self._rt, "move", None)) and not getattr(self._rt, "allow_background", False)

    def move(self, x: int, y: int, *, basis: Observation) -> Command:
        if not self.can_move:
            return NOT_SENT
        return self._send(lambda: self._rt.move(x, y), basis=basis)

    def wait(self, seconds: float) -> None:
        self._rt.sleep(seconds)

    def now(self) -> float:
        """The task clock: pauses with the task (``task_control.task_time``)."""
        from obsyc.agent.task_control import task_time

        return task_time.monotonic()

    # ── operators and side outputs ──────────────────────────────────────
    def read(self, image: Frame, roi: tuple[int, int, int, int], *, zoom: float = 1.0,
             width_scale: float = 1.0, min_score: float = 0.75, anchor: str = "world") -> list[TextHit]:
        """OCR one region. ``zoom`` enlarges the crop first, as ``_ExploreSession.enlarged_text`` does.

        ``anchor="auto"`` reads a reference ROI the way ``Runtime.ocr`` does by default
        (panel, HUD and world placements together); detected boxes stay ``"world"``."""
        left, top, sx, sy = 0, 0, 1.0, 1.0
        if zoom != 1.0:
            x, y, w, h = roi
            left, top, sx, sy = x, y, zoom * width_scale, zoom
            crop = image[y:y + h, x:x + w]
            if crop.size == 0:
                return []
            image = cv2.resize(crop, None, fx=zoom * width_scale, fy=zoom, interpolation=cv2.INTER_CUBIC)
            roi = (0, 0, image.shape[1], image.shape[0])
        hits = ocr_roi(self._rt.ocr, frame=image, roi=roi, anchor="world" if zoom != 1.0 else anchor)

        def place(hit: Any) -> tuple[int, int, int, int] | None:
            box = getattr(hit, "box", None)
            if not isinstance(box, (tuple, list)) or len(box) != 4:
                return None
            bx, by, bw, bh = box
            return round(left + bx / sx), round(top + by / sy), round(bw / sx), round(bh / sy)

        scored = ((str(hit.text), float(getattr(hit, "score", 1.0)), place(hit)) for hit in hits)
        return [TextHit(text, score, box) for text, score, box in scored if score >= min_score]

    def account_key(self, observation: Observation | None = None) -> str | None:
        from obsyc.agent.fishing_stats import detect_account_key

        return detect_account_key(self._rt, (observation or self.observe()).frame)

    def log(self, text: str) -> None:
        self._rt.log(text)

    def diagnostic(self, category: str, reason: str, observation: Observation, details: dict[str, Any]) -> None:
        """Keep a UID-masked failure picture with its details (``Runtime.diagnostic``)."""
        record = getattr(self._rt, "diagnostic", None)
        if callable(record):
            record(category, reason, image=observation.frame, details=details)

    def save_screenshot(self, observation: Observation, path: Path, *, mask_uid: bool = True) -> None:
        """Save the unscaled game picture behind ``observation`` (a fresh capture when the
        controller has none) for the player to keep, with the UID in the corner masked unless
        ``mask_uid`` is false. The phone is closed then: the task has just read its own screen."""
        from obsyc.agent.daily.runtime import capture_original_frame
        from obsyc.agent.diagnostics import save_image

        picture = capture_original_frame(getattr(self._rt, "controller", None), observation.frame)
        if picture is None and not self.stopped:
            picture = self._rt.capture()
        if picture is not None and not self.stopped:
            save_image(path, picture, full_frame=mask_uid, phone_closed=True)

    @contextmanager
    def overlay(self) -> Generator[Callable[..., None], None, None]:
        """Floating progress next to the game window: ``show(text, images=())`` (Windows only)."""
        from .overlay import picture_overlay

        with picture_overlay(self._rt) as show:
            yield show
