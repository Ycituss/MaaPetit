"""Foreground-only auction worker. The parent owns the queue and the clipboard."""
from __future__ import annotations

import ctypes
import random
import sys
import time
from types import SimpleNamespace
from typing import Literal

from obsyc.agent.navigation.models import NavigationError
from obsyc.agent.story_auction_vision import AuctionOCR, View, inspect_frame

Interval = tuple[float, float]


class Paused(Exception):
    pass


def exchange(event: str) -> int:
    # The desktop replies only while the original game window is in front.
    print(event, flush=True)
    reply = sys.stdin.readline().strip()
    if not reply.isdecimal():
        raise Paused
    return int(reply)


def observe(runtime) -> View:
    exchange("check")
    view = inspect_frame(
        runtime.capture(),
        runtime.read_text,
        vertical_scale=getattr(runtime, "capture_vertical_scale", 1.0),
    )
    runtime.report_regions(view)
    return view


def run(runtime, sequence, solo: Interval, free: Interval) -> None:
    next_send = 0.0
    last_clock = time.monotonic()
    previous = View()
    stable = 0
    entered_free = False
    status = ""
    while True:
        view = observe(runtime)
        now = time.monotonic()
        if view.clock:
            last_clock = now
        elif now - last_clock > 6:
            raise Paused("noTimer")
        phase = view.phase
        same = previous.phase == phase and previous.field == view.field
        stable = stable + 1 if same else 1
        previous = view
        # The skip button can disappear briefly during a transition. Require
        # sustained evidence before switching intervals or ending a free round.
        required = 4 if phase == "free" or entered_free else 2
        if phase is None or view.field == "unknown":
            if status != "waiting":
                exchange("waiting")
                status = "waiting"
        elif stable >= required:
            if entered_free and phase == "solo":
                raise Paused
            entered_free |= phase == "free"
            if view.field == "filled":
                raise Paused("inputBlocked")
            if phase != status:
                exchange(phase)
                status = phase
            if view.field == "empty" and now >= next_send and runtime.keyboard_ready():
                sent_at = send_one(runtime, sequence, view)
                next_send = sent_at + random.uniform(*(solo if phase == "solo" else free))
                stable = 0
        runtime.sleep(.15)


def wait_field(runtime, initial: View, target: Literal["empty", "filled"], *, attempts: int, failure: str) -> None:
    """Wait through rendering gaps, but never act across a known turn change."""
    matches = 0
    for _ in range(attempts):
        runtime.sleep(.09)
        view = observe(runtime)
        if runtime.stopped or view.field == "locked" or (view.phase and view.phase != initial.phase):
            raise Paused("inputBlocked")
        if view.phase is None or view.field == "unknown":
            matches = 0
            continue
        if not view.input_point or not initial.input_point or any(
            abs(a-b) > 8 for a, b in zip(view.input_point, initial.input_point)
        ):
            raise Paused("inputBlocked")
        if target == "empty" and view.field == "filled" and failure == "inputBlocked":
            raise Paused("inputBlocked")
        matches = matches + 1 if view.field == target else 0
        if matches >= 2:
            return
    raise Paused(failure)


def send_one(runtime, sequence, view: View) -> float:
    if not view.phase or view.field != "empty" or not view.input_point:
        raise Paused("inputBlocked")
    exchange("check")
    if runtime.stopped or not runtime.keyboard_ready() or not runtime.click(*view.input_point, post_delay=.05):
        raise Paused("inputBlocked")
    wait_field(runtime, view, "empty", attempts=6, failure="inputBlocked")
    stamp = exchange("paste")
    if runtime.stopped or not runtime.keyboard_ready():
        raise Paused("inputBlocked")
    if sequence() != stamp:
        raise Paused("clipboardChanged")
    with runtime.pressed_keys(("paste_modifier",)):
        if sequence() != stamp:
            raise Paused("clipboardChanged")
        if runtime.stopped or not runtime.press_key("V", post_delay=0):
            raise Paused("pasteFailed")
    wait_field(runtime, view, "filled", attempts=10, failure="pasteFailed")
    exchange("check")
    if sequence() != stamp:
        raise Paused("clipboardChanged")
    if runtime.stopped or not runtime.keyboard_ready():
        raise Paused("inputBlocked")
    # Reserve this line before pressing Enter. On interruption the desktop must
    # ask the player to resolve it instead of silently retrying or skipping it.
    exchange("confirming")
    if runtime.stopped or sequence() != stamp or not runtime.press_key("Enter", post_delay=0):
        raise Paused("sendFailed")
    sent_at = time.monotonic()
    wait_field(runtime, view, "empty", attempts=14, failure="sendFailed")
    exchange("sent")
    return sent_at


def main(hwnd: int, solo: Interval, free: Interval) -> None:
    from obsyc.controller import Win32Controller
    from obsyc.define import LoggingLevelEnum, ObsycWin32ScreencapMethodEnum
    from obsyc.tasker import Tasker
    from obsyc.agent.daily.runtime import Runtime
    from obsyc.agent.game_keys import GameKeys, parse_key
    from obsyc.agent.mouse_guard import is_any_key_down

    class AuctionKeys(GameKeys):
        def get(self, name: str):
            if name == "paste_modifier":
                return parse_key("LCtrl")
            return super().get(name)

    user = ctypes.WinDLL("user32", use_last_error=True)
    user.GetForegroundWindow.restype = ctypes.c_void_p
    user.GetClipboardSequenceNumber.restype = ctypes.c_uint
    modifiers = tuple(parse_key(key).code for key in ("Ctrl", "Alt", "Shift", "Enter"))

    class AuctionRuntime(Runtime):
        read_text: AuctionOCR
        last_regions: str = ""

        def report_regions(self, view: View) -> None:
            empty = (0, 0, 0, 0)
            coords = (*(view.timer or empty), *(view.composer or empty))
            message = "regions:" + ",".join(map(str, coords))
            if message != self.last_regions:
                exchange(message)
                self.last_regions = message

        @property
        def stopped(self) -> bool:
            return int(user.GetForegroundWindow() or 0) != hwnd

        def keyboard_ready(self) -> bool:
            return is_any_key_down(modifiers) is False

    Tasker.set_stdout_level(LoggingLevelEnum.Off)
    Tasker.set_log_dir("")
    Tasker.set_save_on_error(False)
    screencap = int(ObsycWin32ScreencapMethodEnum.Background | ObsycWin32ScreencapMethodEnum.Foreground)
    controller = Win32Controller(hwnd, screencap)
    controller.set_screenshot_target_short_side(720)
    if not controller.post_connection().wait().succeeded:
        raise Paused
    context = SimpleNamespace(tasker=SimpleNamespace(controller=controller), get_node_data=lambda _: None)
    runtime = AuctionRuntime(context)
    runtime.game_keys = AuctionKeys()
    runtime.read_text = AuctionOCR(controller)
    run_worker(runtime, user.GetClipboardSequenceNumber, solo, free)


def run_worker(runtime, sequence, solo: Interval, free: Interval) -> None:
    try:
        run(runtime, sequence, solo, free)
    except NavigationError as exc:
        if runtime.stopped:
            raise Paused("focusLost") from exc
        print(f"story_auction worker error: {exc}", file=sys.stderr, flush=True)
        raise Paused("automation") from exc


if __name__ == "__main__":
    try:
        main(int(sys.argv[1]), (float(sys.argv[2]), float(sys.argv[3])),
             (float(sys.argv[4]), float(sys.argv[5])))
    except Paused as exc:
        print(str(exc) or "paused", flush=True)
