"""Translate semantic VK keys and capture pixels at the native input boundary."""
from __future__ import annotations

import time

from . import keys, pointer, window


class DoneJob:
    def __init__(self, succeeded):
        self.succeeded = bool(succeeded)

    def wait(self):
        return self


class CaptureJob:
    def __init__(self, job, controller):
        self.job, self.controller = job, controller

    def __getattr__(self, name):
        return getattr(self.job, name)

    def wait(self):
        self.job.wait()
        if self.job.succeeded:
            frame = self.controller.inner.cached_image
            self.controller._cached_image = frame
            if frame is not None and getattr(frame, "size", 0):
                self.controller.frame_size = (frame.shape[1], frame.shape[0])
        return self


class MacController:
    def __init__(self, inner):
        self.inner = inner
        info = inner.info
        self.window_id = info["window_id"]
        identity = window.window_info(self.window_id)
        self.pid = int(identity.get("kCGWindowOwnerPID", 0)) if identity else 0
        self.frame_size = None
        self._cached_image = None
        self.held = set()
        self.buttons = set()
        self.stopped = lambda: False

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def window_alive(self) -> bool:
        info = window.window_info(self.window_id)
        return bool(info and int(info.get("kCGWindowOwnerPID", 0)) == self.pid)

    def ready(self):
        return not self.stopped() and self.window_alive() and window.foreground(self.window_id)

    @property
    def cached_image(self):
        if self._cached_image is not None:
            return self._cached_image
        return self.inner.cached_image

    def post_screencap(self):
        self._cached_image = None
        return CaptureJob(self.inner.post_screencap(), self)

    def to_global(self, x, y):
        rect = window.bounds(self.window_id)
        if not rect:
            return None
        if not self.frame_size:
            frame = self.cached_image
            if frame is not None and getattr(frame, "size", 0):
                self.frame_size = (frame.shape[1], frame.shape[0])
        if not self.frame_size:
            return None
        width, height = self.frame_size
        # GameViewport maps normalized coordinates to capture pixels exactly
        # once. CoreGraphics uses points, so Retina scaling happens here only.
        return (rect[0]+max(0, min(width-1, x))*rect[2]/width,
                rect[1]+max(0, min(height-1, y))*rect[3]/height)

    @staticmethod
    def cursor_modifier(vk: int) -> int:
        # MacGacha exposes the pointer with Command. Keep ordinary Alt/Option
        # presses and explicit non-default bindings unchanged.
        return 0x5B if vk == 0x12 else vk

    def post_key_down(self, key):
        ok = self.ready() and pointer.key(keys.require_cgkeycode(key), True)
        if ok:
            self.held.add(key)
        return DoneJob(ok)

    def post_key_up(self, key):
        ok = pointer.key(keys.require_cgkeycode(key), False)
        if ok:
            self.held.discard(key)
        return DoneJob(ok)

    def post_click_key(self, key, duration=0.045):
        if not self.post_key_down(key).succeeded:
            return DoneJob(False)
        try:
            # Wine/Unity can drop or coalesce a 0ms keyDown+keyUp pair, turning a short tap
            # (e.g. Z to eat) into a stuck key / long-press that opens the quick-food drawer.
            if duration > 0:
                time.sleep(duration)
            ok = self.ready()
        finally:
            released = self.post_key_up(key).succeeded
        return DoneJob(ok and released)

    post_press_key = post_click_key

    def scene_down(self, button=0):
        ok = self.ready() and pointer.button(button, True)
        if ok:
            self.buttons.add(button)
        return DoneJob(ok)

    def post_touch_down(self, x, y, contact=0, pressure=1):
        point = self.to_global(x, y)
        if point is None or not self.ready() or not pointer.move(*point):
            return DoneJob(False)
        return self.scene_down(contact)

    def post_touch_move(self, x, y, contact=0, pressure=1):
        point = self.to_global(x, y)
        held = contact if contact in self.buttons else None
        return DoneJob(point is not None and self.ready() and pointer.move(*point, held=held))

    def post_touch_up(self, contact=0):
        ok = pointer.button(contact, False)
        if ok:
            self.buttons.discard(contact)
        return DoneJob(ok)

    def post_click(self, x, y, contact=0, pressure=1):
        if not self.post_touch_down(x, y, contact, pressure).succeeded:
            return DoneJob(False)
        try:
            time.sleep(.03)
            ok = self.ready()
        finally:
            released = self.post_touch_up(contact).succeeded
        return DoneJob(ok and released)

    def post_swipe(self, x1, y1, x2, y2, duration=300, contact=0, pressure=1):
        if not self.post_touch_down(x1, y1, contact, pressure).succeeded:
            return DoneJob(False)
        duration = max(.08, min(1.5, duration/1000))
        started = time.monotonic()
        ok = False
        try:
            while True:
                progress = min(1, (time.monotonic()-started)/duration)
                if not self.post_touch_move(x1+(x2-x1)*progress, y1+(y2-y1)*progress, contact).succeeded:
                    break
                if progress >= 1:
                    ok = True
                    break
                time.sleep(.016)
        finally:
            released = self.post_touch_up(contact).succeeded
        return DoneJob(ok and released)

    def post_scroll(self, dx, dy):
        return DoneJob(self.ready() and pointer.scroll(dx, dy))

    def post_relative_move(self, dx, dy):
        held = next(iter(self.buttons), None)
        return DoneJob(self.ready() and pointer.relative_move(
            dx, dy, window.bounds(self.window_id), held=held, ready=self.ready))

    def post_input_text(self, text):
        return DoneJob(self.ready() and pointer.text(str(text)))

    def release_all(self):
        for key in list(self.held):
            try:
                self.post_key_up(key)
            except (OSError, RuntimeError, ValueError):
                pass  # retain failed releases for another cleanup attempt
        for button in list(self.buttons):
            try:
                self.post_touch_up(button)
            except (OSError, RuntimeError, ValueError):
                pass
