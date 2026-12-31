"""One bounded latest-frame mailbox. Never capture, focus or operate the game here."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
from threading import Event, Lock, Thread
import time

from obsyc.agent.client_events import _write_event_line
from obsyc.agent.navigation.models import GameWindowClosed
from obsyc.agent.runtime_paths import data_directory
from obsyc.agent.task_control import TaskStopped
from obsyc.paths import app_root

from .session import Session
from .vision import Matcher


def report(data):
    # One stdout record, demultiplexed by the resident client before logging.
    # No frames, account or search text leave the worker.
    _write_event_line("__OBSYC_LABELS_V1__" + json.dumps(data, ensure_ascii=False, separators=(",", ":")))


class ResidentLabels:
    def __init__(self, hwnd: int, pairs: bool):
        self.hwnd = hwnd
        self.pairs = pairs
        self.interval = 0.20
        self.stop = Event()
        self.lock = Lock()
        self.latest = None
        self.failure = None
        self.thread = Thread(target=self._run, name="resident-labels", daemon=True)

    def start(self):
        self.thread.start()

    def submit(self, frame):
        with self.lock:
            self.latest = (time.monotonic(), frame)

    def check(self):
        if isinstance(self.failure, (TaskStopped, GameWindowClosed)):
            raise self.failure
        if self.failure:
            raise RuntimeError("物品名识别已停止，请检查图标包和窗口设置") from self.failure

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join()
        report(None)

    def _checkpoint(self):
        if self.stop.is_set():
            raise TaskStopped("物品名识别已停止。")

    def _run(self):
        try:
            from .window import Window
            from obsyc.agent.recipe_hint_window import configure_dpi, restore_dpi

            root = app_root()
            engine = Matcher(root, checkpoint=self._checkpoint)
            self._checkpoint()
            path = data_directory(root) / "config/item-labels-collection.json"
            scanner = Session(root, path, engine, self.pairs, checkpoint=self._checkpoint)
            if self.stop.is_set():
                return
            dpi = configure_dpi()
            try:
                # Never wait for native OCR with a live HWND or a registered
                # shortcut. Only the owner thread touches the Win32 objects.
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="label-scan") as pool:
                    window = Window(self.hwnd)
                    try:
                        self._serve(scanner, window, engine, pool)
                    finally:
                        self.stop.set()
                        window.close()
            finally:
                restore_dpi(dpi)
        except (TaskStopped, GameWindowClosed) as exc:
            self.failure = exc
        except Exception as exc:
            self.failure = exc
            logging.exception("物品名浮窗异常")

    def _serve(self, scanner, window, engine, pool):
        memory = scanner.memory
        last = None
        published = fresh = 0.0
        toggle = 0
        view = pending = None
        mode = scanner.mode
        discard = clear = False
        unsaved = memory.unsaved
        stock = memory.flowers.counts.copy() if memory.flowers else None

        def request_clear():
            nonlocal clear
            clear = True

        def scan(incoming):
            stamp, frame = incoming
            self._checkpoint()
            area, tags = scanner.read(frame)
            return stamp, (area, (frame.shape[1], frame.shape[0]), tags)

        while not self.stop.wait(0.012):
            if not window.exists():
                raise GameWindowClosed("游戏窗口已关闭。")
            now = time.monotonic()
            if window.pump(mode, self.pairs, request_clear):
                toggle += 1
            focused = window.active()
            visible = focused and not window.paused
            # The scanner and its mutable collection belong exclusively to
            # the worker until result() completes. Paint the last snapshot
            # in the meantime, including while the search field has focus.
            if pending is not None and pending.done():
                stamp, result = pending.result()
                pending = None
                if not discard and not clear and not window.editor:
                    fresh, view, mode = stamp, result, scanner.mode
                unsaved = memory.unsaved
                stock = memory.flowers.counts.copy() if memory.flowers else None
            # Keep at most one waiting frame behind a slow recognition.
            with self.lock:
                incoming = self.latest
                if not visible or window.editor or (incoming is not None and incoming[1] is None):
                    self.latest = incoming = None
                    if not visible or not window.editor:
                        discard = True
                elif pending is None:
                    self.latest = None
                else:
                    incoming = None
            if discard or clear:
                view = None
                mode = "-"
            if not window.editor and now - fresh > 0.55:
                view = None
                mode = "-"
            if pending is None:
                if clear:
                    memory.clear()
                    clear = False
                    stock = {} if memory.flowers else None
                    unsaved = memory.unsaved
                if view is None and scanner.mode != "-":
                    scanner.suspend()
                discard = False
                if incoming is not None:
                    pending = pool.submit(scan, incoming)
            if view is None or self.stop.is_set():
                window.hide()
            else:
                area, size, tags = view
                window.paint(area, size, mode, tags, engine.flowers.colors)
            self.interval = 0.04 if mode != "-" else 0.20
            if self.stop.is_set() or now - published < 0.16:
                continue
            state = (
                "paused"
                if window.paused
                else "background"
                if not focused
                else "waiting"
                if view is None
                else mode
            )
            packet = dict(
                state=state,
                toggle=toggle,
                labels=len(view[2]) if view else 0,
                complete=engine.complete,
                unsaved=unsaved,
                keys=sorted(window.conflicts),
                hover=window.hover,
                stock=stock,
            )
            if packet != last or now - published >= 3:
                report(packet)
                published, last = now, packet
