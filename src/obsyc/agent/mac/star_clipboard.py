"""Short-lived plain-text pasteboard access for foreground Star Code visits."""
from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from typing import Any

from obsyc.agent.mac.window import AppKit

_TEXT = "public.utf8-plain-text"
_PLAIN = {_TEXT, "public.utf16-external-plain-text", "com.apple.traditional-mac-plain-text", "NSStringPboardType"}
_TRANSIENT = "org.nspasteboard.TransientType"


class ClipboardNotice(OSError):
    """A pasteboard error with a user-facing explanation."""


class MacTextClipboard:
    def __init__(self, board: Any = None) -> None:
        if board is None:
            if AppKit is None:
                raise ClipboardNotice("无法加载 macOS 剪贴板服务。")
            board = AppKit.NSPasteboard.generalPasteboard()
        self.board = board

    def opened(self) -> nullcontext[None]:
        # NSPasteboard offers change counts instead of an exclusive read lock.
        return nullcontext()

    def snapshot(self, *, expected: str) -> str | None:
        items = self.board.pasteboardItems()
        if items is None:
            raise ClipboardNotice("无法读取剪贴板，请检查粘贴权限。")
        if not items:
            if self.board.types():
                raise ClipboardNotice("无法确认剪贴板内容，已取消拜访。")
            return None
        if len(items) == 1:
            types = set(items[0].types() or ())
            if _TEXT in types:
                value = items[0].stringForType_(_TEXT)
                if value is None:
                    raise ClipboardNotice("无法读取剪贴板文本。")
                # Already contains the code: use it without changing any formats.
                if value == expected or types <= _PLAIN:
                    if len(value) > 524288 or len(value.encode("utf-16-le")) > 1024 * 1024:
                        raise ClipboardNotice("剪贴板文本过长，请先保存并复制一段短文本。")
                    return str(value)
        raise ClipboardNotice("剪贴板含非纯文本或多个项目，请先保存并复制一段纯文本后重试。")

    def _write(self, value: str | None, *, transient: bool = False, previous: str | None = None) -> int:
        if value is None:
            return int(self.board.clearContents())
        types = [_TEXT, _TRANSIENT] if transient else [_TEXT]
        sequence = int(self.board.declareTypes_owner_(types, None))
        try:
            if transient and not self.board.setString_forType_("", _TRANSIENT):
                raise OSError("Cannot mark temporary clipboard data")
            if not self.board.setString_forType_(value, _TEXT):
                raise OSError("Cannot write pasteboard")
        except OSError:
            if transient and self.board.changeCount() == sequence:
                self._write(previous)
            raise
        return sequence

    @contextmanager
    def borrow(self, text: str) -> Generator[int]:
        before = int(self.board.changeCount())
        previous = self.snapshot(expected=text)
        if self.board.changeCount() != before:
            raise ClipboardNotice("剪贴板已改变，已取消拜访。")
        if previous == text:
            yield before
            return
        sequence = self._write(text, transient=True, previous=previous)
        active: BaseException | None = None
        try:
            if self.board.changeCount() != sequence or self.snapshot(expected=text) != text:
                raise ClipboardNotice("未能确认剪贴板内容，已取消拜访。")
            yield sequence
        except BaseException as exc:
            active = exc
            raise
        finally:
            # A newer copy wins, even if the text happens to be identical.
            try:
                if self.board.changeCount() == sequence:
                    self._write(previous)
            except OSError:
                if active is None:
                    raise
