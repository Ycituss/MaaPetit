"""Exercise AppKit on a private pasteboard, never the user's general clipboard."""
import unittest

from obsyc.agent.mac.star_clipboard import AppKit, ClipboardNotice, MacTextClipboard


@unittest.skipIf(AppKit is None, "requires macOS PyObjC")
class StarPasteboardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.board = AppKit.NSPasteboard.pasteboardWithUniqueName()
        self.addCleanup(self.board.releaseGlobally)
        self.clip = MacTextClipboard(self.board)
        self.code = "ABCD1234"

    def test_empty_and_cancelled(self) -> None:
        with self.clip.borrow(self.code):
            self.assertEqual(self.clip.snapshot(expected=self.code), self.code)
        self.assertIsNone(self.clip.snapshot(expected=self.code))
        self.board.setString_forType_("中文🌟", AppKit.NSPasteboardTypeString)
        with self.assertRaises(InterruptedError), self.clip.borrow(self.code):
            raise InterruptedError
        self.assertEqual(self.board.stringForType_(AppKit.NSPasteboardTypeString), "中文🌟")

    def test_new_copy_wins(self) -> None:
        for value in ("new", self.code):
            self.board.clearContents()
            with self.clip.borrow(self.code):
                self.board.clearContents()
                self.board.setString_forType_(value, AppKit.NSPasteboardTypeString)
            self.assertEqual(self.board.stringForType_(AppKit.NSPasteboardTypeString), value)

    def test_preserve_rich_content(self) -> None:
        self.board.setString_forType_("other", AppKit.NSPasteboardTypeString)
        self.board.setString_forType_("<b>other</b>", AppKit.NSPasteboardTypeHTML)
        before = self.board.changeCount()
        with self.assertRaises(ClipboardNotice), self.clip.borrow(self.code):
            self.fail("unexpected write")
        self.assertEqual(self.board.changeCount(), before)

    def test_existing_code_is_read_only(self) -> None:
        self.board.setString_forType_(self.code, AppKit.NSPasteboardTypeString)
        before = self.board.changeCount()
        with self.clip.borrow(self.code):
            self.assertEqual(self.board.changeCount(), before)
        self.assertEqual(self.board.changeCount(), before)


class FakeBoard:
    def __init__(self, value=None):
        self.value = value
        self.sequence = 0
        self.formats = ["public.utf8-plain-text"] if value is not None else []
        self.fail = None

    def changeCount(self):
        return self.sequence

    def pasteboardItems(self):
        return [self] if self.formats else []

    def types(self):
        return self.formats

    def stringForType_(self, kind):
        return self.value

    def declareTypes_owner_(self, formats, owner):
        self.formats = formats
        self.sequence += 1
        self.value = None
        return self.sequence

    def clearContents(self):
        return self.declareTypes_owner_([], None)

    def setString_forType_(self, value, kind):
        if value == self.fail:
            return False
        if kind == "public.utf8-plain-text":
            self.value = value
        return True


class PortablePasteboardTests(unittest.TestCase):
    code = "ABCD1234"

    def test_empty_and_read_only(self):
        board = FakeBoard()
        with MacTextClipboard(board).borrow(self.code):
            self.assertEqual(board.value, self.code)
        self.assertEqual(board.pasteboardItems(), [])
        board = FakeBoard(self.code)
        with MacTextClipboard(board).borrow(self.code):
            pass
        self.assertEqual(board.sequence, 0)

    def test_reject_unsafe_snapshots(self):
        from unittest.mock import patch

        board = FakeBoard("old")
        for items in (None, [board, board], [board]):
            for formats in (None, ["public.utf8-plain-text", "public.html"], ["public.png"]):
                board.formats = formats
                with patch.object(board, "pasteboardItems", return_value=items), self.assertRaises(ClipboardNotice) as exc:
                    with MacTextClipboard(board).borrow(self.code):
                        self.fail()
                if items is None:
                    self.assertIn("权限", str(exc.exception))
        self.assertEqual(board.sequence, 0)
        with self.assertRaises(ClipboardNotice):
            with MacTextClipboard(FakeBoard("x" * 524289)).borrow(self.code):
                self.fail()

    def test_changed_during_read_or_paste(self):
        from unittest.mock import patch

        board = FakeBoard("old")
        with patch.object(board, "changeCount", side_effect=[0, 1]), self.assertRaises(ClipboardNotice):
            with MacTextClipboard(board).borrow(self.code):
                self.fail()
        self.assertEqual(board.sequence, 0)
        for value in ("new", self.code):
            with MacTextClipboard(board).borrow(self.code):
                board.sequence += 1
                board.formats = ["public.utf8-plain-text"]
                board.value = value
            self.assertEqual(board.value, value)

    def test_failed_write_and_stop_restore(self):
        from obsyc.agent.task_control import TaskStopped

        board = FakeBoard("old")
        board.formats.append("NSStringPboardType")
        board.fail = self.code
        with self.assertRaises(OSError), MacTextClipboard(board).borrow(self.code):
            self.fail()
        self.assertEqual(board.value, "old")
        board.fail = None
        with self.assertRaises(TaskStopped), MacTextClipboard(board).borrow(self.code):
            raise TaskStopped("stop")
        self.assertEqual(board.value, "old")
        board.fail = "old"
        with self.assertRaises(TaskStopped), MacTextClipboard(board).borrow(self.code):
            raise TaskStopped("stop")
        board = FakeBoard("old")
        board.fail = "old"
        try:
            raise ValueError
        except ValueError:
            with self.assertRaises(OSError), MacTextClipboard(board).borrow(self.code):
                pass
