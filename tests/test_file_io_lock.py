"""Cross-process file lock helper shared by the agent's JSON stores."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from obsyc.agent import file_io
from tests._fake_msvcrt import FakeMsvcrt


class ProcessFileLockTest(unittest.TestCase):
    """Exercise the shared lock helper platform branches."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.lock = Path(self.dir.name) / "config" / "store.lock"

    def tearDown(self):
        self.dir.cleanup()

    def hold(self, fake, **kwargs):
        with patch.object(file_io, "_WINDOWS", True), patch.dict(sys.modules, {"msvcrt": fake}):
            with file_io.process_file_lock(self.lock, **kwargs):
                return self.lock.read_bytes()

    def test_marker_true_writes_one_byte_before_locking(self):
        fake = FakeMsvcrt()
        self.assertEqual(self.hold(fake), b"0")
        self.assertEqual(fake.calls, [(FakeMsvcrt.LK_LOCK, 1, 0, 1), (FakeMsvcrt.LK_UNLCK, 1, 0, 1)])

    def test_a_lock_that_is_held_is_an_os_error(self):
        fake = FakeMsvcrt(held=True)
        with patch.object(file_io, "_WINDOWS", True), patch.dict(sys.modules, {"msvcrt": fake}):
            with self.assertRaises(OSError) as raised:
                with file_io.process_file_lock(self.lock):
                    pass
        self.assertEqual(raised.exception.errno, 36)

    def test_marker_true_does_not_append_to_an_existing_lock_file(self):
        fake = FakeMsvcrt()
        self.hold(fake)
        self.hold(fake)
        self.assertEqual(self.lock.read_bytes(), b"0")
        self.assertEqual(self.lock.stat().st_size, 1)

    def test_body_exception_still_unlocks(self):
        fake = FakeMsvcrt()
        with patch.object(file_io, "_WINDOWS", True), patch.dict(sys.modules, {"msvcrt": fake}):
            with self.assertRaises(RuntimeError):
                with file_io.process_file_lock(self.lock):
                    raise RuntimeError("body failed")
        self.assertEqual(fake.calls[-1][0], FakeMsvcrt.LK_UNLCK)


if __name__ == "__main__":
    unittest.main()
