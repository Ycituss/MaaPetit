from __future__ import annotations

import ctypes
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from obsyc.agent import mouse_guard as mg


class _FakeKernel32:
    def __init__(
        self,
        *,
        shm: mg._SharedState,
        open_map_handle: int = 101,
        create_map_handle: int = 102,
        map_ok: bool = True,
        wake_handle: int = 201,
        ack_handle: int = 202,
        on_wake=None,
        on_wait_ack=None,
    ) -> None:
        self.shm = shm
        self.view_addr = ctypes.addressof(shm)
        self.open_map_handle = open_map_handle
        self.create_map_handle = create_map_handle
        self.map_ok = map_ok
        self.wake_handle = wake_handle
        self.ack_handle = ack_handle
        self.on_wake = on_wake
        self.on_wait_ack = on_wait_ack
        self.open_map_calls = 0
        self.open_event_calls: list[str] = []
        self.closed_handles: list[int] = []
        self.unmapped_views: list[int] = []
        self.commands_seen: list[int] = []

    def OpenFileMappingW(self, _access: int, _inherit: bool, _name: str) -> int:
        self.open_map_calls += 1
        return self.open_map_handle

    def CreateFileMappingW(self, *_args) -> int:
        return self.create_map_handle

    def MapViewOfFile(self, *_args) -> int:
        return self.view_addr if self.map_ok else 0

    def UnmapViewOfFile(self, view: int) -> int:
        self.unmapped_views.append(view)
        return 1

    def OpenEventW(self, _access: int, _inherit: bool, name: str) -> int:
        self.open_event_calls.append(name)
        if name.endswith("_wake"):
            return self.wake_handle
        if name.endswith("_ack"):
            return self.ack_handle
        return 0

    def CreateEventW(self, _attrs, _manual: bool, _initial: bool, name: str) -> int:
        if name.endswith("_wake"):
            return self.wake_handle
        if name.endswith("_ack"):
            return self.ack_handle
        return 0

    def ResetEvent(self, _handle: int) -> int:
        return 1

    def SetEvent(self, handle: int) -> int:
        if handle == self.wake_handle:
            self.commands_seen.append(int(self.shm.command))
            if self.on_wake is not None:
                self.on_wake(self.shm)
        return 1

    def WaitForSingleObject(self, handle: int, _timeout_ms: int) -> int:
        if handle == self.ack_handle and self.on_wait_ack is not None:
            self.on_wait_ack(self.shm)
        return mg._WAIT_OBJECT_0

    def CloseHandle(self, handle: int) -> int:
        self.closed_handles.append(handle)
        return 1


class _FakeProc:
    def __init__(self, exit_code: int | None = None) -> None:
        self.exit_code = exit_code
        self.wait_calls = 0
        self.terminate_calls = 0

    def poll(self) -> int | None:
        return self.exit_code

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls += 1
        return 0 if self.exit_code is None else self.exit_code

    def terminate(self) -> None:
        self.terminate_calls += 1
        self.exit_code = -1


class NativeMouseGuardStateMachineTests(unittest.TestCase):
    def _make_shm(self, *, magic: int = mg._SHM_MAGIC, version: int = mg._SHM_VERSION) -> mg._SharedState:
        shm = mg._SharedState()
        shm.magic = magic
        shm.version = version
        shm.cmd_seq = 1
        shm.ack_seq = 1
        return shm

    def test_open_existing_partial_event_failure_cleans_handles_and_marks_unavailable(self) -> None:
        shm = self._make_shm()
        k32 = _FakeKernel32(shm=shm, wake_handle=201, ack_handle=0)

        with (
            patch.object(mg.atexit, "register"),
            patch.object(mg, "_apis", return_value=(object(), k32)),
            patch.dict(mg.os.environ, {"OBSYC_MOUSE_GUARD_CHANNEL": "Local\\TestMG"}),
        ):
            guard = mg._NativeMouseGuard()
            self.assertIsInstance(guard._state, mg._UninitializedGuard)
            self.assertEqual(guard.arm(), "unavailable")
            self.assertIsInstance(guard._state, mg._GuardUnavailable)
            self.assertEqual(k32.open_map_calls, 1)
            self.assertEqual(k32.unmapped_views, [k32.view_addr])
            self.assertEqual(k32.closed_handles, [201, 101])

            # Unavailable state short-circuits without probing Win32 handles again.
            self.assertEqual(guard.arm(), "unavailable")
            self.assertEqual(k32.open_map_calls, 1)

    def test_open_existing_bad_magic_unmaps_and_closes_without_opening_events(self) -> None:
        shm = self._make_shm(magic=0xDEAD)
        k32 = _FakeKernel32(shm=shm)

        with (
            patch.object(mg.atexit, "register"),
            patch.object(mg, "_apis", return_value=(object(), k32)),
            patch.dict(mg.os.environ, {"OBSYC_MOUSE_GUARD_CHANNEL": "Local\\TestMG"}),
        ):
            guard = mg._NativeMouseGuard()
            self.assertEqual(guard.arm(), "unavailable")
            self.assertIsInstance(guard._state, mg._GuardUnavailable)
            self.assertEqual(k32.open_event_calls, [])
            self.assertEqual(k32.unmapped_views, [k32.view_addr])
            self.assertEqual(k32.closed_handles, [101])

    def test_active_channel_lifecycle_and_idempotent_close(self) -> None:
        shm = self._make_shm()

        def _respond(shared: mg._SharedState) -> None:
            cmd = int(shared.command)
            if cmd in (mg._CMD_ARM, mg._CMD_RENEW):
                shared.state = mg._STATE_ARMED
            else:
                shared.state = 0
            shared.ack_seq = shared.cmd_seq

        k32 = _FakeKernel32(shm=shm, on_wake=_respond)

        with (
            patch.object(mg.atexit, "register"),
            patch.object(mg, "_apis", return_value=(object(), k32)),
            patch.dict(mg.os.environ, {"OBSYC_MOUSE_GUARD_CHANNEL": "Local\\TestMG"}),
        ):
            guard = mg._NativeMouseGuard()
            self.assertEqual(guard.arm(lease_ms=300), "armed")
            self.assertIsInstance(guard._state, mg._ActiveGuardChannel)
            assert isinstance(guard._state, mg._ActiveGuardChannel)
            self.assertTrue(guard._state.armed)
            self.assertFalse(guard._state.owns_channel)

            shm.accum_dx = 14
            shm.accum_dy = -9
            self.assertEqual(guard.read_accum_delta(), (14, -9))
            self.assertTrue(guard.renew(lease_ms=400))

            guard.disarm()
            self.assertFalse(guard._state.armed)

            guard.close()
            self.assertIsInstance(guard._state, mg._GuardUnavailable)
            self.assertEqual(k32.commands_seen, [mg._CMD_ARM, mg._CMD_RENEW, mg._CMD_DISARM])
            self.assertEqual(k32.unmapped_views, [k32.view_addr])
            self.assertEqual(k32.closed_handles, [201, 202, 101])
            self.assertEqual(guard.read_accum_delta(), (0, 0))

            # Second close is a safe no-op.
            guard.close()
            self.assertEqual(k32.unmapped_views, [k32.view_addr])
            self.assertEqual(k32.closed_handles, [201, 202, 101])

    def test_deferred_button_down_keeps_channel_open_but_disarmed(self) -> None:
        shm = self._make_shm()

        def _respond(shared: mg._SharedState) -> None:
            shared.state = mg._STATE_DEFERRED_BUTTON_DOWN
            shared.ack_seq = shared.cmd_seq

        k32 = _FakeKernel32(shm=shm, on_wake=_respond)

        with (
            patch.object(mg.atexit, "register"),
            patch.object(mg, "_apis", return_value=(object(), k32)),
            patch.dict(mg.os.environ, {"OBSYC_MOUSE_GUARD_CHANNEL": "Local\\TestMG"}),
        ):
            guard = mg._NativeMouseGuard()
            self.assertEqual(guard.arm(), "deferred_button_down")
            self.assertIsInstance(guard._state, mg._ActiveGuardChannel)
            assert isinstance(guard._state, mg._ActiveGuardChannel)
            self.assertFalse(guard._state.armed)
            self.assertFalse(guard.renew())
            guard.close()

    def test_standalone_spawn_sends_shutdown_on_close_and_handles_dead_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "Obsyc.exe"
            exe.write_bytes(b"header" + mg._CAPABILITY_MARKER + b"tail")

            # Case 1: healthy standalone channel shuts down cleanly on close.
            shm1 = self._make_shm()
            proc1 = _FakeProc(exit_code=None)

            def _respond_ok(shared: mg._SharedState) -> None:
                cmd = int(shared.command)
                shared.state = mg._STATE_ARMED if cmd == mg._CMD_ARM else 0
                shared.ack_seq = shared.cmd_seq

            k32_1 = _FakeKernel32(
                shm=shm1,
                on_wake=_respond_ok,
                on_wait_ack=lambda s: setattr(s, "ack_seq", 1),
            )
            with (
                patch.object(mg.atexit, "register"),
                patch.object(mg, "_apis", return_value=(object(), k32_1)),
                patch.dict(mg.os.environ, {"OBSYC_MOUSE_GUARD_CHANNEL": ""}),
                patch("obsyc.paths.app_root", return_value=root),
                patch.object(mg.subprocess, "Popen", return_value=proc1),
            ):
                guard = mg._NativeMouseGuard()
                self.assertEqual(guard.arm(), "armed")
                guard.close()
                self.assertEqual(
                    k32_1.commands_seen,
                    [mg._CMD_ARM, mg._CMD_DISARM, mg._CMD_SHUTDOWN],
                )
                self.assertEqual(proc1.wait_calls, 1)
                self.assertEqual(k32_1.unmapped_views, [k32_1.view_addr])
                self.assertEqual(k32_1.closed_handles, [201, 202, 102])

            # Case 2: exited helper subprocess triggers auto-close on renew.
            shm2 = self._make_shm()
            proc2 = _FakeProc(exit_code=None)
            k32_2 = _FakeKernel32(
                shm=shm2,
                on_wake=_respond_ok,
                on_wait_ack=lambda s: setattr(s, "ack_seq", 1),
            )
            with (
                patch.object(mg.atexit, "register"),
                patch.object(mg, "_apis", return_value=(object(), k32_2)),
                patch.dict(mg.os.environ, {"OBSYC_MOUSE_GUARD_CHANNEL": ""}),
                patch("obsyc.paths.app_root", return_value=root),
                patch.object(mg.subprocess, "Popen", return_value=proc2),
            ):
                guard = mg._NativeMouseGuard()
                self.assertEqual(guard.arm(), "armed")
                proc2.exit_code = 1
                self.assertFalse(guard.renew())
                self.assertIsInstance(guard._state, mg._GuardUnavailable)
                self.assertEqual(k32_2.commands_seen, [mg._CMD_ARM])
                self.assertEqual(k32_2.unmapped_views, [k32_2.view_addr])
                self.assertEqual(k32_2.closed_handles, [201, 202, 102])
                self.assertEqual(guard.arm(), "unavailable")


if __name__ == "__main__":
    unittest.main()
