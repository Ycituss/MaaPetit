"""Game audio capture shared by audio-driven features.

`GameAudioCapture` records what the game plays through WASAPI loopback and hands out
mono 48 kHz blocks of 20 ms. The agent ships no audio package, so WASAPI is called
through `ctypes`; the only dependency is NumPy.

Sources
-------
- ``"process"``: only the game (process loopback through `ActivateAudioInterfaceAsync`
  in its "include process tree" mode, Windows 10 version 2004 (build 19041) or later).
  Music, voice chat and notification sounds from other programs are not captured.
  In tests it covered the target process and its direct children, not grandchildren.
  It paused for 25 to 80 ms when the target's first stream started or its last one ended. When the target
  exits, the stream keeps delivering silence: watch the game process yourself.
- ``"system"``: the default playback device, that is everything the user hears. Used
  when no process id is given, and as the fallback when process loopback cannot be
  opened. ``system_fallback=False`` rules it out in both cases: `start()` then fails.
  A later change of the default device is not followed.

Block contract
--------------
- ``samples``: `BLOCK_SAMPLES` (960) mono float64 samples at `SAMPLE_RATE` (48 kHz),
  clipped to [-1, 1]. They are the mean of all channels, so stereo sound is 12 dB
  lower on a 7.1 device: use relative levels. The array is read-only because every
  reader gets the same object.
- ``index``: counts blocks from 0 and never repeats.
- ``position``: stream position of the first sample, in 48 kHz samples. Within one run
  of continuous audio consecutive blocks are exactly 960 apart; across a gap it jumps
  by the missing time. Use it for sample arithmetic.
- ``t``: `time.perf_counter()` time of the first sample, taken from the audio engine's
  QPC stamps and smoothed; it only ever increases. Within a stream, time differences
  between blocks are right to tens of microseconds. The offset to the sound leaving
  the speakers is unknown and differs by device and source (process loopback stamps
  the same sound 9 to 19 ms later than system loopback, fixed while both streams
  run), so calibrate once per session when absolute alignment with frames or key
  presses matters. The agent's frame times use `time.monotonic()`, a different clock:
  take the times to compare with `time.perf_counter()`.
- ``gap``: this block starts a run: the capture started, the source stopped delivering
  audio for a while, or data was lost. No silence is invented for missing audio, and
  the incomplete block before a gap (under 20 ms) is dropped. A pause under 30 ms is
  only certain three packets later: until then up to 20 ms of audio go out with times
  early by the length of the pause.

Threading
---------
One capture thread sleeps on the stream's WASAPI event, wakes once per audio packet
(typically every 10 ms) and keeps the last ``history_sec`` seconds in a ring. Readers
(`AudioReader`) are independent cursors, safe to use from any thread. `start()` and
`stop()` belong to the owner. Capture errors never propagate to callers: the capture
stops and `error` says why.

Usage::

    from obsyc.agent.game_audio import GameAudioCapture, window_process_id

    with GameAudioCapture(window_process_id(hwnd)) as capture:
        if capture.start(stopped=stopped):
            reader = capture.reader()
            while capture.running and not stopped():
                for block in reader.read(timeout=0.05):
                    handle(block.samples, block.position, block.t)
        if capture.error:
            log(capture.error)

Run ``python -m obsyc.agent.game_audio --help`` for a self-check on this machine.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
import ctypes
from dataclasses import dataclass
from functools import cache
import itertools
import logging
import math
import sys
import threading
import time
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

_LOG = logging.getLogger(__name__)

SAMPLE_RATE = 48_000
BLOCK_SAMPLES = 960
BLOCK_SEC = BLOCK_SAMPLES / SAMPLE_RATE
# Microsoft lists build 20348 for AUDIOCLIENT_ACTIVATION_PARAMS, but process loopback
# works from Windows 10 2004 (19041) in practice. Match OBS and fall back to system
# loopback by default if activation or opening the stream fails.
PROCESS_LOOPBACK_MIN_BUILD = 19041

type Samples = NDArray[np.float64]
type Source = Literal["process", "system"]

# ------------------------------------------------------------------ tunables
# 200 ms WASAPI buffer: rides out Python GC pauses while keeping latency bounded.
_BUFFER_HNS = 2_000_000
# Longest sleep between buffer checks. The stream's event normally ends the wait as
# soon as a packet is ready; the timeout covers an engine that never signals it.
_WAIT_SEC = 0.02
_ACTIVATE_TIMEOUT = 2.0
# Step of the waits in `start()`, so that a stop request is seen in time.
_POLL_SEC = 0.05
# How long `stop()` waits for the thread to release the device.
_STOP_TIMEOUT = 2.0
# A packet waits at most the 200 ms buffer before it is read. Further than this from the
# read time a stamp is not believed on its own, and a packet without a stamp must follow
# a pause. Stamps may also lie ahead of the read time: where they sit differs by 10 ms
# and more between endpoints. (Chromium's WASAPI capture allows the same 500 ms.)
_READ_LIMIT = 0.5
# Clock fit: a QPC observation within _JITTER_LIMIT of the running clock refines it by
# _SMOOTHING of its error. A packet more than _IDLE_GAP late starts a new run (the
# source delivered nothing in between). Smaller errors may be jitter. They count as a
# lasting step once _STEP_RUN stamps in a row agree within _STEP_SPREAD or, with noisy
# stamps, _OUTLIER_RUN of them agree within _JITTER_LIMIT: see `_Timeline._follow`.
_JITTER_LIMIT = 0.002
_SMOOTHING = 0.05
_IDLE_GAP = 0.03
_STEP_RUN = 3
_STEP_SPREAD = 0.0002
_OUTLIER_RUN = 25
# The usual read delay is a running minimum that rises by at most this much per packet.
_DELAY_RISE = 0.0001
# Anti-alias low-pass in front of the decimating resampler (device rates above 48 kHz).
_LOWPASS_HZ = 20_000.0
_LOWPASS_TRANSITION_HZ = 8_000.0

# ------------------------------------------------------------------ public types


# eq=False: blocks compare and hash by identity (an array field has no usable == or hash).
@dataclass(frozen=True, slots=True, eq=False)
class AudioBlock:
    """One 20 ms block of captured audio (see the module docstring for the contract)."""

    index: int
    t: float
    position: int
    samples: Samples
    gap: bool


@dataclass(frozen=True, slots=True)
class MixFormat:
    """Sample format delivered by the WASAPI stream, before conversion."""

    rate: int
    channels: int
    bits: int
    is_float: bool
    block_align: int


class _Packet(NamedTuple):
    data: bytes | None  # None: silent packet
    frames: int
    flags: int
    qpc: float | None  # perf_counter seconds of the first frame, if the source gave one
    received: float  # perf_counter right after GetBuffer


# ------------------------------------------------------------------ conversion


def _to_mono(raw: bytes, frames: int, fmt: MixFormat) -> Samples:
    """Interleaved PCM or float frames -> mono float64 in [-1, 1] (channel mean)."""
    ch = max(1, fmt.channels)
    count = frames * ch
    if fmt.is_float and fmt.bits == 32:
        data = np.frombuffer(raw, dtype=np.float32, count=count).astype(np.float64)
    elif fmt.is_float and fmt.bits == 64:
        data = np.frombuffer(raw, dtype=np.float64, count=count).astype(np.float64)
    elif fmt.is_float:
        raise OSError(f"unsupported float sample size {fmt.bits}")
    elif fmt.bits == 16:
        data = np.frombuffer(raw, dtype=np.int16, count=count).astype(np.float64) / 32768.0
    elif fmt.bits == 24:
        b = np.frombuffer(raw, dtype=np.uint8, count=count * 3).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        data = v.astype(np.float64) / float(1 << 23)
    elif fmt.bits == 32:
        data = np.frombuffer(raw, dtype=np.int32, count=count).astype(np.float64) / 2147483648.0
    else:
        raise OSError(f"unsupported PCM sample size {fmt.bits}")
    if ch == 1:
        return data
    return np.asarray(data.reshape(frames, ch).mean(axis=1), dtype=np.float64)


@cache
def _lowpass_taps(rate: int) -> Samples:
    """Blackman windowed-sinc low-pass at 20 kHz (about 8 kHz wide) for ``rate``."""
    cutoff = _LOWPASS_HZ / rate
    n = int(math.ceil(5.5 * rate / _LOWPASS_TRANSITION_HZ)) | 1
    m = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
    taps = 2.0 * cutoff * np.sinc(2.0 * cutoff * m) * np.blackman(n)
    taps = np.asarray(taps / taps.sum(), dtype=np.float64)
    taps.setflags(write=False)
    return taps


class _Resampler:
    """Stream mono audio from the device rate to `SAMPLE_RATE`.

    48 kHz passes through untouched. Other rates use linear interpolation with a phase
    that stays continuous across packets; above 48 kHz a low-pass runs first. Output
    sample ``j`` since the last `reset` sits at input position ``j * step - delay``
    frames after the first input frame.
    """

    def __init__(self, rate: int) -> None:
        if rate <= 0:
            raise ValueError(f"invalid sample rate {rate}")
        self.rate = rate
        self.step = rate / SAMPLE_RATE
        self._taps = _lowpass_taps(rate) if rate > SAMPLE_RATE else None
        self.delay = (len(self._taps) - 1) / 2.0 if self._taps is not None else 0.0
        self._history: Samples = np.empty(0, dtype=np.float64)
        self._last = 0.0
        self._phase = 0.0
        self.reset()

    def reset(self) -> None:
        if self._taps is not None:
            self._history = np.zeros(len(self._taps) - 1, dtype=np.float64)
        self._last = 0.0
        # Position of the next output sample relative to the next packet's first
        # (filtered) frame; negative values fall between the previous packet's last
        # frame and it. Zero at a reset: the first output is the first input frame.
        self._phase = 0.0

    def process(self, x: Samples) -> Samples:
        if self.rate == SAMPLE_RATE or x.size == 0:
            return x
        y = x
        if self._taps is not None:
            ext = np.concatenate((self._history, x))
            y = np.asarray(np.convolve(ext, self._taps, mode="valid"), dtype=np.float64)
            self._history = ext[len(ext) - (len(self._taps) - 1):]
        n = len(y)
        phase = self._phase
        if phase > n - 1:
            self._phase = phase - n
            self._last = float(y[-1])
            return np.empty(0, dtype=np.float64)
        count = int(math.floor((n - 1 - phase) / self.step)) + 1
        pos = phase + np.arange(count, dtype=np.float64) * self.step
        # cat[i] holds input position i - 1: the previous packet's last frame first.
        cat = np.concatenate(([self._last], y))
        u = pos + 1.0
        idx = np.clip(np.floor(u).astype(np.int64), 0, n - 1)
        frac = u - idx
        out = cat[idx] * (1.0 - frac) + cat[idx + 1] * frac
        self._phase = float(pos[-1] + self.step - n)
        self._last = float(y[-1])
        return np.asarray(out, dtype=np.float64)


# ------------------------------------------------------------------ timeline


class _Timeline:
    """Cut the converted stream into blocks and give each block its time and position.

    Packet QPC positions refer to input frames, so the clock runs on the input side:
    ``_base`` is the smoothed `perf_counter` time of the current run's first input
    frame and input frame ``k`` of the run plays at ``_base + k / rate``. Output sample
    ``j`` of the run maps to input position ``j * step - delay``, which makes a block's
    time ``_base + (j - delay / step) / SAMPLE_RATE``.

    A run whose first packet has no stamp starts on that packet's read time
    (``_trusted`` is False) until a stamp replaces the guess. Whenever the clock is moved
    like this, positions already given out stay as they are; ``_ahead`` remembers how far
    they lead the corrected clock, and the next gap makes up for it, so such errors never
    add up.
    """

    def __init__(self) -> None:
        self._resampler: _Resampler | None = None
        self._pending: Samples = np.empty(0, dtype=np.float64)
        self._base = 0.0
        self._trusted = False
        self._delay = 0.0  # how long after its time on the clock a packet is usually read
        self._frames = 0
        self._emitted = 0
        self._run_position = 0
        self._ahead = 0.0  # seconds
        self._restart = True
        self._mark_gap = True
        self._outliers: list[float] = []
        self._last_t: float | None = None  # time of the last emitted block
        self._end_position = 0  # stream position right after the last emitted block
        self._end_t = 0.0  # the time that position stands for

    def begin_stream(self, rate: int) -> None:
        """A (re)opened source: its first packet starts a new run."""
        if self._resampler is None or self._resampler.rate != rate:
            self._resampler = _Resampler(rate)
        self._restart = True

    def push(self, mono: Samples, qpc: float | None, discontinuity: bool,
             received: float) -> list[tuple[float, int, Samples, bool]]:
        """Add one packet; returns the completed ``(t, position, samples, gap)`` blocks."""
        rs = self._resampler
        if rs is None:
            raise RuntimeError("begin_stream() must come first")
        expected = self._base + self._frames / rs.rate  # when this packet's first frame is due
        late = received - expected
        if qpc is not None and abs(received - qpc) > _READ_LIMIT and not (
                self._trusted and abs(qpc - expected) <= _IDLE_GAP):
            # Far from the read time, and not the backlog of a stalled reader either.
            qpc = None
        start = self._restart
        if discontinuity and not start and not (
                self._trusted and qpc is not None and abs(qpc - expected) <= _JITTER_LIMIT):
            # The flag is only a hint (some drivers set it on every packet): a stamp that
            # is on time proves that nothing is missing. Otherwise a new run starts, or,
            # while no block of this run is out yet, the run moves to fit this packet.
            start = self._emitted > 0
            self._trusted = False
        if start:
            pass
        elif qpc is None:
            start = late > _READ_LIMIT
        elif self._trusted:
            start = self._follow(qpc - expected, late)
        else:
            # The guess is late by the read delay, or early if stamps lead the read time.
            # Only a pause makes both the stamp and the read time late.
            start = min(qpc - expected, late) > _IDLE_GAP
            if not start:
                self._move_clock(qpc - expected)
        if start:
            self._start_run(qpc, received)
        self._frames += mono.size
        self._pending = np.concatenate((self._pending, rs.process(mono)))
        return self._drain()

    def _follow(self, err: float, late: float) -> bool:
        """Follow a stamp that is ``err`` s late, on a packet read ``late`` s after it was due.

        ``True`` means that audio is missing before this packet.
        """
        if err > _IDLE_GAP:
            return True
        if abs(err) <= _JITTER_LIMIT:
            self._base += _SMOOTHING * err
            self._delay = min(late, self._delay + _DELAY_RISE)
            self._outliers.clear()
            return False
        self._outliers.append(err)
        if max(self._outliers) - min(self._outliers) > 2.0 * _JITTER_LIMIT:
            self._outliers = [err]
        step = self._outliers[-_STEP_RUN:]
        if len(step) < _STEP_RUN or max(step) - min(step) > _STEP_SPREAD:
            if len(self._outliers) < _OUTLIER_RUN:
                return False  # this may still be jitter
            step = self._outliers
        # A lasting step. If the packets come later as well, the source paused for a
        # moment (process loopback does when the target's first stream starts or its last
        # one ends). Otherwise only the stamps have changed and nothing is missing.
        if late - self._delay > err / 2.0 > 0.0:
            return True
        self._move_clock(sum(step) / len(step))
        return False

    def _move_clock(self, by: float) -> None:
        """Move the run by ``by`` s: onto its first real stamp, or after a lasting step."""
        self._base += by
        self._delay -= by
        self._trusted = True
        self._outliers.clear()
        if self._emitted:
            self._ahead -= by
        else:
            self._place_run()

    def _start_run(self, qpc: float | None, received: float) -> None:
        rs = self._resampler
        assert rs is not None
        rs.reset()
        self._base = qpc if qpc is not None else received
        self._trusted = qpc is not None
        self._delay = received - self._base
        self._frames = 0
        self._emitted = 0
        self._pending = np.empty(0, dtype=np.float64)  # a partial block of the old run is dropped
        self._outliers.clear()
        self._restart = False
        self._mark_gap = True
        self._place_run()

    def _place_run(self) -> None:
        """Place the run's first block: the position moves on by the missing time, never back."""
        rs = self._resampler
        assert rs is not None
        if self._last_t is None:
            return  # the first block is at position 0
        # The first output sample sits delay / rate before the run's first input frame.
        missing = self._base - rs.delay / rs.rate - self._end_t
        self._run_position = self._end_position + max(0, int(round(missing * SAMPLE_RATE)))
        self._ahead = max(0.0, -missing)

    def _drain(self) -> list[tuple[float, int, Samples, bool]]:
        rs = self._resampler
        assert rs is not None
        lead = rs.delay / rs.rate
        out: list[tuple[float, int, Samples, bool]] = []
        while self._pending.size >= BLOCK_SAMPLES:
            samples = np.array(self._pending[:BLOCK_SAMPLES], dtype=np.float64)
            self._pending = self._pending[BLOCK_SAMPLES:]
            t = self._base + self._emitted / SAMPLE_RATE - lead
            position = self._run_position + self._emitted
            self._emitted += BLOCK_SAMPLES
            self._end_position = position + BLOCK_SAMPLES
            self._end_t = t + BLOCK_SEC + self._ahead
            if self._last_t is not None and t <= self._last_t:
                # Block times never go backwards. A clock correction larger than a
                # block holds the times just above the last one until it catches up.
                t = math.nextafter(self._last_t, math.inf)
            self._last_t = t
            out.append((t, position, samples, self._mark_gap))
            self._mark_gap = False
        return out


# ------------------------------------------------------------------ COM plumbing

_HRESULT = ctypes.c_long
_S_OK = 0
_E_NOINTERFACE = -2147467262  # 0x80004002
_E_POINTER = -2147467261  # 0x80004003
_E_UNEXPECTED = -2147418113  # 0x8000FFFF
_RPC_E_CHANGED_MODE = -2147417850  # 0x80010106
_AUDCLNT_S_BUFFER_EMPTY = 0x08890001
_COINIT_MULTITHREADED = 0x0
_CLSCTX_ALL = 23

_CLSID_MMDeviceEnumerator = "{BCDE0395-E52F-467C-8E3D-C4579291692E}"
_IID_IMMDeviceEnumerator = "{A95664D2-9614-4F35-A746-DE8DB63617E6}"
_IID_IAudioClient = "{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}"
_IID_IAudioCaptureClient = "{C8ADBD64-E71E-48A0-A4DE-185C395CD317}"
_IID_IUnknown = "{00000000-0000-0000-C000-000000000046}"
_IID_IAgileObject = "{94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90}"
_IID_IActivateAudioInterfaceCompletionHandler = "{41D949AB-9862-444A-80F6-C261334DA5EB}"

_E_RENDER = 0
_E_CONSOLE = 0
_AUDCLNT_SHAREMODE_SHARED = 0
_AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
_AUDCLNT_STREAMFLAGS_EVENTCALLBACK = 0x00040000
_AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY = 0x08000000
_AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM = 0x80000000
_AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY = 0x1
_AUDCLNT_BUFFERFLAGS_SILENT = 0x2
_AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR = 0x4
_WAVE_FORMAT_PCM = 1
_WAVE_FORMAT_IEEE_FLOAT = 3
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE
_KSDATAFORMAT_SUBTYPE_PCM = "{00000001-0000-0010-8000-00AA00389B71}"
_KSDATAFORMAT_SUBTYPE_IEEE_FLOAT = "{00000003-0000-0010-8000-00AA00389B71}"

_VT_BLOB = 65
_ACTIVATION_TYPE_PROCESS_LOOPBACK = 1
_PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE = 0
_VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK = "VAD\\Process_Loopback"
# Process loopback has no mix format to ask for: request 48 kHz float stereo and let
# the engine convert.
_PROCESS_FORMAT = MixFormat(rate=SAMPLE_RATE, channels=2, bits=32, is_float=True, block_align=8)


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    def __init__(self, text: str | None = None) -> None:
        super().__init__()
        if text:
            parts = text.strip("{}").split("-")
            self.Data1 = int(parts[0], 16)
            self.Data2 = int(parts[1], 16)
            self.Data3 = int(parts[2], 16)
            tail = parts[3] + parts[4]
            for i in range(8):
                self.Data4[i] = int(tail[i * 2:i * 2 + 2], 16)

    def __str__(self) -> str:
        tail = bytes(self.Data4).hex().upper()
        return f"{{{self.Data1:08X}-{self.Data2:04X}-{self.Data3:04X}-{tail[:4]}-{tail[4:]}}}"


class WAVEFORMATEX(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("wFormatTag", ctypes.c_uint16),
        ("nChannels", ctypes.c_uint16),
        ("nSamplesPerSec", ctypes.c_uint32),
        ("nAvgBytesPerSec", ctypes.c_uint32),
        ("nBlockAlign", ctypes.c_uint16),
        ("wBitsPerSample", ctypes.c_uint16),
        ("cbSize", ctypes.c_uint16),
    ]


class WAVEFORMATEXTENSIBLE(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("Format", WAVEFORMATEX),
        ("wValidBitsPerSample", ctypes.c_uint16),
        ("dwChannelMask", ctypes.c_uint32),
        ("SubFormat", GUID),
    ]


class _Blob(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint32), ("pBlobData", ctypes.c_void_p)]


class _PropVariant(ctypes.Structure):
    """PROPVARIANT holding a VT_BLOB (24 bytes on 64-bit Windows)."""

    _fields_ = [
        ("vt", ctypes.c_uint16),
        ("wReserved1", ctypes.c_uint16),
        ("wReserved2", ctypes.c_uint16),
        ("wReserved3", ctypes.c_uint16),
        ("blob", _Blob),
    ]


class _ProcessLoopbackParams(ctypes.Structure):
    _fields_ = [("TargetProcessId", ctypes.c_uint32), ("ProcessLoopbackMode", ctypes.c_int32)]


class _ActivationParams(ctypes.Structure):
    """AUDIOCLIENT_ACTIVATION_PARAMS (12 bytes)."""

    _fields_ = [("ActivationType", ctypes.c_int32), ("ProcessLoopbackParams", _ProcessLoopbackParams)]


def _com_method(ptr: ctypes.c_void_p, index: int, restype, argtypes) -> Callable[..., int]:
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    proto = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return proto(vtbl[index])


def _check(hr: int, what: str) -> None:
    if hr < 0:
        raise OSError(f"{what} failed (HRESULT 0x{hr & 0xFFFFFFFF:08X})")


def _release(ptr: ctypes.c_void_p) -> None:
    if ptr and ptr.value:
        try:
            _com_method(ptr, 2, ctypes.c_ulong, [])(ptr)
        except Exception:
            pass


def _parse_format(fmt_ptr: ctypes.c_void_p) -> MixFormat:
    fmt = ctypes.cast(fmt_ptr, ctypes.POINTER(WAVEFORMATEX)).contents
    is_float = fmt.wFormatTag == _WAVE_FORMAT_IEEE_FLOAT
    if fmt.wFormatTag == _WAVE_FORMAT_EXTENSIBLE:
        extension = ctypes.sizeof(WAVEFORMATEXTENSIBLE) - ctypes.sizeof(WAVEFORMATEX)
        if fmt.cbSize < extension:
            # SubFormat would be read past the end of the format.
            raise OSError(f"truncated extensible mix format (cbSize {fmt.cbSize} < {extension})")
        ext = ctypes.cast(fmt_ptr, ctypes.POINTER(WAVEFORMATEXTENSIBLE)).contents
        subformat = bytes(ext.SubFormat)
        is_float = subformat == bytes(GUID(_KSDATAFORMAT_SUBTYPE_IEEE_FLOAT))
        if not is_float and subformat != bytes(GUID(_KSDATAFORMAT_SUBTYPE_PCM)):
            raise OSError(f"unsupported mix subformat {ext.SubFormat}")
    elif fmt.wFormatTag not in (_WAVE_FORMAT_PCM, _WAVE_FORMAT_IEEE_FLOAT):
        raise OSError(f"unsupported mix format tag {fmt.wFormatTag}")
    if fmt.nSamplesPerSec <= 0 or fmt.nChannels <= 0 or fmt.nBlockAlign <= 0:
        raise OSError("invalid mix format")
    bits = int(fmt.wBitsPerSample)
    if bits not in ((32, 64) if is_float else (16, 24, 32)):
        # Only what `_to_mono` converts: anything else fails here, at open, and not on
        # the first packet after `start()` has reported success.
        raise OSError(f"unsupported mix sample type: {bits}-bit {'float' if is_float else 'PCM'}")
    if fmt.nBlockAlign != fmt.nChannels * (bits // 8):
        # Conversion reads packed frames of nChannels samples of wBitsPerSample each.
        raise OSError(f"unsupported mix layout: {fmt.nChannels} ch x {bits} bit "
                      f"in {fmt.nBlockAlign}-byte frames")
    return MixFormat(
        rate=int(fmt.nSamplesPerSec),
        channels=int(fmt.nChannels),
        bits=bits,
        is_float=is_float,
        block_align=int(fmt.nBlockAlign),
    )


def _require_windows() -> None:
    if sys.platform != "win32":
        raise OSError("game audio capture needs Windows (WASAPI)")


@cache
def _ole32() -> ctypes.WinDLL:
    """A private ole32 handle, so these prototypes never touch ``ctypes.windll.ole32``."""
    ole32 = ctypes.WinDLL("ole32")
    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    ole32.CoInitializeEx.restype = _HRESULT
    ole32.CoUninitialize.argtypes = []
    ole32.CoUninitialize.restype = None
    ole32.CoCreateInstance.argtypes = [ctypes.POINTER(GUID), ctypes.c_void_p, ctypes.c_uint32,
                                       ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
    ole32.CoCreateInstance.restype = _HRESULT
    ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    ole32.CoTaskMemFree.restype = None
    return ole32


_WAIT_FAILED = 0xFFFFFFFF


@cache
def _kernel32() -> ctypes.WinDLL:
    """A private kernel32 handle for the stream's wake-up event."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
    kernel32.CreateEventW.restype = ctypes.c_void_p
    kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.WaitForSingleObject.restype = ctypes.c_uint32
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    return kernel32


def _com_initialize() -> bool:
    """Join the multithreaded apartment; ``True`` if `CoUninitialize` is owed."""
    if sys.platform != "win32":
        return False
    hr = _ole32().CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _RPC_E_CHANGED_MODE:
        return False
    _check(hr, "CoInitializeEx")
    return True


def _com_uninitialize() -> None:
    try:
        _ole32().CoUninitialize()
    except Exception:
        pass


# Process loopback completes asynchronously on a system thread, and the system may
# release the completion handler after the activation call has returned (also after
# a timeout). Each handler therefore lives in this registry until its COM reference
# count reaches zero, and the vtable plus its callbacks live for the whole process.
class _HandlerObject(ctypes.Structure):
    _fields_ = [("vtable", ctypes.c_void_p)]


class _HandlerState:
    __slots__ = ("done", "keep", "obj", "refs")

    def __init__(self, obj: _HandlerObject, done: threading.Event, keep: tuple[object, ...]) -> None:
        self.obj = obj
        self.done = done
        self.keep = keep
        self.refs = 1


_handlers: dict[int, _HandlerState] = {}
_handlers_lock = threading.Lock()


@cache
def _handler_iids() -> frozenset[bytes]:
    return frozenset(
        bytes(GUID(iid))
        for iid in (_IID_IUnknown, _IID_IAgileObject, _IID_IActivateAudioInterfaceCompletionHandler)
    )


def _handler_add_ref(this: int | None) -> int:
    with _handlers_lock:
        state = _handlers.get(this or 0)
        if state is None:
            return 0
        state.refs += 1
        return state.refs


def _handler_release(this: int | None) -> int:
    with _handlers_lock:
        state = _handlers.get(this or 0)
        if state is None:
            return 0
        state.refs -= 1
        if state.refs <= 0:
            del _handlers[this or 0]
            return 0
        return state.refs


def _handler_query(this: int | None, iid: int | None, out) -> int:
    try:
        if not out:
            return _E_POINTER
        out[0] = None
        if not this or not iid or ctypes.string_at(iid, 16) not in _handler_iids():
            return _E_NOINTERFACE
        if _handler_add_ref(this) == 0:
            return _E_NOINTERFACE
        out[0] = this
        return _S_OK
    except Exception:
        return _E_UNEXPECTED


def _handler_completed(this: int | None, _operation: int | None) -> int:
    try:
        with _handlers_lock:
            state = _handlers.get(this or 0)
        if state is not None:
            state.done.set()
    except Exception:
        pass
    return _S_OK


@cache
def _handler_vtable() -> tuple[ctypes.Array[ctypes.c_void_p], tuple[object, ...]]:
    query = ctypes.WINFUNCTYPE(_HRESULT, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.POINTER(ctypes.c_void_p))(_handler_query)
    add_ref = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(_handler_add_ref)
    release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(_handler_release)
    completed = ctypes.WINFUNCTYPE(_HRESULT, ctypes.c_void_p, ctypes.c_void_p)(_handler_completed)
    callbacks = (query, add_ref, release, completed)
    table = (ctypes.c_void_p * 4)(*(ctypes.cast(cb, ctypes.c_void_p).value for cb in callbacks))
    return table, callbacks


class _CompletionHandler:
    """An `IActivateAudioInterfaceCompletionHandler` (also `IAgileObject`)."""

    def __init__(self, keep: tuple[object, ...] = ()) -> None:
        self.done = threading.Event()
        with _handlers_lock:
            # Under the lock because @cache may run the function in two threads at once:
            # the table that loses would be freed while COM still calls through it.
            table, _ = _handler_vtable()
            obj = _HandlerObject(ctypes.cast(table, ctypes.c_void_p).value)
            self.address = ctypes.addressof(obj)
            _handlers[self.address] = _HandlerState(obj, self.done, keep)

    def release(self) -> None:
        """Drop the creator's reference; the object lives on while COM holds one."""
        _handler_release(self.address)


@cache
def _activate_audio_interface_async() -> Callable[..., int]:
    fn = ctypes.WinDLL("Mmdevapi").ActivateAudioInterfaceAsync
    fn.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(GUID), ctypes.POINTER(_PropVariant),
                   ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    fn.restype = _HRESULT
    return fn


# ------------------------------------------------------------------ WASAPI streams


class _WasapiStream:
    """A started event-driven loopback `IAudioClient` with its capture service.

    Used by the capture thread only. The client must have been initialized with
    ``AUDCLNT_STREAMFLAGS_EVENTCALLBACK``. The stream takes over the caller's
    reference to ``client`` only when the constructor succeeds; on failure the caller
    still owns (and releases) it.
    """

    def __init__(self, source: Source, client: ctypes.c_void_p, fmt: MixFormat) -> None:
        self.source: Source = source
        self.format = fmt
        self._client = client
        self._capture = ctypes.c_void_p()
        self._event: int | None = None
        self._started = False
        try:
            _check(
                _com_method(client, 14, _HRESULT, [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)])(
                    client, ctypes.byref(GUID(_IID_IAudioCaptureClient)), ctypes.byref(self._capture)
                ),
                "IAudioClient.GetService(IAudioCaptureClient)",
            )
            self._next_packet_size = _com_method(self._capture, 5, _HRESULT, [ctypes.POINTER(ctypes.c_uint32)])
            self._get_buffer = _com_method(
                self._capture, 3, _HRESULT,
                [ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte)), ctypes.POINTER(ctypes.c_uint32),
                 ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64),
                 ctypes.POINTER(ctypes.c_uint64)],
            )
            self._release_buffer = _com_method(self._capture, 4, _HRESULT, [ctypes.c_uint32])
            # Auto-reset: a packet signalled while the thread is still reading makes the
            # next wait return at once, so no packet is slept through.
            self._event = _kernel32().CreateEventW(None, False, False, None)
            if not self._event:
                raise ctypes.WinError(ctypes.get_last_error())
            _check(_com_method(client, 13, _HRESULT, [ctypes.c_void_p])(client, self._event),
                   "IAudioClient.SetEventHandle")
            _check(_com_method(client, 10, _HRESULT, [])(client), "IAudioClient.Start")
            self._started = True
        except BaseException:
            self._client = ctypes.c_void_p()  # still the caller's
            _release(self._capture)
            self._capture = ctypes.c_void_p()
            self._close_event()  # the client never started, so it never signals it
            raise
        self._size = ctypes.c_uint32()
        self._data = ctypes.POINTER(ctypes.c_ubyte)()
        self._frames = ctypes.c_uint32()
        self._flags = ctypes.c_uint32()
        self._device_position = ctypes.c_uint64()
        self._qpc = ctypes.c_uint64()

    def read(self) -> _Packet | None:
        """The next packet, or ``None`` if none is waiting."""
        _check(self._next_packet_size(self._capture, ctypes.byref(self._size)), "GetNextPacketSize")
        if self._size.value == 0:
            return None
        hr = self._get_buffer(self._capture, ctypes.byref(self._data), ctypes.byref(self._frames),
                              ctypes.byref(self._flags), ctypes.byref(self._device_position),
                              ctypes.byref(self._qpc))
        _check(hr, "GetBuffer")
        if hr == _AUDCLNT_S_BUFFER_EMPTY:  # nothing acquired, so nothing to release
            return None
        received = time.perf_counter()
        frames = int(self._frames.value)
        try:
            flags = int(self._flags.value)
            data: bytes | None = None
            if frames and self._data and not flags & _AUDCLNT_BUFFERFLAGS_SILENT:
                data = ctypes.string_at(self._data, frames * self.format.block_align)
            qpc_raw = int(self._qpc.value)
            qpc = qpc_raw * 1e-7 if qpc_raw and not flags & _AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR else None
        finally:
            _check(self._release_buffer(self._capture, frames), "ReleaseBuffer")
        return _Packet(data, frames, flags, qpc, received) if frames else None

    def wait(self, timeout: float) -> None:
        """Sleep, without holding the GIL, until a packet is signalled or ``timeout`` passes."""
        if _kernel32().WaitForSingleObject(self._event, max(0, int(timeout * 1000))) == _WAIT_FAILED:
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        if self._started:
            self._started = False
            try:
                _com_method(self._client, 11, _HRESULT, [])(self._client)
            except Exception:
                pass
        _release(self._capture)
        self._capture = ctypes.c_void_p()
        _release(self._client)
        self._client = ctypes.c_void_p()
        self._close_event()  # last: nothing is left to signal it

    def _close_event(self) -> None:
        if self._event:
            _kernel32().CloseHandle(self._event)
        self._event = None


def _open_system_loopback() -> _WasapiStream:
    """Loopback of the default render endpoint in its mix format."""
    ole32 = _ole32()
    enum = ctypes.c_void_p()
    device = ctypes.c_void_p()
    client = ctypes.c_void_p()
    fmt_ptr = ctypes.c_void_p()
    try:
        _check(
            ole32.CoCreateInstance(
                ctypes.byref(GUID(_CLSID_MMDeviceEnumerator)), None, _CLSCTX_ALL,
                ctypes.byref(GUID(_IID_IMMDeviceEnumerator)), ctypes.byref(enum),
            ),
            "CoCreateInstance(MMDeviceEnumerator)",
        )
        _check(
            _com_method(enum, 4, _HRESULT, [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)])(
                enum, _E_RENDER, _E_CONSOLE, ctypes.byref(device)
            ),
            "GetDefaultAudioEndpoint",
        )
        _check(
            _com_method(
                device, 3, _HRESULT,
                [ctypes.POINTER(GUID), ctypes.c_ulong, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
            )(device, ctypes.byref(GUID(_IID_IAudioClient)), _CLSCTX_ALL, None, ctypes.byref(client)),
            "IMMDevice.Activate(IAudioClient)",
        )
        _check(
            _com_method(client, 8, _HRESULT, [ctypes.POINTER(ctypes.c_void_p)])(client, ctypes.byref(fmt_ptr)),
            "IAudioClient.GetMixFormat",
        )
        fmt = _parse_format(fmt_ptr)
        _check(
            _com_method(
                client, 3, _HRESULT,
                [ctypes.c_int, ctypes.c_ulong, ctypes.c_longlong, ctypes.c_longlong,
                 ctypes.c_void_p, ctypes.c_void_p],
            )(client, _AUDCLNT_SHAREMODE_SHARED, _AUDCLNT_STREAMFLAGS_LOOPBACK | _AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
              _BUFFER_HNS, 0, fmt_ptr, None),
            "IAudioClient.Initialize(system loopback)",
        )
        stream = _WasapiStream("system", client, fmt)
        client = ctypes.c_void_p()  # owned by the stream now
        return stream
    finally:
        if fmt_ptr.value:
            ole32.CoTaskMemFree(fmt_ptr)
        _release(client)
        _release(device)
        _release(enum)


def _open_process_loopback(pid: int, stop: threading.Event) -> _WasapiStream:
    """Loopback of process ``pid`` and its children (48 kHz float stereo)."""
    build = sys.getwindowsversion().build
    if build < PROCESS_LOOPBACK_MIN_BUILD:
        raise OSError(f"process loopback needs Windows build {PROCESS_LOOPBACK_MIN_BUILD} or later "
                      f"(this is {build})")
    if pid <= 0:
        raise OSError(f"invalid process id {pid}")
    params = _ActivationParams(
        _ACTIVATION_TYPE_PROCESS_LOOPBACK,
        _ProcessLoopbackParams(pid, _PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE),
    )
    variant = _PropVariant(vt=_VT_BLOB)
    variant.blob = _Blob(ctypes.sizeof(params), ctypes.cast(ctypes.pointer(params), ctypes.c_void_p))
    iid = GUID(_IID_IAudioClient)
    # The parameters stay alive with the handler in case the system reads them late.
    handler = _CompletionHandler(keep=(params, variant, iid))
    operation = ctypes.c_void_p()
    unknown = ctypes.c_void_p()
    client = ctypes.c_void_p()
    try:
        _check(
            _activate_audio_interface_async()(
                _VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK, ctypes.byref(iid), ctypes.byref(variant),
                handler.address, ctypes.byref(operation),
            ),
            "ActivateAudioInterfaceAsync(process loopback)",
        )
        deadline = time.perf_counter() + _ACTIVATE_TIMEOUT
        while not handler.done.wait(0.02):
            if stop.is_set():
                raise OSError("stopped while activating process loopback")
            if time.perf_counter() >= deadline:
                raise OSError("process loopback activation timed out")
        status = _HRESULT()
        _check(
            _com_method(operation, 3, _HRESULT, [ctypes.POINTER(_HRESULT), ctypes.POINTER(ctypes.c_void_p)])(
                operation, ctypes.byref(status), ctypes.byref(unknown)
            ),
            "GetActivateResult",
        )
        _check(status.value, "process loopback activation")
        if not unknown.value:
            raise OSError("process loopback activation returned no interface")
        _check(
            _com_method(unknown, 0, _HRESULT, [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)])(
                unknown, ctypes.byref(iid), ctypes.byref(client)
            ),
            "QueryInterface(IAudioClient)",
        )
        fmt = _PROCESS_FORMAT
        wave = WAVEFORMATEX(
            _WAVE_FORMAT_IEEE_FLOAT, fmt.channels, fmt.rate, fmt.rate * fmt.block_align,
            fmt.block_align, fmt.bits, 0,
        )
        _check(
            _com_method(
                client, 3, _HRESULT,
                [ctypes.c_int, ctypes.c_ulong, ctypes.c_longlong, ctypes.c_longlong,
                 ctypes.POINTER(WAVEFORMATEX), ctypes.c_void_p],
            )(client, _AUDCLNT_SHAREMODE_SHARED,
              _AUDCLNT_STREAMFLAGS_LOOPBACK | _AUDCLNT_STREAMFLAGS_EVENTCALLBACK
              | _AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | _AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
              _BUFFER_HNS, 0, ctypes.byref(wave), None),
            "IAudioClient.Initialize(process loopback)",
        )
        stream = _WasapiStream("process", client, fmt)
        client = ctypes.c_void_p()  # owned by the stream now
        return stream
    finally:
        _release(client)
        _release(unknown)
        _release(operation)
        handler.release()


def window_process_id(hwnd: int | None) -> int | None:
    """Process id owning window ``hwnd`` (``None`` if unknown or not on Windows)."""
    if sys.platform != "win32" or not hwnd:
        return None
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    fn = user32.GetWindowThreadProcessId
    fn.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    fn.restype = wintypes.DWORD
    pid = wintypes.DWORD()
    if not fn(hwnd, ctypes.byref(pid)):
        return None
    return int(pid.value) or None


# ------------------------------------------------------------------ capture


class AudioReader:
    """An independent cursor over one capture's blocks."""

    def __init__(self, capture: GameAudioCapture, next_index: int, min_t: float | None) -> None:
        self._capture = capture
        self._next = next_index
        self._min_t = min_t
        self._closed = False
        # Blocks skipped because the reader fell more than ``history_sec`` behind.
        self.missed = 0

    @property
    def closed(self) -> bool:
        return self._closed

    def read(self, timeout: float = 0.05) -> list[AudioBlock]:
        """Blocks after the cursor; waits up to ``timeout`` s for at least one.

        Returns ``[]`` on timeout or once the reader is closed. It also waits out the
        timeout while the capture is stopped, so a polling loop never spins.
        """
        return self._capture._read(self, timeout)

    def close(self) -> None:
        """Release a thread blocked in `read`; later reads return ``[]`` at once."""
        self._capture._close_reader(self)


class GameAudioCapture:
    """Loopback capture of the game (or the default playback device) as 20 ms blocks."""

    def __init__(self, process_id: int | None = None, *, system_fallback: bool = True,
                 history_sec: float = 6.0) -> None:
        if not history_sec > 0.0:
            raise ValueError("history_sec must be positive")
        self.process_id = process_id
        self.system_fallback = system_fallback
        self._cond = threading.Condition()
        self._blocks: deque[AudioBlock] = deque(maxlen=max(1, math.ceil(history_sec / BLOCK_SEC)))
        self._next_index = 0
        self._timeline = _Timeline()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False
        self._opened = False
        self._error: str | None = None
        self._process_error: str | None = None
        self._source: Source | None = None
        self._format: MixFormat | None = None

    # ---------------------------------------------------------------- state
    @property
    def running(self) -> bool:
        """``True`` while the capture is active, ``False`` once it failed or was stopped."""
        return self._running and self._error is None and not self._stop.is_set()

    @property
    def error(self) -> str | None:
        """Why the capture is not running, if it failed or died."""
        return self._error

    @property
    def process_error(self) -> str | None:
        """Why process loopback was not used although a process id was given."""
        return self._process_error

    @property
    def source(self) -> Source | None:
        """``"process"`` or ``"system"`` once started."""
        return self._source

    @property
    def mix_format(self) -> MixFormat | None:
        """The stream's sample format before conversion to mono 48 kHz."""
        return self._format

    # ---------------------------------------------------------------- lifecycle
    def start(self, timeout: float = 4.0, *, stopped: Callable[[], bool] = lambda: False) -> bool:
        """Open the source and start capturing; ``False`` (see `error`) if it cannot be opened.

        ``True`` means the capture is running. If it fails later (device removed, ...)
        `running` turns off, `error` says why, and `start` can be called again. Opening
        normally takes a fraction of a second; if the audio service does not answer, this
        gives up after about ``timeout`` s. Meanwhile ``stopped`` is called every 50 ms, and
        `start` gives up as soon as it returns true. If it raises (``TaskStopped``, ...),
        `start` gives up the same way and lets the exception through.
        """
        if self.running:
            return True
        deadline = time.perf_counter() + timeout
        previous = self._thread
        if previous is not None:
            # It failed, was stopped or gave up, but may still hold the device.
            self._stop.set()
            while previous.is_alive():
                if stopped() or time.perf_counter() >= deadline:
                    self._error = "the previous capture is still shutting down"
                    return False
                previous.join(_POLL_SEC)
        self._error = None
        self._process_error = None
        self._source = None
        self._format = None
        self._opened = False
        self._stop.clear()
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, name="game-audio", daemon=True)
        self._thread.start()
        try:
            while not self._ready.wait(_POLL_SEC):
                if stopped():
                    reason = "stopped while the audio source was opening"
                elif time.perf_counter() >= deadline:
                    reason = f"opening the audio source took longer than {timeout:g} s"
                else:
                    continue
                self._stop.set()
                self._error = reason
                return False
        except BaseException:
            # The opening thread must not go on to capture for a caller that may never
            # call stop().
            self._stop.set()
            self._error = "stopped while the audio source was opening"
            raise
        return self._opened

    def stop(self) -> None:
        """Stop capturing and release the device; blocks already captured stay readable."""
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(_STOP_TIMEOUT)
            if not thread.is_alive():
                self._thread = None

    def __enter__(self) -> GameAudioCapture:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    # ---------------------------------------------------------------- reading
    def reader(self, since: float | None = None) -> AudioReader:
        """A cursor starting at the first block with ``t >= since`` (default: the next block)."""
        with self._cond:
            if since is not None:
                for block in self._blocks:
                    if block.t >= since:
                        return AudioReader(self, block.index, None)
            return AudioReader(self, self._next_index, since)

    def blocks_since(self, t_min: float) -> list[AudioBlock]:
        """Blocks in the history whose first sample is at ``t >= t_min``."""
        with self._cond:
            return [block for block in self._blocks if block.t >= t_min]

    def _read(self, reader: AudioReader, timeout: float) -> list[AudioBlock]:
        deadline = time.perf_counter() + max(0.0, timeout)
        with self._cond:
            while not reader._closed:
                if self._next_index > reader._next:
                    blocks = self._take(reader)
                    if blocks:
                        return blocks
                    continue
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    break
                self._cond.wait(remaining)
        return []

    def _take(self, reader: AudioReader) -> list[AudioBlock]:
        first = self._blocks[0]  # _read() only calls this once there are blocks
        oldest = first.index
        if reader._next < oldest:
            missed = oldest - reader._next
            if reader._min_t is not None:
                # Blocks from before ``since`` were never wanted, so they are not missed.
                missed = min(missed, max(0, math.floor((first.t - reader._min_t) / BLOCK_SEC + 1e-6)))
            reader.missed += missed
            reader._next = oldest
        blocks = list(itertools.islice(self._blocks, reader._next - oldest, None))
        reader._next = self._next_index
        if reader._min_t is not None:
            blocks = [block for block in blocks if block.t >= reader._min_t]
            if blocks:
                reader._min_t = None
        return blocks

    def _close_reader(self, reader: AudioReader) -> None:
        with self._cond:
            reader._closed = True
            self._cond.notify_all()

    # ---------------------------------------------------------------- capture thread
    def _open_stream(self) -> _WasapiStream:
        if self.process_id is None:
            if not self.system_fallback:
                raise OSError("no process id was given and recording the whole playback device is not allowed")
            return self._open_system_loopback()
        try:
            return self._open_process_loopback(self.process_id)
        except Exception as exc:
            self._process_error = str(exc) or type(exc).__name__
            if not self.system_fallback or self._stop.is_set():
                raise
            # A warning, because other programs are recorded too from here on.
            _LOG.warning("进程回环不可用，改为录制默认播放设备的全部声音：%s", exc)
        return self._open_system_loopback()

    def _open_process_loopback(self, pid: int) -> _WasapiStream:
        _require_windows()
        return _open_process_loopback(pid, self._stop)

    def _open_system_loopback(self) -> _WasapiStream:
        _require_windows()
        return _open_system_loopback()

    def _run(self) -> None:
        stream: _WasapiStream | None = None
        com = False
        try:
            com = _com_initialize()
            stream = self._open_stream()
            fmt = stream.format
            self._format = fmt
            self._source = stream.source
            self._timeline.begin_stream(fmt.rate)
            if self._stop.is_set():
                return
            self._opened = self._running = True
            self._ready.set()
            while not self._stop.is_set():
                packet = stream.read()
                if packet is None:
                    stream.wait(_WAIT_SEC)
                    continue
                if packet.data is None:
                    mono = np.zeros(packet.frames, dtype=np.float64)
                else:
                    mono = _to_mono(packet.data, packet.frames, fmt)
                blocks = self._timeline.push(
                    mono, packet.qpc, bool(packet.flags & _AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY),
                    packet.received,
                )
                if blocks:
                    self._publish(blocks)
        except Exception as exc:  # the capture must never take the agent down
            if not self._stop.is_set():  # keep start()'s own message
                self._error = str(exc) or type(exc).__name__
                if self._running:
                    _LOG.warning("游戏音频采集中断：%s", exc)
        finally:
            if stream is not None:
                stream.close()
            if com:
                _com_uninitialize()
            self._running = False
            self._ready.set()

    def _publish(self, blocks: list[tuple[float, int, Samples, bool]]) -> None:
        with self._cond:
            for t, position, samples, gap in blocks:
                # Float streams and the low-pass can overshoot full scale, and a float stream
                # can carry NaN, which would stay in a reader's running averages for good.
                np.clip(samples, -1.0, 1.0, out=samples)
                samples[np.isnan(samples)] = 0.0
                samples.setflags(write=False)
                self._blocks.append(AudioBlock(self._next_index, t, position, samples, gap))
                self._next_index += 1
            self._cond.notify_all()


# ------------------------------------------------------------------ self-check


def _main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m obsyc.agent.game_audio",
        description="Capture game audio for a while and print the source, level and timing.",
    )
    parser.add_argument("--seconds", type=float, default=10.0, help="how long to capture (default 10)")
    parser.add_argument("--pid", type=int, default=None,
                        help="game process id: capture only its process tree")
    parser.add_argument("--no-fallback", action="store_true",
                        help="fail instead of falling back to the default playback device")
    args = parser.parse_args(argv)

    with GameAudioCapture(args.pid, system_fallback=not args.no_fallback) as capture:
        if not capture.start():
            print(f"capture failed: {capture.error}")
            return 1
        fmt = capture.mix_format
        print(f"source: {capture.source}" + (f" (process loopback: {capture.process_error})"
                                               if capture.process_error else ""))
        if fmt is not None:
            kind = "float" if fmt.is_float else "PCM"
            print(f"stream format: {fmt.rate} Hz, {fmt.channels} ch, {fmt.bits}-bit {kind}")
        reader = capture.reader()
        blocks: list[AudioBlock] = []
        delays: list[float] = []
        cpu_start = time.process_time()
        wall_start = time.perf_counter()
        end = wall_start + max(0.1, args.seconds)
        while capture.running and time.perf_counter() < end:
            got = reader.read(timeout=0.2)
            now = time.perf_counter()
            delays.extend(now - block.t for block in got)
            blocks.extend(got)
        wall = max(1e-9, time.perf_counter() - wall_start)
        cpu = (time.process_time() - cpu_start) / wall
        error = capture.error
    if not blocks:
        print("no audio blocks arrived" + (f": {error}" if error else ""))
        return 1
    samples = np.concatenate([block.samples for block in blocks])
    rms = float(np.sqrt(np.mean(samples ** 2)))
    peak = float(np.max(np.abs(samples)))
    gaps = sum(1 for block in blocks[1:] if block.gap)
    steps = [b.t - a.t for a, b in zip(blocks, blocks[1:]) if not b.gap]
    jitter = max((abs(step - BLOCK_SEC) for step in steps), default=0.0)
    delays.sort()

    def db(value: float) -> str:
        return f"{20.0 * math.log10(value):.1f} dBFS" if value > 0.0 else "silent"

    print(f"blocks: {len(blocks)} in {wall:.1f} s (expected about {wall / BLOCK_SEC:.0f}), "
          f"gaps: {gaps}, missed: {reader.missed}")
    print(f"level: rms {db(rms)}, peak {db(peak)}")
    print("delivery after t: p50 {:.1f} ms, p99 {:.1f} ms, max {:.1f} ms".format(
        delays[len(delays) // 2] * 1e3, delays[int(0.99 * (len(delays) - 1))] * 1e3, delays[-1] * 1e3))
    print(f"block spacing: max deviation from 20 ms {jitter * 1e6:.1f} us")
    # process_time counts in 15.6 ms ticks on Windows, so short runs say little.
    print(f"cpu: about {cpu * 100:.1f} % of one core (whole process; use a longer --seconds for a better figure)")
    if error:
        print(f"capture stopped early: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_main())
