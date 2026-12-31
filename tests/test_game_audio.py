"""Offline tests for the shared game audio capture (no audio device is opened)."""
from __future__ import annotations

import contextlib
import ctypes
import io
import sys
import threading
import time
import unittest
from unittest import mock
import uuid

import numpy as np

from obsyc.agent import game_audio as ga

SR = ga.SAMPLE_RATE
HOP = ga.BLOCK_SAMPLES
FLOAT_STEREO = ga.MixFormat(rate=SR, channels=2, bits=32, is_float=True, block_align=8)
ADPCM = "{00000002-0000-0010-8000-00AA00389B71}"  # KSDATAFORMAT_SUBTYPE_ADPCM
WINDOWS = sys.platform == "win32"


def _packets(signal: np.ndarray, size: int, rate: int, t0: float,
             qpc_offsets: np.ndarray | None = None) -> list[tuple[np.ndarray, float, bool, float]]:
    """Split ``signal`` into timeline packets with exact (or offset) QPC stamps."""
    out = []
    for k, start in enumerate(range(0, len(signal) - size + 1, size)):
        qpc = t0 + start / rate
        if qpc_offsets is not None:
            qpc += float(qpc_offsets[k])
        out.append((signal[start:start + size], qpc, False, qpc + 0.0013))
    return out


def _run(timeline: ga._Timeline, packets) -> list[tuple[float, int, np.ndarray, bool]]:
    blocks = []
    for mono, qpc, disc, received in packets:
        blocks.extend(timeline.push(np.asarray(mono, dtype=np.float64), qpc, disc, received))
    return blocks


def _timeline(rate: int = SR) -> ga._Timeline:
    timeline = ga._Timeline()
    timeline.begin_stream(rate)
    return timeline


class TestMixFormat(unittest.TestCase):
    def _ext(self, tag: int, channels: int, rate: int, bits: int, subformat: str = "",
             cb_size: int = 22) -> ga.WAVEFORMATEXTENSIBLE:
        ext = ga.WAVEFORMATEXTENSIBLE()
        ext.Format.wFormatTag = tag
        ext.Format.nChannels = channels
        ext.Format.nSamplesPerSec = rate
        ext.Format.nBlockAlign = channels * bits // 8
        ext.Format.nAvgBytesPerSec = rate * ext.Format.nBlockAlign
        ext.Format.wBitsPerSample = bits
        ext.Format.cbSize = cb_size
        if subformat:
            ext.SubFormat = ga.GUID(subformat)
        return ext

    def _parse(self, ext: ga.WAVEFORMATEXTENSIBLE) -> ga.MixFormat:
        return ga._parse_format(ctypes.c_void_p(ctypes.addressof(ext)))

    def test_extensible_float_stereo(self) -> None:
        fmt = self._parse(self._ext(ga._WAVE_FORMAT_EXTENSIBLE, 2, 48000, 32, ga._KSDATAFORMAT_SUBTYPE_IEEE_FLOAT))
        self.assertEqual(fmt, ga.MixFormat(rate=48000, channels=2, bits=32, is_float=True, block_align=8))

    def test_extensible_pcm(self) -> None:
        fmt = self._parse(self._ext(ga._WAVE_FORMAT_EXTENSIBLE, 2, 44100, 16, ga._KSDATAFORMAT_SUBTYPE_PCM))
        self.assertEqual((fmt.rate, fmt.channels, fmt.bits, fmt.is_float), (44100, 2, 16, False))

    def test_plain_pcm16_mono(self) -> None:
        fmt = self._parse(self._ext(ga._WAVE_FORMAT_PCM, 1, 44100, 16))
        self.assertEqual((fmt.rate, fmt.channels, fmt.bits, fmt.is_float, fmt.block_align),
                         (44100, 1, 16, False, 2))

    def test_unsupported_formats_raise(self) -> None:
        with self.assertRaises(OSError):
            self._parse(self._ext(ga._WAVE_FORMAT_EXTENSIBLE, 2, 48000, 32, ADPCM))
        with self.assertRaises(OSError):
            self._parse(self._ext(2, 2, 48000, 16))
        with self.assertRaises(OSError):
            self._parse(self._ext(ga._WAVE_FORMAT_PCM, 0, 48000, 16))

    def test_extensible_needs_the_whole_subformat_guid(self) -> None:
        # Only the full KSDATAFORMAT_SUBTYPE_* GUIDs count, not their first field alone.
        for subformat in (ADPCM, "{00000003-0000-0000-0000-000000000000}",
                          "{00000001-0000-0010-8000-00AA00389B72}"):
            with self.subTest(subformat=subformat):
                with self.assertRaises(OSError) as ctx:
                    self._parse(self._ext(ga._WAVE_FORMAT_EXTENSIBLE, 2, 48000, 32, subformat))
                self.assertIn(subformat, str(ctx.exception))

    def test_extensible_needs_the_whole_extension(self) -> None:
        float_ext = ga._KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
        with self.assertRaises(OSError) as ctx:
            self._parse(self._ext(ga._WAVE_FORMAT_EXTENSIBLE, 2, 48000, 32, float_ext, cb_size=21))
        self.assertIn("cbSize 21", str(ctx.exception))
        longer = self._ext(ga._WAVE_FORMAT_EXTENSIBLE, 2, 48000, 32, float_ext, cb_size=24)
        self.assertTrue(self._parse(longer).is_float)
        # Plain PCM and float formats have no extension to check.
        self.assertEqual(self._parse(self._ext(ga._WAVE_FORMAT_IEEE_FLOAT, 2, 48000, 32, cb_size=0)), FLOAT_STEREO)

    def test_every_accepted_sample_type_converts(self) -> None:
        for is_float, bits in ((True, 32), (True, 64), (False, 16), (False, 24), (False, 32)):
            subformat = ga._KSDATAFORMAT_SUBTYPE_IEEE_FLOAT if is_float else ga._KSDATAFORMAT_SUBTYPE_PCM
            with self.subTest(is_float=is_float, bits=bits):
                fmt = self._parse(self._ext(ga._WAVE_FORMAT_EXTENSIBLE, 2, 48000, bits, subformat))
                self.assertEqual((fmt.is_float, fmt.bits, fmt.block_align), (is_float, bits, bits // 4))
                np.testing.assert_array_equal(ga._to_mono(bytes(3 * fmt.block_align), 3, fmt), np.zeros(3))

    def test_other_sample_types_are_refused_at_open(self) -> None:
        # Refused by the parser, so start() reports them instead of the first packet failing.
        for tag, bits, subformat in ((ga._WAVE_FORMAT_EXTENSIBLE, 16, ga._KSDATAFORMAT_SUBTYPE_IEEE_FLOAT),
                                     (ga._WAVE_FORMAT_IEEE_FLOAT, 24, ""),
                                     (ga._WAVE_FORMAT_PCM, 8, ""),
                                     (ga._WAVE_FORMAT_EXTENSIBLE, 20, ga._KSDATAFORMAT_SUBTYPE_PCM)):
            with self.subTest(tag=tag, bits=bits):
                with self.assertRaises(OSError) as ctx:
                    self._parse(self._ext(tag, 2, 48000, bits, subformat))
                self.assertIn("sample type", str(ctx.exception))

    def test_frames_must_be_packed(self) -> None:
        padded = self._ext(ga._WAVE_FORMAT_EXTENSIBLE, 2, 48000, 24, ga._KSDATAFORMAT_SUBTYPE_PCM)
        padded.Format.nBlockAlign = 8  # 24-bit samples in 32-bit slots, labelled as 24
        with self.assertRaises(OSError) as ctx:
            self._parse(padded)
        self.assertIn("layout", str(ctx.exception))
        # A 24-bit valid range in 32-bit containers says 32 bits and converts as int32.
        container = self._ext(ga._WAVE_FORMAT_EXTENSIBLE, 2, 48000, 32, ga._KSDATAFORMAT_SUBTYPE_PCM)
        container.wValidBitsPerSample = 24
        self.assertEqual(self._parse(container).bits, 32)


class TestToMono(unittest.TestCase):
    def test_float32_stereo_mean(self) -> None:
        data = np.array([[0.5, -0.5], [1.0, 0.0]], dtype=np.float32)
        mono = ga._to_mono(data.tobytes(), 2, FLOAT_STEREO)
        np.testing.assert_allclose(mono, [0.0, 0.5], atol=1e-7)
        self.assertEqual(mono.dtype, np.float64)

    def test_float64_mono(self) -> None:
        fmt = ga.MixFormat(rate=SR, channels=1, bits=64, is_float=True, block_align=8)
        data = np.array([0.25, -0.75], dtype=np.float64)
        np.testing.assert_array_equal(ga._to_mono(data.tobytes(), 2, fmt), data)

    def test_int16(self) -> None:
        fmt = ga.MixFormat(rate=SR, channels=1, bits=16, is_float=False, block_align=2)
        data = np.array([0, 16384, -32768], dtype=np.int16)
        np.testing.assert_allclose(ga._to_mono(data.tobytes(), 3, fmt), [0.0, 0.5, -1.0], atol=1e-9)

    def test_packed_int24(self) -> None:
        fmt = ga.MixFormat(rate=SR, channels=1, bits=24, is_float=False, block_align=3)
        values = [0, 0x400000, -0x800000, 0x7FFFFF, -1]
        raw = b"".join((v & 0xFFFFFF).to_bytes(3, "little") for v in values)
        expected = [v / float(1 << 23) for v in values]
        np.testing.assert_allclose(ga._to_mono(raw, len(values), fmt), expected, atol=1e-12)

    def test_int32(self) -> None:
        fmt = ga.MixFormat(rate=SR, channels=1, bits=32, is_float=False, block_align=4)
        data = np.array([0, 1 << 30, -(1 << 31)], dtype=np.int32)
        np.testing.assert_allclose(ga._to_mono(data.tobytes(), 3, fmt), [0.0, 0.5, -1.0], atol=1e-9)

    def test_six_channels_average(self) -> None:
        fmt = ga.MixFormat(rate=SR, channels=6, bits=32, is_float=True, block_align=24)
        data = np.arange(12, dtype=np.float32).reshape(2, 6) / 10.0
        np.testing.assert_allclose(ga._to_mono(data.tobytes(), 2, fmt), data.mean(axis=1), atol=1e-7)

    def test_unsupported_sizes_raise(self) -> None:
        with self.assertRaises(OSError):
            ga._to_mono(b"\0" * 4, 1, ga.MixFormat(rate=SR, channels=1, bits=16, is_float=True, block_align=2))
        with self.assertRaises(OSError):
            ga._to_mono(b"\0" * 4, 1, ga.MixFormat(rate=SR, channels=1, bits=8, is_float=False, block_align=1))


class TestResampler(unittest.TestCase):
    def _chunks(self, rs: ga._Resampler, x: np.ndarray, seed: int = 1) -> np.ndarray:
        rng = np.random.default_rng(seed)
        parts, i = [], 0
        while i < len(x):
            n = int(rng.integers(1, 1500))
            parts.append(rs.process(x[i:i + n]))
            i += n
        return np.concatenate(parts)

    def test_48k_passes_through(self) -> None:
        x = np.linspace(-1.0, 1.0, 480)
        self.assertIs(ga._Resampler(SR).process(x), x)

    def test_44100_keeps_a_1khz_tone(self) -> None:
        rate = 44100
        rs = ga._Resampler(rate)
        x = np.sin(2 * np.pi * 1000.0 * np.arange(rate) / rate)
        y = np.concatenate([rs.process(x[i:i + 441]) for i in range(0, rate, 441)])
        self.assertAlmostEqual(len(y), SR, delta=2)
        spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
        self.assertAlmostEqual(float(np.fft.rfftfreq(len(y), 1 / SR)[int(np.argmax(spec))]), 1000.0, delta=5.0)

    def test_96k_low_passes_before_decimating(self) -> None:
        rate = 96000
        t = np.arange(rate) / rate

        def level(freq: float) -> float:
            rs = ga._Resampler(rate)
            y = np.concatenate([rs.process(np.sin(2 * np.pi * freq * t[i:i + 960])) for i in range(0, rate, 960)])
            self.assertAlmostEqual(len(y), SR, delta=2)
            return float(np.sqrt(np.mean(y[SR // 2:] ** 2)))

        self.assertAlmostEqual(level(1000.0), np.sqrt(0.5), delta=0.01)
        # 30 kHz would fold onto 18 kHz; the low-pass removes it before decimation.
        self.assertLess(level(30000.0), 0.01)

    def test_streaming_matches_one_shot(self) -> None:
        rng = np.random.default_rng(7)
        for rate in (32000, 44100, 88200, 96000, 192000):
            with self.subTest(rate=rate):
                x = rng.standard_normal(rate // 2)
                whole = ga._Resampler(rate).process(x)
                parts = self._chunks(ga._Resampler(rate), x)
                self.assertEqual(len(parts), len(whole))
                np.testing.assert_allclose(parts, whole, atol=1e-9)

    def test_output_positions_follow_step_and_delay(self) -> None:
        # A ramp survives linear interpolation (and a normalized symmetric FIR) exactly,
        # so output j must equal its input position j * step - delay.
        for rate in (22050, 44100, 96000):
            with self.subTest(rate=rate):
                rs = ga._Resampler(rate)
                ramp = np.arange(rate, dtype=np.float64)
                y = self._chunks(rs, ramp, seed=rate)
                j = np.arange(len(y), dtype=np.float64)
                expected = j * rs.step - rs.delay
                settled = j * rs.step >= 2 * rs.delay + 1  # past the FIR start-up transient
                np.testing.assert_allclose(y[settled], expected[settled], atol=1e-6)

    def test_reset_starts_on_the_first_frame_again(self) -> None:
        rs = ga._Resampler(44100)
        rs.process(np.ones(1000))
        rs.reset()
        y = rs.process(np.arange(10, dtype=np.float64))
        self.assertEqual(y[0], 0.0)


class TestTimeline(unittest.TestCase):
    def test_exact_clock_gives_exact_blocks(self) -> None:
        signal = np.random.default_rng(0).standard_normal(480 * 200)
        blocks = _run(_timeline(), _packets(signal, 480, SR, 1000.0))
        self.assertEqual(len(blocks), 100)
        for k, (t, position, samples, gap) in enumerate(blocks):
            self.assertAlmostEqual(t, 1000.0 + k * ga.BLOCK_SEC, delta=1e-9)
            self.assertEqual(position, k * HOP)
            self.assertEqual(gap, k == 0)
            np.testing.assert_array_equal(samples, signal[k * HOP:(k + 1) * HOP])

    def test_qpc_jitter_is_smoothed(self) -> None:
        rng = np.random.default_rng(1)
        jitter = rng.uniform(-0.0005, 0.0005, 2000)
        blocks = _run(_timeline(), _packets(np.zeros(480 * 2000), 480, SR, 50.0, jitter))
        errors = [abs(t - (50.0 + k * ga.BLOCK_SEC)) for k, (t, _, _, _) in enumerate(blocks)]
        self.assertLess(max(errors[50:]), 0.00015)
        self.assertFalse(any(gap for _, _, _, gap in blocks[1:]))
        # Each packet moves the clock by at most 5 % of a sub-millisecond error, so
        # block spacing stays within a few tens of microseconds (position is exact).
        steps = np.diff([t for t, _, _, _ in blocks])
        self.assertLess(float(np.max(np.abs(steps - ga.BLOCK_SEC))), 0.0001)

    def test_device_clock_drift_is_tracked(self) -> None:
        ppm = 100e-6
        k = np.arange(3000)
        drift = k * 0.01 * ppm
        blocks = _run(_timeline(), _packets(np.zeros(480 * 3000), 480, SR, 10.0, drift))
        for i, (t, _, _, _) in enumerate(blocks[100:], start=100):
            self.assertAlmostEqual(t, 10.0 + i * ga.BLOCK_SEC * (1 + ppm), delta=0.00005)

    def test_single_late_stamp_is_ignored(self) -> None:
        offsets = np.zeros(400)
        offsets[200] = 0.005  # a delayed engine period, data continuous
        blocks = _run(_timeline(), _packets(np.zeros(480 * 400), 480, SR, 5.0, offsets))
        self.assertFalse(any(gap for _, _, _, gap in blocks[1:]))
        for k, (t, _, _, _) in enumerate(blocks):
            self.assertAlmostEqual(t, 5.0 + k * ga.BLOCK_SEC, delta=0.00005)

    def test_lasting_clock_step_moves_the_clock_without_a_gap(self) -> None:
        offsets = np.zeros(600)
        offsets[200:] = -0.004
        blocks = _run(_timeline(), _packets(np.zeros(480 * 600), 480, SR, 5.0, offsets))
        self.assertFalse(any(gap for _, _, _, gap in blocks[1:]))
        times = [t for t, _, _, _ in blocks]
        self.assertTrue(all(b > a for a, b in zip(times, times[1:])))
        for k in range(200, 300):
            self.assertAlmostEqual(times[k], 5.0 + k * ga.BLOCK_SEC - 0.004, delta=0.0001)

    def test_a_pause_too_short_for_one_stamp_to_tell_is_still_a_gap(self) -> None:
        # Process loopback pauses like this when the target's first stream starts or its
        # last one ends. The third stamp in a row settles that it is no jitter.
        for pause in (0.0035, 0.02466, 0.02816):
            with self.subTest(pause=pause):
                starts = [10.0 + part * (0.5 + pause) for part in range(6)]
                packets = [p for start in starts for p in _packets(np.zeros(480 * 50), 480, SR, start)]
                blocks = _run(_timeline(), packets)
                gaps = [k for k, b in enumerate(blocks) if b[3]]
                self.assertEqual(gaps, [0, 26, 51, 76, 101, 126])
                for start, k in zip(starts[1:], gaps[1:]):
                    self.assertAlmostEqual(blocks[k - 1][0], start - pause, delta=1e-6)  # went out too early
                    self.assertAlmostEqual(blocks[k][0], start + 0.02, delta=1e-9)
                    self.assertAlmostEqual(blocks[k][1] / SR, blocks[k][0] - 10.0, delta=1e-4)  # nothing adds up

    def test_a_short_pause_is_seen_however_late_the_reader_is(self) -> None:
        # Reads are late at the start of the run, or around the pause at 10.5.
        for name, busy_from, busy_until in (("at the start", 10.0, 10.1), ("around the pause", 10.45, 10.6)):
            with self.subTest(name):
                packets = _packets(np.zeros(480 * 50), 480, SR, 10.0) + _packets(np.zeros(480 * 50), 480, SR, 10.525)
                packets = [(m, q, d, max(r, busy_until) if r >= busy_from else r) for m, q, d, r in packets]
                blocks = _run(_timeline(), packets)
                self.assertEqual([k for k, b in enumerate(blocks) if b[3]], [0, 26])
                self.assertAlmostEqual(blocks[26][0], 10.545, delta=1e-9)

    def test_a_lasting_step_of_the_stamps_alone_is_not_a_gap(self) -> None:
        # With one packet unstamped, the run starts on a read time 12 ms late.
        for step, unstamped in ((0.008, 0), (0.008, 1), (-0.004, 0)):
            with self.subTest(step=step, unstamped=unstamped):
                packets = []
                for k, (m, q, d, _) in enumerate(_packets(np.zeros(480 * 100), 480, SR, 10.0)):
                    stamp = q + (step if k >= 20 else 0.0)  # the packets keep coming on time
                    packets.append((m, None if k < unstamped else stamp, d, q + 0.012))
                blocks = _run(_timeline(), packets + _packets(np.zeros(480 * 20), 480, SR, 13.0))
                self.assertEqual([k for k, b in enumerate(blocks) if b[3]], [0, 50])
                for k, (t, position, _, _) in enumerate(blocks[:50]):
                    self.assertEqual(position, k * HOP)
                    if k != 10:  # cut before the third stamp settled it
                        self.assertAlmostEqual(t, 10.0 + k * ga.BLOCK_SEC + (step if k > 10 else 0.0), delta=1e-6)
                self.assertAlmostEqual(blocks[50][0], 13.0, delta=1e-9)
                self.assertEqual(blocks[50][1], 3 * SR)  # the gap makes up for the step

    def test_noisy_stamps_take_longer_to_settle_a_step(self) -> None:
        noise = np.resize([-0.001, -0.001, 0.0, 0.001, 0.001], 200)
        for length, moved in ((10, 0.0), (160, 0.008)):  # packets with stamps about 8 ms late
            with self.subTest(length=length):
                packets = _packets(np.zeros(480 * 200), 480, SR, 10.0)
                for k in range(40, 40 + length):
                    mono, qpc, disc, received = packets[k]
                    # A hiccup delays the packets too; a lasting step is in the stamps alone.
                    packets[k] = (mono, qpc + 0.008 + float(noise[k]), disc, received + 0.008 - moved)
                blocks = _run(_timeline(), packets)
                self.assertEqual([k for k, b in enumerate(blocks) if b[3]], [0])
                for k in [*range(20), *range(33, 100)]:
                    expected = 10.0 + k * ga.BLOCK_SEC + (moved if k >= 33 else 0.0)
                    self.assertAlmostEqual(blocks[k][0], expected, delta=0.0002)

    def test_idle_gap_starts_a_new_run(self) -> None:
        first = _packets(np.ones(480 * 101), 480, SR, 100.0)  # 50 blocks + a partial one
        second = _packets(np.full(480 * 20, 2.0), 480, SR, 102.0)
        blocks = _run(_timeline(), first + second)
        self.assertEqual(len(blocks), 60)
        t, position, samples, gap = blocks[50]
        self.assertTrue(gap)
        self.assertAlmostEqual(t, 102.0, delta=1e-9)
        # The partial block is dropped; the position jumps by the missing second.
        self.assertEqual(position, 50 * HOP + int(round((102.0 - (100.0 + 50 * ga.BLOCK_SEC)) * SR)))
        self.assertTrue(np.all(samples == 2.0))
        self.assertTrue(all(np.all(s == 1.0) for _, _, s, _ in blocks[:50]))
        self.assertEqual([g for _, _, _, g in blocks].count(True), 2)

    def test_a_flag_on_a_packet_that_is_on_time_is_ignored(self) -> None:
        # Some drivers set the flag on every packet; the stamps prove nothing is missing.
        signal = np.random.default_rng(3).standard_normal(480 * 100)
        packets = [(mono, qpc, True, received) for mono, qpc, _, received in _packets(signal, 480, SR, 20.0)]
        blocks = _run(_timeline(), packets)
        self.assertEqual([k for k, b in enumerate(blocks) if b[3]], [0])
        self.assertEqual([p for _, p, _, _ in blocks], [k * HOP for k in range(50)])
        np.testing.assert_array_equal(np.concatenate([s for _, _, s, _ in blocks]), signal)

    def test_a_flagged_loss_shorter_than_a_pause_starts_a_new_run(self) -> None:
        first = _packets(np.ones(480 * 51), 480, SR, 20.0)  # 25 blocks and half of one
        second = _packets(np.full(480 * 20, 2.0), 480, SR, 20.518)  # 8 ms are missing
        mono, qpc, _, received = second[0]
        second[0] = (mono, qpc, True, received)
        blocks = _run(_timeline(), first + second)
        self.assertEqual([k for k, b in enumerate(blocks) if b[3]], [0, 25])
        t, position, samples, _ = blocks[25]
        self.assertAlmostEqual(t, 20.518, delta=1e-9)
        self.assertEqual(position, 25 * HOP + int(round(0.018 * SR)))  # the dropped half block and the loss
        self.assertTrue(np.all(samples == 2.0))

    def test_a_flag_inside_the_first_block_moves_the_run_instead_of_dropping_it(self) -> None:
        packets = _packets(np.zeros(480 * 100), 480, SR, 20.0)
        for k in range(1, len(packets)):  # 8 ms are lost after the very first packet
            mono, qpc, _, received = packets[k]
            packets[k] = (mono, qpc + 0.008, k == 1, received + 0.008)
        blocks = _run(_timeline(), packets)
        self.assertEqual(len(blocks), 50)
        self.assertEqual([k for k, b in enumerate(blocks) if b[3]], [0])
        for k, (t, position, _, _) in enumerate(blocks):
            self.assertAlmostEqual(t, 20.008 + k * ga.BLOCK_SEC, delta=1e-9)
            self.assertEqual(position, k * HOP)

    def test_flags_without_useful_stamps_never_starve_the_reader(self) -> None:
        exact = _packets(np.ones(480 * 100), 480, SR, 20.0)
        offsets = np.random.default_rng(4).uniform(-0.005, 0.005, 100)
        streams = {
            "no stamps": ([(m, None, True, r) for m, _, _, r in exact], 50),
            "stamps off by up to 5 ms": ([(m, q + float(o), True, r) for (m, q, _, r), o in zip(exact, offsets)], 30),
        }
        for name, (packets, at_least) in streams.items():
            with self.subTest(name):
                blocks = _run(_timeline(), packets)
                self.assertGreaterEqual(len(blocks), at_least)
                self.assertTrue(all(b[0] > a[0] for a, b in zip(blocks, blocks[1:])))
                self.assertTrue(all(b[1] - a[1] >= HOP for a, b in zip(blocks, blocks[1:])))

    def test_stamps_ahead_of_the_read_time_still_drive_the_clock(self) -> None:
        # Where stamps sit relative to the read time differs between endpoints.
        for lead in (0.0109, 0.15):
            with self.subTest(lead=lead):
                packets = []
                for start in (10.0, 10.5, 11.0):  # 0.2 s of sound, 0.3 s of nothing
                    packets += [(m, q, d, q - lead) for m, q, d, _ in _packets(np.zeros(480 * 20), 480, SR, start)]
                blocks = _run(_timeline(), packets)
                self.assertEqual([k for k, b in enumerate(blocks) if b[3]], [0, 10, 20])
                for k, (t, position, _, _) in enumerate(blocks):
                    expected = 0.5 * (k // 10) + ga.BLOCK_SEC * (k % 10)
                    self.assertAlmostEqual(t, 10.0 + expected, delta=1e-9)
                    self.assertEqual(position, int(round(expected * SR)))

    def test_a_stalled_reader_keeps_the_times_of_its_backlog(self) -> None:
        # The buffer keeps the oldest 200 ms while the reader is stuck for 3 s.
        packets = _packets(np.zeros(480 * 120), 480, SR, 10.0)
        for k in range(100, 120):
            mono, qpc, disc, _ = packets[k]
            packets[k] = (mono, qpc, disc, 14.0)
        blocks = _run(_timeline(), packets + _packets(np.zeros(480 * 20), 480, SR, 14.0))
        self.assertEqual([k for k, b in enumerate(blocks) if b[3]], [0, 60])
        for k, (t, position, _, _) in enumerate(blocks):
            expected = k * ga.BLOCK_SEC if k < 60 else 4.0 + (k - 60) * ga.BLOCK_SEC
            self.assertAlmostEqual(t, 10.0 + expected, delta=1e-9)
            self.assertEqual(position, int(round(expected * SR)))

    def test_missing_or_implausible_stamps_keep_counting(self) -> None:
        packets = _packets(np.zeros(480 * 100), 480, SR, 30.0)
        for k in range(10, 90, 3):
            mono, qpc, disc, received = packets[k]
            packets[k] = (mono, None, disc, received)
        mono, qpc, disc, received = packets[41]
        packets[41] = (mono, qpc - 5.0, disc, received)  # stale stamp: ignored
        blocks = _run(_timeline(), packets)
        self.assertEqual(len(blocks), 50)
        for k, (t, position, _, gap) in enumerate(blocks):
            self.assertAlmostEqual(t, 30.0 + k * ga.BLOCK_SEC, delta=1e-6)
            self.assertEqual(position, k * HOP)
            self.assertEqual(gap, k == 0)

    def test_stamps_far_from_the_read_time_are_not_believed(self) -> None:
        for offset in (-5.0, 5.0):
            with self.subTest(offset=offset):
                packets = _packets(np.zeros(480 * 100), 480, SR, 30.0)
                for k in (0, 41):
                    mono, qpc, disc, received = packets[k]
                    packets[k] = (mono, qpc + offset, disc, received)
                blocks = _run(_timeline(), packets)
                self.assertEqual([k for k, b in enumerate(blocks) if b[3]], [0])
                for k, (t, position, _, _) in enumerate(blocks):
                    self.assertAlmostEqual(t, 30.0 + k * ga.BLOCK_SEC, delta=1e-9)
                    self.assertEqual(position, k * HOP)

    def test_scattered_stamp_errors_do_not_move_the_clock(self) -> None:
        errors = np.zeros(200)
        errors[10:] = np.resize([0.02, -0.005, -0.005], 190)
        blocks = _run(_timeline(), _packets(np.zeros(480 * 200), 480, SR, 10.0, errors))
        self.assertEqual([k for k, b in enumerate(blocks) if b[3]], [0])
        for k, (t, _, _, _) in enumerate(blocks):
            self.assertAlmostEqual(t, 10.0 + k * ga.BLOCK_SEC, delta=1e-9)

    def test_a_new_run_starts_with_a_clean_resampler(self) -> None:
        for rate in (44_100, 96_000):
            with self.subTest(rate=rate):
                size = rate // 100
                first = _packets(np.ones(size * 31), size, rate, 10.0)
                second = _packets(np.zeros(size * 30), size, rate, 11.0)
                blocks = _run(_timeline(rate), first + second)
                start = [k for k, b in enumerate(blocks) if b[3]][1]
                self.assertGreater(len(blocks), start + 10)
                self.assertTrue(all(np.all(s == 0.0) for _, _, s, _ in blocks[start:]))

    def test_an_overlapping_run_does_not_shift_later_positions(self) -> None:
        first = _packets(np.zeros(480 * 40), 480, SR, 10.0)  # until 10.4
        second = _packets(np.zeros(480 * 20), 480, SR, 10.39)
        mono, qpc, _, received = second[0]
        second[0] = (mono, qpc, True, received)
        third = _packets(np.zeros(480 * 20), 480, SR, 11.0)
        blocks = _run(_timeline(), first + second + third)
        self.assertEqual([k for k, b in enumerate(blocks) if b[3]], [0, 20, 30])
        self.assertEqual([p for _, p, _, _ in blocks[:30]], [k * HOP for k in range(30)])  # never back
        self.assertEqual([p for _, p, _, _ in blocks[30:]], [SR + k * HOP for k in range(10)])

    def test_without_stamps_a_long_pause_starts_a_new_run(self) -> None:
        first = [(m, None, d, r) for m, _, d, r in _packets(np.ones(480 * 100), 480, SR, 10.0)]
        second = [(m, None, d, r) for m, _, d, r in _packets(np.full(480 * 20, 2.0), 480, SR, 15.0)]
        blocks = _run(_timeline(), first + second)
        self.assertEqual([k for k, b in enumerate(blocks) if b[3]], [0, 50])
        t, position, samples, _ = blocks[50]
        self.assertAlmostEqual(t, 15.0013, delta=1e-9)  # the receipt time is all there is
        self.assertEqual(position, 50 * HOP + int(round(4.0 * SR)))
        self.assertTrue(np.all(samples == 2.0))

    def test_without_stamps_a_reading_stall_is_not_a_pause(self) -> None:
        packets = [(m, None, d, r) for m, _, d, r in _packets(np.zeros(480 * 100), 480, SR, 10.0)]
        for k in range(40, 70):  # the reader stalls, then reads 30 queued packets at once
            mono, qpc, disc, _ = packets[k]
            packets[k] = (mono, qpc, disc, 10.7)
        blocks = _run(_timeline(), packets)
        self.assertEqual([k for k, b in enumerate(blocks) if b[3]], [0])
        self.assertEqual([p for _, p, _, _ in blocks], [k * HOP for k in range(50)])

    def test_run_without_a_stamp_takes_the_first_real_one(self) -> None:
        packets = _packets(np.zeros(480 * 40), 480, SR, 7.0)
        mono, qpc, disc, received = packets[0]
        packets[0] = (mono, None, disc, received + 0.02)
        blocks = _run(_timeline(), packets)
        for k, (t, _, _, _) in enumerate(blocks):
            self.assertAlmostEqual(t, 7.0 + k * ga.BLOCK_SEC, delta=1e-9)

    def test_late_guess_is_corrected_after_blocks_went_out(self) -> None:
        # The first packets carry no stamp and arrive 50 ms late; blocks go out on the
        # receipt-time guess, then the first real stamp pulls the clock back.
        packets = _packets(np.zeros(480 * 60), 480, SR, 7.0)
        for k in range(10):
            mono, qpc, disc, received = packets[k]
            packets[k] = (mono, None, disc, received + 0.05)
        blocks = _run(_timeline(), packets)
        times = [t for t, _, _, _ in blocks]
        self.assertTrue(all(b > a for a, b in zip(times, times[1:])))
        self.assertFalse(any(gap for _, _, _, gap in blocks[1:]))
        for k in range(10, len(blocks)):
            self.assertAlmostEqual(times[k], 7.0 + k * ga.BLOCK_SEC, delta=1e-9)

    def test_a_pause_after_an_unstamped_start_is_a_gap(self) -> None:
        for queued in (1, 2, 5):  # packets without a stamp before the pause
            with self.subTest(queued=queued):
                first = [(m, None, d, r) for m, _, d, r in _packets(np.ones(480 * queued), 480, SR, 10.0)]
                second = _packets(np.full(480 * 20, 2.0), 480, SR, 10.3)
                blocks = _run(_timeline(), first + second)
                early = queued // 2
                self.assertEqual(len(blocks), early + 10)
                self.assertTrue(all(np.all(s == 1.0) for _, _, s, _ in blocks[:early]))
                self.assertTrue(all(np.all(s == 2.0) for _, _, s, _ in blocks[early:]))
                self.assertEqual([k for k, b in enumerate(blocks) if b[3]], sorted({0, early}))
                self.assertAlmostEqual(blocks[early][0], 10.3, delta=1e-9)
                for t, position, _, _ in blocks:
                    self.assertAlmostEqual(position / SR, t - blocks[0][0], delta=1e-4)

    def test_an_unstamped_start_alone_is_not_a_pause(self) -> None:
        # The first packets stamped after the unstamped ones are either ahead of their read
        # time, or read late because the reader was busy until 10.3.
        for name, lead, busy_until in (("stamps lead", 0.15, 0.0), ("reader stalls", -0.0013, 10.3)):
            with self.subTest(name):
                packets = []
                for k, (m, q, d, _) in enumerate(_packets(np.zeros(480 * 40), 480, SR, 10.0)):
                    packets.append((m, None, d, q - lead) if k < 3 else (m, q, d, max(q - lead, busy_until)))
                blocks = _run(_timeline(), packets)
                self.assertEqual([k for k, b in enumerate(blocks) if b[3]], [0])
                self.assertEqual([p for _, p, _, _ in blocks], [k * HOP for k in range(20)])
                for k, (t, _, _, _) in enumerate(blocks[1:], 1):  # block 0 went out on the guess
                    self.assertAlmostEqual(t, 10.0 + k * ga.BLOCK_SEC, delta=1e-9)

    def test_positions_do_not_drift_when_gaps_begin_without_a_stamp(self) -> None:
        for unstamped in (1, 2, 3):
            with self.subTest(unstamped=unstamped):
                packets = []
                for second in range(6):  # 0.2 s of sound every second, read 12 ms after its stamps
                    for k, (m, q, _, _) in enumerate(_packets(np.zeros(480 * 20), 480, SR, 10.0 + second)):
                        packets.append((m, None if second and k < unstamped else q, False, q + 0.012))
                blocks = _run(_timeline(), packets)
                self.assertEqual(sum(b[3] for b in blocks), 6)
                # The first packets of a run are placed by their read time, 12 ms late. That
                # error must not add up from gap to gap.
                error = [position / SR - (t - 10.0) for t, position, _, _ in blocks]
                self.assertLess(max(abs(e) for e in error), 0.0125)
                if unstamped == 1:  # the stamp came before the first block went out
                    self.assertLess(max(abs(e) for e in error), 1e-4)

    def test_44100_blocks_follow_the_device_clock(self) -> None:
        blocks = _run(_timeline(44100), _packets(np.zeros(441 * 300), 441, 44100, 3.0))
        self.assertGreater(len(blocks), 140)
        for k, (t, position, _, gap) in enumerate(blocks):
            self.assertAlmostEqual(t, 3.0 + k * ga.BLOCK_SEC, delta=1e-9)
            self.assertEqual(position, k * HOP)
            self.assertEqual(gap, k == 0)

    def test_96k_blocks_account_for_the_lowpass_delay(self) -> None:
        rs = ga._Resampler(96000)
        blocks = _run(_timeline(96000), _packets(np.zeros(960 * 100), 960, 96000, 3.0))
        lead = rs.delay / 96000
        for k, (t, _, _, _) in enumerate(blocks):
            self.assertAlmostEqual(t, 3.0 + k * ga.BLOCK_SEC - lead, delta=1e-9)

    def test_time_never_runs_backwards_across_runs(self) -> None:
        first = _packets(np.zeros(480 * 40), 480, SR, 50.0)
        second = _packets(np.zeros(480 * 40), 480, SR, 50.05)  # claims to overlap
        mono, qpc, _, received = second[0]
        second[0] = (mono, qpc, True, received)
        blocks = _run(_timeline(), first + second)
        times = [t for t, _, _, _ in blocks]
        positions = [p for _, p, _, _ in blocks]
        self.assertTrue(all(b > a for a, b in zip(times, times[1:])))
        self.assertTrue(all(b - a >= HOP for a, b in zip(positions, positions[1:])))
        self.assertEqual(positions[20], positions[19] + HOP)
        self.assertTrue(blocks[20][3])
        # Once the new run's clock passes the old one, its own stamps apply again.
        self.assertAlmostEqual(times[-1], 50.05 + 19 * ga.BLOCK_SEC, delta=1e-9)

    def test_push_needs_a_stream(self) -> None:
        with self.assertRaises(RuntimeError):
            ga._Timeline().push(np.zeros(480), 1.0, False, 1.0)


class _FakeStream:
    def __init__(self, source: str = "system", fmt: ga.MixFormat = FLOAT_STEREO,
                 packets: list | None = None, fails: bool = False) -> None:
        self.source = source
        self.format = fmt
        self._packets = list(packets or [])
        self._fails = fails  # once the packets are used up
        self.reads = 0
        self.waits: list[float] = []
        self.closed = False

    def read(self) -> ga._Packet | None:
        self.reads += 1
        if self._packets:
            return self._packets.pop(0)
        if self._fails:
            raise OSError("device removed")
        return None

    def wait(self, timeout: float) -> None:
        self.waits.append(timeout)
        time.sleep(min(timeout, 0.001))

    def close(self) -> None:
        self.closed = True


def _stream_packets(count: int, t0: float, value: float = 0.25) -> list[ga._Packet]:
    """``count`` packets of 480 stereo float frames with exact stamps from ``t0``."""
    data = np.full((480, 2), value, dtype=np.float32).tobytes()
    return [ga._Packet(data, 480, 0, t0 + k * 0.01, t0 + k * 0.01 + 0.0013) for k in range(count)]


class _FakeCapture(ga.GameAudioCapture):
    def __init__(self, system=None, process=None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.system = system
        self.process = process

    def _open_process_loopback(self, pid: int):
        if isinstance(self.process, Exception):
            raise self.process
        return self.process

    def _open_system_loopback(self):
        if isinstance(self.system, Exception):
            raise self.system
        if callable(self.system):
            return self.system()
        return self.system


def _wait_for(predicate, timeout: float = 10.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


class TestCaptureThread(unittest.TestCase):
    def test_blocks_flow_to_a_reader_in_order(self) -> None:
        t0 = time.perf_counter()
        capture = _FakeCapture(system=_FakeStream(packets=_stream_packets(40, t0)))
        reader = capture.reader()
        with capture:
            self.assertTrue(capture.start())
            self.assertEqual(capture.source, "system")
            self.assertEqual(capture.mix_format, FLOAT_STEREO)
            got: list[ga.AudioBlock] = []
            deadline = time.perf_counter() + 10.0
            while len(got) < 20 and time.perf_counter() < deadline:
                got.extend(reader.read(timeout=0.5))
        self.assertEqual([b.index for b in got], list(range(20)))
        self.assertEqual([b.position for b in got], [k * HOP for k in range(20)])
        self.assertTrue(got[0].gap)
        self.assertFalse(any(b.gap for b in got[1:]))
        self.assertTrue(all(np.allclose(b.samples, 0.25) for b in got))
        for k, block in enumerate(got):
            self.assertAlmostEqual(block.t, t0 + k * ga.BLOCK_SEC, delta=1e-9)
        self.assertEqual(reader.missed, 0)

    def test_blocks_are_read_only(self) -> None:
        capture = _FakeCapture(system=_FakeStream(packets=_stream_packets(4, time.perf_counter())))
        reader = capture.reader()
        with capture:
            capture.start()
            self.assertTrue(_wait_for(lambda: len(capture.blocks_since(0.0)) == 2))
        block = reader.read(timeout=0)[0]
        with self.assertRaises(ValueError):
            block.samples[0] = 1.0

    def test_reader_since_replays_history_and_none_starts_live(self) -> None:
        t0 = time.perf_counter()
        capture = _FakeCapture(system=_FakeStream(packets=_stream_packets(20, t0)))
        with capture:
            capture.start()
            self.assertTrue(_wait_for(lambda: len(capture.blocks_since(0.0)) == 10))
            history = capture.reader(since=t0 + 0.1)
            live = capture.reader()
            replayed = history.read(timeout=0)
            self.assertEqual([b.index for b in replayed], list(range(5, 10)))
            self.assertEqual(live.read(timeout=0.05), [])
            self.assertEqual([b.index for b in capture.blocks_since(t0 + 0.15)], [8, 9])
            later = capture.reader(since=t0 + 100.0)
            self.assertEqual(later.read(timeout=0.05), [])

    def test_slow_reader_counts_missed_blocks(self) -> None:
        capture = _FakeCapture(system=_FakeStream(packets=_stream_packets(40, time.perf_counter())),
                               history_sec=0.1)
        reader = capture.reader()
        kept = capture._blocks.maxlen or 0
        with capture:
            capture.start()
            self.assertTrue(_wait_for(lambda: capture.blocks_since(0.0)[-1:] != []
                                      and capture.blocks_since(0.0)[-1].index == 19))
            got = reader.read(timeout=0)
        self.assertEqual(kept, 5)
        self.assertEqual([b.index for b in got], list(range(20 - kept, 20)))
        self.assertEqual(reader.missed, 20 - kept)

    def test_read_times_out_and_close_releases_a_waiting_reader(self) -> None:
        capture = _FakeCapture(system=_FakeStream())
        with capture:
            capture.start()
            reader = capture.reader()
            started = time.perf_counter()
            self.assertEqual(reader.read(timeout=0.05), [])
            self.assertGreaterEqual(time.perf_counter() - started, 0.04)
            result: list = []
            waiter = threading.Thread(target=lambda: result.append(reader.read(timeout=30.0)))
            waiter.start()
            time.sleep(0.05)
            started = time.perf_counter()
            reader.close()
            waiter.join(timeout=10.0)
            self.assertFalse(waiter.is_alive())
            self.assertLess(time.perf_counter() - started, 5.0)
            self.assertEqual(result, [[]])
            self.assertTrue(reader.closed)
            self.assertEqual(reader.read(timeout=5.0), [])

    def test_sleeps_on_the_event_whenever_nothing_is_queued(self) -> None:
        stream = _FakeStream()
        with _FakeCapture(system=stream) as capture:
            self.assertTrue(capture.start())
            self.assertTrue(_wait_for(lambda: stream.reads >= 5))
        self.assertEqual(stream.waits, [ga._WAIT_SEC] * stream.reads)

    def test_com_is_left_after_the_stream_is_closed(self) -> None:
        for owed in (True, False):
            with self.subTest(owed=owed):
                stream, left = _FakeStream(), []
                with mock.patch.object(ga, "_com_initialize", lambda: owed), \
                        mock.patch.object(ga, "_com_uninitialize", lambda: left.append(stream.closed)), \
                        _FakeCapture(system=stream) as capture:
                    self.assertTrue(capture.start())
                    capture.stop()
                self.assertEqual(left, [True] if owed else [])

    def test_since_in_the_future_skips_the_blocks_before_it(self) -> None:
        t0 = time.perf_counter()
        capture = _FakeCapture(system=_FakeStream(packets=_stream_packets(40, t0)))
        reader = capture.reader(since=t0 + 0.199)
        got: list[ga.AudioBlock] = []
        with capture:
            self.assertTrue(capture.start())
            deadline = time.perf_counter() + 10.0
            while len(got) < 10 and time.perf_counter() < deadline:
                got.extend(reader.read(timeout=0.5))
        self.assertEqual([b.index for b in got], list(range(10, 20)))
        self.assertEqual(reader.missed, 0)

    def test_blocks_lost_before_since_do_not_count_as_missed(self) -> None:
        for since, missed in ((0.3, 0), (0.2, 5)):  # the ring ends up with blocks 15 to 19
            with self.subTest(since=since):
                t0 = time.perf_counter()
                capture = _FakeCapture(system=_FakeStream(packets=_stream_packets(40, t0)), history_sec=0.1)
                reader = capture.reader(since=t0 + since - 0.001)
                with capture:
                    capture.start()
                    self.assertTrue(_wait_for(lambda: capture._next_index == 20))
                    self.assertEqual([b.index for b in reader.read(timeout=0)], list(range(15, 20)))
                self.assertEqual(reader.missed, missed)

    def test_samples_are_finite_and_within_full_scale(self) -> None:
        inf = float("inf")
        for value, expected in ((1.4, 1.0), (-1.4, -1.0), (inf, 1.0), (-inf, -1.0), (float("nan"), 0.0)):
            with self.subTest(value=value):
                packets = _stream_packets(2, time.perf_counter(), value)
                capture = _FakeCapture(system=_FakeStream(packets=packets))
                with capture:
                    capture.start()
                    self.assertTrue(_wait_for(lambda: len(capture.blocks_since(0.0)) == 1))
                self.assertTrue(np.all(capture.blocks_since(0.0)[0].samples == expected))

    def test_stopped_capture_waits_out_the_timeout_instead_of_spinning(self) -> None:
        capture = _FakeCapture(system=_FakeStream())
        capture.start()
        reader = capture.reader()
        capture.stop()
        self.assertFalse(capture.running)
        started = time.perf_counter()
        self.assertEqual(reader.read(timeout=0.05), [])
        self.assertGreaterEqual(time.perf_counter() - started, 0.04)

    def test_open_failure_is_reported(self) -> None:
        capture = _FakeCapture(system=OSError("no playback device"))
        self.assertFalse(capture.start())
        self.assertEqual(capture.error, "no playback device")
        self.assertFalse(capture.running)
        capture.stop()

    def test_process_loopback_is_preferred(self) -> None:
        stream = _FakeStream(source="process")
        capture = _FakeCapture(system=OSError("must not be used"), process=stream, process_id=1234)
        with capture:
            self.assertTrue(capture.start())
            self.assertEqual(capture.source, "process")
            self.assertIsNone(capture.process_error)

    def test_falls_back_to_the_playback_device(self) -> None:
        capture = _FakeCapture(system=_FakeStream(), process=OSError("needs build 19041"), process_id=1234)
        with capture:
            with self.assertLogs(ga._LOG, "WARNING") as logs:  # other programs are recorded too
                self.assertTrue(capture.start())
            self.assertIn("needs build 19041", logs.output[0])
            self.assertEqual(capture.source, "system")
            self.assertEqual(capture.process_error, "needs build 19041")

    def test_no_fallback_when_disabled(self) -> None:
        capture = _FakeCapture(system=_FakeStream(), process=OSError("activation failed"),
                               process_id=1234, system_fallback=False)
        self.assertFalse(capture.start())
        self.assertEqual(capture.error, "activation failed")
        self.assertEqual(capture.process_error, "activation failed")
        capture.stop()

    def test_no_process_id_and_no_fallback_records_nothing(self) -> None:
        # window_process_id() returns None when the game window is gone.
        stream = _FakeStream()
        capture = _FakeCapture(system=stream, process_id=None, system_fallback=False)
        self.assertFalse(capture.start())
        self.assertIn("no process id", capture.error or "")
        self.assertIsNone(capture.source)
        self.assertEqual(stream.reads, 0)
        capture.stop()

    def test_device_error_stops_the_capture_quietly(self) -> None:
        stream = _FakeStream(packets=_stream_packets(4, time.perf_counter()), fails=True)
        capture = _FakeCapture(system=stream)
        reader = capture.reader()
        with self.assertLogs(ga._LOG, "WARNING"):
            self.assertTrue(capture.start())
            self.assertTrue(_wait_for(lambda: not capture.running))
            capture.stop()
        self.assertEqual(capture.error, "device removed")
        self.assertTrue(stream.closed)
        self.assertEqual(len(reader.read(timeout=0)), 2)
        self.assertEqual(reader.read(timeout=0.01), [])

    def test_start_waits_for_a_failed_capture_to_release_the_device(self) -> None:
        closing, release = threading.Event(), threading.Event()
        first = _FakeStream(fails=True)

        def slow_close() -> None:
            closing.set()
            release.wait(10.0)
            first.closed = True

        capture = _FakeCapture(system=first)
        with mock.patch.object(first, "close", slow_close), self.assertLogs(ga._LOG, "WARNING"):
            self.assertTrue(capture.start())
            self.assertTrue(closing.wait(10.0))
            self.assertFalse(capture.running)  # no more blocks, although the device is still held
            self.assertEqual(capture.error, "device removed")
            self.assertFalse(capture.start(timeout=0.05))
            self.assertIn("shutting down", capture.error or "")
            capture.system = _FakeStream(packets=_stream_packets(2, time.perf_counter()))
            threading.Timer(0.1, release.set).start()
            self.assertTrue(capture.start(timeout=10.0))
        self.assertTrue(first.closed)
        self.assertTrue(capture.running)
        self.assertIsNone(capture.error)
        self.assertTrue(_wait_for(lambda: len(capture.blocks_since(0.0)) == 1))
        capture.stop()

    def test_start_after_a_stop_that_gave_up_opens_a_new_stream(self) -> None:
        release = threading.Event()
        first, second = _FakeStream(), _FakeStream()
        capture = _FakeCapture(system=first)
        with mock.patch.object(first, "close", lambda: release.wait(10.0)), \
                mock.patch.object(ga, "_STOP_TIMEOUT", 0.05):
            self.assertTrue(capture.start())
            capture.stop()  # the device hangs, so this gives up
            self.assertFalse(capture.running)
            capture.system = second
            self.assertFalse(capture.start(timeout=0.05))
            release.set()
            self.assertTrue(capture.start(timeout=10.0))
        self.assertTrue(_wait_for(lambda: second.reads > 0))
        self.assertTrue(capture.running)
        capture.stop()

    def test_start_gives_up_when_the_task_is_stopped(self) -> None:
        release, stream = threading.Event(), _FakeStream()

        def slow_open():
            release.wait(10.0)
            return stream

        capture = _FakeCapture(system=slow_open)
        started = time.perf_counter()
        self.assertFalse(capture.start(timeout=10.0, stopped=lambda: True))
        self.assertLess(time.perf_counter() - started, 5.0)
        self.assertIn("stopped", capture.error or "")
        self.assertFalse(capture.running)
        release.set()
        self.assertTrue(_wait_for(lambda: stream.closed))  # without a call to stop()
        self.assertEqual(stream.reads, 0)
        capture.stop()
        self.assertFalse(capture.running)

    def test_a_stop_check_that_raises_gives_up_the_opening(self) -> None:
        release, stream = threading.Event(), _FakeStream()

        def slow_open():
            release.wait(10.0)
            return stream

        def stopped() -> bool:
            raise InterruptedError("task stopped")

        capture = _FakeCapture(system=slow_open)
        with self.assertRaises(InterruptedError):
            capture.start(timeout=10.0, stopped=stopped)
        self.assertIn("stopped", capture.error or "")
        self.assertFalse(capture.running)
        release.set()
        self.assertTrue(_wait_for(lambda: stream.closed))  # without a call to stop() or start()
        self.assertEqual(stream.reads, 0)
        self.assertFalse(capture.running)
        capture.stop()

    def test_start_works_again_after_a_stop_check_that_raised(self) -> None:
        release = threading.Event()
        first, second = _FakeStream(), _FakeStream()

        def slow_open():
            release.wait(10.0)
            return first

        def stopped() -> bool:
            raise InterruptedError("task stopped")

        capture = _FakeCapture(system=slow_open)
        with self.assertRaises(InterruptedError):
            capture.start(timeout=10.0, stopped=stopped)
        capture.system = second
        threading.Timer(0.05, release.set).start()
        self.assertTrue(capture.start(timeout=5.0))
        self.assertTrue(first.closed)
        self.assertEqual(first.reads, 0)
        self.assertTrue(_wait_for(lambda: second.reads > 0))
        capture.stop()

    def test_start_timeout_keeps_its_message_and_allows_a_retry(self) -> None:
        release = threading.Event()

        def slow_open():
            release.wait(10.0)
            raise OSError("late failure")

        capture = _FakeCapture(system=slow_open)
        self.assertFalse(capture.start(timeout=0.05))
        self.assertIn("took longer", capture.error or "")
        release.set()
        capture.stop()
        self.assertIn("took longer", capture.error or "")
        capture.system = _FakeStream()
        self.assertTrue(capture.start())
        capture.stop()

    def test_restart_continues_indexes_and_positions(self) -> None:
        t0 = time.perf_counter()
        capture = _FakeCapture(system=_FakeStream(packets=_stream_packets(4, t0)))
        reader = capture.reader()
        capture.start()
        self.assertTrue(_wait_for(lambda: len(capture.blocks_since(0.0)) == 2))
        capture.stop()
        capture.system = _FakeStream(packets=_stream_packets(4, t0 + 1.0))
        self.assertTrue(capture.start())
        self.assertTrue(_wait_for(lambda: len(capture.blocks_since(0.0)) == 4))
        capture.stop()
        blocks = reader.read(timeout=0)
        self.assertEqual([b.index for b in blocks], [0, 1, 2, 3])
        self.assertEqual([b.gap for b in blocks], [True, False, True, False])
        self.assertEqual(blocks[2].position, 2 * HOP + int(round((t0 + 1.0 - (t0 + 0.04)) * SR)))
        self.assertAlmostEqual(blocks[2].t, t0 + 1.0, delta=1e-9)

    def test_start_twice_is_harmless(self) -> None:
        capture = _FakeCapture(system=_FakeStream())
        with capture:
            self.assertTrue(capture.start())
            self.assertTrue(capture.start())

    def test_history_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            ga.GameAudioCapture(history_sec=0.0)

    @unittest.skipIf(WINDOWS, "only meaningful off Windows")
    def test_needs_windows(self) -> None:
        capture = ga.GameAudioCapture()
        self.assertFalse(capture.start())
        self.assertIn("Windows", capture.error or "")
        self.assertIsNone(ga.window_process_id(1234))


class TestComLayout(unittest.TestCase):
    def test_structure_sizes_match_the_windows_abi(self) -> None:
        self.assertEqual(ctypes.sizeof(ga.GUID), 16)
        self.assertEqual(ctypes.sizeof(ga.WAVEFORMATEX), 18)
        self.assertEqual(ctypes.sizeof(ga.WAVEFORMATEXTENSIBLE), 40)
        self.assertEqual(ctypes.sizeof(ga._ActivationParams), 12)
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual(ctypes.sizeof(ga._PropVariant), 24)
            self.assertEqual(ga._PropVariant.blob.offset, 8)
            self.assertEqual(ga._Blob.pBlobData.offset, 8)

    def test_guid_bytes(self) -> None:
        for text in (ga._IID_IUnknown, ga._IID_IAgileObject, ga._IID_IAudioClient,
                     ga._KSDATAFORMAT_SUBTYPE_PCM, ga._KSDATAFORMAT_SUBTYPE_IEEE_FLOAT):
            self.assertEqual(bytes(ga.GUID(text)), uuid.UUID(text).bytes_le)
            self.assertEqual(str(ga.GUID(text)), text)

    def test_window_process_id_needs_a_window(self) -> None:
        self.assertIsNone(ga.window_process_id(0))
        self.assertIsNone(ga.window_process_id(None))


class _PacedStream(_FakeStream):
    """Hands out each packet once its read time has come, like a device."""

    def read(self) -> ga._Packet | None:
        if self._packets and self._packets[0].received > time.perf_counter():
            return None
        return super().read()


class TestSelfCheck(unittest.TestCase):
    def _main(self, stream: _FakeStream, *argv: str) -> tuple[int, str]:
        capture = _FakeCapture(system=stream)
        with mock.patch.object(ga, "GameAudioCapture", lambda *_args, **_kwargs: capture), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = ga._main(list(argv))
        return code, out.getvalue()

    def test_prints_statistics(self) -> None:
        code, out = self._main(_PacedStream(packets=_stream_packets(1000, time.perf_counter())), "--seconds", "0.3")
        self.assertEqual(code, 0, out)
        for text in ("source: system", "48000 Hz, 2 ch, 32-bit float", "gaps: 0, missed: 0", "rms -12.0 dBFS"):
            self.assertIn(text, out)

    def test_a_capture_that_dies_early_is_a_failure(self) -> None:
        stream = _PacedStream(packets=_stream_packets(30, time.perf_counter()), fails=True)
        started = time.perf_counter()
        with self.assertLogs(ga._LOG, "WARNING"):
            code, out = self._main(stream, "--seconds", "30")
        self.assertLess(time.perf_counter() - started, 10.0)
        self.assertEqual(code, 1, out)
        self.assertIn("device removed", out)


@unittest.skipUnless(WINDOWS, "COM callbacks need Windows")
class TestCompletionHandler(unittest.TestCase):
    def setUp(self) -> None:
        table, _ = ga._handler_vtable()
        hr = ctypes.c_long
        self.query = ctypes.WINFUNCTYPE(hr, ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.POINTER(ctypes.c_void_p))(table[0])
        self.add_ref = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(table[1])
        self.release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(table[2])
        self.completed = ctypes.WINFUNCTYPE(hr, ctypes.c_void_p, ctypes.c_void_p)(table[3])

    def test_object_points_at_the_shared_vtable(self) -> None:
        handler = ga._CompletionHandler()
        table, _ = ga._handler_vtable()
        vtbl = ctypes.cast(handler.address, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        self.assertEqual([vtbl[i] for i in range(4)], [table[i] for i in range(4)])
        handler.release()
        self.assertNotIn(handler.address, ga._handlers)

    def test_the_vtable_is_built_under_the_lock(self) -> None:
        # @cache alone lets two threads build one each, and frees the one that loses.
        build, locked = ga._handler_vtable, []

        def watched():
            locked.append(ga._handlers_lock.locked())
            return build()

        with mock.patch.object(ga, "_handler_vtable", watched):
            handler = ga._CompletionHandler()
        handler.release()
        self.assertEqual(locked, [True])

    def test_reference_counting_and_interfaces(self) -> None:
        handler = ga._CompletionHandler(keep=("params",))
        out = ctypes.c_void_p()
        for iid in (ga._IID_IUnknown, ga._IID_IAgileObject, ga._IID_IActivateAudioInterfaceCompletionHandler):
            guid = ga.GUID(iid)
            self.assertEqual(self.query(handler.address, ctypes.addressof(guid), ctypes.byref(out)), 0)
            self.assertEqual(out.value, handler.address)
        self.assertEqual(ga._handlers[handler.address].refs, 4)
        other = ga.GUID(ga._IID_IAudioClient)
        out = ctypes.c_void_p(123)
        self.assertEqual(self.query(handler.address, ctypes.addressof(other), ctypes.byref(out)),
                         ga._E_NOINTERFACE)
        self.assertIsNone(out.value)
        self.assertEqual(self.query(handler.address, ctypes.addressof(other), None), ga._E_POINTER)
        self.assertEqual(self.add_ref(handler.address), 5)
        for expected in (4, 3, 2, 1):
            self.assertEqual(self.release(handler.address), expected)
        self.assertFalse(handler.done.is_set())
        self.assertEqual(self.completed(handler.address, None), 0)
        self.assertTrue(handler.done.is_set())
        handler.release()
        self.assertNotIn(handler.address, ga._handlers)
        # A late call on a released object must not crash.
        self.assertEqual(self.release(handler.address), 0)
        self.assertEqual(self.add_ref(handler.address), 0)
        self.assertEqual(self.completed(handler.address, None), 0)

    def test_system_holding_a_reference_keeps_the_object(self) -> None:
        handler = ga._CompletionHandler()
        self.add_ref(handler.address)  # as ActivateAudioInterfaceAsync would
        handler.release()  # our side gives up (for example after a timeout)
        self.assertIn(handler.address, ga._handlers)
        self.assertEqual(self.completed(handler.address, None), 0)
        self.assertEqual(self.release(handler.address), 0)
        self.assertNotIn(handler.address, ga._handlers)


# ---------------------------------------------------------------- fake COM objects
# Python stand-ins for the WASAPI interfaces, called through real vtables so the
# module's prototypes, argument types and reference handling run as on Windows.

_HR = ctypes.c_long
_E_ACCESSDENIED = -2147024891  # 0x80070005
_E_DEVICE_INVALIDATED = -2004287484  # 0x88890004
_E_EVENTHANDLE_NOT_EXPECTED = -2004287468  # 0x88890014


def _kernel32_fn(name: str, restype, *argtypes):
    fn = getattr(ctypes.WinDLL("kernel32", use_last_error=True), name)
    fn.argtypes = list(argtypes)
    fn.restype = restype
    return fn


def _handle_is_open(handle: int) -> bool:
    flags = ctypes.c_uint32()
    query = _kernel32_fn("GetHandleInformation", ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))
    return bool(handle) and bool(query(handle, ctypes.byref(flags)))


def _set_event(handle: int) -> None:
    _kernel32_fn("SetEvent", ctypes.c_int, ctypes.c_void_p)(handle)


class _FakeCom:
    """A COM object whose vtable slots are Python callbacks, with a visible refcount.

    ``refs`` counts the references the code under test should still hold: a fake
    adds one whenever it hands itself out, like a real out-parameter does.
    """

    def __init__(self, size: int) -> None:
        self.refs = 0
        self.calls: list[str] = []
        self._callbacks: list[object] = []
        self._table = (ctypes.c_void_p * size)()
        self._object = ctypes.c_void_p(ctypes.addressof(self._table))
        self.ptr = ctypes.c_void_p(ctypes.addressof(self._object))
        counter = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)
        self.slot(1, counter, self._add_ref)
        self.slot(2, counter, self._release)

    def slot(self, index: int, proto, fn) -> None:
        callback = proto(fn)
        self._callbacks.append(callback)
        self._table[index] = ctypes.cast(callback, ctypes.c_void_p).value

    def hand_out(self) -> int:
        self.refs += 1
        return self.ptr.value or 0

    def _add_ref(self, _this) -> int:
        self.refs += 1
        return self.refs

    def _release(self, _this) -> int:
        self.refs -= 1
        return self.refs


class _FakeCaptureClient(_FakeCom):
    """IAudioCaptureClient; packets are ``(data, frames, flags, qpc_raw, hresult)``."""

    def __init__(self, packets: list | None = None) -> None:
        super().__init__(6)
        self.packets = list(packets or [])
        self.released: list[int] = []
        self._buffers: list[object] = []
        self.slot(3, ctypes.WINFUNCTYPE(_HR, ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte)),
                                        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
                                        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)),
                  self._get_buffer)
        self.slot(4, ctypes.WINFUNCTYPE(_HR, ctypes.c_void_p, ctypes.c_uint32), self._release_buffer)
        self.slot(5, ctypes.WINFUNCTYPE(_HR, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)), self._next_size)

    def _next_size(self, _this, size) -> int:
        size[0] = (self.packets[0][1] or 480) if self.packets else 0
        return 0

    def _get_buffer(self, _this, data, frames, flags, position, qpc) -> int:
        raw, count, bits, stamp, hr = self.packets.pop(0)
        buffer = ctypes.create_string_buffer(raw, len(raw)) if raw else None
        self._buffers.append(buffer)
        data[0] = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)) if buffer else ctypes.POINTER(ctypes.c_ubyte)()
        frames[0] = count
        flags[0] = bits
        position[0] = 0
        qpc[0] = stamp
        return hr

    def _release_buffer(self, _this, count) -> int:
        self.released.append(count)
        return 0


class _FakeAudioClient(_FakeCom):
    """IAudioClient: Initialize, GetMixFormat, Start, Stop, SetEventHandle and GetService."""

    def __init__(self, capture: _FakeCaptureClient | None = None, *, start_hr: int = 0,
                 init_hr: int = 0, event_hr: int = 0, mix: ga.WAVEFORMATEXTENSIBLE | None = None) -> None:
        super().__init__(15)
        self.capture = capture
        self.start_hr = start_hr
        self.init_hr = init_hr
        self.event_hr = event_hr
        self.event = 0
        self.mix = mix
        self.init_args: tuple | None = None
        self.slot(3, ctypes.WINFUNCTYPE(_HR, ctypes.c_void_p, ctypes.c_int, ctypes.c_ulong, ctypes.c_longlong,
                                        ctypes.c_longlong, ctypes.POINTER(ga.WAVEFORMATEX), ctypes.c_void_p),
                  self._initialize)
        self.slot(8, ctypes.WINFUNCTYPE(_HR, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), self._mix_format)
        self.slot(10, ctypes.WINFUNCTYPE(_HR, ctypes.c_void_p), self._start)
        self.slot(11, ctypes.WINFUNCTYPE(_HR, ctypes.c_void_p), self._stop)
        self.slot(13, ctypes.WINFUNCTYPE(_HR, ctypes.c_void_p, ctypes.c_void_p), self._set_event)
        self.slot(14, ctypes.WINFUNCTYPE(_HR, ctypes.c_void_p, ctypes.POINTER(ga.GUID),
                                         ctypes.POINTER(ctypes.c_void_p)), self._get_service)

    def _set_event(self, _this, handle) -> int:
        self.calls.append("SetEventHandle")
        self.event = handle or 0
        return self.event_hr

    def _initialize(self, _this, mode, flags, duration, period, fmt, _session) -> int:
        wave = fmt.contents
        self.init_args = (mode, flags, duration, period, ctypes.addressof(wave), wave.wFormatTag, wave.nChannels,
                          wave.nSamplesPerSec, wave.wBitsPerSample, wave.nBlockAlign, wave.nAvgBytesPerSec)
        return self.init_hr

    def _mix_format(self, _this, out) -> int:
        out[0] = ctypes.addressof(self.mix) if self.mix is not None else None
        return 0 if self.mix is not None else ga._E_UNEXPECTED

    def _start(self, _this) -> int:
        self.calls.append("Start")
        return self.start_hr

    def _stop(self, _this) -> int:
        self.calls.append("Stop")
        return 0

    def _get_service(self, _this, iid, out) -> int:
        if self.capture is None or bytes(iid.contents) != bytes(ga.GUID(ga._IID_IAudioCaptureClient)):
            out[0] = None
            return ga._E_NOINTERFACE
        out[0] = self.capture.hand_out()
        return 0


class _FakeUnknown(_FakeCom):
    """The IUnknown that GetActivateResult returns; QueryInterface gives the client."""

    def __init__(self, client: _FakeAudioClient | None) -> None:
        super().__init__(3)
        self.refs = 1  # the system's own reference
        self.client = client
        self.slot(0, ctypes.WINFUNCTYPE(_HR, ctypes.c_void_p, ctypes.POINTER(ga.GUID),
                                        ctypes.POINTER(ctypes.c_void_p)), self._query)

    def _query(self, _this, iid, out) -> int:
        if self.client is None or bytes(iid.contents) != bytes(ga.GUID(ga._IID_IAudioClient)):
            out[0] = None
            return ga._E_NOINTERFACE
        out[0] = self.client.hand_out()
        return 0


class _FakeOperation(_FakeCom):
    """IActivateAudioInterfaceAsyncOperation."""

    def __init__(self, status: int = 0, unknown: _FakeUnknown | None = None) -> None:
        super().__init__(4)
        self.status = status
        self.unknown = unknown
        self.slot(3, ctypes.WINFUNCTYPE(_HR, ctypes.c_void_p, ctypes.POINTER(_HR),
                                        ctypes.POINTER(ctypes.c_void_p)), self._result)

    def _result(self, _this, status, out) -> int:
        status[0] = self.status
        out[0] = self.unknown.hand_out() if self.unknown is not None and self.status >= 0 else None
        return 0


class _FakeActivation:
    """ActivateAudioInterfaceAsync plus the system thread that completes it.

    It keeps a reference to the completion handler until it has called
    ActivateCompleted, as the system does. ``complete_after=None`` waits for
    `finish`.
    """

    def __init__(self, operation: _FakeOperation, complete_after: float | None = 0.01) -> None:
        self.operation = operation
        self.complete_after = complete_after
        self.handler = 0
        self.device = ""
        self.iid = b""
        self.blob_size = 0
        self.params: tuple[int, int, int] | None = None
        self.thread: threading.Thread | None = None
        proto = ctypes.WINFUNCTYPE(_HR, ctypes.c_wchar_p, ctypes.POINTER(ga.GUID), ctypes.POINTER(ga._PropVariant),
                                   ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
        self.function = proto(self._activate)

    def _vtable_call(self, index: int, proto):
        table = ctypes.cast(self.handler, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return proto(table[index])

    def _activate(self, device, iid, variant, handler, out) -> int:
        self.device = device
        self.iid = bytes(iid.contents)
        blob = variant.contents.blob
        self.blob_size = blob.cbSize
        params = ctypes.cast(blob.pBlobData, ctypes.POINTER(ga._ActivationParams)).contents
        self.params = (params.ActivationType, params.ProcessLoopbackParams.TargetProcessId,
                       params.ProcessLoopbackParams.ProcessLoopbackMode)
        self.handler = handler
        self._vtable_call(1, ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p))(handler)
        out[0] = self.operation.hand_out()
        if self.complete_after is not None:
            self.thread = threading.Thread(target=self._complete_later, daemon=True)
            self.thread.start()
        return 0

    def _complete_later(self) -> None:
        time.sleep(self.complete_after or 0.0)
        self.finish()

    def finish(self) -> None:
        self._vtable_call(3, ctypes.WINFUNCTYPE(_HR, ctypes.c_void_p, ctypes.c_void_p))(
            self.handler, self.operation.ptr)
        self._vtable_call(2, ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p))(self.handler)


class _FakeOle32:
    """CoCreateInstance for the device enumerator, and CoTaskMemFree."""

    def __init__(self, enumerator: _FakeCom) -> None:
        self.enumerator = enumerator
        self.freed: list[int] = []
        self.CoCreateInstance = ctypes.WINFUNCTYPE(
            _HR, ctypes.POINTER(ga.GUID), ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ga.GUID),
            ctypes.POINTER(ctypes.c_void_p))(self._create)
        self.CoTaskMemFree = ctypes.WINFUNCTYPE(None, ctypes.c_void_p)(self._free)

    def _create(self, clsid, _outer, _context, iid, out) -> int:
        if (bytes(clsid.contents) != bytes(ga.GUID(ga._CLSID_MMDeviceEnumerator))
                or bytes(iid.contents) != bytes(ga.GUID(ga._IID_IMMDeviceEnumerator))):
            return ga._E_NOINTERFACE
        out[0] = self.enumerator.hand_out()
        return 0

    def _free(self, pointer) -> None:
        self.freed.append(pointer or 0)


def _float_stereo_mix() -> ga.WAVEFORMATEXTENSIBLE:
    mix = ga.WAVEFORMATEXTENSIBLE()
    mix.Format.wFormatTag = ga._WAVE_FORMAT_EXTENSIBLE
    mix.Format.nChannels = 2
    mix.Format.nSamplesPerSec = 48000
    mix.Format.nBlockAlign = 8
    mix.Format.nAvgBytesPerSec = 48000 * 8
    mix.Format.wBitsPerSample = 32
    mix.Format.cbSize = 22
    mix.wValidBitsPerSample = 32
    mix.SubFormat = ga.GUID("{00000003-0000-0010-8000-00AA00389B71}")
    return mix


def _system_endpoint(client: _FakeAudioClient) -> tuple[_FakeCom, _FakeCom]:
    """A fake enumerator whose default render endpoint activates ``client``."""
    device = _FakeCom(4)
    enumerator = _FakeCom(5)

    def activate(_this, iid, _context, _params, out) -> int:
        if bytes(iid.contents) != bytes(ga.GUID(ga._IID_IAudioClient)):
            return ga._E_NOINTERFACE
        out[0] = client.hand_out()
        return 0

    def default_endpoint(_this, flow, role, out) -> int:
        device.calls.append(f"default {flow} {role}")
        out[0] = device.hand_out()
        return 0

    device.slot(3, ctypes.WINFUNCTYPE(_HR, ctypes.c_void_p, ctypes.POINTER(ga.GUID), ctypes.c_ulong,
                                      ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), activate)
    enumerator.slot(4, ctypes.WINFUNCTYPE(_HR, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                          ctypes.POINTER(ctypes.c_void_p)), default_endpoint)
    return enumerator, device


def _float_packet(value: float, frames: int = 480, flags: int = 0, qpc_raw: int = 10_000_000,
                  hr: int = 0) -> tuple[bytes, int, int, int, int]:
    return np.full((frames, 2), value, dtype=np.float32).tobytes(), frames, flags, qpc_raw, hr


@unittest.skipUnless(WINDOWS, "COM callbacks need Windows")
class TestWasapiStream(unittest.TestCase):
    def _stream(self, packets: list) -> tuple[ga._WasapiStream, _FakeAudioClient, _FakeCaptureClient]:
        capture = _FakeCaptureClient(packets)
        client = _FakeAudioClient(capture)
        client.refs = 1  # the caller's reference, handed to the stream
        return ga._WasapiStream("system", client.ptr, FLOAT_STEREO), client, capture

    def test_reads_packets_and_releases_every_buffer(self) -> None:
        stream, client, capture = self._stream([
            _float_packet(0.5, qpc_raw=12_345_678),
            _float_packet(0.9, flags=ga._AUDCLNT_BUFFERFLAGS_SILENT),
            _float_packet(0.1, flags=ga._AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR),
            _float_packet(0.2, qpc_raw=0, flags=ga._AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY),
        ])
        self.assertEqual(client.calls, ["SetEventHandle", "Start"])
        before = time.perf_counter()
        packets = []
        for count in range(1, 5):
            packet = stream.read()
            assert packet is not None
            packets.append(packet)
            self.assertEqual(capture.released, [480] * count)
        first, silent, unstamped, zero = packets
        self.assertEqual(first.data, _float_packet(0.5)[0])
        self.assertEqual(first.frames, 480)
        self.assertAlmostEqual(first.qpc or 0.0, 1.2345678, delta=1e-12)
        self.assertGreaterEqual(first.received, before)
        self.assertIsNone(silent.data)
        self.assertEqual(silent.frames, 480)
        self.assertIsNotNone(unstamped.data)
        self.assertIsNone(unstamped.qpc)
        self.assertIsNone(zero.qpc)
        self.assertEqual(zero.flags, ga._AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY)
        self.assertIsNone(stream.read())
        self.assertEqual(capture.released, [480] * 4)
        stream.close()

    def test_an_empty_buffer_result_is_not_released(self) -> None:
        stream, _, capture = self._stream([(b"", 0, 0, 0, ga._AUDCLNT_S_BUFFER_EMPTY)])
        self.assertIsNone(stream.read())
        self.assertEqual(capture.released, [])
        stream.close()

    def test_packets_read_before_a_device_error_still_arrive(self) -> None:
        t0 = time.perf_counter()
        stream, client, capture_client = self._stream(
            [_float_packet(0.5, qpc_raw=int((t0 + k * 0.01) * 1e7)) for k in range(20)]
            + [(b"", 480, 0, 0, _E_DEVICE_INVALIDATED)])
        capture = _FakeCapture(system=stream)
        reader = capture.reader()
        with self.assertLogs(ga._LOG, "WARNING"):
            self.assertTrue(capture.start())
            self.assertTrue(_wait_for(lambda: not capture.running))
            capture.stop()
        self.assertIn("0x88890004", capture.error or "")
        self.assertEqual(len(reader.read(timeout=0)), 10)
        self.assertEqual(capture_client.released, [480] * 20)
        self.assertEqual((client.refs, capture_client.refs), (0, 0))

    def test_a_failing_get_buffer_raises_and_releases_nothing(self) -> None:
        stream, _, capture = self._stream([(b"", 480, 0, 0, _E_DEVICE_INVALIDATED)])
        with self.assertRaises(OSError) as ctx:
            stream.read()
        self.assertIn("0x88890004", str(ctx.exception))
        self.assertEqual(capture.released, [])
        stream.close()

    def test_close_stops_and_releases_both_interfaces_and_the_event_once(self) -> None:
        stream, client, capture = self._stream([])
        self.assertEqual((client.refs, capture.refs), (1, 1))
        self.assertTrue(_handle_is_open(client.event))
        stream.close()
        stream.close()
        self.assertEqual(client.calls, ["SetEventHandle", "Start", "Stop"])
        self.assertEqual((client.refs, capture.refs), (0, 0))
        self.assertFalse(_handle_is_open(client.event))

    def test_wait_wakes_on_the_stream_event_and_times_out_otherwise(self) -> None:
        stream, client, _ = self._stream([])
        started = time.perf_counter()
        # Windows' default 15.625 ms timer tick can wake WaitForSingleObject up to one tick early.
        stream.wait(0.05)
        self.assertGreaterEqual(time.perf_counter() - started, 0.02)
        _set_event(client.event)  # what the engine does when a packet is ready
        started = time.perf_counter()
        stream.wait(10.0)
        self.assertLess(time.perf_counter() - started, 1.0)
        stream.close()

    def test_wait_on_a_closed_stream_raises_instead_of_spinning(self) -> None:
        stream, _, _ = self._stream([])
        stream.close()
        with self.assertRaises(OSError):
            stream.wait(0.01)

    def test_a_failed_start_leaves_the_client_to_the_caller(self) -> None:
        capture = _FakeCaptureClient()
        client = _FakeAudioClient(capture, start_hr=_E_DEVICE_INVALIDATED)
        client.refs = 1
        with self.assertRaises(OSError):
            ga._WasapiStream("system", client.ptr, FLOAT_STEREO)
        self.assertEqual((client.refs, capture.refs), (1, 0))
        self.assertEqual(client.calls, ["SetEventHandle", "Start"])
        self.assertFalse(_handle_is_open(client.event))
        no_event = _FakeAudioClient(_FakeCaptureClient(), event_hr=_E_EVENTHANDLE_NOT_EXPECTED)
        no_event.refs = 1
        with self.assertRaises(OSError):
            ga._WasapiStream("system", no_event.ptr, FLOAT_STEREO)
        self.assertEqual((no_event.refs, no_event.capture.refs if no_event.capture else -1), (1, 0))
        self.assertEqual(no_event.calls, ["SetEventHandle"])
        self.assertFalse(_handle_is_open(no_event.event))
        no_service = _FakeAudioClient(None)
        no_service.refs = 1
        with self.assertRaises(OSError):
            ga._WasapiStream("system", no_service.ptr, FLOAT_STEREO)
        self.assertEqual(no_service.refs, 1)
        self.assertEqual(no_service.calls, [])


@unittest.skipUnless(WINDOWS, "COM callbacks need Windows")
class TestOpenSystemLoopback(unittest.TestCase):
    def _open(self, client: _FakeAudioClient):
        enumerator, device = _system_endpoint(client)
        ole32 = _FakeOle32(enumerator)
        with mock.patch.object(ga, "_ole32", lambda: ole32):
            try:
                return ga._open_system_loopback(), enumerator, device, ole32
            except OSError as exc:
                return exc, enumerator, device, ole32

    def test_opens_the_default_render_endpoint_in_its_mix_format(self) -> None:
        mix = _float_stereo_mix()
        capture = _FakeCaptureClient()
        client = _FakeAudioClient(capture, mix=mix)
        stream, enumerator, device, ole32 = self._open(client)
        self.assertIsInstance(stream, ga._WasapiStream)
        assert isinstance(stream, ga._WasapiStream)
        self.assertEqual(stream.source, "system")
        self.assertEqual(stream.format, FLOAT_STEREO)
        self.assertEqual(device.calls, [f"default {ga._E_RENDER} {ga._E_CONSOLE}"])
        mode, flags, duration, period, fmt_address = (client.init_args or ())[:5]
        self.assertEqual((mode, flags, duration, period),
                         (ga._AUDCLNT_SHAREMODE_SHARED,
                          ga._AUDCLNT_STREAMFLAGS_LOOPBACK | ga._AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                          ga._BUFFER_HNS, 0))
        self.assertEqual(client.calls, ["SetEventHandle", "Start"])
        self.assertEqual(fmt_address, ctypes.addressof(mix))  # initialized with the mix format itself
        self.assertEqual(ole32.freed, [ctypes.addressof(mix)])
        self.assertEqual((enumerator.refs, device.refs, client.refs, capture.refs), (0, 0, 1, 1))
        stream.close()
        self.assertEqual((client.refs, capture.refs), (0, 0))

    def test_failure_releases_everything(self) -> None:
        mix = _float_stereo_mix()
        client = _FakeAudioClient(_FakeCaptureClient(), mix=mix, init_hr=_E_ACCESSDENIED)
        error, enumerator, device, ole32 = self._open(client)
        self.assertIsInstance(error, OSError)
        self.assertIn("0x80070005", str(error))
        self.assertEqual(ole32.freed, [ctypes.addressof(mix)])
        self.assertEqual((enumerator.refs, device.refs, client.refs), (0, 0, 0))

    def test_an_unsupported_mix_format_releases_everything(self) -> None:
        mix = _float_stereo_mix()
        mix.Format.nBlockAlign = 6
        client = _FakeAudioClient(_FakeCaptureClient(), mix=mix)
        error, enumerator, device, ole32 = self._open(client)
        self.assertIsInstance(error, OSError)
        self.assertIsNone(client.init_args)
        self.assertEqual(ole32.freed, [ctypes.addressof(mix)])
        self.assertEqual((enumerator.refs, device.refs, client.refs), (0, 0, 0))


@unittest.skipUnless(WINDOWS, "COM callbacks need Windows")
class TestOpenProcessLoopback(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(ga.sys, "getwindowsversion", return_value=mock.Mock(build=19041))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _open(self, activation: _FakeActivation, stop: threading.Event | None = None):
        with mock.patch.object(ga, "_activate_audio_interface_async", lambda: activation.function):
            return ga._open_process_loopback(4321, stop or threading.Event())

    def test_activation_on_build_19041_hands_over_a_started_stream_and_releases_the_rest(self) -> None:
        capture = _FakeCaptureClient()
        client = _FakeAudioClient(capture)
        unknown = _FakeUnknown(client)
        operation = _FakeOperation(0, unknown)
        activation = _FakeActivation(operation)
        stream = self._open(activation)
        self.assertEqual(stream.source, "process")
        self.assertEqual(stream.format, ga._PROCESS_FORMAT)
        self.assertEqual(activation.device, "VAD\\Process_Loopback")
        self.assertEqual(activation.iid, bytes(ga.GUID(ga._IID_IAudioClient)))
        self.assertEqual(activation.blob_size, 12)
        self.assertEqual(activation.params, (1, 4321, 0))  # process loopback, include the tree
        mode, flags, duration, period, _, *wave = client.init_args or ()
        self.assertEqual((mode, duration, period), (ga._AUDCLNT_SHAREMODE_SHARED, ga._BUFFER_HNS, 0))
        self.assertEqual(flags, ga._AUDCLNT_STREAMFLAGS_LOOPBACK | ga._AUDCLNT_STREAMFLAGS_EVENTCALLBACK
                         | ga._AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | ga._AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY)
        self.assertEqual(wave, [ga._WAVE_FORMAT_IEEE_FLOAT, 2, 48000, 32, 8, 384000])
        self.assertEqual(client.calls, ["SetEventHandle", "Start"])
        self.assertEqual((operation.refs, unknown.refs, client.refs, capture.refs), (0, 1, 1, 1))
        self.assertTrue(_wait_for(lambda: activation.handler not in ga._handlers))
        stream.close()
        self.assertEqual((client.refs, capture.refs), (0, 0))

    def test_a_failed_activation_releases_everything(self) -> None:
        activation = _FakeActivation(_FakeOperation(_E_ACCESSDENIED))
        with self.assertRaises(OSError) as ctx:
            self._open(activation)
        self.assertIn("0x80070005", str(ctx.exception))
        self.assertEqual(activation.operation.refs, 0)
        self.assertTrue(_wait_for(lambda: activation.handler not in ga._handlers))

    def test_a_missing_audio_client_releases_the_unknown(self) -> None:
        unknown = _FakeUnknown(None)
        activation = _FakeActivation(_FakeOperation(0, unknown))
        with self.assertRaises(OSError):
            self._open(activation)
        self.assertEqual((activation.operation.refs, unknown.refs), (0, 1))

    def test_a_failed_initialize_releases_the_client(self) -> None:
        client = _FakeAudioClient(_FakeCaptureClient(), init_hr=_E_ACCESSDENIED)
        unknown = _FakeUnknown(client)
        activation = _FakeActivation(_FakeOperation(0, unknown))
        with self.assertRaises(OSError):
            self._open(activation)
        self.assertEqual((activation.operation.refs, unknown.refs, client.refs), (0, 1, 0))

    def test_a_timeout_leaves_the_handler_and_its_parameters_to_the_system(self) -> None:
        activation = _FakeActivation(_FakeOperation(0, None), complete_after=None)
        with mock.patch.object(ga, "_ACTIVATE_TIMEOUT", 0.05), self.assertRaises(OSError) as ctx:
            self._open(activation)
        self.assertIn("timed out", str(ctx.exception))
        self.assertEqual(activation.operation.refs, 0)
        state = ga._handlers[activation.handler]
        self.assertEqual(state.refs, 1)  # the system's reference only
        params = next(item for item in state.keep if isinstance(item, ga._ActivationParams))
        self.assertEqual(params.ProcessLoopbackParams.TargetProcessId, 4321)
        activation.finish()  # completes late, then lets go
        self.assertNotIn(activation.handler, ga._handlers)

    def test_stop_interrupts_the_wait(self) -> None:
        stop = threading.Event()
        stop.set()
        activation = _FakeActivation(_FakeOperation(0, None), complete_after=None)
        with self.assertRaises(OSError) as ctx:
            self._open(activation, stop)
        self.assertIn("stopped", str(ctx.exception))
        activation.finish()
        self.assertNotIn(activation.handler, ga._handlers)

    def test_older_windows_is_refused_before_activating(self) -> None:
        activation = _FakeActivation(_FakeOperation())
        with (
            mock.patch.object(ga.sys, "getwindowsversion", return_value=mock.Mock(build=19040)),
            self.assertRaises(OSError) as ctx,
        ):
            self._open(activation)
        self.assertIn("build 19041", str(ctx.exception))
        self.assertIn("19040", str(ctx.exception))
        self.assertEqual(activation.handler, 0)


if __name__ == "__main__":
    unittest.main()
