"""NumPy DSP of the rhythm-challenge audio detector against stored SciPy outputs.

``fixtures/rhythm_dsp/make_reference.py`` produced the reference with SciPy 1.13 and
rebuilds the inputs from fixed seeds; see its docstring to regenerate it.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest
import wave

import numpy as np

from obsyc.agent import rhythm_dsp as dsp

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "rhythm_dsp"


def _load_reference_module():
    spec = importlib.util.spec_from_file_location("rhythm_dsp_reference", FIXTURE_DIR / "make_reference.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REF_MODULE = _load_reference_module()
STRIDE = REF_MODULE.STRIDE
INPUTS = REF_MODULE.inputs()
with np.load(FIXTURE_DIR / "reference.npz") as _npz:
    REF = {name: _npz[name] for name in _npz.files}


def _assert_close(actual, expected, tol: float = 1e-12) -> None:
    expected = np.asarray(expected)
    actual = np.asarray(actual)
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    scale = max(1.0, float(np.max(np.abs(expected)))) if expected.size else 1.0
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=tol * scale)


def _sorted_roots(values) -> np.ndarray:
    values = np.asarray(values, dtype=np.complex128)
    return values[np.lexsort((np.round(values.imag, 9), np.round(values.real, 9)))]


class TestFilters(unittest.TestCase):
    def test_butter_zpk_matches_scipy(self) -> None:
        for name, order, cutoff, btype, fs, _n in REF_MODULE.FILTER_CASES:
            with self.subTest(name=name):
                zeros, poles, gain = dsp.butter_zpk(order, cutoff, btype, fs)
                _assert_close(_sorted_roots(zeros), _sorted_roots(REF[f"{name}_zeros"]))
                _assert_close(_sorted_roots(poles), _sorted_roots(REF[f"{name}_poles"]))
                self.assertAlmostEqual(gain, float(REF[f"{name}_gain"]), delta=1e-12 * abs(gain))

    def test_fir_filter_matches_sosfilt(self) -> None:
        for name, order, cutoff, btype, fs, _n in REF_MODULE.FILTER_CASES:
            with self.subTest(name=name):
                taps = dsp.butter_impulse_response(order, cutoff, btype, fs)
                _assert_close(dsp.fir_filter(INPUTS[name], taps)[::STRIDE], REF[name])

    def test_streaming_filters_match_whole_signal(self) -> None:
        name, order, cutoff, btype, fs, _n = REF_MODULE.FILTER_CASES[0]
        x = INPUTS[name]
        taps = dsp.butter_impulse_response(order, cutoff, btype, fs)
        stream = dsp.FirStream(taps, 256)
        pieces, start = [], 0
        for size in (1, 7, 300, 255, 1000, 5000):
            pieces.append(stream.process(x[start:start + size]))
            start += size
        _assert_close(np.concatenate(pieces)[::STRIDE], REF[name])
        block = 100
        fir = dsp.BlockCorrelator([taps[::-1]], block)
        out = np.concatenate([fir.process(x[i:i + block])[0] for i in range(0, len(x), block)])
        _assert_close(out[::STRIDE], REF[name])


class TestCorrelation(unittest.TestCase):
    def test_correlate_valid_matches_fftconvolve(self) -> None:
        x, t = INPUTS["correlate_x"], INPUTS["correlate_t"]
        _assert_close(dsp.correlate_valid(x, t)[::STRIDE], REF["correlate"], tol=1e-13)
        self.assertEqual(len(dsp.correlate_valid(t, x)), 0)

    def test_block_correlator_matches_correlate_valid(self) -> None:
        x = INPUTS["correlate_x"]
        templates = [INPUTS["correlate_t"], INPUTS["correlate_t"][:170]]
        block = 60
        corr = dsp.BlockCorrelator(templates, block)
        rows = np.concatenate([corr.process(x[i:i + block]) for i in range(0, len(x), block)], axis=1)
        for row, template in zip(rows, templates):
            # Output m is the correlation of the template that ends at sample m.
            _assert_close(row[len(template) - 1:], dsp.correlate_valid(x, template), tol=1e-13)
        with self.assertRaises(ValueError):
            corr.process(x[:block - 1])

    def test_ncc_is_normalized(self) -> None:
        x = INPUTS["correlate_x"]
        t = INPUTS["correlate_t"] / np.linalg.norm(INPUTS["correlate_t"])
        expected = dsp.correlate_valid(x, t) / np.sqrt(dsp.sliding_energy(x, len(t)))
        _assert_close(dsp.ncc(x, t), expected)
        y = np.zeros(1000)
        y[400:400 + len(t)] = 5.0 * t
        self.assertEqual(int(np.argmax(dsp.ncc(y, t))), 400)
        self.assertAlmostEqual(float(np.max(dsp.ncc(y, t))), 1.0, places=12)


class TestResampler(unittest.TestCase):
    def test_matches_resample_poly(self) -> None:
        for name, up, down, _n in REF_MODULE.RESAMPLE_CASES:
            with self.subTest(name=name):
                resampler = dsp.Resampler(up, down)
                out = resampler(INPUTS[name])
                self.assertEqual(len(out), resampler.output_length(len(INPUTS[name])))
                _assert_close(out[::STRIDE], REF[name])

    def test_partial_output_equals_slice(self) -> None:
        for name, up, down, _n in REF_MODULE.RESAMPLE_CASES:
            resampler = dsp.Resampler(up, down)
            x = INPUTS[name]
            full = resampler(x)
            for lo, hi in ((0, 1), (5, 97), (len(full) - 50, len(full)), (len(full) - 3, len(full) + 10)):
                with self.subTest(name=name, lo=lo, hi=hi):
                    _assert_close(resampler(x, lo, hi), full[lo:hi])

    def test_identity_ratio_copies(self) -> None:
        x = np.arange(10.0)
        out = dsp.Resampler(3, 3)(x)
        np.testing.assert_array_equal(out, x)
        self.assertIsNot(out, x)


class TestHpss(unittest.TestCase):
    def test_matches_scipy_reference(self) -> None:
        for n in REF_MODULE.HPSS_LENGTHS:
            with self.subTest(n=n):
                _assert_close(dsp.hpss_percussive(INPUTS[f"hpss_{n}"])[::STRIDE], REF[f"hpss_{n}"])

    def test_range_equals_full_signal(self) -> None:
        x = INPUTS["hpss_20000"]
        full = dsp.hpss_percussive(x)
        for lo, hi in ((0, 50), (3000, 12349), (19990, 20000), (-5, 30), (19000, 25000)):
            with self.subTest(lo=lo, hi=hi):
                part = dsp.hpss_percussive_range(lambda a, b: x[a:b], len(x), lo, hi)
                _assert_close(part, full[max(0, lo):min(len(x), hi)], tol=1e-15)

    def test_median_network_selects_exact_median(self) -> None:
        rng = np.random.default_rng(7)
        for size in (1, 3, 5, 9, 31):
            for ties in (False, True):
                with self.subTest(size=size, ties=ties):
                    values = rng.integers(0, 4, (size, 200)) if ties else rng.standard_normal((size, 200))
                    values = values.astype(np.float64)
                    median = dsp._elementwise_median(list(values))
                    np.testing.assert_array_equal(median, np.median(values, axis=0))


class TestFindPeaks(unittest.TestCase):
    def test_matches_scipy(self) -> None:
        x = INPUTS["peaks"]
        for name, height, distance in REF_MODULE.PEAK_CASES:
            with self.subTest(name=name):
                np.testing.assert_array_equal(dsp.find_peaks(x, height, distance), REF[name])

    def test_plateau_peak_is_its_middle(self) -> None:
        x = np.array([0.0, 1.0, 2.0, 2.0, 2.0, 2.0, 1.0, 0.0, 3.0, 0.0])
        np.testing.assert_array_equal(dsp.find_peaks(x, 0.5), [3, 8])
        np.testing.assert_array_equal(dsp.find_peaks(x, 0.5, distance=6), [8])


def _riff(fmt_body: bytes, data: bytes, *, data_size: int | None = None, extra: bytes = b"") -> bytes:
    chunks = b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body + extra
    size = len(data) if data_size is None else data_size
    chunks += b"data" + struct.pack("<I", size) + data
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


def _fmt(tag: int, channels: int, rate: int, bits: int) -> bytes:
    align = channels * bits // 8
    return struct.pack("<HHIIHH", tag, channels, rate, rate * align, align, bits)


class TestReadWav(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.dir = Path(self._dir.name)

    def tearDown(self) -> None:
        self._dir.cleanup()

    def _write(self, name: str, payload: bytes) -> Path:
        path = self.dir / name
        path.write_bytes(payload)
        return path

    def test_pcm16_stereo(self) -> None:
        frames = np.array([[0, -32768], [16384, 32767], [-1, 1]], dtype="<i2")
        path = self.dir / "pcm16.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(44100)
            w.writeframes(frames.tobytes())
        rate, samples = dsp.read_wav(path)
        self.assertEqual(rate, 44100)
        np.testing.assert_array_equal(samples, frames.astype(np.float64) / 32768.0)

    def test_float32_mono_with_extra_chunk(self) -> None:
        values = np.array([0.5, -0.25, 1.0, 0.0], dtype="<f4")
        odd = b"LIST" + struct.pack("<I", 3) + b"abc" + b"\0"  # odd size, padded
        path = self._write("f32.wav", _riff(_fmt(3, 1, 48000, 32), values.tobytes(), extra=odd))
        rate, samples = dsp.read_wav(path)
        self.assertEqual(rate, 48000)
        np.testing.assert_array_equal(samples, values.astype(np.float64))

    def test_extensible_float_and_streamed_size(self) -> None:
        values = np.array([[0.1, -0.1], [0.2, -0.2]], dtype="<f4")
        fmt = _fmt(0xFFFE, 2, 96000, 32) + struct.pack("<HHI", 22, 32, 3) + struct.pack("<H", 3) + bytes(14)
        for size in (0, 0xFFFFFFFF):
            with self.subTest(size=size):
                path = self._write(f"ext{size}.wav", _riff(fmt, values.tobytes(), data_size=size))
                rate, samples = dsp.read_wav(path)
                self.assertEqual(rate, 96000)
                np.testing.assert_array_equal(samples, values.astype(np.float64))

    def test_pcm24_and_pcm8(self) -> None:
        ints = np.array([0, 1, -1, (1 << 23) - 1, -(1 << 23)])
        raw = b"".join(int(v & 0xFFFFFF).to_bytes(3, "little") for v in ints)
        rate, samples = dsp.read_wav(self._write("pcm24.wav", _riff(_fmt(1, 1, 8000, 24), raw)))
        np.testing.assert_array_equal(samples, ints / float(1 << 23))
        raw8 = bytes([0, 128, 255])
        _, samples = dsp.read_wav(self._write("pcm8.wav", _riff(_fmt(1, 1, 8000, 8), raw8)))
        np.testing.assert_array_equal(samples, (np.array([0, 128, 255]) - 128.0) / 128.0)

    def test_rejects_non_wav(self) -> None:
        with self.assertRaises(ValueError):
            dsp.read_wav(self._write("bad.wav", b"RIFF\0\0\0\0AVI junk"))


if __name__ == "__main__":
    unittest.main()
