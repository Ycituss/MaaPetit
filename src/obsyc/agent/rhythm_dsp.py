"""NumPy signal processing for the rhythm-challenge audio detector.

The detector's thresholds and timing offsets were calibrated with SciPy 1.13. Each helper
here reproduces one SciPy call to within float64 rounding, so those calibrations carry
over unchanged. ``tests/test_rhythm_dsp.py`` checks them against reference outputs that
SciPy generated once (``tests/fixtures/rhythm_dsp/make_reference.py``).

- ``butter_impulse_response`` with ``FirStream`` / ``fir_filter``: ``signal.butter`` plus
  ``signal.sosfilt`` from a zero state. A Butterworth impulse response decays below 1e-13
  of its peak within a few thousand samples, so convolving with the truncated response
  applies the same filter, phase included.
- ``Resampler``: ``signal.resample_poly`` (Kaiser window, beta 5.0, zero padding).
- ``hpss_percussive`` / ``hpss_percussive_range``: ``signal.stft`` and ``signal.istft``
  with their defaults plus ``ndimage.median_filter(mode="nearest")``.
- ``find_peaks``: ``signal.find_peaks(x, height=..., distance=...)``.
- ``correlate_valid`` / ``ncc``: ``signal.fftconvolve(x, t[::-1], mode="valid")``.
  ``BlockCorrelator`` gives the same correlations for a stream, one block at a time.
- ``read_wav``: the PCM and IEEE float files ``io.wavfile.read`` reads, with PCM scaled
  to [-1, 1] (the detector's scores do not depend on the input scale).
"""
from __future__ import annotations

from collections.abc import Callable
from functools import cache
import math
from pathlib import Path
import struct
from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import as_strided, sliding_window_view
from numpy.typing import NDArray

type Signal = NDArray[np.float64]
type ComplexArray = NDArray[np.complex128]

# The impulse response is kept for 25% beyond the point where it falls below this
# fraction of its peak; the dropped tail then sums to about 1e-15 of the peak.
IMPULSE_DECAY = 1e-13
_IMPULSE_GRID = 1 << 17

# Long signals are filtered with transforms sized for this many new samples.
_FIR_BLOCK = 1 << 17

# STFT frames per median pass; a few dozen frames keep every operand in the CPU cache.
_MEDIAN_FRAMES = 24


def _next_pow2(n: int) -> int:
    return 1 << max(0, n - 1).bit_length()


# --------------------------------------------------------------------- filter design
def butter_zpk(
    order: int,
    cutoff: float | tuple[float, float],
    btype: Literal["lowpass", "bandpass"],
    fs: float,
) -> tuple[ComplexArray, ComplexArray, float]:
    """Zeros, poles and gain of ``scipy.signal.butter(order, cutoff, btype, fs=fs)``."""
    m = np.arange(-order + 1, order, 2)
    poles: ComplexArray = -np.exp(1j * np.pi * m / (2 * order))
    zeros: ComplexArray = np.zeros(0, dtype=np.complex128)
    gain = 1.0
    wn = 2.0 * np.atleast_1d(np.asarray(cutoff, dtype=np.float64)) / fs
    if np.any(wn <= 0.0) or np.any(wn >= 1.0):
        raise ValueError(f"cutoff must lie inside (0, fs/2): {cutoff}")
    # Pre-warp for the bilinear transform on the normalized (fs = 2) axis, as SciPy does.
    warped = 4.0 * np.tan(np.pi * wn / 2.0)
    degree = len(poles) - len(zeros)
    if btype == "lowpass":
        if len(warped) != 1:
            raise ValueError("lowpass takes one cutoff")
        wo = float(warped[0])
        poles = poles * wo
        gain *= wo**degree
    elif btype == "bandpass":
        if len(warped) != 2:
            raise ValueError("bandpass takes two cutoffs")
        bw = float(warped[1] - warped[0])
        wo = float(np.sqrt(warped[0] * warped[1]))
        p_lp = poles * bw / 2.0
        root = np.sqrt(p_lp**2 - wo**2)
        poles = np.concatenate((p_lp + root, p_lp - root))
        zeros = np.zeros(degree, dtype=np.complex128)
        gain *= bw**degree
    else:
        raise ValueError(f"unsupported filter type: {btype}")
    # Bilinear transform with fs = 2.
    fs2 = 4.0
    degree = len(poles) - len(zeros)
    z_digital = np.append((fs2 + zeros) / (fs2 - zeros), -np.ones(degree))
    p_digital = (fs2 + poles) / (fs2 - poles)
    k_digital = gain * float(np.real(np.prod(fs2 - zeros) / np.prod(fs2 - poles)))
    return z_digital.astype(np.complex128), p_digital.astype(np.complex128), k_digital


def butter_impulse_response(
    order: int,
    cutoff: float | tuple[float, float],
    btype: Literal["lowpass", "bandpass"],
    fs: float,
) -> Signal:
    """Truncated impulse response of the digital Butterworth filter.

    Convolving with it equals ``sosfilt(butter(..., output="sos"), x)`` started from a
    zero state, to within float64 rounding.
    """
    zeros, poles, gain = butter_zpk(order, cutoff, btype, fs)
    if len(zeros) != len(poles):
        raise ValueError("expected as many zeros as poles")
    unit = np.exp(2j * np.pi * np.arange(_IMPULSE_GRID // 2 + 1) / _IMPULSE_GRID)
    response = gain * np.prod(unit[:, None] - zeros[None, :], axis=1)
    response /= np.prod(unit[:, None] - poles[None, :], axis=1)
    h = np.fft.irfft(response, _IMPULSE_GRID)
    magnitude = np.abs(h)
    significant = np.flatnonzero(magnitude > IMPULSE_DECAY * float(magnitude.max()))
    decay = int(significant[-1]) + 1
    length = math.ceil(decay * 1.25)
    if length > _IMPULSE_GRID // 4:
        raise ValueError("impulse response is too long for the frequency grid")
    return np.ascontiguousarray(h[:length])


# ------------------------------------------------------------------- FIR filtering
class FirStream:
    """Streaming FIR filter (overlap-save) with the history carried between calls.

    The FFT is sized for ``block`` new samples per transform and then filled: each
    transform takes up to its length minus the filter order.
    """

    def __init__(self, taps: Signal, block: int) -> None:
        self._taps = np.asarray(taps, dtype=np.float64)
        if self._taps.ndim != 1 or len(self._taps) == 0:
            raise ValueError("taps must be a non-empty 1-D array")
        self._block = int(block)
        if self._block <= 0:
            raise ValueError("block must be positive")
        self._order = len(self._taps) - 1
        self._nfft = _next_pow2(self._block + self._order)
        self._piece = self._nfft - self._order
        self._spectrum = np.fft.rfft(self._taps, self._nfft)
        self._history = np.zeros(self._order)

    def reset(self) -> None:
        self._history = np.zeros(self._order)

    def process(self, x: Signal) -> Signal:
        """Filter the next ``len(x)`` samples of the stream."""
        x = np.asarray(x, dtype=np.float64)
        out = np.empty(len(x))
        order = self._order
        for start in range(0, len(x), self._piece):
            piece = x[start:start + self._piece]
            buf = np.concatenate((self._history, piece))
            y = np.fft.irfft(np.fft.rfft(buf, self._nfft) * self._spectrum, self._nfft)
            out[start:start + len(piece)] = y[order:order + len(piece)]
            self._history = buf[len(buf) - order:]
        return out


class BlockCorrelator:
    """Correlates a stream with fixed templates, one block of ``block`` samples at a time.

    Uniformly partitioned overlap-save: per block one FFT of ``2 * block`` samples, one
    product per template partition and frequency, and one inverse FFT per template, so
    the cost does not grow with the length of the stream. Output ``m`` of template ``i``
    is ``sum(templates[i] * x[m - len(templates[i]) + 1 : m + 1])``, the correlation with
    the template placed to end at sample ``m``. Correlating with reversed taps applies
    an FIR filter.
    """

    def __init__(self, templates: list[Signal], block: int) -> None:
        if block <= 0 or not templates:
            raise ValueError("need a positive block and at least one template")
        self._block = int(block)
        parts = max(-(-len(t) // block) for t in templates)
        self._parts = parts
        spectra = np.zeros((len(templates), parts, block + 1), dtype=np.complex128)
        for i, template in enumerate(templates):
            taps = np.zeros(parts * block)
            taps[:len(template)] = np.asarray(template, dtype=np.float64)[::-1]
            padded = np.zeros((parts, 2 * block))
            padded[:, :block] = taps.reshape(parts, block)
            spectra[i] = np.fft.rfft(padded, axis=1)
        # One small matrix product per frequency: (1, parts) @ (parts, templates), with
        # the partitions ordered oldest input spectrum first like the delay line below.
        self._spectra = np.ascontiguousarray(spectra[:, ::-1, :].transpose(2, 1, 0))
        self.reset()

    def reset(self) -> None:
        # Each input spectrum is stored twice, so the newest ``parts`` are one slice.
        self._delay = np.zeros((self._block + 1, 2 * self._parts), dtype=np.complex128)
        self._index = 0
        self._frame = np.zeros(2 * self._block)

    def process(self, x: Signal) -> Signal:
        """Outputs for the next ``block`` samples, one row per template."""
        block = self._block
        if len(x) != block:
            raise ValueError(f"process expects {block} samples, got {len(x)}")
        self._frame[:block] = self._frame[block:]
        self._frame[block:] = x
        spectrum = np.fft.rfft(self._frame)
        slot = self._index % self._parts
        self._delay[:, slot] = spectrum
        self._delay[:, slot + self._parts] = spectrum
        self._index += 1
        lines = self._delay[:, slot + 1:slot + 1 + self._parts]
        products = np.matmul(lines[:, None, :], self._spectra)[:, 0, :]
        return np.fft.irfft(products.T, 2 * block, axis=-1)[:, block:]


def fir_filter(x: Signal, taps: Signal) -> Signal:
    """Filter a whole signal from a zero state (``len(x)`` outputs)."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return np.zeros(0)
    return FirStream(taps, min(len(x), _FIR_BLOCK)).process(x)


def correlate_valid(x: Signal, template: Signal) -> Signal:
    """``fftconvolve(x, template[::-1], mode="valid")``: one value per full overlap."""
    x = np.asarray(x, dtype=np.float64)
    template = np.asarray(template, dtype=np.float64)
    if len(x) < len(template):
        return np.zeros(0)
    return fir_filter(x, template[::-1].copy())[len(template) - 1:]


def sliding_energy(x: Signal, length: int) -> Signal:
    """Sum of squares over every window of ``length`` samples (``len(x) - length + 1``)."""
    cs = np.concatenate(([0.0], np.cumsum(x * x)))
    return cs[length:] - cs[:-length]


def ncc(x: Signal, template: Signal) -> Signal:
    """Normalized cross-correlation of a unit-norm template at every full overlap."""
    c = correlate_valid(x, template)
    if len(c) == 0:
        return c
    energy = sliding_energy(np.asarray(x, dtype=np.float64), len(template))
    return c / np.sqrt(np.maximum(energy, 1e-12))


# ----------------------------------------------------------------------- resampling
def _firwin_kaiser(numtaps: int, cutoff: float, beta: float) -> Signal:
    """``scipy.signal.firwin(numtaps, cutoff, window=("kaiser", beta))`` (lowpass)."""
    alpha = 0.5 * (numtaps - 1)
    m = np.arange(numtaps) - alpha
    h = cutoff * np.sinc(cutoff * m)
    h *= np.kaiser(numtaps, beta)
    return h / np.sum(h)


class Resampler:
    """``scipy.signal.resample_poly(x, up, down)`` that can compute part of the output."""

    def __init__(self, up: int, down: int) -> None:
        g = math.gcd(up, down)
        self.up = up // g
        self.down = down // g
        max_rate = max(self.up, self.down)
        half_len = 10 * max_rate
        h = _firwin_kaiser(2 * half_len + 1, 1.0 / max_rate, 5.0) * self.up
        n_pre_pad = self.down - half_len % self.down
        self._skip = (half_len + n_pre_pad) // self.down
        h = np.concatenate((np.zeros(n_pre_pad), h))
        taps = -(-len(h) // self.up)
        h = np.concatenate((h, np.zeros(taps * self.up - len(h))))
        self._taps = taps
        # Row p holds the taps of output phase p, newest input last.
        self._poly = np.ascontiguousarray(h.reshape(taps, self.up).T[:, ::-1])

    def output_length(self, n_in: int) -> int:
        n = n_in * self.up
        return n // self.down + int(n % self.down != 0)

    def __call__(self, x: Signal, lo: int = 0, hi: int | None = None) -> Signal:
        """Output samples ``[lo, hi)`` of ``resample_poly(x, up, down)``."""
        x = np.asarray(x, dtype=np.float64)
        n_out = self.output_length(len(x))
        hi = n_out if hi is None else min(hi, n_out)
        lo = max(0, lo)
        if hi <= lo:
            return np.zeros(0)
        if self.up == self.down == 1:
            return x[lo:hi].copy()
        up, down, taps = self.up, self.down, self._taps
        newest = ((self._skip + hi - 1) * down) // up
        xp = np.concatenate((np.zeros(taps), x, np.zeros(max(0, newest + 1 - len(x)) + 1)))
        stride = xp.strides[0]
        out = np.empty(hi - lo)
        for r in range(up):
            q0 = (r - (self._skip + lo)) % up
            if q0 >= hi - lo:
                continue
            rows = len(range(q0, hi - lo, up))
            t = (self._skip + lo + q0) * down
            start = t // up + 1
            view = as_strided(xp[start:], shape=(rows, taps), strides=(down * stride, stride))
            out[q0::up] = view @ self._poly[t % up]
        return out


# --------------------------------------------------------------------- HPSS (STFT)
def hann_periodic(n: int) -> Signal:
    """``scipy.signal.get_window("hann", n)``."""
    fac = np.linspace(-np.pi, np.pi, n + 1)
    return (0.5 + 0.5 * np.cos(fac))[:n]


@cache
def _median_network(size: int) -> tuple[tuple[int, int], ...]:
    """Compare-exchange steps that bring the median of ``size`` (odd) values to the middle.

    Batcher's odd-even merge sort for the next power of two, without the steps on the
    padding (which would hold +inf and never move) and without the steps that cannot
    reach the middle position. Each step only orders two values, so the median is the
    exact input value that ``np.median`` returns.
    """
    n = 1 << (size - 1).bit_length()
    steps: list[tuple[int, int]] = []
    p = 1
    while p < n:
        k = p
        while k >= 1:
            for j in range(k % p, n - k, 2 * k):
                for i in range(min(k, n - j - k)):
                    lo, hi = i + j, i + j + k
                    if lo // (2 * p) == hi // (2 * p) and hi < size:
                        steps.append((lo, hi))
            k //= 2
        p *= 2
    needed = {size // 2}
    kept: list[tuple[int, int]] = []
    for lo, hi in reversed(steps):
        if lo in needed or hi in needed:
            kept.append((lo, hi))
            needed.update((lo, hi))
    return tuple(reversed(kept))


def _elementwise_median(arrays: list[Signal]) -> Signal:
    """Median across an odd number of equally shaped arrays, element by element."""
    wires = list(arrays)
    for lo, hi in _median_network(len(wires)):
        a, b = wires[lo], wires[hi]
        wires[lo] = np.minimum(a, b)
        wires[hi] = np.maximum(a, b)
    return wires[len(wires) // 2]


def hpss_percussive_range(
    read: Callable[[int, int], Signal],
    n: int,
    lo: int,
    hi: int,
    *,
    n_fft: int = 2048,
    hop: int = 512,
    kernel: int = 31,
    margin: float = 3.0,
) -> Signal:
    """Samples ``[lo, hi)`` of ``hpss_percussive(x)`` for a signal of ``n`` samples.

    ``read(a, b)`` returns ``x[a:b]``. Only the STFT frames that reach the requested
    output and their median neighbourhoods are computed, so short ranges stay cheap;
    the values equal the full-signal computation.
    """
    if kernel % 2 == 0:
        raise ValueError("kernel must be odd")
    lo = max(0, lo)
    hi = min(n, hi)
    if hi <= lo:
        return np.zeros(0)
    half = n_fft // 2
    kh = kernel // 2
    win = hann_periodic(n_fft)
    win_sum = float(win.sum())
    # Frame geometry of scipy.signal.stft(boundary="zeros", padded=True).
    padded = n + 2 * half
    n_frames = (padded + (-(padded - n_fft) % hop) % n_fft - n_fft) // hop + 1
    f_lo = max(0, -(-(lo + half - n_fft + 1) // hop))
    f_hi = min(n_frames - 1, (hi - 1 + half) // hop)
    g0 = max(0, f_lo - kh)
    g1 = min(n_frames - 1, f_hi + kh)
    # Input samples of frames g0..g1, zero outside the signal.
    a = g0 * hop - half
    b = g1 * hop - half + n_fft
    src = np.zeros(b - a)
    r0, r1 = max(0, a), min(n, b)
    if r1 > r0:
        src[r0 - a:r1 - a] = read(r0, r1)
    frames = sliding_window_view(src, n_fft)[::hop]
    scale = math.sqrt(1.0 / win_sum**2)
    spec = np.fft.rfft(frames * win, axis=-1) * scale
    mag = np.abs(spec)
    count = f_hi - f_lo + 1
    bins = mag.shape[1]
    # Harmonic part: median over time ("nearest" edges at the first and last frame).
    clamp = np.clip(np.arange(f_lo - kh, f_hi + kh + 1), 0, n_frames - 1) - g0
    near = mag[clamp]
    # Percussive part: median over frequency within each frame.
    own = np.pad(mag[f_lo - g0:f_hi - g0 + 1], ((0, 0), (kh, kh)), mode="edge")
    harmonic = np.empty((count, bins))
    percussive = np.empty((count, bins))
    for c0 in range(0, count, _MEDIAN_FRAMES):
        c1 = min(count, c0 + _MEDIAN_FRAMES)
        harmonic[c0:c1] = _elementwise_median([near[c0 + i:c1 + i] for i in range(kernel)])
        percussive[c0:c1] = _elementwise_median([own[c0:c1, i:i + bins] for i in range(kernel)])
    p2 = percussive * percussive
    mask = p2 / (p2 + margin * (harmonic * harmonic) + 1e-12)
    segments = np.fft.irfft(spec[f_lo - g0:f_hi - g0 + 1] * mask, n_fft, axis=-1) * win_sum
    # Overlap-add in frame order, as scipy.signal.istft does.
    origin = f_lo * hop
    length = (f_hi - f_lo) * hop + n_fft
    acc = np.zeros(length)
    norm = np.zeros(length)
    win2 = win * win
    for i, segment in enumerate(segments):
        s = i * hop
        acc[s:s + n_fft] += segment * win
        norm[s:s + n_fft] += win2
    j0 = lo + half - origin
    out = acc[j0:j0 + hi - lo]
    weight = norm[j0:j0 + hi - lo]
    return out / np.where(weight > 1e-10, weight, 1.0)


def hpss_percussive(
    x: Signal,
    *,
    n_fft: int = 2048,
    hop: int = 512,
    kernel: int = 31,
    margin: float = 3.0,
) -> Signal:
    """Percussive component of a harmonic/percussive separation (soft mask).

    Same result as ``scipy.signal.stft`` → ``ndimage.median_filter`` →
    ``scipy.signal.istft`` with Hann windows, ``n_fft``/``hop`` framing and
    ``P²/(P² + margin·H²)`` masking, truncated to ``len(x)``.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    out = np.zeros(n)
    # Bound memory on long signals: each range holds the spectrum of its own frames.
    step = hop * 128
    for lo in range(0, n, step):
        hi = min(n, lo + step)
        out[lo:hi] = hpss_percussive_range(
            lambda a, b: x[a:b], n, lo, hi,
            n_fft=n_fft, hop=hop, kernel=kernel, margin=margin,
        )
    return out


# ------------------------------------------------------------------------ peak picking
def _local_maxima(x: Signal) -> NDArray[np.intp]:
    """``scipy.signal._peak_finding_utils._local_maxima_1d``: plateau midpoints."""
    n = len(x)
    if n < 3:
        return np.zeros(0, dtype=np.intp)
    change = np.flatnonzero(x[1:] != x[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change - 1, [n - 1]))
    inner = (starts >= 1) & (ends <= n - 2)
    starts, ends = starts[inner], ends[inner]
    rising = x[starts - 1] < x[starts]
    falling = x[ends + 1] < x[ends]
    keep = rising & falling
    return ((starts[keep] + ends[keep]) // 2).astype(np.intp)


def find_peaks(x: Signal, height: float, distance: float | None = None) -> NDArray[np.intp]:
    """``scipy.signal.find_peaks(x, height=height, distance=distance)[0]``."""
    x = np.asarray(x, dtype=np.float64)
    peaks = _local_maxima(x)
    peaks = peaks[x[peaks] >= height]
    if distance is None or len(peaks) < 2:
        return peaks
    if distance < 1:
        raise ValueError("distance must be at least 1")
    gap = math.ceil(distance)
    keep = np.ones(len(peaks), dtype=bool)
    order = np.argsort(x[peaks])
    positions = peaks.tolist()
    for i in range(len(peaks) - 1, -1, -1):
        j = int(order[i])
        if not keep[j]:
            continue
        k = j - 1
        while k >= 0 and positions[j] - positions[k] < gap:
            keep[k] = False
            k -= 1
        k = j + 1
        while k < len(positions) and positions[k] - positions[j] < gap:
            keep[k] = False
            k += 1
    return peaks[keep]


# ----------------------------------------------------------------------------- WAV I/O
_WAVE_FORMAT_PCM = 1
_WAVE_FORMAT_IEEE_FLOAT = 3
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE


def read_wav(path: Path | str) -> tuple[int, Signal]:
    """Read a PCM or IEEE float WAV file as float64 samples in [-1, 1].

    Returns ``(sample_rate, samples)``; ``samples`` is ``(frames,)`` for mono and
    ``(frames, channels)`` otherwise.
    """
    data = Path(path).read_bytes()
    if len(data) < 12 or data[:4] not in (b"RIFF", b"RF64") or data[8:12] != b"WAVE":
        raise ValueError(f"not a WAV file: {path}")
    pos = 12
    fmt: tuple[int, int, int, int] | None = None
    while pos + 8 <= len(data):
        chunk_id = data[pos:pos + 4]
        size = struct.unpack_from("<I", data, pos + 4)[0]
        body = pos + 8
        if chunk_id == b"fmt ":
            tag, channels, rate = struct.unpack_from("<HHI", data, body)
            block_align, bits = struct.unpack_from("<HH", data, body + 12)
            if tag == _WAVE_FORMAT_EXTENSIBLE and size >= 40:
                tag = struct.unpack_from("<H", data, body + 24)[0]
            fmt = (tag, channels, rate, bits)
            if block_align != channels * bits // 8:
                raise ValueError(f"unsupported WAV block alignment: {path}")
        elif chunk_id == b"data":
            if fmt is None:
                raise ValueError(f"WAV data before format: {path}")
            tag, channels, rate, bits = fmt
            # Streamed files may leave the data size at 0 or 0xFFFFFFFF.
            end = len(data) if size in (0, 0xFFFFFFFF) else min(len(data), body + size)
            frame_bytes = channels * bits // 8
            raw = data[body:body + (end - body) // frame_bytes * frame_bytes]
            samples = _decode_wav(raw, tag, bits)
            if channels > 1:
                samples = samples.reshape(-1, channels)
            return rate, samples
        pos = body + size + (size & 1)
    raise ValueError(f"WAV file has no data chunk: {path}")


def _decode_wav(raw: bytes, tag: int, bits: int) -> Signal:
    if tag == _WAVE_FORMAT_IEEE_FLOAT and bits in (32, 64):
        return np.frombuffer(raw, dtype="<f4" if bits == 32 else "<f8").astype(np.float64)
    if tag != _WAVE_FORMAT_PCM:
        raise ValueError(f"unsupported WAV format tag {tag}")
    if bits == 8:
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    if bits == 16:
        return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if bits == 24:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        return v.astype(np.float64) / float(1 << 23)
    if bits == 32:
        return np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    raise ValueError(f"unsupported PCM bit depth {bits}")
