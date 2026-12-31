"""Regenerate ``reference.npz`` for ``tests/test_rhythm_dsp.py`` with SciPy.

SciPy is not a Obsyc dependency. The rhythm-challenge audio detector was calibrated
with the SciPy calls below; ``obsyc.agent.rhythm_dsp`` reimplements them in NumPy and
the test checks it against the outputs stored here. Run by hand from the repository root
when a reference has to change:

    uv run --no-project --with numpy==1.26.4 --with scipy==1.13.1 python tests/fixtures/rhythm_dsp/make_reference.py

``inputs()`` rebuilds every input from fixed ``numpy.random.RandomState`` seeds, so only
SciPy's outputs are stored. Long outputs keep every ``STRIDE``-th sample.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("reference.npz")
STRIDE = 4
BAND = (300.0, 6000.0)

# (name, up, down, input length)
RESAMPLE_CASES = (
    ("resample_147_320", 147, 320, 4800),  # 48 kHz -> 22.05 kHz (HPSS check)
    ("resample_48000_44100", 44100, 48000, 2400),  # 48 kHz -> 44.1 kHz
    ("resample_44100_48000", 48000, 44100, 2205),  # 44.1 kHz recordings -> 48 kHz
)
# (name, order, cutoff, btype, fs, input length)
FILTER_CASES = (
    ("bandpass_48000", 4, BAND, "bandpass", 48000, 3000),
    ("bandpass_22050", 4, BAND, "bandpass", 22050, 2000),
    ("lowpass_96000", 4, 20000.0, "lowpass", 96000, 1000),
    ("lowpass_192000", 4, 20000.0, "lowpass", 192000, 1000),
)
HPSS_LENGTHS = (3000, 20000)
# (name, height, distance)
PEAK_CASES = (
    ("peaks_plain", 0.5, None),
    ("peaks_d1", 0.5, 1),
    ("peaks_d7", 0.2, 7),
    ("peaks_d50", 0.0, 50),
)


def inputs() -> dict[str, np.ndarray]:
    """Every input signal, keyed like the reference outputs."""
    out: dict[str, np.ndarray] = {}
    for seed, (name, *_rest, n) in enumerate(FILTER_CASES, start=1):
        out[name] = np.random.RandomState(seed).standard_normal(n)
    for seed, (name, _up, _down, n) in enumerate(RESAMPLE_CASES, start=11):
        out[name] = np.random.RandomState(seed).standard_normal(n)
    for seed, n in enumerate(HPSS_LENGTHS, start=21):
        rng = np.random.RandomState(seed)
        x = rng.standard_normal(n) * 0.1
        # clicks and a steady tone, so both mask terms matter
        x[rng.randint(0, n, n // 400)] += 3.0
        x += 0.5 * np.sin(2 * np.pi * 440.0 * np.arange(n) / 22050.0)
        out[f"hpss_{n}"] = x
    # plateaus and ties: values rounded to one decimal
    out["peaks"] = np.round(np.random.RandomState(31).standard_normal(600), 1)
    out["correlate_x"] = np.random.RandomState(41).standard_normal(3000)
    out["correlate_t"] = np.random.RandomState(42).standard_normal(300)
    return out


def _hpss_percussive(x: np.ndarray, sr: int = 22050) -> np.ndarray:
    """The calibrated SciPy HPSS (n_fft 2048, hop 512, kernel 31, margin 3)."""
    from scipy.ndimage import median_filter
    from scipy.signal import istft, stft

    n_fft, hop, kernel, margin = 2048, 512, 31, 3.0
    _, _, z = stft(x, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop,
                   boundary="zeros", padded=True)
    s = np.abs(z)
    h = median_filter(s, size=(1, kernel), mode="nearest")
    p = median_filter(s, size=(kernel, 1), mode="nearest")
    mask = p * p / (p * p + margin * h * h + 1e-12)
    _, out = istft(z * mask, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop,
                   boundary=True)
    if len(out) < len(x):
        out = np.pad(out, (0, len(x) - len(out)))
    return out[:len(x)]


def main() -> None:
    from scipy.signal import butter, fftconvolve, find_peaks, resample_poly, sosfilt

    x = inputs()
    ref: dict[str, np.ndarray] = {}
    for name, order, cutoff, btype, fs, _n in FILTER_CASES:
        ref[name] = sosfilt(butter(order, cutoff, btype, fs=fs, output="sos"), x[name])[::STRIDE]
        z, p, k = butter(order, cutoff, btype, fs=fs, output="zpk")
        ref[f"{name}_zeros"] = np.asarray(z, dtype=np.complex128)
        ref[f"{name}_poles"] = np.asarray(p, dtype=np.complex128)
        ref[f"{name}_gain"] = np.asarray(float(k))
    for name, up, down, _n in RESAMPLE_CASES:
        ref[name] = resample_poly(x[name], up, down)[::STRIDE]
    for n in HPSS_LENGTHS:
        ref[f"hpss_{n}"] = _hpss_percussive(x[f"hpss_{n}"])[::STRIDE]
    for name, height, distance in PEAK_CASES:
        peaks, _ = find_peaks(x["peaks"], height=height, distance=distance)
        ref[name] = peaks.astype(np.int64)
    ref["correlate"] = fftconvolve(x["correlate_x"], x["correlate_t"][::-1], mode="valid")[::STRIDE]
    np.savez(OUT, **ref)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {len(ref)} arrays)")


if __name__ == "__main__":
    main()
