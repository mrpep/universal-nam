"""Causal latency (lag) and polarity alignment for rendered amp captures.

Community `.nam` amp and amp-cab captures vary widely in acoustic/filter delay
(often 0..200 samples @ 48 kHz) and global polarity (~35% inverted). Unaligned
targets create an irreducible floor for sample-wise ESR and cause comb-filtering
when morphing between amp embeddings.

Using Wiener deconvolution on broadband linear-regime audio (ideally `probe_eq`),
we estimate each capture's dominant causal impulse peak `lag >= 0` and polarity
sign `+/-1`, then shift every rendered chunk so all captures share a common tiny
causal peak delay (`target_lag = 8` samples = 0.17 ms @ 48 kHz) and positive
polarity. Keeping `target_lag > 0` preserves cabinet IR leading edges without
violating causality.
"""

from __future__ import annotations

import numpy as np


def _smooth_bandpass_mask(
    freqs: np.ndarray,
    f_min: float,
    f_max: float,
) -> np.ndarray:
    """Raised-cosine tapered bandpass mask to minimize impulse sidelobe ringing."""
    mask = np.zeros_like(freqs, dtype=np.float64)
    lo_start = f_min * 0.5
    hi_end = f_max * 1.5

    passband = (freqs >= f_min) & (freqs <= f_max)
    mask[passband] = 1.0

    lo_ramp = (freqs > lo_start) & (freqs < f_min)
    if np.any(lo_ramp):
        t = (freqs[lo_ramp] - lo_start) / max(f_min - lo_start, 1e-6)
        mask[lo_ramp] = 0.5 * (1.0 - np.cos(np.pi * t))

    hi_ramp = (freqs > f_max) & (freqs < hi_end)
    if np.any(hi_ramp):
        t = (freqs[hi_ramp] - f_max) / max(hi_end - f_max, 1e-6)
        mask[hi_ramp] = 0.5 * (1.0 + np.cos(np.pi * t))

    return mask


def estimate_causal_lag_and_polarity(
    x_in: np.ndarray,
    y_out: np.ndarray,
    *,
    sr: int = 48_000,
    min_lag: int = -32,
    max_lag: int = 512,
    f_min: float = 80.0,
    f_max: float = 6_000.0,
    reg_ratio: float = 0.05,
) -> tuple[int, float]:
    """Estimate dominant impulse peak lag (in `[min_lag, max_lag]`) and polarity (+1.0 / -1.0).

    Uses regularized frequency-domain Wiener deconvolution over a smooth guitar
    passband (`[f_min, f_max]`). Searching slightly negative lags (`min_lag=-32`)
    fixes over-compensated / anti-causal community `.nam` captures when shifted to
    `target_lag >= 8..16` samples.
    """
    n = min(int(x_in.shape[0]), int(y_out.shape[0]))
    if n < 64:
        return 0, 1.0

    x = np.asarray(x_in[:n], dtype=np.float64)
    y = np.asarray(y_out[:n], dtype=np.float64)
    x = x - float(np.mean(x))
    y = y - float(np.mean(y))

    if float(np.max(np.abs(x))) < 1e-10 or float(np.max(np.abs(y))) < 1e-10:
        return 0, 1.0

    win = np.hanning(n)
    n_fft = 1 << (2 * n - 1).bit_length()
    X = np.fft.rfft(x * win, n=n_fft)
    Y = np.fft.rfft(y * win, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    bp = _smooth_bandpass_mask(freqs, f_min=f_min, f_max=min(f_max, sr * 0.45))
    power = np.abs(X) ** 2
    in_band = (freqs >= f_min) & (freqs <= min(f_max, sr * 0.45))
    mean_band_power = float(np.mean(power[in_band])) if np.any(in_band) else float(np.mean(power))
    reg = reg_ratio * mean_band_power + 1e-12

    H = (Y * np.conj(X)) / (power + reg) * bp
    h = np.fft.irfft(H, n=n_fft)

    neg_n = max(0, min(-int(min_lag), n - 1))
    pos_n = min(int(max_lag), n - 1)
    if neg_n > 0:
        h_win = np.concatenate([h[n_fft - neg_n :], h[: pos_n + 1]])
    else:
        h_win = h[: pos_n + 1]

    abs_h = np.abs(h_win)
    pk_i = int(np.argmax(abs_h))
    peak_val = float(h_win[pk_i])
    if abs(peak_val) < 1e-12:
        return 0, 1.0

    peak_lag = pk_i - neg_n
    polarity = 1.0 if peak_val >= 0.0 else -1.0
    return peak_lag, polarity


def align_output_waveform(
    y: np.ndarray,
    *,
    lag: int,
    polarity: float = 1.0,
    target_lag: int = 8,
    align_latency: bool = True,
    align_polarity: bool = True,
) -> np.ndarray:
    """Shift `y` so its causal peak moves from `lag` -> `target_lag` and normalize polarity."""
    arr = np.asarray(y, dtype=np.float32)
    n = arr.shape[0]
    out = np.zeros_like(arr)

    shift = (int(lag) - int(target_lag)) if align_latency else 0
    if shift > 0:
        if shift < n:
            out[:-shift] = arr[shift:]
    elif shift < 0:
        k = -shift
        if k < n:
            out[k:] = arr[:-k]
    else:
        out[:] = arr

    if align_polarity and polarity < 0.0:
        out = -out
    return out
