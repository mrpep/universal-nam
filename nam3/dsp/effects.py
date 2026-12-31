"""Classic guitar DSP effects (Cabinet IRs, Analog Tape Delay, Chorus, Plate Reverb).

These complement `nam3`'s neural amp stage with effects that neural nets are ill-suited
for (long delay memory, reverb tails, modulation) plus mic'd speaker cabinet IRs for
raw `amp`-only NAM captures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal


def _peaking_biquad(f0: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    """Return a single SOS row `[b0, b1, b2, 1, a1, a2]` for an RBJ peaking EQ."""
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f0 / sr
    alpha = math.sin(w0) / (2.0 * q)
    cos_w = math.cos(w0)
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _normalize_cab_ir_passband(ir: np.ndarray, sr: int, target_gain: float = 1.0) -> np.ndarray:
    """Normalize a speaker cabinet IR to unity RMS gain across the guitar midrange (200-3000 Hz)."""
    n_fft = max(4096, 1 << (len(ir) - 1).bit_length())
    mag = np.abs(np.fft.rfft(ir.astype(np.float64), n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    band = (freqs >= 200.0) & (freqs <= 3_000.0)
    mid_gain = float(np.sqrt(np.mean(mag[band] ** 2))) if np.any(band) else float(np.sqrt(np.mean(mag**2)))
    out = (ir.astype(np.float64) * (target_gain / max(mid_gain, 1e-6))).astype(np.float32)
    peak = float(np.max(np.abs(out)))
    if peak > 0.95:
        out = out / peak * 0.95
    return out


def synthesize_cabinet_ir(
    preset: str = "4x12_v30",
    *,
    sr: int = 48_000,
    length: int = 2048,
) -> np.ndarray:
    """Synthesize a realistic minimum-phase mic'd guitar speaker cabinet impulse response.

    Presets:
    - `'4x12_v30'`  : Closed-back 4x12 Celestion V30 (tight 105 Hz thump, 2.5 kHz bite, steep 5 kHz rolloff)
    - `'2x12_brit'` : Open-back 2x12 British Greenback (woody mids, warm chime)
    - `'1x12_tweed'`: Small open-back 1x12 Tweed (lean lows, sparkling clean top)
    """
    imp = np.zeros(length, dtype=np.float64)
    imp[0] = 1.0

    if preset == "4x12_v30":
        hp_hz, lp_hz, lp_order = 82.0, 4_700.0, 4
        eqs = [
            (108.0, +4.5, 1.8),    # closed-back cabinet resonance thump
            (380.0, -3.5, 1.1),    # boxiness scoop
            (1_150.0, +2.0, 1.3),  # punchy mids
            (2_550.0, +5.0, 1.6),  # classic V30 upper-mid bite
            (3_850.0, -5.0, 2.8),  # SM57 off-axis cone notch
        ]
        taps = [(24, -0.18), (57, 0.12), (96, -0.07), (148, 0.04)]
    elif preset == "2x12_brit":
        hp_hz, lp_hz, lp_order = 75.0, 5_100.0, 3
        eqs = [
            (95.0, +3.0, 1.4),
            (320.0, -2.0, 1.0),
            (850.0, +3.2, 1.2),    # woody Greenback midrange
            (2_100.0, +2.5, 1.5),
            (3_400.0, -3.5, 2.4),
        ]
        taps = [(31, -0.16), (73, 0.11), (128, -0.06), (195, 0.035)]
    elif preset == "1x12_tweed":
        hp_hz, lp_hz, lp_order = 110.0, 5_600.0, 3
        eqs = [
            (135.0, +2.5, 1.5),
            (500.0, -1.5, 1.1),
            (1_600.0, +2.0, 1.2),
            (3_200.0, +3.5, 1.7),  # bright clean sparkle
            (4_500.0, -4.0, 2.5),
        ]
        taps = [(19, -0.15), (49, 0.09), (105, -0.05)]
    else:
        raise ValueError(f"Unknown cabinet preset {preset!r}; choose '4x12_v30', '2x12_brit', or '1x12_tweed'.")

    # Add subtle cabinet box early reflections before speaker cone filtering
    for delay_samp, gain in taps:
        if delay_samp < length:
            imp[delay_samp] += gain

    sos_list = [
        signal.butter(2, hp_hz, btype="highpass", fs=sr, output="sos"),
        signal.butter(lp_order, lp_hz, btype="lowpass", fs=sr, output="sos"),
    ]
    for f0, gdb, q in eqs:
        sos_list.append(_peaking_biquad(f0, gdb, q, sr))

    y = imp
    for sos in sos_list:
        y = signal.sosfilt(sos, y)

    # Smooth tail fade-out so convolution has zero truncation click
    fade = min(256, length // 4)
    y[-fade:] *= np.linspace(1.0, 0.0, fade)

    # Normalize to exact unity guitar midrange passband gain (0 dB loudness match vs bypass)
    return _normalize_cab_ir_passband(y.astype(np.float32), sr=sr, target_gain=1.0)


def load_cabinet_ir_folder(
    ir_dir: Path,
    *,
    sr: int = 48_000,
    max_len: int = 4096,
) -> dict[str, tuple[str, np.ndarray]]:
    """Load all `.wav`/`.flac` cabinet IRs from `ir_dir`, resampled to `sr` and L2-normalized.

    Returns `{key: (display_label, ir_float32)}`.
    """
    ir_dir = Path(ir_dir)
    out: dict[str, tuple[str, np.ndarray]] = {}
    if not ir_dir.exists():
        return out

    paths = sorted(list(ir_dir.glob("*.wav")) + list(ir_dir.glob("*.flac")))
    for p in paths:
        try:
            wav, orig_sr = sf.read(p, dtype="float32")
        except Exception:
            continue
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        wav = np.asarray(wav, dtype=np.float32)
        if orig_sr != sr:
            g = math.gcd(int(orig_sr), int(sr))
            wav = signal.resample_poly(wav, int(sr) // g, int(orig_sr) // g).astype(np.float32)
        if wav.size > max_len:
            wav = wav[:max_len].copy()
            fade = min(128, max_len // 8)
            wav[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak < 1e-6:
            continue
        # Normalize to exact unity guitar midrange passband gain (0 dB loudness match across all IRs)
        wav = _normalize_cab_ir_passband(wav, sr=sr, target_gain=1.0)
        key = "ir_" + "".join(ch.lower() if ch.isalnum() else "_" for ch in p.stem).strip("_")
        out[key] = (p.stem, wav)
    return out


@dataclass
class CabinetIR:
    """Speaker cabinet IR convolution pedal (turns raw `amp`-only NAM into mic'd cab tone)."""

    preset: str = "4x12_v30"
    mix: float = 1.0
    sr: int = 48_000
    ir_length: int = 2048

    def get_ir(self) -> np.ndarray:
        return synthesize_cabinet_ir(self.preset, sr=self.sr, length=self.ir_length)

    def process(self, x: np.ndarray) -> np.ndarray:
        audio = np.asarray(x, dtype=np.float32)
        if audio.size == 0:
            return audio.copy()
        ir = self.get_ir()
        wet = signal.fftconvolve(audio, ir, mode="full")[: audio.shape[0]].astype(np.float32)
        mix = float(np.clip(self.mix, 0.0, 1.0))
        return ((1.0 - mix) * audio + mix * wet).astype(np.float32)


@dataclass
class AnalogTapeDelay:
    """Fractional-delay analog/tape echo with LFO wow/flutter, dark LPF, and tanh feedback saturation."""

    time_ms: float = 340.0     # 30 .. 1200 ms
    feedback: float = 0.45     # 0.0 .. 0.98 (high values self-oscillate musically via tanh)
    tone_hz: float = 2_800.0   # 600 .. 8000 Hz dark tape feedback filter
    wow: float = 0.18          # 0.0 .. 1.0 tape pitch modulation depth
    mix: float = 0.35          # 0.0 .. 1.0
    sr: int = 48_000

    def process(self, x: np.ndarray) -> np.ndarray:
        audio = np.asarray(x, dtype=np.float32)
        n = audio.shape[0]
        if n == 0:
            return audio.copy()

        max_delay_samp = int(round(1.5 * self.sr))
        buf = np.zeros(max_delay_samp, dtype=np.float64)
        base_delay = float(np.clip(self.time_ms, 20.0, 1400.0)) * 0.001 * self.sr
        wow_samp = float(np.clip(self.wow, 0.0, 1.0)) * 0.0022 * self.sr  # up to ±2.2 ms wow
        lfo_inc = 2.0 * math.pi * 0.72 / self.sr

        # One-pole lowpass coefficient for dark tape repeats
        fc = float(np.clip(self.tone_hz, 300.0, self.sr * 0.4))
        lp_a = math.exp(-2.0 * math.pi * fc / self.sr)
        lp_state = 0.0

        fb = float(np.clip(self.feedback, 0.0, 0.98))
        mix = float(np.clip(self.mix, 0.0, 1.0))

        out = np.empty(n, dtype=np.float32)
        w_ptr = 0
        lfo_phase = 0.0
        for i in range(n):
            d = base_delay + wow_samp * math.sin(lfo_phase)
            lfo_phase += lfo_inc
            r_pos = w_ptr - d
            if r_pos < 0.0:
                r_pos += max_delay_samp
            r0 = int(r_pos) % max_delay_samp
            r1 = (r0 + 1) % max_delay_samp
            frac = r_pos - math.floor(r_pos)
            delayed = buf[r0] * (1.0 - frac) + buf[r1] * frac

            # Dark tape lowpass + soft tanh saturation in feedback loop
            lp_state = (1.0 - lp_a) * delayed + lp_a * lp_state
            fb_sig = math.tanh(lp_state * 1.15) / 1.15

            inp = float(audio[i])
            buf[w_ptr] = inp + fb * fb_sig
            w_ptr += 1
            if w_ptr >= max_delay_samp:
                w_ptr = 0

            out[i] = (1.0 - mix) * inp + mix * lp_state
        return out


@dataclass
class Chorus:
    """Lush analog BBD-style LFO-modulated chorus."""

    rate_hz: float = 0.85
    depth_ms: float = 3.5
    base_ms: float = 14.0
    mix: float = 0.40
    sr: int = 48_000

    def process(self, x: np.ndarray) -> np.ndarray:
        audio = np.asarray(x, dtype=np.float32)
        n = audio.shape[0]
        if n == 0:
            return audio.copy()

        max_d = int(math.ceil((self.base_ms + self.depth_ms + 5.0) * 0.001 * self.sr)) + 4
        buf = np.zeros(max_d, dtype=np.float64)
        base_s = self.base_ms * 0.001 * self.sr
        depth_s = self.depth_ms * 0.001 * self.sr
        inc = 2.0 * math.pi * float(self.rate_hz) / self.sr
        mix = float(np.clip(self.mix, 0.0, 1.0))

        out = np.empty(n, dtype=np.float32)
        w = 0
        ph = 0.0
        for i in range(n):
            inp = float(audio[i])
            buf[w] = inp
            d = base_s + depth_s * (0.5 + 0.5 * math.sin(ph))
            ph += inc
            r = w - d
            if r < 0.0:
                r += max_d
            r0 = int(r) % max_d
            r1 = (r0 + 1) % max_d
            frac = r - math.floor(r)
            wet = buf[r0] * (1.0 - frac) + buf[r1] * frac
            w = (w + 1) % max_d
            out[i] = (1.0 - mix) * inp + mix * wet
        return out


@dataclass
class PlateReverb:
    """Smooth studio plate reverb implemented via synthetic damped diffusion IR."""

    decay_sec: float = 1.6     # 0.3 .. 4.5 s RT60
    damping_hz: float = 4_200.0
    predelay_ms: float = 18.0
    mix: float = 0.25
    sr: int = 48_000
    seed: int = 42

    def get_ir(self) -> np.ndarray:
        n_ir = max(1024, int(round(min(self.decay_sec, 4.5) * self.sr)))
        rng = np.random.default_rng(self.seed)
        noise = rng.standard_normal(n_ir)

        t = np.arange(n_ir, dtype=np.float64) / self.sr
        # RT60 decay envelope (-60 dB at decay_sec) with gentle attack swell
        tau = max(self.decay_sec, 0.15) / math.log(1000.0)
        env = (1.0 - np.exp(-t / 0.008)) * np.exp(-t / tau)
        ir = noise * env

        # Frequency-dependent damping (high frequencies decay faster than lows)
        sos_lp = signal.butter(2, float(np.clip(self.damping_hz, 800.0, 12_000.0)), btype="lowpass", fs=self.sr, output="sos")
        sos_hp = signal.butter(1, 160.0, btype="highpass", fs=self.sr, output="sos")
        ir = signal.sosfilt(sos_hp, signal.sosfilt(sos_lp, ir))

        # Pre-delay
        pre = int(round(max(0.0, self.predelay_ms) * 0.001 * self.sr))
        if pre > 0:
            ir = np.concatenate([np.zeros(pre, dtype=np.float64), ir])[:n_ir]

        ir = ir / (float(np.sqrt(np.sum(ir**2))) + 1e-12) * 0.65
        return ir.astype(np.float32)

    def process(self, x: np.ndarray) -> np.ndarray:
        audio = np.asarray(x, dtype=np.float32)
        if audio.size == 0:
            return audio.copy()
        ir = self.get_ir()
        wet = signal.fftconvolve(audio, ir, mode="full")[: audio.shape[0]].astype(np.float32)
        mix = float(np.clip(self.mix, 0.0, 1.0))
        return ((1.0 - mix) * audio + mix * wet).astype(np.float32)
