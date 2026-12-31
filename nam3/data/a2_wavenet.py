"""Exact PyTorch NAM A2 WaveNet loader, fast batched GPU runner, and physical descriptor extractor.

Why this exists:
100% of NAM A2 (`version 0.7.0`, `SlimmableContainer`) captures share the exact same
A2-Full WaveNet topology (`channels=8`, `bottleneck=8`, 23 dilated LeakyReLU layers,
`head` kernel_size=16, `12,146` weights). By packing `M` A2-Full models into grouped
1D convolutions (`groups=M`), a Colab GPU renders dozens of amps in parallel in seconds.

Also includes:
- Exact single-model weight unpacker (verified against official `neural-amp-modeler`).
- Physics-grounded Gain / THD / Compression / EQ descriptor extraction from the two
  analytical probe chunks (`probe_eq` and `probe_dynamics`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class A2WaveNetSpec:
    channels: int
    bottleneck: int
    input_size: int
    condition_size: int
    kernel_sizes: tuple[int, ...]
    dilations: tuple[int, ...]
    negative_slope: float
    head_out_channels: int
    head_kernel_size: int
    head_bias: bool

    @property
    def receptive_field(self) -> int:
        rf = 1 + sum((k - 1) * d for k, d in zip(self.kernel_sizes, self.dilations))
        rf += self.head_kernel_size - 1
        return rf

    @property
    def expected_num_weights(self) -> int:
        c, b = self.channels, self.bottleneck
        total = c * self.input_size  # rechannel
        for k in self.kernel_sizes:
            total += b * c * k + b  # conv weight + bias
            total += b * self.condition_size  # input_mixin (no bias)
            total += c * b + c  # layer1x1 weight + bias
        total += self.head_out_channels * b * self.head_kernel_size
        if self.head_bias:
            total += self.head_out_channels
        total += 1  # head_scale
        return total


def extract_submodel_dict(nam_json: dict[str, Any], prefer_full: bool = True) -> dict[str, Any]:
    """Unwrap a SlimmableContainer to its A2-Full (or A2-Lite) WaveNet dict, or return as-is."""
    if nam_json.get("architecture") == "SlimmableContainer":
        submodels = nam_json.get("config", {}).get("submodels", [])
        if not submodels:
            raise ValueError("SlimmableContainer has no submodels.")
        sorted_subs = sorted(submodels, key=lambda s: float(s.get("max_value", 0.0)))
        chosen = sorted_subs[-1] if prefer_full else sorted_subs[0]
        return chosen["model"]
    return nam_json


def parse_a2_spec(model_dict: dict[str, Any]) -> A2WaveNetSpec:
    """Parse and validate a standard NAM A2 WaveNet submodel config."""
    if model_dict.get("architecture") != "WaveNet":
        raise ValueError(f"Expected WaveNet, got {model_dict.get('architecture')}")
    layers_cfg = model_dict["config"]["layers"]
    if len(layers_cfg) != 1:
        raise ValueError(f"Expected 1 layer array in A2 WaveNet, got {len(layers_cfg)}")
    la = layers_cfg[0]
    gating = la.get("gating_mode")
    if isinstance(gating, list) and any(g != "none" for g in gating):
        raise ValueError(f"Unsupported non-none gating_mode in fast A2 runner: {set(gating)}")

    acts = la.get("activation", [])
    neg_slope = 0.01
    if isinstance(acts, list) and acts and isinstance(acts[0], dict):
        if acts[0].get("type") != "LeakyReLU":
            raise ValueError(f"Expected LeakyReLU in A2 WaveNet, got {acts[0]}")
        neg_slope = float(acts[0].get("negative_slope", 0.01))

    head = la.get("head") or {}
    return A2WaveNetSpec(
        channels=int(la["channels"]),
        bottleneck=int(la.get("bottleneck", la["channels"])),
        input_size=int(la.get("input_size", 1)),
        condition_size=int(la.get("condition_size", 1)),
        kernel_sizes=tuple(int(k) for k in la["kernel_sizes"]),
        dilations=tuple(int(d) for d in la["dilations"]),
        negative_slope=neg_slope,
        head_out_channels=int(head.get("out_channels", 1)),
        head_kernel_size=int(head.get("kernel_size", 1)),
        head_bias=bool(head.get("bias", True)),
    )


def unpack_a2_weights(
    weights: list[float] | np.ndarray,
    spec: A2WaveNetSpec,
) -> dict[str, Any]:
    """Unpack NAM's flat weight vector into named numpy tensors matching PyTorch Conv1d shapes."""
    w = np.asarray(weights, dtype=np.float32)
    if w.size != spec.expected_num_weights:
        raise ValueError(
            f"Weight length mismatch: got {w.size}, expected {spec.expected_num_weights}"
        )
    idx = 0

    def take(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal idx
        n = int(np.prod(shape))
        out = w[idx : idx + n].reshape(shape)
        idx += n
        return out

    c, b = spec.channels, spec.bottleneck
    rechannel_w = take((c, spec.input_size, 1))

    layer_params: list[dict[str, np.ndarray]] = []
    for k in spec.kernel_sizes:
        conv_w = take((b, c, k))
        conv_b = take((b,))
        mixin_w = take((b, spec.condition_size, 1))
        l1x1_w = take((c, b, 1))
        l1x1_b = take((c,))
        layer_params.append(
            {
                "conv_w": conv_w,
                "conv_b": conv_b,
                "mixin_w": mixin_w,
                "l1x1_w": l1x1_w,
                "l1x1_b": l1x1_b,
            }
        )

    head_w = take((spec.head_out_channels, b, spec.head_kernel_size))
    head_b = take((spec.head_out_channels,)) if spec.head_bias else None
    head_scale = float(take((1,))[0])
    assert idx == w.size

    return {
        "rechannel_w": rechannel_w,
        "layers": layer_params,
        "head_w": head_w,
        "head_b": head_b,
        "head_scale": head_scale,
    }


def load_a2_nam_file(path: Path, prefer_full: bool = True) -> tuple[A2WaveNetSpec, dict[str, Any], dict[str, Any]]:
    """Load a .nam file and return (spec, unpacked_weights, raw_metadata)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    sub = extract_submodel_dict(raw, prefer_full=prefer_full)
    spec = parse_a2_spec(sub)
    params = unpack_a2_weights(sub["weights"], spec)
    return spec, params, raw.get("metadata") or {}


def run_batched_a2_wavenet(
    params_list: list[dict[str, Any]],
    spec: A2WaveNetSpec,
    audio_chunks: np.ndarray,
    device: str = "cpu",
) -> np.ndarray:
    """Run M A2-Full WaveNet models in parallel over N audio chunks on CPU or GPU.

    Args:
        params_list: List of M unpacked weight dicts (all sharing `spec`).
        spec: Shared A2WaveNetSpec.
        audio_chunks: Input array of shape `(N_chunks, T)` (float32).
        device: `'cuda'` or `'cpu'`.

    Returns:
        Rendered audio of shape `(M, N_chunks, T)` (float32).
    """
    import torch
    import torch.nn.functional as F

    m = len(params_list)
    if m == 0:
        raise ValueError("params_list must be non-empty.")

    c, b = spec.channels, spec.bottleneck
    x_in = torch.as_tensor(audio_chunks, dtype=torch.float32, device=device)  # (N, T)
    if x_in.ndim == 1:
        x_in = x_in.unsqueeze(0)
    n_chunks, t_len = x_in.shape

    # Broadcast input across M grouped models: (N, M, T)
    x_grouped = x_in.unsqueeze(1).expand(n_chunks, m, t_len).contiguous()

    # Stack parameters along group dimension M
    rechannel_w = torch.as_tensor(
        np.concatenate([p["rechannel_w"] for p in params_list], axis=0), device=device
    )  # (M*C, 1, 1)

    with torch.no_grad():
        h = F.conv1d(x_grouped, rechannel_w, groups=m)  # (N, M*C, T)
        head_acc = torch.zeros((n_chunks, m * b, t_len), dtype=torch.float32, device=device)

        for layer_idx, (k, d) in enumerate(zip(spec.kernel_sizes, spec.dilations)):
            conv_w = torch.as_tensor(
                np.concatenate([p["layers"][layer_idx]["conv_w"] for p in params_list], axis=0),
                device=device,
            )  # (M*B, C, k)
            conv_b = torch.as_tensor(
                np.concatenate([p["layers"][layer_idx]["conv_b"] for p in params_list], axis=0),
                device=device,
            )  # (M*B,)
            mixin_w = torch.as_tensor(
                np.concatenate([p["layers"][layer_idx]["mixin_w"] for p in params_list], axis=0),
                device=device,
            )  # (M*B, 1, 1)
            l1x1_w = torch.as_tensor(
                np.concatenate([p["layers"][layer_idx]["l1x1_w"] for p in params_list], axis=0),
                device=device,
            )  # (M*C, B, 1)
            l1x1_b = torch.as_tensor(
                np.concatenate([p["layers"][layer_idx]["l1x1_b"] for p in params_list], axis=0),
                device=device,
            )  # (M*C,)

            pad_left = (k - 1) * d
            z = F.conv1d(F.pad(h, (pad_left, 0)), conv_w, conv_b, dilation=d, groups=m)
            z = z + F.conv1d(x_grouped, mixin_w, groups=m)
            z = F.leaky_relu(z, negative_slope=spec.negative_slope)

            head_acc = head_acc + z
            h = h + F.conv1d(z, l1x1_w, l1x1_b, groups=m)

        head_w = torch.as_tensor(
            np.concatenate([p["head_w"] for p in params_list], axis=0), device=device
        )  # (M*1, B, head_k)
        head_b = (
            torch.as_tensor(
                np.concatenate([p["head_b"] for p in params_list], axis=0), device=device
            )
            if spec.head_bias
            else None
        )
        head_scale = torch.as_tensor(
            [p["head_scale"] for p in params_list], dtype=torch.float32, device=device
        ).view(1, m, 1)

        out = F.conv1d(F.pad(head_acc, (spec.head_kernel_size - 1, 0)), head_w, head_b, groups=m)
        out = out * head_scale  # (N, M, T)
        return out.permute(1, 0, 2).contiguous().cpu().numpy()  # (M, N, T)


def compute_physical_descriptors(
    in_probe_eq: np.ndarray,
    out_probe_eq: np.ndarray,
    in_probe_dyn: np.ndarray,
    out_probe_dyn: np.ndarray,
    tone_bursts: list[dict[str, Any]],
    sr: int = 48_000,
) -> dict[str, float]:
    """Compute physics-grounded Gain / THD / Compression / EQ descriptors from rendered probes."""
    eps = 1e-12

    # 1. Linear-regime 4-band EQ transfer function from `probe_eq`
    n = min(len(in_probe_eq), len(out_probe_eq))
    win = np.hanning(n)
    spec_in = np.abs(np.fft.rfft(in_probe_eq[:n] * win)) + eps
    spec_out = np.abs(np.fft.rfft(out_probe_eq[:n] * win)) + eps
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    tf_db = 20.0 * np.log10(spec_out / spec_in)

    def band_mean(f_lo: float, f_hi: float) -> float:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        return float(np.mean(tf_db[mask])) if np.any(mask) else 0.0

    eq_low = band_mean(80.0, 250.0)
    eq_mid = band_mean(250.0, 1200.0)
    eq_high = band_mean(1200.0, 4000.0)
    eq_pres = band_mean(4000.0, 8000.0)
    eq_ref = (eq_low + eq_mid + eq_high) / 3.0

    # 2. Multi-level THD & dynamic compression curve from `probe_dynamics`
    out_rms_levels: list[float] = []
    in_rms_levels: list[float] = []
    thd_list: list[float] = []
    even_odd_list: list[float] = []

    for burst in tone_bursts:
        s = int(burst["start"])
        e = int(burst["end"])
        f0 = float(burst.get("freq_hz", 220.0))
        # Trim 25% edges to analyze steady-state portion
        margin = (e - s) // 4
        seg_in = in_probe_dyn[s + margin : e - margin]
        seg_out = out_probe_dyn[s + margin : e - margin]
        if seg_out.size < 256:
            continue

        r_in = float(np.sqrt(np.mean(seg_in**2) + eps))
        r_out = float(np.sqrt(np.mean(seg_out**2) + eps))
        in_rms_levels.append(20.0 * math.log10(r_in))
        out_rms_levels.append(20.0 * math.log10(r_out))

        # Harmonic analysis around f0, 2*f0 .. 7*f0
        w = np.hanning(seg_out.size)
        mag2 = np.abs(np.fft.rfft(seg_out * w)) ** 2
        f_axis = np.fft.rfftfreq(seg_out.size, d=1.0 / sr)

        def harm_energy(mult: int) -> float:
            fc = mult * f0
            m = np.abs(f_axis - fc) <= 15.0
            return float(np.sum(mag2[m]))

        e1 = harm_energy(1) + eps
        e_even = sum(harm_energy(k) for k in (2, 4, 6))
        e_odd = sum(harm_energy(k) for k in (3, 5, 7))
        thd = math.sqrt((e_even + e_odd) / e1)
        thd_list.append(20.0 * math.log10(max(thd, 1e-6)))
        even_odd_list.append(10.0 * math.log10((e_even + eps) / (e_odd + eps)))

    # Gain compression slope: d(out_dB)/d(in_dB) -> 1.0 = perfectly clean linear, <0.4 = heavy clipping/compression
    if len(in_rms_levels) >= 2:
        slope = float(np.polyfit(in_rms_levels, out_rms_levels, 1)[0])
        # High-level vs low-level THD
        thd_mid_db = float(thd_list[len(thd_list) // 2])
        thd_high_db = float(thd_list[-1])
        even_odd_high_db = float(even_odd_list[-1])
        small_signal_gain_db = float(out_rms_levels[0] - in_rms_levels[0])
    else:
        slope = 1.0
        thd_mid_db = -60.0
        thd_high_db = -60.0
        even_odd_high_db = 0.0
        small_signal_gain_db = 0.0

    return {
        "small_signal_gain_db": round(small_signal_gain_db, 3),
        "compression_slope": round(slope, 4),
        "thd_mid_db": round(thd_mid_db, 3),
        "thd_high_db": round(thd_high_db, 3),
        "even_to_odd_harm_db": round(even_odd_high_db, 3),
        "eq_low_rel_db": round(eq_low - eq_ref, 3),
        "eq_mid_rel_db": round(eq_mid - eq_ref, 3),
        "eq_high_rel_db": round(eq_high - eq_ref, 3),
        "eq_presence_rel_db": round(eq_pres - eq_ref, 3),
    }
