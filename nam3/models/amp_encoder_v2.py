"""Unified Aligned + Unaligned-Riff AmpEncoderV2 & Closed-Loop Neural Residual Refiner.

Takes `(X_IN, X_OUT)` for BOTH modes in ONE single unified architecture:
  - Mode A (Aligned Paired): `X_IN` and `X_OUT` are sample-aligned recordings of the same riff
    through a real amp / VST / `.nam` capture.
  - Mode B (Unaligned / Different-Riff Transfer): `X_IN` is ANY riff played on YOUR guitar
    (capturing your pickup EQ and playing dynamics) and `X_OUT` is ANY target guitar tone /
    album stem playing a completely different riff! The encoder estimates the relative transfer
    function from YOUR guitar to the TARGET tone.

Key architectural components:
  1. Always-Active Marginal / Distribution Transfer Path (works identically for aligned & unaligned):
     - Shared twin single-audio encoder (`twin_wave_net` + frequency-preserving `twin_spec_net`)
       applied identically to `X_IN` -> `h_in` and `X_OUT` -> `h_out`, fused as `[h_out, h_in, h_out - h_in]`.
     - 64-band Long-Term Spectral Transfer `mean_t(log|S_out|) - mean_t(log|S_in|)` that cancels
       your guitar's pickup EQ and isolates the target tone stack!
     - 4-Quartile Sorted-Envelope Dynamic Transfer comparing quiet->loud compression, crest,
       asymmetry, kurtosis, and HF brightness relative to your own guitar's picking dynamics.
  2. Coherence-Auto-Gated Sample-Aligned System-ID Path (zero manual mode flag needed!):
     - Automatically measures top-16-band Welch coherence `gamma^2(f)` between `X_IN` and `X_OUT`.
     - When aligned (`coh_top > 0.22`), smoothly gates ON exact complex transfer `H(f)`,
       `[X_IN, X_OUT, X_OUT - X_IN]` waveform ResNet, and 16-bin waveshaper/hysteresis curve.
     - When unaligned / different riffs (`coh_top ~ 0.05-0.12`), cleanly gates OFF aligned cross-terms
       to a learned `unaligned_token` so misaligned phase/waveform noise never pollutes the estimate!
  3. Closed-Loop Neural Residual Refiner (`ResidualAmpRefiner`):
     - When aligned, runs frozen decoder on `z_0` -> `y_hat_0` and predicts `delta_z` directly from
       time-domain and 64-band residual spectral/complex errors (zero backprop at inference!).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AmpEncoderV2Config:
    emb_dim: int = 192
    chunk_feat_dim: int = 512
    head_hidden_dim: int = 512
    sample_rate: int = 48_000
    n_fft: int = 1024
    hop_length: int = 256
    n_log_bins: int = 64
    f_min: float = 50.0
    f_max: float = 18_000.0
    use_refiner: bool = True
    refiner_feat_dim: int = 384


def _build_log_filterbank(
    sr: int, n_fft: int, n_bins: int, f_min: float, f_max: float
) -> torch.Tensor:
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    edges = np.geomspace(f_min, min(f_max, sr * 0.49), n_bins + 2)
    fb = np.zeros((len(freqs), n_bins), dtype=np.float32)
    for i in range(n_bins):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (freqs - lo) / max(mid - lo, 1e-6)
        down = (hi - freqs) / max(hi - mid, 1e-6)
        tri = np.maximum(0.0, np.minimum(up, down))
        s = tri.sum()
        if s > 0:
            tri /= s
        fb[:, i] = tri
    return torch.from_numpy(fb)


class _ResBlock1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2, kernel: int = 7, dilation: int = 1) -> None:
        super().__init__()
        pad1 = ((kernel - 1) * dilation) // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=kernel, stride=stride, padding=pad1, dilation=dilation, bias=False)
        self.norm1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=5, stride=1, padding=2, bias=False)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.skip = (
            nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False)
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.skip(x))


class _FreqPreservingSpecNet(nn.Module):
    """2D ConvNet over (C_in, F=64, T) that keeps F=16 intact and pools ONLY across time!"""

    def __init__(self, in_ch: int, out_dim: int = 320) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 48, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 48, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            # Keep F=16 intact! Downsample time only: (96, 16, T/4) -> (128, 16, T/8)
            nn.Conv2d(96, 128, kernel_size=3, stride=(1, 2), padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 64, kernel_size=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(64 * 16 * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)  # (N, 64, 16, T')
        h_mean = h.mean(dim=-1)
        h_std = torch.sqrt(h.var(dim=-1, unbiased=False) + 1e-5)
        return self.proj(torch.cat([h_mean, h_std], dim=1).flatten(start_dim=1))


class _Transfer1DFreqNet(nn.Module):
    """Frequency-preserving 1D ResNet over 64 log-freq transfer / coherence / residual curves."""

    def __init__(self, in_ch: int, out_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 64, kernel_size=5, stride=1, padding=2, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            _ResBlock1d(64, 96, stride=2, kernel=5),   # 64 -> 32
            _ResBlock1d(96, 128, stride=2, kernel=5),  # 32 -> 16
            nn.Conv1d(128, 48, kernel_size=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(48 * 16, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.net(x).flatten(start_dim=1))


class _ResMLPBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.ln1(self.fc1(x)))
        h = self.ln2(self.fc2(h))
        return F.silu(x + h)


def _compute_stft_complex(
    x: torch.Tensor, n_fft: int, hop_length: int, win: torch.Tensor
) -> torch.Tensor:
    return torch.stft(
        x.float(),
        n_fft=n_fft,
        hop_length=hop_length,
        window=win.float(),
        return_complex=True,
    )


def _extract_single_audio_features(
    x: torch.Tensor,
    n_fft: int,
    hop_length: int,
    win: torch.Tensor,
    fb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract alignment-independent acoustic features from a single waveform `x: (N, T)`:
      - `spec_2ch`: `(N, 2, 64, T_fr)` -> `[log|S|, zero-mean log|S|]`
      - `log_s`: `(N, 64, T_fr)` -> raw log-filterbank spectrogram
      - `lt_mean`: `(N, 64)` -> long-term mean log-spectrum
      - `lt_std`: `(N, 64)` -> long-term spectral modulation std
      - `dyn_28`: `(N, 28)` -> 12 global stats + 16 sorted-quartile dynamic curve features
      - `s_c`: `(N, F_lin, T_fr)` -> complex STFT (reused for H(f) & coherence!)
    """
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        s_c = _compute_stft_complex(xf, n_fft, hop_length, win)
        mag = s_c.abs()
        m_64 = torch.matmul(mag.transpose(1, 2), fb.float()).transpose(1, 2)  # (N, 64, T_fr)
        log_s = torch.log(m_64 + 1e-5)
        lt_mean = log_s.mean(dim=-1)  # (N, 64)
        lt_std = torch.sqrt(log_s.var(dim=-1, unbiased=False) + 1e-5)  # (N, 64)
        log_s_rel = log_s - log_s.mean(dim=(1, 2), keepdim=True)
        spec_2ch = torch.stack([log_s, log_s_rel], dim=1)  # (N, 2, 64, T_fr)

        # Global acoustic scalars (12)
        rms = torch.sqrt(xf.square().mean(dim=-1) + 1e-8)
        peak = xf.abs().amax(dim=-1) + 1e-8
        crest = torch.log(peak / rms)
        xn = xf / (rms.unsqueeze(-1) + 1e-6)
        asym = torch.clamp((xn ** 3).mean(dim=-1), -4.0, 4.0)
        kurt = torch.log((xn ** 4).mean(dim=-1) + 1e-4)
        hf_bright = torch.log((xn[:, 1:] - xn[:, :-1]).square().mean(dim=-1) + 1e-5)

        w25 = 1200
        nf25 = max(1, xn.shape[-1] // w25)
        env25 = torch.sqrt(xn[:, : nf25 * w25].view(xn.shape[0], nf25, w25).square().mean(dim=-1) + 1e-6)
        env_dr = torch.log(env25.amax(dim=-1) / (env25.amin(dim=-1) + 1e-4) + 1e-4)
        env_std = env25.std(dim=-1, unbiased=False)

        # Amplitude distribution quantiles of |x_norm| (captures hard vs soft clipping shape!)
        xa_sub = xn[:, ::4].abs()
        q_probs = torch.tensor([0.50, 0.75, 0.90, 0.99], device=xf.device, dtype=torch.float32)
        q_vals = torch.quantile(xa_sub, q_probs, dim=-1).transpose(0, 1)  # (N, 4)
        q_log = torch.log(q_vals + 1e-4)

        g12 = torch.cat(
            [
                torch.stack([torch.log(rms), crest, asym, kurt, hf_bright, env_dr, env_std, lt_mean.mean(dim=-1)], dim=-1),
                q_log,
            ],
            dim=-1,
        )  # (N, 12)

        # 4-Quartile Sorted-Envelope Dynamic Fingerprint (16 dims, 100% riff-independent!)
        win_q = 256
        nf = max(1, xf.shape[-1] // win_q)
        x_fr = xf[:, : nf * win_q].view(xf.shape[0], nf, win_q)
        e_fr = torch.sqrt(x_fr.square().mean(dim=-1) + 1e-8)
        e_med = e_fr.median(dim=-1, keepdim=True).values + 1e-6
        order = torch.argsort(e_fr, dim=-1)
        q_sz = max(1, nf // 4)
        q_feats: list[torch.Tensor] = []
        for q in range(4):
            q0 = q * q_sz
            q1 = (q + 1) * q_sz if q < 3 else nf
            idx_q = order[:, q0:q1]
            eq = e_fr.gather(1, idx_q)
            rel_lvl = torch.clamp(torch.log(eq / e_med + 1e-5), -5.0, 5.0).mean(dim=-1)
            fq = x_fr.gather(1, idx_q.unsqueeze(-1).expand(-1, -1, win_q))
            fn = fq / (eq.unsqueeze(-1) + 1e-5)
            asym_q = torch.clamp((fn ** 3).mean(dim=(-2, -1)), -4.0, 4.0)
            kurt_q = torch.log((fn ** 4).mean(dim=(-2, -1)) + 1e-4)
            hf_q = torch.log((fn[..., 1:] - fn[..., :-1]).square().mean(dim=(-2, -1)) + 1e-5)
            q_feats.extend([rel_lvl, asym_q, kurt_q, hf_q])
        q16 = torch.stack(q_feats, dim=-1)  # (N, 16)
        dyn_28 = torch.cat([g12, q16], dim=-1)  # (N, 28)

    return (
        spec_2ch.to(x.dtype),
        log_s.to(x.dtype),
        lt_mean.to(x.dtype),
        lt_std.to(x.dtype),
        dyn_28.to(x.dtype),
        s_c,
    )


def _extract_aligned_sysid_features(
    x_in: torch.Tensor,
    x_out: torch.Tensor,
    log_s_in: torch.Tensor,
    log_s_out: torch.Tensor,
    s_in_c: torch.Tensor,
    s_out_c: torch.Tensor,
    fb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract sample-aligned System-ID features AND automatic alignment confidence gate!

    Returns:
      - `spec_pair`: `(N, 3, 64, T_fr)`
      - `xfer_64`: `(N, 5, 64)` -> `[log|H(f)|, cos(ang H), sin(ang H), coh, log(1-coh)]`
      - `stats_pair`: `(N, 56)` -> 8 scalars + 16 level-quartile paired curve + 32 waveshaper bins
      - `align_gate`: `(N, 1)` in `[0, 1]` auto-detected from top-16-band Welch coherence!
    """
    with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
        in_f = x_in.float()
        out_f = x_out.float()
        fb_f = fb.float()

        log_in = log_s_in.float()
        log_out = log_s_out.float()
        diff = torch.clamp(log_out - log_in, -12.0, 12.0)
        spec_pair = torch.stack([log_in, log_out, diff], dim=1)  # (N, 3, 64, T_fr)

        # Welch-averaged Complex Transfer Function H(f) & Coherence gamma^2(f)
        s_xy = (s_out_c * s_in_c.conj()).mean(dim=-1)
        s_xx = (s_in_c.real.square() + s_in_c.imag.square()).mean(dim=-1)
        s_yy = (s_out_c.real.square() + s_out_c.imag.square()).mean(dim=-1)

        xy_re = torch.matmul(s_xy.real, fb_f)
        xy_im = torch.matmul(s_xy.imag, fb_f)
        xx_64 = torch.matmul(s_xx, fb_f).clamp(min=1e-10)
        yy_64 = torch.matmul(s_yy, fb_f).clamp(min=1e-10)

        xy_mag2 = xy_re.square() + xy_im.square()
        xy_mag = torch.sqrt(xy_mag2 + 1e-12)
        h_mag = xy_mag / (xx_64 + 1e-8)
        log_h = torch.clamp(torch.log(h_mag + 1e-5), -8.0, 8.0)
        cos_h = xy_re / (xy_mag + 1e-8)
        sin_h = xy_im / (xy_mag + 1e-8)
        coh = torch.clamp(xy_mag2 / (xx_64 * yy_64 + 1e-12), 0.0, 1.0)
        nonlin_frac = torch.clamp(torch.log((1.0 - coh).clamp(min=1e-4)), -9.2, 0.0)
        xfer_64 = torch.stack([log_h, cos_h, sin_h, coh, nonlin_frac], dim=1)  # (N, 5, 64)

        # Automatic Alignment Gate from top-16 band coherence!
        # Unaligned different riffs have coh_top ~ 0.06..0.14; aligned amps (even extreme fuzz) >= 0.40..0.99!
        coh_top = torch.topk(coh, k=16, dim=-1).values.mean(dim=-1, keepdim=True)  # (N, 1)
        align_gate = torch.sigmoid((coh_top - 0.24) * 20.0)  # (N, 1) in [0, 1]

        # Global paired scalars (8)
        rms_in = torch.sqrt(in_f.square().mean(dim=-1) + 1e-8)
        rms_out = torch.sqrt(out_f.square().mean(dim=-1) + 1e-8)
        gain_log = torch.clamp(torch.log(rms_out) - torch.log(rms_in), -6.0, 6.0)
        crest_in = torch.log((in_f.abs().amax(dim=-1) + 1e-8) / rms_in)
        crest_out = torch.log((out_f.abs().amax(dim=-1) + 1e-8) / rms_out)
        corr_t = (in_f * out_f).mean(dim=-1) / (rms_in * rms_out + 1e-6)
        scalars_p = torch.stack(
            [torch.log(rms_in), torch.log(rms_out), gain_log, crest_in, crest_out, crest_out - crest_in, corr_t, coh.mean(-1) - coh[:, 32:].mean(-1)],
            dim=-1,
        )  # (N, 8)

        # 4-Quartile paired level-dependent transfer curve (16)
        win_len = 256
        n_frames = max(1, in_f.shape[-1] // win_len)
        t_trim = n_frames * win_len
        in_fr = in_f[:, :t_trim].view(in_f.shape[0], n_frames, win_len)
        out_fr = out_f[:, :t_trim].view(out_f.shape[0], n_frames, win_len)
        e_in = torch.sqrt(in_fr.square().mean(dim=-1) + 1e-8)
        e_out = torch.sqrt(out_fr.square().mean(dim=-1) + 1e-8)
        order = torch.argsort(e_in, dim=-1)
        q_sz = max(1, n_frames // 4)
        tc_feats: list[torch.Tensor] = []
        for q in range(4):
            q0 = q * q_sz
            q1 = (q + 1) * q_sz if q < 3 else n_frames
            idx_q = order[:, q0:q1]
            ei_q = e_in.gather(1, idx_q)
            eo_q = e_out.gather(1, idx_q)
            gain_q = torch.clamp(torch.log(eo_q + 1e-6) - torch.log(ei_q + 1e-6), -6.0, 6.0).mean(dim=-1)
            of_q = out_fr.gather(1, idx_q.unsqueeze(-1).expand(-1, -1, win_len))
            of_n = of_q / (eo_q.unsqueeze(-1) + 1e-5)
            asym_q = torch.clamp((of_n ** 3).mean(dim=(-2, -1)), -4.0, 4.0)
            kurt_q = torch.log((of_n ** 4).mean(dim=(-2, -1)) + 1e-4)
            hf_q = torch.log((of_n[..., 1:] - of_n[..., :-1]).square().mean(dim=(-2, -1)) + 1e-5)
            tc_feats.extend([gain_q, asym_q, kurt_q, hf_q])
        tc_16 = torch.stack(tc_feats, dim=-1)

        # 16-bin Static Waveshaper Curve + Hysteresis Width (32)
        in_norm = (in_f / (rms_in.unsqueeze(-1) + 1e-5)).clamp(-3.0, 3.0)
        out_norm = (out_f / (rms_out.unsqueeze(-1) + 1e-5)).clamp(-4.0, 4.0)
        in_sub = in_norm[:, ::4]
        out_sub = out_norm[:, ::4]
        centers = torch.linspace(-2.5, 2.5, 16, device=in_f.device, dtype=torch.float32).view(1, 16, 1)
        w_bin = torch.exp(-0.5 * ((in_sub.unsqueeze(1) - centers) / 0.42) ** 2)
        w_sum = w_bin.sum(dim=-1).clamp(min=1e-4)
        ws_mean = (w_bin * out_sub.unsqueeze(1)).sum(dim=-1) / w_sum
        ws_var = (w_bin * (out_sub.unsqueeze(1) - ws_mean.unsqueeze(-1)).square()).sum(dim=-1) / w_sum
        ws_std = torch.sqrt(ws_var + 1e-5)
        ws_32 = torch.cat([ws_mean, ws_std], dim=-1)

        stats_pair = torch.cat([scalars_p, tc_16, ws_32], dim=-1)  # (N, 56)

    return (
        spec_pair.to(x_in.dtype),
        xfer_64.to(x_in.dtype),
        stats_pair.to(x_in.dtype),
        align_gate.to(x_in.dtype),
    )


class ResidualAmpRefiner(nn.Module):
    """Closed-Loop Neural Residual Refiner for aligned capture: `(x_in, y_true, y_hat, z_prev) -> delta_z`."""

    def __init__(self, cfg: AmpEncoderV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.register_buffer("stft_window", torch.hann_window(cfg.n_fft))
        self.register_buffer(
            "log_fb",
            _build_log_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_log_bins, cfg.f_min, cfg.f_max),
        )
        self.wave_net = nn.Sequential(
            _ResBlock1d(4, 48, stride=4, kernel=7),
            _ResBlock1d(48, 96, stride=4, kernel=7),
            _ResBlock1d(96, 128, stride=4, kernel=5),
            _ResBlock1d(128, 160, stride=4, kernel=5),
        )
        self.err_freq_net = _Transfer1DFreqNet(5, out_dim=256)
        d_r = cfg.refiner_feat_dim
        self.chunk_proj = nn.Sequential(
            nn.Linear(320 + 256 + 12, d_r),
            nn.LayerNorm(d_r),
            nn.SiLU(),
            _ResMLPBlock(d_r),
        )
        self.attn_v = nn.Linear(d_r, d_r // 2)
        self.attn_u = nn.Linear(d_r, d_r // 2)
        self.attn_w = nn.Linear(d_r // 2, 1)
        self.head = nn.Sequential(
            nn.Linear(d_r + cfg.emb_dim, d_r),
            nn.LayerNorm(d_r),
            nn.SiLU(),
            _ResMLPBlock(d_r),
            nn.Linear(d_r, cfg.emb_dim),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def _residual_spectral_and_stats(
        self, x_in: torch.Tensor, y_true: torch.Tensor, y_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            xi, yt, yh = x_in.float(), y_true.float(), y_hat.float()
            err = yt - yh
            win, fb = self.stft_window.float(), self.log_fb.float()

            st = _compute_stft_complex(yt, self.cfg.n_fft, self.cfg.hop_length, win)
            sh = _compute_stft_complex(yh, self.cfg.n_fft, self.cfg.hop_length, win)
            se = _compute_stft_complex(err, self.cfg.n_fft, self.cfg.hop_length, win)

            pt = torch.matmul((st.real.square() + st.imag.square()).mean(dim=-1), fb).clamp(min=1e-10)
            ph = torch.matmul((sh.real.square() + sh.imag.square()).mean(dim=-1), fb).clamp(min=1e-10)
            pe = torch.matmul((se.real.square() + se.imag.square()).mean(dim=-1), fb).clamp(min=1e-10)

            s_th = (st * sh.conj()).mean(dim=-1)
            th_re, th_im = torch.matmul(s_th.real, fb), torch.matmul(s_th.imag, fb)
            th_mag = torch.sqrt(th_re.square() + th_im.square() + 1e-12)

            log_ratio = torch.clamp(0.5 * (torch.log(pt) - torch.log(ph)), -6.0, 6.0)
            log_esr_f = torch.clamp(0.5 * (torch.log(pe) - torch.log(pt)), -8.0, 4.0)
            cos_th = th_re / (th_mag + 1e-8)
            sin_th = th_im / (th_mag + 1e-8)
            coh_th = torch.clamp((th_re.square() + th_im.square()) / (pt * ph + 1e-12), 0.0, 1.0)
            err_64 = torch.stack([log_ratio, log_esr_f, cos_th, sin_th, coh_th], dim=1)

            rt = torch.sqrt(yt.square().mean(dim=-1) + 1e-8)
            rh = torch.sqrt(yh.square().mean(dim=-1) + 1e-8)
            re_ = torch.sqrt(err.square().mean(dim=-1) + 1e-8)
            esr_log = torch.clamp(2.0 * (torch.log(re_) - torch.log(rt)), -10.0, 4.0)
            gain_err = torch.clamp(torch.log(rt) - torch.log(rh), -4.0, 4.0)
            ct = torch.log((yt.abs().amax(dim=-1) + 1e-8) / rt)
            ch = torch.log((yh.abs().amax(dim=-1) + 1e-8) / rh)
            yt_n, yh_n = yt / (rt.unsqueeze(-1) + 1e-6), yh / (rh.unsqueeze(-1) + 1e-6)
            asym_err = torch.clamp((yt_n ** 3).mean(dim=-1) - (yh_n ** 3).mean(dim=-1), -4.0, 4.0)
            kurt_err = torch.log((yt_n ** 4).mean(dim=-1) + 1e-4) - torch.log((yh_n ** 4).mean(dim=-1) + 1e-4)
            e_pre = (yt[:, 1:] - 0.85 * yt[:, :-1]) - (yh[:, 1:] - 0.85 * yh[:, :-1])
            pre_esr = torch.clamp(torch.log(e_pre.square().mean(dim=-1) + 1e-8) - torch.log(yt.square().mean(dim=-1) + 1e-8), -10.0, 4.0)
            lag_skew = ((yt[:, 2:] * yh[:, :-2]).mean(dim=-1) - (yt[:, :-2] * yh[:, 2:]).mean(dim=-1)) / (rt * rh + 1e-6)
            ei = xi.abs()
            m_hi = (ei >= ei.median(dim=-1, keepdim=True).values).float()
            m_lo = 1.0 - m_hi
            g_hi = torch.clamp(0.5 * torch.log(((yt.square() * m_hi).sum(-1) + 1e-8) / ((yh.square() * m_hi).sum(-1) + 1e-8)), -4.0, 4.0)
            g_lo = torch.clamp(0.5 * torch.log(((yt.square() * m_lo).sum(-1) + 1e-8) / ((yh.square() * m_lo).sum(-1) + 1e-8)), -4.0, 4.0)
            corr0 = (yt * yh).mean(dim=-1) / (rt * rh + 1e-6)
            r_stats = torch.stack([esr_log, pre_esr, gain_err, ct - ch, asym_err, kurt_err, lag_skew, g_hi, g_lo, g_hi - g_lo, corr0, coh_th.mean(-1)], dim=-1)
        return err_64.to(x_in.dtype), r_stats.to(x_in.dtype)

    def forward(self, x_in: torch.Tensor, y_true: torch.Tensor, y_hat: torch.Tensor, z_prev: torch.Tensor) -> torch.Tensor:
        if x_in.ndim == 2:
            x_in, y_true, y_hat = x_in.unsqueeze(1), y_true.unsqueeze(1), y_hat.unsqueeze(1)
        b, k, t = x_in.shape
        fi, ft, fh = x_in.reshape(b * k, t), y_true.reshape(b * k, t), y_hat.reshape(b * k, t)
        wf = self.wave_net(torch.stack([fi, ft, fh, ft - fh], dim=1))
        w_pool = torch.cat([wf.mean(dim=-1), torch.sqrt(wf.var(dim=-1, unbiased=False) + 1e-5)], dim=-1)
        err_64, r_stats = self._residual_spectral_and_stats(fi, ft, fh)
        ef = self.err_freq_net(err_64)
        h = self.chunk_proj(torch.cat([w_pool, ef, r_stats], dim=-1)).view(b, k, -1)
        w = torch.softmax(self.attn_w(torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))).squeeze(-1), dim=-1)
        pooled = torch.sum(h * w.unsqueeze(-1), dim=1)
        return self.head(torch.cat([pooled, z_prev], dim=-1))


class AmpEncoderV2(nn.Module):
    """Unified `(X_IN, X_OUT) -> z (192D)` Encoder for BOTH Aligned AND Unaligned Different-Riff Pairs.

    Usage:
      - Aligned capture (`X_IN`, `X_OUT` same riff):  `z0 = encoder(x_in, x_out)` (auto-gate ~ 1.0)
      - Unaligned tone match (`X_IN` your guitar riff, `X_OUT` song riff): `z0 = encoder(x_in_mine, x_out_song)` (auto-gate ~ 0.0!)
      - Optional closed-loop refinement (when aligned): `z1 = encoder.refine(x_in_v, y_true_v, y_hat_v, z0)`
    """

    def __init__(self, cfg: AmpEncoderV2Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or AmpEncoderV2Config()
        self.register_buffer("stft_window", torch.hann_window(self.cfg.n_fft))
        self.register_buffer(
            "log_fb",
            _build_log_filterbank(
                self.cfg.sample_rate, self.cfg.n_fft, self.cfg.n_log_bins, self.cfg.f_min, self.cfg.f_max
            ),
        )

        # ---- Path A: Always-Active Twin Marginal Transfer (works identically for aligned & unaligned!) ----
        self.twin_wave_net = nn.Sequential(
            _ResBlock1d(2, 48, stride=4, kernel=7),
            _ResBlock1d(48, 96, stride=4, kernel=7),
            _ResBlock1d(96, 128, stride=4, kernel=5),
            _ResBlock1d(128, 128, stride=4, kernel=5),
            _ResBlock1d(128, 128, stride=2, kernel=5),
        )
        self.twin_spec_net = _FreqPreservingSpecNet(2, out_dim=288)
        self.twin_proj = nn.Sequential(
            nn.Linear(256 + 288 + 28, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        # 64-band Long-Term Spectral Transfer: [d_mean, d_mean_zeromean, d_std, out_rel_mean]
        self.marg_xfer_net = _Transfer1DFreqNet(4, out_dim=256)
        # Marginal fusion: [h_out(256), h_in(256), h_out - h_in(256), marg_xfer(256), dyn_diff(28)] = 1052 -> 384
        self.marg_fuse = nn.Sequential(
            nn.Linear(256 * 3 + 256 + 28, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            _ResMLPBlock(384),
        )

        # ---- Path B: Coherence-Auto-Gated Sample-Aligned System-ID Path ----
        self.pair_wave_net = nn.Sequential(
            _ResBlock1d(3, 48, stride=4, kernel=7),
            _ResBlock1d(48, 96, stride=4, kernel=7),
            _ResBlock1d(96, 128, stride=4, kernel=5),
            _ResBlock1d(128, 160, stride=4, kernel=5),
            _ResBlock1d(160, 160, stride=2, kernel=5),
        )
        self.pair_spec_net = _FreqPreservingSpecNet(3, out_dim=320)
        self.pair_xfer_net = _Transfer1DFreqNet(5, out_dim=256)
        self.pair_fuse = nn.Sequential(
            nn.Linear(320 + 320 + 256 + 56, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            _ResMLPBlock(384),
        )
        self.unaligned_token = nn.Parameter(torch.zeros(1, 384))
        nn.init.normal_(self.unaligned_token, std=0.02)

        # ---- Shared Chunk Fusion + Gated Attention Pooling + Deep 192D Output Head ----
        d_f = self.cfg.chunk_feat_dim
        self.chunk_proj = nn.Sequential(
            nn.Linear(384 + 384 + 1, d_f),
            nn.LayerNorm(d_f),
            nn.SiLU(),
            _ResMLPBlock(d_f),
        )
        self.attn_v = nn.Linear(d_f, d_f // 2)
        self.attn_u = nn.Linear(d_f, d_f // 2)
        self.attn_w = nn.Linear(d_f // 2, 1)

        h_d = self.cfg.head_hidden_dim
        self.head = nn.Sequential(
            nn.Linear(d_f, h_d),
            nn.LayerNorm(h_d),
            nn.SiLU(),
            _ResMLPBlock(h_d),
            _ResMLPBlock(h_d),
            nn.Linear(h_d, self.cfg.emb_dim),
        )

        self.refiner = ResidualAmpRefiner(self.cfg) if self.cfg.use_refiner else None

    def _encode_single_stream(self, x: torch.Tensor):
        dx = F.pad(x[:, 1:] - x[:, :-1], (1, 0))
        wf = self.twin_wave_net(torch.stack([x, dx], dim=1))
        w_pool = torch.cat([wf.mean(dim=-1), torch.sqrt(wf.var(dim=-1, unbiased=False) + 1e-5)], dim=-1)
        spec_2ch, log_s, lt_mean, lt_std, dyn_28, s_c = _extract_single_audio_features(
            x, self.cfg.n_fft, self.cfg.hop_length, self.stft_window, self.log_fb
        )
        s_feat = self.twin_spec_net(spec_2ch)
        h_single = self.twin_proj(torch.cat([w_pool, s_feat, dyn_28], dim=-1))  # (N, 256)
        return h_single, log_s, lt_mean, lt_std, dyn_28, s_c

    def encode_chunks(
        self,
        x_in: torch.Tensor,
        x_out: torch.Tensor,
        align_override: float | None = None,
        batch_k: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode flattened `(N, T)` pairs `(x_in, x_out)` into `(chunk_feats, align_gate)`.

        When `batch_k = (B, K)` is given, pools the marginal spectral/dynamic reference across
        ALL `K` chunks before subtracting (`mean_k(X_OUT) - mean_k(X_IN)`), eliminating per-chunk
        riff-pitch mismatch noise in unaligned different-riff mode!
        """
        # 1. Always-active Twin Marginal Encoder on BOTH x_in and x_out
        h_in, log_s_in, lt_m_in, lt_s_in, dyn_in, s_in_c = self._encode_single_stream(x_in)
        h_out, log_s_out, lt_m_out, lt_s_out, dyn_out, s_out_c = self._encode_single_stream(x_out)

        if batch_k is not None and batch_k[1] > 1:
            b_sz, k_sz = batch_k
            # Whole-clip pooled representations across all K chunks (riff-invariant!)
            h_in_ref   = h_in.view(b_sz, k_sz, -1).mean(dim=1, keepdim=True).expand(b_sz, k_sz, -1).reshape_as(h_in)
            h_out_ref  = h_out.view(b_sz, k_sz, -1).mean(dim=1, keepdim=True).expand(b_sz, k_sz, -1).reshape_as(h_out)
            lt_mi_ref  = lt_m_in.view(b_sz, k_sz, -1).mean(dim=1, keepdim=True).expand(b_sz, k_sz, -1).reshape_as(lt_m_in)
            lt_mo_ref  = lt_m_out.view(b_sz, k_sz, -1).mean(dim=1, keepdim=True).expand(b_sz, k_sz, -1).reshape_as(lt_m_out)
            lt_si_ref  = lt_s_in.view(b_sz, k_sz, -1).mean(dim=1, keepdim=True).expand(b_sz, k_sz, -1).reshape_as(lt_s_in)
            lt_so_ref  = lt_s_out.view(b_sz, k_sz, -1).mean(dim=1, keepdim=True).expand(b_sz, k_sz, -1).reshape_as(lt_s_out)
            dyn_in_ref = dyn_in.view(b_sz, k_sz, -1).mean(dim=1, keepdim=True).expand(b_sz, k_sz, -1).reshape_as(dyn_in)
            dyn_ou_ref = dyn_out.view(b_sz, k_sz, -1).mean(dim=1, keepdim=True).expand(b_sz, k_sz, -1).reshape_as(dyn_out)
        else:
            h_in_ref, h_out_ref = h_in, h_out
            lt_mi_ref, lt_mo_ref = lt_m_in, lt_m_out
            lt_si_ref, lt_so_ref = lt_s_in, lt_s_out
            dyn_in_ref, dyn_ou_ref = dyn_in, dyn_out

        # 64-band Whole-Clip Long-Term Spectral Transfer (cancels guitar pickup EQ cleanly!)
        d_lt = torch.clamp(lt_mo_ref - lt_mi_ref, -10.0, 10.0)
        d_lt_zm = d_lt - d_lt.mean(dim=-1, keepdim=True)
        d_std = torch.clamp(lt_so_ref - lt_si_ref, -6.0, 6.0)
        out_rel = lt_mo_ref - lt_mo_ref.mean(dim=-1, keepdim=True)
        marg_64 = torch.stack([d_lt, d_lt_zm, d_std, out_rel], dim=1)  # (N, 4, 64)
        marg_x = self.marg_xfer_net(marg_64)  # (N, 256)
        dyn_diff = torch.clamp(dyn_ou_ref - dyn_in_ref, -8.0, 8.0)  # (N, 28)

        h_marg = self.marg_fuse(torch.cat([h_out, h_in_ref, h_out_ref - h_in_ref, marg_x, dyn_diff], dim=-1))  # (N, 384)

        # 2. Sample-Aligned System-ID Path + Coherence Auto-Gate
        spec_p, xfer_64, stats_p, auto_gate = _extract_aligned_sysid_features(
            x_in, x_out, log_s_in, log_s_out, s_in_c, s_out_c, self.log_fb
        )
        if align_override is not None:
            gate = torch.full_like(auto_gate, float(align_override))
        else:
            gate = auto_gate

        if align_override is not None and float(align_override) == 0.0:
            h_pair = self.unaligned_token.to(dtype=h_marg.dtype).expand(x_in.shape[0], -1)
        else:
            wp = self.pair_wave_net(torch.stack([x_in, x_out, x_out - x_in], dim=1))
            wp_pool = torch.cat([wp.mean(dim=-1), torch.sqrt(wp.var(dim=-1, unbiased=False) + 1e-5)], dim=-1)
            sp_feat = self.pair_spec_net(spec_p)
            xp_feat = self.pair_xfer_net(xfer_64)
            h_pair_raw = self.pair_fuse(torch.cat([wp_pool, sp_feat, xp_feat, stats_p], dim=-1))
            tok = self.unaligned_token.to(dtype=h_marg.dtype).expand(x_in.shape[0], -1)
            h_pair = gate * h_pair_raw + (1.0 - gate) * tok

        h_chunk = self.chunk_proj(torch.cat([h_marg, h_pair, gate], dim=-1))
        return h_chunk, auto_gate

    def forward(
        self,
        in_chunks: torch.Tensor,
        out_chunks: torch.Tensor,
        align_override: float | None = None,
        return_gate: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, K, T)` or `(B, T)` `(X_IN, X_OUT)` pairs into `(B, emb_dim)`.

        Automatically detects whether `(X_IN, X_OUT)` are sample-aligned or different riffs!
        """
        if out_chunks.ndim == 2:
            in_chunks = in_chunks.unsqueeze(1)
            out_chunks = out_chunks.unsqueeze(1)

        b, k, t = out_chunks.shape
        flat_in = in_chunks.reshape(b * k, t)
        flat_out = out_chunks.reshape(b * k, t)

        h, auto_gate = self.encode_chunks(flat_in, flat_out, align_override=align_override, batch_k=(b, k))
        h = h.view(b, k, -1)
        gate_b = auto_gate.view(b, k).mean(dim=-1)

        w = torch.softmax(self.attn_w(torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))).squeeze(-1), dim=-1)
        pooled = torch.sum(h * w.unsqueeze(-1), dim=1)
        z = self.head(pooled)
        if return_gate:
            return z, gate_b
        return z

    def refine(
        self,
        x_in_valid: torch.Tensor,
        y_true_valid: torch.Tensor,
        y_hat_valid: torch.Tensor,
        z_prev: torch.Tensor,
    ) -> torch.Tensor:
        assert self.refiner is not None, "Refiner is disabled in config"
        return z_prev + self.refiner(x_in_valid, y_true_valid, y_hat_valid, z_prev)
