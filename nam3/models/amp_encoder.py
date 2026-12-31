"""Dual-branch, attention-pooled multi-pair amp encoder: {(IN_k, OUT_k)} -> z.

Design highlights:
- Runs offline (or during capture/embedding extraction), not in the Pi's real-time audio callback.
- Branch 1 (Waveform 1D-ResNet): takes `[IN, OUT, OUT - IN]` to capture waveshaping,
  asymmetric clipping, and dynamic attack/sag.
- Branch 2 (Spectral Transfer 2D-CNN): takes log-frequency filterbank magnitudes
  `[log|S_in|, log|S_out|, log|S_out| - log|S_in|]` to capture exact EQ & harmonic overtones.
- Gated Attention Pooling (Ilse et al.) across `K` chunks (variable `K >= 1`), automatically
  down-weighting quiet/uninformative riffs and focusing on dynamically rich segments.
- Structured embedding `z = [z_ctrl, z_id]`:
  - `z_ctrl = z[:, :ctrl_dim]` (default 8 dims): linear unnormalized coordinates aligned via
    auxiliary supervision to physical Gain / THD / Compression / EQ descriptors.
  - `z_id   = z[:, ctrl_dim:]`: LayerNorm-regularized residual amp identity vector.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PHYSICAL_DESCRIPTOR_KEYS: tuple[str, ...] = (
    "small_signal_gain_db",
    "compression_slope",
    "thd_mid_db",
    "thd_high_db",
    "even_to_odd_harm_db",
    "eq_low_rel_db",
    "eq_mid_rel_db",
    "eq_high_rel_db",
)


@dataclass
class AmpEncoderConfig:
    emb_dim: int = 64
    ctrl_dim: int = 0               # 0 = purely learned embedding (train post-hoc knob MLP later)
    chunk_feat_dim: int = 128
    sample_rate: int = 48_000
    n_fft: int = 1024
    hop_length: int = 256
    n_log_bins: int = 64
    f_min: float = 50.0
    f_max: float = 18_000.0
    id_dropout_prob: float = 0.0
    id_noise_std: float = 0.0
    use_global_stats: bool = True   # bypass GroupNorm with explicit RMS / crest / 8-band spectral stats
    use_transfer_curve: bool = False  # 16 explicit 4-quartile input->output transfer-curve physical stats
    head_hidden_dim: int = 0          # optional 2-layer MLP head (0 = single linear layer, backward compat)


def _build_log_filterbank(
    sr: int,
    n_fft: int,
    n_bins: int,
    f_min: float,
    f_max: float,
) -> torch.Tensor:
    """Triangular log-spaced filterbank matrix `(n_fft // 2 + 1, n_bins)`."""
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
    def __init__(self, in_ch: int, out_ch: int, stride: int = 4) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=7, stride=stride, padding=3, bias=False)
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


class _ConvBlock2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: tuple[int, int] = (2, 2)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AmpEncoder(nn.Module):
    """Encodes `K` paired `(IN_k, OUT_k)` chunks into a single amp embedding `z`."""

    def __init__(self, cfg: AmpEncoderConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or AmpEncoderConfig()

        # Branch 1: Raw waveform 1D-ResNet on [in, out, out - in]
        self.wave_net = nn.Sequential(
            _ResBlock1d(3, 32, stride=4),
            _ResBlock1d(32, 64, stride=4),
            _ResBlock1d(64, 96, stride=4),
            _ResBlock1d(96, 128, stride=4),
            _ResBlock1d(128, 128, stride=4),
        )

        # Branch 2: Log-frequency transfer 2D-CNN on [log|Sin|, log|Sout|, log|Sout|-log|Sin|]
        self.register_buffer("stft_window", torch.hann_window(self.cfg.n_fft))
        self.register_buffer(
            "log_fb",
            _build_log_filterbank(
                sr=self.cfg.sample_rate,
                n_fft=self.cfg.n_fft,
                n_bins=self.cfg.n_log_bins,
                f_min=self.cfg.f_min,
                f_max=self.cfg.f_max,
            ),
        )
        self.spec_net = nn.Sequential(
            _ConvBlock2d(3, 32, stride=(2, 2)),
            _ConvBlock2d(32, 64, stride=(2, 2)),
            _ConvBlock2d(64, 96, stride=(2, 2)),
            _ConvBlock2d(96, 128, stride=(2, 2)),
        )

        # Fuse wave (mean+std=256) + spec (mean+std=256) [+ explicit unnormalized global stats (24 + optional 16)]
        d_f = self.cfg.chunk_feat_dim
        self.n_global_stats = (24 if self.cfg.use_global_stats else 0) + (
            16 if getattr(self.cfg, "use_transfer_curve", False) else 0
        )
        fuse_in_dim = 512 + self.n_global_stats
        proj_mid = max(256, d_f)
        self.chunk_proj = nn.Sequential(
            nn.Linear(fuse_in_dim, proj_mid),
            nn.LayerNorm(proj_mid),
            nn.SiLU(),
            nn.Linear(proj_mid, d_f),
            nn.LayerNorm(d_f),
            nn.SiLU(),
        )

        # Gated attention pooling across K chunks
        self.attn_v = nn.Linear(d_f, d_f // 2)
        self.attn_u = nn.Linear(d_f, d_f // 2)
        self.attn_w = nn.Linear(d_f // 2, 1)

        # Final split heads: linear/MLP control subspace + normalized identity subspace
        h_head = int(getattr(self.cfg, "head_hidden_dim", 0))
        if self.cfg.ctrl_dim > 0:
            if h_head > 0:
                self.ctrl_head = nn.Sequential(
                    nn.Linear(d_f, h_head),
                    nn.LayerNorm(h_head),
                    nn.SiLU(),
                    nn.Linear(h_head, self.cfg.ctrl_dim),
                )
            else:
                self.ctrl_head = nn.Linear(d_f, self.cfg.ctrl_dim)
        else:
            self.ctrl_head = None
        id_dim = self.cfg.emb_dim - self.cfg.ctrl_dim
        self.id_head = (
            nn.Sequential(nn.Linear(d_f, id_dim), nn.LayerNorm(id_dim))
            if id_dim > 0
            else None
        )

    def _spec_and_global_features(
        self, x_in: torch.Tensor, x_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Run STFT & global stats in float32 for AMP safety
        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            in_f = x_in.float()
            out_f = x_out.float()
            win = self.stft_window.float()
            fb = self.log_fb.float()

            s_in = torch.stft(
                in_f,
                n_fft=self.cfg.n_fft,
                hop_length=self.cfg.hop_length,
                window=win,
                return_complex=True,
            ).abs()  # (N, F, T)
            s_out = torch.stft(
                out_f,
                n_fft=self.cfg.n_fft,
                hop_length=self.cfg.hop_length,
                window=win,
                return_complex=True,
            ).abs()

            # Apply log-frequency filterbank: (N, T, F) @ (F, B_freq) -> (N, B_freq, T)
            m_in = torch.matmul(s_in.transpose(1, 2), fb).transpose(1, 2)
            m_out = torch.matmul(s_out.transpose(1, 2), fb).transpose(1, 2)

            log_in = torch.log(m_in + 1e-5)
            log_out = torch.log(m_out + 1e-5)
            diff = torch.clamp(log_out - log_in, -12.0, 12.0)
            spec = torch.stack([log_in, log_out, diff], dim=1)  # (N, 3, F_log, T_frames)

            g_parts: list[torch.Tensor] = []
            if self.cfg.use_global_stats:
                rms_in = torch.sqrt(torch.mean(in_f ** 2, dim=-1) + 1e-8)
                rms_out = torch.sqrt(torch.mean(out_f ** 2, dim=-1) + 1e-8)
                log_rms_in = torch.log(rms_in)
                log_rms_out = torch.log(rms_out)
                gain_log = torch.clamp(log_rms_out - log_rms_in, -6.0, 6.0)

                peak_in = torch.amax(in_f.abs(), dim=-1) + 1e-8
                peak_out = torch.amax(out_f.abs(), dim=-1) + 1e-8
                crest_in = torch.log(peak_in / rms_in)
                crest_out = torch.log(peak_out / rms_out)
                crest_diff = crest_out - crest_in

                # Skewness & kurtosis proxies (capture asymmetric clipping & square-wave saturation)
                out_norm = out_f / (rms_out.unsqueeze(-1) + 1e-6)
                asym = torch.clamp(torch.mean(out_norm ** 3, dim=-1), -4.0, 4.0)
                kurt = torch.log(torch.mean(out_norm ** 4, dim=-1) + 1e-4)

                # 8-band mean spectral transfer + 8-band spectral std (preserves absolute EQ & 2-8 kHz fizz!)
                b_len = diff.shape[1]
                n_bands = 8
                step = max(b_len // n_bands, 1)
                diff_8 = diff[:, : step * n_bands, :].view(diff.shape[0], n_bands, step, -1).mean(dim=(2, 3))
                out_8 = torch.sqrt(
                    log_out[:, : step * n_bands, :].view(log_out.shape[0], n_bands, step, -1).var(dim=(2, 3), unbiased=False) + 1e-5
                )

                scalars = torch.stack(
                    [log_rms_in, log_rms_out, gain_log, crest_in, crest_out, crest_diff, asym, kurt],
                    dim=-1,
                )  # (N, 8)
                g_parts.append(torch.cat([scalars, diff_8, out_8], dim=-1))  # (N, 24)

            if getattr(self.cfg, "use_transfer_curve", False):
                # 4-quartile input-level transfer curve: measures how gain, asymmetry, clipping
                # hardness, and HF brightness evolve from quiet picking to loud power chords!
                win_len = 256
                n_frames = max(1, in_f.shape[-1] // win_len)
                t_trim = n_frames * win_len
                in_fr = in_f[:, :t_trim].view(in_f.shape[0], n_frames, win_len)
                out_fr = out_f[:, :t_trim].view(out_f.shape[0], n_frames, win_len)
                e_in = torch.sqrt(in_fr.square().mean(dim=-1) + 1e-8)   # (N, F)
                e_out = torch.sqrt(out_fr.square().mean(dim=-1) + 1e-8) # (N, F)
                order = torch.argsort(e_in, dim=-1)                     # quiet -> loud frames
                q_sz = max(1, n_frames // 4)
                tc_feats: list[torch.Tensor] = []
                for q in range(4):
                    q0 = q * q_sz
                    q1 = (q + 1) * q_sz if q < 3 else n_frames
                    idx_q = order[:, q0:q1]  # (N, Q)
                    ei_q = e_in.gather(1, idx_q)
                    eo_q = e_out.gather(1, idx_q)
                    gain_q = torch.clamp(torch.log(eo_q + 1e-6) - torch.log(ei_q + 1e-6), -6.0, 6.0).mean(dim=-1)

                    # Gather raw output frames for this input-level quartile
                    idx_exp = idx_q.unsqueeze(-1).expand(-1, -1, win_len)
                    of_q = out_fr.gather(1, idx_exp)  # (N, Q, W)
                    of_n = of_q / (eo_q.unsqueeze(-1) + 1e-5)
                    asym_q = torch.clamp((of_n ** 3).mean(dim=(-2, -1)), -4.0, 4.0)
                    kurt_q = torch.log((of_n ** 4).mean(dim=(-2, -1)) + 1e-4)
                    # High-frequency energy ratio via first-difference energy (brightness vs drive)
                    hf_q = torch.log(
                        ((of_n[..., 1:] - of_n[..., :-1]).square().mean(dim=(-2, -1))) + 1e-5
                    )
                    tc_feats.extend([gain_q, asym_q, kurt_q, hf_q])
                g_parts.append(torch.stack(tc_feats, dim=-1))  # (N, 16)

            g_stats = torch.cat(g_parts, dim=-1) if g_parts else None
        return spec.to(x_in.dtype), (g_stats.to(x_in.dtype) if g_stats is not None else None)

    def encode_chunks(self, x_in: torch.Tensor, x_out: torch.Tensor) -> torch.Tensor:
        """Encode flattened `(N, T)` pairs into `(N, chunk_feat_dim)` chunk embeddings."""
        # Branch 1: waveform
        w_in = torch.stack([x_in, x_out, x_out - x_in], dim=1)  # (N, 3, T)
        w_feat = self.wave_net(w_in)  # (N, 128, T')
        w_std = torch.sqrt(w_feat.var(dim=-1, unbiased=False) + 1e-5)
        w_pool = torch.cat([w_feat.mean(dim=-1), w_std], dim=-1)  # (N, 256)

        # Branch 2: spectral transfer + explicit unnormalized global acoustic stats
        s_in, g_stats = self._spec_and_global_features(x_in, x_out)
        s_feat = self.spec_net(s_in)  # (N, 128, F', T')
        s_flat = s_feat.flatten(start_dim=2)
        s_std = torch.sqrt(s_flat.var(dim=-1, unbiased=False) + 1e-5)
        s_pool = torch.cat([s_flat.mean(dim=-1), s_std], dim=-1)  # (N, 256)

        fused = torch.cat([w_pool, s_pool, g_stats], dim=-1) if g_stats is not None else torch.cat([w_pool, s_pool], dim=-1)
        return self.chunk_proj(fused)

    def forward(
        self,
        in_chunks: torch.Tensor,
        out_chunks: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, K, T)` or `(B, T)` pairs into `(B, emb_dim)` amp embeddings."""
        if in_chunks.ndim == 2:
            in_chunks = in_chunks.unsqueeze(1)
            out_chunks = out_chunks.unsqueeze(1)

        b, k, t = in_chunks.shape
        flat_in = in_chunks.reshape(b * k, t)
        flat_out = out_chunks.reshape(b * k, t)

        h = self.encode_chunks(flat_in, flat_out).view(b, k, -1)  # (B, K, D_f)

        # Gated attention pooling across the K chunks
        gate = torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))
        logits = self.attn_w(gate).squeeze(-1)  # (B, K)
        weights = torch.softmax(logits, dim=-1)  # (B, K)
        pooled = torch.sum(h * weights.unsqueeze(-1), dim=1)  # (B, D_f)

        parts: list[torch.Tensor] = []
        if self.ctrl_head is not None:
            parts.append(self.ctrl_head(pooled))
        if self.id_head is not None:
            parts.append(self.id_head(pooled))
        z = torch.cat(parts, dim=-1)

        if return_attention:
            return z, weights
        return z
