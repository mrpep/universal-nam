"""Audio & latent-space losses for universal FiLM-NAM training.

All audio losses run in float32 and trim the leading `warmup_samples` (receptive field)
so boundary startup samples never corrupt gradients or ESR metrics.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def pre_emphasis(x: torch.Tensor, coef: float = 0.85) -> torch.Tensor:
    """First-order pre-emphasis filter `y[n] = x[n] - coef * x[n-1]` (matches NAM)."""
    if coef == 0.0:
        return x
    return x[..., 1:] - coef * x[..., :-1]


def esr_per_example(
    y_hat: torch.Tensor,
    y: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Error-to-Signal Ratio per batch item: `sum((y_hat - y)^2) / (sum(y^2) + eps)`."""
    y_hat = y_hat.float()
    y = y.float()
    err = torch.mean((y_hat - y) ** 2, dim=-1)
    energy = torch.mean(y ** 2, dim=-1) + eps
    return err / energy


def shift_invariant_esr_per_example(
    y_hat: torch.Tensor,
    y: torch.Tensor,
    max_shift: int = 6,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Local shift-invariant ESR over integer lags `s in [-max_shift, +max_shift]`.

    Uses fast grouped `F.conv1d` cross-correlation (detached) to find the optimal small
    local lag per example (fixing +/-4..6 sample high-gain clipping group-delay shifts
    WITHOUT allowing large arbitrary latency drifts that would cause comb-filtering
    during latent amp morphing!). Returns `(esr_per_item, best_shifts)`.
    """
    y_hat = y_hat.float()
    y = y.float()
    if max_shift <= 0 or y.shape[-1] <= 2 * max_shift + 8:
        return esr_per_example(y_hat, y, eps=eps), torch.zeros(y.shape[0], dtype=torch.long, device=y.device)

    b, t = y.shape
    s = int(max_shift)
    t_core = t - 2 * s
    y_core = y[:, s : s + t_core]  # (B, t_core)

    with torch.no_grad():
        # Slide y_core across y_hat -> cross-correlation at every shift in [-s, +s]
        # F.conv1d(input=(1, B, t), weight=(B, 1, t_core), groups=B) -> (1, B, 2*s + 1)
        corr = F.conv1d(
            y_hat.detach().unsqueeze(0),
            y_core.detach().unsqueeze(1),
            groups=b,
        ).squeeze(0)  # (B, 2*s + 1)
        # Also include local energy of shifted y_hat so argmin minimizes true L2 error, not just dot!
        yh_sq = y_hat.detach().square().cumsum(dim=-1)
        yh_sq_pad = F.pad(yh_sq, (1, 0))
        starts = torch.arange(2 * s + 1, device=y.device)
        e_hat = yh_sq_pad[:, starts + t_core] - yh_sq_pad[:, starts]  # (B, 2*s + 1)
        score = e_hat - 2.0 * corr
        best_idx = torch.argmin(score, dim=-1)  # (B,) in [0 .. 2*s]

    # Gather shifted y_hat windows with full gradient flow through y_hat!
    idx_grid = best_idx.unsqueeze(1) + torch.arange(t_core, device=y.device).unsqueeze(0)  # (B, t_core)
    yh_aligned = y_hat.gather(1, idx_grid)
    err = torch.mean((yh_aligned - y_core) ** 2, dim=-1)
    energy = torch.mean(y_core ** 2, dim=-1) + eps
    return err / energy, best_idx - s


def dc_loss(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.mean((y_hat.float().mean(dim=-1) - y.float().mean(dim=-1)) ** 2)


class MultiResolutionSTFTLoss(nn.Module):
    """RMS-normalized, guitar-band focused Multi-Resolution STFT loss.

    Restricts frequency bins to `[f_min, f_max]` (default 50 Hz – 12 kHz) and applies
    gentle upper-harmonic emphasis so 2–8 kHz distortion bite isn't drowned out by
    ultrasonic silence (12–24 kHz) or low-end fundamentals.
    """

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (256, 1024, 2048),
        hop_divisor: int = 4,
        sample_rate: int = 48_000,
        f_min: float = 50.0,
        f_max: float = 12_000.0,
        hf_tilt_hz: float = 1_500.0,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_divisor = hop_divisor
        self.eps = eps
        for n_fft in fft_sizes:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(n_fft))
            freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
            mask = (freqs >= f_min) & (freqs <= f_max)
            # Smooth emphasis on 2-8 kHz distortion harmonics (+4 to +7 dB relative to 100 Hz)
            tilt = torch.pow(1.0 + (freqs / max(hf_tilt_hz, 1.0)) ** 2, 0.25)
            w_freq = torch.where(mask, tilt, torch.zeros_like(tilt))
            mean_w = w_freq[mask].mean() if mask.any() else torch.tensor(1.0)
            self.register_buffer(f"fmask_{n_fft}", mask)
            self.register_buffer(f"fweight_{n_fft}", (w_freq / mean_w).view(1, -1, 1))

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        y_hat = y_hat.float()
        y = y.float()
        scale = torch.clamp(torch.sqrt(torch.mean(y ** 2, dim=-1, keepdim=True) + 1e-6), min=0.02).detach()
        yh_n = y_hat / scale
        y_n = y / scale

        total = y_hat.new_tensor(0.0)
        for n_fft in self.fft_sizes:
            if y_n.shape[-1] < n_fft:
                continue
            hop = n_fft // self.hop_divisor
            win = getattr(self, f"win_{n_fft}").to(device=y_n.device, dtype=torch.float32)
            mask = getattr(self, f"fmask_{n_fft}").to(device=y_n.device)
            fw = getattr(self, f"fweight_{n_fft}").to(device=y_n.device, dtype=torch.float32)

            s_hat = torch.stft(yh_n, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
            s_ref = torch.stft(y_n, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()

            # Focus on audible guitar band [50 Hz, 12 kHz] with harmonic emphasis
            s_hat_b = s_hat[:, mask, :] * fw[:, mask, :]
            s_ref_b = s_ref[:, mask, :] * fw[:, mask, :]

            # Spectral convergence
            sc = torch.linalg.norm(s_ref_b - s_hat_b, dim=(-2, -1)) / (
                torch.linalg.norm(s_ref_b, dim=(-2, -1)) + self.eps
            )
            # Weighted log magnitude L1 over guitar band
            log_diff = torch.abs(
                torch.log(s_hat[:, mask, :] + self.eps) - torch.log(s_ref[:, mask, :] + self.eps)
            )
            log_l1 = (log_diff * fw[:, mask, :]).mean()
            total = total + sc.mean() + log_l1

        return total / max(len(self.fft_sizes), 1)


def vicreg_infonce_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    *,
    tau: float = 0.15,
    w_inv: float = 0.25,
    w_nce: float = 0.50,
    w_var: float = 1.0,
    w_cov: float = 0.08,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Anti-collapse contrastive + VICReg loss for amp embeddings `(z1, z2)`.

    - Invariance: pulls `(z1_i, z2_i)` of the same amp on different riffs together.
    - InfoNCE: pushes different amps in the batch apart on the hypersphere.
    - VICReg Variance & Covariance: forces every latent dim to stay active (`std >= 1`)
      and decorrelated, preventing the rank-2.5 dimensional collapse of pure MSE(z1, z2)!
    """
    z1_f = z1.float()
    z2_f = z2.float()
    b, d = z1_f.shape

    l_inv = F.mse_loss(z1_f, z2_f)

    z1_n = F.normalize(z1_f, dim=-1)
    z2_n = F.normalize(z2_f, dim=-1)
    logits = (z1_n @ z2_n.T) / max(tau, 1e-3)
    labels = torch.arange(b, device=z1_f.device)
    l_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

    z_all = torch.cat([z1_f, z2_f], dim=0)
    z_c = z_all - z_all.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_c.var(dim=0, unbiased=False) + 1e-4)
    l_var = torch.mean(F.relu(1.0 - std))

    cov = (z_c.T @ z_c) / max(z_c.shape[0] - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    l_cov = off_diag.pow(2).sum() / max(d, 1)

    total = w_inv * l_inv + w_nce * l_nce + w_var * l_var + w_cov * l_cov

    with torch.no_grad():
        sim = z1_n @ z2_n.T
        cos_pos = float(torch.diag(sim).mean().item())
        eye_m = ~torch.eye(b, dtype=torch.bool, device=z1_f.device)
        cos_neg = float(sim[eye_m].mean().item()) if b > 1 else 0.0
        _, svals, _ = torch.linalg.svd(z_c, full_matrices=False)
        eff_rank = float(((svals.sum() ** 2) / (svals.square().sum() + 1e-12)).item())
        stats = {
            "l_inv": float(l_inv.item()),
            "l_nce": float(l_nce.item()),
            "l_var": float(l_var.item()),
            "l_cov": float(l_cov.item()),
            "cos_pos": cos_pos,
            "cos_neg": cos_neg,
            "eff_rank": eff_rank,
        }
    return total, stats


def dynamic_envelope_loss(
    y_hat: torch.Tensor,
    y: torch.Tensor,
    windows: tuple[int, ...] = (192, 1200),
) -> torch.Tensor:
    """Multi-scale log-RMS envelope L1 loss (4 ms pick attack + 25 ms compression/sag)."""
    yh = y_hat.float().unsqueeze(1)
    yt = y.float().unsqueeze(1)
    total = yh.new_tensor(0.0)
    n_used = 0
    for win in windows:
        if yt.shape[-1] < win:
            continue
        stride = max(win // 2, 1)
        eh = torch.sqrt(F.avg_pool1d(yh.square(), kernel_size=win, stride=stride) + 1e-6)
        et = torch.sqrt(F.avg_pool1d(yt.square(), kernel_size=win, stride=stride) + 1e-6)
        total = total + F.l1_loss(torch.log(eh + 1e-3), torch.log(et + 1e-3))
        n_used += 1
    return total / max(n_used, 1)


class DifferentiableTimbreLoss(nn.Module):
    """Per-amp physical timbre matching + batch-level timbre distribution matching.

    Extracts a differentiable 16-dim timbre vector per amp:
      - 12 log-spaced spectral EQ bands (60 Hz - 12 kHz, mean-centered log-power)
      - Differentiable crest factor proxy (log L8/L2)
      - 25 ms RMS envelope dynamic range (std of log envelope)
      - Asymmetric clipping skewness & saturation log-kurtosis

    Computes:
      1. `l_per_amp`: per-example timbre L1 error
      2. `l_std`: batch std matching across amps (directly defeats regression-to-the-mean!)
      3. `l_pair`: pairwise inter-amp timbre distance matching (preserves amp distinctiveness!)
    """

    def __init__(
        self,
        sample_rate: int = 48_000,
        n_fft: int = 2048,
        n_bands: int = 12,
        f_min: float = 60.0,
        f_max: float = 12_000.0,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.register_buffer("win", torch.hann_window(n_fft))
        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
        edges = torch.logspace(
            float(torch.log10(torch.tensor(f_min))),
            float(torch.log10(torch.tensor(f_max))),
            n_bands + 1,
        )
        fb = torch.zeros(len(freqs), n_bands, dtype=torch.float32)
        for i in range(n_bands):
            m = (freqs >= edges[i]) & (freqs < edges[i + 1])
            if m.any():
                fb[m, i] = 1.0 / float(m.sum().item())
        self.register_buffer("band_mat", fb)

    def extract(self, y: torch.Tensor) -> torch.Tensor:
        yf = y.float()
        rms = torch.clamp(torch.sqrt(torch.mean(yf.square(), dim=-1, keepdim=True) + 1e-6), min=0.02)
        yn = yf / rms

        # 12-band log-power EQ profile (mean-centered across bands)
        win = self.win.to(device=yn.device, dtype=torch.float32)
        bm = self.band_mat.to(device=yn.device, dtype=torch.float32)
        stft_pow = torch.stft(
            yn, n_fft=self.n_fft, hop_length=self.n_fft // 2, window=win, return_complex=True
        ).abs().square().mean(dim=-1)  # (B, F)
        band_pow = torch.matmul(stft_pow, bm)  # (B, n_bands)
        band_log = torch.log(band_pow + 1e-6)
        eq_rel = band_log - band_log.mean(dim=-1, keepdim=True)

        # Differentiable crest factor (L6/L2 norm proxy), envelope DR, skewness, log-kurtosis
        l6 = torch.pow(torch.mean(yn.abs().pow(6), dim=-1) + 1e-8, 1.0 / 6.0)
        crest = torch.log(l6 + 1e-4)
        env = torch.sqrt(F.avg_pool1d(yn.unsqueeze(1).square(), kernel_size=1200, stride=600) + 1e-5).squeeze(1)
        env_dr = torch.sqrt(torch.log(env + 1e-3).var(dim=-1, unbiased=False) + 1e-5)
        skew = torch.clamp(torch.mean(yn.pow(3), dim=-1), -4.0, 4.0)
        kurt = torch.log(torch.mean(yn.pow(4), dim=-1) + 1e-4)

        dyn = torch.stack([crest, env_dr, skew, kurt], dim=-1)
        return torch.cat([eq_rel, dyn], dim=-1)  # (B, n_bands + 4)

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fh = self.extract(y_hat)
        ft = self.extract(y)
        l_per_amp = F.l1_loss(fh, ft)
        if fh.shape[0] > 2:
            sh = torch.sqrt(fh.var(dim=0, unbiased=False) + 1e-5)
            st = torch.sqrt(ft.var(dim=0, unbiased=False) + 1e-5)
            l_std = F.l1_loss(sh, st)
            dh = torch.cdist(fh, fh, p=2)
            dt = torch.cdist(ft, ft, p=2)
            l_pair = F.l1_loss(dh, dt)
        else:
            l_std = fh.new_tensor(0.0)
            l_pair = fh.new_tensor(0.0)
        return l_per_amp, l_std, l_pair


class UniversalNAMLoss(nn.Module):
    """Combined audio + riff-invariance consistency + physical-subspace loss."""

    def __init__(
        self,
        warmup_samples: int = 6347,
        pre_emph_coef: float = 0.85,
        w_esr: float = 1.0,
        w_pre_esr: float = 0.5,
        w_mrstft: float = 0.15,
        w_dc: float = 0.05,
        w_consistency: float = 0.10,
        w_descriptor: float = 0.05,
    ) -> None:
        super().__init__()
        self.warmup_samples = warmup_samples
        self.pre_emph_coef = pre_emph_coef
        self.w_esr = w_esr
        self.w_pre_esr = w_pre_esr
        self.w_mrstft = w_mrstft
        self.w_dc = w_dc
        self.w_consistency = w_consistency
        self.w_descriptor = w_descriptor
        self.mrstft = MultiResolutionSTFTLoss()

    def forward(
        self,
        y_hat: torch.Tensor,
        y: torch.Tensor,
        *,
        z_a: torch.Tensor | None = None,
        z_b: torch.Tensor | None = None,
        target_desc_norm: torch.Tensor | None = None,
        ctrl_dim: int = 8,
    ) -> dict[str, torch.Tensor]:
        w = self.warmup_samples
        if y.shape[-1] > w + 64:
            yh = y_hat[..., w:]
            yt = y[..., w:]
        else:
            yh, yt = y_hat, y

        esr_raw = esr_per_example(yh, yt).mean()
        esr_pre = esr_per_example(
            pre_emphasis(yh, self.pre_emph_coef),
            pre_emphasis(yt, self.pre_emph_coef),
        ).mean()
        mrstft = self.mrstft(yh, yt) if self.w_mrstft > 0 else yh.new_tensor(0.0)
        dc = dc_loss(yh, yt) if self.w_dc > 0 else yh.new_tensor(0.0)

        cons = yh.new_tensor(0.0)
        if z_a is not None and z_b is not None and self.w_consistency > 0:
            cons = F.mse_loss(z_a, z_b)

        desc_loss = yh.new_tensor(0.0)
        if z_a is not None and target_desc_norm is not None and self.w_descriptor > 0 and ctrl_dim > 0:
            desc_loss = F.mse_loss(z_a[:, :ctrl_dim], target_desc_norm.to(z_a.dtype))

        total = (
            self.w_esr * esr_raw
            + self.w_pre_esr * esr_pre
            + self.w_mrstft * mrstft
            + self.w_dc * dc
            + self.w_consistency * cons
            + self.w_descriptor * desc_loss
        )
        return {
            "loss": total,
            "esr": esr_raw.detach(),
            "pre_esr": esr_pre.detach(),
            "mrstft": mrstft.detach(),
            "dc": dc.detach(),
            "consistency": cons.detach(),
            "descriptor": desc_loss.detach(),
        }
