"""Universal FiLM-conditioned NAM A2 WaveNet.

Follows the exact NAM A2 (`version 0.7.0`) 23-layer dilated causal WaveNet topology:
- kernel_sizes = [6]*14 + [15, 15] + [6]*7
- dilations    = [1, 3, 7, 17, 41, 101, 239]*2 + [1, 13] + [1, 3, 7, 17, 41, 101, 239]
- activation   = LeakyReLU(0.01), no gating
- head         = causal Conv1d(channels, 1, kernel_size=16) * head_scale
- receptive_field = 6,347 samples (132.2 ms @ 48 kHz)

Conditioning via NAM A2's FiLM hook positions:
- `activation_pre_film`: scales & shifts each layer's pre-activation features right before
  LeakyReLU (directly modulates per-stage gain & asymmetric clipping bias).
- `layer1x1_post_film` (optional): scales & shifts residual 1x1 output (sculpts tone stack).
- `head_film` (optional): scalar output gain & bias modulation.

All FiLM outputs are zero-initialized so `(1 + gamma) * x + beta` starts at exact identity.
At real-time inference on Raspberry Pi, `compute_film(z)` runs ONLY when `z` changes
(once per preset or per audio block), adding only 2 MACs/channel/sample to the audio loop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

A2_KERNEL_SIZES: tuple[int, ...] = (6,) * 14 + (15, 15) + (6,) * 7
A2_DILATIONS: tuple[int, ...] = (
    (1, 3, 7, 17, 41, 101, 239) * 2
    + (1, 13)
    + (1, 3, 7, 17, 41, 101, 239)
)


@dataclass
class FiLMA2Config:
    channels: int = 16
    emb_dim: int = 64
    film_hidden_dim: int = 128
    kernel_sizes: tuple[int, ...] = A2_KERNEL_SIZES
    dilations: tuple[int, ...] = A2_DILATIONS
    negative_slope: float = 0.01
    head_kernel_size: int = 16
    use_layer1x1_post_film: bool = True
    use_head_film: bool = True
    use_input_gain_film: bool = True
    use_rechannel_film: bool = False  # Zero-DSP-cost per-amp rechannel weight delta (1 -> C)
    use_hyper_head: bool = True       # Zero-DSP-cost per-amp predicted head FIR filter (C x head_k)
    hyper_1x1_rank: int = 4           # Zero-DSP-cost LoRA rank-r delta on each layer's 1x1 conv (0=off)
    hyper_conv_rank: int = 0          # Zero-DSP-cost LoRA rank-r delta on ALL 23 dilated conv_w (0=off)
    hyper_basis_k: int = 0            # Zero-DSP-cost full-rank CondConv basis bank per layer (0=off, e.g. 24)
    hyper_1x1_cap: float = 0.20       # Tanh bound scale on delta_1x1_w (scaled by 1/sqrt(N))
    hyper_conv_cap: float = 0.35      # Direct tanh bound on delta_conv_w (e.g. 0.65)
    hyper_head_cap: float = 0.20      # Direct tanh bound on delta_head_w (e.g. 0.50)
    basis_conv_cap: float = 0.85      # Direct tanh bound on CondConv basis conv_w deltas
    basis_1x1_cap: float = 0.85       # Tanh bound scale on CondConv basis 1x1_w deltas (scaled by 1/sqrt(N))
    basis_alpha_cap: float = 2.0      # Tanh bound on CondConv mixing alphas
    bounded_hyper: bool = True        # Smooth tanh caps on FiLM & Hypernet deltas (prevents 23-layer blow-up)

    @property
    def num_layers(self) -> int:
        return len(self.kernel_sizes)

    @property
    def receptive_field(self) -> int:
        rf = 1 + sum((k - 1) * d for k, d in zip(self.kernel_sizes, self.dilations))
        rf += self.head_kernel_size - 1
        return rf


class FiLMProjector(nn.Module):
    """Maps amp embedding `z` -> per-layer FiLM (gamma, beta) + optional zero-DSP-cost Hypernetwork deltas.

    All FiLM and Hypernetwork deltas start at exact zero (identity conditioning at step 0),
    using LoRA-style `(U ~ small normal, V = 0)` for factored low-rank 1x1 deltas so
    gradients flow immediately on step 1.
    """

    def __init__(self, cfg: FiLMA2Config) -> None:
        super().__init__()
        self.cfg = cfg
        c = cfg.channels
        n = cfg.num_layers

        # Number of scalars predicted by the zero-initialized FiLM + head delta projection
        self.n_pre = 2 * n * c
        self.n_post = (2 * n * c) if cfg.use_layer1x1_post_film else 0
        self.n_head = 2 if cfg.use_head_film else 0
        self.n_in = 1 if cfg.use_input_gain_film else 0
        self.n_rechannel = c if getattr(cfg, "use_rechannel_film", False) else 0
        self.n_hyper_head = (c * cfg.head_kernel_size + 1) if cfg.use_hyper_head else 0
        self.conv_rank = int(cfg.hyper_conv_rank)
        self.basis_k = int(getattr(cfg, "hyper_basis_k", 0))
        self.n_conv_extra = (2 * n * c) if (self.conv_rank > 0 or self.basis_k > 0) else 0  # delta_conv_b + delta_mixin_w
        self.n_basis_alphas = (2 * n * self.basis_k + self.basis_k) if self.basis_k > 0 else 0
        total_out = (
            self.n_pre
            + self.n_post
            + self.n_head
            + self.n_in
            + self.n_rechannel
            + self.n_hyper_head
            + self.n_conv_extra
            + self.n_basis_alphas
        )

        self.trunk = nn.Sequential(
            nn.Linear(cfg.emb_dim, cfg.film_hidden_dim),
            nn.LayerNorm(cfg.film_hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.film_hidden_dim, cfg.film_hidden_dim),
            nn.LayerNorm(cfg.film_hidden_dim),
            nn.SiLU(),
        )
        self.out_proj = nn.Linear(cfg.film_hidden_dim, total_out)
        # Zero-init main FiLM + hyper-head projection -> exact identity at step 0
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Optional LoRA-factored per-layer 1x1 conv weight deltas: delta_W_i = scale * (U_i @ V_i)
        r = int(cfg.hyper_1x1_rank)
        self.hyper_rank = r
        if r > 0:
            self.hyper_u = nn.Linear(cfg.film_hidden_dim, n * c * r)
            self.hyper_v = nn.Linear(cfg.film_hidden_dim, n * r * c)
            # LoRA init: small non-zero U, exact zero V -> delta_W = 0 at step 0 with non-zero grad!
            nn.init.normal_(self.hyper_u.weight, std=0.05)
            nn.init.zeros_(self.hyper_u.bias)
            nn.init.zeros_(self.hyper_v.weight)
            nn.init.zeros_(self.hyper_v.bias)
        else:
            self.hyper_u = None
            self.hyper_v = None

        # Optional LoRA-factored per-layer dilated temporal conv_w deltas:
        # delta_W_i = scale * tanh((U_i @ V_i) / sqrt(r)), U_i:(C, r), V_i:(r, C*k_i)
        rc = self.conv_rank
        if rc > 0:
            self.conv_u = nn.Linear(cfg.film_hidden_dim, n * c * rc)
            self._conv_v_sizes = [rc * c * int(k) for k in cfg.kernel_sizes]
            self.conv_v = nn.Linear(cfg.film_hidden_dim, sum(self._conv_v_sizes))
            nn.init.normal_(self.conv_u.weight, std=0.05)
            nn.init.zeros_(self.conv_u.bias)
            nn.init.zeros_(self.conv_v.weight)
            nn.init.zeros_(self.conv_v.bias)
        else:
            self.conv_u = None
            self.conv_v = None
            self._conv_v_sizes = []

        # Optional full-rank CondConv / Basis-Bank per layer (zero extra audio-loop MACs!):
        # W_eff_i(z) = W_base_i + sum_{m=1}^{M} alpha_{i,m}(z) * B_{i,m}
        m = self.basis_k
        if m > 0:
            self.conv_bases = nn.ParameterList(
                [
                    nn.Parameter(torch.randn(m, c, c, int(k)) * (0.45 / math.sqrt(c * int(k) * m)))
                    for k in cfg.kernel_sizes
                ]
            )
            self.l1x1_bases = nn.Parameter(torch.randn(n, m, c, c) * (0.45 / math.sqrt(n * c * m)))
            self.head_bases = nn.Parameter(
                torch.randn(m, 1, c, cfg.head_kernel_size) * (0.45 / math.sqrt(c * cfg.head_kernel_size * m))
            )
        else:
            self.conv_bases = None
            self.l1x1_bases = None
            self.head_bases = None

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor | None]:
        """Convert `z: (B, emb_dim)` into structured FiLM & Hypernetwork parameter tensors."""
        h = self.trunk(z)
        raw = self.out_proj(h)
        b = z.shape[0]
        c = self.cfg.channels
        n = self.cfg.num_layers
        cursor = 0

        pre = raw[:, cursor : cursor + self.n_pre].view(b, n, 2, c)
        cursor += self.n_pre
        gamma_pre = pre[:, :, 0, :]  # (B, N, C)
        beta_pre = pre[:, :, 1, :]   # (B, N, C)
        if self.cfg.bounded_hyper:
            gamma_pre = 2.5 * torch.tanh(gamma_pre / 2.5)
            beta_pre = 2.0 * torch.tanh(beta_pre / 2.0)

        gamma_post = beta_post = None
        if self.n_post:
            post = raw[:, cursor : cursor + self.n_post].view(b, n, 2, c)
            cursor += self.n_post
            gamma_post = post[:, :, 0, :]
            beta_post = post[:, :, 1, :]
            if self.cfg.bounded_hyper:
                gamma_post = 2.0 * torch.tanh(gamma_post / 2.0)
                beta_post = 1.0 * torch.tanh(beta_post)

        gamma_head = beta_head = None
        if self.n_head:
            head = raw[:, cursor : cursor + self.n_head]
            cursor += self.n_head
            gamma_head = head[:, 0]  # (B,)
            beta_head = head[:, 1]   # (B,)

        gamma_in = None
        if self.n_in:
            gamma_in = raw[:, cursor]  # (B,)
            cursor += self.n_in

        delta_rechannel = None
        if self.n_rechannel:
            delta_rechannel = raw[:, cursor : cursor + self.n_rechannel]  # (B, C)
            cursor += self.n_rechannel
            if self.cfg.bounded_hyper:
                delta_rechannel = 1.0 * torch.tanh(delta_rechannel)

        delta_head_w = delta_head_b = None
        if self.n_hyper_head:
            hw_len = c * self.cfg.head_kernel_size
            delta_head_w = raw[:, cursor : cursor + hw_len].view(b, 1, c, self.cfg.head_kernel_size)
            cursor += hw_len
            delta_head_b = raw[:, cursor]  # (B,)
            cursor += 1
            if self.cfg.bounded_hyper:
                delta_head_w = float(self.cfg.hyper_head_cap) * torch.tanh(delta_head_w)
                delta_head_b = 0.50 * torch.tanh(delta_head_b)

        delta_conv_b = delta_mixin_w = None
        if self.n_conv_extra:
            extra = raw[:, cursor : cursor + self.n_conv_extra].view(b, n, 2, c)
            cursor += self.n_conv_extra
            delta_conv_b = extra[:, :, 0, :]
            delta_mixin_w = extra[:, :, 1, :]
            if self.cfg.bounded_hyper:
                delta_conv_b = 0.50 * torch.tanh(delta_conv_b)
                delta_mixin_w = 0.35 * torch.tanh(delta_mixin_w)

        alpha_conv = alpha_1x1 = alpha_head = None
        if self.basis_k > 0:
            m = self.basis_k
            ac_len = n * m
            alpha_conv = raw[:, cursor : cursor + ac_len].view(b, n, m)
            cursor += ac_len
            alpha_1x1 = raw[:, cursor : cursor + ac_len].view(b, n, m)
            cursor += ac_len
            alpha_head = raw[:, cursor : cursor + m]
            cursor += m
            if self.cfg.bounded_hyper:
                acap = float(getattr(self.cfg, "basis_alpha_cap", 2.0))
                alpha_conv = acap * torch.tanh(alpha_conv / acap)
                alpha_1x1 = acap * torch.tanh(alpha_1x1 / acap)
                alpha_head = acap * torch.tanh(alpha_head / acap)

        delta_1x1_w = None
        if self.hyper_u is not None and self.hyper_v is not None:
            r = self.hyper_rank
            u = self.hyper_u(h).view(b, n, c, r)
            v = self.hyper_v(h).view(b, n, r, c)
            if self.cfg.bounded_hyper:
                cap = float(self.cfg.hyper_1x1_cap)
                delta_1x1_w = (cap / math.sqrt(max(n, 1))) * torch.tanh(
                    torch.matmul(u, v) / math.sqrt(max(r, 1))
                )
            else:
                scale = 1.0 / math.sqrt(max(n * r, 1))
                delta_1x1_w = torch.matmul(u, v) * scale  # (B, N, C, C)

        delta_conv_w: list[torch.Tensor] | None = None
        if self.conv_u is not None and self.conv_v is not None:
            rc = self.conv_rank
            cu = self.conv_u(h).view(b, n, c, rc)
            cv_all = self.conv_v(h)
            cv_splits = torch.split(cv_all, self._conv_v_sizes, dim=-1)
            inv_sqrt_rc = 1.0 / math.sqrt(max(rc, 1))
            # conv_w sits BEFORE LeakyReLU (not summed directly onto residual), so bound directly
            # by hyper_conv_cap (e.g. ±0.65, matching real NAM A2 conv weight range!)
            conv_cap = float(self.cfg.hyper_conv_cap)
            delta_conv_w = []
            for i, (k_i, cv_i) in enumerate(zip(self.cfg.kernel_sizes, cv_splits)):
                v_mat = cv_i.view(b, rc, c * int(k_i))
                prod = torch.bmm(cu[:, i], v_mat) * inv_sqrt_rc  # (B, C, C*k)
                if self.cfg.bounded_hyper:
                    prod = conv_cap * torch.tanh(prod)
                else:
                    prod = prod / math.sqrt(max(n, 1))
                delta_conv_w.append(prod.view(b, c, c, int(k_i)))

        if self.conv_bases is not None and alpha_conv is not None:
            conv_cap = float(getattr(self.cfg, "basis_conv_cap", 0.85))
            basis_conv_w = []
            for i in range(n):
                dw = torch.einsum("bm,moik->boik", alpha_conv[:, i], self.conv_bases[i])
                if self.cfg.bounded_hyper:
                    dw = conv_cap * torch.tanh(dw / conv_cap)
                basis_conv_w.append(dw)
            if delta_conv_w is None:
                delta_conv_w = basis_conv_w
            else:
                delta_conv_w = [a + b_w for a, b_w in zip(delta_conv_w, basis_conv_w)]

        if self.l1x1_bases is not None and alpha_1x1 is not None:
            basis_1x1_w = torch.einsum("bnm,nmoc->bnoc", alpha_1x1, self.l1x1_bases)
            if self.cfg.bounded_hyper:
                c1_cap = float(getattr(self.cfg, "basis_1x1_cap", 0.85)) / math.sqrt(max(n, 1))
                basis_1x1_w = c1_cap * torch.tanh(basis_1x1_w / c1_cap)
            delta_1x1_w = basis_1x1_w if delta_1x1_w is None else (delta_1x1_w + basis_1x1_w)

        if self.head_bases is not None and alpha_head is not None:
            basis_head_w = torch.einsum("bm,mick->bick", alpha_head, self.head_bases)
            delta_head_w = basis_head_w if delta_head_w is None else (delta_head_w + basis_head_w)

        return {
            "gamma_pre": gamma_pre,
            "beta_pre": beta_pre,
            "gamma_post": gamma_post,
            "beta_post": beta_post,
            "gamma_head": gamma_head,
            "beta_head": beta_head,
            "gamma_in": gamma_in,
            "delta_rechannel": delta_rechannel,
            "delta_head_w": delta_head_w,
            "delta_head_b": delta_head_b,
            "delta_1x1_w": delta_1x1_w,
            "delta_conv_w": delta_conv_w,
            "delta_conv_b": delta_conv_b,
            "delta_mixin_w": delta_mixin_w,
            "alpha_conv": alpha_conv,
            "alpha_1x1": alpha_1x1,
        }


class FiLMA2WaveNet(nn.Module):
    """Universal NAM A2 WaveNet conditioned on an amp embedding `z` via FiLM."""

    def __init__(self, cfg: FiLMA2Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or FiLMA2Config()
        c = self.cfg.channels

        self.rechannel = nn.Conv1d(1, c, kernel_size=1, bias=False)
        self.convs = nn.ModuleList()
        self.input_mixins = nn.ModuleList()
        self.layer1x1s = nn.ModuleList()

        res_scale = 1.0 / math.sqrt(max(self.cfg.num_layers, 1))
        for k, d in zip(self.cfg.kernel_sizes, self.cfg.dilations):
            conv = nn.Conv1d(c, c, kernel_size=k, dilation=d, bias=True)
            mixin = nn.Conv1d(1, c, kernel_size=1, bias=False)
            l1x1 = nn.Conv1d(c, c, kernel_size=1, bias=True)
            # Zero biases & scale residual 1x1 weights by 1/sqrt(N) so 23 stacked
            # layers start near 0 dB ESR instead of blowing up output variance/DC.
            nn.init.zeros_(conv.bias)
            nn.init.zeros_(l1x1.bias)
            with torch.no_grad():
                l1x1.weight.mul_(res_scale)
            self.convs.append(conv)
            self.input_mixins.append(mixin)
            self.layer1x1s.append(l1x1)

        self.head = nn.Conv1d(c, 1, kernel_size=self.cfg.head_kernel_size, bias=True)
        nn.init.zeros_(self.head.bias)
        self.head_scale = nn.Parameter(torch.tensor(0.02, dtype=torch.float32))
        self.film_projector = FiLMProjector(self.cfg)

    @property
    def receptive_field(self) -> int:
        return self.cfg.receptive_field

    def compute_film(self, z: torch.Tensor) -> dict[str, torch.Tensor | None]:
        return self.film_projector(z)

    def forward_with_film(
        self,
        x: torch.Tensor,
        film: dict[str, torch.Tensor | None],
    ) -> torch.Tensor:
        """Process audio `x: (B, T)` or `(B, 1, T)` with precomputed FiLM parameters."""
        squeeze_out = False
        if x.ndim == 2:
            x = x.unsqueeze(1)
            squeeze_out = True

        # Optional per-amp input preamp drive: 1 multiply/sample, up to +34.7 dB boost
        if film.get("gamma_in") is not None:
            in_gain = torch.exp(torch.clamp(film["gamma_in"], -3.0, 4.0)).view(-1, 1, 1)
            x = x * in_gain

        if film.get("delta_rechannel") is not None:
            rw = (self.rechannel.weight.view(1, -1, 1) + film["delta_rechannel"].unsqueeze(-1)).to(x.dtype)
            h = x * rw
        else:
            h = self.rechannel(x)
        head_acc = torch.zeros_like(h)

        gamma_pre = film["gamma_pre"]
        beta_pre = film["beta_pre"]
        gamma_post = film["gamma_post"]
        beta_post = film["beta_post"]
        delta_1x1_w = film.get("delta_1x1_w")
        delta_head_w = film.get("delta_head_w")
        delta_head_b = film.get("delta_head_b")
        delta_conv_w = film.get("delta_conv_w")
        delta_conv_b = film.get("delta_conv_b")
        delta_mixin_w = film.get("delta_mixin_w")

        for i, (conv, mixin, l1x1, k, d) in enumerate(
            zip(
                self.convs,
                self.input_mixins,
                self.layer1x1s,
                self.cfg.kernel_sizes,
                self.cfg.dilations,
            )
        ):
            pad_left = (k - 1) * d
            h_pad = F.pad(h, (pad_left, 0))
            if delta_conv_w is not None:
                # Zero-DSP-cost per-amp temporal dilated conv via grouped F.conv1d!
                b_sz, c_sz, t_pad = h_pad.shape
                w_eff = (conv.weight.unsqueeze(0) + delta_conv_w[i]).reshape(b_sz * c_sz, c_sz, k).to(h_pad.dtype)
                if delta_conv_b is not None:
                    b_eff = (conv.bias.unsqueeze(0) + delta_conv_b[:, i]).reshape(b_sz * c_sz).to(h_pad.dtype)
                else:
                    b_eff = conv.bias.repeat(b_sz).to(h_pad.dtype)
                u_conv = F.conv1d(
                    h_pad.reshape(1, b_sz * c_sz, t_pad), w_eff, b_eff, dilation=d, groups=b_sz
                ).view(b_sz, c_sz, -1)
                if delta_mixin_w is not None:
                    mw = (mixin.weight.view(1, c_sz, 1) + delta_mixin_w[:, i].unsqueeze(-1)).to(x.dtype)
                    u = u_conv + mw * x
                else:
                    u = u_conv + mixin(x)
            else:
                u = conv(h_pad) + mixin(x)

            # activation_pre_film: directly controls pre-nonlinearity gain & bias
            gp = gamma_pre[:, i, :].unsqueeze(-1)
            bp = beta_pre[:, i, :].unsqueeze(-1)
            u = (1.0 + gp) * u + bp

            z_act = F.leaky_relu(u, negative_slope=self.cfg.negative_slope)
            head_acc = head_acc + z_act

            if delta_1x1_w is not None:
                # Zero-DSP-cost per-amp 1x1 conv: W_eff(z) = W_base + delta_W(z)
                w_base = l1x1.weight.squeeze(-1).unsqueeze(0)  # (1, C, C)
                w_eff = (w_base + delta_1x1_w[:, i]).to(z_act.dtype)  # (B, C, C)
                res = torch.bmm(w_eff, z_act) + l1x1.bias.to(z_act.dtype).view(1, -1, 1)
            else:
                res = l1x1(z_act)

            if gamma_post is not None and beta_post is not None:
                gq = gamma_post[:, i, :].unsqueeze(-1)
                bq = beta_post[:, i, :].unsqueeze(-1)
                res = (1.0 + gq) * res + bq

            h = h + res

        head_in = F.pad(head_acc, (self.cfg.head_kernel_size - 1, 0))
        if delta_head_w is not None:
            # Zero-DSP-cost per-amp predicted head FIR filter via grouped Conv1d
            b_sz, c_sz, t_pad = head_in.shape
            w_eff = (self.head.weight.unsqueeze(0) + delta_head_w).view(b_sz, c_sz, self.cfg.head_kernel_size).to(head_in.dtype)
            b_eff = (self.head.bias + delta_head_b).view(b_sz).to(head_in.dtype) if delta_head_b is not None else self.head.bias.expand(b_sz).to(head_in.dtype)
            out = F.conv1d(head_in.reshape(1, b_sz * c_sz, t_pad), w_eff, b_eff, groups=b_sz).view(b_sz, 1, -1) * self.head_scale
        else:
            out = self.head(head_in) * self.head_scale
        if film["gamma_head"] is not None and film["beta_head"] is not None:
            # Clamp log-scale lightly for numerical stability on extreme embeddings
            gain = torch.exp(torch.clamp(film["gamma_head"], -3.0, 3.0)).view(-1, 1, 1)
            bias = film["beta_head"].view(-1, 1, 1)
            out = out * gain + bias

        return out.squeeze(1) if squeeze_out else out

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        film = self.compute_film(z)
        return self.forward_with_film(x, film)

    def count_audio_path_parameters(self) -> int:
        """Parameters executed per-sample in the real-time audio callback (excluding FiLM MLP)."""
        total = sum(p.numel() for p in self.parameters())
        film_params = sum(p.numel() for p in self.film_projector.parameters())
        return total - film_params
