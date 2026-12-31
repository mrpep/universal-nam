#!/usr/bin/env python3
"""All-Amps Stage 1 Auto-Decoder v6 (`allamps_autodec_d192_M64_H1024_v6`):

Directly resolves all 3 bottlenecks diagnosed in v5 (`-14.44 dB / 78.1% < -10 dB`) with
ZERO extra real-time audio-path CPU (keeps exact `ch=16`, `47,202` audio-path params!):
  1. Fixes CondConv Basis Rank Collapse (was `alpha_conv eff_rank = 9.6 / 48`!):
     - 2x wider FiLMProjector trunk (`H = 1024`), `M = 64` full-rank bases per layer, `emb_dim = 192`.
     - Symmetry-breaking orthogonal non-zero init on `out_proj` alpha rows + orthogonal basis init.
     - Lightweight VICReg-style `alpha_diversity_loss` (variance floor + off-diag covariance decorrelation)
       logged every 5 epochs as `aR` (mean `alpha_conv` effective rank out of 64).
  2. Unclips Layer 0 (was 37.9% saturated!) & Layer 22 (was 17.7% saturated!):
     - `basis_conv_cap = 3.50`, `basis_1x1_cap = 2.00`, `basis_alpha_cap = 4.0`, `hyper_head_cap = 0.80`.
  3. Fixes ±6-sample nonlinear high-gain group delay:
     - Widens `max_shift = 8` (was `4`) in shift-invariant ESR.
  4. Keeps all v5 wins:
     - Real-guitar loudness calibration (`t3k_all_calib_guitar_lag16.npz`, 3.8 dB raw spread!)
     - Full 63-chunk excitation mix (`v3_0_0.wav` probes + analytical probes + GuitarJam + studio guitar DI)
     - Outlier-immune medium-hard oversampling (`[-10.5 .. -1.5 dB]` bell band starting at Ep 25)
     - Smart `Z*` warm-init from 16D physical timbre + top-64 SVD manifold of v5!
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def _update_ema(ema_mod: nn.Module, mod: nn.Module, decay: float = 0.995) -> None:
    for pe, p in zip(ema_mod.parameters(), mod.parameters()):
        pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for be, b in zip(ema_mod.buffers(), mod.buffers()):
        be.copy_(b)


@torch.no_grad()
def _init_condconv_orthogonal(decoder: nn.Module) -> None:
    """Break symmetry of CondConv alphas & bases at step 0 so all M bases get distinct gradients!"""
    fp = decoder.film_projector
    m = fp.basis_k
    n = decoder.cfg.num_layers
    h = decoder.cfg.film_hidden_dim
    if m <= 0:
        return

    # 1. Orthogonalize bases across M for each layer (scaled small so step-0 output stays safe/near-identity!)
    for i, param in enumerate(fp.conv_bases):
        flat = param.view(m, -1)
        q = torch.empty_like(flat)
        nn.init.orthogonal_(q)
        scale = 0.25 / math.sqrt(max(param.shape[2] * param.shape[3], 1))
        param.copy_((q * scale).view_as(param))

    for i in range(n):
        flat = fp.l1x1_bases[i].view(m, -1)
        q = torch.empty_like(flat)
        nn.init.orthogonal_(q)
        scale = 0.20 / math.sqrt(max(n * fp.l1x1_bases.shape[2], 1))
        fp.l1x1_bases[i].copy_((q * scale).view_as(fp.l1x1_bases[i]))

    flat_h = fp.head_bases.view(m, -1)
    qh = torch.empty_like(flat_h)
    nn.init.orthogonal_(qh)
    fp.head_bases.copy_((qh * 0.15).view_as(fp.head_bases))

    # 2. Give out_proj's alpha rows small orthogonal non-zero weights (instead of all zeros!)
    off = (
        fp.n_pre + fp.n_post + fp.n_head + fp.n_in
        + fp.n_rechannel + fp.n_hyper_head + fp.n_conv_extra
    )
    for i in range(n):
        # alpha_conv[i]: (M, H)
        r0 = off + i * m
        q = torch.empty((m, h), device=fp.out_proj.weight.device, dtype=fp.out_proj.weight.dtype)
        nn.init.orthogonal_(q)
        fp.out_proj.weight[r0 : r0 + m].copy_(q * 0.08)

        # alpha_1x1[i]: (M, H)
        r1 = off + n * m + i * m
        q1 = torch.empty((m, h), device=fp.out_proj.weight.device, dtype=fp.out_proj.weight.dtype)
        nn.init.orthogonal_(q1)
        fp.out_proj.weight[r1 : r1 + m].copy_(q1 * 0.08)

    # alpha_head: (M, H)
    rh = off + 2 * n * m
    q2 = torch.empty((m, h), device=fp.out_proj.weight.device, dtype=fp.out_proj.weight.dtype)
    nn.init.orthogonal_(q2)
    fp.out_proj.weight[rh : rh + m].copy_(q2 * 0.08)


def alpha_diversity_loss(alpha: torch.Tensor, target_std: float = 0.35) -> torch.Tensor:
    """VICReg-style variance + off-diagonal covariance decorrelator on `alpha: (B, N, M)`.

    Prevents CondConv basis collapse (like v5's 9.6/48 rank) by keeping every basis active
    and encouraging uncorrelated basis mixing across amps!
    """
    b, n, m = alpha.shape
    if b < 4 or m < 2:
        return alpha.new_tensor(0.0)
    ac = alpha.float()
    ac = ac - ac.mean(dim=0, keepdim=True)
    std = torch.sqrt(ac.var(dim=0, unbiased=False) + 1e-4)  # (N, M)
    l_var = F.relu(target_std - std).mean()
    # Normalized correlation matrix per layer: (N, M, M)
    an = ac / (std.unsqueeze(0) + 1e-4)
    corr = torch.einsum("bnm,bnk->nmk", an, an) / float(b)
    eye = torch.eye(m, device=alpha.device, dtype=torch.float32).unsqueeze(0)
    off_diag = corr * (1.0 - eye)
    l_cov = off_diag.square().sum(dim=(1, 2)).mean() / float(m * (m - 1))
    return l_var + 1.5 * l_cov


def main() -> None:
    emb_dim = int(os.environ.get("NAM3_EMB_DIM", "192"))
    basis_k = int(os.environ.get("NAM3_BASIS_K", "64"))
    hidden_dim = int(os.environ.get("NAM3_HIDDEN", "1024"))
    basis_conv_cap = float(os.environ.get("NAM3_BASIS_CONV_CAP", "3.50"))
    basis_1x1_cap = float(os.environ.get("NAM3_BASIS_1X1_CAP", "2.00"))
    basis_alpha_cap = float(os.environ.get("NAM3_BASIS_ALPHA_CAP", "4.0"))
    epochs = int(os.environ.get("NAM3_EPOCHS", "220"))
    extra_hard = int(os.environ.get("NAM3_EXTRA_HARD", "512"))
    run_name = os.environ.get("NAM3_RUN_NAME", f"allamps_autodec_d{emb_dim}_M{basis_k}_H{hidden_dim}_v6")

    repo_dir = Path("/content/drive/MyDrive/nam3")
    data_dir = Path("/content/drive/MyDrive/nam3_data")
    guitar_di_dir = data_dir / "di_loops"
    v5_ckpt_path = data_dir / "runs" / "allamps_autodec_d128_M48_v2_guitar" / "best.pt"
    run_dir = data_dir / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    from nam3.models.film_a2_wavenet import FiLMA2Config, FiLMA2WaveNet
    from nam3.models.losses import (
        DifferentiableTimbreLoss,
        MultiResolutionSTFTLoss,
        dynamic_envelope_loss,
        esr_per_example,
        pre_emphasis,
        shift_invariant_esr_per_example,
    )
    from nam3.train.onthefly_teacher import A2_TEACHER_RF, OnTheFlyA2TeacherBank, run_packed_a2_teachers

    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    print(f"GPU: {torch.cuda.get_device_name(0)} | Run: {run_name}", flush=True)

    # 1. Full 63-chunk excitation mix (v3_0_0 probes + analytical probes + GuitarJam + studio guitar DI)
    di_cache = torch.load(data_dir / "di_pool_v3.pt", map_location="cpu", weights_only=False)
    di_train = list(di_cache["train"])
    di_val_orig = list(di_cache["val"])
    di_val = list(di_cache["val"])
    probe_eq = di_cache["probe_eq"]
    if guitar_di_dir.exists():
        n_g_tr, n_g_va = 0, 0
        for p in sorted(guitar_di_dir.glob("*.wav")):
            w, _ = sf.read(str(p), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=-1)
            w = np.ascontiguousarray(w, dtype=np.float32)
            if p.name.startswith(("02_", "08_")):
                di_val.append(w)
                n_g_va += 1
            else:
                di_train.extend([w, w, w])
                n_g_tr += 1
        print(f"[DI Pool] {len(di_train)} train chunks (+{n_g_tr}x3 studio guitar) | {len(di_val)} val chunks (+{n_g_va} held-out guitar)", flush=True)

    guitar_calib_path = data_dir / "t3k_all_calib_guitar_lag16.npz"
    assert guitar_calib_path.exists(), f"Missing {guitar_calib_path}"

    bank = OnTheFlyA2TeacherBank(
        teacher_pack_path=data_dir / "t3k_all_teachers_fp16.pt",
        di_train_wavs=di_train,
        di_val_wavs=di_val,
        probe_eq_wav=probe_eq,
        device=dev,
        val_tone_fraction=0.05,
        seed=42,
        target_rms_db=-14.0,
        target_lag=16,
        calib_cache_path=guitar_calib_path,
    )

    # Exact same 3,258 train / 171 held-out split as v4 & v5!
    v5_ck = torch.load(v5_ckpt_path, map_location="cpu", weights_only=False) if v5_ckpt_path.exists() else None
    assert v5_ck is not None and "amp_ids" in v5_ck, f"Expected v5 checkpoint at {v5_ckpt_path}"
    amp_ids = np.asarray(v5_ck["amp_ids"], dtype=np.int64)
    train_tones = list(v5_ck["train_tones"])
    val_tones = list(v5_ck["val_tones"])
    n_amps = len(amp_ids)
    print(f"[ALL-AMPS v6 Pool] train={n_amps} unique clean tones | held-out={len(val_tones)} unseen tones", flush=True)

    mrstft = MultiResolutionSTFTLoss().to(dev)
    timbre_loss = DifferentiableTimbreLoss().to(dev)
    dec_samples = 16_384
    rf = 6347
    max_shift = 8  # Widened from 4 -> 8 to cover ±6-sample nonlinear high-gain group delay!

    # Reuse exact v5 16D real-guitar timbre signatures if present
    timbre_cache = run_dir / "timbre_signatures_16d.pt"
    v5_timbre = v5_ckpt_path.parent / "timbre_signatures_16d.pt"
    di_ref = di_val[-1]
    need_ref = A2_TEACHER_RF + dec_samples + 256
    best_s0, best_r = 0, -1.0
    for s_cand in range(0, max(1, len(di_ref) - need_ref), 4800):
        r = float(np.sqrt(np.mean(di_ref[s_cand + A2_TEACHER_RF : s_cand + A2_TEACHER_RF + dec_samples] ** 2)))
        if r > best_r:
            best_r, best_s0 = r, s_cand
    x_common_t = torch.from_numpy(di_ref[best_s0 : best_s0 + need_ref].astype(np.float32)).to(dev)

    if timbre_cache.exists():
        timbre_norm = torch.load(timbre_cache, map_location="cpu", weights_only=False)
    elif v5_timbre.exists():
        timbre_norm = torch.load(v5_timbre, map_location="cpu", weights_only=False)
        torch.save(timbre_norm, timbre_cache)
        print(f"[Timbre] Copied cached 16D timbre signatures from {v5_timbre.name}", flush=True)
    else:
        raise FileNotFoundError(f"Expected {v5_timbre}")

    dec_cfg = FiLMA2Config(
        channels=16,
        emb_dim=emb_dim,
        film_hidden_dim=hidden_dim,
        use_layer1x1_post_film=True,
        use_head_film=True,
        use_input_gain_film=True,
        use_rechannel_film=True,
        use_hyper_head=True,
        hyper_1x1_rank=0,
        hyper_conv_rank=0,
        hyper_basis_k=basis_k,
        hyper_head_cap=0.80,
        basis_conv_cap=basis_conv_cap,
        basis_1x1_cap=basis_1x1_cap,
        basis_alpha_cap=basis_alpha_cap,
        bounded_hyper=True,
    )
    decoder = FiLMA2WaveNet(dec_cfg).to(dev)
    _init_condconv_orthogonal(decoder)
    ema_decoder = copy.deepcopy(decoder).eval()

    z_table = nn.Embedding(n_amps, emb_dim).to(dev)
    with torch.no_grad():
        # Smart smooth Z* init: dims 0..15 = physical 16D timbre, dims 16..79 = top-64 SVD of v5 Z*, rest fresh!
        z_table.weight.normal_(0.0, 0.12)
        z_table.weight[:, :16].copy_(timbre_norm.to(dev) * 0.5)
        z5 = v5_ck["z_table"]["weight"].float()
        z5c = z5 - z5.mean(0, keepdim=True)
        u5, s5, _ = torch.linalg.svd(z5c, full_matrices=False)
        # Standardized top-64 principal coordinates of v5's converged amp manifold
        z5_pc = u5[:, :64] * math.sqrt(n_amps)
        z_table.weight[:, 16:80].copy_(z5_pc.to(dev) * 0.25)
    del v5_ck

    total_p = sum(p.numel() for p in decoder.parameters())
    print(
        f"CondConv-{basis_k} v6 (emb={emb_dim}, H={hidden_dim}, caps={basis_conv_cap}/{basis_1x1_cap}/a{basis_alpha_cap}, max_sh={max_shift}) | "
        f"audio_params={decoder.count_audio_path_parameters():,} | decoder_params={total_p:,} ({total_p*4/1e6:.1f} MB)",
        flush=True,
    )

    batch_size = 32
    opt = torch.optim.AdamW(
        [
            {"params": list(z_table.parameters()), "lr": 5.0e-3, "weight_decay": 0.0},
            {"params": [p for n, p in decoder.named_parameters() if not n.startswith("film_projector.")], "lr": 3.5e-4, "weight_decay": 1e-5},
            {"params": list(decoder.film_projector.parameters()), "lr": 3.5e-4, "weight_decay": 1e-5},
        ]
    )

    def lr_lam(ep: int) -> float:
        if ep < 10:
            return 0.15 + 0.85 * (ep + 1) / 10.0
        prog = (ep - 10) / max(epochs - 10, 1)
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lam)

    start_epoch = 1
    best_sh = 1e9
    amp_esr_ema = np.full(n_amps, -6.0, dtype=np.float32)
    latest_ckpt = run_dir / "latest.pt"
    best_ckpt = run_dir / "best.pt"
    metrics_path = run_dir / "metrics.jsonl"

    if latest_ckpt.exists():
        ck = torch.load(latest_ckpt, map_location=dev, weights_only=False)
        raw_ok = all(bool(torch.isfinite(v).all()) for v in ck.get("raw_decoder", ck["decoder"]).values())
        if raw_ok:
            decoder.load_state_dict(ck.get("raw_decoder", ck["decoder"]))
            ema_decoder.load_state_dict(ck.get("ema_decoder", ck["decoder"]))
            z_table.load_state_dict(ck["z_table"])
            if "opt" in ck and "sched" in ck:
                opt.load_state_dict(ck["opt"])
                sched.load_state_dict(ck["sched"])
            else:
                for _ in range(int(ck["epoch"])):
                    sched.step()
            if "amp_esr_ema" in ck:
                amp_esr_ema = np.asarray(ck["amp_esr_ema"], dtype=np.float32)
            start_epoch = int(ck["epoch"]) + 1
            best_sh = float(ck.get("best_sh_db", 1e9))
            print(f"[Resume] Resumed {run_name} at epoch {start_epoch} (best_sh={best_sh:+.2f} dB)", flush=True)
        elif best_ckpt.exists():
            ckb = torch.load(best_ckpt, map_location=dev, weights_only=False)
            decoder.load_state_dict(ckb["decoder"])
            ema_decoder.load_state_dict(ckb["decoder"])
            z_table.load_state_dict(ckb["z_table"])
            start_epoch = int(ckb["epoch"]) + 1
            best_sh = float(ckb.get("best_sh_db", 1e9))
            for _ in range(start_epoch - 1):
                sched.step()
            print(f"[Resume-Rollback] Rolled back cleanly to {best_ckpt} at ep {start_epoch}", flush=True)

    @torch.no_grad()
    def render_batch(local_ids: np.ndarray, rng: np.random.Generator, di_pool: list[np.ndarray]):
        aids = amp_ids[local_ids]
        pad = A2_TEACHER_RF
        tail = 256
        need = pad + dec_samples + tail
        x_strip = np.zeros((len(local_ids), need), dtype=np.float32)
        for i in range(len(local_ids)):
            best_c, best_r = None, -1.0
            for _ in range(6):
                di = di_pool[int(rng.integers(0, len(di_pool)))]
                s0 = int(rng.integers(0, max(1, len(di) - need)))
                c = di[s0 : s0 + need] if len(di) >= need else np.pad(di, (0, need - len(di)))
                r = float(np.sqrt(np.mean(c[pad : pad + dec_samples] ** 2) + 1e-12))
                if r > best_r:
                    best_r, best_c = r, c
                if r >= 0.025:
                    break
            x_strip[i] = best_c

        w_b = bank.weights_fp16[torch.from_numpy(aids).to(dev)]
        x_t = torch.from_numpy(x_strip).to(dev)
        y_strip = run_packed_a2_teachers(w_b, x_t, use_fp16=True)
        bad = ~torch.isfinite(y_strip).all(dim=1)
        if bool(bad.any()):
            bi = torch.nonzero(bad, as_tuple=False).squeeze(-1)
            y_strip[bi] = run_packed_a2_teachers(w_b[bi], x_t[bi], use_fp16=False)
        y_strip = torch.nan_to_num(y_strip, nan=0.0, posinf=4.0, neginf=-4.0)

        scales = bank.calib.rms_scales[aids] * bank.calib.polarities[aids]
        lags = bank.calib.lags[aids]
        y_out = torch.empty((len(local_ids), dec_samples), dtype=torch.float32, device=dev)
        for i in range(len(local_ids)):
            sh = int(lags[i]) - 16
            src = pad + sh
            y_out[i] = (y_strip[i, src : src + dec_samples] * float(scales[i])).clamp(-4.0, 4.0)
        return torch.from_numpy(local_ids).to(dev), x_t[:, pad : pad + dec_samples], y_out

    rng_v = np.random.default_rng(9001)
    eval_lids = np.linspace(0, n_amps - 1, 192, dtype=np.int64)
    val_batches = []
    for k in range(0, len(eval_lids), 32):
        ids_k, xin_k, yout_k = render_batch(eval_lids[k : k + 32], rng_v, di_val)
        val_batches.append((ids_k.cpu(), xin_k.cpu(), yout_k.cpu()))
    rng_vo = np.random.default_rng(9001)
    val_batches_orig = []
    for k in range(0, len(eval_lids), 32):
        ids_k, xin_k, yout_k = render_batch(eval_lids[k : k + 32], rng_vo, di_val_orig)
        val_batches_orig.append((ids_k.cpu(), xin_k.cpu(), yout_k.cpu()))
    x_smooth_ref = x_common_t[A2_TEACHER_RF : A2_TEACHER_RF + dec_samples].unsqueeze(0)

    @torch.no_grad()
    def evaluate(eval_dec: nn.Module, show_worst: bool = False):
        eval_dec.eval()
        raw_all, sh_all, stfts, fh_l, ft_l, per_amp = [], [], [], [], [], []
        for ids_c, xin_c, yout_c in val_batches:
            z = z_table(ids_c.to(dev))
            yh = eval_dec(xin_c.to(dev), z)[:, rf:].float()
            yt = yout_c.to(dev)[:, rf:].float()
            e_r = esr_per_example(yh, yt).cpu().numpy()
            e_s, _ = shift_invariant_esr_per_example(yh, yt, max_shift=max_shift)
            r_db = 10.0 * np.log10(np.maximum(e_r, 1e-12))
            s_db = 10.0 * np.log10(np.maximum(e_s.cpu().numpy(), 1e-12))
            raw_all.extend(r_db)
            sh_all.extend(s_db)
            stfts.append(float(mrstft(yh, yt).item()))
            fh_l.append(timbre_loss.extract(yh).cpu())
            ft_l.append(timbre_loss.extract(yt).cpu())
            if show_worst:
                for j, lid in enumerate(ids_c.numpy()):
                    aid = int(amp_ids[lid])
                    per_amp.append((float(s_db[j]), float(r_db[j]), int(bank.calib.lags[aid]), bank.titles[aid][:24]))

        sa, ra = np.asarray(sh_all), np.asarray(raw_all)
        fh, ft = torch.cat(fh_l, 0), torch.cat(ft_l, 0)
        std_r = float((fh.std(0) / (ft.std(0) + 1e-5)).mean().item())
        pair_r = float((torch.cdist(fh, fh).mean() / (torch.cdist(ft, ft).mean() + 1e-5)).item())

        # Z* effective rank AND CondConv alpha_conv effective rank (verifies basis collapse is fixed!)
        Z = z_table.weight.detach()
        zc = Z - Z.mean(0, keepdim=True)
        _, sv, _ = torch.linalg.svd(zc[:512], full_matrices=False)
        z_rank = float(((sv.sum() ** 2) / (sv.square().sum() + 1e-12)).item())

        film_sub = eval_dec.compute_film(Z[:512])
        ac = film_sub["alpha_conv"].float()  # (512, N, M)
        a_ranks = []
        for i in range(ac.shape[1]):
            ai = ac[:, i] - ac[:, i].mean(0, keepdim=True)
            sv_a = torch.linalg.svdvals(ai)
            a_ranks.append(float(((sv_a.sum() ** 2) / (sv_a.square().sum() + 1e-12)).item()))
        alpha_rank = float(np.mean(a_ranks))

        # 64-pair nearest-neighbor midpoint smoothness
        Z_sub = Z[eval_lids]
        dmat = torch.cdist(Z_sub, Z_sub)
        dmat.fill_diagonal_(1e9)
        nn_idx = torch.argmin(dmat, dim=1)
        z_a, z_b = Z_sub[:64], Z_sub[nn_idx[:64]]
        z_mid = 0.5 * (z_a + z_b)
        x_rep = x_smooth_ref.expand(64, -1)
        ya = eval_dec(x_rep, z_a)[:, rf:].float()
        yb = eval_dec(x_rep, z_b)[:, rf:].float()
        ym = eval_dec(x_rep, z_mid)[:, rf:].float()

        ra_r = torch.sqrt(ya.square().mean(-1) + 1e-8)
        rb_r = torch.sqrt(yb.square().mean(-1) + 1e-8)
        rm_r = torch.sqrt(ym.square().mean(-1) + 1e-8)
        rms_hi = torch.maximum(ra_r, rb_r)
        rms_lo = torch.minimum(ra_r, rb_r)
        ov = torch.where(
            rm_r > rms_hi,
            20.0 * torch.log10(rm_r / (rms_hi + 1e-8)),
            torch.where(rm_r < rms_lo, 20.0 * torch.log10(rms_lo / (rm_r + 1e-8)), torch.zeros_like(rm_r)),
        )
        fa, fb, fm = timbre_loss.extract(ya), timbre_loss.extract(yb), timbre_loss.extract(ym)
        nonlin = float((torch.norm(fm - 0.5 * (fa + fb), dim=-1) / (torch.norm(fa - fb, dim=-1) + 0.5)).mean().item())

        # Apples-to-apples V1 DI pool (using max_shift=4 for exact historical comparability!)
        sh_orig = []
        for ids_c, xin_c, yout_c in val_batches_orig:
            z = z_table(ids_c.to(dev))
            yh = eval_dec(xin_c.to(dev), z)[:, rf:].float()
            yt = yout_c.to(dev)[:, rf:].float()
            e_s, _ = shift_invariant_esr_per_example(yh, yt, max_shift=4)
            sh_orig.extend(10.0 * np.log10(np.maximum(e_s.cpu().numpy(), 1e-12)))
        so = np.asarray(sh_orig)

        out = {
            "sh_med": float(np.median(sa)),
            "sh_med_orig": float(np.median(so)),
            "pct_lt_10db_orig": float(100.0 * np.mean(so < -10.0)),
            "raw_med": float(np.median(ra)),
            "sh_p10": float(np.percentile(sa, 10)),
            "sh_p90": float(np.percentile(sa, 90)),
            "sh_max": float(np.max(sa)),
            "pct_lt_10db": float(100.0 * np.mean(sa < -10.0)),
            "pct_lt_6db": float(100.0 * np.mean(sa < -6.0)),
            "stft": float(np.mean(stfts)),
            "std_r": std_r,
            "pair_r": pair_r,
            "z_rank": z_rank,
            "alpha_rank": alpha_rank,
            "rms_jump_mean": float(ov.mean().item()),
            "rms_jump_max": float(ov.max().item()),
            "nonlin": nonlin,
        }
        if show_worst:
            per_amp.sort(key=lambda r: r[0], reverse=True)
            out["worst5"] = per_amp[:5]
        return out

    rng = np.random.default_rng(6000 + start_epoch)
    jitter_std = 0.02
    z_align_w = 0.08

    for ep in range(start_epoch, epochs + 1):
        t0 = time.time()
        decoder.train()

        base_perm = rng.permutation(n_amps)
        # Start outlier-immune medium-hard oversampling at Ep 25 once base manifold is established!
        if ep >= 25 and extra_hard > 0:
            in_band = (amp_esr_ema >= -10.5) & (amp_esr_ema <= -1.5)
            weights = np.where(in_band, np.exp(-0.5 * ((amp_esr_ema + 6.0) / 3.0) ** 2), 0.02)
            probs = weights / weights.sum()
            hard_draws = rng.choice(n_amps, size=extra_hard, replace=True, p=probs).astype(np.int64)
            epoch_order = np.concatenate([base_perm, hard_draws], axis=0)
            rng.shuffle(epoch_order)
        else:
            epoch_order = base_perm

        esr_s, stft_s, nv = 0.0, 0.0, 0
        for b0 in range(0, len(epoch_order), batch_size):
            lids_np = epoch_order[b0 : b0 + batch_size]
            if len(lids_np) < 8:
                continue
            lids, xin, yout = render_batch(lids_np, rng, di_train)
            opt.zero_grad(set_to_none=True)
            z = z_table(lids)
            z_in = z + jitter_std * torch.randn_like(z)
            film = decoder.compute_film(z_in)
            yh = decoder.forward_with_film(xin, film)[:, rf:]
            yt = yout[:, rf:]

            l_sh, _ = shift_invariant_esr_per_example(yh, yt, max_shift=max_shift)
            l_pre, _ = shift_invariant_esr_per_example(pre_emphasis(yh), pre_emphasis(yt), max_shift=max_shift)
            l_ex = esr_per_example(yh, yt)
            l_esr_lin = (0.85 * l_sh + 0.15 * l_ex).clamp(max=2.0)
            l_pre_lin = l_pre.clamp(max=2.0)

            sh_db_b = 10.0 * np.log10(np.maximum(l_sh.detach().cpu().numpy(), 1e-12))
            for loc_i, val_db in zip(lids_np, sh_db_b):
                amp_esr_ema[loc_i] = 0.65 * amp_esr_ema[loc_i] + 0.35 * float(np.clip(val_db, -30.0, 6.0))

            k_hard = min(4, len(lids_np))
            l_hard = torch.topk(l_esr_lin.clamp(max=0.9), k=k_hard).values.mean()
            l_wave = (
                0.35 * l_esr_lin.mean()
                + 0.45 * l_pre_lin.mean()
                + 0.12 * l_hard
                + 0.26 * torch.log(l_esr_lin + 3e-4).mean()
                + 0.26 * torch.log(l_pre_lin + 3e-4).mean()
            )
            l_st = mrstft(yh, yt).clamp(max=10.0)
            l_env = dynamic_envelope_loss(yh, yt).clamp(max=5.0)
            l_ta, l_ts, l_tp = timbre_loss(yh, yt)
            l_tim = (0.35 * l_ta + 0.45 * l_ts + 0.20 * l_tp).clamp(max=10.0)

            # Anti-collapse basis diversity regularizer (keeps all 64 CondConv bases alive & orthogonal!)
            l_div = 0.5 * (
                alpha_diversity_loss(film["alpha_conv"], target_std=0.35)
                + alpha_diversity_loss(film["alpha_1x1"], target_std=0.35)
            )

            ft_b = timbre_norm[lids_np].to(dev)
            dz = torch.cdist(z, z) / math.sqrt(emb_dim)
            df = torch.cdist(ft_b, ft_b) / 4.0
            l_zalign = F.l1_loss(dz, df)

            loss = (
                l_wave
                + 0.26 * l_st
                + 0.14 * l_env
                + 0.18 * l_tim
                + z_align_w * l_zalign
                + 0.03 * l_div
                + 0.002 * z.square().mean()
            )
            if not torch.isfinite(loss):
                continue
            loss.backward()
            gn = nn.utils.clip_grad_norm_(list(decoder.parameters()) + list(z_table.parameters()), 0.8)
            if torch.isfinite(gn):
                opt.step()
                _update_ema(ema_decoder, decoder, decay=0.995)
                esr_s += float(l_sh.clamp(max=2.0).mean().item())
                stft_s += float(l_st.item())
                nv += 1

        n_total_b = max(1, (len(epoch_order) + batch_size - 1) // batch_size)
        if nv < int(0.75 * n_total_b):
            print(f"[Safeguard Ep {ep}] Only {nv}/{n_total_b} finite batches -> rolling back to EMA & damping LR x0.7!", flush=True)
            decoder.load_state_dict(ema_decoder.state_dict())
            for pg in opt.param_groups:
                pg["lr"] *= 0.7
            continue

        sched.step()
        dt = time.time() - t0
        tr_db = 10.0 * math.log10(max(esr_s / max(nv, 1), 1e-12))

        do_eval = (ep <= 5 or ep % 5 == 0 or ep == epochs)
        if do_eval:
            m = evaluate(ema_decoder, show_worst=(ep in (10, 25, 50, 100, 150, 200, 220)))
            improved = m["sh_med"] < best_sh
            if improved:
                best_sh = m["sh_med"]
            row = dict(epoch=ep, sec=round(dt, 1), tr_shesr_db=round(tr_db, 3), tr_stft=round(stft_s / max(nv, 1), 3), **m)
            with metrics_path.open("a") as f:
                f.write(json.dumps({k: v for k, v in row.items() if k != "worst5"}) + "\n")

            payload = {
                "epoch": ep,
                "decoder": ema_decoder.state_dict(),
                "raw_decoder": decoder.state_dict(),
                "ema_decoder": ema_decoder.state_dict(),
                "z_table": z_table.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "amp_esr_ema": amp_esr_ema,
                "amp_ids": amp_ids,
                "train_tones": train_tones,
                "val_tones": val_tones,
                "decoder_cfg": dec_cfg.__dict__,
                "best_sh_db": best_sh,
                "metrics": {k: v for k, v in row.items() if k != "worst5"},
            }
            torch.save(payload, latest_ckpt)
            if improved:
                best_payload = {k: v for k, v in payload.items() if k not in ("opt", "sched")}
                torch.save(best_payload, best_ckpt)

            star = " *BEST*" if improved else ""
            print(
                f"V6 Ep {ep:03d}/{epochs} ({dt:4.1f}s) | tr={tr_db:+6.2f}dB stft={stft_s/max(nv,1):.2f} | "
                f"VAL192 shESR={m['sh_med']:+6.2f}dB (orig={m['sh_med_orig']:+6.2f}dB/{m['pct_lt_10db_orig']:4.1f}%, raw={m['raw_med']:+6.2f}, p10={m['sh_p10']:+.1f}, p90={m['sh_p90']:+.1f}) "
                f"<-10dB:{m['pct_lt_10db']:4.1f}% <-6dB:{m['pct_lt_6db']:4.1f}% | stft={m['stft']:.2f} "
                f"stdR={m['std_r']:.2f}x zR={m['z_rank']:4.1f} aR={m['alpha_rank']:4.1f}/{basis_k} | SMOOTH jmp={m['rms_jump_mean']:.2f}/{m['rms_jump_max']:.2f}dB{star}",
                flush=True,
            )
            if "worst5" in m:
                w5 = " | ".join(f"{r[3][:16]}:{r[0]:+.1f}dB(lag={r[2]})" for r in m["worst5"])
                print(f"    WORST5: {w5}", flush=True)
        elif ep % 2 == 0:
            print(f"V6 Ep {ep:03d}/{epochs} ({dt:4.1f}s) | tr={tr_db:+6.2f}dB stft={stft_s/max(nv,1):.2f}", flush=True)

    print(f"\nALL-AMPS V6 STAGE 1 DONE ({run_name})! Best VAL192 shESR = {best_sh:+.2f} dB -> {best_ckpt}", flush=True)


if __name__ == "__main__":
    main()
