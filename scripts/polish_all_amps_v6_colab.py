#!/usr/bin/env python3
"""All-Amps Stage 1b Polish for v6 (`allamps_autodec_d192_M64_H1024_v6`):

Warm-starts directly from `v6/best.pt` (Ep 220: -13.42 dB guitar / 81.2% < -10 dB / STFT 0.74)
with a gentle low-LR cosine schedule and automatic early stopping (patience = 35 epochs = 7 evals
without a new best VAL192 shESR or MR-STFT) so it keeps improving until true plateau!
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def _update_ema(ema_mod: nn.Module, mod: nn.Module, decay: float = 0.996) -> None:
    for pe, p in zip(ema_mod.parameters(), mod.parameters()):
        pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for be, b in zip(ema_mod.buffers(), mod.buffers()):
        be.copy_(b)


def alpha_diversity_loss(alpha: torch.Tensor, target_std: float = 0.35) -> torch.Tensor:
    b, n, m = alpha.shape
    if b < 4 or m < 2:
        return alpha.new_tensor(0.0)
    ac = alpha.float()
    ac = ac - ac.mean(dim=0, keepdim=True)
    std = torch.sqrt(ac.var(dim=0, unbiased=False) + 1e-4)
    l_var = F.relu(target_std - std).mean()
    an = ac / (std.unsqueeze(0) + 1e-4)
    corr = torch.einsum("bnm,bnk->nmk", an, an) / float(b)
    eye = torch.eye(m, device=alpha.device, dtype=torch.float32).unsqueeze(0)
    off_diag = corr * (1.0 - eye)
    l_cov = off_diag.square().sum(dim=(1, 2)).mean() / float(m * (m - 1))
    return l_var + 1.5 * l_cov


def main() -> None:
    run_name = os.environ.get("NAM3_RUN_NAME", "allamps_autodec_d192_M64_H1024_v6")
    max_extra_epochs = int(os.environ.get("NAM3_POLISH_EPOCHS", "220"))
    patience_evals = int(os.environ.get("NAM3_PATIENCE_EVALS", "7"))  # 7 * 5 = 35 epochs without improvement
    extra_hard = int(os.environ.get("NAM3_EXTRA_HARD", "512"))

    repo_dir = Path("/content/drive/MyDrive/nam3")
    data_dir = Path("/content/drive/MyDrive/nam3_data")
    guitar_di_dir = data_dir / "di_loops"
    run_dir = data_dir / "runs" / run_name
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
    print(f"GPU: {torch.cuda.get_device_name(0)} | Stage-1b Polish: {run_name} (patience={patience_evals*5} ep)", flush=True)

    # Backup Ep-220 best.pt once so we always preserve the original milestone
    best_ckpt = run_dir / "best.pt"
    latest_ckpt = run_dir / "latest.pt"
    polish_latest = run_dir / "polish_latest.pt"
    backup_220 = run_dir / "best_ep220_backup.pt"
    if best_ckpt.exists() and not backup_220.exists():
        shutil.copy2(best_ckpt, backup_220)
        print(f"[Backup] Saved {backup_220.name}", flush=True)

    # Load exact DI pool & calibration cache
    di_cache = torch.load(data_dir / "di_pool_v3.pt", map_location="cpu", weights_only=False)
    di_train = list(di_cache["train"])
    di_val_orig = list(di_cache["val"])
    di_val = list(di_cache["val"])
    probe_eq = di_cache["probe_eq"]
    if guitar_di_dir.exists():
        for p in sorted(guitar_di_dir.glob("*.wav")):
            w, _ = sf.read(str(p), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=-1)
            w = np.ascontiguousarray(w, dtype=np.float32)
            if p.name.startswith(("02_", "08_")):
                di_val.append(w)
            else:
                di_train.extend([w, w, w])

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
        calib_cache_path=data_dir / "t3k_all_calib_guitar_lag16.npz",
    )

    # Resume from polish_latest.pt only if it's from our gentle LR<=6e-5 run, else warm-start fresh from best.pt!
    src_path = best_ckpt
    if polish_latest.exists():
        _probe = torch.load(polish_latest, map_location="cpu", weights_only=False)
        _saved_lr = float(_probe.get("opt", {}).get("param_groups", [{}])[-1].get("initial_lr", 1.0))
        if _saved_lr <= 6.0e-5:
            src_path = polish_latest
        else:
            print(f"[Polish-Reset] Ignoring stale high-LR {polish_latest.name} (init_lr={_saved_lr:.1e}), starting fresh from {best_ckpt.name}!", flush=True)
            polish_latest.unlink(missing_ok=True)
    ck = torch.load(src_path, map_location=dev, weights_only=False)
    dec_cfg = FiLMA2Config(**ck["decoder_cfg"])
    emb_dim = int(dec_cfg.emb_dim)
    basis_k = int(dec_cfg.hyper_basis_k)
    amp_ids = np.asarray(ck["amp_ids"], dtype=np.int64)
    train_tones = list(ck["train_tones"])
    val_tones = list(ck["val_tones"])
    n_amps = len(amp_ids)

    decoder = FiLMA2WaveNet(dec_cfg).to(dev)
    ema_decoder = FiLMA2WaveNet(dec_cfg).to(dev)
    z_table = nn.Embedding(n_amps, emb_dim).to(dev)

    decoder.load_state_dict(ck.get("raw_decoder", ck["decoder"]))
    ema_decoder.load_state_dict(ck.get("ema_decoder", ck["decoder"]))
    ema_decoder.eval()
    z_table.load_state_dict(ck["z_table"])

    amp_esr_ema = np.asarray(ck.get("amp_esr_ema", np.full(n_amps, -10.0, dtype=np.float32)), dtype=np.float32)
    base_ep = int(ck["epoch"])
    best_sh = float(ck.get("best_sh_db", ck.get("metrics", {}).get("sh_med", -13.42)))
    best_stft = float(ck.get("best_stft", ck.get("metrics", {}).get("stft", 0.74)))
    no_improve = int(ck.get("no_improve", 0))
    polish_start_step = int(ck.get("polish_step", 0))

    opt = torch.optim.AdamW(
        [
            {"params": list(z_table.parameters()), "lr": 5.0e-4, "weight_decay": 0.0},
            {"params": [p for n, p in decoder.named_parameters() if not n.startswith("film_projector.")], "lr": 4.0e-5, "weight_decay": 1e-5},
            {"params": list(decoder.film_projector.parameters()), "lr": 4.0e-5, "weight_decay": 1e-5},
        ]
    )

    def lr_lam(step: int) -> float:
        if step < 5:
            return 0.15 + 0.85 * (step + 1) / 5.0
        prog = min(1.0, (step - 5) / max(max_extra_epochs - 5, 1))
        return 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lam)
    if src_path == polish_latest and "opt" in ck and "sched" in ck:
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        print(f"[Polish-Resume] Resumed from {src_path.name} at ep {base_ep+1} (best_sh={best_sh:+.2f} dB, best_stft={best_stft:.3f}, no_imp={no_improve}/{patience_evals})", flush=True)
    else:
        print(f"[Polish-Start] Warm-started from {src_path.name} (ep {base_ep}, best_sh={best_sh:+.2f} dB, best_stft={best_stft:.3f})", flush=True)

    mrstft = MultiResolutionSTFTLoss().to(dev)
    timbre_loss = DifferentiableTimbreLoss().to(dev)
    timbre_norm = torch.load(run_dir / "timbre_signatures_16d.pt", map_location="cpu", weights_only=False)
    dec_samples = 16_384
    rf = 6347
    max_shift = 8
    batch_size = 32
    metrics_path = run_dir / "metrics.jsonl"

    di_ref = di_val[-1]
    need_ref = A2_TEACHER_RF + dec_samples + 256
    best_s0, best_r = 0, -1.0
    for s_cand in range(0, max(1, len(di_ref) - need_ref), 4800):
        r = float(np.sqrt(np.mean(di_ref[s_cand + A2_TEACHER_RF : s_cand + A2_TEACHER_RF + dec_samples] ** 2)))
        if r > best_r:
            best_r, best_s0 = r, s_cand
    x_smooth_ref = torch.from_numpy(di_ref[best_s0 + A2_TEACHER_RF : best_s0 + A2_TEACHER_RF + dec_samples].astype(np.float32)).to(dev).unsqueeze(0)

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

    # Exact same VAL192 deterministic split as v6!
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

    @torch.no_grad()
    def evaluate(eval_dec: nn.Module):
        eval_dec.eval()
        raw_all, sh_all, stfts, fh_l, ft_l = [], [], [], [], []
        for ids_c, xin_c, yout_c in val_batches:
            z = z_table(ids_c.to(dev))
            yh = eval_dec(xin_c.to(dev), z)[:, rf:].float()
            yt = yout_c.to(dev)[:, rf:].float()
            e_r = esr_per_example(yh, yt).cpu().numpy()
            e_s, _ = shift_invariant_esr_per_example(yh, yt, max_shift=max_shift)
            raw_all.extend(10.0 * np.log10(np.maximum(e_r, 1e-12)))
            sh_all.extend(10.0 * np.log10(np.maximum(e_s.cpu().numpy(), 1e-12)))
            stfts.append(float(mrstft(yh, yt).item()))
            fh_l.append(timbre_loss.extract(yh).cpu())
            ft_l.append(timbre_loss.extract(yt).cpu())

        sa, ra = np.asarray(sh_all), np.asarray(raw_all)
        fh, ft = torch.cat(fh_l, 0), torch.cat(ft_l, 0)
        std_r = float((fh.std(0) / (ft.std(0) + 1e-5)).mean().item())
        pair_r = float((torch.cdist(fh, fh).mean() / (torch.cdist(ft, ft).mean() + 1e-5)).item())

        Z = z_table.weight.detach()
        zc = Z - Z.mean(0, keepdim=True)
        _, sv, _ = torch.linalg.svd(zc[:512], full_matrices=False)
        z_rank = float(((sv.sum() ** 2) / (sv.square().sum() + 1e-12)).item())

        film_sub = eval_dec.compute_film(Z[:512])
        ac = film_sub["alpha_conv"].float()
        a_ranks = []
        for i in range(ac.shape[1]):
            ai = ac[:, i] - ac[:, i].mean(0, keepdim=True)
            sv_a = torch.linalg.svdvals(ai)
            a_ranks.append(float(((sv_a.sum() ** 2) / (sv_a.square().sum() + 1e-12)).item()))
        alpha_rank = float(np.mean(a_ranks))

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
            rm_r > rms_hi, 20.0 * torch.log10(rm_r / (rms_hi + 1e-8)),
            torch.where(rm_r < rms_lo, 20.0 * torch.log10(rms_lo / (rm_r + 1e-8)), torch.zeros_like(rm_r)),
        )
        fa, fb, fm = timbre_loss.extract(ya), timbre_loss.extract(yb), timbre_loss.extract(ym)
        nonlin = float((torch.norm(fm - 0.5 * (fa + fb), dim=-1) / (torch.norm(fa - fb, dim=-1) + 0.5)).mean().item())

        sh_orig = []
        for ids_c, xin_c, yout_c in val_batches_orig:
            z = z_table(ids_c.to(dev))
            yh = eval_dec(xin_c.to(dev), z)[:, rf:].float()
            yt = yout_c.to(dev)[:, rf:].float()
            e_s, _ = shift_invariant_esr_per_example(yh, yt, max_shift=4)
            sh_orig.extend(10.0 * np.log10(np.maximum(e_s.cpu().numpy(), 1e-12)))
        so = np.asarray(sh_orig)

        return {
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

    rng = np.random.default_rng(7000 + base_ep)
    jitter_std = 0.012
    z_align_w = 0.08

    for pstep in range(polish_start_step, max_extra_epochs):
        ep = base_ep + (pstep - polish_start_step) + 1
        t0 = time.time()
        decoder.train()

        base_perm = rng.permutation(n_amps)
        in_band = (amp_esr_ema >= -10.5) & (amp_esr_ema <= -1.5)
        weights = np.where(in_band, np.exp(-0.5 * ((amp_esr_ema + 6.0) / 3.0) ** 2), 0.02)
        probs = weights / weights.sum()
        hard_draws = rng.choice(n_amps, size=extra_hard, replace=True, p=probs).astype(np.int64)
        epoch_order = np.concatenate([base_perm, hard_draws], axis=0)
        rng.shuffle(epoch_order)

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
            l_div = 0.5 * (
                alpha_diversity_loss(film["alpha_conv"], target_std=0.35)
                + alpha_diversity_loss(film["alpha_1x1"], target_std=0.35)
            )
            ft_b = timbre_norm[lids_np].to(dev)
            dz = torch.cdist(z, z) / math.sqrt(emb_dim)
            df = torch.cdist(ft_b, ft_b) / 4.0
            l_zalign = F.l1_loss(dz, df)

            loss = (
                l_wave + 0.26 * l_st + 0.14 * l_env + 0.18 * l_tim
                + z_align_w * l_zalign + 0.03 * l_div + 0.002 * z.square().mean()
            )
            if not torch.isfinite(loss):
                continue
            loss.backward()
            gn = nn.utils.clip_grad_norm_(list(decoder.parameters()) + list(z_table.parameters()), 0.8)
            if torch.isfinite(gn):
                opt.step()
                _update_ema(ema_decoder, decoder, decay=0.996)
                esr_s += float(l_sh.clamp(max=2.0).mean().item())
                stft_s += float(l_st.item())
                nv += 1

        n_total_b = max(1, (len(epoch_order) + batch_size - 1) // batch_size)
        if nv < int(0.75 * n_total_b):
            print(f"[Safeguard Ep {ep}] Only {nv}/{n_total_b} finite -> rolling back to EMA & damping LR x0.7!", flush=True)
            decoder.load_state_dict(ema_decoder.state_dict())
            for pg in opt.param_groups:
                pg["lr"] *= 0.7
            continue

        sched.step()
        dt = time.time() - t0
        tr_db = 10.0 * math.log10(max(esr_s / max(nv, 1), 1e-12))

        if ep % 5 == 0 or pstep == max_extra_epochs - 1:
            m = evaluate(ema_decoder)
            sh_improved = m["sh_med"] < (best_sh - 0.02)
            stft_improved = m["stft"] < (best_stft - 0.003)
            if m["sh_med"] < best_sh:
                best_sh = m["sh_med"]
            if m["stft"] < best_stft:
                best_stft = m["stft"]

            if sh_improved or stft_improved:
                no_improve = 0
            else:
                no_improve += 1

            row = dict(epoch=ep, sec=round(dt, 1), tr_shesr_db=round(tr_db, 3), tr_stft=round(stft_s / max(nv, 1), 3), **m)
            with metrics_path.open("a") as f:
                f.write(json.dumps(row) + "\n")

            payload = {
                "epoch": ep,
                "polish_step": pstep + 1,
                "no_improve": no_improve,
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
                "best_stft": best_stft,
                "metrics": row,
            }
            torch.save(payload, polish_latest)
            torch.save(payload, latest_ckpt)
            if m["sh_med"] <= best_sh + 1e-6:
                best_payload = {k: v for k, v in payload.items() if k not in ("opt", "sched")}
                torch.save(best_payload, best_ckpt)

            star = " *BEST*" if (m["sh_med"] <= best_sh + 1e-6) else f" (no_imp={no_improve}/{patience_evals})"
            print(
                f"V6b Ep {ep:03d} ({dt:4.1f}s, lr={opt.param_groups[1]['lr']:.1e}) | tr={tr_db:+6.2f}dB stft={stft_s/max(nv,1):.2f} | "
                f"VAL192 shESR={m['sh_med']:+6.2f}dB (orig={m['sh_med_orig']:+6.2f}dB/{m['pct_lt_10db_orig']:4.1f}%, raw={m['raw_med']:+6.2f}, p10={m['sh_p10']:+.1f}, p90={m['sh_p90']:+.1f}) "
                f"<-10dB:{m['pct_lt_10db']:4.1f}% <-6dB:{m['pct_lt_6db']:4.1f}% | stft={m['stft']:.3f} "
                f"stdR={m['std_r']:.2f}x zR={m['z_rank']:4.1f} aR={m['alpha_rank']:4.1f}/{basis_k} | SMOOTH jmp={m['rms_jump_mean']:.2f}/{m['rms_jump_max']:.2f}dB{star}",
                flush=True,
            )

            if no_improve >= patience_evals:
                print(
                    f"\n[EARLY STOP] Plateau reached ({patience_evals*5} epochs without >0.02 dB shESR or >0.003 STFT gain)! "
                    f"Best VAL192 shESR = {best_sh:+.2f} dB, best STFT = {best_stft:.3f} -> {best_ckpt}",
                    flush=True,
                )
                return
        elif ep % 2 == 0:
            print(f"V6b Ep {ep:03d} ({dt:4.1f}s) | tr={tr_db:+6.2f}dB stft={stft_s/max(nv,1):.2f}", flush=True)

    print(f"\nALL-AMPS V6b POLISH DONE! Best VAL192 shESR = {best_sh:+.2f} dB, best STFT = {best_stft:.3f} -> {best_ckpt}", flush=True)


if __name__ == "__main__":
    main()
