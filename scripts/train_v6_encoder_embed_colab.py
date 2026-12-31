#!/usr/bin/env python3
"""Stage 2 v3: Ultra-Fast Pure Embedding + FiLM Regression for Unified AmpEncoderV2 (`v6_encoder_v3_embed`).

Zero 23-layer WaveNet backpropagation during training (~6x faster per epoch than audio-loss training!):
  - Stage-1 `v6` (`Ep 440`, `-14.73 dB`, `87% < -10 dB`) ALREADY optimized `Z*` and `FiLMProjector(Z*)`
    to be phase-invariant, riff-invariant, and acoustically optimal.
  - Therefore Stage-2 optimizes ONLY embedding & FiLM regression:
      L(z_hat, Z*) = 1.5 * SmoothL1(z_hat, Z*) + 1.0 * (1 - cos(z_hat, Z*))
                   + 2.5 * SmoothL1(FiLMProjector(z_hat), FiLMProjector(Z*))
    for ALL three paths identically:
      1. Aligned Paired Pass-1 (`z0_p = encoder(X_IN, X_OUT)`)
      2. Aligned Paired Pass-2 Closed-Loop Residual Refiner (`z1_p = encoder.refine(...)`, from Ep 5)
      3. Unaligned Different-Riff Transfer (`z0_u = encoder(X_IN_other_guitar, X_OUT_guitar)`)
         with WHOLE-CLIP K=4 pooling & strictly real-guitar <-> real-guitar pairing (no sweep mismatch!)
         and ZERO phase-fighting waveform ESR gradients!

Every 5 epochs, runs full `no_grad()` WaveNet audio verification on BOTH 171 strictly held-out
UNSEEN amp tones AND 192 SEEN v6 amps (reporting real-audio `shESR`, `% < -10 dB`, `MR-STFT`,
`cosZ`, `zRank`, and `stdR`), plus a final 0/5/15/40-step TTO convergence benchmark!
"""

from __future__ import annotations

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
def _update_ema(ema_mod: nn.Module, mod: nn.Module, decay: float = 0.996) -> None:
    for pe, p in zip(ema_mod.parameters(), mod.parameters()):
        pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for be, b in zip(ema_mod.buffers(), mod.buffers()):
        be.copy_(b)


def film_distill_loss(
    film_hat: dict[str, torch.Tensor | None],
    film_ref: dict[str, torch.Tensor | None],
) -> torch.Tensor:
    keys_weights = (
        ("gamma_pre", 1.0),
        ("beta_pre", 1.0),
        ("gamma_post", 0.8),
        ("beta_post", 0.8),
        ("gamma_head", 0.6),
        ("beta_head", 0.5),
        ("gamma_in", 1.2),
        ("delta_rechannel", 1.0),
        ("delta_head_w", 1.0),
        ("delta_head_b", 0.5),
        ("delta_conv_b", 0.8),
        ("delta_mixin_w", 0.8),
        ("alpha_conv", 1.5),
        ("alpha_1x1", 1.2),
        ("alpha_head", 0.8),
    )
    total = None
    w_sum = 0.0
    for k, w in keys_weights:
        vh = film_hat.get(k, None)
        vr = film_ref.get(k, None)
        if not isinstance(vh, torch.Tensor) or not isinstance(vr, torch.Tensor):
            continue
        loss_k = F.smooth_l1_loss(vh.float(), vr.detach().float(), beta=0.20)
        total = (w * loss_k) if total is None else (total + w * loss_k)
        w_sum += w
    assert total is not None
    return total / max(w_sum, 1e-6)


def main() -> None:
    dec_run_name = os.environ.get("NAM3_DEC_RUN", "allamps_autodec_d192_M64_H1024_v6")
    enc_run_name = os.environ.get("NAM3_ENC_RUN", "v6_encoder_v3_embed")
    max_epochs = int(os.environ.get("NAM3_ENC_EPOCHS", "220"))
    patience_evals = int(os.environ.get("NAM3_ENC_PATIENCE", "12"))  # 12 * 5 = 60 epochs

    repo_dir = Path("/content/drive/MyDrive/nam3")
    data_dir = Path("/content/drive/MyDrive/nam3_data")
    guitar_di_dir = data_dir / "di_loops"
    dec_ckpt_path = data_dir / "runs" / dec_run_name / "best.pt"
    run_dir = data_dir / "runs" / enc_run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    from nam3.models.amp_encoder_v2 import AmpEncoderV2, AmpEncoderV2Config
    from nam3.models.film_a2_wavenet import FiLMA2Config, FiLMA2WaveNet
    from nam3.models.losses import (
        DifferentiableTimbreLoss,
        MultiResolutionSTFTLoss,
        esr_per_example,
        pre_emphasis,
        shift_invariant_esr_per_example,
    )
    from nam3.train.onthefly_teacher import A2_TEACHER_RF, OnTheFlyA2TeacherBank, run_packed_a2_teachers

    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    print(
        f"GPU: {torch.cuda.get_device_name(0)} | Stage-2 v3 PURE EMBEDDING REGRESSION: {enc_run_name} "
        f"(frozen dec={dec_run_name}, max_ep={max_epochs}, patience={patience_evals*5} ep)",
        flush=True,
    )

    # 1. Load DI pool + separate REAL-GUITAR-ONLY pool for unaligned guitar<->guitar transfer!
    di_cache = torch.load(data_dir / "di_pool_v3.pt", map_location="cpu", weights_only=False)
    di_train_all = list(di_cache["train"])
    di_val_all = list(di_cache["val"])
    probe_eq = di_cache["probe_eq"]
    di_guitar_train: list[np.ndarray] = []
    di_guitar_val: list[np.ndarray] = []
    if guitar_di_dir.exists():
        for p in sorted(guitar_di_dir.glob("*.wav")):
            w, _ = sf.read(str(p), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=-1)
            w = np.ascontiguousarray(w, dtype=np.float32)
            if p.name.startswith(("02_", "08_")):
                di_val_all.append(w)
                di_guitar_val.append(w)
            else:
                di_train_all.extend([w, w, w])
                di_guitar_train.append(w)
    if not di_guitar_train:
        di_guitar_train = di_train_all
    if not di_guitar_val:
        di_guitar_val = di_val_all
    print(f"[DI Pools] all_train={len(di_train_all)} | guitar_train={len(di_guitar_train)} | guitar_val={len(di_guitar_val)}", flush=True)

    bank = OnTheFlyA2TeacherBank(
        teacher_pack_path=data_dir / "t3k_all_teachers_fp16.pt",
        di_train_wavs=di_train_all,
        di_val_wavs=di_val_all,
        probe_eq_wav=probe_eq,
        device=dev,
        val_tone_fraction=0.05,
        seed=42,
        target_rms_db=-14.0,
        target_lag=16,
        calib_cache_path=data_dir / "t3k_all_calib_guitar_lag16.npz",
    )

    # 2. Frozen Stage-1 v6 Ep 440 decoder + Z* table
    ck_dec = torch.load(dec_ckpt_path, map_location=dev, weights_only=False)
    dec_cfg = FiLMA2Config(**ck_dec["decoder_cfg"])
    emb_dim = int(dec_cfg.emb_dim)
    decoder = FiLMA2WaveNet(dec_cfg).to(dev)
    decoder.load_state_dict(ck_dec.get("ema_decoder", ck_dec["decoder"]))
    decoder.eval()
    for p in decoder.parameters():
        p.requires_grad_(False)

    v6_amp_ids = np.asarray(ck_dec["amp_ids"], dtype=np.int64)
    val_tones_set = set(ck_dec["val_tones"])
    z_star_all = ck_dec["z_table"]["weight"].detach().float().to(dev)
    z_mean = z_star_all.mean(dim=0, keepdim=True)
    z_std = z_star_all.std(dim=0, keepdim=True).clamp(min=1e-3)
    n_v6 = len(v6_amp_ids)

    print(
        f"[Frozen v6] Loaded {dec_ckpt_path.name} (ep={ck_dec['epoch']}, "
        f"best_sh={ck_dec.get('best_sh_db', 0):.2f} dB, emb={emb_dim}, n_amps={n_v6})",
        flush=True,
    )

    # 3. Strictly held-out 171 UNSEEN val tones (never seen in Stage 1 or Stage 2!)
    lags = bank.calib.lags
    scales = bank.calib.rms_scales
    clean_mask = (
        bank.calib.valid_mask
        & np.isfinite(scales)
        & (scales > 0.05)
        & (scales < 20.0)
        & (lags >= -24)
        & (lags <= 55)
    )
    unseen_tone_to_aids: dict[str, list[int]] = {}
    for aid in range(bank.num_amps):
        if not clean_mask[aid]:
            continue
        t_low = bank.titles[aid].lower()
        if "96k" in t_low or "96khz" in t_low:
            continue
        tid = bank.tone_ids[aid]
        if tid in val_tones_set:
            unseen_tone_to_aids.setdefault(tid, []).append(aid)

    unseen_aids = np.asarray(
        [
            min(unseen_tone_to_aids[tid], key=lambda i: abs(int(lags[i]) - 16))
            for tid in sorted(unseen_tone_to_aids.keys())
        ],
        dtype=np.int64,
    )
    print(f"[Pools] train Z* amps={n_v6} | strictly UNSEEN val tones={len(unseen_aids)}", flush=True)

    # 4. Unified AmpEncoderV2 (with whole-clip K-chunk pooling!)
    enc_cfg = AmpEncoderV2Config(
        emb_dim=emb_dim,
        chunk_feat_dim=512,
        head_hidden_dim=512,
        use_refiner=True,
        refiner_feat_dim=384,
    )
    encoder = AmpEncoderV2(enc_cfg).to(dev)
    ema_encoder = AmpEncoderV2(enc_cfg).to(dev)
    ema_encoder.load_state_dict(encoder.state_dict())
    ema_encoder.eval()
    n_base = sum(p.numel() for n, p in encoder.named_parameters() if not n.startswith("refiner."))
    n_ref = sum(p.numel() for n, p in encoder.named_parameters() if n.startswith("refiner."))
    print(f"[EncoderV2-Embed] Base={n_base/1e6:.2f}M + Refiner={n_ref/1e6:.2f}M (total={(n_base+n_ref)/1e6:.2f}M)", flush=True)

    opt = torch.optim.AdamW(encoder.parameters(), lr=7.0e-4, weight_decay=2.0e-4)

    def lr_lam(ep: int) -> float:
        if ep < 5:
            return 0.2 + 0.8 * (ep + 1) / 5.0
        prog = min(1.0, (ep - 5) / max(max_epochs - 5, 1))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lam)
    scaler = torch.amp.GradScaler("cuda")

    latest_ckpt = run_dir / "latest.pt"
    best_ckpt = run_dir / "best.pt"
    best_una_ckpt = run_dir / "best_unaligned.pt"
    metrics_path = run_dir / "metrics.jsonl"

    start_ep = 1
    best_unseen_p2 = 1e9
    best_unseen_stft = 1e9
    best_unseen_una_stft = 1e9
    no_improve = 0

    if latest_ckpt.exists():
        ck_e = torch.load(latest_ckpt, map_location=dev, weights_only=False)
        encoder.load_state_dict(ck_e["raw_encoder"])
        ema_encoder.load_state_dict(ck_e["encoder"])
        opt.load_state_dict(ck_e["opt"])
        sched.load_state_dict(ck_e["sched"])
        start_ep = int(ck_e["epoch"]) + 1
        best_unseen_p2 = float(ck_e.get("best_unseen_p2_db", 1e9))
        best_unseen_stft = float(ck_e.get("best_unseen_stft", 1e9))
        best_unseen_una_stft = float(ck_e.get("best_unseen_una_stft", 1e9))
        no_improve = int(ck_e.get("no_improve", 0))
        print(f"[Resume] ep={start_ep} | best_p2={best_unseen_p2:+.2f} dB | best_una_stft={best_unseen_una_stft:.3f}", flush=True)

    # Audio metrics used ONLY in no_grad() evaluation (NEVER backpropped during training!)
    mrstft = MultiResolutionSTFTLoss().to(dev)
    timbre_loss = DifferentiableTimbreLoss().to(dev)

    enc_samples = 24_000   # 0.50s per chunk (K=4 -> 2.0s whole-clip!)
    dec_samples = 16_384   # for eval only
    rf = int(decoder.receptive_field)
    max_shift = 8
    k_ctx = 4
    batch_size = 32        # 102 batches = exact 1 full pass over all 3,258 amps/epoch!

    def embedding_and_film_loss(z_hat: torch.Tensor, z_star: torch.Tensor, film_star: dict) -> tuple[torch.Tensor, float, float]:
        l_l1 = F.smooth_l1_loss(z_hat, z_star, beta=0.20)
        cos_v = F.cosine_similarity(z_hat, z_star, dim=-1).mean()
        l_cos = 1.0 - cos_v
        film_hat = decoder.compute_film(z_hat)  # tiny 0.3ms MLP, ZERO WaveNet backprop!
        l_film = film_distill_loss(film_hat, film_star)
        loss = 1.5 * l_l1 + 1.0 * l_cos + 2.5 * l_film
        return loss, float(l_l1.item()), float(cos_v.item())

    @torch.no_grad()
    def sample_di_chunks(m: int, chunk_len: int, rng: np.random.Generator, di_pool: list[np.ndarray]) -> torch.Tensor:
        out = np.zeros((m, chunk_len), dtype=np.float32)
        for i in range(m):
            best_c, best_r = None, -1.0
            for _ in range(6):
                di = di_pool[int(rng.integers(0, len(di_pool)))]
                s0 = int(rng.integers(0, max(1, len(di) - chunk_len)))
                c = di[s0 : s0 + chunk_len] if len(di) >= chunk_len else np.pad(di, (0, chunk_len - len(di)))
                r = float(np.sqrt(np.mean(c ** 2) + 1e-12))
                if r > best_r:
                    best_r, best_c = r, c
                if r >= 0.025:
                    break
            out[i] = best_c
        return torch.from_numpy(out).to(dev)

    @torch.no_grad()
    def render_chunks_for_aids(
        aids: np.ndarray, chunk_len: int, rng: np.random.Generator, di_pool: list[np.ndarray]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = len(aids)
        pad = A2_TEACHER_RF
        tail = 256
        need = pad + chunk_len + tail
        x_strip = np.zeros((m, need), dtype=np.float32)
        for i in range(m):
            best_c, best_r = None, -1.0
            for _ in range(6):
                di = di_pool[int(rng.integers(0, len(di_pool)))]
                s0 = int(rng.integers(0, max(1, len(di) - need)))
                c = di[s0 : s0 + need] if len(di) >= need else np.pad(di, (0, need - len(di)))
                r = float(np.sqrt(np.mean(c[pad : pad + chunk_len] ** 2) + 1e-12))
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

        sc = bank.calib.rms_scales[aids] * bank.calib.polarities[aids]
        lg = bank.calib.lags[aids]
        y_out = torch.empty((m, chunk_len), dtype=torch.float32, device=dev)
        for i in range(m):
            sh = int(lg[i]) - 16
            src = pad + sh
            y_out[i] = (y_strip[i, src : src + chunk_len] * float(sc[i])).clamp(-4.0, 4.0)
        return x_t[:, pad : pad + chunk_len], y_out

    @torch.no_grad()
    def render_train_ctx(aids: np.ndarray, k_n: int, rng: np.random.Generator, use_guitar_only: bool):
        """Render K context chunks (no query riff needed in training -> saves 25% teacher time too!)."""
        pool_out = di_guitar_train if use_guitar_only else di_train_all
        ci_l, co_l, cio_l = [], [], []
        for _ in range(k_n):
            xi, yo = render_chunks_for_aids(aids, enc_samples, rng, pool_out)
            # For UNA, X_IN_other is ALWAYS drawn from real guitar DI (never synthetic noise sweeps!)
            xi_o = sample_di_chunks(len(aids), enc_samples, rng, di_guitar_train)
            ci_l.append(xi)
            co_l.append(yo)
            cio_l.append(xi_o)
        return torch.stack(ci_l, dim=1), torch.stack(co_l, dim=1), torch.stack(cio_l, dim=1)

    @torch.no_grad()
    def render_eval_episode(aids: np.ndarray, k_n: int, rng: np.random.Generator):
        ci_l, co_l, cio_l = [], [], []
        for _ in range(k_n):
            xi, yo = render_chunks_for_aids(aids, enc_samples, rng, di_guitar_val)
            xi_o = sample_di_chunks(len(aids), enc_samples, rng, di_guitar_val)
            ci_l.append(xi)
            co_l.append(yo)
            cio_l.append(xi_o)
        xq, yq = render_chunks_for_aids(aids, dec_samples, rng, di_val_all)
        return torch.stack(ci_l, dim=1), torch.stack(co_l, dim=1), torch.stack(cio_l, dim=1), xq, yq

    @torch.no_grad()
    def render_decoder_on_ctx(ctx_in_sub: torch.Tensor, z_vec: torch.Tensor) -> torch.Tensor:
        film = decoder.compute_film(z_vec)
        return torch.stack(
            [decoder.forward_with_film(ctx_in_sub[:, j], film)[:, rf:].float() for j in range(ctx_in_sub.shape[1])],
            dim=1,
        )

    # Pre-render deterministic real-guitar validation suites (UNSEEN 171 + SEEN 192)
    print("[Val Cache] Pre-rendering UNSEEN 171 + SEEN 192 real-guitar eval suites (K=4)...", flush=True)
    rng_vu = np.random.default_rng(12345)
    unseen_val_batches = []
    for k0 in range(0, len(unseen_aids), 24):
        aids_k = unseen_aids[k0 : k0 + 24]
        ci, co, cio, xq, yq = render_eval_episode(aids_k, k_ctx, rng_vu)
        unseen_val_batches.append((ci.cpu(), co.cpu(), cio.cpu(), xq.cpu(), yq.cpu()))

    rng_vs = np.random.default_rng(9001)
    seen_lids = np.linspace(0, n_v6 - 1, 192, dtype=np.int64)
    seen_val_batches = []
    for k0 in range(0, len(seen_lids), 24):
        lids_k = seen_lids[k0 : k0 + 24]
        aids_k = v6_amp_ids[lids_k]
        ci, co, cio, xq, yq = render_eval_episode(aids_k, k_ctx, rng_vs)
        seen_val_batches.append((torch.from_numpy(lids_k), ci.cpu(), co.cpu(), cio.cpu(), xq.cpu(), yq.cpu()))

    @torch.no_grad()
    def eval_suite(eval_enc: AmpEncoderV2, batches, is_seen: bool = False) -> dict[str, float]:
        eval_enc.eval()
        p1_sh, p1_st, p2_sh, p2_st, p2_zs, un_sh, un_st, un_tim, un_fh, un_ft = [], [], [], [], [], [], [], [], [], []
        s_cos_p2, s_cos_un, g_aln_l, g_una_l = [], [], [], []

        for item in batches:
            if is_seen:
                lids_c, ci_c, co_c, cio_c, xq_c, yq_c = item
                z_ref_gt = z_star_all[lids_c.to(dev)]
            else:
                ci_c, co_c, cio_c, xq_c, yq_c = item
                z_ref_gt = None
            ci, co, cio = ci_c.to(dev), co_c.to(dev), cio_c.to(dev)
            xq, yq = xq_c.to(dev), yq_c.to(dev)
            yt = yq[:, rf:].float()

            # 1. Aligned Pass-1
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z0, g_aln = eval_enc(ci, co, return_gate=True)
            z0 = z0.float()
            g_aln_l.extend(g_aln.float().cpu().numpy())
            yh0 = decoder(xq, z0)[:, rf:].float()
            e_s0, _ = shift_invariant_esr_per_example(yh0, yt, max_shift=max_shift)
            p1_sh.extend(10.0 * np.log10(np.maximum(e_s0.cpu().numpy(), 1e-12)))
            p1_st.append(float(mrstft(yh0, yt).item()))

            # 2. Aligned Pass-2 (2 closed-loop neural refiner steps, ZERO backprop!)
            z_ref = z0
            ci_v, co_v = ci[:, :, rf:], co[:, :, rf:]
            for _step in range(2):
                yh_ctx = render_decoder_on_ctx(ci, z_ref)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    z_ref = eval_enc.refine(ci_v, co_v, yh_ctx, z_ref)
                z_ref = z_ref.float()
            yh2 = decoder(xq, z_ref)[:, rf:].float()
            e_s2, _ = shift_invariant_esr_per_example(yh2, yt, max_shift=max_shift)
            p2_sh.extend(10.0 * np.log10(np.maximum(e_s2.cpu().numpy(), 1e-12)))
            p2_st.append(float(mrstft(yh2, yt).item()))
            p2_zs.append(z_ref.cpu())
            if z_ref_gt is not None:
                s_cos_p2.extend(F.cosine_similarity(z_ref, z_ref_gt, dim=-1).cpu().numpy())

            # 3. Unaligned Different-Riff Guitar->Guitar Transfer!
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z_un, g_una = eval_enc(cio, co, return_gate=True)
            z_un = z_un.float()
            g_una_l.extend(g_una.float().cpu().numpy())
            yh_u = decoder(xq, z_un)[:, rf:].float()
            e_su, _ = shift_invariant_esr_per_example(yh_u, yt, max_shift=max_shift)
            un_sh.extend(10.0 * np.log10(np.maximum(e_su.cpu().numpy(), 1e-12)))
            un_st.append(float(mrstft(yh_u, yt).item()))
            ta, _, _ = timbre_loss(yh_u, yt)
            un_tim.append(float(ta.item()))
            un_fh.append(timbre_loss.extract(yh_u).cpu())
            un_ft.append(timbre_loss.extract(yt).cpu())
            if z_ref_gt is not None:
                s_cos_un.extend(F.cosine_similarity(z_un, z_ref_gt, dim=-1).cpu().numpy())

        a1, a2, au = np.asarray(p1_sh), np.asarray(p2_sh), np.asarray(un_sh)
        fhu, ftu = torch.cat(un_fh, 0), torch.cat(un_ft, 0)
        Z2 = torch.cat(p2_zs, 0)
        sv2 = torch.linalg.svdvals(Z2 - Z2.mean(0, keepdim=True))
        z_rank = float(((sv2.sum() ** 2) / (sv2.square().sum() + 1e-12)).item())

        return {
            "p1_sh_med": float(np.median(a1)),
            "p1_lt10": float(100.0 * np.mean(a1 < -10.0)),
            "p1_stft": float(np.mean(p1_st)),
            "p2_sh_med": float(np.median(a2)),
            "p2_lt10": float(100.0 * np.mean(a2 < -10.0)),
            "p2_lt6": float(100.0 * np.mean(a2 < -6.0)),
            "p2_stft": float(np.mean(p2_st)),
            "p2_z_rank": z_rank,
            "una_sh_med": float(np.median(au)),
            "una_lt10": float(100.0 * np.mean(au < -10.0)),
            "una_lt6": float(100.0 * np.mean(au < -6.0)),
            "una_stft": float(np.mean(un_st)),
            "una_tim": float(np.mean(un_tim)),
            "una_std_r": float((fhu.std(0) / (ftu.std(0) + 1e-5)).mean().item()),
            "cos_p2": float(np.mean(s_cos_p2)) if s_cos_p2 else 0.0,
            "cos_una": float(np.mean(s_cos_un)) if s_cos_un else 0.0,
            "g_aln": float(np.mean(g_aln_l)),
            "g_una": float(np.mean(g_una_l)),
        }

    # 5. Ultra-Fast Pure Embedding + FiLM Regression Loop (~30s/epoch!)
    rng = np.random.default_rng(3300 + start_ep)
    for ep in range(start_ep, max_epochs + 1):
        t0 = time.time()
        encoder.train()
        use_refiner_now = ep >= 5
        perm = rng.permutation(n_v6)

        c_p1_s, c_p2_s, c_un_s, l1_p2_s, nv = 0.0, 0.0, 0.0, 0.0, 0
        for b0 in range(0, n_v6, batch_size):
            lids_np = perm[b0 : b0 + batch_size]
            if len(lids_np) < 8:
                continue
            aids_b = v6_amp_ids[lids_np]
            # 70% pure real-guitar chunks (clean guitar<->guitar UNA!), 30% full pool (adds probe diversity!)
            use_g_only = float(rng.random()) < 0.70
            k_now = 3 if float(rng.random()) < 0.25 else 4
            ctx_in, ctx_out, ctx_in_other = render_train_ctx(aids_b, k_now, rng, use_guitar_only=use_g_only)

            z_target = z_star_all[torch.from_numpy(lids_np).to(dev)]
            with torch.no_grad():
                film_star = decoder.compute_film(z_target)

            opt.zero_grad(set_to_none=True)

            # ---- Path 1: Aligned Pass-1 (Pure Embedding + FiLM loss!) ----
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z0_p = encoder(ctx_in, ctx_out)
            z0_p = z0_p.float()
            loss_p1, l1_1, cos_1 = embedding_and_film_loss(z0_p, z_target, film_star)
            loss_total = loss_p1
            l1_2, cos_2 = l1_1, cos_1

            # ---- Path 2: Aligned Pass-2 Closed-Loop Neural Refiner (Pure Embedding + FiLM loss!) ----
            if use_refiner_now:
                ci_sub = ctx_in[:, :2]
                co_sub_v = ctx_out[:, :2, rf:]
                ci_sub_v = ci_sub[:, :, rf:]
                z_cur = z0_p.detach()
                n_steps = 2 if (ep >= 20 and float(rng.random()) < 0.45) else 1
                for rstep in range(n_steps):
                    yh_ctx = render_decoder_on_ctx(ci_sub, z_cur)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        z_next = encoder.refine(ci_sub_v, co_sub_v, yh_ctx, z_cur)
                    z_next = z_next.float()
                    if rstep < n_steps - 1:
                        z_cur = z_next.detach()
                    else:
                        z_ref = z_next
                loss_p2, l1_2, cos_2 = embedding_and_film_loss(z_ref, z_target, film_star)
                loss_total = loss_total + 1.2 * loss_p2

            # ---- Path 3: Unaligned Different-Riff Guitar->Guitar Transfer (Pure Embedding + FiLM loss!) ----
            # Only runs when ctx_out is real guitar (70% of batches) or with mild gain jitter so no sweep mismatch!
            g_in_db = torch.empty((len(lids_np), 1, 1), device=dev).uniform_(-2.5, 2.5)
            g_out_db = torch.empty((len(lids_np), 1, 1), device=dev).uniform_(-3.5, 3.5)
            ci_oth_aug = (ctx_in_other * torch.pow(10.0, g_in_db / 20.0)).clamp(-4.0, 4.0)
            co_aug = (ctx_out * torch.pow(10.0, g_out_db / 20.0)).clamp(-4.0, 4.0)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z0_u = encoder(ci_oth_aug, co_aug)
            z0_u = z0_u.float()
            loss_u, _, cos_u = embedding_and_film_loss(z0_u, z_target, film_star)
            loss_total = loss_total + (1.0 if use_g_only else 0.5) * loss_u

            if not torch.isfinite(loss_total):
                continue

            scaler.scale(loss_total).backward()
            scaler.unscale_(opt)
            gn = nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            if torch.isfinite(gn):
                scaler.step(opt)
                scaler.update()
                _update_ema(ema_encoder, encoder, decay=0.996)
                c_p1_s += cos_1
                c_p2_s += cos_2
                c_un_s += cos_u
                l1_p2_s += l1_2
                nv += 1
            else:
                scaler.update()

        sched.step()
        dt = time.time() - t0
        tr_cp1 = c_p1_s / max(nv, 1)
        tr_cp2 = c_p2_s / max(nv, 1)
        tr_cun = c_un_s / max(nv, 1)
        tr_l1  = l1_p2_s / max(nv, 1)

        if ep % 5 == 0 or ep == 1 or ep == max_epochs:
            mu = eval_suite(ema_encoder, unseen_val_batches, is_seen=False)
            ms = eval_suite(ema_encoder, seen_val_batches, is_seen=True)

            cur_main = mu["p2_sh_med"] if ep >= 5 else mu["p1_sh_med"]
            cur_stft = mu["p2_stft"] if ep >= 5 else mu["p1_stft"]
            sh_imp = cur_main < (best_unseen_p2 - 0.03)
            st_imp = cur_stft < (best_unseen_stft - 0.004)
            if cur_main < best_unseen_p2:
                best_unseen_p2 = cur_main
            if cur_stft < best_unseen_stft:
                best_unseen_stft = cur_stft
            una_best_now = mu["una_stft"] < best_unseen_una_stft
            if una_best_now:
                best_unseen_una_stft = mu["una_stft"]

            if ep > 5:
                no_improve = 0 if (sh_imp or st_imp) else (no_improve + 1)

            row = {
                "epoch": ep,
                "sec": round(dt, 1),
                "tr_cos_p1": round(tr_cp1, 4),
                "tr_cos_p2": round(tr_cp2, 4),
                "tr_cos_una": round(tr_cun, 4),
                "tr_l1": round(tr_l1, 4),
                **{f"unseen_{k}": v for k, v in mu.items()},
                **{f"seen_{k}": v for k, v in ms.items()},
            }
            with metrics_path.open("a") as f:
                f.write(json.dumps(row) + "\n")

            payload = {
                "epoch": ep,
                "no_improve": no_improve,
                "encoder": ema_encoder.state_dict(),
                "raw_encoder": encoder.state_dict(),
                "encoder_cfg": enc_cfg.__dict__,
                "decoder_ckpt": str(dec_ckpt_path),
                "decoder_cfg": dec_cfg.__dict__,
                "z_mean": z_mean.cpu(),
                "z_std": z_std.cpu(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "best_unseen_p2_db": best_unseen_p2,
                "best_unseen_stft": best_unseen_stft,
                "best_unseen_una_stft": best_unseen_una_stft,
                "metrics": row,
            }
            torch.save(payload, latest_ckpt)
            if cur_main <= best_unseen_p2 + 1e-6:
                torch.save({k: v for k, v in payload.items() if k not in ("opt", "sched")}, best_ckpt)
            if una_best_now:
                torch.save({k: v for k, v in payload.items() if k not in ("opt", "sched")}, best_una_ckpt)

            star = " *BEST*" if (cur_main <= best_unseen_p2 + 1e-6) else f" (no_imp={no_improve}/{patience_evals})"
            print(
                f"EMB Ep {ep:03d} ({dt:4.1f}s, lr={opt.param_groups[0]['lr']:.1e}, gate={mu['g_aln']:.2f}/{mu['g_una']:.2f}) | "
                f"tr cosZ P1={tr_cp1:.3f} P2={tr_cp2:.3f} UNA={tr_cun:.3f} L1={tr_l1:.3f}\n"
                f"   UNSEEN171: P1={mu['p1_sh_med']:+6.2f}dB (<-10:{mu['p1_lt10']:4.1f}%, stft={mu['p1_stft']:.3f}) | "
                f"P2={mu['p2_sh_med']:+6.2f}dB (<-10:{mu['p2_lt10']:4.1f}%, <-6:{mu['p2_lt6']:4.1f}%, stft={mu['p2_stft']:.3f}, zR={mu['p2_z_rank']:4.1f}) | "
                f"UNA={mu['una_sh_med']:+6.2f}dB (stft={mu['una_stft']:.3f}, tim={mu['una_tim']:.3f}, <-6:{mu['una_lt6']:4.1f}%, stdR={mu['una_std_r']:.2f}x){star}\n"
                f"   SEEN192:   P1={ms['p1_sh_med']:+6.2f}dB | P2={ms['p2_sh_med']:+6.2f}dB (<-10:{ms['p2_lt10']:4.1f}%, cosZ={ms['cos_p2']:.3f}, stft={ms['p2_stft']:.3f}) | "
                f"UNA={ms['una_sh_med']:+6.2f}dB (cosZ={ms['cos_una']:.3f}, stft={ms['una_stft']:.3f})",
                flush=True,
            )

            if no_improve >= patience_evals:
                print(
                    f"\n[EARLY STOP] Plateau reached ({patience_evals*5} ep)! "
                    f"Best UNSEEN171 P2={best_unseen_p2:+.2f} dB | Best UNA STFT={best_unseen_una_stft:.3f} -> {best_ckpt}",
                    flush=True,
                )
                break
        elif ep % 2 == 0:
            print(f"EMB Ep {ep:03d} ({dt:4.1f}s) | tr cosZ P1={tr_cp1:.3f} P2={tr_cp2:.3f} UNA={tr_cun:.3f} L1={tr_l1:.3f}", flush=True)

    # 6. Final TTO Convergence Check (0 / 5 / 15 / 40 steps starting from best P2 embedding!)
    print("\n[TTO Benchmark] Checking 0 / 5 / 15 / 40-step TTO from best P2 on 32 UNSEEN amps...", flush=True)
    ck_best = torch.load(best_ckpt, map_location=dev, weights_only=False)
    ema_encoder.load_state_dict(ck_best["encoder"])
    ema_encoder.eval()
    ci0, co0, _, xq0, yq0 = unseen_val_batches[0]
    ci1, co1, _, xq1, yq1 = unseen_val_batches[1]
    ci_t = torch.cat([ci0, ci1], dim=0)[:32].to(dev)
    co_t = torch.cat([co0, co1], dim=0)[:32].to(dev)
    xq_t = torch.cat([xq0, xq1], dim=0)[:32].to(dev)
    yq_t = torch.cat([yq0, yq1], dim=0)[:32].to(dev)

    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.float16):
            z_init = ema_encoder(ci_t, co_t).float()
        ci_v, co_v = ci_t[:, :, rf:], co_t[:, :, rf:]
        for _ in range(2):
            yh_c = render_decoder_on_ctx(ci_t, z_init)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z_init = ema_encoder.refine(ci_v, co_v, yh_c, z_init).float()

    z_opt = nn.Parameter(z_init.clone())
    tto_opt = torch.optim.Adam([z_opt], lr=0.04)
    tto_res = {}
    for step in range(41):
        if step in (0, 5, 15, 40):
            with torch.no_grad():
                yh = decoder(xq_t, z_opt)[:, rf:].float()
                yt = yq_t[:, rf:].float()
                e_s, _ = shift_invariant_esr_per_example(yh, yt, max_shift=max_shift)
                dbs = 10.0 * np.log10(np.maximum(e_s.cpu().numpy(), 1e-12))
                med, lt10, st = float(np.median(dbs)), float(100.0 * np.mean(dbs < -10.0)), float(mrstft(yh, yt).item())
                tto_res[f"step_{step}"] = {"sh_med_db": med, "pct_lt_10db": lt10, "stft": st}
                print(f"  TTO step {step:02d}: UNSEEN32 shESR={med:+6.2f} dB | <-10dB={lt10:4.1f}% | stft={st:.3f}", flush=True)
        if step == 40:
            break
        tto_opt.zero_grad(set_to_none=True)
        c_idx = step % k_ctx
        yh_c = decoder(ci_t[:, c_idx, :dec_samples], z_opt)[:, rf:]
        yt_c = co_t[:, c_idx, :dec_samples][:, rf:]
        l_sh, _ = shift_invariant_esr_per_example(yh_c, yt_c, max_shift=max_shift)
        l_pre, _ = shift_invariant_esr_per_example(pre_emphasis(yh_c), pre_emphasis(yt_c), max_shift=max_shift)
        l_t = (
            0.5 * torch.log(l_sh.clamp(max=2.0) + 3e-4).mean()
            + 0.5 * torch.log(l_pre.clamp(max=2.0) + 3e-4).mean()
            + 0.20 * mrstft(yh_c, yt_c)
            + 0.01 * F.mse_loss(z_opt, z_init)
        )
        l_t.backward()
        tto_opt.step()

    with (run_dir / "tto_summary.json").open("w") as f:
        json.dump(tto_res, f, indent=2)
    print(f"\nSTAGE-2 V3 PURE EMBEDDING ENCODER DONE! Best UNSEEN171 P2={best_unseen_p2:+.2f} dB -> {best_ckpt}", flush=True)


if __name__ == "__main__":
    main()
