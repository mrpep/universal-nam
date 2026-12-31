#!/usr/bin/env python3
"""Encode ALL unique amps from `t3k_all_teachers_fp16.pt`, compute 2D UMAP coordinates,
and export:
  1. `model.nam3` (v3 format with per-preset `(umap_x, umap_y)` + 16 unity-normalized cab IRs)
  2. `ref_a2_bank.bin` (`NAMR` v1 sidecar with calibrated fp16 weights for every preset so
     `nam3_sim` can live A/B compare [UNIVERSAL NAM3] vs [ORIGINAL A2 NAM] in real time!)

Runs on GPU (~25s for all ~3,300 unique tones on Colab T4!) or CPU (~35s for --max-amps 300).
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from nam3.dsp.effects import load_cabinet_ir_folder, synthesize_cabinet_ir
from nam3.models.amp_encoder import AmpEncoderConfig
from nam3.models.film_a2_wavenet import FiLMA2Config
from nam3.train.onthefly_teacher import A2_TEACHER_RF, run_packed_a2_teachers
from nam3.train.trainer import UniversalNAM, load_checkpoint

NAM3_MAGIC = 0x334D414E
NAM3_VERSION = 6
NAMR_MAGIC = 0x524D414E
NAMR_VERSION = 1

FLAG_LAYER1X1_POST_FILM = 1 << 0
FLAG_HEAD_FILM = 1 << 1
FLAG_INPUT_GAIN_FILM = 1 << 2
FLAG_HYPER_HEAD = 1 << 3
FLAG_BOUNDED_HYPER = 1 << 4
FLAG_RECHANNEL_FILM = 1 << 5


def _pack_str(s: str, nbytes: int) -> bytes:
    raw = s.encode("ascii", errors="ignore")[: nbytes - 1]
    return raw + b"\x00" * (nbytes - len(raw))


def _write_f32(f, arr: np.ndarray) -> None:
    f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())


def _load_any_checkpoint(ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "z_table" in ck and "decoder" in ck:
        # Stage 1 Auto-Decoder checkpoint (decoder + learned Z* table, no encoder required!)
        from nam3.models.film_a2_wavenet import FiLMA2WaveNet

        dec_cfg = FiLMA2Config(**ck["decoder_cfg"])
        dec = FiLMA2WaveNet(dec_cfg)
        dec.load_state_dict(ck["decoder"])
        return dec, ck
    if "model_state" in ck:
        return load_checkpoint(ckpt_path, map_location="cpu")
    dec_cfg = FiLMA2Config(**ck["decoder_cfg"])
    enc_cfg = AmpEncoderConfig(**ck["encoder_cfg"])
    model = UniversalNAM(decoder_cfg=dec_cfg, encoder_cfg=enc_cfg)
    model.load_state_dict(ck["model"])
    return model, ck


def compute_2d_umap(z_mat: np.ndarray, gain_scores: np.ndarray, seed: int = 42) -> np.ndarray:
    """Compute clean [0.03, 0.97]^2 2D UMAP coordinates for `z_mat: (N, D)`.

    Uses `umap-learn` when available, otherwise falls back to cosine-affinity Laplacian
    Eigenmaps (via scipy) aligned so clean -> high-gain reads smoothly left-to-right!
    """
    n = z_mat.shape[0]
    if n < 4:
        return np.column_stack([np.linspace(0.2, 0.8, n), np.full(n, 0.5)]).astype(np.float32)

    coords = None
    try:
        import umap  # type: ignore

        reducer = umap.UMAP(
            n_neighbors=min(25, max(5, n // 15)),
            min_dist=0.22,
            metric="cosine",
            random_state=seed,
        )
        coords = reducer.fit_transform(z_mat).astype(np.float64)
        print(f"[UMAP] Computed real umap-learn 2D manifold for {n} amps!", flush=True)
    except Exception as exc:
        print(f"[UMAP] umap-learn unavailable ({exc}); computing cosine-kNN spectral 2D manifold...", flush=True)
        # Cosine-normalized k-NN graph + symmetric normalized Laplacian eigenvectors (fast & UMAP-like!)
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import eigsh

        zn = z_mat.astype(np.float64)
        zn = zn / (np.linalg.norm(zn, axis=1, keepdims=True) + 1e-8)
        sim = zn @ zn.T
        np.fill_diagonal(sim, -1.0)
        k = min(20, max(4, n - 1))
        rows, cols, vals = [], [], []
        for i in range(n):
            top = np.argpartition(sim[i], -k)[-k:]
            s_top = np.maximum(sim[i, top], 0.0)
            w_top = np.exp((s_top - s_top.max()) * 6.0)
            for j, w in zip(top, w_top):
                rows.append(i); cols.append(int(j)); vals.append(float(w))
        A = csr_matrix((vals, (rows, cols)), shape=(n, n))
        A = 0.5 * (A + A.T)
        deg = np.asarray(A.sum(axis=1)).ravel()
        d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        from scipy.sparse import diags

        D_is = diags(d_inv_sqrt)
        L_sym = diags(np.ones(n)) - D_is @ A @ D_is
        evals, evecs = eigsh(L_sym, k=min(4, n - 1), which="SM")
        order = np.argsort(evals)
        coords = evecs[:, order[1:3]]

    # Rotate 2D coordinates so Gain correlates positively along X (Clean left -> Metal right!)
    g_c = gain_scores - np.mean(gain_scores)
    c_c = coords - np.mean(coords, axis=0, keepdims=True)
    corr_vec = c_c.T @ g_c
    ang = np.arctan2(corr_vec[1], corr_vec[0])
    ca, sa = np.cos(-ang), np.sin(-ang)
    rot = np.array([[ca, -sa], [sa, ca]])
    coords = c_c @ rot.T

    # Robust percentile normalization into [0.04, 0.96] so outliers don't squish the galaxy
    out = np.zeros_like(coords, dtype=np.float32)
    for d in (0, 1):
        lo, hi = np.percentile(coords[:, d], [1.5, 98.5])
        span = max(float(hi - lo), 1e-6)
        out[:, d] = np.clip(0.04 + 0.92 * (coords[:, d] - lo) / span, 0.02, 0.98)
    return out


def load_cabs_for_firmware(ir_dir: Path, max_taps: int = 512) -> list[tuple[str, np.ndarray]]:
    cabs: list[tuple[str, np.ndarray]] = []
    if ir_dir.exists():
        loaded = load_cabinet_ir_folder(ir_dir, sr=48000, max_len=max_taps)
        for _key, (label, ir) in loaded.items():
            cabs.append((label, np.asarray(ir[:max_taps], dtype=np.float32)))
    if not cabs:
        for preset in ("4x12_v30", "2x12_brit", "1x12_tweed"):
            ir = synthesize_cabinet_ir(preset, sr=48000, length=max_taps)
            cabs.append((preset, np.asarray(ir[:max_taps], dtype=np.float32)))
    return cabs[:16]


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description="Export all unique TONE3000 amps + UMAP + Ref A2 bank")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--pack", type=Path, default=Path("data_local/t3k_all_teachers_fp16.pt"))
    p.add_argument("--calib", type=Path, default=Path("data_local/t3k_all_calib_peak_lag16.npz"))
    p.add_argument("--v3-di", type=Path, default=Path("data_local/di_sources/nam_probe/v3_0_0.wav"))
    p.add_argument("--ir-dir", type=Path, default=Path("data_local/irs"))
    p.add_argument("--out", type=Path, default=Path("data_local/model.nam3"))
    p.add_argument("--ref-out", type=Path, default=Path("data_local/ref_a2_bank.bin"))
    p.add_argument("--max-amps", type=int, default=0, help="0 = ALL unique clean tones (~3,300+)")
    p.add_argument("--timbre-cache", type=Path, default=None, help="Optional timbre_signatures_16d.pt to skip slow CPU teacher pass for Auto-Decoder export")
    p.add_argument("--level-di", type=Path, default=None, help="Optional real-guitar DI wav (e.g. 01_power_chords.wav) for per-amp RMS loudness auto-leveling")
    p.add_argument("--target-rms", type=float, default=0.20, help="Target output RMS on real guitar DI (~-14 dBFS)")
    p.add_argument("--target-lag", type=int, default=16)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    dev = torch.device(args.device)
    loaded_obj, ck = _load_any_checkpoint(args.ckpt)
    is_autodecoder = "z_table" in ck and "decoder" in ck
    if is_autodecoder:
        dec = loaded_obj.to(dev).eval()
        model = None
    else:
        model = loaded_obj.to(dev).eval()
        dec = model.decoder
    cfg = dec.cfg

    pack = torch.load(args.pack, map_location="cpu", weights_only=False)
    cal = np.load(args.calib)
    weights_fp16: torch.Tensor = pack["weights_fp16"]
    tone_ids: list[str] = list(pack["tone_ids"])
    titles: list[str] = list(pack["titles"])
    lags = cal["lags"]
    pols = cal["polarities"]
    scales = cal["rms_scales"]
    valid = (
        cal["valid_mask"]
        & np.isfinite(scales)
        & (scales > 0.05)
        & (scales < 20.0)
        & (lags >= -24)
        & (lags <= 55)
    )

    # Reconstruct exact val_tone split (seed=42, 5% unseen tones) to tag UNSEEN accurately!
    tone_to_amps: dict[str, list[int]] = {}
    for idx, tid in enumerate(tone_ids):
        if not valid[idx]:
            continue
        t_low = titles[idx].lower()
        if "96k" in t_low or "96khz" in t_low:
            continue
        tone_to_amps.setdefault(tid, []).append(idx)

    all_tones = sorted(tone_to_amps.keys())
    rng_sp = np.random.default_rng(42)
    shuffled = list(all_tones)
    rng_sp.shuffle(shuffled)
    n_val_tones = max(1, int(round(len(shuffled) * 0.05)))
    val_tones = set(shuffled[:n_val_tones])

    # Pick 1 cleanest representative capture per unique tone (prefer lag closest to 16)
    z_table_map: dict[int, np.ndarray] | None = None
    if is_autodecoder:
        z_w_np = ck["z_table"]["weight"].detach().cpu().numpy().astype(np.float32)
        ck_aids = [int(a) for a in ck["amp_ids"]]
        z_table_map = {aid: z_w_np[i] for i, aid in enumerate(ck_aids)}
        selected_indices = list(ck_aids)
    else:
        selected_indices = []
        for tid in all_tones:
            cands = tone_to_amps[tid]
            best = min(cands, key=lambda i: abs(int(lags[i]) - args.target_lag))
            selected_indices.append(best)

    if args.max_amps > 0 and len(selected_indices) > args.max_amps:
        # Evenly stratified subsample including unseen tones
        rng_sub = np.random.default_rng(7)
        val_sel = [i for i in selected_indices if tone_ids[i] in val_tones]
        tr_sel = [i for i in selected_indices if tone_ids[i] not in val_tones]
        n_v = min(len(val_sel), max(20, args.max_amps // 10))
        n_t = args.max_amps - n_v
        selected_indices = list(rng_sub.choice(val_sel, size=n_v, replace=False)) + list(
            rng_sub.choice(tr_sel, size=min(len(tr_sel), n_t), replace=False)
        )
        selected_indices.sort()

    n_sel = len(selected_indices)
    print(f"Encoding {n_sel} unique clean amp tones on {dev} (val/unseen={sum(1 for i in selected_indices if tone_ids[i] in val_tones)})...", flush=True)

    # Load 3 diverse 0.5s guitar clips from v3_0_0.wav (clean chord, crunch riff, lead sustain)
    v3, _ = sf.read(str(args.v3_di), dtype="float32")
    if v3.ndim > 1:
        v3 = v3.mean(axis=-1)
    enc_len = 24_000
    pad = A2_TEACHER_RF
    tail = 128
    # Pick 3 active regions spaced across v3_0_0.wav
    starts = [22 * 48_000, 68 * 48_000, 128 * 48_000]
    segs = [v3[s - pad : s + enc_len + tail] for s in starts]
    strip_np = np.concatenate(segs).astype(np.float32)
    seg_len_tot = pad + enc_len + tail
    x_strip_t = torch.from_numpy(strip_np).to(dev)

    z_all = np.zeros((n_sel, int(cfg.emb_dim)), dtype=np.float32)
    g_raw = np.zeros(n_sel, dtype=np.float32)

    if z_table_map is not None and args.timbre_cache is not None and args.timbre_cache.exists():
        # Ultra-fast path: Auto-Decoder Z* + precomputed 16D timbre signatures (no teacher forward pass needed!)
        t_norm = torch.load(args.timbre_cache, map_location="cpu", weights_only=False).float().numpy()
        ck_aids_all = [int(a) for a in ck["amp_ids"]]
        aid_to_row = {aid: i for i, aid in enumerate(ck_aids_all)}
        for k, aid in enumerate(selected_indices):
            z_all[k] = z_table_map[aid]
            r = aid_to_row[aid]
            # High gain = lower crest (12), lower env_dr (13), lower kurtosis (15), stronger 1.8-7.5 kHz harmonics (7..10)
            g_raw[k] = float(
                -0.55 * t_norm[r, 12]
                - 0.35 * t_norm[r, 13]
                - 0.20 * t_norm[r, 15]
                + 0.35 * np.mean(t_norm[r, 7:11])
            )
        print(f"  Loaded {n_sel} Auto-Decoder Z* embeddings + gain scores from {args.timbre_cache} instantly!", flush=True)
    else:
        batch_sz = 32 if dev.type == "cuda" else 16
        for s0 in range(0, n_sel, batch_sz):
            s1 = min(n_sel, s0 + batch_sz)
            m = s1 - s0
            aids = selected_indices[s0:s1]
            w_b = weights_fp16[aids].to(dev)
            y_b = run_packed_a2_teachers(w_b, x_strip_t.unsqueeze(0).expand(m, -1), use_fp16=(dev.type == "cuda"))
            bad = ~torch.isfinite(y_b).all(dim=1)
            if bool(bad.any()):
                bi = torch.nonzero(bad, as_tuple=False).squeeze(-1)
                y_b[bi] = run_packed_a2_teachers(w_b[bi], x_strip_t.unsqueeze(0).expand(len(bi), -1), use_fp16=False)
            y_b = torch.nan_to_num(y_b, nan=0.0, posinf=4.0, neginf=-4.0)

            ctx_in_list, ctx_out_list = [], []
            for k in range(3):
                base = k * seg_len_tot + pad
                xi = x_strip_t[base : base + enc_len].unsqueeze(0).expand(m, -1)
                yo = torch.empty((m, enc_len), dtype=torch.float32, device=dev)
                for j, aid in enumerate(aids):
                    sh = int(lags[aid]) - args.target_lag
                    src = base + sh
                    yo[j] = (y_b[j, src : src + enc_len] * float(scales[aid] * pols[aid])).clamp(-4.0, 4.0)
                ctx_in_list.append(xi)
                ctx_out_list.append(yo)

            ctx_in = torch.stack(ctx_in_list, dim=1)   # (m, 3, enc_len)
            ctx_out = torch.stack(ctx_out_list, dim=1) # (m, 3, enc_len)
            if z_table_map is not None:
                z_b = np.stack([z_table_map[aid] for aid in aids], axis=0).astype(np.float32)
            else:
                z_b = model.encode(ctx_in.float(), ctx_out.float()).cpu().numpy().astype(np.float32)
            z_all[s0:s1] = z_b

            # Gain/distortion score proxy from output crest reduction + 1.8-7.5 kHz harmonic ratio
            xo_np = ctx_in[:, 0].cpu().numpy()
            yo_np = ctx_out[:, 0].cpu().numpy()
            freqs = np.fft.rfftfreq(16384, d=1.0 / 48000.0)
            hf_m = (freqs >= 1800) & (freqs <= 7500)
            lo_m = freqs >= 60
            for j in range(m):
                c_in = float(np.percentile(np.abs(xo_np[j]), 99.5) / (np.sqrt(np.mean(xo_np[j] ** 2)) + 1e-6))
                c_out = float(np.percentile(np.abs(yo_np[j]), 99.5) / (np.sqrt(np.mean(yo_np[j] ** 2)) + 1e-6))
                sp = np.abs(np.fft.rfft(yo_np[j, :16384])) ** 2
                hf = float(sp[hf_m].sum() / (sp[lo_m].sum() + 1e-12))
                g_raw[s0 + j] = (c_in - c_out) + 4.0 * np.log10(hf + 1e-4)

            if (s1 % 256 == 0) or s1 == n_sel:
                print(f"  Encoded {s1}/{n_sel} amps", flush=True)

    g_min, g_max = float(np.percentile(g_raw, 3)), float(np.percentile(g_raw, 97))
    gain_scores = np.clip((g_raw - g_min) / max(g_max - g_min, 1e-5), 0.0, 1.0).astype(np.float32)

    # Sort presets cleanly from Clean -> High-Gain so List view & corners are intuitive!
    sort_ord = np.argsort(g_raw)
    selected_indices = [selected_indices[i] for i in sort_ord]
    z_all = z_all[sort_ord]
    gain_scores = gain_scores[sort_ord]

    # Optional real-guitar loudness auto-leveling for BOTH Universal NAM3 (`out_trim`) and Ref A2 Bank (`ref_scales`)!
    out_trims = np.ones(n_sel, dtype=np.float32)
    ref_scales_out = np.array([float(scales[aid]) for aid in selected_indices], dtype=np.float32)
    if args.level_di is not None and args.level_di.exists():
        di_lvl, _ = sf.read(str(args.level_di), dtype="float32")
        if di_lvl.ndim > 1:
            di_lvl = di_lvl.mean(axis=-1)
        # Take a representative 1.5s active guitar riff slice (skipping initial silence if any)
        lvl_len = min(72_000, max(16_384, len(di_lvl) - A2_TEACHER_RF - 256))
        best_s = A2_TEACHER_RF
        best_e = -1.0
        for cand_s in range(A2_TEACHER_RF, max(A2_TEACHER_RF + 1, len(di_lvl) - lvl_len - 128), 24_000):
            e = float(np.mean(di_lvl[cand_s : cand_s + lvl_len] ** 2))
            if e > best_e:
                best_e, best_s = e, cand_s
        x_lvl_strip = torch.from_numpy(di_lvl[best_s - A2_TEACHER_RF : best_s + lvl_len + 128].astype(np.float32)).to(dev)
        x_lvl_in = x_lvl_strip[A2_TEACHER_RF : A2_TEACHER_RF + lvl_len]
        rf_dec = dec.receptive_field
        lvl_bs = 64 if dev.type == "cuda" else 16
        rms_u_all = np.zeros(n_sel, dtype=np.float32)
        rms_r_all = np.zeros(n_sel, dtype=np.float32)
        print(f"[Auto-Level] Measuring real-guitar RMS across {n_sel} amps on {args.level_di.name} (target={args.target_rms:.2f} RMS)...", flush=True)
        for s0 in range(0, n_sel, lvl_bs):
            s1 = min(n_sel, s0 + lvl_bs)
            m = s1 - s0
            aids_b = selected_indices[s0:s1]
            zb_t = torch.from_numpy(z_all[s0:s1]).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                yu = dec(x_lvl_in.unsqueeze(0).expand(m, -1), zb_t)
            yu = torch.nan_to_num(yu.float(), nan=0.0, posinf=4.0, neginf=-4.0)[:, rf_dec:]
            ru = torch.sqrt(yu.square().mean(dim=-1) + 1e-8).cpu().numpy()
            rms_u_all[s0:s1] = ru

            # Also measure raw Reference A2 teacher RMS on the EXACT same real guitar slice!
            w_b = weights_fp16[aids_b].to(dev)
            yr = run_packed_a2_teachers(w_b, x_lvl_strip.unsqueeze(0).expand(m, -1), use_fp16=(dev.type == "cuda"))
            bad = ~torch.isfinite(yr).all(dim=1)
            if bool(bad.any()):
                bi = torch.nonzero(bad, as_tuple=False).squeeze(-1)
                yr[bi] = run_packed_a2_teachers(w_b[bi], x_lvl_strip.unsqueeze(0).expand(len(bi), -1), use_fp16=False)
            yr = torch.nan_to_num(yr.float(), nan=0.0, posinf=4.0, neginf=-4.0)
            for j, aid in enumerate(aids_b):
                src = A2_TEACHER_RF + int(lags[aid]) - args.target_lag
                seg = yr[j, src + rf_dec : src + lvl_len]
                rms_r_all[s0 + j] = float(torch.sqrt(seg.square().mean() + 1e-8).item())

        out_trims = np.clip(float(args.target_rms) / np.maximum(rms_u_all, 0.015), 0.15, 5.0).astype(np.float32)
        ref_scales_out = np.clip(float(args.target_rms) / np.maximum(rms_r_all, 0.005), 0.05, 25.0).astype(np.float32)
        print(
            f"[Auto-Level] Done! Raw Univ RMS p05/p50/p95 = "
            f"{np.percentile(rms_u_all, 5):.3f}/{np.percentile(rms_u_all, 50):.3f}/{np.percentile(rms_u_all, 95):.3f} -> "
            f"trimmed to {args.target_rms:.2f} (trim p05/p50/p95 = "
            f"{np.percentile(out_trims, 5):.2f}/{np.percentile(out_trims, 50):.2f}/{np.percentile(out_trims, 95):.2f}x)",
            flush=True,
        )

    umap_xy = compute_2d_umap(z_all, gain_scores, seed=42)

    corners = [
        max(0, int(0.05 * (n_sel - 1))),
        max(0, int(0.35 * (n_sel - 1))),
        max(0, int(0.70 * (n_sel - 1))),
        max(0, int(0.95 * (n_sel - 1))),
    ]
    cabs = load_cabs_for_firmware(args.ir_dir, max_taps=512)

    flags = 0
    if cfg.use_layer1x1_post_film: flags |= FLAG_LAYER1X1_POST_FILM
    if cfg.use_head_film:          flags |= FLAG_HEAD_FILM
    if cfg.use_input_gain_film:    flags |= FLAG_INPUT_GAIN_FILM
    if cfg.use_hyper_head:         flags |= FLAG_HYPER_HEAD
    if cfg.bounded_hyper:          flags |= FLAG_BOUNDED_HYPER
    if getattr(cfg, "use_rechannel_film", False): flags |= FLAG_RECHANNEL_FILM

    # 1. Write v4 .nam3 bundle (UMAP coordinates + optional CondConv full-rank basis bank!)
    basis_k = int(getattr(cfg, "hyper_basis_k", 0))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dec_cpu = dec.cpu()
    with open(args.out, "wb") as f:
        header = struct.pack(
            "<15I2f",
            NAM3_MAGIC, NAM3_VERSION,
            int(cfg.channels), int(cfg.num_layers), int(cfg.head_kernel_size),
            int(cfg.emb_dim), int(cfg.film_hidden_dim), int(cfg.hyper_1x1_rank),
            int(flags), n_sel, len(cabs),
            corners[0], corners[1], corners[2], corners[3],
            float(cfg.negative_slope), float(dec_cpu.head_scale.detach().item()),
        )
        f.write(header)
        f.write(struct.pack(
            "<I3f",
            int(getattr(cfg, "hyper_conv_rank", 0)),
            float(getattr(cfg, "hyper_1x1_cap", 0.20)),
            float(getattr(cfg, "hyper_conv_cap", 0.35)),
            float(getattr(cfg, "hyper_head_cap", 0.20)),
        ))
        f.write(struct.pack(
            "<I3f",
            basis_k,
            float(getattr(cfg, "basis_conv_cap", 0.85)),
            float(getattr(cfg, "basis_1x1_cap", 0.85)),
            float(getattr(cfg, "basis_alpha_cap", 2.0)),
        ))

        _write_f32(f, dec_cpu.rechannel.weight.detach().numpy().reshape(-1))
        for i in range(cfg.num_layers):
            _write_f32(f, dec_cpu.convs[i].weight.detach().numpy())
            _write_f32(f, dec_cpu.convs[i].bias.detach().numpy())
            _write_f32(f, dec_cpu.input_mixins[i].weight.detach().numpy().reshape(-1))
            _write_f32(f, dec_cpu.layer1x1s[i].weight.detach().numpy().reshape(cfg.channels, cfg.channels))
            _write_f32(f, dec_cpu.layer1x1s[i].bias.detach().numpy())
        _write_f32(f, dec_cpu.head.weight.detach().numpy().reshape(cfg.channels, cfg.head_kernel_size))
        _write_f32(f, dec_cpu.head.bias.detach().numpy().reshape(1))

        proj = dec_cpu.film_projector
        for layer in (proj.trunk[0], proj.trunk[1], proj.trunk[3], proj.trunk[4], proj.out_proj):
            _write_f32(f, layer.weight.detach().numpy())
            _write_f32(f, layer.bias.detach().numpy())
        if int(cfg.hyper_1x1_rank) > 0:
            for layer in (proj.hyper_u, proj.hyper_v):
                _write_f32(f, layer.weight.detach().numpy())
                _write_f32(f, layer.bias.detach().numpy())
        if int(getattr(cfg, "hyper_conv_rank", 0)) > 0:
            for layer in (proj.conv_u, proj.conv_v):
                _write_f32(f, layer.weight.detach().numpy())
                _write_f32(f, layer.bias.detach().numpy())
        if basis_k > 0:
            for i in range(cfg.num_layers):
                _write_f32(f, proj.conv_bases[i].detach().numpy())
            _write_f32(f, proj.l1x1_bases.detach().numpy())
            _write_f32(f, proj.head_bases.detach().numpy())

        for k, aid in enumerate(selected_indices):
            unseen_flag = 1 if tone_ids[aid] in val_tones else 0
            f.write(_pack_str(titles[aid], 48))
            f.write(struct.pack("<Iffff", unseen_flag, float(gain_scores[k]), float(umap_xy[k, 0]), float(umap_xy[k, 1]), float(out_trims[k])))
            _write_f32(f, z_all[k])

        for cname, ir in cabs:
            f.write(_pack_str(cname, 32))
            f.write(struct.pack("<I", len(ir)))
            _write_f32(f, ir)

    print(f"Wrote v{NAM3_VERSION} UMAP bundle: {args.out} ({args.out.stat().st_size / (1024*1024):.1f} MB, {n_sel} amps)", flush=True)

    # 2. Write sidecar ref_a2_bank.bin (`NAMR` v1) for live A/B comparison against Original A2 NAM!
    args.ref_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.ref_out, "wb") as rf:
        rf.write(struct.pack("<3Ii", NAMR_MAGIC, NAMR_VERSION, n_sel, int(args.target_lag)))
        for k, aid in enumerate(selected_indices):
            rf.write(struct.pack("<iff", int(lags[aid]), float(pols[aid]), float(ref_scales_out[k])))
            w_u16 = weights_fp16[aid].numpy().view(np.uint16)
            rf.write(np.ascontiguousarray(w_u16, dtype="<u2").tobytes())

    print(f"Wrote Reference A2 A/B bank: {args.ref_out} ({args.ref_out.stat().st_size / (1024*1024):.1f} MB, {n_sel} teachers)", flush=True)


if __name__ == "__main__":
    main()
