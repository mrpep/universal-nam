#!/usr/bin/env python3
"""Quantify Original NAM A2 vs UniversalNAM waveform & timbre distribution diversity.

Measures across 128 diverse unique clean TONE3000 amps:
- 13 physical timbre descriptors (crest factor, envelope dynamic range, skewness,
  kurtosis, spectral centroid, and 8-band octave EQ from 60 Hz to 14 kHz)
- Distribution matching: mean, std, StdRatio (UNIV/ORIG), and Pearson correlation r
- Intrinsic dimensionality (effective rank, d90, d99) of waveforms and 13D timbre
- Pairwise inter-amp separation (how distinct two random amps sound from each other)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from nam3.models.amp_encoder import AmpEncoderConfig
from nam3.models.film_a2_wavenet import FiLMA2Config
from nam3.train.onthefly_teacher import A2_TEACHER_RF, run_packed_a2_teachers
from nam3.train.trainer import UniversalNAM

BAND_EDGES = [60, 120, 250, 500, 1000, 2000, 4000, 8000, 14000]
FEAT_NAMES = [
    "crest_dB", "envDR_dB", "skew", "log_kurt", "cent_kHz",
    "EQ_60-120", "EQ_120-250", "EQ_250-500", "EQ_500-1k",
    "EQ_1k-2k", "EQ_2k-4k", "EQ_4k-8k", "EQ_8k-14k",
]


def extract_timbre(Y: np.ndarray, sr: int = 48_000) -> np.ndarray:
    freqs = np.fft.rfftfreq(4096, d=1.0 / sr)
    win = np.hanning(4096)
    mask_a = (freqs >= 60) & (freqs <= 12000)
    feats = []
    for y in Y:
        rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
        yn = y / rms
        peak = float(np.percentile(np.abs(yn), 99.5))
        crest_db = 20.0 * np.log10(peak + 1e-8)
        skew = float(np.mean(yn ** 3))
        kurt = float(np.log(np.mean(yn ** 4) + 1e-4))
        frames = yn[: (len(yn) // 1200) * 1200].reshape(-1, 1200)
        f_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-8)
        env_dr_db = float(20.0 * np.log10(np.percentile(f_rms, 90) / (np.percentile(f_rms, 10) + 1e-6)))
        nf = len(yn) // 2048 - 1
        spec = np.mean([np.abs(np.fft.rfft(yn[k * 2048 : k * 2048 + 4096] * win)) ** 2 for k in range(nf)], axis=0)
        spec_db = 10.0 * np.log10(spec + 1e-12)
        bands = []
        for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
            m = (freqs >= lo) & (freqs < hi)
            bands.append(float(np.mean(spec_db[m])))
        bands_arr = np.array(bands) - np.mean(bands)
        centroid = float(np.sum(freqs[mask_a] * spec[mask_a]) / (np.sum(spec[mask_a]) + 1e-12))
        feats.append(np.concatenate([[crest_db, env_dr_db, skew, kurt, centroid / 1000.0], bands_arr]))
    return np.array(feats, dtype=np.float64)


def eff_rank_pca(X: np.ndarray) -> tuple[float, int, int]:
    Xc = X - X.mean(0, keepdims=True)
    _, S, _ = np.linalg.svd(Xc, full_matrices=False)
    ev = (S ** 2) / (np.sum(S ** 2) + 1e-12)
    er = float((np.sum(S) ** 2) / (np.sum(S ** 2) + 1e-12))
    d90 = int(np.searchsorted(np.cumsum(ev), 0.90) + 1)
    d99 = int(np.searchsorted(np.cumsum(ev), 0.99) + 1)
    return er, d90, d99


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("data_local/runs/universal_a2_16k_hc8_peak16/best.pt"))
    ap.add_argument("--n-amps", type=int, default=128)
    args = ap.parse_args()

    pack = torch.load("data_local/t3k_all_teachers_fp16.pt", map_location="cpu", weights_only=False)
    cal = np.load("data_local/t3k_all_calib_peak_lag16.npz")
    v3, _ = sf.read("data_local/di_sources/nam_probe/v3_0_0.wav", dtype="float32")
    if v3.ndim > 1:
        v3 = v3.mean(axis=-1)

    valid = cal["valid_mask"] & (cal["lags"] >= -24) & (cal["lags"] <= 55)
    tone_to_idx: dict[str, list[int]] = {}
    for i, (tid, title) in enumerate(zip(pack["tone_ids"], pack["titles"])):
        if valid[i] and "96k" not in title.lower():
            tone_to_idx.setdefault(tid, []).append(i)
    rng = np.random.default_rng(123)
    tids = sorted(tone_to_idx.keys())
    sel_tids = rng.choice(tids, size=min(args.n_amps, len(tids)), replace=False)
    aids = [tone_to_idx[t][0] for t in sel_tids]
    n = len(aids)

    pad = A2_TEACHER_RF
    s_ctx = 22 * 48000
    s_eval = 68 * 48000
    L_ctx = 24000
    L_eval = 48000
    x_ctx = v3[s_ctx - pad : s_ctx + L_ctx + 64]
    x_ev = v3[s_eval - pad : s_eval + L_eval + 64]
    x_cat = np.concatenate([x_ctx, x_ev]).astype(np.float32)

    y_orig = np.zeros((n, L_eval), dtype=np.float32)
    y_ctx = np.zeros((n, L_ctx), dtype=np.float32)
    for b0 in range(0, n, 32):
        b1 = min(n, b0 + 32)
        w = pack["weights_fp16"][aids[b0:b1]]
        yb = run_packed_a2_teachers(w, torch.from_numpy(x_cat)[None].expand(b1 - b0, -1), use_fp16=False).numpy()
        for j in range(b1 - b0):
            aid = aids[b0 + j]
            sh = int(cal["lags"][aid]) - 16
            sc = float(cal["rms_scales"][aid] * cal["polarities"][aid])
            y_ctx[b0 + j] = yb[j, pad + sh : pad + sh + L_ctx] * sc
            o2 = len(x_ctx) + pad + sh
            y_orig[b0 + j] = yb[j, o2 : o2 + L_eval] * sc

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = UniversalNAM(FiLMA2Config(**ck["decoder_cfg"]), AmpEncoderConfig(**ck["encoder_cfg"])).eval()
    model.load_state_dict(ck["model"])
    y_univ = np.zeros((n, L_eval), dtype=np.float32)
    z_all = []
    for b0 in range(0, n, 32):
        b1 = min(n, b0 + 32)
        ci = torch.from_numpy(x_ctx[pad : pad + L_ctx])[None, None].expand(b1 - b0, 1, -1)
        co = torch.from_numpy(y_ctx[b0:b1]).unsqueeze(1)
        z = model.encode(ci, co)
        z_all.append(z.numpy())
        xi = torch.from_numpy(x_ev[pad - 6347 : pad + L_eval])[None].expand(b1 - b0, -1)
        y_univ[b0:b1] = model.decode(xi, z)[:, 6347:].numpy()
    z_mat = np.concatenate(z_all, axis=0)

    F_orig = extract_timbre(y_orig)
    F_univ = extract_timbre(y_univ)

    print(f"=== {n} DIVERSE CLEAN TONE3000 AMPS: ORIGINAL NAM vs UNIVERSAL ({args.ckpt.name}) ===")
    print(f"{'Feature':12s} | {'ORIG mean +/- std':20s} | {'UNIV mean +/- std':20s} | {'StdRatio':8s} | {'Corr(r)':7s}")
    print("-" * 82)
    for k, nm in enumerate(FEAT_NAMES):
        mo, so = F_orig[:, k].mean(), F_orig[:, k].std()
        mu, su = F_univ[:, k].mean(), F_univ[:, k].std()
        r = np.corrcoef(F_orig[:, k], F_univ[:, k])[0, 1]
        print(f"{nm:12s} | {mo:+7.2f} +/- {so:6.2f}   | {mu:+7.2f} +/- {su:6.2f}   | {su / (so + 1e-8):7.2f}x | {r:+6.3f}")

    Fs_o = (F_orig - F_orig.mean(0)) / (F_orig.std(0) + 1e-8)
    Fs_u = (F_univ - F_orig.mean(0)) / (F_orig.std(0) + 1e-8)
    er_wo, d90_wo, d99_wo = eff_rank_pca(y_orig[:, ::4])
    er_wu, d90_wu, d99_wu = eff_rank_pca(y_univ[:, ::4])
    er_to, d90_to, d99_to = eff_rank_pca(Fs_o)
    er_tu, d90_tu, d99_tu = eff_rank_pca(Fs_u)
    er_z, d90_z, d99_z = eff_rank_pca(z_mat)

    print("\n[Intrinsic Dimensionality (eff_rank / d90 / d99)]")
    print(f"  Waveform PCA  : ORIG = ({er_wo:.2f}, d90={d90_wo}, d99={d99_wo})  |  UNIV = ({er_wu:.2f}, d90={d90_wu}, d99={d99_wu})")
    print(f"  Timbre-13D PCA: ORIG = ({er_to:.2f}, d90={d90_to}, d99={d99_to})  |  UNIV = ({er_tu:.2f}, d90={d90_tu}, d99={d99_tu})")
    print(f"  Latent z (64D): UNIV = ({er_z:.2f}, d90={d90_z}, d99={d99_z})")

    pair_o, pair_u, self_esr = [], [], []
    for i in range(n):
        se = np.mean((y_univ[i] - y_orig[i]) ** 2) / (np.mean(y_orig[i] ** 2) + 1e-8)
        self_esr.append(10.0 * np.log10(se + 1e-12))
    for i in range(min(64, n)):
        for j in range(i + 1, min(64, n)):
            eo = np.mean((y_orig[i] - y_orig[j]) ** 2) / (0.5 * (np.mean(y_orig[i] ** 2) + np.mean(y_orig[j] ** 2)) + 1e-8)
            eu = np.mean((y_univ[i] - y_univ[j]) ** 2) / (0.5 * (np.mean(y_univ[i] ** 2) + np.mean(y_univ[j] ** 2)) + 1e-8)
            pair_o.append(10.0 * np.log10(eo + 1e-12))
            pair_u.append(10.0 * np.log10(eu + 1e-12))

    # Pairwise timbre Euclidean distance
    td_o = [float(np.linalg.norm(Fs_o[i] - Fs_o[j])) for i in range(64) for j in range(i + 1, 64)]
    td_u = [float(np.linalg.norm(Fs_u[i] - Fs_u[j])) for i in range(64) for j in range(i + 1, 64)]
    print("\n[Pairwise Inter-Amp Diversity & Self-Reconstruction]")
    print(f"  ORIG pair waveform ESR : median={np.median(pair_o):+.2f} dB (p10={np.percentile(pair_o,10):+.2f}, p90={np.percentile(pair_o,90):+.2f})")
    print(f"  UNIV pair waveform ESR : median={np.median(pair_u):+.2f} dB (p10={np.percentile(pair_u,10):+.2f}, p90={np.percentile(pair_u,90):+.2f})")
    print(f"  Pairwise Timbre-13D L2 : ORIG={np.mean(td_o):.2f} | UNIV={np.mean(td_u):.2f} (ratio={np.mean(td_u)/np.mean(td_o):.2f}x)")
    print(f"  Self-recon ESR (128)   : median={np.median(self_esr):+.2f} dB (p10={np.percentile(self_esr,10):+.2f}, p90={np.percentile(self_esr,90):+.2f})")


if __name__ == "__main__":
    main()
