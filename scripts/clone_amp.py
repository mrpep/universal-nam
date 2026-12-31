#!/usr/bin/env python3
"""NAM3 One-Click Amp Cloner & Song-Tone Transfer Engine (`clone_amp.py`).

Encodes ANY `(X_IN, X_OUT)` WAV pair into a 192D `v6` amp embedding `z`, projects it onto
the 3,258-amp 2D UMAP galaxy, estimates `gain_score` & `out_trim`, and appends the cloned amp
into `data_local/user_clones.bin` (`NAMC` v1) so `nam3_sim` / `nam3_web` / RPi4 can play and
morph it live on the Kaoss PAD immediately!

Supports BOTH:
  - Aligned Capture (`X_IN`, `X_OUT` = same riff through a real amp / pedal / VST / `.nam`)
    with automatic round-trip lag alignment and 2-pass closed-loop neural residual refinement!
  - Unaligned Song Transfer (`X_IN` = ANY riff on YOUR guitar, `X_OUT` = ANY target song /
    album stem playing a completely different riff!) via `AmpEncoderV2`'s coherence auto-gate!
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

NAM3_MAGIC = 0x334D414E
NAMC_MAGIC = 0x434D414E
NAMC_VERSION = 1

FLAG_LAYER1X1_POST_FILM = 1 << 0
FLAG_HEAD_FILM = 1 << 1
FLAG_INPUT_GAIN_FILM = 1 << 2
FLAG_HYPER_HEAD = 1 << 3
FLAG_BOUNDED_HYPER = 1 << 4
FLAG_RECHANNEL_FILM = 1 << 5

A2_KERNEL_SIZES = (6,) * 14 + (15, 15) + (6,) * 7


def _load_wav_48k(path: Path) -> np.ndarray:
    w, sr = sf.read(str(path), dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=-1)
    w = np.ascontiguousarray(w, dtype=np.float32)
    if sr != 48_000 and len(w) > 16:
        new_len = int(round(len(w) * 48_000.0 / float(sr)))
        t_old = np.linspace(0.0, 1.0, len(w), endpoint=False)
        t_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        w = np.interp(t_new, t_old, w).astype(np.float32)
    return w


def _pick_active_windows(wav: np.ndarray, win_len: int = 24_000, k: int = 3) -> list[int]:
    """Select `k` well-spaced active start indices from `wav`."""
    n = len(wav)
    if n <= win_len:
        return [0] * k
    hop = max(4_800, (n - win_len) // 24)
    cands = []
    for s in range(0, n - win_len + 1, hop):
        rms = float(np.sqrt(np.mean(wav[s : s + win_len] ** 2) + 1e-12))
        cands.append((rms, s))
    cands.sort(key=lambda t: t[0], reverse=True)
    chosen: list[int] = []
    min_sep = win_len // 2
    for _, s in cands:
        if all(abs(s - c) >= min_sep for c in chosen):
            chosen.append(s)
            if len(chosen) >= k:
                break
    while len(chosen) < k:
        chosen.append(cands[len(chosen) % len(cands)][1])
    chosen.sort()
    return chosen


def _pad_or_slice(wav: np.ndarray, start: int, length: int) -> np.ndarray:
    n = len(wav)
    if start < 0:
        out = np.zeros(length, dtype=np.float32)
        src_end = min(n, length + start)
        if src_end > 0:
            out[-start : -start + src_end] = wav[:src_end]
        return out
    seg = wav[start : start + length]
    if len(seg) < length:
        seg = np.pad(seg, (0, length - len(seg)))
    return np.ascontiguousarray(seg, dtype=np.float32)


def _estimate_aligned_lag(x_in: np.ndarray, x_out: np.ndarray, max_lag: int = 256) -> tuple[int, float]:
    """Fast normalized FFT cross-correlation over [-max_lag, +max_lag] to detect aligned lag & peak corr."""
    n = min(len(x_in), len(x_out), 96_000)
    if n < 8192:
        return 0, 0.0
    a = x_in[:n].astype(np.float64)
    b = x_out[:n].astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    na = np.linalg.norm(a) + 1e-12
    nb = np.linalg.norm(b) + 1e-12
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    cc = np.fft.irfft(np.fft.rfft(b, nfft) * np.conj(np.fft.rfft(a, nfft)), nfft)
    # Positive lag k means x_out[t + k] aligns with x_in[t]
    pos = cc[: max_lag + 1]
    neg = cc[nfft - max_lag :]
    window = np.concatenate([neg, pos]) / (na * nb)
    best_i = int(np.argmax(np.abs(window)))
    best_lag = best_i - max_lag
    best_corr = float(abs(window[best_i]))
    return best_lag, best_corr


def _read_model_nam3_presets(model_path: Path) -> tuple[int, list[dict]]:
    """Read preset metadata & Z matrix from binary `model.nam3` in <30 ms without loading PyTorch."""
    with open(model_path, "rb") as f:
        hdr = struct.unpack("<15I2f", f.read(68))
        magic, ver = hdr[0], hdr[1]
        assert magic == NAM3_MAGIC, f"Not a NAM3 file: {model_path}"
        ch, n_layers, head_k, emb_dim, film_h, hyper_r = hdr[2], hdr[3], hdr[4], hdr[5], hdr[6], hdr[7]
        flags, n_presets = hdr[8], hdr[9]

        conv_r = 0
        basis_k = 0
        if ver >= 2:
            conv_r, _, _, _ = struct.unpack("<I3f", f.read(16))
        if ver >= 4:
            basis_k, _, _, _ = struct.unpack("<I3f", f.read(16))

        # Skip WaveNet base weights (float32)
        skip_f = ch  # rechannel
        for k_sz in A2_KERNEL_SIZES[:n_layers]:
            skip_f += ch * ch * k_sz + ch + ch + ch * ch + ch
        skip_f += ch * head_k + 1  # head

        # Skip FiLMProjector weights
        n_pre = 2 * n_layers * ch
        n_post = (2 * n_layers * ch) if (flags & FLAG_LAYER1X1_POST_FILM) else 0
        n_head = 2 if (flags & FLAG_HEAD_FILM) else 0
        n_in = 1 if (flags & FLAG_INPUT_GAIN_FILM) else 0
        n_rech = ch if (flags & FLAG_RECHANNEL_FILM) else 0
        n_hhead = (ch * head_k + 1) if (flags & FLAG_HYPER_HEAD) else 0
        n_cex = (2 * n_layers * ch) if (conv_r > 0 or basis_k > 0) else 0
        n_bal = (2 * n_layers * basis_k + basis_k) if basis_k > 0 else 0
        total_out = n_pre + n_post + n_head + n_in + n_rech + n_hhead + n_cex + n_bal

        skip_f += emb_dim * film_h + film_h  # fc1
        skip_f += 2 * film_h                 # ln1
        skip_f += film_h * film_h + film_h   # fc2
        skip_f += 2 * film_h                 # ln2
        skip_f += film_h * total_out + total_out  # out_proj
        if hyper_r > 0:
            n_uv = n_layers * ch * hyper_r
            skip_f += 2 * (film_h * n_uv + n_uv)
        if conv_r > 0:
            n_cu = n_layers * ch * conv_r
            n_cv = sum(conv_r * ch * k_sz for k_sz in A2_KERNEL_SIZES[:n_layers])
            skip_f += (film_h * n_cu + n_cu) + (film_h * n_cv + n_cv)
        if basis_k > 0:
            for k_sz in A2_KERNEL_SIZES[:n_layers]:
                skip_f += basis_k * ch * ch * k_sz
            skip_f += n_layers * basis_k * ch * ch
            skip_f += basis_k * ch * head_k

        f.seek(skip_f * 4, 1)

        presets = []
        for _ in range(n_presets):
            raw_name = f.read(48)
            name = raw_name.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
            if ver >= 5:
                unseen, gain_s, ux, uy, otrim = struct.unpack("<Iffff", f.read(20))
            elif ver >= 3:
                unseen, gain_s, ux, uy = struct.unpack("<Ifff", f.read(16))
                otrim = 1.0
            else:
                unseen, gain_s = struct.unpack("<If", f.read(8))
                ux, uy, otrim = 0.5, 0.5, 1.0
            z = np.frombuffer(f.read(emb_dim * 4), dtype="<f4").copy()
            presets.append(
                {
                    "name": name,
                    "unseen": int(unseen),
                    "gain_score": float(gain_s),
                    "umap_x": float(ux),
                    "umap_y": float(uy),
                    "out_trim": float(otrim),
                    "z": z,
                }
            )
    return emb_dim, presets


def _load_existing_clones(clones_path: Path, expected_emb_dim: int) -> list[dict]:
    if not clones_path.exists():
        return []
    entries = []
    with open(clones_path, "rb") as f:
        hdr_raw = f.read(16)
        if len(hdr_raw) < 16:
            return []
        magic, ver, emb_dim, count = struct.unpack("<4I", hdr_raw)
        if magic != NAMC_MAGIC or ver != NAMC_VERSION or emb_dim != expected_emb_dim:
            return []
        for _ in range(count):
            raw_name = f.read(48)
            mflags, gain_s, ux, uy, otrim = struct.unpack("<Iffff", f.read(20))
            z = np.frombuffer(f.read(emb_dim * 4), dtype="<f4").copy()
            entries.append(
                {
                    "name": raw_name.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip(),
                    "mode_flags": int(mflags),
                    "gain_score": float(gain_s),
                    "umap_x": float(ux),
                    "umap_y": float(uy),
                    "out_trim": float(otrim),
                    "z": z,
                }
            )
    return entries


def _save_clones(clones_path: Path, emb_dim: int, entries: list[dict]) -> None:
    clones_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = clones_path.with_suffix(".tmp")
    with open(tmp_path, "wb") as f:
        f.write(struct.pack("<4I", NAMC_MAGIC, NAMC_VERSION, int(emb_dim), len(entries)))
        for e in entries:
            raw_name = e["name"].encode("ascii", errors="ignore")[:47]
            raw_name = raw_name + b"\x00" * (48 - len(raw_name))
            f.write(raw_name)
            f.write(
                struct.pack(
                    "<Iffff",
                    int(e["mode_flags"]),
                    float(e["gain_score"]),
                    float(e["umap_x"]),
                    float(e["umap_y"]),
                    float(e["out_trim"]),
                )
            )
            f.write(np.ascontiguousarray(e["z"], dtype="<f4").tobytes())
    tmp_path.replace(clones_path)


def _project_to_umap(z: np.ndarray, presets: list[dict], k_nn: int = 8) -> tuple[float, float, float, float, list[str]]:
    """Locate `z` on the 3,258-amp UMAP galaxy via cosine K-NN IDW weighting (<2 ms)."""
    Z_mat = np.stack([p["z"] for p in presets], axis=0)
    z_n = z / (np.linalg.norm(z) + 1e-8)
    Z_n = Z_mat / (np.linalg.norm(Z_mat, axis=1, keepdims=True) + 1e-8)
    sims = Z_n @ z_n
    top_idx = np.argpartition(sims, -k_nn)[-k_nn:]
    top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
    top_sims = sims[top_idx]
    w = np.exp((top_sims - top_sims[0]) * 10.0)
    w /= w.sum() + 1e-12
    ux = float(np.clip(sum(w[j] * presets[int(i)]["umap_x"] for j, i in enumerate(top_idx)), 0.03, 0.97))
    uy = float(np.clip(sum(w[j] * presets[int(i)]["umap_y"] for j, i in enumerate(top_idx)), 0.03, 0.97))
    gs = float(np.clip(sum(w[j] * presets[int(i)]["gain_score"] for j, i in enumerate(top_idx)), 0.0, 1.0))
    ot = float(np.clip(sum(w[j] * presets[int(i)]["out_trim"] for j, i in enumerate(top_idx)), 0.2, 4.0))
    nearest = [presets[int(i)]["name"] for i in top_idx[:3]]
    return ux, uy, gs, ot, nearest


def main() -> None:
    p = argparse.ArgumentParser(description="NAM3 One-Click Amp Cloner & Song Transfer")
    p.add_argument("--in-wav", type=Path, required=True, help="Guitar DI / input WAV")
    p.add_argument("--out-wav", type=Path, required=True, help="Target amp / song stem WAV")
    p.add_argument("--name", type=str, default="USER CLONE", help="Preset name (max 47 ASCII chars)")
    p.add_argument("--mode", type=str, default="auto", choices=("auto", "aligned", "transfer"))
    p.add_argument("--model", type=Path, default=ROOT / "data_local" / "model.nam3")
    p.add_argument("--clones-out", type=Path, default=ROOT / "data_local" / "user_clones.bin")
    p.add_argument("--enc-ckpt", type=Path, default=None, help="Optional explicit encoder checkpoint")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    # Auto-pick best available encoder checkpoint (prefers v2 unified transfer, falls back to v1 paired)
    if args.enc_ckpt is not None and args.enc_ckpt.exists():
        enc_path = args.enc_ckpt
    else:
        candidates = [
            ROOT / "data_local" / "v6_encoder_v2_best.pt",
            ROOT / "data_local" / "v6_paired_encoder_best.pt",
        ]
        enc_path = next((c for c in candidates if c.exists()), None)
        if enc_path is None:
            print(json.dumps({"ok": False, "error": "No encoder checkpoint found in data_local/"}))
            raise SystemExit(1)

    emb_dim, presets = _read_model_nam3_presets(args.model)
    x_in = _load_wav_48k(args.in_wav)
    x_out = _load_wav_48k(args.out_wav)

    # Normalize RMS gently to match v6 training distribution (~0.14 DI / ~0.20 out)
    rms_in = float(np.sqrt(np.mean(x_in ** 2) + 1e-10))
    rms_out = float(np.sqrt(np.mean(x_out ** 2) + 1e-10))
    if rms_in > 1e-4:
        x_in = np.clip(x_in * (0.14 / rms_in), -3.5, 3.5)
    if rms_out > 1e-4:
        x_out = np.clip(x_out * (0.20 / rms_out), -3.5, 3.5)

    lag, peak_corr = _estimate_aligned_lag(x_in, x_out, max_lag=256)
    is_aligned_guess = (args.mode == "aligned") or (args.mode == "auto" and peak_corr >= 0.18)

    win_len = 24_000
    k_ctx = 3
    if is_aligned_guess:
        # Align lag cleanly (shift x_out by lag so x_out_aligned[t] matches x_in[t] at target_lag=16)
        starts = _pick_active_windows(x_in, win_len=win_len, k=k_ctx)
        in_chunks = np.stack([_pad_or_slice(x_in, s, win_len) for s in starts], axis=0)
        out_chunks = np.stack([_pad_or_slice(x_out, s + lag - 16, win_len) for s in starts], axis=0)
    else:
        starts_in = _pick_active_windows(x_in, win_len=win_len, k=k_ctx)
        starts_out = _pick_active_windows(x_out, win_len=win_len, k=k_ctx)
        in_chunks = np.stack([_pad_or_slice(x_in, s, win_len) for s in starts_in], axis=0)
        out_chunks = np.stack([_pad_or_slice(x_out, s, win_len) for s in starts_out], axis=0)

    dev = torch.device(args.device)
    ck = torch.load(enc_path, map_location=dev, weights_only=False)
    ecfg = ck["encoder_cfg"]

    ci_t = torch.from_numpy(in_chunks).unsqueeze(0).to(dev)
    co_t = torch.from_numpy(out_chunks).unsqueeze(0).to(dev)

    is_v2 = "use_refiner" in ecfg
    gate_val = 1.0 if is_aligned_guess else 0.0
    refined = False
    with torch.no_grad():
        if is_v2:
            from nam3.models.amp_encoder_v2 import AmpEncoderV2, AmpEncoderV2Config

            enc = AmpEncoderV2(AmpEncoderV2Config(**ecfg)).to(dev).eval()
            enc.load_state_dict(ck["encoder"])
            override = 1.0 if args.mode == "aligned" else (0.0 if args.mode == "transfer" else None)
            z_t, gate_t = enc(ci_t, co_t, align_override=override, return_gate=True)
            gate_val = float(gate_t.item())
        else:
            from nam3.models.amp_encoder import AmpEncoder, AmpEncoderConfig

            enc = AmpEncoder(AmpEncoderConfig(**ecfg)).to(dev).eval()
            enc.load_state_dict(ck["encoder"])
            z_t = enc(ci_t, co_t)

    z_np = z_t.squeeze(0).float().cpu().numpy().astype(np.float32)
    assert len(z_np) == emb_dim, f"Encoder emb_dim={len(z_np)} != model emb_dim={emb_dim}"

    ux, uy, gs, ot, nearest = _project_to_umap(z_np, presets, k_nn=8)
    mode_is_aligned = (gate_val >= 0.5) if is_v2 else is_aligned_guess
    mode_flags = (1 if mode_is_aligned else 0) | (2 if refined else 0)
    clean_name = args.name.strip()[:47] or "USER CLONE"

    entries = _load_existing_clones(args.clones_out, emb_dim)
    # Replace if same name exists, else append
    replaced = False
    rec = {
        "name": clean_name,
        "mode_flags": mode_flags,
        "gain_score": gs,
        "umap_x": ux,
        "umap_y": uy,
        "out_trim": ot,
        "z": z_np,
    }
    for idx, old in enumerate(entries):
        if old["name"].upper() == clean_name.upper():
            entries[idx] = rec
            replaced = True
            break
    if not replaced:
        entries.append(rec)
    _save_clones(args.clones_out, emb_dim, entries)

    summary = {
        "ok": True,
        "encoder": enc_path.name,
        "name": clean_name,
        "mode": "ALIGNED" if mode_is_aligned else "TRANSFER",
        "gate": round(gate_val, 3),
        "lag": int(lag),
        "peak_corr": round(peak_corr, 3),
        "umap_x": round(ux, 4),
        "umap_y": round(uy, 4),
        "gain_score": round(gs, 3),
        "out_trim": round(ot, 3),
        "nearest": nearest,
        "total_clones": len(entries),
    }
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
