#!/usr/bin/env python3
"""Generate the interactive HTML5 UMAP Amp Galaxy + Live A/B Audio + Waveform Comparison demo.

Outputs into `--out-dir` (e.g. `docs/assets/nam3_demo/`):
  - `umap_data.json`:
      * `all_amps`: compact array of all ~3,258 amps `[x, y, gain, name]` (~70 KB gzipped)
      * `featured`: 64 farthest-point-sampled playable amps across the entire 2D UMAP galaxy,
        each with `id`, `idx`, `name`, `x`, `y`, `gain`, `shesr_db`, `mrstft`,
        `audio_univ`, `audio_orig`,
        `macro_univ`, `macro_orig` (320-bin RMS/peak envelope over the ~4s power-chord loop),
        `micro_univ`, `micro_orig` (360-sample zoomed ~7.5 ms chord transient waveform overlay!)
  - `audio/amp_XX_univ.mp3` & `audio/amp_XX_orig.mp3`:
      * 96 kbps mono MP3 (~48 KB each), phase-aligned, loudness-matched (-14 dBFS),
        processed through a real 4x12 Cab IR (`Mesa V30 4x12.wav`) + gentle mastering limiter!
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import fftconvolve

from nam3.dsp.effects import load_cabinet_ir_folder
from nam3.models.film_a2_wavenet import FiLMA2Config, FiLMA2WaveNet
from nam3.models.losses import MultiResolutionSTFTLoss, shift_invariant_esr_per_example
from nam3.train.onthefly_teacher import A2_TEACHER_RF, run_packed_a2_teachers


def parse_nam3_presets(nam3_path: Path) -> list[dict]:
    """Read preset metadata (name, unseen, gain, umap_x, umap_y, out_trim, z) directly from v4/v5 .nam3."""
    with open(nam3_path, "rb") as f:
        hdr = struct.unpack("<15I2f", f.read(15 * 4 + 8))
        magic, ver, ch, n_layers, head_k, emb_dim, hid, h1_rank, flags, n_presets, n_cabs = hdr[:11]
        assert magic == 0x334D414E, f"Bad magic 0x{magic:08x}"
        hc_rank = 0
        if ver >= 2:
            hc_rank = struct.unpack("<I3f", f.read(16))[0]
        basis_k = 0
        if ver >= 4:
            basis_k = struct.unpack("<I", f.read(4))[0]
        if ver >= 5:
            f.read(8)  # basis_conv_cap, basis_1x1_cap
        if ver >= 6:
            f.read(4)  # basis_alpha_cap

        # Skip base WaveNet weights
        ks = [6] * 14 + [15, 15] + [6] * 7
        f.seek(ch * 4, 1)  # rechannel
        for k in ks:
            f.seek((ch * ch * k + ch + ch + ch * ch + ch) * 4, 1)
        f.seek((ch * head_k + 1) * 4, 1)

        # Skip projector weights
        n_pre = 2 * n_layers * ch
        n_post = (2 * n_layers * ch) if (flags & 1) else 0
        n_head = 2 if (flags & 2) else 0
        n_in = 1 if (flags & 4) else 0
        n_rech = ch if (flags & 32) else 0
        n_hhead = (ch * head_k + 1) if (flags & 8) else 0
        n_cextra = (2 * n_layers * ch) if (hc_rank > 0 or basis_k > 0) else 0
        n_balpha = (2 * n_layers * basis_k + basis_k) if basis_k > 0 else 0
        total_out = n_pre + n_post + n_head + n_in + n_rech + n_hhead + n_cextra + n_balpha

        skip_f = (
            hid * emb_dim + hid + hid + hid
            + hid * hid + hid + hid + hid
            + total_out * hid + total_out
        )
        if h1_rank > 0:
            n_uv = n_layers * ch * h1_rank
            skip_f += 2 * (n_uv * hid + n_uv)
        if hc_rank > 0:
            n_cu = n_layers * ch * hc_rank
            n_cv = sum(hc_rank * ch * k for k in ks)
            skip_f += (n_cu * hid + n_cu) + (n_cv * hid + n_cv)
        if basis_k > 0:
            for k in ks:
                skip_f += basis_k * ch * ch * k
            skip_f += n_layers * basis_k * ch * ch + basis_k * ch * head_k
        f.seek(skip_f * 4, 1)

        presets = []
        for i in range(n_presets):
            raw_name = f.read(48)
            name = raw_name.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
            unseen, gain = struct.unpack("<If", f.read(8))
            ux, uy = struct.unpack("<2f", f.read(8)) if ver >= 3 else (gain, 0.5)
            out_trim = struct.unpack("<f", f.read(4))[0] if ver >= 5 else 1.0
            z = np.frombuffer(f.read(emb_dim * 4), dtype="<f4").copy()
            presets.append(
                {
                    "idx": i,
                    "name": name,
                    "unseen": int(unseen),
                    "gain": float(gain),
                    "x": float(ux),
                    "y": float(uy),
                    "out_trim": float(out_trim),
                    "z": z,
                }
            )
    return presets


def load_ref_a2_entries(ref_path: Path) -> tuple[int, list[dict]]:
    """Load ref_a2_bank.bin (exact calibrated Original A2 teacher per preset index!)."""
    with open(ref_path, "rb") as f:
        magic, ver, n_ref, target_lag = struct.unpack("<3Ii", f.read(16))
        assert magic == 0x524D414E, f"Bad NAMR magic 0x{magic:08x}"
        # Total remaining bytes / n_ref -> bytes per entry (12 header + fp16 weights)
        cur = f.tell()
        f.seek(0, 2)
        rem = f.tell() - cur
        f.seek(cur)
        stride = rem // n_ref
        n_w = (stride - 12) // 2
        entries = []
        for _ in range(n_ref):
            lag, pol, scale = struct.unpack("<iff", f.read(12))
            w_u16 = np.frombuffer(f.read(n_w * 2), dtype="<u2").copy()
            entries.append({"lag": int(lag), "pol": float(pol), "scale": float(scale), "w_u16": w_u16})
    return target_lag, entries


def farthest_point_sample(coords: np.ndarray, k: int, seed_idx: int = 0) -> list[int]:
    """Select `k` evenly distributed points across the 2D UMAP manifold."""
    n = len(coords)
    k = min(k, n)
    selected = [seed_idx]
    min_d2 = np.sum((coords - coords[seed_idx]) ** 2, axis=1)
    for _ in range(1, k):
        nxt = int(np.argmax(min_d2))
        selected.append(nxt)
        d2 = np.sum((coords - coords[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return selected


def soft_limit(y: np.ndarray, ceiling: float = 0.92) -> np.ndarray:
    """Gentle mastering soft-clipper so MP3 encoding never clips."""
    knee = 0.80
    ay = np.abs(y)
    out = y.copy()
    m = ay > knee
    if np.any(m):
        hr = ceiling - knee
        out[m] = np.sign(y[m]) * (knee + hr * np.tanh((ay[m] - knee) / hr))
    return out.astype(np.float32)


def encode_mp3(wav: np.ndarray, sr: int, out_mp3: Path, bitrate: str = "96k") -> None:
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(wav, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype("<i2").tobytes()
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
        "-codec:a", "libmp3lame", "-b:a", bitrate, "-q:a", "4",
        str(out_mp3),
    ]
    subprocess.run(cmd, input=pcm16, check=True)


def extract_macro_envelope(y: np.ndarray, n_bins: int = 320) -> list[float]:
    """Symmetric signed peak/RMS envelope for clean waveform overview display."""
    edges = np.linspace(0, len(y), n_bins + 1, dtype=np.int64)
    vals = []
    for i in range(n_bins):
        seg = y[edges[i] : edges[i + 1]]
        vals.append(round(float(np.max(np.abs(seg))) if len(seg) else 0.0, 4))
    return vals


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description="Build interactive UMAP Audio & Waveform Demo for portfolio blog")
    p.add_argument("--nam3", type=Path, default=Path("data_local/model.nam3"))
    p.add_argument("--ref-bank", type=Path, default=Path("data_local/ref_a2_bank.bin"))
    p.add_argument("--ckpt", type=Path, default=Path("data_local/runs/allamps_autodec_d128_M48_smooth/best.pt"))
    p.add_argument("--di", type=Path, default=Path("data_local/di_loops/01_power_chords.wav"))
    p.add_argument("--ir-dir", type=Path, default=Path("data_local/irs"))
    p.add_argument("--out-dir", type=Path, default=Path("docs/assets/nam3_demo"))
    p.add_argument("--num-featured", type=int, default=64)
    p.add_argument("--start-sec", type=float, default=4.455, help="Exact bar-1 beat-1 pre-attack start time (s)")
    p.add_argument("--clip-sec", type=float, default=3.376, help="Exact musical 2-bar 4/4 loop duration (s)")
    p.add_argument("--model-label", type=str, default="")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    dev = torch.device(args.device)
    presets = parse_nam3_presets(args.nam3)
    target_lag, ref_entries = load_ref_a2_entries(args.ref_bank)
    assert len(presets) == len(ref_entries), f"Mismatch {len(presets)} vs {len(ref_entries)}"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = FiLMA2Config(**ck["decoder_cfg"])
    dec = FiLMA2WaveNet(cfg).to(dev).eval()
    dec.load_state_dict(ck["decoder"])
    model_label = args.model_label.strip() or f"CondConv-{cfg.basis_k} (Ep {ck.get('epoch', '?')})"
    mrstft = MultiResolutionSTFTLoss().to(dev)
    rf = dec.receptive_field

    # Load punchy 4.0s power-chord loop from real guitar DI
    sr = 48_000
    di, sr_read = sf.read(str(args.di), dtype="float32")
    assert sr_read == sr
    if di.ndim > 1:
        di = di.mean(axis=-1)
    clip_n = int(round(args.clip_sec * sr))
    pad = A2_TEACHER_RF
    tail = 512
    # Start at exact bar-1 beat-1 pre-attack time so looping locks cleanly to 4/4!
    start_s = max(pad, int(round(args.start_sec * sr)))
    if start_s + clip_n + tail > len(di):
        start_s = pad
    x_strip = di[start_s - pad : start_s + clip_n + tail].astype(np.float32)
    x_in_full = x_strip[pad - rf : pad + clip_n + 256]  # includes RF warm-up + 5ms loop-wrap tail!

    # Load real 4x12 guitar cabinet IR (prefer Mesa V30 4x12 or Marshall 1960 Greenback)
    cabs = load_cabinet_ir_folder(args.ir_dir, sr=sr, max_len=512)
    cab_name, cab_ir = next(
        ((lbl, ir) for _k, (lbl, ir) in cabs.items() if "mesa" in lbl.lower() or "greenback" in lbl.lower()),
        next(iter(cabs.values())),
    )
    cab_ir = np.asarray(cab_ir, dtype=np.float32)
    print(f"Using Cab IR: '{cab_name}' ({len(cab_ir)} taps) | DI: {args.di.name} ({args.clip_sec:.1f}s @ {sr} Hz)", flush=True)

    # Farthest-point sample `num_featured` diverse amps across the 2D UMAP (avoiding duplicate names)
    coords = np.array([[pr["x"], pr["y"]] for pr in presets], dtype=np.float64)
    # Seed at a clean amp near left edge
    seed_i = int(np.argmin(coords[:, 0]))
    cand_ids = farthest_point_sample(coords, min(len(presets), args.num_featured * 2), seed_idx=seed_i)
    feat_ids = []
    seen_names = set()
    for idx in cand_ids:
        nm = presets[idx]["name"]
        if nm in seen_names:
            continue
        seen_names.add(nm)
        feat_ids.append(idx)
        if len(feat_ids) >= args.num_featured:
            break
    # Sort featured by gain_score (clean -> metal)
    feat_ids.sort(key=lambda i: presets[i]["gain"])
    print(f"Selected {len(feat_ids)} diverse featured amps across all {len(presets)} UMAP presets!", flush=True)

    # Find the punchiest 7.5 ms (360-sample) chord attack window in the DI for zoomed waveform comparison!
    win_micro = 360
    env_di = np.convolve(np.abs(di[start_s : start_s + clip_n]), np.ones(480) / 480.0, mode="same")
    # Pick a strong sustained chord body (~40 ms after strongest pick attack so nonlinear clipping is crystal clear)
    peak_pos = int(np.argmax(env_di[4800 : clip_n - 4800])) + 4800
    micro_start = min(clip_n - win_micro - 64, peak_pos + 1200)

    audio_dir = args.out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    x_strip_t = torch.from_numpy(x_strip).to(dev)
    x_in_t = torch.from_numpy(x_in_full).to(dev)

    featured_json = []
    xfade_n = 144  # 3ms equal-power seamless wrap crossfade (zero click, zero rhythmic dip!)
    t_xf = np.linspace(0.0, 0.5 * np.pi, xfade_n, dtype=np.float32)
    xf_in = np.sin(t_xf) ** 2
    xf_out = np.cos(t_xf) ** 2

    bs = 16 if dev.type == "cuda" else 8
    for b0 in range(0, len(feat_ids), bs):
        b1 = min(len(feat_ids), b0 + bs)
        chunk = feat_ids[b0:b1]
        m = len(chunk)

        # 1. Universal NAM3 batch forward
        z_b = torch.from_numpy(np.stack([presets[i]["z"] for i in chunk], axis=0)).to(dev)
        yu_full = dec(x_in_t.unsqueeze(0).expand(m, -1), z_b)[:, rf:].float()  # (m, clip_n)

        # 2. Original Standard A2 NAM batch forward
        w_u16 = np.stack([ref_entries[i]["w_u16"] for i in chunk], axis=0)
        w_fp16 = torch.from_numpy(w_u16.view(np.float16)).to(dev)
        yr_strip = run_packed_a2_teachers(w_fp16, x_strip_t.unsqueeze(0).expand(m, -1), use_fp16=(dev.type == "cuda"))
        bad = ~torch.isfinite(yr_strip).all(dim=1)
        if bool(bad.any()):
            bi = torch.nonzero(bad, as_tuple=False).squeeze(-1)
            yr_strip[bi] = run_packed_a2_teachers(w_fp16[bi], x_strip_t.unsqueeze(0).expand(len(bi), -1), use_fp16=False)
        yr_strip = torch.nan_to_num(yr_strip.float(), nan=0.0, posinf=4.0, neginf=-4.0)

        for j, idx in enumerate(chunk):
            pr = presets[idx]
            re = ref_entries[idx]
            src = pad + re["lag"] - target_lag
            yr_dry = (yr_strip[j, src : src + clip_n + xfade_n] * float(re["scale"] * re["pol"])).clamp(-4.0, 4.0)
            yu_dry = (yu_full[j, : clip_n + xfade_n] * float(pr["out_trim"])).clamp(-4.0, 4.0)

            # Match dry RMS tightly on main loop [0:clip_n] so ESR and waveform overlay are pure shape/timbre comparison!
            ru = float(torch.sqrt(yu_dry[:clip_n].square().mean() + 1e-8).item())
            rr = float(torch.sqrt(yr_dry[:clip_n].square().mean() + 1e-8).item())
            yu_lvl = yu_dry * (0.20 / max(ru, 1e-4))
            yr_lvl = yr_dry * (0.20 / max(rr, 1e-4))

            # Measure exact shift-invariant ESR & MR-STFT (on dry amp output) + find optimal integer shift for clean overlay!
            esr_s, best_sh_t = shift_invariant_esr_per_example(yu_lvl[None, :clip_n], yr_lvl[None, :clip_n], max_shift=4)
            shesr_db = float(10.0 * np.log10(max(float(esr_s.item()), 1e-12)))
            stft_val = float(mrstft(yu_lvl[None, :clip_n], yr_lvl[None, :clip_n]).item())
            sh = int(best_sh_t.item())

            yu_np = yu_lvl.cpu().numpy()
            yr_np = yr_lvl.cpu().numpy()
            if sh > 0:
                yu_np = np.concatenate([yu_np[sh:], np.zeros(sh, dtype=np.float32)])
            elif sh < 0:
                yu_np = np.concatenate([np.zeros(-sh, dtype=np.float32), yu_np[:sh]])

            # Apply real 4x12 Cabinet IR to BOTH (so listening sounds like a real studio guitar amp!)
            yu_cab_ext = fftconvolve(yu_np, cab_ir, mode="full")[: clip_n + xfade_n].astype(np.float32)
            yr_cab_ext = fftconvolve(yr_np, cab_ir, mode="full")[: clip_n + xfade_n].astype(np.float32)
            # Re-level post-cab cleanly to -14 dBFS (0.20 RMS) + soft limit
            yu_cab_ext = soft_limit(yu_cab_ext * (0.20 / max(float(np.sqrt(np.mean(yu_cab_ext[:clip_n] ** 2))), 1e-4)))
            yr_cab_ext = soft_limit(yr_cab_ext * (0.20 / max(float(np.sqrt(np.mean(yr_cab_ext[:clip_n] ** 2))), 1e-4)))
            # Seamless 3ms wrap-around crossfade: fold continuation [clip_n:clip_n+xfade_n] into [0:xfade_n]
            yu_cab = yu_cab_ext[:clip_n].copy()
            yr_cab = yr_cab_ext[:clip_n].copy()
            yu_cab[:xfade_n] = yu_cab[:xfade_n] * xf_in + yu_cab_ext[clip_n : clip_n + xfade_n] * xf_out
            yr_cab[:xfade_n] = yr_cab[:xfade_n] * xf_in + yr_cab_ext[clip_n : clip_n + xfade_n] * xf_out

            fid = b0 + j
            fn_u = f"amp_{fid:02d}_univ.mp3"
            fn_o = f"amp_{fid:02d}_orig.mp3"
            encode_mp3(yu_cab, sr, audio_dir / fn_u, bitrate="96k")
            encode_mp3(yr_cab, sr, audio_dir / fn_o, bitrate="96k")

            # Normalize micro-waveform display to [-1, 1] using joint peak for crisp visual comparison
            mu = yu_cab[micro_start : micro_start + win_micro]
            mo = yr_cab[micro_start : micro_start + win_micro]
            mpk = max(float(np.max(np.abs(mu))), float(np.max(np.abs(mo))), 1e-4)

            featured_json.append(
                {
                    "id": fid,
                    "idx": idx,
                    "name": pr["name"],
                    "x": round(pr["x"], 4),
                    "y": round(pr["y"], 4),
                    "gain": round(pr["gain"], 3),
                    "shesr_db": round(shesr_db, 2),
                    "mrstft": round(stft_val, 3),
                    "audio_univ": f"audio/{fn_u}",
                    "audio_orig": f"audio/{fn_o}",
                    "macro_univ": extract_macro_envelope(yu_cab, 300),
                    "macro_orig": extract_macro_envelope(yr_cab, 300),
                    "micro_univ": [round(float(v / mpk), 4) for v in mu],
                    "micro_orig": [round(float(v / mpk), 4) for v in mo],
                }
            )
        print(f"  Rendered {b1}/{len(feat_ids)} featured amps...", flush=True)

    # Compact background starfield for ALL 3,258 amps
    all_amps_compact = [
        [round(pr["x"], 4), round(pr["y"], 4), round(pr["gain"], 3), pr["name"]]
        for pr in presets
    ]

    meta = {
        "total_amps": len(presets),
        "num_featured": len(featured_json),
        "clip_sec": args.clip_sec,
        "sr": sr,
        "cab_ir": cab_name,
        "di_name": args.di.name,
        "model_label": model_label,
        "all_amps": all_amps_compact,
        "featured": featured_json,
    }
    out_json = args.out_dir / "umap_data.json"
    out_json.write_text(json.dumps(meta, separators=(",", ":")))
    tot_mp3_mb = sum(p.stat().st_size for p in audio_dir.glob("*.mp3")) / (1024 * 1024)
    med_esr = float(np.median([f["shesr_db"] for f in featured_json]))
    print(
        f"DONE! Wrote {out_json} ({out_json.stat().st_size / 1024:.1f} KB) + "
        f"{len(featured_json)*2} MP3s ({tot_mp3_mb:.2f} MB) | "
        f"Featured power-chord median shESR = {med_esr:+.2f} dB",
        flush=True,
    )


if __name__ == "__main__":
    main()
