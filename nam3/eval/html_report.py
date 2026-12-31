"""Self-contained interactive HTML audition report, live Kaoss Pad, pedalboard & WDF Schematic Lab.

Generates a standalone `.html` file (zero external dependencies, works offline via
`file://` in Chrome/Firefox/Edge/Safari and downloadable straight from Colab) featuring:
1. Synchronized looping held-out GuitarJam improvisation DI from the dataset.
2. Live Patchable Web Audio Pedalboard Chain — toggle ON/OFF, reorder pedals (`◀` / `▶`),
   and tweak knobs in real time (CryBaby Wah, WDF Overdrive, WDF Fuzz Face, Real + Synthetic
   Speaker Cabinet IRs, Analog Tape Delay, Chorus, Plate Reverb, plus the live Schematic Lab).
3. Interactive WDF Circuit Schematic Lab — 7 preloaded classic pedal schematics (TS808,
   Boss SD-1, ProCo RAT, Turbo RAT LED, MXR Distortion+, Fuzz Face, CryBaby GCB-95 Wah)
   with clickable SVG components, live R/C/L/diode/symmetry/Vcc modding, real-time
   WDF transfer curve & Bode frequency plots, live audio audition, and C++ `chowdsp_wdf` export.
4. Four Kaoss Pad modes (4-Corner Amp Morph, Gain × Tone `z_ctrl`, Delay Warp, Circuit Bend).
5. Interactive 2D PCA Amp Map + Instant Amp Switcher (Raw DI / GT / FiLM-NAM) + Training Curves.
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from nam3.dsp.effects import load_cabinet_ir_folder, synthesize_cabinet_ir
from nam3.dsp.wdf import CryBabyWah, WDFFuzzFace, WDFOverdrive


def _encode_audio_b64(
    audio: np.ndarray,
    sr: int,
    *,
    audio_format: str = "flac",
) -> tuple[str, str]:
    """Encode mono float32 audio in `[-1, 1]` to base64 and return `(mime, b64)`."""
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -0.999, 0.999)
    buf = io.BytesIO()
    fmt = audio_format.lower()
    if fmt == "flac":
        sf.write(buf, clipped, sr, format="FLAC", subtype="PCM_16")
        mime = "audio/flac"
    elif fmt == "ogg":
        sf.write(buf, clipped, sr, format="OGG", subtype="VORBIS")
        mime = "audio/ogg"
    elif fmt == "wav":
        sf.write(buf, clipped, sr, format="WAV", subtype="PCM_16")
        mime = "audio/wav"
    else:
        raise ValueError(f"Unsupported audio_format={audio_format!r}; use 'flac', 'ogg', or 'wav'.")
    return mime, base64.b64encode(buf.getvalue()).decode("ascii")


def _build_cab_ir_bundle(sr: int, ir_dir: Path | None = None) -> tuple[dict[str, str], list[list[str]]]:
    """Build `{key: wav_b64}` and `[[key, display_label], ...]` from real IRs + synthetic fallbacks."""
    cab_irs: dict[str, str] = {}
    cab_options: list[list[str]] = []

    if ir_dir is not None and Path(ir_dir).exists():
        loaded = load_cabinet_ir_folder(Path(ir_dir), sr=sr, max_len=4096)
        for key, (label, ir) in loaded.items():
            cab_irs[key] = _encode_audio_b64(ir, sr, audio_format="wav")[1]
            cab_options.append([key, f"IR: {label}"])

    synth_presets = [
        ("4x12_v30", "Synth: 4x12 V30 Stack"),
        ("2x12_brit", "Synth: 2x12 Brit Open"),
        ("1x12_tweed", "Synth: 1x12 Tweed"),
    ]
    for preset, label in synth_presets:
        ir = synthesize_cabinet_ir(preset, sr=sr, length=2048)
        peak = float(np.max(np.abs(ir)))
        if peak > 0.92:
            ir = ir / peak * 0.92
        cab_irs[preset] = _encode_audio_b64(ir, sr, audio_format="wav")[1]
        cab_options.append([preset, label])

    return cab_irs, cab_options


def _crossfade_concat(chunks: list[np.ndarray], fade_samples: int = 480) -> np.ndarray:
    """Concatenate 1D audio chunks with short equal-power crossfades at seams."""
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    if len(chunks) == 1:
        return np.asarray(chunks[0], dtype=np.float32).copy()

    out = np.asarray(chunks[0], dtype=np.float32).copy()
    for nxt in chunks[1:]:
        nxt_arr = np.asarray(nxt, dtype=np.float32)
        f = min(fade_samples, len(out) // 4, len(nxt_arr) // 4)
        if f <= 1:
            out = np.concatenate([out, nxt_arr])
            continue
        t = np.linspace(0.0, 0.5 * math.pi, f, dtype=np.float32)
        seam = out[-f:] * np.cos(t) + nxt_arr[:f] * np.sin(t)
        out = np.concatenate([out[:-f], seam, nxt_arr[f:]])
    return out


def _pca_2d(vectors: np.ndarray) -> np.ndarray:
    """Zero-dependency 2D PCA projection `(N, D) -> (N, 2)` normalized to `[-1, 1]`."""
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if x.shape[0] == 1:
        return np.zeros((1, 2), dtype=np.float32)
    centered = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(2, vt.shape[0])
    proj = centered @ vt[:k].T
    if k == 1:
        proj = np.concatenate([proj, np.zeros((x.shape[0], 1), dtype=np.float64)], axis=1)
    max_abs = np.max(np.abs(proj), axis=0, keepdims=True)
    max_abs = np.where(max_abs > 1e-8, max_abs, 1.0)
    return (proj / max_abs).astype(np.float32)


def _select_four_corner_amps(
    embeddings: np.ndarray,
    pca_xy: np.ndarray,
    unseen_mask: np.ndarray,
    gain_scores: np.ndarray,
) -> list[int]:
    n = len(embeddings)
    if n <= 4:
        return [i % n for i in range(4)]

    g = np.asarray(gain_scores, dtype=np.float64)
    g_norm = (g - np.median(g)) / (np.std(g) + 1e-6)
    g_norm = np.clip(g_norm, -2.0, 2.0) / 2.0
    t_axis = pca_xy[:, 1].astype(np.float64)

    unseen_bonus = np.where(unseen_mask, 0.25, 0.0)
    targets = [(-1.0, +0.9), (+1.0, +0.9), (-1.0, -0.9), (+1.0, -0.9)]
    chosen: list[int] = []
    for tx, ty in targets:
        best_idx, best_score = -1, -1e9
        for i in range(n):
            if i in chosen:
                continue
            score = -math.hypot(g_norm[i] - tx, t_axis[i] - ty) + float(unseen_bonus[i])
            if score > best_score:
                best_score = score
                best_idx = i
        chosen.append(best_idx if best_idx >= 0 else 0)
    return chosen


def _select_switcher_amps(
    n_total: int,
    unseen_indices: list[int],
    train_indices: list[int],
    corner_indices: list[int],
    gain_scores: np.ndarray,
    max_amps: int,
) -> list[int]:
    selected: list[int] = []
    for idx in corner_indices:
        if idx not in selected:
            selected.append(idx)
    for idx in sorted(unseen_indices, key=lambda i: float(gain_scores[i])):
        if len(selected) >= max_amps:
            break
        if idx not in selected:
            selected.append(idx)
    remaining = max_amps - len(selected)
    if remaining > 0 and train_indices:
        sorted_train = sorted([i for i in train_indices if i not in selected], key=lambda i: float(gain_scores[i]))
        if len(sorted_train) <= remaining:
            selected.extend(sorted_train)
        else:
            for p in np.linspace(0, len(sorted_train) - 1, remaining, dtype=int):
                selected.append(sorted_train[int(p)])
    return selected[:max_amps]


def _esr_db_np(y_hat: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> float:
    err = float(np.mean((y_hat.astype(np.float64) - y.astype(np.float64)) ** 2))
    sig = float(np.mean(y.astype(np.float64) ** 2)) + eps
    return float(10.0 * math.log10(max(err / sig, 1e-12)))


def _load_padded_input_chunk(bank: Any, chunk_idx: int) -> tuple[np.ndarray, int]:
    meta = bank.di_chunks_meta[chunk_idx]
    pad_rel = meta.get("padded_rel_path")
    pad_samples = int(bank.di_manifest.get("pad_samples", 0))
    if pad_rel:
        pad_path = bank.master_di_dir / pad_rel
        if pad_path.exists():
            wav, _ = sf.read(pad_path, dtype="float32")
            return wav, pad_samples
    return bank.in_chunks[chunk_idx].astype(np.float32, copy=False), 0


def build_interactive_report(
    model: Any,
    bank: Any,
    output_html: Path,
    *,
    metrics_path: Path | None = None,
    ir_dir: Path | None = None,
    device: str | Any = "cuda",
    di_chunk_indices: list[int] | None = None,
    max_amps_in_switcher: int = 16,
    morph_grid_size: int = 5,
    ctrl_grid_size: int = 5,
    enc_samples: int = 24_000,
    k_context: int = 3,
    audio_format: str = "flac",
    title: str = "nam3 — FiLM-NAM Kaoss Pad, Pedalboard & WDF Schematic Lab",
) -> Path:
    """Encode all amps in `bank`, render interactive grids & pre-amp WDF variants, and export HTML."""
    import torch
    from nam3.models.amp_encoder import PHYSICAL_DESCRIPTOR_KEYS

    dev = torch.device(device)
    model = model.to(dev).eval()
    sr = int(bank.sample_rate)
    rf = int(model.decoder.receptive_field)
    lo = int(getattr(bank, "valid_start", 0))
    tail_trim = int(getattr(bank, "valid_tail_trim", 0))

    if di_chunk_indices is None:
        val_pool = list(bank.val_di_indices)
        di_chunk_indices = val_pool[:2] if len(val_pool) >= 2 else val_pool
    di_chunk_indices = [int(c) for c in di_chunk_indices]

    all_di = list(bank.train_di_indices) + list(bank.val_di_indices)
    ctx_candidates = [c for c in bank.val_di_indices if c not in di_chunk_indices]
    if len(ctx_candidates) < k_context:
        ctx_candidates = [c for c in bank.train_di_indices if c not in di_chunk_indices]
    if not ctx_candidates:
        ctx_candidates = all_di
    ctx_ids = [int(ctx_candidates[i % len(ctx_candidates)]) for i in range(k_context)]

    n_amps = len(bank.records)
    val_amp_set = set(int(i) for i in bank.val_amp_indices)
    unseen_mask = np.array([i in val_amp_set for i in range(n_amps)], dtype=bool)

    print(f"[html_report] Encoding all {n_amps} amps using context chunks {ctx_ids}...", flush=True)
    ctx_in_np = np.stack(
        [bank.in_chunks[c][lo : lo + enc_samples].astype(np.float32, copy=False) for c in ctx_ids],
        axis=0,
    )
    ctx_in_t = torch.from_numpy(ctx_in_np).to(dev)

    all_z_list: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, n_amps, 16):
            e = min(n_amps, s + 16)
            outs_b = [
                np.stack(
                    [
                        bank.get_out_chunk(amp_idx, c)[lo : lo + enc_samples].astype(np.float32, copy=False)
                        for c in ctx_ids
                    ],
                    axis=0,
                )
                for amp_idx in range(s, e)
            ]
            ctx_out_t = torch.from_numpy(np.stack(outs_b, axis=0)).to(dev)
            ctx_in_b = ctx_in_t.unsqueeze(0).expand(e - s, -1, -1)
            all_z_list.append(model.encode(ctx_in_b, ctx_out_t).float().cpu().numpy())
    all_z = np.concatenate(all_z_list, axis=0)
    pca_xy = _pca_2d(all_z)

    gain_scores = np.array(
        [float((r.get("descriptors") or {}).get("thd_high_db", -30.0)) for r in bank.records],
        dtype=np.float32,
    )

    corner_indices = _select_four_corner_amps(all_z, pca_xy, unseen_mask, gain_scores)
    switcher_indices = _select_switcher_amps(
        n_amps, list(bank.val_amp_indices), list(bank.train_amp_indices),
        corner_indices, gain_scores, max_amps=max_amps_in_switcher,
    )

    padded_inputs = [_load_padded_input_chunk(bank, c) for c in di_chunk_indices]

    def render_embeddings_on_inputs(z_batch_np: np.ndarray, input_pairs: list[tuple[np.ndarray, int]]) -> np.ndarray:
        m = z_batch_np.shape[0]
        per_chunk_preds: list[np.ndarray] = []
        z_t_all = torch.from_numpy(z_batch_np.astype(np.float32)).to(dev)
        use_amp = dev.type == "cuda"
        has_native_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8
        amp_dtype = torch.bfloat16 if (use_amp and has_native_bf16) else torch.float16

        with torch.no_grad():
            for (x_pad, pad_n), c_idx in zip(input_pairs, di_chunk_indices):
                clean_len = len(bank.in_chunks[c_idx])
                hi = clean_len - tail_trim
                if pad_n < rf:
                    extra = rf - pad_n
                    x_feed = np.concatenate([np.zeros(extra, dtype=np.float32), x_pad])
                    trim_front = pad_n + extra
                else:
                    x_feed = x_pad
                    trim_front = pad_n

                x_t = torch.from_numpy(x_feed).to(dev)
                chunk_out_parts = []
                for s in range(0, m, 16):
                    e = min(m, s + 16)
                    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                        yb = model.decode(x_t.unsqueeze(0).expand(e - s, -1), z_t_all[s:e])
                    chunk_out_parts.append(yb.float().cpu().numpy()[:, trim_front + lo : trim_front + hi])
                per_chunk_preds.append(np.concatenate(chunk_out_parts, axis=0))

        return np.stack(
            [_crossfade_concat([per_chunk_preds[k][i] for k in range(len(di_chunk_indices))]) for i in range(m)],
            axis=0,
        )

    di_improv = _crossfade_concat(
        [bank.in_chunks[c][lo : len(bank.in_chunks[c]) - tail_trim].astype(np.float32, copy=False) for c in di_chunk_indices]
    )

    gt_switcher = {
        amp_idx: _crossfade_concat(
            [bank.get_out_chunk(amp_idx, c)[lo : len(bank.in_chunks[c]) - tail_trim].astype(np.float32, copy=False) for c in di_chunk_indices]
        )
        for amp_idx in switcher_indices
    }

    print(f"[html_report] Rendering {len(switcher_indices)} switcher amps...", flush=True)
    pred_switcher_arr = render_embeddings_on_inputs(all_z[switcher_indices], padded_inputs)
    pred_switcher = {amp_idx: pred_switcher_arr[i] for i, amp_idx in enumerate(switcher_indices)}

    z_tl, z_tr, z_bl, z_br = [all_z[i] for i in corner_indices]
    morph_z_list = [
        (1.0 - u) * (1.0 - v) * z_tl + u * (1.0 - v) * z_tr + (1.0 - u) * v * z_bl + u * v * z_br
        for v in np.linspace(0.0, 1.0, morph_grid_size)
        for u in np.linspace(0.0, 1.0, morph_grid_size)
    ]
    print(f"[html_report] Rendering {morph_grid_size}x{morph_grid_size} 4-corner morph Kaoss Pad...", flush=True)
    morph_audio = render_embeddings_on_inputs(np.stack(morph_z_list, axis=0), padded_inputs)

    # Latent Exploration / Physical Control Kaoss Pad on an UNSEEN amp
    ctrl_base_idx = next((i for i in corner_indices if unseen_mask[i]), None)
    if ctrl_base_idx is None:
        ctrl_base_idx = int(bank.val_amp_indices[0]) if bank.val_amp_indices else 0
    z_base = all_z[ctrl_base_idx].copy()

    ctrl_dim = int(getattr(model.encoder_cfg, "ctrl_dim", 0))
    ctrl_z_list = []
    ctrl_steps = np.linspace(-2.0, 2.0, ctrl_grid_size)
    if ctrl_dim >= len(PHYSICAL_DESCRIPTOR_KEYS):
        idx_thd_hi = PHYSICAL_DESCRIPTOR_KEYS.index("thd_high_db")
        idx_thd_mid = PHYSICAL_DESCRIPTOR_KEYS.index("thd_mid_db")
        idx_slope = PHYSICAL_DESCRIPTOR_KEYS.index("compression_slope")
        idx_eq_lo = PHYSICAL_DESCRIPTOR_KEYS.index("eq_low_rel_db")
        idx_eq_hi = PHYSICAL_DESCRIPTOR_KEYS.index("eq_high_rel_db")
        ctrl_x_label = "Drive / Gain (-2σ → +2σ)"
        ctrl_y_label = "Tone / Brightness (-2σ → +2σ)"
        for tone_sigma in ctrl_steps[::-1]:
            for gain_sigma in ctrl_steps:
                z_mod = z_base.copy()
                z_mod[idx_thd_hi] += float(gain_sigma)
                z_mod[idx_thd_mid] += 0.7 * float(gain_sigma)
                z_mod[idx_slope] -= 0.5 * float(gain_sigma)
                z_mod[idx_eq_hi] += float(tone_sigma)
                z_mod[idx_eq_lo] -= 0.8 * float(tone_sigma)
                ctrl_z_list.append(z_mod)
    else:
        # Pure learned embedding: sweep top 2 PCA axes of the learned latent manifold!
        z_centered = all_z.astype(np.float64) - all_z.mean(axis=0, keepdims=True)
        _, sv, vt = np.linalg.svd(z_centered, full_matrices=False)
        pc1 = (vt[0] * (sv[0] / math.sqrt(max(len(all_z), 1)))).astype(np.float32)
        pc2 = (vt[1] * (sv[1] / math.sqrt(max(len(all_z), 1)))).astype(np.float32) if vt.shape[0] > 1 else np.zeros_like(pc1)
        ctrl_x_label = "Latent PC-1 (-2σ → +2σ)"
        ctrl_y_label = "Latent PC-2 (-2σ → +2σ)"
        for s2 in ctrl_steps[::-1]:
            for s1 in ctrl_steps:
                ctrl_z_list.append(z_base + float(s1) * pc1 + float(s2) * pc2)
    print(f"[html_report] Rendering {ctrl_grid_size}x{ctrl_grid_size} Latent/Control Kaoss Pad...", flush=True)
    ctrl_audio = render_embeddings_on_inputs(np.stack(ctrl_z_list, axis=0), padded_inputs)

    print("[html_report] Rendering true Pre-Amp WDF pedals -> FiLM-NAM amp...", flush=True)
    pre_specs = [
        ("ts_od", "WDF Tube Screamer → Amp", WDFOverdrive(drive=0.72, tone=0.58, level=0.75, diode_type="silicon", sr=sr)),
        ("fuzz_starve", "WDF 4.2V Starved Fuzz → Amp", WDFFuzzFace(fuzz=0.80, v_cc=4.2, tone=0.55, level=0.65, sr=sr)),
        ("auto_wah", "CryBaby Auto-Wah → Amp", CryBabyWah(auto_rate_hz=1.35, q=5.0, mix=0.95, sr=sr)),
    ]
    pre_amp_renders = []
    for key, label, pedal in pre_specs:
        proc_pairs = [(pedal.process(x_pad), pad_n) for (x_pad, pad_n) in padded_inputs]
        pre_amp_renders.append((key, label, render_embeddings_on_inputs(z_base[None, :], proc_pairs)[0]))

    all_peaks = (
        [float(np.max(np.abs(a))) for a in gt_switcher.values()]
        + [float(np.max(np.abs(a))) for a in pred_switcher.values()]
        + [float(np.max(np.abs(morph_audio))), float(np.max(np.abs(ctrl_audio)))]
        + [float(np.max(np.abs(a))) for _, _, a in pre_amp_renders]
    )
    global_scale = max(max(all_peaks), 1e-4) / 0.88
    di_scale = max(float(np.max(np.abs(di_improv))), 1e-4) / 0.72

    def _amp_label(i: int) -> str:
        rec = bank.records[i]
        return str(rec.get("model_name") or rec.get("tone_title") or rec.get("amp_id") or f"Amp {i}")[:48]

    mime, di_b64 = _encode_audio_b64(di_improv / di_scale, sr, audio_format=audio_format)

    switcher_entries = []
    for amp_idx in switcher_indices:
        gt_y, pr_y = gt_switcher[amp_idx], pred_switcher[amp_idx]
        rec = bank.records[amp_idx]
        switcher_entries.append(
            {
                "amp_idx": int(amp_idx),
                "name": _amp_label(amp_idx),
                "gear": str(rec.get("gear") or "amp"),
                "unseen": bool(unseen_mask[amp_idx]),
                "esr_db": round(_esr_db_np(pr_y, gt_y), 2),
                "lag": int(bank.amp_lags[amp_idx]) if hasattr(bank, "amp_lags") else 0,
                "polarity": float(bank.amp_polarities[amp_idx]) if hasattr(bank, "amp_polarities") else 1.0,
                "descriptors": {
                    k: round(float((rec.get("descriptors") or {}).get(k, 0.0)), 2)
                    for k in PHYSICAL_DESCRIPTOR_KEYS
                },
                "gt_b64": _encode_audio_b64(gt_y / global_scale, sr, audio_format=audio_format)[1],
                "pred_b64": _encode_audio_b64(pr_y / global_scale, sr, audio_format=audio_format)[1],
            }
        )

    ctrl_scale = max(float(np.max(np.abs(ctrl_audio))), 1e-4) / 0.85
    morph_b64 = [_encode_audio_b64(morph_audio[i] / global_scale, sr, audio_format=audio_format)[1] for i in range(morph_audio.shape[0])]
    ctrl_b64 = [_encode_audio_b64(ctrl_audio[i] / ctrl_scale, sr, audio_format=audio_format)[1] for i in range(ctrl_audio.shape[0])]
    pre_amp_entries = [
        {"key": k, "label": lbl, "audio_b64": _encode_audio_b64(arr / global_scale, sr, audio_format=audio_format)[1]}
        for k, lbl, arr in pre_amp_renders
    ]

    cab_irs, cab_options = _build_cab_ir_bundle(sr, ir_dir=ir_dir)

    switcher_set = set(switcher_indices)
    map_points = [
        {
            "amp_idx": int(i),
            "name": _amp_label(i),
            "gear": str(bank.records[i].get("gear") or "amp"),
            "unseen": bool(unseen_mask[i]),
            "audible": i in switcher_set,
            "x": round(float(pca_xy[i, 0]), 4),
            "y": round(float(pca_xy[i, 1]), 4),
            "gain": round(float(gain_scores[i]), 2),
        }
        for i in range(n_amps)
    ]

    metrics_rows: list[dict[str, Any]] = []
    if metrics_path is not None and Path(metrics_path).exists():
        for line in Path(metrics_path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                metrics_rows.append(
                    {
                        "epoch": int(r["epoch"]),
                        "train_esr_db": round(float(r["train"]["esr_db"]), 3),
                        "val_seen_esr_db": round(float(r["val_seen_amp_unseen_di"]["esr_db"]), 3),
                        "val_unseen_esr_db": round(float(r["val_unseen_amp_unseen_di"]["esr_db"]), 3),
                        "val_seen_mrstft": round(float(r["val_seen_amp_unseen_di"]["mrstft"]), 4),
                        "val_unseen_mrstft": round(float(r["val_unseen_amp_unseen_di"]["mrstft"]), 4),
                        "desc": round(float(r["train"]["descriptor"]), 4),
                    }
                )
            except Exception:
                continue

    corner_info = [
        {
            "slot": slot,
            "amp_idx": int(idx),
            "name": _amp_label(idx),
            "unseen": bool(unseen_mask[idx]),
            "gear": str(bank.records[idx].get("gear") or "amp"),
            "gain": round(float(gain_scores[idx]), 2),
        }
        for slot, idx in zip(["TL", "TR", "BL", "BR"], corner_indices)
    ]

    payload = {
        "title": title,
        "sample_rate": sr,
        "duration_sec": round(len(di_improv) / sr, 2),
        "audio_mime": mime,
        "di_chunks": di_chunk_indices,
        "di_b64": di_b64,
        "n_total_amps": n_amps,
        "n_unseen_amps": int(unseen_mask.sum()),
        "switcher": switcher_entries,
        "map_points": map_points,
        "morph": {"grid_size": morph_grid_size, "corners": corner_info, "audio_b64": morph_b64},
        "ctrl": {
            "grid_size": ctrl_grid_size,
            "base_amp": {
                "amp_idx": int(ctrl_base_idx),
                "name": _amp_label(ctrl_base_idx),
                "unseen": bool(unseen_mask[ctrl_base_idx]),
                "gear": str(bank.records[ctrl_base_idx].get("gear") or "amp"),
            },
            "x_label": ctrl_x_label,
            "y_label": ctrl_y_label,
            "audio_b64": ctrl_b64,
        },
        "pre_amp_wdf": pre_amp_entries,
        "cab_irs": cab_irs,
        "cab_options": cab_options,
        "metrics": metrics_rows,
    }

    output_html = Path(output_html)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(render_html_from_payload(payload), encoding="utf-8")
    print(f"[html_report] Saved interactive report to {output_html} ({output_html.stat().st_size / (1024*1024):.2f} MB)", flush=True)
    return output_html


def refresh_html_report(
    existing_html: Path,
    output_html: Path | None = None,
    *,
    ir_dir: Path | None = None,
    title: str | None = None,
) -> Path:
    """Fast-rebuild an existing `report.html` with the latest UI template & Cab IRs in <1 second."""
    existing_html = Path(existing_html)
    raw = existing_html.read_text(encoding="utf-8")
    m = re.search(r"const PAYLOAD = (\{.*?\});\n", raw, flags=re.DOTALL)
    if not m:
        raise ValueError(f"Could not find embedded PAYLOAD JSON in {existing_html}")
    payload = json.loads(m.group(1))
    sr = int(payload.get("sample_rate", 48_000))
    cab_irs, cab_options = _build_cab_ir_bundle(sr, ir_dir=ir_dir)
    payload["cab_irs"] = cab_irs
    payload["cab_options"] = cab_options
    if title is not None:
        payload["title"] = title
    dest = Path(output_html) if output_html is not None else existing_html
    dest.write_text(render_html_from_payload(payload), encoding="utf-8")
    print(f"[html_report] Refreshed {dest} with {len(cab_options)} cab IRs ({dest.stat().st_size / (1024*1024):.2f} MB)", flush=True)
    return dest


def render_html_from_payload(payload: dict[str, Any]) -> str:
    """Render the standalone interactive HTML string from a prebuilt JSON payload."""
    payload_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    title_safe = str(payload.get("title", "nam3 Interactive Report")).replace("<", "&lt;").replace(">", "&gt;")
    return _HTML_TEMPLATE.replace("__TITLE__", title_safe).replace("__PAYLOAD_JSON__", payload_json)


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
  :root {
    --bg: #0b0d13;
    --panel: #141824;
    --panel2: #1c2233;
    --border: #2a3349;
    --text: #e7ecf6;
    --muted: #8b96b0;
    --accent: #38bdf8;
    --accent2: #a855f7;
    --hot: #f97316;
    --good: #22c55e;
    --warn: #eab308;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    line-height: 1.45;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    padding: 13px 20px; background: linear-gradient(90deg, #101421, #181d2f);
    border-bottom: 1px solid var(--border);
  }
  header h1 { margin: 0; font-size: 17px; }
  header .sub { color: var(--muted); font-size: 12px; margin-top: 2px; }
  .transport {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    padding: 10px 20px; background: var(--panel); border-bottom: 1px solid var(--border);
    position: sticky; top: 0; z-index: 30;
  }
  button, select {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 12px; font-size: 12.5px; font-weight: 600;
    cursor: pointer; transition: 0.14s ease;
  }
  button:hover, select:hover { border-color: var(--accent); }
  button.primary { background: linear-gradient(135deg, #0284c7, #7c3aed); border: none; color: #fff; min-width: 112px; }
  button.active { background: rgba(56, 189, 248, 0.2); border-color: var(--accent); color: #fff; }
  .tabs { display: flex; gap: 6px; flex-wrap: wrap; }
  .tabs button.active { background: rgba(168, 85, 247, 0.24); border-color: var(--accent2); }
  .vol-wrap { display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--muted); margin-left: auto; }
  .status-pill { font-size: 12px; padding: 4px 10px; border-radius: 999px; background: var(--panel2); border: 1px solid var(--border); color: var(--accent); }
  .viz-bar { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; padding: 12px 20px 0; }
  @media (max-width: 820px) { .viz-bar { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 15px; }
  .card h2 { margin: 0 0 10px; font-size: 13px; text-transform: uppercase; letter-spacing: 0.8px; color: var(--muted); }
  canvas.viz { width: 100%; height: 68px; display: block; border-radius: 8px; background: #090b10; }
  main { padding: 14px 20px 36px; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }

  .chain-summary {
    display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
    padding: 9px 12px; background: #0e121b; border: 1px solid var(--border);
    border-radius: 10px; margin-bottom: 14px; font-size: 12px;
  }
  .chain-node { padding: 4px 9px; border-radius: 6px; font-weight: 600; border: 1px solid var(--border); background: var(--panel2); }
  .chain-node.on { border-color: var(--good); color: #bbf7d0; background: rgba(34,197,94,0.12); }
  .chain-node.off { opacity: 0.45; }
  .chain-arrow { color: var(--muted); font-weight: 700; }

  .pedalboard-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; }
  .stompbox {
    background: var(--panel2); border: 2px solid var(--border); border-radius: 12px;
    padding: 12px; display: flex; flex-direction: column; gap: 8px;
  }
  .stompbox.on { border-color: var(--pedal-color, var(--accent)); box-shadow: 0 0 14px rgba(56,189,248,0.12); }
  .stomp-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .stomp-title { display: flex; align-items: center; gap: 7px; font-weight: 700; font-size: 13px; }
  .led { width: 10px; height: 10px; border-radius: 50%; background: #334155; }
  .stompbox.on .led { background: var(--pedal-color, #22c55e); box-shadow: 0 0 8px var(--pedal-color, #22c55e); }
  .move-btns { display: flex; gap: 4px; }
  .move-btns button { padding: 3px 7px; font-size: 11px; }
  .knob-row { display: flex; flex-direction: column; gap: 2px; font-size: 11.5px; }
  .knob-label { display: flex; justify-content: space-between; color: var(--muted); }
  .knob-row input[type=range] { width: 100%; accent-color: var(--pedal-color, var(--accent)); }
  .stomp-btn { margin-top: auto; width: 100%; padding: 6px; font-size: 12px; border-radius: 7px; }
  .stompbox.on .stomp-btn { background: rgba(34, 197, 94, 0.2); border-color: var(--good); color: #dcfce7; }

  /* Schematic Lab */
  .lab-presets { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 14px; }
  .lab-layout { display: grid; grid-template-columns: 1.35fr 1fr; gap: 16px; align-items: start; }
  @media (max-width: 980px) { .lab-layout { grid-template-columns: 1fr; } }
  .svg-box {
    background: #090c13; border: 1px solid var(--border); border-radius: 12px;
    padding: 10px; overflow: hidden;
  }
  .svg-box svg { width: 100%; height: auto; display: block; }
  .comp-hit { cursor: pointer; transition: 0.12s; }
  .comp-hit:hover rect, .comp-hit:hover circle, .comp-hit:hover path { stroke: #38bdf8; filter: drop-shadow(0 0 5px #38bdf8); }
  .lab-plots { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 12px; }
  @media (max-width: 720px) { .lab-plots { grid-template-columns: 1fr; } }
  canvas.miniplot { width: 100%; height: 185px; display: block; background: #090b10; border-radius: 10px; border: 1px solid var(--border); }
  .lab-controls { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .lab-ctrl-box {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 9px; padding: 9px 11px;
  }
  .lab-ctrl-box.hl { border-color: var(--accent); box-shadow: 0 0 10px rgba(56,189,248,0.28); }
  pre.cpp-box {
    background: #090c13; border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px;
    font-size: 11.5px; color: #cbd5e1; overflow-x: auto; margin: 10px 0 0; line-height: 1.4;
  }

  .kaoss-layout { display: grid; grid-template-columns: minmax(300px, 520px) 1fr; gap: 18px; align-items: start; }
  @media (max-width: 900px) { .kaoss-layout { grid-template-columns: 1fr; } }
  .pad-wrap { position: relative; user-select: none; touch-action: none; }
  canvas.kaoss {
    width: 100%; aspect-ratio: 4 / 3; display: block; border-radius: 14px; border: 2px solid var(--border);
    background: radial-gradient(circle at 20% 20%, rgba(56,189,248,0.12), transparent 55%),
                radial-gradient(circle at 80% 20%, rgba(249,115,22,0.14), transparent 55%),
                radial-gradient(circle at 20% 80%, rgba(34,197,94,0.12), transparent 55%),
                radial-gradient(circle at 80% 80%, rgba(168,85,247,0.16), transparent 55%), #080a0f;
    cursor: crosshair;
  }
  .corner-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }
  .corner-box { background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 10px; cursor: pointer; }
  .corner-box:hover { border-color: var(--accent); }
  .corner-box .tag { font-size: 11px; font-weight: 700; color: var(--accent); display: flex; justify-content: space-between; }
  .corner-box .name { font-size: 13px; font-weight: 600; margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .bar-bg { height: 6px; background: #0a0d14; border-radius: 4px; margin-top: 6px; overflow: hidden; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent2)); width: 25%; }
  .badge { display: inline-block; font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 999px; text-transform: uppercase; }
  .badge.unseen { background: rgba(249, 115, 22, 0.22); color: #fdba74; border: 1px solid rgba(249,115,22,0.5); }
  .badge.seen { background: rgba(56, 189, 248, 0.16); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.4); }
  .switcher-layout { display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; }
  @media (max-width: 960px) { .switcher-layout { grid-template-columns: 1fr; } }
  .amp-list { max-height: 430px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; }
  .amp-row {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 9px 12px; background: var(--panel2); border: 1px solid var(--border);
    border-radius: 9px; cursor: pointer; font-size: 13px;
  }
  .amp-row:hover { border-color: var(--accent); }
  .amp-row.active { border-color: var(--accent); background: rgba(56, 189, 248, 0.14); }
  .ab-group { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }
  .ab-group button { flex: 1; min-width: 110px; }
  .desc-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 10px; font-size: 12px; }
  .desc-item { background: var(--panel2); border-radius: 8px; padding: 7px 10px; display: flex; justify-content: space-between; }
  canvas.scatter { width: 100%; height: 350px; display: block; background: #090b10; border-radius: 10px; border: 1px solid var(--border); cursor: pointer; }
  .charts-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 900px) { .charts-grid { grid-template-columns: 1fr; } }
  canvas.chart { width: 100%; height: 290px; display: block; background: #090b10; border-radius: 10px; border: 1px solid var(--border); }
  .hint { font-size: 12px; color: var(--muted); margin-top: 8px; }
</style>
</head>
<body>

<header>
  <div>
    <h1 id="report-title">__TITLE__</h1>
    <div class="sub" id="report-sub">Loading...</div>
  </div>
  <div class="tabs">
    <button class="active" data-tab="pedalboard">1. Pedalboard &amp; FX</button>
    <button data-tab="lab">2. WDF Schematic Lab</button>
    <button data-tab="morph">3. Kaoss: Amp Morph</button>
    <button data-tab="ctrl">4. Kaoss: Gain × Tone</button>
    <button data-tab="switcher">5. Amp Switcher &amp; A/B</button>
    <button data-tab="curves">6. Training Curves</button>
  </div>
</header>

<div class="transport">
  <button class="primary" id="btn-play">▶ Play Loop</button>
  <label style="font-size:12px;color:var(--muted);display:flex;align-items:center;gap:6px;">
    Input Feed:
    <select id="feed-select">
      <option value="morph">Amp Morph Pad (FiLM-NAM)</option>
      <option value="ctrl">Gain × Tone Pad (FiLM-NAM)</option>
      <option value="switcher">Selected Switcher Amp</option>
      <option value="di">Raw Guitar DI (Direct to Pedals!)</option>
    </select>
  </label>
  <button id="btn-quick-cab" class="active">Cab IR: On</button>
  <span class="status-pill" id="status-pill">Ready — press Play</span>
  <div class="vol-wrap">
    <span>Master</span>
    <input type="range" id="master-vol" min="0" max="1.2" step="0.01" value="0.85" />
    <span id="time-readout">0.0s / 0.0s</span>
  </div>
</div>

<div class="viz-bar">
  <div class="card" style="padding:10px 14px;">
    <h2 style="margin-bottom:5px;">Live Output Waveform</h2>
    <canvas class="viz" id="cv-wave" width="600" height="68"></canvas>
  </div>
  <div class="card" style="padding:10px 14px;">
    <h2 style="margin-bottom:5px;">Live Harmonic Spectrum (FFT)</h2>
    <canvas class="viz" id="cv-fft" width="600" height="68"></canvas>
  </div>
</div>

<main>
  <!-- TAB 1: PATCHABLE LIVE PEDALBOARD + FX KAOSS PAD -->
  <section class="tab-panel active" id="tab-pedalboard">
    <div class="card" style="margin-bottom:14px;">
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
        <h2 style="margin:0;">Signal Chain (Active Across All Tabs — Click ◀/▶ to Reorder Live!)</h2>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button id="btn-preset-clean">Preset: Studio Clean</button>
          <button id="btn-preset-metal">Preset: Metal 4x12</button>
          <button id="btn-preset-kaoss">Preset: Fuzz + Tape Space</button>
          <button id="btn-preset-dry">Bypass All FX</button>
        </div>
      </div>
      <div class="chain-summary" id="chain-summary"></div>
      <div class="pedalboard-grid" id="pedalboard-grid"></div>
    </div>

    <div class="kaoss-layout">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;flex-wrap:wrap;">
          <h2 style="margin:0;">Live FX Kaoss Pad</h2>
          <div style="display:flex;gap:6px;">
            <button id="btn-fxpad-delay" class="active" style="padding:5px 10px;font-size:12px;">Delay Warp</button>
            <button id="btn-fxpad-circuit" style="padding:5px 10px;font-size:12px;">Circuit Bend (Wah × Fuzz Vcc)</button>
            <button id="btn-fxpad-orbit" style="padding:5px 10px;font-size:12px;">Orbit: Off</button>
          </div>
        </div>
        <div class="pad-wrap">
          <canvas class="kaoss" id="pad-fx" width="560" height="420"></canvas>
        </div>
        <div class="hint" id="fxpad-hint">Drag X = Tape Delay Time (pitch swoop!) • Y = Feedback (up to 96% self-oscillation).</div>
      </div>
      <div class="card">
        <h2>True Pre-Amp WDF → Neural Amp Demos</h2>
        <p class="hint" style="margin-top:0;">Hear real Python WDF circuit pedals slamming <strong>into</strong> the FiLM-NAM neural amp, or switch to Raw DI to audition pedals standalone:</p>
        <div id="pre-amp-buttons" style="display:flex;flex-direction:column;gap:8px;margin-top:10px;"></div>
        <div style="margin-top:14px;padding:12px;background:var(--panel2);border-radius:10px;font-size:12.5px;">
          <div style="color:var(--muted);font-size:11px;text-transform:uppercase;margin-bottom:4px;">Live FX Pad Readout</div>
          <div id="fxpad-coords">Delay = 340 ms | Feedback = 45%</div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: INTERACTIVE WDF CIRCUIT SCHEMATIC LAB -->
  <section class="tab-panel" id="tab-lab">
    <div class="card">
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px;">
        <h2 style="margin:0;">Interactive WDF Circuit Schematic Lab (Click Components to Mod Live!)</h2>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button id="btn-lab-engage">○ Schematic Lab: Bypassed</button>
          <button id="btn-lab-solo-di">🎸 Audition Pure on Raw DI + Cab</button>
        </div>
      </div>
      <div class="lab-presets" id="lab-presets"></div>

      <div class="lab-layout">
        <div>
          <div class="svg-box" id="lab-svg-wrap"></div>
          <div class="lab-plots">
            <div>
              <div style="font-size:11px;color:var(--muted);text-transform:uppercase;margin-bottom:4px;">WDF Nonlinear Transfer Curve (V_out vs V_in)</div>
              <canvas class="miniplot" id="cv-lab-xfer" width="320" height="185"></canvas>
            </div>
            <div>
              <div style="font-size:11px;color:var(--muted);text-transform:uppercase;margin-bottom:4px;">Circuit Frequency Response (20 Hz – 20 kHz)</div>
              <canvas class="miniplot" id="cv-lab-bode" width="320" height="185"></canvas>
            </div>
          </div>
        </div>

        <div>
          <div class="lab-controls" id="lab-controls"></div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-top:12px;">
            <span style="font-size:11px;color:var(--muted);text-transform:uppercase;">Generated Bare-Metal RPi4 C++ (`chowdsp_wdf`)</span>
            <button id="btn-copy-cpp" style="padding:4px 10px;font-size:11px;">Copy C++</button>
          </div>
          <pre class="cpp-box" id="lab-cpp"></pre>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3: 4-CORNER AMP MORPH KAOSS PAD -->
  <section class="tab-panel" id="tab-morph">
    <div class="kaoss-layout">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <h2 style="margin:0;">4-Corner Latent z-Space Kaoss Pad</h2>
          <button id="btn-morph-orbit" style="padding:5px 10px;font-size:12px;">Auto-Orbit: Off</button>
        </div>
        <div class="pad-wrap"><canvas class="kaoss" id="pad-morph" width="560" height="420"></canvas></div>
        <div class="hint">All morph outputs pass through your live Pedalboard (including real Cab IRs, Delay, Reverb!).</div>
      </div>
      <div class="card">
        <h2>Corner Amps &amp; Live Blend Weights</h2>
        <div class="corner-grid" id="morph-corners"></div>
        <div style="margin-top:16px;padding:12px;background:var(--panel2);border-radius:10px;font-size:13px;">
          <div style="color:var(--muted);font-size:11px;text-transform:uppercase;margin-bottom:4px;">Active Pad Coordinates</div>
          <div id="morph-coords">X = 0.50, Y = 0.50</div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 4: PHYSICAL CONTROL KAOSS PAD -->
  <section class="tab-panel" id="tab-ctrl">
    <div class="kaoss-layout">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <h2 style="margin:0;">Physical z_ctrl Kaoss Pad (Gain × Tone)</h2>
          <button id="btn-ctrl-orbit" style="padding:5px 10px;font-size:12px;">Auto-Orbit: Off</button>
        </div>
        <div class="pad-wrap"><canvas class="kaoss" id="pad-ctrl" width="560" height="420"></canvas></div>
        <div class="hint">Sweeps the learned Drive/THD (X) and EQ Brightness (Y) dimensions on an UNSEEN amp.</div>
      </div>
      <div class="card">
        <h2>Base Amp &amp; Live Control Offsets</h2>
        <div id="ctrl-base-info" style="padding:12px;background:var(--panel2);border-radius:10px;"></div>
        <div style="margin-top:14px;display:flex;gap:8px;flex-wrap:wrap;">
          <button id="btn-ctrl-center">Reset Center (0σ, 0σ)</button>
          <button id="btn-ctrl-clean">Clean Bright (-2σ, +2σ)</button>
          <button id="btn-ctrl-heavy">High-Gain Dark (+2σ, -2σ)</button>
        </div>
        <div style="margin-top:14px;padding:12px;background:var(--panel2);border-radius:10px;font-size:13px;">
          <div id="ctrl-coords">Gain Δ = +0.00σ | Tone Δ = +0.00σ</div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 5: AMP SWITCHER & A/B -->
  <section class="tab-panel" id="tab-switcher">
    <div class="switcher-layout">
      <div class="card">
        <h2>2D Amp Embedding Map (PCA of z)</h2>
        <canvas class="scatter" id="cv-scatter" width="600" height="350"></canvas>
        <div class="hint">Circles = Seen, Diamonds = UNSEEN. Click any ringed amp to switch live mid-riff!</div>
        <div class="desc-grid" id="selected-descs"></div>
      </div>
      <div class="card">
        <h2>Instant Amp Switcher &amp; A/B (Keys: 1=DI, 2=GT, 3=Pred)</h2>
        <div class="ab-group" id="ab-group">
          <button data-src="di">1. Raw DI</button>
          <button data-src="gt">2. Ground Truth NAM</button>
          <button data-src="pred" class="active">3. FiLM-NAM Pred</button>
        </div>
        <div class="amp-list" id="amp-list"></div>
      </div>
    </div>
  </section>

  <!-- TAB 6: TRAINING CURVES -->
  <section class="tab-panel" id="tab-curves">
    <div class="charts-grid">
      <div class="card"><h2>ESR (dB) — Lower is Better</h2><canvas class="chart" id="chart-esr" width="560" height="290"></canvas></div>
      <div class="card"><h2>Multi-Resolution STFT Loss — Lower is Better</h2><canvas class="chart" id="chart-stft" width="560" height="290"></canvas></div>
    </div>
  </section>
</main>

<script>
const PAYLOAD = __PAYLOAD_JSON__;

function escHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

const CAB_OPTIONS = (PAYLOAD.cab_options && PAYLOAD.cab_options.length)
  ? PAYLOAD.cab_options
  : Object.keys(PAYLOAD.cab_irs || {}).map((k) => [k, k]);
const DEFAULT_CAB = CAB_OPTIONS.find(([k]) => k.includes("studio_57"))?.[0]
  || CAB_OPTIONS.find(([k]) => k.includes("british") || k.includes("plexi"))?.[0]
  || (CAB_OPTIONS[0] ? CAB_OPTIONS[0][0] : "4x12_v30");

document.getElementById("report-sub").textContent =
  `${PAYLOAD.n_total_amps} amps (${PAYLOAD.n_unseen_amps} unseen) • ${PAYLOAD.duration_sec}s DI loop @ ${PAYLOAD.sample_rate} Hz • ${CAB_OPTIONS.length} Cabinet IRs + Interactive WDF Schematic Lab`;

const feedSelect = document.getElementById("feed-select");
(PAYLOAD.pre_amp_wdf || []).forEach((item) => {
  const opt = document.createElement("option");
  opt.value = `pre:${item.key}`;
  opt.textContent = `Pre-Amp: ${item.label}`;
  feedSelect.appendChild(opt);
});

// --- Exact closed-form Wright Omega for WDF Diode Clipping ---
function wrightOmega(x) {
  let w;
  if (x < -2.0) {
    const ex = Math.exp(Math.max(-700, x));
    w = ex * (1.0 - ex);
  } else if (x < 1.5) {
    w = Math.log(1.0 + Math.exp(x));
  } else {
    const lx = Math.log(x);
    w = x - lx + lx / x;
  }
  if (w > 1e-12) {
    for (let i = 0; i < 3; i++) {
      const r = x - w - Math.log(w);
      const wp1 = w + 1.0;
      w = w * (1.0 + (r / wp1) * (1.0 + r / (2.0 * wp1 * wp1)));
    }
  }
  return w;
}

const DIODE_MODELS = {
  silicon:   { name: "1N4148 Silicon (0.65V)", is: 2.52e-9,  n: 1.752 },
  germanium: { name: "1N34A Germanium (0.30V)", is: 2.0e-6,  n: 1.35  },
  schottky:  { name: "BAT41 Schottky (0.22V)",  is: 2.5e-5,  n: 1.15  },
  led:       { name: "Red LED (1.65V)",         is: 1.0e-12, n: 3.3   },
  mosfet:    { name: "2N7000 MOSFET (1.1V)",    is: 5.0e-11, n: 2.4   },
  none:      { name: "Open / Clean Boost",      is: 0,       n: 1.0   },
};

function evalLabPoint(x, lab) {
  const vRail = Math.max(0.4, (lab.vcc / 9.0) * 1.15);
  if (lab.topology === "wah") {
    return Math.tanh(x * 1.15) * 0.92;
  }
  if (lab.topology === "fuzz") {
    const vNorm = Math.max(0.07, Math.min(1.0, (lab.vcc - 2.0) / 7.0));
    const gain = (lab.r_drive_k / 20.0) * (0.45 + 0.55 * vNorm);
    const headroom = 0.35 + 0.65 * vNorm;
    const gateThresh = Math.pow(1.0 - vNorm, 2.0) * 0.22;
    const bias = (1.0 - vNorm) * 0.55;
    const dcZero = headroom * Math.tanh(bias / headroom);
    const gate = gateThresh > 1e-4 ? Math.max(0, Math.min(1, (Math.abs(x) - gateThresh * 0.28) / (gateThresh * 0.5))) : 1.0;
    const u = x * gain + bias;
    const shaped = u >= 0 ? headroom * Math.tanh(u / headroom) : 0.70 * headroom * Math.tanh((1.4 * u) / headroom);
    return Math.max(-1, Math.min(1, (shaped - dcZero) * gate * lab.level));
  }
  // Soft feedback (TS808/SD-1) or Hard shunt (RAT/Dist+)
  const gain = Math.max(1.0, lab.r_drive_k / Math.max(lab.r_in_k, 0.5));
  const d = DIODE_MODELS[lab.diode] || DIODE_MODELS.silicon;
  const vt = 25.85e-3;
  const a = x * gain;
  let vClip;
  if (lab.diode === "none") {
    vClip = vRail * Math.tanh(a / vRail);
  } else {
    let nPos = 1, nNeg = 1;
    if (lab.symmetry === "2+1") { nPos = 2; nNeg = 1; }
    else if (lab.symmetry === "3+1") { nPos = 3; nNeg = 1; }
    else if (lab.symmetry === "1+0") { nPos = 1; nNeg = 8; }
    const mult = a >= 0 ? nPos : nNeg;
    const etaVt = d.n * vt * mult;
    const rSeries = Math.max(300, lab.r_in_k * 1000);
    const rpIs = rSeries * d.is;
    const absA = Math.abs(a);
    const w = wrightOmega(Math.log(Math.max(rpIs / etaVt, 1e-30)) + (absA + rpIs) / etaVt);
    const b = (a >= 0 ? 1 : -1) * (absA - 2.0 * etaVt * w);
    vClip = 0.5 * (a + b);
    if (lab.topology === "soft") {
      vClip = vClip + 0.18 * x; // Non-inverting op-amp dry bleed (TS808/SD-1)
    } else {
      vClip = vClip * 1.15;     // Hard shunt to ground (RAT/Dist+)
    }
    // Op-amp supply rail clipping (Vcc)
    vClip = vRail * Math.tanh(vClip / vRail);
  }
  return Math.max(-1, Math.min(1, vClip * lab.level));
}

function makeLabWaveShaperCurve(lab) {
  const N = 2049, curve = new Float32Array(N);
  const dc0 = evalLabPoint(0, lab);
  for (let i = 0; i < N; i++) {
    const x = (i * 2) / (N - 1) - 1.0;
    curve[i] = Math.max(-1, Math.min(1, evalLabPoint(x, lab) - dc0));
  }
  return curve;
}

function makeWdfOverdriveCurve(drive, diodeType) {
  return makeLabWaveShaperCurve({
    topology: "soft", diode: diodeType, symmetry: "1+1",
    r_in_k: 4.7, r_drive_k: 20 + drive * 480, vcc: 9.0, level: 0.9,
  });
}

function makeWdfFuzzCurve(fuzz, vcc) {
  return makeLabWaveShaperCurve({
    topology: "fuzz", diode: "germanium", symmetry: "2+1",
    r_in_k: 10.0, r_drive_k: 80 + fuzz * 420, vcc, level: 0.95,
  });
}

function makeTanhCurve(amount = 1.35) {
  const N = 1025, curve = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const x = (i * 2) / (N - 1) - 1.0;
    curve[i] = Math.tanh(x * amount) / Math.tanh(amount);
  }
  return curve;
}

function synthesizePlateReverbBuffer(ctx, decaySec = 1.8) {
  const sr = ctx.sampleRate;
  const len = Math.floor(Math.max(0.4, Math.min(4.0, decaySec)) * sr);
  const buf = ctx.createBuffer(2, len, sr);
  const tau = decaySec / Math.log(1000.0);
  for (let ch = 0; ch < 2; ch++) {
    const data = buf.getChannelData(ch);
    let lp = 0;
    for (let i = 0; i < len; i++) {
      const t = i / sr;
      const env = (1 - Math.exp(-t / 0.008)) * Math.exp(-t / tau);
      lp = 0.72 * lp + 0.28 * ((Math.random() * 2 - 1) * env);
      data[i] = lp * 0.7;
    }
  }
  return buf;
}

// --- 7 Preloaded Classic Pedal Schematics ---
const CLASSIC_SCHEMATICS = [
  {
    id: "ts808", name: "Ibanez TS808 Tube Screamer",
    topology: "soft", diode: "silicon", symmetry: "1+1",
    r_in_k: 4.7, c_in_nf: 47, r_drive_k: 260, c_tone_nf: 220, vcc: 9.0, l_mh: 500, r_q_k: 47, wah_pos: 0.5, level: 0.95,
  },
  {
    id: "sd1", name: "Boss SD-1 (Asym 2+1)",
    topology: "soft", diode: "silicon", symmetry: "2+1",
    r_in_k: 4.7, c_in_nf: 47, r_drive_k: 340, c_tone_nf: 180, vcc: 9.0, l_mh: 500, r_q_k: 47, wah_pos: 0.5, level: 0.95,
  },
  {
    id: "rat", name: "ProCo RAT Distortion",
    topology: "hard", diode: "silicon", symmetry: "1+1",
    r_in_k: 1.0, c_in_nf: 22, r_drive_k: 100, c_tone_nf: 33, vcc: 9.0, l_mh: 500, r_q_k: 47, wah_pos: 0.5, level: 0.95,
  },
  {
    id: "turborat", name: "ProCo Turbo RAT (LED)",
    topology: "hard", diode: "led", symmetry: "1+1",
    r_in_k: 1.0, c_in_nf: 22, r_drive_k: 120, c_tone_nf: 28, vcc: 9.0, l_mh: 500, r_q_k: 47, wah_pos: 0.5, level: 0.85,
  },
  {
    id: "distplus", name: "MXR Distortion+ (Ge)",
    topology: "hard", diode: "germanium", symmetry: "1+1",
    r_in_k: 10.0, c_in_nf: 10, r_drive_k: 450, c_tone_nf: 100, vcc: 9.0, l_mh: 500, r_q_k: 47, wah_pos: 0.5, level: 1.05,
  },
  {
    id: "fuzzface", name: "Dallas Fuzz Face (9V→2.5V)",
    topology: "fuzz", diode: "germanium", symmetry: "2+1",
    r_in_k: 10.0, c_in_nf: 2200, r_drive_k: 380, c_tone_nf: 120, vcc: 9.0, l_mh: 500, r_q_k: 47, wah_pos: 0.5, level: 0.9,
  },
  {
    id: "crybaby", name: "CryBaby GCB-95 Wah",
    topology: "wah", diode: "none", symmetry: "1+1",
    r_in_k: 68.0, c_in_nf: 10, r_drive_k: 50, c_tone_nf: 10, vcc: 9.0, l_mh: 500, r_q_k: 47, wah_pos: 0.55, level: 1.0,
  },
];

const labState = { ...CLASSIC_SCHEMATICS[0], activePreset: "ts808" };

// --- Pedalboard Definitions ---
const PEDAL_DEFS = [
  {
    id: "lab", name: "WDF Schematic Lab", color: "#06b6d4", enabled: false,
    params: { mix: 1.0 },
    controls: [{ key: "mix", label: "Lab Mix", min: 0, max: 1, step: 0.01, fmt: (v) => `${Math.round(v*100)}%` }],
  },
  {
    id: "wah", name: "CryBaby Wah", color: "#eab308", enabled: false,
    params: { pedal: 0.55, q: 4.8, mix: 0.9 },
    controls: [
      { key: "pedal", label: "Sweep", min: 0, max: 1, step: 0.01, fmt: (v) => `${Math.round(380 * Math.pow(2150/380, v))} Hz` },
      { key: "q", label: "Resonance (Q)", min: 1.5, max: 10, step: 0.1, fmt: (v) => v.toFixed(1) },
      { key: "mix", label: "Mix", min: 0, max: 1, step: 0.01, fmt: (v) => `${Math.round(v*100)}%` },
    ],
  },
  {
    id: "overdrive", name: "WDF Overdrive", color: "#22c55e", enabled: false,
    params: { drive: 0.65, tone: 0.58, level: 0.85, diode: "silicon" },
    selects: [{ key: "diode", label: "Diode", options: [["silicon","1N4148 Silicon"], ["germanium","1N34A Germanium"], ["led","Red LED"]] }],
    controls: [
      { key: "drive", label: "Drive", min: 0, max: 1, step: 0.01, fmt: (v) => `${Math.round(v*100)}%` },
      { key: "tone", label: "Tone", min: 0, max: 1, step: 0.01, fmt: (v) => `${Math.round(900 * Math.pow(5800/900, v))} Hz` },
      { key: "level", label: "Level", min: 0.1, max: 1.5, step: 0.01, fmt: (v) => `${Math.round(v*100)}%` },
    ],
  },
  {
    id: "fuzz", name: "WDF Fuzz Face", color: "#ef4444", enabled: false,
    params: { fuzz: 0.78, vcc: 9.0, tone: 0.55, level: 0.8 },
    controls: [
      { key: "fuzz", label: "Fuzz", min: 0, max: 1, step: 0.01, fmt: (v) => `${Math.round(v*100)}%` },
      { key: "vcc", label: "Battery Vcc", min: 2.5, max: 9.0, step: 0.05, fmt: (v) => `${v.toFixed(1)}V` },
      { key: "tone", label: "Tone", min: 0, max: 1, step: 0.01, fmt: (v) => `${Math.round(1400 * Math.pow(6500/1400, v))} Hz` },
      { key: "level", label: "Level", min: 0.1, max: 1.5, step: 0.01, fmt: (v) => `${Math.round(v*100)}%` },
    ],
  },
  {
    id: "cab", name: "Speaker Cab IR", color: "#f97316", enabled: true,
    params: { preset: DEFAULT_CAB, mix: 1.0 },
    selects: [{ key: "preset", label: "Cabinet IR", options: CAB_OPTIONS }],
    controls: [{ key: "mix", label: "Cab Mix", min: 0, max: 1, step: 0.01, fmt: (v) => `${Math.round(v*100)}%` }],
  },
  {
    id: "delay", name: "Analog Tape Delay", color: "#38bdf8", enabled: false,
    params: { time: 0.34, feedback: 0.45, tone: 2800, wow: 0.2, mix: 0.38 },
    controls: [
      { key: "time", label: "Time", min: 0.04, max: 0.90, step: 0.005, fmt: (v) => `${Math.round(v*1000)} ms` },
      { key: "feedback", label: "Feedback", min: 0, max: 0.96, step: 0.01, fmt: (v) => `${Math.round(v*100)}%` },
      { key: "tone", label: "Tape Tone", min: 600, max: 7500, step: 50, fmt: (v) => `${Math.round(v)} Hz` },
      { key: "wow", label: "Wow / Flutter", min: 0, max: 1, step: 0.01, fmt: (v) => `${Math.round(v*100)}%` },
      { key: "mix", label: "Mix", min: 0, max: 0.85, step: 0.01, fmt: (v) => `${Math.round(v*100)}%` },
    ],
  },
  {
    id: "chorus", name: "Analog Chorus", color: "#a855f7", enabled: false,
    params: { rate: 0.85, depth: 0.45, mix: 0.40 },
    controls: [
      { key: "rate", label: "Rate", min: 0.15, max: 4.5, step: 0.05, fmt: (v) => `${v.toFixed(2)} Hz` },
      { key: "depth", label: "Depth", min: 0, max: 1, step: 0.01, fmt: (v) => `${Math.round(v*100)}%` },
      { key: "mix", label: "Mix", min: 0, max: 0.85, step: 0.01, fmt: (v) => `${Math.round(v*100)}%` },
    ],
  },
  {
    id: "reverb", name: "Plate Reverb", color: "#14b8a6", enabled: false,
    params: { decay: 1.8, mix: 0.28 },
    controls: [
      { key: "decay", label: "Decay", min: 0.5, max: 3.8, step: 0.1, fmt: (v) => `${v.toFixed(1)} s` },
      { key: "mix", label: "Mix", min: 0, max: 0.85, step: 0.01, fmt: (v) => `${Math.round(v*100)}%` },
    ],
  },
];

let pedalOrder = PEDAL_DEFS.map((p) => p.id);
const pedalDefsById = Object.fromEntries(PEDAL_DEFS.map((p) => [p.id, p]));
const pedalAudioNodes = {};
const decodedCabIRs = {};

// --- Core Audio Engine ---
let audioCtx = null;
let sourceBus = null;
let masterGain = null;
let analyser = null;
let isPlaying = false;
let activeTab = "pedalboard";
let activeFeed = "morph";
let loopStartTime = 0;

const decodedCache = { di: null, morph: null, ctrl: null, switcher: null, pre: {} };
let activeNodes = [];
let diNode = null;

const morphState = { u: 0.5, v: 0.5, orbit: false, trail: [] };
const ctrlState = { u: 0.5, v: 0.5, orbit: false, trail: [] };
const fxPadState = { mode: "delay", u: 0.42, v: 0.53, orbit: false, trail: [] };
const switcherState = { ampIdx: PAYLOAD.switcher.length ? PAYLOAD.switcher[0].amp_idx : 0, source: "pred" };

function setStatus(txt) { document.getElementById("status-pill").textContent = txt; }

function setParamSmooth(param, val, now, tau = 0.015) {
  param.cancelScheduledValues(now);
  param.setValueAtTime(param.value, now);
  param.setTargetAtTime(val, now, tau);
}

function b64ToArrayBuffer(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

function createBypassWrapper(ctx) {
  const input = ctx.createGain();
  const output = ctx.createGain();
  const dryGain = ctx.createGain();
  const wetGain = ctx.createGain();
  dryGain.gain.value = 1.0;
  wetGain.gain.value = 0.0;
  input.connect(dryGain);
  dryGain.connect(output);
  wetGain.connect(output);
  return { input, output, dryGain, wetGain };
}

function initPedalAudioNodes(ctx) {
  // 0. Schematic Lab Pedal (HPF -> Resonant/Wah -> 4x WDF Shaper -> Tone LPF)
  {
    const w = createBypassWrapper(ctx);
    const hp = ctx.createBiquadFilter(); hp.type = "highpass";
    const peak = ctx.createBiquadFilter(); peak.type = "peaking"; peak.gain.value = 0;
    const shaper = ctx.createWaveShaper(); shaper.oversample = "4x";
    const lp = ctx.createBiquadFilter(); lp.type = "lowpass";
    const lvl = ctx.createGain();
    w.input.connect(hp); hp.connect(peak); peak.connect(shaper); shaper.connect(lp); lp.connect(lvl); lvl.connect(w.wetGain);
    pedalAudioNodes.lab = { ...w, hp, peak, shaper, lp, lvl };
  }
  // 1. CryBaby Wah
  {
    const w = createBypassWrapper(ctx);
    const bp = ctx.createBiquadFilter(); bp.type = "bandpass";
    const peak = ctx.createBiquadFilter(); peak.type = "peaking"; peak.gain.value = 10;
    const makeup = ctx.createGain(); makeup.gain.value = 2.0;
    w.input.connect(bp); bp.connect(peak); peak.connect(makeup); makeup.connect(w.wetGain);
    pedalAudioNodes.wah = { ...w, bp, peak };
  }
  // 2. WDF Overdrive
  {
    const w = createBypassWrapper(ctx);
    const hp = ctx.createBiquadFilter(); hp.type = "highpass";
    const shaper = ctx.createWaveShaper(); shaper.oversample = "4x";
    const lp = ctx.createBiquadFilter(); lp.type = "lowpass";
    const lvl = ctx.createGain();
    w.input.connect(hp); hp.connect(shaper); shaper.connect(lp); lp.connect(lvl); lvl.connect(w.wetGain);
    pedalAudioNodes.overdrive = { ...w, hp, shaper, lp, lvl };
  }
  // 3. WDF Fuzz Face
  {
    const w = createBypassWrapper(ctx);
    const shaper = ctx.createWaveShaper(); shaper.oversample = "4x";
    const dcHp = ctx.createBiquadFilter(); dcHp.type = "highpass"; dcHp.frequency.value = 38;
    const lp = ctx.createBiquadFilter(); lp.type = "lowpass";
    const lvl = ctx.createGain();
    w.input.connect(shaper); shaper.connect(dcHp); dcHp.connect(lp); lp.connect(lvl); lvl.connect(w.wetGain);
    pedalAudioNodes.fuzz = { ...w, shaper, lp, lvl };
  }
  // 4. Speaker Cab IR (normalize=false because Python pre-normalizes every IR to exact 0 dB midrange gain!)
  {
    const w = createBypassWrapper(ctx);
    const conv = ctx.createConvolver(); conv.normalize = false;
    const makeup = ctx.createGain(); makeup.gain.value = 1.05;
    w.input.connect(conv); conv.connect(makeup); makeup.connect(w.wetGain);
    pedalAudioNodes.cab = { ...w, conv };
  }
  // 5. Analog Tape Delay
  {
    const w = createBypassWrapper(ctx);
    const delay = ctx.createDelay(1.5);
    const lp = ctx.createBiquadFilter(); lp.type = "lowpass";
    const sat = ctx.createWaveShaper(); sat.curve = makeTanhCurve(1.4); sat.oversample = "2x";
    const fb = ctx.createGain();
    const lfo = ctx.createOscillator(); lfo.frequency.value = 0.72;
    const lfoGain = ctx.createGain();
    lfo.connect(lfoGain); lfoGain.connect(delay.delayTime); lfo.start();
    w.input.connect(delay); delay.connect(lp); lp.connect(w.wetGain);
    lp.connect(sat); sat.connect(fb); fb.connect(delay);
    pedalAudioNodes.delay = { ...w, delay, lp, fb, lfoGain };
  }
  // 6. Analog Chorus
  {
    const w = createBypassWrapper(ctx);
    const delay = ctx.createDelay(0.1); delay.delayTime.value = 0.015;
    const lfo = ctx.createOscillator();
    const lfoGain = ctx.createGain();
    lfo.connect(lfoGain); lfoGain.connect(delay.delayTime); lfo.start();
    w.input.connect(delay); delay.connect(w.wetGain);
    pedalAudioNodes.chorus = { ...w, delay, lfo, lfoGain };
  }
  // 7. Plate Reverb
  {
    const w = createBypassWrapper(ctx);
    const conv = ctx.createConvolver();
    conv.buffer = synthesizePlateReverbBuffer(ctx, pedalDefsById.reverb.params.decay);
    w.input.connect(conv); conv.connect(w.wetGain);
    pedalAudioNodes.reverb = { ...w, conv, lastDecay: pedalDefsById.reverb.params.decay };
  }
}

function labCutoffs(lab) {
  const fHp = Math.max(20, Math.min(1800, 1.0 / (2.0 * Math.PI * (lab.r_in_k * 1000) * (lab.c_in_nf * 1e-9))));
  const rTone = lab.topology === "hard" ? 2200.0 : 470.0;
  const fLp = Math.max(450, Math.min(16000, 1.0 / (2.0 * Math.PI * rTone * (lab.c_tone_nf * 1e-9))));
  // RLC Wah center frequency f0 = 1 / (2*pi*sqrt(L*C_eff))
  const cEff = (lab.c_in_nf * 1e-9) * Math.pow(32.0, 1.0 - lab.wah_pos);
  const fWah = Math.max(220, Math.min(3500, 1.0 / (2.0 * Math.PI * Math.sqrt((lab.l_mh * 1e-3) * cEff))));
  const qWah = Math.max(1.2, Math.min(12.0, lab.r_q_k / 10.0));
  return { fHp, fLp, fWah, qWah };
}

function updatePedalAudio(id) {
  if (!audioCtx || !pedalAudioNodes[id]) return;
  const now = audioCtx.currentTime;
  const def = pedalDefsById[id];
  const n = pedalAudioNodes[id];
  const p = def.params;
  let on = def.enabled;
  const mix = p.mix !== undefined ? p.mix : 1.0;

  if (id === "cab") {
    if (decodedCabIRs[p.preset] && n.conv.buffer !== decodedCabIRs[p.preset]) {
      n.conv.buffer = decodedCabIRs[p.preset];
    }
    if (!n.conv.buffer) on = false; // Never mute if IR not decoded yet
    const qBtn = document.getElementById("btn-quick-cab");
    const optLbl = CAB_OPTIONS.find(([k]) => k === p.preset)?.[1] || p.preset;
    qBtn.classList.toggle("active", def.enabled);
    qBtn.textContent = def.enabled ? `Cab: ${optLbl.replace(/^(IR|Synth): /, "")}` : "Cab IR: Bypass";
  }

  if (id === "delay" || id === "chorus" || id === "reverb") {
    setParamSmooth(n.dryGain.gain, on ? (1.0 - mix * 0.45) : 1.0, now, 0.012);
    setParamSmooth(n.wetGain.gain, on ? mix : 0.0, now, 0.012);
  } else {
    setParamSmooth(n.dryGain.gain, on ? (1.0 - mix) : 1.0, now, 0.012);
    setParamSmooth(n.wetGain.gain, on ? mix : 0.0, now, 0.012);
  }

  if (id === "lab") {
    const { fHp, fLp, fWah, qWah } = labCutoffs(labState);
    if (labState.topology === "wah") {
      setParamSmooth(n.hp.frequency, 120, now, 0.015);
      setParamSmooth(n.peak.frequency, fWah, now, 0.015);
      setParamSmooth(n.peak.Q, qWah, now, 0.015);
      setParamSmooth(n.peak.gain, 14.0, now, 0.015);
      setParamSmooth(n.lp.frequency, Math.min(8000, fWah * 2.2), now, 0.015);
    } else {
      setParamSmooth(n.hp.frequency, fHp, now, 0.015);
      setParamSmooth(n.peak.frequency, 900, now, 0.015);
      setParamSmooth(n.peak.Q, 1.0, now, 0.015);
      setParamSmooth(n.peak.gain, labState.topology === "soft" ? 3.5 : 0.0, now, 0.015);
      setParamSmooth(n.lp.frequency, fLp, now, 0.015);
    }
    n.shaper.curve = makeLabWaveShaperCurve(labState);
    setParamSmooth(n.lvl.gain, labState.level, now, 0.015);
    const lb = document.getElementById("btn-lab-engage");
    if (lb) {
      lb.classList.toggle("active", def.enabled);
      lb.textContent = def.enabled ? "● Schematic Lab: ENGAGED" : "○ Schematic Lab: Bypassed";
    }
  } else if (id === "wah") {
    const fc = 380 * Math.pow(2150 / 380, p.pedal);
    setParamSmooth(n.bp.frequency, fc, now, 0.012);
    setParamSmooth(n.bp.Q, p.q, now, 0.012);
    setParamSmooth(n.peak.frequency, fc, now, 0.012);
    setParamSmooth(n.peak.Q, p.q * 0.6, now, 0.012);
  } else if (id === "overdrive") {
    setParamSmooth(n.hp.frequency, 320 + 380 * p.drive, now, 0.015);
    n.shaper.curve = makeWdfOverdriveCurve(p.drive, p.diode);
    setParamSmooth(n.lp.frequency, 900 * Math.pow(5800 / 900, p.tone), now, 0.015);
    setParamSmooth(n.lvl.gain, p.level, now, 0.015);
  } else if (id === "fuzz") {
    n.shaper.curve = makeWdfFuzzCurve(p.fuzz, p.vcc);
    setParamSmooth(n.lp.frequency, 1400 * Math.pow(6500 / 1400, p.tone), now, 0.015);
    setParamSmooth(n.lvl.gain, p.level, now, 0.015);
  } else if (id === "delay") {
    setParamSmooth(n.delay.delayTime, p.time, now, 0.045);
    setParamSmooth(n.fb.gain, on ? p.feedback : 0.0, now, 0.015);
    setParamSmooth(n.lp.frequency, p.tone, now, 0.015);
    setParamSmooth(n.lfoGain.gain, p.wow * 0.0022, now, 0.02);
  } else if (id === "chorus") {
    setParamSmooth(n.lfo.frequency, p.rate, now, 0.02);
    setParamSmooth(n.lfoGain.gain, p.depth * 0.0045, now, 0.02);
  } else if (id === "reverb") {
    if (Math.abs(p.decay - n.lastDecay) > 0.08) {
      n.conv.buffer = synthesizePlateReverbBuffer(audioCtx, p.decay);
      n.lastDecay = p.decay;
    }
  }
}

function rebuildPedalChain() {
  if (!audioCtx || !sourceBus || !masterGain) return;
  try { sourceBus.disconnect(); } catch (_) {}
  for (const id of pedalOrder) {
    try { pedalAudioNodes[id].output.disconnect(); } catch (_) {}
  }
  let prev = sourceBus;
  for (const id of pedalOrder) {
    prev.connect(pedalAudioNodes[id].input);
    prev = pedalAudioNodes[id].output;
  }
  prev.connect(masterGain);
  for (const id of pedalOrder) updatePedalAudio(id);
}

function ensureAudioCtx() {
  if (!audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AC({ sampleRate: PAYLOAD.sample_rate });
    sourceBus = audioCtx.createGain();
    masterGain = audioCtx.createGain();
    masterGain.gain.value = parseFloat(document.getElementById("master-vol").value);
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 2048;
    analyser.smoothingTimeConstant = 0.78;
    initPedalAudioNodes(audioCtx);
    rebuildPedalChain();
    masterGain.connect(analyser);
    analyser.connect(audioCtx.destination);
  }
  return audioCtx;
}

async function decodeOne(b64) {
  const ctx = ensureAudioCtx();
  return await ctx.decodeAudioData(b64ToArrayBuffer(b64));
}

async function ensureCabIRsDecoded() {
  for (const [preset, b64] of Object.entries(PAYLOAD.cab_irs || {})) {
    if (!decodedCabIRs[preset]) {
      decodedCabIRs[preset] = await decodeOne(b64);
    }
  }
  updatePedalAudio("cab");
}

async function ensureDecodedForFeed(feed) {
  await ensureCabIRsDecoded();
  if (!decodedCache.di) {
    setStatus("Decoding Raw DI...");
    decodedCache.di = await decodeOne(PAYLOAD.di_b64);
  }
  if (feed === "morph" && !decodedCache.morph) {
    const arr = [];
    for (let i = 0; i < PAYLOAD.morph.audio_b64.length; i++) {
      setStatus(`Decoding Morph Pad (${i + 1}/${PAYLOAD.morph.audio_b64.length})...`);
      arr.push(await decodeOne(PAYLOAD.morph.audio_b64[i]));
    }
    decodedCache.morph = arr;
  } else if (feed === "ctrl" && !decodedCache.ctrl) {
    const arr = [];
    for (let i = 0; i < PAYLOAD.ctrl.audio_b64.length; i++) {
      setStatus(`Decoding Control Pad (${i + 1}/${PAYLOAD.ctrl.audio_b64.length})...`);
      arr.push(await decodeOne(PAYLOAD.ctrl.audio_b64[i]));
    }
    decodedCache.ctrl = arr;
  } else if (feed === "switcher" && !decodedCache.switcher) {
    const map = new Map();
    for (let i = 0; i < PAYLOAD.switcher.length; i++) {
      const e = PAYLOAD.switcher[i];
      setStatus(`Decoding Switcher (${i + 1}/${PAYLOAD.switcher.length})...`);
      const [gt, pred] = await Promise.all([decodeOne(e.gt_b64), decodeOne(e.pred_b64)]);
      map.set(e.amp_idx, { gt, pred });
    }
    decodedCache.switcher = map;
  } else if (feed.startsWith("pre:")) {
    const key = feed.slice(4);
    if (!decodedCache.pre[key]) {
      const entry = (PAYLOAD.pre_amp_wdf || []).find((p) => p.key === key);
      if (entry) {
        setStatus(`Decoding ${entry.label}...`);
        decodedCache.pre[key] = await decodeOne(entry.audio_b64);
      }
    }
  }
}

function stopPlaybackNodes() {
  for (const item of activeNodes) {
    try { item.src.stop(); } catch (_) {}
    try { item.src.disconnect(); item.gain.disconnect(); } catch (_) {}
  }
  activeNodes = [];
  if (diNode) {
    try { diNode.src.stop(); } catch (_) {}
    try { diNode.src.disconnect(); diNode.gain.disconnect(); } catch (_) {}
    diNode = null;
  }
}

async function startPlaybackForFeed(feed) {
  activeFeed = feed;
  feedSelect.value = feed;
  const ctx = ensureAudioCtx();
  if (ctx.state === "suspended") await ctx.resume();
  await ensureDecodedForFeed(feed);

  const dur = decodedCache.di.duration;
  const offset = isPlaying ? ((ctx.currentTime - loopStartTime) % dur + dur) % dur : 0;
  stopPlaybackNodes();

  const startAt = ctx.currentTime + 0.03;
  loopStartTime = startAt - offset;

  function spawnTrack(buffer, key) {
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.loop = true;
    const gain = ctx.createGain();
    gain.gain.value = 0.0; // Immediate initial 0 (never future-scheduled!)
    src.connect(gain);
    gain.connect(sourceBus);
    src.start(startAt, offset);
    return { src, gain, key };
  }

  diNode = spawnTrack(decodedCache.di, "di");
  if (feed === "morph") {
    decodedCache.morph.forEach((buf, idx) => activeNodes.push(spawnTrack(buf, idx)));
  } else if (feed === "ctrl") {
    decodedCache.ctrl.forEach((buf, idx) => activeNodes.push(spawnTrack(buf, idx)));
  } else if (feed === "switcher") {
    for (const [ampIdx, pair] of decodedCache.switcher.entries()) {
      activeNodes.push(spawnTrack(pair.gt, `gt:${ampIdx}`));
      activeNodes.push(spawnTrack(pair.pred, `pred:${ampIdx}`));
    }
  } else if (feed.startsWith("pre:")) {
    const key = feed.slice(4);
    if (decodedCache.pre[key]) activeNodes.push(spawnTrack(decodedCache.pre[key], "pre"));
  }

  isPlaying = true;
  document.getElementById("btn-play").textContent = "⏸ Pause";
  applyGains(true);
  for (const id of pedalOrder) updatePedalAudio(id);
  setStatus(`Playing: ${feedSelect.options[feedSelect.selectedIndex].text}`);
  renderPreAmpButtons();
  renderChainSummary();
}

function stopPlayback() {
  stopPlaybackNodes();
  isPlaying = false;
  document.getElementById("btn-play").textContent = "▶ Play Loop";
  setStatus("Paused");
}

function bilinearGridWeights(u, v, G) {
  const weights = new Float32Array(G * G);
  const gx = Math.max(0, Math.min(G - 1 - 1e-6, u * (G - 1)));
  const gy = Math.max(0, Math.min(G - 1 - 1e-6, v * (G - 1)));
  const x0 = Math.floor(gx), y0 = Math.floor(gy);
  const x1 = Math.min(G - 1, x0 + 1), y1 = Math.min(G - 1, y0 + 1);
  const tx = gx - x0, ty = gy - y0;
  weights[y0 * G + x0] += (1 - tx) * (1 - ty);
  weights[y0 * G + x1] += tx * (1 - ty);
  weights[y1 * G + x0] += (1 - tx) * ty;
  weights[y1 * G + x1] += tx * ty;
  return weights;
}

function applyGains(immediate = false) {
  if (!isPlaying || !audioCtx) return;
  const now = audioCtx.currentTime;
  const tau = immediate ? 0.005 : 0.018;

  const isDi = activeFeed === "di" || (activeFeed === "switcher" && switcherState.source === "di");
  if (diNode) setParamSmooth(diNode.gain.gain, isDi ? 1.0 : 0.0, now, tau);

  if (activeFeed === "morph") {
    const w = bilinearGridWeights(morphState.u, morphState.v, PAYLOAD.morph.grid_size);
    for (const item of activeNodes) setParamSmooth(item.gain.gain, w[item.key], now, tau);
  } else if (activeFeed === "ctrl") {
    const w = bilinearGridWeights(ctrlState.u, ctrlState.v, PAYLOAD.ctrl.grid_size);
    for (const item of activeNodes) setParamSmooth(item.gain.gain, w[item.key], now, tau);
  } else if (activeFeed === "switcher") {
    const targetKey = `${switcherState.source}:${switcherState.ampIdx}`;
    for (const item of activeNodes) {
      setParamSmooth(item.gain.gain, !isDi && item.key === targetKey ? 1.0 : 0.0, now, tau);
    }
  } else if (activeFeed.startsWith("pre:")) {
    for (const item of activeNodes) setParamSmooth(item.gain.gain, 1.0, now, tau);
  }
}

// --- Tab 2: Interactive WDF Circuit Schematic Lab ---
function renderLabPresets() {
  const wrap = document.getElementById("lab-presets");
  wrap.innerHTML = "";
  for (const pr of CLASSIC_SCHEMATICS) {
    const btn = document.createElement("button");
    btn.textContent = pr.name;
    btn.className = labState.activePreset === pr.id ? "active" : "";
    btn.addEventListener("click", () => {
      Object.assign(labState, pr, { activePreset: pr.id });
      pedalDefsById.lab.enabled = true;
      updatePedalAudio("lab");
      renderLabAll();
      renderPedalboardUI();
    });
    wrap.appendChild(btn);
  }
}

function renderLabSvg() {
  const { fHp, fLp, fWah, qWah } = labCutoffs(labState);
  const dName = (DIODE_MODELS[labState.diode]?.name || labState.diode).split(" ")[0];
  let coreSvg = "";
  if (labState.topology === "soft") {
    coreSvg = `
      <g class="comp-hit" data-focus="diode">
        <rect x="260" y="32" width="160" height="44" rx="8" fill="#172033" stroke="#38bdf8" stroke-width="1.6"/>
        <text x="340" y="51" fill="#e2e8f0" font-size="11.5" font-weight="700" text-anchor="middle">D1/D2: ${escHtml(dName)} (${labState.symmetry})</text>
        <text x="340" y="66" fill="#38bdf8" font-size="10" text-anchor="middle">Soft Op-Amp Feedback</text>
      </g>
      <path d="M240 135 L240 54 L260 54 M420 54 L445 54 L445 135" stroke="#64748b" stroke-width="2" fill="none"/>
      <g class="comp-hit" data-focus="r_drive_k">
        <polygon points="295,105 385,135 295,165" fill="#172033" stroke="#a855f7" stroke-width="2"/>
        <text x="330" y="139" fill="#e2e8f0" font-size="11" font-weight="700" text-anchor="middle">R_drv ${labState.r_drive_k}k</text>
      </g>
      <line x1="220" y1="135" x2="295" y2="135" stroke="#94a3b8" stroke-width="2"/>
      <line x1="385" y1="135" x2="470" y2="135" stroke="#94a3b8" stroke-width="2"/>`;
  } else if (labState.topology === "hard") {
    coreSvg = `
      <g class="comp-hit" data-focus="r_drive_k">
        <polygon points="245,105 325,135 245,165" fill="#172033" stroke="#a855f7" stroke-width="2"/>
        <text x="275" y="139" fill="#e2e8f0" font-size="11" font-weight="700" text-anchor="middle">${labState.r_drive_k}k</text>
      </g>
      <line x1="220" y1="135" x2="245" y2="135" stroke="#94a3b8" stroke-width="2"/>
      <line x1="325" y1="135" x2="470" y2="135" stroke="#94a3b8" stroke-width="2"/>
      <line x1="395" y1="135" x2="395" y2="165" stroke="#64748b" stroke-width="2"/>
      <g class="comp-hit" data-focus="diode">
        <rect x="330" y="165" width="130" height="42" rx="8" fill="#172033" stroke="#f97316" stroke-width="1.6"/>
        <text x="395" y="183" fill="#e2e8f0" font-size="11" font-weight="700" text-anchor="middle">${escHtml(dName)} (${labState.symmetry})</text>
        <text x="395" y="198" fill="#fdba74" font-size="10" text-anchor="middle">Hard Shunt → GND</text>
      </g>`;
  } else if (labState.topology === "fuzz") {
    coreSvg = `
      <g class="comp-hit" data-focus="vcc">
        <rect x="295" y="24" width="120" height="36" rx="8" fill="#2a151b" stroke="#ef4444" stroke-width="1.8"/>
        <text x="355" y="46" fill="#fecaca" font-size="12" font-weight="700" text-anchor="middle">🔋 Vcc = ${labState.vcc.toFixed(1)} V</text>
      </g>
      <line x1="355" y1="60" x2="355" y2="100" stroke="#ef4444" stroke-width="2"/>
      <g class="comp-hit" data-focus="r_drive_k">
        <circle cx="355" cy="135" r="36" fill="#172033" stroke="#ef4444" stroke-width="2"/>
        <text x="355" y="132" fill="#e2e8f0" font-size="11" font-weight="700" text-anchor="middle">Q1/Q2 Fuzz</text>
        <text x="355" y="147" fill="#fca5a5" font-size="10" text-anchor="middle">Gain ${labState.r_drive_k}k</text>
      </g>
      <line x1="220" y1="135" x2="319" y2="135" stroke="#94a3b8" stroke-width="2"/>
      <line x1="391" y1="135" x2="470" y2="135" stroke="#94a3b8" stroke-width="2"/>`;
  } else {
    coreSvg = `
      <g class="comp-hit" data-focus="l_mh">
        <rect x="250" y="96" width="105" height="38" rx="8" fill="#172033" stroke="#eab308" stroke-width="1.8"/>
        <text x="302" y="114" fill="#fef08a" font-size="11" font-weight="700" text-anchor="middle">L = ${labState.l_mh} mH</text>
        <text x="302" y="128" fill="#94a3b8" font-size="10" text-anchor="middle">Fasel Inductor</text>
      </g>
      <g class="comp-hit" data-focus="r_q_k">
        <rect x="370" y="96" width="95" height="38" rx="8" fill="#172033" stroke="#38bdf8" stroke-width="1.8"/>
        <text x="417" y="114" fill="#bae6fd" font-size="11" font-weight="700" text-anchor="middle">Q = ${qWah.toFixed(1)}</text>
        <text x="417" y="128" fill="#94a3b8" font-size="10" text-anchor="middle">f₀ = ${Math.round(fWah)} Hz</text>
      </g>
      <line x1="220" y1="135" x2="250" y2="115" stroke="#94a3b8" stroke-width="2"/>
      <line x1="355" y1="115" x2="370" y2="115" stroke="#94a3b8" stroke-width="2"/>
      <line x1="465" y1="115" x2="470" y2="135" stroke="#94a3b8" stroke-width="2"/>`;
  }

  document.getElementById("lab-svg-wrap").innerHTML = `
    <svg viewBox="0 0 680 225" xmlns="http://www.w3.org/2000/svg">
      <text x="16" y="22" fill="#8b96b0" font-size="11" font-weight="700">WDF SCHEMATIC — CLICK ANY COMPONENT TO EDIT</text>
      <text x="664" y="22" fill="#38bdf8" font-size="11" font-weight="700" text-anchor="end">HPF ${Math.round(fHp)} Hz • LPF ${Math.round(fLp)} Hz • Vcc ${labState.vcc.toFixed(1)}V</text>
      <!-- Input Jack -->
      <circle cx="34" cy="135" r="14" fill="#141824" stroke="#22c55e" stroke-width="2"/>
      <text x="34" y="139" fill="#bbf7d0" font-size="10" font-weight="700" text-anchor="middle">IN</text>
      <line x1="48" y1="135" x2="72" y2="135" stroke="#94a3b8" stroke-width="2"/>
      <!-- C_in -->
      <g class="comp-hit" data-focus="c_in_nf">
        <rect x="72" y="110" width="66" height="50" rx="7" fill="#151b2b" stroke="#22c55e" stroke-width="1.5"/>
        <text x="105" y="131" fill="#e2e8f0" font-size="11" font-weight="700" text-anchor="middle">C_in</text>
        <text x="105" y="147" fill="#86efac" font-size="10" text-anchor="middle">${labState.c_in_nf} nF</text>
      </g>
      <line x1="138" y1="135" x2="152" y2="135" stroke="#94a3b8" stroke-width="2"/>
      <!-- R_in -->
      <g class="comp-hit" data-focus="r_in_k">
        <rect x="152" y="110" width="68" height="50" rx="7" fill="#151b2b" stroke="#38bdf8" stroke-width="1.5"/>
        <text x="186" y="131" fill="#e2e8f0" font-size="11" font-weight="700" text-anchor="middle">R_in</text>
        <text x="186" y="147" fill="#7dd3fc" font-size="10" text-anchor="middle">${labState.r_in_k} kΩ</text>
      </g>
      ${coreSvg}
      <!-- Tone Filter -->
      <g class="comp-hit" data-focus="c_tone_nf">
        <rect x="470" y="110" width="84" height="50" rx="7" fill="#151b2b" stroke="#a855f7" stroke-width="1.5"/>
        <text x="512" y="131" fill="#e2e8f0" font-size="11" font-weight="700" text-anchor="middle">C_tone</text>
        <text x="512" y="147" fill="#d8b4fe" font-size="10" text-anchor="middle">${labState.c_tone_nf} nF</text>
      </g>
      <line x1="554" y1="135" x2="574" y2="135" stroke="#94a3b8" stroke-width="2"/>
      <!-- Level -->
      <g class="comp-hit" data-focus="level">
        <rect x="574" y="112" width="54" height="46" rx="7" fill="#151b2b" stroke="#64748b" stroke-width="1.5"/>
        <text x="601" y="132" fill="#e2e8f0" font-size="10" font-weight="700" text-anchor="middle">LVL</text>
        <text x="601" y="146" fill="#cbd5e1" font-size="10" text-anchor="middle">${Math.round(labState.level*100)}%</text>
      </g>
      <line x1="628" y1="135" x2="642" y2="135" stroke="#94a3b8" stroke-width="2"/>
      <circle cx="654" cy="135" r="14" fill="#141824" stroke="#38bdf8" stroke-width="2"/>
      <text x="654" y="139" fill="#bae6fd" font-size="9.5" font-weight="700" text-anchor="middle">OUT</text>
    </svg>`;

  document.querySelectorAll("#lab-svg-wrap .comp-hit").forEach((g) => {
    g.addEventListener("click", () => {
      const key = g.dataset.focus;
      document.querySelectorAll(".lab-ctrl-box").forEach((b) => b.classList.toggle("hl", b.dataset.ctrl === key));
      const inp = document.querySelector(`[data-lab-key="${key}"]`);
      if (inp) inp.focus();
    });
  });
}

function renderLabControls() {
  const wrap = document.getElementById("lab-controls");
  wrap.innerHTML = `
    <div class="lab-ctrl-box" data-ctrl="topology">
      <div class="knob-row"><div class="knob-label"><span>Topology</span></div>
        <select data-lab-key="topology">
          <option value="soft" ${labState.topology==="soft"?"selected":""}>Soft Feedback (TS808 / SD-1)</option>
          <option value="hard" ${labState.topology==="hard"?"selected":""}>Hard Shunt (RAT / Dist+)</option>
          <option value="fuzz" ${labState.topology==="fuzz"?"selected":""}>Asymmetric Fuzz (Fuzz Face)</option>
          <option value="wah"  ${labState.topology==="wah"?"selected":""}>RLC Resonant Wah (CryBaby)</option>
        </select>
      </div>
    </div>
    <div class="lab-ctrl-box" data-ctrl="diode">
      <div class="knob-row"><div class="knob-label"><span>Diode Chemistry</span></div>
        <select data-lab-key="diode">
          ${Object.entries(DIODE_MODELS).map(([k, v]) => `<option value="${k}" ${labState.diode===k?"selected":""}>${escHtml(v.name)}</option>`).join("")}
        </select>
      </div>
    </div>
    <div class="lab-ctrl-box" data-ctrl="symmetry">
      <div class="knob-row"><div class="knob-label"><span>Diode Symmetry</span></div>
        <select data-lab-key="symmetry">
          <option value="1+1" ${labState.symmetry==="1+1"?"selected":""}>1+1 Symmetric (Odd Harmonics)</option>
          <option value="2+1" ${labState.symmetry==="2+1"?"selected":""}>2+1 Asymmetric (SD-1 Even Harm.)</option>
          <option value="3+1" ${labState.symmetry==="3+1"?"selected":""}>3+1 Heavy Asymmetric</option>
          <option value="1+0" ${labState.symmetry==="1+0"?"selected":""}>1+0 Half-Wave Rectifier</option>
        </select>
      </div>
    </div>
    <div class="lab-ctrl-box" data-ctrl="r_drive_k">
      <div class="knob-row"><div class="knob-label"><span>R_drive (Gain)</span><span>${labState.r_drive_k} kΩ</span></div>
        <input type="range" data-lab-key="r_drive_k" min="10" max="500" step="5" value="${labState.r_drive_k}" />
      </div>
    </div>
    <div class="lab-ctrl-box" data-ctrl="r_in_k">
      <div class="knob-row"><div class="knob-label"><span>R_in (Series)</span><span>${labState.r_in_k} kΩ</span></div>
        <input type="range" data-lab-key="r_in_k" min="1" max="68" step="0.5" value="${labState.r_in_k}" />
      </div>
    </div>
    <div class="lab-ctrl-box" data-ctrl="c_in_nf">
      <div class="knob-row"><div class="knob-label"><span>C_in (Bass Cut)</span><span>${labState.c_in_nf} nF</span></div>
        <input type="range" data-lab-key="c_in_nf" min="4" max="2200" step="2" value="${labState.c_in_nf}" />
      </div>
    </div>
    <div class="lab-ctrl-box" data-ctrl="c_tone_nf">
      <div class="knob-row"><div class="knob-label"><span>C_tone (LPF Cap)</span><span>${labState.c_tone_nf} nF</span></div>
        <input type="range" data-lab-key="c_tone_nf" min="3" max="470" step="1" value="${labState.c_tone_nf}" />
      </div>
    </div>
    <div class="lab-ctrl-box" data-ctrl="vcc">
      <div class="knob-row"><div class="knob-label"><span>Supply Voltage Vcc</span><span>${labState.vcc.toFixed(1)} V</span></div>
        <input type="range" data-lab-key="vcc" min="2.5" max="18.0" step="0.1" value="${labState.vcc}" />
      </div>
    </div>
    <div class="lab-ctrl-box" data-ctrl="l_mh">
      <div class="knob-row"><div class="knob-label"><span>Wah Inductor L / Sweep</span><span>${labState.l_mh} mH (${Math.round(labState.wah_pos*100)}%)</span></div>
        <input type="range" data-lab-key="wah_pos" min="0" max="1" step="0.01" value="${labState.wah_pos}" />
      </div>
    </div>
    <div class="lab-ctrl-box" data-ctrl="level">
      <div class="knob-row"><div class="knob-label"><span>Output Level</span><span>${Math.round(labState.level*100)}%</span></div>
        <input type="range" data-lab-key="level" min="0.1" max="1.6" step="0.02" value="${labState.level}" />
      </div>
    </div>`;

  wrap.querySelectorAll("[data-lab-key]").forEach((el) => {
    const evt = el.tagName === "SELECT" ? "change" : "input";
    el.addEventListener(evt, () => {
      const k = el.dataset.labKey;
      labState[k] = el.tagName === "SELECT" ? el.value : parseFloat(el.value);
      labState.activePreset = "custom";
      pedalDefsById.lab.enabled = true;
      updatePedalAudio("lab");
      renderLabSvg();
      renderLabPlots();
      renderLabCpp();
      // Update label inline without losing focus
      const lbl = el.parentElement.querySelector(".knob-label span:last-child");
      if (lbl && el.tagName === "INPUT") {
        if (k === "r_drive_k" || k === "r_in_k") lbl.textContent = `${labState[k]} kΩ`;
        else if (k === "c_in_nf" || k === "c_tone_nf") lbl.textContent = `${labState[k]} nF`;
        else if (k === "vcc") lbl.textContent = `${labState.vcc.toFixed(1)} V`;
        else if (k === "wah_pos") lbl.textContent = `${labState.l_mh} mH (${Math.round(labState.wah_pos*100)}%)`;
        else if (k === "level") lbl.textContent = `${Math.round(labState.level*100)}%`;
      }
      renderChainSummary();
    });
  });
}

function renderLabPlots() {
  // 1) Transfer Curve
  const cv = document.getElementById("cv-lab-xfer"), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, pad = 20;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = "rgba(148,163,184,0.18)";
  ctx.beginPath(); ctx.moveTo(W/2, pad); ctx.lineTo(W/2, H-pad); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(pad, H/2); ctx.lineTo(W-pad, H/2); ctx.stroke();
  // Unity reference dashed
  ctx.strokeStyle = "rgba(148,163,184,0.22)"; ctx.setLineDash([4,4]);
  ctx.beginPath(); ctx.moveTo(pad, H-pad); ctx.lineTo(W-pad, pad); ctx.stroke();
  ctx.setLineDash([]);

  const dc0 = evalLabPoint(0, labState);
  ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.2;
  ctx.beginPath();
  for (let i = 0; i <= 160; i++) {
    const x = (i / 160) * 2 - 1;
    const y = Math.max(-1, Math.min(1, evalLabPoint(x, labState) - dc0));
    const px = pad + (i / 160) * (W - 2 * pad);
    const py = H / 2 - y * (H / 2 - pad);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.stroke();

  // 2) Bode Magnitude Response (20 Hz -> 20 kHz)
  const bcv = document.getElementById("cv-lab-bode"), bctx = bcv.getContext("2d");
  const BW = bcv.width, BH = bcv.height;
  bctx.clearRect(0, 0, BW, BH);
  bctx.strokeStyle = "rgba(148,163,184,0.16)";
  bctx.beginPath(); bctx.moveTo(pad, BH/2); bctx.lineTo(BW-pad, BH/2); bctx.stroke();
  const { fHp, fLp, fWah, qWah } = labCutoffs(labState);
  bctx.strokeStyle = "#a855f7"; bctx.lineWidth = 2.2;
  bctx.beginPath();
  for (let i = 0; i <= 140; i++) {
    const f = 20 * Math.pow(1000, i / 140);
    let mag = 1.0;
    if (labState.topology === "wah") {
      const r = f / fWah;
      mag = 1.0 / Math.sqrt(Math.pow(1 - r*r, 2) + Math.pow(r / qWah, 2));
      mag = Math.min(8.0, mag * 0.65);
    } else {
      const hp = (f / fHp) / Math.sqrt(1 + Math.pow(f / fHp, 2));
      const lp = 1.0 / Math.sqrt(1 + Math.pow(f / fLp, 2));
      mag = hp * lp;
    }
    const db = Math.max(-24, Math.min(18, 20 * Math.log10(Math.max(mag, 1e-4))));
    const px = pad + (i / 140) * (BW - 2 * pad);
    const py = pad + (1 - (db + 24) / 42) * (BH - 2 * pad);
    if (i === 0) bctx.moveTo(px, py); else bctx.lineTo(px, py);
  }
  bctx.stroke();
  bctx.fillStyle = "#8b96b0"; bctx.font = "10px monospace";
  bctx.fillText("20Hz", pad, BH - 5); bctx.fillText("1kHz", BW/2 - 12, BH - 5); bctx.fillText("20kHz", BW - 42, BH - 5);
}

function renderLabCpp() {
  const d = DIODE_MODELS[labState.diode] || DIODE_MODELS.silicon;
  const code = `// Bare-metal RPi4 chowdsp_wdf circuit (${labState.activePreset})
// Topology: ${labState.topology} | Diode: ${d.name} (${labState.symmetry}) | Vcc: ${labState.vcc.toFixed(1)}V
chowdsp::wdft::ResistiveVoltageSourceT<float> Vs{ ${(labState.r_in_k * 1000).toFixed(1)}f };
chowdsp::wdft::CapacitorT<float> C_in{ ${(labState.c_in_nf * 1e-9).toExponential(2)}f, 48000.0f };
chowdsp::wdft::CapacitorT<float> C_tone{ ${(labState.c_tone_nf * 1e-9).toExponential(2)}f, 48000.0f };
chowdsp::wdft::WDFParallelT<float, decltype(Vs), decltype(C_in)> P1{ Vs, C_in };
chowdsp::wdft::DiodePairT<float, decltype(P1)> D1{ P1, ${d.is.toExponential(2)}f, 25.85e-3f, ${d.n.toFixed(3)}f };
// Pre-gain: ${(labState.r_drive_k / Math.max(labState.r_in_k, 0.5)).toFixed(1)}x | Level: ${labState.level.toFixed(2)}`;
  document.getElementById("lab-cpp").textContent = code;
}

function renderLabAll() {
  renderLabPresets();
  renderLabSvg();
  renderLabControls();
  renderLabPlots();
  renderLabCpp();
}

document.getElementById("btn-lab-engage").addEventListener("click", () => {
  pedalDefsById.lab.enabled = !pedalDefsById.lab.enabled;
  updatePedalAudio("lab");
  renderPedalboardUI();
});
document.getElementById("btn-lab-solo-di").addEventListener("click", () => {
  pedalDefsById.lab.enabled = true;
  pedalDefsById.cab.enabled = true;
  pedalDefsById.overdrive.enabled = false;
  pedalDefsById.fuzz.enabled = false;
  pedalDefsById.wah.enabled = false;
  for (const id of pedalOrder) updatePedalAudio(id);
  renderPedalboardUI();
  startPlaybackForFeed("di");
});
document.getElementById("btn-copy-cpp").addEventListener("click", () => {
  navigator.clipboard?.writeText(document.getElementById("lab-cpp").textContent || "");
  setStatus("Copied C++ chowdsp_wdf snippet!");
});

// --- Render Patchable Pedalboard UI ---
function renderChainSummary() {
  const el = document.getElementById("chain-summary");
  const feedName = feedSelect.options[feedSelect.selectedIndex]?.text || activeFeed;
  const parts = [`<span class="chain-node on">🎸 ${escHtml(feedName)}</span>`];
  for (const id of pedalOrder) {
    const d = pedalDefsById[id];
    parts.push(`<span class="chain-arrow">→</span>`);
    parts.push(`<span class="chain-node ${d.enabled ? "on" : "off"}">${escHtml(d.name)}</span>`);
  }
  parts.push(`<span class="chain-arrow">→</span><span class="chain-node on">🔊 Out</span>`);
  el.innerHTML = parts.join("");
}

function renderPedalboardUI() {
  const grid = document.getElementById("pedalboard-grid");
  grid.innerHTML = "";
  pedalOrder.forEach((id, idx) => {
    const def = pedalDefsById[id];
    const box = document.createElement("div");
    box.className = "stompbox" + (def.enabled ? " on" : "");
    box.style.setProperty("--pedal-color", def.color);

    let selectsHtml = "";
    for (const sel of def.selects || []) {
      const opts = sel.options.map(([val, lbl]) =>
        `<option value="${escHtml(val)}" ${def.params[sel.key] === val ? "selected" : ""}>${escHtml(lbl)}</option>`
      ).join("");
      selectsHtml += `<div class="knob-row"><div class="knob-label"><span>${sel.label}</span></div><select data-pid="${id}" data-key="${sel.key}">${opts}</select></div>`;
    }

    let knobsHtml = "";
    for (const c of def.controls) {
      const val = def.params[c.key];
      knobsHtml += `
        <div class="knob-row">
          <div class="knob-label"><span>${c.label}</span><span id="val-${id}-${c.key}">${c.fmt(val)}</span></div>
          <input type="range" data-pid="${id}" data-key="${c.key}" min="${c.min}" max="${c.max}" step="${c.step}" value="${val}" />
        </div>`;
    }

    box.innerHTML = `
      <div class="stomp-head">
        <div class="stomp-title"><span class="led"></span>${escHtml(def.name)}</div>
        <div class="move-btns">
          <button data-move="-1" data-idx="${idx}" ${idx === 0 ? "disabled" : ""}>◀</button>
          <button data-move="1" data-idx="${idx}" ${idx === pedalOrder.length - 1 ? "disabled" : ""}>▶</button>
        </div>
      </div>
      ${selectsHtml}
      ${knobsHtml}
      <button class="stomp-btn" data-toggle="${id}">${def.enabled ? "● ENGAGED" : "○ BYPASSED"}</button>`;
    grid.appendChild(box);
  });

  grid.querySelectorAll("button[data-toggle]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.toggle;
      pedalDefsById[id].enabled = !pedalDefsById[id].enabled;
      updatePedalAudio(id);
      renderPedalboardUI();
    });
  });
  grid.querySelectorAll("button[data-move]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const i = parseInt(btn.dataset.idx, 10), j = i + parseInt(btn.dataset.move, 10);
      if (j < 0 || j >= pedalOrder.length) return;
      [pedalOrder[i], pedalOrder[j]] = [pedalOrder[j], pedalOrder[i]];
      rebuildPedalChain();
      renderPedalboardUI();
    });
  });
  grid.querySelectorAll("input[type=range]").forEach((inp) => {
    inp.addEventListener("input", () => {
      const id = inp.dataset.pid, key = inp.dataset.key, val = parseFloat(inp.value);
      pedalDefsById[id].params[key] = val;
      const ctrl = pedalDefsById[id].controls.find((c) => c.key === key);
      const lbl = document.getElementById(`val-${id}-${key}`);
      if (ctrl && lbl) lbl.textContent = ctrl.fmt(val);
      updatePedalAudio(id);
    });
  });
  grid.querySelectorAll("select[data-pid]").forEach((sel) => {
    sel.addEventListener("change", () => {
      pedalDefsById[sel.dataset.pid].params[sel.dataset.key] = sel.value;
      updatePedalAudio(sel.dataset.pid);
    });
  });
  renderChainSummary();
}

function applyRigPreset(spec) {
  for (const def of PEDAL_DEFS) {
    def.enabled = Boolean(spec[def.id]);
    if (spec[def.id] && typeof spec[def.id] === "object") Object.assign(def.params, spec[def.id]);
    updatePedalAudio(def.id);
  }
  renderPedalboardUI();
}

document.getElementById("btn-preset-clean").addEventListener("click", () => applyRigPreset({
  cab: { preset: CAB_OPTIONS.find(([k]) => k.includes("blackface") || k.includes("tweed"))?.[0] || DEFAULT_CAB, mix: 1.0 },
  chorus: { rate: 0.7, depth: 0.4, mix: 0.35 }, reverb: { decay: 2.0, mix: 0.32 }
}));
document.getElementById("btn-preset-metal").addEventListener("click", () => applyRigPreset({
  overdrive: { drive: 0.45, tone: 0.65, level: 0.9, diode: "silicon" },
  cab: { preset: CAB_OPTIONS.find(([k]) => k.includes("thunder") || k.includes("studio_57"))?.[0] || DEFAULT_CAB, mix: 1.0 },
  delay: { time: 0.36, feedback: 0.32, tone: 2400, wow: 0.15, mix: 0.25 },
}));
document.getElementById("btn-preset-kaoss").addEventListener("click", () => applyRigPreset({
  wah: { pedal: 0.55, q: 5.5, mix: 0.85 },
  fuzz: { fuzz: 0.85, vcc: 4.5, tone: 0.55, level: 0.85 },
  cab: { preset: CAB_OPTIONS.find(([k]) => k.includes("plexi") || k.includes("british"))?.[0] || DEFAULT_CAB, mix: 1.0 },
  delay: { time: 0.42, feedback: 0.68, tone: 2000, wow: 0.45, mix: 0.48 },
  reverb: { decay: 2.6, mix: 0.35 },
}));
document.getElementById("btn-preset-dry").addEventListener("click", () => applyRigPreset({}));

function renderPreAmpButtons() {
  const wrap = document.getElementById("pre-amp-buttons");
  wrap.innerHTML = "";
  const items = [
    { feed: "di", label: "Raw Guitar DI (Bypass Neural Amp — Test Pedals Pure!)" },
    ...(PAYLOAD.pre_amp_wdf || []).map((p) => ({ feed: `pre:${p.key}`, label: p.label })),
  ];
  for (const it of items) {
    const btn = document.createElement("button");
    btn.textContent = it.label;
    btn.className = activeFeed === it.feed ? "active" : "";
    btn.style.textAlign = "left";
    btn.addEventListener("click", () => startPlaybackForFeed(it.feed));
    wrap.appendChild(btn);
  }
}

// --- Transport & Tabs ---
document.getElementById("btn-play").addEventListener("click", () => {
  if (isPlaying) stopPlayback(); else startPlaybackForFeed(activeFeed);
});
feedSelect.addEventListener("change", () => {
  activeFeed = feedSelect.value;
  renderChainSummary(); renderPreAmpButtons();
  if (isPlaying) startPlaybackForFeed(activeFeed);
});
document.getElementById("btn-quick-cab").addEventListener("click", () => {
  pedalDefsById.cab.enabled = !pedalDefsById.cab.enabled;
  updatePedalAudio("cab");
  renderPedalboardUI();
});
document.getElementById("master-vol").addEventListener("input", (e) => {
  if (masterGain && audioCtx) setParamSmooth(masterGain.gain, parseFloat(e.target.value), audioCtx.currentTime, 0.015);
});

document.querySelectorAll(".tabs button").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const nextTab = btn.dataset.tab;
    if (nextTab === activeTab) return;
    activeTab = nextTab;
    document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${activeTab}`));
    if (activeTab === "lab") { renderLabPlots(); }
    if (activeTab === "switcher") drawScatter();
    if (activeTab === "curves") drawCharts();
    if (["morph", "ctrl", "switcher"].includes(activeTab)) {
      activeFeed = activeTab;
      feedSelect.value = activeFeed;
      renderChainSummary();
      if (isPlaying) await startPlaybackForFeed(activeFeed);
    }
  });
});

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.code === "Space") { e.preventDefault(); if (isPlaying) stopPlayback(); else startPlaybackForFeed(activeFeed); }
  else if (e.key === "1") setSwitcherSource("di");
  else if (e.key === "2") setSwitcherSource("gt");
  else if (e.key === "3") setSwitcherSource("pred");
});

// --- Generic Kaoss Pad ---
function setupKaossPad(canvasId, state, gridSize, getLabels, onUpdate) {
  const cv = document.getElementById(canvasId), ctx = cv.getContext("2d");
  let dragging = false;
  function setFromEvent(ev) {
    const rect = cv.getBoundingClientRect();
    const clientX = ev.touches ? ev.touches[0].clientX : ev.clientX;
    const clientY = ev.touches ? ev.touches[0].clientY : ev.clientY;
    state.u = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    state.v = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
    state.trail.push({ u: state.u, v: state.v });
    if (state.trail.length > 26) state.trail.shift();
    onUpdate(); draw();
  }
  cv.addEventListener("pointerdown", (ev) => { dragging = true; state.orbit = false; cv.setPointerCapture(ev.pointerId); setFromEvent(ev); });
  cv.addEventListener("pointermove", (ev) => { if (dragging) setFromEvent(ev); });
  cv.addEventListener("pointerup", () => { dragging = false; });

  function draw() {
    const W = cv.width, H = cv.height, labels = getLabels();
    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.16)"; ctx.lineWidth = 1;
    for (let i = 0; i < gridSize; i++) {
      const x = (i / (gridSize - 1)) * (W - 40) + 20, y = (i / (gridSize - 1)) * (H - 40) + 20;
      ctx.beginPath(); ctx.moveTo(x, 20); ctx.lineTo(x, H - 20); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(20, y); ctx.lineTo(W - 20, y); ctx.stroke();
    }
    ctx.font = "600 12px Inter, sans-serif"; ctx.fillStyle = "rgba(226, 232, 240, 0.85)";
    ctx.textAlign = "left";  ctx.fillText(labels.tl, 14, 22);
    ctx.textAlign = "right"; ctx.fillText(labels.tr, W - 14, 22);
    ctx.textAlign = "left";  ctx.fillText(labels.bl, 14, H - 10);
    ctx.textAlign = "right"; ctx.fillText(labels.br, W - 14, H - 10);

    for (let i = 1; i < state.trail.length; i++) {
      const a = state.trail[i - 1], b = state.trail[i];
      ctx.strokeStyle = `rgba(56, 189, 248, ${(i / state.trail.length) * 0.65})`; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(a.u * W, a.v * H); ctx.lineTo(b.u * W, b.v * H); ctx.stroke();
    }
    const cx = state.u * W, cy = state.v * H;
    ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
    ctx.beginPath(); ctx.moveTo(cx, 0); ctx.lineTo(cx, H); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(W, cy); ctx.stroke();
    const grad = ctx.createRadialGradient(cx, cy, 2, cx, cy, 28);
    grad.addColorStop(0, "rgba(56, 189, 248, 0.95)"); grad.addColorStop(0.45, "rgba(168, 85, 247, 0.45)"); grad.addColorStop(1, "rgba(168, 85, 247, 0)");
    ctx.fillStyle = grad; ctx.beginPath(); ctx.arc(cx, cy, 28, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#ffffff"; ctx.beginPath(); ctx.arc(cx, cy, 6, 0, Math.PI * 2); ctx.fill();
  }
  draw();
  return { draw };
}

function applyFxPad() {
  if (fxPadState.mode === "delay") {
    const time = 0.04 + fxPadState.u * 0.72, fb = (1.0 - fxPadState.v) * 0.96;
    pedalDefsById.delay.enabled = true;
    pedalDefsById.delay.params.time = time;
    pedalDefsById.delay.params.feedback = fb;
    updatePedalAudio("delay");
    document.getElementById("fxpad-coords").textContent = `Tape Delay Time = ${Math.round(time * 1000)} ms  |  Feedback = ${Math.round(fb * 100)}%`;
  } else {
    const wahPos = fxPadState.u, vcc = 2.5 + (1.0 - fxPadState.v) * 6.5;
    pedalDefsById.wah.enabled = true; pedalDefsById.fuzz.enabled = true;
    pedalDefsById.wah.params.pedal = wahPos; pedalDefsById.fuzz.params.vcc = vcc;
    updatePedalAudio("wah"); updatePedalAudio("fuzz");
    document.getElementById("fxpad-coords").textContent = `CryBaby Wah = ${Math.round(380 * Math.pow(2150/380, wahPos))} Hz  |  Fuzz Battery = ${vcc.toFixed(1)} V`;
  }
  renderChainSummary();
}

const fxPad = setupKaossPad("pad-fx", fxPadState, 5, () => fxPadState.mode === "delay"
  ? { tl: "Short • Self-Osc (96%)", tr: "Long • Self-Osc (96%)", bl: "Slapback (40ms)", br: "Long Clean (760ms)" }
  : { tl: "Heel Wah • 9V Fuzz", tr: "Toe Wah • 9V Fuzz", bl: "Heel Wah • 2.5V Sputter", br: "Toe Wah • 2.5V Sputter" },
  applyFxPad);

document.getElementById("btn-fxpad-delay").addEventListener("click", (e) => {
  fxPadState.mode = "delay"; e.target.classList.add("active"); document.getElementById("btn-fxpad-circuit").classList.remove("active");
  document.getElementById("fxpad-hint").textContent = "Drag X = Tape Delay Time (pitch swoop!) • Y = Feedback (up to 96% self-oscillation).";
  fxPad.draw();
});
document.getElementById("btn-fxpad-circuit").addEventListener("click", (e) => {
  fxPadState.mode = "circuit"; e.target.classList.add("active"); document.getElementById("btn-fxpad-delay").classList.remove("active");
  document.getElementById("fxpad-hint").textContent = "Drag X = CryBaby Wah sweep • Y = Fuzz Face Virtual Battery (9V full → 2.5V dying sputter).";
  fxPad.draw();
});
document.getElementById("btn-fxpad-orbit").addEventListener("click", (e) => {
  fxPadState.orbit = !fxPadState.orbit; e.target.textContent = `Orbit: ${fxPadState.orbit ? "On" : "Off"}`; e.target.classList.toggle("active", fxPadState.orbit);
});

// --- Morph & Control Pads ---
const morphCornerEl = document.getElementById("morph-corners");
const cornerSnaps = { TL: [0, 0], TR: [1, 0], BL: [0, 1], BR: [1, 1] };
PAYLOAD.morph.corners.forEach((c) => {
  const div = document.createElement("div"); div.className = "corner-box";
  div.innerHTML = `<div class="tag"><span>${escHtml(c.slot)} • ${escHtml(c.gear)}</span><span class="badge ${c.unseen?"unseen":"seen"}">${c.unseen?"UNSEEN":"SEEN"}</span></div>
    <div class="name" title="${escHtml(c.name)}">${escHtml(c.name)}</div><div class="bar-bg"><div class="bar-fill" id="bar-${c.slot}"></div></div>`;
  div.addEventListener("click", () => {
    const [u, v] = cornerSnaps[c.slot]; morphState.u = u; morphState.v = v; morphState.orbit = false;
    updateMorphReadout(); morphPad.draw(); applyGains();
  });
  morphCornerEl.appendChild(div);
});
function updateMorphReadout() {
  const u = morphState.u, v = morphState.v;
  const w = { TL: (1-u)*(1-v), TR: u*(1-v), BL: (1-u)*v, BR: u*v };
  for (const k of ["TL","TR","BL","BR"]) { const el = document.getElementById(`bar-${k}`); if (el) el.style.width = `${(w[k]*100).toFixed(1)}%`; }
  document.getElementById("morph-coords").textContent = `X=${u.toFixed(2)}, Y=${v.toFixed(2)} | TL ${(w.TL*100).toFixed(0)}% • TR ${(w.TR*100).toFixed(0)}% • BL ${(w.BL*100).toFixed(0)}% • BR ${(w.BR*100).toFixed(0)}%`;
}
const morphPad = setupKaossPad("pad-morph", morphState, PAYLOAD.morph.grid_size, () => ({
  tl: `TL: ${PAYLOAD.morph.corners[0].name.slice(0,22)}`, tr: `TR: ${PAYLOAD.morph.corners[1].name.slice(0,22)}`,
  bl: `BL: ${PAYLOAD.morph.corners[2].name.slice(0,22)}`, br: `BR: ${PAYLOAD.morph.corners[3].name.slice(0,22)}`,
}), () => { updateMorphReadout(); applyGains(); });
updateMorphReadout();
document.getElementById("btn-morph-orbit").addEventListener("click", (e) => {
  morphState.orbit = !morphState.orbit; e.target.textContent = `Auto-Orbit: ${morphState.orbit?"On":"Off"}`; e.target.classList.toggle("active", morphState.orbit);
});

const baseAmp = PAYLOAD.ctrl.base_amp;
document.getElementById("ctrl-base-info").innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;"><strong>${escHtml(baseAmp.name)}</strong><span class="badge ${baseAmp.unseen?"unseen":"seen"}">${baseAmp.unseen?"UNSEEN":"SEEN"}</span></div><div style="color:var(--muted);font-size:12px;margin-top:4px;">Gear: ${escHtml(baseAmp.gear)} • Base embedding perturbed along Gain &amp; EQ axes</div>`;
function updateCtrlReadout() {
  const gSig = ctrlState.u * 4 - 2, tSig = (1 - ctrlState.v) * 4 - 2;
  document.getElementById("ctrl-coords").textContent = `Gain Δ = ${gSig>=0?"+":""}${gSig.toFixed(2)}σ | Tone Δ = ${tSig>=0?"+":""}${tSig.toFixed(2)}σ`;
}
const ctrlPad = setupKaossPad("pad-ctrl", ctrlState, PAYLOAD.ctrl.grid_size, () => ({ tl: "Clean • Bright", tr: "High-Gain • Bright", bl: "Clean • Dark", br: "High-Gain • Dark" }), () => { updateCtrlReadout(); applyGains(); });
updateCtrlReadout();
document.getElementById("btn-ctrl-orbit").addEventListener("click", (e) => { ctrlState.orbit = !ctrlState.orbit; e.target.textContent = `Auto-Orbit: ${ctrlState.orbit?"On":"Off"}`; e.target.classList.toggle("active", ctrlState.orbit); });
document.getElementById("btn-ctrl-center").addEventListener("click", () => { ctrlState.u = 0.5; ctrlState.v = 0.5; ctrlState.orbit = false; updateCtrlReadout(); ctrlPad.draw(); applyGains(); });
document.getElementById("btn-ctrl-clean").addEventListener("click", () => { ctrlState.u = 0.0; ctrlState.v = 0.0; ctrlState.orbit = false; updateCtrlReadout(); ctrlPad.draw(); applyGains(); });
document.getElementById("btn-ctrl-heavy").addEventListener("click", () => { ctrlState.u = 1.0; ctrlState.v = 1.0; ctrlState.orbit = false; updateCtrlReadout(); ctrlPad.draw(); applyGains(); });

// --- Switcher & PCA ---
function setSwitcherSource(src) {
  switcherState.source = src;
  document.querySelectorAll("#ab-group button").forEach((b) => b.classList.toggle("active", b.dataset.src === src));
  applyGains();
}
document.querySelectorAll("#ab-group button").forEach((b) => b.addEventListener("click", () => setSwitcherSource(b.dataset.src)));
function renderAmpList() {
  const listEl = document.getElementById("amp-list"); listEl.innerHTML = "";
  for (const entry of PAYLOAD.switcher) {
    const row = document.createElement("div");
    row.className = "amp-row" + (entry.amp_idx === switcherState.ampIdx ? " active" : "");
    row.innerHTML = `<div style="min-width:0;flex:1;"><div style="font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${escHtml(entry.name)}</div>
      <div style="font-size:11px;color:var(--muted);">${escHtml(entry.gear)} • lag=${entry.lag} • pol=${entry.polarity>0?"+":"-"}</div></div>
      <div style="display:flex;align-items:center;gap:8px;"><span style="font-family:monospace;font-size:12px;color:var(--accent);">${entry.esr_db.toFixed(2)} dB</span>
      <span class="badge ${entry.unseen?"unseen":"seen"}">${entry.unseen?"UNSEEN":"SEEN"}</span></div>`;
    row.addEventListener("click", () => selectSwitcherAmp(entry.amp_idx));
    listEl.appendChild(row);
  }
}
function renderSelectedDescs() {
  const entry = PAYLOAD.switcher.find((e) => e.amp_idx === switcherState.ampIdx);
  const el = document.getElementById("selected-descs");
  if (!entry) { el.innerHTML = ""; return; }
  el.innerHTML = Object.entries(entry.descriptors).map(([k, v]) => `<div class="desc-item"><span style="color:var(--muted);">${escHtml(k)}</span><strong>${v}</strong></div>`).join("");
}
function selectSwitcherAmp(ampIdx) { switcherState.ampIdx = ampIdx; renderAmpList(); renderSelectedDescs(); drawScatter(); applyGains(); }
const scatterCv = document.getElementById("cv-scatter");
function drawScatter() {
  const ctx = scatterCv.getContext("2d"), W = scatterCv.width, H = scatterCv.height, pad = 28;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = "rgba(148,163,184,0.14)";
  ctx.beginPath(); ctx.moveTo(W/2, pad); ctx.lineTo(W/2, H-pad); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(pad, H/2); ctx.lineTo(W-pad, H/2); ctx.stroke();
  if (!PAYLOAD.map_points.length) return;
  const gains = PAYLOAD.map_points.map((p) => p.gain), gMin = Math.min(...gains), gMax = Math.max(...gains) + 1e-6;
  for (const p of PAYLOAD.map_points) {
    const px = pad + ((p.x+1)*0.5)*(W-2*pad), py = pad + (1-(p.y+1)*0.5)*(H-2*pad);
    const t = Math.max(0, Math.min(1, (p.gain - gMin) / (gMax - gMin)));
    const isSel = p.amp_idx === switcherState.ampIdx;
    ctx.fillStyle = `rgba(${Math.round(56+t*195)},${Math.round(189-t*95)},${Math.round(248-t*210)},${p.audible?0.95:0.35})`;
    ctx.beginPath();
    if (p.unseen) { const s = isSel?9:(p.audible?6.5:4.5); ctx.moveTo(px,py-s); ctx.lineTo(px+s,py); ctx.lineTo(px,py+s); ctx.lineTo(px-s,py); ctx.closePath(); }
    else ctx.arc(px, py, isSel?8:(p.audible?5.5:3.5), 0, Math.PI*2);
    ctx.fill();
    if (p.audible) { ctx.strokeStyle = isSel ? "#fff" : "rgba(255,255,255,0.55)"; ctx.lineWidth = isSel ? 2.5 : 1.2; ctx.stroke(); }
  }
}
scatterCv.addEventListener("click", (ev) => {
  const rect = scatterCv.getBoundingClientRect(), mx = (ev.clientX - rect.left)*(scatterCv.width/rect.width), my = (ev.clientY - rect.top)*(scatterCv.height/rect.height);
  const W = scatterCv.width, H = scatterCv.height, pad = 28;
  let best = null, bestD = 24;
  for (const p of PAYLOAD.map_points) {
    if (!p.audible) continue;
    const d = Math.hypot(pad + ((p.x+1)*0.5)*(W-2*pad) - mx, pad + (1-(p.y+1)*0.5)*(H-2*pad) - my);
    if (d < bestD) { bestD = d; best = p.amp_idx; }
  }
  if (best !== null) selectSwitcherAmp(best);
});

// --- Charts ---
function drawLineChart(canvasId, seriesList, ySuffix) {
  const cv = document.getElementById(canvasId), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, padL = 52, padR = 16, padT = 26, padB = 28;
  ctx.clearRect(0, 0, W, H);
  const rows = PAYLOAD.metrics;
  if (!rows || !rows.length) { ctx.fillStyle = "#8b95ad"; ctx.font = "13px Inter, sans-serif"; ctx.fillText("No metrics.jsonl provided.", 24, H/2); return; }
  const xs = rows.map((r) => r.epoch);
  let yMin = Infinity, yMax = -Infinity;
  for (const s of seriesList) for (const r of rows) { if (r[s.key] < yMin) yMin = r[s.key]; if (r[s.key] > yMax) yMax = r[s.key]; }
  const span = Math.max(yMax - yMin, 1e-3); yMin -= span*0.08; yMax += span*0.08;
  const mapX = (e) => padL + ((e - xs[0]) / Math.max(xs[xs.length-1] - xs[0], 1)) * (W - padL - padR);
  const mapY = (v) => padT + (1 - (v - yMin) / (yMax - yMin)) * (H - padT - padB);
  ctx.strokeStyle = "rgba(148,163,184,0.16)"; ctx.fillStyle = "#8b95ad"; ctx.font = "11px monospace";
  for (let i = 0; i <= 4; i++) {
    const v = yMin + (i/4)*(yMax - yMin), y = mapY(v);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W-padR, y); ctx.stroke();
    ctx.fillText(v.toFixed(1) + ySuffix, 6, y + 4);
  }
  seriesList.forEach((s, idx) => {
    ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2;
    ctx.beginPath();
    rows.forEach((r, i) => { const x = mapX(r.epoch), y = mapY(r[s.key]); if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y); });
    ctx.stroke();
    ctx.fillStyle = s.color; ctx.fillRect(padL + idx*145, 8, 12, 4);
    ctx.fillStyle = "#e6ebf5"; ctx.fillText(s.label, padL + idx*145 + 16, 14);
  });
}
function drawCharts() {
  drawLineChart("chart-esr", [
    { key: "train_esr_db", label: "Train", color: "#64748b", width: 1.5 },
    { key: "val_seen_esr_db", label: "Val Seen", color: "#38bdf8", width: 2 },
    { key: "val_unseen_esr_db", label: "Val UNSEEN", color: "#f97316", width: 2.5 },
  ], " dB");
  drawLineChart("chart-stft", [
    { key: "val_seen_mrstft", label: "Val Seen", color: "#38bdf8", width: 2 },
    { key: "val_unseen_mrstft", label: "Val UNSEEN", color: "#a855f7", width: 2.5 },
  ], "");
}

renderPedalboardUI();
renderPreAmpButtons();
renderLabAll();
renderAmpList();
renderSelectedDescs();
drawScatter();

// --- Animation Loop ---
const waveCv = document.getElementById("cv-wave"), waveCtx = waveCv.getContext("2d");
const fftCv = document.getElementById("cv-fft"), fftCtx = fftCv.getContext("2d");
let timeData = null, freqData = null;

function tick(ts) {
  requestAnimationFrame(tick);
  if (morphState.orbit && activeTab === "morph") {
    const t = ts * 0.00055;
    morphState.u = 0.5 + 0.44 * Math.sin(t); morphState.v = 0.5 + 0.44 * Math.sin(t * 2.0) * 0.85;
    morphState.trail.push({ u: morphState.u, v: morphState.v }); if (morphState.trail.length > 26) morphState.trail.shift();
    updateMorphReadout(); morphPad.draw(); applyGains();
  }
  if (ctrlState.orbit && activeTab === "ctrl") {
    const t = ts * 0.0006;
    ctrlState.u = 0.5 + 0.46 * Math.sin(t); ctrlState.v = 0.5 + 0.42 * Math.cos(t * 1.5);
    ctrlState.trail.push({ u: ctrlState.u, v: ctrlState.v }); if (ctrlState.trail.length > 26) ctrlState.trail.shift();
    updateCtrlReadout(); ctrlPad.draw(); applyGains();
  }
  if (fxPadState.orbit && activeTab === "pedalboard") {
    const t = ts * 0.0005;
    fxPadState.u = 0.5 + 0.42 * Math.sin(t); fxPadState.v = 0.5 + 0.40 * Math.cos(t * 1.3);
    fxPadState.trail.push({ u: fxPadState.u, v: fxPadState.v }); if (fxPadState.trail.length > 26) fxPadState.trail.shift();
    applyFxPad(); fxPad.draw();
  }
  if (isPlaying && audioCtx && decodedCache.di) {
    const dur = decodedCache.di.duration;
    const pos = ((audioCtx.currentTime - loopStartTime) % dur + dur) % dur;
    document.getElementById("time-readout").textContent = `${pos.toFixed(1)}s / ${dur.toFixed(1)}s`;
  }
  waveCtx.fillStyle = "#090b10"; waveCtx.fillRect(0, 0, waveCv.width, waveCv.height);
  fftCtx.fillStyle = "#090b10"; fftCtx.fillRect(0, 0, fftCv.width, fftCv.height);
  if (analyser && isPlaying) {
    if (!timeData) { timeData = new Float32Array(analyser.fftSize); freqData = new Uint8Array(analyser.frequencyBinCount); }
    analyser.getFloatTimeDomainData(timeData);
    waveCtx.strokeStyle = "#38bdf8"; waveCtx.lineWidth = 1.6;
    waveCtx.beginPath();
    const step = Math.max(1, Math.floor(timeData.length / waveCv.width));
    for (let x = 0; x < waveCv.width; x++) {
      const y = (0.5 - (timeData[x * step] || 0) * 0.45) * waveCv.height;
      if (x === 0) waveCtx.moveTo(x, y); else waveCtx.lineTo(x, y);
    }
    waveCtx.stroke();
    analyser.getByteFrequencyData(freqData);
    const bins = Math.min(256, freqData.length), barW = fftCv.width / bins;
    for (let i = 0; i < bins; i++) {
      const h = (freqData[i] / 255) * fftCv.height;
      fftCtx.fillStyle = `hsl(${200 + (i / bins) * 110}, 85%, 58%)`;
      fftCtx.fillRect(i * barW, fftCv.height - h, Math.max(1, barW - 0.5), h);
    }
  }
}
requestAnimationFrame(tick);
</script>
</body>
</html>
"""
