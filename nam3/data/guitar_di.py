"""Build a segmented, pre-chunked Master DI Bank for amp rendering & embedding training.

Sources combined:
1. Deterministic analytical probes (2 chunks):
   - probe_eq: low-level (-24 dBFS) log sine sweep + pink noise for linear-regime EQ measurement.
   - probe_dynamics: multi-level (-30 to -1 dBFS) 220/440 Hz tone bursts + transients for THD / gain / sag.
2. NAM official training input (v3_0_0.wav) — diverse active 3.0s chunks.
3. Real unprocessed electric guitar DI from HuggingFace (`Julian-br/GuitarJam`) — split into
   strictly disjoint `train` and `val` recordings so validation tests unseen guitar playing.
4. Any optional user-supplied raw DI `.wav`/`.flac` files placed in `di_sources/custom/`.

Chunking design:
- Each chunk is `chunk_sec` (default 3.0s @ 48 kHz) of clean audio, PLUS `pad_sec` (default 0.20s = 9,600 samples,
  exceeding NAM A2's 6,346-sample / 132 ms receptive field) of real preceding context stored in `padded_chunks/`
  so rendering each chunk through NAM and trimming the leading `pad_samples` leaves ZERO edge transients.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import requests
import soundfile as sf
from scipy import signal

SAMPLE_RATE = 48_000
DEFAULT_CHUNK_SEC = 3.0
DEFAULT_PAD_SEC = 0.20  # 9,600 samples > NAM A2 6,346-sample receptive field

NAM_V3_URLS = [
    # Official NAM v3_0_0.wav & input.wav from sdatkinson/neural-amp-modeler
    "https://drive.usercontent.google.com/download?id=1Pgf8PdE0rKB1TD4TRPKbpNo1ByR3IOm9&export=download&confirm=t",
    "https://drive.usercontent.google.com/download?id=1KbaS4oXXNEuh2aCPLwKrPdf5KFOjda8G&export=download&confirm=t",
]


def db_to_amp(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def rms_db(x: np.ndarray, eps: float = 1e-12) -> float:
    val = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + eps))
    return float(20.0 * math.log10(max(val, eps)))


def peak_db(x: np.ndarray, eps: float = 1e-12) -> float:
    val = float(np.max(np.abs(x))) if x.size else 0.0
    return float(20.0 * math.log10(max(val, eps)))


def resample_to_target(audio: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)
    audio = np.asarray(audio, dtype=np.float32)
    if orig_sr == target_sr:
        return audio
    gcd = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // gcd
    down = int(orig_sr) // gcd
    return signal.resample_poly(audio, up, down).astype(np.float32)


def _make_pink_noise(num_samples: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(num_samples)
    freqs = np.fft.rfftfreq(num_samples, d=1.0 / SAMPLE_RATE)
    spec = np.fft.rfft(white)
    # 1/sqrt(f) magnitude shaping from 40 Hz to 18 kHz
    scale = np.ones_like(freqs)
    mask = freqs > 40.0
    scale[mask] = 1.0 / np.sqrt(freqs[mask] / 40.0)
    scale[freqs < 40.0] = 0.0
    scale[freqs > 18_000.0] = 0.0
    pink = np.fft.irfft(spec * scale, n=num_samples)
    pink = pink / (np.sqrt(np.mean(pink**2)) + 1e-12)
    return pink.astype(np.float32)


def generate_analytical_probes(
    sr: int = SAMPLE_RATE,
    chunk_sec: float = DEFAULT_CHUNK_SEC,
    pad_sec: float = DEFAULT_PAD_SEC,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Create 2 deterministic analytical probe chunks with real lead-in padding.

    Chunk 0 (`probe_eq`): Low-level (-24 dBFS RMS) pink noise + log sine sweep (50 Hz -> 12 kHz)
                          to measure linear-regime EQ without driving heavy clipping.
    Chunk 1 (`probe_dynamics`): Multi-level (-30, -21, -15, -9, -3 dBFS peak) 220/440 Hz tone bursts
                                + percussive exponential bursts to measure THD, compression, and sag.
    """
    rng = np.random.default_rng(seed)
    n_chunk = int(round(chunk_sec * sr))
    n_pad = int(round(pad_sec * sr))

    # --- Chunk 0: Linear-regime EQ probe ---
    half = n_chunk // 2
    t_sweep = np.arange(half, dtype=np.float64) / sr
    sweep = signal.chirp(t_sweep, f0=50.0, f1=12_000.0, t1=t_sweep[-1], method="logarithmic")
    fade = min(int(0.01 * sr), half // 10)
    win = np.ones(half, dtype=np.float64)
    win[:fade] = np.linspace(0.0, 1.0, fade)
    win[-fade:] = np.linspace(1.0, 0.0, fade)
    sweep = (sweep * win).astype(np.float32)
    sweep = sweep * (db_to_amp(-24.0) / (np.sqrt(np.mean(sweep**2)) + 1e-12))

    pink_len = n_chunk - half
    pink = _make_pink_noise(pink_len, rng) * db_to_amp(-24.0)
    eq_clean = np.concatenate([sweep, pink]).astype(np.float32)
    eq_padded = np.concatenate([np.zeros(n_pad, dtype=np.float32), eq_clean])

    # --- Chunk 1: Dynamics / THD / Sag probe ---
    levels_db = [-30.0, -21.0, -15.0, -9.0, -3.0]
    n_tones = len(levels_db)
    tone_sec = 0.40
    n_tone = int(round(tone_sec * sr))
    segments: list[np.ndarray] = []
    tone_layout: list[dict[str, Any]] = []
    cursor = 0

    for lvl in levels_db:
        t = np.arange(n_tone, dtype=np.float64) / sr
        # Pure 220 Hz sine so 2nd/3rd/4th/5th harmonics (440, 660, 880, 1100 Hz) are unambiguous
        sig = np.sin(2.0 * math.pi * 220.0 * t)
        env = np.ones(n_tone, dtype=np.float64)
        f_len = int(0.015 * sr)
        env[:f_len] = np.linspace(0.0, 1.0, f_len)
        env[-f_len:] = np.linspace(1.0, 0.0, f_len)
        sig = (sig * env * db_to_amp(lvl)).astype(np.float32)
        segments.append(sig)
        tone_layout.append({"level_db": lvl, "freq_hz": 220.0, "start": cursor, "end": cursor + n_tone})
        cursor += n_tone

    # Fill remainder with percussive guitar-like plucked transients at rising amplitudes
    rem = n_chunk - cursor
    if rem > 0:
        t_rem = np.arange(rem, dtype=np.float64) / sr
        pluck = np.zeros(rem, dtype=np.float64)
        n_plucks = 4
        step = rem // n_plucks
        pluck_levels = [-18.0, -12.0, -6.0, -1.5]
        for idx in range(n_plucks):
            s = idx * step
            e = min(rem, s + step)
            dt = np.arange(e - s, dtype=np.float64) / sr
            # Guitar power-chord harmonic series (E2=82.41, B2=123.47, E3=164.81 Hz)
            chord = (
                0.55 * np.sin(2 * math.pi * 82.41 * dt)
                + 0.30 * np.sin(2 * math.pi * 123.47 * dt)
                + 0.25 * np.sin(2 * math.pi * 164.81 * dt)
                + 0.15 * np.sin(2 * math.pi * 246.94 * dt)
            )
            env = (1.0 - np.exp(-dt / 0.002)) * np.exp(-dt / 0.09)
            part = chord * env
            part = part / (np.max(np.abs(part)) + 1e-12) * db_to_amp(pluck_levels[idx])
            pluck[s:e] = part
        segments.append(pluck.astype(np.float32))

    dyn_clean = np.concatenate(segments)[:n_chunk].astype(np.float32)
    dyn_padded = np.concatenate([np.zeros(n_pad, dtype=np.float32), dyn_clean])

    return [
        {
            "name": "probe_eq",
            "source": "analytical_probe",
            "split": "probe",
            "clean": eq_clean,
            "padded": eq_padded,
            "extra": {"sweep_samples": half, "pink_samples": pink_len, "target_rms_db": -24.0},
        },
        {
            "name": "probe_dynamics",
            "source": "analytical_probe",
            "split": "probe",
            "clean": dyn_clean,
            "padded": dyn_padded,
            "extra": {"tone_bursts": tone_layout},
        },
    ]


def download_nam_v3_probe(dest_dir: Path, timeout: float = 60.0) -> Path:
    """Download NAM's official v3_0_0.wav probe into dest_dir (cached)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / "v3_0_0.wav"
    if out_path.exists() and out_path.stat().st_size > 100_000:
        if out_path.read_bytes()[:4] == b"RIFF":
            return out_path
        out_path.unlink()

    last_err: Exception | None = None
    for url in NAM_V3_URLS:
        try:
            print(f"Downloading NAM v3_0_0.wav from {url} ...", flush=True)
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            if resp.content[:4] != b"RIFF":
                raise ValueError(f"Expected RIFF WAV header, got {resp.content[:16]!r}")
            out_path.write_bytes(resp.content)
            return out_path
        except Exception as exc:
            last_err = exc
            print(f"  [warn] Failed from {url}: {exc}", flush=True)

    raise RuntimeError(f"Could not download NAM v3_0_0.wav from mirrors: {last_err}")


def fetch_guitarjam_subset(
    dest_dir: Path,
    num_clips: int = 24,
    target_sr: int = SAMPLE_RATE,
    dataset_name: str = "Julian-br/GuitarJam",
) -> list[Path]:
    """Stream a small subset of unprocessed raw electric guitar DI clips from HuggingFace."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(dest_dir.glob("guitarjam_*.flac"))
    if len(existing) >= num_clips:
        print(f"Using {len(existing[:num_clips])} cached GuitarJam clips in {dest_dir}", flush=True)
        return existing[:num_clips]

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Install `datasets` (`pip install datasets soundfile`) to stream Julian-br/GuitarJam."
        ) from exc

    print(f"Streaming {num_clips} clips from HuggingFace dataset `{dataset_name}` ...", flush=True)
    ds = load_dataset(dataset_name, split="train", streaming=True)
    saved: list[Path] = []
    for idx, row in enumerate(ds):
        if len(saved) >= num_clips:
            break
        out_path = dest_dir / f"guitarjam_{idx:04d}.flac"
        if out_path.exists():
            saved.append(out_path)
            continue

        audio_obj = row.get("audio")
        if audio_obj is None:
            # Find first dict-like audio column
            for val in row.values():
                if isinstance(val, dict) and "array" in val and "sampling_rate" in val:
                    audio_obj = val
                    break
        if audio_obj is None:
            continue

        arr = resample_to_target(audio_obj["array"], int(audio_obj["sampling_rate"]), target_sr)
        if rms_db(arr) < -48.0:
            continue  # skip near-silent clips
        sf.write(out_path, arr, target_sr, subtype="PCM_24")
        saved.append(out_path)
        if len(saved) % 5 == 0 or len(saved) == 1:
            print(f"  Saved {len(saved)}/{num_clips}: {out_path.name}", flush=True)

    return saved


def extract_active_chunks(
    audio: np.ndarray,
    *,
    sr: int = SAMPLE_RATE,
    chunk_sec: float = DEFAULT_CHUNK_SEC,
    pad_sec: float = DEFAULT_PAD_SEC,
    max_chunks: int = 4,
    min_rms_db: float = -38.0,
    target_peak_dbfs: float | None = None,
    source_name: str = "audio",
    split: str = "train",
) -> list[dict[str, Any]]:
    """Slice active non-overlapping chunks from a longer waveform, keeping real preceding context."""
    n_chunk = int(round(chunk_sec * sr))
    n_pad = int(round(pad_sec * sr))
    if audio.size < n_chunk:
        return []

    audio = np.asarray(audio, dtype=np.float32)
    if target_peak_dbfs is not None:
        pk = float(np.max(np.abs(audio)))
        if pk > 1e-8:
            audio = audio * (db_to_amp(target_peak_dbfs) / pk)

    # Candidate non-overlapping windows spaced across the clip
    candidates: list[tuple[float, int]] = []
    start = n_pad
    while start + n_chunk <= audio.size:
        seg = audio[start : start + n_chunk]
        r_db = rms_db(seg)
        if r_db >= min_rms_db:
            candidates.append((r_db, start))
        start += n_chunk

    if not candidates:
        return []

    # Spread selections evenly across the file for musical diversity
    if len(candidates) > max_chunks:
        indices = np.linspace(0, len(candidates) - 1, max_chunks, dtype=int)
        chosen = [candidates[i] for i in indices]
    else:
        chosen = candidates

    out: list[dict[str, Any]] = []
    for k, (_, s) in enumerate(chosen):
        clean = audio[s : s + n_chunk].copy()
        padded = audio[s - n_pad : s + n_chunk].copy()
        out.append(
            {
                "name": f"{source_name}_c{k:02d}",
                "source": source_name,
                "split": split,
                "clean": clean,
                "padded": padded,
                "extra": {"orig_start_sample": int(s)},
            }
        )
    return out


def build_master_di_bank(
    output_dir: Path,
    *,
    di_sources_dir: Path | None = None,
    include_nam_v3: bool = True,
    guitarjam_clips: int = 20,
    guitarjam_train_chunks: int = 12,
    guitarjam_val_chunks: int = 5,
    nam_v3_chunks: int = 6,
    chunk_sec: float = DEFAULT_CHUNK_SEC,
    pad_sec: float = DEFAULT_PAD_SEC,
    sr: int = SAMPLE_RATE,
) -> dict[str, Any]:
    """Build and save the chunked Master DI Bank + manifest."""
    output_dir = Path(output_dir)
    sources_dir = Path(di_sources_dir) if di_sources_dir else (output_dir.parent / "di_sources")
    clean_dir = output_dir / "chunks"
    padded_dir = output_dir / "chunks_padded"
    clean_dir.mkdir(parents=True, exist_ok=True)
    padded_dir.mkdir(parents=True, exist_ok=True)

    all_chunks: list[dict[str, Any]] = []

    # 1. Analytical probes
    all_chunks.extend(generate_analytical_probes(sr=sr, chunk_sec=chunk_sec, pad_sec=pad_sec))

    # 2. NAM v3_0_0.wav probe
    if include_nam_v3:
        try:
            v3_path = download_nam_v3_probe(sources_dir / "nam_probe")
            v3_audio, v3_sr = sf.read(v3_path, dtype="float32")
            v3_audio = resample_to_target(v3_audio, v3_sr, sr)
            all_chunks.extend(
                extract_active_chunks(
                    v3_audio,
                    sr=sr,
                    chunk_sec=chunk_sec,
                    pad_sec=pad_sec,
                    max_chunks=nam_v3_chunks,
                    min_rms_db=-40.0,
                    source_name="nam_v3",
                    split="train",
                )
            )
        except Exception as exc:
            print(f"[warn] Skipping NAM v3_0_0.wav: {exc}", flush=True)

    # 3. GuitarJam raw electric guitar DI (disjoint train vs. val recordings!)
    if guitarjam_clips > 0:
        gj_paths = fetch_guitarjam_subset(sources_dir / "guitarjam", num_clips=guitarjam_clips, target_sr=sr)
        # Reserve the last ~25% of recordings strictly for held-out validation
        n_val_files = max(1, min(len(gj_paths) // 4, guitarjam_val_chunks))
        train_files = gj_paths[:-n_val_files]
        val_files = gj_paths[-n_val_files:]

        # Vary peak levels across realistic pickup output levels (-14 dBFS soft -> -2 dBFS hot humbucker)
        level_cycle = [-14.0, -9.0, -5.0, -2.0]

        train_collected: list[dict[str, Any]] = []
        for i, path in enumerate(train_files):
            if len(train_collected) >= guitarjam_train_chunks:
                break
            audio, orig_sr = sf.read(path, dtype="float32")
            audio = resample_to_target(audio, orig_sr, sr)
            chunks = extract_active_chunks(
                audio,
                sr=sr,
                chunk_sec=chunk_sec,
                pad_sec=pad_sec,
                max_chunks=1,
                min_rms_db=-38.0,
                target_peak_dbfs=level_cycle[i % len(level_cycle)],
                source_name=path.stem,
                split="train",
            )
            train_collected.extend(chunks)
        all_chunks.extend(train_collected[:guitarjam_train_chunks])

        val_collected: list[dict[str, Any]] = []
        for i, path in enumerate(val_files):
            if len(val_collected) >= guitarjam_val_chunks:
                break
            audio, orig_sr = sf.read(path, dtype="float32")
            audio = resample_to_target(audio, orig_sr, sr)
            chunks = extract_active_chunks(
                audio,
                sr=sr,
                chunk_sec=chunk_sec,
                pad_sec=pad_sec,
                max_chunks=2,
                min_rms_db=-38.0,
                target_peak_dbfs=level_cycle[i % len(level_cycle)],
                source_name=path.stem,
                split="val",
            )
            val_collected.extend(chunks)
        all_chunks.extend(val_collected[:guitarjam_val_chunks])

    # 4. Any user-supplied custom DI clips in di_sources/custom/
    custom_dir = sources_dir / "custom"
    if custom_dir.exists():
        for ext in ("*.wav", "*.flac"):
            for path in sorted(custom_dir.glob(ext)):
                audio, orig_sr = sf.read(path, dtype="float32")
                audio = resample_to_target(audio, orig_sr, sr)
                all_chunks.extend(
                    extract_active_chunks(
                        audio,
                        sr=sr,
                        chunk_sec=chunk_sec,
                        pad_sec=pad_sec,
                        max_chunks=2,
                        min_rms_db=-38.0,
                        source_name=f"custom_{path.stem}",
                        split="train",
                    )
                )

    # Save chunks as 24-bit lossless FLAC + manifest
    manifest_chunks: list[dict[str, Any]] = []
    n_chunk = int(round(chunk_sec * sr))
    n_pad = int(round(pad_sec * sr))

    for idx, item in enumerate(all_chunks):
        fname = f"{idx:03d}_{item['split']}_{item['name']}.flac"
        clean_path = clean_dir / fname
        padded_path = padded_dir / fname
        sf.write(clean_path, item["clean"], sr, subtype="PCM_24")
        sf.write(padded_path, item["padded"], sr, subtype="PCM_24")

        manifest_chunks.append(
            {
                "index": idx,
                "name": item["name"],
                "source": item["source"],
                "split": item["split"],
                "clean_rel_path": f"chunks/{fname}",
                "padded_rel_path": f"chunks_padded/{fname}",
                "num_samples": int(len(item["clean"])),
                "pad_samples": int(len(item["padded"]) - len(item["clean"])),
                "rms_db": round(rms_db(item["clean"]), 3),
                "peak_db": round(peak_db(item["clean"]), 3),
                "extra": item.get("extra", {}),
            }
        )

    manifest = {
        "sample_rate": sr,
        "chunk_sec": chunk_sec,
        "pad_sec": pad_sec,
        "chunk_samples": n_chunk,
        "pad_samples": n_pad,
        "num_chunks": len(manifest_chunks),
        "split_counts": {
            s: sum(1 for c in manifest_chunks if c["split"] == s)
            for s in ("probe", "train", "val")
        },
        "chunks": manifest_chunks,
    }
    manifest_path = output_dir / "master_di_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Built Master DI Bank at {output_dir}: {manifest['num_chunks']} chunks "
        f"({manifest['split_counts']}), total {manifest['num_chunks'] * chunk_sec:.1f}s @ {sr} Hz",
        flush=True,
    )
    return manifest
