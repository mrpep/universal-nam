"""Batch-render downloaded .nam A2 captures through the Master DI Bank and export to HuggingFace.

Layout produced in `output_dir`:
- `master_di_manifest.json` + `master_di_chunks/` (copied/referenced once so IN is never duplicated)
- `rendered_amps/<amp_id>/chunk_000.flac ...` OR compact per-amp `.npz`/Parquet shards containing:
  - `amp_id`, `tone_id`, `gear`, `tone_title`, `model_name`, `tone_description`, `tags`, `makes`, ...
  - `nam_metadata` (loudness, input_level_dbu, output_level_dbu, gain)
  - `descriptors` (physics-based Gain/THD/Compression/EQ descriptors)
  - `chunks_flac`: list of raw FLAC byte blobs (one per Master DI chunk, trimmed of pad!)
  - `chunk_rms_db`, `chunk_peak_db`: per-chunk loudness stats

Why row-per-amp with per-chunk FLAC bytes?
- Every row in a HuggingFace streaming dataset contains ALL rendered chunks for one amp,
  so sampling K encoder pairs `(IN1, OUT1)` + target pair `(IN2, OUT2)` from the SAME amp
  requires zero cross-row joins and only decodes the K+1 sampled 3s chunks!
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from nam3.data.a2_wavenet import (
    compute_physical_descriptors,
    load_a2_nam_file,
    run_batched_a2_wavenet,
)
from nam3.data.guitar_di import peak_db, rms_db


def encode_flac_bytes(audio: np.ndarray, sr: int = 48_000, subtype: str = "PCM_24") -> bytes:
    """Encode a mono float32 waveform (normalized safely or clipped to [-1, 1]) to lossless FLAC bytes."""
    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio, dtype=np.float32), sr, format="FLAC", subtype=subtype)
    return buf.getvalue()


def decode_flac_bytes(data: bytes) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(io.BytesIO(data), dtype="float32")
    return audio, int(sr)


def _load_manifest_map(manifest_path: Path | None) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    if not manifest_path or not manifest_path.exists():
        return mapping
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("rel_path"):
                    mapping[rec["rel_path"]] = rec
            except json.JSONDecodeError:
                continue
    return mapping


def render_nam_dataset(
    nam_root_dir: Path,
    master_di_dir: Path,
    output_dir: Path,
    *,
    manifest_path: Path | None = None,
    batch_size: int = 16,
    device: str = "cuda",
    max_amps: int | None = None,
    prefer_full: bool = True,
) -> dict[str, Any]:
    """Batch-render A2 .nam files on GPU and save per-amp records + FLAC chunks."""
    nam_root_dir = Path(nam_root_dir)
    master_di_dir = Path(master_di_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    amps_out_dir = output_dir / "amps"
    amps_out_dir.mkdir(parents=True, exist_ok=True)

    di_manifest = json.loads((master_di_dir / "master_di_manifest.json").read_text(encoding="utf-8"))
    sr = int(di_manifest["sample_rate"])
    pad_samples = int(di_manifest["pad_samples"])
    chunk_samples = int(di_manifest["chunk_samples"])
    di_chunks_meta = di_manifest["chunks"]

    # Load all padded Master DI chunks into a single (N_chunks, T_padded) float32 array
    padded_list: list[np.ndarray] = []
    clean_list: list[np.ndarray] = []
    for cmeta in di_chunks_meta:
        p_audio, p_sr = sf.read(master_di_dir / cmeta["padded_rel_path"], dtype="float32")
        c_audio, c_sr = sf.read(master_di_dir / cmeta["clean_rel_path"], dtype="float32")
        assert p_sr == sr and c_sr == sr
        padded_list.append(p_audio)
        clean_list.append(c_audio)
    padded_batch = np.stack(padded_list, axis=0)  # (N_chunks, T_padded)

    # Identify probe indices for physical descriptor computation
    probe_eq_idx = next((c["index"] for c in di_chunks_meta if c["name"] == "probe_eq"), None)
    probe_dyn_idx = next((c["index"] for c in di_chunks_meta if c["name"] == "probe_dynamics"), None)
    tone_bursts = (
        di_chunks_meta[probe_dyn_idx].get("extra", {}).get("tone_bursts", [])
        if probe_dyn_idx is not None
        else []
    )

    if manifest_path is None and (nam_root_dir / "manifest.jsonl").exists():
        manifest_path = nam_root_dir / "manifest.jsonl"
    manifest_map = _load_manifest_map(manifest_path)

    nam_files = sorted(nam_root_dir.rglob("*.nam"))
    if max_amps is not None:
        nam_files = nam_files[:max_amps]

    # Resume support: skip already rendered amp_ids
    index_path = output_dir / "rendered_index.jsonl"
    done_ids: set[str] = set()
    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        done_ids.add(str(json.loads(line)["amp_id"]))
                    except Exception:
                        pass

    # Group pending files by identical A2WaveNetSpec so each GPU batch shares shapes
    pending: list[tuple[str, Path, Any, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    skipped = 0
    failed = 0
    for path in nam_files:
        rel = str(path.relative_to(nam_root_dir))
        t3k_meta = manifest_map.get(rel, {})
        amp_id = str(t3k_meta.get("model_id") or path.stem)
        if amp_id in done_ids:
            skipped += 1
            continue
        try:
            spec, params, nam_meta = load_a2_nam_file(path, prefer_full=prefer_full)
            pending.append((amp_id, path, spec, params, nam_meta, t3k_meta))
        except Exception as exc:
            print(f"  [warn] Skipping {path.name}: {exc}", flush=True)
            failed += 1

    print(
        f"Rendering {len(pending)} amps ({skipped} already done, {failed} skipped/failed) "
        f"through {len(di_chunks_meta)} chunks on device={device} (batch_size={batch_size})...",
        flush=True,
    )

    rendered = 0
    with index_path.open("a", encoding="utf-8") as index_fh:
        # Process in batches sharing the exact same spec
        by_spec: dict[Any, list[tuple[str, Path, Any, dict[str, Any], dict[str, Any], dict[str, Any]]]] = {}
        for item in pending:
            by_spec.setdefault(item[2], []).append(item)

        for spec, group_items in by_spec.items():
            for start in range(0, len(group_items), batch_size):
                batch = group_items[start : start + batch_size]
                params_batch = [b[3] for b in batch]
                # Shape: (M, N_chunks, T_padded)
                rendered_padded = run_batched_a2_wavenet(
                    params_batch, spec, padded_batch, device=device
                )
                # Trim receptive-field warmup pad -> (M, N_chunks, chunk_samples)
                rendered_clean = rendered_padded[:, :, pad_samples : pad_samples + chunk_samples]

                for b_idx, (amp_id, path, _, _, nam_meta, t3k_meta) in enumerate(batch):
                    amp_audio = rendered_clean[b_idx]  # (N_chunks, T)
                    if not np.all(np.isfinite(amp_audio)):
                        print(f"  [warn] Non-finite output for {amp_id}; skipping.", flush=True)
                        failed += 1
                        continue

                    # Preserve true amplitude via a single per-amp scale factor so FLAC PCM_24 never clips >1.0!
                    max_abs = float(np.max(np.abs(amp_audio)))
                    flac_scale = max(1.0, max_abs * 1.02)
                    amp_audio_scaled = amp_audio / flac_scale

                    descriptors: dict[str, float] = {}
                    if probe_eq_idx is not None and probe_dyn_idx is not None:
                        descriptors = compute_physical_descriptors(
                            clean_list[probe_eq_idx],
                            amp_audio[probe_eq_idx],
                            clean_list[probe_dyn_idx],
                            amp_audio[probe_dyn_idx],
                            tone_bursts=tone_bursts,
                            sr=sr,
                        )

                    # Save per-amp directory with FLAC chunks + metadata JSON
                    amp_dir = amps_out_dir / amp_id
                    amp_dir.mkdir(parents=True, exist_ok=True)
                    chunk_rel_paths: list[str] = []
                    chunk_rms: list[float] = []
                    chunk_peaks: list[float] = []
                    for c_idx in range(amp_audio.shape[0]):
                        c_fname = f"chunk_{c_idx:03d}.flac"
                        (amp_dir / c_fname).write_bytes(encode_flac_bytes(amp_audio_scaled[c_idx], sr=sr))
                        chunk_rel_paths.append(f"amps/{amp_id}/{c_fname}")
                        chunk_rms.append(round(rms_db(amp_audio[c_idx]), 3))
                        chunk_peaks.append(round(peak_db(amp_audio[c_idx]), 3))

                    record = {
                        "amp_id": amp_id,
                        "tone_id": t3k_meta.get("tone_id"),
                        "gear": t3k_meta.get("gear") or nam_meta.get("gear_type") or "amp",
                        "tone_title": t3k_meta.get("tone_title") or nam_meta.get("name") or path.stem,
                        "model_name": t3k_meta.get("model_name") or nam_meta.get("name"),
                        "tone_description": t3k_meta.get("tone_description"),
                        "tags": t3k_meta.get("tags") or [],
                        "makes": t3k_meta.get("makes") or [],
                        "creator": t3k_meta.get("creator") or nam_meta.get("modeled_by"),
                        "nam_loudness": nam_meta.get("loudness"),
                        "nam_gain": nam_meta.get("gain"),
                        "input_level_dbu": nam_meta.get("input_level_dbu"),
                        "output_level_dbu": nam_meta.get("output_level_dbu"),
                        "flac_scale": flac_scale,
                        "descriptors": descriptors,
                        "chunk_rms_db": chunk_rms,
                        "chunk_peak_db": chunk_peaks,
                        "chunk_rel_paths": chunk_rel_paths,
                    }
                    index_fh.write(json.dumps(record) + "\n")
                    index_fh.flush()
                    rendered += 1

                print(f"  Rendered {rendered}/{len(pending)} amps...", flush=True)

    summary = {"rendered": rendered, "skipped_existing": skipped, "failed": failed}
    print(f"Done rendering dataset: {summary}", flush=True)
    return summary


def export_to_huggingface(
    rendered_dir: Path,
    master_di_dir: Path,
    repo_id: str,
    *,
    private: bool = True,
    token: str | None = None,
    val_amp_fraction: float = 0.15,
    seed: int = 42,
) -> None:
    """Export rendered amps (row-per-amp with FLAC bytes) + Master DI chunks to a private HF dataset.

    Splits amps by `tone_id` (so different knob captures of the same amp never leak across train/val!).
    """
    from datasets import Dataset, DatasetDict, Features, Sequence, Value
    from huggingface_hub import HfApi

    rendered_dir = Path(rendered_dir)
    master_di_dir = Path(master_di_dir)
    records = [
        json.loads(line)
        for line in (rendered_dir / "rendered_index.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError("No rendered amp records found to export.")

    # Group-aware train/val split by tone_id (prevents same-amp leakage)
    rng = np.random.default_rng(seed)
    group_keys = sorted({str(r.get("tone_id") or r["amp_id"]) for r in records})
    rng.shuffle(group_keys)
    n_val_groups = max(1, int(round(len(group_keys) * val_amp_fraction)))
    val_groups = set(group_keys[:n_val_groups])

    def build_rows(subset: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for r in subset:
            chunks_bytes = [(rendered_dir / p).read_bytes() for p in r["chunk_rel_paths"]]
            rows.append(
                {
                    "amp_id": str(r["amp_id"]),
                    "tone_id": str(r.get("tone_id") or ""),
                    "gear": str(r.get("gear") or "amp"),
                    "tone_title": str(r.get("tone_title") or ""),
                    "model_name": str(r.get("model_name") or ""),
                    "tone_description": str(r.get("tone_description") or ""),
                    "tags": [str(t) for t in (r.get("tags") or [])],
                    "makes": [str(m) for m in (r.get("makes") or [])],
                    "flac_scale": float(r["flac_scale"]),
                    "nam_loudness": float(r["nam_loudness"]) if r.get("nam_loudness") is not None else float("nan"),
                    "input_level_dbu": float(r["input_level_dbu"]) if r.get("input_level_dbu") is not None else float("nan"),
                    "descriptors_json": json.dumps(r.get("descriptors") or {}),
                    "chunk_rms_db": [float(v) for v in r["chunk_rms_db"]],
                    "chunks_flac": chunks_bytes,
                }
            )
        return rows

    train_recs = [r for r in records if str(r.get("tone_id") or r["amp_id"]) not in val_groups]
    val_recs = [r for r in records if str(r.get("tone_id") or r["amp_id"]) in val_groups]

    features = Features(
        {
            "amp_id": Value("string"),
            "tone_id": Value("string"),
            "gear": Value("string"),
            "tone_title": Value("string"),
            "model_name": Value("string"),
            "tone_description": Value("string"),
            "tags": Sequence(Value("string")),
            "makes": Sequence(Value("string")),
            "flac_scale": Value("float32"),
            "nam_loudness": Value("float32"),
            "input_level_dbu": Value("float32"),
            "descriptors_json": Value("string"),
            "chunk_rms_db": Sequence(Value("float32")),
            "chunks_flac": Sequence(Value("binary")),
        }
    )

    ds_dict = DatasetDict(
        {
            "train": Dataset.from_list(build_rows(train_recs), features=features),
            "validation": Dataset.from_list(build_rows(val_recs), features=features),
        }
    )
    print(f"Pushing DatasetDict ({len(train_recs)} train, {len(val_recs)} val amps) to {repo_id} ...", flush=True)
    ds_dict.push_to_hub(repo_id, private=private, token=token)

    # Also upload the Master DI manifest + clean input chunks once to the same repo
    api = HfApi(token=token)
    api.upload_folder(
        folder_path=str(master_di_dir),
        path_in_repo="master_di",
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=["master_di_manifest.json", "chunks/*.flac"],
    )
    print(f"Uploaded master_di/ to hf://datasets/{repo_id}", flush=True)
