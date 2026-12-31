"""Datasets for end-to-end `(IN1, OUT1) -> z`, `(IN2, z) -> OUT2` training.

Includes:
1. `RenderedAmpBank` + `AmpMetaDataset`: reads directly from local/Drive `rendered_dataset/`
   with optional `preload_to_ram=True` (float16 in RAM = ~4 MB/amp, eliminating Drive I/O bottlenecks).
2. `HFStreamingAmpDataset`: streams row-per-amp FLAC datasets directly from HuggingFace Hub
   for large-scale training once scaled to thousands of captures.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, IterableDataset

from nam3.data.alignment import align_output_waveform, estimate_causal_lag_and_polarity
from nam3.data.render_dataset import decode_flac_bytes
from nam3.models.amp_encoder import PHYSICAL_DESCRIPTOR_KEYS


def _extract_descriptor_vector(desc: dict[str, Any]) -> np.ndarray:
    vals = [float(desc.get(k, 0.0)) for k in PHYSICAL_DESCRIPTOR_KEYS]
    arr = np.asarray(vals, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def _random_crop(audio: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    n = audio.shape[0]
    if n <= length:
        if n == length:
            return audio.astype(np.float32, copy=False)
        out = np.zeros(length, dtype=np.float32)
        out[:n] = audio
        return out
    start = int(rng.integers(0, n - length + 1))
    return audio[start : start + length].astype(np.float32, copy=False)


class RenderedAmpBank:
    """Loads Master DI chunks and rendered amp index, performs group-aware train/val split."""

    def __init__(
        self,
        master_di_dir: Path,
        rendered_dir: Path,
        *,
        val_amp_fraction: float = 0.15,
        seed: int = 42,
        preload_to_ram: bool = True,
        include_probes_in_train_context: bool = False,
        align_latency: bool = True,
        align_polarity: bool = True,
        target_lag: int = 8,
        max_lag: int = 512,
        normalize_rms_db: float | None = -16.0,
    ) -> None:
        self.master_di_dir = Path(master_di_dir)
        self.rendered_dir = Path(rendered_dir)
        self.align_latency = align_latency
        self.align_polarity = align_polarity
        self.target_lag = int(target_lag)
        self.max_lag = int(max_lag)
        self.normalize_rms_db = normalize_rms_db
        self.di_manifest = json.loads(
            (self.master_di_dir / "master_di_manifest.json").read_text(encoding="utf-8")
        )
        self.sample_rate = int(self.di_manifest["sample_rate"])
        self.chunk_samples = int(self.di_manifest["chunk_samples"])
        self.di_chunks_meta = self.di_manifest["chunks"]

        # Load all clean Master DI input chunks into RAM once (~10 MB)
        self.in_chunks: list[np.ndarray] = []
        for c in self.di_chunks_meta:
            wav, sr = sf.read(self.master_di_dir / c["clean_rel_path"], dtype="float32")
            assert sr == self.sample_rate
            self.in_chunks.append(wav)

        self.probe_eq_idx = next(
            (c["index"] for c in self.di_chunks_meta if c.get("name") == "probe_eq"),
            None,
        )
        self.probe_indices = [c["index"] for c in self.di_chunks_meta if c["split"] == "probe"]
        self.train_di_indices = [c["index"] for c in self.di_chunks_meta if c["split"] == "train"]
        self.val_di_indices = [c["index"] for c in self.di_chunks_meta if c["split"] == "val"]
        if include_probes_in_train_context:
            self.train_di_indices = self.probe_indices + self.train_di_indices
        if not self.val_di_indices:
            self.val_di_indices = self.train_di_indices[-2:]

        # Load rendered amp records
        index_path = self.rendered_dir / "rendered_index.jsonl"
        self.records: list[dict[str, Any]] = [
            json.loads(line)
            for line in index_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not self.records:
            raise ValueError(f"No records found in {index_path}")

        # Group-aware split by tone_id so different knob settings of the same amp don't leak!
        rng = np.random.default_rng(seed)
        group_keys = sorted({str(r.get("tone_id") or r["amp_id"]) for r in self.records})
        rng.shuffle(group_keys)
        n_val = max(1, int(round(len(group_keys) * val_amp_fraction))) if len(group_keys) > 1 else 0
        val_groups = set(group_keys[:n_val])

        self.train_amp_indices = [
            i for i, r in enumerate(self.records) if str(r.get("tone_id") or r["amp_id"]) not in val_groups
        ]
        self.val_amp_indices = [
            i for i, r in enumerate(self.records) if str(r.get("tone_id") or r["amp_id"]) in val_groups
        ]

        # Fit descriptor standardization strictly on train amps
        train_descs = np.stack(
            [_extract_descriptor_vector(self.records[i].get("descriptors") or {}) for i in self.train_amp_indices],
            axis=0,
        )
        self.desc_mean = train_descs.mean(axis=0).astype(np.float32)
        self.desc_std = np.maximum(train_descs.std(axis=0), 1e-3).astype(np.float32)

        # Per-amp constant RMS normalization (removes arbitrary -35 vs -9 dB uploader capture levels
        # while preserving 100% of each amp's internal dynamics/compression across riffs!)
        self.amp_gain_scales: list[float] = [1.0] * len(self.records)
        if self.normalize_rms_db is not None:
            self._compute_rms_scales()

        # Estimate causal latency & polarity per amp (using probe_eq when available)
        self.amp_lags: list[int] = [self.target_lag] * len(self.records)
        self.amp_polarities: list[float] = [1.0] * len(self.records)
        self.valid_start: int = 0
        self.valid_tail_trim: int = 0
        if self.align_latency or self.align_polarity:
            self._estimate_alignment()

        # Optional RAM preload in float16 (~4 MB/amp for 19 chunks)
        self._ram_cache: dict[tuple[int, int], np.ndarray] | None = None
        if preload_to_ram:
            self._preload_all()

    def _compute_rms_scales(self) -> None:
        target_rms = float(10.0 ** (float(self.normalize_rms_db) / 20.0))
        scales: list[float] = []
        raw_dbs: list[float] = []
        for rec in self.records:
            rms_list = rec.get("chunk_rms_db") or []
            active_dbs = [float(rms_list[c]) for c in self.train_di_indices if c < len(rms_list)]
            if active_dbs:
                med_db = float(np.median(active_dbs))
                cur_rms = float(10.0 ** (med_db / 20.0))
                scale = float(np.clip(target_rms / max(cur_rms, 1e-5), 0.05, 25.0))
                raw_dbs.append(med_db)
            else:
                scale = 1.0
            scales.append(scale)
        self.amp_gain_scales = scales
        if raw_dbs:
            arr = np.asarray(raw_dbs, dtype=np.float32)
            print(
                f"RMS normalization -> {self.normalize_rms_db:.1f} dBFS "
                f"(raw amp median RMS: min={float(arr.min()):.1f}, median={float(np.median(arr)):.1f}, max={float(arr.max()):.1f} dB)",
                flush=True,
            )

    def _estimate_alignment(self) -> None:
        ref_idx = self.probe_eq_idx if self.probe_eq_idx is not None else self.train_di_indices[0]
        ref_in = self.in_chunks[ref_idx]
        lags: list[int] = []
        pols: list[float] = []
        for amp_idx, rec in enumerate(self.records):
            scale = float(rec.get("flac_scale", 1.0))
            wav, _ = sf.read(self.rendered_dir / rec["chunk_rel_paths"][ref_idx], dtype="float32")
            lag, pol = estimate_causal_lag_and_polarity(
                ref_in,
                wav * scale,
                sr=self.sample_rate,
                max_lag=self.max_lag,
            )
            lags.append(lag)
            pols.append(pol)

        self.amp_lags = lags
        self.amp_polarities = pols
        if self.align_latency:
            self.valid_start = max(0, self.target_lag)
            self.valid_tail_trim = max([0] + [lag - self.target_lag for lag in lags])
        lags_arr = np.asarray(lags, dtype=np.int32)
        n_inv = sum(1 for p in pols if p < 0.0)
        print(
            f"Alignment ({'probe_eq' if self.probe_eq_idx is not None else f'chunk_{ref_idx}'}): "
            f"latency={self.align_latency} (target_lag={self.target_lag}), polarity={self.align_polarity} | "
            f"raw lags min={int(lags_arr.min())}, median={float(np.median(lags_arr)):.1f}, "
            f"p90={float(np.percentile(lags_arr, 90)):.1f}, max={int(lags_arr.max())} | "
            f"inverted={n_inv}/{len(pols)}",
            flush=True,
        )

    def _apply_alignment(self, amp_idx: int, wav: np.ndarray) -> np.ndarray:
        out = wav * self.amp_gain_scales[amp_idx]
        if not (self.align_latency or self.align_polarity):
            return out
        return align_output_waveform(
            out,
            lag=self.amp_lags[amp_idx],
            polarity=self.amp_polarities[amp_idx],
            target_lag=self.target_lag,
            align_latency=self.align_latency,
            align_polarity=self.align_polarity,
        )

    def _preload_all(self) -> None:
        needed_chunks = sorted(set(self.train_di_indices + self.val_di_indices))
        print(
            f"Preloading {len(self.records)} amps x {len(needed_chunks)} chunks into RAM (float16)...",
            flush=True,
        )
        cache: dict[tuple[int, int], np.ndarray] = {}
        for amp_idx, rec in enumerate(self.records):
            scale = float(rec.get("flac_scale", 1.0))
            rel_paths = rec["chunk_rel_paths"]
            for c_idx in needed_chunks:
                wav, _ = sf.read(self.rendered_dir / rel_paths[c_idx], dtype="float32")
                aligned = self._apply_alignment(amp_idx, wav * scale)
                cache[(amp_idx, c_idx)] = aligned.astype(np.float16)
            if (amp_idx + 1) % 25 == 0 or (amp_idx + 1) == len(self.records):
                print(f"  Preloaded {amp_idx + 1}/{len(self.records)} amps", flush=True)
        self._ram_cache = cache

    def get_out_chunk(self, amp_idx: int, chunk_idx: int) -> np.ndarray:
        if self._ram_cache is not None and (amp_idx, chunk_idx) in self._ram_cache:
            return self._ram_cache[(amp_idx, chunk_idx)].astype(np.float32)
        rec = self.records[amp_idx]
        wav, _ = sf.read(self.rendered_dir / rec["chunk_rel_paths"][chunk_idx], dtype="float32")
        return self._apply_alignment(amp_idx, wav * float(rec.get("flac_scale", 1.0)))

    def get_norm_descriptor(self, amp_idx: int) -> np.ndarray:
        raw = _extract_descriptor_vector(self.records[amp_idx].get("descriptors") or {})
        return ((raw - self.desc_mean) / self.desc_std).astype(np.float32)


class AmpMetaDataset(Dataset):
    """Samples `(ctx_a, ctx_b, target)` triplets from the same amp for e2e meta-training."""

    def __init__(
        self,
        bank: RenderedAmpBank,
        amp_indices: list[int],
        di_chunk_indices: list[int],
        *,
        k_context: int = 3,
        enc_samples: int = 48_000,
        dec_samples: int = 20_480,
        samples_per_epoch: int = 1024,
        return_second_context: bool = True,
        deterministic: bool = False,
        seed: int = 123,
    ) -> None:
        self.bank = bank
        self.amp_indices = list(amp_indices)
        self.di_chunk_indices = list(di_chunk_indices)
        self.k_context = k_context
        self.enc_samples = enc_samples
        self.dec_samples = dec_samples
        self.samples_per_epoch = samples_per_epoch if not deterministic else len(self.amp_indices) * 4
        self.return_second_context = return_second_context
        self.deterministic = deterministic
        self.seed = seed

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.deterministic:
            rng = np.random.default_rng(self.seed + idx)
            amp_idx = self.amp_indices[idx % len(self.amp_indices)]
        else:
            rng = np.random.default_rng()
            amp_idx = int(self.amp_indices[int(rng.integers(0, len(self.amp_indices)))])

        pool = list(self.di_chunk_indices)
        # Pick 1 target chunk, and draw encoder context from OTHER chunks so encoder never sees target riff!
        tgt_pos = int(rng.integers(0, len(pool)))
        tgt_c = pool[tgt_pos]
        ctx_pool = [c for i, c in enumerate(pool) if i != tgt_pos] or pool

        def _pick_start(total_len: int, crop_len: int) -> int:
            lo = self.bank.valid_start
            hi = total_len - self.bank.valid_tail_trim
            if hi - lo < crop_len:
                lo, hi = 0, total_len
            max_start = max(lo, hi - crop_len)
            return int(rng.integers(lo, max_start + 1)) if max_start > lo else lo

        def sample_context(candidates: list[int]) -> tuple[np.ndarray, np.ndarray]:
            replace = len(candidates) < self.k_context
            chosen = rng.choice(candidates, size=self.k_context, replace=replace)
            ins, outs = [], []
            for c_idx in chosen:
                c_idx = int(c_idx)
                x_in = self.bank.in_chunks[c_idx]
                x_out = self.bank.get_out_chunk(amp_idx, c_idx)
                start = _pick_start(len(x_in), self.enc_samples)
                ins.append(x_in[start : start + self.enc_samples].astype(np.float32, copy=False))
                outs.append(x_out[start : start + self.enc_samples].astype(np.float32, copy=False))
            return np.stack(ins, axis=0), np.stack(outs, axis=0)

        # Split ctx_pool into two disjoint halves when possible for true riff-invariance consistency
        if self.return_second_context and len(ctx_pool) >= 2:
            perm = rng.permutation(ctx_pool).tolist()
            mid = max(1, len(perm) // 2)
            ctx_a_in, ctx_a_out = sample_context(perm[:mid])
            ctx_b_in, ctx_b_out = sample_context(perm[mid:])
        else:
            ctx_a_in, ctx_a_out = sample_context(ctx_pool)
            ctx_b_in, ctx_b_out = ctx_a_in, ctx_a_out

        # Sample aligned target slice (IN2, OUT2)
        t_in_full = self.bank.in_chunks[tgt_c]
        t_out_full = self.bank.get_out_chunk(amp_idx, tgt_c)
        t_start = _pick_start(len(t_in_full), self.dec_samples)
        tgt_in = t_in_full[t_start : t_start + self.dec_samples].astype(np.float32, copy=False)
        tgt_out = t_out_full[t_start : t_start + self.dec_samples].astype(np.float32, copy=False)

        item = {
            "ctx_a_in": torch.from_numpy(ctx_a_in.copy()),
            "ctx_a_out": torch.from_numpy(ctx_a_out.copy()),
            "tgt_in": torch.from_numpy(tgt_in.copy()),
            "tgt_out": torch.from_numpy(tgt_out.copy()),
            "desc_norm": torch.from_numpy(self.bank.get_norm_descriptor(amp_idx)),
            "amp_idx": torch.tensor(amp_idx, dtype=torch.long),
        }
        if self.return_second_context:
            item["ctx_b_in"] = torch.from_numpy(ctx_b_in.copy())
            item["ctx_b_out"] = torch.from_numpy(ctx_b_out.copy())
        return item


class HFStreamingAmpDataset(IterableDataset):
    """Streams row-per-amp datasets directly from a private HuggingFace dataset repo.

    Only decodes the sampled `K+1` FLAC chunks per row (never decodes all 20+ chunks).
    """

    def __init__(
        self,
        repo_id: str,
        split: str,
        master_di_dir: Path,
        desc_mean: np.ndarray,
        desc_std: np.ndarray,
        *,
        di_split: str = "train",
        k_context: int = 3,
        enc_samples: int = 48_000,
        dec_samples: int = 20_480,
        token: str | None = None,
        shuffle_buffer: int = 128,
        seed: int = 42,
        align_latency: bool = True,
        align_polarity: bool = True,
        target_lag: int = 8,
        max_lag: int = 512,
    ) -> None:
        super().__init__()
        self.repo_id = repo_id
        self.split = split
        self.token = token
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self.k_context = k_context
        self.enc_samples = enc_samples
        self.dec_samples = dec_samples
        self.align_latency = align_latency
        self.align_polarity = align_polarity
        self.target_lag = int(target_lag)
        self.max_lag = int(max_lag)
        self.desc_mean = desc_mean.astype(np.float32)
        self.desc_std = desc_std.astype(np.float32)

        master_di_dir = Path(master_di_dir)
        manifest = json.loads((master_di_dir / "master_di_manifest.json").read_text(encoding="utf-8"))
        self.sample_rate = int(manifest["sample_rate"])
        self.in_chunks = [
            sf.read(master_di_dir / c["clean_rel_path"], dtype="float32")[0]
            for c in manifest["chunks"]
        ]
        self.probe_eq_idx = next(
            (c["index"] for c in manifest["chunks"] if c.get("name") == "probe_eq"),
            None,
        )
        self.di_indices = [c["index"] for c in manifest["chunks"] if c["split"] == di_split]

    def __iter__(self):
        from datasets import load_dataset

        ds = load_dataset(self.repo_id, split=self.split, streaming=True, token=self.token)
        if self.shuffle_buffer > 0:
            ds = ds.shuffle(seed=self.seed, buffer_size=self.shuffle_buffer)
        rng = np.random.default_rng(self.seed)

        for row in ds:
            scale = float(row["flac_scale"])
            chunks_flac = row["chunks_flac"]
            desc = json.loads(row.get("descriptors_json") or "{}")
            desc_norm = ((_extract_descriptor_vector(desc) - self.desc_mean) / self.desc_std).astype(np.float32)

            lag, polarity = self.target_lag, 1.0
            if self.align_latency or self.align_polarity:
                ref_idx = self.probe_eq_idx if self.probe_eq_idx is not None else self.di_indices[0]
                ref_out = decode_flac_bytes(chunks_flac[ref_idx])[0] * scale
                lag, polarity = estimate_causal_lag_and_polarity(
                    self.in_chunks[ref_idx],
                    ref_out,
                    sr=self.sample_rate,
                    max_lag=self.max_lag,
                )
            lo = max(0, self.target_lag) if self.align_latency else 0
            tail_trim = max(0, lag - self.target_lag) if self.align_latency else 0

            tgt_pos = int(rng.integers(0, len(self.di_indices)))
            tgt_c = self.di_indices[tgt_pos]
            ctx_pool = [c for i, c in enumerate(self.di_indices) if i != tgt_pos] or self.di_indices

            def decode_crop(c_idx: int, length: int) -> tuple[np.ndarray, np.ndarray]:
                x_in = self.in_chunks[c_idx]
                x_out = decode_flac_bytes(chunks_flac[c_idx])[0] * scale
                if self.align_latency or self.align_polarity:
                    x_out = align_output_waveform(
                        x_out,
                        lag=lag,
                        polarity=polarity,
                        target_lag=self.target_lag,
                        align_latency=self.align_latency,
                        align_polarity=self.align_polarity,
                    )
                hi = len(x_in) - tail_trim
                s_lo = lo if (hi - lo >= length) else 0
                s_hi = hi if (hi - lo >= length) else len(x_in)
                max_start = max(s_lo, s_hi - length)
                start = int(rng.integers(s_lo, max_start + 1)) if max_start > s_lo else s_lo
                return (
                    x_in[start : start + length].astype(np.float32, copy=False),
                    x_out[start : start + length].astype(np.float32, copy=False),
                )

            perm = rng.permutation(ctx_pool).tolist()
            mid = max(1, len(perm) // 2)
            a_choices = rng.choice(perm[:mid], size=self.k_context, replace=len(perm[:mid]) < self.k_context)
            b_choices = rng.choice(perm[mid:] or perm, size=self.k_context, replace=len(perm[mid:] or perm) < self.k_context)

            a_pairs = [decode_crop(int(c), self.enc_samples) for c in a_choices]
            b_pairs = [decode_crop(int(c), self.enc_samples) for c in b_choices]
            tgt_in, tgt_out = decode_crop(tgt_c, self.dec_samples)

            yield {
                "ctx_a_in": torch.from_numpy(np.stack([p[0] for p in a_pairs], axis=0).copy()),
                "ctx_a_out": torch.from_numpy(np.stack([p[1] for p in a_pairs], axis=0).copy()),
                "ctx_b_in": torch.from_numpy(np.stack([p[0] for p in b_pairs], axis=0).copy()),
                "ctx_b_out": torch.from_numpy(np.stack([p[1] for p in b_pairs], axis=0).copy()),
                "tgt_in": torch.from_numpy(tgt_in.copy()),
                "tgt_out": torch.from_numpy(tgt_out.copy()),
                "desc_norm": torch.from_numpy(desc_norm),
            }
