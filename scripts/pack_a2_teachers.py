#!/usr/bin/env python3
"""Pack all 16,061 valid A2 `amp` .nam captures into a single ~390 MB fp16 GPU teacher file.

Output (`data_local/t3k_all_teachers_fp16.pt`):
  - `weights_fp16`: torch.float16 tensor of shape `(N, 12146)` (exact A2-Full WaveNet weights!)
  - `tone_ids`: list[str] (for tone-balanced sampling + group-aware train/val split)
  - `amp_ids`: list[str]
  - `titles`: list[str]
  - `model_names`: list[str]
  - `skipped`: int (any corrupt/non-standard models skipped)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from nam3.data.a2_wavenet import extract_submodel_dict, parse_a2_spec

EXPECTED_WEIGHTS = 12_146


def main() -> None:
    root = Path("data_local/t3k_all")
    manifest_path = root / "manifest.jsonl"
    out_path = Path("data_local/t3k_all_teachers_fp16.pt")

    t0 = time.time()
    records = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Packing {len(records)} A2 amp captures from {root} ...", flush=True)

    weights_list: list[np.ndarray] = []
    tone_ids: list[str] = []
    amp_ids: list[str] = []
    titles: list[str] = []
    model_names: list[str] = []
    skipped = 0

    for i, rec in enumerate(records):
        rel = rec.get("rel_path")
        if not rel:
            skipped += 1
            continue
        p = root / rel
        if not p.exists():
            skipped += 1
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            sub = extract_submodel_dict(data, prefer_full=True)
            spec = parse_a2_spec(sub)
            w = np.asarray(sub["weights"], dtype=np.float32)
            if (
                spec.channels != 8
                or spec.bottleneck != 8
                or len(w) != EXPECTED_WEIGHTS
                or not np.all(np.isfinite(w))
            ):
                skipped += 1
                continue
            weights_list.append(w.astype(np.float16))
            tone_ids.append(str(rec.get("tone_id") or p.stem))
            amp_ids.append(str(rec.get("model_id") or p.stem))
            titles.append(str(rec.get("tone_title") or p.stem)[:80])
            model_names.append(str(rec.get("model_name") or p.stem)[:80])
        except Exception:
            skipped += 1
            continue

        if (i + 1) % 2000 == 0 or (i + 1) == len(records):
            print(
                f"  Processed {i + 1}/{len(records)} | kept={len(weights_list)} | skipped={skipped} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    w_mat = torch.from_numpy(np.stack(weights_list, axis=0))  # (N, 12146) float16
    torch.save(
        {
            "weights_fp16": w_mat,
            "tone_ids": tone_ids,
            "amp_ids": amp_ids,
            "titles": titles,
            "model_names": model_names,
            "skipped": skipped,
        },
        out_path,
    )
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"DONE! Saved {out_path} ({mb:.1f} MB) | shape={tuple(w_mat.shape)} | unique_tones={len(set(tone_ids))}", flush=True)


if __name__ == "__main__":
    main()
