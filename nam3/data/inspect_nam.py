"""Inspect and catalog a directory of .nam files (A1 and A2 architectures).

Produces:
- Structured per-file records (saved as JSONL/JSON catalog)
- Detailed human-readable audit report covering:
  - Format versions & architectures (WaveNet A1, WaveNet A2, LSTM, etc.)
  - Exact config schema signatures (channels, bottlenecks, dilations, gating, slimmable, etc.)
  - Sample rates, weight counts, and calibration metadata (input_level_dbu, loudness, etc.)
  - Duplicate weight detection (SHA-256 over quantized weights)
  - Sample config dumps for each unique architecture signature (without the giant weight array)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def _hash_weights(weights: Any) -> str | None:
    if not isinstance(weights, list) or not weights:
        return None
    h = hashlib.sha256()
    # Hash first/last/stride + length and exact rounded floats for fast reliable dedup
    h.update(f"len={len(weights)}:".encode("ascii"))
    for w in weights:
        if isinstance(w, (int, float)):
            h.update(f"{w:.6g},".encode("ascii"))
        else:
            h.update(str(w).encode("utf-8"))
    return h.hexdigest()[:16]


def _strip_weights(obj: Any) -> Any:
    """Recursively replace large weight arrays with compact length summaries."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "weights" and isinstance(v, list):
                out[k] = f"<weights len={len(v)}>"
            else:
                out[k] = _strip_weights(v)
        return out
    if isinstance(obj, list):
        return [_strip_weights(x) for x in obj]
    return obj


def _summarize_list_pattern(values: Any) -> Any:
    """Compress uniform lists (e.g. 23 identical LeakyReLU dicts) into readable summaries."""
    if not isinstance(values, list) or not values:
        return values
    first = values[0]
    if all(v == first for v in values):
        return {"repeat": len(values), "value": first}
    return values


def _extract_wavenet_signature(config: dict[str, Any]) -> dict[str, Any]:
    """Summarize WaveNet (A1 or A2) config cleanly into a comparable signature."""
    layers = config.get("layers")
    layer_summaries: list[dict[str, Any]] = []
    if isinstance(layers, list):
        for layer in layers:
            if not isinstance(layer, dict):
                continue
            summary: dict[str, Any] = {
                "channels": layer.get("channels"),
                "head_size": layer.get("head_size"),
                "head": layer.get("head"),
                "kernel_size": layer.get("kernel_size"),
                "kernel_sizes": layer.get("kernel_sizes"),
                "dilations": layer.get("dilations"),
                "activation": _summarize_list_pattern(layer.get("activation")),
                "gated": layer.get("gated"),
                "gating_mode": _summarize_list_pattern(layer.get("gating_mode")),
                "secondary_activation": _summarize_list_pattern(layer.get("secondary_activation")),
            }
            for extra_key in (
                "bottleneck",
                "groups_input",
                "groups_input_mixin",
                "head_bias",
                "layer1x1",
                "head1x1",
                "condition_size",
                "slimmable",
                "input_size",
            ):
                if extra_key in layer:
                    summary[extra_key] = layer[extra_key]
            # Summarize FiLM flags compactly
            film_active = [
                k for k, v in layer.items() if k.endswith("_film") and isinstance(v, dict) and v.get("active")
            ]
            if any(k.endswith("_film") for k in layer):
                summary["active_film_hooks"] = film_active
            # Drop None keys to keep signatures clean
            summary = {k: v for k, v in summary.items() if v is not None}
            layer_summaries.append(summary)

    sig: dict[str, Any] = {
        "num_layer_arrays": len(layer_summaries),
        "layers": layer_summaries,
        "head": config.get("head"),
        "has_head_scale": config.get("head_scale") is not None,
    }
    for top_key in ("condition_dsp", "slimmable", "architecture_version"):
        if top_key in config:
            sig[top_key] = config[top_key]
    return sig


def _extract_slimmable_signature(config: dict[str, Any]) -> tuple[dict[str, Any], int, list[float], bool]:
    """Extract compact signature, total weights, flat weight list sample, and NaN flag for SlimmableContainer."""
    submodels = config.get("submodels")
    sub_sigs: list[dict[str, Any]] = []
    total_weights = 0
    all_weights_for_hash: list[float] = []
    has_nan = False

    if isinstance(submodels, list):
        for sm in submodels:
            if not isinstance(sm, dict):
                continue
            model = sm.get("model") if isinstance(sm.get("model"), dict) else {}
            m_arch = model.get("architecture")
            m_cfg = model.get("config") if isinstance(model.get("config"), dict) else {}
            m_weights = model.get("weights")
            n_w = len(m_weights) if isinstance(m_weights, list) else 0
            total_weights += n_w
            if isinstance(m_weights, list):
                all_weights_for_hash.extend(m_weights)
                if any(isinstance(w, float) and (math.isnan(w) or math.isinf(w)) for w in m_weights):
                    has_nan = True
            sub_sigs.append(
                {
                    "max_value": sm.get("max_value"),
                    "architecture": m_arch,
                    "num_weights": n_w,
                    "config_signature": _extract_wavenet_signature(m_cfg) if m_arch == "WaveNet" else _strip_weights(m_cfg),
                }
            )
    return {"submodels": sub_sigs}, total_weights, all_weights_for_hash, has_nan


def inspect_single_nam(path: Path, root_dir: Path | None = None) -> dict[str, Any]:
    """Parse a single .nam file and return a structured inspection record."""
    rel = str(path.relative_to(root_dir)) if root_dir else str(path)
    base: dict[str, Any] = {
        "rel_path": rel,
        "file_size_bytes": path.stat().st_size,
        "valid": False,
        "error": None,
    }
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        base["error"] = f"json_decode_error: {exc}"
        return base

    if not isinstance(raw, dict):
        base["error"] = f"top_level_not_dict: {type(raw).__name__}"
        return base

    version = raw.get("version")
    architecture = raw.get("architecture")
    config = raw.get("config") if isinstance(raw.get("config"), dict) else {}
    metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    weights = raw.get("weights")
    sample_rate = raw.get("sample_rate")

    num_weights = len(weights) if isinstance(weights, list) else 0
    has_nan_or_inf = False
    weights_for_hash = weights
    if isinstance(weights, list):
        has_nan_or_inf = any(
            isinstance(w, float) and (math.isnan(w) or math.isinf(w)) for w in weights
        )

    if architecture == "SlimmableContainer":
        config_sig, sub_n_weights, sub_weights, sub_has_nan = _extract_slimmable_signature(config)
        num_weights = num_weights or sub_n_weights
        has_nan_or_inf = has_nan_or_inf or sub_has_nan
        if not weights_for_hash:
            weights_for_hash = sub_weights
    elif architecture == "WaveNet":
        config_sig = _extract_wavenet_signature(config)
    else:
        config_sig = _strip_weights(config)

    sig_str = json.dumps(
        {"version": version, "architecture": architecture, "config_sig": config_sig},
        sort_keys=True,
    )
    sig_hash = hashlib.sha256(sig_str.encode("utf-8")).hexdigest()[:12]

    # Collect calibration / loudness metadata (NAM stores these in metadata)
    calibration = {
        "loudness": metadata.get("loudness"),
        "input_level_dbu": metadata.get("input_level_dbu"),
        "output_level_dbu": metadata.get("output_level_dbu"),
        "gain": metadata.get("gain"),
        "esr": metadata.get("esr"),
    }

    base.update(
        {
            "valid": True,
            "top_level_keys": sorted(raw.keys()),
            "version": version,
            "architecture": architecture,
            "sample_rate": sample_rate,
            "num_weights": num_weights,
            "has_nan_or_inf": has_nan_or_inf,
            "weight_hash": _hash_weights(weights_for_hash),
            "signature_hash": sig_hash,
            "config_signature": config_sig,
            "config_raw": config_sig,
            "metadata_keys": sorted(metadata.keys()),
            "metadata": {
                "name": metadata.get("name"),
                "modeled_by": metadata.get("modeled_by"),
                "gear_type": metadata.get("gear_type"),
                "gear_make": metadata.get("gear_make"),
                "gear_model": metadata.get("gear_model"),
                "tone_type": metadata.get("tone_type"),
                **calibration,
            },
        }
    )
    return base


def _load_manifest_by_relpath(manifest_path: Path | None) -> dict[str, dict[str, Any]]:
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


def inspect_directory(
    nam_dir: Path,
    manifest_path: Path | None = None,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Inspect all .nam files recursively under nam_dir and produce records + summary."""
    nam_dir = Path(nam_dir)
    if manifest_path is None and (nam_dir / "manifest.jsonl").exists():
        manifest_path = nam_dir / "manifest.jsonl"
    manifest_map = _load_manifest_by_relpath(manifest_path)

    nam_files = sorted(nam_dir.rglob("*.nam"))
    if limit is not None:
        nam_files = nam_files[:limit]

    records: list[dict[str, Any]] = []
    for path in nam_files:
        rec = inspect_single_nam(path, root_dir=nam_dir)
        if rec["rel_path"] in manifest_map:
            rec["manifest"] = manifest_map[rec["rel_path"]]
        records.append(rec)

    summary = summarize_records(records)
    return records, summary


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in records if r["valid"]]
    invalid = [r for r in records if not r["valid"]]

    versions = Counter(str(r["version"]) for r in valid)
    architectures = Counter(str(r["architecture"]) for r in valid)
    sample_rates = Counter(str(r["sample_rate"]) for r in valid)
    top_keys = Counter(tuple(r["top_level_keys"]) for r in valid)
    sig_counts = Counter(r["signature_hash"] for r in valid)

    # Gear types from either .nam metadata or manifest
    gear_types = Counter()
    for r in valid:
        g = (r.get("manifest") or {}).get("gear") or (r.get("metadata") or {}).get("gear_type") or "unknown"
        gear_types[str(g)] += 1

    # Collect one exemplar config per unique signature
    sig_exemplars: dict[str, dict[str, Any]] = {}
    for r in valid:
        sh = r["signature_hash"]
        if sh not in sig_exemplars:
            sig_exemplars[sh] = {
                "count": sig_counts[sh],
                "version": r["version"],
                "architecture": r["architecture"],
                "num_weights": r["num_weights"],
                "example_file": r["rel_path"],
                "config_raw": r["config_raw"],
            }

    # Calibration coverage
    has_input_dbu = sum(1 for r in valid if r["metadata"].get("input_level_dbu") is not None)
    has_output_dbu = sum(1 for r in valid if r["metadata"].get("output_level_dbu") is not None)
    has_loudness = sum(1 for r in valid if r["metadata"].get("loudness") is not None)
    has_nan = sum(1 for r in valid if r.get("has_nan_or_inf"))

    # Duplicate weights
    weight_hashes = Counter(r["weight_hash"] for r in valid if r.get("weight_hash"))
    duplicate_groups = sum(1 for _, c in weight_hashes.items() if c > 1)
    duplicate_files = sum(c - 1 for _, c in weight_hashes.items() if c > 1)

    weight_counts = [r["num_weights"] for r in valid if r["num_weights"] > 0]
    weight_stats = (
        {
            "min": min(weight_counts),
            "median": int(statistics.median(weight_counts)),
            "max": max(weight_counts),
        }
        if weight_counts
        else {}
    )

    return {
        "total_files": len(records),
        "valid_files": len(valid),
        "invalid_files": len(invalid),
        "invalid_examples": [{"rel_path": r["rel_path"], "error": r["error"]} for r in invalid[:10]],
        "versions": dict(versions.most_common()),
        "architectures": dict(architectures.most_common()),
        "sample_rates": dict(sample_rates.most_common()),
        "gear_types": dict(gear_types.most_common()),
        "top_level_key_sets": {", ".join(k): v for k, v in top_keys.most_common()},
        "calibration_coverage": {
            "input_level_dbu": has_input_dbu,
            "output_level_dbu": has_output_dbu,
            "loudness": has_loudness,
            "has_nan_or_inf_weights": has_nan,
        },
        "weight_count_stats": weight_stats,
        "duplicates": {
            "duplicate_groups": duplicate_groups,
            "redundant_files": duplicate_files,
        },
        "unique_config_signatures": len(sig_counts),
        "top_config_signatures": [
            {"signature_hash": sh, **sig_exemplars[sh]}
            for sh, _ in sig_counts.most_common(15)
        ],
    }


def format_report(summary: dict[str, Any], show_configs: int = 5) -> str:
    lines: list[str] = []
    lines.append("=" * 70)
    lines.append("NAM DATASET INSPECTION REPORT")
    lines.append("=" * 70)
    lines.append(
        f"Total files: {summary['total_files']} | "
        f"Valid: {summary['valid_files']} | "
        f"Invalid: {summary['invalid_files']}"
    )
    lines.append(f"Versions:      {summary['versions']}")
    lines.append(f"Architectures: {summary['architectures']}")
    lines.append(f"Sample rates:  {summary['sample_rates']}")
    lines.append(f"Gear types:    {summary['gear_types']}")
    lines.append(f"Weight counts: {summary['weight_count_stats']}")
    lines.append(f"Calibration:   {summary['calibration_coverage']}")
    lines.append(f"Duplicates:    {summary['duplicates']}")
    lines.append(f"Unique architecture/config signatures: {summary['unique_config_signatures']}")

    if summary["invalid_examples"]:
        lines.append("\nInvalid file examples:")
        for ex in summary["invalid_examples"]:
            lines.append(f"  - {ex['rel_path']}: {ex['error']}")

    lines.append(f"\nTop {min(show_configs, len(summary['top_config_signatures']))} Architecture Signatures:")
    for idx, sig in enumerate(summary["top_config_signatures"][:show_configs], start=1):
        lines.append("-" * 70)
        lines.append(
            f"[{idx}] sig={sig['signature_hash']} | count={sig['count']} | "
            f"version={sig['version']} | arch={sig['architecture']} | "
            f"weights={sig['num_weights']}"
        )
        lines.append(f"    example: {sig['example_file']}")
        cfg_pretty = json.dumps(sig["config_raw"], indent=2)
        for cfg_line in cfg_pretty.splitlines():
            lines.append(f"    {cfg_line}")

    lines.append("=" * 70)
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect a directory of .nam model files.")
    parser.add_argument("nam_dir", type=Path, help="Directory containing .nam files (searched recursively)")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional manifest.jsonl path")
    parser.add_argument("--out-catalog", type=Path, default=None, help="Write per-file catalog JSONL here")
    parser.add_argument("--out-summary", type=Path, default=None, help="Write summary JSON here")
    parser.add_argument("--show-configs", type=int, default=5, help="Number of exemplar configs to print")
    parser.add_argument("--limit", type=int, default=None, help="Optional max files to inspect")
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    records, summary = inspect_directory(
        nam_dir=args.nam_dir,
        manifest_path=args.manifest,
        limit=args.limit,
    )
    print(format_report(summary, show_configs=args.show_configs))

    if args.out_catalog:
        args.out_catalog.parent.mkdir(parents=True, exist_ok=True)
        with args.out_catalog.open("w", encoding="utf-8") as fh:
            for rec in records:
                # Omit full config_raw in per-file catalog to keep it compact
                compact = {k: v for k, v in rec.items() if k != "config_raw"}
                fh.write(json.dumps(compact) + "\n")
        print(f"Wrote catalog to {args.out_catalog}")

    if args.out_summary:
        args.out_summary.parent.mkdir(parents=True, exist_ok=True)
        args.out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote summary to {args.out_summary}")


if __name__ == "__main__":
    main()
