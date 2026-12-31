#!/usr/bin/env python3
"""Fetch diverse classic guitar cabinet IRs (.wav) from TONE3000 into data_local/irs/."""

from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from nam3.data.tone3000 import Tone3000Client, _extract_items


def load_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def clean_label(name: str) -> str:
    s = re.sub(r"\.(wav|flac|nam)$", "", name, flags=re.IGNORECASE)
    s = re.sub(r"[^A-Za-z0-9 +\-x/]+", " ", s).strip()
    return re.sub(r"\s+", " ", s)[:28]


def main() -> None:
    out_dir = Path("data_local/irs")
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.stem.lower() for p in out_dir.glob("*.wav")}
    print(f"Existing IRs ({len(existing)}): {sorted(existing)}", flush=True)

    env = load_env(Path(".env"))
    client = Tone3000Client(
        access_token=env.get("TONE3000_SECRET") or env.get("TONE3000_ACCESS_TOKEN"),
        client_id=env.get("TONE3000_CLIENT_ID"),
        min_request_interval=0.25,
    )

    # Search trending IRs across classic speaker types
    queries = [
        ("Mesa V30 4x12", "mesa 4x12 v30"),
        ("Marshall 1960 Greenback", "marshall greenback"),
        ("Fender Twin 2x12", "fender twin"),
        ("Orange PPC412", "orange 4x12"),
        ("Friedman 4x12", "friedman 4x12"),
        ("Celestion Creamback", "creamback"),
        ("Roland JC120 2x12", "roland jc"),
        ("Ampeg 8x10 Bass", "ampeg"),
        ("Bogner Ubercab 4x12", "bogner 4x12"),
        ("ENGL Pro 4x12", "engl 4x12"),
    ]

    added = 0
    seen_tone_ids: set[int] = set()
    for nice_name, q in queries:
        if len(existing) >= 16:
            break
        if nice_name.lower() in existing:
            continue
        try:
            payload = client.search_tones(
                query=q,
                gears="ir",
                fmt="ir",
                architecture=None,
                sort="trending",
                page=1,
                page_size=10,
            )
            tones = _extract_items(payload)
            if not tones:
                # Fallback without fmt filter
                payload = client.search_tones(
                    query=q,
                    gears="ir",
                    fmt="",
                    architecture=None,
                    sort="trending",
                    page=1,
                    page_size=10,
                )
                tones = _extract_items(payload)
        except Exception as exc:
            print(f"  [warn] Search failed for {q!r}: {exc}", flush=True)
            continue

        saved_this = False
        for tone in tones:
            tone_id = tone.get("id")
            if tone_id in seen_tone_ids:
                continue
            models = tone.get("models")
            if not isinstance(models, list) or not models:
                try:
                    models = client.list_models_for_tone(tone_id, architecture=None)
                except Exception:
                    continue
            for m in models:
                url = m.get("model_url") or m.get("url")
                if not isinstance(url, str):
                    continue
                if not (url.lower().endswith(".wav") or (m.get("format") or "").lower() in ("ir", "wav")):
                    continue
                try:
                    data, _ = client.download_model_bytes(m["id"], model_url=url, architecture=None)
                    wav, sr = sf.read(io.BytesIO(data), dtype="float32")
                    if wav.ndim > 1:
                        wav = wav.mean(axis=-1)
                    if wav.size < 64:
                        continue
                    if sr != 48000:
                        from math import gcd
                        g = gcd(int(sr), 48000)
                        wav = signal.resample_poly(wav, 48000 // g, int(sr) // g).astype(np.float32)
                    # Trim leading silence before peak so zero-latency 512-tap FIR captures full body!
                    peak_idx = int(np.argmax(np.abs(wav)))
                    if peak_idx > 24:
                        wav = wav[peak_idx - 8 :]
                    wav = wav[:2048].astype(np.float32)
                    out_file = out_dir / f"{nice_name}.wav"
                    sf.write(out_file, wav, 48000, subtype="PCM_24")
                    existing.add(nice_name.lower())
                    if tone_id is not None:
                        seen_tone_ids.add(tone_id)
                    added += 1
                    print(f"  Saved IR: {out_file.name} (from tone '{tone.get('title')}', {len(wav)} samples @ 48k)", flush=True)
                    saved_this = True
                    break
                except Exception as exc:
                    continue
            if saved_this:
                break

    print(f"Done! Added {added} real studio IRs. Total in {out_dir}: {len(list(out_dir.glob('*.wav')))}", flush=True)


if __name__ == "__main__":
    main()
