#!/usr/bin/env python3
"""Fetch expanded real studio Guitar/Bass/Acoustic Cab IRs (data_local/irs/)
and real long Reverb IRs (data_local/reverb_irs/) from TONE3000 & University of York OpenAIR.
"""

from __future__ import annotations

import io
import math
import re
import urllib.parse
import urllib.request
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


def resample_to_48k_mono(wav: np.ndarray, sr: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = np.asarray(wav, dtype=np.float32)
    if sr != 48000 and sr > 0:
        g = math.gcd(int(sr), 48000)
        wav = signal.resample_poly(wav, 48000 // g, int(sr) // g).astype(np.float32)
    return wav


def process_and_save_cab_ir(wav: np.ndarray, sr: int, out_file: Path) -> bool:
    wav = resample_to_48k_mono(wav, sr)
    if wav.size < 64 or float(np.max(np.abs(wav))) < 1e-6:
        return False
    # Align onset near sample 8 so zero-latency 512-tap FIR captures the full speaker body
    peak_idx = int(np.argmax(np.abs(wav)))
    if peak_idx > 24:
        wav = wav[peak_idx - 8 :]
    wav = wav[:2048].astype(np.float32)
    # Peak normalize to -1 dBFS so waveforms are clean and consistent
    pk = float(np.max(np.abs(wav)))
    if pk > 1e-6:
        wav = (wav * (0.89 / pk)).astype(np.float32)
    sf.write(out_file, wav, 48000, subtype="PCM_24")
    return True


def process_and_save_reverb_ir(wav: np.ndarray, sr: int, out_file: Path, max_sec: float = 2.56) -> tuple[bool, float]:
    wav = resample_to_48k_mono(wav, sr)
    if wav.size < 12000:  # require >= 0.25 s so we never save a short cab IR as reverb
        return False, 0.0
    pk = float(np.max(np.abs(wav)))
    if pk < 1e-6:
        return False, 0.0

    # Trim dead leading silence below -65 dB relative to peak (keep up to 48 samples pre-onset)
    thresh = pk * 5.6e-4
    above = np.flatnonzero(np.abs(wav) >= thresh)
    if above.size > 0 and above[0] > 64:
        wav = wav[above[0] - 32 :]

    # Trim trailing dead silence below -72 dB
    tail_thresh = pk * 2.5e-4
    tail_above = np.flatnonzero(np.abs(wav) >= tail_thresh)
    if tail_above.size > 0:
        end_idx = min(len(wav), int(tail_above[-1]) + 2400)
        wav = wav[:end_idx]

    max_len = int(round(max_sec * 48000))
    truncated = len(wav) > max_len
    if truncated:
        wav = wav[:max_len].copy()
        # Smooth 150 ms raised-cosine fade-out so truncation never clicks
        fade = min(7200, len(wav) // 4)
        t = np.linspace(0.0, math.pi, fade, dtype=np.float32)
        wav[-fade:] *= 0.5 * (1.0 + np.cos(t))

    # Remove DC offset
    wav = wav - float(np.mean(wav))
    # Peak normalize to -1 dBFS (engine normalizes L2 energy on load)
    pk2 = float(np.max(np.abs(wav)))
    if pk2 > 1e-6:
        wav = (wav * (0.89 / pk2)).astype(np.float32)

    dur = len(wav) / 48000.0
    if dur < 0.25:
        return False, 0.0
    sf.write(out_file, wav, 48000, subtype="PCM_24")
    return True, dur


def fetch_expanded_cab_irs(client: Tone3000Client, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.stem.lower() for p in out_dir.glob("*.wav")}
    print(f"\n=== Expanding Cab IRs in {out_dir} (currently {len(existing)}) ===", flush=True)

    queries = [
        ("Bogner Ubercab 4x12", "bogner 4x12"),
        ("ENGL Pro 4x12 V30", "engl 4x12"),
        ("Vox AC30 Alnico Blue", "vox ac30 blue"),
        ("Fender Deluxe 1x12", "fender deluxe reverb"),
        ("Fender Bassman 4x10", "fender bassman 4x10"),
        ("Fender Princeton 1x10", "princeton"),
        ("Marshall 1960A G12T75", "marshall g12t75"),
        ("Marshall 1960TV 4x12", "marshall 1960"),
        ("Diezel 4x12 Frontload", "diezel 4x12"),
        ("Hiwatt 4x12 Fane", "hiwatt"),
        ("Peavey 5150 4x12", "5150 4x12"),
        ("Zilla Fatboy 2x12", "zilla"),
        ("Mesa Recto 2x12", "mesa 2x12"),
        ("Matchless 2x12", "matchless"),
        ("Dumble EVM12L 1x12", "evm12l"),
        ("Supro Vintage 1x12", "supro"),
        ("EVH 5150III 4x12", "evh 4x12"),
        ("Ampeg SVT 4x10 Bass", "ampeg 4x10"),
        ("Acoustic Dreadnought", "acoustic guitar ir"),
        ("Acoustic Martin D28", "martin acoustic"),
    ]

    added = 0
    seen_tone_ids: set[int] = set()
    for nice_name, q in queries:
        if nice_name.lower() in existing:
            continue
        tones = []
        for fmt_try in ("ir", ""):
            try:
                payload = client.search_tones(
                    query=q, gears="ir", fmt=fmt_try, architecture=None,
                    sort="trending", page=1, page_size=8,
                )
                tones = _extract_items(payload)
                if tones:
                    break
            except Exception as exc:
                print(f"  [warn] Cab search {q!r}: {exc}", flush=True)

        saved = False
        for tone in tones:
            tid = tone.get("id")
            if tid in seen_tone_ids:
                continue
            title_l = (tone.get("title") or "").lower()
            if "reverb" in title_l or "delay" in title_l:
                continue
            models = tone.get("models")
            if not isinstance(models, list) or not models:
                try:
                    models = client.list_models_for_tone(tid, architecture=None)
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
                    out_file = out_dir / f"{nice_name}.wav"
                    if process_and_save_cab_ir(wav, sr, out_file):
                        existing.add(nice_name.lower())
                        if tid is not None:
                            seen_tone_ids.add(tid)
                        added += 1
                        print(f"  [+] Cab IR: {out_file.name:30s} <- '{tone.get('title')}'", flush=True)
                        saved = True
                        break
                except Exception:
                    continue
            if saved:
                break

    print(f"Cab IRs complete: +{added} added (total {len(list(out_dir.glob('*.wav')))}).", flush=True)


def fetch_t3k_reverb_irs(client: Tone3000Client, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.stem.lower() for p in out_dir.glob("*.wav")}

    # (output filename stem, query, preferred model name keywords)
    targets = [
        ("01_Fender_Spring_Tank", "fender spring reverb", ["spring", "fender", "tank", "63", "reverb"]),
        ("02_Flint_60s_Spring", "Strymon Flint", ["60", "spring"]),
        ("03_Flint_70s_Plate", "Strymon Flint", ["70", "plate"]),
        ("04_EMT_140_Plate", "emt 140 plate", ["140", "plate", "emt"]),
        ("05_Studio_3_Live_Room", "Studio 3 Live Room", ["room", "studio", "live"]),
        ("06_Flint_80s_Hall", "Strymon Flint", ["80", "hall"]),
        ("07_Concert_Hall_1200", "1200 seat modern concert hall", ["hall", "concert", "1200"]),
        ("08_MXR_M300_Plate", "MXR M300 Reverb", ["plate", "room", "pad", "epic"]),
        ("09_Boss_RV6_Spring", "Boss RV-6", ["spring", "plate", "hall", "mod"]),
        ("10_BigSky_Cloud_Bloom", "Strymon Bigsky", ["cloud", "bloom", "chorale", "hall", "plate"]),
        ("11_Meris_M7_Cathedra", "Meris Mercury 7", ["cathedra", "ultraplate", "ambient"]),
        ("12_Shoegaze_Ambient", "Ambient Shoegaze Machine", ["ambient", "shoegaze", "reverb", "wash"]),
        ("13_Lexicon_480_Hall", "lexicon", ["hall", "plate", "480", "224", "room"]),
    ]

    added = 0
    used_model_ids: set[int] = set()

    for stem, q, kws in targets:
        if stem.lower() in existing:
            continue
        try:
            payload = client.search_tones(
                query=q, gears="ir", fmt="", architecture=None,
                sort="trending", page=1, page_size=8,
            )
            tones = _extract_items(payload)
        except Exception as exc:
            print(f"  [warn] Reverb search {q!r}: {exc}", flush=True)
            continue

        saved = False
        for tone in tones:
            tid = tone.get("id")
            models = tone.get("models")
            if not isinstance(models, list) or not models:
                try:
                    models = client.list_models_for_tone(tid, architecture=None)
                except Exception:
                    continue

            # Rank models matching preferred keywords first
            def score_model(m: dict) -> int:
                nm = ((m.get("name") or "") + " " + (m.get("model_url") or "")).lower()
                return sum(2 for kw in kws if kw in nm)

            ranked = sorted(models, key=score_model, reverse=True)
            for m in ranked:
                mid = m.get("id")
                if mid in used_model_ids:
                    continue
                url = m.get("model_url") or m.get("url")
                if not isinstance(url, str):
                    continue
                if not (url.lower().endswith(".wav") or (m.get("format") or "").lower() in ("ir", "wav")):
                    continue
                try:
                    data, _ = client.download_model_bytes(mid, model_url=url, architecture=None)
                    wav, sr = sf.read(io.BytesIO(data), dtype="float32")
                    out_file = out_dir / f"{stem}.wav"
                    ok, dur = process_and_save_reverb_ir(wav, sr, out_file)
                    if ok:
                        existing.add(stem.lower())
                        if mid is not None:
                            used_model_ids.add(mid)
                        added += 1
                        print(f"  [+] T3K Reverb IR: {out_file.name:28s} ({dur:.2f}s) <- '{tone.get('title')}' / '{m.get('name')}'", flush=True)
                        saved = True
                        break
                except Exception:
                    continue
            if saved:
                break
    return added


def _find_wav_in_openair_dir(base_url: str, max_depth: int = 3) -> str | None:
    """Recursively look for a stereo/mono .wav inside an OpenAIR space folder."""
    if max_depth < 0:
        return None
    try:
        req = urllib.request.Request(base_url, headers={"User-Agent": "Mozilla/5.0"})
        html = urllib.request.urlopen(req, timeout=12).read().decode("utf-8", "ignore")
    except Exception:
        return None
    hrefs = re.findall(r'href=["\']([^"\']+)["\']', html)
    wavs = []
    subdirs = []
    for h in hrefs:
        if h.startswith("?") or h.startswith("/") or h == "../":
            continue
        if h.lower().endswith(".wav"):
            wavs.append(urllib.parse.urljoin(base_url, h))
        elif h.endswith("/"):
            subdirs.append(urllib.parse.urljoin(base_url, h))

    # Prefer mono or stereo folder first (avoid ambisonic B-format if stereo exists)
    if wavs:
        return wavs[0]
    subdirs.sort(key=lambda u: (0 if "stereo" in u.lower() else (1 if "mono" in u.lower() else 2)))
    for sd in subdirs:
        found = _find_wav_in_openair_dir(sd, max_depth - 1)
        if found:
            return found
    return None


def fetch_openair_reverb_irs(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.stem.lower() for p in out_dir.glob("*.wav")}
    root = "https://webfiles.york.ac.uk/OPENAIR/IRs/"

    # Discover all real acoustic space folders on OpenAIR
    try:
        req = urllib.request.Request(root, headers={"User-Agent": "Mozilla/5.0"})
        html = urllib.request.urlopen(req, timeout=12).read().decode("utf-8", "ignore")
        dirs = sorted(set(h for h in re.findall(r'href=["\']([^"\']+/)["\']', html) if not h.startswith("/")))
    except Exception as exc:
        print(f"  [warn] OpenAIR index unreachable: {exc}", flush=True)
        return 0

    picks = [
        ("14_OpenAIR_Dixon_Studio", "dixon-studio"),
        ("15_OpenAIR_Genesis_Studio", "genesis"),
        ("16_OpenAIR_Central_Hall", "central-hall"),
        ("17_OpenAIR_Rymer_Auditorium", "rymer-auditorium"),
        ("18_OpenAIR_Elveden_Hall", "elveden-hall"),
        ("19_OpenAIR_St_Albans_Chapel", "st-albans"),
        ("20_OpenAIR_York_Minster", "york-minster"),
        ("21_OpenAIR_Baptist_Nashville", "1st-baptist-nashville"),
        ("22_OpenAIR_Hamilton_Mausoleum", "hamilton"),
    ]

    added = 0
    for stem, substr in picks:
        if stem.lower() in existing:
            continue
        match = next((d for d in dirs if substr in d.lower()), None)
        if not match:
            continue
        wav_url = _find_wav_in_openair_dir(urllib.parse.urljoin(root, match))
        if not wav_url:
            continue
        try:
            req = urllib.request.Request(wav_url, headers={"User-Agent": "Mozilla/5.0"})
            data = urllib.request.urlopen(req, timeout=25).read()
            wav, sr = sf.read(io.BytesIO(data), dtype="float32")
            out_file = out_dir / f"{stem}.wav"
            ok, dur = process_and_save_reverb_ir(wav, sr, out_file)
            if ok:
                existing.add(stem.lower())
                added += 1
                print(f"  [+] OpenAIR IR:    {out_file.name:28s} ({dur:.2f}s) <- {match.rstrip('/')}", flush=True)
        except Exception as exc:
            print(f"  [warn] OpenAIR {match}: {exc}", flush=True)
    return added


def main() -> None:
    env = load_env(Path(".env"))
    client = Tone3000Client(
        access_token=env.get("TONE3000_SECRET") or env.get("TONE3000_ACCESS_TOKEN"),
        client_id=env.get("TONE3000_CLIENT_ID"),
        min_request_interval=0.25,
    )

    fetch_expanded_cab_irs(client, Path("data_local/irs"))

    rev_dir = Path("data_local/reverb_irs")
    print(f"\n=== Fetching Real Long Reverb IRs into {rev_dir} ===", flush=True)
    n_t3k = fetch_t3k_reverb_irs(client, rev_dir)
    n_oa = fetch_openair_reverb_irs(rev_dir)
    print(f"\nReverb IRs complete: +{n_t3k} TONE3000 + {n_oa} OpenAIR (total {len(list(rev_dir.glob('*.wav')))}).", flush=True)


if __name__ == "__main__":
    main()
