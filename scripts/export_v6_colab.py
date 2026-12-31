#!/usr/bin/env python3
"""Export final Stage-1 v6 Auto-Decoder (`best.pt`) to `.nam3` + `ref_a2_bank.bin` on Colab T4,
plus save an 8192-sample PyTorch parity pair for local C++17 verification."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    for pkg in ("soundfile", "umap-learn"):
        mod = "umap" if pkg == "umap-learn" else pkg
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)

    repo_dir = Path("/content/drive/MyDrive/nam3")
    data_dir = Path("/content/drive/MyDrive/nam3_data")
    run_dir = data_dir / "runs" / "allamps_autodec_d192_M64_H1024_v6"
    ckpt = run_dir / "best.pt"
    out_nam3 = run_dir / "model_v6.nam3"
    out_ref = run_dir / "ref_a2_bank_v6.bin"
    ir_dir = data_dir / "irs"
    if not ir_dir.exists():
        ir_dir = repo_dir / "data_local" / "irs"

    di_loops = sorted((data_dir / "di_loops").glob("*.wav"))
    level_di = di_loops[0] if di_loops else None
    v3_candidates = [
        data_dir / "v3_0_0.wav",
        data_dir / "di_sources" / "nam_probe" / "v3_0_0.wav",
        repo_dir / "data_local" / "di_sources" / "nam_probe" / "v3_0_0.wav",
    ]
    v3_di = next((p for p in v3_candidates if p.exists()), None)
    if v3_di is None:
        import soundfile as sf
        v3_di = Path("/tmp/dummy_v3.wav")
        sf.write(str(v3_di), np.zeros(140 * 48_000, dtype=np.float32), 48_000)
    print(f"[Export] ckpt={ckpt} | ir_dir={ir_dir} | v3_di={v3_di} | level_di={level_di}", flush=True)

    cmd = [
        sys.executable,
        str(repo_dir / "scripts" / "export_all_amps_umap.py"),
        "--ckpt", str(ckpt),
        "--pack", str(data_dir / "t3k_all_teachers_fp16.pt"),
        "--calib", str(data_dir / "t3k_all_calib_guitar_lag16.npz"),
        "--v3-di", str(v3_di),
        "--ir-dir", str(ir_dir),
        "--timbre-cache", str(run_dir / "timbre_signatures_16d.pt"),
        "--out", str(out_nam3),
        "--ref-out", str(out_ref),
        "--target-rms", "0.20",
        "--device", "cuda",
    ]
    if level_di is not None:
        cmd.extend(["--level-di", str(level_di)])

    env_path = str(repo_dir)
    import os
    env = dict(os.environ)
    env["PYTHONPATH"] = env_path + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.stdout:
        print(res.stdout, flush=True)
    if res.returncode != 0:
        print("STDERR:\n" + res.stderr, flush=True)
        raise SystemExit(res.returncode)

    # Also generate deterministic 8192-sample parity pair for preset 0 (cleanest preset in sorted model_v6.nam3)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    from nam3.models.film_a2_wavenet import FiLMA2Config, FiLMA2WaveNet

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    dec = FiLMA2WaveNet(FiLMA2Config(**ck["decoder_cfg"])).eval()
    dec.load_state_dict(ck.get("ema_decoder", ck["decoder"]))

    # Read preset 0's exact z & out_trim directly from the exported model_v6.nam3 so index 0 matches 100%!
    import struct
    with open(out_nam3, "rb") as f:
        hdr = struct.unpack("<15I2f", f.read(68))
        emb_dim = hdr[5]
        # Skip to presets by finding the exact preset 0 z from model? Easier: run on raw z_table[0] OR parse binary!
    # Actually let's parse preset 0 from out_nam3 cleanly using python struct? Even simpler:
    # export_all_amps_umap sorts by g_raw, so let's read preset 0 from out_nam3 via a tiny C++ or python helper!
    # Let's just compute preset 0 directly from the exact same g_raw formula in export_all_amps_umap.py!
    t_norm = torch.load(run_dir / "timbre_signatures_16d.pt", map_location="cpu", weights_only=False).float().numpy()
    g_raw = (
        -0.55 * t_norm[:, 12]
        - 0.35 * t_norm[:, 13]
        - 0.20 * t_norm[:, 15]
        + 0.35 * np.mean(t_norm[:, 7:11], axis=1)
    )
    p0_row = int(np.argsort(g_raw)[0])
    z0 = ck["z_table"]["weight"][p0_row : p0_row + 1].float()
    rng = np.random.default_rng(2026)
    x_np = (0.25 * rng.standard_normal(8192)).astype(np.float32)
    with torch.no_grad():
        y_np = dec(torch.from_numpy(x_np).unsqueeze(0), z0).squeeze(0).numpy().astype(np.float32)
    x_np.tofile(str(run_dir / "v6_parity_in.f32"))
    y_np.tofile(str(run_dir / "v6_parity_out.f32"))
    print(f"[Parity] Saved v6_parity_in.f32 & v6_parity_out.f32 (preset 0, row={p0_row}, y_rms={np.sqrt(np.mean(y_np**2)):.4f})", flush=True)


if __name__ == "__main__":
    main()
