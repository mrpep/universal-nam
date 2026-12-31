"""Unit tests for Stage 2 Master DI builder, NAM A2 weight unpacker, and physical descriptors."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nam3.data.a2_wavenet import (
    compute_physical_descriptors,
    load_a2_nam_file,
    unpack_a2_weights,
)
from nam3.data.alignment import (
    align_output_waveform,
    estimate_causal_lag_and_polarity,
)
from nam3.data.guitar_di import (
    SAMPLE_RATE,
    build_master_di_bank,
    extract_active_chunks,
    generate_analytical_probes,
)
from nam3.data.render_dataset import decode_flac_bytes, encode_flac_bytes


class TestStage2Dataset(unittest.TestCase):
    def test_analytical_probes_shapes_and_padding(self) -> None:
        probes = generate_analytical_probes(sr=SAMPLE_RATE, chunk_sec=3.0, pad_sec=0.20)
        self.assertEqual(len(probes), 2)
        for p in probes:
            self.assertEqual(len(p["clean"]), int(3.0 * SAMPLE_RATE))
            self.assertEqual(len(p["padded"]), int(3.2 * SAMPLE_RATE))
            np.testing.assert_allclose(p["padded"][int(0.20 * SAMPLE_RATE) :], p["clean"])

    def test_extract_active_chunks_preserves_preceding_context(self) -> None:
        sr = SAMPLE_RATE
        t = np.arange(sr * 10, dtype=np.float32) / sr
        audio = 0.25 * np.sin(2 * math.pi * 220.0 * t).astype(np.float32)
        chunks = extract_active_chunks(
            audio, sr=sr, chunk_sec=2.0, pad_sec=0.20, max_chunks=2, source_name="test"
        )
        self.assertEqual(len(chunks), 2)
        n_pad = int(0.20 * sr)
        for c in chunks:
            self.assertEqual(len(c["clean"]), int(2.0 * sr))
            self.assertEqual(len(c["padded"]), int(2.2 * sr))
            # Leading pad should be non-zero real audio context from the source!
            self.assertGreater(float(np.std(c["padded"][:n_pad])), 0.05)
            np.testing.assert_allclose(c["padded"][n_pad:], c["clean"])

    def test_physical_descriptors_distinguish_clean_vs_high_gain(self) -> None:
        probes = generate_analytical_probes(sr=SAMPLE_RATE, chunk_sec=3.0, pad_sec=0.20)
        in_eq = probes[0]["clean"]
        in_dyn = probes[1]["clean"]
        bursts = probes[1]["extra"]["tone_bursts"]

        # Clean linear amp (gain = 1.0)
        clean_desc = compute_physical_descriptors(in_eq, in_eq, in_dyn, in_dyn, bursts, sr=SAMPLE_RATE)
        # High-gain saturating amp (hard tanh clipping)
        out_eq_hg = np.tanh(8.0 * in_eq).astype(np.float32)
        out_dyn_hg = np.tanh(20.0 * in_dyn).astype(np.float32)
        hg_desc = compute_physical_descriptors(in_eq, out_eq_hg, in_dyn, out_dyn_hg, bursts, sr=SAMPLE_RATE)

        self.assertAlmostEqual(clean_desc["compression_slope"], 1.0, places=2)
        self.assertLess(clean_desc["thd_high_db"], -40.0)
        self.assertLess(hg_desc["compression_slope"], 0.6)
        self.assertGreater(hg_desc["thd_high_db"], -15.0)

    def test_flac_roundtrip_preserves_above_unity_amplitude(self) -> None:
        x = np.linspace(-2.5, 2.5, 4096, dtype=np.float32)
        scale = float(np.max(np.abs(x)) * 1.02)
        blob = encode_flac_bytes(x / scale, sr=SAMPLE_RATE)
        decoded, sr = decode_flac_bytes(blob)
        self.assertEqual(sr, SAMPLE_RATE)
        np.testing.assert_allclose(decoded * scale, x, atol=1e-4)

    def test_build_master_di_bank_offline_probes_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = build_master_di_bank(
                output_dir=Path(tmp) / "master_di",
                include_nam_v3=False,
                guitarjam_clips=0,
                chunk_sec=3.0,
                pad_sec=0.20,
            )
            self.assertEqual(manifest["num_chunks"], 2)
            self.assertEqual(manifest["split_counts"]["probe"], 2)

    def test_load_real_a2_nam_if_available(self) -> None:
        nam_dir = Path("/home/lpepino/nam3/drive_data/nam_files")
        files = sorted(nam_dir.rglob("*.nam")) if nam_dir.exists() else []
        if not files:
            self.skipTest("No downloaded .nam files available locally.")
        spec, params, meta = load_a2_nam_file(files[0], prefer_full=True)
        self.assertEqual(spec.channels, 8)
        self.assertEqual(spec.bottleneck, 8)
        self.assertEqual(spec.expected_num_weights, 12146)
        self.assertEqual(spec.receptive_field, 6347)
        self.assertIsInstance(hash(spec), int)
        self.assertEqual(len(params["layers"]), 23)
        self.assertEqual(params["head_w"].shape, (1, 8, 16))
        self.assertIsInstance(params["head_scale"], float)

    def test_causal_lag_and_polarity_alignment_on_probe_eq(self) -> None:
        from scipy import signal

        probes = generate_analytical_probes(sr=SAMPLE_RATE, chunk_sec=3.0, pad_sec=0.20)
        x = probes[0]["clean"]

        # Test pure delays + polarity flips (including zero-lag and large 180-sample lag)
        for true_lag, true_pol in [(0, 1.0), (47, -1.0), (180, -1.0)]:
            y = np.zeros_like(x)
            if true_lag > 0:
                y[true_lag:] = true_pol * x[:-true_lag]
            else:
                y[:] = true_pol * x

            est_lag, est_pol = estimate_causal_lag_and_polarity(x, y, sr=SAMPLE_RATE, max_lag=512)
            self.assertEqual(est_lag, true_lag)
            self.assertEqual(est_pol, true_pol)

            y_aligned = align_output_waveform(y, lag=est_lag, polarity=est_pol, target_lag=8)
            post_lag, post_pol = estimate_causal_lag_and_polarity(x, y_aligned, sr=SAMPLE_RATE, max_lag=512)
            self.assertEqual(post_lag, 8)
            self.assertEqual(post_pol, 1.0)

        # Also test nonlinear clipping + bandpass cab filter + 55-sample delay + polarity flip
        sos = signal.butter(2, [100.0, 4500.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        y_nl = np.tanh(8.0 * x).astype(np.float32)
        y_cab = signal.sosfilt(sos, y_nl).astype(np.float32)
        y_delayed = np.zeros_like(y_cab)
        y_delayed[55:] = -y_cab[:-55]
        est_lag, est_pol = estimate_causal_lag_and_polarity(x, y_delayed, sr=SAMPLE_RATE, max_lag=512)
        self.assertGreaterEqual(est_lag, 55)
        self.assertLessEqual(est_lag, 70)
        self.assertEqual(est_pol, -1.0)

        y_aligned = align_output_waveform(y_delayed, lag=est_lag, polarity=est_pol, target_lag=8)
        post_lag, post_pol = estimate_causal_lag_and_polarity(x, y_aligned, sr=SAMPLE_RATE, max_lag=512)
        self.assertLessEqual(abs(post_lag - 8), 1)
        self.assertEqual(post_pol, 1.0)


if __name__ == "__main__":
    unittest.main()
