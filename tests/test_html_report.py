"""Unit tests for the standalone interactive HTML report & Kaoss Pad generator."""

from __future__ import annotations

import base64
import io
import json
import re
import unittest

import numpy as np
import soundfile as sf

from nam3.eval.html_report import (
    _crossfade_concat,
    _encode_audio_b64,
    _esr_db_np,
    _pca_2d,
    _select_four_corner_amps,
    _select_switcher_amps,
    render_html_from_payload,
)


class TestHtmlReport(unittest.TestCase):
    def test_audio_encoding_and_crossfade(self) -> None:
        sr = 48_000
        t = np.arange(4096, dtype=np.float32) / sr
        a = 0.25 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
        b = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)

        stitched = _crossfade_concat([a, b], fade_samples=256)
        self.assertEqual(len(stitched), len(a) + len(b) - 256)
        self.assertTrue(np.all(np.isfinite(stitched)))

        for fmt in ("flac", "ogg", "wav"):
            mime, b64 = _encode_audio_b64(stitched, sr, audio_format=fmt)
            self.assertTrue(mime.startswith("audio/"))
            raw = base64.b64decode(b64)
            decoded, dec_sr = sf.read(io.BytesIO(raw), dtype="float32")
            self.assertEqual(dec_sr, sr)
            self.assertEqual(len(decoded), len(stitched))

    def test_pca_and_corner_switcher_selection(self) -> None:
        rng = np.random.default_rng(7)
        embs = rng.standard_normal((20, 64)).astype(np.float32)
        xy = _pca_2d(embs)
        self.assertEqual(xy.shape, (20, 2))
        self.assertLessEqual(float(np.max(np.abs(xy))), 1.0001)

        unseen_mask = np.zeros(20, dtype=bool)
        unseen_mask[:4] = True
        gains = np.linspace(-40.0, -5.0, 20, dtype=np.float32)

        corners = _select_four_corner_amps(embs, xy, unseen_mask, gains)
        self.assertEqual(len(corners), 4)
        self.assertEqual(len(set(corners)), 4)

        switcher = _select_switcher_amps(
            20,
            unseen_indices=[0, 1, 2, 3],
            train_indices=list(range(4, 20)),
            corner_indices=corners,
            gain_scores=gains,
            max_amps=10,
        )
        self.assertEqual(len(switcher), 10)
        for c in corners:
            self.assertIn(c, switcher)

    def test_render_html_from_payload_escapes_and_embeds_json(self) -> None:
        sr = 48_000
        sig = (0.2 * np.sin(2.0 * np.pi * 330.0 * np.arange(2048) / sr)).astype(np.float32)
        mime, b64 = _encode_audio_b64(sig, sr, audio_format="flac")
        self.assertAlmostEqual(_esr_db_np(sig, sig), -120.0, places=3)

        payload = {
            "title": "nam3 Test <Report>",
            "sample_rate": sr,
            "duration_sec": 0.04,
            "audio_mime": mime,
            "di_chunks": [2],
            "di_b64": b64,
            "n_total_amps": 4,
            "n_unseen_amps": 1,
            "switcher": [
                {
                    "amp_idx": 0,
                    "name": 'Mesa "Lead" </script> & Cab',
                    "gear": "amp-cab",
                    "unseen": True,
                    "esr_db": -5.2,
                    "lag": 14,
                    "polarity": -1.0,
                    "descriptors": {"thd_high_db": -12.0},
                    "gt_b64": b64,
                    "pred_b64": b64,
                }
            ],
            "map_points": [
                {"amp_idx": 0, "name": "Amp 0", "gear": "amp", "unseen": True, "audible": True, "x": 0.1, "y": -0.2, "gain": -12.0}
            ],
            "morph": {
                "grid_size": 2,
                "corners": [
                    {"slot": s, "amp_idx": i, "name": f"Corner {s}", "unseen": i == 0, "gear": "amp", "gain": -20.0}
                    for i, s in enumerate(["TL", "TR", "BL", "BR"])
                ],
                "audio_b64": [b64] * 4,
            },
            "ctrl": {
                "grid_size": 2,
                "base_amp": {"amp_idx": 0, "name": "Amp 0", "unseen": True, "gear": "amp"},
                "x_label": "Gain",
                "y_label": "Tone",
                "audio_b64": [b64] * 4,
            },
            "metrics": [
                {
                    "epoch": 1,
                    "train_esr_db": 1.0,
                    "val_seen_esr_db": -1.0,
                    "val_unseen_esr_db": -0.8,
                    "val_seen_mrstft": 2.5,
                    "val_unseen_mrstft": 2.6,
                    "desc": 0.5,
                }
            ],
        }

        html = render_html_from_payload(payload)
        self.assertNotIn("__TITLE__", html)
        self.assertNotIn("__PAYLOAD_JSON__", html)
        self.assertIn("nam3 Test &lt;Report&gt;", html)
        # Ensure injected </script> inside amp name was safely escaped!
        self.assertNotIn('Mesa "Lead" </script>', html)
        self.assertIn(r'Mesa \"Lead\" <\/script>', html)

        # Verify embedded PAYLOAD JSON parses cleanly
        m = re.search(r"const PAYLOAD = (\{.*?\});\n", html, flags=re.DOTALL)
        self.assertIsNotNone(m)
        parsed = json.loads(m.group(1))
        self.assertEqual(parsed["n_total_amps"], 4)


if __name__ == "__main__":
    unittest.main()
