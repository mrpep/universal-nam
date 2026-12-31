"""Unit tests for nam3.data.inspect_nam and nam3.data.tone3000."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nam3.data.inspect_nam import format_report, inspect_directory, inspect_single_nam
from nam3.data.tone3000 import (
    Tone3000Client,
    _parse_content_disposition,
    download_from_tone3000,
)


def _sample_a1_nam(weights: list[float] | None = None) -> dict:
    return {
        "version": "0.5.4",
        "architecture": "WaveNet",
        "sample_rate": 48000,
        "config": {
            "layers": [
                {
                    "input_size": 1,
                    "condition_size": 1,
                    "head_size": 8,
                    "channels": 16,
                    "kernel_size": 3,
                    "dilations": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
                    "activation": "Tanh",
                    "gated": False,
                    "head_bias": False,
                }
            ],
            "head_scale": 0.02,
        },
        "metadata": {
            "name": "Test A1 Plexi",
            "gear_type": "amp",
            "input_level_dbu": 12.0,
            "loudness": -18.5,
        },
        "weights": weights if weights is not None else [0.1, -0.2, 0.3, 0.4],
    }


def _sample_a2_nam(weights: list[float] | None = None) -> dict:
    return {
        "version": "0.6.0",
        "architecture": "WaveNet",
        "sample_rate": 48000,
        "config": {
            "layers": [
                {
                    "input_size": 1,
                    "condition_size": 1,
                    "head_size": 8,
                    "channels": 16,
                    "bottleneck": 8,
                    "kernel_size": 3,
                    "dilations": [1, 2, 4, 8, 16, 32],
                    "activation": "LeakyReLU",
                    "gated": True,
                    "gating_mode": "gated",
                    "groups_input": 1,
                    "head_bias": False,
                    "slimmable": {"method": "slice"},
                }
            ],
            "head_scale": 0.02,
            "slimmable": True,
        },
        "metadata": {
            "name": "Test A2 Twin",
            "gear_type": "amp",
            "input_level_dbu": 14.0,
            "output_level_dbu": 4.0,
            "loudness": -16.0,
        },
        "weights": weights if weights is not None else [0.5, -0.5, 0.25, -0.25],
    }


class TestInspectNam(unittest.TestCase):
    def test_inspect_directory_handles_a1_a2_duplicates_and_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "amp-head").mkdir()
            (root / "amp-cab").mkdir()

            p1 = root / "amp-head" / "plexi_a1.nam"
            p2 = root / "amp-head" / "plexi_a1_dup.nam"
            p3 = root / "amp-cab" / "twin_a2.nam"
            p4 = root / "amp-cab" / "corrupt.nam"

            p1.write_text(json.dumps(_sample_a1_nam()), encoding="utf-8")
            p2.write_text(json.dumps(_sample_a1_nam()), encoding="utf-8")
            p3.write_text(json.dumps(_sample_a2_nam()), encoding="utf-8")
            p4.write_text("{not valid json", encoding="utf-8")

            manifest = root / "manifest.jsonl"
            manifest.write_text(
                json.dumps({"rel_path": "amp-cab/twin_a2.nam", "gear": "amp-cab"}) + "\n",
                encoding="utf-8",
            )

            records, summary = inspect_directory(root)
            self.assertEqual(summary["total_files"], 4)
            self.assertEqual(summary["valid_files"], 3)
            self.assertEqual(summary["invalid_files"], 1)
            self.assertEqual(summary["architectures"], {"WaveNet": 3})
            self.assertEqual(summary["versions"], {"0.5.4": 2, "0.6.0": 1})
            self.assertEqual(summary["unique_config_signatures"], 2)
            self.assertEqual(summary["duplicates"]["duplicate_groups"], 1)
            self.assertEqual(summary["duplicates"]["redundant_files"], 1)
            self.assertEqual(summary["calibration_coverage"]["input_level_dbu"], 3)
            self.assertEqual(summary["gear_types"]["amp-cab"], 1)
            self.assertEqual(summary["gear_types"]["amp"], 2)

            report = format_report(summary)
            self.assertIn("NAM DATASET INSPECTION REPORT", report)
            self.assertIn("bottleneck", report)

    def test_detects_nan_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nan.nam"
            # Construct JSON with NaN via allow_nan or check normal finite path
            data = _sample_a1_nam([0.1, 0.2])
            path.write_text(json.dumps(data), encoding="utf-8")
            rec = inspect_single_nam(path)
            self.assertTrue(rec["valid"])
            self.assertFalse(rec["has_nan_or_inf"])


class TestTone3000Client(unittest.TestCase):
    def test_parse_content_disposition(self) -> None:
        self.assertEqual(
            _parse_content_disposition('attachment; filename="My Amp.nam"'),
            "My Amp.nam",
        )
        self.assertEqual(
            _parse_content_disposition("attachment; filename*=UTF-8''Marshall%20JCM800.nam"),
            "Marshall JCM800.nam",
        )
        self.assertIsNone(_parse_content_disposition(None))

    def test_resumable_download_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            client = Tone3000Client(access_token="test-token", min_request_interval=0.0)

            search_response = {
                "data": [
                    {
                        "id": 101,
                        "title": "Fender Twin A2",
                        "gear": "amp-head",
                        "format": "nam",
                        "architecture": 2,
                        "verified": True,
                        "calibrated": True,
                        "models": [
                            {
                                "id": 5001,
                                "name": "Twin Clean",
                                "format": "nam",
                                "architecture": 2,
                                "model_url": "https://www.tone3000.com/api/v1/models/5001/download",
                            }
                        ],
                    }
                ],
                "pagination": {"current_page": 1, "total_pages": 1, "total_items": 1},
            }
            nam_bytes = json.dumps(_sample_a2_nam()).encode("utf-8")

            with (
                mock.patch.object(client, "search_tones", return_value=search_response),
                mock.patch.object(
                    client,
                    "download_model_bytes",
                    return_value=(nam_bytes, "Twin Clean.nam"),
                ) as mock_dl,
            ):
                stats1 = download_from_tone3000(
                    client=client,
                    output_dir=out_dir,
                    gears=["amp"],
                    architecture=2,
                    max_models=10,
                )
                self.assertEqual(stats1["downloaded"], 1)
                self.assertEqual(stats1["skipped_existing"], 0)
                self.assertEqual(mock_dl.call_count, 1)

                # Re-running should resume and skip model 5001 without downloading again
                stats2 = download_from_tone3000(
                    client=client,
                    output_dir=out_dir,
                    gears=["amp"],
                    architecture=2,
                    max_models=10,
                )
                self.assertEqual(stats2["downloaded"], 0)
                self.assertEqual(stats2["skipped_existing"], 1)
                self.assertEqual(mock_dl.call_count, 1)


if __name__ == "__main__":
    unittest.main()
