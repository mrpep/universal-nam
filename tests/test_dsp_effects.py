"""Unit tests for WDF circuit primitives, guitar pedals, Cab IRs, and Pedalboard."""

from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.special import wrightomega as scipy_wrightomega

from nam3.dsp import (
    AnalogTapeDelay,
    CabinetIR,
    Capacitor,
    Chorus,
    CryBabyWah,
    DiodePair,
    ParallelAdaptor,
    Pedalboard,
    PlateReverb,
    ResistiveVoltageSource,
    WDFFuzzFace,
    WDFOverdrive,
    synthesize_cabinet_ir,
    wright_omega,
)


class TestDspEffects(unittest.TestCase):
    def test_wright_omega_matches_scipy(self) -> None:
        xs = np.linspace(-15.0, 40.0, 200)
        ours = wright_omega(xs)
        ref = np.real(scipy_wrightomega(xs))
        np.testing.assert_allclose(ours, ref, rtol=1e-9, atol=1e-11)

    def test_wdf_diode_pair_physical_clamping(self) -> None:
        vs = ResistiveVoltageSource(2_200.0)
        cap = Capacitor(47e-9, sr=96_000.0)
        par = ParallelAdaptor(vs, cap)
        diodes = DiodePair(par)

        # Small signal: practically linear (no diode conduction)
        for _ in range(300):
            vs.set_voltage(0.05)
            v_small = diodes.step()
        self.assertAlmostEqual(v_small, 0.05, delta=0.01)

        # Large signal: silicon diode pair clamps around ~0.6-0.85 V
        for _ in range(500):
            vs.set_voltage(10.0)
            v_large = diodes.step()
        self.assertGreater(v_large, 0.45)
        self.assertLess(v_large, 0.95)

    def test_wdf_overdrive_fuzz_and_wah(self) -> None:
        sr = 48_000
        t = np.arange(sr // 4, dtype=np.float32) / sr
        x = (0.15 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)

        for diode in ("silicon", "germanium", "led"):
            y = WDFOverdrive(drive=0.7, tone=0.5, diode_type=diode, sr=sr).process(x)
            self.assertEqual(y.shape, x.shape)
            self.assertTrue(np.all(np.isfinite(y)))
            self.assertGreater(float(np.std(y)), 0.01)

        # Dying battery (3.0V) should have lower peak headroom than full 9.0V Fuzz Face
        y_9v = WDFFuzzFace(fuzz=0.8, v_cc=9.0, sr=sr).process(x)
        y_3v = WDFFuzzFace(fuzz=0.8, v_cc=3.0, sr=sr).process(x)
        self.assertGreater(float(np.max(np.abs(y_9v))), float(np.max(np.abs(y_3v))))

        y_wah = CryBabyWah(auto_rate_hz=2.0, q=5.0, sr=sr).process(x)
        self.assertEqual(y_wah.shape, x.shape)
        self.assertTrue(np.all(np.isfinite(y_wah)))

    def test_cabinet_ir_delay_chorus_reverb_and_pedalboard(self) -> None:
        sr = 48_000
        # Verify cabinet IR rolls off ultrasonic fizz above 8 kHz
        for preset in ("4x12_v30", "2x12_brit", "1x12_tweed"):
            ir = synthesize_cabinet_ir(preset, sr=sr, length=2048)
            self.assertEqual(len(ir), 2048)
            spec = np.abs(np.fft.rfft(ir))
            freqs = np.fft.rfftfreq(len(ir), d=1.0 / sr)
            mid_e = float(np.mean(spec[(freqs >= 500) & (freqs <= 2500)]))
            hi_e = float(np.mean(spec[freqs >= 9000]))
            self.assertGreater(mid_e, hi_e * 4.0)

        # Impulse into AnalogTapeDelay produces bounded self-oscillation at high feedback
        imp = np.zeros(sr // 2, dtype=np.float32)
        imp[100] = 0.8
        y_del = AnalogTapeDelay(time_ms=80.0, feedback=0.96, mix=0.5, sr=sr).process(imp)
        self.assertTrue(np.all(np.isfinite(y_del)))
        self.assertLess(float(np.max(np.abs(y_del))), 2.5)
        # First echo around 100 + 0.08 * 48000 = 3940
        echo_peak = float(np.max(np.abs(y_del[3800:4100])))
        self.assertGreater(echo_peak, 0.1)

        # End-to-end Pedalboard chain
        t = np.arange(sr // 4, dtype=np.float32) / sr
        di = (0.2 * np.sin(2.0 * math.pi * 196.0 * t)).astype(np.float32)
        board = (
            Pedalboard(amp_fn=lambda a: np.tanh(3.0 * a).astype(np.float32))
            .add_pre("wah", CryBabyWah(pedal=0.5, sr=sr))
            .add_pre("od", WDFOverdrive(drive=0.6, sr=sr))
            .add_post("cab", CabinetIR("4x12_v30", sr=sr))
            .add_post("chorus", Chorus(sr=sr))
            .add_post("delay", AnalogTapeDelay(time_ms=120.0, sr=sr))
            .add_post("reverb", PlateReverb(decay_sec=0.8, sr=sr))
        )
        out = board.process(di)
        self.assertEqual(out.shape, di.shape)
        self.assertTrue(np.all(np.isfinite(out)))


if __name__ == "__main__":
    unittest.main()
