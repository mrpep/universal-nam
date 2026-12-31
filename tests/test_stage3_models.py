"""Unit tests for Stage 3 FiLM-A2 WaveNet, AmpEncoder, losses, and checkpointing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local venv")
class TestStage3Models(unittest.TestCase):
    def test_film_a2_zero_init_identity_and_causality(self) -> None:
        from nam3.models.film_a2_wavenet import FiLMA2Config, FiLMA2WaveNet

        cfg = FiLMA2Config(
            channels=8,
            emb_dim=32,
            film_hidden_dim=32,
            use_input_gain_film=True,
            use_hyper_head=True,
            hyper_1x1_rank=2,
        )
        model = FiLMA2WaveNet(cfg).eval()
        self.assertEqual(model.receptive_field, 6347)

        z1 = torch.randn(2, 32)
        z2 = torch.randn(2, 32)
        x = torch.randn(2, 8192)

        with torch.no_grad():
            film1 = model.compute_film(z1)
            self.assertIsNotNone(film1["gamma_in"])
            self.assertIsNotNone(film1["delta_head_w"])
            self.assertIsNotNone(film1["delta_1x1_w"])
            torch.testing.assert_close(film1["gamma_in"], torch.zeros(2), atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(film1["delta_head_w"], torch.zeros_like(film1["delta_head_w"]), atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(film1["delta_1x1_w"], torch.zeros_like(film1["delta_1x1_w"]), atol=1e-6, rtol=1e-6)
            # Zero-initialized FiLM + LoRA Hypernetwork means different z give identical output at step 0
            y1 = model(x, z1)
            y2 = model(x, z2)
            self.assertEqual(y1.shape, (2, 8192))
            torch.testing.assert_close(y1, y2, atol=1e-6, rtol=1e-6)

            # Step-0 residual init should stay calm (no 23-layer DC/variance blow-up)
            self.assertLess(float(y1[:, 6347:].std()), float(x.std()) * 0.5)
            self.assertLess(abs(float(y1[:, 6347:].mean())), float(x.std()) * 0.25)

            # Causality check: perturbing future sample t >= 4000 must not affect t < 4000
            x_pert = x.clone()
            x_pert[:, 4000:] += 5.0
            y_pert = model(x_pert, z1)
            torch.testing.assert_close(y1[:, :4000], y_pert[:, :4000], atol=1e-6, rtol=1e-6)

    def test_amp_encoder_variable_k_and_attention(self) -> None:
        from nam3.models.amp_encoder import AmpEncoder, AmpEncoderConfig

        enc = AmpEncoder(AmpEncoderConfig(emb_dim=32, ctrl_dim=8)).eval()
        in_k3 = torch.randn(2, 3, 16384)
        out_k3 = torch.tanh(3.0 * in_k3)
        z3, attn = enc(in_k3, out_k3, return_attention=True)
        self.assertEqual(z3.shape, (2, 32))
        self.assertEqual(attn.shape, (2, 3))
        torch.testing.assert_close(attn.sum(dim=-1), torch.ones(2), atol=1e-5, rtol=1e-5)

        # Also works for K=1 (2D or 3D input)
        z1 = enc(in_k3[:, 0, :], out_k3[:, 0, :])
        self.assertEqual(z1.shape, (2, 32))

    def test_universal_nam_end_to_end_backward_and_checkpoint(self) -> None:
        from nam3.models.amp_encoder import AmpEncoderConfig
        from nam3.models.film_a2_wavenet import FiLMA2Config
        from nam3.models.losses import UniversalNAMLoss
        from nam3.train.trainer import TrainConfig, UniversalNAM, load_checkpoint, save_checkpoint

        dec_cfg = FiLMA2Config(channels=8, emb_dim=32, film_hidden_dim=32)
        enc_cfg = AmpEncoderConfig(emb_dim=32, ctrl_dim=8)
        model = UniversalNAM(decoder_cfg=dec_cfg, encoder_cfg=enc_cfg)
        criterion = UniversalNAMLoss(warmup_samples=6347)

        ctx_a_in = torch.randn(2, 2, 16384)
        ctx_a_out = torch.tanh(2.0 * ctx_a_in)
        ctx_b_in = torch.randn(2, 2, 16384)
        ctx_b_out = torch.tanh(2.0 * ctx_b_in)
        tgt_in = torch.randn(2, 10240)
        tgt_out = torch.tanh(2.0 * tgt_in)
        desc = torch.randn(2, 8)

        y_hat, z_a = model(ctx_a_in, ctx_a_out, tgt_in)
        z_b = model.encode(ctx_b_in, ctx_b_out)
        losses = criterion(y_hat, tgt_out, z_a=z_a, z_b=z_b, target_desc_norm=desc, ctrl_dim=8)
        self.assertTrue(torch.isfinite(losses["loss"]))
        losses["loss"].backward()

        # Verify both encoder, decoder, and LoRA hyper_v received gradients on step 1
        enc_has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())
        dec_has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.decoder.parameters())
        hyper_v = model.decoder.film_projector.hyper_v
        self.assertIsNotNone(hyper_v)
        self.assertGreater(float(hyper_v.weight.grad.abs().sum().item()), 0.0)
        self.assertTrue(enc_has_grad)
        self.assertTrue(dec_has_grad)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "test.pt"
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            save_checkpoint(
                ckpt_path,
                model,
                opt,
                epoch=1,
                metrics={"esr": 0.1},
                desc_mean=np.zeros(8, dtype=np.float32),
                desc_std=np.ones(8, dtype=np.float32),
                train_cfg=TrainConfig(),
            )
            loaded, ckpt = load_checkpoint(ckpt_path)
            loaded.eval()
            model.eval()
            with torch.no_grad():
                y_orig, _ = model(ctx_a_in, ctx_a_out, tgt_in)
                y_load, _ = loaded(ctx_a_in, ctx_a_out, tgt_in)
            torch.testing.assert_close(y_orig, y_load)

    def test_condconv_basis_bank_and_timbre_losses(self) -> None:
        from nam3.models.film_a2_wavenet import FiLMA2Config, FiLMA2WaveNet
        from nam3.models.losses import (
            DifferentiableTimbreLoss,
            dynamic_envelope_loss,
            vicreg_infonce_loss,
        )

        cfg = FiLMA2Config(
            channels=8,
            emb_dim=32,
            film_hidden_dim=64,
            hyper_1x1_rank=0,
            hyper_conv_rank=0,
            hyper_basis_k=6,
        )
        m = FiLMA2WaveNet(cfg)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        tl = DifferentiableTimbreLoss()
        x = torch.randn(4, 8192)
        for _ in range(2):
            opt.zero_grad()
            z1 = torch.randn(4, 32, requires_grad=True)
            z2 = z1.detach() + 0.05 * torch.randn(4, 32)
            y = m(x, z1)
            l_lat, st = vicreg_infonce_loss(z1, z2)
            l_env = dynamic_envelope_loss(y[:, 6347:], x[:, 6347:])
            la, ls, lp = tl(y[:, 6347:], x[:, 6347:])
            loss = l_lat + l_env + la + ls + lp
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            opt.step()
        self.assertGreater(float(m.film_projector.conv_bases[0].grad.abs().sum().item()), 0.0)
        self.assertGreater(st["eff_rank"], 1.0)


if __name__ == "__main__":
    unittest.main()
