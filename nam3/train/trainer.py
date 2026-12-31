"""End-to-end UniversalNAM module and training/evaluation loop."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from nam3.models.amp_encoder import AmpEncoder, AmpEncoderConfig
from nam3.models.film_a2_wavenet import FiLMA2Config, FiLMA2WaveNet
from nam3.models.losses import UniversalNAMLoss


class UniversalNAM(nn.Module):
    """Joint `(IN1, OUT1) -> z` encoder + FiLM-A2 WaveNet decoder."""

    def __init__(
        self,
        decoder_cfg: FiLMA2Config | None = None,
        encoder_cfg: AmpEncoderConfig | None = None,
    ) -> None:
        super().__init__()
        self.decoder_cfg = decoder_cfg or FiLMA2Config()
        self.encoder_cfg = encoder_cfg or AmpEncoderConfig(emb_dim=self.decoder_cfg.emb_dim)
        assert self.decoder_cfg.emb_dim == self.encoder_cfg.emb_dim
        self.encoder = AmpEncoder(self.encoder_cfg)
        self.decoder = FiLMA2WaveNet(self.decoder_cfg)

    def encode(
        self,
        in_chunks: torch.Tensor,
        out_chunks: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(in_chunks, out_chunks, return_attention=return_attention)

    def decode(self, x_in: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(x_in, z)

    def forward(
        self,
        ctx_in: torch.Tensor,
        ctx_out: torch.Tensor,
        tgt_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(ctx_in, ctx_out)
        z_dec = z
        ctrl_dim = self.encoder_cfg.ctrl_dim
        if self.training and ctrl_dim > 0 and ctrl_dim < z.shape[-1]:
            z_ctrl = z[:, :ctrl_dim]
            z_id = z[:, ctrl_dim:]
            if self.encoder_cfg.id_noise_std > 0.0:
                z_id = z_id + torch.randn_like(z_id) * self.encoder_cfg.id_noise_std
            if self.encoder_cfg.id_dropout_prob > 0.0:
                keep = (torch.rand(z.shape[0], 1, device=z.device) >= self.encoder_cfg.id_dropout_prob).to(z.dtype)
                z_id = z_id * keep
            z_dec = torch.cat([z_ctrl, z_id], dim=-1)
        y_hat = self.decoder(tgt_in, z_dec)
        return y_hat, z


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 16
    samples_per_epoch: int = 1024
    k_context: int = 3
    enc_samples: int = 48_000  # 1.0s @ 48 kHz
    dec_samples: int = 20_480  # 0.427s @ 48 kHz (6,347 warmup + 14,133 loss samples)
    lr: float = 1e-3
    min_lr: float = 5e-5
    warmup_epochs: int = 5
    hyper_lr_scale: float = 0.3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    use_amp: bool = True
    w_esr: float = 1.0
    w_pre_esr: float = 0.5
    w_mrstft: float = 0.15
    w_dc: float = 0.05
    w_consistency: float = 0.10
    w_descriptor: float = 0.05
    num_workers: int = 2
    seed: int = 42


def esr_to_db(esr: float) -> float:
    return float(10.0 * math.log10(max(esr, 1e-12)))


@torch.no_grad()
def evaluate_loader(
    model: UniversalNAM,
    loader: DataLoader,
    criterion: UniversalNAMLoss,
    device: torch.device,
    *,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    count = 0

    for batch in loader:
        ctx_a_in = batch["ctx_a_in"].to(device, non_blocking=True)
        ctx_a_out = batch["ctx_a_out"].to(device, non_blocking=True)
        tgt_in = batch["tgt_in"].to(device, non_blocking=True)
        tgt_out = batch["tgt_out"].to(device, non_blocking=True)
        desc_norm = batch["desc_norm"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            y_hat, z_a = model(ctx_a_in, ctx_a_out, tgt_in)
            z_b = None
            if "ctx_b_in" in batch:
                z_b = model.encode(
                    batch["ctx_b_in"].to(device, non_blocking=True),
                    batch["ctx_b_out"].to(device, non_blocking=True),
                )

        out = criterion(
            y_hat,
            tgt_out,
            z_a=z_a.float(),
            z_b=z_b.float() if z_b is not None else None,
            target_desc_norm=desc_norm.float(),
            ctrl_dim=model.encoder_cfg.ctrl_dim,
        )
        bs = tgt_in.shape[0]
        for k, v in out.items():
            sums[k] = sums.get(k, 0.0) + float(v.item()) * bs
        count += bs

    avgs = {k: v / max(count, 1) for k, v in sums.items()}
    avgs["esr_db"] = esr_to_db(avgs.get("esr", 1.0))
    avgs["pre_esr_db"] = esr_to_db(avgs.get("pre_esr", 1.0))
    return avgs


def save_checkpoint(
    path: Path,
    model: UniversalNAM,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, Any],
    desc_mean: np.ndarray,
    desc_std: np.ndarray,
    train_cfg: TrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "decoder_cfg": asdict(model.decoder_cfg),
            "encoder_cfg": asdict(model.encoder_cfg),
            "train_cfg": asdict(train_cfg),
            "desc_mean": desc_mean.tolist(),
            "desc_std": desc_std.tolist(),
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> tuple[UniversalNAM, dict[str, Any]]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    dec_dict = dict(ckpt["decoder_cfg"])
    dec_dict["kernel_sizes"] = tuple(dec_dict["kernel_sizes"])
    dec_dict["dilations"] = tuple(dec_dict["dilations"])
    dec_dict.setdefault("use_input_gain_film", False)
    dec_dict.setdefault("use_hyper_head", False)
    dec_dict.setdefault("hyper_1x1_rank", 0)
    dec_dict.setdefault("hyper_conv_rank", 0)
    dec_dict.setdefault("hyper_1x1_cap", 0.20)
    dec_dict.setdefault("hyper_conv_cap", 0.35)
    dec_dict.setdefault("hyper_head_cap", 0.20)
    dec_dict.setdefault("bounded_hyper", False)
    dec_cfg = FiLMA2Config(**dec_dict)

    enc_dict = dict(ckpt["encoder_cfg"])
    enc_dict.setdefault("id_dropout_prob", 0.0)
    enc_dict.setdefault("id_noise_std", 0.0)
    enc_dict.setdefault("use_global_stats", False)
    enc_cfg = AmpEncoderConfig(**enc_dict)

    model = UniversalNAM(decoder_cfg=dec_cfg, encoder_cfg=enc_cfg)
    state = dict(ckpt["model_state_dict"])
    # Backward compat: remap legacy `decoder.film_projector.net.*` -> `trunk.*` / `out_proj.*`
    remapped = {}
    for k, v in state.items():
        if k.startswith("decoder.film_projector.net.6."):
            remapped[k.replace("decoder.film_projector.net.6.", "decoder.film_projector.out_proj.", 1)] = v
        elif k.startswith("decoder.film_projector.net."):
            remapped[k.replace("decoder.film_projector.net.", "decoder.film_projector.trunk.", 1)] = v
        else:
            remapped[k] = v
    model.load_state_dict(remapped)
    return model, ckpt


def train_universal_nam(
    model: UniversalNAM,
    train_loader: DataLoader,
    val_seen_amp_loader: DataLoader,
    val_unseen_amp_loader: DataLoader,
    *,
    run_dir: Path,
    desc_mean: np.ndarray,
    desc_std: np.ndarray,
    cfg: TrainConfig | None = None,
    device: str | torch.device = "cuda",
) -> list[dict[str, Any]]:
    cfg = cfg or TrainConfig()
    dev = torch.device(device)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    torch.manual_seed(cfg.seed)
    model = model.to(dev)

    criterion = UniversalNAMLoss(
        warmup_samples=model.decoder.receptive_field,
        w_esr=cfg.w_esr,
        w_pre_esr=cfg.w_pre_esr,
        w_mrstft=cfg.w_mrstft,
        w_dc=cfg.w_dc,
        w_consistency=cfg.w_consistency,
        w_descriptor=cfg.w_descriptor,
    ).to(dev)

    # Calmer LR for the FiLM/Hypernetwork projector (prevents 23-layer early overshoot)
    hyper_params = list(model.decoder.film_projector.parameters())
    hyper_ids = {id(p) for p in hyper_params}
    main_params = [p for p in model.parameters() if id(p) not in hyper_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": main_params, "lr": cfg.lr},
            {"params": hyper_params, "lr": cfg.lr * cfg.hyper_lr_scale},
        ],
        weight_decay=cfg.weight_decay,
    )

    min_ratio = cfg.min_lr / max(cfg.lr, 1e-8)
    warmup = max(0, min(cfg.warmup_epochs, cfg.epochs - 1))

    def _lr_lambda(ep_idx: int) -> float:
        if warmup > 0 and ep_idx < warmup:
            return float(ep_idx + 1) / float(warmup + 1)
        prog = float(ep_idx - warmup) / float(max(cfg.epochs - warmup, 1))
        prog = min(max(prog, 0.0), 1.0)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    use_amp = cfg.use_amp and dev.type == "cuda"
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    # Only use bfloat16 on Ampere+ (sm_80+) with native bf16 Tensor Cores.
    # On T4 (sm_75), torch.cuda.is_bf16_supported() defaults to including_emulation=True
    # and falls back to very slow emulated bf16 instead of native fp16 Tensor Cores!
    has_native_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8
    amp_dtype = torch.bfloat16 if (use_amp and has_native_bf16) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    print(
        f"Training UniversalNAM on {dev} (amp={use_amp}, dtype={amp_dtype}) | "
        f"audio-path params={model.decoder.count_audio_path_parameters():,}, "
        f"total params={sum(p.numel() for p in model.parameters()):,}",
        flush=True,
    )

    best_unseen_loss = float("inf")
    history: list[dict[str, Any]] = []

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        train_sums: dict[str, float] = {}
        n_items = 0

        for batch in train_loader:
            ctx_a_in = batch["ctx_a_in"].to(dev, non_blocking=True)
            ctx_a_out = batch["ctx_a_out"].to(dev, non_blocking=True)
            ctx_b_in = batch["ctx_b_in"].to(dev, non_blocking=True)
            ctx_b_out = batch["ctx_b_out"].to(dev, non_blocking=True)
            tgt_in = batch["tgt_in"].to(dev, non_blocking=True)
            tgt_out = batch["tgt_out"].to(dev, non_blocking=True)
            desc_norm = batch["desc_norm"].to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                y_hat, z_a = model(ctx_a_in, ctx_a_out, tgt_in)
                z_b = model.encode(ctx_b_in, ctx_b_out) if cfg.w_consistency > 0 else None

            losses = criterion(
                y_hat,
                tgt_out,
                z_a=z_a.float(),
                z_b=z_b.float() if z_b is not None else None,
                target_desc_norm=desc_norm.float(),
                ctrl_dim=model.encoder_cfg.ctrl_dim,
            )
            loss = losses["loss"]

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

            bs = tgt_in.shape[0]
            for k, v in losses.items():
                train_sums[k] = train_sums.get(k, 0.0) + float(v.item()) * bs
            n_items += bs

        scheduler.step()
        train_avg = {k: v / max(n_items, 1) for k, v in train_sums.items()}
        train_avg["esr_db"] = esr_to_db(train_avg.get("esr", 1.0))

        val_seen = evaluate_loader(
            model, val_seen_amp_loader, criterion, dev, use_amp=use_amp, amp_dtype=amp_dtype
        )
        val_unseen = evaluate_loader(
            model, val_unseen_amp_loader, criterion, dev, use_amp=use_amp, amp_dtype=amp_dtype
        )

        elapsed = time.time() - t0
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "elapsed_s": round(elapsed, 2),
            "train": train_avg,
            "val_seen_amp_unseen_di": val_seen,
            "val_unseen_amp_unseen_di": val_unseen,
        }
        history.append(row)
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

        print(
            f"Epoch {epoch:02d}/{cfg.epochs} ({elapsed:4.1f}s) | "
            f"train ESR={train_avg['esr_db']:6.2f} dB stft={train_avg['mrstft']:.2f} "
            f"(desc={train_avg['descriptor']:.3f}, cons={train_avg['consistency']:.3f}) | "
            f"val[seen] ESR={val_seen['esr_db']:6.2f} dB stft={val_seen['mrstft']:.2f} | "
            f"val[UNSEEN] ESR={val_unseen['esr_db']:6.2f} dB stft={val_unseen['mrstft']:.2f}",
            flush=True,
        )

        save_checkpoint(run_dir / "last.pt", model, optimizer, epoch, row, desc_mean, desc_std, cfg)
        if val_unseen["loss"] < best_unseen_loss:
            best_unseen_loss = val_unseen["loss"]
            save_checkpoint(run_dir / "best.pt", model, optimizer, epoch, row, desc_mean, desc_std, cfg)

    return history
