"""
Training script for CSRNet-STFT-GAN speech super-resolution.
"""

import argparse
import os
from pathlib import Path
import random
from typing import Dict, Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm
import yaml

from data import create_dataloader
from model import CSRNetGenerator, CombinedDiscriminator
from utils import (
    ComplexSTFTTransform,
    MultiResolutionSTFTLoss,
    FeatureMatchingLoss,
    discriminator_lsgan_loss,
    generator_lsgan_loss,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train_one_epoch(
    model: nn.Module,
    disc: nn.Module,
    stft_transform: ComplexSTFTTransform,
    stft_loss: MultiResolutionSTFTLoss,
    fm_loss: FeatureMatchingLoss,
    loader,
    optimizer_g,
    optimizer_d,
    device: torch.device,
    loss_cfg: Dict[str, Any],
    log_interval: int = 50,
) -> Dict[str, float]:
    model.train()
    disc.train()

    running = {
        "g_total": 0.0,
        "d_total": 0.0,
        "stft": 0.0,
        "spec_l1": 0.0,
        "g_adv": 0.0,
        "fm": 0.0,
    }
    count = 0

    for step, batch in enumerate(tqdm(loader, desc="Train", leave=False)):
        x_lr_spec = batch["x_lr_spec"].to(device)
        x_hr_spec = batch["x_hr_spec"].to(device)
        x_hr_wave = batch["x_hr_wave"].to(device)

        pred_spec = model(x_lr_spec)
        pred_wave = stft_transform.spectrum_to_waveform(
            pred_spec, target_length=x_hr_wave.shape[-1]
        )

        # ======================
        # Discriminator update
        # ======================
        for p in disc.parameters():
            p.requires_grad = True
        optimizer_d.zero_grad()
        disc_out = disc(x_hr_wave, pred_wave.detach())
        d_loss = (
            discriminator_lsgan_loss(disc_out["mpd_real"], disc_out["mpd_fake"])
            + discriminator_lsgan_loss(disc_out["msd_real"], disc_out["msd_fake"])
            + discriminator_lsgan_loss(disc_out["mbd_real"], disc_out["mbd_fake"])
        )
        d_loss.backward()
        optimizer_d.step()

        # ======================
        # Generator update
        # ======================
        for p in disc.parameters():
            p.requires_grad = False
        optimizer_g.zero_grad()
        disc_out_g = disc(x_hr_wave, pred_wave)
        g_adv = (
            generator_lsgan_loss(disc_out_g["mpd_fake"])
            + generator_lsgan_loss(disc_out_g["msd_fake"])
            + generator_lsgan_loss(disc_out_g["mbd_fake"])
        )
        fm = (
            fm_loss(disc_out_g["mpd_fmap_real"], disc_out_g["mpd_fmap_fake"])
            + fm_loss(disc_out_g["msd_fmap_real"], disc_out_g["msd_fmap_fake"])
            + fm_loss(disc_out_g["mbd_fmap_real"], disc_out_g["mbd_fmap_fake"])
        )

        sc_loss, mag_loss = stft_loss(pred_wave, x_hr_wave)
        stft_total = sc_loss + mag_loss
        spec_l1 = F.l1_loss(pred_spec, x_hr_spec)

        g_loss = (
            loss_cfg["stft_weight"] * stft_total
            + loss_cfg["spec_l1_weight"] * spec_l1
            + loss_cfg["gan_weight"] * g_adv
            + loss_cfg["fm_weight"] * fm
        )
        g_loss.backward()
        optimizer_g.step()
        for p in disc.parameters():
            p.requires_grad = True

        running["g_total"] += g_loss.item()
        running["d_total"] += d_loss.item()
        running["stft"] += stft_total.item()
        running["spec_l1"] += spec_l1.item()
        running["g_adv"] += g_adv.item()
        running["fm"] += fm.item()
        count += 1

        if log_interval > 0 and step % log_interval == 0:
            tqdm.write(
                f"step {step} | g {g_loss.item():.4f} | d {d_loss.item():.4f} | stft {stft_total.item():.4f}"
            )

    return {k: v / max(count, 1) for k, v in running.items()}


@torch.no_grad()
def validate(
    model: nn.Module,
    stft_transform: ComplexSTFTTransform,
    stft_loss: MultiResolutionSTFTLoss,
    loader,
    device: torch.device,
    loss_cfg: Dict[str, Any],
) -> Dict[str, float]:
    model.eval()
    running = {"total": 0.0, "stft": 0.0, "spec_l1": 0.0}
    count = 0

    for batch in tqdm(loader, desc="Val", leave=False):
        x_lr_spec = batch["x_lr_spec"].to(device)
        x_hr_spec = batch["x_hr_spec"].to(device)
        x_hr_wave = batch["x_hr_wave"].to(device)

        pred_spec = model(x_lr_spec)
        pred_wave = stft_transform.spectrum_to_waveform(
            pred_spec, target_length=x_hr_wave.shape[-1]
        )
        sc_loss, mag_loss = stft_loss(pred_wave, x_hr_wave)
        stft_total = sc_loss + mag_loss
        spec_l1 = F.l1_loss(pred_spec, x_hr_spec)
        total = loss_cfg["stft_weight"] * stft_total + loss_cfg["spec_l1_weight"] * spec_l1

        running["total"] += total.item()
        running["stft"] += stft_total.item()
        running["spec_l1"] += spec_l1.item()
        count += 1

    return {k: v / max(count, 1) for k, v in running.items()}


def save_checkpoint(
    model: nn.Module,
    disc: nn.Module,
    optimizer_g,
    optimizer_d,
    epoch: int,
    best_val: float,
    save_dir: Path,
    is_best: bool = False,
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "disc_state_dict": disc.state_dict(),
        "optimizer_g_state_dict": optimizer_g.state_dict(),
        "optimizer_d_state_dict": optimizer_d.state_dict(),
        "best_val": best_val,
    }
    torch.save(ckpt, save_dir / "checkpoint_latest.pt")
    if is_best:
        torch.save(ckpt, save_dir / "best_model.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CSRNet-STFT-GAN")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg.get("seed", 42)))

    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    data_cfg = cfg["data"]
    stft_cfg = cfg["stft"]
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    opt_cfg = cfg["optimizer"]
    sched_cfg = cfg.get("scheduler", {})
    out_cfg = cfg.get("output", {})

    train_loader = create_dataloader(
        audio_dir=data_cfg["train_dir"],
        batch_size=data_cfg["batch_size"],
        target_sr=data_cfg["target_sr"],
        source_sr_list=data_cfg.get("source_sr_list"),
        segment_seconds=data_cfg["segment_seconds"],
        num_workers=data_cfg.get("num_workers", 4),
        shuffle=True,
        normalize_audio=data_cfg.get("normalize_audio", True),
        normalize_peak=data_cfg.get("normalize_peak", 0.95),
        n_fft=stft_cfg["n_fft"],
        hop_length=stft_cfg["hop_length"],
        win_length=stft_cfg.get("win_length"),
        power_law_alpha=stft_cfg.get("power_law_alpha", 0.2),
        center=stft_cfg.get("center", True),
    )
    # 验证集使用 val_sr_list（如果配置了的话），否则使用 source_sr_list
    val_sr_list = data_cfg.get("val_sr_list") or data_cfg.get("source_sr_list")
    val_loader = create_dataloader(
        audio_dir=data_cfg["val_dir"],
        batch_size=data_cfg["batch_size"],
        target_sr=data_cfg["target_sr"],
        source_sr_list=val_sr_list,
        segment_seconds=data_cfg["segment_seconds"],
        num_workers=data_cfg.get("num_workers", 4),
        shuffle=False,
        normalize_audio=data_cfg.get("normalize_audio", True),
        normalize_peak=data_cfg.get("normalize_peak", 0.95),
        n_fft=stft_cfg["n_fft"],
        hop_length=stft_cfg["hop_length"],
        win_length=stft_cfg.get("win_length"),
        power_law_alpha=stft_cfg.get("power_law_alpha", 0.2),
        center=stft_cfg.get("center", True),
    )

    model = CSRNetGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=model_cfg["base_channels"],
        num_oeb=model_cfg["num_oeb"],
        num_eeb=model_cfg["num_eeb"],
        freq_upsample_factor=model_cfg.get("freq_upsample_factor", 1),
    ).to(device)

    disc = CombinedDiscriminator(mbd_fft_sizes=cfg["discriminator"]["mbd_fft_sizes"]).to(device)

    stft_transform = ComplexSTFTTransform(
        n_fft=stft_cfg["n_fft"],
        hop_length=stft_cfg["hop_length"],
        win_length=stft_cfg.get("win_length"),
        power_law_alpha=stft_cfg.get("power_law_alpha", 0.2),
        center=stft_cfg.get("center", True),
    ).to(device)

    stft_loss = MultiResolutionSTFTLoss(
        fft_sizes=loss_cfg.get("fft_sizes"),
        hop_sizes=loss_cfg.get("hop_sizes"),
        win_lengths=loss_cfg.get("win_lengths"),
    ).to(device)
    fm_loss = FeatureMatchingLoss()

    optimizer_g = Adam(
        model.parameters(),
        lr=opt_cfg["lr_g"],
        betas=(opt_cfg.get("beta1", 0.9), opt_cfg.get("beta2", 0.999)),
    )
    optimizer_d = Adam(
        disc.parameters(),
        lr=opt_cfg["lr_d"],
        betas=(opt_cfg.get("beta1", 0.9), opt_cfg.get("beta2", 0.999)),
    )

    scheduler_g = CosineAnnealingWarmRestarts(
        optimizer_g,
        T_0=sched_cfg.get("T_0", 10),
        T_mult=sched_cfg.get("T_mult", 2),
        eta_min=sched_cfg.get("eta_min", 1e-6),
    )
    scheduler_d = CosineAnnealingWarmRestarts(
        optimizer_d,
        T_0=sched_cfg.get("T_0", 10),
        T_mult=sched_cfg.get("T_mult", 2),
        eta_min=sched_cfg.get("eta_min", 1e-6),
    )

    save_dir = Path(out_cfg.get("checkpoint_dir", "./checkpoints"))
    best_val = float("inf")

    for epoch in range(1, cfg["num_epochs"] + 1):
        train_metrics = train_one_epoch(
            model,
            disc,
            stft_transform,
            stft_loss,
            fm_loss,
            train_loader,
            optimizer_g,
            optimizer_d,
            device,
            loss_cfg,
            log_interval=cfg.get("log_interval", 50),
        )

        scheduler_g.step(epoch - 1)
        scheduler_d.step(epoch - 1)

        is_best = False
        if epoch % cfg["val_interval"] == 0:
            val_metrics = validate(
                model, stft_transform, stft_loss, val_loader, device, loss_cfg
            )
            if val_metrics["total"] < best_val:
                best_val = val_metrics["total"]
                is_best = True
            print(
                f"epoch {epoch} | train_g {train_metrics['g_total']:.4f} | "
                f"val {val_metrics['total']:.4f} | best {best_val:.4f}"
            )

        if epoch % cfg["save_interval"] == 0 or is_best:
            save_checkpoint(model, disc, optimizer_g, optimizer_d, epoch, best_val, save_dir, is_best=is_best)


if __name__ == "__main__":
    main()
