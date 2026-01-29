"""
Inference script for CSRNet-STFT-GAN.
"""

import argparse
from pathlib import Path
from typing import List, Optional

import torch
import yaml

try:
    import torchaudio
except Exception:
    torchaudio = None

from model import CSRNetGenerator
from utils.stft import ComplexSTFTTransform, sinc_interpolate
from utils.metrics import compute_lsd, compute_batch_pesq, compute_sisnr


def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def list_audio_files(path: Path, exts: Optional[List[str]] = None) -> List[Path]:
    exts = exts or [".wav", ".flac", ".mp3", ".ogg"]
    if path.is_file():
        return [path]
    files = []
    for ext in exts:
        files.extend(path.rglob(f"*{ext}"))
    return files


def load_audio(path: Path, target_sr: int) -> torch.Tensor:
    if torchaudio is None:
        raise ImportError("torchaudio is required for inference.")
    waveform, sr = torchaudio.load(str(path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(
            orig_freq=sr, new_freq=target_sr, resampling_method="sinc_interp_hann"
        )
        waveform = resampler(waveform)
    return waveform


def main() -> None:
    parser = argparse.ArgumentParser(description="CSRNet-STFT-GAN inference")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    stft_cfg = cfg["stft"]
    model_cfg = cfg["model"]
    infer_cfg = cfg["inference"]
    data_cfg = cfg["data"]

    model = CSRNetGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=model_cfg["base_channels"],
        num_oeb=model_cfg["num_oeb"],
        num_eeb=model_cfg["num_eeb"],
        freq_upsample_factor=model_cfg.get("freq_upsample_factor", 1),
    ).to(device)

    ckpt = torch.load(infer_cfg["checkpoint"], map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    stft_transform = ComplexSTFTTransform(
        n_fft=stft_cfg["n_fft"],
        hop_length=stft_cfg["hop_length"],
        win_length=stft_cfg.get("win_length"),
        power_law_alpha=stft_cfg.get("power_law_alpha", 0.2),
        center=stft_cfg.get("center", True),
    ).to(device)

    input_path = Path(infer_cfg["input"])
    output_dir = Path(infer_cfg["output"])
    output_dir.mkdir(parents=True, exist_ok=True)

    gt_path = infer_cfg.get("gt_path")
    gt_root = Path(gt_path) if gt_path else None
    compute_metrics = bool(infer_cfg.get("compute_metrics", False))

    target_sr = data_cfg["target_sr"]
    low_sr = infer_cfg.get("simulate_low_sr", None)

    files = list_audio_files(input_path)
    for path in files:
        x_hr = load_audio(path, target_sr)
        x_lr = x_hr
        if low_sr is not None and int(low_sr) != target_sr:
            down = torchaudio.transforms.Resample(
                orig_freq=target_sr, new_freq=int(low_sr), resampling_method="sinc_interp_hann"
            )
            x_lr = down(x_hr)
            x_lr = sinc_interpolate(x_lr, source_sr=int(low_sr), target_sr=target_sr)

        x_lr_spec = stft_transform.waveform_to_spectrum(x_lr.unsqueeze(0)).to(device)
        with torch.no_grad():
            pred_spec = model(x_lr_spec)
            pred_wave = stft_transform.spectrum_to_waveform(
                pred_spec, target_length=x_hr.shape[-1]
            )

        out_path = output_dir / f"{path.stem}_pred.wav"
        torchaudio.save(str(out_path), pred_wave.squeeze(0).cpu(), target_sr)

        if compute_metrics and gt_root is not None:
            gt_file = gt_root / path.name if gt_root.is_dir() else gt_root
            gt_wave = load_audio(gt_file, target_sr).to(device)
            lsd = compute_lsd(pred_wave.to(device), gt_wave)
            sisnr = compute_sisnr(pred_wave.to(device), gt_wave)
            if target_sr != 16000:
                resample_16k = torchaudio.transforms.Resample(target_sr, 16000).to(device)
                pred_16k = resample_16k(pred_wave.to(device))
                gt_16k = resample_16k(gt_wave)
            else:
                pred_16k = pred_wave.to(device)
                gt_16k = gt_wave
            pesq = compute_batch_pesq(pred_16k, gt_16k, sr=16000)
            print(f"{path.name} | LSD {lsd.item():.4f} | SI-SNR {sisnr.item():.4f} | PESQ {pesq:.4f}")


if __name__ == "__main__":
    main()
