"""
Evaluation metrics for speech super-resolution.
"""

from typing import Optional, Union

import numpy as np
import torch

try:
    from pesq import pesq

    PESQ_AVAILABLE = True
except Exception:
    PESQ_AVAILABLE = False


def compute_lsd(
    pred: torch.Tensor,
    target: torch.Tensor,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int = 2048,
    window: Optional[torch.Tensor] = None,
    center: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    if pred.dim() == 3 and pred.shape[1] == 1:
        pred = pred.squeeze(1)
    if target.dim() == 3 and target.shape[1] == 1:
        target = target.squeeze(1)

    if pred.dim() == 1:
        pred = pred.unsqueeze(0)
    if target.dim() == 1:
        target = target.unsqueeze(0)

    if window is None:
        window = torch.hann_window(win_length, device=pred.device, dtype=pred.dtype)

    pred_stft = torch.stft(
        pred,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        return_complex=True,
    )
    target_stft = torch.stft(
        target,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        return_complex=True,
    )

    pred_mag_sq = pred_stft.abs().pow(2) + eps
    target_mag_sq = target_stft.abs().pow(2) + eps

    log_diff = torch.log10(target_mag_sq) - torch.log10(pred_mag_sq)
    log_diff_sq = log_diff.pow(2)
    mean_freq = log_diff_sq.mean(dim=1)
    rmse_per_frame = torch.sqrt(mean_freq)
    lsd = rmse_per_frame.mean(dim=1)
    return lsd.mean()


def compute_pesq(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray],
    sr: int = 16000,
    mode: str = "wb",
) -> float:
    if not PESQ_AVAILABLE:
        return 0.0

    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.detach().cpu().numpy()

    if pred.ndim > 1:
        pred = pred.reshape(-1)
    if target.ndim > 1:
        target = target.reshape(-1)

    if sr not in [8000, 16000]:
        return 0.0

    try:
        return pesq(sr, target, pred, mode)
    except Exception:
        return 0.0


def compute_batch_pesq(preds: torch.Tensor, targets: torch.Tensor, sr: int = 16000) -> float:
    if not PESQ_AVAILABLE:
        return 0.0
    scores = []
    for i in range(preds.shape[0]):
        score = compute_pesq(preds[i], targets[i], sr=sr)
        if score != 0.0:
            scores.append(score)
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def compute_sisnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if pred.dim() == 3 and pred.shape[1] == 1:
        pred = pred.squeeze(1)
    if target.dim() == 3 and target.shape[1] == 1:
        target = target.squeeze(1)

    if pred.dim() == 1:
        pred = pred.unsqueeze(0)
    if target.dim() == 1:
        target = target.unsqueeze(0)

    pred = pred - torch.mean(pred, dim=-1, keepdim=True)
    target = target - torch.mean(target, dim=-1, keepdim=True)

    dot = torch.sum(pred * target, dim=-1, keepdim=True)
    target_energy = torch.sum(target**2, dim=-1, keepdim=True) + eps
    scaled_target = (dot / target_energy) * target
    noise = pred - scaled_target
    ratio = torch.sum(scaled_target**2, dim=-1) / (torch.sum(noise**2, dim=-1) + eps)
    sisnr = 10 * torch.log10(ratio + eps)
    return sisnr.mean()
