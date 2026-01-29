"""
Loss functions for CSRNet-STFT-GAN training.
"""

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class STFTLoss(nn.Module):
    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        window: str = "hann",
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length

        if window == "hann":
            self.register_buffer("window", torch.hann_window(win_length))
        elif window == "hamming":
            self.register_buffer("window", torch.hamming_window(win_length))
        else:
            self.register_buffer("window", torch.ones(win_length))

    def _stft_mag(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.view(-1, x.shape[-1])
        x = x.float()
        spec = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        return torch.abs(spec)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_mag = self._stft_mag(x)
        y_mag = self._stft_mag(y)
        sc_loss = torch.norm(y_mag - x_mag, p="fro") / (torch.norm(y_mag, p="fro") + 1e-5)
        mag_loss = F.l1_loss(torch.log(x_mag + 1e-5), torch.log(y_mag + 1e-5))
        return sc_loss, mag_loss


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(
        self,
        fft_sizes: List[int] = None,
        hop_sizes: List[int] = None,
        win_lengths: List[int] = None,
        window: str = "hann",
    ) -> None:
        super().__init__()
        fft_sizes = fft_sizes or [512, 1024, 2048]
        hop_sizes = hop_sizes or [128, 256, 512]
        win_lengths = win_lengths or [512, 1024, 2048]
        if not (len(fft_sizes) == len(hop_sizes) == len(win_lengths)):
            raise ValueError("fft_sizes, hop_sizes, win_lengths must have same length")
        self.losses = nn.ModuleList(
            [
                STFTLoss(
                    n_fft=fft_sizes[i],
                    hop_length=hop_sizes[i],
                    win_length=win_lengths[i],
                    window=window,
                )
                for i in range(len(fft_sizes))
            ]
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sc_loss = 0.0
        mag_loss = 0.0
        for loss in self.losses:
            sc, mag = loss(x, y)
            sc_loss += sc
            mag_loss += mag
        n = len(self.losses)
        return sc_loss / n, mag_loss / n


class FeatureMatchingLoss(nn.Module):
    def forward(self, fmap_real: List[List[torch.Tensor]], fmap_fake: List[List[torch.Tensor]]) -> torch.Tensor:
        loss = 0.0
        for fr, fg in zip(fmap_real, fmap_fake):
            for r, g in zip(fr, fg):
                loss += F.l1_loss(g, r.detach())
        return loss


def discriminator_lsgan_loss(
    disc_real_outputs: List[torch.Tensor],
    disc_fake_outputs: List[torch.Tensor],
) -> torch.Tensor:
    loss = 0.0
    for dr, dg in zip(disc_real_outputs, disc_fake_outputs):
        loss += torch.mean((1.0 - dr) ** 2) + torch.mean(dg**2)
    return loss


def generator_lsgan_loss(disc_fake_outputs: List[torch.Tensor]) -> torch.Tensor:
    loss = 0.0
    for dg in disc_fake_outputs:
        loss += torch.mean((1.0 - dg) ** 2)
    return loss
