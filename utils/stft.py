"""
Complex STFT utilities for speech super-resolution.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ComplexSTFTTransform(nn.Module):
    """
    Complex STFT transform with optional power-law compression.

    Waveform: (B, 1, T)
    Spectrum: (B, 2, F, T')  where channel 0 = Real, channel 1 = Imag
    """

    def __init__(
        self,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: Optional[int] = None,
        power_law_alpha: float = 0.2,
        center: bool = True,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.power_law_alpha = power_law_alpha
        self.center = center

        self.num_freq_bins = n_fft // 2 + 1
        self.register_buffer("window", torch.hann_window(self.win_length))

    def waveform_to_spectrum(
        self,
        waveform: torch.Tensor,
        apply_compression: bool = True,
    ) -> torch.Tensor:
        """
        Convert waveform to complex spectrum with real/imag channels.
        """
        if waveform.dim() != 3 or waveform.shape[1] != 1:
            raise ValueError(f"Expected waveform shape (B,1,T), got {waveform.shape}")

        x = waveform.squeeze(1)
        orig_dtype = x.dtype
        if x.dtype != torch.float32:
            x = x.float()

        stft_out = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(x.device),
            center=self.center,
            return_complex=True,
        )

        real = stft_out.real
        imag = stft_out.imag

        if apply_compression:
            real, imag = self._power_law_compress(real, imag)

        spectrum = torch.stack([real, imag], dim=1)

        if spectrum.dtype != orig_dtype:
            spectrum = spectrum.to(orig_dtype)

        return spectrum

    def spectrum_to_waveform(
        self,
        spectrum: torch.Tensor,
        target_length: Optional[int] = None,
        apply_decompression: bool = True,
    ) -> torch.Tensor:
        """
        Convert complex spectrum (real/imag) back to waveform.
        """
        if spectrum.dim() != 4 or spectrum.shape[1] != 2:
            raise ValueError(f"Expected spectrum shape (B,2,F,T), got {spectrum.shape}")

        orig_dtype = spectrum.dtype
        if spectrum.dtype != torch.float32:
            spectrum = spectrum.float()

        real = spectrum[:, 0, :, :]
        imag = spectrum[:, 1, :, :]

        if apply_decompression:
            real, imag = self._power_law_decompress(real, imag)

        stft_complex = torch.complex(real, imag)
        waveform = torch.istft(
            stft_complex,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(spectrum.device),
            center=self.center,
            length=target_length,
        )

        waveform = waveform.unsqueeze(1)
        if waveform.dtype != orig_dtype:
            waveform = waveform.to(orig_dtype)
        return waveform

    def _power_law_compress(
        self,
        real: torch.Tensor,
        imag: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha = self.power_law_alpha
        eps = 1e-8

        magnitude = torch.sqrt(real**2 + imag**2 + eps)
        phase = torch.atan2(imag, real + eps)
        magnitude_compressed = magnitude**alpha

        real_compressed = magnitude_compressed * torch.cos(phase)
        imag_compressed = magnitude_compressed * torch.sin(phase)
        return real_compressed, imag_compressed

    def _power_law_decompress(
        self,
        real: torch.Tensor,
        imag: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha = self.power_law_alpha
        eps = 1e-8

        magnitude_compressed = torch.sqrt(real**2 + imag**2 + eps)
        phase = torch.atan2(imag, real + eps)
        magnitude = magnitude_compressed ** (1.0 / alpha)

        real_decompressed = magnitude * torch.cos(phase)
        imag_decompressed = magnitude * torch.sin(phase)
        return real_decompressed, imag_decompressed

    def get_frame_count(self, waveform_length: int) -> int:
        if self.center:
            return (waveform_length + self.n_fft) // self.hop_length
        return (waveform_length - self.n_fft) // self.hop_length + 1


def sinc_interpolate(
    waveform: torch.Tensor,
    source_sr: int,
    target_sr: int,
) -> torch.Tensor:
    """
    Sinc interpolation resampling with torchaudio fallback.
    """
    if source_sr == target_sr:
        return waveform

    target_length = int(waveform.shape[-1] * target_sr / source_sr)
    try:
        import torchaudio

        resampler = torchaudio.transforms.Resample(
            orig_freq=source_sr,
            new_freq=target_sr,
            resampling_method="sinc_interp_hann",
        ).to(waveform.device)
        return resampler(waveform)
    except ImportError:
        return F.interpolate(
            waveform,
            size=target_length,
            mode="linear",
            align_corners=False,
        )
