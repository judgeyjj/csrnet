"""
Dataset and dataloader for CSRNet-STFT speech BWE.
"""

from pathlib import Path
import random
from typing import List, Optional, Union, Dict

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    import torchaudio
except Exception:
    torchaudio = None

from utils.stft import ComplexSTFTTransform, sinc_interpolate


class SpeechBweDataset(Dataset):
    def __init__(
        self,
        audio_dir: Union[str, List[str]],
        target_sr: int = 48000,
        source_sr_list: Optional[List[int]] = None,
        segment_seconds: float = 1.0,
        file_extensions: Optional[List[str]] = None,
        max_files: Optional[int] = None,
        normalize_audio: bool = True,
        normalize_peak: float = 0.95,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: Optional[int] = None,
        power_law_alpha: float = 0.2,
        center: bool = True,
    ) -> None:
        self.target_sr = int(target_sr)
        self.source_sr_list = source_sr_list or [16000]
        self.segment_length = int(segment_seconds * self.target_sr)
        self.normalize_audio = bool(normalize_audio)
        self.normalize_peak = float(normalize_peak)

        file_extensions = file_extensions or [".wav", ".flac", ".mp3", ".ogg"]
        self.audio_files: List[str] = []
        if isinstance(audio_dir, str):
            audio_dir = [audio_dir]
        for dir_path in audio_dir:
            p = Path(dir_path)
            if p.is_file():
                self.audio_files.append(str(p))
            elif p.exists():
                for ext in file_extensions:
                    self.audio_files.extend([str(f) for f in p.rglob(f"*{ext}")])

        if max_files is not None:
            self.audio_files = self.audio_files[:max_files]
        if not self.audio_files:
            raise ValueError(f"No audio files found in {audio_dir}")

        self.stft = ComplexSTFTTransform(
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            power_law_alpha=power_law_alpha,
            center=center,
        )

    def __len__(self) -> int:
        return len(self.audio_files)

    def _load_audio(self, path: str) -> Optional[torch.Tensor]:
        if torchaudio is None:
            raise ImportError("torchaudio is required for audio loading.")
        try:
            waveform, sr = torchaudio.load(path)
        except Exception:
            return None
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.target_sr:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sr, new_freq=self.target_sr, resampling_method="sinc_interp_hann"
            )
            waveform = resampler(waveform)
        return waveform

    def _crop_or_pad(self, waveform: torch.Tensor) -> torch.Tensor:
        length = waveform.shape[-1]
        if length < self.segment_length:
            pad_len = self.segment_length - length
            waveform = F.pad(waveform, (0, pad_len))
        elif length > self.segment_length:
            start = random.randint(0, length - self.segment_length)
            waveform = waveform[..., start : start + self.segment_length]
        return waveform

    def _normalize(self, waveform: torch.Tensor) -> torch.Tensor:
        if not self.normalize_audio:
            return waveform
        peak = waveform.abs().max().clamp_min(1e-9)
        return (waveform / peak) * self.normalize_peak

    def _degrade(self, waveform: torch.Tensor, source_sr: int) -> torch.Tensor:
        if torchaudio is None:
            raise ImportError("torchaudio is required for resampling.")
        if source_sr == self.target_sr:
            return waveform
        down = torchaudio.transforms.Resample(
            orig_freq=self.target_sr, new_freq=source_sr, resampling_method="sinc_interp_hann"
        )
        x_down = down(waveform)
        x_up = sinc_interpolate(x_down, source_sr=source_sr, target_sr=self.target_sr)
        return x_up

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        for _ in range(10):
            path = self.audio_files[idx]
            waveform = self._load_audio(path)
            if waveform is None:
                idx = random.randint(0, len(self.audio_files) - 1)
                continue

            waveform = self._crop_or_pad(waveform)
            waveform = self._normalize(waveform)

            source_sr = int(random.choice(self.source_sr_list))
            x_lr_wave = self._degrade(waveform, source_sr=source_sr)

            x_hr_spec = self.stft.waveform_to_spectrum(waveform.unsqueeze(0)).squeeze(0)
            x_lr_spec = self.stft.waveform_to_spectrum(x_lr_wave.unsqueeze(0)).squeeze(0)

            return {
                "x_hr_wave": waveform,
                "x_lr_wave": x_lr_wave,
                "x_hr_spec": x_hr_spec,
                "x_lr_spec": x_lr_spec,
                "source_sr": torch.tensor(source_sr),
            }

        zeros = torch.zeros(1, self.segment_length, dtype=torch.float32)
        zero_spec = self.stft.waveform_to_spectrum(zeros.unsqueeze(0)).squeeze(0)
        return {
            "x_hr_wave": zeros,
            "x_lr_wave": zeros.clone(),
            "x_hr_spec": zero_spec,
            "x_lr_spec": zero_spec.clone(),
            "source_sr": torch.tensor(self.source_sr_list[0]),
        }


def create_dataloader(
    audio_dir: Union[str, List[str]],
    batch_size: int = 8,
    target_sr: int = 48000,
    source_sr_list: Optional[List[int]] = None,
    segment_seconds: float = 1.0,
    num_workers: int = 4,
    shuffle: bool = True,
    **kwargs,
) -> DataLoader:
    dataset = SpeechBweDataset(
        audio_dir=audio_dir,
        target_sr=target_sr,
        source_sr_list=source_sr_list,
        segment_seconds=segment_seconds,
        **kwargs,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
