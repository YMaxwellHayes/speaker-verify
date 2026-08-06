from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus"}
TARGET_SR = 16000


@dataclass
class AudioFile:
    path: Path
    waveform: Optional[np.ndarray]  # float32, shape (samples,)
    sample_rate: int
    duration: float
    status: str  # ok | error
    error_msg: str = ""


def discover_files(input_dir: Optional[str] = None, file_list: Optional[str] = None) -> List[Path]:
    paths: List[Path] = []
    if input_dir:
        root = Path(input_dir)
        for ext in SUPPORTED_EXTENSIONS:
            paths.extend(root.rglob(f"*{ext}"))
        paths.sort()
    if file_list:
        with open(file_list) as f:
            for line in f:
                p = Path(line.strip())
                if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                    paths.append(p)
    return paths


def _resample(arr: np.ndarray, src_sr: int) -> np.ndarray:
    if src_sr == TARGET_SR:
        return arr
    import torchaudio
    import torch
    t = torch.tensor(arr).unsqueeze(0)
    t = torchaudio.transforms.Resample(orig_freq=src_sr, new_freq=TARGET_SR)(t)
    return t.squeeze().numpy().astype(np.float32)


def _load_via_pydub(path: Path) -> tuple[np.ndarray, int]:
    from pydub import AudioSegment
    seg = AudioSegment.from_file(str(path))
    seg = seg.set_channels(1).set_frame_rate(TARGET_SR)
    samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
    samples /= 2 ** (seg.sample_width * 8 - 1)
    return samples, TARGET_SR


def load_audio(path: Path) -> AudioFile:
    errors = []

    # 1. pydub (handles MP3/M4A/OGG via ffmpeg — most reliable on macOS)
    try:
        arr, sr = _load_via_pydub(path)
        duration = len(arr) / TARGET_SR
        return AudioFile(path=path, waveform=arr, sample_rate=TARGET_SR, duration=duration, status="ok")
    except Exception as e:
        errors.append(f"pydub: {e}")

    # 2. torchaudio
    try:
        import torchaudio
        waveform, sr = torchaudio.load(str(path))
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        arr = waveform.squeeze().numpy().astype(np.float32)
        arr = _resample(arr, sr)
        duration = len(arr) / TARGET_SR
        return AudioFile(path=path, waveform=arr, sample_rate=TARGET_SR, duration=duration, status="ok")
    except Exception as e:
        errors.append(f"torchaudio: {e}")

    # 3. soundfile
    try:
        import soundfile as sf
        arr, sr = sf.read(str(path), always_2d=True)
        arr = arr.mean(axis=1).astype(np.float32)
        arr = _resample(arr, sr)
        duration = len(arr) / TARGET_SR
        return AudioFile(path=path, waveform=arr, sample_rate=TARGET_SR, duration=duration, status="ok")
    except Exception as e:
        errors.append(f"soundfile: {e}")

    return AudioFile(
        path=path, waveform=None, sample_rate=0, duration=0.0,
        status="error", error_msg=" | ".join(errors),
    )


def load_all(paths: List[Path]) -> List[AudioFile]:
    return [load_audio(p) for p in paths]
