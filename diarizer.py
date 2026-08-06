from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np

_pipeline = None


def _get_pipeline(hf_token: str):
    global _pipeline
    if _pipeline is None:
        from pyannote.audio import Pipeline
        _pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            token=hf_token,
        )
        try:
            import torch
            if torch.backends.mps.is_available():
                _pipeline.to(torch.device("mps"))
        except Exception:
            pass
    return _pipeline


@dataclass
class DiarizationResult:
    dominant_waveform: np.ndarray  # 主说话人的音频片段拼接
    dominant_speech_seconds: float
    num_speakers_detected: int
    dominant_speaker_ratio: float  # 主说话人占总时长比例


def extract_dominant_speaker(
    waveform: np.ndarray,
    sr: int,
    hf_token: str,
    min_segment_seconds: float = 0.3,
) -> Optional[DiarizationResult]:
    """
    运行说话人分离，提取占比最大的说话人的音频片段。
    失败时返回 None（调用方回退到 VAD 结果）。
    """
    try:
        import torch
        from pyannote.core import Segment

        pipeline = _get_pipeline(hf_token)

        # pyannote 需要 tensor 输入
        wav_tensor = torch.tensor(waveform).unsqueeze(0)  # (1, samples)
        audio_input = {"waveform": wav_tensor, "sample_rate": sr}

        output = pipeline(audio_input)
        # 新版 pyannote 返回 DiarizeOutput，需取 .speaker_diarization
        diarization = output.speaker_diarization if hasattr(output, 'speaker_diarization') else output

        # 统计每个说话人的总时长
        speaker_segments: dict[str, list[tuple[float, float]]] = {}
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            duration = turn.end - turn.start
            if duration < min_segment_seconds:
                continue
            speaker_segments.setdefault(speaker, []).append((turn.start, turn.end))

        if not speaker_segments:
            return None

        # 找出占比最大的说话人
        speaker_durations = {
            spk: sum(e - s for s, e in segs)
            for spk, segs in speaker_segments.items()
        }
        total_duration = sum(speaker_durations.values())
        dominant_speaker = max(speaker_durations, key=speaker_durations.get)
        dominant_duration = speaker_durations[dominant_speaker]
        dominant_ratio = dominant_duration / total_duration if total_duration > 0 else 1.0

        # 拼接主说话人的音频片段
        segments = speaker_segments[dominant_speaker]
        chunks = []
        for start, end in segments:
            s_idx = int(start * sr)
            e_idx = int(end * sr)
            if e_idx > len(waveform):
                e_idx = len(waveform)
            if e_idx > s_idx:
                chunks.append(waveform[s_idx:e_idx])

        if not chunks:
            return None

        dominant_waveform = np.concatenate(chunks).astype(np.float32)
        speech_seconds = len(dominant_waveform) / sr

        return DiarizationResult(
            dominant_waveform=dominant_waveform,
            dominant_speech_seconds=speech_seconds,
            num_speakers_detected=len(speaker_segments),
            dominant_speaker_ratio=round(dominant_ratio, 3),
        )

    except Exception:
        return None
