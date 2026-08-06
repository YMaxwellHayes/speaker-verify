from __future__ import annotations
from dataclasses import dataclass
import numpy as np

MIN_SPEECH_SECONDS = 0.5
LOW_CONFIDENCE_SECONDS = 1.5
MERGE_GAP_SECONDS = 0.3  # merge speech segments closer than this
SILENCE_ENERGY_DBFS = -40.0
SILENCE_FRACTION = 0.85


@dataclass
class VadResult:
    speech_waveform: np.ndarray  # pure speech frames concatenated
    speech_seconds: float
    is_silent: bool
    is_too_short: bool
    is_low_confidence: bool


def _rms_dbfs(frame: np.ndarray) -> float:
    rms = np.sqrt(np.mean(frame ** 2))
    if rms == 0:
        return -120.0
    return 20 * np.log10(rms)


def run_vad(waveform: np.ndarray, sr: int) -> VadResult:
    """
    Try webrtcvad first; fall back to energy-based VAD if unavailable.
    """
    try:
        return _webrtc_vad(waveform, sr)
    except Exception:
        return _energy_vad(waveform, sr)


def _energy_vad(waveform: np.ndarray, sr: int) -> VadResult:
    frame_len = int(sr * 0.02)  # 20 ms
    frames = [waveform[i : i + frame_len] for i in range(0, len(waveform) - frame_len, frame_len)]
    if not frames:
        return VadResult(np.array([], dtype=np.float32), 0.0, True, True, False)

    is_speech = [_rms_dbfs(f) > SILENCE_ENERGY_DBFS for f in frames]
    silence_ratio = 1.0 - (sum(is_speech) / len(is_speech))

    if silence_ratio >= SILENCE_FRACTION:
        return VadResult(np.array([], dtype=np.float32), 0.0, True, True, False)

    # merge frames
    speech_frames = [frames[i] for i, s in enumerate(is_speech) if s]
    speech_waveform = np.concatenate(speech_frames).astype(np.float32)
    speech_seconds = len(speech_waveform) / sr

    return VadResult(
        speech_waveform=speech_waveform,
        speech_seconds=speech_seconds,
        is_silent=False,
        is_too_short=speech_seconds < MIN_SPEECH_SECONDS,
        is_low_confidence=speech_seconds < LOW_CONFIDENCE_SECONDS,
    )


def _webrtc_vad(waveform: np.ndarray, sr: int) -> VadResult:
    import webrtcvad

    vad = webrtcvad.Vad(2)  # aggressiveness 0-3
    # webrtcvad requires 8/16/32 kHz and 10/20/30 ms frames
    if sr not in (8000, 16000, 32000, 48000):
        return _energy_vad(waveform, sr)

    frame_ms = 20
    frame_len = int(sr * frame_ms / 1000)
    pcm = (waveform * 32768).astype(np.int16)

    frames_pcm = [pcm[i : i + frame_len] for i in range(0, len(pcm) - frame_len, frame_len)]
    frames_wav = [waveform[i : i + frame_len] for i in range(0, len(waveform) - frame_len, frame_len)]

    is_speech = []
    for f in frames_pcm:
        if len(f) < frame_len:
            break
        try:
            is_speech.append(vad.is_speech(f.tobytes(), sr))
        except Exception:
            is_speech.append(False)

    if not is_speech:
        return _energy_vad(waveform, sr)

    silence_ratio = 1.0 - (sum(is_speech) / len(is_speech))
    if silence_ratio >= SILENCE_FRACTION:
        return VadResult(np.array([], dtype=np.float32), 0.0, True, True, False)

    # merge segments with gap < MERGE_GAP_SECONDS
    gap_frames = int(MERGE_GAP_SECONDS * 1000 / frame_ms)
    merged: list[np.ndarray] = []
    in_seg = False
    seg_buf: list[np.ndarray] = []
    gap_count = 0

    for i, (speech, frame) in enumerate(zip(is_speech, frames_wav[: len(is_speech)])):
        if speech:
            in_seg = True
            gap_count = 0
            seg_buf.append(frame)
        elif in_seg:
            gap_count += 1
            seg_buf.append(frame)
            if gap_count > gap_frames:
                merged.append(np.concatenate(seg_buf[:-gap_count]))
                seg_buf = []
                in_seg = False
                gap_count = 0

    if seg_buf:
        merged.append(np.concatenate(seg_buf))

    if not merged:
        return VadResult(np.array([], dtype=np.float32), 0.0, True, True, False)

    speech_waveform = np.concatenate(merged).astype(np.float32)
    speech_seconds = len(speech_waveform) / sr

    return VadResult(
        speech_waveform=speech_waveform,
        speech_seconds=speech_seconds,
        is_silent=False,
        is_too_short=speech_seconds < MIN_SPEECH_SECONDS,
        is_low_confidence=speech_seconds < LOW_CONFIDENCE_SECONDS,
    )
