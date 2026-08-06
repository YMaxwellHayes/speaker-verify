import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from vad import run_vad, MIN_SPEECH_SECONDS, LOW_CONFIDENCE_SECONDS

SR = 16000


def sine(freq=200, duration=3.0, sr=SR, amp=0.5):
    t = np.linspace(0, duration, int(duration * sr), endpoint=False)
    return (np.sin(2 * np.pi * freq * t) * amp).astype(np.float32)


def silence(duration=3.0, sr=SR):
    return np.zeros(int(duration * sr), dtype=np.float32)


def test_silence_detected():
    result = run_vad(silence(3.0), SR)
    assert result.is_silent or result.is_too_short


def test_speech_detected():
    result = run_vad(sine(200, 4.0), SR)
    assert not result.is_silent
    assert result.speech_seconds > 0


def test_too_short():
    result = run_vad(sine(200, 0.3), SR)
    assert result.is_too_short


def test_low_confidence():
    result = run_vad(sine(200, 1.0), SR)
    # 1s speech: either too_short OR low_confidence depending on VAD
    assert result.is_too_short or result.is_low_confidence


def test_full_speech_not_short():
    result = run_vad(sine(200, 5.0), SR)
    assert not result.is_silent
    assert not result.is_too_short
