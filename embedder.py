from __future__ import annotations
from typing import List, Optional
import numpy as np

MIN_SAMPLES = int(1.5 * 16000)  # 1.5s at 16kHz
BATCH_SIZE = 8

_pyannote_model = None
_speechbrain_model = None


def _get_pyannote_model(hf_token: str):
    global _pyannote_model
    if _pyannote_model is None:
        from pyannote.audio import Model
        from pyannote.audio import Inference
        model = Model.from_pretrained("pyannote/embedding", token=hf_token)
        _pyannote_model = Inference(model, window="whole")
    return _pyannote_model


def _get_speechbrain_model():
    global _speechbrain_model
    if _speechbrain_model is None:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from speechbrain.inference.speaker import EncoderClassifier
            _speechbrain_model = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                run_opts={"device": "cpu"},
            )
    return _speechbrain_model


def _pad(waveform: np.ndarray) -> np.ndarray:
    if len(waveform) >= MIN_SAMPLES:
        return waveform
    repeats = (MIN_SAMPLES // len(waveform)) + 1
    return np.tile(waveform, repeats)[:MIN_SAMPLES]


def _extract_pyannote(waveforms: List[np.ndarray], hf_token: str) -> List[Optional[np.ndarray]]:
    import torch
    model = _get_pyannote_model(hf_token)
    results = []
    for wav in waveforms:
        try:
            wav = _pad(wav)
            tensor = {"waveform": torch.tensor(wav).unsqueeze(0), "sample_rate": 16000}
            emb = model(tensor)
            results.append(emb.astype(np.float32))
        except Exception:
            results.append(None)
    return results


def _extract_speechbrain(waveforms: List[np.ndarray]) -> List[Optional[np.ndarray]]:
    import torch
    model = _get_speechbrain_model()
    results: List[Optional[np.ndarray]] = [None] * len(waveforms)

    for batch_start in range(0, len(waveforms), BATCH_SIZE):
        batch = [_pad(w) for w in waveforms[batch_start: batch_start + BATCH_SIZE]]
        max_len = max(len(w) for w in batch)
        padded = np.zeros((len(batch), max_len), dtype=np.float32)
        lengths = np.zeros(len(batch), dtype=np.float32)
        for j, w in enumerate(batch):
            padded[j, : len(w)] = w
            lengths[j] = len(w) / max_len
        try:
            with torch.no_grad():
                embs = model.encode_batch(torch.tensor(padded), torch.tensor(lengths))
                embs = embs.squeeze(1).cpu().numpy()
            for j in range(len(batch)):
                results[batch_start + j] = embs[j].astype(np.float32)
        except Exception:
            pass

    return results


def extract_embeddings(
    waveforms: List[np.ndarray],
    hf_token: Optional[str] = None,
) -> List[Optional[np.ndarray]]:
    """
    Extract speaker embeddings.
    Uses pyannote/embedding (high accuracy) when hf_token is provided,
    falls back to speechbrain ECAPA-TDNN otherwise.
    """
    if hf_token:
        try:
            print("  使用 pyannote/embedding 高精度模型…")
            return _extract_pyannote(waveforms, hf_token)
        except Exception as e:
            print(f"  pyannote/embedding 加载失败（{e}），回退至 ECAPA-TDNN…")

    return _extract_speechbrain(waveforms)
