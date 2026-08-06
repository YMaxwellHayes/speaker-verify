import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from scorer import cosine_similarity, confidence_score, build_centroid, score_all


def make_emb(seed=0, dim=192):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_cosine_same():
    v = make_emb(0)
    assert cosine_similarity(v, v) == pytest.approx(1.0, abs=1e-5)


def test_cosine_orthogonal():
    a = np.zeros(192, dtype=np.float32); a[0] = 1.0
    b = np.zeros(192, dtype=np.float32); b[1] = 1.0
    assert cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-5)


def test_confidence_above_threshold():
    assert confidence_score(0.9, 0.75) > 80


def test_confidence_below_threshold():
    assert confidence_score(0.5, 0.75) < 40


def test_centroid_no_trim_small():
    embs = [make_emb(i) for i in range(3)]
    centroid, n_trimmed = build_centroid(embs)
    assert centroid.shape == (192,)
    assert n_trimmed == 0


def test_score_all_consistent():
    base = make_emb(0)
    # 5 similar embeddings (add small noise)
    embedding_map = {}
    rng = np.random.default_rng(42)
    for i in range(5):
        noise = rng.standard_normal(192).astype(np.float32) * 0.05
        v = base + noise
        v /= np.linalg.norm(v)
        embedding_map[f"file_{i}.wav"] = {"embedding": v, "is_low_confidence": False, "flags": []}
    result = score_all(embedding_map, threshold=0.75)
    anomalies = [s for s in result.scores if s.is_anomaly]
    assert len(anomalies) == 0


def test_score_all_detects_outlier():
    base = make_emb(0)
    embedding_map = {}
    rng = np.random.default_rng(42)
    for i in range(9):
        noise = rng.standard_normal(192).astype(np.float32) * 0.05
        v = base + noise; v /= np.linalg.norm(v)
        embedding_map[f"file_{i}.wav"] = {"embedding": v, "is_low_confidence": False, "flags": []}
    # outlier: completely different direction
    outlier = make_emb(99)
    embedding_map["outlier.wav"] = {"embedding": outlier, "is_low_confidence": False, "flags": []}
    result = score_all(embedding_map, threshold=0.75)
    anomalies = [s for s in result.scores if s.is_anomaly]
    assert any(s.path == "outlier.wav" for s in anomalies)


def test_score_all_no_usable():
    embedding_map = {
        "a.wav": {"embedding": None, "is_low_confidence": False, "flags": ["silent"]},
    }
    result = score_all(embedding_map, threshold=0.75)
    assert result.n_embeddings_used == 0
