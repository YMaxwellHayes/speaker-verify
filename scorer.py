from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

DEFAULT_THRESHOLD = 0.75
LOW_CONF_THRESHOLD = 0.70
DBSCAN_EPS = 0.18
DBSCAN_MIN_SAMPLES = 2
PLDA_K = 20.0  # sigmoid steepness


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def confidence_score(sim: float, threshold: float) -> float:
    """Map cosine similarity to 0–100 confidence using calibrated sigmoid."""
    return round(sigmoid(PLDA_K * (sim - threshold)) * 100, 1)


def build_centroid(embeddings: List[np.ndarray]) -> tuple[np.ndarray, int]:
    """
    Robust centroid: compute mean, remove embeddings >2σ from centroid (one pass),
    recompute. Returns (centroid, n_trimmed).
    """
    mat = np.stack(embeddings)
    centroid = mat.mean(axis=0)
    if len(embeddings) < 5:
        return centroid, 0

    sims = np.array([cosine_similarity(e, centroid) for e in embeddings])
    mean_sim = sims.mean()
    std_sim = sims.std()
    keep = sims >= (mean_sim - 2 * std_sim)
    n_trimmed = int((~keep).sum())
    if keep.sum() == 0:
        return centroid, 0
    centroid = mat[keep].mean(axis=0)
    return centroid, n_trimmed


@dataclass
class FileScore:
    path: str
    similarity: Optional[float]
    confidence_score: Optional[float]
    dbscan_label: Optional[int]
    is_anomaly: Optional[bool]
    verdict: str
    flags: List[str] = field(default_factory=list)


@dataclass
class ScoringResult:
    centroid: Optional[np.ndarray]
    n_embeddings_used: int
    n_trimmed: int
    mean_sim: float
    std_sim: float
    min_sim: float
    max_sim: float
    scores: List[FileScore]


def score_all(
    embedding_map: dict,  # path -> {"embedding": ndarray|None, "status": str, "is_low_confidence": bool}
    threshold: float = DEFAULT_THRESHOLD,
) -> ScoringResult:
    from sklearn.cluster import DBSCAN
    from sklearn.metrics.pairwise import cosine_distances

    usable = {p: v for p, v in embedding_map.items() if v["embedding"] is not None}

    if len(usable) == 0:
        return ScoringResult(None, 0, 0, 0.0, 0.0, 0.0, 0.0, [
            FileScore(
                path=p,
                similarity=None,
                confidence_score=None,
                dbscan_label=None,
                is_anomaly=None,
                verdict="无法判定",
                flags=v["flags"],
            )
            for p, v in embedding_map.items()
        ])

    embeddings_list = list(usable.values())
    paths_list = list(usable.keys())
    emb_arrays = [v["embedding"] for v in embeddings_list]

    centroid, n_trimmed = build_centroid(emb_arrays)

    # cosine similarities to centroid
    sims = np.array([cosine_similarity(e, centroid) for e in emb_arrays])

    # DBSCAN on full embedding matrix
    if len(emb_arrays) >= 2:
        dist_matrix = cosine_distances(np.stack(emb_arrays))
        labels = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES, metric="precomputed").fit_predict(dist_matrix)
    else:
        labels = np.array([0] * len(emb_arrays))

    # build per-file scores for usable files
    file_scores: dict[str, FileScore] = {}
    for i, (path, meta) in enumerate(zip(paths_list, embeddings_list)):
        sim = float(sims[i])
        low_conf = meta.get("is_low_confidence", False)
        thr = LOW_CONF_THRESHOLD if low_conf else threshold
        db_label = int(labels[i])
        conf = confidence_score(sim, thr)

        flags = list(meta.get("flags", []))
        is_anomaly = False
        if sim < thr:
            flags.append("below_threshold")
            if db_label == -1:
                flags.append("dbscan_outlier")
                is_anomaly = True
            else:
                flags.append("borderline")
                is_anomaly = True  # below threshold is sufficient

        verdict = "同一人" if not is_anomaly else "不同人"
        if low_conf:
            verdict += "（低置信度）"

        file_scores[path] = FileScore(
            path=path,
            similarity=round(sim, 4),
            confidence_score=conf,
            dbscan_label=db_label,
            is_anomaly=is_anomaly,
            verdict=verdict,
            flags=flags,
        )

    # non-usable files
    all_scores: List[FileScore] = []
    for path, meta in embedding_map.items():
        if path in file_scores:
            all_scores.append(file_scores[path])
        else:
            all_scores.append(FileScore(
                path=path,
                similarity=None,
                confidence_score=None,
                dbscan_label=None,
                is_anomaly=None,
                verdict="跳过",
                flags=meta.get("flags", []),
            ))

    valid_sims = sims if len(sims) > 0 else np.array([0.0])
    return ScoringResult(
        centroid=centroid,
        n_embeddings_used=len(emb_arrays),
        n_trimmed=n_trimmed,
        mean_sim=round(float(valid_sims.mean()), 4),
        std_sim=round(float(valid_sims.std()), 4),
        min_sim=round(float(valid_sims.min()), 4),
        max_sim=round(float(valid_sims.max()), 4),
        scores=all_scores,
    )
