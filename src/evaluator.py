from itertools import combinations

import numpy as np


def pair_scores(embeddings: dict[str, list[np.ndarray]]):
    """All genuine (same person) and impostor (different person) cosine scores."""
    genuine, impostor = [], []
    ids = list(embeddings)
    for pid in ids:
        for a, b in combinations(embeddings[pid], 2):
            genuine.append(float(np.dot(a, b)))
    for p1, p2 in combinations(ids, 2):
        for a in embeddings[p1]:
            for b in embeddings[p2]:
                impostor.append(float(np.dot(a, b)))
    return np.array(genuine, dtype=np.float64), np.array(impostor, dtype=np.float64)


def _rates(genuine, impostor, thr):
    far = float(np.mean(impostor >= thr)) if len(impostor) else 0.0
    tar = float(np.mean(genuine >= thr)) if len(genuine) else 0.0
    return far, 1.0 - tar  # FAR, FRR


def metrics_table(genuine, impostor, thresholds=None):
    if thresholds is None:
        thresholds = np.round(np.arange(0.00, 1.001, 0.01), 2)
    rows = []
    for t in thresholds:
        far, frr = _rates(genuine, impostor, float(t))
        rows.append({"threshold": float(t), "FAR": far, "FRR": frr, "TAR": 1.0 - frr})
    return rows


def eer(genuine, impostor):
    rows = metrics_table(genuine, impostor)
    best = min(rows, key=lambda r: abs(r["FAR"] - r["FRR"]))
    return (best["FAR"] + best["FRR"]) / 2, best["threshold"]


def tar_at_far(genuine, impostor, target_far: float = 0.001):
    """Primary metric: TAR at FAR=0.001. Falls back to strictest threshold if unreachable."""
    rows = [r for r in metrics_table(genuine, impostor) if r["FAR"] <= target_far]
    if not rows:
        return 0.0
    return max(r["TAR"] for r in rows)


def apcer_bpcer(spoof_scores, labels_are_spoof, threshold: float = 0.5):
    """spoof_score >= threshold counts as rejected (predicted spoof)."""
    s = np.asarray(spoof_scores, dtype=np.float64)
    spoof = np.asarray(labels_are_spoof, dtype=bool)
    if not len(s):
        return 0.0, 0.0
    apcer = float(np.mean(s[spoof] < threshold)) if spoof.any() else 0.0       # spoof accepted as live
    bpcer = float(np.mean(s[~spoof] >= threshold)) if (~spoof).any() else 0.0  # bona fide rejected
    return apcer, bpcer


def timing_stats(ms):
    a = np.asarray(ms, dtype=np.float64)
    if not len(a):
        return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    return {"p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)),
            "mean_ms": float(a.mean())}
