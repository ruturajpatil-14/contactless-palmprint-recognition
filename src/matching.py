"""Compare biometric vectors and estimate threshold-dependent error rates."""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

METRICS = ("cosine", "euclidean")


def unit_vector(values):
    """Normalize a finite, nonzero one-dimensional embedding to unit length."""
    vector = np.asarray(values, dtype=np.float32)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError("Expected a finite one-dimensional embedding.")
    length = np.linalg.norm(vector)
    if np.isfinite(length) and length > 0:
        return vector / length
    precise = vector.astype(np.float64)
    length = np.linalg.norm(precise)
    if length == 0:
        raise ValueError("Embedding has no usable magnitude.")
    return (precise / length).astype(np.float32)


def compare(probe, template, metric="cosine") -> float:
    """Return cosine similarity or Euclidean distance between normalized embeddings."""
    probe = unit_vector(probe)
    template = unit_vector(template)
    if probe.shape != template.shape:
        raise ValueError("Embedding dimensions differ.")
    if metric == "cosine":
        return float(np.clip(probe @ template, -1.0, 1.0))
    if metric == "euclidean":
        return float(np.linalg.norm(probe - template))
    raise ValueError(f"Unsupported matching metric: {metric}")


def accepts(score, threshold, metric="cosine"):
    """Return whether the score satisfies the inclusive decision rule."""
    if not np.isfinite(score) or not np.isfinite(threshold) or metric not in METRICS:
        raise ValueError("A valid metric, finite score and finite threshold are required.")
    return score >= threshold if metric == "cosine" else score <= threshold


def error_rates(genuine, impostor, threshold, metric):
    """Compute FAR, FRR and TAR at a fixed threshold."""
    genuine, impostor = checked_scores(genuine, impostor, metric)
    if not np.isfinite(threshold):
        raise ValueError("Expected a finite decision threshold.")
    if metric == "cosine":
        genuine_accept = genuine >= threshold
        impostor_accept = impostor >= threshold
    else:
        genuine_accept = genuine <= threshold
        impostor_accept = impostor <= threshold
    tar = float(genuine_accept.mean())
    return {"far": float(impostor_accept.mean()), "frr": 1.0 - tar, "tar": tar}


def checked_scores(genuine, impostor, metric):
    """Check score inputs before calibration or evaluation."""
    if metric not in METRICS:
        raise ValueError(f"Unsupported matching metric: {metric}")
    genuine, impostor = np.asarray(genuine), np.asarray(impostor)
    for scores in (genuine, impostor):
        if scores.ndim != 1 or scores.size == 0 or not np.isfinite(scores).all():
            raise ValueError("Both genuine and impostor score arrays must be finite and nonempty.")
    return genuine, impostor


def verification_curve(genuine, impostor, metric):
    """Return the ROC coordinates and thresholds in their original score units."""
    genuine, impostor = checked_scores(genuine, impostor, metric)
    labels = np.repeat([1, 0], [genuine.size, impostor.size])
    scores = np.concatenate([genuine, impostor]).astype(np.float64)
    sign = 1 if metric == "cosine" else -1
    far, tar, thresholds = roc_curve(labels, sign * scores, drop_intermediate=False)
    return far, tar, sign * thresholds, roc_auc_score(labels, sign * scores)


def calibrate(genuine, impostor, metric):
    """Select the observed validation threshold nearest the FAR/FRR crossing."""
    far, tar, thresholds, _ = verification_curve(genuine, impostor, metric)
    frr = 1.0 - tar
    finite = np.flatnonzero(np.isfinite(thresholds))
    order = np.lexsort(((far + frr)[finite], np.abs(far - frr)[finite]))
    return float(thresholds[finite[order[0]]])


def equal_error_rate(far, tar) -> float:
    """Interpolate the crossing of empirical FAR and FRR on a ROC curve."""
    frr = 1.0 - tar
    difference = far - frr
    high = int(np.flatnonzero(difference >= 0)[0])
    if high == 0 or difference[high] == 0:
        return float(far[high])
    low = high - 1
    weight = -difference[low] / (difference[high] - difference[low])
    return float(far[low] + weight * (far[high] - far[low]))
