from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence


def validate_prob_vector(
    probs: Sequence[float],
    expected_len: int | None = None,
    tol: float = 1e-5,
) -> List[float]:
    """Validate that `probs` is a finite probability vector strictly within [0, 1] summing to 1."""
    vec = [float(p) for p in probs]
    if not vec:
        raise ValueError("Probability vector must be non-empty.")
    if expected_len is not None and len(vec) != expected_len:
        raise ValueError(f"Expected {expected_len} probabilities, got {len(vec)}.")

    for i, p in enumerate(vec):
        if not math.isfinite(p):
            raise ValueError(f"Non-finite probability at index {i}: {p!r}")
        if p < 0.0 or p > 1.0:
            raise ValueError(f"Probability out of [0, 1] at index {i}: {p!r}")

    total = sum(vec)
    if abs(total - 1.0) > tol:
        raise ValueError(f"Probabilities sum to {total}, expected 1.0 within tol={tol}.")

    return vec


def _validate_true_index(true_index: int, num_classes: int) -> None:
    if isinstance(true_index, bool) or not isinstance(true_index, int):
        raise ValueError(f"true_index must be an int (not bool), got {true_index!r}.")
    if not (0 <= true_index < num_classes):
        raise ValueError(f"true_index={true_index} out of range for K={num_classes}.")


def _validate_predictions_and_labels(
    all_probs: Sequence[Sequence[float]],
    true_indices: Sequence[int],
) -> int:
    """Ensure prediction and label sequences match in length and class indices are valid."""
    if len(all_probs) != len(true_indices):
        raise ValueError(
            f"Length mismatch: got {len(all_probs)} predictions and {len(true_indices)} labels."
        )
    if not all_probs:
        return 0

    K = len(all_probs[0])
    for step_idx, (probs, y) in enumerate(zip(all_probs, true_indices)):
        validate_prob_vector(probs, expected_len=K)
        if isinstance(y, bool) or not isinstance(y, int) or not (0 <= y < K):
            raise ValueError(f"Invalid label index {y!r} at step {step_idx} for K={K}.")
    return K


def log_loss_step(probs: Sequence[float], true_index: int, eps: float = 1e-12) -> float:
    """Negative log-likelihood (nats) for a single categorical prediction."""
    vec = validate_prob_vector(probs)
    _validate_true_index(true_index, len(vec))
    p = max(vec[true_index], eps)
    return -math.log(p)


def brier_score_step(probs: Sequence[float], true_index: int) -> float:
    """Multiclass Brier score in [0, 2] for a single prediction."""
    vec = validate_prob_vector(probs)
    _validate_true_index(true_index, len(vec))
    total = 0.0
    for i, p in enumerate(vec):
        target = 1.0 if i == true_index else 0.0
        diff = p - target
        total += diff * diff
    return total


def accuracy_step(probs: Sequence[float], true_index: int) -> float:
    """
    Expected top-1 accuracy, splitting credit equally
    among classes tied for the highest probability.
    """
    vec = validate_prob_vector(probs)
    _validate_true_index(true_index, len(vec))

    max_prob = max(vec)
    tied_indices = [
        i for i, p in enumerate(vec)
        if math.isclose(p, max_prob, rel_tol=1e-9, abs_tol=1e-12)
    ]

    if true_index in tied_indices:
        return 1.0 / len(tied_indices)

    return 0.0


def rolling_mean(values: Sequence[float], window: int = 25) -> List[float]:
    """Compute trailing rolling average with window size `window`."""
    if window <= 0:
        raise ValueError("window must be a positive integer.")
    out: List[float] = []
    running = 0.0
    for i, v in enumerate(values):
        running += v
        if i >= window:
            running -= values[i - window]
            out.append(running / window)
        else:
            out.append(running / (i + 1))
    return out


def reliability_bins(
    all_probs: Sequence[Sequence[float]],
    true_indices: Sequence[int],
    num_bins: int = 10,
) -> Dict[str, List[float]]:
    """
    Compute top-label confidence bins, empirical accuracies, bin counts, and top-label ECE.
    Uses tie-aware expected top-1 accuracy for consistency with accuracy_step().
    """
    if num_bins <= 0:
        raise ValueError("num_bins must be positive.")
    _validate_predictions_and_labels(all_probs, true_indices)

    bin_counts = [0] * num_bins
    bin_conf_sum = [0.0] * num_bins
    bin_acc_sum = [0.0] * num_bins

    for probs, y in zip(all_probs, true_indices):
        conf = max(probs)
        correct = accuracy_step(probs, y)
        b = min(int(conf * num_bins), num_bins - 1)
        bin_counts[b] += 1
        bin_conf_sum[b] += conf
        bin_acc_sum[b] += correct

    n = len(true_indices)
    mean_conf: List[float] = []
    mean_acc: List[float] = []
    ece = 0.0

    for b in range(num_bins):
        cnt = bin_counts[b]
        if cnt > 0:
            c_avg = bin_conf_sum[b] / cnt
            a_avg = bin_acc_sum[b] / cnt
            mean_conf.append(c_avg)
            mean_acc.append(a_avg)
            if n > 0:
                ece += (cnt / n) * abs(a_avg - c_avg)
        else:
            mean_conf.append((b + 0.5) / num_bins)
            mean_acc.append(0.0)

    return {
        "bin_counts": bin_counts,
        "mean_confidence": mean_conf,
        "empirical_accuracy": mean_acc,
        "ece": [ece],
    }


def multiclass_calibration_metrics(
    all_probs: Sequence[Sequence[float]],
    true_indices: Sequence[int],
    num_bins: int = 10,
) -> Dict[str, Any]:
    """
    Class-wise calibration across all K outcomes (one-vs-rest per class, averaged across classes).
    Complements top-label ECE by checking probability calibration across all 10 numbers.
    """
    if num_bins <= 0:
        raise ValueError("num_bins must be positive.")
    K = _validate_predictions_and_labels(all_probs, true_indices)
    if K == 0:
        return {"classwise_ece": 0.0, "per_class_ece": []}

    n = len(true_indices)
    per_class_ece: List[float] = []

    for k in range(K):
        bin_counts = [0] * num_bins
        bin_prob_sum = [0.0] * num_bins
        bin_pos_sum = [0.0] * num_bins

        for probs, y in zip(all_probs, true_indices):
            pk = float(probs[k])
            target = 1.0 if y == k else 0.0
            b = min(int(pk * num_bins), num_bins - 1)
            bin_counts[b] += 1
            bin_prob_sum[b] += pk
            bin_pos_sum[b] += target

        ece_k = 0.0
        for b in range(num_bins):
            cnt = bin_counts[b]
            if cnt > 0:
                ece_k += (cnt / n) * abs((bin_pos_sum[b] / cnt) - (bin_prob_sum[b] / cnt))
        per_class_ece.append(ece_k)

    return {
        "classwise_ece": sum(per_class_ece) / K,
        "per_class_ece": per_class_ece,
    }