from __future__ import annotations

import math
import pytest

from src.evaluation.metrics import (
    accuracy_step,
    brier_score_step,
    log_loss_step,
    multiclass_calibration_metrics,
    reliability_bins,
    validate_prob_vector,
)


def test_validate_prob_vector_accepts_valid() -> None:
    vec = validate_prob_vector([0.2, 0.3, 0.5], expected_len=3)
    assert math.isclose(sum(vec), 1.0)


def test_validate_prob_vector_rejects_invalid() -> None:
    with pytest.raises(ValueError):
        validate_prob_vector([])
    with pytest.raises(ValueError):
        validate_prob_vector([0.5, 0.5], expected_len=3)
    with pytest.raises(ValueError):
        validate_prob_vector([-1e-6, 0.500001, 0.5])
    with pytest.raises(ValueError):
        validate_prob_vector([1.000001, 0.0, 0.0])
    with pytest.raises(ValueError):
        validate_prob_vector([float("nan"), 0.5, 0.5])
    with pytest.raises(ValueError):
        validate_prob_vector([0.2, 0.2, 0.2])


def test_step_metrics_reject_bool_or_out_of_range_index() -> None:
    probs = [0.2, 0.3, 0.5]
    with pytest.raises(ValueError):
        log_loss_step(probs, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        brier_score_step(probs, -1)
    with pytest.raises(ValueError):
        accuracy_step(probs, 3)


def test_calibration_rejects_mismatched_lengths() -> None:
    probs = [[0.7, 0.3], [0.4, 0.6]]
    ys = [0]
    with pytest.raises(ValueError):
        reliability_bins(probs, ys)
    with pytest.raises(ValueError):
        multiclass_calibration_metrics(probs, ys)


def test_uniform_accuracy_is_point_one() -> None:
    probs = [0.1] * 10
    assert math.isclose(accuracy_step(probs, 0), 0.1)


def test_tied_maximum_accuracy() -> None:
    probs = [0.5, 0.5, 0.0]
    assert math.isclose(accuracy_step(probs, 0), 0.5)
    assert math.isclose(accuracy_step(probs, 1), 0.5)
    assert math.isclose(accuracy_step(probs, 2), 0.0)


def test_unique_maximum_accuracy() -> None:
    probs = [0.8, 0.1, 0.1]
    assert accuracy_step(probs, 0) == 1.0
    assert accuracy_step(probs, 1) == 0.0