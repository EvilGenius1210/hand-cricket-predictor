from __future__ import annotations

import math

import pytest

from src.adaptation.calibration import (
    CalibratedPredictor,
    TemperatureScaler,
    apply_temperature_scaling,
)
from src.models.statistical import build_statistical_baselines


def _mean_nll(probs_list: list[list[float]], targets: list[int]) -> float:
    return sum(-math.log(max(p[y], 1e-12)) for p, y in zip(probs_list, targets)) / len(targets)


def test_temperature_one_leaves_probabilities_unchanged() -> None:
    probs = [0.40, 0.20, 0.10, 0.05, 0.05, 0.05, 0.05, 0.04, 0.03, 0.03]
    out = apply_temperature_scaling(probs, temperature=1.0)
    assert out == pytest.approx(probs, abs=1e-12)
    assert math.isclose(sum(out), 1.0, rel_tol=1e-12)


def test_higher_temperature_softens_and_lower_temperature_sharpens() -> None:
    probs = [0.55, 0.15, 0.10, 0.05, 0.05, 0.03, 0.03, 0.02, 0.01, 0.01]

    softened = apply_temperature_scaling(probs, temperature=2.5)
    sharpened = apply_temperature_scaling(probs, temperature=0.5)

    assert math.isclose(sum(softened), 1.0, rel_tol=1e-12)
    assert math.isclose(sum(sharpened), 1.0, rel_tol=1e-12)

    assert max(softened) < max(probs)
    assert min(softened) > min(probs)

    assert max(sharpened) > max(probs)
    assert min(sharpened) < min(probs)


def test_temperature_scaling_preserves_argmax_ordering() -> None:
    probs = [0.05, 0.31, 0.12, 0.08, 0.19, 0.04, 0.07, 0.03, 0.06, 0.05]
    orig_argmax = max(range(10), key=lambda i: probs[i])

    for temp in (0.2, 0.7, 1.0, 1.5, 4.0):
        cal = apply_temperature_scaling(probs, temperature=temp)
        cal_argmax = max(range(10), key=lambda i: cal[i])
        assert cal_argmax == orig_argmax


def test_invalid_temperatures_and_probability_vectors_rejected() -> None:
    valid_probs = [0.1] * 10

    for bad_t in (0.0, -1.0, float("nan"), float("inf"), True, "1.5"):  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            apply_temperature_scaling(valid_probs, temperature=bad_t)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            TemperatureScaler(temperature=bad_t)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        apply_temperature_scaling([0.5, 0.5, 0.1], temperature=1.2)
    with pytest.raises(ValueError):
        apply_temperature_scaling([-0.1, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2], temperature=1.2)
    with pytest.raises(ValueError):
        apply_temperature_scaling([float("nan")] + [0.1] * 9, temperature=1.2)


def test_temperature_scaler_fit_reduces_validation_nll_on_overconfident_predictions() -> None:
    overconfident_p = [0.90] + [0.10 / 9.0] * 9
    val_probs = [overconfident_p[:] for _ in range(100)]
    val_targets = [0 if i < 50 else ((i % 9) + 1) for i in range(100)]

    nll_before = _mean_nll(val_probs, val_targets)
    scaler = TemperatureScaler()
    fitted_t = scaler.fit(val_probs, val_targets)

    assert scaler.is_fitted
    assert fitted_t > 1.0
    cal_probs = scaler.calibrate_batch(val_probs)
    nll_after = _mean_nll(cal_probs, val_targets)
    assert nll_after < nll_before


def test_calibrated_predictor_wrapper_delegates_predict_update_reset() -> None:
    baselines = {p.name: p for p in build_statistical_baselines()}
    base = baselines["freq"]
    scaler = TemperatureScaler(temperature=1.8)
    wrapped = CalibratedPredictor(base, scaler, display_name="freq_cal")

    p0 = wrapped.predict()
    assert math.isclose(sum(p0), 1.0, rel_tol=1e-12)

    wrapped.update(observed_move=4, my_move=2)
    p1 = wrapped.predict()
    assert max(p1) < max(base.predict())
    assert max(range(10), key=lambda i: p1[i]) == 3

    wrapped.reset()
    assert wrapped.predict() == pytest.approx(p0, abs=1e-12)