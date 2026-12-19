from __future__ import annotations

import math

import pytest

from hand_cricket_engine import Config
from src.adaptation.calibration import TemperatureScaler
from src.adaptation.changepoint import PageHinkleyDetector
from src.evaluation.evaluator import evaluate_predictors_on_sequence
from src.models.ensemble import (
    AdaptiveEnsemblePredictor,
    CalibratedAdaptivePredictor,
    build_adaptive_ensemble_components,
)
from src.simulation.opponents import build_default_opponents
from src.simulation.simulator import simulate_sequence


def test_stable_data_does_not_trigger_false_alarms() -> None:
    detector = PageHinkleyDetector(delta=0.05, threshold=3.5, min_instances=15)
    # Mild stationary noise around 0.80
    values = [0.78 + (0.04 if i % 2 == 0 else -0.04) for i in range(150)]
    for idx, val in enumerate(values):
        assert not detector.update(val, step_index=idx)
    assert detector.detection_events == []


def test_single_outlier_does_not_immediately_trigger_detection() -> None:
    detector = PageHinkleyDetector(delta=0.05, threshold=3.5, min_instances=10)
    for idx in range(25):
        assert not detector.update(0.5, step_index=idx)

    # Single extreme spike (e.g., loss = 3.5) should not immediately exceed threshold=3.5
    assert not detector.update(3.5, step_index=25)
    # Returning to normal baseline does not trigger
    for idx in range(26, 40):
        assert not detector.update(0.5, step_index=idx)
    assert detector.detection_events == []


def test_sustained_shift_triggers_detection_at_expected_index() -> None:
    detector = PageHinkleyDetector(delta=0.05, threshold=3.0, min_instances=10)
    for idx in range(40):
        assert not detector.update(0.4, step_index=idx)

    # Sustained shift from 0.4 -> 1.6 starting at index 40
    triggered_at = None
    for idx in range(40, 70):
        if detector.update(1.6, step_index=idx):
            triggered_at = idx
            break

    assert triggered_at is not None
    assert 40 <= triggered_at < 55
    assert detector.detection_events[0] == triggered_at


def test_detector_reset_clears_state() -> None:
    detector = PageHinkleyDetector(delta=0.05, threshold=2.0, min_instances=5)
    for idx in range(10):
        detector.update(0.3, step_index=idx)
    for idx in range(10, 25):
        detector.update(1.8, step_index=idx)
    assert len(detector.detection_events) >= 1

    detector.reset()
    assert detector.total_observations == 0
    assert detector.segment_observations == 0
    assert detector.running_mean == 0.0
    assert detector.cumulative_sum == 0.0
    assert detector.min_cumulative_sum == 0.0
    assert not detector.change_detected
    assert detector.detection_events == []


def test_full_calibrated_adaptive_pipeline_on_switching_opponent() -> None:
    cfg = Config(legal_numbers=tuple(range(1, 11)))
    opponents = build_default_opponents(seed=52)
    sim = simulate_sequence(
        opponent=opponents["switching"],
        num_steps=150,
        seed=52,
        session_id="test_p3_pipeline",
    )

    comps = build_adaptive_ensemble_components(gru_model=None, config=cfg)
    ens = AdaptiveEnsemblePredictor(comps, eta=0.35, decay=0.95, min_weight=0.01, config=cfg)
    scaler = TemperatureScaler(temperature=1.25)
    detector = PageHinkleyDetector(delta=0.05, threshold=2.5, min_instances=15)

    pipeline = CalibratedAdaptivePredictor(
        ensemble=ens,
        scaler=scaler,
        detector=detector,
        loss_discount=0.25,
        lr_multiplier=2.0,
        boost_steps=10,
        config=cfg,
        display_name="full_pipeline",
    )

    eval_map = evaluate_predictors_on_sequence([pipeline], sim)
    res = eval_map["full_pipeline"]

    assert res.num_steps == 150
    assert math.isfinite(res.mean_log_loss)
    assert len(pipeline.weight_history) == 151
    for p_vec in res.predicted_probs:
        assert len(p_vec) == 10
        assert math.isclose(sum(p_vec), 1.0, rel_tol=1e-9)

    # Confirm reset restores clean initial state
    pipeline.reset()
    assert pipeline.step_count == 0
    assert pipeline.detection_events == []
    assert pipeline.weights == pytest.approx([0.25, 0.25, 0.25, 0.25], abs=1e-12)