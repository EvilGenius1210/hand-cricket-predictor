from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import pytest

from hand_cricket_engine import Config
from src.models.ensemble import AdaptiveEnsemblePredictor, build_adaptive_ensemble_components
from src.models.statistical import BasePredictor, build_statistical_baselines


class _FixedDistPredictor(BasePredictor):
    """Deterministic stub predictor for testing exact weight updates and zero-leakage."""

    def __init__(self, probs: List[float], name: str, config: Optional[Config] = None) -> None:
        super().__init__(config=config)
        self._probs = probs[:]
        self.name = name
        self.update_calls: int = 0

    def predict(self, context: Optional[Dict[str, Any]] = None) -> List[float]:
        return self._probs[:]

    def update(
        self,
        observed_move: int,
        context: Optional[Dict[str, Any]] = None,
        my_move: Optional[int] = None,
    ) -> None:
        self.update_calls += 1

    def reset(self) -> None:
        self.update_calls = 0


class _ShiftAwareStub(BasePredictor):
    """Predicts class 0 for first `switch_at` updates, then shifts to class 1."""

    def __init__(self, switch_at: int, first_class: int, second_class: int, name: str) -> None:
        super().__init__()
        self.switch_at = switch_at
        self.first_class = first_class
        self.second_class = second_class
        self.name = name
        self.step = 0

    def predict(self, context: Optional[Dict[str, Any]] = None) -> List[float]:
        target = self.first_class if self.step < self.switch_at else self.second_class
        probs = [0.01] * self.K
        probs[target] = 0.91
        return probs

    def update(
        self,
        observed_move: int,
        context: Optional[Dict[str, Any]] = None,
        my_move: Optional[int] = None,
    ) -> None:
        self.step += 1

    def reset(self) -> None:
        self.step = 0


def test_initial_weights_are_equal_and_predict_does_not_mutate_weights() -> None:
    comps = build_adaptive_ensemble_components()
    ens = AdaptiveEnsemblePredictor(comps, eta=0.3, decay=0.95)

    assert len(ens.weights) == 4
    assert ens.weights == pytest.approx([0.25, 0.25, 0.25, 0.25], abs=1e-12)

    probs = ens.predict()
    assert len(probs) == 10
    assert math.isclose(sum(probs), 1.0, rel_tol=1e-12)
    assert ens.weights == pytest.approx([0.25, 0.25, 0.25, 0.25], abs=1e-12)


def test_better_predictor_gains_weight_and_poor_predictor_loses_weight() -> None:
    good = _FixedDistPredictor([0.82] + [0.02] * 9, name="good")
    bad = _FixedDistPredictor([0.02] * 9 + [0.82], name="bad")
    ens = AdaptiveEnsemblePredictor([good, bad], eta=0.5, decay=1.0, min_weight=0.01)

    for _ in range(10):
        p = ens.predict()
        assert math.isclose(sum(p), 1.0, rel_tol=1e-12)
        ens.update(observed_move=1)  # index 0

    w_good, w_bad = ens.weights
    assert math.isclose(w_good + w_bad, 1.0, rel_tol=1e-12)
    assert w_good > 0.90
    assert w_bad >= 0.01
    assert w_bad < 0.10


def test_recency_aware_decay_allows_recent_performance_to_outweigh_old_history() -> None:
    # Expert A is right for the first 30 steps (move=1), then wrong for the next 30 steps (move=2)
    expert_a = _FixedDistPredictor([0.82] + [0.02] * 9, name="expert_a")
    expert_b = _FixedDistPredictor([0.02, 0.82] + [0.02] * 8, name="expert_b")

    ens_recency = AdaptiveEnsemblePredictor([expert_a, expert_b], eta=0.4, decay=0.85, min_weight=0.01)
    ens_undiscounted = AdaptiveEnsemblePredictor([expert_a, expert_b], eta=0.4, decay=1.0, min_weight=0.01)

    for _ in range(30):
        ens_recency.predict()
        ens_recency.update(observed_move=1)
        ens_undiscounted.predict()
        ens_undiscounted.update(observed_move=1)

    assert ens_recency.weights[0] > 0.85

    for _ in range(20):
        ens_recency.predict()
        ens_recency.update(observed_move=2)
        ens_undiscounted.predict()
        ens_undiscounted.update(observed_move=2)

    # Recency-aware ensemble flips trust to Expert B much faster than undiscounted Hedge
    assert ens_recency.weights[1] > 0.85
    assert ens_recency.weights[1] > ens_undiscounted.weights[1]


def test_reset_restores_initial_state() -> None:
    stat_map = {p.name: p for p in build_statistical_baselines()}
    ens = AdaptiveEnsemblePredictor([stat_map["freq"], stat_map["markov1"]], eta=0.4, decay=0.9)

    p_init = ens.predict()
    for mv in (1, 1, 1, 2, 2):
        ens.predict()
        ens.update(observed_move=mv, my_move=3)

    assert ens.weights != pytest.approx([0.5, 0.5], abs=1e-6)
    ens.reset()
    assert ens.weights == pytest.approx([0.5, 0.5], abs=1e-12)
    assert len(ens.weight_history) == 1
    assert ens.predict() == pytest.approx(p_init, abs=1e-12)


def test_no_observation_used_before_prediction_is_scored() -> None:
    # Step 0: both experts predict opposite moves; true move=1 happens at step 0.
    # Prediction at step 0 must use equal [0.5, 0.5] weights before seeing move=1.
    e1 = _FixedDistPredictor([0.82] + [0.02] * 9, name="e1")
    e2 = _FixedDistPredictor([0.02, 0.82] + [0.02] * 8, name="e2")
    ens = AdaptiveEnsemblePredictor([e1, e2], eta=0.5, decay=0.95, min_weight=0.01)

    p0 = ens.predict()
    assert p0[0] == pytest.approx(0.5 * 0.82 + 0.5 * 0.02, abs=1e-12)
    assert p0[1] == pytest.approx(0.5 * 0.02 + 0.5 * 0.82, abs=1e-12)
    assert e1.update_calls == 0

    ens.update(observed_move=1)
    assert e1.update_calls == 1
    assert ens.weights[0] > 0.5