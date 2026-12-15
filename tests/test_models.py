from __future__ import annotations

import math

from hand_cricket_engine import Config, PlayerProfile
from src.evaluation.evaluator import evaluate_prequential
from src.evaluation.metrics import multiclass_calibration_metrics, rolling_mean
from src.models.statistical import EngineSubmodelPredictor, build_statistical_baselines
from src.simulation.opponents import AlternatingOpponent, BiasedOpponent
from src.simulation.simulator import simulate_sequence


def test_all_baselines_output_valid_probabilities() -> None:
    cfg = Config(legal_numbers=tuple(range(1, 11)))
    opp = BiasedOpponent(favoured_numbers=(2, 5, 9), favoured_mass=0.75, seed=42)
    sim = simulate_sequence(opp, num_steps=40, seed=42)

    for pred in build_statistical_baselines(cfg):
        res = evaluate_prequential(pred, sim)
        assert res.num_steps == 40
        for probs in res.predicted_probs:
            assert len(probs) == 10
            assert all(0.0 <= p <= 1.0 for p in probs)
            assert math.isclose(sum(probs), 1.0, rel_tol=1e-6)


def test_markov1_beats_freq_on_alternating_opponent() -> None:
    cfg = Config(legal_numbers=tuple(range(1, 11)))
    opp = AlternatingOpponent(pair=(4, 9), follow_prob=0.95, seed=7)
    sim = simulate_sequence(opp, num_steps=150, seed=7)

    freq_res = evaluate_prequential(EngineSubmodelPredictor("freq", cfg), sim)
    m1_res = evaluate_prequential(EngineSubmodelPredictor("markov1", cfg), sim)

    assert m1_res.mean_log_loss < freq_res.mean_log_loss
    assert m1_res.mean_brier_score < freq_res.mean_brier_score


def test_prequential_no_future_leakage() -> None:
    cfg = Config(legal_numbers=tuple(range(1, 11)))
    opp = BiasedOpponent(favoured_numbers=(3, 7), favoured_mass=0.80, seed=99)
    sim_short = simulate_sequence(opp, num_steps=20, seed=99)
    sim_long = simulate_sequence(opp, num_steps=100, seed=99)

    pred_a = EngineSubmodelPredictor("ensemble", cfg)
    pred_b = EngineSubmodelPredictor("ensemble", cfg)

    res_short = evaluate_prequential(pred_a, sim_short)
    res_long = evaluate_prequential(pred_b, sim_long)

    assert res_short.predicted_probs == res_long.predicted_probs[:20]
    assert res_short.step_log_losses == res_long.step_log_losses[:20]


def test_difficulty_subset_reports_active_leading_model() -> None:
    cfg = Config(legal_numbers=tuple(range(1, 11)))
    prof = PlayerProfile("test_diff", cfg)
    # Give delta_reaction artificially high weight while keeping hard models lower
    prof.weights = {name: 0.01 for name in prof.names}
    prof.weights["delta_reaction"] = 0.91

    hard_active = {"freq", "recency", "markov1", "markov2"}
    out = prof.predict(context={"role": "bat"}, difficulty="hard")
    assert out["leading_model"] in hard_active
    assert set(out["model_weights"].keys()).issubset(hard_active)


def test_multiclass_calibration_and_rolling_mean() -> None:
    probs = [[0.7, 0.3, 0.0], [0.2, 0.8, 0.0], [0.1, 0.1, 0.8]]
    ys = [0, 1, 2]
    cw = multiclass_calibration_metrics(probs, ys, num_bins=5)
    assert 0.0 <= cw["classwise_ece"] <= 1.0
    assert len(cw["per_class_ece"]) == 3

    rm = rolling_mean([1.0, 2.0, 3.0, 4.0], window=2)
    assert rm == [1.0, 1.5, 2.5, 3.5]