from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

from src.evaluation.metrics import (
    accuracy_step,
    brier_score_step,
    log_loss_step,
    multiclass_calibration_metrics,
    reliability_bins,
    rolling_mean,
    validate_prob_vector,
)
from src.models.statistical import BasePredictor
from src.simulation.simulator import SimulationResult


@dataclass
class PrequentialResult:
    """Stores per-step and aggregate prequential metrics for one (predictor, opponent, seed) run."""

    predictor_name: str
    opponent_name: str
    seed: int
    step_log_losses: List[float] = field(default_factory=list)
    step_brier_scores: List[float] = field(default_factory=list)
    step_accuracies: List[float] = field(default_factory=list)
    predicted_probs: List[List[float]] = field(default_factory=list)
    true_indices: List[int] = field(default_factory=list)

    @property
    def num_steps(self) -> int:
        return len(self.step_log_losses)

    @property
    def mean_log_loss(self) -> float:
        return sum(self.step_log_losses) / self.num_steps if self.num_steps else 0.0

    @property
    def mean_brier_score(self) -> float:
        return sum(self.step_brier_scores) / self.num_steps if self.num_steps else 0.0

    @property
    def mean_accuracy(self) -> float:
        return sum(self.step_accuracies) / self.num_steps if self.num_steps else 0.0

    def cumulative_mean_log_loss(self) -> List[float]:
        running = 0.0
        out: List[float] = []
        for idx, val in enumerate(self.step_log_losses, start=1):
            running += val
            out.append(running / idx)
        return out

    def rolling_log_loss(self, window: int = 25) -> List[float]:
        return rolling_mean(self.step_log_losses, window=window)

    def calibration_summary(self, num_bins: int = 10) -> Dict[str, Any]:
        top_rel = reliability_bins(self.predicted_probs, self.true_indices, num_bins=num_bins)
        cw_rel = multiclass_calibration_metrics(self.predicted_probs, self.true_indices, num_bins=num_bins)
        return {
            **top_rel,
            "top_label_ece": top_rel["ece"][0],
            "classwise_ece": cw_rel["classwise_ece"],
            "per_class_ece": cw_rel["per_class_ece"],
        }


def evaluate_prequential(
    predictor: BasePredictor,
    sim_result: SimulationResult,
) -> PrequentialResult:
    """
    Evaluate `predictor` strictly prequentially on `sim_result`:
    At each step t, predict using internal state BEFORE calling update(move_t).
    """
    predictor.reset()
    index_map = {n: i for i, n in enumerate(predictor.legal)}

    res = PrequentialResult(
        predictor_name=predictor.name,
        opponent_name=sim_result.opponent_name,
        seed=sim_result.seed,
    )

    for step_rec in sim_result.steps:
        raw_probs = predictor.predict(context=step_rec.context)
        probs = validate_prob_vector(raw_probs, expected_len=predictor.K)

        true_idx = index_map[step_rec.opp_move]
        res.step_log_losses.append(log_loss_step(probs, true_idx))
        res.step_brier_scores.append(brier_score_step(probs, true_idx))
        res.step_accuracies.append(accuracy_step(probs, true_idx))
        res.predicted_probs.append(probs)
        res.true_indices.append(true_idx)

        predictor.update(
            observed_move=step_rec.opp_move,
            context=step_rec.context,
            my_move=step_rec.my_move,
        )

    return res


def evaluate_predictors_on_sequence(
    predictors: Sequence[BasePredictor],
    sim_result: SimulationResult,
) -> Dict[str, PrequentialResult]:
    """Run identical-sequence prequential evaluation across multiple predictors."""
    return {p.name: evaluate_prequential(p, sim_result) for p in predictors}