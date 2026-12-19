from __future__ import annotations

import csv
import os
import statistics
import time
from collections import defaultdict
from typing import Dict, List, Sequence

from hand_cricket_engine import Config
from src.evaluation.evaluator import PrequentialResult, evaluate_predictors_on_sequence
from src.evaluation.metrics import multiclass_calibration_metrics, reliability_bins
from src.models.gru_model import GRUPredictor, load_gru_checkpoint
from src.models.statistical import BasePredictor, build_statistical_baselines
from src.simulation.opponents import build_default_opponents
from src.simulation.simulator import simulate_sequence

TEST_SEEDS: Sequence[int] = tuple(range(52, 62))
NUM_STEPS: int = 300
CKPT_PATH = os.path.join("outputs", "models", "best_gru.pt")
BASELINE_CSV = os.path.join("outputs", "results", "phase3_baseline.csv")


def build_phase3_baseline(
    seeds: Sequence[int] = TEST_SEEDS,
    num_steps: int = NUM_STEPS,
    ckpt_path: str = CKPT_PATH,
    out_csv: str = BASELINE_CSV,
) -> List[PrequentialResult]:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Missing GRU checkpoint at {ckpt_path}. Run `python -m experiments.gru_experiments` first."
        )

    t0 = time.perf_counter()
    best_model, _ = load_gru_checkpoint(ckpt_path)
    cfg = Config(legal_numbers=tuple(range(1, 11)))

    # Instantiate predictors once; evaluate_predictors_on_sequence calls reset() per trajectory
    predictors: List[BasePredictor] = build_statistical_baselines(config=cfg)
    predictors.append(GRUPredictor(best_model, config=cfg, display_name="gru_frozen", online_lr=0.0))
    predictors.append(GRUPredictor(best_model, config=cfg, display_name="gru_online", online_lr=5e-4))

    all_results: List[PrequentialResult] = []
    for idx, seed in enumerate(seeds, start=1):
        print(f"  [Seed {idx}/{len(seeds)} | seed={seed}] Evaluating 8 opponent families...", flush=True)
        opponents = build_default_opponents(seed=seed)
        for opp_name, opponent in opponents.items():
            sim_result = simulate_sequence(
                opponent=opponent,
                num_steps=num_steps,
                seed=seed,
                session_id=f"p3_base_{opp_name}_s{seed}",
            )
            eval_map = evaluate_predictors_on_sequence(predictors, sim_result)
            for result in eval_map.values():
                result.opponent_name = opp_name
            all_results.extend(eval_map.values())

    grouped: Dict[tuple, List[PrequentialResult]] = defaultdict(list)
    for r in all_results:
        grouped[(r.opponent_name, r.predictor_name)].append(r)

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "opponent",
            "predictor",
            "log_loss_mean",
            "log_loss_std",
            "brier_mean",
            "brier_std",
            "accuracy_mean",
            "top_label_ece",
            "classwise_ece",
        ])
        for (opp, pred), runs in sorted(grouped.items()):
            lls = [x.mean_log_loss for x in runs]
            briers = [x.mean_brier_score for x in runs]
            accs = [x.mean_accuracy for x in runs]
            probs_all: List[List[float]] = []
            ys_all: List[int] = []
            for x in runs:
                probs_all.extend(x.predicted_probs)
                ys_all.extend(x.true_indices)
            top_ece = reliability_bins(probs_all, ys_all, num_bins=10)["ece"][0]
            cw_ece = multiclass_calibration_metrics(probs_all, ys_all, num_bins=10)["classwise_ece"]
            writer.writerow([
                opp,
                pred,
                f"{statistics.mean(lls):.6f}",
                f"{statistics.pstdev(lls):.6f}",
                f"{statistics.mean(briers):.6f}",
                f"{statistics.pstdev(briers):.6f}",
                f"{statistics.mean(accs):.6f}",
                f"{top_ece:.6f}",
                f"{cw_ece:.6f}",
            ])

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted in {elapsed:.1f}s.", flush=True)
    return all_results


def main() -> None:
    results = build_phase3_baseline()
    print(f"Phase 3 baseline saved to: {BASELINE_CSV}\n")
    predictors = list(dict.fromkeys(r.predictor_name for r in results))
    print(f"{'Predictor':<20} | {'Mean Log Loss':<14} | {'Mean Brier':<12} | {'Tie-Acc':<10}")
    print("-" * 64)
    for p in predictors:
        runs = [r for r in results if r.predictor_name == p]
        ll = statistics.mean(r.mean_log_loss for r in runs)
        br = statistics.mean(r.mean_brier_score for r in runs)
        ac = statistics.mean(r.mean_accuracy for r in runs)
        print(f"{p:<20} | {ll:<14.4f} | {br:<12.4f} | {ac:<10.4f}")


if __name__ == "__main__":
    main()