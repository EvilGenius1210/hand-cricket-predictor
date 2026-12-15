from __future__ import annotations

import csv
import os
import statistics
from collections import defaultdict
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hand_cricket_engine import Config
from src.evaluation.evaluator import PrequentialResult, evaluate_predictors_on_sequence
from src.evaluation.metrics import multiclass_calibration_metrics, reliability_bins
from src.models.statistical import build_statistical_baselines
from src.simulation.opponents import build_default_opponents
from src.simulation.simulator import simulate_sequence


SEEDS: Sequence[int] = tuple(range(42, 52))  # 10 independent seeds
NUM_STEPS: int = 300
ROLLING_WINDOW: int = 25
RESULTS_DIR = os.path.join("outputs", "results")
PLOTS_DIR = os.path.join("outputs", "plots")


def run_comparison(
    seeds: Sequence[int] = SEEDS,
    num_steps: int = NUM_STEPS,
) -> List[PrequentialResult]:
    cfg = Config(legal_numbers=tuple(range(1, 11)))
    all_results: List[PrequentialResult] = []

    for seed in seeds:
        opponents = build_default_opponents(seed=seed)
        for opp_name, opponent in opponents.items():
            sim_result = simulate_sequence(
                opponent=opponent,
                num_steps=num_steps,
                seed=seed,
                session_id=f"bench_{opp_name}_s{seed}",
            )
            predictors = build_statistical_baselines(config=cfg)
            eval_map = evaluate_predictors_on_sequence(predictors, sim_result)

            # Preserve the dictionary key as the unique experiment opponent name.
            for result in eval_map.values():
                result.opponent_name = opp_name

            all_results.extend(eval_map.values())

    return all_results


def export_csvs(results: List[PrequentialResult]) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    raw_path = os.path.join(RESULTS_DIR, "phase1_raw_runs.csv")
    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["opponent", "predictor", "seed", "num_steps", "log_loss", "brier_score", "accuracy"])
        for r in results:
            writer.writerow([
                r.opponent_name,
                r.predictor_name,
                r.seed,
                r.num_steps,
                f"{r.mean_log_loss:.6f}",
                f"{r.mean_brier_score:.6f}",
                f"{r.mean_accuracy:.6f}",
            ])

    grouped: Dict[tuple, List[PrequentialResult]] = defaultdict(list)
    for r in results:
        grouped[(r.opponent_name, r.predictor_name)].append(r)

    summary_path = os.path.join(RESULTS_DIR, "phase1_summary_by_opponent.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "opponent",
            "predictor",
            "log_loss_mean",
            "log_loss_std",
            "brier_mean",
            "brier_std",
            "accuracy_mean",
        ])
        for (opp, pred), runs in sorted(grouped.items()):
            lls = [x.mean_log_loss for x in runs]
            briers = [x.mean_brier_score for x in runs]
            accs = [x.mean_accuracy for x in runs]
            writer.writerow([
                opp,
                pred,
                f"{statistics.mean(lls):.6f}",
                f"{statistics.pstdev(lls):.6f}",
                f"{statistics.mean(briers):.6f}",
                f"{statistics.pstdev(briers):.6f}",
                f"{statistics.mean(accs):.6f}",
            ])

    cal_path = os.path.join(RESULTS_DIR, "phase1_calibration_by_opponent.csv")
    with open(cal_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["opponent", "predictor", "top_label_ece", "classwise_ece"])
        for (opp, pred), runs in sorted(grouped.items()):
            probs_all: List[List[float]] = []
            ys_all: List[int] = []
            for x in runs:
                probs_all.extend(x.predicted_probs)
                ys_all.extend(x.true_indices)
            top_rel = reliability_bins(probs_all, ys_all, num_bins=10)
            cw_rel = multiclass_calibration_metrics(probs_all, ys_all, num_bins=10)
            writer.writerow([
                opp,
                pred,
                f"{top_rel['ece'][0]:.6f}",
                f"{cw_rel['classwise_ece']:.6f}",
            ])


def generate_plots(results: List[PrequentialResult]) -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)

    predictors = list(dict.fromkeys(r.predictor_name for r in results))
    opponents = list(dict.fromkeys(r.opponent_name for r in results))

    # 1. Overall Log Loss Comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    means = [statistics.mean(r.mean_log_loss for r in results if r.predictor_name == p) for p in predictors]
    stds = [statistics.pstdev(r.mean_log_loss for r in results if r.predictor_name == p) for p in predictors]
    ax.bar(predictors, means, yerr=stds, capsize=4, color="#2b6cb0")
    ax.set_ylabel("Mean Prequential Log Loss (lower is better)")
    ax.set_title("Phase 1: Overall Log Loss Across All Synthetic Opponents (10 Seeds)")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "phase1_log_loss_comparison.png"), dpi=150)
    plt.close(fig)

    # 2. Overall Brier Score Comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    b_means = [statistics.mean(r.mean_brier_score for r in results if r.predictor_name == p) for p in predictors]
    b_stds = [statistics.pstdev(r.mean_brier_score for r in results if r.predictor_name == p) for p in predictors]
    ax.bar(predictors, b_means, yerr=b_stds, capsize=4, color="#2f855a")
    ax.set_ylabel("Mean Multiclass Brier Score (lower is better)")
    ax.set_title("Phase 1: Overall Brier Score Across All Synthetic Opponents (10 Seeds)")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "phase1_brier_comparison.png"), dpi=150)
    plt.close(fig)

    # 3. Model Performance by Opponent Type (Heatmap)
    matrix = []
    for opp in opponents:
        row = [
            statistics.mean(
                r.mean_log_loss for r in results if r.opponent_name == opp and r.predictor_name == p
            )
            for p in predictors
        ]
        matrix.append(row)

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(matrix, cmap="YlGnBu_r", aspect="auto")
    ax.set_xticks(range(len(predictors)))
    ax.set_xticklabels(predictors, rotation=25, ha="right")
    ax.set_yticks(range(len(opponents)))
    ax.set_yticklabels(opponents)
    for i in range(len(opponents)):
        for j in range(len(predictors)):
            ax.text(j, i, f"{matrix[i][j]:.2f}", ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Mean Log Loss")
    ax.set_title("Phase 1: Mean Log Loss by Opponent Type and Model")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "phase1_performance_by_opponent.png"), dpi=150)
    plt.close(fig)

    # 4. Rolling Learning & Adaptation Curves on Both Switching Opponents
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    switch_specs = [
        ("switching", 50, "Early Switch (t=50: Biased -> Alternating)"),
        ("switching_late", 150, "Late Switch (t=150: Alternating -> Biased)"),
    ]
    for ax, (opp_key, switch_step, title) in zip(axes, switch_specs):
        for p in predictors:
            curves = [
                r.rolling_log_loss(window=ROLLING_WINDOW)
                for r in results
                if r.opponent_name == opp_key and r.predictor_name == p
            ]
            avg_curve = [sum(step_vals) / len(step_vals) for step_vals in zip(*curves)]
            ax.plot(range(1, len(avg_curve) + 1), avg_curve, label=p)
        ax.axvline(switch_step, color="gray", linestyle="--", label=f"Switch (t={switch_step})")
        ax.set_xlabel("Observations")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"Rolling {ROLLING_WINDOW}-Step Mean Log Loss")
    axes[1].legend(loc="best", fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "phase1_learning_curves.png"), dpi=150)
    plt.close(fig)

    # 5. Overall Pooled Reliability Diagram
    # Predictions are pooled across all opponent types and seeds.
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for p in ("freq", "existing_ensemble"):
        probs_all: List[List[float]] = []
        ys_all: List[int] = []
        for r in results:
            if r.predictor_name == p:
                probs_all.extend(r.predicted_probs)
                ys_all.extend(r.true_indices)
        rel = reliability_bins(probs_all, ys_all, num_bins=10)
        cw = multiclass_calibration_metrics(probs_all, ys_all, num_bins=10)
        mask = [c > 0 for c in rel["bin_counts"]]
        confs = [c for c, m in zip(rel["mean_confidence"], mask) if m]
        accs = [a for a, m in zip(rel["empirical_accuracy"], mask) if m]
        top_ece = rel["ece"][0]
        cw_ece = cw["classwise_ece"]
        ax.plot(confs,
                accs,
                marker="o",
                label=f"{p} (Pooled Top-ECE={top_ece:.3f})")   
    ax.set_xlabel("Predicted Top-1 Confidence")
    ax.set_ylabel("Empirical Top-1 Accuracy")
    ax.set_title("Phase 1: Overall Pooled Reliability Diagram")
    ax.text(
    0.5, -0.16,
    "Predictions pooled across all 8 opponent types and 10 seeds.",
    transform=ax.transAxes,
    ha="center",
    fontsize=8)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "phase1_reliability_diagram.png"), dpi=150)
    plt.close(fig)


def main() -> None:
    results = run_comparison()
    export_csvs(results)
    generate_plots(results)

    print("Phase 1 comparison complete.")
    print(f"CSV outputs saved to: {RESULTS_DIR}")
    print(f"Plots saved to      : {PLOTS_DIR}\n")

    predictors = list(dict.fromkeys(r.predictor_name for r in results))
    print(f"{'Predictor':<20} | {'Mean Log Loss':<14} | {'Mean Brier':<12} | {'Top-1 Acc':<10}")
    print("-" * 64)
    for p in predictors:
        runs = [r for r in results if r.predictor_name == p]
        ll = statistics.mean(r.mean_log_loss for r in runs)
        br = statistics.mean(r.mean_brier_score for r in runs)
        ac = statistics.mean(r.mean_accuracy for r in runs)
        print(f"{p:<20} | {ll:<14.4f} | {br:<12.4f} | {ac:<10.4f}")


if __name__ == "__main__":
    main()