from __future__ import annotations

import copy
import csv
import math
import os
import statistics
import time
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hand_cricket_engine import Config
from src.adaptation.calibration import TemperatureScaler
from src.evaluation.evaluator import PrequentialResult, evaluate_predictors_on_sequence
from src.evaluation.metrics import multiclass_calibration_metrics, reliability_bins
from src.models.ensemble import AdaptiveEnsemblePredictor, build_adaptive_ensemble_components
from src.models.gru_model import GRUPredictor, OpponentGRU, load_gru_checkpoint
from src.models.statistical import BasePredictor, build_statistical_baselines
from src.simulation.opponents import build_default_opponents
from src.simulation.simulator import SimulationResult, simulate_sequence

VAL_SEEDS: Sequence[int] = tuple(range(26, 30))    # 4 disjoint validation seeds (9,600 steps) for fitting T
TEST_SEEDS: Sequence[int] = tuple(range(52, 62))   # 10 unseen test seeds (never used in fitting)
NUM_STEPS: int = 300
CKPT_PATH = os.path.join("outputs", "models", "best_gru.pt")
RESULTS_DIR = os.path.join("outputs", "results")
PLOTS_DIR = os.path.join("outputs", "plots")


def _step_brier(probs: Sequence[float], y: int) -> float:
    return sum((p - (1.0 if i == y else 0.0)) ** 2 for i, p in enumerate(probs))


def _step_tie_acc(probs: Sequence[float], y: int) -> float:
    m = max(probs)
    top_indices = [i for i, p in enumerate(probs) if abs(p - m) <= 1e-12]
    return (1.0 / len(top_indices)) if y in top_indices else 0.0


def _top_label_reliability_points(
    probs_all: Sequence[Sequence[float]],
    ys_all: Sequence[int],
    num_bins: int = 10,
) -> Tuple[List[float], List[float]]:
    bin_conf = [0.0] * num_bins
    bin_acc = [0.0] * num_bins
    bin_cnt = [0] * num_bins
    for p, y in zip(probs_all, ys_all):
        top_idx = max(range(len(p)), key=lambda i: p[i])
        conf = p[top_idx]
        correct = 1.0 if top_idx == y else 0.0
        b = min(int(conf * num_bins), num_bins - 1)
        bin_conf[b] += conf
        bin_acc[b] += correct
        bin_cnt[b] += 1
    xs = [bin_conf[b] / bin_cnt[b] for b in range(num_bins) if bin_cnt[b] > 0]
    ys = [bin_acc[b] / bin_cnt[b] for b in range(num_bins) if bin_cnt[b] > 0]
    return xs, ys


def _generate_trajectories(seeds: Sequence[int], num_steps: int, prefix: str) -> List[Tuple[str, SimulationResult]]:
    sims: List[Tuple[str, SimulationResult]] = []
    for seed in seeds:
        opponents = build_default_opponents(seed=seed)
        for opp_name, opponent in opponents.items():
            sim = simulate_sequence(
                opponent=opponent,
                num_steps=num_steps,
                seed=seed,
                session_id=f"{prefix}_{opp_name}_s{seed}",
            )
            sims.append((opp_name, sim))
    return sims


def _calibrate_prequential_result(
    base_res: PrequentialResult,
    scaler: TemperatureScaler,
    new_name: str,
) -> PrequentialResult:
    """Apply post-hoc TemperatureScaler to an existing PrequentialResult without re-running the base model."""
    cal_probs = [scaler.calibrate(p) for p in base_res.predicted_probs]
    step_lls = [-math.log(max(p[y], 1e-12)) for p, y in zip(cal_probs, base_res.true_indices)]
    step_briers = [_step_brier(p, y) for p, y in zip(cal_probs, base_res.true_indices)]
    step_accs = [_step_tie_acc(p, y) for p, y in zip(cal_probs, base_res.true_indices)]

    cal_res = copy.copy(base_res)
    cal_res.predictor_name = new_name
    cal_res.step_log_losses = step_lls
    cal_res.step_brier_scores = step_briers
    cal_res.step_accuracies = step_accs
    cal_res.predicted_probs = cal_probs
    cal_res.true_indices = list(base_res.true_indices)
    return cal_res


def fit_temperature_scalers_on_validation(
    gru_model: OpponentGRU,
    val_sims: Sequence[Tuple[str, SimulationResult]],
    cfg: Config,
) -> Dict[str, TemperatureScaler]:
    """
    Collect strictly out-of-test validation predictions on `val_sims` and fit one
    global TemperatureScaler per model family by minimizing validation NLL.
    """
    stat_map = {p.name: p for p in build_statistical_baselines(config=cfg)}
    predictors: List[BasePredictor] = [
        stat_map["existing_ensemble"],
        GRUPredictor(gru_model, config=cfg, display_name="gru_frozen", online_lr=0.0),
        GRUPredictor(gru_model, config=cfg, display_name="gru_online", online_lr=5e-4),
        AdaptiveEnsemblePredictor(
            build_adaptive_ensemble_components(gru_model=gru_model, config=cfg, online_lr=5e-4),
            eta=0.25,
            decay=0.95,
            min_weight=0.01,
            config=cfg,
            display_name="adaptive_ensemble",
        ),
    ]

    val_probs_by_model: Dict[str, List[List[float]]] = defaultdict(list)
    val_targets_by_model: Dict[str, List[int]] = defaultdict(list)

    for idx, (_opp_name, sim) in enumerate(val_sims, start=1):
        if idx % 8 == 0 or idx == len(val_sims):
            print(f"    Validation trajectories evaluated: {idx}/{len(val_sims)}", flush=True)
        eval_map = evaluate_predictors_on_sequence(predictors, sim)
        for name, res in eval_map.items():
            val_probs_by_model[name].extend(res.predicted_probs)
            val_targets_by_model[name].extend(res.true_indices)

    scalers: Dict[str, TemperatureScaler] = {}
    for name in ("existing_ensemble", "gru_frozen", "gru_online", "adaptive_ensemble"):
        scaler = TemperatureScaler()
        fitted_t = scaler.fit(val_probs_by_model[name], val_targets_by_model[name])
        scalers[name] = scaler
        print(
            f"  [Validation Fit] {name:<18} -> T={fitted_t:.4f} "
            f"(val NLL: {scaler.val_nll_before:.4f} -> {scaler.val_nll_after:.4f})",
            flush=True,
        )
    return scalers


def run_calibration_and_ensemble_benchmark(
    gru_model: OpponentGRU,
    scalers: Dict[str, TemperatureScaler],
    test_sims: Sequence[Tuple[str, SimulationResult]],
    cfg: Config,
) -> Tuple[List[PrequentialResult], Dict[str, List[List[float]]]]:
    """
    Evaluate uncalibrated and calibrated variants plus statistical baselines on
    identical unseen test sequences (`TEST_SEEDS`). Each base model runs once per
    trajectory and its exact prequential output is calibrated for paired comparison.
    """
    stat_map = {p.name: p for p in build_statistical_baselines(config=cfg)}
    adaptive_raw = AdaptiveEnsemblePredictor(
        build_adaptive_ensemble_components(gru_model=gru_model, config=cfg, online_lr=5e-4),
        eta=0.25,
        decay=0.95,
        min_weight=0.01,
        config=cfg,
        display_name="adaptive_ensemble",
    )

    predictors: List[BasePredictor] = [
        stat_map["markov1"],
        stat_map["markov2"],
        stat_map["existing_ensemble"],
        GRUPredictor(gru_model, config=cfg, display_name="gru_frozen", online_lr=0.0),
        GRUPredictor(gru_model, config=cfg, display_name="gru_online", online_lr=5e-4),
        adaptive_raw,
    ]

    all_results: List[PrequentialResult] = []
    weight_traces_by_opp: Dict[str, List[List[List[float]]]] = defaultdict(list)

    for idx, (opp_name, sim) in enumerate(test_sims, start=1):
        if idx % 16 == 0 or idx == len(test_sims):
            print(f"    Test trajectories evaluated: {idx}/{len(test_sims)}", flush=True)

        eval_map = evaluate_predictors_on_sequence(predictors, sim)
        for result in eval_map.values():
            result.opponent_name = opp_name
            all_results.append(result)

        for base_name in ("existing_ensemble", "gru_frozen", "gru_online", "adaptive_ensemble"):
            cal_res = _calibrate_prequential_result(
                eval_map[base_name],
                scalers[base_name],
                new_name=f"{base_name}_cal",
            )
            cal_res.opponent_name = opp_name
            all_results.append(cal_res)

        if opp_name in ("switching", "switching_late"):
            weight_traces_by_opp[opp_name].append([w[:] for w in adaptive_raw.weight_history[:NUM_STEPS]])

    avg_weights_by_opp: Dict[str, List[List[float]]] = {}
    for opp_name, traces in weight_traces_by_opp.items():
        num_t = len(traces[0])
        num_c = len(traces[0][0])
        avg_trace: List[List[float]] = []
        for t in range(num_t):
            avg_trace.append([
                sum(tr[t][c] for tr in traces) / len(traces)
                for c in range(num_c)
            ])
        avg_weights_by_opp[opp_name] = avg_trace

    return all_results, avg_weights_by_opp


def export_calibration_and_ensemble_csvs(
    results: List[PrequentialResult],
    scalers: Dict[str, TemperatureScaler],
) -> Tuple[str, str]:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    cal_models = {
        "existing_ensemble": ("existing_ensemble", 1.0),
        "existing_ensemble_cal": ("existing_ensemble", scalers["existing_ensemble"].temperature),
        "gru_frozen": ("gru_frozen", 1.0),
        "gru_frozen_cal": ("gru_frozen", scalers["gru_frozen"].temperature),
        "gru_online": ("gru_online", 1.0),
        "gru_online_cal": ("gru_online", scalers["gru_online"].temperature),
        "adaptive_ensemble": ("adaptive_ensemble", 1.0),
        "adaptive_ensemble_cal": ("adaptive_ensemble", scalers["adaptive_ensemble"].temperature),
    }

    cal_csv = os.path.join(RESULTS_DIR, "phase3_calibration_results.csv")
    with open(cal_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "predictor",
            "base_family",
            "calibrated",
            "fitted_temperature",
            "log_loss_mean",
            "brier_mean",
            "accuracy_mean",
            "top_label_ece",
            "classwise_ece",
        ])
        for pred_name, (family, temp) in cal_models.items():
            runs = [r for r in results if r.predictor_name == pred_name]
            probs_all: List[List[float]] = []
            ys_all: List[int] = []
            for r in runs:
                probs_all.extend(r.predicted_probs)
                ys_all.extend(r.true_indices)
            top_ece = reliability_bins(probs_all, ys_all, num_bins=10)["ece"][0]
            cw_ece = multiclass_calibration_metrics(probs_all, ys_all, num_bins=10)["classwise_ece"]
            writer.writerow([
                pred_name,
                family,
                pred_name.endswith("_cal"),
                f"{temp:.6f}",
                f"{statistics.mean(r.mean_log_loss for r in runs):.6f}",
                f"{statistics.mean(r.mean_brier_score for r in runs):.6f}",
                f"{statistics.mean(r.mean_accuracy for r in runs):.6f}",
                f"{top_ece:.6f}",
                f"{cw_ece:.6f}",
            ])

    ens_models = (
        "markov1",
        "markov2",
        "existing_ensemble",
        "gru_frozen",
        "gru_online",
        "adaptive_ensemble",
        "adaptive_ensemble_cal",
    )
    grouped: Dict[tuple, List[PrequentialResult]] = defaultdict(list)
    for r in results:
        if r.predictor_name in ens_models:
            grouped[(r.opponent_name, r.predictor_name)].append(r)

    ens_csv = os.path.join(RESULTS_DIR, "phase3_adaptive_ensemble_results.csv")
    with open(ens_csv, "w", newline="", encoding="utf-8") as f:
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
            probs_all = []
            ys_all = []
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

    return cal_csv, ens_csv


def generate_calibration_plots(
    results: List[PrequentialResult],
    scalers: Dict[str, TemperatureScaler],
    avg_weights_by_opp: Dict[str, List[List[float]]],
    component_names: Sequence[str],
) -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)

    families = [
        ("existing_ensemble", "Existing Ensemble"),
        ("gru_frozen", "Frozen GRU"),
        ("gru_online", "Online GRU"),
        ("adaptive_ensemble", "Adaptive Ensemble"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (fam_key, title) in zip(axes.flat, families):
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
        for suffix, label_prefix in [
            ("", "Uncalibrated"),
            ("_cal", f"Calibrated (T={scalers[fam_key].temperature:.2f})"),
        ]:
            runs = [r for r in results if r.predictor_name == fam_key + suffix]
            probs_all = [p for r in runs for p in r.predicted_probs]
            ys_all = [y for r in runs for y in r.true_indices]
            ece_val = reliability_bins(probs_all, ys_all, num_bins=10)["ece"][0]
            xs, ys = _top_label_reliability_points(probs_all, ys_all, num_bins=10)
            ax.plot(xs, ys, marker="o", label=f"{label_prefix} (ECE={ece_val:.3f})")
        ax.set_title(title)
        ax.set_xlabel("Mean Top-Class Confidence")
        ax.set_ylabel("Empirical Top-Class Accuracy")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Phase 3: Reliability Diagrams Before vs After Validation Temperature Scaling", fontsize=12)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "phase3_reliability_comparison.png"), dpi=150)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    x_pos = list(range(len(families)))
    width = 0.36
    raw_ll = [statistics.mean(r.mean_log_loss for r in results if r.predictor_name == k) for k, _ in families]
    cal_ll = [statistics.mean(r.mean_log_loss for r in results if r.predictor_name == k + "_cal") for k, _ in families]
    raw_br = [statistics.mean(r.mean_brier_score for r in results if r.predictor_name == k) for k, _ in families]
    cal_br = [statistics.mean(r.mean_brier_score for r in results if r.predictor_name == k + "_cal") for k, _ in families]

    ax1.bar([x - width / 2 for x in x_pos], raw_ll, width=width, label="Uncalibrated", color="#2b6cb0")
    ax1.bar([x + width / 2 for x in x_pos], cal_ll, width=width, label="Calibrated", color="#2f855a")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([lbl for _, lbl in families], rotation=15, ha="right")
    ax1.set_ylabel("Mean Prequential Log Loss (lower is better)")
    ax1.set_title("Log Loss: Uncalibrated vs Calibrated")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend()

    ax2.bar([x - width / 2 for x in x_pos], raw_br, width=width, label="Uncalibrated", color="#2b6cb0")
    ax2.bar([x + width / 2 for x in x_pos], cal_br, width=width, label="Calibrated", color="#2f855a")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([lbl for _, lbl in families], rotation=15, ha="right")
    ax2.set_ylabel("Mean Brier Score (lower is better)")
    ax2.set_title("Brier Score: Uncalibrated vs Calibrated")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "phase3_calibration_comparison.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    switch_meta = [
        ("switching", 50, "Early Switch (t=50: Biased -> Alternating)"),
        ("switching_late", 150, "Late Switch (t=150: Alternating -> Biased)"),
    ]
    for ax, (opp_key, switch_t, title) in zip(axes, switch_meta):
        trace = avg_weights_by_opp.get(opp_key, [])
        if trace:
            steps = list(range(len(trace)))
            for c_idx, c_name in enumerate(component_names):
                ax.plot(steps, [row[c_idx] for row in trace], label=c_name)
        ax.axvline(switch_t, color="gray", linestyle="--", label=f"Switch (t={switch_t})")
        ax.set_xlabel("Observations")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Mean Component Weight (10 Test Seeds)")
    axes[1].legend(loc="best", fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "phase3_adaptive_weights.png"), dpi=150)
    plt.close(fig)


def main() -> None:
    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(
            f"Missing GRU checkpoint at {CKPT_PATH}. Run `python -m experiments.gru_experiments` first."
        )

    t0 = time.perf_counter()
    gru_model, _ = load_gru_checkpoint(CKPT_PATH)
    cfg = Config(legal_numbers=tuple(range(1, 11)))

    print("1. Generating disjoint validation trajectories (seeds 26..29)...", flush=True)
    val_sims = _generate_trajectories(VAL_SEEDS, NUM_STEPS, prefix="p3val")

    print("2. Fitting temperature scalers strictly on validation NLL...", flush=True)
    scalers = fit_temperature_scalers_on_validation(gru_model, val_sims, cfg)

    print("3. Running paired calibration & adaptive-ensemble benchmark on unseen test seeds (52..61)...", flush=True)
    test_sims = _generate_trajectories(TEST_SEEDS, NUM_STEPS, prefix="p3test")
    results, avg_weights = run_calibration_and_ensemble_benchmark(gru_model, scalers, test_sims, cfg)

    cal_csv, ens_csv = export_calibration_and_ensemble_csvs(results, scalers)
    comp_names = ["freq", "recency", "markov1", "markov2", "gru_frozen", "gru_online"]
    generate_calibration_plots(results, scalers, avg_weights, comp_names)

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted in {elapsed:.1f}s.")
    print(f"Calibration CSV       : {cal_csv}")
    print(f"Adaptive Ensemble CSV : {ens_csv}\n")

    print(f"{'Predictor':<24} | {'Log Loss':<10} | {'Brier':<10} | {'Tie-Acc':<10} | {'Top-ECE':<10}")
    print("-" * 76)
    for pred_name in (
        "existing_ensemble",
        "existing_ensemble_cal",
        "gru_frozen",
        "gru_frozen_cal",
        "gru_online",
        "gru_online_cal",
        "adaptive_ensemble",
        "adaptive_ensemble_cal",
    ):
        runs = [r for r in results if r.predictor_name == pred_name]
        probs_all = [p for r in runs for p in r.predicted_probs]
        ys_all = [y for r in runs for y in r.true_indices]
        top_ece = reliability_bins(probs_all, ys_all, num_bins=10)["ece"][0]
        print(
            f"{pred_name:<24} | "
            f"{statistics.mean(r.mean_log_loss for r in runs):<10.4f} | "
            f"{statistics.mean(r.mean_brier_score for r in runs):<10.4f} | "
            f"{statistics.mean(r.mean_accuracy for r in runs):<10.4f} | "
            f"{top_ece:<10.4f}"
        )


if __name__ == "__main__":
    main()