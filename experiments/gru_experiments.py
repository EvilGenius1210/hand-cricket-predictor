from __future__ import annotations

import argparse
import csv
import os
import statistics
import time
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from hand_cricket_engine import Config
from src.evaluation.evaluator import PrequentialResult, evaluate_predictors_on_sequence
from src.evaluation.metrics import multiclass_calibration_metrics, reliability_bins
from src.models.gru_model import (
    GRUConfig,
    GRUPredictor,
    OpponentGRU,
    TrainingHistory,
    build_chronological_splits,
    save_gru_checkpoint,
    train_gru,
)
from src.models.statistical import BasePredictor, build_statistical_baselines
from src.simulation.opponents import build_default_opponents
from src.simulation.simulator import SimulationResult, simulate_sequence

torch.set_num_threads(min(4, os.cpu_count() or 1))

TRAIN_SEEDS: Sequence[int] = tuple(range(10, 26))   # 16 seeds strictly disjoint from test seeds
TEST_SEEDS: Sequence[int] = tuple(range(52, 62))    # 10 unseen seeds for final evaluation
HELDOUT_OPPONENTS: Tuple[str, ...] = ("switching", "switching_late")
NUM_STEPS: int = 300
ROLLING_WINDOW: int = 25

MODELS_DIR = os.path.join("outputs", "models")
RESULTS_DIR = os.path.join("outputs", "results")
PLOTS_DIR = os.path.join("outputs", "plots")


def generate_training_trajectories(
    seeds: Sequence[int] = TRAIN_SEEDS,
    num_steps: int = NUM_STEPS,
    exclude_opponents: Sequence[str] = (),
) -> List[SimulationResult]:
    sims: List[SimulationResult] = []
    excluded = set(exclude_opponents)
    for seed in seeds:
        opponents = build_default_opponents(seed=seed)
        for opp_name, opponent in opponents.items():
            if opp_name in excluded:
                continue
            sims.append(
                simulate_sequence(
                    opponent=opponent,
                    num_steps=num_steps,
                    seed=seed,
                    session_id=f"train_{opp_name}_s{seed}",
                )
            )
    return sims


def run_hyperparameter_search(
    sims: Sequence[SimulationResult],
    search_label: str = "primary",
) -> Tuple[str, GRUConfig, OpponentGRU, TrainingHistory, List[Dict[str, object]]]:
    """
    Evaluate candidate GRU configurations strictly on chronological validation loss
    computed over `sims`. Test splits and any held-out opponent families remain
    completely untouched during hyperparameter selection.
    """
    candidates: List[Tuple[str, GRUConfig]] = [
        ("ctx_s8_h32_l1", GRUConfig(seq_len=8, embed_dim=16, hidden_dim=32, num_layers=1, dropout=0.1, use_context=True, lr=3e-3, batch_size=64, epochs=20, patience=4, seed=42)),
        ("ctx_s16_h32_l1", GRUConfig(seq_len=16, embed_dim=16, hidden_dim=32, num_layers=1, dropout=0.1, use_context=True, lr=3e-3, batch_size=64, epochs=20, patience=4, seed=42)),
        ("ctx_s16_h64_l1", GRUConfig(seq_len=16, embed_dim=24, hidden_dim=64, num_layers=1, dropout=0.15, use_context=True, lr=2e-3, batch_size=64, epochs=20, patience=4, seed=42)),
        ("ctx_s24_h64_l2", GRUConfig(seq_len=24, embed_dim=24, hidden_dim=64, num_layers=2, dropout=0.2, use_context=True, lr=2e-3, batch_size=64, epochs=20, patience=4, seed=42)),
        ("noctx_s16_h32_l1", GRUConfig(seq_len=16, embed_dim=16, hidden_dim=32, num_layers=1, dropout=0.1, use_context=False, lr=3e-3, batch_size=64, epochs=20, patience=4, seed=42)),
    ]

    search_rows: List[Dict[str, object]] = []
    best_tag: str = candidates[0][0]
    best_cfg: GRUConfig = candidates[0][1]
    best_model: OpponentGRU | None = None
    best_history: TrainingHistory | None = None
    best_val = float("inf")

    for idx, (tag, cfg) in enumerate(candidates, start=1):
        print(f"  [{search_label} {idx}/{len(candidates)}] Training {tag}...", flush=True)
        train_ds, val_ds, _ = build_chronological_splits(
            sims,
            seq_len=cfg.seq_len,
            train_ratio=0.75,
            val_ratio=0.15,
        )
        t0 = time.perf_counter()
        model, hist = train_gru(train_ds, val_ds, cfg)
        elapsed = time.perf_counter() - t0
        param_count = sum(p.numel() for p in model.parameters())
        print(
            f"        -> best_epoch={hist.best_epoch}, best_val_loss={hist.best_val_loss:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

        search_rows.append({
            "config_name": tag,
            "seq_len": cfg.seq_len,
            "embed_dim": cfg.embed_dim,
            "hidden_dim": cfg.hidden_dim,
            "num_layers": cfg.num_layers,
            "use_context": cfg.use_context,
            "lr": cfg.lr,
            "dropout": cfg.dropout,
            "params": param_count,
            "best_epoch": hist.best_epoch,
            "best_val_loss": round(hist.best_val_loss, 6),
            "train_seconds": round(elapsed, 3),
        })

        if hist.best_val_loss < best_val:
            best_val = hist.best_val_loss
            best_tag = tag
            best_cfg = cfg
            best_model = model
            best_history = hist

    assert best_model is not None and best_history is not None
    return best_tag, best_cfg, best_model, best_history, search_rows


def run_benchmark_against_baselines(
    best_model: OpponentGRU,
    seeds: Sequence[int] = TEST_SEEDS,
    num_steps: int = NUM_STEPS,
    only_opponents: Sequence[str] | None = None,
) -> List[PrequentialResult]:
    """
    Evaluate predictors prequentially on unseen random seeds (52..61).
    - Primary benchmark (`only_opponents=None`): tests unseen-seed generalisation across all 8 families.
    - Held-out transfer (`only_opponents=HELDOUT_OPPONENTS`): tests zero-shot generalisation onto
      opponent families excluded from both training and hyperparameter selection.
    """
    cfg = Config(legal_numbers=tuple(range(1, 11)))
    all_results: List[PrequentialResult] = []
    allowed = set(only_opponents) if only_opponents is not None else None

    for seed in seeds:
        opponents = build_default_opponents(seed=seed)
        for opp_name, opponent in opponents.items():
            if allowed is not None and opp_name not in allowed:
                continue
            sim_result = simulate_sequence(
                opponent=opponent,
                num_steps=num_steps,
                seed=seed,
                session_id=f"test_{opp_name}_s{seed}",
            )
            predictors: List[BasePredictor] = build_statistical_baselines(config=cfg)
            predictors.append(
                GRUPredictor(best_model, config=cfg, display_name="gru_frozen", online_lr=0.0)
            )
            predictors.append(
                GRUPredictor(best_model, config=cfg, display_name="gru_online", online_lr=5e-4)
            )

            eval_map = evaluate_predictors_on_sequence(predictors, sim_result)
            for result in eval_map.values():
                result.opponent_name = opp_name
            all_results.extend(eval_map.values())

    return all_results


def run_heldout_opponent_generalization(
    heldout: Sequence[str] = HELDOUT_OPPONENTS,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """
    Fully independent zero-shot opponent-family generalisation experiment:
      1. Exclude `heldout` ('switching', 'switching_late') before generating training trajectories.
      2. Run hyperparameter selection strictly on chronological validation data from the
         remaining 6 opponent families so held-out families never influence architecture choice.
      3. Preserve all 5 candidate validation results (`heldout_search_rows`) for auditability.
      4. Evaluate the independently selected transfer GRU zero-shot on unseen test seeds (52..61)
         for the held-out opponent families alongside all statistical baselines.
    """
    sims_no_switch = generate_training_trajectories(exclude_opponents=heldout)
    selected_tag, _, transfer_model, transfer_hist, heldout_search_rows = run_hyperparameter_search(
        sims_no_switch,
        search_label="heldout-6family",
    )
    print(
        f"Held-out transfer model selected independently: {selected_tag} "
        f"(6-family val_loss={transfer_hist.best_val_loss:.4f})",
        flush=True,
    )

    results = run_benchmark_against_baselines(transfer_model, only_opponents=heldout)

    grouped: Dict[tuple, List[PrequentialResult]] = defaultdict(list)
    for r in results:
        grouped[(r.opponent_name, r.predictor_name)].append(r)

    rows: List[Dict[str, object]] = []
    for (opp, pred), runs in sorted(grouped.items()):
        rows.append({
            "heldout_opponent": opp,
            "predictor": pred,
            "selected_gru_config": selected_tag if pred.startswith("gru") else "n/a",
            "selected_6family_val_loss": round(transfer_hist.best_val_loss, 6) if pred.startswith("gru") else "n/a",
            "log_loss_mean": round(statistics.mean(x.mean_log_loss for x in runs), 6),
            "brier_mean": round(statistics.mean(x.mean_brier_score for x in runs), 6),
            "accuracy_mean": round(statistics.mean(x.mean_accuracy for x in runs), 6),
        })
    return heldout_search_rows, rows


def export_heldout_csvs(
    heldout_search_rows: List[Dict[str, object]],
    heldout_rows: List[Dict[str, object]],
) -> Tuple[str, str]:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    hp_path = os.path.join(RESULTS_DIR, "phase2_heldout_hyperparameter_search.csv")
    with open(hp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(heldout_search_rows[0].keys()))
        writer.writeheader()
        writer.writerows(heldout_search_rows)

    heldout_path = os.path.join(RESULTS_DIR, "phase2_heldout_opponent_generalization.csv")
    with open(heldout_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(heldout_rows[0].keys()))
        writer.writeheader()
        writer.writerows(heldout_rows)
    return hp_path, heldout_path


def export_phase2_csvs(
    search_rows: List[Dict[str, object]],
    results: List[PrequentialResult],
    heldout_search_rows: List[Dict[str, object]],
    heldout_rows: List[Dict[str, object]],
) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    hp_path = os.path.join(RESULTS_DIR, "phase2_hyperparameter_search.csv")
    with open(hp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        writer.writeheader()
        writer.writerows(search_rows)

    raw_path = os.path.join(RESULTS_DIR, "phase2_raw_runs.csv")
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

    summary_path = os.path.join(RESULTS_DIR, "phase2_summary_by_opponent.csv")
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

    export_heldout_csvs(heldout_search_rows, heldout_rows)


def _plot_overall_bar_chart(
    predictors: List[str],
    means: List[float],
    stds: List[float],
) -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    colors = ["#c53030" if p.startswith("gru") else "#2b6cb0" for p in predictors]
    ax.bar(predictors, means, yerr=stds, capsize=4, color=colors)
    ax.set_ylabel("Mean Prequential Log Loss (lower is better)")
    ax.set_title(
        "Phase 2: Statistical Baselines vs GRU Across All Opponents (10 Unseen Seeds)\n"
        "Error bars show ±1 SD across 80 runs (8 opponent families × 10 seeds), not CIs of the grand mean"
    )
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "phase2_log_loss_comparison.png"), dpi=150)
    plt.close(fig)


def refresh_overall_bar_plot_from_csv() -> None:
    raw_path = os.path.join(RESULTS_DIR, "phase2_raw_runs.csv")
    if not os.path.exists(raw_path):
        return
    by_pred: Dict[str, List[float]] = defaultdict(list)
    with open(raw_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            by_pred[row["predictor"]].append(float(row["log_loss"]))
    predictors = list(by_pred.keys())
    means = [statistics.mean(by_pred[p]) for p in predictors]
    stds = [statistics.pstdev(by_pred[p]) for p in predictors]
    _plot_overall_bar_chart(predictors, means, stds)


def generate_phase2_plots(
    history: TrainingHistory,
    results: List[PrequentialResult],
) -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    epochs = range(1, len(history.train_losses) + 1)
    ax.plot(epochs, history.train_losses, marker="o", label="Train Cross-Entropy")
    ax.plot(epochs, history.val_losses, marker="s", label="Validation Cross-Entropy")
    ax.axvline(history.best_epoch, color="gray", linestyle="--", label=f"Best Epoch ({history.best_epoch})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss (nats)")
    ax.set_title("Phase 2: Selected GRU Training vs Validation Loss")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "phase2_training_validation_curve.png"), dpi=150)
    plt.close(fig)

    predictors = list(dict.fromkeys(r.predictor_name for r in results))
    opponents = list(dict.fromkeys(r.opponent_name for r in results))

    means = [statistics.mean(r.mean_log_loss for r in results if r.predictor_name == p) for p in predictors]
    stds = [statistics.pstdev(r.mean_log_loss for r in results if r.predictor_name == p) for p in predictors]
    _plot_overall_bar_chart(predictors, means, stds)

    matrix = [
        [
            statistics.mean(
                r.mean_log_loss for r in results if r.opponent_name == opp and r.predictor_name == p
            )
            for p in predictors
        ]
        for opp in opponents
    ]
    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(matrix, cmap="YlGnBu_r", aspect="auto")
    ax.set_xticks(range(len(predictors)))
    ax.set_xticklabels(predictors, rotation=25, ha="right")
    ax.set_yticks(range(len(opponents)))
    ax.set_yticklabels(opponents)
    for i in range(len(opponents)):
        for j in range(len(predictors)):
            ax.text(j, i, f"{matrix[i][j]:.2f}", ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Mean Log Loss")
    ax.set_title("Phase 2: Mean Log Loss by Opponent Type (Baselines vs GRU)")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "phase2_performance_by_opponent.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    focus_models = ("markov1", "existing_ensemble", "gru_frozen", "gru_online")
    switch_specs = [
        ("switching", 50, "Early Switch (t=50: Biased -> Alternating)"),
        ("switching_late", 150, "Late Switch (t=150: Alternating -> Biased)"),
    ]
    for ax, (opp_key, switch_step, title) in zip(axes, switch_specs):
        for p in focus_models:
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
    fig.savefig(os.path.join(PLOTS_DIR, "phase2_switching_adaptation.png"), dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 GRU sequence modelling experiments.")
    parser.add_argument(
        "--heldout-only",
        action="store_true",
        help="Run only the independent 6-family held-out generalisation experiment and refresh bar plot annotation.",
    )
    args = parser.parse_args()

    if args.heldout_only:
        print("Running independent held-out opponent-family generalisation experiment...", flush=True)
        heldout_search_rows, heldout_rows = run_heldout_opponent_generalization()
        hp_path, out_path = export_heldout_csvs(heldout_search_rows, heldout_rows)
        refresh_overall_bar_plot_from_csv()
        print(f"\nHeld-out hyperparameter search CSV saved to : {hp_path}")
        print(f"Held-out opponent generalisation CSV saved to: {out_path}\n")
        print(f"{'Opponent':<16} | {'Predictor':<18} | {'GRU Config':<18} | {'Log Loss':<10} | {'Brier':<10} | {'Tie-Acc':<10}")
        print("-" * 92)
        for row in heldout_rows:
            print(
                f"{row['heldout_opponent']:<16} | {row['predictor']:<18} | "
                f"{row['selected_gru_config']:<18} | {row['log_loss_mean']:<10.4f} | "
                f"{row['brier_mean']:<10.4f} | {row['accuracy_mean']:<10.4f}"
            )
        return

    print("Generating training trajectories...", flush=True)
    train_sims = generate_training_trajectories()

    print("Running validation hyperparameter search...", flush=True)
    best_tag, _, best_model, best_history, search_rows = run_hyperparameter_search(
        train_sims,
        search_label="primary-8family",
    )

    ckpt_path = os.path.join(MODELS_DIR, "best_gru.pt")
    save_gru_checkpoint(ckpt_path, best_model, best_history)
    print(
        f"Best GRU checkpoint ({best_tag}) saved to: {ckpt_path} "
        f"(best_val_loss={best_history.best_val_loss:.4f})",
        flush=True,
    )

    print("Running prequential benchmark on 10 unseen test seeds...", flush=True)
    results = run_benchmark_against_baselines(best_model)

    print("Running independent held-out opponent-family generalisation experiment...", flush=True)
    heldout_search_rows, heldout_rows = run_heldout_opponent_generalization()

    export_phase2_csvs(search_rows, results, heldout_search_rows, heldout_rows)
    generate_phase2_plots(best_history, results)

    print("\nPhase 2 comparison complete.")
    print(f"CSV outputs saved to: {RESULTS_DIR}")
    print(f"Plots saved to      : {PLOTS_DIR}\n")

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