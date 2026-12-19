from __future__ import annotations

import copy
import csv
import math
import os
import statistics
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hand_cricket_engine import Config
from src.adaptation.calibration import TemperatureScaler
from src.adaptation.changepoint import PageHinkleyDetector
from src.evaluation.evaluator import PrequentialResult, evaluate_predictors_on_sequence
from src.evaluation.metrics import multiclass_calibration_metrics, reliability_bins
from src.models.ensemble import (
    AdaptiveEnsemblePredictor,
    CalibratedAdaptivePredictor,
    build_adaptive_ensemble_components,
)
from src.models.gru_model import GRUPredictor, OpponentGRU, load_gru_checkpoint
from src.models.statistical import BasePredictor, build_statistical_baselines
from src.simulation.opponents import build_default_opponents
from src.simulation.simulator import SimulationResult, simulate_sequence

VAL_SEEDS: Sequence[int] = tuple(range(26, 30))   # Disjoint validation seeds for fitting T
TEST_SEEDS: Sequence[int] = tuple(range(52, 62))  # Unseen test seeds (identical to baseline)
NUM_STEPS: int = 300
CKPT_PATH = os.path.join("outputs", "models", "best_gru.pt")
RESULTS_DIR = os.path.join("outputs", "results")
PLOTS_DIR = os.path.join("outputs", "plots")

SWITCH_POINTS: Dict[str, int] = {
    "switching": 50,
    "switching_late": 150,
}


def _step_brier(probs: Sequence[float], y: int) -> float:
    return sum((p - (1.0 if i == y else 0.0)) ** 2 for i, p in enumerate(probs))


def _step_tie_acc(probs: Sequence[float], y: int) -> float:
    m = max(probs)
    top_indices = [i for i, p in enumerate(probs) if abs(p - m) <= 1e-12]
    return (1.0 / len(top_indices)) if y in top_indices else 0.0


def _generate_trajectories(
    seeds: Sequence[int],
    num_steps: int,
    prefix: str,
) -> List[Tuple[str, int, SimulationResult]]:
    sims: List[Tuple[str, int, SimulationResult]] = []
    for seed in seeds:
        opponents = build_default_opponents(seed=seed)
        for opp_name, opponent in opponents.items():
            sim = simulate_sequence(
                opponent=opponent,
                num_steps=num_steps,
                seed=seed,
                session_id=f"{prefix}_{opp_name}_s{seed}",
            )
            sims.append((opp_name, seed, sim))
    return sims


def _calibrate_prequential_result(
    base_res: PrequentialResult,
    scaler: TemperatureScaler,
    new_name: str,
) -> PrequentialResult:
    """Apply post-hoc TemperatureScaler to an existing PrequentialResult without re-running the model."""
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


def fit_validation_temperatures(
    gru_model: OpponentGRU,
    val_sims: Sequence[Tuple[str, int, SimulationResult]],
    cfg: Config,
) -> Tuple[TemperatureScaler, TemperatureScaler]:
    """Fit TemperatureScalers for gru_frozen and adaptive_ensemble strictly on validation seeds."""
    predictors: List[BasePredictor] = [
        GRUPredictor(gru_model, config=cfg, display_name="gru_frozen", online_lr=0.0),
        AdaptiveEnsemblePredictor(
            build_adaptive_ensemble_components(gru_model=gru_model, config=cfg, online_lr=5e-4),
            eta=0.25,
            decay=0.95,
            min_weight=0.01,
            config=cfg,
            display_name="adaptive_ensemble",
        ),
    ]
    probs_map: Dict[str, List[List[float]]] = defaultdict(list)
    targets_map: Dict[str, List[int]] = defaultdict(list)

    for idx, (_opp, _seed, sim) in enumerate(val_sims, start=1):
        if idx % 8 == 0 or idx == len(val_sims):
            print(f"    Validation trajectories evaluated: {idx}/{len(val_sims)}", flush=True)
        eval_map = evaluate_predictors_on_sequence(predictors, sim)
        for name, res in eval_map.items():
            probs_map[name].extend(res.predicted_probs)
            targets_map[name].extend(res.true_indices)

    gru_scaler = TemperatureScaler()
    gru_scaler.fit(probs_map["gru_frozen"], targets_map["gru_frozen"])

    ens_scaler = TemperatureScaler()
    ens_scaler.fit(probs_map["adaptive_ensemble"], targets_map["adaptive_ensemble"])

    print(
        f"  [Validation Fit] gru_frozen T={gru_scaler.temperature:.4f} | "
        f"adaptive_ensemble T={ens_scaler.temperature:.4f}",
        flush=True,
    )
    return gru_scaler, ens_scaler


def run_ablation_and_changepoint_experiments(
    gru_model: OpponentGRU,
    gru_scaler: TemperatureScaler,
    ens_scaler: TemperatureScaler,
    test_sims: Sequence[Tuple[str, int, SimulationResult]],
    cfg: Config,
) -> Tuple[
    Dict[str, List[PrequentialResult]],
    List[Dict[str, object]],
    Dict[str, Dict[str, List[float]]],
]:
    """
    Evaluate all 6 ablation configurations (A..F) plus the fixed-weight ensemble
    for the change-point adaptation study on identical unseen test trajectories.
    """
    stat_map = {p.name: p for p in build_statistical_baselines(config=cfg)}

    fixed_ens = AdaptiveEnsemblePredictor(
        build_adaptive_ensemble_components(gru_model=gru_model, config=cfg, online_lr=5e-4),
        eta=0.0,
        decay=1.0,
        min_weight=0.0,
        config=cfg,
        display_name="fixed_weight_ensemble",
    )
    adaptive_no_ph = AdaptiveEnsemblePredictor(
        build_adaptive_ensemble_components(gru_model=gru_model, config=cfg, online_lr=5e-4),
        eta=0.25,
        decay=0.95,
        min_weight=0.01,
        config=cfg,
        display_name="D_adaptive_ensemble_uncal",
    )
    full_pipeline = CalibratedAdaptivePredictor(
        ensemble=AdaptiveEnsemblePredictor(
            build_adaptive_ensemble_components(gru_model=gru_model, config=cfg, online_lr=5e-4),
            eta=0.25,
            decay=0.95,
            min_weight=0.01,
            config=cfg,
            display_name="adaptive_ph_base",
        ),
        scaler=ens_scaler,
        detector=PageHinkleyDetector(delta=0.05, threshold=3.5, min_instances=15),
        loss_discount=0.25,
        lr_multiplier=2.0,
        boost_steps=10,
        config=cfg,
        display_name="F_full_phase3_pipeline",
    )
    identity_scaler = TemperatureScaler(temperature=1.0)

    predictors: List[BasePredictor] = [
        stat_map["existing_ensemble"],
        GRUPredictor(gru_model, config=cfg, display_name="B_gru_frozen_uncal", online_lr=0.0),
        fixed_ens,
        adaptive_no_ph,
        full_pipeline,
    ]

    ablation_results: Dict[str, List[PrequentialResult]] = defaultdict(list)
    cp_records: List[Dict[str, object]] = []
    rolling_curves: Dict[str, Dict[str, List[List[float]]]] = defaultdict(lambda: defaultdict(list))

    for idx, (opp_name, seed, sim) in enumerate(test_sims, start=1):
        if idx % 16 == 0 or idx == len(test_sims):
            print(f"    Test trajectories evaluated: {idx}/{len(test_sims)}", flush=True)

        eval_map = evaluate_predictors_on_sequence(predictors, sim)

        res_a = copy.copy(eval_map["existing_ensemble"])
        res_a.predictor_name = "A_stat_only_baseline"
        res_a.opponent_name = opp_name

        res_b = copy.copy(eval_map["B_gru_frozen_uncal"])
        res_b.opponent_name = opp_name

        res_c = _calibrate_prequential_result(res_b, gru_scaler, "C_gru_frozen_calibrated")
        res_c.opponent_name = opp_name

        res_d = copy.copy(eval_map["D_adaptive_ensemble_uncal"])
        res_d.opponent_name = opp_name

        res_e = _calibrate_prequential_result(res_d, ens_scaler, "E_adaptive_ensemble_cal")
        res_e.opponent_name = opp_name

        res_f = copy.copy(eval_map["F_full_phase3_pipeline"])
        res_f.opponent_name = opp_name

        for res in (res_a, res_b, res_c, res_d, res_e, res_f):
            ablation_results[res.predictor_name].append(res)

        # Record change-point adaptation and false-alarm diagnostics across all 8 opponents
        res_fixed = copy.copy(eval_map["fixed_weight_ensemble"])
        res_fixed.opponent_name = opp_name

        res_ph_uncal = _calibrate_prequential_result(res_f, identity_scaler, "adaptive_with_ph")
        res_ph_uncal.opponent_name = opp_name

        events = list(full_pipeline.detection_events)
        switch_t: Optional[int] = SWITCH_POINTS.get(opp_name)

        if switch_t is not None:
            post_detections = [t for t in events if t >= switch_t]
            delay: Optional[int] = (post_detections[0] - switch_t) if post_detections else None
            false_alarms = len([t for t in events if t < switch_t])
        else:
            delay = None
            false_alarms = len(events)

        for variant_name, v_res in [
            ("fixed_weight_ensemble", res_fixed),
            ("adaptive_no_detection", res_d),
            ("adaptive_with_ph", res_ph_uncal),
        ]:
            if switch_t is not None:
                window = v_res.step_log_losses[switch_t : min(switch_t + 40, NUM_STEPS)]
                post_40_ll = sum(window) / len(window)
            else:
                post_40_ll = v_res.mean_log_loss

            cp_records.append({
                "opponent": opp_name,
                "seed": seed,
                "variant": variant_name,
                "overall_log_loss": v_res.mean_log_loss,
                "post_switch_40_log_loss": post_40_ll,
                "num_detections": len(events) if variant_name == "adaptive_with_ph" else 0,
                "detection_delay": delay if variant_name == "adaptive_with_ph" else None,
                "false_alarms": false_alarms if variant_name == "adaptive_with_ph" else 0,
            })

            if opp_name in SWITCH_POINTS:
                losses = v_res.step_log_losses
                smooth = [
                    sum(losses[max(0, t - 14) : t + 1]) / len(losses[max(0, t - 14) : t + 1])
                    for t in range(len(losses))
                ]
                rolling_curves[opp_name][variant_name].append(smooth)

    mean_curves: Dict[str, Dict[str, List[float]]] = defaultdict(dict)
    for opp_name, var_map in rolling_curves.items():
        for variant_name, traces in var_map.items():
            n_t = len(traces[0])
            mean_curves[opp_name][variant_name] = [
                sum(tr[t] for tr in traces) / len(traces) for t in range(n_t)
            ]

    return ablation_results, cp_records, mean_curves


def export_csvs_and_plots(
    ablation_results: Dict[str, List[PrequentialResult]],
    cp_records: List[Dict[str, object]],
    mean_curves: Dict[str, Dict[str, List[float]]],
) -> Tuple[str, str]:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # 1. Change-point adaptation CSV across all opponents present in cp_records
    all_opps = sorted({str(r["opponent"]) for r in cp_records})
    ordered_opps = [o for o in ("switching", "switching_late") if o in all_opps] + [
        o for o in all_opps if o not in ("switching", "switching_late")
    ]

    cp_csv = os.path.join(RESULTS_DIR, "phase3_changepoint_results.csv")
    with open(cp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "opponent",
            "regime_type",
            "variant",
            "overall_log_loss_mean",
            "post_switch_40_log_loss_mean",
            "mean_detections",
            "detection_rate_after_switch",
            "mean_detection_delay_steps",
            "mean_false_alarms",
        ])
        for opp in ordered_opps:
            regime = "switching" if opp in SWITCH_POINTS else "stationary"
            for variant in ("fixed_weight_ensemble", "adaptive_no_detection", "adaptive_with_ph"):
                rows = [r for r in cp_records if r["opponent"] == opp and r["variant"] == variant]
                if not rows:
                    continue
                ov_ll = statistics.mean(float(r["overall_log_loss"]) for r in rows)
                ps_ll = statistics.mean(float(r["post_switch_40_log_loss"]) for r in rows)
                mean_det = statistics.mean(int(r["num_detections"]) for r in rows)
                delays = [int(r["detection_delay"]) for r in rows if r["detection_delay"] is not None]
                det_rate = (len(delays) / len(rows)) if opp in SWITCH_POINTS else 0.0
                mean_delay = f"{statistics.mean(delays):.2f}" if delays else "N/A"
                mean_fa = statistics.mean(int(r["false_alarms"]) for r in rows)
                writer.writerow([
                    opp,
                    regime,
                    variant,
                    f"{ov_ll:.6f}",
                    f"{ps_ll:.6f}",
                    f"{mean_det:.2f}",
                    f"{det_rate:.2f}",
                    mean_delay,
                    f"{mean_fa:.2f}",
                ])

    # 2. Final 6-configuration Ablation CSV
    ablation_order = [
        ("A_stat_only_baseline", "A: Stat-Only Baseline (Existing Ensemble)"),
        ("B_gru_frozen_uncal", "B: Frozen GRU (Uncalibrated)"),
        ("C_gru_frozen_calibrated", "C: Frozen GRU + Temp Scaling"),
        ("D_adaptive_ensemble_uncal", "D: Adaptive Ensemble (Uncalibrated)"),
        ("E_adaptive_ensemble_cal", "E: Adaptive Ensemble + Temp Scaling"),
        ("F_full_phase3_pipeline", "F: Full Phase 3 (Adaptive + Cal + PH)"),
    ]
    ab_csv = os.path.join(RESULTS_DIR, "phase3_ablation_results.csv")
    with open(ab_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "config_id",
            "description",
            "overall_log_loss_mean",
            "overall_log_loss_std",
            "switching_log_loss_mean",
            "brier_mean",
            "accuracy_mean",
            "top_label_ece",
            "classwise_ece",
        ])
        for cfg_key, desc in ablation_order:
            runs = ablation_results[cfg_key]
            lls = [r.mean_log_loss for r in runs]
            sw_runs = [r for r in runs if r.opponent_name in ("switching", "switching_late")]
            sw_ll = statistics.mean(r.mean_log_loss for r in sw_runs)
            probs_all = [p for r in runs for p in r.predicted_probs]
            ys_all = [y for r in runs for y in r.true_indices]
            top_ece = reliability_bins(probs_all, ys_all, num_bins=10)["ece"][0]
            cw_ece = multiclass_calibration_metrics(probs_all, ys_all, num_bins=10)["classwise_ece"]
            writer.writerow([
                cfg_key,
                desc,
                f"{statistics.mean(lls):.6f}",
                f"{statistics.pstdev(lls):.6f}",
                f"{sw_ll:.6f}",
                f"{statistics.mean(r.mean_brier_score for r in runs):.6f}",
                f"{statistics.mean(r.mean_accuracy for r in runs):.6f}",
                f"{top_ece:.6f}",
                f"{cw_ece:.6f}",
            ])

    # 3. Switching adaptation plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, (opp_key, switch_t, title) in zip(
        axes,
        [
            ("switching", 50, "Early Regime Switch (t=50)"),
            ("switching_late", 150, "Late Regime Switch (t=150)"),
        ],
    ):
        for var_key, label, color in [
            ("fixed_weight_ensemble", "Fixed-Weight Ensemble", "#718096"),
            ("adaptive_no_detection", "Adaptive Ensemble (No PH)", "#2b6cb0"),
            ("adaptive_with_ph", "Adaptive Ensemble + Page-Hinkley", "#2f855a"),
        ]:
            curve = mean_curves[opp_key].get(var_key, [])
            if curve:
                ax.plot(range(len(curve)), curve, label=label, color=color)
        ax.axvline(switch_t, color="crimson", linestyle="--", label=f"Regime Switch (t={switch_t})")
        ax.set_xlabel("Observations")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("15-Step Rolling Log Loss (lower is better)")
    axes[1].legend(loc="best", fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "phase3_switching_adaptation.png"), dpi=150)
    plt.close(fig)

    # 4. Final 6-configuration Ablation Comparison plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    short_labels = ["A: Stat", "B: GRU", "C: GRU+Cal", "D: Adapt", "E: Adapt+Cal", "F: Full P3"]
    x_pos = list(range(len(ablation_order)))

    ov_lls = [statistics.mean(r.mean_log_loss for r in ablation_results[k]) for k, _ in ablation_order]
    sw_lls = [
        statistics.mean(
            r.mean_log_loss
            for r in ablation_results[k]
            if r.opponent_name in ("switching", "switching_late")
        )
        for k, _ in ablation_order
    ]
    eces = []
    for k, _ in ablation_order:
        runs = ablation_results[k]
        probs_all = [p for r in runs for p in r.predicted_probs]
        ys_all = [y for r in runs for y in r.true_indices]
        eces.append(reliability_bins(probs_all, ys_all, num_bins=10)["ece"][0])

    width = 0.36
    ax1.bar([x - width / 2 for x in x_pos], ov_lls, width=width, label="All 8 Opponents", color="#2b6cb0")
    ax1.bar([x + width / 2 for x in x_pos], sw_lls, width=width, label="Switching Opponents", color="#dd6b20")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(short_labels, rotation=15, ha="right")
    ax1.set_ylabel("Mean Prequential Log Loss (lower is better)")
    ax1.set_title("Ablation Study: Predictive Log Loss Across Configurations A-F")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend()

    ax2.bar(x_pos, eces, width=0.5, color="#2f855a")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(short_labels, rotation=15, ha="right")
    ax2.set_ylabel("Top-Label ECE (lower is better)")
    ax2.set_title("Ablation Study: Calibration Error (Top-Label ECE)")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "phase3_ablation_comparison.png"), dpi=150)
    plt.close(fig)

    return cp_csv, ab_csv


def main() -> None:
    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(
            f"Missing GRU checkpoint at {CKPT_PATH}. Run `python -m experiments.gru_experiments` first."
        )

    t0 = time.perf_counter()
    gru_model, _ = load_gru_checkpoint(CKPT_PATH)
    cfg = Config(legal_numbers=tuple(range(1, 11)))

    print("1. Fitting validation temperatures on disjoint seeds (26..29)...", flush=True)
    val_sims = _generate_trajectories(VAL_SEEDS, NUM_STEPS, prefix="p3ab_val")
    gru_scaler, ens_scaler = fit_validation_temperatures(gru_model, val_sims, cfg)

    print("2. Evaluating 6-configuration ablation & change-point study on unseen test seeds (52..61)...", flush=True)
    test_sims = _generate_trajectories(TEST_SEEDS, NUM_STEPS, prefix="p3ab_test")
    ablation_results, cp_records, mean_curves = run_ablation_and_changepoint_experiments(
        gru_model, gru_scaler, ens_scaler, test_sims, cfg
    )

    cp_csv, ab_csv = export_csvs_and_plots(ablation_results, cp_records, mean_curves)
    elapsed = time.perf_counter() - t0

    print(f"\nCompleted in {elapsed:.1f}s.")
    print(f"Change-Point CSV : {cp_csv}")
    print(f"Ablation CSV     : {ab_csv}\n")

    print(f"{'Config':<28} | {'All LL':<9} | {'Switch LL':<10} | {'Brier':<9} | {'Tie-Acc':<9} | {'Top-ECE':<9}")
    print("-" * 86)
    for cfg_key in (
        "A_stat_only_baseline",
        "B_gru_frozen_uncal",
        "C_gru_frozen_calibrated",
        "D_adaptive_ensemble_uncal",
        "E_adaptive_ensemble_cal",
        "F_full_phase3_pipeline",
    ):
        runs = ablation_results[cfg_key]
        sw_runs = [r for r in runs if r.opponent_name in ("switching", "switching_late")]
        probs_all = [p for r in runs for p in r.predicted_probs]
        ys_all = [y for r in runs for y in r.true_indices]
        top_ece = reliability_bins(probs_all, ys_all, num_bins=10)["ece"][0]
        print(
            f"{cfg_key:<28} | "
            f"{statistics.mean(r.mean_log_loss for r in runs):<9.4f} | "
            f"{statistics.mean(r.mean_log_loss for r in sw_runs):<10.4f} | "
            f"{statistics.mean(r.mean_brier_score for r in runs):<9.4f} | "
            f"{statistics.mean(r.mean_accuracy for r in runs):<9.4f} | "
            f"{top_ece:<9.4f}"
        )


if __name__ == "__main__":
    main()