from __future__ import annotations

import csv
import math
import os
import statistics
from typing import Dict, List, Sequence, Tuple

from hand_cricket_engine import Config
from src.adaptation.changepoint import PageHinkleyDetector
from src.evaluation.evaluator import evaluate_predictors_on_sequence
from src.models.ensemble import AdaptiveEnsemblePredictor, build_adaptive_ensemble_components
from src.models.gru_model import load_gru_checkpoint
from src.simulation.opponents import build_default_opponents
from src.simulation.simulator import simulate_sequence

VAL_SEEDS: Sequence[int] = tuple(range(26, 30))
NUM_STEPS: int = 300
CKPT_PATH = os.path.join("outputs", "models", "best_gru.pt")
OUT_CSV = os.path.join("outputs", "results", "phase3_ph_tuning.csv")

SWITCH_POINTS: Dict[str, int] = {
    "switching": 50,
    "switching_late": 150,
}

# Candidate grids tuned for multiclass log-loss scale
DELTAS: Tuple[float, ...] = (0.05, 0.15, 0.25, 0.40)
THRESHOLDS: Tuple[float, ...] = (5.0, 8.0, 12.0, 16.0, 20.0)
MIN_INSTANCES: Tuple[int, ...] = (20, 35)
LOSS_CAPS: Tuple[float | None, ...] = (None, 3.0)


def collect_validation_loss_streams() -> Dict[str, List[Tuple[int, List[float]]]]:
    """Run AdaptiveEnsemblePredictor once on validation seeds and cache per-step log-loss streams."""
    gru_model, _ = load_gru_checkpoint(CKPT_PATH)
    cfg = Config(legal_numbers=tuple(range(1, 11)))
    ens = AdaptiveEnsemblePredictor(
        build_adaptive_ensemble_components(gru_model=gru_model, config=cfg, online_lr=5e-4),
        eta=0.25,
        decay=0.95,
        min_weight=0.01,
        config=cfg,
        display_name="adaptive_ensemble",
    )

    streams: Dict[str, List[Tuple[int, List[float]]]] = {}
    for seed in VAL_SEEDS:
        for opp_name, opponent in build_default_opponents(seed=seed).items():
            sim = simulate_sequence(
                opponent=opponent,
                num_steps=NUM_STEPS,
                seed=seed,
                session_id=f"ph_tune_{opp_name}_s{seed}",
            )
            res = evaluate_predictors_on_sequence([ens], sim)["adaptive_ensemble"]
            streams.setdefault(opp_name, []).append((seed, list(res.step_log_losses)))
    return streams


def evaluate_config(
    streams: Dict[str, List[Tuple[int, List[float]]]],
    delta: float,
    threshold: float,
    min_instances: int,
    loss_cap: float | None,
) -> Dict[str, float]:
    det_hits = 0
    det_total = 0
    delays: List[int] = []
    sw_false_alarms: List[int] = []
    stat_false_alarms: List[int] = []

    for opp_name, runs in streams.items():
        switch_t = SWITCH_POINTS.get(opp_name)
        for _seed, losses in runs:
            det = PageHinkleyDetector(
                delta=delta,
                threshold=threshold,
                min_instances=min_instances,
                reset_on_detect=True,
            )
            events: List[int] = []
            for t, loss in enumerate(losses):
                val = min(loss, loss_cap) if loss_cap is not None else loss
                if det.update(val, step_index=t):
                    events.append(t)

            if switch_t is not None:
                det_total += 1
                post = [t for t in events if t >= switch_t]
                if post:
                    det_hits += 1
                    delays.append(post[0] - switch_t)
                sw_false_alarms.append(len([t for t in events if t < switch_t]))
            else:
                stat_false_alarms.append(len(events))

    det_rate = det_hits / max(det_total, 1)
    mean_delay = statistics.mean(delays) if delays else float("inf")
    mean_sw_fa = statistics.mean(sw_false_alarms) if sw_false_alarms else 0.0
    mean_stat_fa = statistics.mean(stat_false_alarms) if stat_false_alarms else 0.0

    # Composite score: prioritize high detection rate & near-zero stationary false alarms
    score = det_rate - 0.15 * mean_stat_fa - 0.10 * mean_sw_fa - 0.002 * (mean_delay if math.isfinite(mean_delay) else 100.0)
    return {
        "det_rate": det_rate,
        "mean_delay": mean_delay,
        "mean_sw_fa": mean_sw_fa,
        "mean_stat_fa": mean_stat_fa,
        "score": score,
    }


def main() -> None:
    print("Collecting cached validation log-loss streams (seeds 26..29)...", flush=True)
    streams = collect_validation_loss_streams()

    rows: List[Dict[str, object]] = []
    for loss_cap in LOSS_CAPS:
        for min_inst in MIN_INSTANCES:
            for delta in DELTAS:
                for threshold in THRESHOLDS:
                    metrics = evaluate_config(streams, delta, threshold, min_inst, loss_cap)
                    rows.append({
                        "delta": delta,
                        "threshold": threshold,
                        "min_instances": min_inst,
                        "loss_cap": "none" if loss_cap is None else f"{loss_cap:.1f}",
                        **metrics,
                    })

    rows.sort(key=lambda r: float(r["score"]), reverse=True)

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "delta",
            "threshold",
            "min_instances",
            "loss_cap",
            "det_rate",
            "mean_delay",
            "mean_sw_fa",
            "mean_stat_fa",
            "score",
        ])
        for r in rows:
            delay_str = f"{float(r['mean_delay']):.2f}" if math.isfinite(float(r["mean_delay"])) else "N/A"
            writer.writerow([
                r["delta"],
                r["threshold"],
                r["min_instances"],
                r["loss_cap"],
                f"{float(r['det_rate']):.3f}",
                delay_str,
                f"{float(r['mean_sw_fa']):.3f}",
                f"{float(r['mean_stat_fa']):.3f}",
                f"{float(r['score']):.4f}",
            ])

    print(f"Saved tuning grid to {OUT_CSV}\n")
    print(f"{'delta':<7} | {'thresh':<7} | {'min_n':<6} | {'cap':<5} | {'det_rate':<8} | {'delay':<7} | {'sw_fa':<6} | {'stat_fa':<7} | {'score':<7}")
    print("-" * 82)
    for r in rows[:15]:
        delay_str = f"{float(r['mean_delay']):.1f}" if math.isfinite(float(r["mean_delay"])) else "N/A"
        print(
            f"{float(r['delta']):<7.2f} | "
            f"{float(r['threshold']):<7.1f} | "
            f"{int(r['min_instances']):<6d} | "
            f"{str(r['loss_cap']):<5} | "
            f"{float(r['det_rate']):<8.2f} | "
            f"{delay_str:<7} | "
            f"{float(r['mean_sw_fa']):<6.2f} | "
            f"{float(r['mean_stat_fa']):<7.2f} | "
            f"{float(r['score']):<7.4f}"
        )


if __name__ == "__main__":
    main()