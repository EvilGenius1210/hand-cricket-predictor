from __future__ import annotations

import csv
import math
import os
import statistics
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

from hand_cricket_engine import Config
from src.adaptation.changepoint import PageHinkleyDetector
from src.models.ensemble import build_adaptive_ensemble_components
from src.models.gru_model import load_gru_checkpoint
from src.simulation.opponents import build_default_opponents
from src.simulation.simulator import simulate_sequence

TEST_SEEDS: Sequence[int] = tuple(range(52, 62))
NUM_STEPS: int = 300
EPSILON: float = 1e-12
CKPT_PATH = os.path.join("outputs", "models", "best_gru.pt")
OUT_CSV = os.path.join("outputs", "results", "phase3_ph_comparison.csv")

SWITCH_POINTS: Dict[str, int] = {
    "switching": 50,
    "switching_late": 150,
}

PH_CONFIGS: List[Tuple[str, Optional[Dict[str, object]]]] = [
    ("no_detector", None),
    (
        "ph_old_sensitive",
        {"delta": 0.05, "threshold": 3.5, "min_instances": 15, "loss_cap": None},
    ),
    (
        "ph_tuned_best_score",
        {"delta": 0.15, "threshold": 8.0, "min_instances": 35, "loss_cap": None},
    ),
    (
        "ph_conservative",
        {"delta": 0.25, "threshold": 12.0, "min_instances": 20, "loss_cap": 3.0},
    ),
]


def _recompute_weights(
    discounted_losses: List[float],
    eta: float,
    min_weight: float,
) -> List[float]:
    m = len(discounted_losses)
    if eta == 0.0:
        return [1.0 / m] * m
    scaled = [-eta * loss for loss in discounted_losses]
    max_u = max(scaled)
    exps = [math.exp(u - max_u) for u in scaled]
    denom = sum(exps)
    raw_w = [e / denom for e in exps]
    floor_mass = m * min_weight
    if floor_mass > 0.0:
        w = [(1.0 - floor_mass) * val + min_weight for val in raw_w]
    else:
        w = raw_w
    s = sum(w)
    return [val / s for val in w]


def _simulate_ph_on_cached_probs(
    step_comp_probs: List[List[List[float]]],
    true_indices: List[int],
    ph_params: Optional[Dict[str, object]],
    eta: float = 0.25,
    decay: float = 0.95,
    min_weight: float = 0.01,
    loss_discount: float = 0.25,
    lr_multiplier: float = 2.0,
    boost_steps: int = 10,
) -> Tuple[List[float], List[int]]:
    """
    Exact fast replay of AdaptiveEnsemblePredictor + PageHinkleyDetector on
    pre-recorded per-step component probability vectors (zero PyTorch overhead).
    """
    m = len(step_comp_probs[0])
    disc_losses = [0.0] * m
    weights = [1.0 / m] * m
    boost_eta: Optional[float] = None
    boost_rem = 0

    detector = None if ph_params is None else PageHinkleyDetector(**ph_params)  # type: ignore[arg-type]
    step_losses: List[float] = []
    events: List[int] = []

    for t, (comp_probs, y) in enumerate(zip(step_comp_probs, true_indices)):
        # Predict-before-update ensemble probability for the true class
        p_y = sum(weights[i] * comp_probs[i][y] for i in range(m))
        ens_loss = -math.log(max(p_y, EPSILON))
        step_losses.append(ens_loss)

        # Update discounted cumulative losses & weights
        for i in range(m):
            c_loss = -math.log(max(comp_probs[i][y], EPSILON))
            disc_losses[i] = decay * disc_losses[i] + c_loss

        curr_eta = boost_eta if (boost_rem > 0 and boost_eta is not None) else eta
        weights = _recompute_weights(disc_losses, curr_eta, min_weight)

        if boost_rem > 0:
            boost_rem -= 1
            if boost_rem == 0:
                boost_eta = None

        # Update Page-Hinkley detector on uncalibrated ensemble log loss
        if detector is not None and detector.update(ens_loss, step_index=t):
            events.append(t)
            disc_losses = [loss * loss_discount for loss in disc_losses]
            weights = _recompute_weights(disc_losses, curr_eta, min_weight)
            if boost_steps > 0 and eta > 0.0:
                boost_eta = eta * lr_multiplier
                boost_rem = boost_steps

    return step_losses, events


def main() -> None:
    t0 = time.perf_counter()
    gru_model, _ = load_gru_checkpoint(CKPT_PATH)
    cfg = Config(legal_numbers=tuple(range(1, 11)))
    legal_index = {val: idx for idx, val in enumerate(cfg.legal_numbers)}

    # Build the 6 component predictors ONCE
    components = build_adaptive_ensemble_components(gru_model=gru_model, config=cfg, online_lr=5e-4)

    all_lls: Dict[str, List[float]] = defaultdict(list)
    sw_lls: Dict[str, List[float]] = defaultdict(list)
    post40_lls: Dict[str, List[float]] = defaultdict(list)
    det_hits: Dict[str, int] = defaultdict(int)
    det_total: Dict[str, int] = defaultdict(int)
    delays: Dict[str, List[int]] = defaultdict(list)
    sw_fa: Dict[str, List[int]] = defaultdict(list)
    stat_fa: Dict[str, List[int]] = defaultdict(list)

    total_runs = len(TEST_SEEDS) * 8
    run_idx = 0

    for seed in TEST_SEEDS:
        for opp_name, opponent in build_default_opponents(seed=seed).items():
            run_idx += 1
            if run_idx % 8 == 0 or run_idx == total_runs:
                elapsed = time.perf_counter() - t0
                print(f"  Evaluated {run_idx}/{total_runs} trajectories ({elapsed:.1f}s elapsed)", flush=True)

            sim = simulate_sequence(
                opponent=opponent,
                num_steps=NUM_STEPS,
                seed=seed,
                session_id=f"phcmp_{opp_name}_s{seed}",
            )

            for comp in components:
                comp.reset()

            # Single forward/update pass over the 6 components
            step_comp_probs: List[List[List[float]]] = []
            true_indices: List[int] = []
            for step in sim.steps:
                ctx = getattr(step, "context", None)

                opp_mv = next(
                    (
                        getattr(step, name)
                        for name in ("opponent_action", "opp_move", "opp_action", "opponent_move", "move", "target")
                        if hasattr(step, name)
                    ),
                    None,
                )
                if opp_mv is None:
                    raise AttributeError(
                        f"Could not find opponent move field on StepRecord. "
                        f"Available fields: {list(vars(step).keys())}"
                    )

                my_mv = next(
                    (
                        getattr(step, name)
                        for name in ("my_move", "agent_move", "agent_action", "player_move")
                        if hasattr(step, name)
                    ),
                    None,
                )

                probs_at_t = [comp.predict(ctx) for comp in components]
                step_comp_probs.append(probs_at_t)
                true_indices.append(legal_index[opp_mv])
                for comp in components:
                    comp.update(opp_mv, context=ctx, my_move=my_mv)

            switch_t = SWITCH_POINTS.get(opp_name)

            # Instantaneous replay for all 4 Page-Hinkley configs
            for cfg_name, ph_params in PH_CONFIGS:
                step_losses, events = _simulate_ph_on_cached_probs(
                    step_comp_probs,
                    true_indices,
                    ph_params,
                )
                mean_ll = sum(step_losses) / len(step_losses)
                all_lls[cfg_name].append(mean_ll)

                if switch_t is not None:
                    sw_lls[cfg_name].append(mean_ll)
                    window = step_losses[switch_t : min(switch_t + 40, NUM_STEPS)]
                    post40_lls[cfg_name].append(sum(window) / len(window))

                    det_total[cfg_name] += 1
                    post = [t for t in events if t >= switch_t]
                    if post:
                        det_hits[cfg_name] += 1
                        delays[cfg_name].append(post[0] - switch_t)
                    sw_fa[cfg_name].append(len([t for t in events if t < switch_t]))
                else:
                    stat_fa[cfg_name].append(len(events))

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "config",
            "overall_log_loss",
            "switching_log_loss",
            "post_switch_40_log_loss",
            "detection_recall",
            "mean_delay_steps",
            "mean_sw_pre_switch_fa",
            "mean_stat_fa_per_300",
        ])
        print(
            f"\n{'Config':<22} | {'All LL':<7} | {'Sw LL':<7} | {'Post40':<7} | "
            f"{'Recall':<7} | {'Delay':<6} | {'Sw FA':<6} | {'Stat FA/300':<11}"
        )
        print("-" * 92)
        for cfg_name, _ in PH_CONFIGS:
            ov = statistics.mean(all_lls[cfg_name])
            sw = statistics.mean(sw_lls[cfg_name])
            p40 = statistics.mean(post40_lls[cfg_name])
            rec = det_hits[cfg_name] / max(det_total[cfg_name], 1)
            d_mean = statistics.mean(delays[cfg_name]) if delays[cfg_name] else float("nan")
            d_str = f"{d_mean:.1f}" if math.isfinite(d_mean) else "N/A"
            s_fa = statistics.mean(sw_fa[cfg_name])
            st_fa = statistics.mean(stat_fa[cfg_name])
            writer.writerow([
                cfg_name,
                f"{ov:.6f}",
                f"{sw:.6f}",
                f"{p40:.6f}",
                f"{rec:.3f}",
                d_str,
                f"{s_fa:.3f}",
                f"{st_fa:.3f}",
            ])
            print(
                f"{cfg_name:<22} | {ov:<7.4f} | {sw:<7.4f} | {p40:<7.4f} | "
                f"{rec:<7.2f} | {d_str:<6} | {s_fa:<6.2f} | {st_fa:<11.2f}"
            )

    print(f"\nSaved comparison to {OUT_CSV} in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()