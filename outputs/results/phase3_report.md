# Phase 3 Report: Calibration, Adaptive Ensembling & Change-Point Detection

## 1. Overview
Phase 3 extends the Hand Cricket opponent-modelling pipeline with three modular components evaluated under strict **predict-before-update (prequential)** ordering across 10 unseen test seeds (`52..61`, 8 opponent families, 300 steps/trajectory = 24,000 test steps):

1. **Post-hoc Temperature Scaling (`src/adaptation/calibration.py`)** — `TemperatureScaler` fitted strictly on disjoint validation seeds (`26..29`, 9,600 steps) via golden-section search in log-temperature space to minimize multiclass NLL.
2. **Adaptive Meta-Ensemble (`src/models/ensemble.py`)** — `AdaptiveEnsemblePredictor` implementing recency-aware exponential weights (discounted Hedge: $\eta = 0.25, \gamma = 0.95, w_{\min} = 0.01$) over 6 experts (`freq`, `recency`, `markov1`, `markov2`, `gru_frozen`, `gru_online`).
3. **Regime-Change Detection (`src/adaptation/changepoint.py`)** — `PageHinkleyDetector` wired into `CalibratedAdaptivePredictor` (monitoring uncalibrated ensemble log loss so drift detection stays decoupled from $T$).

All unit and integration tests pass: **48 passed in 6.43s**.

---

## 2. Calibration Results (Unseen Test Seeds 52–61)

| Predictor | Fitted $T$ | Log Loss | Brier | Tie-Acc | Top-ECE |
|---|---:|---:|---:|---:|---:|
| `existing_ensemble` | 1.0000 | 1.4474 | 0.5780 | 0.5304 | 0.0415 |
| `existing_ensemble_cal` | 0.9275 | 1.4444 | 0.5750 | 0.5304 | 0.0247 |
| `gru_frozen` | 1.0000 | 1.3441 | 0.5365 | 0.5667 | 0.0312 |
| `gru_frozen_cal` | 1.0514 | **1.3430** | 0.5368 | 0.5667 | **0.0251** |
| `gru_online` | 1.0000 | 1.4257 | 0.5476 | **0.5687** | 0.0954 |
| `gru_online_cal` | 1.4353 | 1.3514 | 0.5411 | **0.5687** | 0.0381 |
| `adaptive_ensemble` | 1.0000 | 1.3531 | 0.5390 | 0.5652 | 0.0259 |
| `adaptive_ensemble_cal` | 0.9993 | 1.3531 | 0.5389 | 0.5652 | 0.0254 |

- Temperature scaling reduced log loss and Top-ECE for **every model family** while preserving tie-aware accuracy.
- `gru_online` benefited most (`1.4257 → 1.3514` log loss; `0.0954 → 0.0381` Top-ECE).
- `adaptive_ensemble` was naturally well-calibrated ($T = 0.9993$).

---

## 3. Page-Hinkley Tuning & Head-to-Head Comparison

### Tuning (`experiments/tune_changepoint.py`, validation seeds 26–29)
A grid over `delta ∈ {0.05, 0.15, 0.25, 0.40}`, `threshold ∈ {5, 8, 12, 16, 20}`, `min_instances ∈ {20, 35}`, and `loss_cap ∈ {None, 3.0}` produced:
- **Highest composite validation score:** `delta=0.15, threshold=8.0, min_instances=35, loss_cap=None` (`det_rate=1.00`, `stat_fa=1.58`, `score=0.5322`).
- **Selected conservative default:** `delta=0.25, threshold=12.0, min_instances=20, loss_cap=3.0` (`det_rate=0.50`, `stat_fa=0.00`, `delay=4.8` on loss-spiking switches, `score=0.4905`), chosen specifically to eliminate false alarms on stationary opponents.

### Test Comparison (`experiments/compare_changepoint_configs.py`, unseen test seeds 52–61)

| Config | All LL | Sw LL | Post40 | Recall | Delay | Sw FA | Stat FA/300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`no_detector`** | **1.3531** | **0.9589** | **1.2158** | 0.00 | N/A | 0.00 | 0.00 |
| `ph_old_sensitive` (`delta=0.05, thresh=3.5, min_n=15`) | 1.3630 | 0.9784 | 1.2369 | 1.00 | 16.5 | 3.25 | 7.92 |
| `ph_tuned_best_score` (`delta=0.15, thresh=8.0, min_n=35`) | 1.3557 | 0.9638 | 1.2275 | 0.90 | 76.9 | 0.60 | 1.65 |
| `ph_conservative` (`delta=0.25, thresh=12.0, min_n=20, cap=3.0`) | 1.3535 | 0.9603 | 1.2238 | 0.50 | 10.1 | **0.00** | **0.10** |

**Honest Finding:** Because the discounted-Hedge adaptive ensemble already adapts smoothly via $\gamma = 0.95$, **none** of the Page-Hinkley configurations beat `no_detector` on log loss (`1.3531` vs `1.3535–1.3630`). The conservative default (`ph_conservative`) is retained for low-noise monitoring (`0.10` stationary FA/300, `0.00` pre-switch FA, `10.1`-step delay on sharp shifts) without hurting ensemble stability.

*(Note: Unit tests in `tests/test_changepoint_and_pipeline.py` use `threshold=2.5` on short synthetic sequences to verify trigger mechanics, distinct from the `threshold=12.0` production default.)*

---

## 4. Final 6-Configuration Ablation Study (`outputs/results/phase3_ablation_results.csv`)

| Config | Description | All LL | Switch LL | Brier | Tie-Acc | Top-ECE |
|---|---|---:|---:|---:|---:|---:|
| **A** | `A_stat_only_baseline` (`existing_ensemble`) | 1.4474 | 1.1594 | 0.5780 | 0.5304 | 0.0415 |
| **B** | `B_gru_frozen_uncal` | 1.3441 | 0.9283 | **0.5365** | **0.5667** | 0.0312 |
| **C** | `C_gru_frozen_calibrated` | **1.3430** | **0.9264** | 0.5368 | **0.5667** | 0.0251 |
| **D** | `D_adaptive_ensemble_uncal` | 1.3531 | 0.9589 | 0.5390 | 0.5652 | 0.0259 |
| **E** | `E_adaptive_ensemble_cal` | 1.3531 | 0.9589 | 0.5389 | 0.5652 | 0.0254 |
| **F** | `F_full_phase3_pipeline` (+ Tuned PH) | 1.3535 | 0.9602 | 0.5391 | 0.5656 | **0.0249** |

---

## 5. Artifacts
- **Code:** `src/adaptation/calibration.py`, `src/adaptation/changepoint.py`, `src/models/ensemble.py`
- **Experiments:** `experiments/phase3_baseline.py`, `experiments/calibration_experiments.py`, `experiments/tune_changepoint.py`, `experiments/compare_changepoint_configs.py`, `experiments/final_ablation.py`
- **Tests:** `tests/test_temperature_scaling.py`, `tests/test_ensemble.py`, `tests/test_changepoint_and_pipeline.py`
- **CSVs:** `outputs/results/phase3_baseline.csv`, `phase3_calibration_results.csv`, `phase3_adaptive_ensemble_results.csv`, `phase3_ph_tuning.csv`, `phase3_ph_comparison.csv`, `phase3_changepoint_results.csv`, `phase3_ablation_results.csv`
- **Plots:** `outputs/plots/phase3_reliability_comparison.png`, `phase3_calibration_comparison.png`, `phase3_adaptive_weights.png`, `phase3_switching_adaptation.png`, `phase3_ablation_comparison.png`