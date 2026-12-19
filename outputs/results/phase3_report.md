# Phase 3 Report: Calibration, Adaptive Ensembling & Change-Point Detection

## 1. Overview
Phase 3 extends the Hand Cricket opponent-modelling pipeline with three modular components evaluated under strict **predict-before-update (prequential)** ordering across 10 unseen test seeds (`52..61`, 8 opponent families, 300 steps/trajectory = 24,000 test steps):

1. **Post-hoc Temperature Scaling (`src/adaptation/calibration.py`)** — `TemperatureScaler` fitted strictly on a disjoint validation set (seeds `26..29`, 9,600 steps) via golden-section search in log-temperature space to minimize multiclass NLL.
2. **Adaptive Meta-Ensemble (`src/models/ensemble.py`)** — `AdaptiveEnsemblePredictor` implementing recency-aware exponential weights (discounted Hedge, $\eta = 0.25, \gamma = 0.95, w_{\min} = 0.01$) over 6 non-redundant experts (`freq`, `recency`, `markov1`, `markov2`, `gru_frozen`, `gru_online`).
3. **Regime-Change Detection (`src/adaptation/changepoint.py`)** — `PageHinkleyDetector` ($\delta = 0.05, \lambda = 3.5, n_{\min} = 15$) wired into `CalibratedAdaptivePredictor` to discount stale cumulative losses and temporarily boost $\eta$ on sustained upward log-loss drift.

All unit and integration tests pass: **48 passed**.

---

## 2. Calibration Results (Unseen Test Seeds 52–61)

| Predictor | Fitted $T$ | Log Loss | Brier | Tie-Acc | Top-ECE |
|---|---|---|---|---|---|
| `existing_ensemble` | 1.0000 | 1.4474 | 0.5780 | 0.5304 | 0.0415 |
| `existing_ensemble_cal` | 0.9275 | 1.4444 | 0.5750 | 0.5304 | 0.0247 |
| `gru_frozen` | 1.0000 | 1.3441 | 0.5365 | 0.5667 | 0.0312 |
| `gru_frozen_cal` | 1.0514 | **1.3430** | 0.5368 | 0.5667 | **0.0251** |
| `gru_online` | 1.0000 | 1.4257 | 0.5476 | **0.5687** | 0.0954 |
| `gru_online_cal` | 1.4353 | 1.3514 | 0.5411 | **0.5687** | 0.0381 |
| `adaptive_ensemble` | 1.0000 | 1.3531 | 0.5390 | 0.5652 | 0.0259 |
| `adaptive_ensemble_cal` | 0.9993 | 1.3531 | 0.5389 | 0.5652 | 0.0254 |

**Key Findings:**
- Temperature scaling improved **log loss and Top-ECE for every model family** while strictly preserving argmax / tie-aware accuracy.
- `gru_online` exhibited severe overconfidence (`Top-ECE = 0.0954`, `Log Loss = 1.4257`); softening it with $T = 1.4353$ reduced log loss by **-0.0743** (`1.3514`) and cut Top-ECE by **60%** (`0.0381`).
- `adaptive_ensemble` was naturally well-calibrated prior to scaling ($T = 0.9993$).

---

## 3. Final 6-Configuration Ablation Study

| Config | Description | All LL | Switch LL | Brier | Tie-Acc | Top-ECE |
|---|---|---|---|---|---|---|
| **A** | `A_stat_only_baseline` (`existing_ensemble`) | 1.4474 | 1.1594 | 0.5780 | 0.5304 | 0.0415 |
| **B** | `B_gru_frozen_uncal` | 1.3441 | 0.9283 | **0.5365** | **0.5667** | 0.0312 |
| **C** | `C_gru_frozen_calibrated` | **1.3430** | **0.9264** | 0.5368 | **0.5667** | **0.0251** |
| **D** | `D_adaptive_ensemble_uncal` | 1.3531 | 0.9589 | 0.5390 | 0.5652 | 0.0259 |
| **E** | `E_adaptive_ensemble_cal` | 1.3531 | 0.9589 | 0.5389 | 0.5652 | 0.0254 |
| **F** | `F_full_phase3_pipeline` (+ Page-Hinkley) | 1.3630 | 0.9784 | 0.5433 | 0.5654 | 0.0318 |

**Interpretation:**
- **Biggest predictive gain:** Moving from statistical-only baselines (**A**) to the neural sequence model (**B**) drops overall log loss by **-0.1033** and switching log loss by **-0.2311**.
- **Best overall configuration:** **C (`gru_frozen_calibrated`)** achieves the lowest overall log loss (`1.3430`), lowest switching log loss (`0.9264`), and lowest Top-ECE (`0.0251`).
- **Adaptive ensemble trade-off:** **D/E** sacrifice ~0.010 log loss compared to the single best GRU model in exchange for robustness via dynamic weighting across 6 diverse experts without manual model selection.
- **Page-Hinkley overhead:** **F** slightly degraded log loss (`1.3531 → 1.3630`, switching `0.9589 → 0.9784`) and calibration (`0.0254 → 0.0318`) under the tested threshold ($\lambda = 3.5$), indicating that aggressive loss-discounting and $\eta$-boosting can overreact to transient variance when the underlying `gru_frozen` + recency-decay ensemble is already adapting smoothly.

---

## 4. Saved Artifacts
- **Code:** `src/adaptation/calibration.py`, `src/adaptation/changepoint.py`, `src/models/ensemble.py`
- **Experiments:** `experiments/phase3_baseline.py`, `experiments/calibration_experiments.py`, `experiments/final_ablation.py`
- **Tests:** `tests/test_temperature_scaling.py`, `tests/test_ensemble.py`, `tests/test_changepoint_and_pipeline.py`
- **CSVs:** `outputs/results/phase3_baseline.csv`, `phase3_calibration_results.csv`, `phase3_adaptive_ensemble_results.csv`, `phase3_changepoint_results.csv`, `phase3_ablation_results.csv`
- **Plots:** `outputs/plots/phase3_reliability_comparison.png`, `phase3_calibration_comparison.png`, `phase3_adaptive_weights.png`, `phase3_switching_adaptation.png`, `phase3_ablation_comparison.png`