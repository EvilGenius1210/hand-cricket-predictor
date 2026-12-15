# Hand-Cricket Opponent Modeling Agent

An adaptive Hand-Cricket agent that learns an opponent's playing patterns and predicts their next move (1–10). The project explores statistical learning, sequence modelling, probability calibration, online adaptation, and interpretable opponent profiles.

> **Current status:** Phase 1 — statistical baselines and simulation benchmarking — is complete. The next planned milestone is a GRU-based sequence predictor.

## Table of Contents

- [Project Overview](#project-overview)
- [Phase 1 Results](#phase-1-results)
- [Experimental Methodology](#experimental-methodology)
- [Repository Structure](#repository-structure)
- [Setup](#setup)
- [Running Experiments](#running-experiments)
- [Running Tests](#running-tests)
- [Project Roadmap](#project-roadmap)
- [Limitations](#limitations)

## Project Overview

In Hand Cricket, a player chooses a number from 1 to 10. This project models the opponent's number-selection behaviour and estimates a probability distribution over their next move.

The predictor is separated from the agent's decision-making strategy. Its responsibility is to estimate:

\[
P(X_{t+1}=k\mid\text{history and context}),\quad k\in\{1,\ldots,10\}
\]

The long-term objective is to build an opponent-modelling system that can:

- Learn player-specific tendencies from observed moves.
- Recognise sequential patterns and reactions to the agent's previous move.
- Adapt when an opponent changes their behaviour.
- Produce calibrated probability estimates rather than just a single guessed number.
- Explain predictions using evidence from the opponent's history.

## Phase 1 Results

Phase 1 establishes a reproducible simulation and evaluation baseline before introducing neural models.

### Predictors Compared

Six predictors are evaluated on identical simulated observation sequences:

1. **Uniform:** Assigns equal probability to all ten numbers.
2. **Frequency:** Estimates probabilities from observed move frequencies.
3. **Recency:** Gives more weight to recent observations.
4. **Markov-1:** Conditions the next-move distribution on the previous opponent move.
5. **Markov-2:** Conditions on the previous two opponent moves.
6. **Existing Ensemble:** Combines the existing engine's component predictions.

### Aggregate Benchmark

The following results are aggregate means across eight synthetic opponent types and ten seeds.

| Predictor | Log Loss ↓ | Multiclass Brier ↓ | Tie-aware Accuracy ↑ |
|---|---:|---:|---:|
| **Existing Ensemble** | **1.4560** | **0.5814** | **52.79%** |
| Markov-1 | 1.7195 | 0.6480 | 45.16% |
| Recency | 1.7547 | 0.7390 | 30.18% |
| Frequency | 1.7770 | 0.7474 | 29.84% |
| Markov-2 | 1.8398 | 0.6649 | 45.25% |
| Uniform | 2.3026 | 0.9000 | 10.00% |

Lower log loss and Brier scores are better; higher accuracy is better.

The existing ensemble achieves the strongest aggregate result on all three reported metrics. Individual models still perform best in certain opponent regimes, motivating a more adaptive approach in later phases.

### Benchmark Plots

Generated plots are saved under `outputs/plots/`:

- `phase1_log_loss_comparison.png` — aggregate log-loss comparison.
- `phase1_brier_comparison.png` — aggregate Brier-score comparison.
- `phase1_performance_by_opponent.png` — performance across opponent types.
- `phase1_learning_curves.png` — rolling log loss, including early and late behaviour switches.
- `phase1_reliability_diagram.png` — pooled top-label reliability for the frequency and existing-ensemble predictors.

### Exported Data

Generated CSV files are saved under `outputs/results/`:

- `phase1_raw_runs.csv` — one row per opponent, predictor, and seed.
- `phase1_summary_by_opponent.csv` — per-opponent summary statistics.
- `phase1_calibration_by_opponent.csv` — per-opponent top-label and classwise ECE.

## Experimental Methodology

The Phase 1 benchmark uses:

- **8 synthetic opponent configurations:** random, biased, repetitive, alternating, reactive, switching, switching_late, and mixed.
- **10 seeds:** 42–51.
- **300 observations** per opponent and seed.
- **6 predictors** evaluated on identical observation sequences.
- **Prequential evaluation:** each predictor makes a prediction before the current observed move is used to update its state.

This produces 80 simulated opponent runs, 480 predictor-run evaluations, and 24,000 simulated observations.

### Evaluation Metrics

- **Log Loss:** Evaluates the probability assigned to the move that actually occurred.
- **Multiclass Brier Score:** Measures squared error across the full ten-class probability distribution.
- **Accuracy:** Uses expected top-1 credit when multiple classes tie for the highest predicted probability. If the true class is one of \(m\) tied maxima, that observation receives \(1/m\) credit. This avoids arbitrarily favouring the first class for uniform or tied predictions.
- **Top-label ECE:** Compares confidence in the most likely class with empirical top-1 accuracy across confidence bins.
- **Classwise ECE:** Evaluates calibration separately for each class and averages across classes.

The reliability diagram pools predictions across all opponent types and seeds. The calibration CSV reports ECE separately for each opponent type. These are different aggregations and should not be compared as though they were calculated over the same pooled sample.

## Repository Structure

```text
hand-cricket-agent/
├── hand_cricket_engine.py
├── interactive_hand_cricket.py
├── experiments/
│   └── predictor_comparison.py
├── src/
│   ├── models/
│   ├── simulation/
│   └── evaluation/
├── tests/
├── outputs/
│   ├── results/
│   └── plots/
├── requirements.txt
├── pyproject.toml
└── README.md
```

- `hand_cricket_engine.py`: Existing hand-cricket engine and player-profile logic.
- `interactive_hand_cricket.py`: Interactive game interface.
- `experiments/`: Benchmark and experiment scripts.
- `src/models/`: Predictor implementations and statistical baselines.
- `src/simulation/`: Synthetic opponents and game simulation.
- `src/evaluation/`: Prequential evaluation and metrics.
- `tests/`: Automated tests.
- `outputs/`: Generated benchmark results and figures.

## Setup

The project requires Python 3.10 or newer.

### Windows (PowerShell)

Clone the repository:

```powershell
git clone https://github.com/EvilGenius12/hand-cricket-agent.git
cd hand-cricket-agent
```

Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies required for the current Phase 1 benchmark and tests:

```powershell
python -m pip install --upgrade pip
python -m pip install numpy matplotlib pytest
```

> PyTorch is intended for the upcoming GRU phase. Install a build compatible with your operating system, Python version, and CPU/GPU setup using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) when beginning that phase.

## Running Experiments

From the repository root, with the virtual environment activated:

```powershell
python -m experiments.predictor_comparison
```

The script runs the simulation benchmark and regenerates CSV files in `outputs/results/` and plots in `outputs/plots/`.

## Running Tests

Run the automated test suite from the repository root:

```powershell
pytest -q
```

## Project Roadmap

| Phase | Focus | Main Deliverables |
|---|---|---|
| **1 — Complete** | Simulation, testing, statistical baselines | Synthetic opponents, prequential evaluation, benchmark CSVs and plots |
| **2 — Next** | GRU sequence prediction | PyTorch fundamentals, sequence preprocessing, GRU predictor, comparison with statistical baselines |
| **3** | Calibration and adaptive ensemble | Temperature scaling, multiplicative-weights/fixed-share adaptation, ablation experiments |
| **4** | HMM and Bayesian Online Changepoint Detection | Latent strategy-state estimates, online shift detection, adaptation analysis |
| **5** | Explainability and graphical interface | Evidence-based pattern explanations and a Tkinter game interface |
| **6** | Integration and presentation | Full evaluation suite, final documentation, reproducible results, and technical demo |

The planned target is to complete the project by **23 December 2026**. Later phases are planned work; their models and features should not be interpreted as already implemented.

## Limitations

- The benchmark uses **synthetic opponents**, not a dataset of real human players. Results demonstrate behaviour under the implemented simulation assumptions and do not establish real-world human prediction accuracy.
- Random opponents are inherently unpredictable; the uniform predictor is an important reference baseline.
- Aggregate metrics can hide differences between opponent types. Consult the per-opponent CSV and performance plot alongside the overall averages.
- Calibration depends on the binning and aggregation method. The reliability diagram is pooled across all simulated observations, whereas the calibration CSV contains opponent-specific values.
- The reported tie-aware accuracy is an expected-credit convention for tied maximum probabilities, not ordinary deterministic argmax accuracy.

## Project

**Repository:** [EvilGenius12/hand-cricket-agent](https://github.com/EvilGenius12/hand-cricket-agent)
