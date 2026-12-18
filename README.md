# Adaptive Hand-Cricket Opponent Modelling Agent

An adaptive machine learning system that learns opponent behaviour in Hand Cricket and predicts their next move using statistical models and neural sequence learning.

**Project goal:** Build an opponent-modelling agent that learns from observed gameplay, predicts a probability distribution over the opponent's next move (1–10), and uses those predictions to support better in-game decisions.

**Repository:** [EvilGenius12/hand-cricket-agent](https://github.com/EvilGenius12/hand-cricket-agent)

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Formulation](#2-problem-formulation)
3. [System Architecture](#3-system-architecture)
4. [Machine Learning Models](#4-machine-learning-models)
5. [Experimental Environment](#5-experimental-environment)
6. [Evaluation Methodology](#6-evaluation-methodology)
7. [Results](#7-results)
8. [Visualisations](#8-visualisations)
9. [Installation](#9-installation)
10. [Running the Project](#10-running-the-project)
11. [Repository Structure](#11-repository-structure)
12. [Limitations](#12-limitations)
13. [Development Roadmap](#13-development-roadmap)

---

## 1. Project Overview

Hand Cricket is a game in which two players simultaneously select a number from 1 to 10.

- If both players select the same number, the batter is dismissed.
- Otherwise, the batter scores the number of runs they selected.

Although the game appears simple, predicting an opponent's behaviour introduces an interesting machine learning problem.

An opponent may:
- Prefer certain numbers over others.
- Repeat or alternate between numbers.
- React to the agent's previous move.
- Change their strategy during a match.
- Combine multiple behavioural patterns.

This project approaches the problem as **sequential opponent modelling**.

Rather than simply guessing the opponent's next number, the system learns a probability distribution over all ten possible moves.

The project separates three important components:

1. **Opponent modelling:** Learns behavioural patterns from historical observations.
2. **Prediction:** Estimates the probability of each possible next move.
3. **Decision-making:** Uses the predicted probabilities to select an appropriate action.

The primary focus is developing and evaluating the opponent-modelling component.

## 2. Problem Formulation

At each time step, the agent observes the opponent's previous moves and the current game context.

The predictor estimates:

$$
P(O_{t+1}=k \mid H_t,C_t)
$$

where:

- \(O_{t+1}\) is the opponent's next move.
- \(H_t\) is the history of previously observed moves.
- \(C_t\) is the current game context.
- \(k \in \{1,2,\ldots,10\}\) represents a possible opponent move.

The output is a probability distribution:

$$
\hat{P}_{t+1} =
\begin{bmatrix}
P(O_{t+1}=1) & \cdots & P(O_{t+1}=10)
\end{bmatrix}
$$

subject to:

$$
\sum_{k=1}^{10}P(O_{t+1}=k)=1
$$

The model therefore estimates uncertainty instead of committing to a single prediction.

This distinction is important because an opponent may change their behaviour or select moves unpredictably.

## 3. System Architecture

The project separates prediction, strategy and evaluation.

```text
                 Hand Cricket Game
                        |
                        v
                Observed Game History
                        |
                        v
              Opponent Modelling System
                        |
          +-------------+-------------+
          |             |             |
          v             v             v
       Frequency     Markov         GRU
       Models        Models        Model
          |             |             |
          +-------------+-------------+
                        |
                        v
              Probability Distribution
                  over Moves 1–10
                        |
                        v
                Strategy Engine
                        |
                        v
                 Selected Action
                        |
                        v
                 Next Observation
                        |
                        +----> Model Update
```

The architecture allows different prediction models to be evaluated independently and compared using the same evaluation framework.

## 4. Machine Learning Models

### Phase 1 — Statistical Prediction Models

The first phase establishes statistical baselines.

| Model | Description |
|---|---|
| Uniform | Assigns equal probability to all ten possible moves. |
| Frequency | Estimates probabilities using historical move frequencies. |
| Recency | Gives greater importance to recent observations using exponential decay. |
| Markov-1 | Conditions predictions on the opponent's previous move. |
| Markov-2 | Conditions predictions on the previous two opponent moves. |
| Existing Ensemble | Combines multiple components of the original prediction engine. |

These models establish a baseline for determining whether more complex sequential models provide meaningful improvements.

### Phase 2 — GRU-Based Sequence Modelling

The second phase introduces a neural network based on the **Gated Recurrent Unit (GRU)** architecture.

A GRU is a recurrent neural network designed to learn dependencies in sequential data.

Unlike basic frequency models, it can learn patterns from sequences of previous moves and their associated context.

The implemented model includes:

- Categorical embeddings for move representations.
- A GRU layer for sequential processing.
- Game-context features.
- A fully connected output layer producing ten logits.
- Softmax to convert logits into a probability distribution.

The network is trained using multiclass cross-entropy loss.

Two variants are evaluated:

**Frozen GRU**

The trained model's parameters remain fixed during the test sequence. It continues making predictions using the observations available to it, without gradient-based parameter updates.

**Online GRU**

The model updates its parameters as new observations become available.

The comparison investigates whether online neural learning improves performance during gameplay.

### Future Modelling Approaches

The planned later phases explore:

- Probability calibration and adaptive ensemble learning.
- Hidden Markov Models for latent behavioural regimes.
- Bayesian Online Changepoint Detection for identifying behavioural changes.
- Explainable opponent profiles.

## 5. Experimental Environment

Since collecting a sufficiently large dataset of real Hand Cricket players is difficult, the project uses controlled synthetic opponents.

### Synthetic Opponent Families

Eight opponent archetypes are implemented.

| Opponent | Behaviour |
|---|---|
| Random | Selects moves randomly. |
| Biased | Favours particular numbers. |
| Repetitive | Frequently repeats a preferred number. |
| Alternating | Alternates between two preferred numbers. |
| Reactive | Conditions its next move on the agent's previous move. |
| Switching | Changes its behaviour during a sequence. |
| Switching Late | Changes behaviour later in a sequence. |
| Mixed | Combines multiple behavioural patterns. |

These archetypes test different aspects of opponent modelling, including stationary behaviour, temporal dependencies, reactivity and non-stationarity.

### Simulation Design

The simulator generates continuous sequences of observations.

Each observation contains information such as:

- Opponent move.
- Agent move.
- Current innings and role.
- Score and target.
- Wickets remaining.
- Opponent metadata.

The simulator also handles innings transitions and resets the relevant game state while preserving the continuous observation sequence used for benchmarking.

### Reproducibility

Random seeds are used to make experiments reproducible.

**Phase 1:**
- 8 opponent families.
- 10 seeds (42–51).
- 300 observations per seed and opponent.
- 24,000 total observations.

**Phase 2:**
- Training seeds: 10–25.
- Test seeds: 52–61.
- 8 opponent families in the primary benchmark.
- 300 observations per test sequence.

Training and test seeds are disjoint in the primary Phase 2 experiment.

## 6. Evaluation Methodology

### Prequential Evaluation

The project follows a strict **predict-before-update** evaluation protocol.

For every observation:

1. **Predict:** Generate a probability distribution using only previously available information.
2. **Evaluate:** Compare the prediction with the actual opponent move.
3. **Update:** Reveal the observation and update the predictor.

Formally:

$$
\hat{P}_t=f(H_{<t},C_t)
$$

The model must produce its prediction before observing the current opponent move.

This prevents information leakage from the observation being predicted.

### Data Splitting

The primary Phase 2 experiment uses chronological training and validation windows within the training trajectories.

Hyperparameter selection is performed using validation loss.

The final primary benchmark is evaluated on separate test seeds (52–61).

A separate held-out opponent-family experiment is also implemented. It excludes the Switching and Switching Late families from both training and hyperparameter selection, then evaluates the selected model on those excluded families.

This provides a more demanding test of generalisation to unseen behavioural regimes.

### Evaluation Metrics

| Metric | Purpose | Preferred Direction |
|---|---|---|
| Log Loss | Measures the probability assigned to the actual observed move. | Lower |
| Multiclass Brier Score | Measures squared error across the ten-class probability distribution. | Lower |
| Tie-aware Accuracy | Measures expected top-1 accuracy, accounting for tied maximum probabilities. | Higher |
| Top-label ECE | Measures calibration between prediction confidence and empirical accuracy. | Lower |
| Classwise ECE | Evaluates calibration separately across move classes. | Lower |

Log loss is the primary metric used for comparing predictive performance.

### Why Probability Metrics Matter

A predictor that assigns 90% probability to an incorrect move should be penalised more heavily than one that assigns 15% probability to the same incorrect move.

This is why probability-based metrics are more informative than accuracy alone.

The project evaluates not only whether the most likely move is correct, but also whether the predicted probabilities are useful and reliable.

## 7. Results

### Phase 1 — Statistical Baseline Benchmark

Phase 1 establishes the performance of six statistical predictors across eight synthetic opponent families.

Key observations:

- Markov models perform particularly well against alternating opponents.
- The existing ensemble performs strongly against reactive and switching behaviours.
- Frequency-based approaches perform competitively against biased and repetitive opponents.
- Random opponents remain difficult to predict, as expected.
- Uniform prediction provides an important reference baseline.

The results demonstrate that different behavioural patterns require different modelling approaches. No single simple statistical model is best in every environment.

The full numerical results are available in:

`outputs/results/phase1_summary_by_opponent.csv`

Additional calibration results are available in:

`outputs/results/phase1_calibration_by_opponent.csv`

### Phase 2 — GRU Benchmark

The frozen GRU is compared against the existing statistical ensemble across eight opponent families.

**Mean prequential log loss (lower is better):**

| Opponent | Existing Ensemble | Frozen GRU |
|---|---:|---:|
| Alternating | 0.792 | **0.596** |
| Biased | **2.013** | 2.027 |
| Mixed | 1.984 | **1.801** |
| Random | **2.320** | 2.377 |
| Reactive | 1.168 | **1.155** |
| Repetitive | 0.982 | **0.941** |
| Switching | 1.027 | **0.780** |
| Switching Late | 1.292 | **1.076** |

Across the eight opponent families, the frozen GRU achieves approximately **7.1% lower equally weighted mean log loss** than the existing ensemble.

It outperforms the ensemble on six of the eight opponent families.

#### Key Findings

**1. Stronger sequential pattern recognition**

The GRU performs particularly well against alternating opponents, suggesting that it learns useful temporal patterns from move sequences.

**2. Improved performance against changing behaviour**

The GRU achieves substantial improvements against both switching opponent families in the primary benchmark.

**3. Greater complexity does not guarantee better predictions**

The statistical ensemble remains competitive against biased opponents, while the uniform predictor outperforms the GRU against random opponents.

**4. Online learning is not automatically beneficial**

The frozen GRU achieves a lower equally weighted mean log loss than the online GRU in the primary benchmark.

This suggests that updating neural network parameters after every observation can introduce instability rather than consistently improving predictions.

#### Held-Out Opponent Generalisation

A separate experiment evaluates whether the GRU can generalise to opponent families excluded from training and hyperparameter selection.

The experiment excludes:
- Switching.
- Switching Late.

The corrected experiment must be rerun before its results are treated as final. The currently committed held-out results are preliminary and should not be interpreted as independent zero-shot generalisation evidence.

The experiment and its outputs are maintained in `experiments/gru_experiments.py` and `outputs/results/`.

## 8. Visualisations

All generated figures are stored in `outputs/plots/`.

### Phase 1

**Overall Log Loss Comparison**

![Phase 1 Log Loss Comparison](outputs/plots/phase1_log_loss_comparison.png)

**Performance Across Opponent Families**

![Phase 1 Performance Heatmap](outputs/plots/phase1_performance_by_opponent.png)

**Learning and Adaptation Curves**

![Phase 1 Learning Curves](outputs/plots/phase1_learning_curves.png)

**Probability Reliability Diagram**

![Phase 1 Reliability Diagram](outputs/plots/phase1_reliability_diagram.png)

### Phase 2

**GRU Training and Validation Loss**

![Phase 2 Training Validation Curve](outputs/plots/phase2_training_validation_curve.png)

**Statistical Models vs GRU**

![Phase 2 Log Loss Comparison](outputs/plots/phase2_log_loss_comparison.png)

**Performance Across Opponent Families**

![Phase 2 Performance Heatmap](outputs/plots/phase2_performance_by_opponent.png)

**Adaptation to Behavioural Changes**

![Phase 2 Switching Adaptation](outputs/plots/phase2_switching_adaptation.png)

The corresponding CSV files in `outputs/results/` contain the numerical results used to generate the figures.

## 9. Installation

### Requirements

- Python 3.10 or newer.
- Git.
- pip.
- PyTorch-compatible environment.

### Clone the Repository

```bash
git clone https://github.com/EvilGenius12/hand-cricket-agent.git
cd hand-cricket-agent
```

### Create a Virtual Environment

**Windows PowerShell:**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The requirements file includes NumPy, Matplotlib, pytest and PyTorch.

The current requirements configuration uses the PyTorch CPU package index. For other hardware configurations, consult the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## 10. Running the Project

Run commands from the repository root with the virtual environment activated.

### Phase 1 — Statistical Benchmark

```powershell
python -m experiments.predictor_comparison
```

### Phase 2 — Full GRU Experiments

```powershell
python -m experiments.gru_experiments
```

This runs the GRU hyperparameter search, primary benchmark and held-out opponent-family experiment.

### Phase 2 — Held-Out Experiment Only

```powershell
python -m experiments.gru_experiments --heldout-only
```

This runs the independent held-out opponent-family experiment and exports its results.

### Run Automated Tests

```powershell
pytest -q
```

Experiment outputs are written to:

- `outputs/results/` — CSV files containing experiment results.
- `outputs/plots/` — Generated comparison, learning and calibration plots.
- `outputs/models/` — Saved model checkpoints.

## 11. Repository Structure

```text
hand-cricket-agent/
│
├── hand_cricket_engine.py
├── interactive_hand_cricket.py
│
├── src/
│   ├── models/
│   │   ├── statistical.py
│   │   ├── gru_model.py
│   │   ├── ensemble.py
│   │   └── hmm_model.py
│   │
│   ├── adaptation/
│   │   ├── calibration.py
│   │   └── changepoint.py
│   │
│   ├── evaluation/
│   │   ├── evaluator.py
│   │   └── metrics.py
│   │
│   ├── simulation/
│   │   ├── opponents.py
│   │   └── simulator.py
│   │
│   └── game/
│       ├── strategy.py
│       └── gui.py
│
├── experiments/
│   ├── predictor_comparison.py
│   ├── gru_experiments.py
│   ├── calibration_experiments.py
│   ├── hmm_experiments.py
│   └── final_ablation.py
│
├── tests/
│   ├── test_calibration.py
│   ├── test_gru.py
│   ├── test_integration.py
│   ├── test_models.py
│   └── test_simulator.py
│
├── outputs/
│   ├── models/
│   ├── results/
│   └── plots/
│
├── pyproject.toml
├── requirements.txt
└── README.md
```

Some modules and experiment scripts listed above are planned components and may not yet be implemented.

## 12. Limitations

Despite promising benchmark results, several limitations remain.

**Synthetic evaluation**

The current benchmarks use simulated opponents rather than a large dataset of real human players.

**Behavioural assumptions**

Synthetic opponents follow predefined rules. Human players may exhibit more complicated, inconsistent or context-dependent behaviour.

**Unpredictability**

Random behaviour cannot be reliably inferred from historical patterns. More complex models can sometimes perform worse than a uniform predictor.

**Generalisation**

Strong performance on known opponent families does not guarantee generalisation to unseen behavioural regimes.

**Probability calibration**

Calibration is evaluated through reliability and ECE metrics, but dedicated post-hoc calibration methods remain part of the planned development.

**Computational cost**

Neural models introduce additional training and inference costs compared with simpler statistical predictors.

Consequently, results should be interpreted as evidence of performance under the implemented simulation assumptions rather than a guarantee of real-world prediction accuracy.

## 13. Development Roadmap

| Phase | Focus | Status |
|---|---|---|
| 1 | Statistical opponent modelling and benchmarking | Complete |
| 2 | GRU-based sequence modelling | Implemented; final verification in progress |
| 3 | Probability calibration and adaptive ensemble learning | Planned |
| 4 | HMMs and Bayesian Online Changepoint Detection | Planned |
| 5 | Explainable opponent profiles and graphical interface | Planned |
| 6 | Full integration, ablation studies and final evaluation | Planned |

### Completed Milestones

- [x] Build the Hand Cricket simulation environment.
- [x] Implement statistical prediction baselines.
- [x] Implement eight synthetic opponent archetypes.
- [x] Establish a prequential evaluation framework.
- [x] Benchmark statistical predictors.
- [x] Implement GRU-based sequence prediction.
- [x] Integrate game-context features.
- [x] Implement chronological training and validation.
- [x] Implement model checkpointing and early stopping.
- [x] Compare frozen and online GRU variants.
- [x] Generate benchmark CSVs and visualisations.

### Upcoming Milestones

- [ ] Finalise and independently verify held-out opponent-family experiments.
- [ ] Complete Phase 2 testing and documentation.
- [ ] Implement probability calibration.
- [ ] Develop an adaptive ensemble.
- [ ] Explore latent behavioural regimes using HMMs.
- [ ] Implement Bayesian Online Changepoint Detection.
- [ ] Develop explainable opponent profiles.
- [ ] Integrate the complete system into an interactive game.
- [ ] Conduct final ablation studies and evaluation.

**Target project completion: 23 December 2026.**

---

## Project Information

| Category | Details |
|---|---|
| Project | Adaptive Hand-Cricket Opponent Modelling Agent |
| Domain | Machine Learning, Sequential Modelling, Game AI |
| Language | Python |
| Neural Network Framework | PyTorch |
| Numerical Computing | NumPy |
| Visualisation | Matplotlib |
| Testing | pytest |
| Repository | [EvilGenius12/hand-cricket-agent](https://github.com/EvilGenius12/hand-cricket-agent) |

The central goal of this project is not simply to build a model that predicts the next number, but to investigate how different machine learning approaches learn, adapt to and generalise across changing opponent behaviours.