# Hand Cricket Opponent Modelling Agent

### Learning, predicting and adapting to an opponent's behaviour through machine learning.

An adaptive opponent-modelling system for Hand Cricket that combines statistical learning, sequential neural networks and probability-based evaluation to predict an opponent's next move.

**Statistical Learning · GRU Networks · Sequential Prediction · Game AI**

[View Repository](https://github.com/EvilGenius12/hand-cricket-agent)

---

## Overview

What if an AI could learn how you play Hand Cricket?

Not just identify your favourite number, but recognise patterns in your decisions, understand how you react to its moves, and detect when you change your strategy?

This project explores that problem by building a machine learning agent that learns from an opponent's gameplay history and predicts the probability of their next move.

Rather than relying on a single prediction algorithm, the system investigates multiple approaches:

- Statistical models that learn from move frequencies and historical patterns.
- Markov models that capture sequential dependencies.
- Recurrent neural networks that learn more complex temporal patterns.
- Adaptive approaches designed to handle changing opponent behaviour.

The central focus is **opponent modelling**, not simply building a playable Hand Cricket game.

The project evaluates how different models learn, adapt and generalise across controlled opponent behaviours.

---

## 1. The Problem

Hand Cricket is a two-player game in which both players simultaneously choose a number from 1 to 10.

- If both players choose the same number, the batter is dismissed.
- Otherwise, the batter scores the number they selected.

Although the rules are simple, an opponent's behaviour can be surprisingly complex.

A player might:

- Repeatedly choose a preferred number.
- Alternate between two numbers.
- React to the opponent's previous move.
- Change their strategy halfway through a match.
- Combine several behavioural patterns.

A useful agent should learn these tendencies from observations rather than rely on hardcoded assumptions.

### The Prediction Objective

At each time step, the system estimates the probability of every possible opponent move:

$$
P(O_{t+1}=k\mid H_t,C_t)
$$

where:

- $O_{t+1}$ is the opponent's next move.
- $H_t$ is the history of previously observed moves.
- $C_t$ is the current game context.
- $k\in\{1,2,\ldots,10\}$ represents a possible opponent move.

The output is a ten-class probability distribution:

$$
\hat{\mathbf p}_{t+1}
=
[p_1,p_2,\ldots,p_{10}]
$$

subject to:

$$
\sum_{k=1}^{10}p_k=1
$$

The model does not simply return a guessed number. It estimates how likely each possible move is.

This is important because an opponent may be uncertain, inconsistent or unpredictable.

### Prediction Is Not Decision-Making

The project treats these as separate problems:

| Component | Responsibility |
|---|---|
| Opponent Model | Learns patterns from the opponent's behaviour. |
| Predictor | Estimates probabilities for the next move. |
| Strategy Engine | Uses those probabilities to select an action. |
| Evaluation System | Measures predictive performance and adaptation. |

This separation allows different prediction models to be compared without changing the game strategy.

---

## 2. System Architecture

The overall system follows an observe–predict–act–update cycle.

```text
                  HAND CRICKET GAME
                         |
                         v
                 OBSERVED GAMEPLAY
                         |
                         v
                 OPPONENT HISTORY
                         |
                         v
               OPPONENT MODELLING
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
      Statistical     Markov          Neural
       Models         Models          Models
          |              |              |
          +--------------+--------------+
                         |
                         v
               PROBABILITY DISTRIBUTION
                    OVER MOVES 1–10
                         |
                         v
                  STRATEGY ENGINE
                         |
                         v
                  SELECTED ACTION
                         |
                         v
                  NEXT OBSERVATION
                         |
                         +----> MODEL UPDATE
```

The prediction system uses a common probability-output interface. This makes it possible to benchmark different algorithms under the same simulation and evaluation conditions.

---

## 3. Machine Learning Approaches

The project is developed incrementally, beginning with interpretable statistical baselines and progressing towards neural sequence modelling.

### Phase 1 — Statistical Opponent Modelling

The first phase establishes a benchmark using six prediction approaches.

| Model | Learning Approach |
|---|---|
| Uniform | Assigns equal probability to all ten moves. |
| Frequency | Estimates probabilities from observed move frequencies. |
| Recency | Gives more importance to recent observations using exponential decay. |
| Markov-1 | Conditions predictions on the opponent's previous move. |
| Markov-2 | Conditions predictions on the previous two opponent moves. |
| Existing Ensemble | Combines multiple components of the original prediction engine. |

These models capture different types of behaviour.

For example, a frequency model can identify a preferred number, whereas a Markov model can learn that a particular move tends to follow another move.

The ensemble provides a statistical baseline against which more complex approaches can be evaluated.

### Phase 2 — GRU-Based Sequence Modelling

The second phase introduces a neural sequence model based on the **Gated Recurrent Unit (GRU)** architecture.

A GRU is a type of recurrent neural network designed to learn dependencies in sequential data.

Unlike basic frequency models, it can learn patterns from sequences of previous moves and associated game context.

The implemented architecture includes:

- Categorical embeddings for move representations.
- A GRU network for processing sequential information.
- Game-context features.
- A fully connected output layer producing ten logits.
- Softmax to convert the logits into a probability distribution.

The network is trained using multiclass cross-entropy loss.

#### Frozen and Online Variants

Two GRU variants are evaluated.

**Frozen GRU**

The trained model's parameters remain fixed throughout the test sequence. It can use newly observed information as input, but does not perform gradient-based parameter updates during evaluation.

**Online GRU**

The model updates its parameters as new observations become available.

Comparing these variants investigates whether online neural learning improves prediction or introduces instability.

### Future Modelling Extensions

| Approach | Intended Purpose |
|---|---|
| Probability Calibration | Improve the reliability of predicted probabilities. |
| Adaptive Ensemble | Dynamically combine multiple predictors. |
| Hidden Markov Models | Model hidden behavioural regimes. |
| Bayesian Online Changepoint Detection | Detect changes in opponent behaviour. |
| Explainable Opponent Profiles | Make learned behavioural patterns interpretable. |

These are planned extensions, not claims about completed functionality.

---

## 4. Experimental Environment

The project uses controlled synthetic opponents to evaluate different prediction approaches.

### Opponent Archetypes

Eight opponent families are currently implemented.

| Opponent | Behaviour |
|---|---|
| Random | Selects moves randomly. |
| Biased | Favours particular numbers. |
| Repetitive | Frequently repeats a preferred number. |
| Alternating | Alternates between two preferred numbers. |
| Reactive | Responds to the agent's previous move. |
| Switching | Changes behaviour during a sequence. |
| Switching Late | Changes behaviour later in a sequence. |
| Mixed | Combines multiple behavioural patterns. |

Each archetype tests a different aspect of opponent modelling.

For example:

- Frequency models should be useful when an opponent consistently favours certain numbers.
- Markov models should benefit from predictable sequential patterns.
- Reactive opponents test whether the system captures dependencies on the agent's actions.
- Switching opponents test how well the model handles non-stationary behaviour.
- Random opponents test whether the model can avoid inventing patterns where none exist.

### Reproducible Simulation

Random seeds are used to make experiments reproducible.

**Phase 1 benchmark**

| Parameter | Value |
|---|---:|
| Opponent families | 8 |
| Seeds | 10 (42–51) |
| Observations per seed and opponent | 300 |
| Total observations | 24,000 |
| Predictors | 6 |

**Phase 2 benchmark**

| Parameter | Value |
|---|---:|
| Opponent families | 8 |
| Training seeds | 10–25 |
| Test seeds | 52–61 |
| Observations per test sequence | 300 |

Training and test seeds are disjoint in the primary Phase 2 experiment.

---

## 5. Evaluation Methodology

A central design principle is that a model must never use information that would not have been available at prediction time.

### Prequential Evaluation

The project follows a strict **predict-before-update** protocol.

For every observation:

1. **Predict:** Generate a probability distribution using previously available information.
2. **Evaluate:** Compare the prediction with the actual opponent move.
3. **Update:** Reveal the observation and update the predictor.

In notation:

$$
\hat{\mathbf p}_t=f(H_{<t},C_t)
$$

The prediction must be generated before observing the current opponent move.

This prevents the model from using the answer to predict itself.

### Training, Validation and Testing

The primary GRU experiment separates training, validation and testing.

- Training data is used to learn model parameters.
- Validation data is used for hyperparameter selection and early stopping.
- Test data is reserved for final performance evaluation.

The final test seeds are not used for model selection.

### Held-Out Opponent-Family Evaluation

A separate experiment investigates generalisation to opponent families not encountered during training.

The experiment holds out:

- Switching.
- Switching Late.

Both families are excluded from training and hyperparameter selection.

Five candidate GRU configurations are evaluated using validation data from the remaining six opponent families. The selected model is then evaluated on the held-out families using separate test trajectories.

This provides a more demanding test than evaluating on unseen seeds from familiar opponent families.

### Evaluation Metrics

| Metric | What It Measures | Preferred Direction |
|---|---|---|
| Log Loss | Penalty for assigning low probability to the actual move. | Lower |
| Multiclass Brier Score | Squared error across the ten-class distribution. | Lower |
| Tie-aware Accuracy | Top-1 accuracy with equal credit distributed across tied maximum-probability classes. | Higher |
| Top-label ECE | Calibration between confidence and empirical accuracy. | Lower |
| Classwise ECE | Calibration quality evaluated separately for each move class. | Lower |

**Why log loss matters**

Suppose two models make the same incorrect prediction.

- Model A assigns the actual move probability 0.30.
- Model B assigns the actual move probability 0.01.

Model B should be penalised more heavily because it was much more confident in its incorrect prediction.

This is why probability-based evaluation is central to this project.

---

## 6. Experimental Results

### Phase 1 — Statistical Baselines

Phase 1 establishes the benchmark for statistical opponent modelling.

The experiments demonstrate that different models perform differently depending on the opponent's behaviour.

Key observations:

- Markov models capture sequential patterns that simple frequency models cannot.
- Recency-based approaches give greater importance to recent behaviour.
- The existing ensemble provides a strong statistical comparison baseline.
- Random behaviour remains difficult to predict.
- No single simple predictor is best across every opponent family.

The complete numerical results are available in:

- `outputs/results/phase1_summary_by_opponent.csv`
- `outputs/results/phase1_calibration_by_opponent.csv`

### Phase 2 — Primary GRU Benchmark

The frozen GRU is compared against the existing statistical ensemble across eight opponent families.

**Mean prequential log loss — lower is better.**

| Opponent | Existing Ensemble | Frozen GRU | Better Model |
|---|---:|---:|---|
| Alternating | 0.792 | **0.596** | GRU |
| Biased | **2.013** | 2.027 | Ensemble |
| Mixed | 1.984 | **1.801** | GRU |
| Random | **2.320** | 2.377 | Ensemble |
| Reactive | 1.168 | **1.155** | GRU |
| Repetitive | 0.982 | **0.941** | GRU |
| Switching | 1.027 | **0.780** | GRU |
| Switching Late | 1.292 | **1.076** | GRU |

Across the eight opponent families, the frozen GRU achieves approximately **7.1% lower equally weighted mean log loss** than the existing ensemble.

It outperforms the ensemble on six of the eight opponent families.

#### Key Findings

**1. The GRU learns useful sequential patterns.**

The largest improvements occur against alternating and mixed opponents, suggesting that the model benefits from learning patterns across sequences rather than relying only on simple historical frequencies.

**2. The GRU performs well against changing behaviour in the primary benchmark.**

Both switching families show substantial improvements over the statistical ensemble.

**3. More complex models are not automatically better.**

The ensemble remains competitive against biased opponents, while uniform prediction outperforms the GRU against random opponents.

This is an important result: a model should not force patterns onto behaviour that is genuinely random.

**4. Online learning is not automatically beneficial.**

The frozen GRU achieves a lower equally weighted mean log loss than the online GRU in the primary benchmark.

This motivates further investigation into learning rates, update frequency and stability during online adaptation.

### Phase 2 — Held-Out Opponent-Family Generalisation

To investigate whether the GRU can generalise beyond behavioural patterns encountered during training, a separate experiment excludes Switching and Switching Late from both training and hyperparameter selection.

Five candidate configurations are evaluated:

| Configuration | Sequence Length | Hidden Dimension | Layers | Context |
|---|---:|---:|---:|---|
| ctx_s8_h32_l1 | 8 | 32 | 1 | Yes |
| ctx_s16_h32_l1 | 16 | 32 | 1 | Yes |
| ctx_s16_h64_l1 | 16 | 64 | 1 | Yes |
| ctx_s24_h64_l2 | 24 | 64 | 2 | Yes |
| noctx_s16_h32_l1 | 16 | 32 | 1 | No |

The selected configuration is:

**ctx_s24_h64_l2**

- Sequence length: 24
- Embedding dimension: 24
- Hidden dimension: 64
- GRU layers: 2
- Context: Enabled
- Parameters: 49,036
- Best epoch: 5
- Six-family validation log loss: 1.585051

#### Held-Out Test Results

Mean log loss; lower is better.

| Predictor | Switching | Switching Late |
|---|---:|---:|
| Existing Ensemble | **1.0269** | **1.2920** |
| Frequency | 1.5358 | 1.8248 |
| GRU Frozen | 2.2169 | 2.1888 |
| GRU Online | 1.4812 | 1.6364 |
| Markov-1 | 1.0497 | 1.4623 |
| Markov-2 | 1.1024 | 1.5561 |
| Recency | 1.4267 | 1.5189 |
| Uniform | 2.3026 | 2.3026 |

#### Key Findings

**1. Frozen GRU struggles with unseen behavioural regimes.**

The frozen model performs poorly on both held-out families. Its predictions do not transfer reliably from the six training families to these unfamiliar behavioural patterns.

**2. Online learning improves adaptation.**

Online updates substantially improve the GRU's log loss:

- Switching: 2.2169 → 1.4812
- Switching Late: 2.1888 → 1.6364

New observations help the model adapt to unfamiliar opponents.

**3. Statistical models generalise better in this experiment.**

The existing ensemble achieves the best average held-out log loss, followed by Markov-1.

**4. Model complexity does not guarantee generalisation.**

The results demonstrate that a neural model can perform well on familiar behavioural families while struggling under distribution shift.

This is one of the most important findings of Phase 2: retaining statistical predictors alongside neural models can be valuable when encountering unfamiliar opponents.

The numerical outputs are available in:

- `outputs/results/phase2_heldout_hyperparameter_search.csv`
- `outputs/results/phase2_heldout_opponent_generalization.csv`

---

## 7. Visual Results

The project generates plots to make model behaviour and experimental outcomes easier to interpret.

All figures are stored in `outputs/plots/`.

### Phase 1 — Statistical Modelling

**Predictive Performance**

![Phase 1 Log Loss Comparison](outputs/plots/phase1_log_loss_comparison.png)

Comparison of statistical predictors using log loss.

**Brier Score Comparison**

![Phase 1 Brier Score Comparison](outputs/plots/phase1_brier_comparison.png)

Compares the statistical predictors using multiclass Brier score. Lower values indicate better probabilistic predictions.

**Opponent-Specific Performance**

![Phase 1 Performance Heatmap](outputs/plots/phase1_performance_by_opponent.png)

Shows how different statistical approaches perform across the eight opponent families.

**Learning Curves**

![Phase 1 Learning Curves](outputs/plots/phase1_learning_curves.png)

Illustrates how prediction performance changes as more observations become available.

**Probability Calibration**

![Phase 1 Reliability Diagram](outputs/plots/phase1_reliability_diagram.png)

Compares predicted confidence against empirical accuracy.

### Phase 2 — Neural Sequence Modelling

**Training and Validation**

![Phase 2 Training Validation Curve](outputs/plots/phase2_training_validation_curve.png)

Shows training and validation loss across epochs, illustrating the model's learning behaviour and the importance of early stopping.

**Overall Performance**

![Phase 2 Log Loss Comparison](outputs/plots/phase2_log_loss_comparison.png)

Compares the GRU against statistical baselines. Error bars represent standard deviation across experimental runs, not confidence intervals.

**Performance by Opponent**

![Phase 2 Performance Heatmap](outputs/plots/phase2_performance_by_opponent.png)

Highlights where the neural model performs well and where simpler predictors remain competitive.

**Switching Adaptation**

![Phase 2 Switching Adaptation](outputs/plots/phase2_switching_adaptation.png)

Examines prediction behaviour around changes in opponent strategy.

The corresponding CSV files in `outputs/results/` contain the numerical results behind these figures.

---

## 8. Installation and Setup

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

For Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The project uses:

- PyTorch — neural network implementation and training.
- NumPy — numerical operations.
- Matplotlib — experiment visualisation.
- pytest — automated testing.

The current dependency configuration uses the PyTorch CPU package index. For CUDA or other hardware-specific installations, consult the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

---

## 9. Running Experiments

Run commands from the repository root with the virtual environment activated.

### Phase 1 — Statistical Benchmark

```powershell
python -m experiments.predictor_comparison
```

### Phase 2 — Full GRU Experiments

```powershell
python -m experiments.gru_experiments
```

### Phase 2 — Held-Out Opponent Experiment

```powershell
python -m experiments.gru_experiments --heldout-only
```

### Automated Tests

```powershell
pytest -q
```

Latest verified test result:

```text
32 passed in 7.75s
```

### Output Locations

| Directory | Contents |
|---|---|
| `outputs/results/` | CSV files containing experiment results. |
| `outputs/plots/` | Generated plots and visualisations. |
| `outputs/models/` | Model checkpoints generated locally when experiments run. This directory is not currently tracked in Git. |

The experiment code creates the checkpoint directory when needed. You should not expect a trained `.pt` checkpoint to be present immediately after cloning the repository.

## 10. Repository Structure

The tree below reflects the files and directories currently tracked in the repository. Some modules are placeholders for planned phases and are not implemented yet.

```text
hand-cricket-agent/
│
├── Hand-Cricket Opponent Modeling Agent.pdf
├── hand_cricket_engine.py
├── interactive_hand_cricket.py
├── requirements.txt
├── pyproject.toml
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── statistical.py
│   │   ├── gru_model.py
│   │   ├── ensemble.py                 # planned
│   │   └── hmm_model.py                # planned
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── evaluator.py
│   │   └── metrics.py
│   │
│   ├── simulation/
│   │   ├── __init__.py
│   │   ├── opponents.py
│   │   └── simulator.py
│   │
│   ├── adaptation/
│   │   ├── __init__.py
│   │   ├── calibration.py              # planned
│   │   └── changepoint.py              # planned
│   │
│   ├── explainability/
│   │   ├── __init__.py
│   │   └── explanations.py             # planned
│   │
│   └── game/
│       ├── __init__.py
│       ├── gui.py                      # planned
│       └── strategy.py                 # planned
│
├── experiments/
│   ├── .gitignore
│   ├── predictor_comparison.py
│   ├── gru_experiments.py
│   ├── calibration_experiments.py      # planned
│   ├── hmm_experiments.py              # planned
│   └── final_ablation.py               # planned
│
├── tests/
│   ├── test_models.py
│   ├── test_simulator.py
│   ├── test_gru.py
│   ├── test_calibration.py
│   └── test_integration.py
│
└── outputs/
    ├── results/                        # generated CSV results
    └── plots/                          # generated figures

# Generated locally; not currently tracked:
outputs/models/                         # trained model checkpoints
```

The `# planned` labels identify tracked placeholder files that are reserved for later development. They should not be interpreted as completed implementations.

The `outputs/models/` directory is created locally by experiment runs when checkpoints are saved; it is not part of the current committed repository tree.

## 11. Limitations and Future Work

The current results are promising, but several limitations should be considered.

### Synthetic Opponents

The experiments use simulated opponents rather than a large dataset of real human players.

The results therefore demonstrate performance under controlled behavioural assumptions, not guaranteed performance against real people.

### Behavioural Complexity

Synthetic opponents follow predefined rules. Human behaviour can be more inconsistent, context-dependent and difficult to model.

### Unpredictability

Random behaviour cannot be reliably inferred from historical patterns. A more complex model may sometimes perform worse than a simple uniform predictor.

### Generalisation

Good performance on known opponent families does not guarantee generalisation to unseen behavioural regimes.

The held-out opponent experiment demonstrates this limitation.

### Calibration

The project evaluates probability calibration, but dedicated calibration techniques remain part of future development.

### Computational Cost

Neural models require additional training and inference resources compared with simpler statistical approaches.

These trade-offs are important when deciding whether a more complex model is actually useful.

---

## 12. Development Roadmap

| Phase | Objective | Status |
|---|---|---|
| 1 | Statistical opponent modelling and benchmarking | Complete |
| 2 | GRU-based sequence modelling and evaluation | Complete |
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
- [x] Implement training, validation and checkpointing.
- [x] Compare frozen and online GRU variants.
- [x] Implement independent held-out opponent-family selection.
- [x] Evaluate generalisation to unseen opponent families.
- [x] Generate benchmark CSVs and visualisations.
- [x] Pass the automated test suite.

### Upcoming Milestones

- [ ] Implement probability calibration.
- [ ] Develop an adaptive ensemble.
- [ ] Explore HMM-based behavioural modelling.
- [ ] Implement Bayesian Online Changepoint Detection.
- [ ] Develop explainable opponent profiles.
- [ ] Integrate the complete system into an interactive game.
- [ ] Conduct final ablation studies.

**Target project completion: 23 December 2026.**

---

## Project Information

| Field | Details |
|---|---|
| Project | Hand Cricket Opponent Modelling Agent |
| Domain | Machine Learning, Sequential Modelling, Game AI |
| Language | Python |
| Neural Network Framework | PyTorch |
| Numerical Computing | NumPy |
| Visualisation | Matplotlib |
| Testing | pytest |
| Repository | [EvilGenius12/hand-cricket-agent](https://github.com/EvilGenius12/hand-cricket-agent) |

---

### The Bigger Picture

This project is not simply about predicting which number an opponent will choose next.

It is an exploration of how different machine learning approaches can learn behavioural patterns, quantify uncertainty, adapt to changing strategies and generalise beyond the data on which they were trained.

The ultimate goal is to build an agent that does not merely react to an opponent's last move, but develops a useful model of how that opponent plays.