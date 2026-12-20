# Hand-Cricket Opponent Modelling Agent

### An adaptive machine learning agent that learns how an opponent plays and predicts their next move.

**Machine Learning · Statistical Modelling · GRU Networks · Sequential Prediction · Probability Calibration · Adaptive Learning · Game AI**

[**Official Repository — EvilGenius1210/hand-cricket-predictor**](https://github.com/EvilGenius1210/hand-cricket-predictor)

---

## 1. Project Overview

What if an AI could learn how you play Hand Cricket?

Not just identify your favourite number, but recognise patterns in your decisions, understand how you react to the opponent's previous move, and detect when you change your strategy?

This project explores that problem by building a machine learning agent that learns from an opponent's gameplay history and predicts the probability of their next move.

The system progresses through three major development phases:

- **Phase 1 — Statistical Opponent Modelling:** Establishing interpretable statistical baselines and a reproducible simulation environment.
- **Phase 2 — Neural Sequence Modelling:** Introducing GRU-based prediction to learn temporal patterns and evaluating generalisation to unseen opponent behaviours.
- **Phase 3 — Calibration and Adaptive Learning:** Improving probability reliability, combining multiple predictors dynamically and investigating behavioural changes through change-point detection.

The central focus is **opponent modelling**, rather than simply building a playable Hand Cricket game.

---

## 2. The Problem

### Hand Cricket

In Hand Cricket, both players simultaneously choose a number from 1 to 10.

- If both players choose the same number, the batter is dismissed.
- Otherwise, the batter scores the number they selected.

An opponent's behaviour can be surprisingly complex. A player might:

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
\mathbf{p}_{t+1}=
[p_1,p_2,\ldots,p_{10}]
$$

subject to:

$$
\sum_{k=1}^{10}p_k=1
$$

The model does not simply return a guessed number. It estimates how likely each possible move is.

### Prediction vs Decision-Making

The project separates prediction from strategy.

| Component | Responsibility |
|---|---|
| Opponent Model | Learns patterns from the opponent's behaviour. |
| Predictor | Estimates probabilities for the next move. |
| Strategy Engine | Uses predictions to select an action. |
| Evaluation System | Measures predictive performance and adaptation. |

This separation allows different prediction algorithms to be compared without changing the game strategy.

---

## 3. System Architecture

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
     Statistical      Markov         Neural
      Models          Models         Models
         |              |              |
         +--------------+--------------+
                        |
                        v
               ADAPTIVE ENSEMBLE
                        |
                        v
              PROBABILITY CALIBRATION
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

# 4. Phase 1 — Statistical Opponent Modelling

The first phase establishes the statistical foundation of the project.

It introduces the simulation environment, synthetic opponent archetypes, statistical prediction models and a prequential evaluation framework.

### 4.1 Statistical Prediction Models

Six prediction approaches are evaluated.

| Model | Learning Approach |
|---|---|
| Uniform | Assigns equal probability to all ten moves. |
| Frequency | Estimates probabilities from observed move frequencies. |
| Recency | Gives more importance to recent observations using exponential decay. |
| Markov-1 | Conditions predictions on the opponent's previous move. |
| Markov-2 | Conditions on the previous two opponent moves. |
| Existing Ensemble | Combines multiple components of the original prediction engine. |

These models capture different types of behaviour.

For example, a frequency model can identify a preferred number, whereas a Markov model can learn that a particular move tends to follow another move.

### 4.2 Statistical Modelling Concepts

**Frequency modelling**

The frequency model estimates the probability of a move from the opponent's historical move counts.

A smoothed estimate can be expressed as:

$$
P(X=k)=
\frac{N_k+\alpha}
{N+\alpha K}
$$

where:

- $N_k$ is the number of times move $k$ was observed.
- $N$ is the total number of observations.
- $K=10$ is the number of legal moves.
- $\alpha$ is the smoothing parameter.

Smoothing prevents a move that has not yet appeared from receiving an absolute probability of zero.

**Recency modelling**

Older observations are gradually discounted so that recent behaviour has greater influence.

An exponential decay factor can be written as:

$$
g=0.5^{1/h}
$$

where $h$ is the half-life.

**Markov modelling**

Markov models capture sequential dependencies.

A first-order model estimates:

$$
P(X_t\mid X_{t-1})
$$

A second-order model estimates:

$$
P(X_t\mid X_{t-1},X_{t-2})
$$

These models are particularly useful when an opponent follows predictable sequences.

### 4.3 Synthetic Opponent Environment

Eight opponent configurations are implemented.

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

Each opponent tests a different aspect of opponent modelling.

- Frequency models should help against opponents with preferred numbers.
- Markov models should help against predictable sequences.
- Reactive opponents test whether the model captures dependencies on the agent's actions.
- Switching opponents test how well the system handles changing behaviour.
- Random opponents test whether the system can avoid inventing patterns where none exist.

### 4.4 Simulation and Reproducibility

The simulation environment supports both continuous sequences and complete Hand Cricket matches.

The sequence simulator provides controlled trajectories for statistical and neural experiments.

The match simulator supports game-context information such as:

- Innings.
- Batting or bowling role.
- Current score.
- Target.
- Wickets remaining.
- Previous AI move.

Random seeds make experiments reproducible.

**Phase 1 benchmark configuration**

| Parameter | Value |
|---|---:|
| Opponent configurations | 8 |
| Independent seeds | 10 |
| Seed range | 42–51 |
| Observations per opponent and seed | 300 |
| Predictors | 6 |
| Total simulated observations | 24,000 |

### 4.5 Phase 1 Results

The following table reports the equally weighted mean across the eight opponent configurations.

| Predictor | Log Loss ↓ | Multiclass Brier ↓ | Accuracy ↑ |
|---|---:|---:|---:|
| **Existing Ensemble** | **1.4560** | **0.5814** | **52.79%** |
| Markov-1 | 1.7195 | 0.6480 | 45.16% |
| Recency | 1.7547 | 0.7390 | 30.18% |
| Frequency | 1.7770 | 0.7474 | 29.84% |
| Markov-2 | 1.8398 | 0.6649 | 45.25% |
| Uniform | 2.3026 | 0.9000 | 10.00% |

Lower log loss and Brier scores are better. Higher accuracy is better.

**Key findings**

1. The existing ensemble achieves the strongest aggregate performance.
2. Individual models behave differently across opponent types.
3. Markov-1 performs particularly well against alternating opponents.
4. Random behaviour remains difficult to predict.
5. Model performance depends heavily on the opponent's behavioural pattern.

These findings motivate the use of more expressive sequence models and adaptive combinations of predictors.

### 4.6 Phase 1 Visualisations

All figures are stored in `outputs/plots/`.

**Log Loss Comparison**

![Phase 1 Log Loss](outputs/plots/phase1_log_loss_comparison.png)

**Brier Score Comparison**

![Phase 1 Brier Score](outputs/plots/phase1_brier_comparison.png)

**Performance by Opponent**

![Phase 1 Opponent Performance](outputs/plots/phase1_performance_by_opponent.png)

**Learning Curves**

![Phase 1 Learning Curves](outputs/plots/phase1_learning_curves.png)

**Reliability Diagram**

![Phase 1 Reliability Diagram](outputs/plots/phase1_reliability_diagram.png)

---

# 5. Phase 2 — GRU-Based Sequence Modelling

Phase 2 introduces neural sequence modelling to learn temporal patterns that may not be captured by simple statistical models.

The chosen architecture is a **Gated Recurrent Unit (GRU)**.

### 5.1 Why GRUs?

A frequency model learns how often a move occurs.

A Markov model learns dependencies on a fixed number of previous moves.

A GRU can learn more complex temporal dependencies from a sequence of observations.

GRUs are recurrent neural networks designed to retain useful information from previous time steps.

They use two main gates:

- **Update gate:** Controls how much previous information should be retained.
- **Reset gate:** Controls how much previous information should be ignored when calculating new candidate information.

The GRU hidden state is updated using:

$$
z_t=\sigma(W_zx_t+U_zh_{t-1}+b_z)
$$

$$
r_t=\sigma(W_rx_t+U_rh_{t-1}+b_r)
$$

$$
\tilde h_t=
\tanh(W_hx_t+U_h(r_t\odot h_{t-1})+b_h)
$$

$$
h_t=(1-z_t)\odot h_{t-1}
+z_t\odot\tilde h_t
$$

where:

- $x_t$ is the input at time $t$.
- $h_t$ is the hidden state.
- $z_t$ is the update gate.
- $r_t$ is the reset gate.
- $\tilde h_t$ is the candidate hidden state.
- $\sigma$ is the sigmoid activation function.

The final hidden representation is passed through an output layer to produce ten logits.

Softmax converts those logits into probabilities:

$$
P(X=k)=
\frac{e^{z_k}}
{\sum_{j=1}^{10}e^{z_j}}
$$

The network is trained using multiclass cross-entropy loss.

### 5.2 Implemented GRU Architecture

The implementation includes:

- Categorical embeddings for move representations.
- A GRU network for processing sequential information.
- Game-context features.
- A fully connected output layer.
- Ten output logits.
- Softmax probability conversion.
- Training, validation and checkpointing.
- Early stopping based on validation loss.

The model uses a sequence of previous moves and relevant context to predict the next opponent move.

### 5.3 Frozen and Online GRU Variants

Two variants are evaluated.

**Frozen GRU**

The trained model's parameters remain fixed during test evaluation.

It can use newly observed moves as input, but does not perform gradient-based parameter updates during the test sequence.

**Online GRU**

The model updates its parameters as new observations become available.

This investigates whether online neural learning improves adaptation or introduces instability.

### 5.4 Training and Validation

The primary experiment uses:

| Dataset | Seeds |
|---|---|
| Training | 10–25 |
| Testing | 52–61 |
| Observations per trajectory | 300 |
| Opponent families | 8 |

The GRU experiments use chronological splits to preserve temporal ordering.

The training and validation portions are used for model fitting, early stopping and hyperparameter selection.

The held-out test seeds are reserved for final evaluation.

### 5.5 Hyperparameter Search

Five configurations are evaluated.

| Configuration | Sequence Length | Embedding Dim. | Hidden Dim. | GRU Layers | Context |
|---|---:|---:|---:|---:|---|
| ctx_s8_h32_l1 | 8 | 16 | 32 | 1 | Yes |
| ctx_s16_h32_l1 | 16 | 16 | 32 | 1 | Yes |
| ctx_s16_h64_l1 | 16 | 24 | 64 | 1 | Yes |
| ctx_s24_h64_l2 | 24 | 24 | 64 | 2 | Yes |
| noctx_s16_h32_l1 | 16 | 16 | 32 | 1 | No |

The selected primary configuration is:

**ctx_s24_h64_l2**

| Parameter | Value |
|---|---:|
| Sequence length | 24 |
| Embedding dimension | 24 |
| Hidden dimension | 64 |
| GRU layers | 2 |
| Dropout | 0.20 |
| Learning rate | 0.002 |
| Parameters | 49,036 |
| Best epoch | 4 |
| Best validation loss | 1.495480 |

The selected configuration is based on validation performance, not test performance.

### 5.6 Primary Phase 2 Results

The following table compares the mean log loss of the frozen GRU against the existing statistical ensemble.

| Opponent | Existing Ensemble | Frozen GRU | Better Model |
|---|---:|---:|---|
| Alternating | 0.7919 | **0.5962** | GRU |
| Biased | **2.0134** | 2.0266 | Ensemble |
| Mixed | 1.9837 | **1.8011** | GRU |
| Random | **2.3203** | 2.3766 | Ensemble |
| Reactive | 1.1684 | **1.1549** | GRU |
| Repetitive | 0.9824 | **0.9405** | GRU |
| Switching | 1.0269 | **0.7803** | GRU |
| Switching Late | 1.2920 | **1.0763** | GRU |

Across the eight opponent families, the frozen GRU achieves approximately **7.1% lower equally weighted mean log loss** than the existing ensemble.

It outperforms the ensemble on six of the eight opponent families.

### 5.7 Held-Out Opponent-Family Generalisation

A separate experiment investigates whether the GRU can generalise to opponent families not encountered during training.

Switching and Switching Late are excluded from training and hyperparameter selection.

Five candidate configurations are evaluated on the remaining six opponent families. The selected configuration is then evaluated on separate held-out test trajectories.

The selected configuration is:

**ctx_s24_h64_l2**

Its six-family validation loss is 1.585051.

The held-out results are:

| Predictor | Switching Log Loss | Switching Late Log Loss |
|---|---:|---:|
| Existing Ensemble | **1.0269** | **1.2920** |
| Frequency | 1.5358 | 1.8248 |
| GRU Frozen | 2.2169 | 2.1888 |
| GRU Online | 1.4812 | 1.6364 |
| Markov-1 | 1.0497 | 1.4623 |
| Markov-2 | 1.1024 | 1.5561 |
| Recency | 1.4267 | 1.5189 |
| Uniform | 2.3026 | 2.3026 |

**Key findings**

1. The frozen GRU struggles to generalise to the two held-out behavioural families.
2. Online updates substantially improve GRU performance on both held-out families.
3. The existing statistical ensemble achieves the best held-out log loss.
4. Markov-1 remains competitive, particularly against Switching.
5. Greater model complexity does not guarantee better generalisation.

This is an important finding: the neural model performs well on familiar behavioural families, but can struggle when the underlying opponent behaviour differs from the training distribution.

It motivates retaining statistical predictors alongside neural models.

### 5.8 Phase 2 Visualisations

**Training and Validation Curve**

![Phase 2 Training Validation](outputs/plots/phase2_training_validation_curve.png)

**Log Loss Comparison**

![Phase 2 Log Loss](outputs/plots/phase2_log_loss_comparison.png)

**Performance by Opponent**

![Phase 2 Performance](outputs/plots/phase2_performance_by_opponent.png)

**Switching Adaptation**

![Phase 2 Switching Adaptation](outputs/plots/phase2_switching_adaptation.png)

---

# 6. Phase 3 — Calibration and Adaptive Learning

Phase 3 extends the prediction pipeline with three components:

1. Probability calibration using temperature scaling.
2. An adaptive meta-ensemble that dynamically combines multiple experts.
3. Page-Hinkley change-point detection to monitor shifts in predictive loss.

The experiments use strict prequential evaluation across ten unseen test seeds.

| Parameter | Value |
|---|---:|
| Test seeds | 52–61 |
| Opponent families | 8 |
| Observations per trajectory | 300 |
| Total test observations | 24,000 |
| Calibration and tuning seeds | 26–29 |

### 6.1 Temperature Scaling

Implemented in `src/adaptation/calibration.py`.

A model can produce a good ranking of possible moves while still being overconfident or underconfident.

Temperature scaling adjusts the confidence of the probability distribution using a learned temperature parameter.

Given model logits \(z_i\), temperature scaling produces:

$$
p_i =
\frac{\exp(z_i/T)}
{\sum_{j=1}^{10}\exp(z_j/T)}
$$

where:

- \(z_i\) is the logit for class \(i\).
- \(T\) is the fitted temperature.
- \(T>1\) generally softens predictions.
- \(T<1\) generally sharpens predictions.

The temperature is fitted on separate validation data by minimising multiclass negative log likelihood.

The implementation uses a search in log-temperature space.

This is a post-hoc calibration method: it adjusts probabilities without retraining the underlying prediction model.

#### Calibration Results

| Predictor | Log Loss Before | Log Loss After | Top-label ECE Before | Top-label ECE After |
|---|---:|---:|---:|---:|
| Existing Ensemble | 1.4474 | 1.4444 | 0.0416 | 0.0247 |
| Frozen GRU | 1.3441 | **1.3430** | 0.0312 | 0.0251 |
| Online GRU | 1.4257 | **1.3514** | 0.0954 | **0.0381** |
| Adaptive Ensemble | 1.3531 | 1.3531 | 0.0259 | 0.0254 |

Temperature scaling improves log loss and top-label calibration across all evaluated model families.

The largest improvement occurs for the online GRU:

- Log loss: 1.4257 → 1.3514.
- Top-label ECE: 0.0954 → 0.0381.

The adaptive ensemble is already naturally well-calibrated, with a fitted temperature close to 1.

### 6.2 Adaptive Meta-Ensemble

Implemented in `src/models/ensemble.py`.

The adaptive ensemble combines six experts:

- Frequency.
- Recency.
- Markov-1.
- Markov-2.
- Frozen GRU.
- Online GRU.

Each expert contributes a probability distribution.

The ensemble combines them using dynamically updated weights.

The combined prediction is:

$$
P(k)=\sum_{i=1}^{M}w_iP_i(k)
$$

where:

- $P_i(k)$ is expert $i$'s probability for move $k$.
- $w_i$ is its current ensemble weight.
- $M$ is the number of experts.
- The weights sum to one.

The weight update uses discounted exponential weights:

$$
w_i'\propto w_i\exp(-\eta L_i)
$$

where:

- $L_i$ is the expert's predictive loss.
- $\eta$ controls the update rate.

The implementation uses:

| Parameter | Value |
|---|---:|
| Learning rate, $\eta$ | 0.25 |
| Discount factor, $\gamma$ | 0.95 |
| Minimum expert weight | 0.01 |
| Number of experts | 6 |

The discount factor allows older performance information to gradually lose influence.

This helps the ensemble adapt when an expert's predictive performance changes.

### 6.3 Page-Hinkley Change-Point Detection

Implemented in `src/adaptation/changepoint.py`.

The Page-Hinkley detector monitors predictive loss to identify possible changes in opponent behaviour.

It maintains a running mean and cumulative deviation statistic.

A simplified representation is:

$$
U_t=U_{t-1}+(L_t-\bar L_t-\delta)
$$

$$
PH_t=U_t-\min_{s\leq t}U_s
$$

A change is flagged when the statistic exceeds a chosen threshold after the minimum observation requirement.

The implementation also supports:

- Loss clipping.
- Minimum observation requirements.
- Resetting detector statistics after a detection.
- Recording detection events.
- Integration with the calibrated adaptive prediction pipeline.

The selected conservative configuration uses:

| Parameter | Value |
|---|---:|
| Delta | 0.25 |
| Threshold | 12.0 |
| Minimum instances | 20 |
| Loss cap | 3.0 |

The detector monitors uncalibrated ensemble log loss so that drift monitoring remains separate from the fitted temperature parameter.

### 6.4 Page-Hinkley Tuning

The tuning experiment evaluates combinations of:

- Delta: 0.05, 0.15, 0.25 and 0.40.
- Threshold: 5, 8, 12, 16 and 20.
- Minimum instances: 20 and 35.
- Loss cap: none or 3.0.

The highest composite validation score was obtained by:

| Parameter | Value |
|---|---:|
| Delta | 0.15 |
| Threshold | 8.0 |
| Minimum instances | 35 |
| Loss cap | None |
| Detection rate | 1.00 |
| Stationary false alarms | 1.583 |
| Mean delay | 83.88 |

However, the selected production default is more conservative:

| Parameter | Value |
|---|---:|
| Delta | 0.25 |
| Threshold | 12.0 |
| Minimum instances | 20 |
| Loss cap | 3.0 |
| Detection rate | 0.50 |
| Stationary false alarms | 0.00 |
| Mean delay | 4.75 on loss-spiking validation switches |

The conservative configuration was chosen to reduce false alarms on stationary opponents, rather than maximise detection rate.

### 6.5 Change-Point Test Comparison

The detector configurations are compared on unseen test seeds.

| Configuration | Overall Log Loss | Detection Recall | Mean Delay | Stationary False Alarms / 300 |
|---|---:|---:|---:|---:|
| No detector | **1.3531** | 0.00 | N/A | 0.00 |
| Older sensitive detector | 1.3630 | 1.00 | 16.5 | 7.917 |
| Tuned best-score detector | 1.3557 | 0.90 | 76.9 | 1.650 |
| Conservative detector | 1.3535 | 0.50 | 10.1 | **0.100** |

**Important experimental finding**

The discounted adaptive ensemble already adapts through its online expert weights.

None of the tested Page-Hinkley configurations improves overall log loss over the adaptive ensemble without a detector.

The conservative configuration is retained as a low-noise monitoring option, not as a demonstrated predictive improvement.

### 6.6 Final Phase 3 Ablation Study

The final ablation compares six configurations.

| Configuration | Description | Overall Log Loss ↓ |
|---|---|---:|
| A | Statistical-only existing ensemble | 1.4474 |
| B | Frozen GRU, uncalibrated | 1.3441 |
| C | Frozen GRU + temperature scaling | **1.3430** |
| D | Adaptive ensemble, uncalibrated | 1.3531 |
| E | Adaptive ensemble + temperature scaling | 1.3531 |
| F | Full Phase 3 pipeline: adaptive + calibration + Page-Hinkley | 1.3535 |

The calibrated frozen GRU achieves the best overall log loss in this experiment.

The adaptive ensemble remains competitive and combines multiple experts, but does not outperform the best individual GRU configuration on this test benchmark.

The full Phase 3 pipeline also does not improve overall log loss over the adaptive ensemble without change-point detection.

This is an important distinction: the additional components are evaluated honestly, including cases where added complexity does not improve the headline metric.

### 6.7 Phase 3 Visualisations

**Calibration Comparison**

![Phase 3 Calibration](outputs/plots/phase3_calibration_comparison.png)

**Reliability Comparison**

![Phase 3 Reliability](outputs/plots/phase3_reliability_comparison.png)

**Adaptive Ensemble Weights**

![Phase 3 Adaptive Weights](outputs/plots/phase3_adaptive_weights.png)

**Switching Adaptation**

![Phase 3 Switching Adaptation](outputs/plots/phase3_switching_adaptation.png)

**Final Ablation**

![Phase 3 Ablation](outputs/plots/phase3_ablation_comparison.png)

### 6.8 Detailed Phase 3 Report

The detailed experimental report is available at:

[`outputs/results/phase3_report.md`](outputs/results/phase3_report.md)

It contains the calibration results, Page-Hinkley tuning details, head-to-head detector comparison, ablation results and experiment artifacts.

---

# 7. Evaluation Methodology

A central design principle is that a model must never use information that would not have been available at prediction time.

### 7.1 Prequential Evaluation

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

### 7.2 Training, Validation and Testing

The experiments separate training, validation and testing.

- Training data is used to learn model parameters.
- Validation data is used for hyperparameter selection, early stopping and calibration.
- Test data is reserved for final performance evaluation.

Test seeds are not used for model selection.

The Phase 2 held-out experiment additionally excludes entire opponent families from training and hyperparameter selection.

### 7.3 Evaluation Metrics

| Metric | What It Measures | Preferred Direction |
|---|---|---|
| Log Loss | Penalty for assigning low probability to the actual move. | Lower |
| Multiclass Brier Score | Squared error across the ten-class distribution. | Lower |
| Tie-aware Accuracy | Top-1 accuracy with equal credit distributed across tied maximum-probability classes. | Higher |
| Top-label ECE | Calibration between confidence and empirical accuracy. | Lower |
| Classwise ECE | Calibration quality evaluated separately for each move class. | Lower |

**Log Loss**

$$
LL=-\frac{1}{N}
\sum_{t=1}^{N}\log p_t(y_t)
$$

**Multiclass Brier Score**

$$
BS=\frac{1}{N}
\sum_{t=1}^{N}
\sum_{k=1}^{10}
(p_{t,k}-y_{t,k})^2
$$

where $y_{t,k}$ is 1 if the actual move is class $k$, and 0 otherwise.

**Expected Calibration Error**

ECE compares predicted confidence with empirical accuracy across confidence bins.

A well-calibrated model should be confident approximately as often as it is correct.

---

# 8. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation. |
| PyTorch | GRU architecture, neural training and inference. |
| NumPy | Numerical computation. |
| Matplotlib | Experimental visualisation. |
| pytest | Unit and integration testing. |
| Git and GitHub | Version control and project management. |

### Main Machine Learning Concepts

- Probability distributions.
- Bayesian-style smoothing.
- Exponential decay.
- Markov chains.
- Recurrent neural networks.
- GRU gates and hidden states.
- Cross-entropy loss.
- Softmax.
- Train/validation/test splitting.
- Early stopping.
- Hyperparameter tuning.
- Calibration and temperature scaling.
- Exponential-weights online learning.
- Page-Hinkley change-point detection.
- Prequential evaluation.
- Generalisation and distribution shift.

---

# 9. Repository Structure

The project contains the following implementation and experiment files.

```text
hand-cricket-predictor/
│
├── Hand-Cricket Opponent Modeling Agent.pdf
├── hand_cricket_engine.py
├── interactive_hand_cricket.py
├── requirements.txt
├── pyproject.toml
├── README.md
│
├── experiments/
│   ├── predictor_comparison.py
│   ├── gru_experiments.py
│   ├── phase3_baseline.py
│   ├── calibration_experiments.py
│   ├── tune_changepoint.py
│   ├── compare_changepoint_configs.py
│   ├── final_ablation.py
│   └── hmm_experiments.py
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
│   ├── simulation/
│   │   ├── opponents.py
│   │   └── simulator.py
│   │
│   ├── evaluation/
│   │   ├── evaluator.py
│   │   └── metrics.py
│   │
│   ├── explainability/
│   │   └── explanations.py
│   │
│   └── game/
│       ├── strategy.py
│       └── gui.py
│
├── tests/
│   ├── test_models.py
│   ├── test_simulator.py
│   ├── test_gru.py
│   ├── test_calibration.py
│   ├── test_temperature_scaling.py
│   ├── test_ensemble.py
│   ├── test_changepoint_and_pipeline.py
│   └── test_integration.py
│
└── outputs/
    ├── plots/
    │   ├── phase1_*.png
    │   ├── phase2_*.png
    │   └── phase3_*.png
    │
    └── results/
        ├── phase1_*.csv
        ├── phase2_*.csv
        ├── phase3_*.csv
        └── phase3_report.md
```

**Implementation status note:** The statistical, GRU, ensemble, calibration, change-point, simulation and evaluation modules contain the implemented work described above. The HMM, explainability and game GUI modules currently exist as placeholders and should not be considered completed features.

---

# 10. Installation and Setup

### Requirements

- Python 3.10 or newer.
- Git.
- pip.
- PyTorch-compatible environment.

### Clone the Official Repository

```powershell
git clone https://github.com/EvilGenius1210/hand-cricket-predictor.git
cd hand-cricket-predictor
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

- NumPy.
- Matplotlib.
- pytest.
- PyTorch.

The dependency configuration uses the PyTorch CPU package index. For CUDA or other hardware-specific installations, consult the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

---

# 11. Running Experiments

Run commands from the repository root with the virtual environment activated.

### Phase 1 — Statistical Benchmark

```powershell
python -m experiments.predictor_comparison
```

### Phase 2 — GRU Experiments

```powershell
python -m experiments.gru_experiments
```

For the held-out opponent-family experiment:

```powershell
python -m experiments.gru_experiments --heldout-only
```

### Phase 3 — Baseline

```powershell
python -m experiments.phase3_baseline
```

### Phase 3 — Calibration

```powershell
python -m experiments.calibration_experiments
```

### Phase 3 — Page-Hinkley Tuning

```powershell
python -m experiments.tune_changepoint
```

### Phase 3 — Change-Point Configuration Comparison

```powershell
python -m experiments.compare_changepoint_configs
```

### Phase 3 — Final Ablation

```powershell
python -m experiments.final_ablation
```

### Automated Tests

```powershell
pytest -q
```

The Phase 3 report records **48 passing tests** at the time of that experiment run.

Run the test command locally to verify the current checkout.

### Output Directories

| Directory | Contents |
|---|---|
| `outputs/results/` | CSV files containing experiment results and reports. |
| `outputs/plots/` | Generated plots and visualisations. |
| `outputs/models/` | Model checkpoints generated locally when experiments run. |

Trained checkpoints are generated by experiment runs and should not be expected to exist immediately after cloning the repository.

---

# 12. Limitations

The current results are promising, but several limitations should be considered.

### Synthetic Opponents

The experiments use simulated opponents rather than a large dataset of real human players.

The results demonstrate performance under controlled behavioural assumptions, not guaranteed performance against real people.

### Behavioural Complexity

Synthetic opponents follow predefined rules. Human behaviour can be more inconsistent, context-dependent and difficult to model.

### Unpredictability

Random behaviour cannot be reliably inferred from historical patterns. A more complex model may sometimes perform worse than a simple uniform predictor.

### Generalisation

Good performance on known opponent families does not guarantee generalisation to unseen behavioural regimes.

The held-out opponent experiment demonstrates this limitation.

### Calibration

Temperature scaling improves probability reliability in the evaluated experiments, but calibration performance can vary across opponent families and data distributions.

### Change-Point Detection

The current Page-Hinkley experiments show a trade-off between detecting shifts and avoiding false alarms.

The detector does not currently demonstrate an overall log-loss improvement over the adaptive ensemble without detection.

### Computational Cost

Neural models require additional training and inference resources compared with simpler statistical approaches.

These trade-offs are important when deciding whether a more complex model is actually useful.

---

# 13. Development Roadmap

| Phase | Objective | Status |
|---|---|---|
| 1 | Statistical opponent modelling and benchmarking | Complete |
| 2 | GRU-based sequence modelling and evaluation | Complete |
| 3 | Probability calibration, adaptive ensemble and change-point experiments | Implemented; experimental refinement ongoing |
| 4 | HMM-based behavioural modelling | Planned |
| 5 | Explainable opponent profiles and graphical interface | Planned |
| 6 | Full integration, final evaluation and presentation | Planned |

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
- [x] Implement held-out opponent-family selection.
- [x] Evaluate generalisation to unseen opponent families.
- [x] Implement temperature scaling.
- [x] Implement an adaptive ensemble.
- [x] Implement Page-Hinkley change-point monitoring.
- [x] Conduct calibration, tuning and ablation experiments.
- [x] Generate benchmark CSVs and visualisations.
- [x] Add unit and integration tests.

### Upcoming Milestones

- [ ] Explore HMM-based behavioural modelling.
- [ ] Develop explainable opponent profiles.
- [ ] Integrate the complete system into an interactive game.
- [ ] Conduct further robustness and generalisation experiments.
- [ ] Complete final integration and presentation.

---

## Project Information

| Field | Details |
|---|---|
| Project | Hand-Cricket Opponent Modelling Agent |
| Domain | Machine Learning, Sequential Modelling, Game AI |
| Language | Python |
| Neural Network Framework | PyTorch |
| Numerical Computing | NumPy |
| Visualisation | Matplotlib |
| Testing | pytest |
| Official Repository | [EvilGenius1210/hand-cricket-predictor](https://github.com/EvilGenius1210/hand-cricket-predictor) |

---

### The Bigger Picture

This project is not simply about predicting which number an opponent will choose next.

It is an exploration of how different machine learning approaches can learn behavioural patterns, quantify uncertainty, adapt to changing strategies and generalise beyond the data on which they were trained.

The ultimate goal is to build an agent that does not merely react to an opponent's last move, but develops a useful model of how that opponent plays.