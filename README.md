# Hand-Cricket Opponent Modeling Agent

An intelligent hand-cricket agent that learns an opponent's
playing patterns and predicts their next move (1-10).

## Project Goals

Phase 1: Simulation, Testing and Statistical Baselines
Audit hand_cricket_engine.py and interactive_hand_cricket.py, map existing classes to the project architecture, and check for bugs, unused context features (wickets_left, max_wickets), prediction-before-update ordering, stream/history isolation, and saved-profile contamination

Define a common prediction interface and establish a consistent random seed, experiment protocol, folder layout, and initial Git commit

Implement synthetic opponent generators (uniform random, biased, repetitive, alternating, reactive, switching, and probabilistic mixed) and a game-history simulator

Build the evaluation harness (experiments/predictor_comparison.py) with prequential evaluation, log loss, multiclass Brier score, accuracy, multiple seeds, and CSV export

Compare uniform, frequency, recency, Markov-1, Markov-2, and existing ensemble models on identical observation sequences

Generate initial experimental plots and a reproducible statistical baseline report (log loss, Brier score, performance by opponent type, learning curves, and reliability diagrams)

Phase 2: GRU Sequence Prediction
Cover essential PyTorch concepts (tensors and dimensions, Dataset/DataLoader, embeddings, GRU, forward pass, cross-entropy loss, backprop/optimizers, and train/validation loops)

Implement sequence preprocessing using chronological train/validation/test splits (no random move shuffling across splits) and build the GRU sequence model outputting probabilities over 1–10

Train and evaluate the GRU across individual and mixed synthetic opponents, sequence lengths (5, 10, 20, 30), training-set sizes, and with vs. without game-context features

Generate training/validation curves and compare GRU performance directly against the statistical baselines

Phase 3: Calibration and Adaptive Ensemble
Implement temperature scaling for the GRU on a validation set and evaluate log loss, Brier score, reliability diagrams, and expected calibration error (ECE) before and after calibration

Integrate frequency, recency, Markov-1, Markov-2, contextual predictors, and the GRU under a shared prediction interface using multiplicative weights and fixed-share updates

Run ablation experiments comparing statistical-only, GRU-only, statistical + GRU, statistical + GRU + calibration, and the full adaptive ensemble, inspecting model weights, sequential gains, post-shift recovery, and overfitting

Phase 4: HMM and Bayesian Online Changepoint Detection
Build a Hidden Markov Model with latent strategy states (such as random, number-biased, repetitive, and alternating) to estimate initial, transition, emission, and posterior state probabilities on known synthetic regimes

Implement an online Bayesian changepoint detector (categorical observation model with a Dirichlet prior) maintaining the run-length distribution and measure detection delay, false-positive rate, missed changepoints, and adaptation speed

Connect the HMM and changepoint detector to the ensemble so detected strategy shifts accelerate weight adaptation while keeping the statistical/GRU ensemble runnable independently

Phase 5: Explainability and Graphical Interface
Build a pattern-explanation module grounded in model evidence (frequency, recency, Markov, HMM, changepoint detector, and GRU input-ablation attribution) and verify explanations against known synthetic opponents

Build a Tkinter GUI displaying player/AI scores, number buttons (1–10), live prediction probabilities, model confidence/reliability info, behavioural profile, strategy-change alerts, and explanations

Wire together the GUI, game engine, MovePredictor, GRU, statistical models, HMM, changepoint detector, and explainability module, and test persistence, match resets, and multiple player profiles

Phase 6: Final Integration, Testing and Presentation
Run the final experimental suite covering statistical vs. neural comparison, context ablation, ensemble ablation, calibration analysis, hidden-state recovery, changepoint evaluation, few-shot adaptation, and unseen opponent combinations

Export final tables and figures (log loss, Brier score, reliability diagrams, training curves, HMM state visualisations, changepoint plots, and ablation table)

Fix integration bugs, test GUI, CLI, and profile persistence, finalize the README, architecture diagrams, and experimental methodology, and rehearse the technical demo and explanation without adding major new ML features