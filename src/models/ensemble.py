from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

from hand_cricket_engine import Config
from src.adaptation.calibration import TemperatureScaler
from src.adaptation.changepoint import PageHinkleyDetector
from src.evaluation.metrics import validate_prob_vector
from src.models.gru_model import GRUPredictor, OpponentGRU
from src.models.statistical import BasePredictor, build_statistical_baselines

EPSILON: float = 1e-12


def build_adaptive_ensemble_components(
    gru_model: Optional[OpponentGRU] = None,
    config: Optional[Config] = None,
    online_lr: float = 5e-4,
) -> List[BasePredictor]:
    """
    Construct the non-redundant component predictors for the adaptive ensemble:
      - freq, recency, markov1, markov2 (excluding existing_ensemble and uniform)
      - gru_frozen and gru_online (when `gru_model` is provided)
    """
    cfg = config or Config(legal_numbers=tuple(range(1, 11)))
    stat_map = {p.name: p for p in build_statistical_baselines(config=cfg)}
    components: List[BasePredictor] = [
        stat_map["freq"],
        stat_map["recency"],
        stat_map["markov1"],
        stat_map["markov2"],
    ]
    if gru_model is not None:
        components.append(
            GRUPredictor(gru_model, config=cfg, display_name="gru_frozen", online_lr=0.0)
        )
        components.append(
            GRUPredictor(gru_model, config=cfg, display_name="gru_online", online_lr=online_lr)
        )
    return components


class AdaptiveEnsemblePredictor(BasePredictor):
    """
    Recency-aware exponential-weights (discounted Hedge) meta-ensemble combining
    multiple BasePredictor experts under strict predict-before-update ordering.
    """

    def __init__(
        self,
        predictors: Sequence[BasePredictor],
        eta: float = 0.25,
        decay: float = 0.95,
        min_weight: float = 0.01,
        config: Optional[Config] = None,
        display_name: str = "adaptive_ensemble",
    ) -> None:
        super().__init__(config=config)
        if not predictors:
            raise ValueError("AdaptiveEnsemblePredictor requires at least one component predictor.")
        if eta < 0.0 or not math.isfinite(eta):
            raise ValueError(f"eta must be finite and >= 0, got {eta!r}")
        if not (0.0 < decay <= 1.0) or not math.isfinite(decay):
            raise ValueError(f"decay must be in (0, 1], got {decay!r}")

        m = len(predictors)
        if min_weight < 0.0 or min_weight * m >= 1.0:
            raise ValueError(
                f"min_weight={min_weight} must satisfy 0 <= min_weight * M < 1 (M={m})."
            )

        self.predictors: List[BasePredictor] = list(predictors)
        self.component_names: List[str] = [p.name for p in self.predictors]
        self.num_components: int = m
        self.base_eta: float = float(eta)
        self.decay: float = float(decay)
        self.min_weight: float = float(min_weight)
        self.name: str = display_name

        self._discounted_losses: List[float] = [0.0] * m
        self._weights: List[float] = [1.0 / m] * m
        self._boost_eta: Optional[float] = None
        self._boost_remaining: int = 0
        self._cached_step_probs: Optional[List[List[float]]] = None
        self.weight_history: List[List[float]] = [self._weights[:]]

    @property
    def weights(self) -> List[float]:
        """Return a copy of current component weights summing to 1.0."""
        return self._weights[:]

    @property
    def current_eta(self) -> float:
        if self._boost_remaining > 0 and self._boost_eta is not None:
            return self._boost_eta
        return self.base_eta

    def get_weights_dict(self) -> Dict[str, float]:
        return dict(zip(self.component_names, self._weights))

    def reset(self) -> None:
        for p in self.predictors:
            p.reset()
        m = self.num_components
        self._discounted_losses = [0.0] * m
        self._weights = [1.0 / m] * m
        self._boost_eta = None
        self._boost_remaining = 0
        self._cached_step_probs = None
        self.weight_history = [self._weights[:]]

    def on_drift_detected(
        self,
        loss_discount: float = 0.25,
        lr_multiplier: float = 2.0,
        boost_steps: int = 10,
    ) -> None:
        """
        Respond to a detected regime shift:
          1. Discount accumulated historical losses so old trust decays quickly.
          2. Temporarily boost learning rate eta so weights re-align faster.
          3. Preserve component predictors' learned internal histories.
        """
        if not (0.0 <= loss_discount <= 1.0):
            raise ValueError(f"loss_discount must be in [0, 1], got {loss_discount!r}")
        if lr_multiplier < 1.0:
            raise ValueError(f"lr_multiplier must be >= 1.0, got {lr_multiplier!r}")
        if boost_steps < 0:
            raise ValueError(f"boost_steps must be >= 0, got {boost_steps!r}")

        self._discounted_losses = [loss * loss_discount for loss in self._discounted_losses]
        self._recompute_weights()
        if boost_steps > 0 and self.base_eta > 0.0:
            self._boost_eta = self.base_eta * lr_multiplier
            self._boost_remaining = boost_steps

    def _collect_component_probs(self, context: Optional[Dict[str, Any]] = None) -> List[List[float]]:
        comp_probs: List[List[float]] = []
        for pred in self.predictors:
            probs = validate_prob_vector(pred.predict(context))
            if len(probs) != self.K:
                raise ValueError(
                    f"Predictor {pred.name!r} returned {len(probs)} classes, expected {self.K}."
                )
            comp_probs.append(probs)
        return comp_probs

    def _recompute_weights(self) -> None:
        m = self.num_components
        eta = self.current_eta
        if eta == 0.0:
            self._weights = [1.0 / m] * m
            return

        scaled = [-eta * loss for loss in self._discounted_losses]
        max_u = max(scaled)
        exps = [math.exp(u - max_u) for u in scaled]
        denom = sum(exps)
        raw_w = [e / denom for e in exps]

        floor_mass = m * self.min_weight
        if floor_mass > 0.0:
            self._weights = [(1.0 - floor_mass) * w + self.min_weight for w in raw_w]
        else:
            self._weights = raw_w

        w_sum = sum(self._weights)
        self._weights = [w / w_sum for w in self._weights]

    def predict(self, context: Optional[Dict[str, Any]] = None) -> List[float]:
        """
        Compute weighted mixture P_ens(k) = sum_i w_i * P_i(k) WITHOUT modifying weights.
        """
        comp_probs = self._collect_component_probs(context)
        self._cached_step_probs = comp_probs

        mixed = [0.0] * self.K
        for w, probs in zip(self._weights, comp_probs):
            for k in range(self.K):
                mixed[k] += w * probs[k]

        total = sum(mixed)
        return [p / total for p in mixed]

    def update(
        self,
        observed_move: int,
        context: Optional[Dict[str, Any]] = None,
        my_move: Optional[int] = None,
    ) -> None:
        """
        Score pre-update component predictions against `observed_move`, update
        discounted cumulative losses and ensemble weights, and then update all
        underlying component predictors.
        """
        if observed_move not in self._index:
            raise ValueError(f"Illegal observed_move={observed_move!r}")

        target_idx = self._index[observed_move]
        comp_probs = (
            self._cached_step_probs
            if self._cached_step_probs is not None
            else self._collect_component_probs(context)
        )
        self._cached_step_probs = None

        for i, probs in enumerate(comp_probs):
            step_loss = -math.log(max(probs[target_idx], EPSILON))
            self._discounted_losses[i] = self.decay * self._discounted_losses[i] + step_loss

        self._recompute_weights()
        self.weight_history.append(self._weights[:])

        if self._boost_remaining > 0:
            self._boost_remaining -= 1
            if self._boost_remaining == 0:
                self._boost_eta = None

        for pred in self.predictors:
            pred.update(observed_move, context=context, my_move=my_move)


class CalibratedAdaptivePredictor(BasePredictor):
    """
    Integrated Phase 3 prediction pipeline:
      1. AdaptiveEnsemblePredictor combines component predictors using dynamically
         updated weights (fixed when eta=0, adaptive when eta>0).
      2. TemperatureScaler calibrates the ensemble probability distribution
         (identity when temperature=1.0).
      3. PageHinkleyDetector monitors pre-update ensemble log loss and triggers
         fast weight adaptation (`on_drift_detected`) upon sustained regime shifts.
    """

    def __init__(
        self,
        ensemble: AdaptiveEnsemblePredictor,
        scaler: Optional[TemperatureScaler] = None,
        detector: Optional[PageHinkleyDetector] = None,
        loss_discount: float = 0.25,
        lr_multiplier: float = 2.0,
        boost_steps: int = 10,
        config: Optional[Config] = None,
        display_name: str = "calibrated_adaptive_ensemble",
    ) -> None:
        super().__init__(config=config)
        self.ensemble = ensemble
        self.scaler = scaler or TemperatureScaler(temperature=1.0)
        self.detector = detector
        self.loss_discount = float(loss_discount)
        self.lr_multiplier = float(lr_multiplier)
        self.boost_steps = int(boost_steps)
        self.name = display_name

        self._last_raw_probs: Optional[List[float]] = None
        self.step_count: int = 0
        self.detection_events: List[int] = []

    @property
    def weights(self) -> List[float]:
        return self.ensemble.weights

    @property
    def weight_history(self) -> List[List[float]]:
        return self.ensemble.weight_history

    def reset(self) -> None:
        self.ensemble.reset()
        if self.detector is not None:
            self.detector.reset()
        self._last_raw_probs = None
        self.step_count = 0
        self.detection_events = []

    def predict(self, context: Optional[Dict[str, Any]] = None) -> List[float]:
        """
        Produce calibrated probability distribution BEFORE observing the move.
        Does not mutate ensemble weights or detector statistics.
        """
        raw_probs = self.ensemble.predict(context)
        self._last_raw_probs = raw_probs
        return self.scaler.calibrate(raw_probs)

    def update(
        self,
        observed_move: int,
        context: Optional[Dict[str, Any]] = None,
        my_move: Optional[int] = None,
    ) -> None:
        """
        Strict post-observation update sequence:
          1. Compute pre-update ensemble log loss on `observed_move`.
          2. Update component predictors & ensemble weights.
          3. Feed loss to PageHinkleyDetector; if drift detected, trigger weight adaptation.
        """
        if observed_move not in self._index:
            raise ValueError(f"Illegal observed_move={observed_move!r}")

        target_idx = self._index[observed_move]
        raw_probs = (
            self._last_raw_probs
            if self._last_raw_probs is not None
            else self.ensemble.predict(context)
        )
        self._last_raw_probs = None

        ens_step_loss = -math.log(max(raw_probs[target_idx], EPSILON))

        self.ensemble.update(observed_move, context=context, my_move=my_move)

        if self.detector is not None:
            detected = self.detector.update(ens_step_loss, step_index=self.step_count)
            if detected:
                self.detection_events.append(self.step_count)
                self.ensemble.on_drift_detected(
                    loss_discount=self.loss_discount,
                    lr_multiplier=self.lr_multiplier,
                    boost_steps=self.boost_steps,
                )

        self.step_count += 1