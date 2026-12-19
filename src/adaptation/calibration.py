from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

from src.evaluation.metrics import validate_prob_vector
from src.models.statistical import BasePredictor

EPSILON: float = 1e-12


def _validate_temperature(temperature: float) -> float:
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError(f"temperature must be a positive real number, got {temperature!r}")
    t = float(temperature)
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    return t


def apply_temperature_scaling(
    probs: Sequence[float],
    temperature: float = 1.0,
    eps: float = EPSILON,
) -> List[float]:
    """
    Apply post-hoc temperature scaling to a K-class probability distribution:
      1. Validate `probs` as a finite probability simplex vector.
      2. Convert to log-probabilities: log_p_k = ln(max(p_k, eps)).
      3. Divide by temperature T > 0 and apply stabilized softmax.
    """
    p_vec = validate_prob_vector(probs)
    t = _validate_temperature(temperature)
    if eps <= 0.0 or not math.isfinite(eps):
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")

    if t == 1.0:
        total = sum(p_vec)
        return [p / total for p in p_vec]

    scaled_logits = [math.log(max(p, eps)) / t for p in p_vec]
    max_logit = max(scaled_logits)
    exps = [math.exp(z - max_logit) for z in scaled_logits]
    denom = sum(exps)
    return [e / denom for e in exps]


def _mean_nll_for_temperature(
    log_probs_rows: Sequence[Sequence[float]],
    targets: Sequence[int],
    temperature: float,
) -> float:
    inv_t = 1.0 / temperature
    total_nll = 0.0
    for row, y in zip(log_probs_rows, targets):
        scaled = [lp * inv_t for lp in row]
        m = max(scaled)
        lse = m + math.log(sum(math.exp(z - m) for z in scaled))
        total_nll += lse - scaled[y]
    return total_nll / len(targets)


class TemperatureScaler:
    """
    Post-hoc multiclass temperature scaler fitted strictly on validation predictions
    to minimize negative log-likelihood (log loss).
    """

    def __init__(self, temperature: float = 1.0, eps: float = EPSILON) -> None:
        self.temperature: float = _validate_temperature(temperature)
        if eps <= 0.0 or not math.isfinite(eps):
            raise ValueError(f"eps must be finite and > 0, got {eps!r}")
        self.eps: float = float(eps)
        self.is_fitted: bool = False
        self.val_nll_before: Optional[float] = None
        self.val_nll_after: Optional[float] = None

    def calibrate(self, probs: Sequence[float]) -> List[float]:
        """Return temperature-scaled probability vector for `probs`."""
        return apply_temperature_scaling(probs, temperature=self.temperature, eps=self.eps)

    def calibrate_batch(self, probs_seq: Sequence[Sequence[float]]) -> List[List[float]]:
        """Calibrate a sequence of probability distributions."""
        return [self.calibrate(p) for p in probs_seq]

    def fit(
        self,
        val_probs: Sequence[Sequence[float]],
        val_targets: Sequence[int],
        min_temp: float = 0.05,
        max_temp: float = 10.0,
        tol: float = 1e-6,
        max_iter: int = 100,
    ) -> float:
        """
        Fit temperature T > 0 on validation predictions `val_probs` and integer class
        indices `val_targets` (0..K-1) via deterministic golden-section search in log-T space.
        """
        if len(val_probs) == 0:
            raise ValueError("val_probs must be non-empty.")
        if len(val_probs) != len(val_targets):
            raise ValueError(
                f"Length mismatch: len(val_probs)={len(val_probs)} != len(val_targets)={len(val_targets)}"
            )

        t_lo = _validate_temperature(min_temp)
        t_hi = _validate_temperature(max_temp)
        if t_lo >= t_hi:
            raise ValueError(f"min_temp ({t_lo}) must be < max_temp ({t_hi})")

        validated_rows: List[List[float]] = []
        k_dim: Optional[int] = None
        for idx, p in enumerate(val_probs):
            vec = validate_prob_vector(p)
            if k_dim is None:
                k_dim = len(vec)
            elif len(vec) != k_dim:
                raise ValueError(f"Inconsistent probability vector length at index {idx}.")
            validated_rows.append(vec)

        assert k_dim is not None
        cleaned_targets: List[int] = []
        for idx, y in enumerate(val_targets):
            if isinstance(y, bool) or not isinstance(y, int) or not (0 <= y < k_dim):
                raise ValueError(f"Target at index {idx} must be int in [0, {k_dim - 1}], got {y!r}")
            cleaned_targets.append(y)

        log_rows = [[math.log(max(p, self.eps)) for p in row] for row in validated_rows]
        nll_unit = _mean_nll_for_temperature(log_rows, cleaned_targets, 1.0)
        self.val_nll_before = nll_unit

        # Golden-section search over log(T) in [log(t_lo), log(t_hi)]
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        a = math.log(t_lo)
        b = math.log(t_hi)
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        fc = _mean_nll_for_temperature(log_rows, cleaned_targets, math.exp(c))
        fd = _mean_nll_for_temperature(log_rows, cleaned_targets, math.exp(d))

        for _ in range(max_iter):
            if abs(b - a) <= tol:
                break
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - phi * (b - a)
                fc = _mean_nll_for_temperature(log_rows, cleaned_targets, math.exp(c))
            else:
                a, c, fc = c, d, fd
                d = a + phi * (b - a)
                fd = _mean_nll_for_temperature(log_rows, cleaned_targets, math.exp(d))

        best_t = math.exp(0.5 * (a + b))
        best_nll = _mean_nll_for_temperature(log_rows, cleaned_targets, best_t)

        # Keep T=1.0 if fitting does not improve validation NLL
        if nll_unit <= best_nll + 1e-12:
            self.temperature = 1.0
            self.val_nll_after = nll_unit
        else:
            self.temperature = best_t
            self.val_nll_after = best_nll

        self.is_fitted = True
        return self.temperature


class CalibratedPredictor(BasePredictor):
    """
    Non-invasive wrapper applying a fitted TemperatureScaler to any BasePredictor.
    """

    def __init__(
        self,
        base_predictor: BasePredictor,
        scaler: TemperatureScaler,
        display_name: Optional[str] = None,
    ) -> None:
        super().__init__(config=getattr(base_predictor, "config", None))
        self.base_predictor = base_predictor
        self.scaler = scaler
        self.name = display_name or f"{base_predictor.name}_calibrated"

    def predict(self, context: Optional[Dict[str, Any]] = None) -> List[float]:
        raw_probs = self.base_predictor.predict(context)
        return self.scaler.calibrate(raw_probs)

    def update(
        self,
        observed_move: int,
        context: Optional[Dict[str, Any]] = None,
        my_move: Optional[int] = None,
    ) -> None:
        self.base_predictor.update(observed_move, context=context, my_move=my_move)

    def reset(self) -> None:
        self.base_predictor.reset()