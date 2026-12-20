from __future__ import annotations

import math
from typing import List, Optional


class PageHinkleyDetector:
    """
    Two-phase upward Page-Hinkley change-point detector for monitoring sustained
    increases in a performance loss stream (e.g., per-step prequential log loss).

    Maintains:
      - Running mean m_t of observations since last reset/detection
      - Cumulative deviation U_t = sum_{j=1..t} (x_j - m_j - delta)
      - Minimum cumulative value M_t = min_{1..t} U_j
    Triggers when t >= min_instances and (U_t - M_t) > threshold.

    Default hyperparameters were selected on disjoint validation seeds (26..29)
    to eliminate false alarms on stationary opponents while preserving fast
    detection (~4.8 steps) on loss-spiking regime shifts.
    """

    def __init__(
        self,
        delta: float = 0.25,
        threshold: float = 12.0,
        min_instances: int = 20,
        reset_on_detect: bool = True,
        loss_cap: Optional[float] = 3.0,
    ) -> None:
        if delta < 0.0 or not math.isfinite(delta):
            raise ValueError(f"delta must be finite and >= 0, got {delta!r}")
        if threshold <= 0.0 or not math.isfinite(threshold):
            raise ValueError(f"threshold must be finite and > 0, got {threshold!r}")
        if min_instances < 1:
            raise ValueError(f"min_instances must be >= 1, got {min_instances!r}")
        if loss_cap is not None and (loss_cap <= 0.0 or not math.isfinite(loss_cap)):
            raise ValueError(f"loss_cap must be None or finite > 0, got {loss_cap!r}")

        self.delta: float = float(delta)
        self.threshold: float = float(threshold)
        self.min_instances: int = int(min_instances)
        self.reset_on_detect: bool = bool(reset_on_detect)
        self.loss_cap: Optional[float] = float(loss_cap) if loss_cap is not None else None

        self.total_observations: int = 0
        self.segment_observations: int = 0
        self.running_mean: float = 0.0
        self.cumulative_sum: float = 0.0
        self.min_cumulative_sum: float = 0.0
        self.change_detected: bool = False
        self.detection_events: List[int] = []

    def _reset_segment_stats(self) -> None:
        self.segment_observations = 0
        self.running_mean = 0.0
        self.cumulative_sum = 0.0
        self.min_cumulative_sum = 0.0

    def reset(self) -> None:
        """Clear all detector statistics, flags, and recorded detection events."""
        self.total_observations = 0
        self._reset_segment_stats()
        self.change_detected = False
        self.detection_events = []

    @property
    def statistic(self) -> float:
        """Current Page-Hinkley test statistic U_t - M_t."""
        return self.cumulative_sum - self.min_cumulative_sum

    def update(self, value: float, step_index: Optional[int] = None) -> bool:
        """
        Ingest a new scalar observation `value` (e.g., step log loss) and return
        True if a sustained upward shift is detected at this observation.
        """
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"value must be a finite real number, got {value!r}")

        x = float(value)
        if self.loss_cap is not None:
            x = min(x, self.loss_cap)

        obs_idx = self.total_observations if step_index is None else int(step_index)
        self.total_observations += 1
        self.segment_observations += 1

        n = self.segment_observations
        self.running_mean += (x - self.running_mean) / n
        self.cumulative_sum += x - self.running_mean - self.delta

        if n == 1 or self.cumulative_sum < self.min_cumulative_sum:
            self.min_cumulative_sum = self.cumulative_sum

        ph_stat = self.cumulative_sum - self.min_cumulative_sum
        detected = (n >= self.min_instances) and (ph_stat > self.threshold)
        self.change_detected = detected

        if detected:
            self.detection_events.append(obs_idx)
            if self.reset_on_detect:
                self._reset_segment_stats()

        return detected