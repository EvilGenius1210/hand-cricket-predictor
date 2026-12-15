from __future__ import annotations

from typing import Any, Dict, List, Optional

from hand_cricket_engine import Config, PlayerProfile


class BasePredictor:
    """
    Common stateful online interface for statistical, neural, and ensemble predictors.
    Predictors maintain their own internal history/buffers updated via `update()`,
    and compute next-move probabilities in `predict(context)` before observing the outcome.
    """

    name: str = "base_predictor"

    def __init__(self, config: Optional[Config] = None) -> None:
        self.cfg = config or Config()
        self.legal: List[int] = list(self.cfg.legal_numbers)
        self.K: int = len(self.legal)
        self._index: Dict[int, int] = {n: i for i, n in enumerate(self.legal)}

    def reset(self) -> None:
        raise NotImplementedError

    def predict(self, context: Optional[Dict[str, Any]] = None) -> List[float]:
        """Return unrounded probability distribution of length K summing to 1.0."""
        raise NotImplementedError

    def update(
        self,
        observed_move: int,
        context: Optional[Dict[str, Any]] = None,
        my_move: Optional[int] = None,
    ) -> None:
        """Update internal state AFTER predict() has been scored on observed_move."""
        raise NotImplementedError


class EngineSubmodelPredictor(BasePredictor):
    """
    Wraps a specific submodel (or the full adaptive mixture) from PlayerProfile
    in hand_cricket_engine.py without touching disk storage.
    """

    def __init__(
        self,
        model_name: str,
        config: Optional[Config] = None,
        display_name: Optional[str] = None,
    ) -> None:
        super().__init__(config=config)
        self.model_name = model_name
        self.name = display_name or model_name
        self._profile = PlayerProfile(player_id=f"eval_{self.name}", config=self.cfg)
        if model_name != "ensemble" and model_name not in self._profile.names:
            raise ValueError(
                f"Unknown model_name '{model_name}'. Available: {self._profile.names + ['ensemble']}"
            )

    def reset(self) -> None:
        self._profile = PlayerProfile(player_id=f"eval_{self.name}", config=self.cfg)

    def predict(self, context: Optional[Dict[str, Any]] = None) -> List[float]:
        ctx = self._profile.derive_ctx(context)
        preds = self._profile._all_predictions(ctx)
        if self.model_name == "ensemble":
            return self._profile._mix(preds)
        return list(preds[self.model_name])

    def update(
        self,
        observed_move: int,
        context: Optional[Dict[str, Any]] = None,
        my_move: Optional[int] = None,
    ) -> None:
        self._profile.update(observed_move=observed_move, context=context, my_move=my_move)


def build_statistical_baselines(config: Optional[Config] = None) -> List[BasePredictor]:
    """Build the 6 Phase-1 baseline predictors from hand_cricket_engine.py."""
    cfg = config or Config()
    return [
        EngineSubmodelPredictor("uniform", config=cfg, display_name="uniform"),
        EngineSubmodelPredictor("freq", config=cfg, display_name="freq"),
        EngineSubmodelPredictor("recency", config=cfg, display_name="recency"),
        EngineSubmodelPredictor("markov1", config=cfg, display_name="markov1"),
        EngineSubmodelPredictor("markov2", config=cfg, display_name="markov2"),
        EngineSubmodelPredictor("ensemble", config=cfg, display_name="existing_ensemble"),
    ]