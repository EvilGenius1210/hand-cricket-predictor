from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple


LEGAL_NUMBERS: Tuple[int, ...] = tuple(range(1, 11))


class BaseOpponent:
    """Base interface for reproducible synthetic Hand-Cricket opponents."""

    name: str = "base"

    def __init__(
        self,
        legal_numbers: Sequence[int] = LEGAL_NUMBERS,
        seed: Optional[int] = None,
    ) -> None:
        self.legal_numbers: Tuple[int, ...] = tuple(legal_numbers)
        if not self.legal_numbers:
            raise ValueError("legal_numbers must be non-empty.")
        self._initial_seed = seed
        self.rng = random.Random(seed)
        self.step: int = 0
        self.history: List[int] = []
        self.my_history: List[Optional[int]] = []

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset internal state and RNG before a new experimental run."""
        active_seed = self._initial_seed if seed is None else seed
        if seed is not None:
            self._initial_seed = seed
        self.rng = random.Random(active_seed)
        self.step = 0
        self.history.clear()
        self.my_history.clear()

    def act(
        self,
        context: Optional[Dict[str, Any]] = None,
        my_prev_move: Optional[int] = None,
    ) -> int:
        """Choose the next move in legal_numbers before observing outcome."""
        raise NotImplementedError

    def observe_outcome(
        self,
        opp_move: int,
        my_move: Optional[int] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Advance internal state after a ball resolves."""
        self.history.append(opp_move)
        self.my_history.append(my_move)
        self.step += 1

    def metadata(self) -> Dict[str, Any]:
        """Return ground-truth regime/parameter metadata for evaluation & explainability."""
        return {"name": self.name, "step": self.step}

    def _sample_weighted(self, weights: Sequence[float]) -> int:
        return self.rng.choices(self.legal_numbers, weights=weights, k=1)[0]


class RandomOpponent(BaseOpponent):
    """Uniform random baseline over 1..10."""

    name = "random"

    def act(
        self,
        context: Optional[Dict[str, Any]] = None,
        my_prev_move: Optional[int] = None,
    ) -> int:
        return self.rng.choice(self.legal_numbers)


class BiasedOpponent(BaseOpponent):
    """Favours a subset of preferred numbers; tests frequency models."""

    name = "biased"

    def __init__(
        self,
        favoured_numbers: Sequence[int] = (3, 7, 8),
        favoured_mass: float = 0.70,
        legal_numbers: Sequence[int] = LEGAL_NUMBERS,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(legal_numbers=legal_numbers, seed=seed)
        if not (0.0 < favoured_mass < 1.0):
            raise ValueError("favoured_mass must be strictly between 0 and 1.")
        self.favoured = set(favoured_numbers)
        if not self.favoured.issubset(self.legal_numbers) or not self.favoured:
            raise ValueError("favoured_numbers must be a non-empty subset of legal_numbers.")
        if len(self.favoured) == len(self.legal_numbers):
            raise ValueError("favoured_numbers cannot equal all legal_numbers.")

        self.favoured_mass = favoured_mass
        n_fav = len(self.favoured)
        n_other = len(self.legal_numbers) - n_fav
        w_fav = favoured_mass / n_fav
        w_other = (1.0 - favoured_mass) / n_other
        self._weights = [w_fav if n in self.favoured else w_other for n in self.legal_numbers]

    def act(
        self,
        context: Optional[Dict[str, Any]] = None,
        my_prev_move: Optional[int] = None,
    ) -> int:
        return self._sample_weighted(self._weights)

    def metadata(self) -> Dict[str, Any]:
        return {
            **super().metadata(),
            "favoured_numbers": sorted(self.favoured),
            "favoured_mass": self.favoured_mass,
        }


class RepetitiveOpponent(BaseOpponent):
    """Strongly repeats a single anchor number with light noise; tests frequency & recency."""

    name = "repetitive"

    def __init__(
        self,
        anchor: int = 6,
        repeat_prob: float = 0.80,
        legal_numbers: Sequence[int] = LEGAL_NUMBERS,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(legal_numbers=legal_numbers, seed=seed)
        if anchor not in self.legal_numbers:
            raise ValueError(f"anchor={anchor} not in legal_numbers.")
        if not (0.0 <= repeat_prob <= 1.0):
            raise ValueError("repeat_prob must be in [0, 1].")
        self.anchor = anchor
        self.repeat_prob = repeat_prob
        self._others = [n for n in self.legal_numbers if n != anchor]

    def act(
        self,
        context: Optional[Dict[str, Any]] = None,
        my_prev_move: Optional[int] = None,
    ) -> int:
        if self.rng.random() < self.repeat_prob or not self._others:
            return self.anchor
        return self.rng.choice(self._others)

    def metadata(self) -> Dict[str, Any]:
        return {
            **super().metadata(),
            "anchor": self.anchor,
            "repeat_prob": self.repeat_prob,
        }


class AlternatingOpponent(BaseOpponent):
    """Alternates between two numbers with optional slip noise; tests Markov models."""

    name = "alternating"

    def __init__(
        self,
        pair: Tuple[int, int] = (4, 9),
        follow_prob: float = 0.90,
        legal_numbers: Sequence[int] = LEGAL_NUMBERS,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(legal_numbers=legal_numbers, seed=seed)
        if len(pair) != 2 or pair[0] == pair[1] or not set(pair).issubset(self.legal_numbers):
            raise ValueError("pair must be two distinct numbers from legal_numbers.")
        if not (0.0 <= follow_prob <= 1.0):
            raise ValueError("follow_prob must be in [0, 1].")
        self.pair = pair
        self.follow_prob = follow_prob

    def act(
        self,
        context: Optional[Dict[str, Any]] = None,
        my_prev_move: Optional[int] = None,
    ) -> int:
        expected = self.pair[self.step % 2]
        if self.rng.random() < self.follow_prob:
            return expected
        alternatives = [n for n in self.legal_numbers if n != expected]
        return self.rng.choice(alternatives)

    def metadata(self) -> Dict[str, Any]:
        return {
            **super().metadata(),
            "pair": self.pair,
            "follow_prob": self.follow_prob,
        }


class ReactiveOpponent(BaseOpponent):
    """
    Conditions move on the AI's previous move (`my_prev_move`).
    When `my_prev_move` is None (e.g., first ball of a new innings), falls back to a uniform draw
    rather than reading stale history across innings boundaries.
    """

    name = "reactive"

    def __init__(
        self,
        offset: int = 1,
        react_prob: float = 0.75,
        legal_numbers: Sequence[int] = LEGAL_NUMBERS,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(legal_numbers=legal_numbers, seed=seed)
        if not (0.0 <= react_prob <= 1.0):
            raise ValueError("react_prob must be in [0, 1].")
        self.offset = offset
        self.react_prob = react_prob
        self._index = {n: i for i, n in enumerate(self.legal_numbers)}

    def act(
        self,
        context: Optional[Dict[str, Any]] = None,
        my_prev_move: Optional[int] = None,
    ) -> int:
        if my_prev_move is None or my_prev_move not in self._index:
            return self.rng.choice(self.legal_numbers)

        target_idx = (self._index[my_prev_move] + self.offset) % len(self.legal_numbers)
        target_move = self.legal_numbers[target_idx]
        if self.rng.random() < self.react_prob:
            return target_move
        alternatives = [n for n in self.legal_numbers if n != target_move]
        return self.rng.choice(alternatives)

    def metadata(self) -> Dict[str, Any]:
        return {
            **super().metadata(),
            "offset": self.offset,
            "react_prob": self.react_prob,
        }


class SwitchingOpponent(BaseOpponent):
    """
    Switches from phase_1 opponent to phase_2 opponent at `switch_at`; tests adaptation & BOCPD.
    State semantics: only the currently active component (`phase_1` before `switch_at`, `phase_2`
    from `switch_at` onward) receives `observe_outcome()`, so `phase_2` starts at step 0 at the switch.
    """

    name = "switching"

    def __init__(
        self,
        phase_1: Optional[BaseOpponent] = None,
        phase_2: Optional[BaseOpponent] = None,
        switch_at: int = 50,
        legal_numbers: Sequence[int] = LEGAL_NUMBERS,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(legal_numbers=legal_numbers, seed=seed)
        self.switch_at = switch_at
        self.phase_1 = phase_1 or BiasedOpponent(
            favoured_numbers=(2, 3), favoured_mass=0.75, legal_numbers=legal_numbers
        )
        self.phase_2 = phase_2 or AlternatingOpponent(
            pair=(8, 10), follow_prob=0.90, legal_numbers=legal_numbers
        )
        self._sync_sub_seeds(seed)

    def _sync_sub_seeds(self, seed: Optional[int]) -> None:
        if seed is not None:
            self.phase_1.reset(seed + 10_000)
            self.phase_2.reset(seed + 20_000)

    def reset(self, seed: Optional[int] = None) -> None:
        super().reset(seed=seed)
        active_seed = self._initial_seed if seed is None else seed
        if active_seed is not None:
            self._sync_sub_seeds(active_seed)
        else:
            self.phase_1.reset()
            self.phase_2.reset()

    @property
    def active_opponent(self) -> BaseOpponent:
        return self.phase_1 if self.step < self.switch_at else self.phase_2

    def act(
        self,
        context: Optional[Dict[str, Any]] = None,
        my_prev_move: Optional[int] = None,
    ) -> int:
        return self.active_opponent.act(context=context, my_prev_move=my_prev_move)

    def observe_outcome(
        self,
        opp_move: int,
        my_move: Optional[int] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.active_opponent.observe_outcome(opp_move=opp_move, my_move=my_move, context=context)
        super().observe_outcome(opp_move=opp_move, my_move=my_move, context=context)

    def metadata(self) -> Dict[str, Any]:
        return {
            **super().metadata(),
            "switch_at": self.switch_at,
            "current_regime": self.active_opponent.name,
            "phase_1": self.phase_1.name,
            "phase_2": self.phase_2.name,
        }


class MixedOpponent(BaseOpponent):
    """
    Probabilistically blends two sub-opponents on each ball.
    State semantics: both `opponent_a` and `opponent_b` receive `observe_outcome()` on every ball
    so time-indexed components (such as AlternatingOpponent) remain synchronized with global step parity.
    """

    name = "mixed"

    def __init__(
        self,
        opponent_a: Optional[BaseOpponent] = None,
        opponent_b: Optional[BaseOpponent] = None,
        weight_a: float = 0.60,
        legal_numbers: Sequence[int] = LEGAL_NUMBERS,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(legal_numbers=legal_numbers, seed=seed)
        if not (0.0 <= weight_a <= 1.0):
            raise ValueError("weight_a must be in [0, 1].")
        self.weight_a = weight_a
        self.opponent_a = opponent_a or BiasedOpponent(
            favoured_numbers=(6, 7), favoured_mass=0.70, legal_numbers=legal_numbers
        )
        self.opponent_b = opponent_b or AlternatingOpponent(
            pair=(2, 9), follow_prob=0.90, legal_numbers=legal_numbers
        )
        self._last_chosen: str = self.opponent_a.name
        self._sync_sub_seeds(seed)

    def _sync_sub_seeds(self, seed: Optional[int]) -> None:
        if seed is not None:
            self.opponent_a.reset(seed + 30_000)
            self.opponent_b.reset(seed + 40_000)

    def reset(self, seed: Optional[int] = None) -> None:
        super().reset(seed=seed)
        active_seed = self._initial_seed if seed is None else seed
        if active_seed is not None:
            self._sync_sub_seeds(active_seed)
        else:
            self.opponent_a.reset()
            self.opponent_b.reset()
        self._last_chosen = self.opponent_a.name

    def act(
        self,
        context: Optional[Dict[str, Any]] = None,
        my_prev_move: Optional[int] = None,
    ) -> int:
        chosen = self.opponent_a if self.rng.random() < self.weight_a else self.opponent_b
        self._last_chosen = chosen.name
        return chosen.act(context=context, my_prev_move=my_prev_move)

    def observe_outcome(
        self,
        opp_move: int,
        my_move: Optional[int] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.opponent_a.observe_outcome(opp_move=opp_move, my_move=my_move, context=context)
        self.opponent_b.observe_outcome(opp_move=opp_move, my_move=my_move, context=context)
        super().observe_outcome(opp_move=opp_move, my_move=my_move, context=context)

    def metadata(self) -> Dict[str, Any]:
        return {
            **super().metadata(),
            "weight_a": self.weight_a,
            "opponent_a": self.opponent_a.name,
            "opponent_b": self.opponent_b.name,
            "last_chosen": self._last_chosen,
        }


def build_default_opponents(seed: int = 42) -> Dict[str, BaseOpponent]:
    """Instantiate the standard suite of synthetic opponents with distinct seeds."""
    return {
        "random": RandomOpponent(seed=seed),
        "biased": BiasedOpponent(favoured_numbers=(3, 7, 8), favoured_mass=0.70, seed=seed + 1),
        "repetitive": RepetitiveOpponent(anchor=6, repeat_prob=0.80, seed=seed + 2),
        "alternating": AlternatingOpponent(pair=(4, 9), follow_prob=0.90, seed=seed + 3),
        "reactive": ReactiveOpponent(offset=1, react_prob=0.75, seed=seed + 4),
        "switching": SwitchingOpponent(switch_at=50, seed=seed + 5),
        "switching_late": SwitchingOpponent(
            phase_1=AlternatingOpponent(pair=(1, 5), follow_prob=0.90),
            phase_2=BiasedOpponent(favoured_numbers=(7, 9), favoured_mass=0.80),
            switch_at=150,
            seed=seed + 6,
        ),
        "mixed": MixedOpponent(weight_a=0.60, seed=seed + 7),
    }