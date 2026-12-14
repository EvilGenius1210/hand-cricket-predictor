from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from hand_cricket_engine import StrategyEngine
from src.simulation.opponents import BaseOpponent, LEGAL_NUMBERS


@dataclass
class StepRecord:
    """Single ball observation with game context and ground-truth opponent metadata."""

    step: int
    opp_move: int
    my_move: int
    context: Dict[str, Any]
    opponent_meta: Dict[str, Any]
    is_wicket: bool = False
    runs_scored: int = 0


@dataclass
class SimulationResult:
    """Container for simulated sequences or full matches."""

    opponent_name: str
    seed: int
    steps: List[StepRecord] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)


def _default_ai_policy(
    legal_numbers: Sequence[int],
    rng: random.Random,
) -> Callable[[str, Dict[str, float], Dict[str, Any]], int]:
    """Uniform random AI move generator for isolated predictor benchmarking."""

    def _select(role: str, probs: Dict[str, float], context: Dict[str, Any]) -> int:
        return rng.choice(legal_numbers)

    return _select


def simulate_sequence(
    opponent: BaseOpponent,
    num_steps: int = 200,
    seed: int = 42,
    session_id: str = "sim_seq",
    ai_policy: Optional[Callable[[str, Dict[str, float], Dict[str, Any]], int]] = None,
    max_wickets: int = 10,
) -> SimulationResult:
    """
    Generate a continuous sequence of `num_steps` balls against `opponent`.
    Resets score/wickets when an innings concludes so sequences reach exact `num_steps`
    length for prequential benchmarking and GRU sequence training.
    """
    opponent.reset(seed=seed)
    rng = random.Random(seed + 99_991)
    policy = ai_policy or _default_ai_policy(opponent.legal_numbers, rng)
    uniform_probs = {str(n): 1.0 / len(opponent.legal_numbers) for n in opponent.legal_numbers}

    steps: List[StepRecord] = []
    game_id = 1
    innings = 1
    opp_role = "bat"
    score = 0
    wickets = 0
    target: Optional[int] = None
    last_ai_move: Optional[int] = None

    for t in range(num_steps):
        ai_role = "bowl" if opp_role == "bat" else "bat"
        context: Dict[str, Any] = {
            "session_id": session_id,
            "game_id": game_id,
            "innings": innings,
            "role": opp_role,
            "score": score,
            "target": target,
            "wickets_left": max_wickets - wickets,
            "max_wickets": max_wickets,
        }

        my_move = policy(ai_role, uniform_probs, context)
        opp_move = opponent.act(context=context, my_prev_move=last_ai_move)
        meta = opponent.metadata()

        is_wicket = opp_move == my_move
        runs = 0
        if is_wicket:
            wickets += 1
        else:
            runs = opp_move if opp_role == "bat" else my_move
            score += runs

        opponent.observe_outcome(opp_move=opp_move, my_move=my_move, context=context)
        steps.append(
            StepRecord(
                step=t,
                opp_move=opp_move,
                my_move=my_move,
                context=context,
                opponent_meta=meta,
                is_wicket=is_wicket,
                runs_scored=runs,
            )
        )
        last_ai_move = my_move

        # Transition innings/games naturally while continuing up to num_steps
        innings_over = wickets >= max_wickets or (target is not None and score >= target)
        if innings_over:
            if innings == 1:
                target = score + 1
                innings = 2
                opp_role = "bowl" if opp_role == "bat" else "bat"
            else:
                game_id += 1
                innings = 1
                opp_role = "bat" if game_id % 2 == 1 else "bowl"
                target = None
            score = 0
            wickets = 0
            last_ai_move = None

    return SimulationResult(
        opponent_name=opponent.name,
        seed=seed,
        steps=steps,
        summary={"num_steps": num_steps, "games_completed": game_id - 1},
    )


def simulate_match(
    opponent: BaseOpponent,
    seed: int = 42,
    max_wickets: int = 1,
    session_id: str = "sim_match",
    game_id: int = 1,
    ai_move_fn: Optional[Callable[[str, Dict[str, Any]], int]] = None,
    post_step_hook: Optional[Callable[[StepRecord], None]] = None,
) -> SimulationResult:
    """
    Simulate a complete 2-innings Hand Cricket match against `opponent`.
    Optional `ai_move_fn(ai_role, opp_context)` and `post_step_hook(record)`
    allow closed-loop evaluation with MovePredictor and StrategyEngine.
    """
    opponent.reset(seed=seed)
    rng = random.Random(seed + 77_777)
    strategy = StrategyEngine() if ai_move_fn is None else None
    uniform_probs = {str(n): 1.0 / len(LEGAL_NUMBERS) for n in LEGAL_NUMBERS}

    opp_role_inn1 = "bat" if rng.random() < 0.5 else "bowl"
    steps: List[StepRecord] = []
    global_step = 0

    def _play_innings(innings: int, opp_role: str, target: Optional[int]) -> int:
        nonlocal global_step
        ai_role = "bowl" if opp_role == "bat" else "bat"
        score = 0
        wickets = 0
        last_ai_move: Optional[int] = None

        while wickets < max_wickets:
            if target is not None and score >= target:
                break

            context: Dict[str, Any] = {
                "session_id": session_id,
                "game_id": game_id,
                "innings": innings,
                "role": opp_role,
                "score": score,
                "target": target,
                "wickets_left": max_wickets - wickets,
                "max_wickets": max_wickets,
            }

            if ai_move_fn is not None:
                my_move = ai_move_fn(ai_role, context)
            else:
                assert strategy is not None
                my_move = strategy.select_ai_move(ai_role, uniform_probs, context, difficulty="hard")

            opp_move = opponent.act(context=context, my_prev_move=last_ai_move)
            meta = opponent.metadata()

            is_wicket = opp_move == my_move
            runs = 0
            if is_wicket:
                wickets += 1
            else:
                runs = opp_move if opp_role == "bat" else my_move
                score += runs

            opponent.observe_outcome(opp_move=opp_move, my_move=my_move, context=context)

            rec = StepRecord(
                step=global_step,
                opp_move=opp_move,
                my_move=my_move,
                context=context,
                opponent_meta=meta,
                is_wicket=is_wicket,
                runs_scored=runs,
            )
            steps.append(rec)
            if post_step_hook is not None:
                post_step_hook(rec)

            last_ai_move = my_move
            global_step += 1

        return score

    score_inn1 = _play_innings(innings=1, opp_role=opp_role_inn1, target=None)
    target = score_inn1 + 1
    opp_role_inn2 = "bowl" if opp_role_inn1 == "bat" else "bat"
    score_inn2 = _play_innings(innings=2, opp_role=opp_role_inn2, target=target)

    inn2_batsman = "opponent" if opp_role_inn2 == "bat" else "ai"
    winner = inn2_batsman if score_inn2 >= target else ("ai" if inn2_batsman == "opponent" else "opponent")

    return SimulationResult(
        opponent_name=opponent.name,
        seed=seed,
        steps=steps,
        summary={
            "winner": winner,
            "innings_1_score": score_inn1,
            "innings_2_score": score_inn2,
            "target": target,
            "total_balls": len(steps),
        },
    )