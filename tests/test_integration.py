from __future__ import annotations

from hand_cricket_engine import Config, MovePredictor, StrategyEngine
from src.simulation.opponents import BiasedOpponent
from src.simulation.simulator import simulate_match


def test_end_to_end_match_with_predictor_and_strategy() -> None:
    cfg = Config(legal_numbers=tuple(range(1, 11)))
    predictor = MovePredictor(store_dir=None, config=cfg, autosave=False)
    strategy = StrategyEngine(temperature=0.8, exploration_floor=0.10)
    opponent = BiasedOpponent(favoured_numbers=(4, 8), favoured_mass=0.75, seed=55)

    def ai_move_fn(ai_role: str, opp_context: dict) -> int:
        pred_out = predictor.predict("integration_opp", context=opp_context, difficulty="expert")
        return strategy.select_ai_move(
            role=ai_role,
            probs=pred_out["predicted_probabilities"],
            context=opp_context,
            difficulty="expert",
        )

    def post_step_hook(rec) -> None:
        predictor.update(
            "integration_opp",
            observed_move=rec.opp_move,
            context=rec.context,
            my_move=rec.my_move,
        )

    res = simulate_match(
        opponent=opponent,
        seed=55,
        max_wickets=3,
        session_id="int_sess",
        ai_move_fn=ai_move_fn,
        post_step_hook=post_step_hook,
    )

    assert res.summary["winner"] in ("ai", "opponent")
    assert len(predictor.profile("integration_opp").records) == len(res.steps)