from __future__ import annotations

from src.simulation.opponents import (
    AlternatingOpponent,
    BiasedOpponent,
    MixedOpponent,
    RandomOpponent,
    ReactiveOpponent,
    RepetitiveOpponent,
    SwitchingOpponent,
    build_default_opponents,
)
from src.simulation.simulator import simulate_match, simulate_sequence


def test_seed_reproducibility() -> None:
    opponents_1 = build_default_opponents(seed=42)
    opponents_2 = build_default_opponents(seed=42)

    for name in opponents_1:
        res_1 = simulate_sequence(opponents_1[name], num_steps=120, seed=42)
        res_2 = simulate_sequence(opponents_2[name], num_steps=120, seed=42)

        moves_1 = [s.opp_move for s in res_1.steps]
        moves_2 = [s.opp_move for s in res_2.steps]
        assert moves_1 == moves_2, f"Non-deterministic output for opponent '{name}'"


def test_different_seeds_diverge() -> None:
    opp_a = RandomOpponent(seed=1)
    opp_b = RandomOpponent(seed=2)

    moves_a = [s.opp_move for s in simulate_sequence(opp_a, num_steps=60, seed=1).steps]
    moves_b = [s.opp_move for s in simulate_sequence(opp_b, num_steps=60, seed=2).steps]
    assert moves_a != moves_b


def test_biased_opponent_distribution() -> None:
    opp = BiasedOpponent(favoured_numbers=(3, 7), favoured_mass=0.80, seed=7)
    res = simulate_sequence(opp, num_steps=500, seed=7)
    fav_count = sum(1 for s in res.steps if s.opp_move in (3, 7))
    assert fav_count / len(res.steps) > 0.70


def test_repetitive_opponent_anchor_dominance() -> None:
    opp = RepetitiveOpponent(anchor=6, repeat_prob=0.85, seed=11)
    res = simulate_sequence(opp, num_steps=300, seed=11)
    anchor_count = sum(1 for s in res.steps if s.opp_move == 6)
    assert anchor_count / len(res.steps) > 0.75


def test_alternating_opponent_pattern() -> None:
    opp = AlternatingOpponent(pair=(4, 9), follow_prob=1.0, seed=13)
    res = simulate_sequence(opp, num_steps=20, seed=13)
    expected = [4 if i % 2 == 0 else 9 for i in range(20)]
    assert [s.opp_move for s in res.steps] == expected


def test_reactive_opponent_tracks_ai_prev_move_within_innings() -> None:
    opp = ReactiveOpponent(offset=1, react_prob=1.0, seed=19)
    res = simulate_sequence(opp, num_steps=50, seed=19, max_wickets=10)
    for idx in range(1, len(res.steps)):
        prev_step = res.steps[idx - 1]
        curr_step = res.steps[idx]
        if prev_step.context["innings"] == curr_step.context["innings"]:
            expected = (prev_step.my_move % 10) + 1
            assert curr_step.opp_move == expected


def test_reactive_opponent_does_not_leak_across_innings() -> None:
    opp = ReactiveOpponent(offset=1, react_prob=1.0, seed=21)
    first_ball_moves = set()
    for s in range(100, 140):
        opp.reset(seed=s)
        opp.observe_outcome(opp_move=3, my_move=5, context={"innings": 1})
        first_ball_moves.add(opp.act(context={"innings": 2}, my_prev_move=None))
    assert len(first_ball_moves) > 1


def test_simulate_sequence_innings_transition_resets_reactive_history() -> None:
    """
    End-to-end simulator check: when max_wickets=1 and AI always plays 4,
    the ball right after a wicket (start of Innings 2) must NOT deterministically
    react to Innings 1's final AI move (which would always be 5).
    """
    post_wicket_moves = set()
    for seed in range(200, 260):
        opp = ReactiveOpponent(offset=1, react_prob=1.0, seed=seed)
        res = simulate_sequence(
            opponent=opp,
            num_steps=30,
            seed=seed,
            ai_policy=lambda role, probs, ctx: 4,
            max_wickets=1,
        )
        for idx in range(1, len(res.steps)):
            prev_s = res.steps[idx - 1]
            curr_s = res.steps[idx]
            if prev_s.is_wicket and curr_s.context["innings"] != prev_s.context["innings"]:
                post_wicket_moves.add(curr_s.opp_move)
                break

    assert len(post_wicket_moves) > 1


def test_switching_opponent_changepoint_metadata() -> None:
    opp = SwitchingOpponent(
        phase_1=RepetitiveOpponent(anchor=2, repeat_prob=1.0),
        phase_2=RepetitiveOpponent(anchor=9, repeat_prob=1.0),
        switch_at=25,
        seed=23,
    )
    res = simulate_sequence(opp, num_steps=50, seed=23)

    first_half = res.steps[:25]
    second_half = res.steps[25:]

    assert all(s.opp_move == 2 for s in first_half)
    assert all(s.opponent_meta["current_regime"] == "repetitive" for s in first_half)
    assert all(s.opp_move == 9 for s in second_half)


def test_mixed_opponent_blends_regimes() -> None:
    opp = MixedOpponent(
        opponent_a=RepetitiveOpponent(anchor=1, repeat_prob=1.0),
        opponent_b=RepetitiveOpponent(anchor=10, repeat_prob=1.0),
        weight_a=0.50,
        seed=29,
    )
    res = simulate_sequence(opp, num_steps=400, seed=29)
    moves = {s.opp_move for s in res.steps}
    assert moves == {1, 10}
    count_1 = sum(1 for s in res.steps if s.opp_move == 1)
    assert 0.35 < count_1 / len(res.steps) < 0.65


def test_simulate_match_completes_two_innings() -> None:
    opp = BiasedOpponent(favoured_numbers=(5, 6), favoured_mass=0.70, seed=31)
    res = simulate_match(opp, seed=31, max_wickets=2)

    assert res.summary["winner"] in ("ai", "opponent")
    assert res.summary["total_balls"] == len(res.steps)
    assert res.summary["total_balls"] >= 2

    required_keys = {
        "session_id",
        "game_id",
        "innings",
        "role",
        "score",
        "target",
        "wickets_left",
        "max_wickets",
    }
    for step in res.steps:
        assert required_keys.issubset(step.context.keys())
        assert 1 <= step.opp_move <= 10
        assert 1 <= step.my_move <= 10