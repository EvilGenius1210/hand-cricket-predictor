from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from hand_cricket_engine import Config
from src.evaluation.evaluator import evaluate_prequential
from src.models.gru_model import (
    GRUConfig,
    GRUPredictor,
    OpponentGRU,
    build_chronological_splits,
    encode_context,
    load_gru_checkpoint,
    save_gru_checkpoint,
    train_gru,
)
from src.simulation.opponents import AlternatingOpponent, BiasedOpponent
from src.simulation.simulator import SimulationResult, StepRecord, simulate_sequence


def test_opponent_gru_forward_shapes_and_probabilities() -> None:
    cfg = GRUConfig(num_classes=10, seq_len=8, embed_dim=8, hidden_dim=16, use_context=True)
    model = OpponentGRU(cfg)
    model.eval()

    opp_seq = torch.tensor([[0, 0, 1, 5, 10, 2, 3, 4], [1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    my_seq = torch.tensor([[0, 0, 2, 2, 3, 3, 4, 4], [5, 5, 6, 6, 7, 7, 8, 8]], dtype=torch.long)
    ctx_seq = torch.zeros((2, 8, 5), dtype=torch.float32)
    curr_ctx = torch.zeros((2, 5), dtype=torch.float32)

    logits = model.forward_logits(opp_seq, my_seq, ctx_seq, curr_ctx)
    assert logits.shape == (2, 10)

    probs = torch.softmax(logits, dim=-1)
    for row in probs.tolist():
        assert math.isclose(sum(row), 1.0, rel_tol=1e-6)
        assert all(0.0 <= p <= 1.0 for p in row)


def test_context_alignment_between_training_windows_and_online_predictor() -> None:
    """
    Verify that:
      1. Historical context vectors align 1:1 with historical moves (never overwritten by current context).
      2. Current context is passed separately at both partial-history (pad_len > 0) and full-history (pad_len == 0).
      3. Training window tensors match GRUPredictor._build_tensors() identically at every step.
    """
    ctx0 = {"role": "bat", "innings": 1, "wickets_left": 10, "max_wickets": 10, "score": 0, "target": None}
    ctx1 = {"role": "bat", "innings": 1, "wickets_left": 9, "max_wickets": 10, "score": 12, "target": None}
    ctx2 = {"role": "bowl", "innings": 2, "wickets_left": 7, "max_wickets": 10, "score": 35, "target": 60}

    steps = [
        StepRecord(step=0, opp_move=3, my_move=5, context=ctx0, opponent_meta={}),
        StepRecord(step=1, opp_move=7, my_move=2, context=ctx1, opponent_meta={}),
        StepRecord(step=2, opp_move=4, my_move=8, context=ctx2, opponent_meta={}),
        StepRecord(step=3, opp_move=1, my_move=1, context=ctx2, opponent_meta={}),
    ]
    sim = SimulationResult(opponent_name="dummy", seed=1, steps=steps)
    train_ds, _, _ = build_chronological_splits([sim], seq_len=2, train_ratio=0.99, val_ratio=0.0)

    # Step 1 (pad_len == 1): hist=[step 0], current=step 1
    opp_1, my_1, ctx_seq_1, curr_ctx_1, _ = train_ds[1]
    assert opp_1.tolist() == [0, 3]
    assert my_1.tolist() == [0, 5]
    assert ctx_seq_1[0].tolist() == [0.0] * 5
    assert ctx_seq_1[1].tolist() == pytest.approx(encode_context(ctx0))
    assert curr_ctx_1.tolist() == pytest.approx(encode_context(ctx1))

    # Step 2 (pad_len == 0): hist=[step 0, step 1], current=step 2
    opp_2, my_2, ctx_seq_2, curr_ctx_2, _ = train_ds[2]
    assert opp_2.tolist() == [3, 7]
    assert my_2.tolist() == [5, 2]
    assert ctx_seq_2[0].tolist() == pytest.approx(encode_context(ctx0))
    assert ctx_seq_2[1].tolist() == pytest.approx(encode_context(ctx1))
    assert curr_ctx_2.tolist() == pytest.approx(encode_context(ctx2))

    # Verify GRUPredictor builds identical tensors at step 1 and step 2
    model = OpponentGRU(GRUConfig(seq_len=2, embed_dim=4, hidden_dim=8, use_context=True))
    pred = GRUPredictor(model)
    pred.update(observed_move=3, context=ctx0, my_move=5)
    p_opp_1, p_my_1, p_ctx_1, p_curr_1 = pred._build_tensors(ctx1)
    assert p_opp_1.squeeze(0).tolist() == opp_1.tolist()
    assert p_my_1.squeeze(0).tolist() == my_1.tolist()
    assert torch.allclose(p_ctx_1.squeeze(0), ctx_seq_1)
    assert torch.allclose(p_curr_1.squeeze(0), curr_ctx_1)

    pred.update(observed_move=7, context=ctx1, my_move=2)
    p_opp_2, p_my_2, p_ctx_2, p_curr_2 = pred._build_tensors(ctx2)
    assert p_opp_2.squeeze(0).tolist() == opp_2.tolist()
    assert p_my_2.squeeze(0).tolist() == my_2.tolist()
    assert torch.allclose(p_ctx_2.squeeze(0), ctx_seq_2)
    assert torch.allclose(p_curr_2.squeeze(0), curr_ctx_2)


def test_chronological_splits_prevent_cross_partition_leakage() -> None:
    opp = AlternatingOpponent(pair=(4, 9), follow_prob=1.0, seed=12)
    sim = simulate_sequence(opp, num_steps=100, seed=12)

    train_ds, val_ds, test_ds = build_chronological_splits(
        [sim],
        seq_len=6,
        train_ratio=0.70,
        val_ratio=0.15,
    )

    assert len(train_ds) == 70
    assert len(val_ds) == 15
    assert len(test_ds) == 15

    for ds in (train_ds, val_ds, test_ds):
        opp_seq, my_seq, _, _, _ = ds[0]
        assert opp_seq.tolist() == [0] * 6
        assert my_seq.tolist() == [0] * 6


def test_gru_learns_alternating_pattern_and_beats_uniform() -> None:
    opp = AlternatingOpponent(pair=(4, 9), follow_prob=0.95, seed=21)
    train_sims = [simulate_sequence(opp, num_steps=200, seed=s) for s in range(10, 15)]
    train_ds, val_ds, _ = build_chronological_splits(train_sims, seq_len=8, train_ratio=0.80, val_ratio=0.15)

    cfg = GRUConfig(
        num_classes=10,
        seq_len=8,
        embed_dim=12,
        hidden_dim=24,
        num_layers=1,
        dropout=0.0,
        lr=5e-3,
        batch_size=32,
        epochs=20,
        patience=6,
        seed=21,
    )
    model, history = train_gru(train_ds, val_ds, cfg)
    assert history.best_val_loss < math.log(10)

    eval_sim = simulate_sequence(opp, num_steps=120, seed=99)
    predictor = GRUPredictor(model, config=Config(legal_numbers=tuple(range(1, 11))), display_name="gru_test")
    res = evaluate_prequential(predictor, eval_sim)

    assert res.num_steps == 120
    assert res.mean_log_loss < 0.80
    assert res.mean_accuracy > 0.75


def test_gru_checkpoint_roundtrip(tmp_path: Path) -> None:
    cfg = GRUConfig(seq_len=6, embed_dim=8, hidden_dim=16, seed=7)
    model = OpponentGRU(cfg)
    model.eval()
    ckpt_path = tmp_path / "test_gru.pt"
    save_gru_checkpoint(str(ckpt_path), model)

    loaded_model, loaded_cfg = load_gru_checkpoint(str(ckpt_path))
    assert loaded_cfg == cfg

    opp_seq = torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.long)
    my_seq = torch.tensor([[0, 2, 3, 4, 5, 6]], dtype=torch.long)
    ctx_seq = torch.zeros((1, 6, 5), dtype=torch.float32)
    curr_ctx = torch.zeros((1, 5), dtype=torch.float32)

    with torch.no_grad():
        out_orig = model.forward_logits(opp_seq, my_seq, ctx_seq, curr_ctx)
        out_loaded = loaded_model.forward_logits(opp_seq, my_seq, ctx_seq, curr_ctx)
    assert torch.allclose(out_orig, out_loaded, atol=1e-6)


def test_gru_predictor_online_update_and_reset_restores_weights() -> None:
    cfg = GRUConfig(seq_len=4, embed_dim=8, hidden_dim=16, dropout=0.0, seed=19)
    model = OpponentGRU(cfg)
    pred = GRUPredictor(model, online_lr=1e-2)

    initial_probs = pred.predict()
    pred.update(observed_move=6, my_move=3)
    after_update_probs = pred.predict()
    assert initial_probs != after_update_probs

    pred.reset()
    after_reset_probs = pred.predict()
    assert after_reset_probs == pytest.approx(initial_probs, abs=1e-6)


def test_gru_invalid_configs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        GRUConfig(seq_len=0)
    with pytest.raises(ValueError):
        GRUConfig(dropout=1.0)
    with pytest.raises(ValueError):
        GRUConfig(lr=-1e-3)

    model = OpponentGRU(GRUConfig())
    with pytest.raises(ValueError):
        GRUPredictor(model, online_lr=-0.1)
    with pytest.raises(ValueError):
        GRUPredictor(model, prob_floor=1.0)


def test_gru_predictor_prequential_no_future_leakage() -> None:
    cfg_engine = Config(legal_numbers=tuple(range(1, 11)))
    gru_cfg = GRUConfig(seq_len=6, embed_dim=8, hidden_dim=16, seed=33)
    model = OpponentGRU(gru_cfg)

    opp = BiasedOpponent(favoured_numbers=(3, 7), favoured_mass=0.80, seed=55)
    sim_short = simulate_sequence(opp, num_steps=20, seed=55)
    sim_long = simulate_sequence(opp, num_steps=80, seed=55)

    pred_a = GRUPredictor(model, config=cfg_engine, online_lr=1e-3)
    pred_b = GRUPredictor(model, config=cfg_engine, online_lr=1e-3)

    res_short = evaluate_prequential(pred_a, sim_short)
    res_long = evaluate_prequential(pred_b, sim_long)

    assert res_short.predicted_probs == res_long.predicted_probs[:20]
    assert res_short.step_log_losses == res_long.step_log_losses[:20]