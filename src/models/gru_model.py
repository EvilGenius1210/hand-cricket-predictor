from __future__ import annotations

import os
import random
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from hand_cricket_engine import Config
from src.models.statistical import BasePredictor
from src.simulation.simulator import SimulationResult, StepRecord

torch.set_num_threads(1)

CONTEXT_DIM = 5


def set_torch_seed(seed: int) -> None:
    """Set deterministic seeds for Python and PyTorch CPU execution."""
    random.seed(seed)
    torch.manual_seed(seed)


def encode_context(context: Optional[Dict[str, Any]]) -> List[float]:
    """
    Convert a Hand-Cricket step context dictionary into a 5-element normalized float vector:
      [role_is_bat, innings_is_2, wickets_ratio, score_scaled, target_gap_scaled]
    """
    if not context:
        return [0.0, 0.0, 1.0, 0.0, 0.0]

    role_is_bat = 1.0 if context.get("role") == "bat" else 0.0
    innings_is_2 = 1.0 if context.get("innings") == 2 else 0.0

    max_w = max(float(context.get("max_wickets", 10)), 1.0)
    wickets_left = float(context.get("wickets_left", max_w))
    wickets_ratio = max(0.0, min(1.0, wickets_left / max_w))

    score = float(context.get("score", 0))
    score_scaled = min(score / 100.0, 2.0)

    target = context.get("target")
    if target is not None:
        gap = float(target) - score
        target_gap_scaled = max(-1.0, min(1.0, gap / 50.0))
    else:
        target_gap_scaled = 0.0

    return [role_is_bat, innings_is_2, wickets_ratio, score_scaled, target_gap_scaled]


@dataclass
class GRUConfig:
    """Hyperparameters for OpponentGRU architecture and training."""

    num_classes: int = 10
    seq_len: int = 16
    embed_dim: int = 16
    hidden_dim: int = 32
    num_layers: int = 1
    dropout: float = 0.1
    use_context: bool = True
    lr: float = 3e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 20
    patience: int = 4
    seed: int = 42

    def __post_init__(self) -> None:
        if self.num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {self.num_classes}")
        if self.seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {self.seq_len}")
        if self.embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, got {self.embed_dim}")
        if self.hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {self.hidden_dim}")
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience}")


class SequenceWindowDataset(Dataset):
    """
    Sliding-window dataset over chronological trajectory segments.
    Each item returns:
      - opp_seq:  LongTensor [seq_len]   (historical opponent moves; 0 = <PAD>)
      - my_seq:   LongTensor [seq_len]   (historical agent moves; 0 = <NONE/PAD>)
      - ctx_seq:  FloatTensor [seq_len, CONTEXT_DIM] (historical contexts aligned 1:1 with moves)
      - curr_ctx: FloatTensor [CONTEXT_DIM] (current pre-move context at prediction step t)
      - target:   LongTensor []          (observed opponent move class index 0..K-1)
    """

    def __init__(
        self,
        samples: Sequence[Tuple[List[int], List[int], List[List[float]], List[float], int]],
    ) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        opp_seq, my_seq, ctx_seq, curr_ctx, target_idx = self.samples[idx]
        return (
            torch.tensor(opp_seq, dtype=torch.long),
            torch.tensor(my_seq, dtype=torch.long),
            torch.tensor(ctx_seq, dtype=torch.float32),
            torch.tensor(curr_ctx, dtype=torch.float32),
            torch.tensor(target_idx, dtype=torch.long),
        )


def _extract_windows_from_segment(
    steps: Sequence[StepRecord],
    index_map: Dict[int, int],
    seq_len: int,
) -> List[Tuple[List[int], List[int], List[List[float]], List[float], int]]:
    """
    Build supervised (opp_seq, my_seq, ctx_seq, curr_ctx, target_class) examples strictly inside `steps`.
    Historical context vectors in `ctx_seq` remain strictly aligned with their corresponding
    historical moves in `hist`, while `curr_ctx` carries `rec.context` separately.
    """
    samples: List[Tuple[List[int], List[int], List[List[float]], List[float], int]] = []
    zero_ctx = [0.0] * CONTEXT_DIM

    for i, rec in enumerate(steps):
        start = max(0, i - seq_len)
        hist = steps[start:i]
        pad_len = seq_len - len(hist)

        opp_tokens = [0] * pad_len + [index_map[h.opp_move] + 1 for h in hist]
        my_tokens = [0] * pad_len + [
            (index_map[h.my_move] + 1 if h.my_move in index_map else 0) for h in hist
        ]
        ctx_vecs = [zero_ctx[:] for _ in range(pad_len)] + [encode_context(h.context) for h in hist]
        curr_ctx = encode_context(rec.context)

        target_class = index_map[rec.opp_move]
        samples.append((opp_tokens, my_tokens, ctx_vecs, curr_ctx, target_class))

    return samples


def build_chronological_splits(
    sim_results: Sequence[SimulationResult],
    legal_numbers: Sequence[int] = tuple(range(1, 11)),
    seq_len: int = 16,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Tuple[SequenceWindowDataset, SequenceWindowDataset, SequenceWindowDataset]:
    """
    Split each trajectory chronologically into (train, val, test) BEFORE creating windows,
    guaranteeing zero future leakage across split boundaries.
    """
    if not (0.0 < train_ratio < 1.0 and 0.0 <= val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("Invalid split ratios; require train_ratio + val_ratio < 1.0.")

    index_map = {n: i for i, n in enumerate(legal_numbers)}
    train_samples: List[Tuple[List[int], List[int], List[List[float]], List[float], int]] = []
    val_samples: List[Tuple[List[int], List[int], List[List[float]], List[float], int]] = []
    test_samples: List[Tuple[List[int], List[int], List[List[float]], List[float], int]] = []

    for sim in sim_results:
        n = len(sim.steps)
        t_end = int(n * train_ratio)
        v_end = int(n * (train_ratio + val_ratio))

        train_seg = sim.steps[:t_end]
        val_seg = sim.steps[t_end:v_end]
        test_seg = sim.steps[v_end:]

        train_samples.extend(_extract_windows_from_segment(train_seg, index_map, seq_len))
        val_samples.extend(_extract_windows_from_segment(val_seg, index_map, seq_len))
        test_samples.extend(_extract_windows_from_segment(test_seg, index_map, seq_len))

    return (
        SequenceWindowDataset(train_samples),
        SequenceWindowDataset(val_samples),
        SequenceWindowDataset(test_samples),
    )


class OpponentGRU(nn.Module):
    """
    GRU sequence model predicting raw logits over K=10 Hand-Cricket moves.
    Inputs:
      - opp_seq:  LongTensor [B, T] with values in 0..K (0 = <PAD>)
      - my_seq:   LongTensor [B, T] with values in 0..K (0 = <NONE/PAD>)
      - ctx_seq:  FloatTensor [B, T, CONTEXT_DIM] (historical contexts aligned to steps)
      - curr_ctx: FloatTensor [B, CONTEXT_DIM] (current pre-move context fused at output head)
    """

    def __init__(self, cfg: GRUConfig) -> None:
        super().__init__()
        self.cfg = cfg
        vocab_size = cfg.num_classes + 1  # +1 for padding_idx=0

        self.opp_embedding = nn.Embedding(vocab_size, cfg.embed_dim, padding_idx=0)
        self.my_embedding = nn.Embedding(vocab_size, cfg.embed_dim, padding_idx=0)

        input_dim = cfg.embed_dim * 2 + (CONTEXT_DIM if cfg.use_context else 0)
        gru_dropout = cfg.dropout if cfg.num_layers > 1 else 0.0

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.head_dropout = nn.Dropout(cfg.dropout)
        head_in_dim = cfg.hidden_dim + (CONTEXT_DIM if cfg.use_context else 0)
        self.fc = nn.Linear(head_in_dim, cfg.num_classes)

    def forward_logits(
        self,
        opp_seq: torch.Tensor,
        my_seq: torch.Tensor,
        ctx_seq: Optional[torch.Tensor] = None,
        curr_ctx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        opp_emb = self.opp_embedding(opp_seq)
        my_emb = self.my_embedding(my_seq)

        if self.cfg.use_context:
            if ctx_seq is None:
                ctx_seq = torch.zeros(
                    opp_seq.size(0), opp_seq.size(1), CONTEXT_DIM, device=opp_seq.device
                )
            if curr_ctx is None:
                curr_ctx = torch.zeros(opp_seq.size(0), CONTEXT_DIM, device=opp_seq.device)
            features = torch.cat([opp_emb, my_emb, ctx_seq], dim=-1)
        else:
            features = torch.cat([opp_emb, my_emb], dim=-1)

        _, h_n = self.gru(features)  # h_n: [num_layers, B, hidden_dim]
        last_hidden = self.head_dropout(h_n[-1])

        if self.cfg.use_context:
            head_features = torch.cat([last_hidden, curr_ctx], dim=-1)
        else:
            head_features = last_hidden

        return self.fc(head_features)

    def forward(
        self,
        opp_seq: torch.Tensor,
        my_seq: torch.Tensor,
        ctx_seq: Optional[torch.Tensor] = None,
        curr_ctx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward_logits(opp_seq, my_seq, ctx_seq, curr_ctx)


@dataclass
class TrainingHistory:
    train_losses: List[float]
    val_losses: List[float]
    best_val_loss: float
    best_epoch: int


def _evaluate_loss(
    model: OpponentGRU,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for opp_seq, my_seq, ctx_seq, curr_ctx, targets in loader:
            opp_seq = opp_seq.to(device)
            my_seq = my_seq.to(device)
            ctx_seq = ctx_seq.to(device)
            curr_ctx = curr_ctx.to(device)
            targets = targets.to(device)

            logits = model.forward_logits(opp_seq, my_seq, ctx_seq, curr_ctx)
            loss = criterion(logits, targets)
            bs = targets.size(0)
            total_loss += float(loss.item()) * bs
            total_count += bs
    return total_loss / max(total_count, 1)


def train_gru(
    train_dataset: SequenceWindowDataset,
    val_dataset: SequenceWindowDataset,
    cfg: GRUConfig,
    device: Optional[torch.device] = None,
) -> Tuple[OpponentGRU, TrainingHistory]:
    """Train OpponentGRU with Adam, CrossEntropyLoss, and validation early stopping."""
    set_torch_seed(cfg.seed)
    dev = device or torch.device("cpu")

    model = OpponentGRU(cfg).to(dev)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    gen = torch.Generator()
    gen.manual_seed(cfg.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=gen,
    )
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False)

    train_losses: List[float] = []
    val_losses: List[float] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    epochs_no_improve = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for opp_seq, my_seq, ctx_seq, curr_ctx, targets in train_loader:
            opp_seq = opp_seq.to(dev)
            my_seq = my_seq.to(dev)
            ctx_seq = ctx_seq.to(dev)
            curr_ctx = curr_ctx.to(dev)
            targets = targets.to(dev)

            optimizer.zero_grad()
            logits = model.forward_logits(opp_seq, my_seq, ctx_seq, curr_ctx)
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = targets.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs

        train_loss = running_loss / max(seen, 1)
        val_loss = _evaluate_loss(model, val_loader, criterion, dev)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return model, TrainingHistory(
        train_losses=train_losses,
        val_losses=val_losses,
        best_val_loss=best_val_loss,
        best_epoch=best_epoch,
    )


def save_gru_checkpoint(
    path: str,
    model: OpponentGRU,
    history: Optional[TrainingHistory] = None,
) -> None:
    """Save model weights, GRUConfig, and optional training history to a .pt file."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload: Dict[str, Any] = {
        "config": asdict(model.cfg),
        "state_dict": model.state_dict(),
    }
    if history is not None:
        payload["history"] = asdict(history)
    torch.save(payload, path)


def load_gru_checkpoint(
    path: str,
    device: Optional[torch.device] = None,
) -> Tuple[OpponentGRU, GRUConfig]:
    """Load an OpponentGRU model and its GRUConfig from a saved .pt checkpoint."""
    dev = device or torch.device("cpu")
    payload = torch.load(path, map_location=dev, weights_only=True)
    cfg = GRUConfig(**payload["config"])
    model = OpponentGRU(cfg).to(dev)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, cfg


class GRUPredictor(BasePredictor):
    """
    Stateful online wrapper around OpponentGRU conforming to BasePredictor.
    Maintains a rolling buffer of recent (opp_move, my_move, context) observations
    strictly aligned 1:1 per historical step, while passing current pre-move context
    separately to the output head.
    """

    def __init__(
        self,
        model: OpponentGRU,
        config: Optional[Config] = None,
        display_name: str = "gru",
        online_lr: float = 0.0,
        prob_floor: float = 1e-4,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(config=config)
        if model.cfg.num_classes != self.K:
            raise ValueError(
                f"Model num_classes={model.cfg.num_classes} does not match legal_numbers K={self.K}."
            )
        if online_lr < 0.0:
            raise ValueError(f"online_lr must be >= 0.0, got {online_lr}")
        if not (0.0 <= prob_floor < 1.0):
            raise ValueError(f"prob_floor must be in [0.0, 1.0), got {prob_floor}")

        self.name = display_name
        self.dev = device or torch.device("cpu")
        self._base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self._model_cfg = model.cfg
        self.model = OpponentGRU(self._model_cfg).to(self.dev)
        self.model.load_state_dict(self._base_state)
        self.model.eval()

        self.seq_len = self._model_cfg.seq_len
        self.online_lr = online_lr
        self.prob_floor = prob_floor
        self._criterion = nn.CrossEntropyLoss()
        self._optimizer = (
            torch.optim.Adam(self.model.parameters(), lr=online_lr) if online_lr > 0.0 else None
        )
        self._buffer: Deque[Tuple[int, int, List[float]]] = deque(maxlen=self.seq_len)

    def reset(self) -> None:
        set_torch_seed(self._model_cfg.seed)
        self._buffer.clear()
        self.model.load_state_dict(self._base_state)
        self.model.eval()
        if self.online_lr > 0.0:
            self._optimizer = torch.optim.Adam(self.model.parameters(), lr=self.online_lr)

    def _build_tensors(
        self,
        current_context: Optional[Dict[str, Any]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hist = list(self._buffer)
        pad_len = self.seq_len - len(hist)

        opp_t = torch.zeros((1, self.seq_len), dtype=torch.long, device=self.dev)
        my_t = torch.zeros((1, self.seq_len), dtype=torch.long, device=self.dev)
        ctx_t = torch.zeros((1, self.seq_len, CONTEXT_DIM), dtype=torch.float32, device=self.dev)

        for idx, (opp_tok, my_tok, ctx_vec) in enumerate(hist):
            pos = pad_len + idx
            opp_t[0, pos] = opp_tok
            my_t[0, pos] = my_tok
            ctx_t[0, pos] = torch.tensor(ctx_vec, dtype=torch.float32, device=self.dev)

        curr_ctx_t = torch.tensor([encode_context(current_context)], dtype=torch.float32, device=self.dev)
        return opp_t, my_t, ctx_t, curr_ctx_t

    def predict_logits(self, context: Optional[Dict[str, Any]] = None) -> List[float]:
        self.model.eval()
        opp_t, my_t, ctx_t, curr_ctx_t = self._build_tensors(context)
        with torch.no_grad():
            logits = self.model.forward_logits(opp_t, my_t, ctx_t, curr_ctx_t).squeeze(0)
        return [float(x) for x in logits.cpu().tolist()]

    def predict(self, context: Optional[Dict[str, Any]] = None) -> List[float]:
        self.model.eval()
        opp_t, my_t, ctx_t, curr_ctx_t = self._build_tensors(context)
        with torch.no_grad():
            logits = self.model.forward_logits(opp_t, my_t, ctx_t, curr_ctx_t).squeeze(0)
            probs = torch.softmax(logits, dim=-1)

        raw = [float(p) for p in probs.cpu().tolist()]
        if self.prob_floor > 0.0:
            f = self.prob_floor
            raw = [(1.0 - f) * p + f / self.K for p in raw]
        s = sum(raw)
        return [p / s for p in raw]

    def update(
        self,
        observed_move: int,
        context: Optional[Dict[str, Any]] = None,
        my_move: Optional[int] = None,
    ) -> None:
        if observed_move not in self._index:
            raise ValueError(f"Illegal observed_move={observed_move!r}")

        target_idx = self._index[observed_move]

        if self._optimizer is not None:
            self.model.train()
            opp_t, my_t, ctx_t, curr_ctx_t = self._build_tensors(context)
            target_t = torch.tensor([target_idx], dtype=torch.long, device=self.dev)
            self._optimizer.zero_grad()
            logits = self.model.forward_logits(opp_t, my_t, ctx_t, curr_ctx_t)
            loss = self._criterion(logits, target_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self._optimizer.step()
            self.model.eval()

        opp_tok = target_idx + 1
        my_tok = (self._index[my_move] + 1) if (my_move is not None and my_move in self._index) else 0
        ctx_vec = encode_context(context)
        self._buffer.append((opp_tok, my_tok, ctx_vec))