"""Transformer v2 的数据、损失、checkpoint 与 5 注推理测试。"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.src.models.transformer_model import (
    FRONT_DIM,
    INPUT_DIM,
    MODEL_CONFIG,
    MODEL_SIGNATURE,
    TARGET_DIM,
    WINDOW,
    LotterySetLoss,
    LotteryTransformer,
    TransformerModel,
    _balanced_class_weights,
    _prepare_tensors,
    _temporal_split,
    _to_multihot,
)
from backend.src.utils.numbers import validate_ticket


def _history(size: int) -> pd.DataFrame:
    rows = []
    start = pd.Timestamp("2020-01-01")
    for i in range(size):
        front = sorted({((i * 3 + j * 7) % 35) + 1 for j in range(5)})
        while len(front) < 5:
            front.append((front[-1] % 35) + 1)
            front = sorted(set(front))
        back = sorted({((i * 2 + j * 5) % 12) + 1 for j in range(2)})
        rows.append({
            "issue": f"{24000 + i:05d}",
            "draw_date": (start + pd.Timedelta(days=i * 2)).strftime("%Y-%m-%d"),
            "front": front,
            "back": back,
            "sales": 100_000_000 + i * 1000,
            "pool": 50_000_000 + i * 500,
        })
    return pd.DataFrame(rows)


def test_sliding_window_target_is_next_draw():
    history = _history(WINDOW + 5)
    X, y = _prepare_tensors(history)
    assert X.shape == (5, WINDOW, INPUT_DIM)
    assert y.shape == (5, TARGET_DIM)
    np.testing.assert_array_equal(
        y[0].numpy(),
        _to_multihot(history.iloc[WINDOW]["front"], history.iloc[WINDOW]["back"]),
    )
    with pytest.raises(ValueError, match="至少需要"):
        _prepare_tensors(history.iloc[:WINDOW])


def test_temporal_split_is_train_then_validation_then_test():
    X = torch.arange(30, dtype=torch.float32).reshape(30, 1, 1)
    y = torch.arange(30, dtype=torch.float32).reshape(30, 1)
    X_train, y_train, X_val, y_val, X_test, y_test = _temporal_split(X, y)
    assert len(X_train) + len(X_val) + len(X_test) == 30
    assert y_train[-1].item() < y_val[0].item()
    assert y_val[-1].item() < y_test[0].item()


def test_balanced_set_loss_is_finite_and_has_gradient():
    target = torch.stack([
        torch.tensor(_to_multihot([1, 2, 3, 4, 5], [1, 2])),
        torch.tensor(_to_multihot([6, 7, 8, 9, 10], [3, 4])),
    ])
    logits = torch.zeros((2, TARGET_DIM), requires_grad=True)
    weights = _balanced_class_weights(target)
    loss = LotterySetLoss()(logits, target, weights)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert (weights >= 1).all() and (weights <= 10).all()


def test_model_is_lightweight():
    model = LotteryTransformer()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    assert parameters < 30_000
    assert MODEL_CONFIG["window"] == WINDOW


def test_predict_returns_five_unique_valid_tickets_and_one_forward():
    history = _history(WINDOW + 20)
    predictor = TransformerModel(checkpoint_mode="isolated")
    predictor.use_filter = False
    predictor.model = LotteryTransformer().to(predictor.device)
    predictor.trained_issue = str(history.iloc[-1]["issue"])

    with mock.patch.object(
        predictor.model,
        "forward",
        wraps=predictor.model.forward,
    ) as forward:
        tickets = predictor.predict(history, n=5)

    assert forward.call_count == 1
    assert len(tickets) == 5
    combinations = set()
    for ticket in tickets:
        assert validate_ticket(ticket.front, ticket.back)
        combinations.add((tuple(ticket.front), tuple(ticket.back)))
    assert len(combinations) == 5


def test_future_checkpoint_is_rejected(tmp_path):
    history = _history(WINDOW + 20)
    checkpoint = tmp_path / "transformer.pt"
    meta_path = tmp_path / "transformer.json"
    future_meta = {
        "model_signature": MODEL_SIGNATURE,
        "last_trained_issue": "99999",
        "history_fingerprint": "not-reachable",
        "updates": 9,
    }
    torch.save(
        {"model_state": LotteryTransformer().state_dict(), "meta": future_meta},
        checkpoint,
    )
    predictor = TransformerModel(
        checkpoint_mode="persistent",
        checkpoint_path=checkpoint,
        meta_path=meta_path,
    )
    assert predictor._try_load_checkpoint(history) is False
    assert predictor.model is None
