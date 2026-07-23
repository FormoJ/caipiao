"""修复项的数据库、抓取、期号与幂等回归测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.src import db as db_module
from backend.src.config import MODEL_VERSIONS
from backend.src.db import get_conn, init_db
from backend.src.models.base import Ticket
from backend.src.scraper import fetch_history
from backend.src.tasks import predict as predict_task
from backend.src.tasks.dataio import next_issue_guess
from backend.src.utils.numbers import encode, validate_ticket


def _seed_draws(count: int = 80) -> None:
    init_db()
    rows = []
    for i in range(count):
        front = sorted({((i * 3 + j * 7) % 35) + 1 for j in range(5)})
        while len(front) < 5:
            front = sorted(set(front + [((front[-1] + 1) % 35) + 1]))
        back = sorted({((i * 2 + j * 5) % 12) + 1 for j in range(2)})
        rows.append((
            f"{25001 + i:05d}",
            (pd.Timestamp("2025-01-01") + pd.Timedelta(days=i * 2)).strftime("%Y-%m-%d"),
            encode(front),
            encode(back),
            100_000_000,
            50_000_000,
        ))
    with get_conn() as conn:
        conn.executemany(
            "INSERT INTO draws(issue,draw_date,front,back,sales,pool) VALUES(?,?,?,?,?,?)",
            rows,
        )
        conn.commit()


def test_validate_ticket_rejects_overlong_duplicate_lists():
    assert not validate_ticket([1, 1, 2, 3, 4, 5], [1, 2])
    assert not validate_ticket([1, 2, 3, 4, 5], [1, 1, 2])


def test_next_issue_guess_handles_year_rollover():
    assert next_issue_guess("25150", "2025-12-31") == "26001"
    assert next_issue_guess("26082", "2026-07-22") == "26083"


def test_fetch_empty_primary_falls_back_and_filters(monkeypatch):
    monkeypatch.setattr(fetch_history, "_fetch_500", lambda start: "<html></html>")
    official = [{
        "issue": "26083",
        "draw_date": "2026-07-25",
        "front": "01,02,03,04,05",
        "back": "01,02",
        "sales": 1,
        "pool": 1,
    }]
    monkeypatch.setattr(
        fetch_history,
        "fetch_from_sporttery",
        lambda start=None: official,
    )
    assert fetch_history.fetch_all(start="26083") == official


def test_partial_old_transformer_prediction_is_rebuilt_atomically(tmp_path, monkeypatch):
    monkeypatch.setattr(db_module, "DB_PATH", tmp_path / "test.db")
    _seed_draws()
    target_issue = "26083"
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO predictions(issue,model,model_version,ticket_idx,front,back) "
            "VALUES(?,?,?,?,?,?)",
            (target_issue, "transformer", MODEL_VERSIONS["transformer"], 0,
             "01,02,03,04,05", "01,02"),
        )
        conn.commit()

    tickets = [
        Ticket(
            front=sorted({((i * 5 + j * 6) % 35) + 1 for j in range(5)}),
            back=sorted({((i * 3 + j * 5) % 12) + 1 for j in range(2)}),
        )
        for i in range(5)
    ]

    class FakeModel:
        def predict(self, history, n):
            assert n == 5
            return tickets

    monkeypatch.setattr(predict_task, "get_model", lambda name, **kwargs: FakeModel())
    predict_task.run_predict(
        target_issue,
        notify_on_done=False,
        only_models=["transformer"],
        ticket_count=5,
    )
    with get_conn() as conn:
        indexes = {
            row["ticket_idx"]
            for row in conn.execute(
                "SELECT ticket_idx FROM predictions "
                "WHERE issue=? AND model='transformer' AND model_version=?",
                (target_issue, MODEL_VERSIONS["transformer"]),
            )
        }
    assert indexes == {0, 1, 2, 3, 4}
