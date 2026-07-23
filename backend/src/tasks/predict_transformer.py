"""
Transformer 一键预测入口。

用法：
    python -m backend.src.tasks.predict_transformer 26083

默认先增量抓取开奖，再安全加载/更新 Transformer，最后生成并入库 5 注。
"""
from __future__ import annotations

import argparse

from ..config import MODEL_VERSIONS, TRANSFORMER_TICKETS_PER_DRAW
from ..db import get_conn, init_db
from ..scraper.fetch_history import run as update_history
from ..utils.numbers import decode, encode
from .dataio import next_issue_guess
from .predict import run_predict


def _saved_transformer_tickets(issue: str) -> list[tuple[list[int], list[int]]]:
    """
    @param issue 目标期号
    @returns 已入库的 Transformer (前区, 后区) 列表
    """
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT front, back FROM predictions "
            "WHERE issue = ? AND model = 'transformer' AND model_version = ? "
            "ORDER BY ticket_idx LIMIT ?",
            (
                issue,
                MODEL_VERSIONS["transformer"],
                TRANSFORMER_TICKETS_PER_DRAW,
            ),
        ).fetchall()
    return [(decode(row["front"]), decode(row["back"])) for row in rows]


def run_transformer_prediction(
    issue: str,
    force: bool = False,
    update_data: bool = True,
    notify_on_done: bool = False,
) -> list[tuple[list[int], list[int]]]:
    """
    增量更新数据并为指定期号生成 5 注 Transformer 预测。

    @param issue 需要预测的五位期号
    @param force 是否覆盖该期已有 Transformer 预测
    @param update_data 是否先增量抓取开奖
    @param notify_on_done 是否在产生新预测后发送通知
    @returns 5 注 (前区, 后区)
    """
    if len(issue) != 5 or not issue.isdigit():
        raise ValueError("期号必须是五位数字，例如 26083")
    init_db()
    if update_data:
        update_history(full=False)
    with get_conn() as conn:
        if conn.execute("SELECT 1 FROM draws WHERE issue = ?", (issue,)).fetchone():
            raise ValueError(f"期号 {issue} 已开奖，拒绝使用未来数据生成伪前瞻预测")
        latest_row = conn.execute(
            "SELECT issue, draw_date FROM draws ORDER BY issue DESC LIMIT 1"
        ).fetchone()
    if latest_row and issue <= str(latest_row["issue"]):
        raise ValueError(
            f"目标期号 {issue} 必须晚于数据库最新开奖 {latest_row['issue']}"
        )
    if latest_row:
        expected = next_issue_guess(latest_row["issue"], latest_row["draw_date"])
        if issue != expected:
            raise ValueError(
                f"当前数据库最新开奖为 {latest_row['issue']}，下一期应为 {expected}，"
                f"不能预测 {issue}"
            )
    run_predict(
        target_issue=issue,
        force=force,
        notify_on_done=notify_on_done,
        only_models=["transformer"],
        ticket_count=TRANSFORMER_TICKETS_PER_DRAW,
    )
    tickets = _saved_transformer_tickets(issue)
    if len(tickets) != TRANSFORMER_TICKETS_PER_DRAW:
        raise RuntimeError(
            f"期号 {issue} 应有 {TRANSFORMER_TICKETS_PER_DRAW} 注 Transformer 预测，"
            f"实际只有 {len(tickets)} 注"
        )
    return tickets


def main() -> None:
    """解析命令行并打印最终 5 注号码。"""
    parser = argparse.ArgumentParser(
        description="输入目标期号，增量更新数据并生成 5 注 Transformer 预测"
    )
    parser.add_argument("issue", help="需要预测的五位期号，例如 26083")
    parser.add_argument("--force", action="store_true", help="覆盖该期已有预测")
    parser.add_argument(
        "--skip-update",
        action="store_true",
        help="跳过开奖增量抓取（离线或已手动更新数据时使用）",
    )
    parser.add_argument("--notify", action="store_true", help="生成新预测后发送通知")
    args = parser.parse_args()

    tickets = run_transformer_prediction(
        args.issue,
        force=args.force,
        update_data=not args.skip_update,
        notify_on_done=args.notify,
    )
    print(f"\nTransformer · {args.issue} · 共 {len(tickets)} 注")
    for index, (front, back) in enumerate(tickets, start=1):
        print(f"  注{index}: 前区 {encode(front)}  后区 {encode(back)}")


if __name__ == "__main__":
    main()
