"""
预测任务：读取历史数据 → 对每个模型生成 TICKETS_PER_DRAW 注投注 → 入库 predictions 表
"""
from __future__ import annotations

import argparse

from datetime import datetime, timedelta, timezone

from ..config import (
    DATA_DIR,
    MODEL_VERSIONS,
    MODELS,
    TICKETS_PER_DRAW,
    TRANSFORMER_TICKETS_PER_DRAW,
)
from ..db import get_conn, init_db
from ..models import get_model
from ..utils.notifier import notify, repo_raw_url
from ..utils.numbers import encode
from .dataio import load_history, next_issue_guess


def _existing_models_for_issue(issue: str) -> set[str]:
    """
    查询某一期已经有哪些模型生成过预测（防止重复生成）
    """
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT DISTINCT model FROM predictions WHERE issue = ?", (issue,)
        ).fetchall()
    return {r["model"] for r in rows}


def _existing_ticket_indexes_for_issue(issue: str) -> dict[str, set[int]]:
    """
    查询当前模型版本已有的 ticket_idx 集合，用于识别旧版、缺号或部分完成。

    @param issue 目标期号
    @returns {模型名: ticket_idx 集合}
    """
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT model, model_version, ticket_idx FROM predictions "
            "WHERE issue = ?",
            (issue,),
        ).fetchall()
    indexes: dict[str, set[int]] = {}
    for row in rows:
        model = str(row["model"])
        if int(row["model_version"]) != MODEL_VERSIONS.get(model, 1):
            continue
        indexes.setdefault(model, set()).add(int(row["ticket_idx"]))
    return indexes


def _existing_ticket_counts_for_issue(issue: str) -> dict[str, int]:
    """@returns {模型名: 当前版本已有注数}"""
    return {
        model: len(indexes)
        for model, indexes in _existing_ticket_indexes_for_issue(issue).items()
    }


def run_predict(
    target_issue: str | None = None,
    force: bool = False,
    notify_on_done: bool = True,
    only_models: list[str] | None = None,
    ticket_count: int | None = None,
) -> tuple[str, bool]:
    """
    生成下一期预测

    @param target_issue 要预测的期号，默认自动推断为最新一期 +1
    @param force 是否覆盖已有预测
    @param notify_on_done 完成后且本次确有新生成时是否推送微信（全跳过不推送，避免重复 cron 触发反复通知）
    @param only_models 只运行指定模型；None 表示 config.MODELS 全部模型
    @param ticket_count 显式覆盖每个选中模型的注数；None 时 Transformer=5、其它模型=config 默认
    @returns (期号, 本次是否有新模型被生成) ——any_new=False 表示命中幂等，workflow 应视为"本期已完成"
    """
    init_db()
    history = load_history()
    if len(history) < 50:
        raise RuntimeError("历史数据不足，请先运行爬虫 fetch_history.py")

    latest_issue = history.iloc[-1]["issue"]
    latest_draw_date = history.iloc[-1].get("draw_date")
    issue = target_issue or next_issue_guess(latest_issue, latest_draw_date)
    requested = only_models or list(MODELS)
    unknown = [name for name in requested if name not in MODELS]
    if unknown:
        raise ValueError(f"未知模型: {', '.join(unknown)}")
    if ticket_count is not None and ticket_count < 1:
        raise ValueError("ticket_count 必须大于 0")
    active_models = [name for name in MODELS if name in requested]
    existing_indexes = _existing_ticket_indexes_for_issue(issue)
    existing_counts = {
        model: len(indexes) for model, indexes in existing_indexes.items()
    }

    print(
        f"为期号 {issue} 生成预测（模型: {active_models}；"
        f"已存在: {existing_counts or '无'}）"
    )

    any_new = False
    changed_base_models = False
    with get_conn() as conn:
        for name in active_models:
            n_tickets = ticket_count
            if n_tickets is None:
                n_tickets = (
                    TRANSFORMER_TICKETS_PER_DRAW
                    if name == "transformer"
                    else TICKETS_PER_DRAW
                )
            existing_count = existing_counts.get(name, 0)
            dependency_changed = name == "ensemble" and changed_base_models
            complete_indexes = existing_indexes.get(name, set()) == set(range(n_tickets))
            if complete_indexes and not force and not dependency_changed:
                print(f"  {name}: 已存在 {existing_count} 注，跳过")
                continue
            print(f"  {name}: 生成中...")
            kwargs = {"target_issue": issue} if name == "ensemble" else {}
            model = get_model(name, **kwargs)
            tickets = model.predict(history, n=n_tickets)
            # 只有模型成功生成完整结果后才替换旧票；DELETE + INSERT 在同一个
            # 事务中完成，训练/推理失败不会丢掉此前可用预测。
            if force or existing_count or dependency_changed:
                conn.execute(
                    "DELETE FROM predictions WHERE issue = ? AND model = ?",
                    (issue, name),
                )
            for idx, t in enumerate(tickets):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO predictions
                      (issue, model, model_version, ticket_idx, front, back)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        issue,
                        name,
                        MODEL_VERSIONS.get(name, 1),
                        idx,
                        encode(t.front),
                        encode(t.back),
                    ),
                )
            conn.commit()
            for idx, t in enumerate(tickets):
                print(f"    注{idx + 1}: 前 {encode(t.front)}  后 {encode(t.back)}")
            any_new = True
            if name != "ensemble":
                changed_base_models = True

        # 手动只更新 Transformer 时，既有 ensemble 已不再对应当前基础预测。
        # 删除这份派生结果；下一次全模型预测会自动重新生成。
        if changed_base_models and "ensemble" not in active_models:
            conn.execute(
                "DELETE FROM predictions WHERE issue = ? AND model = 'ensemble'",
                (issue,),
            )
            conn.commit()

    if not any_new:
        print(f"期号 {issue} 全部模型预测已存在（幂等命中），跳过通知")
    elif notify_on_done:
        _send_predict_notification(issue)
    return issue, any_new


def notify_predict(issue: str) -> None:
    """
    仅推送指定期号的预测通知（不重新生成预测）
    """
    _send_predict_notification(issue)


def _next_draw_text(issue: str) -> str:
    """
    根据期号猜下一期开奖时间（周一/三/六 20:30 北京时间）

    @param issue 预测期号
    @returns 形如 "2026-04-22 周三 20:30" 的字符串
    """
    tz = timezone(timedelta(hours=8))
    now = datetime.now(tz)
    for i in range(14):
        d = now + timedelta(days=i)
        if d.weekday() in (0, 2, 5):
            target = d.replace(hour=20, minute=30, second=0, microsecond=0)
            if target > now:
                wd = "一二三四五六日"[d.weekday()]
                return target.strftime(f"%Y-%m-%d 周{wd} %H:%M")
    return ""


def _count_predictions(issue: str) -> tuple[int, int]:
    """
    统计本期预测的模型数量与总注数

    @returns (模型数, 总注数)
    """
    with get_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(DISTINCT model) AS m, COUNT(*) AS n "
            "FROM predictions WHERE issue = ?",
            (issue,),
        ).fetchone()
    return (row["m"] or 0, row["n"] or 0)


def _send_predict_notification(issue: str) -> None:
    """
    推送本期预测：以汇总大图为主，文字极简
    """
    n_models, n_tickets = _count_predictions(issue)
    draw_at = _next_draw_text(issue)

    lines: list[str] = []
    summary_img = DATA_DIR / "img" / f"predictions_{issue}.png"
    if summary_img.exists():
        url = repo_raw_url(f"data/img/predictions_{issue}.png")
        if url:
            lines.append(f"![predictions]({url})")
            lines.append("")

    lines.append("## 本期预测")
    lines.append("")
    lines.append("| 项目 | 内容 |")
    lines.append("| --- | --- |")
    lines.append(f"| 期号 | **{issue}** |")
    if draw_at:
        lines.append(f"| 开奖 | {draw_at} |")
    lines.append(f"| 模型 | {n_models} 个 |")
    lines.append(f"| 注数 | {n_tickets} 注 |")
    lines.append("")

    trend_img = DATA_DIR / "img" / "hit_trend.png"
    if trend_img.exists():
        url = repo_raw_url("data/img/hit_trend.png")
        if url:
            lines.append("## 历史命中率")
            lines.append(f"![hit_trend]({url})")
            lines.append("")

    lines.append("---")
    lines.append("> 算法研究项目，仅供学习，请理性购彩 🙏")

    title = f"🎰 {issue} 期预测 · {n_tickets} 注"
    notify(title, "\n".join(lines))


if __name__ == "__main__":
    import os

    parser = argparse.ArgumentParser(description="生成大乐透下一期预测")
    parser.add_argument("target_issue", nargs="?", help="目标期号，例如 26083")
    parser.add_argument("--issue", help="指定期号，默认自动 +1")
    parser.add_argument(
        "--model",
        default="",
        help="只运行指定模型（逗号分隔），例如 transformer",
    )
    parser.add_argument(
        "--tickets",
        type=int,
        default=None,
        help="覆盖每个选中模型的注数；默认 Transformer 5 注、其它模型 1 注",
    )
    parser.add_argument(
        "--update-data",
        action="store_true",
        help="预测前先按数据库最新期号增量抓取开奖",
    )
    parser.add_argument("--force", action="store_true", help="覆盖已有预测")
    parser.add_argument("--no-notify", action="store_true",
                        help="只入库不推送（供 workflow 分步使用）")
    parser.add_argument("--notify-only", action="store_true",
                        help="不重新预测，仅推送指定期号")
    parser.add_argument("--print-issue", action="store_true",
                        help=(
                            "把目标期号写入 GITHUB_OUTPUT 的 issue（供 chart/export）；"
                            "并写入 predict_any_new=true|false，供 workflow 只在有新模型时发通知"
                        ))
    args = parser.parse_args()
    if args.target_issue and args.issue and args.target_issue != args.issue:
        parser.error("位置期号与 --issue 不一致")
    target_issue = args.target_issue or args.issue
    if args.notify_only:
        if not target_issue:
            raise SystemExit("--notify-only 需要同时指定 --issue")
        notify_predict(target_issue)
    else:
        if args.update_data:
            from ..scraper.fetch_history import run as update_history

            update_history(full=False)
        only_models = [
            name.strip() for name in args.model.split(",") if name.strip()
        ] or None
        issue, any_new = run_predict(
            target_issue,
            args.force,
            notify_on_done=not args.no_notify,
            only_models=only_models,
            ticket_count=args.tickets,
        )
        if args.print_issue:
            # issue 始终写出，避免幂等命中时 Render charts 拿不到 --predict-issue、
            # 汇总图与 CDN 长期不更新；是否推送微信由 predict_any_new 单独门控
            out = os.environ.get("GITHUB_OUTPUT")
            if out:
                with open(out, "a") as f:
                    f.write(f"issue={issue}\n")
                    f.write(
                        "predict_any_new="
                        f"{'true' if any_new else 'false'}\n"
                    )
            print(f"issue={issue}")
            print(f"predict_any_new={'true' if any_new else 'false'}")
