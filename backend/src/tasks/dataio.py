"""
数据读取与期号推算工具
"""
import pandas as pd

from ..db import get_conn
from ..utils.numbers import decode


def load_history() -> pd.DataFrame:
    """
    加载全部历史开奖，按期号升序，front/back 解码为 list[int]

    @returns DataFrame 列：issue/draw_date/front/back
    """
    with get_conn() as conn:
        df = pd.read_sql_query(
            "SELECT issue, draw_date, front, back, sales, pool "
            "FROM draws ORDER BY issue ASC",
            conn,
        )
    if len(df) == 0:
        return df
    df["front"] = df["front"].apply(decode)
    df["back"] = df["back"].apply(decode)
    return df


def next_issue_guess(latest_issue: str, latest_draw_date: str | None = None) -> str:
    """
    根据当前最新一期期号推出下一期期号（简单 +1 规则）

    @param latest_issue 当前最新期号，如 "25045"
    @param latest_draw_date 最新期开奖日期；用于识别跨年后期号重置为 YY001
    @returns 下一期期号，如 "25046"
    """
    try:
        if latest_draw_date:
            draw_date = pd.Timestamp(str(latest_draw_date)[:10]).date()
            next_draw = None
            for offset in range(1, 8):
                candidate = draw_date + pd.Timedelta(days=offset)
                if candidate.weekday() in (0, 2, 5):
                    next_draw = candidate
                    break
            if next_draw is not None and next_draw.year > draw_date.year:
                return f"{next_draw.year % 100:02d}001"
        num = int(latest_issue) + 1
        return f"{num:05d}"
    except (TypeError, ValueError):
        return latest_issue + "_next"
