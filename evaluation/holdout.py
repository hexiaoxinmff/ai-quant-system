"""Dev / Hold-out 分期评估与实验日志。

Hold-out 默认从 2024-01-01 起封存。日常研究使用 --dev-only，不输出 Hold-out 成绩；
只有显式 --run-holdout 才解锁完整分期评估，并把参数与结果追加写入实验日志。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from evaluation.metrics import INITIAL_NAV, summarize_backtest
from models.ml_predictor import summarize_ic


DEFAULT_HOLDOUT_START = "2024-01-01"


def last_date_before(calendar: pd.DatetimeIndex, holdout_start: str) -> pd.Timestamp:
    start = pd.Timestamp(holdout_start)
    prev = calendar[calendar < start]
    if len(prev) == 0:
        raise RuntimeError(f"holdout_start={holdout_start} 之前没有交易日")
    return pd.Timestamp(prev[-1])


def slice_ic(ic: pd.DataFrame, start: Optional[pd.Timestamp] = None,
             end: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    out = ic.copy()
    if start is not None:
        out = out[out.index >= pd.Timestamp(start)]
    if end is not None:
        out = out[out.index <= pd.Timestamp(end)]
    return out


def period_backtest_summary(daily: pd.DataFrame, benchmark_close: pd.Series, rebalances: pd.DataFrame,
                            start: Optional[pd.Timestamp] = None, end: Optional[pd.Timestamp] = None,
                            periods_per_year: int = 252) -> Dict:
    """对净值子区间做独立绩效统计。Hold-out 从区间前一日净值 rebase 到 1.0。"""
    nav = daily["nav"].astype(float)
    if start is not None:
        start = pd.Timestamp(start)
        prev = nav[nav.index < start]
        period_daily = daily[daily.index >= start]
        initial = float(prev.iloc[-1]) if len(prev) else INITIAL_NAV
    else:
        period_daily = daily
        initial = INITIAL_NAV
    if end is not None:
        period_daily = period_daily[period_daily.index <= pd.Timestamp(end)]
    if period_daily.empty:
        raise RuntimeError("分期净值序列为空")
    rebased = period_daily.copy()
    rebased["nav"] = rebased["nav"] / initial
    if "equity" in rebased.columns:
        rebased["equity"] = rebased["nav"] * float(period_daily["equity"].iloc[0] / period_daily["nav"].iloc[0])
    rb = rebalances
    if len(rebalances):
        rb = rebalances.copy()
        if start is not None:
            rb = rb[rb.index >= pd.Timestamp(start)]
        if end is not None:
            rb = rb[rb.index <= pd.Timestamp(end)]
    bench = benchmark_close
    summary = summarize_backtest(rebased, bench, rb, periods_per_year, initial_nav=INITIAL_NAV)
    summary.pop("_bench_nav", None)
    return summary


def split_dev_holdout(daily: pd.DataFrame, ic: pd.DataFrame, benchmark_close: pd.Series,
                      rebalances: pd.DataFrame, holdout_start: str,
                      periods_per_year: int = 252) -> Dict[str, Dict]:
    hs = pd.Timestamp(holdout_start)
    dev_end = last_date_before(pd.DatetimeIndex(daily.index), holdout_start)
    dev_perf = period_backtest_summary(daily, benchmark_close, rebalances, end=dev_end,
                                       periods_per_year=periods_per_year)
    hold_perf = period_backtest_summary(daily, benchmark_close, rebalances, start=hs,
                                        periods_per_year=periods_per_year)
    dev_ic = summarize_ic(slice_ic(ic, end=dev_end)) if len(ic) else {}
    hold_ic = summarize_ic(slice_ic(ic, start=hs)) if len(ic) else {}
    return {
        "dev": {"performance": dev_perf, "ic": dev_ic,
                "start": str(daily.index[0].date()), "end": str(dev_end.date())},
        "holdout": {"performance": hold_perf, "ic": hold_ic,
                    "start": str(daily.index[daily.index >= hs][0].date()) if (daily.index >= hs).any() else None,
                    "end": str(daily.index[-1].date())},
        "holdout_start": holdout_start,
        "dev_end": str(dev_end.date()),
    }


def append_experiment_log(path: Path, record: Dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            payload = {"runs": []}
        payload.setdefault("runs", [])
    else:
        payload = {"runs": []}
    payload["runs"].append(record)
    payload["n_holdout_runs"] = len(payload["runs"])
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def make_holdout_log_record(args_dict: Dict, universe_stats: Dict, periods: Dict,
                            sources: Optional[list] = None) -> Dict:
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "run-holdout",
        "params": args_dict,
        "universe_stats": {k: v for k, v in (universe_stats or {}).items()
                           if k not in ("removed_later", "snapshot_dates")},
        "sources": sources or [],
        "dev": {
            "start": periods["dev"]["start"],
            "end": periods["dev"]["end"],
            "strategy_total_return": periods["dev"]["performance"]["strategy"]["total_return"],
            "benchmark_total_return": periods["dev"]["performance"]["benchmark"]["total_return"],
            "excess_total_return": periods["dev"]["performance"]["comparison"]["excess_total_return"],
            "rank_ic_mean": periods["dev"]["ic"].get("rank_ic_mean"),
        },
        "holdout": {
            "start": periods["holdout"]["start"],
            "end": periods["holdout"]["end"],
            "strategy_total_return": periods["holdout"]["performance"]["strategy"]["total_return"],
            "benchmark_total_return": periods["holdout"]["performance"]["benchmark"]["total_return"],
            "excess_total_return": periods["holdout"]["performance"]["comparison"]["excess_total_return"],
            "rank_ic_mean": periods["holdout"]["ic"].get("rank_ic_mean"),
        },
    }
