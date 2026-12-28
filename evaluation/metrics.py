"""绩效评估指标。"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def max_drawdown(nav: pd.Series) -> float:
    dd = nav / nav.cummax() - 1.0
    return float(dd.min())


def drawdown_series(nav: pd.Series) -> pd.Series:
    return nav / nav.cummax() - 1.0


def performance_stats(nav: pd.Series, periods_per_year: int = 252, rf: float = 0.0) -> Dict[str, float]:
    nav = nav.dropna()
    rets = nav.pct_change(fill_method=None).dropna()
    n = len(rets)
    total = float(nav.iloc[-1] / nav.iloc[0] - 1.0) if len(nav) > 1 else 0.0
    years = n / periods_per_year if n > 0 else np.nan
    ann_ret = float((1.0 + total) ** (1.0 / years) - 1.0) if years and years > 0 and total > -1 else float("nan")
    ann_vol = float(rets.std() * np.sqrt(periods_per_year)) if n > 1 else float("nan")
    excess = rets - rf / periods_per_year
    sharpe = float(excess.mean() / rets.std() * np.sqrt(periods_per_year)) if rets.std() > 0 else float("nan")
    downside = rets[rets < 0]
    dstd = float(np.sqrt((downside ** 2).mean())) if len(downside) else 0.0
    sortino = float(excess.mean() / dstd * np.sqrt(periods_per_year)) if dstd > 0 else float("nan")
    mdd = max_drawdown(nav)
    calmar = float(ann_ret / abs(mdd)) if mdd < 0 else float("nan")
    return {
        "total_return": total,
        "annual_return": ann_ret,
        "annual_volatility": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": mdd,
        "calmar": calmar,
        "daily_win_rate": float((rets > 0).mean()) if n else float("nan"),
        "n_days": int(n),
    }


def rebalance_win_rate(nav: pd.Series, rebalance_dates: pd.DatetimeIndex,
                       benchmark: Optional[pd.Series] = None) -> Dict[str, float]:
    """调仓周期胜率：相邻两次调仓执行日之间的区间收益 > 0 的比例（以及跑赢基准的比例）。"""
    dates = [d for d in rebalance_dates if d in nav.index]
    if len(nav) and nav.index[-1] not in dates:
        dates.append(nav.index[-1])
    pts = nav.loc[dates]
    pr = pts.pct_change(fill_method=None).dropna()
    out = {"rebalance_win_rate": float((pr > 0).mean()) if len(pr) else float("nan"),
           "n_rebalance_periods": int(len(pr))}
    if benchmark is not None:
        bpts = benchmark.reindex(nav.index).ffill().loc[dates]
        br = bpts.pct_change(fill_method=None).dropna()
        aligned = pd.concat([pr, br], axis=1, keys=["s", "b"]).dropna()
        out["rebalance_excess_win_rate"] = float((aligned["s"] > aligned["b"]).mean()) if len(aligned) else float("nan")
    return out


def summarize_backtest(daily: pd.DataFrame, benchmark_close: pd.Series, rebalances: pd.DataFrame,
                       periods_per_year: int = 252) -> Dict[str, Dict[str, float]]:
    nav = daily["nav"]
    bench = benchmark_close.reindex(nav.index).ffill()
    bench_nav = bench / bench.iloc[0]
    strat = performance_stats(nav, periods_per_year)
    bm = performance_stats(bench_nav, periods_per_year)
    rb_idx = rebalances.index if len(rebalances) else pd.DatetimeIndex([])
    strat.update(rebalance_win_rate(nav, rb_idx, bench_nav))
    strat["avg_turnover"] = float(rebalances["turnover"].mean()) if len(rebalances) else 0.0
    years = len(nav) / periods_per_year
    strat["annual_turnover"] = float(rebalances["turnover"].sum() / years) if len(rebalances) and years > 0 else 0.0
    comparison = {
        "excess_total_return": float((1 + strat["total_return"]) / (1 + bm["total_return"]) - 1),
        "excess_annual_return": float(strat["annual_return"] - bm["annual_return"]),
    }
    return {"strategy": strat, "benchmark": bm, "comparison": comparison, "_bench_nav": bench_nav}
