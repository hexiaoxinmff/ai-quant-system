"""绩效评估指标。"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


INITIAL_NAV = 1.0


def _as_nav(nav: pd.Series) -> pd.Series:
    return nav.dropna().astype(float)


def nav_with_initial(nav: pd.Series, initial_nav: float = INITIAL_NAV) -> pd.Series:
    """在净值序列前拼接初始净值，便于从 1.0 起算回撤与首日收益。"""
    nav = _as_nav(nav)
    if nav.empty:
        return nav
    start_idx = nav.index[0]
    if isinstance(nav.index, pd.DatetimeIndex):
        pad_idx = start_idx - pd.Timedelta(days=1)
    else:
        pad_idx = -1
    head = pd.Series([float(initial_nav)], index=[pad_idx])
    return pd.concat([head, nav])


def daily_returns(nav: pd.Series, initial_nav: float = INITIAL_NAV) -> pd.Series:
    """日度收益：首日为 nav.iloc[0] / initial_nav - 1，其后为相邻净值涨跌幅。"""
    nav = _as_nav(nav)
    if nav.empty:
        return pd.Series(dtype=float)
    rets = nav.pct_change(fill_method=None)
    rets.iloc[0] = float(nav.iloc[0] / initial_nav - 1.0)
    return rets


def max_drawdown(nav: pd.Series, initial_nav: float = INITIAL_NAV) -> float:
    nav = _as_nav(nav)
    if nav.empty:
        return float("nan")
    path = nav_with_initial(nav, initial_nav)
    dd = path / path.cummax() - 1.0
    return float(dd.min())


def drawdown_series(nav: pd.Series, initial_nav: float = INITIAL_NAV) -> pd.Series:
    nav = _as_nav(nav)
    if nav.empty:
        return nav
    path = nav_with_initial(nav, initial_nav)
    dd = path / path.cummax() - 1.0
    return dd.iloc[1:]


def performance_stats(nav: pd.Series, periods_per_year: int = 252, rf: float = 0.0,
                      initial_nav: float = INITIAL_NAV) -> Dict[str, float]:
    nav = _as_nav(nav)
    if nav.empty:
        return {
            "total_return": 0.0,
            "annual_return": float("nan"),
            "annual_volatility": float("nan"),
            "sharpe": float("nan"),
            "sortino": float("nan"),
            "max_drawdown": float("nan"),
            "calmar": float("nan"),
            "daily_win_rate": float("nan"),
            "n_days": 0,
        }
    rets = daily_returns(nav, initial_nav)
    n = int(len(rets))
    total = float(nav.iloc[-1] / initial_nav - 1.0)
    years = n / periods_per_year if n > 0 else np.nan
    ann_ret = float((1.0 + total) ** (1.0 / years) - 1.0) if years and years > 0 and total > -1 else float("nan")
    ann_vol = float(rets.std() * np.sqrt(periods_per_year)) if n > 1 else float("nan")
    excess = rets - rf / periods_per_year
    sharpe = float(excess.mean() / rets.std() * np.sqrt(periods_per_year)) if n > 1 and rets.std() > 0 else float("nan")
    downside = rets[rets < 0]
    dstd = float(np.sqrt((downside ** 2).mean())) if len(downside) else 0.0
    sortino = float(excess.mean() / dstd * np.sqrt(periods_per_year)) if dstd > 0 else float("nan")
    mdd = max_drawdown(nav, initial_nav)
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
        "n_days": n,
    }


def rebalance_win_rate(nav: pd.Series, rebalance_dates: pd.DatetimeIndex,
                       benchmark: Optional[pd.Series] = None,
                       initial_nav: float = INITIAL_NAV) -> Dict[str, float]:
    """调仓周期胜率：相邻两次调仓执行日之间的区间收益 > 0 的比例（以及跑赢基准的比例）。

    首段从初始净值 initial_nav 起算，避免漏掉第一天建仓成本与盈亏。
    """
    nav = _as_nav(nav)
    dates = [d for d in rebalance_dates if d in nav.index]
    if len(nav) and nav.index[-1] not in dates:
        dates.append(nav.index[-1])
    if not dates:
        return {"rebalance_win_rate": float("nan"), "n_rebalance_periods": 0}
    pts = pd.concat([pd.Series([float(initial_nav)], index=[nav.index[0] - pd.Timedelta(days=1)]),
                     nav.loc[dates]])
    pr = pts.pct_change(fill_method=None).dropna()
    out = {"rebalance_win_rate": float((pr > 0).mean()) if len(pr) else float("nan"),
           "n_rebalance_periods": int(len(pr))}
    if benchmark is not None:
        bnav = _as_nav(benchmark)
        bpts = pd.concat([pd.Series([float(initial_nav)], index=[nav.index[0] - pd.Timedelta(days=1)]),
                          bnav.reindex(nav.index).ffill().loc[dates]])
        br = bpts.pct_change(fill_method=None).dropna()
        aligned = pd.concat([pr, br], axis=1, keys=["s", "b"]).dropna()
        out["rebalance_excess_win_rate"] = float((aligned["s"] > aligned["b"]).mean()) if len(aligned) else float("nan")
    return out


def anchor_benchmark_nav(benchmark_close: pd.Series, nav_index: pd.DatetimeIndex,
                         initial_nav: float = INITIAL_NAV) -> Tuple[pd.Series, str]:
    """将基准锚定到回测首日前一交易日收盘；若无前收则退回首日开盘不可得时的首日收盘，并返回锚定说明。"""
    bench = benchmark_close.astype(float).sort_index()
    bench = bench[~bench.index.duplicated(keep="last")]
    first = nav_index[0]
    prev = bench[bench.index < first].dropna()
    aligned = bench.reindex(nav_index).ffill()
    if len(prev) and float(prev.iloc[-1]) > 0:
        anchor = float(prev.iloc[-1])
        how = "previous_close"
    elif pd.notna(aligned.iloc[0]) and float(aligned.iloc[0]) > 0:
        anchor = float(aligned.iloc[0])
        how = "first_close_fallback"
    else:
        raise RuntimeError("基准序列为空，无法锚定净值")
    bench_nav = aligned / anchor * float(initial_nav)
    return bench_nav, how


def summarize_backtest(daily: pd.DataFrame, benchmark_close: pd.Series, rebalances: pd.DataFrame,
                       periods_per_year: int = 252, initial_nav: float = INITIAL_NAV) -> Dict[str, Dict[str, float]]:
    nav = daily["nav"]
    bench_nav, anchor_how = anchor_benchmark_nav(benchmark_close, nav.index, initial_nav)
    strat = performance_stats(nav, periods_per_year, initial_nav=initial_nav)
    bm = performance_stats(bench_nav, periods_per_year, initial_nav=initial_nav)
    rb_idx = rebalances.index if len(rebalances) else pd.DatetimeIndex([])
    strat.update(rebalance_win_rate(nav, rb_idx, bench_nav, initial_nav=initial_nav))
    strat["avg_turnover"] = float(rebalances["turnover"].mean()) if len(rebalances) else 0.0
    years = len(nav) / periods_per_year
    strat["annual_turnover"] = float(rebalances["turnover"].sum() / years) if len(rebalances) and years > 0 else 0.0
    comparison = {
        "excess_total_return": float((1 + strat["total_return"]) / (1 + bm["total_return"]) - 1),
        "excess_annual_return": float(strat["annual_return"] - bm["annual_return"]),
        "benchmark_anchor": anchor_how,
    }
    return {"strategy": strat, "benchmark": bm, "comparison": comparison, "_bench_nav": bench_nav}
