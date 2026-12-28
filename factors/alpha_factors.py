"""经典量价因子与截面预处理。

所有因子在 t 日收盘后计算，只使用 t 日及以前的数据（rolling / shift 均为向后看）。
输入为宽表字典 panels[field] -> DataFrame(index=date, columns=symbol)。
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

FACTOR_NAMES: List[str] = [
    "mom_5", "mom_10", "mom_20", "mom_60",
    "rev_3", "rev_1",
    "vol_10", "vol_20",
    "atr_14",
    "rsi_14",
    "macd_hist",
    "boll_pos_20",
    "amount_mom_5_20", "amount_mom_20_60",
    "volume_ratio_5_20",
    "turn_20",
    "pv_corr_20",
    "ret_skew_20",
    "bias_20",
    "high_low_range_20",
]


def _rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    # 全涨无跌时 RSI=100
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    return rsi


def compute_factors(panels: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """计算全部因子，返回 {factor_name: 宽表}。"""
    close, high, low, open_ = panels["close"], panels["high"], panels["low"], panels["open"]
    volume, amount = panels["volume"], panels["amount"]
    turn = panels.get("turn")
    ret = close.pct_change(fill_method=None)

    f: Dict[str, pd.DataFrame] = {}
    # 动量
    for n in (5, 10, 20, 60):
        f[f"mom_{n}"] = close / close.shift(n) - 1.0
    # 短期反转（取负号，值越大表示近期跌得越多）
    f["rev_3"] = -(close / close.shift(3) - 1.0)
    f["rev_1"] = -ret
    # 波动率
    f["vol_10"] = ret.rolling(10, min_periods=8).std()
    f["vol_20"] = ret.rolling(20, min_periods=15).std()
    # ATR 标准化
    prev_close = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev_close).abs(), (low - prev_close).abs()))
    tr = pd.DataFrame(tr, index=close.index, columns=close.columns)
    f["atr_14"] = tr.rolling(14, min_periods=10).mean() / close
    # RSI / MACD / 布林带
    f["rsi_14"] = _rsi(close, 14)
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False, min_periods=9).mean()
    f["macd_hist"] = 2.0 * (dif - dea) / close
    ma20 = close.rolling(20, min_periods=15).mean()
    sd20 = close.rolling(20, min_periods=15).std()
    f["boll_pos_20"] = (close - ma20) / (2.0 * sd20.replace(0.0, np.nan))
    # 成交额动量
    amt = amount.where(amount > 0)
    f["amount_mom_5_20"] = np.log(amt.rolling(5, min_periods=4).mean() / amt.rolling(20, min_periods=15).mean())
    f["amount_mom_20_60"] = np.log(amt.rolling(20, min_periods=15).mean() / amt.rolling(60, min_periods=45).mean())
    # 量比
    vol = volume.where(volume > 0)
    f["volume_ratio_5_20"] = vol.rolling(5, min_periods=4).mean() / vol.rolling(20, min_periods=15).mean()
    # 换手率
    if turn is not None:
        f["turn_20"] = turn.where(turn > 0).rolling(20, min_periods=15).mean()
    else:
        f["turn_20"] = vol.rolling(20, min_periods=15).mean() / vol.rolling(120, min_periods=60).mean()
    # 量价相关性
    log_vol = np.log(vol)
    f["pv_corr_20"] = ret.rolling(20, min_periods=15).corr(log_vol.diff())
    # 收益率偏度
    f["ret_skew_20"] = ret.rolling(20, min_periods=15).skew()
    # 乖离率与振幅
    f["bias_20"] = close / ma20 - 1.0
    f["high_low_range_20"] = ((high - low) / close).rolling(20, min_periods=15).mean()

    for k in list(f):
        f[k] = f[k].replace([np.inf, -np.inf], np.nan)
    return f


def stack_factors(factors: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """宽表因子字典 -> 长表，index=(date, symbol)。"""
    cols = {}
    for name, wide in factors.items():
        cols[name] = wide.stack(future_stack=True)
    out = pd.DataFrame(cols)
    out.index.names = ["date", "symbol"]
    return out.sort_index()


def winsorize_mad(s: pd.Series, n: float = 5.0) -> pd.Series:
    med = s.median()
    mad = (s - med).abs().median()
    if not np.isfinite(mad) or mad == 0:
        return s
    width = n * 1.4826 * mad
    return s.clip(med - width, med + width)


def cross_sectional_preprocess(features: pd.DataFrame, mad_n: float = 5.0) -> pd.DataFrame:
    """逐日截面预处理：MAD 去极值 -> Z-Score 标准化 -> 缺失填 0（截面均值）。

    每个交易日独立处理，只依赖当日截面，不引入未来信息。
    """
    def _one_day(g: pd.DataFrame) -> pd.DataFrame:
        res = {}
        for col in g.columns:
            s = winsorize_mad(g[col].astype(float), mad_n)
            mu, sd = s.mean(), s.std()
            if np.isfinite(sd) and sd > 0:
                z = (s - mu) / sd
            else:
                z = s * 0.0
            res[col] = z.fillna(0.0)
        return pd.DataFrame(res, index=g.index)

    parts = [_one_day(g) for _, g in features.groupby(level="date", sort=True)]
    out = pd.concat(parts).sort_index()
    return out[features.columns]
