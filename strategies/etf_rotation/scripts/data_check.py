"""数据质量检查：交易日对齐、缺失/停牌、后复权 vs 不复权对拍、异常涨跌。"""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
CODES = ["510300", "510500", "159915", "510880", "518880"]

idx = pd.read_csv(RAW / "index_000300_sina.csv", parse_dates=["date"])
cal = set(idx.loc[idx["date"] >= "2013-07-29", "date"])
print(f"交易日历（沪深300指数日线）2013-07-29 起共 {len(cal)} 个交易日")

for code in CODES:
    raw = pd.read_csv(RAW / f"etf_{code}_sina.csv", parse_dates=["date"])
    hfq = pd.read_csv(RAW / f"etf_{code}_sina_hfq.csv", parse_dates=["date"])
    m = raw.merge(hfq, on="date", suffixes=("_raw", "_hfq"))
    since = m[m["date"] >= "2013-07-29"]
    missing = sorted(cal - set(since["date"]))
    ratio = (m["close_hfq"] / m["close_raw"])
    ratio_chg = ratio.pct_change().abs()
    div_events = int((ratio_chg > 0.001).sum())
    ret = since["close_hfq"].pct_change()
    print(f"{code}: 行数 raw={len(raw)} hfq={len(hfq)} 合并={len(m)} | "
          f"2013-07-29后缺失交易日={len(missing)} {missing[:5]} | "
          f"成交量为0天数={int((since['volume_raw'] == 0).sum())} | "
          f"复权因子变动(分红/拆分)次数≈{div_events} | "
          f"后复权单日涨跌极值 max={ret.max():.2%} min={ret.min():.2%}")
