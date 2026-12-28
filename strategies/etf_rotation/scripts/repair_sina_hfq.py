"""修复新浪后复权唯一一处缺陷，生成 etf_{code}_sina_hfq_fixed.csv。

缺陷：510500 于 2022-08-26 复权因子提前跳变（分红除息日实为下一交易日 2022-08-29，
不复权价当日 -0.22%、次日 -12.74%），导致后复权收益 +14.29%/-12.93% 的假跳变。
修复：把 2022-08-26 当天后复权 OHLC 按因子比 F(8-25)/F(8-26) 缩回，
使因子跳变落在除息日。扫描全池全区间，此类缺陷仅此一处（见实验日志）。
其余代码原样复制。注：新浪后复权价格仅2位小数，舍入噪声为已知缺陷；
东财后复权补齐后以东财为准，本数据仅用于样本内预跑。
"""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
CODES = ["510300", "510500", "159915", "510880", "518880"]

for code in CODES:
    hfq = pd.read_csv(RAW / f"etf_{code}_sina_hfq.csv", parse_dates=["date"])
    if code == "510500":
        raw = pd.read_csv(RAW / f"etf_{code}_sina.csv", parse_dates=["date"])
        m = raw.merge(hfq, on="date", suffixes=("_raw", "_hfq"))
        f = m["close_hfq"] / m["close_raw"]
        i = m.index[m["date"] == "2022-08-26"][0]
        scale = f.iloc[i - 1] / f.iloc[i]
        mask = hfq["date"] == "2022-08-26"
        for col in ["open", "high", "low", "close"]:
            hfq.loc[mask, col] = hfq.loc[mask, col] * scale
        print(f"510500 2022-08-26 修复 scale={scale:.6f} "
              f"close {2.32} -> {hfq.loc[mask, 'close'].iloc[0]:.4f}")
    hfq.to_csv(RAW / f"etf_{code}_sina_hfq_fixed.csv", index=False)
    print(code, "written", len(hfq))
