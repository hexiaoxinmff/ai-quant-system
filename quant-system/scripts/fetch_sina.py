"""从 AKShare 新浪源拉候选池 ETF + 沪深300指数全历史日线（不复权），缓存 CSV。"""
import time
from pathlib import Path

import akshare as ak
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

ETFS = {"510300": "sh510300", "510500": "sh510500", "159915": "sz159915",
        "510880": "sh510880", "518880": "sh518880"}

for code, symbol in ETFS.items():
    df = ak.fund_etf_hist_sina(symbol=symbol)
    df.to_csv(OUT / f"etf_{code}_sina.csv", index=False)
    recent = df.tail(60)
    print(code, "rows", len(df), "range", df["date"].min(), "->", df["date"].max(),
          "近60日均成交额(亿元)", round(recent["amount"].mean() / 1e8, 2))
    time.sleep(2)

df = ak.index_zh_daily_sina(symbol="sh000300")
df.to_csv(OUT / "index_000300_sina.csv", index=False)
print("000300 rows", len(df), "range", df["date"].min(), "->", df["date"].max())
print(df.tail(2).to_string(index=False))
