"""拉候选池 ETF 后复权日线（AKShare 新浪源 stock_zh_a_hist_sina, adjust=hfq），缓存 CSV。
后复权把分红再投资计入价格，适合算真实持有收益；不复权数据另存作对拍。"""
import time
import warnings
from pathlib import Path

import akshare as ak

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "data" / "raw"
ETFS = {"510300": "sh510300", "510500": "sh510500", "159915": "sz159915",
        "510880": "sh510880", "518880": "sh518880"}

for code, symbol in ETFS.items():
    df = ak.stock_zh_a_hist_sina(symbol=symbol, start_date="20070101",
                                 end_date="20261228", adjust="hfq")
    df.to_csv(OUT / f"etf_{code}_sina_hfq.csv", index=False)
    print(code, "rows", len(df), "range", df["date"].min(), "->", df["date"].max(),
          "last close", df["close"].iloc[-1])
    time.sleep(2)
