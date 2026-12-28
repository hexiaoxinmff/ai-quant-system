"""拉东方财富后复权 ETF 日线 + 沪深300指数（AKShare 东财源）。
限流纪律：请求间隔20秒，任一请求触发限流立即停手，不重试轰炸。"""
import sys
import time
from pathlib import Path

import akshare as ak

OUT = Path(__file__).resolve().parent.parent / "data" / "raw"
CODES = ["510300", "510500", "159915", "510880", "518880"]

for code in CODES:
    target = OUT / f"etf_{code}_em_hfq.csv"
    if target.exists():
        print(code, "已有，跳过")
        continue
    try:
        df = ak.fund_etf_hist_em(symbol=code, period="daily", start_date="20070101",
                                 end_date="20261228", adjust="hfq")
    except Exception as e:
        print(code, "ERR", type(e).__name__, str(e)[:160])
        print("停手，等限流恢复后再跑本脚本（已拉的会跳过）。")
        sys.exit(1)
    df.to_csv(target, index=False)
    print(code, "rows", len(df), "range", df["日期"].min(), "->", df["日期"].max())
    time.sleep(20)

target = OUT / "index_000300_em.csv"
if not target.exists():
    try:
        df = ak.index_zh_hist_em(symbol="000300", period="daily",
                                 start_date="20130101", end_date="20261228")
        df.to_csv(target, index=False)
        print("000300 EM rows", len(df), df["日期"].min(), "->", df["日期"].max())
    except Exception as e:
        print("000300 ERR", type(e).__name__, str(e)[:160])
