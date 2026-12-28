"""测 AKShare 新浪/腾讯源（东方财富限流时的备源）。"""
import akshare as ak

try:
    df = ak.fund_etf_hist_sina(symbol="sh510300")
    print("sina sh510300 rows", len(df), list(df.columns))
    print(df.head(2).to_string(index=False))
    print(df.tail(2).to_string(index=False))
except Exception as e:
    print("sina ERR", type(e).__name__, str(e)[:300])

try:
    df = ak.stock_zh_a_hist_tx(symbol="sh510300", start_date="20261201",
                               end_date="20261228", adjust="hfq")
    print("tx sh510300 rows", len(df), list(df.columns))
    print(df.tail(2).to_string(index=False))
except Exception as e:
    print("tx ERR", type(e).__name__, str(e)[:300])

try:
    df = ak.stock_zh_index_daily(symbol="sh000300")
    print("sina index sh000300 rows", len(df), list(df.columns))
    print(df.tail(2).to_string(index=False))
except Exception as e:
    print("index sina ERR", type(e).__name__, str(e)[:300])
