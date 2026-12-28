"""测 AKShare 连通性：ETF 日线（东方财富源）+ 沪深300指数。"""
import akshare as ak

for code in ["510300", "510500", "159915", "510880", "518880"]:
    try:
        df = ak.fund_etf_hist_em(symbol=code, period="daily",
                                 start_date="20261201", end_date="20261228",
                                 adjust="hfq")
        print(code, "rows", len(df))
        if len(df):
            print(df.tail(2).to_string(index=False))
    except Exception as e:
        print(code, "ERR", type(e).__name__, str(e)[:200])

try:
    df = ak.index_zh_a_hist(symbol="000300", period="daily",
                            start_date="20261201", end_date="20261228")
    print("000300 rows", len(df))
    if len(df):
        print(df.tail(2).to_string(index=False))
except Exception as e:
    print("000300 ERR", type(e).__name__, str(e)[:200])
