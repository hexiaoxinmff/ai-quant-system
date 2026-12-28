"""核对候选池 ETF 基本信息（BaoStock）+ 拉沪深300指数样本。"""
import baostock as bs

CANDIDATES = ["sh.510300", "sh.510500", "sz.159915", "sh.510880", "sh.518880"]

lg = bs.login()
print("login:", lg.error_code, lg.error_msg)
for code in CANDIDATES:
    rs = bs.query_stock_basic(code=code)
    while rs.error_code == "0" and rs.next():
        print(code, rs.get_row_data())
# 沪深300指数最近样本
rs = bs.query_history_k_data_plus(
    "sh.000300", "date,close", start_date="2026-12-01", end_date="2026-12-28",
    frequency="d", adjustflag="3")
rows = []
while rs.error_code == "0" and rs.next():
    rows.append(rs.get_row_data())
print("sh.000300 rows:", len(rows), rows[-3:] if rows else rows)
bs.logout()
