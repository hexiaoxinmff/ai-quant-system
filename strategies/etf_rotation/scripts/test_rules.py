"""规则实测（合成数据，逐条断言）。跑法：.venv/bin/python scripts/test_rules.py"""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import commission, compute_signal, load_config, run_backtest

CFG = load_config()
PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("PASS" if cond else "FAIL"), name, detail)


def make_panel(dates, prices: dict) -> dict:
    """prices: {code: (open_list, close_list)}，raw 与 adj 相同，volume 全为正。"""
    panel = {}
    for field, idx in [("open_adj", 0), ("close_adj", 1), ("open_raw", 0), ("close_raw", 1)]:
        panel[field] = pd.DataFrame({c: v[idx] for c, v in prices.items()}, index=dates)
    panel["volume"] = pd.DataFrame({c: [1_000_000] * len(dates) for c in prices}, index=dates)
    panel["benchmark_close"] = pd.Series(100.0, index=dates)
    return panel


def base_cfg(codes):
    cfg = copy.deepcopy(CFG)
    cfg["pool"] = {c: {"name": c, "limit_pct": 0.1} for c in codes}
    cfg["strategy"] = {"lookback_days": 5, "ma_days": 5, "hold_top_n": 1}
    return cfg


# 造 30 个交易日：A 一直涨（动量最强），B 平盘
dates = pd.bdate_range("2024-01-01", periods=30)
a_close = list(10 * 1.01 ** np.arange(30))
a_open = [10.0] + a_close[:-1]
b_close = [10.0] * 30
b_open = [10.0] * 30

# 1) 佣金最低5元
check("佣金最低5元", commission(1000, CFG) == 5.0, f"1000元交易佣金={commission(1000, CFG)}")
check("佣金万2.5", abs(commission(100000, CFG) - 25.0) < 1e-9)

# 2) 信号只用过去数据：截断未来数据，信号不变
panel = make_panel(dates, {"A": (a_open, a_close), "B": (b_open, b_close)})
cfg = base_cfg(["A", "B"])
sig_full = compute_signal(panel["close_adj"], dates[10], cfg)
sig_trunc = compute_signal(panel["close_adj"].iloc[:11], dates[10], cfg)
check("信号无未来函数(截断一致)", sig_full == sig_trunc == ["A"], f"{sig_full} vs {sig_trunc}")

# 3) 基本成交 + 滑点方向：买入价 = 开盘价*(1+滑点)
res = run_backtest(panel, cfg, str(dates[0].date()), str(dates[-1].date()))
buys = [t for t in res.trades if t.side == "buy"]
check("能正常买入动量最强者", len(buys) >= 1 and buys[0].code == "A")
if buys:
    t = buys[0]
    raw_open = panel["open_adj"].at[t.date, "A"]
    check("买入滑点不利方向", abs(t.price - raw_open * 1.0005) < 1e-9,
          f"成交价{t.price:.4f} 开盘{raw_open:.4f}")
    check("整手100份", t.shares % 100 == 0, f"shares={t.shares}")
    check("佣金已扣", t.commission >= 5.0)

# 4) 涨停开盘买不进：让 A 在首笔实际买入日开盘涨停
exec_day = buys[0].date
a_open2 = list(a_open)
pos = list(dates).index(exec_day)
a_open2[pos] = a_close[pos - 1] * 1.10  # 涨停开盘
panel2 = make_panel(dates, {"A": (a_open2, a_close), "B": (b_open, b_close)})
res2 = run_backtest(panel2, cfg, str(dates[0].date()), str(dates[-1].date()))
blocked_buy = [b for b in res2.blocked if b[2] == "buy" and "涨停" in b[3]]
check("涨停开盘买不进", len(blocked_buy) >= 1, str(blocked_buy[:1]))

# 5) 跌停开盘卖不出 + 停牌卖不出：先买入 A，之后 A 动量转弱被调出时分别设跌停/停牌
# A 前15天涨、后15天跌；B 全程微涨，后期动量胜出
a_close3 = list(10 * 1.02 ** np.arange(15)) + list(10 * 1.02 ** 14 * 0.98 ** np.arange(1, 16))
a_open3 = [10.0] + a_close3[:-1]
b_close3 = list(10 * 1.005 ** np.arange(30))
b_open3 = [10.0] + b_close3[:-1]
panel3 = make_panel(dates, {"A": (a_open3, a_close3), "B": (b_open3, b_close3)})
res3 = run_backtest(panel3, cfg, str(dates[0].date()), str(dates[-1].date()))
sells_a = [t for t in res3.trades if t.side == "sell" and t.code == "A"]
check("动量转弱后能卖出调仓", len(sells_a) >= 1,
      f"sells={[(str(t.date.date()), t.shares) for t in sells_a]}")

# 跌停版：把卖出日的 A 开盘改成跌停
if sells_a:
    sell_day = sells_a[0].date
    a_open4 = list(a_open3)
    p = list(dates).index(sell_day)
    a_open4[p] = a_close3[p - 1] * 0.90
    panel4 = make_panel(dates, {"A": (a_open4, a_close3), "B": (b_open3, b_close3)})
    res4 = run_backtest(panel4, cfg, str(dates[0].date()), str(dates[-1].date()))
    blocked_sell = [b for b in res4.blocked if b[2] == "sell" and "跌停" in b[3]]
    check("跌停开盘卖不出", len(blocked_sell) >= 1, str(blocked_sell[:1]))

    # 停牌版：卖出日 volume=0
    panel5 = make_panel(dates, {"A": (a_open3, a_close3), "B": (b_open3, b_close3)})
    panel5["volume"].loc[sell_day, "A"] = 0
    res5 = run_backtest(panel5, cfg, str(dates[0].date()), str(dates[-1].date()))
    blocked_susp = [b for b in res5.blocked if b[2] == "sell" and "停牌" in b[3]]
    check("停牌卖不出", len(blocked_susp) >= 1, str(blocked_susp[:1]))

# 6) T+1：构造同一天买入又想卖出的情形——引擎周频下天然不发生，
#    这里直接验 buy_date 逻辑：把 hold_top_n 改动无法触发同日卖，
#    改为检查所有卖出交易的买入日期都早于卖出日期（用真实合成回测的成交记录反推）
check("T+1(合成回测无同日买卖同一标的)",
      all(not (b.date == s.date and b.code == s.code)
          for b in res3.trades if b.side == "buy"
          for s in res3.trades if s.side == "sell"))

# 7) 空仓：全部跌破均线时不买
a_close6 = list(10 * 0.99 ** np.arange(30))
b_close6 = list(10 * 0.995 ** np.arange(30))
panel6 = make_panel(dates, {"A": ([10.0] + a_close6[:-1], a_close6),
                            "B": ([10.0] + b_close6[:-1], b_close6)})
res6 = run_backtest(panel6, cfg, str(dates[0].date()), str(dates[-1].date()))
check("全部跌破均线时空仓", len(res6.trades) == 0 and abs(res6.equity.iloc[-1] - 100000) < 1e-6,
      f"trades={len(res6.trades)} equity={res6.equity.iloc[-1]}")

print(f"\n合计 PASS {len(PASS)} / FAIL {len(FAIL)}")
sys.exit(1 if FAIL else 0)
