#!/usr/bin/env python3
"""ETF 轮动模拟盘（paper trading）：信号 / 假想成交 / 日终估值 / 熔断检查。

纪律（与回测一致，参数不动）：
- 5 只 ETF（510300/510500/159915/510880/518880），周频；
- 每周最后一个交易日收盘后算信号：60 日动量排名 + 价格站上 60 日均线，持有前 2 等权重；
- 下一交易日开盘假想成交；T+1、涨跌停一字板不可成交、停牌不可交易、整手 100 份；
- 佣金万分之 2.5（最低 5 元）双边、滑点 0.05%、ETF 免印花税；
- 价格口径与回测引擎一致：信号/成交/估值用新浪后复权修复版（sina_fixed），
  涨跌停判断用不复权价。持仓份额为后复权口径的模拟份额（分红再投资已计入价格），
  不是券商账户里的真实份额；报告同时给出不复权参考价。
- 熔断线 -25%：净值从历史峰值回撤到 -25% 即停盘（不再发信号、不再成交），
  只保留日终估值观察，等人工复盘决定。
- 不上真钱、不接券商。数据拉不到就报错停手，不造数据、不拿旧数据冒充新信号。

幂等：信号以 signal_date 为键、成交以 execution_date 为键、估值以 mark_date 为键，
同一日期重复运行直接返回已有记录，不重复记账。账本原子写入（临时文件 + replace）。

用法（在 ~/workspace/quant-system 下）：
  .venv/bin/python paper/paper.py init                 # 初始化账本（已存在则拒绝，除非 --force）
  .venv/bin/python paper/paper.py execute              # 每交易日收盘后：到期成交 + 日终估值 + 熔断检查 + 报告
  .venv/bin/python paper/paper.py signal               # 每交易日收盘后：仅当今天是本周最后一个交易日才算信号
  .venv/bin/python paper/paper.py report               # 只读打印最近一次报告（不拉数据、不改账本）
  .venv/bin/python paper/paper.py selftest             # 历史数据干跑验证（临时账本，不污染正式账本）
可选参数：--date YYYY-MM-DD（指定运行日，默认今天北京时间）、--no-fetch（只用本地缓存）、
--ledger PATH（指定账本，干跑/测试用）、--allow-backfill（允许补算过去日期的信号，
会在账本里标记 backfilled=true；正式 cron 不要加）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from engine import commission, compute_signal, load_config, load_panel  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")
DEFAULT_LEDGER = PAPER_DIR / "ledger.json"
LOG_FILE = PAPER_DIR / "paper.log"
LOG_TO_FILE = True
START_DATE = date(2026, 12, 28)
INITIAL_CASH = 100000.0
CIRCUIT_BREAKER = -0.25
GATE_TRADING_DAYS = 60

# A 股休市日（工作日部分）。2027 年安排据沪深北交易所 2026-12-23 公布的
# 《2027 年部分节假日休市安排》：元旦 1/1、春节 2/5-2/12（工作日）、清明 4/5、
# 劳动节 5/3-5/5、端午 6/9、中秋 9/15、国庆 10/1-10/7（工作日）。
# 2026 年剩余交易日 12/28-12/31 经新浪交易日历核对均为交易日。
# 日历只维护到 2027 年底；超出范围直接报错，提醒人工更新，绝不猜。
HOLIDAYS = {
    date(2027, 1, 1),
    date(2027, 2, 5), date(2027, 2, 8), date(2027, 2, 9), date(2027, 2, 10),
    date(2027, 2, 11), date(2027, 2, 12),
    date(2027, 4, 5),
    date(2027, 5, 3), date(2027, 5, 4), date(2027, 5, 5),
    date(2027, 6, 9),
    date(2027, 9, 15),
    date(2027, 10, 1), date(2027, 10, 4), date(2027, 10, 5),
    date(2027, 10, 6), date(2027, 10, 7),
}
CALENDAR_MIN = date(2026, 12, 1)
CALENDAR_MAX = date(2027, 12, 31)

SINA_SYMBOLS = {"510300": "sh510300", "510500": "sh510500", "159915": "sz159915",
                "510880": "sh510880", "518880": "sh518880"}


class PaperError(RuntimeError):
    pass


# ---------------------------------------------------------------- 交易日历
def _check_calendar_range(d: date) -> None:
    if d < CALENDAR_MIN or d > CALENDAR_MAX:
        raise PaperError(f"交易日历未维护到 {d}（维护范围 {CALENDAR_MIN} ~ {CALENDAR_MAX}），"
                         "请人工更新 paper.py 的 HOLIDAYS 后再跑")


def is_trading_day(d: date) -> bool:
    _check_calendar_range(d)
    return d.weekday() < 5 and d not in HOLIDAYS


def next_trading_day(d: date) -> date:
    cur = d + timedelta(days=1)
    while not is_trading_day(cur):
        cur += timedelta(days=1)
    return cur


def prev_trading_day(d: date) -> date:
    cur = d - timedelta(days=1)
    while not is_trading_day(cur):
        cur -= timedelta(days=1)
    return cur


def last_trading_day_of_week(d: date) -> date:
    """d 所在 ISO 周（周一至周日）的最后一个交易日。"""
    monday = d - timedelta(days=d.weekday())
    days = [monday + timedelta(days=i) for i in range(7)]
    trading = [x for x in days if x.weekday() < 5 and x not in HOLIDAYS]
    if not trading:
        raise PaperError(f"{d} 所在周无交易日（整周休市），请人工确认")
    return max(trading)


def trading_days_between(start_exclusive: date, end_inclusive: date) -> int:
    n, cur = 0, start_exclusive
    while cur < end_inclusive:
        cur += timedelta(days=1)
        if is_trading_day(cur):
            n += 1
    return n


def add_trading_days(start: date, n: int) -> date:
    cur = start
    for _ in range(n):
        cur = next_trading_day(cur)
    return cur


# ---------------------------------------------------------------- 账本 IO
def now_str() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %Z")


def log(msg: str) -> None:
    line = f"[{now_str()}] {msg}"
    print(line)
    if not LOG_TO_FILE:
        return
    try:
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def new_ledger(start: date = START_DATE) -> dict:
    cfg = load_config()
    return {
        "version": 1,
        "strategy": {
            "pool": cfg["pool"],
            "lookback_days": cfg["strategy"]["lookback_days"],
            "ma_days": cfg["strategy"]["ma_days"],
            "hold_top_n": cfg["strategy"]["hold_top_n"],
            "rebalance": cfg["strategy"]["rebalance"],
            "price_basis": "sina_hfq_fixed（后复权修复版，与回测一致；份额为模拟份额）",
        },
        "costs": cfg["costs"],
        "lot_size": cfg["backtest"]["lot_size"],
        "start_date": start.isoformat(),
        "initial_cash": INITIAL_CASH,
        "cash": INITIAL_CASH,
        "holdings": {c: {"shares": 0, "buy_date": None} for c in cfg["pool"]},
        "nav_peak": INITIAL_CASH,
        "last_nav": INITIAL_CASH,
        "last_mark_date": None,
        "trading_days_elapsed": 0,
        "gate": {
            "target_trading_days": GATE_TRADING_DAYS,
            "target_date": add_trading_days(start, GATE_TRADING_DAYS).isoformat(),
            "min_calendar_months": 3,
            "gate_met_date": None,
        },
        "circuit_breaker": {
            "threshold": CIRCUIT_BREAKER,
            "status": "running",  # running / halted（熔断）/ gate_reached（跑满过门）
            "triggered_date": None,
            "drawdown_at_trigger": None,
        },
        "benchmark": {
            "code": "000300",
            "name": "沪深300指数",
            "start_close": None,        # 起始日收盘，首次估值时从数据回填
            "start_close_date": None,
            "last_close": None,
            "last_weekly_close": None,  # 上一次周报时的基准收盘
        },
        "last_weekly_nav": INITIAL_CASH,
        "last_report": None,
        "last_report_date": None,
        "signals": [],
        "executions": [],
        "marks": [],
        "processed": {"signal_dates": [], "execution_dates": [], "mark_dates": []},
        "events": [{"time": now_str(), "event": "init",
                    "detail": f"模拟盘初始化：起始 {start}，假钱 {INITIAL_CASH:.0f} 元，"
                              f"熔断线 {CIRCUIT_BREAKER:.0%}，过门目标 "
                              f"{GATE_TRADING_DAYS} 个交易日（{add_trading_days(start, GATE_TRADING_DAYS)}）"}],
    }


def load_ledger(path: Path) -> dict:
    if not path.exists():
        raise PaperError(f"账本不存在：{path}，先跑 init")
    return json.loads(path.read_text(encoding="utf-8"))


def save_ledger(path: Path, ledger: dict) -> None:
    atomic_write_json(path, ledger)


# ---------------------------------------------------------------- 数据更新
def _merge_csv(path: Path, new_df: pd.DataFrame) -> pd.DataFrame:
    """新数据与本地缓存合并（同日以新数据为准），原子写回。"""
    new_df = new_df.copy()
    new_df["date"] = pd.to_datetime(new_df["date"]).dt.normalize()
    if path.exists():
        old = pd.read_csv(path, parse_dates=["date"])
        old["date"] = pd.to_datetime(old["date"]).dt.normalize()
        merged = pd.concat([old, new_df], ignore_index=True)
    else:
        merged = new_df
    merged = (merged.drop_duplicates(subset="date", keep="last")
              .sort_values("date").reset_index(drop=True))
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    os.close(fd)
    try:
        out = merged.copy()
        out["date"] = out["date"].dt.strftime("%Y-%m-%d")
        out.to_csv(tmp, index=False)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return merged


def _repair_510500(hfq: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """复刻 scripts/repair_sina_hfq.py 的唯一一处修复（510500 2022-08-26 因子提前跳变）。"""
    hfq = hfq.copy()
    m = raw.merge(hfq, on="date", suffixes=("_raw", "_hfq"))
    f = m["close_hfq"] / m["close_raw"]
    hits = m.index[m["date"] == pd.Timestamp("2022-08-26")]
    if len(hits) == 0 or hits[0] == 0:
        return hfq
    i = hits[0]
    scale = f.iloc[i - 1] / f.iloc[i]
    mask = hfq["date"] == pd.Timestamp("2022-08-26")
    for col in ["open", "high", "low", "close"]:
        hfq.loc[mask, col] = hfq.loc[mask, col] * scale
    return hfq


def update_data(expected: date) -> None:
    """用新浪源增量更新本地缓存（复用 fetch_sina / fetch_sina_hfq 的接口逻辑）。

    全部拉取成功后才写文件；任一失败抛 PaperError，缓存与账本都不动。
    expected 为本次运行日：基准指数最新日期必须等于 expected，否则视为数据未更新，停手。
    """
    import akshare as ak

    raw_dir = ROOT / "data" / "raw"
    fetched: dict[str, pd.DataFrame] = {}
    end_str = (max(expected, datetime.now(TZ).date()) + timedelta(days=1)).strftime("%Y%m%d")
    for code, symbol in SINA_SYMBOLS.items():
        try:
            fetched[f"etf_{code}_sina"] = ak.fund_etf_hist_sina(symbol=symbol)
            time.sleep(1)
            fetched[f"etf_{code}_sina_hfq"] = ak.stock_zh_a_hist_sina(
                symbol=symbol, start_date="20070101", end_date=end_str, adjust="hfq")
            time.sleep(1)
        except Exception as e:  # noqa: BLE001 - 数据源失败一律停手
            raise PaperError(f"拉取 {code} 失败（{type(e).__name__}: {e}），停手不记账") from e
    try:
        fetched["index_000300_sina"] = ak.index_zh_daily_sina(symbol="sh000300")
    except Exception as e:  # noqa: BLE001
        raise PaperError(f"拉取沪深300指数失败（{type(e).__name__}: {e}），停手不记账") from e

    # 先校验新鲜度，再落盘
    idx_dates = pd.to_datetime(fetched["index_000300_sina"]["date"]).dt.date
    if idx_dates.max() != expected:
        raise PaperError(f"基准指数最新日期 {idx_dates.max()} != 运行日 {expected}，"
                         "数据可能未更新（或今日非交易日），停手不记账")
    fresh = 0
    for code in SINA_SYMBOLS:
        d = pd.to_datetime(fetched[f"etf_{code}_sina"]["date"]).dt.date
        if d.max() == expected:
            fresh += 1
    if fresh < 3:
        raise PaperError(f"5 只 ETF 只有 {fresh} 只有 {expected} 数据，疑似数据未更新，停手不记账")

    merged_raw, merged_hfq = {}, {}
    for code in SINA_SYMBOLS:
        merged_raw[code] = _merge_csv(raw_dir / f"etf_{code}_sina.csv",
                                      fetched[f"etf_{code}_sina"])
        merged_hfq[code] = _merge_csv(raw_dir / f"etf_{code}_sina_hfq.csv",
                                      fetched[f"etf_{code}_sina_hfq"])
    _merge_csv(raw_dir / "index_000300_sina.csv", fetched["index_000300_sina"])
    for code in SINA_SYMBOLS:
        fixed = merged_hfq[code]
        if code == "510500":
            fixed = _repair_510500(fixed, merged_raw[code])
        fd, tmp = tempfile.mkstemp(dir=str(raw_dir), suffix=".tmp")
        os.close(fd)
        try:
            out = fixed.copy()
            out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
            out.to_csv(tmp, index=False)
            os.replace(tmp, raw_dir / f"etf_{code}_sina_hfq_fixed.csv")
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    log(f"数据更新完成：基准与 {fresh}/5 只 ETF 已到 {expected}")


def load_panel_checked(expected: date) -> dict:
    panel = load_panel(adj_source="sina_fixed")
    bench = panel["benchmark_close"]
    exp = pd.Timestamp(expected)
    if exp not in bench.index or pd.isna(bench.get(exp)):
        raise PaperError(f"本地数据没有 {expected} 的沪深300指数收盘，"
                         "数据未更新或今日非交易日，停手不记账")
    return panel


# ---------------------------------------------------------------- 信号
def signal_details(panel: dict, signal_date: date, cfg: dict) -> tuple[list[str], dict]:
    """算信号并给出每只 ETF 的依据；目标持仓与 engine.compute_signal 交叉核对。"""
    close_adj = panel["close_adj"]
    lb, ma = cfg["strategy"]["lookback_days"], cfg["strategy"]["ma_days"]
    ts = pd.Timestamp(signal_date)
    hist = close_adj.loc[:ts]
    details, scores = {}, {}
    for code in close_adj.columns:
        series = hist[code].dropna()
        entry = {"name": cfg["pool"][code]["name"], "close_adj": None,
                 "momentum_60d": None, "ma_60d": None, "above_ma": False,
                 "eligible": False, "note": ""}
        if len(series) < max(lb, ma) + 1:
            entry["note"] = "历史数据不足"
        elif series.index[-1] != ts:
            entry["note"] = f"信号日无数据（停牌或缺失），最后数据 {series.index[-1].date()}"
            entry["close_adj"] = round(float(series.iloc[-1]), 4)
        else:
            momentum = float(series.iloc[-1] / series.iloc[-1 - lb] - 1)
            ma_value = float(series.iloc[-ma:].mean())
            entry.update(close_adj=round(float(series.iloc[-1]), 4),
                         momentum_60d=round(momentum, 6),
                         ma_60d=round(ma_value, 4),
                         above_ma=bool(series.iloc[-1] > ma_value),
                         eligible=bool(series.iloc[-1] > ma_value))
            if entry["eligible"]:
                scores[code] = momentum
        details[code] = entry
    ranked = sorted(scores, key=scores.get, reverse=True)
    target = ranked[:cfg["strategy"]["hold_top_n"]]
    engine_target = compute_signal(close_adj, ts, cfg)
    if engine_target != target:
        raise PaperError(f"信号与引擎不一致：本脚本 {target} vs engine {engine_target}，停手排查")
    for rank, code in enumerate(ranked, 1):
        details[code]["momentum_rank"] = rank
    return target, details


def cmd_signal(args) -> int:
    run_date = args.date
    ledger = load_ledger(args.ledger)
    if ledger["circuit_breaker"]["status"] != "running":
        log(f"模拟盘状态 {ledger['circuit_breaker']['status']}，不再发信号")
        return 0
    if not is_trading_day(run_date):
        log(f"{run_date} 非交易日，signal 无操作")
        return 0
    last = last_trading_day_of_week(run_date)
    if run_date != last:
        log(f"{run_date} 不是本周最后一个交易日（本周最后交易日 {last}），signal 无操作")
        return 0
    if run_date.isoformat() in ledger["processed"]["signal_dates"]:
        existing = next(s for s in ledger["signals"]
                        if s["signal_date"] == run_date.isoformat())
        log(f"信号 {run_date} 已存在（目标 {existing['target']}），幂等跳过")
        print(json.dumps(existing, ensure_ascii=False, indent=2))
        return 0
    today = datetime.now(TZ).date()
    backfilled = run_date < today
    if backfilled and not args.allow_backfill:
        raise PaperError(f"信号日 {run_date} 已过去（今天 {today}），正式运行不补算；"
                         "确需补算加 --allow-backfill 并在账本标记")
    if not args.no_fetch:
        update_data(run_date)
    panel = load_panel_checked(run_date)
    cfg = load_config()
    target, details = signal_details(panel, run_date, cfg)
    record = {
        "signal_date": run_date.isoformat(),
        "execution_date": next_trading_day(run_date).isoformat(),
        "target": target,
        "details": details,
        "status": "pending",
        "backfilled": backfilled,
        "created_at": now_str(),
    }
    ledger["signals"].append(record)
    ledger["processed"]["signal_dates"].append(run_date.isoformat())
    ledger["events"].append({"time": now_str(), "event": "signal",
                             "detail": f"{run_date} 信号：目标 {target or '空仓'}，"
                                       f"执行日 {record['execution_date']}"
                                       + ("（补算）" if backfilled else "")})
    save_ledger(args.ledger, ledger)
    log(f"信号已记录：{run_date} 目标 {target or '空仓'}，下一交易日 "
        f"{record['execution_date']} 开盘假想成交")
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------- 成交与估值
def check_circuit_breaker(nav: float, peak: float, threshold: float = CIRCUIT_BREAKER) -> float:
    """返回当前回撤（<=0）；回撤 <= threshold 即触发熔断。"""
    if peak <= 0:
        raise PaperError("净值峰值异常")
    return nav / peak - 1


def execute_target(ledger: dict, target: list[str], panel: dict,
                   exec_date: date, cfg: dict) -> tuple[list[dict], list[dict]]:
    """按回测引擎同一套规则做假想成交，直接更新 ledger 的 cash/holdings。"""
    ts = pd.Timestamp(exec_date)
    open_adj, close_adj = panel["open_adj"], panel["close_adj"]
    open_raw, close_raw, volume = panel["open_raw"], panel["close_raw"], panel["volume"]
    slip = cfg["costs"]["slippage_pct"]
    lot = cfg["backtest"]["lot_size"]
    holdings = ledger["holdings"]

    def last_close(code: str) -> float:
        s = close_adj[code].loc[:ts].dropna()
        return float(s.iloc[-1]) if len(s) else 0.0

    def tradable(code: str) -> bool:
        return (ts in volume.index and pd.notna(volume.at[ts, code])
                and volume.at[ts, code] > 0 and pd.notna(open_adj.at[ts, code]))

    def at_limit(code: str, side: str) -> bool:
        prev = close_raw.index[close_raw.index < ts]
        if len(prev) == 0:
            return False
        prev_close, today_open = close_raw.at[prev[-1], code], open_raw.at[ts, code]
        if pd.isna(prev_close) or pd.isna(today_open):
            return False
        limit = cfg["pool"][code]["limit_pct"]
        if side == "buy":
            return today_open >= prev_close * (1 + limit) - 1e-9
        return today_open <= prev_close * (1 - limit) + 1e-9

    def ref_price(code: str) -> float:
        return float(open_adj.at[ts, code]) if tradable(code) else last_close(code)

    equity_open = ledger["cash"] + sum(
        holdings[c]["shares"] * ref_price(c) for c in holdings)
    per_target = equity_open / cfg["strategy"]["hold_top_n"]
    trades, blocked = [], []

    def do_sell(code: str, shares: int, reason: str) -> None:
        price = float(open_adj.at[ts, code]) * (1 - slip)
        amount = shares * price
        fee = commission(amount, cfg)
        ledger["cash"] += amount - fee
        holdings[code]["shares"] -= shares
        if holdings[code]["shares"] == 0:
            holdings[code]["buy_date"] = None
        trades.append({"date": exec_date.isoformat(), "code": code, "side": "sell",
                       "shares": shares, "price_adj": round(price, 4),
                       "amount": round(amount, 2), "commission": round(fee, 2),
                       "reason": reason})

    # 先卖：目标内超配修剪 + 不在目标里的清仓（与 engine.run_backtest 同序）
    for code in list(holdings):
        held = holdings[code]["shares"]
        if held > 0 and code in target and tradable(code):
            excess_value = held * float(open_adj.at[ts, code]) - per_target
            excess = int(excess_value // float(open_adj.at[ts, code]) // lot * lot)
            if excess > 0 and holdings[code]["buy_date"] != exec_date.isoformat() \
                    and not at_limit(code, "sell"):
                do_sell(code, excess, "修剪超配")
                held = holdings[code]["shares"]
        if held > 0 and code not in target:
            if holdings[code]["buy_date"] == exec_date.isoformat():
                blocked.append({"date": exec_date.isoformat(), "code": code,
                                "side": "sell", "reason": "T+1当日买入不可卖"})
            elif not tradable(code):
                blocked.append({"date": exec_date.isoformat(), "code": code,
                                "side": "sell", "reason": "停牌/无数据"})
            elif at_limit(code, "sell"):
                blocked.append({"date": exec_date.isoformat(), "code": code,
                                "side": "sell", "reason": "跌停开盘卖不出"})
            else:
                do_sell(code, held, "调仓卖出")

    # 再买：补足目标仓位
    for code in target:
        current_value = holdings[code]["shares"] * ref_price(code)
        need = per_target - current_value
        if need <= 0:
            continue
        if not tradable(code):
            blocked.append({"date": exec_date.isoformat(), "code": code,
                            "side": "buy", "reason": "停牌/无数据"})
            continue
        if at_limit(code, "buy"):
            blocked.append({"date": exec_date.isoformat(), "code": code,
                            "side": "buy", "reason": "涨停开盘买不进"})
            continue
        price = float(open_adj.at[ts, code]) * (1 + slip)
        want = int(need // price // lot * lot)
        while want > 0 and want * price + commission(want * price, cfg) > ledger["cash"]:
            want -= lot
        if want <= 0:
            blocked.append({"date": exec_date.isoformat(), "code": code,
                            "side": "buy", "reason": "现金不足一手"})
            continue
        amount = want * price
        fee = commission(amount, cfg)
        ledger["cash"] -= amount + fee
        if holdings[code]["shares"] == 0:
            holdings[code]["buy_date"] = exec_date.isoformat()
        holdings[code]["shares"] += want
        trades.append({"date": exec_date.isoformat(), "code": code, "side": "buy",
                       "shares": want, "price_adj": round(price, 4),
                       "amount": round(amount, 2), "commission": round(fee, 2),
                       "reason": "调仓买入"})
    ledger["cash"] = round(ledger["cash"], 2)
    return trades, blocked


def mark_to_market(ledger: dict, panel: dict, mark_date: date) -> dict:
    """日终估值：更新净值/峰值/回撤/交易日计数/基准，检查熔断与过门。幂等。"""
    ts = pd.Timestamp(mark_date)
    close_adj, close_raw = panel["close_adj"], panel["close_raw"]
    holdings_value, detail = 0.0, {}
    for code, h in ledger["holdings"].items():
        s = close_adj[code].loc[:ts].dropna()
        price_adj = float(s.iloc[-1]) if len(s) else 0.0
        raw_s = close_raw[code].loc[:ts].dropna()
        price_raw = float(raw_s.iloc[-1]) if len(raw_s) else None
        value = h["shares"] * price_adj
        holdings_value += value
        detail[code] = {"shares": h["shares"], "close_adj": round(price_adj, 4),
                        "close_raw_ref": round(price_raw, 4) if price_raw else None,
                        "value": round(value, 2), "buy_date": h["buy_date"]}
    nav = ledger["cash"] + holdings_value
    bench_close = float(panel["benchmark_close"].at[ts])

    bench = ledger["benchmark"]
    if bench["start_close"] is None:
        start = pd.Timestamp(ledger["start_date"])
        b = panel["benchmark_close"].loc[start:ts].dropna()
        if len(b):
            bench["start_close"] = round(float(b.iloc[0]), 4)
            bench["start_close_date"] = str(b.index[0].date())
    bench["last_close"] = round(bench_close, 4)

    ledger["nav_peak"] = max(ledger["nav_peak"], nav)
    drawdown = check_circuit_breaker(nav, ledger["nav_peak"],
                                     ledger["circuit_breaker"]["threshold"])
    start = date.fromisoformat(ledger["start_date"])
    elapsed = trading_days_between(start, mark_date)
    ledger["trading_days_elapsed"] = elapsed
    ledger["last_nav"] = round(nav, 2)
    ledger["last_mark_date"] = mark_date.isoformat()

    cb = ledger["circuit_breaker"]
    if cb["status"] == "running" and drawdown <= cb["threshold"]:
        cb["status"] = "halted"
        cb["triggered_date"] = mark_date.isoformat()
        cb["drawdown_at_trigger"] = round(drawdown, 6)
        ledger["events"].append({"time": now_str(), "event": "circuit_breaker",
                                 "detail": f"{mark_date} 净值 {nav:.2f}，峰值 "
                                           f"{ledger['nav_peak']:.2f}，回撤 {drawdown:.2%} "
                                           f"触及熔断线 {cb['threshold']:.0%}，停盘复盘"})
    elif cb["status"] == "running" and elapsed >= ledger["gate"]["target_trading_days"]:
        cb["status"] = "gate_reached"
        ledger["gate"]["gate_met_date"] = mark_date.isoformat()
        ledger["events"].append({"time": now_str(), "event": "gate_reached",
                                 "detail": f"{mark_date} 已跑满 {elapsed} 个交易日，"
                                           "模拟盘过门，停盘等人工决定下一步"})

    mark = {"date": mark_date.isoformat(), "nav": round(nav, 2),
            "cash": round(ledger["cash"], 2),
            "holdings_value": round(holdings_value, 2),
            "nav_peak": round(ledger["nav_peak"], 2),
            "drawdown": round(drawdown, 6),
            "benchmark_close": round(bench_close, 4),
            "trading_days_elapsed": elapsed,
            "status": cb["status"],
            "holdings": detail}
    ledger["marks"].append(mark)
    ledger["processed"]["mark_dates"].append(mark_date.isoformat())
    return mark


def weekly_report(ledger: dict, mark: dict, execution: dict | None) -> str:
    nav = mark["nav"]
    weekly_ret = nav / ledger["last_weekly_nav"] - 1
    cum_ret = nav / ledger["initial_cash"] - 1
    bench = ledger["benchmark"]
    bench_weekly = bench_cum = None
    if bench["last_weekly_close"]:
        bench_weekly = mark["benchmark_close"] / bench["last_weekly_close"] - 1
    if bench["start_close"]:
        bench_cum = mark["benchmark_close"] / bench["start_close"] - 1
    lines = [f"【模拟盘周报】{mark['date']}（状态：{mark['status']}，"
             f"已跑 {mark['trading_days_elapsed']}/{ledger['gate']['target_trading_days']} 个交易日）",
             f"净值 {nav:,.2f} 元（假钱）｜现金 {mark['cash']:,.2f}｜"
             f"持仓市值 {mark['holdings_value']:,.2f}",
             f"本周收益 {weekly_ret:+.2%}"
             + (f"（沪深300 {bench_weekly:+.2%}）" if bench_weekly is not None else ""),
             f"累计收益 {cum_ret:+.2%}"
             + (f"（沪深300 {bench_cum:+.2%}，自 {bench['start_close_date']}）"
                if bench_cum is not None else ""),
             f"当前回撤 {mark['drawdown']:.2%}（峰值 {mark['nav_peak']:,.2f}，"
             f"熔断线 {ledger['circuit_breaker']['threshold']:.0%}）"]
    held = [(c, h) for c, h in mark["holdings"].items() if h["shares"] > 0]
    if held:
        lines.append("持仓：" + "；".join(
            f"{c} {ledger['strategy']['pool'][c]['name']} {h['shares']}份 "
            f"市值{h['value']:,.0f}元（后复权价{h['close_adj']}，"
            f"不复权参考价{h['close_raw_ref']}）" for c, h in held))
    else:
        lines.append("持仓：空仓")
    if execution is not None:
        if execution["trades"]:
            lines.append("本周成交：" + "；".join(
                f"{t['side']} {t['code']} {t['shares']}份@{t['price_adj']}"
                f"（佣金{t['commission']:.2f}）" for t in execution["trades"]))
        else:
            lines.append("本周成交：无")
        for b in execution["blocked"]:
            lines.append(f"被规则挡下：{b['side']} {b['code']}，{b['reason']}")
    if mark["status"] == "halted":
        lines.append("⚠️ 已触及熔断线，停盘复盘，不再发信号/成交。")
    elif mark["status"] == "gate_reached":
        lines.append("✅ 已跑满过门交易日数，停盘等人工决定下一步。")
    return "\n".join(lines)


def cmd_execute(args) -> int:
    run_date = args.date
    ledger = load_ledger(args.ledger)
    if not is_trading_day(run_date):
        log(f"{run_date} 非交易日，execute 无操作")
        return 0
    if run_date <= date.fromisoformat(ledger["start_date"]):
        log(f"{run_date} 不晚于模拟盘起始日 {ledger['start_date']}，execute 无操作")
        return 0
    already_executed = run_date.isoformat() in ledger["processed"]["execution_dates"]
    already_marked = run_date.isoformat() in ledger["processed"]["mark_dates"]
    if already_marked:
        mark = next(m for m in ledger["marks"] if m["date"] == run_date.isoformat())
        execution = next((e for e in ledger["executions"]
                          if e["execution_date"] == run_date.isoformat()), None)
        log(f"{run_date} 已估值记账，幂等跳过，输出已有周报")
        print(ledger.get("last_report") or weekly_report(ledger, mark, execution))
        return 0
    if not args.no_fetch:
        update_data(run_date)
    panel = load_panel_checked(run_date)
    cfg = load_config()

    execution = None
    pending = next((s for s in ledger["signals"] if s["status"] == "pending"
                    and s["execution_date"] == run_date.isoformat()), None)
    stale = [s for s in ledger["signals"] if s["status"] == "pending"
             and s["execution_date"] < run_date.isoformat()]
    for s in stale:
        s["status"] = "skipped"
        ledger["events"].append({"time": now_str(), "event": "signal_skipped",
                                 "detail": f"信号 {s['signal_date']} 的执行日 "
                                           f"{s['execution_date']} 已错过，作废不补成交，"
                                           "持仓保持不变"})
        log(f"警告：信号 {s['signal_date']} 执行日 {s['execution_date']} 已错过，作废")
    if pending is not None and not already_executed:
        if ledger["circuit_breaker"]["status"] != "running":
            pending["status"] = "skipped"
            log(f"模拟盘状态 {ledger['circuit_breaker']['status']}，信号不执行")
        else:
            trades, blocked = execute_target(ledger, pending["target"], panel,
                                             run_date, cfg)
            pending["status"] = "executed"
            execution = {"execution_date": run_date.isoformat(),
                         "signal_date": pending["signal_date"],
                         "target": pending["target"], "trades": trades,
                         "blocked": blocked,
                         "cash_after": round(ledger["cash"], 2),
                         "holdings_after": {c: h["shares"] for c, h
                                            in ledger["holdings"].items()}}
            ledger["executions"].append(execution)
            ledger["processed"]["execution_dates"].append(run_date.isoformat())
            ledger["events"].append({"time": now_str(), "event": "execute",
                                     "detail": f"{run_date} 执行信号 "
                                               f"{pending['signal_date']}：成交 "
                                               f"{len(trades)} 笔，被挡 {len(blocked)} 笔"})
    elif pending is None and run_date.weekday() < 5 and \
            prev_trading_day(run_date) == last_trading_day_of_week(prev_trading_day(run_date)):
        log(f"提示：{run_date} 是新一周首个交易日但无待执行信号"
            "（上周信号可能未生成），今日只估值")

    mark = mark_to_market(ledger, panel, run_date)
    report = weekly_report(ledger, mark, execution)
    if execution is not None:
        ledger["last_weekly_nav"] = mark["nav"]
        ledger["benchmark"]["last_weekly_close"] = mark["benchmark_close"]
    ledger["last_report"] = report
    ledger["last_report_date"] = mark["date"]
    save_ledger(args.ledger, ledger)
    log(f"{run_date} 估值完成：净值 {mark['nav']:,.2f}，回撤 {mark['drawdown']:.2%}，"
        f"状态 {mark['status']}")
    print(report)
    return 0


def cmd_report(args) -> int:
    ledger = load_ledger(args.ledger)
    if not ledger["marks"]:
        print(f"模拟盘已初始化（起始 {ledger['start_date']}，假钱 "
              f"{ledger['initial_cash']:,.0f} 元，空仓，熔断线 "
              f"{ledger['circuit_breaker']['threshold']:.0%}），尚无估值记录。")
        pending = [s for s in ledger["signals"] if s["status"] == "pending"]
        for s in pending:
            print(f"待执行信号：{s['signal_date']} 目标 {s['target'] or '空仓'}，"
                  f"执行日 {s['execution_date']}")
        return 0
    mark = ledger["marks"][-1]
    execution = next((e for e in reversed(ledger["executions"])
                      if e["execution_date"] == mark["date"]), None)
    print(ledger.get("last_report") or weekly_report(ledger, mark, execution))
    return 0


def cmd_init(args) -> int:
    if args.ledger.exists() and not args.force:
        raise PaperError(f"账本已存在：{args.ledger}，拒绝覆盖（确需重建加 --force）")
    ledger = new_ledger()
    save_ledger(args.ledger, ledger)
    log(f"模拟盘账本已初始化：{args.ledger}，起始 {ledger['start_date']}，"
        f"过门目标日 {ledger['gate']['target_date']}")
    print(json.dumps({k: ledger[k] for k in
                      ("start_date", "initial_cash", "cash", "nav_peak",
                       "circuit_breaker", "gate")}, ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------- 干跑验证
def cmd_selftest(args) -> int:
    """历史数据干跑：临时账本走两周信号→成交，验幂等与熔断；不碰正式账本。"""
    global LOG_TO_FILE
    LOG_TO_FILE = False  # 干跑不污染正式运行日志
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

    # 日历：元旦周、春节周、清明周
    check("日历-元旦周最后交易日", last_trading_day_of_week(date(2026, 12, 28)) == date(2026, 12, 31),
          "2026-12-31 周四")
    check("日历-元旦后首个交易日", next_trading_day(date(2026, 12, 31)) == date(2027, 1, 4),
          "2027-01-04 周一")
    check("日历-春节周最后交易日", last_trading_day_of_week(date(2027, 2, 1)) == date(2027, 2, 4),
          "2027-02-04 周四")
    check("日历-春节后首个交易日", next_trading_day(date(2027, 2, 4)) == date(2027, 2, 15),
          "2027-02-15 周一")
    check("日历-过门目标日", add_trading_days(START_DATE, GATE_TRADING_DAYS) == date(2027, 3, 31),
          "起始 2026-12-28 + 60 交易日 = 2027-03-31")

    # 熔断函数（合成净值）
    check("熔断-未触发", check_circuit_breaker(76000, 100000) > CIRCUIT_BREAKER,
          f"回撤 {check_circuit_breaker(76000, 100000):.2%}")
    check("熔断-恰达线触发", check_circuit_breaker(75000, 100000) <= CIRCUIT_BREAKER,
          f"回撤 {check_circuit_breaker(75000, 100000):.2%}")
    check("熔断-破线触发", check_circuit_breaker(70000, 100000) <= CIRCUIT_BREAKER,
          f"回撤 {check_circuit_breaker(70000, 100000):.2%}")

    with tempfile.TemporaryDirectory() as td:
        tmp_ledger = Path(td) / "ledger.json"
        ledger = new_ledger(start=date(2026, 12, 11))
        save_ledger(tmp_ledger, ledger)

        def run(cmd: str, d: date) -> int:
            ns = argparse.Namespace(date=d, no_fetch=True, ledger=tmp_ledger,
                                    allow_backfill=True, force=False)
            return cmd_signal(ns) if cmd == "signal" else cmd_execute(ns)

        # 第 1 周：2026-12-11 周五信号 → 12-14 周一成交
        run("signal", date(2026, 12, 11))
        led1 = load_ledger(tmp_ledger)
        sig1 = led1["signals"][-1]
        check("干跑-信号1", sig1["signal_date"] == "2026-12-11"
              and sig1["execution_date"] == "2026-12-14",
              f"目标 {sig1['target']}")
        run("execute", date(2026, 12, 14))
        led2 = load_ledger(tmp_ledger)
        check("干跑-成交1", len(led2["executions"]) == 1
              and led2["executions"][0]["execution_date"] == "2026-12-14",
              f"成交 {len(led2['executions'][0]['trades'])} 笔，"
              f"净值 {led2['last_nav']:,.2f}")
        snapshot = json.dumps(led2, sort_keys=True)
        run("signal", date(2026, 12, 11))
        run("execute", date(2026, 12, 14))
        led3 = load_ledger(tmp_ledger)
        check("干跑-幂等", json.dumps(led3, sort_keys=True) == snapshot,
              "同日重复 signal/execute 账本不变")

        # 非最后交易日 signal 应无操作
        run("signal", date(2026, 12, 16))
        check("干跑-非信号日无操作",
              len(load_ledger(tmp_ledger)["signals"]) == 1, "2026-12-16 周三")

        # 第 2 周：2026-12-18 周五信号 → 12-21 周一成交（测调仓卖出/修剪）
        run("signal", date(2026, 12, 18))
        run("execute", date(2026, 12, 21))
        led4 = load_ledger(tmp_ledger)
        check("干跑-成交2", len(led4["executions"]) == 2
              and len(led4["marks"]) == 2,
              f"目标 {led4['signals'][-1]['target']}，净值 {led4['last_nav']:,.2f}，"
              f"回撤 {led4['marks'][-1]['drawdown']:.2%}")
        check("干跑-现金非负", led4["cash"] >= 0, f"现金 {led4['cash']:,.2f}")
        held = {c: h["shares"] for c, h in led4["holdings"].items() if h["shares"] > 0}
        check("干跑-整手", all(s % 100 == 0 for s in held.values()), f"持仓 {held}")

        # 熔断状态机：把峰值抬高后估值应触发 halted
        led4["nav_peak"] = led4["last_nav"] / 0.70  # 人为制造 -30% 回撤
        save_ledger(tmp_ledger, led4)
        run("execute", date(2026, 12, 22))
        led5 = load_ledger(tmp_ledger)
        check("干跑-熔断状态机", led5["circuit_breaker"]["status"] == "halted"
              and led5["circuit_breaker"]["triggered_date"] == "2026-12-22",
              f"回撤 {led5['marks'][-1]['drawdown']:.2%}")
        run("signal", date(2026, 12, 25))
        check("干跑-熔断后不发信号",
              len(load_ledger(tmp_ledger)["signals"]) == 2, "2026-12-25 周五")

    formal = load_ledger(DEFAULT_LEDGER) if DEFAULT_LEDGER.exists() else None
    check("正式账本未被干跑污染",
          formal is None or (formal["start_date"] == START_DATE.isoformat()
                             and formal["cash"] == INITIAL_CASH
                             and not formal["signals"] and not formal["marks"]),
          "正式账本仍为初始状态" if formal else "正式账本尚不存在")

    failed = [c for c in checks if not c[1]]
    print(f"\n干跑验证：{len(checks) - len(failed)}/{len(checks)} 通过")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ETF 轮动模拟盘")
    parser.add_argument("command", choices=["init", "signal", "execute", "report", "selftest"])
    parser.add_argument("--date", type=lambda s: date.fromisoformat(s),
                        default=datetime.now(TZ).date(), help="运行日 YYYY-MM-DD（默认今天）")
    parser.add_argument("--no-fetch", action="store_true", help="只用本地缓存数据")
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--allow-backfill", action="store_true",
                        help="允许补算过去日期信号（账本标记 backfilled）")
    parser.add_argument("--force", action="store_true", help="init 时覆盖已有账本")
    args = parser.parse_args()
    try:
        if args.command == "init":
            return cmd_init(args)
        if args.command == "signal":
            return cmd_signal(args)
        if args.command == "execute":
            return cmd_execute(args)
        if args.command == "report":
            return cmd_report(args)
        return cmd_selftest(args)
    except PaperError as e:
        log(f"错误停手：{e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
