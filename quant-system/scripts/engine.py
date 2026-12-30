"""透明撮合回测引擎（自写，规则逐条可验）。

设计原则（给小白看的版本）：
- 信号在周最后一个交易日收盘后算，只用当天及以前的数据；
- 下一交易日开盘价成交，杜绝偷看未来；
- T+1：今天买的份额今天不能卖；
- 涨停开盘买不进、跌停开盘卖不出（用不复权价判断）；
- 停牌（无数据行或成交量为0）不能交易，估值沿用上一收盘价；
- 佣金双边、单笔最低5元；滑点对交易者不利方向；ETF免印花税/过户费；
- 整手100份，向下取整。
价格口径：信号与估值用后复权价（分红再投资计入），涨跌停判断用不复权价。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def load_panel(adj_source: str = "em") -> dict[str, pd.DataFrame]:
    """返回 {字段: DataFrame(日期 x 代码)}。adj_source: 'em' 东财后复权 / 'sina' 新浪后复权。"""
    raw_dir = ROOT / "data" / "raw"
    cfg = load_config()
    codes = list(cfg["pool"].keys())
    fields = {"open_adj": {}, "close_adj": {}, "open_raw": {}, "close_raw": {}, "volume": {}}
    for code in codes:
        raw = pd.read_csv(raw_dir / f"etf_{code}_sina.csv", parse_dates=["date"]).set_index("date")
        if adj_source == "em":
            adj = pd.read_csv(raw_dir / f"etf_{code}_em_hfq.csv", parse_dates=["日期"]).set_index("日期")
            adj = adj.rename(columns={"开盘": "open", "收盘": "close"})
            adj = adj.loc[:"2026-12-25"]  # 剔除拉取当日未收盘数据
        elif adj_source == "sina_fixed":
            adj = pd.read_csv(raw_dir / f"etf_{code}_sina_hfq_fixed.csv", parse_dates=["date"]).set_index("date")
        else:
            adj = pd.read_csv(raw_dir / f"etf_{code}_sina_hfq.csv", parse_dates=["date"]).set_index("date")
        fields["open_adj"][code] = adj["open"]
        fields["close_adj"][code] = adj["close"]
        fields["open_raw"][code] = raw["open"]
        fields["close_raw"][code] = raw["close"]
        fields["volume"][code] = raw["volume"]
    panel = {k: pd.DataFrame(v).sort_index() for k, v in fields.items()}
    idx = pd.read_csv(raw_dir / "index_000300_sina.csv", parse_dates=["date"]).set_index("date")
    panel["benchmark_close"] = idx["close"].sort_index()
    return panel


@dataclass
class Trade:
    date: pd.Timestamp
    code: str
    side: str
    shares: int
    price: float
    amount: float
    commission: float
    reason: str = ""


@dataclass
class Result:
    equity: pd.Series
    trades: list = field(default_factory=list)
    blocked: list = field(default_factory=list)  # 被规则挡下的订单记录
    holdings_log: list = field(default_factory=list)


def commission(amount: float, cfg: dict) -> float:
    return max(amount * cfg["costs"]["commission_rate"], cfg["costs"]["commission_min_yuan"])


def weekly_signal_dates(calendar: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """每周最后一个交易日。"""
    s = pd.Series(calendar, index=calendar)
    return list(s.groupby([calendar.isocalendar().year, calendar.isocalendar().week]).max())


def compute_signal(close_adj: pd.DataFrame, date: pd.Timestamp, cfg: dict) -> list[str]:
    """在 date 收盘后算信号：动量排名 + 均线过滤，返回目标持仓代码列表。只用 <=date 数据。"""
    lb = cfg["strategy"]["lookback_days"]
    ma = cfg["strategy"]["ma_days"]
    top_n = cfg["strategy"]["hold_top_n"]
    hist = close_adj.loc[:date]
    if len(hist) < max(lb, ma) + 1:
        return []
    scores = {}
    for code in close_adj.columns:
        series = hist[code].dropna()
        if len(series) < max(lb, ma) + 1 or series.index[-1] != date:
            continue  # 数据不足或当日停牌，不参与
        momentum = series.iloc[-1] / series.iloc[-1 - lb] - 1
        ma_value = series.iloc[-ma:].mean()
        if series.iloc[-1] > ma_value:
            scores[code] = momentum
    ranked = sorted(scores, key=scores.get, reverse=True)
    return ranked[:top_n]


def run_backtest(panel: dict, cfg: dict, start: str, end: str,
                 cost_multiplier: float = 1.0) -> Result:
    close_adj, open_adj = panel["close_adj"], panel["open_adj"]
    open_raw, close_raw, volume = panel["open_raw"], panel["close_raw"], panel["volume"]
    calendar = close_adj.loc[start:end].index
    # 信号日 -> 执行日（下一交易日）
    all_dates = close_adj.index
    signal_dates = set(weekly_signal_dates(calendar))
    exec_plan: dict[pd.Timestamp, list[str]] = {}
    for sd in signal_dates:
        pos = all_dates.get_loc(sd)
        if pos + 1 < len(all_dates) and all_dates[pos + 1] <= pd.Timestamp(end):
            exec_plan[all_dates[pos + 1]] = compute_signal(close_adj, sd, cfg)

    cash = float(cfg["backtest"]["initial_cash"])
    shares: dict[str, int] = {c: 0 for c in close_adj.columns}
    buy_date: dict[str, pd.Timestamp | None] = {c: None for c in close_adj.columns}
    last_close: dict[str, float] = {}
    equity_curve, trades, blocked, holdings_log = {}, [], [], []
    slip = cfg["costs"]["slippage_pct"] * cost_multiplier
    lot = cfg["backtest"]["lot_size"]
    cfg_cost = json.loads(json.dumps(cfg))
    cfg_cost["costs"]["commission_rate"] *= cost_multiplier
    cfg_cost["costs"]["commission_min_yuan"] *= cost_multiplier

    def tradable(code: str, date: pd.Timestamp) -> bool:
        return (date in volume.index and pd.notna(volume.at[date, code])
                and volume.at[date, code] > 0 and pd.notna(open_adj.at[date, code]))

    def at_limit(code: str, date: pd.Timestamp, side: str) -> bool:
        prev_dates = close_raw.index[close_raw.index < date]
        if len(prev_dates) == 0:
            return False
        prev_close = close_raw.at[prev_dates[-1], code]
        today_open = open_raw.at[date, code]
        if pd.isna(prev_close) or pd.isna(today_open):
            return False
        limit = cfg["pool"][code]["limit_pct"]
        if side == "buy":
            return today_open >= prev_close * (1 + limit) - 1e-9
        return today_open <= prev_close * (1 - limit) + 1e-9

    for date in calendar:
        for code in close_adj.columns:
            if pd.notna(close_adj.at[date, code]):
                last_close[code] = close_adj.at[date, code]

        if date in exec_plan:
            target = exec_plan[date]
            # 目标仓位：每只占总净值 1/hold_top_n（只有1只合格时只上半仓，单只上限50%）
            equity_open = cash + sum(
                shares[c] * (open_adj.at[date, c] if tradable(c, date) else last_close.get(c, 0))
                for c in shares)
            per_target = equity_open / cfg["strategy"]["hold_top_n"]
            # 先卖出不在目标里的持仓，以及目标内超配部分（修剪回等权重）
            for code in list(shares):
                if shares[code] > 0 and code in target and tradable(code, date):
                    excess_value = shares[code] * open_adj.at[date, code] - per_target
                    excess_shares = int(excess_value // open_adj.at[date, code] // lot * lot)
                    if excess_shares > 0 and buy_date[code] != date \
                            and not at_limit(code, date, "sell"):
                        price = open_adj.at[date, code] * (1 - slip)
                        amount = excess_shares * price
                        fee = commission(amount, cfg_cost)
                        cash += amount - fee
                        shares[code] -= excess_shares
                        trades.append(Trade(date, code, "sell", excess_shares, price,
                                            amount, fee, "修剪超配"))
                if shares[code] > 0 and code not in target:
                    if buy_date[code] == date:
                        blocked.append((str(date.date()), code, "sell", "T+1当日买入不可卖"))
                        continue
                    if not tradable(code, date):
                        blocked.append((str(date.date()), code, "sell", "停牌/无数据"))
                        continue
                    if at_limit(code, date, "sell"):
                        blocked.append((str(date.date()), code, "sell", "跌停开盘卖不出"))
                        continue
                    price = open_adj.at[date, code] * (1 - slip)
                    amount = shares[code] * price
                    fee = commission(amount, cfg_cost)
                    cash += amount - fee
                    trades.append(Trade(date, code, "sell", shares[code], price, amount, fee))
                    shares[code] = 0
                    buy_date[code] = None
            # 再买入目标持仓至目标仓位
            if target:
                for code in target:
                    current_value = shares[code] * (open_adj.at[date, code]
                                                    if tradable(code, date) else last_close.get(code, 0))
                    need = per_target - current_value
                    if need <= 0:
                        continue
                    if not tradable(code, date):
                        blocked.append((str(date.date()), code, "buy", "停牌/无数据"))
                        continue
                    if at_limit(code, date, "buy"):
                        blocked.append((str(date.date()), code, "buy", "涨停开盘买不进"))
                        continue
                    price = open_adj.at[date, code] * (1 + slip)
                    want = int(need // price // lot * lot)
                    # 现金约束（含佣金）
                    while want > 0 and want * price + commission(want * price, cfg_cost) > cash:
                        want -= lot
                    if want <= 0:
                        blocked.append((str(date.date()), code, "buy", "现金不足一手"))
                        continue
                    amount = want * price
                    fee = commission(amount, cfg_cost)
                    cash -= amount + fee
                    if shares[code] == 0:
                        buy_date[code] = date
                    shares[code] += want
                    trades.append(Trade(date, code, "buy", want, price, amount, fee))
            holdings_log.append((str(date.date()), tuple(sorted(
                c for c in shares if shares[c] > 0)), round(cash, 2)))

        equity_curve[date] = cash + sum(shares[c] * last_close.get(c, 0) for c in shares)

    return Result(equity=pd.Series(equity_curve).sort_index(), trades=trades,
                  blocked=blocked, holdings_log=holdings_log)


def metrics(equity: pd.Series, benchmark: pd.Series | None = None) -> dict:
    ret = equity.pct_change().dropna()
    years = len(equity) / 252
    total = equity.iloc[-1] / equity.iloc[0] - 1
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1 if years > 0 else np.nan
    vol = ret.std() * np.sqrt(252)
    sharpe = ret.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else np.nan
    drawdown = equity / equity.cummax() - 1
    out = {"区间": f"{equity.index[0].date()} ~ {equity.index[-1].date()}",
           "交易日数": len(equity), "总收益": total, "年化收益": cagr,
           "年化波动": vol, "夏普(无风险=0)": sharpe, "最大回撤": drawdown.min(),
           "期末净值(元)": equity.iloc[-1]}
    if benchmark is not None:
        b = benchmark.reindex(equity.index).ffill().dropna()
        b_total = b.iloc[-1] / b.iloc[0] - 1
        b_years = len(b) / 252
        out["基准总收益"] = b_total
        out["基准年化"] = (b.iloc[-1] / b.iloc[0]) ** (1 / b_years) - 1
        out["基准最大回撤"] = (b / b.cummax() - 1).min()
    return out
