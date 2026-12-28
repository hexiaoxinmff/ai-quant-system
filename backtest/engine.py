"""周期调仓组合回测引擎。

时间线：信号日 t 收盘后根据模型分数选出 Top K -> 下一交易日 t+1 开盘成交 -> 持有至下一次调仓开盘。
交易规则由 MarketConfig 决定：
- T+1：当日买入的股份当日不可卖出（记录买入日）；
- 最小交易单位：买入按 lot_size 向下取整；清仓时允许卖出零股；
- 一字涨停不可买入、一字跌停不可卖出；停牌不可交易；
- 成本：双边佣金（含最低佣金）、卖出印花税、滑点；
- 单票权重上限。
估值：持仓按前复权收盘价的相对变化进行盯市（近似含分红），成交金额按不复权真实价格计算。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config.markets import MarketConfig


@dataclass
class Position:
    shares: float = 0.0
    value: float = 0.0          # 当前市值（盯市）
    last_buy_date: Optional[pd.Timestamp] = None


@dataclass
class BacktestResult:
    daily: pd.DataFrame
    trades: pd.DataFrame
    rebalances: pd.DataFrame
    holdings: pd.DataFrame


class BacktestEngine:
    def __init__(
        self,
        market: MarketConfig,
        top_k: int = 10,
        rebalance_every: int = 5,
        initial_cash: float = 1_000_000.0,
        max_weight: float = 0.15,
        cash_buffer: float = 0.02,
    ):
        self.market = market
        self.top_k = top_k
        self.rebalance_every = rebalance_every
        self.initial_cash = initial_cash
        self.max_weight = max_weight
        self.cash_buffer = cash_buffer

    # ------------------------------------------------------------------ helpers
    def _limit_flags(self, symbol: str, raw_row: pd.Series) -> Dict[str, bool]:
        """判断一字涨停/一字跌停。使用不复权价格与交易所口径的涨跌幅。"""
        lim = self.market.limit_for(symbol, bool(raw_row.get("is_st", 0)))
        if lim is None:
            return {"limit_up": False, "limit_down": False}
        hi, lo = raw_row.get("high"), raw_row.get("low")
        one_line = pd.notna(hi) and pd.notna(lo) and abs(hi - lo) < 1e-6 * max(abs(hi), 1.0)
        pct = raw_row.get("pct_chg")
        if pd.isna(pct):
            pre = raw_row.get("preclose")
            pct = (raw_row["close"] / pre - 1.0) * 100 if pd.notna(pre) and pre > 0 else 0.0
        thr = lim * 100 - 0.6  # 容忍价格四舍五入
        return {"limit_up": bool(one_line and pct >= thr), "limit_down": bool(one_line and pct <= -thr)}

    def _buy_cost(self, notional: float) -> float:
        return self.market.commission(notional)

    def _sell_cost(self, notional: float) -> float:
        return self.market.commission(notional) + notional * self.market.stamp_tax_sell

    # --------------------------------------------------------------------- run
    def run(
        self,
        predictions: pd.DataFrame,
        raw: Dict[str, pd.DataFrame],
        adj_close: pd.DataFrame,
        calendar: pd.DatetimeIndex,
    ) -> BacktestResult:
        """predictions: index=(date, symbol) 含 'pred'；raw: 不复权宽表字典；adj_close: 前复权收盘宽表。"""
        cal = pd.DatetimeIndex(calendar)
        signal_dates = pd.DatetimeIndex(sorted(predictions.index.get_level_values("date").unique()))
        signal_dates = signal_dates[signal_dates.isin(cal)]
        # 每 rebalance_every 个信号日调仓一次
        rebal_signals = signal_dates[:: self.rebalance_every]
        pos = {d: i for i, d in enumerate(cal)}
        # 执行日 = 信号日的下一交易日
        exec_map: Dict[pd.Timestamp, pd.Timestamp] = {}
        for s in rebal_signals:
            i = pos[s]
            if i + 1 < len(cal):
                exec_map[cal[i + 1]] = s
        if not exec_map:
            raise RuntimeError("没有可执行的调仓日")
        start_exec = min(exec_map)
        sim_days = cal[cal >= start_exec]

        cash = self.initial_cash
        positions: Dict[str, Position] = {}
        trades: List[dict] = []
        rebal_rows: List[dict] = []
        daily_rows: List[dict] = []
        holding_rows: List[dict] = []
        prev_adj: Dict[str, float] = {}

        raw_open, raw_close = raw["open"], raw["close"]

        for day in sim_days:
            # 1) 开盘前：隔夜估值（用当日开盘相对昨日的变化近似，简化为先按前收盘估值，成交在开盘）
            # 这里将持仓从昨日收盘价过渡到今日开盘价：用前复权开盘/前复权前收盘比例。由调用方提供 adj_open。
            traded_notional = 0.0
            if day in exec_map:
                sig = exec_map[day]
                # 隔夜跳空：持仓市值按 adj_open/adj_prev_close 调整
                for sym, p in positions.items():
                    ao = self._adj_open.at[day, sym] if sym in self._adj_open.columns else np.nan
                    pc = prev_adj.get(sym, np.nan)
                    if pd.notna(ao) and pd.notna(pc) and pc > 0:
                        p.value *= ao / pc
                cash, traded_notional, n_trades = self._rebalance(
                    day, sig, predictions, positions, cash, raw, trades)
                equity_open = cash + sum(p.value for p in positions.values())
                rebal_rows.append({
                    "exec_date": day, "signal_date": sig,
                    "turnover": traded_notional / equity_open if equity_open > 0 else 0.0,
                    "n_trades": n_trades,
                    "n_holdings": len(positions),
                    "equity_open": equity_open,
                })

            # 2) 收盘盯市：持仓市值按前复权收盘相对参考价变化
            for sym, p in positions.items():
                ac = adj_close.at[day, sym] if sym in adj_close.columns else np.nan
                if day in exec_map:
                    ref = self._adj_open.at[day, sym]
                else:
                    ref = prev_adj.get(sym, np.nan)
                if pd.notna(ac) and pd.notna(ref) and ref > 0:
                    p.value *= ac / ref
                if pd.notna(ac):
                    prev_adj[sym] = ac
            equity = cash + sum(p.value for p in positions.values())
            daily_rows.append({
                "date": day, "equity": equity, "cash": cash,
                "n_holdings": len(positions),
                "market_value": equity - cash,
            })
            for sym, p in positions.items():
                holding_rows.append({"date": day, "symbol": sym, "shares": p.shares,
                                     "value": p.value, "weight": p.value / equity if equity > 0 else 0.0})

        daily = pd.DataFrame(daily_rows).set_index("date")
        daily["nav"] = daily["equity"] / self.initial_cash
        daily["ret"] = daily["nav"].pct_change(fill_method=None)
        daily.iloc[0, daily.columns.get_loc("ret")] = daily["nav"].iloc[0] - 1.0
        return BacktestResult(
            daily=daily,
            trades=pd.DataFrame(trades),
            rebalances=pd.DataFrame(rebal_rows).set_index("exec_date") if rebal_rows else pd.DataFrame(),
            holdings=pd.DataFrame(holding_rows),
        )

    def set_adj_open(self, adj_open: pd.DataFrame) -> None:
        self._adj_open = adj_open

    # --------------------------------------------------------------- rebalance
    def _rebalance(self, day, sig, predictions, positions, cash, raw, trades):
        m = self.market
        scores = predictions.xs(sig, level="date")["pred"].dropna().sort_values(ascending=False)
        targets = list(scores.index[: self.top_k])
        n_trades = 0
        traded = 0.0

        def raw_row(sym):
            row = {k: (raw[k].at[day, sym] if sym in raw[k].columns and day in raw[k].index else np.nan)
                   for k in raw}
            return pd.Series(row)

        def tradable(sym) -> bool:
            r = raw_row(sym)
            if pd.isna(r.get("open")) or r.get("open", 0) <= 0:
                return False
            if "trade_status" in r and pd.notna(r["trade_status"]) and int(r["trade_status"]) == 0:
                return False
            return True

        # --- 卖出：不在目标中的持仓
        for sym in list(positions):
            if sym in targets:
                continue
            p = positions[sym]
            if not tradable(sym):
                continue
            r = raw_row(sym)
            if self._limit_flags(sym, r)["limit_down"]:
                continue
            if m.settlement_days >= 1 and p.last_buy_date == day:
                continue  # T+1
            px = float(r["open"]) * (1.0 - m.slippage)
            notional = p.shares * px
            cost = self._sell_cost(notional)
            cash += notional - cost
            traded += notional
            n_trades += 1
            trades.append({"date": day, "symbol": sym, "side": "SELL", "price": px, "shares": p.shares,
                           "notional": notional, "commission": m.commission(notional),
                           "stamp_tax": notional * m.stamp_tax_sell, "cost": cost})
            del positions[sym]
            self._prev_adj_drop(sym)

        # --- 目标权重（等权，受单票上限约束）
        equity_open = cash + sum(p.value for p in positions.values())
        if not targets:
            return cash, traded, n_trades
        w = min(1.0 / len(targets), self.max_weight) * (1.0 - self.cash_buffer)
        target_value = equity_open * w

        # --- 先减持超配的目标持仓（释放现金）
        for sym in targets:
            if sym not in positions or not tradable(sym):
                continue
            p = positions[sym]
            r = raw_row(sym)
            excess = p.value - target_value
            if excess <= target_value * 0.1:
                continue
            if self._limit_flags(sym, r)["limit_down"]:
                continue
            if m.settlement_days >= 1 and p.last_buy_date == day:
                continue
            px = float(r["open"]) * (1.0 - m.slippage)
            qty = m.round_lot(excess / px)
            qty = min(qty, p.shares)
            if qty <= 0:
                continue
            notional = qty * px
            cost = self._sell_cost(notional)
            cash += notional - cost
            traded += notional
            n_trades += 1
            frac = qty / p.shares
            p.shares -= qty
            p.value *= (1.0 - frac)
            trades.append({"date": day, "symbol": sym, "side": "SELL", "price": px, "shares": qty,
                           "notional": notional, "commission": m.commission(notional),
                           "stamp_tax": notional * m.stamp_tax_sell, "cost": cost})

        # --- 买入
        for sym in targets:
            if not tradable(sym):
                continue
            r = raw_row(sym)
            if self._limit_flags(sym, r)["limit_up"]:
                continue
            p = positions.get(sym)
            held_val = p.value if p is not None else 0.0
            need = target_value - held_val
            if need <= target_value * 0.1:
                continue
            px = float(r["open"]) * (1.0 + m.slippage)
            budget = min(need, cash)
            qty = m.round_lot(budget / px)
            # 确保现金足以支付佣金
            while qty > 0 and qty * px + m.commission(qty * px) > cash:
                step = m.lot_size if (m.lot_size and not m.allow_fractional) else qty * 0.01
                qty -= step
            if qty <= 0:
                continue
            notional = qty * px
            cost = m.commission(notional)
            cash -= notional + cost
            traded += notional
            n_trades += 1
            if p is None:
                p = Position()
                positions[sym] = p
            p.shares += qty
            # 新买入部分以成交金额（不含费用）计入市值，费用直接从现金扣除
            p.value += notional
            p.last_buy_date = day
            trades.append({"date": day, "symbol": sym, "side": "BUY", "price": px, "shares": qty,
                           "notional": notional, "commission": cost, "stamp_tax": 0.0, "cost": cost})
        return cash, traded, n_trades

    def _prev_adj_drop(self, sym):
        pass
