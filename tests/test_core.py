"""核心逻辑单元测试：无未来函数、A 股交易规则、接口可扩展性。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backtest.engine import BacktestEngine, Position  # noqa: E402
from config.markets import ASHARE_CONFIG, CRYPTO_CONFIG, MarketConfig, get_market_config  # noqa: E402
from data.ashare_provider import AShareDataProvider  # noqa: E402
from data.base import OHLCV_COLUMNS, BaseDataProvider, normalize_ohlcv  # noqa: E402
from data.crypto_provider import CryptoDataProvider  # noqa: E402
from evaluation.metrics import performance_stats, summarize_backtest  # noqa: E402
from factors.alpha_factors import compute_factors, cross_sectional_preprocess, stack_factors  # noqa: E402
from models.ml_predictor import (  # noqa: E402
    forward_open_return,
    label_realization_position,
    make_labels,
    training_positions,
)


def _synthetic_panels(n_days=160, n_syms=12, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    syms = [f"{i:06d}" for i in range(1, n_syms + 1)]
    rets = rng.normal(0, 0.02, size=(n_days, n_syms))
    close = pd.DataFrame(20 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=syms)
    open_ = close.shift(1).fillna(close.iloc[0]) * (1 + rng.normal(0, 0.003, size=close.shape))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, size=close.shape))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, size=close.shape))
    volume = pd.DataFrame(rng.uniform(1e6, 5e6, size=close.shape), index=dates, columns=syms)
    return {
        "open": open_, "high": high, "low": low, "close": close,
        "volume": volume, "amount": volume * close,
        "turn": pd.DataFrame(rng.uniform(0.2, 3.0, size=close.shape), index=dates, columns=syms),
    }


# ------------------------------------------------------------------ 无未来函数
def test_factors_do_not_use_future_data():
    panels = _synthetic_panels()
    base = compute_factors(panels)
    cut = 100
    perturbed = {k: v.copy() for k, v in panels.items()}
    for k in perturbed:
        perturbed[k].iloc[cut + 1:] = perturbed[k].iloc[cut + 1:] * 3.0 + 7.0
    changed = compute_factors(perturbed)
    for name in base:
        pd.testing.assert_frame_equal(base[name].iloc[: cut + 1], changed[name].iloc[: cut + 1],
                                      check_exact=False, rtol=1e-12, obj=name)


def test_cross_sectional_preprocess_is_per_day():
    panels = _synthetic_panels()
    feats = stack_factors(compute_factors(panels))
    base = cross_sectional_preprocess(feats)
    cut_date = feats.index.get_level_values("date").unique()[100]
    pert = feats.copy()
    future = pert.index.get_level_values("date") > cut_date
    pert.loc[future] = pert.loc[future] * 5 + 1
    changed = cross_sectional_preprocess(pert)
    past = base.index.get_level_values("date") <= cut_date
    pd.testing.assert_frame_equal(base[past], changed[past])
    # 每日截面均值约为 0、标准差约为 1
    day = base.xs(cut_date, level="date")
    assert np.allclose(day.mean().values, 0.0, atol=1e-9)


def test_label_alignment_open_to_open():
    panels = _synthetic_panels()
    op = panels["open"]
    H = 5
    fwd = forward_open_return(op, H)
    t = 30
    expected = op.iloc[t + 1 + H] / op.iloc[t + 1] - 1
    np.testing.assert_allclose(fwd.iloc[t].values, expected.values)
    # 标签不依赖 t 日及以前的价格：改动 t 日开盘价不影响 y_t
    op2 = op.copy()
    op2.iloc[t] *= 1.5
    fwd2 = forward_open_return(op2, H)
    np.testing.assert_allclose(fwd.iloc[t].values, fwd2.iloc[t].values)
    # 末端 H+1 天标签不可得
    assert fwd.iloc[-(H + 1):].isna().all().all()


def test_excess_label_cross_sectional_mean_zero():
    panels = _synthetic_panels()
    lab = make_labels(panels["open"], 5, excess=True).dropna()
    means = lab.groupby(level="date").mean()
    assert np.allclose(means.values, 0.0, atol=1e-12)


def test_training_window_excludes_unrealized_labels():
    H = 20
    for t in range(50, 400, 7):
        pos = training_positions(t, H, train_window=360)
        assert pos, "应有可用训练样本"
        latest = max(pos)
        # 最晚训练样本的标签在 s+1+H 实现，必须不晚于决策日 t
        assert label_realization_position(latest, H) <= t
        # 规格：训练样本严格早于 t - H
        assert latest < t - H
        assert latest == t - H - 1
        # 若再多用一天样本，其标签在 t 日收盘时尚未实现 -> 泄露
        assert label_realization_position(latest + 1, H) > t


# ------------------------------------------------------------------ A 股规则
def test_lot_rounding_ashare_and_crypto():
    assert ASHARE_CONFIG.round_lot(1234) == 1200
    assert ASHARE_CONFIG.round_lot(99.9) == 0
    assert ASHARE_CONFIG.round_lot(100) == 100
    assert ASHARE_CONFIG.round_lot(-5) == 0
    assert CRYPTO_CONFIG.round_lot(0.123456) == pytest.approx(0.123456)


def test_commission_and_stamp_tax():
    # 小额交易触发最低 5 元佣金
    assert ASHARE_CONFIG.commission(1000) == pytest.approx(5.0)
    # 大额按 0.03%
    assert ASHARE_CONFIG.commission(100_000) == pytest.approx(30.0)
    engine = BacktestEngine(ASHARE_CONFIG)
    # 卖出成本 = 佣金 + 0.05% 印花税
    assert engine._sell_cost(100_000) == pytest.approx(30.0 + 50.0)
    assert engine._sell_cost(1000) == pytest.approx(5.0 + 0.5)
    # 买入不收印花税
    assert engine._buy_cost(100_000) == pytest.approx(30.0)


def test_price_limit_rules():
    assert ASHARE_CONFIG.limit_for("600519") == pytest.approx(0.10)
    assert ASHARE_CONFIG.limit_for("300750") == pytest.approx(0.20)
    assert ASHARE_CONFIG.limit_for("688981") == pytest.approx(0.20)
    assert ASHARE_CONFIG.limit_for("600000", is_st=True) == pytest.approx(0.05)
    assert CRYPTO_CONFIG.limit_for("BTC/USDT") is None
    engine = BacktestEngine(ASHARE_CONFIG)
    one_up = pd.Series({"open": 11.0, "high": 11.0, "low": 11.0, "close": 11.0,
                        "preclose": 10.0, "pct_chg": 10.0, "is_st": 0})
    assert engine._limit_flags("600000", one_up) == {"limit_up": True, "limit_down": False}
    one_down = pd.Series({"open": 9.0, "high": 9.0, "low": 9.0, "close": 9.0,
                          "preclose": 10.0, "pct_chg": -10.0, "is_st": 0})
    assert engine._limit_flags("600000", one_down)["limit_down"]
    # 开盘未涨停：即使收盘涨停、盘中打开，开盘仍可买
    opened = pd.Series({"open": 10.5, "high": 11.0, "low": 10.2, "close": 11.0,
                        "preclose": 10.0, "pct_chg": 10.0, "is_st": 0})
    assert not engine._limit_flags("600000", opened)["limit_up"]
    # 创业板 10% 不算涨停
    chinext = pd.Series({"open": 11.0, "high": 11.0, "low": 11.0, "close": 11.0,
                         "preclose": 10.0, "pct_chg": 10.0, "is_st": 0})
    assert not engine._limit_flags("300750", chinext)["limit_up"]


def _run_small_backtest(market: MarketConfig, limit_up_symbol=None):
    """构造 4 只股票、若干交易日的确定性行情，验证成交规则。"""
    dates = pd.bdate_range("2024-01-02", periods=8)
    syms = ["600001", "600002", "600003", "600004"]
    raw = {}
    for f, v in {"open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "preclose": 10.0}.items():
        raw[f] = pd.DataFrame(v, index=dates, columns=syms)
    raw["pct_chg"] = pd.DataFrame(0.0, index=dates, columns=syms)
    raw["trade_status"] = pd.DataFrame(1, index=dates, columns=syms)
    raw["is_st"] = pd.DataFrame(0, index=dates, columns=syms)
    if limit_up_symbol is not None:
        d = dates[1]  # 第一个执行日
        for f in ("open", "high", "low", "close"):
            raw[f].at[d, limit_up_symbol] = 11.0
        raw["pct_chg"].at[d, limit_up_symbol] = 10.0
    adj_close = raw["close"].copy()
    adj_open = raw["open"].copy()
    # 信号：每日都有预测，分数固定排序
    idx = pd.MultiIndex.from_product([dates, syms], names=["date", "symbol"])
    preds = pd.DataFrame({"pred": [4.0, 3.0, 2.0, 1.0] * len(dates)}, index=idx)
    engine = BacktestEngine(market, top_k=2, rebalance_every=2, initial_cash=100_000, max_weight=0.6)
    engine.set_adj_open(adj_open)
    return engine.run(preds, raw, adj_close, dates), dates


def test_backtest_lot_size_costs_and_t_plus_1():
    res, dates = _run_small_backtest(ASHARE_CONFIG)
    buys = res.trades[res.trades.side == "BUY"]
    assert len(buys) > 0
    assert (buys.shares % 100 == 0).all(), "A 股买入必须为 100 股整数倍"
    # 成交价包含滑点
    assert np.allclose(buys.price, 10.0 * 1.001)
    # 买入佣金
    for _, r in buys.iterrows():
        assert r.commission == pytest.approx(max(r.notional * 0.0003, 5.0))
    sells = res.trades[res.trades.side == "SELL"]
    for _, r in sells.iterrows():
        assert r.stamp_tax == pytest.approx(r.notional * 0.0005)
        assert r.price == pytest.approx(10.0 * 0.999)
    # T+1：任何卖出的成交日都晚于该股票最近一次买入日
    for _, s in sells.iterrows():
        prior_buys = buys[(buys.symbol == s.symbol) & (buys.date <= s.date)]
        assert (prior_buys.date < s.date).all()
    # 现金不为负，净值无 NaN
    assert (res.daily.cash >= -1e-6).all()
    assert not res.daily.nav.isna().any()


def test_limit_up_one_line_blocks_buy():
    res, dates = _run_small_backtest(ASHARE_CONFIG, limit_up_symbol="600001")
    first_exec = dates[1]
    day_trades = res.trades[res.trades.date == first_exec]
    assert "600001" not in set(day_trades.symbol), "开盘涨停不可买入"
    assert "600002" in set(day_trades.symbol)


def test_t_plus_1_blocks_same_day_sell():
    engine = BacktestEngine(ASHARE_CONFIG, top_k=1, rebalance_every=1, initial_cash=100_000, max_weight=1.0)
    dates = pd.bdate_range("2024-01-02", periods=3)
    syms = ["600001", "600002"]
    raw = {f: pd.DataFrame(v, index=dates, columns=syms)
           for f, v in {"open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "pct_chg": 0.0,
                        "trade_status": 1, "is_st": 0}.items()}
    positions = {"600001": Position(shares=1000, value=10_000, last_buy_date=dates[1])}
    # 信号让 600002 成为 Top1，600001 应被卖出，但当日买入受 T+1 限制
    idx = pd.MultiIndex.from_product([dates, syms], names=["date", "symbol"])
    preds = pd.DataFrame({"pred": [0.0, 1.0] * len(dates)}, index=idx)
    trades = []
    engine._rebalance(dates[1], dates[1], preds, positions, 50_000.0, raw, trades)
    assert "600001" in positions, "T+1：当日买入的股票当日不可卖出"
    # 次日可以卖出
    positions["600001"].last_buy_date = dates[1]
    engine._rebalance(dates[2], dates[2], preds, positions, 50_000.0, raw, trades)
    assert "600001" not in positions

    # T+0 市场（加密货币模板）当日买入可当日卖出
    engine0 = BacktestEngine(CRYPTO_CONFIG, top_k=1, rebalance_every=1, initial_cash=100_000, max_weight=1.0)
    positions0 = {"600001": Position(shares=1000, value=10_000, last_buy_date=dates[1])}
    engine0._rebalance(dates[1], dates[1], preds, positions0, 50_000.0, raw, [])
    assert "600001" not in positions0


# ------------------------------------------------------------------ 接口扩展性
def test_market_config_extensible():
    assert ASHARE_CONFIG.settlement_days == 1
    assert CRYPTO_CONFIG.settlement_days == 0
    assert CRYPTO_CONFIG.trading_24x7 and CRYPTO_CONFIG.allow_short and CRYPTO_CONFIG.allow_fractional
    assert get_market_config("crypto") is CRYPTO_CONFIG
    custom = MarketConfig(name="hk", settlement_days=0, lot_size=500)
    assert custom.round_lot(1234) == 1000
    with pytest.raises(KeyError):
        get_market_config("unknown")


def test_data_provider_interface_extensible(tmp_path):
    with pytest.raises(TypeError):
        BaseDataProvider()

    class DummyProvider(BaseDataProvider):
        market = "dummy"

        def get_daily_bars(self, symbols, start, end, use_cache=True):
            df = pd.DataFrame({
                "date": ["2024-01-03", "2024-01-02"],
                "symbol": ["AAA", "AAA"],
                "open": ["1", "2"], "high": [1.5, 2.5], "low": [0.5, 1.5], "close": [1.2, 2.2],
                "volume": [100, 200], "amount": [120, 440],
            })
            return normalize_ohlcv(df)

        def get_benchmark(self, symbol, start, end, use_cache=True):
            return self.get_daily_bars([symbol], start, end)

    dp = DummyProvider()
    out = dp.get_daily_bars(["AAA"], "2024-01-01", "2024-01-31")
    assert list(out.columns[: len(OHLCV_COLUMNS)]) == OHLCV_COLUMNS
    assert out["date"].is_monotonic_increasing
    assert pd.api.types.is_numeric_dtype(out["open"])
    panel = BaseDataProvider.to_panel(out, "close")
    assert list(panel.columns) == ["AAA"]

    assert issubclass(AShareDataProvider, BaseDataProvider)
    assert issubclass(CryptoDataProvider, BaseDataProvider)
    crypto = CryptoDataProvider(tmp_path)
    with pytest.raises(NotImplementedError):
        crypto.get_daily_bars(["BTC/USDT"], "2024-01-01", "2024-02-01")


def test_normalize_ohlcv_rejects_missing_columns():
    with pytest.raises(ValueError):
        normalize_ohlcv(pd.DataFrame({"date": ["2024-01-01"], "symbol": ["x"]}))


# ------------------------------------------------------------------ 审计回归
def _one_stock_panels(dates, opens, closes, precloses, highs=None, lows=None, pct=None):
    sym = "600001"
    idx = pd.DatetimeIndex(dates)
    raw = {
        "open": pd.DataFrame({sym: opens}, index=idx),
        "close": pd.DataFrame({sym: closes}, index=idx),
        "preclose": pd.DataFrame({sym: precloses}, index=idx),
        "high": pd.DataFrame({sym: highs if highs is not None else np.maximum(opens, closes)}, index=idx),
        "low": pd.DataFrame({sym: lows if lows is not None else np.minimum(opens, closes)}, index=idx),
        "pct_chg": pd.DataFrame({sym: pct if pct is not None else (np.asarray(closes) / np.asarray(precloses) - 1) * 100},
                                index=idx),
        "trade_status": pd.DataFrame({sym: 1}, index=idx),
        "is_st": pd.DataFrame({sym: 0}, index=idx),
    }
    adj_close = raw["close"].copy()
    adj_open = raw["open"].copy()
    preds = pd.DataFrame(
        {"pred": 1.0},
        index=pd.MultiIndex.from_product([idx, [sym]], names=["date", "symbol"]),
    )
    return raw, adj_close, adj_open, preds, idx, sym


def _run_one_stock(dates, opens, closes, precloses, **kwargs):
    raw, adj_close, adj_open, preds, idx, sym = _one_stock_panels(
        dates, opens, closes, precloses, **kwargs)
    engine = BacktestEngine(ASHARE_CONFIG, top_k=1, rebalance_every=1, initial_cash=100_000, max_weight=1.0)
    engine.set_adj_open(adj_open)
    return engine.run(preds, raw, adj_close, idx), idx, sym


def test_buy_slippage_symmetry_reduces_nav_when_price_unchanged():
    dates = pd.bdate_range("2024-01-02", periods=3)
    opens = [10.0, 10.0, 10.0]
    closes = [10.0, 10.0, 10.0]
    precloses = [10.0, 10.0, 10.0]
    res, idx, _ = _run_one_stock(dates, opens, closes, precloses)
    buys = res.trades[res.trades.side == "BUY"]
    assert len(buys) == 1
    qty = float(buys.iloc[0].shares)
    slipped_notional = float(buys.iloc[0].notional)
    commission = float(buys.iloc[0].commission)
    slip_cost = qty * 10.0 * ASHARE_CONFIG.slippage
    assert slipped_notional == pytest.approx(qty * 10.0 * (1.0 + ASHARE_CONFIG.slippage))
    nav = float(res.daily["nav"].iloc[0])
    expected_nav = 1.0 - (slip_cost + commission) / 100_000.0
    commission_only_nav = 1.0 - commission / 100_000.0
    assert nav == pytest.approx(expected_nav, rel=0, abs=1e-12)
    assert nav < commission_only_nav - 1e-12
    # 持仓市值按不含滑点开盘价记账
    assert float(res.daily["market_value"].iloc[0]) == pytest.approx(qty * 10.0)


def test_buy_day_mark_to_market_excludes_overnight_gap():
    dates = pd.bdate_range("2024-01-02", periods=3)
    # 信号日收盘 10，执行日高开到 10.8（未触及 10% 涨停），收盘 11.34（开盘到收盘 +5%）
    opens = [10.0, 10.8, 11.34]
    closes = [10.0, 11.34, 11.34]
    precloses = [10.0, 10.0, 11.34]
    res, idx, _ = _run_one_stock(dates, opens, closes, precloses)
    buys = res.trades[res.trades.side == "BUY"]
    qty = float(buys.iloc[0].shares)
    commission = float(buys.iloc[0].commission)
    slip_cost = qty * 10.8 * ASHARE_CONFIG.slippage
    cash_left = 100_000.0 - qty * 10.8 * (1.0 + ASHARE_CONFIG.slippage) - commission
    # 收盘市值只反映 open->close：11.34/10.8，而不是 preclose->close：11.34/10.0
    expected_mv = qty * 10.8 * (11.34 / 10.8)
    leaked_mv = qty * 10.8 * (11.34 / 10.0)
    assert float(res.daily["market_value"].iloc[0]) == pytest.approx(expected_mv)
    assert float(res.daily["market_value"].iloc[0]) != pytest.approx(leaked_mv)
    expected_equity = cash_left + expected_mv
    assert float(res.daily["equity"].iloc[0]) == pytest.approx(expected_equity)
    # 当日盈亏不含 10 -> 10.8 的隔夜跳空
    overnight_gap_pnl = qty * (10.8 - 10.0)
    realized = float(res.daily["equity"].iloc[0]) - 100_000.0
    honest = expected_mv - qty * 10.8 - slip_cost - commission
    assert realized == pytest.approx(honest)
    assert realized < overnight_gap_pnl


def test_open_limit_ignores_intraday_and_close_fields():
    engine = BacktestEngine(ASHARE_CONFIG)
    base = pd.Series({"open": 10.4, "high": 10.6, "low": 10.2, "close": 10.5,
                      "preclose": 10.0, "pct_chg": 5.0, "is_st": 0})
    tampered = base.copy()
    tampered["high"] = 11.0
    tampered["low"] = 11.0
    tampered["close"] = 11.0
    tampered["pct_chg"] = 10.0
    assert engine._limit_flags("600000", base) == engine._limit_flags("600000", tampered)
    assert not engine._limit_flags("600000", tampered)["limit_up"]

    open_limit = pd.Series({"open": 11.0, "high": 11.2, "low": 10.7, "close": 10.8,
                            "preclose": 10.0, "pct_chg": 8.0, "is_st": 0})
    fake_not_limit_close = open_limit.copy()
    fake_not_limit_close["high"] = 10.9
    fake_not_limit_close["low"] = 10.1
    fake_not_limit_close["close"] = 10.2
    fake_not_limit_close["pct_chg"] = 2.0
    assert engine._limit_flags("600000", open_limit)["limit_up"]
    assert engine._limit_flags("600000", fake_not_limit_close)["limit_up"]

    dates = pd.bdate_range("2024-01-02", periods=3)
    raw, adj_close, adj_open, preds, idx, sym = _one_stock_panels(
        dates, [10.0, 10.4, 10.5], [10.0, 10.5, 10.5], [10.0, 10.0, 10.5])
    engine_bt = BacktestEngine(ASHARE_CONFIG, top_k=1, rebalance_every=1, initial_cash=100_000, max_weight=1.0)
    engine_bt.set_adj_open(adj_open)
    base_res = engine_bt.run(preds, raw, adj_close, idx)
    raw2 = {k: v.copy() for k, v in raw.items()}
    d = dates[1]
    raw2["high"].at[d, sym] = 11.0
    raw2["low"].at[d, sym] = 11.0
    raw2["close"].at[d, sym] = 11.0
    raw2["pct_chg"].at[d, sym] = 10.0
    tampered_res = engine_bt.run(preds, raw2, adj_close, idx)
    assert set(base_res.trades.symbol) == set(tampered_res.trades.symbol)
    assert len(base_res.trades) == len(tampered_res.trades)
    assert base_res.trades.iloc[0].side == "BUY"


def test_first_day_pnl_included_against_initial_nav():
    dates = pd.bdate_range("2024-01-02", periods=4)
    opens = [10.0, 10.0, 10.0, 10.0]
    closes = [10.0, 10.0, 10.0, 10.0]
    precloses = [10.0, 10.0, 10.0, 10.0]
    res, idx, _ = _run_one_stock(dates, opens, closes, precloses)
    nav = res.daily["nav"]
    stats = performance_stats(nav)
    assert stats["total_return"] == pytest.approx(float(nav.iloc[-1] / 1.0 - 1.0))
    assert stats["total_return"] < 0.0
    assert stats["n_days"] == len(nav)
    # 漏算首日时 total = last/first - 1，价格不变时会接近 0，必须严格更小
    leaked_total = float(nav.iloc[-1] / nav.iloc[0] - 1.0) if len(nav) > 1 else 0.0
    assert stats["total_return"] < leaked_total - 1e-12 or (
        len(nav) == 1 and stats["total_return"] == pytest.approx(float(nav.iloc[0] - 1.0))
    )
    assert stats["max_drawdown"] == pytest.approx(min(0.0, float(nav.min() / 1.0 - 1.0)))
    # 单日净值也必须以 1.0 为基准
    one = pd.Series([0.991], index=dates[:1])
    one_stats = performance_stats(one)
    assert one_stats["total_return"] == pytest.approx(-0.009)
    assert one_stats["max_drawdown"] == pytest.approx(-0.009)
    assert one_stats["n_days"] == 1

    bench = pd.Series([100.0, 101.0, 102.0, 103.0], index=dates)
    summary = summarize_backtest(res.daily, bench, res.rebalances)
    assert summary["comparison"]["benchmark_anchor"] == "previous_close"
    # 回测从 dates[1] 开始，基准锚定 dates[0] 收盘 100
    assert float(summary["_bench_nav"].iloc[0]) == pytest.approx(101.0 / 100.0)
