#!/usr/bin/env python
"""一键运行：数据加载/缓存 -> 因子计算 -> 滚动 ML 训练预测 -> A 股回测 -> 指标与图表导出。

用法：
    python run_prototype.py
    python run_prototype.py --horizon 10 --top-k 8 --refresh
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from backtest.engine import BacktestEngine  # noqa: E402
from config.markets import get_market_config  # noqa: E402
from data.ashare_provider import DEFAULT_UNIVERSE, AShareDataProvider, default_symbols  # noqa: E402
from evaluation.metrics import summarize_backtest  # noqa: E402
from evaluation.report import plot_equity_curve, plot_factor_analysis, write_markdown_report  # noqa: E402
from factors.alpha_factors import compute_factors, cross_sectional_preprocess, stack_factors  # noqa: E402
from models.ml_predictor import WalkForwardPredictor, make_labels  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="AI 量化交易系统原型（A 股 ML 因子预测）")
    p.add_argument("--market", default="ashare", choices=["ashare"])
    p.add_argument("--start", default="2023-01-01")
    p.add_argument("--end", default="2026-12-25")
    p.add_argument("--benchmark", default="000300")
    p.add_argument("--horizon", type=int, default=20, help="预测/持有周期（交易日），同时作为调仓间隔")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--train-window", type=int, default=360, help="滚动训练窗口（交易日）")
    p.add_argument("--min-train-days", type=int, default=120)
    p.add_argument("--max-weight", type=float, default=0.15)
    p.add_argument("--cash", type=float, default=1_000_000.0)
    p.add_argument("--refresh", action="store_true", help="忽略本地缓存重新下载")
    p.add_argument("--raw-label", action="store_true", help="训练时直接回归超额收益，不做截面排名变换")
    return p.parse_args()


def build_panels(df: pd.DataFrame, calendar: pd.DatetimeIndex, fields) -> dict:
    panels = {}
    for f in fields:
        if f in df.columns:
            panels[f] = df.pivot(index="date", columns="symbol", values=f).reindex(calendar)
    return panels


def main():
    args = parse_args()
    t0 = time.time()
    market = get_market_config(args.market)
    cache_dir = ROOT / "data_cache"
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    symbols = default_symbols()

    print(f"[1/5] 加载 A 股日线数据：{len(symbols)} 只股票，{args.start} ~ {args.end}")
    adj_provider = AShareDataProvider(cache_dir, adjust="qfq")
    raw_provider = AShareDataProvider(cache_dir, adjust="none")
    adj = adj_provider.get_daily_bars(symbols, args.start, args.end, use_cache=not args.refresh)
    raw_df = raw_provider.get_daily_bars(symbols, args.start, args.end, use_cache=not args.refresh)
    bench = adj_provider.get_benchmark(args.benchmark, args.start, args.end, use_cache=not args.refresh)
    sources = sorted(adj_provider.sources_used | raw_provider.sources_used)
    print(f"  数据来源: {sources}")

    calendar = pd.DatetimeIndex(sorted(bench["date"].unique()))
    loaded = sorted(adj["symbol"].unique())
    print(f"  实际获得 {len(loaded)} 只股票，{len(adj)} 条日线，交易日 {len(calendar)} 天，"
          f"{calendar[0].date()} ~ {calendar[-1].date()}")

    adj_p = build_panels(adj, calendar, ["open", "high", "low", "close", "volume", "amount", "turn"])
    raw_p = build_panels(raw_df, calendar, ["open", "high", "low", "close", "preclose", "pct_chg",
                                            "trade_status", "is_st"])
    # 成交额/成交量不受复权影响，若前复权数据缺失则用不复权补齐
    for f in ("volume", "amount"):
        if f not in adj_p or adj_p[f].isna().all().all():
            adj_p[f] = build_panels(raw_df, calendar, [f])[f]

    # 因子：价格停牌日缺失时不前向填充价格参与收益计算，rolling 的 min_periods 容忍少量缺失
    print("[2/5] 计算量价因子并做截面预处理（MAD 去极值 + Z-Score）")
    factors = compute_factors(adj_p)
    feat_long = stack_factors(factors)
    # 仅保留当日有交易（有收盘价）的样本
    close_long = adj_p["close"].stack(future_stack=True)
    close_long.index.names = ["date", "symbol"]
    feat_long = feat_long.loc[close_long.reindex(feat_long.index).notna()]
    # 丢弃因子尚未预热完成的早期样本（超过一半因子缺失）
    feat_long = feat_long[feat_long.isna().mean(axis=1) <= 0.5]
    features = cross_sectional_preprocess(feat_long)
    print(f"  因子数 {features.shape[1]}，样本数 {len(features)}")

    print(f"[3/5] 滚动训练（Walk-Forward），预测未来 {args.horizon} 日开盘到开盘的截面超额收益")
    labels = make_labels(adj_p["open"], args.horizon, excess=True)
    predictor = WalkForwardPredictor(horizon=args.horizon, train_window=args.train_window,
                                     retrain_every=args.horizon,
                                     min_train_days=args.min_train_days, rank_label=not args.raw_label)
    wf = predictor.run(features, labels, calendar)
    ic_sum = wf.summary
    print(f"  模型: {wf.model_name} | OOS IC={ic_sum['ic_mean']:.4f} RankIC={ic_sum['rank_ic_mean']:.4f} "
          f"RankICIR={ic_sum['rank_icir']:.3f}")

    print(f"[4/5] A 股组合回测：每 {args.horizon} 个交易日调仓，等权 Top {args.top_k}")
    engine = BacktestEngine(market, top_k=args.top_k, rebalance_every=args.horizon,
                            initial_cash=args.cash, max_weight=args.max_weight)
    engine.set_adj_open(adj_p["open"])
    bt = engine.run(wf.predictions[["pred"]], raw_p, adj_p["close"], calendar)
    bench_close = bench.set_index("date")["close"]
    summary = summarize_backtest(bt.daily, bench_close, bt.rebalances, market.annualization_days)
    bench_nav = summary.pop("_bench_nav")

    print("[5/5] 导出指标、图表与报告")
    plot_equity_curve(bt.daily["nav"], bench_nav, reports / "equity_curve.png", bench_name="CSI 300")
    plot_factor_analysis(wf.ic_series["rank_ic"], wf.feature_importance, reports / "factor_analysis.png",
                         horizon=args.horizon, model_name=wf.model_name)
    meta = {
        "数据源": ", ".join(sources) + "，真实行情缓存于 data_cache/",
        "股票池": f"{len(loaded)} 只（" + "、".join(f"{k}{len(v)}" for k, v in DEFAULT_UNIVERSE.items()) + "）",
        "数据区间": f"{calendar[0].date()} ~ {calendar[-1].date()}",
        "回测区间": f"{bt.daily.index[0].date()} ~ {bt.daily.index[-1].date()}",
        "模型": f"{wf.model_name}，滚动窗口 {args.train_window} 日，每 {args.horizon} 日重训，Ridge 作为线性基线",
        "训练目标": "截面超额收益的当日百分位排名" if not args.raw_label else "截面超额收益",
        "标签": f"open(t+1+{args.horizon}) / open(t+1) - 1 的截面超额收益",
        "组合": f"Top {args.top_k} 等权，单票上限 {args.max_weight:.0%}，初始资金 {args.cash:,.0f}",
        "交易成本": "佣金 0.03%（最低 5 元）双边，卖出印花税 0.05%，滑点 0.1%",
    }
    write_markdown_report(reports / "report.md", meta, summary, ic_sum, wf.feature_importance)

    bt.daily.to_csv(reports / "daily_nav.csv")
    bt.trades.to_csv(reports / "trades.csv", index=False)
    bt.rebalances.to_csv(reports / "rebalances.csv")
    wf.predictions.to_csv(reports / "oos_predictions.csv")
    wf.ic_series.to_csv(reports / "ic_series.csv")
    wf.retrain_log.to_csv(reports / "retrain_log.csv", index=False)
    wf.feature_importance.to_csv(reports / "feature_importance.csv")
    payload = {"meta": meta, "ic": ic_sum, "performance": summary,
               "top_features": wf.feature_importance.head(10).to_dict()}
    (reports / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                                          encoding="utf-8")

    # ---------------- 控制台汇总
    s, b, c = summary["strategy"], summary["benchmark"], summary["comparison"]
    def pct(x):
        return "n/a" if x is None or not np.isfinite(x) else f"{x:.2%}"
    def num(x):
        return "n/a" if x is None or not np.isfinite(x) else f"{x:.3f}"
    print("\n================ 样本外预测能力 ================")
    print(f"模型: {wf.model_name}")
    print(f"IC 均值: {num(ic_sum['ic_mean'])}   ICIR: {num(ic_sum['icir'])}")
    print(f"Rank IC 均值: {num(ic_sum['rank_ic_mean'])}   Rank ICIR: {num(ic_sum['rank_icir'])}   "
          f"Rank IC>0 比例: {pct(ic_sum['rank_ic_positive_ratio'])}")
    if "ridge_rank_ic_mean" in ic_sum:
        print(f"Ridge 基线 Rank IC 均值: {num(ic_sum['ridge_rank_ic_mean'])}   "
              f"Rank ICIR: {num(ic_sum['ridge_rank_icir'])}")
    print("Top 5 重要因子: " + ", ".join(f"{k}({v:.3f})" for k, v in wf.feature_importance.head(5).items()))
    print("\n================ 回测绩效 ================")
    print(f"回测区间: {bt.daily.index[0].date()} ~ {bt.daily.index[-1].date()}  ({s['n_days']} 个交易日)")
    print(f"{'指标':<16}{'策略':>12}{'沪深300':>12}")
    rows = [("累计收益率", "total_return", pct), ("年化收益率", "annual_return", pct),
            ("年化波动率", "annual_volatility", pct), ("夏普比率", "sharpe", num),
            ("索提诺比率", "sortino", num), ("最大回撤", "max_drawdown", pct),
            ("卡玛比率", "calmar", num), ("日胜率", "daily_win_rate", pct)]
    for name, key, f in rows:
        print(f"{name:<16}{f(s[key]):>12}{f(b[key]):>12}")
    print(f"相对基准累计超额: {pct(c['excess_total_return'])}   年化超额: {pct(c['excess_annual_return'])}")
    print(f"调仓周期胜率: {pct(s['rebalance_win_rate'])} ({s['n_rebalance_periods']} 个周期)   "
          f"跑赢基准比例: {pct(s['rebalance_excess_win_rate'])}")
    print(f"平均单次调仓换手率: {pct(s['avg_turnover'])}   年化换手率: {num(s['annual_turnover'])}")
    print(f"成交笔数: {len(bt.trades)}   期末权益: {bt.daily['equity'].iloc[-1]:,.2f}")
    nan_check = bt.daily[["equity", "nav"]].isna().any().any()
    print(f"净值含 NaN: {bool(nan_check)}")
    print(f"输出目录: {reports}")
    print(f"总耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
