#!/usr/bin/env python
"""一键运行：数据加载/缓存 -> 因子计算 -> 滚动 ML 训练预测 -> A 股回测 -> 指标与图表导出。

用法：
    python run_prototype.py
    python run_prototype.py --universe hs300 --universe-size 120
    python run_prototype.py --universe legacy --no-industry-neutralize
    python run_prototype.py --ensemble-mode ic --horizon 10 --top-k 8 --refresh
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
from data.ashare_provider import AShareDataProvider  # noqa: E402
from evaluation.metrics import summarize_backtest  # noqa: E402
from evaluation.report import plot_equity_curve, plot_factor_analysis, write_markdown_report  # noqa: E402
from factors.alpha_factors import compute_factors, cross_sectional_preprocess, stack_factors  # noqa: E402
from models.ml_predictor import WalkForwardPredictor, make_labels  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="AI 量化交易系统原型（A 股 ML 因子预测）")
    p.add_argument("--market", default="ashare", choices=["ashare"])
    p.add_argument("--start", default="2023-01-01")
    p.add_argument("--end", default="2026-12-25")
    p.add_argument("--benchmark", default="H00300",
                   help="主基准：默认 H00300 沪深300全收益；000300 为不含分红的价格指数")
    p.add_argument("--horizon", type=int, default=20, help="预测/持有周期（交易日），同时作为调仓间隔")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--train-window", type=int, default=360, help="滚动训练窗口（交易日）")
    p.add_argument("--min-train-days", type=int, default=120)
    p.add_argument("--max-weight", type=float, default=0.15)
    p.add_argument("--cash", type=float, default=1_000_000.0)
    p.add_argument("--refresh", action="store_true", help="忽略本地缓存重新下载")
    p.add_argument("--raw-label", action="store_true", help="训练时直接回归超额收益，不做截面排名变换")
    p.add_argument("--universe", default="hs300", choices=["legacy", "expanded", "hs300"],
                   help="股票池：legacy=41 只龙头，expanded=约 130 只静态扩展池，hs300=动态沪深300")
    p.add_argument("--universe-size", type=int, default=120,
                   help="股票池截取数量；<=0 表示不截取。legacy 默认仍受该参数限制")
    p.add_argument("--industry-neutralize", dest="industry_neutralize", action="store_true", default=True,
                   help="截面预处理时做行业中性化（默认开启）")
    p.add_argument("--no-industry-neutralize", dest="industry_neutralize", action="store_false",
                   help="关闭行业中性化，便于对比")
    p.add_argument("--ensemble-mode", default="equal", choices=["equal", "ic", "manual"],
                   help="融合权重：equal 等权，ic 按已实现样本外 Rank IC，manual 使用手动权重")
    p.add_argument("--weight-ridge", type=float, default=0.5, help="manual 模式下 Ridge 权重")
    p.add_argument("--weight-lgb", type=float, default=0.5, help="manual 模式下 LightGBM 权重")
    p.add_argument("--cs-norm", default="zscore", choices=["zscore", "rank"],
                   help="融合前对两个模型原始预测做截面标准化的方式")
    p.add_argument("--skip-single-model-backtest", action="store_true",
                   help="只回测融合模型，跳过 Ridge / LightGBM 单模型净值对比")
    return p.parse_args()


def build_panels(df: pd.DataFrame, calendar: pd.DatetimeIndex, fields) -> dict:
    panels = {}
    for f in fields:
        if f in df.columns:
            panels[f] = df.pivot(index="date", columns="symbol", values=f).reindex(calendar)
    return panels


def _run_backtest(market, args, predictions: pd.DataFrame, raw_p, adj_close, adj_open, calendar, bench_close):
    engine = BacktestEngine(market, top_k=args.top_k, rebalance_every=args.horizon,
                            initial_cash=args.cash, max_weight=args.max_weight)
    engine.set_adj_open(adj_open)
    bt = engine.run(predictions[["pred"]], raw_p, adj_close, calendar)
    summary = summarize_backtest(bt.daily, bench_close, bt.rebalances, market.annualization_days)
    bench_nav = summary.pop("_bench_nav")
    return bt, summary, bench_nav


def main():
    args = parse_args()
    t0 = time.time()
    market = get_market_config(args.market)
    cache_dir = ROOT / "data_cache"
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)

    adj_provider = AShareDataProvider(cache_dir, adjust="qfq")
    raw_provider = AShareDataProvider(cache_dir, adjust="none")
    universe_size = None if args.universe_size is None or args.universe_size <= 0 else args.universe_size
    if args.universe == "legacy" and (args.universe_size == 120):
        # 未显式改 size 时，legacy 保持 41 只
        universe_size = None
    symbols = adj_provider.resolve_universe(args.universe, universe_size, use_cache=not args.refresh)
    industry_map = adj_provider.get_industry_map(symbols, use_cache=not args.refresh)

    print(f"[1/5] 加载 A 股日线数据：股票池 {args.universe}，计划 {len(symbols)} 只，{args.start} ~ {args.end}")
    adj = adj_provider.get_daily_bars(symbols, args.start, args.end, use_cache=not args.refresh)
    raw_df = raw_provider.get_daily_bars(symbols, args.start, args.end, use_cache=not args.refresh)
    # 交易日历以 baostock 沪深300价格指数为准，避免中证全收益接口夹带非交易日
    price_bench = adj_provider.get_benchmark("000300", args.start, args.end, use_cache=not args.refresh)
    calendar = pd.DatetimeIndex(sorted(price_bench["date"].unique()))
    bench_code = str(args.benchmark).upper()
    bench_kind = "price"
    bench_note = "沪深300价格指数 000300（不含分红）"
    bench = price_bench
    if bench_code in {"H00300", "000300TR", "CSI300TR"}:
        try:
            tr_bench = adj_provider.get_benchmark("H00300", args.start, args.end, use_cache=not args.refresh)
            tr_bench = tr_bench[tr_bench["date"].isin(calendar)].copy()
            if tr_bench.empty:
                raise RuntimeError("H00300 与交易日历对齐后为空")
            bench = tr_bench
            bench_kind = "total_return"
            bench_note = "沪深300全收益指数 H00300（含分红再投资），与策略前复权盯市口径对齐"
        except Exception as exc:  # noqa: BLE001
            bench = price_bench
            bench_kind = "price_fallback"
            bench_note = (
                "未能稳定拉取 H00300 全收益指数，主基准回退为 000300 价格指数（不含分红）。"
                f"原因: {exc}。策略持仓按前复权盯市，近似含分红，与该价格指数口径不一致。"
            )
            print(f"  [bench] {bench_note}")
    elif bench_code == "000300":
        bench = price_bench
        bench_kind = "price"
        bench_note = (
            "主基准为 000300 价格指数（不含分红）。策略持仓按前复权盯市，近似含分红；"
            "报告同时给出 H00300 全收益对照（若可拉取），避免静默混用口径。"
        )
        try:
            tr_bench = adj_provider.get_benchmark("H00300", args.start, args.end, use_cache=not args.refresh)
            tr_bench = tr_bench[tr_bench["date"].isin(calendar)].copy()
            if not tr_bench.empty:
                bench_note += " H00300 已拉取成功，见对照列。"
        except Exception as exc:  # noqa: BLE001
            bench_note += f" H00300 拉取失败: {exc}"
    else:
        bench = adj_provider.get_benchmark(args.benchmark, args.start, args.end, use_cache=not args.refresh)
        bench_note = f"自定义基准 {args.benchmark}"
    sources = sorted(adj_provider.sources_used | raw_provider.sources_used)
    print(f"  数据来源: {sources}")
    print(f"  主基准: {bench_note}")
    loaded = sorted(adj["symbol"].unique())
    industry_map = industry_map.reindex(loaded).fillna("Other")
    n_other = int((industry_map == "Other").sum())
    print(f"  实际获得 {len(loaded)} 只股票，{len(adj)} 条日线，交易日 {len(calendar)} 天，"
          f"{calendar[0].date()} ~ {calendar[-1].date()}")
    print(f"  行业覆盖 {industry_map.nunique()} 类，Other {n_other} 只")

    adj_p = build_panels(adj, calendar, ["open", "high", "low", "close", "volume", "amount", "turn"])
    raw_p = build_panels(raw_df, calendar, ["open", "high", "low", "close", "preclose", "pct_chg",
                                            "trade_status", "is_st"])
    # 成交额/成交量不受复权影响，若前复权数据缺失则用不复权补齐
    for f in ("volume", "amount"):
        if f not in adj_p or adj_p[f].isna().all().all():
            adj_p[f] = build_panels(raw_df, calendar, [f])[f]

    neu_txt = "MAD 去极值 + 行业中性化 + Z-Score" if args.industry_neutralize else "MAD 去极值 + Z-Score"
    print(f"[2/5] 计算量价因子并做截面预处理（{neu_txt}）")
    factors = compute_factors(adj_p)
    feat_long = stack_factors(factors)
    # 仅保留当日有交易（有收盘价）的样本
    close_long = adj_p["close"].stack(future_stack=True)
    close_long.index.names = ["date", "symbol"]
    feat_long = feat_long.loc[close_long.reindex(feat_long.index).notna()]
    # 丢弃因子尚未预热完成的早期样本（超过一半因子缺失）
    feat_long = feat_long[feat_long.isna().mean(axis=1) <= 0.5]
    features = cross_sectional_preprocess(
        feat_long, industry=industry_map, neutralize=args.industry_neutralize)
    print(f"  因子数 {features.shape[1]}，样本数 {len(features)}")

    print(f"[3/5] 滚动训练（Walk-Forward），预测未来 {args.horizon} 日开盘到开盘的截面超额收益")
    labels = make_labels(adj_p["open"], args.horizon, excess=True)
    predictor = WalkForwardPredictor(horizon=args.horizon, train_window=args.train_window,
                                     retrain_every=args.horizon,
                                     min_train_days=args.min_train_days, rank_label=not args.raw_label,
                                     ensemble_mode=args.ensemble_mode,
                                     weight_ridge=args.weight_ridge, weight_lgb=args.weight_lgb,
                                     cs_norm=args.cs_norm)
    wf = predictor.run(features, labels, calendar)
    ic_sum = wf.summary
    print(f"  模型: {wf.model_name} | Ensemble OOS IC={ic_sum['ic_mean']:.4f} "
          f"RankIC={ic_sum['rank_ic_mean']:.4f} RankICIR={ic_sum['rank_icir']:.3f}")

    print(f"[4/5] A 股组合回测：每 {args.horizon} 个交易日调仓，等权 Top {args.top_k}")
    bench_close = bench.set_index("date")["close"]
    price_close = price_bench.set_index("date")["close"]
    bt, summary, bench_nav = _run_backtest(
        market, args, wf.predictions, raw_p, adj_p["close"], adj_p["open"], calendar, bench_close)
    price_summary = summarize_backtest(bt.daily, price_close, bt.rebalances, market.annualization_days)
    price_nav = price_summary.pop("_bench_nav")

    extra_navs = {}
    model_performance = {"Ensemble": summary}
    if not args.skip_single_model_backtest:
        for name, col in (("LightGBM", "pred_lgb"), ("Ridge", "pred_ridge")):
            if col not in wf.predictions:
                continue
            single_pred = wf.predictions[[col]].rename(columns={col: "pred"})
            bt_s, sum_s, _ = _run_backtest(
                market, args, single_pred, raw_p, adj_p["close"], adj_p["open"], calendar, bench_close)
            extra_navs[name] = bt_s.daily["nav"]
            model_performance[name] = sum_s
            print(f"  {name} 单模型累计收益 {sum_s['strategy']['total_return']:.2%}")

    print("[5/5] 导出指标、图表与报告")
    plot_name = "CSI 300 Total Return (H00300)" if bench_kind == "total_return" else "CSI 300 Price (000300)"
    extra_navs = dict(extra_navs)
    if bench_kind == "total_return":
        extra_navs["CSI 300 Price (000300)"] = price_nav
    plot_equity_curve(bt.daily["nav"], bench_nav, reports / "equity_curve.png",
                      bench_name=plot_name, extra_navs=extra_navs)
    extra_ric = {}
    if "rank_ic_lgb" in wf.ic_series:
        extra_ric["LightGBM"] = wf.ic_series["rank_ic_lgb"]
    if "rank_ic_ridge" in wf.ic_series:
        extra_ric["Ridge"] = wf.ic_series["rank_ic_ridge"]
    plot_factor_analysis(wf.ic_series["rank_ic"], wf.feature_importance, reports / "factor_analysis.png",
                         horizon=args.horizon, model_name=wf.model_name, extra_rank_ic=extra_ric)
    n_ind = int(industry_map.nunique())
    meta = {
        "数据源": ", ".join(sources) + "，真实行情缓存于 data_cache/",
        "股票池": f"{args.universe} / {len(loaded)} 只（请求 {len(symbols)}，universe_size={args.universe_size}）",
        "行业分类": f"{n_ind} 类，缺失归 Other（{n_other} 只）",
        "行业中性化": "开启" if args.industry_neutralize else "关闭",
        "数据区间": f"{calendar[0].date()} ~ {calendar[-1].date()}",
        "回测区间": f"{bt.daily.index[0].date()} ~ {bt.daily.index[-1].date()}",
        "模型": (f"{wf.model_name}，滚动窗口 {args.train_window} 日，每 {args.horizon} 日重训，"
                 f"融合模式 {args.ensemble_mode}，截面标准化 {args.cs_norm}"),
        "融合权重": (f"Ridge {args.weight_ridge:.2f} / LightGBM {args.weight_lgb:.2f}"
                    if args.ensemble_mode == "manual" else args.ensemble_mode),
        "训练目标": "截面超额收益的当日百分位排名" if not args.raw_label else "截面超额收益",
        "标签": f"open(t+1+{args.horizon}) / open(t+1) - 1 的截面超额收益",
        "组合": f"Top {args.top_k} 等权，单票上限 {args.max_weight:.0%}，初始资金 {args.cash:,.0f}",
        "交易成本": "佣金 0.03%（最低 5 元）双边，卖出印花税 0.05%，滑点 0.1%；买入滑点从净值扣除，不计入持仓市值",
        "基准口径": bench_note,
        "策略分红口径": "持仓按前复权价格相对变化盯市，近似含分红再投资",
        "绩效起算": "总收益/回撤/日度统计均相对初始净值 1.0，含首日建仓成本与盈亏；基准锚定回测首日前一交易日收盘",
    }
    write_markdown_report(reports / "report.md", meta, summary, ic_sum, wf.feature_importance,
                          model_performance=model_performance, price_benchmark=price_summary)

    bt.daily.to_csv(reports / "daily_nav.csv")
    bt.trades.to_csv(reports / "trades.csv", index=False)
    bt.rebalances.to_csv(reports / "rebalances.csv")
    wf.predictions.to_csv(reports / "oos_predictions.csv")
    wf.ic_series.to_csv(reports / "ic_series.csv")
    wf.retrain_log.to_csv(reports / "retrain_log.csv", index=False)
    wf.feature_importance.to_csv(reports / "feature_importance.csv")
    if len(wf.ensemble_weights):
        wf.ensemble_weights.to_csv(reports / "ensemble_weights.csv")
    industry_map.to_csv(reports / "industry_map.csv", header=True)
    payload = {"meta": meta, "ic": ic_sum, "performance": summary,
               "model_performance": {k: v.get("strategy", v) for k, v in model_performance.items()},
               "benchmark_price_index": price_summary["benchmark"],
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
    print(f"{'模型':<12}{'IC':>10}{'RankIC':>10}{'ICIR':>10}{'RankICIR':>10}")
    print(f"{'Ensemble':<12}{num(ic_sum['ic_mean']):>10}{num(ic_sum['rank_ic_mean']):>10}"
          f"{num(ic_sum['icir']):>10}{num(ic_sum['rank_icir']):>10}")
    if "lgb_rank_ic_mean" in ic_sum:
        print(f"{'LightGBM':<12}{num(ic_sum['lgb_ic_mean']):>10}{num(ic_sum['lgb_rank_ic_mean']):>10}"
              f"{num(ic_sum['lgb_icir']):>10}{num(ic_sum['lgb_rank_icir']):>10}")
    if "ridge_rank_ic_mean" in ic_sum:
        print(f"{'Ridge':<12}{num(ic_sum['ridge_ic_mean']):>10}{num(ic_sum['ridge_rank_ic_mean']):>10}"
              f"{num(ic_sum.get('ridge_icir')):>10}{num(ic_sum['ridge_rank_icir']):>10}")
    print("Top 5 重要因子: " + ", ".join(f"{k}({v:.3f})" for k, v in wf.feature_importance.head(5).items()))
    print("\n================ 回测绩效 ================")
    print(f"回测区间: {bt.daily.index[0].date()} ~ {bt.daily.index[-1].date()}  ({s['n_days']} 个交易日)")
    bench_col = "300全收益" if bench_kind == "total_return" else "沪深300"
    print(f"{'指标':<16}{'融合策略':>12}{bench_col:>12}")
    rows = [("累计收益率", "total_return", pct), ("年化收益率", "annual_return", pct),
            ("年化波动率", "annual_volatility", pct), ("夏普比率", "sharpe", num),
            ("索提诺比率", "sortino", num), ("最大回撤", "max_drawdown", pct),
            ("卡玛比率", "calmar", num), ("日胜率", "daily_win_rate", pct)]
    for name, key, f in rows:
        print(f"{name:<16}{f(s[key]):>12}{f(b[key]):>12}")
    print(f"相对基准累计超额: {pct(c['excess_total_return'])}   年化超额: {pct(c['excess_annual_return'])}")
    print(f"基准口径: {bench_note}")
    if bench_kind == "total_return":
        pb = price_summary["benchmark"]
        print(f"对照 000300 价格指数累计收益: {pct(pb['total_return'])}   "
              f"（不含分红，不与策略前复权口径直接混比）")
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
