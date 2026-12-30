"""回测运行入口。

用法：
  .venv/bin/python scripts/run.py insample   # 样本内(2014-2023)：基准参数+敏感性40/80+成本翻倍
  .venv/bin/python scripts/run.py final      # 全区间跑一次，切样本外(2024起)验收，出报告素材
纪律：insample 一律截断到 2023-12-31；final 只许跑一次（有 flag 防重复，--force 需在日志说明）。
"""
import copy
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import load_config, load_panel, metrics, run_backtest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def fmt(m: dict) -> str:
    lines = []
    for k, v in m.items():
        if isinstance(v, float) and abs(v) < 10:
            lines.append(f"  {k}: {v:.2%}" if k not in ("夏普(无风险=0)",) else f"  {k}: {v:.2f}")
        else:
            lines.append(f"  {k}: {v}")
    return "\n".join(lines)


def summarize(label, res, bench):
    m = metrics(res.equity, bench)
    total_commission = sum(t.commission for t in res.trades)
    print(f"[{label}] 成交{len(res.trades)}笔 被规则挡下{len(res.blocked)}次 "
          f"总佣金{total_commission:.0f}元")
    print(fmt(m))
    return m


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "insample"
    source = "em"
    for arg in sys.argv[2:]:
        if arg.startswith("--source="):
            source = arg.split("=", 1)[1]
    if mode == "final" and source != "em" and "--accept-sina-fixed" not in sys.argv:
        print("final 默认只许东财数据；用新浪修复版须加 --accept-sina-fixed 并先在实验日志记录决策。")
        sys.exit(2)
    print(f"数据源: {source}")
    cfg = load_config()
    panel = load_panel(adj_source=source)
    bench = panel["benchmark_close"]
    start = cfg["backtest"]["start_date"]
    in_end = cfg["backtest"]["in_sample_end"]

    if mode == "insample":
        out = {}
        res = run_backtest(panel, cfg, start, in_end)
        out["base60"] = summarize("样本内 基准参数60/60/top2", res, bench)
        res.equity.to_csv(RESULTS / f"equity_insample_base_{source}.csv", header=["equity"])
        pd.DataFrame([vars(t) for t in res.trades]).to_csv(
            RESULTS / f"trades_insample_base_{source}.csv", index=False)
        print("被挡订单样本:", res.blocked[:5])
        for days in (40, 80):
            cfg2 = copy.deepcopy(cfg)
            cfg2["strategy"]["lookback_days"] = days
            cfg2["strategy"]["ma_days"] = days
            r = run_backtest(panel, cfg2, start, in_end)
            out[f"param{days}"] = summarize(f"样本内 敏感性{days}/{days}", r, bench)
        r = run_backtest(panel, cfg, start, in_end, cost_multiplier=2.0)
        out["cost2x"] = summarize("样本内 成本翻倍", r, bench)
        # 买入持有510300作可投资基准对照
        bh = panel["close_adj"]["510300"].loc[start:in_end]
        bh_equity = bh / bh.iloc[0] * cfg["backtest"]["initial_cash"]
        out["buyhold_510300"] = summarize("样本内 买入持有510300(后复权,未扣成本)",
                                          type("R", (), {"equity": bh_equity, "trades": [], "blocked": []})(),
                                          bench)
        (RESULTS / f"insample_metrics_{source}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    elif mode == "final":
        flag = RESULTS / "final_done.flag"
        if flag.exists() and "--force" not in sys.argv:
            print("final 已跑过，拒绝重复（样本外只验一次）。确需重跑请先在实验日志说明并加 --force。")
            sys.exit(2)
        end = str(panel["close_adj"].index.max().date())
        res = run_backtest(panel, cfg, start, end)
        oos_start = cfg["backtest"]["out_of_sample_start"]
        equity_in = res.equity.loc[:in_end]
        equity_oos = res.equity.loc[oos_start:]
        out = {}
        out["full"] = summarize("全区间", res, bench)
        out["in_sample_slice"] = summarize("样本内(全区间运行切片)",
                                           type("R", (), {"equity": equity_in, "trades": [], "blocked": []})(), bench)
        # 样本外单独归一：以样本外首日净值为起点
        oos_norm = equity_oos / equity_oos.iloc[0] * cfg["backtest"]["initial_cash"]
        oos_trades = [t for t in res.trades if t.date >= pd.Timestamp(oos_start)]
        oos_blocked = [b for b in res.blocked if b[0] >= oos_start]
        out["out_of_sample"] = summarize(
            "样本外2024起", type("R", (), {"equity": oos_norm, "trades": oos_trades,
                                           "blocked": oos_blocked})(), bench)
        bh = panel["close_adj"]["510300"].loc[oos_start:end]
        out["oos_buyhold_510300"] = summarize(
            "样本外 买入持有510300", type("R", (), {
                "equity": bh / bh.iloc[0] * cfg["backtest"]["initial_cash"],
                "trades": [], "blocked": []})(), bench)
        res.equity.to_csv(RESULTS / "equity_full.csv", header=["equity"])
        pd.DataFrame([vars(t) for t in res.trades]).to_csv(
            RESULTS / "trades_full.csv", index=False)
        (RESULTS / "final_metrics.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        # QuantStats 报告（全区间 + 样本外），基准用沪深300日收益
        import quantstats as qs
        bench_ret = bench.pct_change().dropna()
        ret_full = res.equity.pct_change().dropna()
        qs.reports.html(ret_full, benchmark=bench_ret.reindex(ret_full.index).fillna(0),
                        output=str(RESULTS / "quantstats_full.html"),
                        title="ETF Rotation Full Period", periods_per_year=252)
        ret_oos = oos_norm.pct_change().dropna()
        qs.reports.html(ret_oos, benchmark=bench_ret.reindex(ret_oos.index).fillna(0),
                        output=str(RESULTS / "quantstats_oos.html"),
                        title="ETF Rotation Out-of-Sample 2024-", periods_per_year=252)
        flag.write_text(f"final run done, end={end}\n", encoding="utf-8")
        print("final 完成，flag 已落。")
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
