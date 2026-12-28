"""图表与报告导出。图表标签使用英文，避免缺少中文字体导致乱码。"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluation.metrics import drawdown_series  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def plot_equity_curve(nav: pd.Series, bench_nav: pd.Series, out_path: Path,
                      bench_name: str = "CSI 300", title_suffix: str = "",
                      extra_navs: Optional[Dict[str, pd.Series]] = None,
                      holdout_start: Optional[str] = None) -> Path:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(nav.index, nav.values, label="Ensemble (Ridge + LightGBM)", color="#1f4e79", lw=1.8)
    palette = {"Ridge": "#4f81bd", "LightGBM": "#9bbb59", "HistGradientBoosting": "#9bbb59",
               "CSI 300 Price (000300)": "#c0504d"}
    if extra_navs:
        for name, series in extra_navs.items():
            ax1.plot(series.index, series.values, label=name, color=palette.get(name, "#7f7f7f"),
                     lw=1.2, alpha=0.9)
    ax1.plot(bench_nav.index, bench_nav.values, label="Benchmark: " + bench_name, color="#c0504d", lw=1.4, alpha=0.9)
    ax1.axhline(1.0, color="grey", lw=0.8, ls="--")
    if holdout_start:
        hs = pd.Timestamp(holdout_start)
        ax1.axvline(hs, color="#444444", lw=1.1, ls="--", label="Hold-out Start")
        ax2.axvline(hs, color="#444444", lw=1.1, ls="--")
    ax1.set_ylabel("Net Asset Value (start = 1.0)")
    ax1.set_title("Walk-Forward Ensemble vs " + bench_name + title_suffix)
    ax1.legend(loc="upper left", frameon=False)

    dd_s = drawdown_series(nav)
    dd_b = drawdown_series(bench_nav)
    ax2.fill_between(dd_s.index, dd_s.values, 0, color="#1f4e79", alpha=0.45, label="Strategy drawdown")
    ax2.plot(dd_b.index, dd_b.values, color="#c0504d", lw=1.0, label="Benchmark drawdown")
    ax2.set_ylabel("Drawdown")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax2.legend(loc="lower left", frameon=False, ncol=2)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_factor_analysis(rank_ic: pd.Series, importance: pd.Series, out_path: Path,
                         horizon: int = 5, model_name: str = "Ensemble", rolling: int = 20,
                         extra_rank_ic: Optional[Dict[str, pd.Series]] = None,
                         holdout_start: Optional[str] = None) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.4, 1]})
    ric = rank_ic.dropna()
    colors = np.where(ric.values >= 0, "#4f81bd", "#c0504d")
    ax1.bar(ric.index, ric.values, color=colors, width=1.0, alpha=0.55, label="Ensemble daily Rank IC (OOS)")
    roll = ric.rolling(rolling, min_periods=max(3, rolling // 2)).mean()
    ax1.plot(roll.index, roll.values, color="#1f1f1f", lw=1.5, label=f"Ensemble {rolling}-day rolling mean")
    overlay_colors = {"Ridge": "#c0504d", "LightGBM": "#9bbb59"}
    if extra_rank_ic:
        for name, series in extra_rank_ic.items():
            s = series.dropna()
            roll_s = s.rolling(rolling, min_periods=max(3, rolling // 2)).mean()
            ax1.plot(roll_s.index, roll_s.values, lw=1.2, alpha=0.9,
                     color=overlay_colors.get(name, "#7f7f7f"), label=f"{name} {rolling}-day mean")
    ax1.axhline(0, color="grey", lw=0.8)
    if holdout_start:
        ax1.axvline(pd.Timestamp(holdout_start), color="#444444", lw=1.1, ls="--", label="Hold-out Start")
    ax1.set_ylabel("Rank IC")
    icir = ric.mean() / ric.std() if ric.std() > 0 else float("nan")
    ax1.set_title(f"Out-of-Sample Rank IC (forward {horizon}-day excess return)\n"
                  f"Ensemble Mean={ric.mean():.4f}, ICIR={icir:.3f}")
    ax1b = ax1.twinx()
    ax1b.plot(ric.index, ric.cumsum().values, color="#9bbb59", lw=1.6, label="Ensemble cumulative Rank IC")
    ax1b.set_ylabel("Cumulative Rank IC")
    ax1b.grid(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=9)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for lab in ax1.get_xticklabels():
        lab.set_rotation(30)
        lab.set_ha("right")

    top = importance.sort_values(ascending=False).head(10)[::-1]
    ax2.barh(top.index, top.values, color="#1f4e79", alpha=0.85)
    ax2.set_xlabel("Normalized importance (avg. over retrains)")
    ax2.set_title(f"{model_name} Top 10 Feature Importance")
    for i, v in enumerate(top.values):
        ax2.text(v, i, f" {v:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _fmt(v, pct=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:.2%}" if pct else f"{v:.3f}"


def _perf_table(summary: Dict, bench_label: str = "基准") -> list:
    s, b, c = summary["strategy"], summary["benchmark"], summary["comparison"]
    return [
        f"| 指标 | 融合策略 | {bench_label} |",
        "| --- | --- | --- |",
        f"| 累计收益率 | {_fmt(s['total_return'], True)} | {_fmt(b['total_return'], True)} |",
        f"| 年化收益率 | {_fmt(s['annual_return'], True)} | {_fmt(b['annual_return'], True)} |",
        f"| 年化波动率 | {_fmt(s['annual_volatility'], True)} | {_fmt(b['annual_volatility'], True)} |",
        f"| 夏普比率 | {_fmt(s['sharpe'])} | {_fmt(b['sharpe'])} |",
        f"| 索提诺比率 | {_fmt(s['sortino'])} | {_fmt(b['sortino'])} |",
        f"| 最大回撤 | {_fmt(s['max_drawdown'], True)} | {_fmt(b['max_drawdown'], True)} |",
        f"| 卡玛比率 | {_fmt(s['calmar'])} | {_fmt(b['calmar'])} |",
        f"| 日胜率 | {_fmt(s['daily_win_rate'], True)} | {_fmt(b['daily_win_rate'], True)} |",
        "",
        f"- 相对基准累计超额（净值比）: {_fmt(c['excess_total_return'], True)}",
        f"- 年化超额收益（差）: {_fmt(c['excess_annual_return'], True)}",
        f"- 基准锚定: {c.get('benchmark_anchor', 'n/a')}",
    ]


def _ic_table(ic_summary: Dict) -> list:
    lines = [
        "| 模型 | IC 均值 | Rank IC 均值 | ICIR | Rank ICIR | Rank IC>0 |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| Ensemble | {_fmt(ic_summary.get('ic_mean'))} | {_fmt(ic_summary.get('rank_ic_mean'))} | "
        f"{_fmt(ic_summary.get('icir'))} | {_fmt(ic_summary.get('rank_icir'))} | "
        f"{_fmt(ic_summary.get('rank_ic_positive_ratio'), True)} |",
    ]
    if "lgb_rank_ic_mean" in ic_summary:
        lines.append(
            f"| LightGBM | {_fmt(ic_summary.get('lgb_ic_mean'))} | {_fmt(ic_summary.get('lgb_rank_ic_mean'))} | "
            f"{_fmt(ic_summary.get('lgb_icir'))} | {_fmt(ic_summary.get('lgb_rank_icir'))} | "
            f"{_fmt(ic_summary.get('lgb_rank_ic_positive_ratio'), True)} |"
        )
    if "ridge_rank_ic_mean" in ic_summary:
        lines.append(
            f"| Ridge | {_fmt(ic_summary.get('ridge_ic_mean'))} | {_fmt(ic_summary.get('ridge_rank_ic_mean'))} | "
            f"{_fmt(ic_summary.get('ridge_icir'))} | {_fmt(ic_summary.get('ridge_rank_icir'))} | "
            f"{_fmt(ic_summary.get('ridge_rank_ic_positive_ratio'), True)} |"
        )
    return lines


def write_markdown_report(path: Path, meta: Dict, summary: Dict, ic_summary: Dict, importance: pd.Series,
                          model_performance: Optional[Dict[str, Dict]] = None,
                          price_benchmark: Optional[Dict] = None,
                          period_results: Optional[Dict] = None,
                          price_period_results: Optional[Dict] = None) -> Path:
    s, b, c = summary["strategy"], summary["benchmark"], summary["comparison"]
    lines = ["# AI 量化交易系统原型 —— 回测报告", "", "## 运行配置", ""]
    for k, v in meta.items():
        lines.append(f"- {k}: {v}")
    bench_label = "基准"
    lines += ["", "## 绩效对比", ""]
    lines += _perf_table(summary, bench_label)
    if price_benchmark:
        pb = price_benchmark.get("benchmark", price_benchmark)
        lines += [
            "",
            "### 口径对照：沪深300价格指数 000300（不含分红）",
            "",
            "策略盯市近似含分红，主基准若为 H00300 全收益则口径一致。下列价格指数仅作对照，不与策略混称为同一口径。",
            "",
            "| 指标 | 000300 价格指数 |",
            "| --- | --- |",
            f"| 累计收益率 | {_fmt(pb.get('total_return'), True)} |",
            f"| 年化收益率 | {_fmt(pb.get('annual_return'), True)} |",
            f"| 最大回撤 | {_fmt(pb.get('max_drawdown'), True)} |",
            f"| 夏普比率 | {_fmt(pb.get('sharpe'))} |",
        ]
    lines += [
        "",
        f"- 调仓周期胜率: {_fmt(s.get('rebalance_win_rate'), True)}（共 {s.get('n_rebalance_periods')} 个周期）",
        f"- 调仓周期跑赢基准比例: {_fmt(s.get('rebalance_excess_win_rate'), True)}",
        f"- 平均单次调仓换手率（买卖成交额/权益）: {_fmt(s.get('avg_turnover'), True)}",
        f"- 年化换手率: {_fmt(s.get('annual_turnover'))}",
    ]
    if model_performance:
        lines += ["", "## 单模型与融合模型回测对比", "",
                  "| 模型 | 累计收益率 | 年化收益率 | 夏普比率 | 最大回撤 |",
                  "| --- | --- | --- | --- | --- |"]
        for name, perf in model_performance.items():
            st = perf.get("strategy", perf)
            lines.append(
                f"| {name} | {_fmt(st.get('total_return'), True)} | {_fmt(st.get('annual_return'), True)} | "
                f"{_fmt(st.get('sharpe'))} | {_fmt(st.get('max_drawdown'), True)} |"
            )
        lines.append(
            f"| CSI 300 | {_fmt(b['total_return'], True)} | {_fmt(b['annual_return'], True)} | "
            f"{_fmt(b['sharpe'])} | {_fmt(b['max_drawdown'], True)} |"
        )
    if period_results:
        for key, title in (("dev", "Dev 开发验证期"), ("holdout", "Hold-out 封存样本外")):
            block = period_results.get(key)
            if not block:
                continue
            lines += ["", f"## {title}（{block.get('start')} ~ {block.get('end')}）", ""]
            lines += _perf_table(block["performance"], bench_label)
            if price_period_results and key in price_period_results:
                pb = price_period_results[key]["performance"]["benchmark"]
                lines += [
                    "",
                    f"### {title} 口径对照：000300 价格指数",
                    "",
                    "| 指标 | 000300 价格指数 |",
                    "| --- | --- |",
                    f"| 累计收益率 | {_fmt(pb.get('total_return'), True)} |",
                    f"| 年化收益率 | {_fmt(pb.get('annual_return'), True)} |",
                    f"| 最大回撤 | {_fmt(pb.get('max_drawdown'), True)} |",
                    f"| 夏普比率 | {_fmt(pb.get('sharpe'))} |",
                ]
            lines += ["", f"### {title} IC / Rank IC", ""]
            lines += _ic_table(block.get("ic") or {})
    lines += ["", "## 样本外预测能力", ""]
    lines += _ic_table(ic_summary)
    lines += ["", "## Top 10 特征重要性", "", "| 因子 | 重要性 |", "| --- | --- |"]
    for k, v in importance.sort_values(ascending=False).head(10).items():
        lines.append(f"| {k} | {v:.4f} |")
    lines += ["", "图表：reports/equity_curve.png、reports/factor_analysis.png", ""]
    path = Path(path)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
