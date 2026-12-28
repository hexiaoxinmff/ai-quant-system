"""图表与报告导出。图表标签使用英文，避免缺少中文字体导致乱码。"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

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
                      bench_name: str = "CSI 300", title_suffix: str = "") -> Path:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(nav.index, nav.values, label="ML Factor Strategy (Top-K, walk-forward)", color="#1f4e79", lw=1.8)
    ax1.plot(bench_nav.index, bench_nav.values, label="Benchmark: " + bench_name, color="#c0504d", lw=1.4, alpha=0.9)
    ax1.axhline(1.0, color="grey", lw=0.8, ls="--")
    ax1.set_ylabel("Net Asset Value (start = 1.0)")
    ax1.set_title("Walk-Forward ML Factor Strategy vs " + bench_name + title_suffix)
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
                         horizon: int = 5, model_name: str = "LightGBM", rolling: int = 20) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.4, 1]})
    ric = rank_ic.dropna()
    colors = np.where(ric.values >= 0, "#4f81bd", "#c0504d")
    ax1.bar(ric.index, ric.values, color=colors, width=1.0, alpha=0.7, label="Daily Rank IC (OOS)")
    roll = ric.rolling(rolling, min_periods=max(3, rolling // 2)).mean()
    ax1.plot(roll.index, roll.values, color="#1f1f1f", lw=1.5, label=f"{rolling}-day rolling mean")
    ax1.axhline(0, color="grey", lw=0.8)
    ax1.set_ylabel("Rank IC")
    ax1.set_title(f"Out-of-Sample Rank IC (forward {horizon}-day excess return)\n"
                  f"Mean={ric.mean():.4f}, ICIR={ric.mean() / ric.std():.3f}")
    ax1b = ax1.twinx()
    ax1b.plot(ric.index, ric.cumsum().values, color="#9bbb59", lw=1.6, label="Cumulative Rank IC")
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


def write_markdown_report(path: Path, meta: Dict, summary: Dict, ic_summary: Dict, importance: pd.Series) -> Path:
    s, b, c = summary["strategy"], summary["benchmark"], summary["comparison"]
    lines = ["# AI 量化交易系统原型 —— 回测报告", "", "## 运行配置", ""]
    for k, v in meta.items():
        lines.append(f"- {k}: {v}")
    lines += [
        "",
        "## 绩效对比",
        "",
        "| 指标 | 策略 | 基准 |",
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
        f"- 调仓周期胜率: {_fmt(s.get('rebalance_win_rate'), True)}（共 {s.get('n_rebalance_periods')} 个周期）",
        f"- 调仓周期跑赢基准比例: {_fmt(s.get('rebalance_excess_win_rate'), True)}",
        f"- 平均单次调仓换手率（买卖成交额/权益）: {_fmt(s.get('avg_turnover'), True)}",
        f"- 年化换手率: {_fmt(s.get('annual_turnover'))}",
        "",
        "## 样本外预测能力",
        "",
        f"- IC 均值: {_fmt(ic_summary.get('ic_mean'))}",
        f"- Rank IC 均值: {_fmt(ic_summary.get('rank_ic_mean'))}",
        f"- ICIR: {_fmt(ic_summary.get('icir'))}",
        f"- Rank ICIR: {_fmt(ic_summary.get('rank_icir'))}",
        f"- Rank IC > 0 比例: {_fmt(ic_summary.get('rank_ic_positive_ratio'), True)}",
    ]
    if "ridge_rank_ic_mean" in ic_summary:
        lines.append(f"- Ridge 基线 Rank IC 均值: {_fmt(ic_summary['ridge_rank_ic_mean'])}，"
                     f"Rank ICIR: {_fmt(ic_summary['ridge_rank_icir'])}")
    lines += ["", "## Top 10 特征重要性", "", "| 因子 | 重要性 |", "| --- | --- |"]
    for k, v in importance.sort_values(ascending=False).head(10).items():
        lines.append(f"| {k} | {v:.4f} |")
    lines += ["", "图表：reports/equity_curve.png、reports/factor_analysis.png", ""]
    path = Path(path)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
