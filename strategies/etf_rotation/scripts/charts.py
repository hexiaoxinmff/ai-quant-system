"""画图：策略净值 vs 沪深300、回撤。输入 results/equity_full.csv，输出 results/chart_equity.png"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import load_panel

ROOT = Path(__file__).resolve().parent.parent
equity = pd.read_csv(ROOT / "results" / "equity_full.csv", parse_dates=True,
                     index_col=0)["equity"]
panel = load_panel(adj_source="sina_fixed")
bench = panel["benchmark_close"].reindex(equity.index).ffill()
bench_norm = bench / bench.iloc[0] * equity.iloc[0]
bh = panel["close_adj"]["510300"].reindex(equity.index).ffill()
bh_norm = bh / bh.iloc[0] * equity.iloc[0]

fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                         gridspec_kw={"height_ratios": [3, 1]})
axes[0].plot(equity.index, equity / equity.iloc[0], label="Strategy")
axes[0].plot(bench_norm.index, bench_norm / equity.iloc[0], label="CSI300 index", alpha=0.7)
axes[0].plot(bh_norm.index, bh_norm / equity.iloc[0], label="Buy&Hold 510300", alpha=0.7)
axes[0].axvline(pd.Timestamp("2024-01-01"), color="red", linestyle="--", label="Out-of-sample start")
axes[0].set_ylabel("Net value (start=1)")
axes[0].legend()
axes[0].grid(alpha=0.3)
dd = equity / equity.cummax() - 1
axes[1].fill_between(dd.index, dd, 0, color="crimson", alpha=0.4)
axes[1].set_ylabel("Drawdown")
axes[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(ROOT / "results" / "chart_equity.png", dpi=150)
print("saved results/chart_equity.png")
