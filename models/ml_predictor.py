"""严格无未来函数的滚动窗口（Walk-Forward）机器学习因子预测。

时间对齐约定（交易日索引）：
- 特征 X_s：s 日收盘后由截至 s 日的行情计算；
- 信号在 s 日收盘后产生，于 s+1 日开盘成交；
- 标签 y_s = open_{s+1+H} / open_{s+1} - 1，即从成交开盘价持有 H 个交易日到下一次调仓成交开盘价的收益，
  再减去当日截面均值得到超额收益；
- 标签 y_s 在第 s+1+H 日开盘时才完全实现。因此在 t 日收盘做决策时，只能使用满足
  s + 1 + H <= t，即 s <= t - H - 1 的样本训练（严格早于 t - H）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except Exception:  # noqa: BLE001
    HAS_LIGHTGBM = False
    from sklearn.ensemble import HistGradientBoostingRegressor

from sklearn.linear_model import Ridge


def forward_open_return(open_panel: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """y_s = open_{s+1+H} / open_{s+1} - 1（宽表，index=信号日 s）。"""
    entry = open_panel.shift(-1)
    exit_ = open_panel.shift(-(1 + horizon))
    return exit_ / entry - 1.0


def make_labels(open_panel: pd.DataFrame, horizon: int, excess: bool = True) -> pd.Series:
    fwd = forward_open_return(open_panel, horizon)
    if excess:
        fwd = fwd.sub(fwd.mean(axis=1), axis=0)
    lab = fwd.stack(future_stack=True)
    lab.index.names = ["date", "symbol"]
    lab.name = "label"
    return lab


def label_realization_position(signal_pos: int, horizon: int) -> int:
    """标签 y_s 完全实现的交易日位置：s + 1 + H。"""
    return signal_pos + 1 + horizon


def training_positions(decision_pos: int, horizon: int, train_window: int, min_pos: int = 0) -> List[int]:
    """t 日决策可用的训练信号日位置：s <= t - H - 1，并限制在滚动窗口内。"""
    last = decision_pos - horizon - 1
    first = max(min_pos, last - train_window + 1)
    if last < first:
        return []
    return list(range(first, last + 1))


def _make_main_model(seed: int = 42):
    if HAS_LIGHTGBM:
        # 截面样本少、噪声大，采用较浅的树与较大的叶节点样本数以抑制过拟合
        return LGBMRegressor(
            n_estimators=150,
            learning_rate=0.03,
            num_leaves=7,
            max_depth=3,
            min_child_samples=300,
            subsample=0.7,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_alpha=0.1,
            reg_lambda=10.0,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=60,
        l2_regularization=1.0, random_state=seed,
    )


@dataclass
class WalkForwardResult:
    predictions: pd.DataFrame          # index=(date, symbol), columns=[pred, pred_ridge, label]
    ic_series: pd.DataFrame            # index=date, columns=[ic, rank_ic, rank_ic_ridge]
    feature_importance: pd.Series
    retrain_log: pd.DataFrame
    model_name: str
    summary: Dict[str, float] = field(default_factory=dict)


class WalkForwardPredictor:
    def __init__(self, horizon: int = 5, train_window: int = 360, retrain_every: int = 5,
                 min_train_days: int = 120, use_ridge_baseline: bool = True, seed: int = 42,
                 rank_label: bool = True):
        self.horizon = horizon
        self.train_window = train_window
        self.retrain_every = retrain_every
        self.min_train_days = min_train_days
        self.use_ridge_baseline = use_ridge_baseline
        self.seed = seed
        # 训练目标改为当日截面百分位排名（0~1），对极端收益更稳健；评估 IC 仍使用原始超额收益
        self.rank_label = rank_label

    def run(self, features: pd.DataFrame, labels: pd.Series, calendar: pd.DatetimeIndex,
            predict_dates: Optional[pd.DatetimeIndex] = None, verbose: bool = True) -> WalkForwardResult:
        calendar = pd.DatetimeIndex(calendar)
        pos_of = {d: i for i, d in enumerate(calendar)}
        feat_dates = features.index.get_level_values("date")
        train_labels = labels
        if self.rank_label:
            train_labels = labels.groupby(level="date").rank(pct=True)
        first_feat_pos = pos_of[feat_dates.min()]

        if predict_dates is None:
            predict_dates = pd.DatetimeIndex(sorted(set(feat_dates)))
        predict_dates = pd.DatetimeIndex([d for d in predict_dates if d in pos_of])

        model = None
        ridge = None
        last_train_at = None
        preds, logs, importances = [], [], []
        model_name = "LightGBM" if HAS_LIGHTGBM else "HistGradientBoosting"

        for d in predict_dates:
            t = pos_of[d]
            train_pos = training_positions(t, self.horizon, self.train_window, first_feat_pos)
            if len(train_pos) < self.min_train_days:
                continue
            need_retrain = model is None or (t - last_train_at) >= self.retrain_every
            if need_retrain:
                train_dates = calendar[train_pos]
                X_tr = features.loc[features.index.get_level_values("date").isin(train_dates)]
                y_tr = train_labels.reindex(X_tr.index)
                mask = y_tr.notna() & X_tr.notna().all(axis=1)
                X_tr, y_tr = X_tr[mask], y_tr[mask]
                if len(X_tr) < 200:
                    continue
                model = _make_main_model(self.seed)
                model.fit(X_tr.values, y_tr.values)
                if self.use_ridge_baseline:
                    ridge = Ridge(alpha=10.0).fit(X_tr.values, y_tr.values)
                last_train_at = t
                imp = getattr(model, "feature_importances_", None)
                if imp is not None:
                    importances.append(pd.Series(np.asarray(imp, dtype=float), index=features.columns))
                # 安全断言：训练集中最晚样本的标签实现日不得晚于决策日 t
                latest_s = train_pos[-1]
                assert label_realization_position(latest_s, self.horizon) <= t, "标签泄露：训练样本标签尚未实现"
                logs.append({
                    "decision_date": d,
                    "train_start": calendar[train_pos[0]],
                    "train_end_signal": calendar[latest_s],
                    "train_label_realized_by": calendar[label_realization_position(latest_s, self.horizon)],
                    "n_samples": int(len(X_tr)),
                })

            X_te = features.xs(d, level="date", drop_level=False)
            X_te = X_te[X_te.notna().all(axis=1)]
            if X_te.empty:
                continue
            out = pd.DataFrame({"pred": model.predict(X_te.values)}, index=X_te.index)
            if ridge is not None:
                out["pred_ridge"] = ridge.predict(X_te.values)
            out["label"] = labels.reindex(X_te.index)
            preds.append(out)

        if not preds:
            raise RuntimeError("没有产生任何样本外预测，请检查数据长度与训练窗口设置。")
        predictions = pd.concat(preds).sort_index()
        if verbose:
            print(f"  [model] {model_name} 样本外预测 {predictions.index.get_level_values('date').nunique()} 个交易日，"
                  f"重训 {len(logs)} 次")

        ic = self._ic_series(predictions)
        importance = (pd.concat(importances, axis=1).mean(axis=1) if importances
                      else pd.Series(dtype=float))
        if len(importance):
            importance = (importance / importance.sum()).sort_values(ascending=False)
            importance.name = "importance"
        result = WalkForwardResult(predictions, ic, importance, pd.DataFrame(logs), model_name)
        result.summary = summarize_ic(ic)
        return result

    @staticmethod
    def _ic_series(predictions: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for d, g in predictions.dropna(subset=["label"]).groupby(level="date"):
            if len(g) < 5:
                continue
            row = {
                "date": d,
                "ic": g["pred"].corr(g["label"]),
                "rank_ic": g["pred"].corr(g["label"], method="spearman"),
            }
            if "pred_ridge" in g:
                row["rank_ic_ridge"] = g["pred_ridge"].corr(g["label"], method="spearman")
                row["ic_ridge"] = g["pred_ridge"].corr(g["label"])
            rows.append(row)
        return pd.DataFrame(rows).set_index("date").sort_index()


def summarize_ic(ic: pd.DataFrame) -> Dict[str, float]:
    def _stats(s: pd.Series) -> Tuple[float, float, float]:
        s = s.dropna()
        mean, std = float(s.mean()), float(s.std())
        return mean, std, (mean / std if std > 0 else float("nan"))

    ic_mean, ic_std, icir = _stats(ic["ic"])
    ric_mean, ric_std, ricir = _stats(ic["rank_ic"])
    out = {
        "ic_mean": ic_mean, "ic_std": ic_std, "icir": icir,
        "rank_ic_mean": ric_mean, "rank_ic_std": ric_std, "rank_icir": ricir,
        "rank_ic_positive_ratio": float((ic["rank_ic"] > 0).mean()),
        "n_ic_days": int(ic["rank_ic"].notna().sum()),
    }
    if "rank_ic_ridge" in ic:
        m, _, r = _stats(ic["rank_ic_ridge"])
        out["ridge_ic_mean"] = float(ic["ic_ridge"].mean())
        out["ridge_rank_ic_mean"] = m
        out["ridge_rank_icir"] = r
    return out
