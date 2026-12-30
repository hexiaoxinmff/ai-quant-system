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


def make_labels(open_panel: pd.DataFrame, horizon: int, excess: bool = True,
                universe_mask: Optional[pd.DataFrame] = None) -> pd.Series:
    fwd = forward_open_return(open_panel, horizon)
    if universe_mask is not None:
        aligned = universe_mask.reindex(index=fwd.index, columns=fwd.columns).fillna(False).astype(bool)
        fwd = fwd.where(aligned)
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


def ic_available_positions(decision_pos: int, horizon: int, min_pos: int = 0) -> List[int]:
    """t 日可用于动态融合权重的样本外 IC 信号日：标签须已实现，即 s <= t - H - 1。"""
    last = decision_pos - horizon - 1
    if last < min_pos:
        return []
    return list(range(min_pos, last + 1))


def cross_sectional_standardize(values: pd.Series, method: str = "zscore") -> pd.Series:
    """对单日截面预测做量纲对齐：Z-Score 或百分位排名。"""
    s = values.astype(float)
    if method == "rank":
        return s.rank(pct=True, method="average")
    mu, sd = s.mean(), s.std()
    if np.isfinite(sd) and sd > 0:
        return (s - mu) / sd
    return s * 0.0


def normalize_ensemble_weights(weight_ridge: float, weight_lgb: float) -> Tuple[float, float]:
    wr = float(weight_ridge)
    wl = float(weight_lgb)
    if not np.isfinite(wr):
        wr = 0.0
    if not np.isfinite(wl):
        wl = 0.0
    wr = max(wr, 0.0)
    wl = max(wl, 0.0)
    total = wr + wl
    if total <= 0:
        return 0.5, 0.5
    return wr / total, wl / total


def ic_ensemble_weights(rank_ic_ridge: pd.Series, rank_ic_lgb: pd.Series,
                        min_days: int = 20) -> Tuple[float, float]:
    """用已实现的样本外 Rank IC 均值构造非负权重；样本不足时回退等权。"""
    r = rank_ic_ridge.dropna()
    l = rank_ic_lgb.dropna()
    n = min(len(r), len(l))
    if n < min_days:
        return 0.5, 0.5
    return normalize_ensemble_weights(max(float(r.mean()), 0.0), max(float(l.mean()), 0.0))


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
    predictions: pd.DataFrame          # index=(date, symbol), 含 pred / pred_lgb / pred_ridge / label
    ic_series: pd.DataFrame            # index=date, 含 ensemble / lgb / ridge 的 IC 与 Rank IC
    feature_importance: pd.Series
    retrain_log: pd.DataFrame
    model_name: str
    summary: Dict[str, float] = field(default_factory=dict)
    ensemble_weights: pd.DataFrame = field(default_factory=pd.DataFrame)


class WalkForwardPredictor:
    def __init__(self, horizon: int = 5, train_window: int = 360, retrain_every: int = 5,
                 min_train_days: int = 120, use_ridge_baseline: bool = True, seed: int = 42,
                 rank_label: bool = True, ensemble_mode: str = "equal",
                 weight_ridge: float = 0.5, weight_lgb: float = 0.5,
                 cs_norm: str = "zscore", min_ic_days: int = 20):
        self.horizon = horizon
        self.train_window = train_window
        self.retrain_every = retrain_every
        self.min_train_days = min_train_days
        self.use_ridge_baseline = use_ridge_baseline
        self.seed = seed
        # 训练目标改为当日截面百分位排名（0~1），对极端收益更稳健；评估 IC 仍使用原始超额收益
        self.rank_label = rank_label
        mode = (ensemble_mode or "equal").lower()
        if mode not in ("equal", "ic", "manual"):
            raise ValueError("ensemble_mode 仅支持 equal / ic / manual")
        if cs_norm not in ("zscore", "rank"):
            raise ValueError("cs_norm 仅支持 zscore / rank")
        self.ensemble_mode = mode
        self.weight_ridge = float(weight_ridge)
        self.weight_lgb = float(weight_lgb)
        self.cs_norm = cs_norm
        self.min_ic_days = int(min_ic_days)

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
        preds, logs, importances, weight_rows = [], [], [], []
        tree_name = "LightGBM" if HAS_LIGHTGBM else "HistGradientBoosting"
        model_name = f"Ensemble(Ridge+{tree_name})"
        realized_rank_ic_ridge: Dict[pd.Timestamp, float] = {}
        realized_rank_ic_lgb: Dict[pd.Timestamp, float] = {}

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
            if X_te.empty or ridge is None:
                continue
            raw_lgb = pd.Series(model.predict(X_te.values), index=X_te.index, name="pred_lgb")
            raw_ridge = pd.Series(ridge.predict(X_te.values), index=X_te.index, name="pred_ridge")
            cs_lgb = cross_sectional_standardize(raw_lgb, self.cs_norm)
            cs_ridge = cross_sectional_standardize(raw_ridge, self.cs_norm)
            wr, wl = self._weights_on_date(d, t, calendar, pos_of, realized_rank_ic_ridge, realized_rank_ic_lgb)
            fused = wr * cs_ridge + wl * cs_lgb
            out = pd.DataFrame({
                "pred": fused,
                "pred_lgb": raw_lgb,
                "pred_ridge": raw_ridge,
                "pred_lgb_cs": cs_lgb,
                "pred_ridge_cs": cs_ridge,
                "weight_ridge": wr,
                "weight_lgb": wl,
            }, index=X_te.index)
            out["label"] = labels.reindex(X_te.index)
            preds.append(out)
            weight_rows.append({"date": d, "weight_ridge": wr, "weight_lgb": wl,
                                "ensemble_mode": self.ensemble_mode})

            # 仅在标签已实现后，才把该日 Rank IC 记入动态权重可用历史
            lab = out["label"]
            if lab.notna().sum() >= 5:
                realized_rank_ic_ridge[d] = float(raw_ridge.corr(lab, method="spearman"))
                realized_rank_ic_lgb[d] = float(raw_lgb.corr(lab, method="spearman"))

        if not preds:
            raise RuntimeError("没有产生任何样本外预测，请检查数据长度与训练窗口设置。")
        predictions = pd.concat(preds).sort_index()
        if verbose:
            print(f"  [model] {model_name} 样本外预测 {predictions.index.get_level_values('date').nunique()} 个交易日，"
                  f"重训 {len(logs)} 次，融合模式 {self.ensemble_mode}")

        ic = self._ic_series(predictions)
        importance = (pd.concat(importances, axis=1).mean(axis=1) if importances
                      else pd.Series(dtype=float))
        if len(importance):
            importance = (importance / importance.sum()).sort_values(ascending=False)
            importance.name = "importance"
        weights = pd.DataFrame(weight_rows).set_index("date").sort_index() if weight_rows else pd.DataFrame()
        result = WalkForwardResult(predictions, ic, importance, pd.DataFrame(logs), model_name,
                                   ensemble_weights=weights)
        result.summary = summarize_ic(ic)
        return result

    def _weights_on_date(self, decision_date, decision_pos: int, calendar: pd.DatetimeIndex,
                         pos_of: Dict, ridge_ic: Dict, lgb_ic: Dict) -> Tuple[float, float]:
        if self.ensemble_mode == "manual":
            return normalize_ensemble_weights(self.weight_ridge, self.weight_lgb)
        if self.ensemble_mode == "equal":
            return 0.5, 0.5
        usable = []
        for s_date in ridge_ic:
            if s_date not in pos_of:
                continue
            s_pos = pos_of[s_date]
            # 动态权重只能使用标签已实现的历史 Rank IC，禁止用到当日或尚未实现的未来 IC
            if label_realization_position(s_pos, self.horizon) <= decision_pos:
                usable.append(s_date)
        if not usable:
            return 0.5, 0.5
        r = pd.Series({d: ridge_ic[d] for d in usable})
        l = pd.Series({d: lgb_ic[d] for d in usable})
        return ic_ensemble_weights(r, l, min_days=self.min_ic_days)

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
            if "pred_lgb" in g:
                row["ic_lgb"] = g["pred_lgb"].corr(g["label"])
                row["rank_ic_lgb"] = g["pred_lgb"].corr(g["label"], method="spearman")
            if "pred_ridge" in g:
                row["rank_ic_ridge"] = g["pred_ridge"].corr(g["label"], method="spearman")
                row["ic_ridge"] = g["pred_ridge"].corr(g["label"])
            rows.append(row)
        return pd.DataFrame(rows).set_index("date").sort_index()


def _ic_block(ic: pd.DataFrame, ic_col: str, rank_col: str, prefix: str = "") -> Dict[str, float]:
    def _stats(s: pd.Series) -> Tuple[float, float, float]:
        s = s.dropna()
        mean, std = float(s.mean()), float(s.std())
        return mean, std, (mean / std if std > 0 else float("nan"))

    ic_mean, ic_std, icir = _stats(ic[ic_col])
    ric_mean, ric_std, ricir = _stats(ic[rank_col])
    key = (prefix + "_") if prefix else ""
    return {
        f"{key}ic_mean": ic_mean, f"{key}ic_std": ic_std, f"{key}icir": icir,
        f"{key}rank_ic_mean": ric_mean, f"{key}rank_ic_std": ric_std, f"{key}rank_icir": ricir,
        f"{key}rank_ic_positive_ratio": float((ic[rank_col] > 0).mean()),
        f"{key}n_ic_days": int(ic[rank_col].notna().sum()),
    }


def summarize_ic(ic: pd.DataFrame) -> Dict[str, float]:
    out = _ic_block(ic, "ic", "rank_ic")
    if "rank_ic_lgb" in ic:
        out.update(_ic_block(ic, "ic_lgb", "rank_ic_lgb", prefix="lgb"))
    if "rank_ic_ridge" in ic:
        ridge = _ic_block(ic, "ic_ridge", "rank_ic_ridge", prefix="ridge")
        out.update(ridge)
        # 兼容第一阶段字段名
        out["ridge_ic_mean"] = ridge["ridge_ic_mean"]
        out["ridge_rank_ic_mean"] = ridge["ridge_rank_ic_mean"]
        out["ridge_rank_icir"] = ridge["ridge_rank_icir"]
    return out
