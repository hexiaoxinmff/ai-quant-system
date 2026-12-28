"""升级能力测试：扩展股票池、行业中性化、Ridge+LightGBM 融合。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.ashare_provider import AShareDataProvider, default_symbols  # noqa: E402
from data.universe import (  # noqa: E402
    OTHER_INDUSTRY,
    expanded_symbols,
    legacy_symbols,
    normalize_industry,
    select_universe,
    static_industry_map,
)
from factors.alpha_factors import (  # noqa: E402
    compute_factors,
    cross_sectional_preprocess,
    industry_neutralize,
    stack_factors,
)
from models.ml_predictor import (  # noqa: E402
    WalkForwardPredictor,
    cross_sectional_standardize,
    ic_available_positions,
    ic_ensemble_weights,
    label_realization_position,
    make_labels,
    normalize_ensemble_weights,
)


def _synthetic_panels(n_days=180, n_syms=24, seed=1):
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


def _industry_map_for(symbols, n_small=1):
    mapping = {}
    for i, s in enumerate(symbols):
        if i < n_small:
            mapping[s] = "SoloIndustry"
        elif i < n_small + 8:
            mapping[s] = "Bank"
        else:
            mapping[s] = "Tech"
    return mapping


# ------------------------------------------------------------------ 股票池 / 行业
def test_universe_lists_and_size_selection():
    legacy = legacy_symbols()
    expanded = expanded_symbols()
    assert default_symbols() == legacy
    assert len(legacy) == 41
    assert 100 <= len(expanded) <= 150
    assert set(legacy).issubset(set(expanded))
    picked = select_universe(expanded, size=120, preferred=legacy)
    assert len(picked) == 120
    assert picked[:41] == legacy
    # preferred 不得引入 symbols 之外的代码
    mixed = select_universe(["000001", "000002"], size=10, preferred=["600519", "000001"])
    assert mixed == ["000001", "000002"]


def test_industry_normalize_and_static_fallback():
    assert normalize_industry("") == OTHER_INDUSTRY
    assert normalize_industry(None) == OTHER_INDUSTRY
    assert normalize_industry("  ") == OTHER_INDUSTRY
    assert normalize_industry("J66货币金融服务") == "J66货币金融服务"
    mapping = static_industry_map(["600519", "999999", "sh.600036"])
    assert mapping["600519"] != OTHER_INDUSTRY
    assert mapping["999999"] == OTHER_INDUSTRY
    assert mapping["600036"] != OTHER_INDUSTRY


def test_hs300_and_industry_cache_without_network(tmp_path):
    provider = AShareDataProvider(tmp_path, verbose=False)
    hs = pd.DataFrame({"symbol": ["600519", "000001", "300750"], "code": ["sh.600519", "sz.000001", "sz.300750"]})
    hs.to_parquet(tmp_path / "ashare_hs300.parquet", index=False)
    loaded = provider.get_hs300_symbols(use_cache=True)
    assert loaded == ["600519", "000001", "300750"]

    ind = pd.DataFrame({
        "symbol": ["600519", "000001", "300750"],
        "industry": ["C15酒、饮料和精制茶制造业", "", None],
    })
    ind.to_parquet(tmp_path / "ashare_industry.parquet", index=False)
    series = provider.get_industry_map(["600519", "000001", "300750", "123456"], use_cache=True)
    assert series["600519"] == "C15酒、饮料和精制茶制造业"
    # 缓存中的空行业会回退静态表；静态表也没有的代码归 Other
    assert series["123456"] == OTHER_INDUSTRY
    resolved = provider.resolve_universe("hs300", universe_size=2, use_cache=True)
    assert len(resolved) == 2
    assert set(resolved).issubset({"600519", "000001", "300750"})


def test_resolve_universe_legacy_and_expanded(tmp_path):
    provider = AShareDataProvider(tmp_path, verbose=False)
    assert provider.resolve_universe("legacy", universe_size=None) == legacy_symbols()
    exp = provider.resolve_universe("expanded", universe_size=110)
    assert len(exp) == 110
    with pytest.raises(ValueError):
        provider.resolve_universe("unknown")


# ------------------------------------------------------------------ 行业中性化
def test_industry_neutralize_zeros_within_industry_mean():
    idx = pd.Index(["a", "b", "c", "d", "e"], name="symbol")
    values = pd.Series([1.0, 3.0, 10.0, 14.0, 5.0], index=idx)
    industry = pd.Series(["Bank", "Bank", "Tech", "Tech", "Solo"], index=idx)
    out = industry_neutralize(values, industry, min_count=2)
    assert out.loc[["a", "b"]].mean() == pytest.approx(0.0)
    assert out.loc[["c", "d"]].mean() == pytest.approx(0.0)
    # 小样本行业保持原值，不被清零
    assert out.loc["e"] == pytest.approx(5.0)
    assert np.isfinite(out).all()


def test_industry_neutralize_handles_missing_and_nan():
    idx = pd.Index(["a", "b", "c"], name="symbol")
    values = pd.Series([1.0, np.nan, 3.0], index=idx)
    industry = pd.Series(["Bank", "Bank", None], index=idx)
    out = industry_neutralize(values, industry, min_count=2)
    assert np.isnan(out.loc["b"])
    # Bank 有效样本不足 2（只有 a），保持原值
    assert out.loc["a"] == pytest.approx(1.0)
    assert out.loc["c"] == pytest.approx(3.0)


def test_cross_sectional_neutralize_no_future_leak_and_daily_zscore():
    panels = _synthetic_panels()
    feats = stack_factors(compute_factors(panels)).dropna(how="all")
    symbols = feats.index.get_level_values("symbol").unique().tolist()
    industry = _industry_map_for(symbols)
    base = cross_sectional_preprocess(feats, industry=industry, neutralize=True)
    cut_date = feats.index.get_level_values("date").unique()[90]
    pert = feats.copy()
    future = pert.index.get_level_values("date") > cut_date
    pert.loc[future] = pert.loc[future] * 4 + 2
    changed = cross_sectional_preprocess(pert, industry=industry, neutralize=True)
    past = base.index.get_level_values("date") <= cut_date
    pd.testing.assert_frame_equal(base[past], changed[past])
    day = base.xs(cut_date, level="date")
    assert np.allclose(day.mean().values, 0.0, atol=1e-9)
    assert not base.isna().any().any()


def test_preprocess_without_neutralize_matches_legacy_default():
    panels = _synthetic_panels(n_days=80, n_syms=10)
    feats = stack_factors(compute_factors(panels))
    a = cross_sectional_preprocess(feats)
    b = cross_sectional_preprocess(feats, neutralize=False)
    pd.testing.assert_frame_equal(a, b)


# ------------------------------------------------------------------ 融合模型
def test_cross_sectional_standardize_aligns_scales():
    ridge = pd.Series([0.01, 0.00, -0.02, 0.03, 0.01])
    lgb = pd.Series([2.5, -1.0, 0.4, 3.0, -0.2])
    zr = cross_sectional_standardize(ridge, "zscore")
    zl = cross_sectional_standardize(lgb, "zscore")
    assert zr.mean() == pytest.approx(0.0, abs=1e-12)
    assert zl.mean() == pytest.approx(0.0, abs=1e-12)
    assert zr.std() == pytest.approx(1.0, rel=1e-9)
    assert zl.std() == pytest.approx(1.0, rel=1e-9)
    fused_raw = 0.5 * ridge + 0.5 * lgb
    fused_cs = 0.5 * zr + 0.5 * zl
    # 未对齐时 LightGBM 量纲会主导排序；对齐后融合排序不必等于任一原始模型
    assert fused_raw.corr(lgb) > 0.95
    assert fused_cs.corr(zr) < 0.99 or fused_cs.corr(zl) < 0.99
    rr = cross_sectional_standardize(ridge, "rank")
    assert rr.min() > 0 and rr.max() <= 1.0 + 1e-12


def test_ensemble_weight_normalization_and_ic_rule():
    assert normalize_ensemble_weights(0.5, 0.5) == pytest.approx((0.5, 0.5))
    wr, wl = normalize_ensemble_weights(2.0, 6.0)
    assert wr == pytest.approx(0.25) and wl == pytest.approx(0.75)
    assert normalize_ensemble_weights(-1, -2) == (0.5, 0.5)
    ridge_ic = pd.Series([0.10] * 25)
    lgb_ic = pd.Series([0.02] * 25)
    wr, wl = ic_ensemble_weights(ridge_ic, lgb_ic, min_days=20)
    assert wr > wl
    wr2, wl2 = ic_ensemble_weights(ridge_ic.iloc[:5], lgb_ic.iloc[:5], min_days=20)
    assert (wr2, wl2) == (0.5, 0.5)


def test_ic_weight_history_excludes_unrealized_labels():
    H = 20
    for t in range(40, 200, 9):
        pos = ic_available_positions(t, H)
        if not pos:
            continue
        latest = max(pos)
        assert latest == t - H - 1
        assert label_realization_position(latest, H) <= t
        assert label_realization_position(latest + 1, H) > t


def test_walkforward_ensemble_alignment_and_no_leak_weights():
    panels = _synthetic_panels(n_days=200, n_syms=20, seed=7)
    feats = stack_factors(compute_factors(panels))
    close_long = panels["close"].stack(future_stack=True)
    close_long.index.names = ["date", "symbol"]
    feats = feats.loc[close_long.reindex(feats.index).notna()]
    feats = feats[feats.isna().mean(axis=1) <= 0.5]
    symbols = panels["close"].columns.tolist()
    industry = _industry_map_for(symbols, n_small=1)
    features = cross_sectional_preprocess(feats, industry=industry, neutralize=True)
    labels = make_labels(panels["open"], horizon=5, excess=True)
    calendar = panels["close"].index
    predictor = WalkForwardPredictor(
        horizon=5, train_window=60, retrain_every=5, min_train_days=40,
        ensemble_mode="ic", cs_norm="zscore", min_ic_days=8,
    )
    wf = predictor.run(features, labels, calendar, verbose=False)
    pred = wf.predictions
    assert {"pred", "pred_lgb", "pred_ridge", "pred_lgb_cs", "pred_ridge_cs"}.issubset(pred.columns)
    # 截面标准化后每日均值约为 0
    for _, g in pred.groupby(level="date"):
        assert g["pred_ridge_cs"].mean() == pytest.approx(0.0, abs=1e-9)
        assert g["pred_lgb_cs"].std() == pytest.approx(1.0, rel=1e-6) or g["pred_lgb_cs"].std() == pytest.approx(0.0)
        recon = g["weight_ridge"] * g["pred_ridge_cs"] + g["weight_lgb"] * g["pred_lgb_cs"]
        np.testing.assert_allclose(g["pred"].values, recon.values, rtol=1e-10, atol=1e-10)
        assert g["weight_ridge"].iloc[0] + g["weight_lgb"].iloc[0] == pytest.approx(1.0)
    # 动态权重在标签尚未实现的早期应保持等权
    first_dates = wf.ensemble_weights.index[:3]
    assert np.allclose(wf.ensemble_weights.loc[first_dates, "weight_ridge"], 0.5)
    # 训练日志仍然满足标签实现约束
    for _, row in wf.retrain_log.iterrows():
        assert pd.Timestamp(row["train_label_realized_by"]) <= pd.Timestamp(row["decision_date"])
    assert "lgb_rank_ic_mean" in wf.summary
    assert "ridge_rank_ic_mean" in wf.summary
    assert "rank_ic_mean" in wf.summary


def test_manual_ensemble_weights_are_respected():
    panels = _synthetic_panels(n_days=180, n_syms=16, seed=3)
    feats = stack_factors(compute_factors(panels)).dropna()
    features = cross_sectional_preprocess(feats)
    labels = make_labels(panels["open"], 5, excess=True)
    predictor = WalkForwardPredictor(
        horizon=5, train_window=50, retrain_every=5, min_train_days=40,
        ensemble_mode="manual", weight_ridge=0.8, weight_lgb=0.2,
    )
    wf = predictor.run(features, labels, panels["close"].index, verbose=False)
    assert np.allclose(wf.predictions["weight_ridge"], 0.8)
    assert np.allclose(wf.predictions["weight_lgb"], 0.2)
