"""Point-in-time 沪深 300 成分股：快照日期、掩码与统计。

规则：任意交易日 t 只使用生效日（baostock updateDate）<= t 的最近一期成分股快照，
绝不使用未来名单。历史联合池包含后来被调出甚至退市的股票。
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd


PIT_CACHE_NAME = "ashare_hs300_pit.parquet"


def to_plain_code(symbol: str) -> str:
    return str(symbol).split(".")[-1]


def hs300_snapshot_query_dates(start: str, end: str) -> List[str]:
    """生成 PIT 查询日：覆盖每年 1 月/7 月初与 6 月/12 月调样窗口，并按月补点。

    baostock 成分股约每周一更新；只取半年节点会在两次调样之间漏掉临时调整。
    月初若为空，调用方应向后重试邻近交易日。
    """
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    dates = {start_ts, end_ts}
    for year in range(start_ts.year, end_ts.year + 1):
        for month, day in (
            (1, 4), (1, 15), (1, 31),
            (6, 10), (6, 15), (6, 20),
            (7, 1), (7, 15), (7, 31),
            (12, 10), (12, 15), (12, 20),
        ):
            try:
                ts = pd.Timestamp(year=year, month=month, day=day)
            except ValueError:
                ts = pd.Timestamp(year=year, month=month, day=28)
            if start_ts <= ts <= end_ts:
                dates.add(ts)
        for month in range(1, 13):
            ts = pd.Timestamp(year=year, month=month, day=15)
            if start_ts <= ts <= end_ts:
                dates.add(ts)
    return [d.strftime("%Y-%m-%d") for d in sorted(dates)]


def nearby_query_dates(date: str, max_shift: int = 10) -> List[str]:
    """查询日若落在假期导致空结果，向后尝试邻近日期。"""
    base = pd.Timestamp(date)
    out = [base.strftime("%Y-%m-%d")]
    for i in range(1, max_shift + 1):
        out.append((base + pd.Timedelta(days=i)).strftime("%Y-%m-%d"))
    return out


def normalize_pit_snapshots(df: pd.DataFrame) -> pd.DataFrame:
    """规范 PIT 快照表：snapshot_date / query_date / symbol。"""
    if df is None or df.empty:
        return pd.DataFrame(columns=["snapshot_date", "query_date", "symbol", "code", "code_name"])
    out = df.copy()
    if "snapshot_date" not in out.columns:
        if "updateDate" in out.columns:
            out["snapshot_date"] = out["updateDate"]
        elif "update_date" in out.columns:
            out["snapshot_date"] = out["update_date"]
        else:
            raise ValueError("PIT 快照缺少 snapshot_date / updateDate")
    out["snapshot_date"] = pd.to_datetime(out["snapshot_date"])
    if "query_date" in out.columns:
        out["query_date"] = pd.to_datetime(out["query_date"])
    else:
        out["query_date"] = out["snapshot_date"]
    if "symbol" not in out.columns:
        src = out["code"] if "code" in out.columns else out.iloc[:, 0]
        out["symbol"] = src.map(to_plain_code)
    else:
        out["symbol"] = out["symbol"].map(to_plain_code)
    # 生效日不得晚于查询日，防止把未来名单写进历史快照
    out = out[out["snapshot_date"] <= out["query_date"] + pd.Timedelta(days=0)]
    keep = [c for c in ["snapshot_date", "query_date", "symbol", "code", "code_name"] if c in out.columns]
    out = out[keep].drop_duplicates(["snapshot_date", "symbol"]).sort_values(["snapshot_date", "symbol"])
    return out.reset_index(drop=True)


def snapshot_calendar(snapshots: pd.DataFrame) -> pd.DatetimeIndex:
    snaps = normalize_pit_snapshots(snapshots)
    return pd.DatetimeIndex(sorted(snaps["snapshot_date"].unique()))


def members_on_date(snapshots: pd.DataFrame, date) -> List[str]:
    """返回交易日 t 当时有效的成分股：最近一期 snapshot_date <= t。"""
    snaps = normalize_pit_snapshots(snapshots)
    t = pd.Timestamp(date)
    eligible = snaps[snaps["snapshot_date"] <= t]
    if eligible.empty:
        return []
    last = eligible["snapshot_date"].max()
    members = eligible.loc[eligible["snapshot_date"] == last, "symbol"].astype(str).tolist()
    return sorted(set(members))


def pit_union_symbols(snapshots: pd.DataFrame) -> List[str]:
    snaps = normalize_pit_snapshots(snapshots)
    return sorted(snaps["symbol"].astype(str).unique().tolist())


def build_pit_universe_mask(calendar: Sequence, snapshots: pd.DataFrame,
                            symbols: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """构建宽表掩码：index=date, columns=symbol, 值=是否当日在池。"""
    cal = pd.DatetimeIndex(pd.to_datetime(list(calendar)))
    snaps = normalize_pit_snapshots(snapshots)
    union = list(symbols) if symbols is not None else pit_union_symbols(snaps)
    union = [to_plain_code(s) for s in union]
    mask = pd.DataFrame(False, index=cal, columns=union)
    if snaps.empty or len(cal) == 0:
        return mask
    snap_dates = snapshot_calendar(snaps)
    members_by_snap = {
        d: set(snaps.loc[snaps["snapshot_date"] == d, "symbol"].astype(str))
        for d in snap_dates
    }
    snap_pos = 0
    current: set = set()
    for day in cal:
        while snap_pos < len(snap_dates) and snap_dates[snap_pos] <= day:
            current = members_by_snap[snap_dates[snap_pos]]
            snap_pos += 1
        if not current:
            continue
        cols = [s for s in union if s in current]
        if cols:
            mask.loc[day, cols] = True
    mask.index.name = "date"
    return mask


def mask_to_long(mask: pd.DataFrame) -> pd.Series:
    long = mask.stack(future_stack=True)
    long.index.names = ["date", "symbol"]
    long.name = "in_universe"
    return long.astype(bool)


def apply_universe_mask(features: pd.DataFrame, mask: Optional[pd.DataFrame]) -> pd.DataFrame:
    """仅保留当日 in_universe 的 (date, symbol) 行。"""
    if mask is None or features.empty:
        return features
    long = mask_to_long(mask)
    aligned = long.reindex(features.index).fillna(False).astype(bool)
    return features.loc[aligned]


def apply_universe_mask_to_series(values: pd.Series, mask: Optional[pd.DataFrame]) -> pd.Series:
    if mask is None or values.empty:
        return values
    long = mask_to_long(mask)
    aligned = long.reindex(values.index).fillna(False).astype(bool)
    return values.where(aligned)


def filter_predictions_by_mask(predictions: pd.DataFrame, mask: Optional[pd.DataFrame]) -> pd.DataFrame:
    if mask is None or predictions.empty:
        return predictions
    long = mask_to_long(mask)
    aligned = long.reindex(predictions.index).fillna(False).astype(bool)
    return predictions.loc[aligned]


def pit_universe_stats(snapshots: pd.DataFrame, latest_symbols: Optional[Iterable[str]] = None) -> Dict[str, object]:
    """统计快照期数、联合池规模、后期被调出的股票数量。"""
    snaps = normalize_pit_snapshots(snapshots)
    union = pit_union_symbols(snaps)
    snap_dates = snapshot_calendar(snaps)
    if latest_symbols is None:
        latest = set(members_on_date(snaps, snap_dates.max())) if len(snap_dates) else set()
    else:
        latest = {to_plain_code(s) for s in latest_symbols}
    removed = sorted(set(union) - latest)
    first_members = set(members_on_date(snaps, snap_dates.min())) if len(snap_dates) else set()
    return {
        "n_snapshots": int(len(snap_dates)),
        "snapshot_start": None if len(snap_dates) == 0 else str(snap_dates.min().date()),
        "snapshot_end": None if len(snap_dates) == 0 else str(snap_dates.max().date()),
        "n_union_symbols": int(len(union)),
        "n_latest_members": int(len(latest)),
        "n_removed_later": int(len(removed)),
        "removed_later": removed,
        "n_first_snapshot_members": int(len(first_members)),
        "snapshot_dates": [str(d.date()) for d in snap_dates],
    }


def in_universe_on(mask: pd.DataFrame, date, symbol: str) -> bool:
    day = pd.Timestamp(date)
    code = to_plain_code(symbol)
    if day not in mask.index or code not in mask.columns:
        return False
    return bool(mask.at[day, code])
