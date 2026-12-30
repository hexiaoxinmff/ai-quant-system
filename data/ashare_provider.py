"""A 股日线数据提供者：baostock 为主，akshare / yfinance 为备用，本地 Parquet 缓存。

价格口径：
- 因子与标签使用前复权价格（adjustflag=2），保证收益率连续；
- 回测成交使用不复权真实价格（adjustflag=3），使 100 股一手与最低 5 元佣金符合真实情况；
- 持仓估值使用前复权收盘价，近似包含分红再投资的总收益；
- 默认基准为沪深 300 全收益指数 H00300（akshare 中证接口）；000300 为不含分红的价格指数。
绝不使用伪造/模拟数据：所有数据源失败时直接抛出异常。
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

from data.base import BaseDataProvider, normalize_ohlcv
from data.pit_universe import (
    PIT_CACHE_NAME,
    hs300_snapshot_query_dates,
    nearby_query_dates,
    normalize_pit_snapshots,
    pit_union_symbols,
    pit_universe_stats,
)
from data.universe import (
    LEGACY_UNIVERSE,
    OTHER_INDUSTRY,
    STATIC_HS300_SYMBOLS,
    expanded_symbols,
    legacy_symbols,
    normalize_industry,
    select_universe,
    static_industry_map,
)

# 41 只高流动性 A 股代表标的（沪深 300 成分股龙头，覆盖主要行业）
DEFAULT_UNIVERSE = LEGACY_UNIVERSE

BS_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,turn,pctChg,tradestatus,isST"


def default_symbols() -> List[str]:
    """第一阶段 41 只龙头股票池，保持向后兼容。"""
    return legacy_symbols()


def to_bs_code(symbol: str) -> str:
    if "." in symbol:
        return symbol
    if symbol.startswith(("6", "9", "5")):
        return f"sh.{symbol}"
    return f"sz.{symbol}"


def to_plain_code(symbol: str) -> str:
    return symbol.split(".")[-1]


class DataSourceError(RuntimeError):
    pass


class AShareDataProvider(BaseDataProvider):
    market = "ashare"

    def __init__(self, cache_dir: str | Path = "data_cache", adjust: str = "qfq", verbose: bool = True):
        """adjust: 'qfq' 前复权（默认）或 'none' 不复权。"""
        if adjust not in ("qfq", "none"):
            raise ValueError("adjust 仅支持 'qfq' 或 'none'")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.adjust = adjust
        self.verbose = verbose
        self.sources_used: set = set()

    def list_symbols(self) -> List[str]:
        return default_symbols()

    def resolve_universe(self, universe: str = "hs300", universe_size: Optional[int] = 120,
                         use_cache: bool = True, asof: Optional[str] = None,
                         start: Optional[str] = None, end: Optional[str] = None) -> List[str]:
        """解析股票池。

        universe:
          - legacy: 第一阶段 41 只龙头
          - expanded: 约 130 只静态扩展池
          - hs300: 优先 baostock.query_hs300_stocks()，失败则回退静态沪深 300 / 扩展列表
          - hs300_pit: 历史时点成分股联合池（含后来被调出/退市的股票）
        universe_size: 截取前 N 只；None 或 <=0 表示不截取。
        hs300_pit 默认使用完整联合池，避免按今日名单截取重新引入幸存者偏差。
        """
        key = (universe or "hs300").lower()
        if key in ("legacy", "default", "41"):
            symbols = default_symbols()
        elif key in ("expanded", "liquid"):
            symbols = expanded_symbols()
        elif key in ("hs300", "csi300", "000300"):
            symbols = self.get_hs300_symbols(use_cache=use_cache, asof=asof)
        elif key in ("hs300_pit", "pit", "csi300_pit"):
            pit_start = start or "2018-01-01"
            pit_end = end or asof or "2026-12-25"
            snaps = self.get_hs300_pit_history(start=pit_start, end=pit_end, use_cache=use_cache)
            symbols = pit_union_symbols(snaps)
            if universe_size is None or universe_size <= 0:
                return symbols
            # 显式截取时仍按历史联合池稳定排序截取，不按今日成分优先
            return symbols[: int(universe_size)]
        else:
            raise ValueError(f"未知股票池: {universe}，可选 legacy / expanded / hs300 / hs300_pit")
        preferred = expanded_symbols() if key != "legacy" else default_symbols()
        return select_universe(symbols, universe_size, preferred=preferred)

    def get_hs300_symbols(self, use_cache: bool = True, asof: Optional[str] = None) -> List[str]:
        """动态拉取沪深 300 成分股并缓存；失败时回退静态快照。"""
        path = self.cache_dir / "ashare_hs300.parquet"
        if use_cache and path.exists():
            cached = pd.read_parquet(path)
            codes = [to_plain_code(c) for c in cached["symbol"].astype(str).tolist()]
            if codes:
                self.sources_used.add("hs300 (本地缓存)")
                return codes
        try:
            df = self._fetch_hs300(asof=asof)
            if df is None or df.empty:
                raise DataSourceError("baostock.query_hs300_stocks 返回空结果")
            df.to_parquet(path, index=False)
            self.sources_used.add("baostock hs300")
            return [to_plain_code(c) for c in df["symbol"].astype(str).tolist()]
        except Exception as exc:  # noqa: BLE001
            if self.verbose:
                print(f"  [data] 沪深300成分股动态拉取失败，使用静态回退: {exc!r}")
            fallback = list(STATIC_HS300_SYMBOLS) or expanded_symbols()
            self.sources_used.add("hs300 (静态回退)")
            return fallback

    def get_hs300_pit_history(self, start: str = "2018-01-01", end: str = "2026-12-25",
                              use_cache: bool = True) -> pd.DataFrame:
        """按调样/月度时点拉取历史沪深 300 成分股快照，缓存为 Parquet。"""
        path = self.cache_dir / PIT_CACHE_NAME
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        if use_cache and path.exists():
            cached = normalize_pit_snapshots(pd.read_parquet(path))
            if not cached.empty:
                snap_min = cached["snapshot_date"].min()
                snap_max = cached["snapshot_date"].max()
                query_max = cached["query_date"].max() if "query_date" in cached.columns else snap_max
                if snap_min <= start_ts + pd.Timedelta(days=20) and query_max >= end_ts - pd.Timedelta(days=20):
                    self.sources_used.add("hs300_pit (本地缓存)")
                    return cached
        df = self._fetch_hs300_pit_history(start, end)
        if df is None or df.empty:
            raise DataSourceError("未能拉取任何历史沪深300成分股快照")
        df.to_parquet(path, index=False)
        self.sources_used.add("baostock hs300_pit")
        return df

    def get_hs300_pit_stats(self, start: str = "2018-01-01", end: str = "2026-12-25",
                            use_cache: bool = True) -> dict:
        snaps = self.get_hs300_pit_history(start, end, use_cache=use_cache)
        latest = self.get_hs300_symbols(use_cache=use_cache, asof=end)
        return pit_universe_stats(snaps, latest_symbols=latest)

    def get_industry_map(self, symbols: Iterable[str], use_cache: bool = True,
                         asof: Optional[str] = None) -> pd.Series:
        """返回 symbol -> 行业 的映射；缺失行业归为 Other。优先 baostock，失败回退静态表。"""
        symbols = [to_plain_code(s) for s in symbols]
        live = self._load_industry_table(use_cache=use_cache, asof=asof)
        static = static_industry_map(symbols)
        out = {}
        for sym in symbols:
            val = None
            if live is not None and sym in live.index:
                val = live.loc[sym]
            if val is None or normalize_industry(val) == OTHER_INDUSTRY:
                val = static.get(sym, OTHER_INDUSTRY)
            out[sym] = normalize_industry(val)
        series = pd.Series(out, name="industry")
        series.index.name = "symbol"
        return series

    # ------------------------------------------------------------------ public
    def get_daily_bars(self, symbols: Iterable[str], start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
        frames = []
        symbols = [to_plain_code(s) for s in symbols]
        failed = []
        pending = []
        for sym in symbols:
            cached = self._read_cached_symbol(sym, start, end, use_cache, is_index=False)
            if cached is not None:
                frames.append(cached)
            else:
                pending.append(sym)
        if self.verbose:
            print(f"  [data] 缓存命中 {len(frames)}/{len(symbols)}，待下载 {len(pending)}")
        if pending:
            downloaded, pending_failed = self._download_symbols(pending, start, end, use_cache=False)
            frames.extend(downloaded)
            failed.extend(pending_failed)
        if not frames:
            raise DataSourceError("股票池全部下载失败: " + "; ".join(f"{c}: {e}" for c, e in failed[:5]))
        if failed and self.verbose:
            print(f"  [data] {len(failed)} 只股票下载失败，已跳过")
        out = normalize_ohlcv(pd.concat(frames, ignore_index=True))
        return out

    def _download_symbols(self, symbols: List[str], start: str, end: str,
                          use_cache: bool) -> tuple[list, list]:
        frames, failed = [], []
        workers = 4 if len(symbols) >= 8 else 1
        if workers == 1:
            return self._download_symbols_serial(symbols, start, end, use_cache)
        if self.verbose:
            print(f"  [data] 并行下载 {len(symbols)} 只股票，workers={workers}")
        payloads = [(str(self.cache_dir), self.adjust, sym, start, end) for sym in symbols]
        done = 0
        retry = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_download_one_symbol, p): p[2] for p in payloads}
            for fut in as_completed(futs, timeout=3 * 60 * 60):
                code = futs[fut]
                done += 1
                try:
                    code, df, err = fut.result(timeout=240)
                except Exception as exc:  # noqa: BLE001
                    df, err = None, repr(exc)
                if df is not None and len(df):
                    frames.append(df)
                    self.sources_used.add("baostock")
                else:
                    retry.append(code)
                    if self.verbose:
                        print(f"  [data] 并行下载失败 {code}: {err}")
                if self.verbose and (done % 10 == 0 or done == len(symbols)):
                    print(f"  [data] 已下载 {done}/{len(symbols)} 只股票")
        if retry:
            extra, extra_failed = self._download_symbols_serial(retry, start, end, use_cache=True)
            frames.extend(extra)
            failed.extend(extra_failed)
        return frames, failed

    def _download_symbols_serial(self, symbols: List[str], start: str, end: str,
                                 use_cache: bool) -> tuple[list, list]:
        frames, failed = [], []
        bs_session = _BaoStockSession()
        try:
            for i, sym in enumerate(symbols, 1):
                last_exc = None
                for attempt in range(1, 4):
                    try:
                        df = self._load_symbol(sym, start, end, use_cache, bs_session, is_index=False)
                        frames.append(df)
                        last_exc = None
                        break
                    except Exception as exc:  # noqa: BLE001
                        last_exc = exc
                        bs_session.close()
                        time.sleep(min(2 * attempt, 6))
                if last_exc is not None:
                    failed.append((sym, last_exc))
                    if self.verbose:
                        print(f"  [data] 跳过 {sym}: {last_exc}")
                if self.verbose and (i % 10 == 0 or i == len(symbols)):
                    print(f"  [data] 已下载 {i}/{len(symbols)} 只股票")
        finally:
            bs_session.close()
        return frames, failed

    def get_benchmark(self, symbol: str = "H00300", start: str = "2023-01-01", end: str = "2026-12-25",
                      use_cache: bool = True) -> pd.DataFrame:
        code = to_plain_code(symbol).upper()
        if code in {"H00300", "000300TR", "CSI300TR"}:
            return self.get_total_return_benchmark("H00300", start, end, use_cache=use_cache)
        bs_session = _BaoStockSession()
        try:
            df = self._load_symbol(to_plain_code(symbol), start, end, use_cache, bs_session, is_index=True)
        finally:
            bs_session.close()
        return normalize_ohlcv(df)

    def get_total_return_benchmark(self, symbol: str = "H00300", start: str = "2023-01-01",
                                   end: str = "2026-12-25", use_cache: bool = True) -> pd.DataFrame:
        """拉取沪深 300 全收益指数。baostock 不提供 H 开头全收益代码，主源为 akshare 中证指数接口。"""
        code = to_plain_code(symbol).upper()
        path = self.cache_dir / f"ashare_index_{code}_tr.parquet"
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        if use_cache and path.exists():
            cached = pd.read_parquet(path)
            cached["date"] = pd.to_datetime(cached["date"])
            if (cached["date"].min() <= start_ts + pd.Timedelta(days=10)
                    and cached["date"].max() >= end_ts - pd.Timedelta(days=5)):
                src_file = path.with_suffix(".source")
                src = src_file.read_text().strip() if src_file.exists() else "unknown"
                self.sources_used.add(f"{src} (本地缓存)")
                out = cached[(cached["date"] >= start_ts) & (cached["date"] <= end_ts)]
                return normalize_ohlcv(out)

        errors = []
        df: Optional[pd.DataFrame] = None
        source_name = None
        for name, fn in (("akshare_csindex", self._fetch_csindex_total_return),
                         ("baostock", self._fetch_baostock_total_return)):
            try:
                df = fn(code, start, end)
                if df is not None and len(df) > 0:
                    source_name = name
                    self.sources_used.add(name)
                    break
                errors.append(f"{name}: 返回空数据")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{name}: {exc!r}")
                df = None
        if df is None or len(df) == 0:
            raise DataSourceError(
                f"{code} 全收益指数不可用: " + " | ".join(errors)
                + "。baostock 仅提供 sh.000300 价格指数，不提供 H00300。"
            )
        df.to_parquet(path, index=False)
        path.with_suffix(".source").write_text(source_name or "unknown")
        out = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)]
        return normalize_ohlcv(out)

    def _fetch_csindex_total_return(self, code: str, start: str, end: str) -> pd.DataFrame:
        import akshare as ak

        raw = ak.index_hist_csindex(symbol=code, start_date=start.replace("-", ""),
                                    end_date=end.replace("-", ""))
        if raw is None or raw.empty:
            return pd.DataFrame()
        df = raw.rename(columns={"日期": "date", "开盘": "open", "最高": "high", "最低": "low",
                                 "收盘": "close", "成交量": "volume", "成交金额": "amount",
                                 "涨跌幅": "pct_chg"})
        df["date"] = pd.to_datetime(df["date"])
        df["symbol"] = code
        for col in ["open", "high", "low", "close", "volume", "amount", "pct_chg"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        # 中证接口偶发把非交易日写成与下一交易日相同的点位；开盘价近期可能缺失
        df["open"] = df["open"].fillna(df["close"])
        df["high"] = df["high"].fillna(df["close"])
        df["low"] = df["low"].fillna(df["close"])
        df["volume"] = df["volume"].fillna(0.0) if "volume" in df.columns else 0.0
        df["amount"] = df["amount"].fillna(0.0) if "amount" in df.columns else 0.0
        df = df.dropna(subset=["close"])
        keep = [c for c in ["date", "symbol", "open", "high", "low", "close", "volume", "amount", "pct_chg"]
                if c in df.columns]
        return df[keep]

    def _fetch_baostock_total_return(self, code: str, start: str, end: str) -> pd.DataFrame:
        session = _BaoStockSession()
        try:
            dummy = session  # 保持登录/登出对称
            bs = dummy.get()
            # baostock 指数代码必须是 sh./sz. + 6 位；H00300 会直接失败或返回空
            bs_code = f"sh.{code}" if not code.lower().startswith(("sh.", "sz.")) else code
            rs = bs.query_history_k_data_plus(
                bs_code, "date,code,open,high,low,close,volume,amount,pctChg",
                start_date=start, end_date=end, frequency="d",
            )
            if rs.error_code != "0":
                raise DataSourceError(f"baostock error {rs.error_code}: {rs.error_msg}")
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            df = pd.DataFrame(rows, columns=rs.fields)
            if df.empty:
                raise DataSourceError(
                    f"baostock 无法提供全收益指数 {code}（查询 {bs_code} 返回空）。"
                    "官方指数列表仅包含 sh.000300 等价格指数。"
                )
            df = df.rename(columns={"pctChg": "pct_chg"})
            df["symbol"] = code
            df["date"] = pd.to_datetime(df["date"])
            for col in ["open", "high", "low", "close", "volume", "amount", "pct_chg"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            return df.drop(columns=["code"], errors="ignore")
        finally:
            session.close()

    def _fetch_hs300(self, asof: Optional[str] = None) -> pd.DataFrame:
        session = _BaoStockSession()
        try:
            return self._query_hs300_on_session(session, asof=asof)
        finally:
            session.close()

    def _query_hs300_on_session(self, session: "_BaoStockSession", asof: Optional[str] = None) -> pd.DataFrame:
        bs = session.get()
        rs = bs.query_hs300_stocks(date=asof or "")
        if rs.error_code != "0":
            raise DataSourceError(f"baostock hs300 error {rs.error_code}: {rs.error_msg}")
        rows = []
        while rs.next():
            rows.append(rs.get_row_data())
        df = pd.DataFrame(rows, columns=rs.fields)
        if df.empty:
            return df
        df["symbol"] = df["code"].map(to_plain_code)
        keep = [c for c in ["updateDate", "code", "code_name", "symbol"] if c in df.columns]
        return df[keep].drop_duplicates("symbol")

    def _fetch_hs300_pit_history(self, start: str, end: str) -> pd.DataFrame:
        query_dates = hs300_snapshot_query_dates(start, end)
        session = _BaoStockSession()
        frames = []
        try:
            for i, qdate in enumerate(query_dates, 1):
                snap = None
                last_err = None
                for candidate in nearby_query_dates(qdate, max_shift=7):
                    if pd.Timestamp(candidate) > pd.Timestamp(end) + pd.Timedelta(days=7):
                        break
                    try:
                        df = self._query_hs300_on_session(session, asof=candidate)
                        if df is not None and len(df) >= 200:
                            snap = df.copy()
                            snap["query_date"] = pd.Timestamp(candidate)
                            break
                    except Exception as exc:  # noqa: BLE001
                        last_err = exc
                        session.close()
                        time.sleep(1.0)
                if snap is None:
                    if self.verbose:
                        print(f"  [data] PIT 快照 {qdate} 为空，已跳过 ({last_err})")
                    continue
                frames.append(snap)
                if self.verbose and (i % 12 == 0 or i == len(query_dates)):
                    print(f"  [data] PIT 成分股快照 {i}/{len(query_dates)}")
        finally:
            session.close()
        if not frames:
            return pd.DataFrame()
        raw = pd.concat(frames, ignore_index=True)
        raw = raw.rename(columns={"updateDate": "snapshot_date"})
        return normalize_pit_snapshots(raw)

    def _load_industry_table(self, use_cache: bool = True, asof: Optional[str] = None) -> Optional[pd.Series]:
        path = self.cache_dir / "ashare_industry.parquet"
        if use_cache and path.exists():
            cached = pd.read_parquet(path)
            cached["symbol"] = cached["symbol"].map(to_plain_code)
            cached["industry"] = cached["industry"].map(normalize_industry)
            self.sources_used.add("industry (本地缓存)")
            return cached.drop_duplicates("symbol").set_index("symbol")["industry"]
        try:
            df = self._fetch_industry(asof=asof)
            if df is None or df.empty:
                raise DataSourceError("baostock.query_stock_industry 返回空结果")
            df.to_parquet(path, index=False)
            self.sources_used.add("baostock industry")
            return df.drop_duplicates("symbol").set_index("symbol")["industry"]
        except Exception as exc:  # noqa: BLE001
            if self.verbose:
                print(f"  [data] 行业分类动态拉取失败，使用静态回退: {exc!r}")
            self.sources_used.add("industry (静态回退)")
            return None

    def _fetch_industry(self, asof: Optional[str] = None) -> pd.DataFrame:
        session = _BaoStockSession()
        try:
            bs = session.get()
            rs = bs.query_stock_industry(date=asof or "")
            if rs.error_code != "0":
                raise DataSourceError(f"baostock industry error {rs.error_code}: {rs.error_msg}")
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            df = pd.DataFrame(rows, columns=rs.fields)
            if df.empty:
                return df
            df["symbol"] = df["code"].map(to_plain_code)
            df["industry"] = df["industry"].map(normalize_industry)
            keep = [c for c in ["updateDate", "code", "code_name", "industry",
                                "industryClassification", "symbol"] if c in df.columns]
            return df[keep]
        finally:
            session.close()

    # ----------------------------------------------------------------- caching
    def _cache_path(self, code: str, is_index: bool) -> Path:
        adj = "raw" if is_index else self.adjust
        kind = "index" if is_index else "stock"
        return self.cache_dir / f"ashare_{kind}_{code}_{adj}.parquet"

    def _read_cached_symbol(self, code: str, start: str, end: str, use_cache: bool,
                            is_index: bool) -> Optional[pd.DataFrame]:
        path = self._cache_path(code, is_index)
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        if not (use_cache and path.exists()):
            return None
        cached = pd.read_parquet(path)
        if cached.empty or "date" not in cached.columns:
            return None
        cached["date"] = pd.to_datetime(cached["date"])
        meta_path = path.with_suffix(".meta")
        covered_by_meta = False
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
                covered_by_meta = (pd.Timestamp(meta.get("start")) <= start_ts
                                   and pd.Timestamp(meta.get("end")) >= end_ts)
            except Exception:  # noqa: BLE001
                covered_by_meta = False
        # 覆盖判断：缓存首日不晚于请求开始后 10 天（容忍上市/假期），末日不早于请求结束前 5 天
        # 若 sidecar 记录的请求区间已覆盖本次请求，则允许上市晚/退市早导致的首尾缺口
        span_ok = (cached["date"].min() <= start_ts + pd.Timedelta(days=10)
                   and cached["date"].max() >= end_ts - pd.Timedelta(days=5))
        if span_ok or covered_by_meta:
            src_file = path.with_suffix(".source")
            src = src_file.read_text().strip() if src_file.exists() else "unknown"
            self.sources_used.add(f"{src} (本地缓存)")
            return cached[(cached["date"] >= start_ts) & (cached["date"] <= end_ts)]
        return None

    def _load_symbol(self, code: str, start: str, end: str, use_cache: bool,
                     bs_session: "_BaoStockSession", is_index: bool) -> pd.DataFrame:
        path = self._cache_path(code, is_index)
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        cached = self._read_cached_symbol(code, start, end, use_cache, is_index)
        if cached is not None:
            return cached

        errors = []
        df: Optional[pd.DataFrame] = None
        for name, fn in (("baostock", self._fetch_baostock), ("akshare", self._fetch_akshare),
                         ("yfinance", self._fetch_yfinance)):
            try:
                df = fn(code, start, end, bs_session, is_index)
                if df is not None and len(df) > 0:
                    self.sources_used.add(name)
                    break
                errors.append(f"{name}: 返回空数据")
            except Exception as exc:  # noqa: BLE001 - 记录后尝试下一个数据源
                errors.append(f"{name}: {exc!r}")
                df = None
        if df is None or len(df) == 0:
            raise DataSourceError(f"{code} 所有真实数据源均不可用: " + " | ".join(errors))
        df.to_parquet(path, index=False)
        path.with_suffix(".source").write_text(name)
        path.with_suffix(".meta").write_text(json.dumps({"start": start, "end": end}))
        return df[(df["date"] >= start_ts) & (df["date"] <= end_ts)]

    # ----------------------------------------------------------------- sources
    def _fetch_baostock(self, code, start, end, bs_session, is_index) -> pd.DataFrame:
        bs = bs_session.get()
        if is_index:
            bs_code = f"sh.{code}" if code.startswith("0") else f"sz.{code}"
            fields = "date,code,open,high,low,close,volume,amount,pctChg"
            flag = "3"
        else:
            bs_code = to_bs_code(code)
            fields = BS_FIELDS
            flag = "2" if self.adjust == "qfq" else "3"
        rs = bs.query_history_k_data_plus(bs_code, fields, start_date=start, end_date=end,
                                          frequency="d", adjustflag=flag)
        if rs.error_code != "0":
            raise DataSourceError(f"baostock error {rs.error_code}: {rs.error_msg}")
        rows = []
        while rs.next():
            rows.append(rs.get_row_data())
        if rs.error_code != "0":
            raise DataSourceError(f"baostock error {rs.error_code}: {rs.error_msg}")
        df = pd.DataFrame(rows, columns=rs.fields)
        if df.empty:
            return df
        df = df.rename(columns={"pctChg": "pct_chg", "tradestatus": "trade_status", "isST": "is_st"})
        df["symbol"] = code
        df = df.replace("", pd.NA)
        for col in ["open", "high", "low", "close", "preclose", "volume", "amount", "turn", "pct_chg"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in ["trade_status", "is_st"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        df["date"] = pd.to_datetime(df["date"])
        # 停牌日价格为空，剔除（回测中按日历对齐后视为不可交易）
        df = df.dropna(subset=["open", "close"])
        return df.drop(columns=["code"])

    def _fetch_akshare(self, code, start, end, bs_session, is_index) -> pd.DataFrame:
        import akshare as ak

        s, e = start.replace("-", ""), end.replace("-", "")
        if is_index:
            fn = getattr(ak, "index_zh_a_hist", None) or getattr(ak, "index_zh_hist_em", None)
            if fn is None:
                raise DataSourceError("akshare 缺少指数历史接口 index_zh_a_hist / index_zh_hist_em")
            raw = fn(symbol=code, period="daily", start_date=s, end_date=e)
        else:
            fn = getattr(ak, "stock_zh_a_hist_em", None) or getattr(ak, "stock_zh_a_hist")
            raw = fn(symbol=code, period="daily", start_date=s, end_date=e,
                     adjust="qfq" if self.adjust == "qfq" else "")
        rename = {"日期": "date", "开盘": "open", "最高": "high", "最低": "low", "收盘": "close",
                  "成交量": "volume", "成交额": "amount", "换手率": "turn", "涨跌幅": "pct_chg"}
        df = raw.rename(columns=rename)
        df["symbol"] = code
        if "volume" in df and not is_index:
            df["volume"] = df["volume"] * 100  # akshare 成交量单位为手
        df["date"] = pd.to_datetime(df["date"])
        keep = [c for c in ["date", "symbol", "open", "high", "low", "close", "volume", "amount", "turn", "pct_chg"]
                if c in df.columns]
        return df[keep]

    def _fetch_yfinance(self, code, start, end, bs_session, is_index) -> pd.DataFrame:
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(self._fetch_yfinance_impl, code, start, end, bs_session, is_index)
                return fut.result(timeout=30)
        except FuturesTimeout as exc:
            raise DataSourceError(f"yfinance timeout for {code}") from exc

    def _fetch_yfinance_impl(self, code, start, end, bs_session, is_index) -> pd.DataFrame:
        import yfinance as yf

        if is_index:
            ticker = "000300.SS" if code == "000300" else code
        else:
            ticker = f"{code}.SS" if code.startswith("6") else f"{code}.SZ"
        end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        raw = yf.download(ticker, start=start, end=end_excl, auto_adjust=(self.adjust == "qfq" and not is_index),
                          progress=False)
        if raw is None or raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = raw.reset_index().rename(columns={"Date": "date", "Open": "open", "High": "high", "Low": "low",
                                               "Close": "close", "Volume": "volume"})
        df["symbol"] = code
        df["amount"] = df["close"] * df["volume"]
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        return df[["date", "symbol", "open", "high", "low", "close", "volume", "amount"]]


def _download_one_symbol(payload):
    """进程池下载单只股票，避免 baostock 会话在多线程下互相干扰。"""
    cache_dir, adjust, code, start, end = payload
    last_err = None
    for attempt in range(1, 4):
        provider = AShareDataProvider(cache_dir, adjust=adjust, verbose=False)
        session = _BaoStockSession()
        try:
            df = provider._load_symbol(code, start, end, True, session, is_index=False)
            return code, df, None
        except Exception as exc:  # noqa: BLE001
            last_err = repr(exc)
            time.sleep(min(2 * attempt, 6))
        finally:
            session.close()
    return code, None, last_err


class _BaoStockSession:
    """惰性登录 baostock，批量下载时复用同一会话。"""

    def __init__(self):
        self._bs = None
        self._failed: Optional[Exception] = None

    def get(self):
        if self._failed is not None:
            raise self._failed
        if self._bs is None:
            try:
                import baostock as bs
                lg = bs.login()
                if lg.error_code != "0":
                    raise DataSourceError(f"baostock login failed: {lg.error_msg}")
                # baostock 默认 socket 无超时，长时间批量下载可能永久阻塞
                try:
                    import baostock.common.context as bs_context
                    sock = getattr(bs_context, "default_socket", None)
                    if sock is not None:
                        sock.settimeout(90)
                        orig_recv = sock.recv

                        def _recv_or_raise(bufsize, *args, **kwargs):
                            data = orig_recv(bufsize, *args, **kwargs)
                            if data == b"":
                                raise TimeoutError("baostock socket closed")
                            return data

                        sock.recv = _recv_or_raise
                except Exception:  # noqa: BLE001
                    pass
                self._bs = bs
            except Exception as exc:  # noqa: BLE001
                self._failed = exc
                raise
        return self._bs

    def close(self):
        if self._bs is not None:
            try:
                self._bs.logout()
            except Exception:  # noqa: BLE001
                pass
            self._bs = None
