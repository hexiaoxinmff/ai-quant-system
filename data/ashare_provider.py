"""A 股日线数据提供者：baostock 为主，akshare / yfinance 为备用，本地 Parquet 缓存。

价格口径：
- 因子与标签使用前复权价格（adjustflag=2），保证收益率连续；
- 回测成交使用不复权真实价格（adjustflag=3），使 100 股一手与最低 5 元佣金符合真实情况；
- 持仓估值使用前复权收盘价，近似包含分红再投资的总收益。
绝不使用伪造/模拟数据：所有数据源失败时直接抛出异常。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

from data.base import BaseDataProvider, normalize_ohlcv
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
                         use_cache: bool = True, asof: Optional[str] = None) -> List[str]:
        """解析股票池。

        universe:
          - legacy: 第一阶段 41 只龙头
          - expanded: 约 130 只静态扩展池
          - hs300: 优先 baostock.query_hs300_stocks()，失败则回退静态沪深 300 / 扩展列表
        universe_size: 截取前 N 只；None 或 <=0 表示不截取。
        """
        key = (universe or "hs300").lower()
        if key in ("legacy", "default", "41"):
            symbols = default_symbols()
        elif key in ("expanded", "liquid"):
            symbols = expanded_symbols()
        elif key in ("hs300", "csi300", "000300"):
            symbols = self.get_hs300_symbols(use_cache=use_cache, asof=asof)
        else:
            raise ValueError(f"未知股票池: {universe}，可选 legacy / expanded / hs300")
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
        symbols = list(symbols)
        failed = []
        bs_session = _BaoStockSession()
        try:
            for i, sym in enumerate(symbols, 1):
                try:
                    df = self._load_symbol(to_plain_code(sym), start, end, use_cache, bs_session, is_index=False)
                    frames.append(df)
                except Exception as exc:  # noqa: BLE001
                    failed.append((to_plain_code(sym), exc))
                    if self.verbose:
                        print(f"  [data] 跳过 {to_plain_code(sym)}: {exc}")
                if self.verbose and (i % 10 == 0 or i == len(symbols)):
                    print(f"  [data] 已加载 {i}/{len(symbols)} 只股票")
        finally:
            bs_session.close()
        if not frames:
            raise DataSourceError("股票池全部下载失败: " + "; ".join(f"{c}: {e}" for c, e in failed[:5]))
        if failed and self.verbose:
            print(f"  [data] {len(failed)} 只股票下载失败，已跳过")
        out = normalize_ohlcv(pd.concat(frames, ignore_index=True))
        return out

    def get_benchmark(self, symbol: str = "000300", start: str = "2023-01-01", end: str = "2026-12-25",
                      use_cache: bool = True) -> pd.DataFrame:
        bs_session = _BaoStockSession()
        try:
            df = self._load_symbol(to_plain_code(symbol), start, end, use_cache, bs_session, is_index=True)
        finally:
            bs_session.close()
        return normalize_ohlcv(df)

    def _fetch_hs300(self, asof: Optional[str] = None) -> pd.DataFrame:
        session = _BaoStockSession()
        try:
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
        finally:
            session.close()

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

    def _load_symbol(self, code: str, start: str, end: str, use_cache: bool,
                     bs_session: "_BaoStockSession", is_index: bool) -> pd.DataFrame:
        path = self._cache_path(code, is_index)
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        if use_cache and path.exists():
            cached = pd.read_parquet(path)
            cached["date"] = pd.to_datetime(cached["date"])
            meta_start = cached.attrs.get("req_start")
            # 覆盖判断：缓存首日不晚于请求开始后 10 天（容忍上市/假期），末日不早于请求结束前 5 天
            if (cached["date"].min() <= start_ts + pd.Timedelta(days=10)
                    and cached["date"].max() >= end_ts - pd.Timedelta(days=5)):
                src_file = path.with_suffix(".source")
                src = src_file.read_text().strip() if src_file.exists() else "unknown"
                self.sources_used.add(f"{src} (本地缓存)")
                return cached[(cached["date"] >= start_ts) & (cached["date"] <= end_ts)]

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
            raw = ak.index_zh_a_hist(symbol=code, period="daily", start_date=s, end_date=e)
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
