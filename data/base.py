"""数据提供者抽象基类与统一 OHLCV 规范。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, Optional

import pandas as pd

# 统一行情列规范：所有市场的数据提供者都必须输出这些列
OHLCV_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "volume", "amount"]
# 可选扩展列（A 股用于交易状态与涨跌停判断）
OPTIONAL_COLUMNS = ["preclose", "pct_chg", "turn", "trade_status", "is_st"]


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """校验并规范 OHLCV 数据：列齐全、日期类型、数值类型、按 symbol/date 排序去重。"""
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"行情数据缺少必要列: {missing}")
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["symbol"] = out["symbol"].astype(str)
    for c in ["open", "high", "low", "close", "volume", "amount"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.drop_duplicates(["symbol", "date"], keep="last")
    out = out.sort_values(["symbol", "date"]).reset_index(drop=True)
    return out


class BaseDataProvider(ABC):
    """所有市场数据源的统一接口。"""

    market: str = "base"

    @abstractmethod
    def get_daily_bars(
        self,
        symbols: Iterable[str],
        start: str,
        end: str,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """返回长表格式日线，至少包含 OHLCV_COLUMNS。"""

    @abstractmethod
    def get_benchmark(self, symbol: str, start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
        """返回基准指数日线（同样遵循 OHLCV 规范）。"""

    def list_symbols(self) -> Optional[list]:
        """可选：返回默认标的池。"""
        return None

    @staticmethod
    def to_panel(df: pd.DataFrame, field: str) -> pd.DataFrame:
        """长表转宽表：index=date, columns=symbol。"""
        return df.pivot(index="date", columns="symbol", values=field).sort_index()
