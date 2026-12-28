"""加密货币数据提供者（第二阶段占位）。

接口与 AShareDataProvider 保持一致，输出统一 OHLCV 规范。
第二阶段实现建议：
- 通过 ccxt 或交易所公开 REST API（如 Binance /api/v3/klines）拉取 K 线；
- 加密货币 7x24 交易，date 建议使用 UTC 时间戳，并按日/小时重采样；
- symbol 统一为 "BTC/USDT" 形式；amount 可用 quote volume 填充；
- 缓存同样写入 data_cache/，文件名加 crypto_ 前缀。
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from data.base import BaseDataProvider


class CryptoDataProvider(BaseDataProvider):
    market = "crypto"

    def __init__(self, cache_dir: str | Path = "data_cache", exchange: str = "binance", timeframe: str = "1d"):
        self.cache_dir = Path(cache_dir)
        self.exchange = exchange
        self.timeframe = timeframe

    def get_daily_bars(self, symbols: Iterable[str], start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
        raise NotImplementedError(
            "CryptoDataProvider 为第二阶段占位：请实现交易所 K 线拉取并调用 normalize_ohlcv 输出统一列。"
        )

    def get_benchmark(self, symbol: str, start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
        raise NotImplementedError("CryptoDataProvider 为第二阶段占位：可使用 BTC/USDT 或市值加权指数作为基准。")
