"""市场交易规则配置。

通过 MarketConfig 把交易制度（T+N、涨跌停、最小交易单位、费率）与策略/回测逻辑解耦，
第二阶段接入加密货币时只需新增/启用对应配置，无需改动回测引擎。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass(frozen=True)
class MarketConfig:
    name: str
    # 结算制度：1 表示 T+1（当日买入不可卖出），0 表示 T+0
    settlement_days: int = 1
    # 默认涨跌停幅度（None 表示无涨跌停，如加密货币）
    price_limit: Optional[float] = 0.10
    # 按代码前缀覆盖涨跌停幅度，例如创业板/科创板 20%
    price_limit_overrides: Dict[str, float] = field(default_factory=dict)
    # 最小交易单位（A 股 100 股一手）；None 表示可按小数下单
    lot_size: Optional[float] = 100.0
    allow_fractional: bool = False
    commission_rate: float = 0.0003
    min_commission: float = 5.0
    stamp_tax_sell: float = 0.0005
    slippage: float = 0.001
    allow_short: bool = False
    trading_24x7: bool = False
    annualization_days: int = 252

    def limit_for(self, symbol: str, is_st: bool = False) -> Optional[float]:
        """返回某标的的涨跌停幅度。"""
        if self.price_limit is None:
            return None
        if is_st:
            return 0.05
        code = symbol.split(".")[-1]
        for prefix, lim in self.price_limit_overrides.items():
            if code.startswith(prefix):
                return lim
        return self.price_limit

    def commission(self, notional: float) -> float:
        if notional <= 0:
            return 0.0
        return max(notional * self.commission_rate, self.min_commission)

    def round_lot(self, quantity: float) -> float:
        """按最小交易单位向下取整。"""
        if quantity <= 0:
            return 0.0
        if self.allow_fractional or not self.lot_size:
            return float(quantity)
        return float(int(quantity // self.lot_size) * self.lot_size)


# A 股：T+1、主板 10% 涨跌停、创业板(300/301)/科创板(688/689) 20%、100 股一手、
# 双边佣金 0.03%（最低 5 元）、卖出印花税 0.05%、滑点 0.1%
ASHARE_CONFIG = MarketConfig(
    name="ashare",
    settlement_days=1,
    price_limit=0.10,
    price_limit_overrides={"300": 0.20, "301": 0.20, "688": 0.20, "689": 0.20},
    lot_size=100.0,
    allow_fractional=False,
    commission_rate=0.0003,
    min_commission=5.0,
    stamp_tax_sell=0.0005,
    slippage=0.001,
    allow_short=False,
    trading_24x7=False,
    annualization_days=252,
)

# 加密货币模板（第二阶段启用）：7x24、T+0、无涨跌停、小数下单、可做空。
# 费率按主流交易所现货 taker 约 0.1% 预留，接入时按实际账户等级调整。
CRYPTO_CONFIG = MarketConfig(
    name="crypto",
    settlement_days=0,
    price_limit=None,
    price_limit_overrides={},
    lot_size=None,
    allow_fractional=True,
    commission_rate=0.001,
    min_commission=0.0,
    stamp_tax_sell=0.0,
    slippage=0.0005,
    allow_short=True,
    trading_24x7=True,
    annualization_days=365,
)

MARKETS = {"ashare": ASHARE_CONFIG, "crypto": CRYPTO_CONFIG}


def get_market_config(name: str) -> MarketConfig:
    key = name.lower()
    if key not in MARKETS:
        raise KeyError(f"未知市场: {name}，可选 {list(MARKETS)}")
    return MARKETS[key]
