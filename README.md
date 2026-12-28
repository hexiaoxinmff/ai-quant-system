# AI 量化交易系统（第一阶段：A 股 · 机器学习因子预测原型）

一个干净、模块化的 Python 量化研究框架：真实 A 股日线数据 → 量价因子 → 严格无未来函数的滚动（Walk-Forward）机器学习预测 → 符合 A 股交易规则的组合回测 → 绩效评估与图表报告。数据层与市场规则层均做了抽象，便于第二阶段扩展加密货币。

## 目录结构

```
ai-quant-system/
├── config/markets.py          # MarketConfig：T+N、涨跌停、最小交易单位、佣金/印花税/滑点；ASHARE_CONFIG、CRYPTO_CONFIG
├── data/
│   ├── base.py                # BaseDataProvider 抽象基类 + 统一 OHLCV 规范 (date, symbol, open, high, low, close, volume, amount)
│   ├── ashare_provider.py     # A 股数据：baostock 主源，akshare / yfinance 备用，Parquet 本地缓存
│   └── crypto_provider.py     # 加密货币数据提供者占位（第二阶段实现）
├── factors/alpha_factors.py   # 20 个量价因子 + 截面 MAD 去极值 / Z-Score / 缺失处理
├── models/ml_predictor.py     # Walk-Forward LightGBM 预测 + Ridge 线性基线，OOS IC / Rank IC / ICIR
├── backtest/engine.py         # 周期调仓回测引擎（T+1、100 股、一字涨跌停、费用、权重上限）
├── evaluation/
│   ├── metrics.py             # 收益、夏普、索提诺、最大回撤、卡玛、胜率、换手率
│   └── report.py              # 净值/回撤图、Rank IC/特征重要性图、Markdown 报告
├── run_prototype.py           # 一键运行入口
├── tests/test_core.py         # pytest 单元测试
├── data_cache/                # 行情缓存
└── reports/                   # 输出：图表、指标、成交明细、净值
```

## 运行

```bash
cd /workspace/ai-quant-system
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt   # 首次安装
.venv/bin/python run_prototype.py            # 端到端运行（首次会下载数据并缓存）
.venv/bin/python run_prototype.py --horizon 10 --top-k 8   # 可选参数
.venv/bin/python run_prototype.py --refresh  # 忽略缓存重新下载
.venv/bin/python -m pytest -q tests          # 单元测试
```

输出位于 `reports/`：`equity_curve.png`、`factor_analysis.png`、`report.md`、`metrics.json`、`daily_nav.csv`、`trades.csv`、`rebalances.csv`、`oos_predictions.csv`、`ic_series.csv`、`retrain_log.csv`。

## 数据

- 数据源：baostock（免费、真实历史行情），失败时依次尝试 akshare、yfinance；全部失败会直接报错，不会生成模拟数据。
- 股票池：41 只高流动性沪深 300 龙头，覆盖消费、金融、科技、医药、制造/新能源、能源/材料、交运。
- 区间：2023-01-03 至 2026-12-25；基准：沪深 300（000300）。
- 因子与标签使用前复权价格；回测成交使用不复权真实价格（保证 100 股一手与最低 5 元佣金真实），持仓盯市使用前复权价格相对变化（近似含分红）。

## 防止未来函数的设计

- 因子在 t 日收盘后计算，只使用 t 日及以前的数据；截面预处理逐日独立进行。
- 标签：`y_t = open_{t+1+H} / open_{t+1} - 1` 的截面超额收益，即 t 日收盘产生信号、t+1 日开盘成交、持有 H 个交易日。
- 训练样本：在 t 日决策时只使用满足 `s + 1 + H <= t`（即 `s <= t - H - 1`，严格早于 `t - H`）的信号日样本，保证训练标签在决策时已经实现。`reports/retrain_log.csv` 记录每次重训的训练区间与标签实现日，可供核查。
- 训练目标为标签的当日截面百分位排名（更稳健），IC 评估仍针对原始超额收益。

## 默认策略配置

- 模型：LightGBM（浅树、强正则），滚动训练窗口 360 个交易日，每 H 日重训；Ridge 作为线性基线。
- H = 20 个交易日，每 20 个交易日调仓，等权买入预测分数最高的 Top 10，单票权重上限 15%。
- 成本：双边佣金 0.03%（最低 5 元）、卖出印花税 0.05%、滑点 0.1%。

## 第二阶段：接入加密货币

1. 在 `data/crypto_provider.py` 中实现 `CryptoDataProvider.get_daily_bars / get_benchmark`，通过 ccxt 或交易所公开 K 线接口拉取数据，调用 `normalize_ohlcv` 输出统一列，并写入 `data_cache/`。
2. 使用 `CRYPTO_CONFIG`：T+0、无涨跌停、允许小数下单、可做空、7×24，年化按 365 天。回测引擎已根据 `settlement_days`、`lot_size/allow_fractional`、`price_limit` 分支处理这些差异。
3. 因子、滚动训练、评估模块与市场无关，可直接复用；加密货币截面标的较少时，可改为时序预测或多周期（小时级）数据。
4. 在 `run_prototype.py` 中按 `--market crypto` 选择数据提供者与市场配置即可。

## 局限性

- 股票池为当前视角挑选的龙头股，存在幸存者偏差；截面仅 41 只，IC 估计噪声较大。
- 未做行业/市值中性化，未模拟成交量约束与冲击成本。
- 回测结果不代表未来收益，不构成投资建议。
