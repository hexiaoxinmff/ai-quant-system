# AI 量化交易系统

个人量化研究项目：先回测学习、不上真钱。仓库里有两条独立的策略线，
共用同一套验证纪律（防未来函数、成本算全、样本外封存只验一次、失败尝试留痕），
但引擎与成本口径暂时各自独立，待 ML 线会计口径修复后再定唯一核心引擎。

## 双策略总览

| 线 | 位置 | 一句话 | 状态 |
|---|---|---|---|
| ETF 择时轮动（基线线） | `strategies/etf_rotation/` | 5 只 ETF 周频 60 日动量 + 均线过滤，持有前 2 | 回测闭环完成：样本外 2024-2026 +32.42%（沪深300 +15.25%），全区间最大回撤 -47.60%。报告见 `strategies/etf_rotation/reports/回测报告.md`，过程见 `strategies/etf_rotation/实验日志.md` |
| ML 因子预测（研究线） | 仓库根目录（`data/`、`factors/`、`models/`、`backtest/`、`evaluation/`、`run_prototype.py`） | A 股量价因子 + 行业中性化 + Walk-Forward Ridge/LightGBM 融合预测，Top10 调仓 | 原型阶段。2026-12-28 代码审计（对象 commit `1c44b9e`）结论：防未来函数核心设计成立，但回测数字尚不能当策略有效证据，致命项为赢家股票池幸存者偏差、无真未触碰样本外、买入滑点入账错误。全文见 `docs/audit-2026-12-28.md`；审计后 main 已合并 PR #2（扩展池/中性化/融合），不在审计范围内，问题是否已修复须另行复核 |

## 验证纪律与口径差异（读结果前先看）

- 两条线的收益数字**不可直接横向比较**：标的、区间、成本口径都不同。
  - ETF 线：佣金万分之 2.5（最低 5 元）、滑点 0.05%、ETF 免印花税；区间 2014-2026，样本外 2024 起封存只验一次（已验，`results/final_done.flag` 防重跑）。
  - ML 线：佣金 0.03%（最低 5 元）、卖出印花税 0.05%、滑点 0.1%；区间 2023-2026，walk-forward 样本外预测，但设计选择未封存（见审计报告）。
- 回测赚钱不等于实盘赚钱。上真钱前须过三道门：回测 → 模拟盘（≥3 个月）→ 小资金实盘，当前两条线都在门 1。
- LLM 不进信号层，只做报告与代码生成辅助。

---

# ML 因子预测线（仓库根目录）

一个干净、模块化的 Python 量化研究框架：真实 A 股日线数据 → 量价因子 → 截面行业中性化 → 严格无未来函数的滚动（Walk-Forward）Ridge + LightGBM 融合预测 → 符合 A 股交易规则的组合回测 → 绩效评估与图表报告。数据层与市场规则层均做了抽象，便于第二阶段扩展加密货币。

## 目录结构

```
ai-quant-system/
├── config/markets.py          # MarketConfig：T+N、涨跌停、最小交易单位、佣金/印花税/滑点；ASHARE_CONFIG、CRYPTO_CONFIG
├── data/
│   ├── base.py                # BaseDataProvider 抽象基类 + 统一 OHLCV 规范 (date, symbol, open, high, low, close, volume, amount)
│   ├── universe.py            # 41 只龙头 / 约 130 只扩展池 / 沪深300 静态回退与行业快照
│   ├── ashare_provider.py     # A 股数据：baostock 主源，akshare / yfinance 备用，Parquet 本地缓存；动态沪深300与行业分类
│   └── crypto_provider.py     # 加密货币数据提供者占位（第二阶段实现）
├── factors/alpha_factors.py   # 20 个量价因子 + 截面 MAD 去极值 / 行业中性化 / Z-Score / 缺失处理
├── models/ml_predictor.py     # Walk-Forward Ridge + LightGBM 融合预测，OOS IC / Rank IC / ICIR
├── backtest/engine.py         # 周期调仓回测引擎（T+1、100 股、一字涨跌停、费用、权重上限）
├── evaluation/
│   ├── metrics.py             # 收益、夏普、索提诺、最大回撤、卡玛、胜率、换手率
│   └── report.py              # 净值/回撤图、Rank IC/特征重要性图、Markdown 报告
├── run_prototype.py           # 一键运行入口
├── tests/                     # pytest 单元测试
├── data_cache/                # 行情、成分股与行业缓存
└── reports/                   # 输出：图表、指标、成交明细、净值
```

## 运行

```bash
cd ai-quant-system  # 克隆后的仓库根目录
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt   # 首次安装
.venv/bin/python run_prototype.py            # 默认：hs300 截取 120 只，行业中性化开启，Ridge/LightGBM 等权融合
.venv/bin/python run_prototype.py --universe legacy --universe-size 41
.venv/bin/python run_prototype.py --universe expanded --universe-size 130
.venv/bin/python run_prototype.py --universe hs300 --universe-size 0     # 使用全部沪深300成分
.venv/bin/python run_prototype.py --no-industry-neutralize               # 关闭行业中性化做对比
.venv/bin/python run_prototype.py --ensemble-mode ic                     # 按已实现样本外 Rank IC 动态加权
.venv/bin/python run_prototype.py --ensemble-mode manual --weight-ridge 0.6 --weight-lgb 0.4
.venv/bin/python run_prototype.py --horizon 10 --top-k 8 --refresh
.venv/bin/python -m pytest -q tests          # 单元测试
```

输出位于 `reports/`：`equity_curve.png`、`factor_analysis.png`、`report.md`、`metrics.json`、`daily_nav.csv`、`trades.csv`、`rebalances.csv`、`oos_predictions.csv`、`ic_series.csv`、`retrain_log.csv`、`ensemble_weights.csv`、`industry_map.csv`。

## 命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--universe` | `hs300` | `legacy`（41 只龙头）、`expanded`（约 130 只静态扩展池）、`hs300`（动态沪深 300，失败回退静态列表） |
| `--universe-size` | `120` | 截取股票数量；`<=0` 表示不截取。`legacy` 且保持默认 size 时仍使用全部 41 只 |
| `--industry-neutralize` / `--no-industry-neutralize` | 开启 | 截面去极值后按行业去均值，再做 Z-Score |
| `--ensemble-mode` | `equal` | `equal` 等权、`ic` 用已实现 Rank IC、`manual` 手动权重 |
| `--weight-ridge` / `--weight-lgb` | `0.5 / 0.5` | `manual` 模式下的融合权重，内部会归一化 |
| `--cs-norm` | `zscore` | 融合前对两个模型原始预测做截面 Z-Score 或 Rank 百分位 |
| `--horizon` / `--top-k` / `--train-window` | `20 / 10 / 360` | 持有期、持股数、滚动训练窗口 |
| `--refresh` | 关闭 | 忽略 Parquet 缓存重新下载行情、成分股与行业 |

## 数据

- 数据源：baostock（免费、真实历史行情），失败时依次尝试 akshare、yfinance；行情全部失败会直接报错，不会生成模拟数据。
- 股票池：默认通过 `baostock.query_hs300_stocks()` 拉取沪深 300 成分并缓存；`--universe-size 120` 时优先保留扩展池中的流动性标的。动态接口失败时回退 `data/universe.py` 中的静态沪深 300 / 扩展列表。
- 行业：`baostock.query_stock_industry()` 写入 `data_cache/ashare_industry.parquet`；缺失或空行业归为 `Other`，并可用静态快照补齐。
- 区间：2023-01-03 至 2026-12-25；基准：沪深 300（000300）。
- 因子与标签使用前复权价格；回测成交使用不复权真实价格（保证 100 股一手与最低 5 元佣金真实），持仓盯市使用前复权价格相对变化（近似含分红）。

## 截面预处理与行业中性化

每个交易日独立处理，只使用当日截面因子和静态/历史已知行业映射：

1. MAD 去极值；
2. 行业中性化：按行业分组去均值（等价于行业哑变量回归残差）；
3. 截面 Z-Score，缺失填 0。

某行业当日有效样本少于 2 只时，保留去极值后的原值，避免把该行业有效信号清零或写出 NaN。可用 `--no-industry-neutralize` 关闭该步骤做对比。

## 防止未来函数的设计

- 因子在 t 日收盘后计算，只使用 t 日及以前的数据；截面预处理逐日独立进行。
- 标签：`y_t = open_{t+1+H} / open_{t+1} - 1` 的截面超额收益，即 t 日收盘产生信号、t+1 日开盘成交、持有 H 个交易日。
- 训练样本：在 t 日决策时只使用满足 `s + 1 + H <= t`（即 `s <= t - H - 1`，严格早于 `t - H`）的信号日样本，保证训练标签在决策时已经实现。`reports/retrain_log.csv` 记录每次重训的训练区间与标签实现日，可供核查。
- 训练目标为标签的当日截面百分位排名（更稳健），IC 评估仍针对原始超额收益。
- 融合权重若使用历史 Rank IC，同样只纳入标签已实现的样本外日期。

## 默认策略配置

- 模型：每个重训日同时拟合 Ridge 与 LightGBM；对两者原始截面预测分别做 Z-Score（或 Rank）后再加权融合。默认等权 `0.5 / 0.5`。
- 滚动训练窗口 360 个交易日，每 H 日重训。
- H = 20 个交易日，每 20 个交易日调仓，等权买入融合分数最高的 Top 10，单票权重上限 15%。
- 成本：双边佣金 0.03%（最低 5 元）、卖出印花税 0.05%、滑点 0.1%。
- 报告同时给出 Ridge、LightGBM、Ensemble 的样本外 IC / Rank IC / ICIR，以及三者与沪深 300 的回测净值对比。

## 第二阶段：接入加密货币

1. 在 `data/crypto_provider.py` 中实现 `CryptoDataProvider.get_daily_bars / get_benchmark`，通过 ccxt 或交易所公开 K 线接口拉取数据，调用 `normalize_ohlcv` 输出统一列，并写入 `data_cache/`。
2. 使用 `CRYPTO_CONFIG`：T+0、无涨跌停、允许小数下单、可做空、7×24，年化按 365 天。回测引擎已根据 `settlement_days`、`lot_size/allow_fractional`、`price_limit` 分支处理这些差异。
3. 因子、滚动训练、评估模块与市场无关，可直接复用；加密货币没有行业分类时保持 `--no-industry-neutralize` 即可。截面标的较少时，可改为时序预测或多周期（小时级）数据。
4. 在 `run_prototype.py` 中按 `--market crypto` 选择数据提供者与市场配置即可。`MarketConfig`、`BaseDataProvider` 接口保持不变。

## 局限性

- 默认股票池使用当前沪深 300 成分或静态快照，仍存在幸存者偏差；行业分类取最新/静态映射，未重建完整历史行业变迁。
- 未做市值中性化，未模拟成交量约束与冲击成本。
- 回测结果不代表未来收益，不构成投资建议。
