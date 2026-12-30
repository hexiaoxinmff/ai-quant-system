# AI 量化交易系统

个人量化研究项目：先回测学习、不上真钱。仓库里有两条独立的策略线，
共用同一套验证纪律（防未来函数、成本算全、样本外封存只验一次、失败尝试留痕），
但引擎与成本口径暂时各自独立，待 ML 线会计口径修复后再定唯一核心引擎。

本仓库以 MIT 许可证发布，见根目录 `LICENSE`。

## 双策略总览

| 线 | 位置 | 一句话 | 状态 |
|---|---|---|---|
| ETF 择时轮动（基线线） | `strategies/etf_rotation/` | 5 只 ETF 周频 60 日动量 + 均线过滤，持有前 2 | 回测闭环完成：样本外 2024-2026 +32.42%（沪深300 +15.25%），全区间最大回撤 -47.60%。报告见 `strategies/etf_rotation/reports/回测报告.md`，过程见 `strategies/etf_rotation/实验日志.md` |
| ML 因子预测（研究线） | 仓库根目录（`data/`、`factors/`、`models/`、`backtest/`、`evaluation/`、`run_prototype.py`） | A 股量价因子 + 行业中性化 + Walk-Forward Ridge/LightGBM 融合预测，Top10 调仓 | 原型阶段。PIT 沪深 300（143 期快照 / 593 只联合池 / 293 只后期调出）+ 2018-2026 拉长样本后，冻结参数下 Dev（2018-08-21~2023-12-29）相对 H00300 累计超额 -35.45%，Hold-out（2024-01-02~2026-12-25）累计 -10.08%、相对 H00300 超额 -27.13%。详见 `reports/report.md`。回测数字仍不能当策略有效证据 |

## 验证纪律与口径差异（读结果前先看）

- 两条线的收益数字**不可直接横向比较**：标的、区间、成本口径都不同。
  - ETF 线：佣金万分之 2.5（最低 5 元）、滑点 0.05%、ETF 免印花税；区间 2014-2026，样本外 2024 起封存只验一次（已验，`results/final_done.flag` 防重跑）。
  - ML 线：佣金 0.03%（最低 5 元）、卖出印花税 0.05%、滑点 0.1%；默认下载 2018-01-01 至 2026-12-25，Hold-out 自 2024-01-01 起封存。日常研究用 `--dev-only`，只有 `--run-holdout` 才输出封存期成绩并写入 `reports/experiment_log.json`。主基准默认沪深 300 全收益指数 `H00300`。推荐股票池 `--universe hs300_pit`。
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
│   ├── pit_universe.py        # 历史时点沪深300成分股快照日期、PIT 掩码与统计
│   ├── ashare_provider.py     # A 股数据：baostock 主源，akshare / yfinance 备用，Parquet 本地缓存；动态/PIT 沪深300与行业分类；H00300 全收益基准
│   └── crypto_provider.py     # 加密货币数据提供者占位（第二阶段实现）
├── factors/alpha_factors.py   # 20 个量价因子 + 截面 MAD 去极值 / 行业中性化 / Z-Score / 缺失处理
├── models/ml_predictor.py     # Walk-Forward Ridge + LightGBM 融合预测，OOS IC / Rank IC / ICIR
├── backtest/engine.py         # 周期调仓回测引擎（T+1、100 股、开盘涨跌停、费用与滑点、权重上限）
├── evaluation/
│   ├── metrics.py             # 相对初始净值 1.0 的收益、夏普、索提诺、最大回撤、卡玛、胜率、换手率
│   ├── holdout.py             # Dev / Hold-out 分期评估与实验日志
│   └── report.py              # 净值/回撤图、Rank IC/特征重要性图、Markdown 报告
├── strategies/etf_rotation/   # ETF 择时轮动基线线（独立引擎与报告）
├── docs/audit-2026-12-28.md   # 针对 commit 1c44b9e 的只读审计报告
├── run_prototype.py           # ML 线一键运行入口
├── tests/test_core.py         # 核心规则、无未来函数与回测审计回归测试
├── tests/test_upgrade.py      # 股票池、行业中性化与融合模型测试
├── LICENSE                    # MIT
├── data_cache/                # 行情、成分股、行业与基准缓存（默认不入库）
└── reports/                   # 输出：图表、指标、成交明细、净值
```

## 运行

```bash
cd ai-quant-system  # 克隆后的仓库根目录
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt   # 首次安装
.venv/bin/python run_prototype.py            # 默认 hs300 / 120 只，且默认 --dev-only，不输出 Hold-out 成绩
.venv/bin/python run_prototype.py --universe hs300_pit --dev-only
.venv/bin/python run_prototype.py --universe hs300_pit --run-holdout   # 显式解锁封存样本外，并写实验日志
.venv/bin/python run_prototype.py --universe hs300 --universe-size 120
.venv/bin/python run_prototype.py --universe legacy --universe-size 41
.venv/bin/python run_prototype.py --universe expanded --universe-size 130
.venv/bin/python run_prototype.py --universe hs300 --universe-size 0     # 使用全部沪深300成分
.venv/bin/python run_prototype.py --no-industry-neutralize               # 关闭行业中性化做对比
.venv/bin/python run_prototype.py --ensemble-mode ic                     # 按已实现样本外 Rank IC 动态加权
.venv/bin/python run_prototype.py --ensemble-mode manual --weight-ridge 0.6 --weight-lgb 0.4
.venv/bin/python run_prototype.py --horizon 10 --top-k 8 --refresh
.venv/bin/python -m pytest -q tests          # 单元测试
```

输出位于 `reports/`：`equity_curve.png`、`factor_analysis.png`、`report.md`、`metrics.json`、`daily_nav.csv`、`trades.csv`、`rebalances.csv`、`oos_predictions.csv`、`ic_series.csv`、`retrain_log.csv`、`ensemble_weights.csv`、`industry_map.csv`、`feature_importance.csv`。其中 CSV 默认不入库。

## 命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--market` | `ashare` | 目前仅实现 A 股；加密货币接口仍为第二阶段占位 |
| `--start` / `--end` | `2018-01-01` / `2026-12-25` | 行情下载区间，可任意指定 |
| `--benchmark` | `H00300` | 主基准。`H00300` 为沪深 300 全收益；`000300` 为不含分红的价格指数 |
| `--universe` | `hs300` | `legacy`（41 只龙头）、`expanded`（约 130 只静态扩展池）、`hs300`（当前/指定日沪深 300）、`hs300_pit`（历史时点成分股联合池） |
| `--universe-size` | `120` | 截取股票数量；`<=0` 表示不截取。`legacy` 与 `hs300_pit` 在默认 `120` 时不截取 |
| `--holdout-start` | `2024-01-01` | 封存样本外起始日 |
| `--dev-only` | 默认模式 | 只评估 Hold-out 之前的 Dev 期，不输出封存期成绩 |
| `--run-holdout` | 关闭 | 显式解锁 Dev + Hold-out 分期评估，并追加 `reports/experiment_log.json` |
| `--industry-neutralize` / `--no-industry-neutralize` | 开启 | 截面去极值后按行业去均值，再做 Z-Score |
| `--ensemble-mode` | `equal` | `equal` 等权、`ic` 用已实现 Rank IC、`manual` 手动权重 |
| `--weight-ridge` / `--weight-lgb` | `0.5 / 0.5` | `manual` 模式下的融合权重，内部会归一化 |
| `--cs-norm` | `zscore` | 融合前对两个模型原始预测做截面 Z-Score 或 Rank 百分位 |
| `--horizon` / `--top-k` / `--train-window` | `20 / 10 / 360` | 持有期、持股数、滚动训练窗口 |
| `--min-train-days` | `120` | 开始滚动预测前所需的最少训练交易日 |
| `--max-weight` | `0.15` | 单票权重上限 |
| `--cash` | `1000000` | 初始资金 |
| `--raw-label` | 关闭 | 训练时直接回归超额收益，不做截面排名变换 |
| `--skip-single-model-backtest` | 关闭 | 只回测融合模型，跳过 Ridge / LightGBM 单模型净值对比 |
| `--refresh` | 关闭 | 忽略 Parquet 缓存重新下载行情、成分股、行业与基准 |

## 数据

- 数据源：股票日线以 baostock 为主（免费、真实历史行情），失败时依次尝试 akshare、yfinance；行情全部失败会直接报错，不会生成模拟数据。
- 股票池：`--universe hs300` 仍通过 `baostock.query_hs300_stocks()` 拉取当前/指定日成分；`--universe hs300_pit` 按调样与月度时点拉取历史快照，缓存为 `data_cache/ashare_hs300_pit.parquet`。任意交易日 `t` 只使用生效日 `<= t` 的最近一期名单，联合池包含后来被调出甚至退市的股票。`--universe hs300` 与 `--universe legacy` 保持向后兼容。
- 行业：`baostock.query_stock_industry()` 写入 `data_cache/ashare_industry.parquet`；缺失或空行业归为 `Other`，并可用静态快照补齐。
- 区间：默认下载 2018-01-01 至 2026-12-25；实际交易日以基准日历为准。架构支持任意起止日期与完整历史成分股联合池。
- 因子与标签使用前复权价格；回测成交使用不复权真实价格（保证 100 股一手与最低 5 元佣金真实），持仓盯市使用前复权价格相对变化（近似含分红再投资）。
- 主基准默认 `H00300`（沪深 300 全收益指数，含分红再投资）。baostock 只提供 `sh.000300` 价格指数，不提供 H 开头全收益代码；全收益序列通过 akshare `index_hist_csindex("H00300")` 拉取，并按 `000300` 交易日历对齐。报告同时给出 `000300` 价格指数作为对照，避免把含分红策略与不含分红指数静默混比。若全收益拉取失败，主基准回退 `000300`，并在报告中写明口径不一致。

## 截面预处理与行业中性化

每个交易日独立处理，只使用当日截面因子和静态/历史已知行业映射。若启用 PIT 股票池，当日不在池的股票不进入截面统计：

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
- 开盘成交时的涨跌停过滤只使用当日 `open` 与前收盘 `preclose`：`open >= preclose * (1 + lim) - tol` 视为开盘涨停不可买，`open <= preclose * (1 - lim) + tol` 视为开盘跌停不可卖。开盘撮合不读取当日 `high`、`low`、`close` 或收盘 `pct_chg`。
- PIT 股票池：某股票在加入指数之前，不参与因子截面统计、模型训练或买入候选；已持有股票若被调出指数，在下一次调仓日允许正常卖出清仓（只要未停牌/未开盘跌停），不再继续买入。

## Dev / Hold-out 封存纪律

- 默认 Hold-out 起始日为 `2024-01-01`，此前为 Dev 开发验证期。
- 日常调参使用 `--dev-only`（未指定 `--run-holdout` 时也按该模式运行）：回测与评估严格截止在 `holdout_start` 之前，不输出 Hold-out 成绩。
- `--run-holdout` 才执行一次冻结参数的 Dev + Hold-out 分期评估。报告与图表分别给出两期相对 `H00300` 的绩效和 Rank IC，并附 `000300` 价格指数对照；净值图用竖向虚线标出 Hold-out Start。
- 每次 Hold-out 运行的参数、时间、股票池与结果追加写入 `reports/experiment_log.json`，尝试次数可审计。本次升级不根据 Hold-out 表现改因子、超参或调仓周期。
- 当前冻结参数 PIT 结果（未调参）：Dev 期 Ensemble Rank IC 0.048，策略累计 -24.23%，H00300 +17.38%；Hold-out 期 Rank IC 0.030，策略累计 -10.08%，H00300 +23.39%。同期 000300 价格指数 Dev +5.02%、Hold-out +13.75%，仅作对照。

## 回测记账与绩效口径

- 买入现金按含滑点成交价 `qty * open * (1 + slippage) + commission` 扣除；新增持仓市值按不含滑点的开盘价 `qty * open` 记账。买入滑点因此立即从组合净值中扣除，与卖出滑点对称。
- 开盘新买入的仓位在买入当日只按开盘→收盘涨跌幅盯市，不把前收→开盘的隔夜跳空计入新仓。
- 净值从初始资金对应的 `1.0` 起算。总收益、年化收益、波动率、夏普、索提诺、日胜率、最大回撤和交易日计数都包含首日建仓成本与首日盈亏。
- 基准锚定回测首日前一交易日收盘，与策略从 `1.0` 起步的时间窗口对齐。
- 默认保留 2% 现金缓冲；Top 10 等权时单票目标权重约为 9.8%，因此 15% 上限在默认配置下通常不会触发。

## 默认策略配置

- 模型：每个重训日同时拟合 Ridge 与 LightGBM；对两者原始截面预测分别做 Z-Score（或 Rank）后再加权融合。默认等权 `0.5 / 0.5`。
- 滚动训练窗口最多 360 个交易日；`min_train_days=120`，因此早期重训窗口会从 120 日逐步扩张到 360 日。每 H 日重训。
- H = 20 个交易日，每 20 个交易日调仓，等权买入融合分数最高的 Top 10，单票权重上限 15%。
- 成本：双边佣金 0.03%（最低 5 元）、卖出印花税 0.05%、滑点 0.1%。
- 报告同时给出 Ridge、LightGBM、Ensemble 的样本外 IC / Rank IC / ICIR，以及三者与主基准的回测净值对比。

## 第二阶段：接入加密货币

1. 在 `data/crypto_provider.py` 中实现 `CryptoDataProvider.get_daily_bars / get_benchmark`，通过 ccxt 或交易所公开 K 线接口拉取数据，调用 `normalize_ohlcv` 输出统一列，并写入 `data_cache/`。
2. 使用 `CRYPTO_CONFIG`：T+0、无涨跌停、允许小数下单、可做空、7×24，年化按 365 天。回测引擎已根据 `settlement_days`、`lot_size/allow_fractional`、`price_limit` 分支处理这些差异。
3. 因子、滚动训练、评估模块与市场无关，可直接复用；加密货币没有行业分类时保持 `--no-industry-neutralize` 即可。截面标的较少时，可改为时序预测或多周期（小时级）数据。
4. 当前 `run_prototype.py --market` 仅接受 `ashare`。接入加密货币后，再扩展 CLI 选择数据提供者与市场配置。`MarketConfig`、`BaseDataProvider` 接口保持不变。

## 局限性

- `--universe hs300` 仍是当前/指定日成分快照；研究时应使用 `--universe hs300_pit`。行业分类取最新/静态映射，未重建完整历史行业变迁。
- Hold-out 一旦多次运行就会被消耗；实验日志只记录次数，不阻止重复解锁。
- 未做市值中性化，未模拟成交量约束与冲击成本。
- 回测结果不代表未来收益，不构成投资建议。
