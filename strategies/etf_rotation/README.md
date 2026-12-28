# AI 量化交易系统 MVP：指数/ETF 择时轮动回测

项目维护者的个人项目。先回测学习、不上真钱。方案见 `项目方案（未入仓）`，
过程与所有失败尝试见 `实验日志.md`，结果见 `reports/回测报告.md`。

## 策略一句话

5 只 ETF（沪深300 / 中证500 / 创业板 / 红利 / 黄金）里，每周五收盘后看谁过去 60 天涨得猛、
且价格站在 60 日均线之上，买前 2 名各半仓，下周一开盘成交；都不合格就空仓。
参数只有 3 个：60 天回望、60 天均线、持有 2 只（`config.json`）。

## 快速复现

```bash
cd strategies/etf_rotation  # 在仓库根目录执行
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 数据（已缓存于 data/raw/，一般不用重拉；重拉注意东财限流，脚本自带间隔与停手机制）
.venv/bin/python scripts/fetch_sina.py       # 新浪不复权 + 沪深300指数
.venv/bin/python scripts/fetch_em.py         # 东财后复权（回测主数据）
.venv/bin/python scripts/data_check.py       # 数据质量检查

# 规则实测（13项断言）
.venv/bin/python scripts/test_rules.py

# 样本内回测（2014-2023，含敏感性40/80与成本翻倍）
.venv/bin/python scripts/run.py insample

# 全区间 + 样本外验收（2024起，只许跑一次，有 flag 防重复）
.venv/bin/python scripts/run.py final
```

注意：下载 RQAlpha bundle 时若 /tmp 空间不足，需设 `TMPDIR` 指向大空间目录；
本版回测未使用 RQAlpha bundle（原因见实验日志步骤1），用自写透明引擎 `scripts/engine.py`。

## 目录

- `config.json` — 全部参数（池子、策略、成本、区间）
- `scripts/engine.py` — 撮合引擎（T+1/涨跌停/停牌/佣金/滑点/整手，逐条可验）
- `scripts/run.py` — 回测入口（insample / final）
- `scripts/test_rules.py` — 规则实测
- `scripts/fetch_*.py`、`scripts/data_check.py` — 数据拉取与核对
- `data/raw/` — 原始数据缓存（新浪不复权、东财后复权、指数）
- `results/` — 净值曲线、成交记录、指标 JSON、QuantStats HTML 报告
- `实验日志.md` — 只许追加的实验记录
- `reports/回测报告.md` — 结论报告（假设/成本/样本内与样本外/缺陷）

## 纪律

不上真钱、不接券商、不买付费数据、LLM 不进信号层。样本外只验一次。
上真钱前须过三道门（见方案文件），当前在门1（回测）阶段。

## 入仓说明（2026-12-28）

- 原始行情缓存（`data/raw/`）、净值/成交大 CSV、QuantStats HTML、净值图 PNG 未入仓：
  数据可由 `scripts/fetch_*.py` 重拉（注意数据源限流）；图表与大文件保留在维护者本地。
- `results/final_done.flag` 已入仓：样本外 final 已于 2026-12-28 验过一次，
  克隆后不要删除 flag 重跑 final（纪律：样本外只验一次）。
- 本策略与仓库根目录的 ML 因子线是两套独立引擎、成本口径不同（见仓库 README），
  后续修完 ML 线会计口径后再定唯一核心引擎。
