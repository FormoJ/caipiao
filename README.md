# 大乐透多模型预测实验室

这是一个面向算法研究与工程实践的大乐透实验项目：抓取真实历史开奖，运行 9 类预测模型，用严格的 walk-forward（向前滚动）方式回测，并把统计结果导出到 Vue 3 前端。

> **结论先行：目前没有证据表明任何模型可以稳定预测彩票。**  
> 项目的价值是用可复现的数据、隔离的回测和长期统计，检验“冷热号”“号码记忆”“深度学习能发现规律”等假设，而不是提供中奖承诺。

Transformer v2 的当期预测操作手册见 [TRANSFORMER_README.md](./TRANSFORMER_README.md)。

## 当前仓库快照

以下数字对应仓库内 2026-07-22 的数据快照，后续运行增量抓取后会继续变化。

| 项目 | 当前状态 |
|---|---|
| 历史开奖 | 2,900 期 |
| 期号范围 | 07001—26082 |
| 日期范围 | 2007-05-30—2026-07-22 |
| 模型数量 | 9 个 |
| Transformer | v2，完整训练至 26082 |
| Transformer 输入 | 最近 16 期，每期 68 维 |
| Transformer 输出 | 当期生产预测 5 注；公平回测 1 注 |
| 修复验证 | 15 项测试通过 |

开奖数据完整不等于所有模型的历史回测都已补齐。尤其是 LSTM / Transformer 升级到 v2 后，旧版本结果不会混入新统计，深度模型的历史记录需要由接力回测逐步重算。

## 系统数据流

```mermaid
flowchart LR
    A["500 彩票网主源"] --> C["增量/全量抓取"]
    B["中国体彩官方 API 备用源"] --> C
    C --> D["SQLite：data/daletou.db"]
    D --> E["9 个模型预测"]
    D --> F["严格 walk-forward 回测"]
    E --> G["评估与显著性统计"]
    F --> G
    G --> H["data/export/*.json"]
    G --> I["data/img/*.png"]
    H --> J["Vue 3 前端 / GitHub Pages"]
```

数据库和导出产物是项目的状态存储。它们被提交到 Git 是有意设计：工作流通过 Git 续跑，前端通过 `raw.githubusercontent.com` 读取 JSON 和图片。不要把 `data/daletou.db`、`data/export/`、`data/img/` 或生产模型权重加入 `.gitignore`。

## 9 个模型

| 模型 | 实现思路 | 主要检验的问题 |
|---|---|---|
| `random` | 均匀随机抽取合法 5+2 组合 | 所有模型都必须比较的随机基线 |
| `frequency` | 按历史频率加权 | “冷热号”是否有长期优势 |
| `bayesian` | 用贝叶斯后验平滑号码概率 | 统计先验是否比简单频率稳定 |
| `markov` | 统计相邻开奖之间的转移关系 | 开奖是否存在短期“记忆” |
| `xgboost` | 对滑动窗口特征逐号码分类 | 树模型能否提取非线性模式 |
| `lstm` | 多热向量序列建模 | 循环网络能否学习时序关系 |
| `transformer` | 固定基数集合建模与自注意力 | 跨期注意力是否优于随机基线 |
| `genetic` | 以历史统计目标演化号码组合 | 搜索“历史最优组合”是否有效 |
| `ensemble` | 汇总多个模型的归一化投票 | 模型共识是否优于单模型 |

Transformer 生产预测会给出 5 注，其他模型默认 1 注。集成模型会先按每个来源模型的注数归一化投票，因此 Transformer 不会因为输出 5 注而天然获得 5 倍权重。

## Transformer v2 如何实现

### 输入与网络

每个时间步表示一期开奖，共 68 维：

- 35 维前区 multi-hot；
- 12 维后区 multi-hot；
- 7 维星期特征；
- 12 维月份特征；
- 2 维销售额与奖池特征，经过 `log1p` 缩放。

模型读取最近 16 期，使用约 2.2 万参数的轻量 Transformer：

- `d_model=32`；
- 4 个注意力头；
- 2 层 Encoder；
- 前馈层维度 64；
- dropout 0.1；
- CLS 表示接两个输出头，分别产生 35 个前区与 12 个后区的 logits。

### 训练目标与合法号码约束

训练损失不是把开奖误当作普通 47 类单选分类，而是组合以下目标：

- 按真实正负样本比例平衡的 BCE；
- 固定基数集合排序损失；
- Dice 重叠约束；
- 前区恰好 5 个、后区恰好 2 个的基数约束。

推理时始终生成合法的 5+2 组合。第一注使用确定性 Top-K；其余注使用可复现的 Gumbel Top-K 增加组合多样性。

### 时间切分、增量训练与 checkpoint

- 样本按时间顺序切为 70% 训练、15% 验证、15% 测试；
- 早停只看验证集，测试集在模型选择完成后评估一次；
- 完整训练默认 20 个 epoch，增量训练默认 6 个 epoch；
- 增量更新使用新期开奖加 128—512 条历史回放，减少灾难性遗忘；
- 更新前先记录 prequential 指标，避免只展示“看过答案之后”的训练结果；
- checkpoint v2 同时保存权重、模型配置、训练期号和历史指纹，并以原子方式写入；
- 配置不兼容、历史指纹不一致或来自未来的 checkpoint 会被拒绝。

当前 `data/transformer_meta.json` 的独立测试集有 433 个样本，平均前区命中 0.6744、后区命中 0.3695。均匀随机一注的理论期望分别约为 0.7143 和 0.3333；这组有限样本没有证明 Transformer 优于随机。

更详细的安装、更新、参数和命令说明见 [TRANSFORMER_README.md](./TRANSFORMER_README.md)。

## 数据获取

抓取器位于 `backend/src/scraper/fetch_history.py`：

1. 优先请求 500 彩票网，一次获取所需期号范围；
2. 请求失败、页面结构变化或解析得到 0 条时，自动改用中国体彩官方 API；
3. 官方 API 按页抓取，并在越过所需期号范围后提前停止；
4. 数据以期号 upsert，重复运行不会产生重复开奖。

首次初始化全部历史数据：

```bash
python -m backend.src.scraper.fetch_history --full
```

日常只抓取数据库最新期号之后的数据：

```bash
python -m backend.src.scraper.fetch_history
```

当前历史数据审计中有 10 期上游销售额缺失，数据库以 0 保存；对应奖池值存在。这里的 0 表示“源站未提供或未解析到”，不能解释为真实销售额为零。

## 本地快速开始

建议使用 Python 3.11。以下命令都从仓库根目录执行。

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
```

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
```

安装依赖后，先增量同步数据：

```bash
python -m backend.src.scraper.fetch_history
```

### 一条命令生成 Transformer 当期 5 注

```bash
python -m backend.src.tasks.predict_transformer 26083
```

`26083` 是当前数据快照的下一期示例。实际使用时应填写数据库最新期开奖之后的下一期五位期号。该命令默认会：

1. 增量抓取开奖；
2. 检查目标是否确实是下一期；
3. 首次完整训练或基于新数据增量更新；
4. 生成 5 注合法号码并写入数据库。

常用选项：

```bash
# 已经手动更新过数据，不再联网
python -m backend.src.tasks.predict_transformer 26083 --skip-update

# 覆盖该期已有的 Transformer 预测
python -m backend.src.tasks.predict_transformer 26083 --force

# 新生成预测后发送已配置的通知
python -m backend.src.tasks.predict_transformer 26083 --notify
```

目标期号不是紧邻下一期时，命令会直接拒绝，避免误把历史期号或远期号写成当期预测。

### 运行全部模型

```bash
# 自动计算下一期，预测前增量抓取，不发送通知
python -m backend.src.tasks.predict --update-data --no-notify

# 仅运行指定模型
python -m backend.src.tasks.predict --model transformer,xgboost --no-notify
```

### 启动前端

```bash
cd frontend
npm install
npm run dev
```

默认开发地址为 `http://localhost:5173`。

## 严格 walk-forward 回测

评估历史第 `i` 期时，只允许模型看到 `i-1` 期及更早的数据。当前统一最小起点为索引 528，它由 Transformer 的 16 期窗口和至少 512 个训练样本共同决定。

生产模型与回测模型严格隔离：

- Transformer / LSTM 回测使用隔离 checkpoint；
- XGBoost 回测使用隔离缓存；
- 回测工作流不会提交回测生成的深度模型权重；
- `predictions` 和 `results` 都记录 `model_version`，v1 与 v2 不会混算；
- 每个模型每期固定回测 1 注，保证命中率和投入产出可比。

常用命令：

```bash
# 最近 200 期，已有同版本结果会自动跳过
python -m backend.src.tasks.backtest --start -200

# 只回测指定模型
python -m backend.src.tasks.backtest --start -200 --only transformer

# 设置本轮时间预算，到期后在期号边界正常退出并写进度
python -m backend.src.tasks.backtest --start -200 --time-budget-seconds 3600
```

`--force` 会删除目标期号和模型已有的预测/结果后重算，只应在明确需要覆盖历史结果时使用。自动接力必须保持 `force=false`，否则会反复重算。

回测进度写入 `data/.backtest_state.json`。幂等续跑依赖数据库中同一期、同模型、同版本的预测和评估记录；不要破坏 `(issue, model, ticket_idx)` 的唯一语义。

## GitHub Actions 事件链

项目保留了多个 cron 作为兜底，但业务主链不依赖 GitHub schedule 准时执行。当前调度逻辑是：

```mermaid
flowchart TD
    A["heartbeat.yml：检查最近 3 小时是否有 backtest"] --> B["backtest.yml：60 分钟时间预算"]
    B --> C{"回测是否补齐？"}
    C -- "否" --> B
    C -- "是" --> D{"当前是否为开奖日守望时段？"}
    D -- "否" --> A
    D -- "周一/三/六 18:00 后" --> B
    B --> E{"北京时间 ≥ 21:30？"}
    E -- "是" --> F["evaluate.yml：抓开奖、评估、开奖通知"]
    F --> G["predict.yml：增量训练并预测下一期"]
    F --> H["backtest.yml：把新期开奖纳入回测"]
```

关键约束：

- `backtest.yml` 默认单轮预算 3,600 秒，job 上限 355 分钟；
- 未完成时自动 dispatch 下一轮，并依赖 `concurrency: cancel-in-progress: false` 排队；
- 导出、绘图、运行日志、提交进度和通知等后置步骤使用 `if: always()`；
- workflow 必须保留 `contents: write` 和 `actions: write`；
- 每轮会检查开奖数据新鲜度，超过 4 天未更新时发送告警；
- `reflect.yml` 根据运行日志识别重复故障，只更新维护文档，并可在受控白名单内恢复心跳。

心跳中断时可手动恢复：

```bash
gh workflow run heartbeat.yml
```

也可以直接启动回测链：

```bash
gh workflow run backtest.yml \
  -f start=-200 \
  -f force=false \
  -f models=all \
  -f auto_continue=true \
  -f time_budget_seconds=3600
```

## 数据库与产物

| 路径 | 用途 |
|---|---|
| `data/daletou.db` | 开奖、预测和评估结果的单一事实源 |
| `data/export/history.json` | 历史开奖 |
| `data/export/predictions.json` | 各期各模型预测 |
| `data/export/stats.json` | 聚合表现 |
| `data/export/significance.json` | 与随机基线相关的显著性统计 |
| `data/export/frequency.json` | 号码频率 |
| `data/export/meta.json` | 前端数据元信息 |
| `data/img/*.png` | 当期预测、开奖评估和长期趋势图 |
| `data/lstm_state.pt` | LSTM 生产权重 |
| `data/transformer_state.pt` | Transformer v2 生产权重 |
| `data/transformer_meta.json` | Transformer 配置、训练边界、指纹和评估指标 |
| `data/.backtest_state.json` | 接力回测进度 |
| `docs/RUN_LOG.jsonl` | 工作流运行后追加的结构化事实日志 |

数据库核心表：

- `draws`：`issue` 为主键，保存日期、5 个前区、2 个后区、销售额和奖池；
- `predictions`：按 `(issue, model, ticket_idx)` 唯一；
- `results`：使用相同组合唯一，保存前后区命中、奖级和奖金；
- `model_version` 用于阻止不兼容模型结果混入统计。

导出前端 JSON 和图表：

```bash
python -m backend.src.export.to_json
python -m backend.src.export.chart
```

## 目录结构

```text
backend/
  requirements.txt
  src/
    config.py               # 模型列表、版本、超参数、回测起点、奖金表
    db/                     # SQLite 初始化、连接与 schema 迁移
    scraper/                # 全量/增量开奖抓取
    models/                 # 9 个模型的统一 predict 接口
    tasks/                  # predict / evaluate / backtest / 通知任务
    export/                 # DB → JSON / PNG
    analytics/              # 统计分析
    utils/                  # 通知、运行日志、反思与公共工具
  tests/
frontend/                   # Vue 3 + Vite + ECharts
data/                       # 数据库、导出文件、图表、生产权重、回测状态
docs/                       # 运行日志、已知问题和维护说明
.github/workflows/
  predict.yml
  evaluate.yml
  backtest.yml
  heartbeat.yml
  deploy-frontend.yml
  reflect.yml
```

`backend/src/config.py` 是模型名、模型版本、注数、Transformer 超参数、最小回测起点和奖金映射的单一配置源。修改这些语义时，应同时检查数据库迁移、旧结果兼容性和导出统计。

## 测试

```bash
python -m pytest backend/tests -q
```

本次 Transformer v2 与回测隔离修复覆盖的重点包括：

- 数据增量更新与主备源降级；
- 目标期号与跨年份期号推进；
- 固定 5+2 输出及 5 注多样性；
- checkpoint 兼容性与历史指纹；
- 生产/回测权重隔离；
- 模型版本迁移与旧结果清理；
- 集成投票按注数归一化。

## 通知

`backend/src/utils/notifier.py` 会向所有已配置通道广播；没有配置时静默跳过。本地使用环境变量，GitHub Actions 使用同名 Secrets：

| 通道 | 必需变量 |
|---|---|
| Server 酱 | `SERVERCHAN_SENDKEY` |
| 企业微信群机器人 | `WEWORK_WEBHOOK` |
| PushPlus | `PUSHPLUS_TOKEN` |
| ntfy | `NTFY_TOPIC`，可选 `NTFY_SERVER` |
| Bark | `BARK_KEY`，可选 AES key/IV 与自建服务器 |

私密配置只放环境变量或仓库 Secrets，不要提交到代码或工作流命令日志。

## 如何解读结果

一注均匀随机号码的理论平均命中数为：

- 前区：`5 × 5 / 35 ≈ 0.7143`；
- 后区：`2 × 2 / 12 ≈ 0.3333`。

判断一个模型是否“有效”，不能只看某一期中奖、训练 loss 或单次测试集均值。至少需要：

1. 无未来信息泄漏的长期 walk-forward 结果；
2. 与等成本随机基线比较；
3. 同时报告样本量、置信区间和多重比较影响；
4. 在新的、未参与选择的数据上持续复现。

当前 Transformer v2 的独立测试结果没有显示稳定优势。即使未来某段时间短期领先，也应先视为随机波动，直到长期统计给出足够证据。

## 维护文档

- [Transformer 当期预测指南](./TRANSFORMER_README.md)
- [项目维护说明](./docs/README.md)
- [已知问题](./docs/KNOWN_ISSUES.md)
- [AI 协作约定](./AGENTS.md)

## 免责声明

彩票是负期望博彩。本项目仅供算法研究、软件工程和数据可视化展示，不构成任何购买、投资或收益建议。未成年人禁止购买彩票；请理性娱乐、量力而行。

## License

MIT
