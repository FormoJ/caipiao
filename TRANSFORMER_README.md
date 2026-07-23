# Transformer 当期预测操作指南

本指南对应 Transformer v2。它是固定基数集合模型：输入最近 16 期历史，
输出下一期前区 35 个、后区 12 个号码的边际分数，再生成 5 注互不相同且
严格满足“前区 5 个、后区 2 个”的组合。

> 本项目用于验证模型能否跑赢随机基线，不承诺提高中奖概率，不构成购彩建议。

## 1. 首次安装

要求 Python 3.11 或更高版本。以下命令都在项目根目录执行。

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
```

### Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt
```

## 2. 首次初始化全部开奖数据

```powershell
python -m backend.src.scraper.fetch_history --full
```

数据保存到 `data/daletou.db`。全量模式从首期 `07001` 开始抓取，写库使用
按期号 upsert，重复执行不会产生重复期号。

检查数据库范围：

```powershell
python -c "import sqlite3; c=sqlite3.connect('data/daletou.db'); print(c.execute('select count(*),min(issue),max(issue),min(draw_date),max(draw_date) from draws').fetchone())"
```

## 3. 日常增量更新开奖

```powershell
python -m backend.src.scraper.fetch_history
```

默认读取数据库最新期号，只请求下一期及之后的数据。500彩票网页面访问或
解析失败时会自动切换到中国体彩官方 API；官方分页到达旧期号后立即停止。

如果发现历史断档，再执行一次 `--full`，因为普通增量模式只补最新期之后的数据。

## 4. 一条命令预测下一期 5 注

假设数据库最新开奖为 `26082`，下一期是 `26083`：

```powershell
python -m backend.src.tasks.predict_transformer 26083
```

这条命令会依次完成：

1. 增量抓取最新开奖；
2. 校验输入必须是数据库最新开奖的下一期，拒绝历史期和任意远期期号；
3. 检查 `data/transformer_state.pt`；
4. 没有兼容 checkpoint 时全量训练；有新开奖时增量微调；已经最新时跳过训练；
5. 只做一次网络前向推理，生成 5 注不同的 5+2 组合；
6. 以 `model=transformer`、`model_version=2` 写入 `predictions` 表并打印结果。

首次全量训练会使用严格的时间顺序切分：前 70% 训练、随后 15% 验证早停、
最后 15% 只报告一次独立测试指标。选定 epoch 后再用全部可见历史重训生产模型。

## 5. 常用选项

数据已经手动更新，或当前处于离线环境：

```powershell
python -m backend.src.tasks.predict_transformer 26083 --skip-update
```

覆盖该期已有的 5 注预测：

```powershell
python -m backend.src.tasks.predict_transformer 26083 --force
```

`--force` 只覆盖该期号码，不强制重训模型。checkpoint 落后时，模型本身会自动
增量更新。

生成新预测后同时走项目通知通道：

```powershell
python -m backend.src.tasks.predict_transformer 26083 --notify
```

## 6. 开奖后的持续增量更新

新期开奖进入数据库后，再预测下一期即可：

```powershell
python -m backend.src.scraper.fetch_history
python -m backend.src.tasks.predict_transformer 26084 --skip-update
```

模型会先对新增期开奖记录更新前指标，再使用“新增样本 + 最近 128~512 个回放
样本”微调。权重和权威元数据原子写入同一个 checkpoint，便于持续更新且避免
中途退出造成权重/元数据错配。

## 7. 严格回测

只回测 Transformer 最近 20 期：

```powershell
python -m backend.src.tasks.backtest --start -20 --only transformer
```

回测使用 isolated 模式：不会读取或修改生产 Transformer/LSTM/XGBoost 权重。
目标期 `i` 的预测只能看到 `i-1` 及更早开奖。Transformer v2 结果使用模型版本
字段与旧版泄漏结果隔离。

## 8. 测试与产物

运行测试：

```powershell
$env:CUDA_VISIBLE_DEVICES=""
$env:OMP_NUM_THREADS="1"
python -m pytest backend\tests -q --durations=10
```

关键产物：

| 文件 | 作用 |
| --- | --- |
| `data/daletou.db` | 开奖、预测和回测结果 |
| `data/transformer_state.pt` | 权重和权威训练元数据 |
| `data/transformer_meta.json` | 方便人工查看的元数据镜像 |
| `data/export/*.json` | 前端数据 |

生成图表和前端 JSON：

```powershell
python -m backend.src.export.chart --predict-issue 26083
python -m backend.src.export.to_json
```

## 9. 如何理解验证结果

随机选号单注的理论平均命中数约为：

```text
前区：5 × 5 / 35 = 0.7143
后区：2 × 2 / 12 = 0.3333
合计：1.0476
```

训练 loss 下降只说明模型拟合了历史数据。是否有效必须看未参与训练/早停的
独立测试集，以及长期无泄漏 walk-forward 是否显著跑赢随机基线。
