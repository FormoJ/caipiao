"""
全局配置
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "daletou.db"
EXPORT_DIR = DATA_DIR / "export"

DATA_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

FRONT_MIN = 1
FRONT_MAX = 35
FRONT_COUNT = 5
BACK_MIN = 1
BACK_MAX = 12
BACK_COUNT = 2

# Walk-forward 公平比较仍保持每个模型每期 1 注；Transformer 的生产预测
# 单独输出 5 注，避免把全库回测成本和统计口径无意放大 5 倍。
TICKETS_PER_DRAW = 1
TRANSFORMER_TICKETS_PER_DRAW = 5
TICKET_PRICE = 2

# 用于频率/遗传/组合筛选等「看历史」逻辑：>= 当前库中期数即等价于全量反哺
MAX_HISTORY_WINDOW = 100_000

# LSTM 增量微调时，除新期外额外回放的最多期数（越大越贴近「全历史记忆」）
LSTM_INCREMENTAL_REPLAY_MAX = 2500

# 序列模型 / XGBoost 使用的过去期数（与各模型 WINDOW 常量保持一致）
SEQUENCE_FEATURE_WINDOW = 10

# 2,900 期数据上，各号码 8~96 期滞后相关都接近采样噪声，没有证据支持
# 长上下文。采用 16 期（约 5 周）和约 2.2 万参数的轻量 Encoder，避免旧版
# 96 维、3 层、24.6 万参数在小样本上过拟合。
TRANSFORMER_SEQUENCE_WINDOW = 16
TRANSFORMER_D_MODEL = 32
TRANSFORMER_NHEAD = 4
TRANSFORMER_NLAYERS = 2
TRANSFORMER_FF_DIM = 64
TRANSFORMER_DROPOUT = 0.10
TRANSFORMER_BATCH_SIZE = 64
TRANSFORMER_FULL_EPOCHS = 20
TRANSFORMER_INCREMENTAL_EPOCHS = 6
TRANSFORMER_VALIDATION_RATIO = 0.15
TRANSFORMER_TEST_RATIO = 0.15
TRANSFORMER_EARLY_STOPPING_PATIENCE = 4
TRANSFORMER_MIN_TRAIN_SAMPLES = 512
TRANSFORMER_LR_FULL = 5e-4
TRANSFORMER_LR_INCREMENTAL = 2e-4
TRANSFORMER_WEIGHT_DECAY = 1e-4

# Walk-forward 回测：历史表中「第一期被评估目标」的最小行索引（0-based）。
# 评估第 i 行时 past = iloc[:i]。Transformer 还需要独立的时序验证集，
# 所以至少保留 WINDOW + MIN_TRAIN_SAMPLES 期历史作为上下文。
BACKTEST_MIN_START_INDEX = max(
    SEQUENCE_FEATURE_WINDOW + 1,
    TRANSFORMER_SEQUENCE_WINDOW + TRANSFORMER_MIN_TRAIN_SAMPLES,
)

PRIZE_TABLE = {
    (5, 2): ("一等奖", 10_000_000),
    (5, 1): ("二等奖", 300_000),
    (5, 0): ("三等奖", 10_000),
    (4, 2): ("四等奖", 3_000),
    (4, 1): ("五等奖", 300),
    (3, 2): ("六等奖", 200),
    (4, 0): ("七等奖", 100),
    (3, 1): ("八等奖", 15),
    (2, 2): ("八等奖", 15),
    (3, 0): ("九等奖", 5),
    (1, 2): ("九等奖", 5),
    (2, 1): ("九等奖", 5),
    (0, 2): ("九等奖", 5),
}

MODELS = [
    "random",
    "frequency",
    "bayesian",
    "markov",
    "xgboost",
    "lstm",
    "transformer",
    "genetic",
    "ensemble",
]

MODEL_LABELS = {
    "random": "随机基线",
    "frequency": "频率统计",
    "bayesian": "贝叶斯",
    "markov": "马尔可夫链",
    "xgboost": "XGBoost",
    "lstm": "LSTM 神经网络",
    "transformer": "Transformer",
    "genetic": "遗传算法",
    "ensemble": "集成投票",
}

# 写入 predictions/results 的实现版本。回测幂等检查同时校验版本，保证算法
# 修复后不会误把旧结果当成已完成。未列出的模型默认版本为 1。
MODEL_VERSIONS = {
    "lstm": 2,
    "transformer": 2,
}
