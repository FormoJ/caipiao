"""
Transformer 集合预测模型。

模型把连续多期开奖编码为序列，预测下一期 35 个前区号码和 12 个后区号码
的边际分数。训练采用按时间切分的验证集、类别平衡 BCE、集合排序损失和
5+2 数量约束；推理阶段用无放回 Gumbel Top-K 生成严格合法且可复现的票。

生产预测使用 data/transformer_state.pt 做增量更新；回测必须创建
``checkpoint_mode="isolated"`` 的实例，禁止读取或覆盖生产 checkpoint。
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..config import (
    BACK_COUNT,
    BACK_MAX,
    BACK_MIN,
    DATA_DIR,
    FRONT_COUNT,
    FRONT_MAX,
    FRONT_MIN,
    MODEL_VERSIONS,
    TRANSFORMER_BATCH_SIZE,
    TRANSFORMER_D_MODEL,
    TRANSFORMER_DROPOUT,
    TRANSFORMER_EARLY_STOPPING_PATIENCE,
    TRANSFORMER_FF_DIM,
    TRANSFORMER_FULL_EPOCHS,
    TRANSFORMER_INCREMENTAL_EPOCHS,
    TRANSFORMER_LR_FULL,
    TRANSFORMER_LR_INCREMENTAL,
    TRANSFORMER_NHEAD,
    TRANSFORMER_NLAYERS,
    TRANSFORMER_SEQUENCE_WINDOW,
    TRANSFORMER_TEST_RATIO,
    TRANSFORMER_VALIDATION_RATIO,
    TRANSFORMER_WEIGHT_DECAY,
)
from .base import BaseModel, Ticket

CKPT_PATH = DATA_DIR / "transformer_state.pt"
META_PATH = DATA_DIR / "transformer_meta.json"

FRONT_DIM = FRONT_MAX - FRONT_MIN + 1
BACK_DIM = BACK_MAX - BACK_MIN + 1
NUMBER_DIM = FRONT_DIM + BACK_DIM
EXTRA_DIM = 7 + 12 + 2
INPUT_DIM = NUMBER_DIM + EXTRA_DIM
TARGET_DIM = NUMBER_DIM

WINDOW = TRANSFORMER_SEQUENCE_WINDOW
D_MODEL = TRANSFORMER_D_MODEL
NHEAD = TRANSFORMER_NHEAD
NLAYERS = TRANSFORMER_NLAYERS
FF_DIM = TRANSFORMER_FF_DIM
DROPOUT = TRANSFORMER_DROPOUT
EPOCHS_FULL = TRANSFORMER_FULL_EPOCHS
EPOCHS_INCR = TRANSFORMER_INCREMENTAL_EPOCHS
BATCH_SIZE = TRANSFORMER_BATCH_SIZE
LR_FULL = TRANSFORMER_LR_FULL
LR_INCR = TRANSFORMER_LR_INCREMENTAL
WEIGHT_DECAY = TRANSFORMER_WEIGHT_DECAY
VALIDATION_RATIO = TRANSFORMER_VALIDATION_RATIO
TEST_RATIO = TRANSFORMER_TEST_RATIO
EARLY_STOPPING_PATIENCE = TRANSFORMER_EARLY_STOPPING_PATIENCE

MODEL_VERSION = MODEL_VERSIONS["transformer"]
TRAIN_SEED = 20260722
INCREMENTAL_REPLAY_MIN = 128
INCREMENTAL_REPLAY_MAX = 512

MODEL_CONFIG: Dict[str, object] = {
    "version": MODEL_VERSION,
    "feature_version": 2,
    "window": WINDOW,
    "input_dim": INPUT_DIM,
    "target_dim": TARGET_DIM,
    "d_model": D_MODEL,
    "nhead": NHEAD,
    "nlayers": NLAYERS,
    "ff_dim": FF_DIM,
    "dropout": DROPOUT,
    "loss_version": 2,
    "amount_scaling": "log1p_1e9_clip1.25",
    "split": [1.0 - VALIDATION_RATIO - TEST_RATIO, VALIDATION_RATIO, TEST_RATIO],
}
MODEL_SIGNATURE = hashlib.sha256(
    json.dumps(MODEL_CONFIG, sort_keys=True).encode("utf-8")
).hexdigest()[:16]


def _set_training_seed(seed: int = TRAIN_SEED) -> None:
    """
    固定训练随机源，保证相同数据和配置下结果可复现。

    @param seed 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_multihot(front: list, back: list) -> np.ndarray:
    """
    将一期开奖结果编码为 47 维 multi-hot 标签。

    @param front 前区号码
    @param back 后区号码
    @returns 47 维 float32 向量
    """
    vec = np.zeros(NUMBER_DIM, dtype=np.float32)
    for n in front:
        vec[int(n) - FRONT_MIN] = 1.0
    for n in back:
        vec[FRONT_DIM + int(n) - BACK_MIN] = 1.0
    return vec


def _log_scale_amount(value: object) -> float:
    """
    对销量/奖池做固定对数缩放，避免增量训练时归一化基准漂移。

    10 亿是当前历史数据量级的稳定上界；超过时允许最多到 1.25，避免硬截断
    掩盖未来增长，同时不会让金额特征压过号码特征。

    @param value 原始金额
    @returns 对数缩放后的数值
    """
    try:
        amount = max(0.0, float(value or 0.0))
    except (TypeError, ValueError):
        amount = 0.0
    return float(min(math.log1p(amount) / math.log1p(1_000_000_000.0), 1.25))


def _build_input_vector(row) -> np.ndarray:
    """
    构造单期 68 维输入：47 维号码 + 星期/月 + 销量/奖池。

    @param row DataFrame itertuples 产生的一行
    @returns 68 维 float32 向量
    """
    extra = np.zeros(EXTRA_DIM, dtype=np.float32)
    date_text = str(getattr(row, "draw_date", ""))[:10]
    try:
        draw_date = dt.datetime.strptime(date_text, "%Y-%m-%d")
        extra[draw_date.weekday()] = 1.0
        extra[7 + draw_date.month - 1] = 1.0
    except ValueError:
        pass
    extra[19] = _log_scale_amount(getattr(row, "sales", 0))
    extra[20] = _log_scale_amount(getattr(row, "pool", 0))
    return np.concatenate([_to_multihot(row.front, row.back), extra])


def _prepare_tensors(history: pd.DataFrame) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    按时间顺序生成滑窗样本。

    @param history 按期号升序排列的完整历史
    @returns X[N, WINDOW, INPUT_DIM] 与 y[N, TARGET_DIM]
    """
    if len(history) <= WINDOW:
        raise ValueError(f"Transformer 至少需要 {WINDOW + 1} 期历史，当前仅 {len(history)} 期")
    inputs = np.stack(
        [_build_input_vector(row) for row in history.itertuples(index=False)]
    )
    targets = np.stack(
        [_to_multihot(row.front, row.back) for row in history.itertuples(index=False)]
    )
    X = np.stack([inputs[i : i + WINDOW] for i in range(len(inputs) - WINDOW)])
    y = targets[WINDOW:]
    return (
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )


def _temporal_split(
    X: torch.Tensor,
    y: torch.Tensor,
    validation_ratio: float = VALIDATION_RATIO,
    test_ratio: float = TEST_RATIO,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    做严格按时间的训练/验证/测试切分：train < validation < test。

    @param X 输入张量
    @param y 标签张量
    @param validation_ratio 尾部验证集占比
    @param test_ratio 最末端独立测试集占比
    @returns X/y 的 train、validation、test 六个张量
    """
    n = len(X)
    if n < 3:
        raise ValueError("至少需要 3 个滑窗样本才能划分训练/验证/测试集")
    validation_size = max(1, int(round(n * validation_ratio)))
    test_size = max(1, int(round(n * test_ratio)))
    if validation_size + test_size >= n:
        validation_size = 1
        test_size = 1
    train_end = n - validation_size - test_size
    validation_end = n - test_size
    return (
        X[:train_end],
        y[:train_end],
        X[train_end:validation_end],
        y[train_end:validation_end],
        X[validation_end:],
        y[validation_end:],
    )


def _history_fingerprint(history: pd.DataFrame) -> str:
    """
    计算训练数据指纹，历史号码被修订时强制重新全量训练。

    @param history 用于训练的历史数据
    @returns SHA-256 截断指纹
    """
    digest = hashlib.sha256()
    for row in history.itertuples(index=False):
        digest.update(str(row.issue).encode("utf-8"))
        # 指纹覆盖真正进入模型的全部字段，包括日期、销量和奖池。
        digest.update(np.ascontiguousarray(_build_input_vector(row)).tobytes())
    return digest.hexdigest()[:20]


class LotteryTransformer(nn.Module):
    """
    带 CLS 汇总向量的轻量 Transformer Encoder。
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        target_dim: int = TARGET_DIM,
        d_model: int = D_MODEL,
        nhead: int = NHEAD,
        nlayers: int = NLAYERS,
        ff_dim: int = FF_DIM,
        dropout: float = DROPOUT,
        window: int = WINDOW,
    ) -> None:
        super().__init__()
        self.window = window
        self.proj = nn.Linear(input_dim, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_emb = nn.Parameter(torch.randn(1, window + 1, d_model) * 0.02)
        self.input_norm = nn.LayerNorm(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=nlayers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, target_dim),
        )
        default_weights = torch.tensor(
            [
                *([float((FRONT_DIM - FRONT_COUNT) / FRONT_COUNT)] * FRONT_DIM),
                *([float((BACK_DIM - BACK_COUNT) / BACK_COUNT)] * BACK_DIM),
            ],
            dtype=torch.float32,
        )
        self.register_buffer("class_pos_weight", default_weights)

    def set_class_pos_weight(self, weights: torch.Tensor) -> None:
        """
        更新训练集估算的正类权重；该权重随 state_dict 一起保存。

        @param weights 47 维正类权重
        """
        self.class_pos_weight.copy_(weights.to(self.class_pos_weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        @param x [batch, sequence, input_dim]
        @returns 未校准 logits [batch, 47]
        """
        if x.size(1) > self.window:
            raise ValueError(f"输入序列长度 {x.size(1)} 超过模型上限 {self.window}")
        projected = self.proj(x)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        h = torch.cat([cls, projected], dim=1)
        h = self.input_norm(h + self.pos_emb[:, : h.size(1), :])
        h = self.encoder(h)
        return self.head(h[:, 0, :])

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        """
        撤销 weighted-BCE 引入的 log-odds 偏移，得到校准后的边际概率。

        @param logits 模型原始输出
        @returns [batch, 47] 概率
        """
        correction = torch.log(self.class_pos_weight.clamp_min(1.0))
        return torch.sigmoid(logits - correction)


class LotterySetLoss(nn.Module):
    """
    类别平衡、多标签集合排序和 5+2 数量约束的复合损失。
    """

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        pos_weight: torch.Tensor,
    ) -> torch.Tensor:
        """
        @param logits 模型输出 [batch, 47]
        @param target 真实 multi-hot 集合 [batch, 47]
        @param pos_weight 训练集估算的正类权重
        @returns 标量 loss
        """
        weights = pos_weight.to(logits.device)
        balanced_bce = F.binary_cross_entropy_with_logits(
            logits,
            target,
            pos_weight=weights,
        )
        probs = torch.sigmoid(logits - torch.log(weights.clamp_min(1.0)))
        front_p, back_p = probs[:, :FRONT_DIM], probs[:, FRONT_DIM:]
        front_y, back_y = target[:, :FRONT_DIM], target[:, FRONT_DIM:]

        cardinality = 0.5 * (
            ((front_p.sum(dim=1) - FRONT_COUNT) / FRONT_COUNT).pow(2).mean()
            + ((back_p.sum(dim=1) - BACK_COUNT) / BACK_COUNT).pow(2).mean()
        )

        def _dice_loss(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            overlap = 2.0 * (p * y).sum(dim=1) + 1e-6
            size = p.sum(dim=1) + y.sum(dim=1) + 1e-6
            return 1.0 - (overlap / size).mean()

        dice = 0.5 * (_dice_loss(front_p, front_y) + _dice_loss(back_p, back_y))
        calibrated_logits = logits - torch.log(weights.clamp_min(1.0))
        front_set_nll = -(
            front_y * F.log_softmax(calibrated_logits[:, :FRONT_DIM], dim=1)
        ).sum(dim=1).div(FRONT_COUNT).mean()
        back_set_nll = -(
            back_y * F.log_softmax(calibrated_logits[:, FRONT_DIM:], dim=1)
        ).sum(dim=1).div(BACK_COUNT).mean()
        set_nll = 0.5 * (front_set_nll + back_set_nll)

        return balanced_bce + 0.15 * set_nll + 0.25 * dice + 0.10 * cardinality


def _balanced_class_weights(target: torch.Tensor) -> torch.Tensor:
    """
    从训练集计算逐号码 neg/pos 权重，处理正负类别不平衡。

    @param target 训练标签
    @returns 截断在 [1, 10] 的 47 维权重
    """
    positive = target.sum(dim=0).clamp_min(1.0)
    negative = float(len(target)) - positive
    return (negative / positive).clamp(1.0, 10.0).to(torch.float32)


def _loader(X: torch.Tensor, y: torch.Tensor, shuffle: bool) -> DataLoader:
    """
    @param X 输入张量
    @param y 标签张量
    @param shuffle 是否打乱训练样本
    @returns DataLoader
    """
    generator = torch.Generator().manual_seed(TRAIN_SEED)
    return DataLoader(
        TensorDataset(X, y),
        batch_size=min(BATCH_SIZE, len(X)),
        shuffle=shuffle,
        generator=generator if shuffle else None,
    )


def _train_one_epoch(
    model: LotteryTransformer,
    X: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    loss_fn: LotterySetLoss,
) -> float:
    """
    @returns 本轮平均训练 loss
    """
    model.train()
    total = 0.0
    for xb, yb in _loader(X, y, shuffle=True):
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = loss_fn(logits, yb, model.class_pos_weight)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total += loss.item() * len(xb)
    return total / len(X)


def _evaluate(
    model: LotteryTransformer,
    X: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    loss_fn: LotterySetLoss,
) -> Dict[str, float]:
    """
    在时间尾部验证集上计算 loss 与 Top-K 平均命中数。

    @returns val_loss/val_front_hits/val_back_hits
    """
    model.eval()
    total_loss = 0.0
    total_front_hits = 0.0
    total_back_hits = 0.0
    with torch.no_grad():
        for xb, yb in _loader(X, y, shuffle=False):
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb, model.class_pos_weight)
            probs = model.probabilities(logits)
            front_idx = probs[:, :FRONT_DIM].topk(FRONT_COUNT, dim=1).indices
            back_idx = probs[:, FRONT_DIM:].topk(BACK_COUNT, dim=1).indices
            front_hit = yb[:, :FRONT_DIM].gather(1, front_idx).sum(dim=1)
            back_hit = yb[:, FRONT_DIM:].gather(1, back_idx).sum(dim=1)
            total_loss += loss.item() * len(xb)
            total_front_hits += float(front_hit.sum().item())
            total_back_hits += float(back_hit.sum().item())
    return {
        "val_loss": total_loss / len(X),
        "val_front_hits": total_front_hits / len(X),
        "val_back_hits": total_back_hits / len(X),
    }


def _fit_with_temporal_validation(
    model: LotteryTransformer,
    X: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    max_epochs: int,
    learning_rate: float,
    tag: str,
) -> Dict[str, float | int]:
    """
    用验证集选择 epoch，在完全未参与选择的末端测试集报告一次指标，最后再
    从相同初始权重使用全数据重训生产模型。

    这样测试指标没有被早停选择污染，同时最终生产模型仍能学习最新期开奖。

    @returns 训练/验证/独立测试统计
    """
    X_train, y_train, X_val, y_val, X_test, y_test = _temporal_split(X, y)
    model.set_class_pos_weight(_balanced_class_weights(y_train).to(device))
    initial_state = copy.deepcopy(model.state_dict())
    loss_fn = LotterySetLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
    )

    best_epoch = 1
    best_metrics: Dict[str, float] | None = None
    best_state: dict | None = None
    stale_epochs = 0
    for epoch in range(1, max_epochs + 1):
        train_loss = _train_one_epoch(model, X_train, y_train, device, optimizer, loss_fn)
        metrics = _evaluate(model, X_val, y_val, device, loss_fn)
        print(
            f"[Transformer·{tag}·select] epoch {epoch}/{max_epochs} "
            f"train={train_loss:.4f} val={metrics['val_loss']:.4f} "
            f"hits={metrics['val_front_hits']:.3f}+{metrics['val_back_hits']:.3f}"
        )
        if best_metrics is None or metrics["val_loss"] < best_metrics["val_loss"] - 1e-5:
            best_epoch = epoch
            best_metrics = metrics
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= EARLY_STOPPING_PATIENCE:
                break

    assert best_metrics is not None and best_state is not None
    model.load_state_dict(best_state)
    raw_test_metrics = _evaluate(model, X_test, y_test, device, loss_fn)
    test_metrics = {
        "test_loss": raw_test_metrics["val_loss"],
        "test_front_hits": raw_test_metrics["val_front_hits"],
        "test_back_hits": raw_test_metrics["val_back_hits"],
    }
    print(
        f"[Transformer·{tag}·test] loss={test_metrics['test_loss']:.4f} "
        f"hits={test_metrics['test_front_hits']:.3f}+"
        f"{test_metrics['test_back_hits']:.3f}"
    )

    model.load_state_dict(initial_state)
    model.set_class_pos_weight(_balanced_class_weights(y).to(device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
    )
    final_loss = 0.0
    for epoch in range(1, best_epoch + 1):
        final_loss = _train_one_epoch(model, X, y, device, optimizer, loss_fn)
        print(
            f"[Transformer·{tag}·refit] epoch {epoch}/{best_epoch} "
            f"loss={final_loss:.4f}"
        )

    return {
        "best_epoch": best_epoch,
        "train_samples": len(X_train),
        "validation_samples": len(X_val),
        "test_samples": len(X_test),
        "last_loss": final_loss,
        **best_metrics,
        **test_metrics,
    }


class TransformerModel(BaseModel):
    """
    支持生产 checkpoint、时间验证和安全增量更新的 Transformer 模型。

    @param checkpoint_mode persistent=加载/保存生产权重；isolated=仅内存训练，供回测
    @param checkpoint_path 可注入的 checkpoint 路径，主要供测试使用
    @param meta_path 可注入的元数据路径，主要供测试使用
    """

    name = "transformer"

    def __init__(
        self,
        checkpoint_mode: str = "persistent",
        checkpoint_path: Path | None = None,
        meta_path: Path | None = None,
    ) -> None:
        if checkpoint_mode not in {"persistent", "isolated"}:
            raise ValueError("checkpoint_mode 必须是 persistent 或 isolated")
        self.checkpoint_mode = checkpoint_mode
        self.checkpoint_path = checkpoint_path or CKPT_PATH
        self.meta_path = meta_path or META_PATH
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: LotteryTransformer | None = None
        self.trained_issue: str | None = None
        self.updates = 0
        self._probability_cache: Tuple[str, np.ndarray, np.ndarray] | None = None

    def _new_model(self) -> LotteryTransformer:
        """@returns 新初始化且位于目标设备的模型"""
        _set_training_seed()
        return LotteryTransformer().to(self.device)

    def _load_meta(self) -> dict:
        """@returns checkpoint 元数据；损坏或不存在时返回空字典"""
        if not self.meta_path.exists():
            return {}
        try:
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return {}

    def _save_state(self, history: pd.DataFrame, stats: dict, mode: str) -> None:
        """
        原子保存权重和元数据；isolated 回测模式不会写磁盘。

        @param history 当前训练历史
        @param stats 训练/验证指标
        @param mode full 或 incremental
        """
        if self.checkpoint_mode != "persistent" or self.model is None:
            return
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "model_version": MODEL_VERSION,
            "model_signature": MODEL_SIGNATURE,
            "model_config": MODEL_CONFIG,
            "last_trained_issue": self.trained_issue,
            "history_size": len(history),
            "history_fingerprint": _history_fingerprint(history),
            "updates": self.updates,
            "mode": mode,
            "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            **stats,
        }
        # 权重与权威元数据放进同一个原子替换文件，避免进程中断形成
        # “新权重 + 旧 meta”的不一致组合。JSON 只是便于人查看的镜像。
        checkpoint_tmp = self.checkpoint_path.with_name(self.checkpoint_path.name + ".tmp")
        torch.save({"model_state": self.model.state_dict(), "meta": meta}, checkpoint_tmp)
        checkpoint_tmp.replace(self.checkpoint_path)

        meta_tmp = self.meta_path.with_name(self.meta_path.name + ".tmp")
        meta_tmp.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        meta_tmp.replace(self.meta_path)

    @staticmethod
    def _issue_position(history: pd.DataFrame, issue: str | None) -> int | None:
        """
        @param history 历史数据
        @param issue 待查期号
        @returns 位置，不存在时为 None
        """
        if not issue:
            return None
        matches = np.flatnonzero(history["issue"].astype(str).to_numpy() == str(issue))
        return int(matches[-1]) if len(matches) else None

    def _try_load_checkpoint(self, history: pd.DataFrame) -> bool:
        """
        仅加载能证明没有未来数据且配置/历史指纹一致的 checkpoint。

        @returns 是否成功加载
        """
        if self.checkpoint_mode != "persistent" or not self.checkpoint_path.exists():
            return False
        try:
            try:
                payload = torch.load(
                    self.checkpoint_path,
                    map_location=self.device,
                    weights_only=True,
                )
            except TypeError:
                payload = torch.load(self.checkpoint_path, map_location=self.device)
        except Exception as exc:
            print(f"[Transformer] checkpoint 读取失败（{exc}），将重新全量训练")
            return False
        if not isinstance(payload, dict) or "model_state" not in payload or "meta" not in payload:
            print("[Transformer] checkpoint 格式已过期，将重新全量训练")
            return False
        meta = payload["meta"]
        if meta.get("model_signature") != MODEL_SIGNATURE:
            if meta:
                print("[Transformer] checkpoint 架构已过期，将重新全量训练")
            return False
        trained_issue = str(meta.get("last_trained_issue") or "")
        position = self._issue_position(history, trained_issue)
        if position is None:
            print("[Transformer] checkpoint 期号不在当前历史中，拒绝加载以防未来泄漏")
            return False
        trained_history = history.iloc[: position + 1]
        if meta.get("history_fingerprint") != _history_fingerprint(trained_history):
            print("[Transformer] 历史数据发生修订，将重新全量训练")
            return False
        try:
            model = self._new_model()
            model.load_state_dict(payload["model_state"])
        except Exception as exc:
            print(f"[Transformer] checkpoint 加载失败（{exc}），将重新全量训练")
            return False
        self.model = model
        self.trained_issue = trained_issue
        self.updates = int(meta.get("updates", 0))
        print(f"[Transformer] 加载 checkpoint，上次训练到 {trained_issue}")
        return True

    def _train_full(self, history: pd.DataFrame) -> None:
        """使用全部可见历史进行时间验证、选轮次并重训。"""
        print("[Transformer] 全量训练（含时间尾部验证）")
        self.model = self._new_model()
        X, y = _prepare_tensors(history)
        stats = _fit_with_temporal_validation(
            self.model,
            X,
            y,
            self.device,
            EPOCHS_FULL,
            LR_FULL,
            "full",
        )
        self.trained_issue = str(history.iloc[-1]["issue"])
        self.updates = 1
        self._probability_cache = None
        self._save_state(history, stats, "full")

    def _train_incremental(self, history: pd.DataFrame, trained_position: int) -> None:
        """
        在新增数据及最近 replay 窗口上增量微调。

        @param history 截止当前可见的全部历史
        @param trained_position 上次训练期号在 history 中的位置
        """
        assert self.model is not None
        new_count = len(history) - trained_position - 1
        if new_count <= 0:
            return
        replay = min(
            INCREMENTAL_REPLAY_MAX,
            max(INCREMENTAL_REPLAY_MIN, new_count * 8),
        )
        start = max(0, trained_position + 1 - WINDOW - replay)
        training_window = history.iloc[start:].reset_index(drop=True)
        print(f"[Transformer] 增量微调：新增 {new_count} 期 + 回放约 {replay} 个样本")
        X, y = _prepare_tensors(training_window)
        # 新开奖在更新前从未参与训练，先记录真正的 prequential 指标；随后
        # 才允许模型看到它们。replay 的验证指标不能替代这一项。
        unseen_samples = min(new_count, len(X))
        preupdate = _evaluate(
            self.model,
            X[-unseen_samples:],
            y[-unseen_samples:],
            self.device,
            LotterySetLoss(),
        )
        stats = _fit_with_temporal_validation(
            self.model,
            X,
            y,
            self.device,
            EPOCHS_INCR,
            LR_INCR,
            "incremental",
        )
        stats.update({
            "preupdate_samples": unseen_samples,
            "preupdate_loss": preupdate["val_loss"],
            "preupdate_front_hits": preupdate["val_front_hits"],
            "preupdate_back_hits": preupdate["val_back_hits"],
        })
        self.trained_issue = str(history.iloc[-1]["issue"])
        self.updates += 1
        self._probability_cache = None
        self._save_state(history, stats, "incremental")

    def _ensure_model(self, history: pd.DataFrame) -> LotteryTransformer:
        """
        根据历史边界安全地全量训练、加载或增量更新模型。

        任何“模型训练期号不在当前历史中”的情况都视为未来 checkpoint，直接
        丢弃并从当前可见数据重训。
        """
        if len(history) < WINDOW + 3:
            raise RuntimeError(f"Transformer 历史不足，至少需要 {WINDOW + 3} 期")
        latest_issue = str(history.iloc[-1]["issue"])

        if self.model is None:
            self._try_load_checkpoint(history)

        if self.model is None or self.trained_issue is None:
            self._train_full(history)
        else:
            trained_position = self._issue_position(history, self.trained_issue)
            if trained_position is None:
                print("[Transformer] 检测到未来或不相容的内存权重，重新全量训练")
                self._train_full(history)
            elif trained_position < len(history) - 1:
                self._train_incremental(history, trained_position)
            elif self.trained_issue == latest_issue:
                print(f"[Transformer] 已训练到最新期 {latest_issue}，跳过训练")

        assert self.model is not None
        self.model.eval()
        return self.model

    def _predict_probs(self, history: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        用最新 WINDOW 期推理；同一期生成多注时只做一次模型前向计算。

        @returns 前区35维、后区12维概率
        """
        latest_issue = str(history.iloc[-1]["issue"])
        if self._probability_cache and self._probability_cache[0] == latest_issue:
            return self._probability_cache[1].copy(), self._probability_cache[2].copy()
        model = self._ensure_model(history)

        tail = history.tail(WINDOW)
        sequence = np.stack(
            [_build_input_vector(row) for row in tail.itertuples(index=False)]
        )
        x = torch.tensor(sequence[None, ...], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits = model(x)
            output = model.probabilities(logits).cpu().numpy()[0]
        front = output[:FRONT_DIM]
        back = output[FRONT_DIM:]
        self._probability_cache = (latest_issue, front.copy(), back.copy())
        return front, back

    @staticmethod
    def _sample_topk(
        probs: np.ndarray,
        k: int,
        lo: int,
        seed: int,
        stochastic: bool,
    ) -> List[int]:
        """
        用 Gumbel Top-K 做无放回集合采样，天然满足固定数量约束。

        第一注使用确定性 Top-K；后续注加入可复现噪声以获得组合多样性。

        @returns 升序号码列表
        """
        scores = np.log(np.clip(probs.astype(np.float64), 1e-9, 1.0))
        if stochastic:
            rng = np.random.default_rng(seed)
            uniform = np.clip(rng.random(len(scores)), 1e-9, 1.0 - 1e-9)
            gumbel = -np.log(-np.log(uniform))
            scores = scores + 0.35 * gumbel
        indexes = np.argsort(scores)[-k:]
        return sorted(int(index) + lo for index in indexes)

    def _predict_one(self, history: pd.DataFrame, seed: int) -> Ticket:
        """@returns 一注严格 5+2 的 Transformer 预测"""
        front_probs, back_probs = self._predict_probs(history)
        front = self._sample_topk(
            front_probs,
            FRONT_COUNT,
            FRONT_MIN,
            seed=11_000 + seed,
            stochastic=seed > 0,
        )
        back = self._sample_topk(
            back_probs,
            BACK_COUNT,
            BACK_MIN,
            seed=15_000 + seed,
            stochastic=seed > 0,
        )
        return Ticket(front=front, back=back)
