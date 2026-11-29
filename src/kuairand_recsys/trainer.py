"""单目标二分类排序模型的训练与评估循环。"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from kuairand_recsys.data import BatchDataLoader
from kuairand_recsys.metrics import evaluate_binary_predictions


def set_seed(seed: int) -> None:
    """固定 Python、NumPy 与 PyTorch 随机种子以保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> torch.device:
    """解析运行设备参数（'auto'、'cuda'、'cpu'）。"""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@dataclass
class TrainConfig:
    """单目标排序模型训练超参数配置。"""

    epochs: int = 5
    lr: float = 1e-2
    weight_decay: float = 1e-5
    optimizer: str = "adam"
    patience: int = 2
    device: str = "auto"
    seed: int = 42
    check_sklearn: bool = True
    checkpoint_path: Path | None = None
    show_progress: bool = True


def _model_forward(model: nn.Module, batch: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    """统一前向调用入口，兼容纯表格特征模型与历史行为序列模型。"""
    x = batch["x"].to(device, non_blocking=True)
    if "hist_video_id" in batch:
        return model(
            x,
            hist_video_id=batch["hist_video_id"].to(device, non_blocking=True),
            hist_author_id=batch["hist_author_id"].to(device, non_blocking=True),
            hist_primary_tag=batch["hist_primary_tag"].to(device, non_blocking=True),
            hist_mask=batch["hist_mask"].to(device, non_blocking=True),
        )
    return model(x)


def train_one_epoch(
    model: nn.Module,
    loader: BatchDataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    show_progress: bool = True,
) -> float:
    """执行单个 epoch 的训练并返回按样本数加权的平均 BCE 损失。"""
    model.train()
    total_loss = 0.0
    total_samples = 0

    iterator = tqdm(loader, desc="Train", leave=False, disable=not show_progress)
    for batch in iterator:
        y = batch["y"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = _model_forward(model, batch, device)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        bsz = y.shape[0]
        total_loss += float(loss.item()) * bsz
        total_samples += bsz
        if show_progress:
            iterator.set_postfix(loss=f"{total_loss / total_samples:.4f}")

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: BatchDataLoader,
    device: torch.device,
    check_sklearn: bool = False,
    show_progress: bool = False,
) -> dict[str, float]:
    """在评估集上推理并计算 AUC、GAUC、LogLoss 及新老视频分组 AUC。"""
    model.eval()
    n = len(loader.dataset)
    preds = np.empty(n, dtype=np.float32)
    labels = np.empty(n, dtype=np.float32)
    user_ids = np.empty(n, dtype=np.int32)
    is_new = np.empty(n, dtype=np.bool_)

    offset = 0
    iterator = tqdm(loader, desc="Eval", leave=False, disable=not show_progress)
    for batch in iterator:
        logits = _model_forward(model, batch, device)
        probs = torch.sigmoid(logits).cpu().numpy()
        bsz = len(probs)

        preds[offset : offset + bsz] = probs
        labels[offset : offset + bsz] = batch["y"].numpy()
        user_ids[offset : offset + bsz] = batch["raw_user_id"].numpy()
        is_new[offset : offset + bsz] = batch["is_new_video"].numpy()
        offset += bsz

    return evaluate_binary_predictions(
        y_true=labels[:offset],
        y_prob=preds[:offset],
        user_ids=user_ids[:offset],
        is_new_video=is_new[:offset],
        check_sklearn=check_sklearn,
    )


def fit_binary_ranking(
    model: nn.Module,
    train_loader: BatchDataLoader,
    val_loader: BatchDataLoader,
    config: TrainConfig,
) -> dict[str, Any]:
    """训练二分类排序模型，按验证集 AUC 执行早停并保存最优权重。"""
    set_seed(config.seed)
    device = resolve_device(config.device)
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    opt_name = config.optimizer.lower()
    if opt_name == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
    elif opt_name == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
    else:
        raise ValueError(f"不支持的优化器: {config.optimizer!r}，可选 'adam' 或 'adamw'")

    best_val_auc = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, float] = {}
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    if config.checkpoint_path is not None:
        config.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config.epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            show_progress=config.show_progress,
        )
        # 首轮验证时与 sklearn.metrics.roc_auc_score 核对一次
        verify_now = config.check_sklearn and epoch == 1
        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            check_sklearn=verify_now,
            show_progress=False,
        )
        elapsed = time.perf_counter() - t0

        val_auc = val_metrics["auc"]
        val_gauc = val_metrics.get("gauc", float("nan"))
        val_loss = val_metrics["logloss"]

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auc": val_auc,
            "val_gauc": val_gauc,
            "elapsed_s": elapsed,
        }
        history.append(record)

        sk_note = ""
        if verify_now and "auc_sklearn_diff" in val_metrics:
            sk_note = f" | sklearn_diff={val_metrics['auc_sklearn_diff']:.2e}"

        print(
            f"Epoch {epoch:02d}/{config.epochs:02d} ({elapsed:5.1f}s) | "
            f"train_loss={train_loss:.5f} | val_loss={val_loss:.5f} | "
            f"val_AUC={val_auc:.5f} | val_GAUC={val_gauc:.5f}{sk_note}"
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            best_val_metrics = dict(val_metrics)
            epochs_no_improve = 0
            if config.checkpoint_path is not None:
                torch.save(model.state_dict(), config.checkpoint_path)
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config.patience:
                print(
                    f"Early stopping at epoch {epoch} "
                    f"(best epoch={best_epoch}, best val_AUC={best_val_auc:.5f})"
                )
                break

    # 加载验证集表现最优的模型参数
    if config.checkpoint_path is not None and config.checkpoint_path.exists():
        model.load_state_dict(torch.load(config.checkpoint_path, map_location=device, weights_only=True))
    elif best_state is not None:
        model.load_state_dict(best_state)

    return {
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "history": history,
        "device": str(device),
    }
