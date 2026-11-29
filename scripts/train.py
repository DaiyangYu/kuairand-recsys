"""KuaiRand-1K 排序模型命令行训练与评估入口。

快速冒烟示例（截取 5 万条样本）：
    uv run python scripts/train.py --model lr --max-rows 50000 --epochs 2

全量 LR 基线训练示例：
    uv run python scripts/train.py --model lr --epochs 5 --batch-size 4096 --lr 1e-2 --weight-decay 1e-5
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import torch

from kuairand_recsys.data import BatchDataLoader, KuaiRandDataset
from kuairand_recsys.models import LogisticRegression
from kuairand_recsys.trainer import TrainConfig, evaluate, fit_binary_ranking, resolve_device


def build_model(model_name: str, field_dims: list[int]) -> torch.nn.Module:
    """按名称构建精排模型实例。"""
    if model_name == "lr":
        return LogisticRegression(field_dims=field_dims)
    raise ValueError(f"不支持的模型名称: {model_name!r}")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="在 KuaiRand-1K 上训练与评估排序模型。")
    parser.add_argument("--model", type=str, default="lr", choices=["lr"])
    parser.add_argument("--target", type=str, default="is_click", choices=["is_click", "long_view", "is_like"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-rows", type=int, default=None, help="各划分最多读取的行数（用于快速冒烟）")
    parser.add_argument("--no-check-sklearn", action="store_true", help="跳过与 sklearn AUC 的一致性校验")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    print(f"Loading Train & Val splits (target={args.target}, max_rows={args.max_rows})...")
    train_ds = KuaiRandDataset(
        split="train",
        data_dir=args.data_dir,
        target_cols=args.target,
        max_rows=args.max_rows,
    )
    val_ds = KuaiRandDataset(
        split="val",
        data_dir=args.data_dir,
        target_cols=args.target,
        max_rows=args.max_rows,
    )
    print(
        f"Loaded train={len(train_ds):,}, val={len(val_ds):,} | "
        f"fields={len(train_ds.field_dims)}, total_vocab={sum(train_ds.field_dims):,}"
    )

    train_loader = BatchDataLoader(train_ds, batch_size=args.batch_size, shuffle=True, seed=args.seed)
    val_loader = BatchDataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False)

    model = build_model(args.model, train_ds.field_dims)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model={args.model} | trainable_params={n_params:,} | device={resolve_device(args.device)}")

    ckpt_path = args.checkpoint_dir / f"{args.model}_{args.target}_seed{args.seed}.pt"
    config = TrainConfig(
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        device=args.device,
        seed=args.seed,
        check_sklearn=not args.no_check_sklearn,
        checkpoint_path=ckpt_path,
    )

    result = fit_binary_ranking(model, train_loader, val_loader, config)

    # 加载测试集前先释放训练与验证集内存，降低峰值内存占用
    del train_ds, val_ds, train_loader, val_loader
    gc.collect()

    print("\nEvaluating best checkpoint on Test split...")
    test_ds = KuaiRandDataset(
        split="test",
        data_dir=args.data_dir,
        target_cols=args.target,
        max_rows=args.max_rows,
    )
    test_loader = BatchDataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False)
    test_metrics = evaluate(
        model=model,
        loader=test_loader,
        device=resolve_device(args.device),
        check_sklearn=not args.no_check_sklearn,
    )

    best_val = result["best_val_metrics"]
    print("\n================ Summary ================")
    print(f"Best Epoch      : {result['best_epoch']}")
    print(f"Val  AUC / GAUC : {best_val['auc']:.5f} / {best_val['gauc']:.5f} (LogLoss={best_val['logloss']:.5f})")
    print(f"Test AUC / GAUC : {test_metrics['auc']:.5f} / {test_metrics['gauc']:.5f} (LogLoss={test_metrics['logloss']:.5f})")
    if "old_video_auc" in test_metrics and "new_video_auc" in test_metrics:
        print(
            f"Test Old/New AUC: old={test_metrics['old_video_auc']:.5f} | "
            f"new={test_metrics['new_video_auc']:.5f}"
        )
    if "auc_sklearn_diff" in test_metrics:
        print(f"Test sklearn chk: diff={test_metrics['auc_sklearn_diff']:.2e} (PASS)")
    print(f"Total wall time : {time.perf_counter() - t0:.1f}s")
    print(f"Checkpoint      : {ckpt_path}")


if __name__ == "__main__":
    main()
