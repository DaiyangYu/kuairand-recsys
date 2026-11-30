"""KuaiRand-1K 排序模型命令行训练与评估入口。

快速冒烟示例（截取 5 万条样本）：
    uv run python scripts/train.py --model deepfm --max-rows 50000 --epochs 2

单种子训练示例：
    uv run python scripts/train.py --model fm --epochs 5 --batch-size 4096 --embed-dim 16 --lr 1e-3 --weight-decay 1e-5

多种子基准实验示例（自动统计均值、标准差与极差波动范围）：
    uv run python scripts/train.py --model deepfm --epochs 5 --batch-size 4096 \
        --embed-dim 16 --mlp-dims 256,128,64 --dropout 0.1 --lr 1e-3 --weight-decay 1e-5 \
        --seeds 42,2024,3407
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from kuairand_recsys.data import BatchDataLoader, ClickHistoryStore, KuaiRandDataset, load_meta
from kuairand_recsys.models import DeepFM, DeepFMDIN, FactorizationMachine, LogisticRegression
from kuairand_recsys.trainer import TrainConfig, evaluate, fit_binary_ranking, resolve_device, set_seed


DIN_TARGET_FIELDS = ("video_id", "author_id", "primary_tag")


def parse_int_list(raw: str) -> list[int]:
    """解析逗号分隔的整数列表参数，例如 '256,128,64'。"""
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError(f"无法从空字符串解析整数列表: {raw!r}")
    return [int(x) for x in items]


def parse_str_list(raw: str) -> tuple[str, ...]:
    """解析逗号分隔的字符串列表参数，例如 'author_id,primary_tag'。"""
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not items:
        raise ValueError(f"无法从空字符串解析字符串列表: {raw!r}")
    return items


def build_model(
    model_name: str,
    field_dims: list[int],
    embed_dim: int = 16,
    mlp_dims: tuple[int, ...] = (256, 128, 64),
    dropout: float = 0.1,
    target_field_indices: tuple[int, ...] | None = None,
    seq_fields: tuple[str, ...] = DIN_TARGET_FIELDS,
    att_dims: tuple[int, ...] = (80, 40),
    seq_pooling: str = "attention",
    use_softmax: bool = False,
) -> torch.nn.Module:
    """按名称构建精排模型实例。"""
    if model_name == "lr":
        return LogisticRegression(field_dims=field_dims)
    if model_name == "fm":
        return FactorizationMachine(field_dims=field_dims, embed_dim=embed_dim)
    if model_name == "deepfm":
        return DeepFM(
            field_dims=field_dims,
            embed_dim=embed_dim,
            mlp_dims=mlp_dims,
            dropout=dropout,
        )
    if model_name == "din":
        if target_field_indices is None:
            raise ValueError("构建 din 模型必须提供 target_field_indices")
        return DeepFMDIN(
            field_dims=field_dims,
            target_field_indices=target_field_indices,
            embed_dim=embed_dim,
            mlp_dims=mlp_dims,
            att_dims=att_dims,
            dropout=dropout,
            seq_pooling=seq_pooling,
            use_softmax=use_softmax,
            seq_fields=seq_fields,
        )
    raise ValueError(f"不支持的模型名称: {model_name!r}")


def format_run_tag(
    args: argparse.Namespace,
    mlp_dims: tuple[int, ...],
    seq_len: int,
    seq_fields: tuple[str, ...],
) -> str:
    """生成用于区分不同超参实验的 checkpoint 前缀名称。"""
    if args.run_name:
        return args.run_name
    if args.model == "lr":
        return f"{args.model}_{args.target}"
    base = f"{args.model}_{args.target}_d{args.embed_dim}_lr{args.lr:g}_wd{args.weight_decay:g}"
    if args.model in ("deepfm", "din"):
        mlp_str = "-".join(str(d) for d in mlp_dims)
        base += f"_mlp{mlp_str}_do{args.dropout:g}"
    if args.model == "din":
        short_map = {"video_id": "v", "author_id": "a", "primary_tag": "t"}
        f_tag = "".join(short_map.get(f, f[0]) for f in seq_fields)
        base += f"_seq{seq_len}_{f_tag}_{args.seq_pooling}"
        if args.use_softmax:
            base += "_sm"
    if args.optimizer != "adam":
        base += f"_{args.optimizer}"
    return base


def summarize_multi_seed(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """汇总多种子指标：均值、样本标准差、最小值、最大值与极差。"""
    metric_keys = [
        ("val_auc", lambda r: r["val"]["auc"]),
        ("val_gauc", lambda r: r["val"]["gauc"]),
        ("test_auc", lambda r: r["test"]["auc"]),
        ("test_gauc", lambda r: r["test"]["gauc"]),
        ("test_logloss", lambda r: r["test"]["logloss"]),
    ]
    if all("old_video_auc" in r["test"] and "new_video_auc" in r["test"] for r in records):
        metric_keys.extend(
            [
                ("test_old_video_auc", lambda r: r["test"]["old_video_auc"]),
                ("test_new_video_auc", lambda r: r["test"]["new_video_auc"]),
            ]
        )

    summary: dict[str, dict[str, float]] = {}
    for key, getter in metric_keys:
        vals = np.array([float(getter(r)) for r in records], dtype=np.float64)
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        vmin = float(np.min(vals))
        vmax = float(np.max(vals))
        summary[key] = {
            "mean": float(np.mean(vals)),
            "std": std,
            "min": vmin,
            "max": vmax,
            "range": vmax - vmin,
        }
    return summary


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="在 KuaiRand-1K 上训练与评估排序模型。")
    parser.add_argument("--model", type=str, default="lr", choices=["lr", "fm", "deepfm", "din"])
    parser.add_argument("--target", type=str, default="is_click", choices=["is_click", "long_view", "is_like"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--embed-dim", type=int, default=16, help="FM / DeepFM / DIN 特征 Embedding 维度")
    parser.add_argument("--mlp-dims", type=str, default="256,128,64", help="DeepFM / DIN 深层 MLP 隐藏层维度（逗号分隔）")
    parser.add_argument("--att-dims", type=str, default="80,40", help="DIN 注意力局部激活网络隐藏层维度（逗号分隔）")
    parser.add_argument("--seq-len", type=int, default=None, help="历史点击序列最大长度（din 默认 50，其他模型默认 0）")
    parser.add_argument(
        "--seq-fields",
        type=str,
        default="video_id,author_id,primary_tag",
        help="DIN 参与历史序列匹配的字段列表（逗号分隔），可选 video_id/author_id/primary_tag 的非空子集",
    )
    parser.add_argument(
        "--seq-pooling",
        type=str,
        default="attention",
        choices=["attention", "mean"],
        help="DIN 历史点击序列聚合方式：attention（注意力加权）或 mean（平均池化）",
    )
    parser.add_argument("--use-softmax", action="store_true", help="DIN 注意力分数是否做 softmax 归一化")
    parser.add_argument("--dropout", type=float, default=0.1, help="MLP Dropout 比例")
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "adamw"])
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42, help="单次实验随机种子（未传 --seeds 时生效）")
    parser.add_argument("--seeds", type=str, default=None, help="多种子连跑列表，例如 '42,2024,3407'")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-rows", type=int, default=None, help="各划分最多读取的行数（用于快速冒烟）")
    parser.add_argument("--no-check-sklearn", action="store_true", help="跳过与 sklearn AUC 的一致性校验")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--run-name", type=str, default=None, help="自定义实验名称前缀（用于区分 checkpoint）")
    parser.add_argument("--save-json", type=Path, default=None, help="将实验配置与全部指标保存到 JSON 文件")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    mlp_dims = tuple(parse_int_list(args.mlp_dims))
    att_dims = tuple(parse_int_list(args.att_dims))
    seq_fields = parse_str_list(args.seq_fields)
    seeds = parse_int_list(args.seeds) if args.seeds else [args.seed]
    device = resolve_device(args.device)

    seq_len = args.seq_len if args.seq_len is not None else (50 if args.model == "din" else 0)
    if args.model == "din" and seq_len <= 0:
        raise ValueError(f"din 模型要求 --seq-len > 0，当前收到 {seq_len}")
    if args.model != "din" and seq_len > 0:
        raise ValueError(f"模型 {args.model!r} 不使用历史点击序列，请勿设置 --seq-len > 0")

    run_tag = format_run_tag(args, mlp_dims, seq_len, seq_fields)

    history_store: ClickHistoryStore | None = None
    if seq_len > 0:
        meta = load_meta(args.data_dir)
        history_store = ClickHistoryStore(args.data_dir, meta)

    print(f"Loading Train & Val splits (target={args.target}, seq_len={seq_len}, max_rows={args.max_rows})...")
    train_ds = KuaiRandDataset(
        split="train",
        data_dir=args.data_dir,
        target_cols=args.target,
        seq_len=seq_len,
        history_store=history_store,
        max_rows=args.max_rows,
    )
    val_ds = KuaiRandDataset(
        split="val",
        data_dir=args.data_dir,
        target_cols=args.target,
        seq_len=seq_len,
        history_store=history_store,
        max_rows=args.max_rows,
    )
    field_dims = train_ds.field_dims
    target_field_indices: tuple[int, ...] | None = None
    if args.model == "din":
        target_field_indices = tuple(train_ds.feature_cols.index(col) for col in seq_fields)
    print(
        f"Loaded train={len(train_ds):,}, val={len(val_ds):,} | "
        f"fields={len(field_dims)}, total_vocab={sum(field_dims):,}"
    )

    val_loader = BatchDataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False)

    seed_runs: list[dict[str, Any]] = []
    n_params = 0

    for idx, seed in enumerate(seeds):
        if len(seeds) > 1:
            print(f"\n================ Seed {seed} ({idx + 1}/{len(seeds)}) ================")

        # 在模型初始化之前固定随机种子，使参数初始化、数据打乱与 Dropout 均受 seed 控制
        set_seed(seed)
        model = build_model(
            model_name=args.model,
            field_dims=field_dims,
            embed_dim=args.embed_dim,
            mlp_dims=mlp_dims,
            dropout=args.dropout,
            target_field_indices=target_field_indices,
            seq_fields=seq_fields,
            att_dims=att_dims,
            seq_pooling=args.seq_pooling,
            use_softmax=args.use_softmax,
        )
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        seq_note = (
            f" | seq_len={seq_len} | seq_fields={seq_fields} | pooling={args.seq_pooling} | "
            f"att_dims={att_dims} | softmax={args.use_softmax}"
            if args.model == "din"
            else ""
        )
        print(
            f"Model={args.model} | embed_dim={args.embed_dim} | mlp_dims={mlp_dims} | "
            f"dropout={args.dropout}{seq_note} | opt={args.optimizer} | lr={args.lr:g} | "
            f"wd={args.weight_decay:g} | trainable_params={n_params:,} | device={device}"
        )

        train_loader = BatchDataLoader(train_ds, batch_size=args.batch_size, shuffle=True, seed=seed)
        ckpt_path = args.checkpoint_dir / f"{run_tag}_seed{seed}.pt"
        config = TrainConfig(
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            optimizer=args.optimizer,
            patience=args.patience,
            device=args.device,
            seed=seed,
            check_sklearn=(not args.no_check_sklearn) and (idx == 0),
            checkpoint_path=ckpt_path,
        )

        result = fit_binary_ranking(model, train_loader, val_loader, config)
        seed_runs.append(
            {
                "seed": seed,
                "best_epoch": result["best_epoch"],
                "val": result["best_val_metrics"],
                "history": result["history"],
                "checkpoint": str(ckpt_path),
            }
        )

        del model, train_loader
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 加载测试集前先释放训练与验证集内存，降低峰值内存占用
    del train_ds, val_ds, val_loader
    gc.collect()

    print("\nEvaluating best checkpoint(s) on Test split...")
    test_ds = KuaiRandDataset(
        split="test",
        data_dir=args.data_dir,
        target_cols=args.target,
        seq_len=seq_len,
        history_store=history_store,
        max_rows=args.max_rows,
    )
    test_loader = BatchDataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False)

    for idx, run in enumerate(seed_runs):
        model = build_model(
            model_name=args.model,
            field_dims=field_dims,
            embed_dim=args.embed_dim,
            mlp_dims=mlp_dims,
            dropout=args.dropout,
            target_field_indices=target_field_indices,
            seq_fields=seq_fields,
            att_dims=att_dims,
            seq_pooling=args.seq_pooling,
            use_softmax=args.use_softmax,
        ).to(device)
        model.load_state_dict(torch.load(run["checkpoint"], map_location=device, weights_only=True))
        test_metrics = evaluate(
            model=model,
            loader=test_loader,
            device=device,
            check_sklearn=(not args.no_check_sklearn) and (idx == 0),
        )
        run["test"] = test_metrics
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    total_wall_s = time.perf_counter() - t0

    if len(seed_runs) == 1:
        run = seed_runs[0]
        best_val = run["val"]
        test_metrics = run["test"]
        print("\n================ Summary ================")
        print(f"Best Epoch      : {run['best_epoch']}")
        print(f"Val  AUC / GAUC : {best_val['auc']:.5f} / {best_val['gauc']:.5f} (LogLoss={best_val['logloss']:.5f})")
        print(f"Test AUC / GAUC : {test_metrics['auc']:.5f} / {test_metrics['gauc']:.5f} (LogLoss={test_metrics['logloss']:.5f})")
        if "old_video_auc" in test_metrics and "new_video_auc" in test_metrics:
            print(
                f"Test Old/New AUC: old={test_metrics['old_video_auc']:.5f} | "
                f"new={test_metrics['new_video_auc']:.5f}"
            )
        if "auc_sklearn_diff" in test_metrics:
            print(f"Test sklearn chk: diff={test_metrics['auc_sklearn_diff']:.2e} (PASS)")
        print(f"Total wall time : {total_wall_s:.1f}s")
        print(f"Checkpoint      : {run['checkpoint']}")
    else:
        summary = summarize_multi_seed(seed_runs)
        print("\n================ Multi-Seed Summary ================")
        print(f"{'Seed':>6} | {'Ep':>2} | {'Val AUC':>8} | {'Test AUC':>8} | {'Test GAUC':>9} | {'Old/New AUC':>17}")
        print("-" * 66)
        for run in seed_runs:
            t = run["test"]
            old_new = (
                f"{t['old_video_auc']:.5f}/{t['new_video_auc']:.5f}"
                if "old_video_auc" in t and "new_video_auc" in t
                else "-"
            )
            print(
                f"{run['seed']:>6} | {run['best_epoch']:>2} | "
                f"{run['val']['auc']:>8.5f} | {t['auc']:>8.5f} | {t['gauc']:>9.5f} | {old_new:>17}"
            )
        print("-" * 66)
        for label, key in [
            ("Val  AUC ", "val_auc"),
            ("Test AUC ", "test_auc"),
            ("Test GAUC", "test_gauc"),
        ]:
            s = summary[key]
            print(
                f"{label}: mean={s['mean']:.5f} ± {s['std']:.5f} | "
                f"range={s['range']:.5f} [{s['min']:.5f}, {s['max']:.5f}]"
            )
        print(f"Total wall time : {total_wall_s:.1f}s")

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "model": args.model,
                "target": args.target,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "embed_dim": args.embed_dim,
                "mlp_dims": list(mlp_dims),
                "att_dims": list(att_dims),
                "seq_len": seq_len,
                "seq_fields": list(seq_fields),
                "seq_pooling": args.seq_pooling,
                "use_softmax": args.use_softmax,
                "dropout": args.dropout,
                "optimizer": args.optimizer,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "patience": args.patience,
                "seeds": seeds,
                "trainable_params": n_params,
                "run_tag": run_tag,
            },
            "runs": seed_runs,
            "summary": summarize_multi_seed(seed_runs),
            "wall_time_s": total_wall_s,
        }
        args.save_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved JSON      : {args.save_json}")


if __name__ == "__main__":
    main()
