"""KuaiRand-1K 多目标排序模型（Shared-Bottom / MMoE / 单层 PLE）命令行训练与评估入口。

快速冒烟示例（截取 5 万条样本）：
    .venv/bin/python scripts/train_mtl.py --arch mmoe --max-rows 50000 --epochs 2

Shared-Bottom 全量训练示例：
    .venv/bin/python scripts/train_mtl.py --arch shared_bottom --epochs 5 --batch-size 4096 \
        --embed-dim 32 --expert-dims 256,128 --tower-dims 64 --seq-len 20 \
        --seq-fields primary_tag --dropout 0.3 --lr 5e-4 --weight-decay 1e-5 --seed 42

MMoE（4 专家）全量训练示例：
    .venv/bin/python scripts/train_mtl.py --arch mmoe --num-experts 4 --epochs 5 --batch-size 4096 \
        --embed-dim 32 --expert-dims 256,128 --tower-dims 64 --seq-len 20 \
        --seq-fields primary_tag --dropout 0.3 --lr 5e-4 --weight-decay 1e-5 --seed 42

单层 PLE（CGC，每任务 1 专属 + 1 共享 = 4 专家，与 MMoE E=4 等专家量对照）示例：
    .venv/bin/python scripts/train_mtl.py --arch ple --num-specific-experts 1 --num-shared-experts 1 \
        --task-weights 1.0,1.0,5.0 --epochs 5 --batch-size 4096 \
        --embed-dim 32 --expert-dims 256,128 --tower-dims 64 --seq-len 20 \
        --seq-fields primary_tag --dropout 0.3 --lr 5e-4 --weight-decay 1e-5 --seeds 42,2024,3407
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
from kuairand_recsys.models import MultiTaskDeepFMDIN
from kuairand_recsys.trainer import (
    MultiTaskTrainConfig,
    evaluate_multitask,
    fit_multitask_ranking,
    resolve_device,
    set_seed,
)


def parse_int_list(raw: str) -> list[int]:
    """解析逗号分隔的整数列表参数。"""
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        return []
    return [int(x) for x in items]


def parse_float_list(raw: str) -> list[float]:
    """解析逗号分隔的浮点数列表参数。"""
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError(f"无法从空字符串解析浮点数列表: {raw!r}")
    return [float(x) for x in items]


def parse_str_list(raw: str) -> tuple[str, ...]:
    """解析逗号分隔的字符串列表参数。"""
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not items:
        raise ValueError(f"无法从空字符串解析字符串列表: {raw!r}")
    return items


def format_run_tag(
    args: argparse.Namespace,
    expert_dims: tuple[int, ...],
    tower_dims: tuple[int, ...],
    seq_fields: tuple[str, ...],
) -> str:
    """生成用于区分不同多目标实验的 checkpoint 前缀名称。"""
    if args.run_name:
        return args.run_name
    short_map = {"video_id": "v", "author_id": "a", "primary_tag": "t"}
    f_tag = "".join(short_map.get(f, f[0]) for f in seq_fields)
    exp_str = "-".join(str(d) for d in expert_dims)
    tw_str = "-".join(str(d) for d in tower_dims) if tower_dims else "0"
    base = (
        f"mtl_{args.arch}_d{args.embed_dim}_exp{exp_str}_tw{tw_str}"
        f"_seq{args.seq_len}_{f_tag}_do{args.dropout:g}_lr{args.lr:g}_wd{args.weight_decay:g}"
    )
    if args.arch == "mmoe":
        base += f"_E{args.num_experts}"
    elif args.arch == "ple":
        base += f"_Es{args.num_specific_experts}_Esh{args.num_shared_experts}"
    if args.task_weights != "1.0,1.0,1.0":
        w_str = "-".join(args.task_weights.split(","))
        base += f"_w{w_str}"
    return base


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="在 KuaiRand-1K 上训练与评估多目标精排模型。")
    parser.add_argument("--arch", type=str, default="mmoe", choices=["shared_bottom", "mmoe", "ple"])
    parser.add_argument("--targets", type=str, default="is_click,long_view,is_like")
    parser.add_argument("--task-weights", type=str, default="1.0,1.0,1.0")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--expert-dims", type=str, default="256,128")
    parser.add_argument("--tower-dims", type=str, default="64")
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--num-specific-experts", type=int, default=1)
    parser.add_argument("--num-shared-experts", type=int, default=1)
    parser.add_argument("--att-dims", type=str, default="80,40")
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--seq-fields", type=str, default="primary_tag")
    parser.add_argument("--seq-pooling", type=str, default="attention", choices=["attention", "mean"])
    parser.add_argument("--use-softmax", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "adamw"])
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--no-check-sklearn", action="store_true")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--save-json", type=Path, default=None)
    return parser.parse_args()


def print_gate_distribution(
    task_names: tuple[str, ...],
    gate_mean: list[list[float]],
    gate_std: list[list[float]],
    arch: str = "mmoe",
    num_specific_experts: int = 1,
    num_shared_experts: int = 1,
) -> None:
    """打印 MMoE 或 PLE 各任务在测试集上的专家门控权重均值与标准差。"""
    num_cols = len(gate_mean[0])
    if arch == "ple":
        col_labels = [f"Spec {e:>1d}" for e in range(num_specific_experts)] + [
            f"Shared {e:>1d}" for e in range(num_shared_experts)
        ]
        if len(col_labels) != num_cols:
            col_labels = [f"Expert {e:>1d}" for e in range(num_cols)]
        title = "--- PLE (CGC) Test Gate Weight Distribution ---"
    else:
        col_labels = [f"Expert {e:>1d}" for e in range(num_cols)]
        title = "--- MMoE Test Gate Weight Distribution ---"

    extra_sum = arch == "ple" and (num_specific_experts > 1 or num_shared_experts > 1)
    header = f"{'Task':<12} | " + " | ".join(f"{label} (mean±std)" for label in col_labels)
    if extra_sum:
        header += " | Spec Sum / Shared Sum"
    print(f"\n{title}")
    print(header)
    print("-" * len(header))
    for k, name in enumerate(task_names):
        cells = " | ".join(
            f"{gate_mean[k][e]:.4f} ± {gate_std[k][e]:.4f}   " for e in range(num_cols)
        )
        if extra_sum:
            spec_sum = sum(gate_mean[k][:num_specific_experts])
            shared_sum = sum(gate_mean[k][num_specific_experts:])
            cells += f" | {spec_sum:.4f} / {shared_sum:.4f}"
        print(f"{name:<12} | {cells}")


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    task_names = parse_str_list(args.targets)
    task_weights = tuple(parse_float_list(args.task_weights))
    if len(task_weights) != len(task_names):
        raise ValueError(
            f"task_weights 长度（{len(task_weights)}）必须与 targets 长度（{len(task_names)}）一致"
        )

    expert_dims = tuple(parse_int_list(args.expert_dims))
    tower_dims = tuple(parse_int_list(args.tower_dims))
    att_dims = tuple(parse_int_list(args.att_dims))
    seq_fields = parse_str_list(args.seq_fields)
    seeds = parse_int_list(args.seeds) if args.seeds else [args.seed]
    device = resolve_device(args.device)

    run_tag = format_run_tag(args, expert_dims, tower_dims, seq_fields)

    meta = load_meta(args.data_dir)
    history_store = ClickHistoryStore(args.data_dir, meta)

    print(
        f"Loading Train & Val splits (targets={task_names}, seq_len={args.seq_len}, "
        f"max_rows={args.max_rows})..."
    )
    train_ds = KuaiRandDataset(
        split="train",
        data_dir=args.data_dir,
        target_cols=list(task_names),
        seq_len=args.seq_len,
        history_store=history_store,
        max_rows=args.max_rows,
    )
    val_ds = KuaiRandDataset(
        split="val",
        data_dir=args.data_dir,
        target_cols=list(task_names),
        seq_len=args.seq_len,
        history_store=history_store,
        max_rows=args.max_rows,
    )
    field_dims = train_ds.field_dims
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

        set_seed(seed)
        model = MultiTaskDeepFMDIN(
            field_dims=field_dims,
            target_field_indices=target_field_indices,
            num_tasks=len(task_names),
            arch=args.arch,
            embed_dim=args.embed_dim,
            expert_dims=expert_dims,
            tower_dims=tower_dims,
            num_experts=args.num_experts,
            num_specific_experts=args.num_specific_experts,
            num_shared_experts=args.num_shared_experts,
            att_dims=att_dims,
            dropout=args.dropout,
            seq_pooling=args.seq_pooling,
            use_softmax=args.use_softmax,
            seq_fields=seq_fields,
        )
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if args.arch == "mmoe":
            exp_note = f" | num_experts={args.num_experts}"
        elif args.arch == "ple":
            total_exp = len(task_names) * args.num_specific_experts + args.num_shared_experts
            exp_note = (
                f" | spec={args.num_specific_experts}, shared={args.num_shared_experts} "
                f"(total={total_exp})"
            )
        else:
            exp_note = ""
        print(
            f"Arch={args.arch}{exp_note} | expert_dims={expert_dims} | tower_dims={tower_dims} | "
            f"embed_dim={args.embed_dim} | seq_len={args.seq_len} ({seq_fields}) | "
            f"dropout={args.dropout} | lr={args.lr:g} | wd={args.weight_decay:g} | "
            f"weights={task_weights} | params={n_params:,} | device={device}"
        )

        train_loader = BatchDataLoader(train_ds, batch_size=args.batch_size, shuffle=True, seed=seed)
        ckpt_path = args.checkpoint_dir / f"{run_tag}_seed{seed}.pt"
        config = MultiTaskTrainConfig(
            task_names=task_names,
            task_weights=task_weights,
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

        result = fit_multitask_ranking(model, train_loader, val_loader, config)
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

    del train_ds, val_ds, val_loader
    gc.collect()

    print("\nEvaluating best checkpoint(s) on Test split...")
    test_ds = KuaiRandDataset(
        split="test",
        data_dir=args.data_dir,
        target_cols=list(task_names),
        seq_len=args.seq_len,
        history_store=history_store,
        max_rows=args.max_rows,
    )
    test_loader = BatchDataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False)

    for idx, run in enumerate(seed_runs):
        model = MultiTaskDeepFMDIN(
            field_dims=field_dims,
            target_field_indices=target_field_indices,
            num_tasks=len(task_names),
            arch=args.arch,
            embed_dim=args.embed_dim,
            expert_dims=expert_dims,
            tower_dims=tower_dims,
            num_experts=args.num_experts,
            num_specific_experts=args.num_specific_experts,
            num_shared_experts=args.num_shared_experts,
            att_dims=att_dims,
            dropout=args.dropout,
            seq_pooling=args.seq_pooling,
            use_softmax=args.use_softmax,
            seq_fields=seq_fields,
        ).to(device)
        model.load_state_dict(torch.load(run["checkpoint"], map_location=device, weights_only=True))
        test_metrics = evaluate_multitask(
            model=model,
            loader=test_loader,
            task_names=task_names,
            device=device,
            check_sklearn=(not args.no_check_sklearn) and (idx == 0),
            collect_gates=(args.arch in ("mmoe", "ple")),
        )
        run["test"] = test_metrics
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    total_wall_s = time.perf_counter() - t0

    print("\n================ Multi-Task Test Summary ================")
    for run in seed_runs:
        print(f"Seed={run['seed']} | Best Epoch={run['best_epoch']} | Mean Test AUC={run['test']['mean_auc']:.5f} | Mean Test GAUC={run['test']['mean_gauc']:.5f}")
        for name in task_names:
            tm = run["test"]["tasks"][name]
            vm = run["val"]["tasks"][name]
            print(
                f"  {name:<10s} | Val AUC/GAUC={vm['auc']:.5f}/{vm['gauc']:.5f} | "
                f"Test AUC/GAUC={tm['auc']:.5f}/{tm['gauc']:.5f} | "
                f"LogLoss={tm['logloss']:.5f} | Old/New={tm['old_video_auc']:.5f}/{tm['new_video_auc']:.5f}"
            )
        if "gate_mean" in run["test"] and "gate_std" in run["test"]:
            print_gate_distribution(
                task_names,
                run["test"]["gate_mean"],
                run["test"]["gate_std"],
                arch=args.arch,
                num_specific_experts=args.num_specific_experts,
                num_shared_experts=args.num_shared_experts,
            )

    if len(seed_runs) > 1:
        print("\n--- Multi-Seed Mean ± Std ---")
        for name in task_names:
            aucs = np.array([r["test"]["tasks"][name]["auc"] for r in seed_runs])
            gaucs = np.array([r["test"]["tasks"][name]["gauc"] for r in seed_runs])
            print(
                f"  {name:<10s} | Test AUC={aucs.mean():.5f} ± {aucs.std(ddof=1):.5f} | "
                f"Test GAUC={gaucs.mean():.5f} ± {gaucs.std(ddof=1):.5f}"
            )
        mean_aucs = np.array([r["test"]["mean_auc"] for r in seed_runs])
        mean_gaucs = np.array([r["test"]["mean_gauc"] for r in seed_runs])
        print(
            f"  {'MEAN':<10s} | Test AUC={mean_aucs.mean():.5f} ± {mean_aucs.std(ddof=1):.5f} | "
            f"Test GAUC={mean_gaucs.mean():.5f} ± {mean_gaucs.std(ddof=1):.5f}"
        )
        if all("gate_mean" in r["test"] for r in seed_runs):
            gate_arr = np.array([r["test"]["gate_mean"] for r in seed_runs], dtype=np.float64)
            print_gate_distribution(
                task_names,
                gate_arr.mean(axis=0).tolist(),
                gate_arr.std(axis=0, ddof=1).tolist(),
                arch=args.arch,
                num_specific_experts=args.num_specific_experts,
                num_shared_experts=args.num_shared_experts,
            )

    print(f"Total wall time : {total_wall_s:.1f}s")

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "arch": args.arch,
                "targets": list(task_names),
                "task_weights": list(task_weights),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "embed_dim": args.embed_dim,
                "expert_dims": list(expert_dims),
                "tower_dims": list(tower_dims),
                "num_experts": args.num_experts,
                "num_specific_experts": args.num_specific_experts,
                "num_shared_experts": args.num_shared_experts,
                "att_dims": list(att_dims),
                "seq_len": args.seq_len,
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
            "wall_time_s": total_wall_s,
        }
        args.save_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved JSON      : {args.save_json}")


if __name__ == "__main__":
    main()
