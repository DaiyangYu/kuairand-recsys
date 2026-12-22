"""双塔召回模型（DSSM）训练入口脚本。

支持三种召回对比损失：
- `random_neg`：均匀随机负采样 Sampled Softmax。
- `inbatch`：批内负采样 In-Batch Softmax（自动屏蔽同批次同视频假负样本）。
- `inbatch_logq`：带训练集点击频次 `log Q` 纠偏的批内负采样 Softmax。

训练过程严格仅使用训练集点击正样本、训练集视频池与训练集点击频次分布，
在验证集点击样本上按采样对比损失执行早停并保存最优权重。
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from kuairand_recsys.data import ClickHistoryStore
from kuairand_recsys.metrics import evaluate_retrieval_topk
from kuairand_recsys.models import DSSM, inbatch_softmax_loss, random_neg_softmax_loss
from kuairand_recsys.retrieval_data import (
    ItemCatalog,
    ItemFrequencyTable,
    RetrievalBatchLoader,
    RetrievalClickDataset,
    RetrievalEvalData,
)
from kuairand_recsys.retrieval_eval import (
    chunked_exact_topk,
    encode_all_items,
    encode_all_users,
)


def parse_int_tuple(text: str) -> tuple[int, ...]:
    """将逗号分隔的整数字符串解析为元组。"""
    return tuple(int(x.strip()) for x in text.split(",") if x.strip())


def parse_str_tuple(text: str) -> tuple[str, ...]:
    """将逗号分隔的字符串解析为元组（空字符串返回空元组）。"""
    return tuple(x.strip() for x in text.split(",") if x.strip())


def set_seed(seed: int) -> None:
    """固定随机种子以确保实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_batch_loss(
    model: DSSM,
    batch: dict[str, torch.Tensor],
    loss_type: str,
    temperature: float,
    device: torch.device,
    logq_alpha: float = 1.0,
) -> torch.Tensor:
    user_x = batch["user_x"].to(device, non_blocking=True)
    pos_item_x = batch["pos_item_x"].to(device, non_blocking=True)
    hist_ids = batch["hist_ids"].to(device, non_blocking=True) if "hist_ids" in batch else None
    hist_mask = batch["hist_mask"].to(device, non_blocking=True) if "hist_mask" in batch else None

    if loss_type == "random_neg":
        # 将正负视频拼接后单次通过视频塔，共享同一批次的 BatchNorm 统计量，避免 BN 分布泄密作弊
        neg_item_x = batch["neg_item_x"].to(device, non_blocking=True)
        u_emb = model.encode_user(user_x, hist_ids=hist_ids, hist_mask=hist_mask)
        all_items = torch.cat([pos_item_x, neg_item_x], dim=0)
        all_item_emb = model.encode_item(all_items)
        bs = pos_item_x.size(0)
        pos_emb, neg_emb = all_item_emb[:bs], all_item_emb[bs:]
        return random_neg_softmax_loss(u_emb, pos_emb, neg_emb, temperature=temperature)

    u_emb, pos_emb = model(user_x, pos_item_x, hist_ids=hist_ids, hist_mask=hist_mask)
    if loss_type == "inbatch":
        item_ids = batch["raw_video_id"].to(device, non_blocking=True)
        return inbatch_softmax_loss(u_emb, pos_emb, temperature=temperature, item_ids=item_ids)
    if loss_type == "inbatch_logq":
        item_ids = batch["raw_video_id"].to(device, non_blocking=True)
        item_log_q = batch["item_log_q"].to(device, non_blocking=True) * float(logq_alpha)
        return inbatch_softmax_loss(
            u_emb,
            pos_emb,
            temperature=temperature,
            item_log_q=item_log_q,
            item_ids=item_ids,
        )
    raise ValueError(f"暂不支持的损失类型：{loss_type!r}")


@torch.no_grad()
def evaluate_loss(
    model: DSSM,
    loader: RetrievalBatchLoader,
    loss_type: str,
    temperature: float,
    device: torch.device,
    logq_alpha: float = 1.0,
) -> float:
    """在验证集上计算平均召回对比损失。"""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    for batch in loader:
        bs = batch["user_x"].size(0)
        loss = _compute_batch_loss(
            model, batch, loss_type, temperature, device, logq_alpha=logq_alpha
        )
        total_loss += float(loss.item()) * bs
        total_samples += bs
    return total_loss / max(total_samples, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 KuaiRand-1K DSSM 双塔召回模型")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument(
        "--loss",
        type=str,
        default="random_neg",
        choices=["random_neg", "inbatch", "inbatch_logq"],
    )
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--user-mlp-dims", type=str, default="256,128")
    parser.add_argument("--item-mlp-dims", type=str, default="256,128")
    parser.add_argument("--output-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--seq-fields", type=str, default="primary_tag,author_id")
    parser.add_argument("--num-neg", type=int, default=1024, help="随机负采样每批次共享负样本数")
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--logq-alpha", type=float, default=1.0, help="logQ 纠偏阻尼系数 alpha")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-rows", type=int, default=None, help="仅用于快速冒烟测试的原始行数上限")
    parser.add_argument("--save-dir", type=str, default="checkpoints/retrieval")
    parser.add_argument("--run-name", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    user_mlp_dims = parse_int_tuple(args.user_mlp_dims)
    item_mlp_dims = parse_int_tuple(args.item_mlp_dims)
    seq_fields = parse_str_tuple(args.seq_fields)

    print(
        f"[配置] loss={args.loss}, logq_alpha={args.logq_alpha}, embed_dim={args.embed_dim}, output_dim={args.output_dim}, "
        f"seq_len={args.seq_len}, seq_fields={seq_fields}, bs={args.batch_size}, "
        f"num_neg={args.num_neg}, tau={args.temperature}, lr={args.lr}, seed={args.seed}, device={device}"
    )

    t0 = time.perf_counter()
    train_ds = RetrievalClickDataset(
        "train",
        data_dir=args.data_dir,
        seq_len=args.seq_len,
        seq_fields=seq_fields,
        max_rows=args.max_rows,
    )
    history_store: ClickHistoryStore | None = train_ds.history_store
    val_ds = RetrievalClickDataset(
        "val",
        data_dir=args.data_dir,
        seq_len=args.seq_len,
        seq_fields=seq_fields,
        history_store=history_store,
        max_rows=args.max_rows,
    )
    train_catalog = (
        ItemCatalog(
            "train",
            data_dir=args.data_dir,
            clicked_only=False,
            max_rows=args.max_rows,
        )
        if args.loss == "random_neg"
        else None
    )
    item_freq_table = (
        ItemFrequencyTable.from_train_clicks(
            data_dir=args.data_dir,
            max_rows=args.max_rows,
        )
        if args.loss == "inbatch_logq"
        else None
    )
    extra_msg = (
        f"Train 负采样视频池={len(train_catalog):,}"
        if train_catalog is not None
        else (
            f"Train logQ 覆盖视频={len(item_freq_table.sorted_vids):,}"
            if item_freq_table is not None
            else "批内负采样（无需外部视频池）"
        )
    )
    print(
        f"[数据] 加载完成 ({time.perf_counter() - t0:.1f}s) | "
        f"Train clicks={len(train_ds):,} | Val clicks={len(val_ds):,} | {extra_msg}"
    )

    num_neg = args.num_neg if args.loss == "random_neg" else 0
    train_loader = RetrievalBatchLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        seed=args.seed,
        neg_catalog=train_catalog,
        num_neg=num_neg,
        item_freq_table=item_freq_table,
    )
    val_loader = RetrievalBatchLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        seed=args.seed + 1000,
        neg_catalog=train_catalog,
        num_neg=num_neg,
        item_freq_table=item_freq_table,
    )

    # 正式训练时以验证集全库 Recall@50 作为统一早停与模型选择指标，消除不同损失量级偏差
    val_eval_data: RetrievalEvalData | None = None
    val_catalog: ItemCatalog | None = None
    if args.max_rows is None:
        val_eval_data = RetrievalEvalData(
            split="val",
            data_dir=args.data_dir,
            seq_len=args.seq_len,
            seq_fields=seq_fields,
            history_store=history_store,
        )
        val_catalog = ItemCatalog("val", data_dir=args.data_dir, clicked_only=False)
        print(f"[验证池] Val 用户={len(val_eval_data):,} | Val 全量候选视频={len(val_catalog):,}")

    model = DSSM(
        user_field_dims=train_ds.user_field_dims,
        item_field_dims=train_ds.item_field_dims,
        seq_item_indices=train_ds.seq_item_indices if args.seq_len > 0 else (),
        embed_dim=args.embed_dim,
        user_mlp_dims=user_mlp_dims,
        item_mlp_dims=item_mlp_dims,
        output_dim=args.output_dim,
        dropout=args.dropout,
        l2_norm=True,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[模型] DSSM 参数量={n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or f"dssm_{args.loss}_seed{args.seed}"
    ckpt_path = save_dir / f"{run_name}.pt"

    best_score = -float("inf") if val_eval_data is not None else float("inf")
    best_val_loss = float("inf")
    best_val_recall50 = 0.0
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_start = time.perf_counter()
        running_loss = 0.0
        seen = 0

        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            loss = _compute_batch_loss(
                model, batch, args.loss, args.temperature, device, logq_alpha=args.logq_alpha
            )
            loss.backward()
            optimizer.step()

            bs = batch["user_x"].size(0)
            running_loss += float(loss.item()) * bs
            seen += bs

            if step % 500 == 0:
                print(
                    f"  Epoch {epoch} | step {step}/{len(train_loader)} | "
                    f"train_loss={running_loss / seen:.4f}"
                )

        train_loss = running_loss / max(seen, 1)
        val_loss = evaluate_loss(
            model, val_loader, args.loss, args.temperature, device, logq_alpha=args.logq_alpha
        )

        val_metrics_str = ""
        val_recall50 = 0.0
        if val_eval_data is not None and val_catalog is not None:
            u_embs = encode_all_users(model, val_eval_data, device=device)
            i_embs = encode_all_items(model, val_catalog, device=device)
            top100 = chunked_exact_topk(u_embs, i_embs, val_catalog.raw_video_ids, k_max=100, device=device)
            val_m = evaluate_retrieval_topk(top100, val_eval_data.ground_truth, ks=(20, 50, 100))
            val_recall50 = val_m["recall@50"]
            val_metrics_str = (
                f" | val_R@20={val_m['recall@20']:.5f} "
                f"| val_R@50={val_m['recall@50']:.5f} "
                f"| val_R@100={val_m['recall@100']:.5f}"
            )
            improved = val_recall50 > best_score
        else:
            improved = val_loss < best_score

        elapsed = time.perf_counter() - ep_start
        print(
            f"[Epoch {epoch}/{args.epochs}] {elapsed:.1f}s | "
            f"train_loss={train_loss:.5f} | val_loss={val_loss:.5f}{val_metrics_str}"
        )

        if improved:
            best_score = val_recall50 if val_eval_data is not None else val_loss
            best_val_loss = val_loss
            best_val_recall50 = val_recall50
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "loss": args.loss,
                        "embed_dim": args.embed_dim,
                        "user_mlp_dims": user_mlp_dims,
                        "item_mlp_dims": item_mlp_dims,
                        "output_dim": args.output_dim,
                        "dropout": args.dropout,
                        "seq_len": args.seq_len,
                        "seq_fields": seq_fields,
                        "seq_item_indices": train_ds.seq_item_indices if args.seq_len > 0 else (),
                        "user_field_dims": train_ds.user_field_dims,
                        "item_field_dims": train_ds.item_field_dims,
                        "temperature": args.temperature,
                        "logq_alpha": args.logq_alpha,
                        "num_neg": num_neg,
                        "batch_size": args.batch_size,
                        "seed": args.seed,
                    },
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "best_val_recall50": best_val_recall50,
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"[早停] 验证指标连续 {bad_epochs} 轮未改善，停止训练（最优 Epoch {best_epoch}）。")
                break

    summary = {
        "run_name": run_name,
        "checkpoint": str(ckpt_path),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_recall50": best_val_recall50,
        "n_params": n_params,
    }
    print("[完成]", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
