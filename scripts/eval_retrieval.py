"""双塔召回与热门视频基线全库 Top-K 评估脚本。

支持在指定评估划分（默认 `test`）上对全部候选视频（64.2 万唯一视频）以及老视频子池
（19.2 万训练集出现过的视频）执行精确分块 Top-K 检索，汇总 Recall@20/50/100、
NDCG@20/50/100 及覆盖率、冷启动占比、平均热度等诊断指标。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from kuairand_recsys.metrics import evaluate_retrieval_topk
from kuairand_recsys.models import DSSM
from kuairand_recsys.retrieval_data import (
    ItemCatalog,
    ItemFrequencyTable,
    RetrievalEvalData,
)
from kuairand_recsys.retrieval_eval import (
    chunked_exact_topk,
    encode_all_items,
    encode_all_users,
)


def _popular_topk(
    catalog: ItemCatalog,
    freq_table: ItemFrequencyTable,
    num_users: int,
    k_max: int,
    subset_mask: np.ndarray | None = None,
) -> np.ndarray:
    """按训练集点击频次降序构造全局热门视频基线 Top-K 列表。"""
    vids = catalog.raw_video_ids if subset_mask is None else catalog.raw_video_ids[subset_mask]
    idx = np.searchsorted(freq_table.sorted_vids, vids)
    in_bounds = idx < len(freq_table.sorted_vids)
    safe_idx = np.where(in_bounds, idx, 0)
    matched = in_bounds & (freq_table.sorted_vids[safe_idx] == vids)
    counts = np.where(matched, freq_table.counts[safe_idx], 0)

    # 主排序：训练集点击次数降序；次排序：原始视频 ID 升序保证确定性
    order = np.lexsort((vids, -counts))[:k_max]
    top_vids = vids[order]
    return np.broadcast_to(top_vids[None, :], (num_users, k_max)).copy()


def _diagnostic_stats(
    retrieved_items: np.ndarray,
    catalog: ItemCatalog,
    freq_table: ItemFrequencyTable,
    k: int = 50,
) -> dict[str, float]:
    """统计 Top-K 召回结果的覆盖率、新视频占比与平均训练集点击热度。"""
    top_k = retrieved_items[:, :k]
    uniq_retrieved = int(len(np.unique(top_k)))
    coverage = uniq_retrieved / float(len(catalog))

    # 映射回候选池判断是否为冷启动新视频
    pos = np.searchsorted(catalog.raw_video_ids, top_k)
    new_ratio = float(catalog.is_new_video[pos].mean())

    # 映射回训练集点击频次统计平均热度
    f_idx = np.searchsorted(freq_table.sorted_vids, top_k)
    in_bounds = f_idx < len(freq_table.sorted_vids)
    safe_idx = np.where(in_bounds, f_idx, 0)
    matched = in_bounds & (freq_table.sorted_vids[safe_idx] == top_k)
    train_clicks = np.where(matched, freq_table.counts[safe_idx], 0)

    return {
        f"unique_items@{k}": uniq_retrieved,
        f"coverage@{k}": coverage,
        f"new_video_ratio@{k}": new_ratio,
        f"avg_train_clicks@{k}": float(train_clicks.mean()),
    }


def evaluate_popular(
    eval_data: RetrievalEvalData,
    catalog: ItemCatalog,
    freq_table: ItemFrequencyTable,
    ks: tuple[int, ...],
) -> dict[str, Any]:
    """评估训练集热门视频基线。"""
    k_max = max(ks)
    full_top = _popular_topk(catalog, freq_table, len(eval_data), k_max=k_max)
    warm_mask = ~catalog.is_new_video
    warm_top = _popular_topk(catalog, freq_table, len(eval_data), k_max=k_max, subset_mask=warm_mask)

    return {
        "name": "popular_baseline",
        "full_catalog": {
            "num_candidates": len(catalog),
            "metrics": evaluate_retrieval_topk(full_top, eval_data.ground_truth, ks=ks),
            "diagnostics": _diagnostic_stats(full_top, catalog, freq_table, k=min(50, k_max)),
        },
        "warm_catalog": {
            "num_candidates": int(warm_mask.sum()),
            "metrics": evaluate_retrieval_topk(warm_top, eval_data.warm_ground_truth, ks=ks),
        },
    }


def evaluate_checkpoint(
    ckpt_path: Path,
    data_dir: str | Path,
    split: str,
    catalog: ItemCatalog,
    freq_table: ItemFrequencyTable,
    ks: tuple[int, ...],
    device: torch.device,
) -> dict[str, Any]:
    """加载已训练的 DSSM 权重并执行全库及老视频子池召回评估。"""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    eval_data = RetrievalEvalData(
        split=split,
        data_dir=data_dir,
        seq_len=int(cfg["seq_len"]),
        seq_fields=tuple(cfg["seq_fields"]),
    )

    model = DSSM(
        user_field_dims=cfg["user_field_dims"],
        item_field_dims=cfg["item_field_dims"],
        seq_item_indices=cfg["seq_item_indices"],
        embed_dim=int(cfg["embed_dim"]),
        user_mlp_dims=tuple(cfg["user_mlp_dims"]),
        item_mlp_dims=tuple(cfg["item_mlp_dims"]),
        output_dim=int(cfg["output_dim"]),
        dropout=float(cfg["dropout"]),
        l2_norm=True,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    k_max = max(ks)
    user_embs = encode_all_users(model, eval_data, device=device)
    item_embs = encode_all_items(model, catalog, device=device)

    full_top = chunked_exact_topk(user_embs, item_embs, catalog.raw_video_ids, k_max=k_max, device=device)
    warm_mask = ~catalog.is_new_video
    warm_top = chunked_exact_topk(
        user_embs,
        item_embs[torch.from_numpy(warm_mask)],
        catalog.raw_video_ids[warm_mask],
        k_max=k_max,
        device=device,
    )

    return {
        "name": ckpt_path.stem,
        "loss": cfg["loss"],
        "best_epoch": ckpt.get("best_epoch"),
        "full_catalog": {
            "num_candidates": len(catalog),
            "metrics": evaluate_retrieval_topk(full_top, eval_data.ground_truth, ks=ks),
            "diagnostics": _diagnostic_stats(full_top, catalog, freq_table, k=min(50, k_max)),
        },
        "warm_catalog": {
            "num_candidates": int(warm_mask.sum()),
            "metrics": evaluate_retrieval_topk(warm_top, eval_data.warm_ground_truth, ks=ks),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KuaiRand-1K 全库 Top-K 召回评估")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--ks", type=str, default="20,50,100")
    parser.add_argument("--include-popular", action="store_true", help="同时评估训练集热门视频基线")
    parser.add_argument("--checkpoints", type=str, nargs="*", default=[], help="待评估的 DSSM 权重路径列表")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ks = tuple(int(x.strip()) for x in args.ks.split(",") if x.strip())
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    t0 = time.perf_counter()
    catalog = ItemCatalog(args.split, data_dir=args.data_dir, clicked_only=False)
    freq_table = ItemFrequencyTable.from_train_clicks(data_dir=args.data_dir)
    print(
        f"[候选池] {args.split} 全量视频={len(catalog):,} "
        f"(老视频={(~catalog.is_new_video).sum():,}, 新视频={catalog.is_new_video.sum():,}) | "
        f"加载耗时 {time.perf_counter() - t0:.1f}s"
    )

    all_results: list[dict[str, Any]] = []
    if args.include_popular:
        eval_data_pop = RetrievalEvalData(split=args.split, data_dir=args.data_dir, seq_len=0, seq_fields=())
        res_pop = evaluate_popular(eval_data_pop, catalog, freq_table, ks=ks)
        all_results.append(res_pop)
        print("[结果]", json.dumps(res_pop, ensure_ascii=False))

    for ckpt_str in args.checkpoints:
        ckpt_path = Path(ckpt_str)
        res = evaluate_checkpoint(
            ckpt_path=ckpt_path,
            data_dir=args.data_dir,
            split=args.split,
            catalog=catalog,
            freq_table=freq_table,
            ks=ks,
            device=device,
        )
        all_results.append(res)
        print("[结果]", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
