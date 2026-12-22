"""双塔召回全库编码与分块精确 Top-K 检索公共工具。"""

from __future__ import annotations

import numpy as np
import torch

from kuairand_recsys.models import DSSM
from kuairand_recsys.retrieval_data import ItemCatalog, RetrievalEvalData


def encode_all_users(
    model: DSSM,
    eval_data: RetrievalEvalData,
    device: torch.device,
    batch_size: int = 512,
) -> torch.Tensor:
    """分批编码评估用户的召回查询向量，返回 `(U, D)` 张量。"""
    model.eval()
    chunks: list[torch.Tensor] = []
    n_users = len(eval_data)
    with torch.no_grad():
        for start in range(0, n_users, batch_size):
            end = min(start + batch_size, n_users)
            ux = eval_data.user_x[start:end].to(device, non_blocking=True)
            h_ids = (
                eval_data.hist_ids[start:end].to(device, non_blocking=True)
                if eval_data.hist_ids is not None
                else None
            )
            h_mask = (
                eval_data.hist_mask[start:end].to(device, non_blocking=True)
                if eval_data.hist_mask is not None
                else None
            )
            chunks.append(model.encode_user(ux, hist_ids=h_ids, hist_mask=h_mask))
    return torch.cat(chunks, dim=0)


def encode_all_items(
    model: DSSM,
    catalog: ItemCatalog,
    device: torch.device,
    batch_size: int = 8192,
) -> torch.Tensor:
    """分批编码候选池内全部视频的向量，返回 `(N_items, D)` CPU 张量以节省显存。"""
    model.eval()
    chunks: list[torch.Tensor] = []
    n_items = len(catalog)
    with torch.no_grad():
        for start in range(0, n_items, batch_size):
            end = min(start + batch_size, n_items)
            idx = np.arange(start, end, dtype=np.int64)
            ix = catalog.get_batch(idx).to(device, non_blocking=True)
            chunks.append(model.encode_item(ix).cpu())
    return torch.cat(chunks, dim=0)


def chunked_exact_topk(
    user_embs: torch.Tensor,
    item_embs: torch.Tensor,
    item_raw_ids: np.ndarray,
    k_max: int,
    device: torch.device,
    item_chunk_size: int = 65536,
) -> np.ndarray:
    """分块精确矩阵乘检索 Top-K，避免大候选池显存溢出。"""
    u_dev = user_embs.to(device)
    n_users = u_dev.size(0)
    n_items = item_embs.size(0)
    top_scores = torch.full((n_users, k_max), -float("inf"), device=device)
    top_indices = torch.zeros((n_users, k_max), dtype=torch.long, device=device)

    with torch.no_grad():
        for start in range(0, n_items, item_chunk_size):
            end = min(start + item_chunk_size, n_items)
            i_chunk = item_embs[start:end].to(device, non_blocking=True)
            scores = u_dev @ i_chunk.T
            k_cur = min(k_max, end - start)
            chunk_scores, chunk_local_idx = torch.topk(scores, k=k_cur, dim=1)
            chunk_global_idx = chunk_local_idx + start

            merged_scores = torch.cat([top_scores, chunk_scores], dim=1)
            merged_idx = torch.cat([top_indices, chunk_global_idx], dim=1)
            top_scores, sel = torch.topk(merged_scores, k=k_max, dim=1)
            top_indices = torch.gather(merged_idx, dim=1, index=sel)

    top_idx_np = top_indices.cpu().numpy()
    return item_raw_ids[top_idx_np]
