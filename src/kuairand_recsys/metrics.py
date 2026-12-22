"""排序与召回评估指标模块（AUC、GAUC、LogLoss、Recall@K、NDCG@K）。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """基于 Mann-Whitney U 秩和公式计算 ROC-AUC，时间复杂度 O(N log N)。

    计算公式：
        AUC = (sum_{i: y_i = 1} rank_i - P * (P + 1) / 2) / (P * N)
    其中：
        - P 为正样本数量（y_true == 1）
        - N 为负样本数量（y_true == 0）
        - rank_i 为按 y_score 升序排列后的 1-based 平均秩（相同预测分必须共享平均秩，
          例如并列第 2、3 位的样本均取 2.5）

    Args:
        y_true: 一维二分类真实标签（0 或 1），形状 `(M,)`。
        y_score: 一维预测概率或 logit，形状 `(M,)`。

    Returns:
        范围在 `[0.0, 1.0]` 的标量 AUC。

    Raises:
        ValueError: 标签仅包含单一类别（全 0 或全 1），或 `y_true` 与 `y_score` 形状不一致时抛出。
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if y_true.ndim != 1 or y_score.ndim != 1 or y_true.shape != y_score.shape:
        raise ValueError("形状不匹配")
    order = np.argsort(y_score)
    sorted_scores = y_score[order]
    n = len(y_score)
    boundaries = np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:])+1
    starts = np.concat([[0],boundaries])
    ends = np.concat([boundaries,[n]])
    average_ranks = (ends+starts+1)/2
    ranks = np.empty(n)
    ranks[order] = np.repeat(average_ranks,ends-starts)

    positive = y_true == 1
    n_pos = int(positive.sum())
    n_neg = int(n-n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("除0错误")
    return float((ranks[positive].sum()-(n_pos+1)*n_pos/2)/(n_pos*n_neg))



def compute_gauc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    user_ids: np.ndarray,
) -> float:
    """按用户曝光量加权计算 Group AUC（GAUC）。

    计算公式：
        GAUC = sum_{u in U_valid} (n_u * AUC_u) / sum_{u in U_valid} n_u
    其中：
        - U_valid 为同时包含正样本和负样本的有效用户集合（全正或全负用户跳过）
        - n_u 为用户 u 的曝光样本数
        - AUC_u 为用户在组内计算得到的 AUC

    Args:
        y_true: 一维二分类真实标签，形状 `(M,)`。
        y_score: 一维预测概率或 logit，形状 `(M,)`。
        user_ids: 一维用户 ID，形状 `(M,)`。

    Returns:
        范围在 `[0.0, 1.0]` 的标量 GAUC。

    Raises:
        ValueError: 不存在任何同时包含正负样本的有效用户时抛出。
    """
    weighted_sum = 0.0
    total_weight = 0
    order = np.argsort(user_ids)
    sorted_users = user_ids[order]
    sorted_s = y_score[order]
    sorted_y = y_true[order]
    n = len(user_ids)
    boundaries = np.flatnonzero(sorted_users[1:] != sorted_users[:-1])+1
    starts = np.concat([[0],boundaries])
    ends = np.concat([boundaries,[n]])
    for start,end in zip(starts,ends):
        user_labels = sorted_y[start:end]
        user_scores = sorted_s[start:end]
        weight = len(user_scores)
        n_pos = user_labels.sum()
        if n_pos == weight or n_pos == 0:
            continue
        weighted_sum+=weight*compute_auc(user_labels,user_scores)
        total_weight+=weight
    if total_weight == 0:
        raise ValueError("不存在同时包含正负样本的有效用户")
    return float(weighted_sum/total_weight)



def compute_logloss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-7) -> float:
    """计算二分类交叉熵损失（LogLoss）。"""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y_t * np.log(y_p) + (1.0 - y_t) * np.log(1.0 - y_p)))


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    user_ids: np.ndarray | None = None,
    is_new_video: np.ndarray | None = None,
    check_sklearn: bool = False,
    sklearn_atol: float = 1e-6,
) -> dict[str, float]:
    """汇总计算二分类排序指标（AUC、GAUC、LogLoss 及新老视频分组 AUC）。"""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    auc = compute_auc(y_true, y_prob)
    results: dict[str, float] = {
        "auc": auc,
        "logloss": compute_logloss(y_true, y_prob),
    }

    if check_sklearn:
        sk_auc = float(roc_auc_score(y_true, y_prob))
        diff = abs(auc - sk_auc)
        results["sklearn_auc"] = sk_auc
        results["auc_sklearn_diff"] = diff
        if diff > sklearn_atol:
            raise AssertionError(
                f"自定义 AUC ({auc:.8f}) 与 sklearn roc_auc_score ({sk_auc:.8f}) "
                f"偏差为 {diff:.2e} > {sklearn_atol:.2e}"
            )

    if user_ids is not None:
        results["gauc"] = compute_gauc(y_true, y_prob, user_ids)

    if is_new_video is not None:
        new_mask = np.asarray(is_new_video, dtype=bool)
        old_mask = ~new_mask
        if new_mask.any() and len(np.unique(y_true[new_mask])) == 2:
            results["new_video_auc"] = compute_auc(y_true[new_mask], y_prob[new_mask])
        if old_mask.any() and len(np.unique(y_true[old_mask])) == 2:
            results["old_video_auc"] = compute_auc(y_true[old_mask], y_prob[old_mask])

    return results


def compute_recall_at_k(
    retrieved_items: np.ndarray,
    ground_truth: Sequence[set[int]],
    k: int,
) -> float:
    """按有效用户宏平均计算召回率 Recall@K。

    计算公式：
        Recall@K_u = |retrieved_u[:K] ∩ GT_u| / |GT_u|
        Recall@K = (1 / |U_valid|) * sum_{u in U_valid} Recall@K_u
    其中 `U_valid` 为真实正样本集合非空（`|GT_u| > 0`）的用户集合。

    Args:
        retrieved_items: 二维整数数组，形状 `(U, K_max)`，每行按预测得分从高到低排列去重后的候选物品 ID。
        ground_truth: 长度为 `U` 的序列，每个元素为对应用户在评估期真实点击的物品 ID 集合。
        k: 截断位置 `K`，满足 `1 <= k <= K_max`。

    Returns:
        范围在 `[0.0, 1.0]` 的标量 Recall@K。

    Raises:
        ValueError: 输入维度/长度不匹配、`k` 越界，或不存在任何正样本非空的有效用户时抛出。
    """
    retrieved = np.asarray(retrieved_items)
    if retrieved.ndim != 2:
        raise ValueError(f"retrieved_items 必须为二维数组，当前形状为 {retrieved.shape}")
    if len(ground_truth) != retrieved.shape[0]:
        raise ValueError(
            f"ground_truth 长度 ({len(ground_truth)}) 与 retrieved_items 行数 ({retrieved.shape[0]}) 不一致"
        )
    if k <= 0 or k > retrieved.shape[1]:
        raise ValueError(f"k 必须满足 1 <= k <= {retrieved.shape[1]}，当前收到 {k}")
    if not any(len(gt) > 0 for gt in ground_truth):
        raise ValueError("不存在任何正样本集合非空的有效用户")
    valid_users = 0
    total = 0
    for items,gt in zip(retrieved_items,ground_truth):
        if len(gt) == 0:
            continue
        valid_users+=1
        target_k = items[:k]
        hits = sum(1 for item in target_k if item in gt)
        total += hits/len(gt)
    return total/valid_users



def compute_ndcg_at_k(
    retrieved_items: np.ndarray,
    ground_truth: Sequence[set[int]],
    k: int,
) -> float:
    """按有效用户宏平均计算二值相关性归一化折损累计增益 NDCG@K。

    计算公式（位置 `r` 为 1-based，即 `r = 1, 2, ..., K`）：
        DCG@K_u  = sum_{r=1}^{K} I(item_{u,r} in GT_u) / log2(r + 1)
        IDCG@K_u = sum_{r=1}^{min(K, |GT_u|)} 1 / log2(r + 1)
        NDCG@K_u = DCG@K_u / IDCG@K_u
        NDCG@K   = (1 / |U_valid|) * sum_{u in U_valid} NDCG@K_u

    Args:
        retrieved_items: 二维整数数组，形状 `(U, K_max)`，每行按预测得分从高到低排列去重后的候选物品 ID。
        ground_truth: 长度为 `U` 的序列，每个元素为对应用户在评估期真实点击的物品 ID 集合。
        k: 截断位置 `K`，满足 `1 <= k <= K_max`。

    Returns:
        范围在 `[0.0, 1.0]` 的标量 NDCG@K。

    Raises:
        ValueError: 输入维度/长度不匹配、`k` 越界，或不存在任何正样本非空的有效用户时抛出。
    """
    retrieved = np.asarray(retrieved_items)
    if retrieved.ndim != 2:
        raise ValueError(f"retrieved_items 必须为二维数组，当前形状为 {retrieved.shape}")
    if len(ground_truth) != retrieved.shape[0]:
        raise ValueError(
            f"ground_truth 长度 ({len(ground_truth)}) 与 retrieved_items 行数 ({retrieved.shape[0]}) 不一致"
        )
    if k <= 0 or k > retrieved.shape[1]:
        raise ValueError(f"k 必须满足 1 <= k <= {retrieved.shape[1]}，当前收到 {k}")
    if not any(len(gt) > 0 for gt in ground_truth):
        raise ValueError("不存在任何正样本集合非空的有效用户")
    discounts = 1.0 / np.log2(np.arange(2, k+2))  # [k,]
    valid_users = 0
    total = 0
    for row,gt in zip(retrieved_items[:,:k],ground_truth):
        if len(gt) == 0:
            continue
        valid_users+=1
        tmp = min(len(gt),k)
        dcg = sum(discounts[idx] for idx in range(k) if row[idx] in gt)
        idcg = sum(discounts[idx] for idx in range(tmp))
        total+=(dcg/idcg)
    
    return total/valid_users


def evaluate_retrieval_topk(
    retrieved_items: np.ndarray,
    ground_truth: Sequence[set[int]],
    ks: Sequence[int] = (20, 50, 100),
) -> dict[str, float]:
    """批量汇总多截断位置的 Recall@K 与 NDCG@K 召回指标。"""
    results: dict[str, float] = {}
    for k in ks:
        results[f"recall@{k}"] = compute_recall_at_k(retrieved_items, ground_truth, k=int(k))
        results[f"ndcg@{k}"] = compute_ndcg_at_k(retrieved_items, ground_truth, k=int(k))
    return results
