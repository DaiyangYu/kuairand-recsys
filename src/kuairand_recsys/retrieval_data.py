"""双塔召回专用数据集、候选视频池与向量化批次加载器。

特征划分遵循线上双塔解耦原则：
- 用户塔特征（30 个）：静态/慢变用户画像特征 + 严格因果的历史点击序列（由 `ClickHistoryStore`
  按 `hist_end_idx` 动态切片，避免时间穿越）。
- 视频塔特征（14 个）：仅含视频自身与作者侧属性，支持离线全量预编码并写入 ANN 向量索引。
- 上下文特征（`tab`、`hourmin`、`day_of_week`）：离线按用户聚合检索跨越多时段与场景，
  本模块不纳入双塔输入以保持训练与离线全库评估口径一致。
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from kuairand_recsys.data import ClickHistoryStore, get_field_dims, load_meta

CONTEXT_FEATURES: tuple[str, ...] = (
    "tab",
    "hourmin",
    "day_of_week",
)

USER_FEATURES: tuple[str, ...] = (
    "user_id",
    "user_active_degree",
    "is_live_streamer",
    "is_video_author",
    "follow_user_num_range",
    "fans_user_num_range",
    "friend_user_num_range",
    "register_days_range",
    *[f"onehot_feat{i}" for i in range(18)],
    "follow_user_num_bin",
    "fans_user_num_bin",
    "friend_user_num_bin",
    "register_days_bin",
)

ITEM_FEATURES: tuple[str, ...] = (
    "video_id",
    "author_id",
    "music_id",
    "video_type",
    "upload_type",
    "visible_status",
    "music_type",
    "primary_tag",
    "secondary_tag",
    "duration_ms_bin",
    "video_age_days_bin",
    "server_width_bin",
    "server_height_bin",
    "aspect_ratio_bin",
)

ALLOWED_SEQ_FIELDS: tuple[str, ...] = ("video_id", "author_id", "primary_tag")


def get_retrieval_feature_spec(
    meta: dict[str, Any],
    seq_fields: tuple[str, ...] | list[str] = ("primary_tag", "author_id"),
) -> dict[str, Any]:
    """返回双塔模型的特征列名、词表大小及历史序列在视频塔中的共享索引。"""
    seq_tuple = tuple(seq_fields)
    for field in seq_tuple:
        if field not in ALLOWED_SEQ_FIELDS:
            raise ValueError(f"不支持的序列字段 {field!r}，可选：{ALLOWED_SEQ_FIELDS}")

    user_cols = list(USER_FEATURES)
    item_cols = list(ITEM_FEATURES)
    user_field_dims = get_field_dims(meta, user_cols)
    item_field_dims = get_field_dims(meta, item_cols)
    seq_item_indices = tuple(item_cols.index(f) for f in seq_tuple)

    return {
        "user_cols": user_cols,
        "item_cols": item_cols,
        "user_field_dims": user_field_dims,
        "item_field_dims": item_field_dims,
        "seq_fields": seq_tuple,
        "seq_item_indices": seq_item_indices,
    }


class _CompactFeatureMatrix:
    """按特征域词表大小分层采用 uint8/uint16/int32 的紧凑矩阵容器。"""

    def __init__(
        self,
        table: Any,
        cols: list[str],
        field_dims: list[int],
        row_indices: np.ndarray | None = None,
    ) -> None:
        self.n_fields = len(cols)
        self._u8_cols: list[int] = []
        self._u16_cols: list[int] = []
        self._i32_cols: list[int] = []
        for j, dim in enumerate(field_dims):
            if dim <= 255:
                self._u8_cols.append(j)
            elif dim <= 65535:
                self._u16_cols.append(j)
            else:
                self._i32_cols.append(j)

        n_rows = table.num_rows if row_indices is None else len(row_indices)
        self.n_rows = n_rows
        self._x_u8 = np.empty((n_rows, len(self._u8_cols)), dtype=np.uint8) if self._u8_cols else None
        self._x_u16 = np.empty((n_rows, len(self._u16_cols)), dtype=np.uint16) if self._u16_cols else None
        self._x_i32 = np.empty((n_rows, len(self._i32_cols)), dtype=np.int32) if self._i32_cols else None

        for k, j in enumerate(self._u8_cols):
            arr = table[cols[j]].to_numpy(zero_copy_only=False)
            self._x_u8[:, k] = arr if row_indices is None else arr[row_indices]
        for k, j in enumerate(self._u16_cols):
            arr = table[cols[j]].to_numpy(zero_copy_only=False)
            self._x_u16[:, k] = arr if row_indices is None else arr[row_indices]
        for k, j in enumerate(self._i32_cols):
            arr = table[cols[j]].to_numpy(zero_copy_only=False)
            self._x_i32[:, k] = arr if row_indices is None else arr[row_indices]

    def __len__(self) -> int:
        return self.n_rows

    def take(self, indices: np.ndarray) -> np.ndarray:
        """按一维索引取出 `(len(indices), n_fields)` 的 int64 特征矩阵。"""
        out = np.empty((len(indices), self.n_fields), dtype=np.int64)
        if self._x_u8 is not None:
            out[:, self._u8_cols] = self._x_u8[indices]
        if self._x_u16 is not None:
            out[:, self._u16_cols] = self._x_u16[indices]
        if self._x_i32 is not None:
            out[:, self._i32_cols] = self._x_i32[indices]
        return out


class ItemCatalog:
    """去重后的候选视频池，支持高效均匀随机负采样与全库视频向量编码。"""

    def __init__(
        self,
        split: str,
        data_dir: str | Path = "data/processed",
        clicked_only: bool = False,
        max_rows: int | None = None,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split 必须为 'train'、'val' 或 'test'，当前收到 {split!r}")

        self.split = split
        self.data_dir = Path(data_dir)
        self.meta = load_meta(self.data_dir)
        self.item_cols = list(ITEM_FEATURES)
        self.item_field_dims = get_field_dims(self.meta, self.item_cols)

        read_cols = ["raw_video_id", "is_new_video"] + self.item_cols
        if clicked_only:
            read_cols.append("is_click")

        table = pq.read_table(self.data_dir / f"{split}.parquet", columns=read_cols)
        if max_rows is not None and max_rows < table.num_rows:
            table = table.slice(0, max_rows)

        raw_vid = table["raw_video_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        if clicked_only:
            click_idx = np.flatnonzero(table["is_click"].to_numpy(zero_copy_only=False) == 1)
            uniq_vid, rel_idx = np.unique(raw_vid[click_idx], return_index=True)
            first_idx = click_idx[rel_idx]
        else:
            uniq_vid, first_idx = np.unique(raw_vid, return_index=True)

        self.raw_video_ids = uniq_vid.astype(np.int64, copy=True)
        self.is_new_video = (
            table["is_new_video"].to_numpy(zero_copy_only=False)[first_idx].astype(np.bool_, copy=True)
        )
        self._features = _CompactFeatureMatrix(table, self.item_cols, self.item_field_dims, row_indices=first_idx)

        del table
        gc.collect()

    def __len__(self) -> int:
        return len(self.raw_video_ids)

    def get_batch(self, indices: np.ndarray) -> torch.Tensor:
        """按候选池下标批量提取视频特征张量 `(M, F_item)`。"""
        return torch.from_numpy(self._features.take(indices))

    def sample_uniform(
        self,
        num_neg: int,
        rng: np.random.Generator,
    ) -> tuple[torch.Tensor, np.ndarray]:
        """从候选视频池均匀随机采样 `num_neg` 条负样本视频特征及原始视频 ID。"""
        idx = rng.integers(0, len(self), size=int(num_neg), dtype=np.int64)
        return self.get_batch(idx), self.raw_video_ids[idx]


class ItemFrequencyTable:
    """仅在训练集点击流上拟合的视频采样概率查找表（用于 logQ 纠偏）。

    对于训练集点击日志中出现过的视频 `v`：
        `Q(v) = count_train_click(v) / total_train_clicks`
        `log_q(v) = log(Q(v))`
    对于验证集等非训练集中的冷启动未见视频，统一回退至最低平滑概率 `1 / total_train_clicks`，
    严格杜绝验证集/测试集分布泄露。
    """

    def __init__(
        self,
        raw_video_ids: np.ndarray,
        counts: np.ndarray,
        total_clicks: int,
    ) -> None:
        order = np.argsort(raw_video_ids)
        self.sorted_vids = raw_video_ids[order].astype(np.int64, copy=True)
        self.counts = counts[order].astype(np.int64, copy=True)
        self.total_clicks = int(total_clicks)
        probs = self.counts.astype(np.float64) / float(self.total_clicks)
        self.log_q = np.log(probs).astype(np.float32)
        self.unseen_log_q = float(np.log(1.0 / float(self.total_clicks)))

    @classmethod
    def from_train_clicks(
        cls,
        data_dir: str | Path = "data/processed",
        max_rows: int | None = None,
    ) -> "ItemFrequencyTable":
        """仅从 `train.parquet` 的 `is_click == 1` 记录统计视频点击频次分布。"""
        table = pq.read_table(
            Path(data_dir) / "train.parquet",
            columns=["raw_video_id", "is_click"],
        )
        if max_rows is not None and max_rows < table.num_rows:
            table = table.slice(0, max_rows)
        click_mask = table["is_click"].to_numpy(zero_copy_only=False) == 1
        clicked_vids = table["raw_video_id"].to_numpy(zero_copy_only=False)[click_mask].astype(np.int64, copy=False)
        uniq_vids, counts = np.unique(clicked_vids, return_counts=True)
        total = int(len(clicked_vids))
        del table
        gc.collect()
        return cls(uniq_vids, counts, total)

    def lookup_log_q(self, raw_video_ids: np.ndarray) -> np.ndarray:
        """批量查询一批原始视频 ID 的 `log Q(v)`（float32 数组）。"""
        q_vids = np.asarray(raw_video_ids, dtype=np.int64)
        idx = np.searchsorted(self.sorted_vids, q_vids)
        in_bounds = idx < len(self.sorted_vids)
        safe_idx = np.where(in_bounds, idx, 0)
        matched = in_bounds & (self.sorted_vids[safe_idx] == q_vids)
        return np.where(matched, self.log_q[safe_idx], self.unseen_log_q).astype(np.float32, copy=False)


class RetrievalClickDataset:
    """双塔召回正样本数据集（仅保留 `is_click == 1` 的用户-视频交互）。"""

    def __init__(
        self,
        split: str,
        data_dir: str | Path = "data/processed",
        seq_len: int = 20,
        seq_fields: tuple[str, ...] | list[str] = ("primary_tag", "author_id"),
        history_store: ClickHistoryStore | None = None,
        max_rows: int | None = None,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split 必须为 'train'、'val' 或 'test'，当前收到 {split!r}")

        self.split = split
        self.data_dir = Path(data_dir)
        self.meta = load_meta(self.data_dir)
        self.seq_len = int(seq_len)
        self.spec = get_retrieval_feature_spec(self.meta, seq_fields=seq_fields)
        self.user_cols: list[str] = self.spec["user_cols"]
        self.item_cols: list[str] = self.spec["item_cols"]
        self.user_field_dims: list[int] = self.spec["user_field_dims"]
        self.item_field_dims: list[int] = self.spec["item_field_dims"]
        self.seq_fields: tuple[str, ...] = self.spec["seq_fields"]
        self.seq_item_indices: tuple[int, ...] = self.spec["seq_item_indices"]

        aux_cols = ["raw_user_id", "raw_video_id", "is_click"]
        if self.seq_len > 0 and self.seq_fields:
            aux_cols.append("hist_end_idx")

        read_cols = aux_cols + self.user_cols + self.item_cols
        table = pq.read_table(self.data_dir / f"{split}.parquet", columns=read_cols)
        if max_rows is not None and max_rows < table.num_rows:
            table = table.slice(0, max_rows)

        click_indices = np.flatnonzero(table["is_click"].to_numpy(zero_copy_only=False) == 1)
        self._n_rows = len(click_indices)

        self._user_mat = _CompactFeatureMatrix(table, self.user_cols, self.user_field_dims, row_indices=click_indices)
        self._item_mat = _CompactFeatureMatrix(table, self.item_cols, self.item_field_dims, row_indices=click_indices)
        self.raw_user_id = (
            table["raw_user_id"].to_numpy(zero_copy_only=False)[click_indices].astype(np.int32, copy=True)
        )
        self.raw_video_id = (
            table["raw_video_id"].to_numpy(zero_copy_only=False)[click_indices].astype(np.int64, copy=True)
        )

        if self.seq_len > 0 and self.seq_fields:
            self.hist_end_idx = (
                table["hist_end_idx"].to_numpy(zero_copy_only=False)[click_indices].astype(np.int32, copy=True)
            )
            self.history_store = (
                history_store if history_store is not None else ClickHistoryStore(self.data_dir, self.meta)
            )
        else:
            self.hist_end_idx = None
            self.history_store = None

        del table
        gc.collect()

    def __len__(self) -> int:
        return self._n_rows

    def get_batch(self, indices: np.ndarray) -> dict[str, torch.Tensor]:
        """按正样本下标做向量化批量取数。"""
        batch: dict[str, torch.Tensor] = {
            "user_x": torch.from_numpy(self._user_mat.take(indices)),
            "pos_item_x": torch.from_numpy(self._item_mat.take(indices)),
            "raw_user_id": torch.from_numpy(self.raw_user_id[indices]),
            "raw_video_id": torch.from_numpy(self.raw_video_id[indices]),
        }
        if (
            self.seq_len > 0
            and self.seq_fields
            and self.history_store is not None
            and self.hist_end_idx is not None
        ):
            seq = self.history_store.slice_batch(
                self.raw_user_id[indices],
                self.hist_end_idx[indices],
                self.seq_len,
            )
            # 沿最后一维堆叠多字段历史序列，形状 (B, L, S)
            hist_stack = np.stack([seq[f"hist_{f}"] for f in self.seq_fields], axis=-1).astype(
                np.int64, copy=False
            )
            batch["hist_ids"] = torch.from_numpy(hist_stack)
            batch["hist_mask"] = torch.from_numpy(seq["hist_mask"])
        return batch


class RetrievalBatchLoader:
    """双塔召回批次迭代器，可选附带均匀随机负样本及训练集 logQ 采样概率。"""

    def __init__(
        self,
        dataset: RetrievalClickDataset,
        batch_size: int = 2048,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int = 42,
        neg_catalog: ItemCatalog | None = None,
        num_neg: int = 0,
        item_freq_table: ItemFrequencyTable | None = None,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.neg_catalog = neg_catalog
        self.num_neg = int(num_neg)
        self.item_freq_table = item_freq_table
        self._epoch = 0

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.dataset)
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1

        if self.shuffle:
            indices = rng.permutation(n)
        else:
            indices = np.arange(n, dtype=np.int64)

        limit = (n // self.batch_size) * self.batch_size if self.drop_last else n
        for start in range(0, limit, self.batch_size):
            end = min(start + self.batch_size, n)
            batch_idx = indices[start:end]
            batch = self.dataset.get_batch(batch_idx)
            if self.neg_catalog is not None and self.num_neg > 0:
                neg_item_x, neg_raw_vid = self.neg_catalog.sample_uniform(self.num_neg, rng)
                batch["neg_item_x"] = neg_item_x
                batch["neg_raw_video_id"] = torch.from_numpy(neg_raw_vid)
            if self.item_freq_table is not None:
                log_q = self.item_freq_table.lookup_log_q(self.dataset.raw_video_id[batch_idx])
                batch["item_log_q"] = torch.from_numpy(log_q)
            yield batch


class RetrievalEvalData:
    """严格防穿越的离线全库召回评估数据集。

    对目标划分（`val` 或 `test`）中每个至少有一次点击的用户：
    - 用户查询特征与历史序列指针 `hist_end_idx` 取自该用户在该划分中的**最早曝光记录**
      （`argmin(time_ms)`），确保历史点击序列严格早于整个评估期的起点，杜绝未来行为泄露。
    - 真实正样本集合为该用户在整个评估期内所有 `is_click == 1` 的唯一 `raw_video_id`，
      并额外拆分老视频（训练期出现过）与冷启动新视频子集用于分组诊断。
    """

    def __init__(
        self,
        split: str = "test",
        data_dir: str | Path = "data/processed",
        seq_len: int = 20,
        seq_fields: tuple[str, ...] | list[str] = ("primary_tag", "author_id"),
        history_store: ClickHistoryStore | None = None,
    ) -> None:
        if split not in ("val", "test"):
            raise ValueError(f"评估划分仅支持 'val' 或 'test'，当前收到 {split!r}")

        self.split = split
        self.data_dir = Path(data_dir)
        self.meta = load_meta(self.data_dir)
        self.seq_len = int(seq_len)
        self.spec = get_retrieval_feature_spec(self.meta, seq_fields=seq_fields)
        self.user_cols: list[str] = self.spec["user_cols"]
        self.user_field_dims: list[int] = self.spec["user_field_dims"]
        self.seq_fields: tuple[str, ...] = self.spec["seq_fields"]

        aux_cols = ["raw_user_id", "raw_video_id", "is_click", "is_new_video", "time_ms"]
        if self.seq_len > 0 and self.seq_fields:
            aux_cols.append("hist_end_idx")

        table = pq.read_table(self.data_dir / f"{split}.parquet", columns=aux_cols + self.user_cols)
        raw_uid = table["raw_user_id"].to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
        raw_vid = table["raw_video_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        is_click = table["is_click"].to_numpy(zero_copy_only=False) == 1
        is_new = table["is_new_video"].to_numpy(zero_copy_only=False).astype(np.bool_, copy=False)
        time_ms = table["time_ms"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)

        # 按 (raw_user_id, time_ms) 稳定排序，定位每个用户在评估期最早的一条记录作为查询起点
        order = np.lexsort((time_ms, raw_uid))
        sorted_uid = raw_uid[order]
        uniq_users, first_pos = np.unique(sorted_uid, return_index=True)
        earliest_row_by_user = {int(u): int(order[p]) for u, p in zip(uniq_users, first_pos)}

        # 汇总每个用户在评估期的全量点击集合、老视频点击集合与冷启动新视频点击集合
        gt_all_map: dict[int, set[int]] = {}
        gt_warm_map: dict[int, set[int]] = {}
        gt_cold_map: dict[int, set[int]] = {}
        click_rows = np.flatnonzero(is_click)
        for row_idx in click_rows:
            u = int(raw_uid[row_idx])
            v = int(raw_vid[row_idx])
            gt_all_map.setdefault(u, set()).add(v)
            if is_new[row_idx]:
                gt_cold_map.setdefault(u, set()).add(v)
            else:
                gt_warm_map.setdefault(u, set()).add(v)

        eval_users = sorted(gt_all_map.keys())
        query_rows = np.array([earliest_row_by_user[u] for u in eval_users], dtype=np.int64)

        self.raw_user_ids = np.array(eval_users, dtype=np.int32)
        self.ground_truth: list[set[int]] = [gt_all_map[u] for u in eval_users]
        self.warm_ground_truth: list[set[int]] = [gt_warm_map.get(u, set()) for u in eval_users]
        self.cold_ground_truth: list[set[int]] = [gt_cold_map.get(u, set()) for u in eval_users]

        user_mat = _CompactFeatureMatrix(table, self.user_cols, self.user_field_dims, row_indices=query_rows)
        self.user_x = torch.from_numpy(user_mat.take(np.arange(len(eval_users), dtype=np.int64)))

        if self.seq_len > 0 and self.seq_fields:
            hist_end = table["hist_end_idx"].to_numpy(zero_copy_only=False)[query_rows].astype(np.int32, copy=False)
            store = history_store if history_store is not None else ClickHistoryStore(self.data_dir, self.meta)
            seq = store.slice_batch(self.raw_user_ids, hist_end, self.seq_len)
            hist_stack = np.stack([seq[f"hist_{f}"] for f in self.seq_fields], axis=-1).astype(np.int64, copy=False)
            self.hist_ids: torch.Tensor | None = torch.from_numpy(hist_stack)
            self.hist_mask: torch.Tensor | None = torch.from_numpy(seq["hist_mask"])
        else:
            self.hist_ids = None
            self.hist_mask = None

        del table
        gc.collect()

    def __len__(self) -> int:
        return len(self.raw_user_ids)
