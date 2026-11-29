"""KuaiRand-1K 数据集与向量化批次加载器。

面向受限内存环境设计：
- 通过 pyarrow 按需读取 Parquet 列，打包为连续紧凑的 NumPy 数组，降低峰值内存占用。
- 采用向量化批次索引（BatchDataLoader）替代逐行 Python __getitem__，避免多进程 fork
  Copy-on-Write 内存膨胀，同时显著提升单轮迭代吞吐。
- 支持通过 `click_history.parquet` 与样本级 `hist_end_idx` 指针进行 O(1) 严格因果历史
  点击序列切片（当 `seq_len=0` 时零开销关闭）。
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset


def load_meta(data_dir: str | Path = "data/processed") -> dict[str, Any]:
    """从 meta.json 加载预处理后的特征与词表元信息。"""
    meta_path = Path(data_dir) / "meta.json"
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_field_dims(meta: dict[str, Any], feature_cols: list[str] | None = None) -> list[int]:
    """按特征列顺序返回各特征域的词表大小列表（默认使用 meta['all_features']）。"""
    cols = feature_cols if feature_cols is not None else meta["all_features"]
    vocab_sizes = meta["vocab_sizes"]
    return [int(vocab_sizes[c]) for c in cols]


class ClickHistoryStore:
    """用户严格因果历史点击流的内存连续存储。

    仅在 `seq_len > 0` 时加载（全量 443 万条点击约占 44 MB 内存）。
    """

    def __init__(self, data_dir: str | Path, meta: dict[str, Any]) -> None:
        hist_path = Path(data_dir) / "click_history.parquet"
        table = pq.read_table(hist_path, columns=["video_id", "author_id", "primary_tag"])
        self.video_id = table["video_id"].to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
        self.author_id = table["author_id"].to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
        self.primary_tag = table["primary_tag"].to_numpy(zero_copy_only=False).astype(np.int16, copy=False)

        # 构建稠密查找数组：raw_user_id -> click_history 中的起始偏移位置
        user_click_start: dict[str, int] = meta["user_click_start"]
        max_uid = max(int(k) for k in user_click_start.keys())
        self.user_start = np.zeros(max_uid + 1, dtype=np.int32)
        for uid_str, start_idx in user_click_start.items():
            self.user_start[int(uid_str)] = int(start_idx)

    def slice_batch(
        self,
        raw_user_ids: np.ndarray,
        hist_end_idxs: np.ndarray,
        seq_len: int,
    ) -> dict[str, np.ndarray]:
        """为一批样本截取严格早于当前时刻的最近 `seq_len` 条历史点击。

        右侧以 `0`（<PAD>）补齐；`hist_mask` 中真实点击为 1.0，补齐位为 0.0。
        """
        bsz = len(raw_user_ids)
        hist_vid = np.zeros((bsz, seq_len), dtype=np.int32)
        hist_author = np.zeros((bsz, seq_len), dtype=np.int32)
        hist_tag = np.zeros((bsz, seq_len), dtype=np.int32)
        hist_mask = np.zeros((bsz, seq_len), dtype=np.float32)

        starts = self.user_start[raw_user_ids]
        ends = hist_end_idxs
        lengths = np.minimum(np.maximum(ends - starts, 0), seq_len)

        for i in range(bsz):
            length = int(lengths[i])
            if length == 0:
                continue
            end = int(ends[i])
            begin = end - length
            hist_vid[i, :length] = self.video_id[begin:end]
            hist_author[i, :length] = self.author_id[begin:end]
            hist_tag[i, :length] = self.primary_tag[begin:end]
            hist_mask[i, :length] = 1.0

        return {
            "hist_video_id": hist_vid,
            "hist_author_id": hist_author,
            "hist_primary_tag": hist_tag,
            "hist_mask": hist_mask,
        }


class KuaiRandDataset(Dataset):
    """KuaiRand-1K 排序划分的内存紧凑型数据集。

    每个批次字典包含以下字段：
      - x:            LongTensor [B, num_fields]，编码后的特征 ID
      - y:            FloatTensor [B] 或 [B, T]，二分类标签
      - raw_user_id:  IntTensor [B]，原始用户 ID（用于 GAUC 分组）
      - is_new_video: BoolTensor [B]，该视频在训练集中是否未出现（冷启动标识）
    若 `seq_len > 0`，额外包含：
      - hist_video_id / hist_author_id / hist_primary_tag: LongTensor [B, seq_len]
      - hist_mask:    FloatTensor [B, seq_len]
    """

    def __init__(
        self,
        split: str,
        data_dir: str | Path = "data/processed",
        target_cols: str | list[str] = "is_click",
        feature_cols: list[str] | None = None,
        seq_len: int = 0,
        history_store: ClickHistoryStore | None = None,
        max_rows: int | None = None,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split 必须为 'train'、'val' 或 'test'，当前收到 {split!r}")

        self.split = split
        self.data_dir = Path(data_dir)
        self.meta = load_meta(self.data_dir)
        self.feature_cols = feature_cols if feature_cols is not None else list(self.meta["all_features"])
        self.field_dims = get_field_dims(self.meta, self.feature_cols)

        self.single_target = isinstance(target_cols, str)
        self.target_cols = [target_cols] if self.single_target else list(target_cols)
        self.seq_len = int(seq_len)

        aux_needed = ["raw_user_id", "is_new_video"]
        if self.seq_len > 0:
            aux_needed.append("hist_end_idx")

        read_cols = aux_needed + self.feature_cols + self.target_cols
        parquet_path = self.data_dir / f"{split}.parquet"
        table = pq.read_table(parquet_path, columns=read_cols)
        if max_rows is not None and max_rows < table.num_rows:
            table = table.slice(0, max_rows)

        n_rows = table.num_rows
        n_fields = len(self.feature_cols)
        self._n_rows = n_rows
        self._n_fields = n_fields

        # 按各特征域词表大小分层采用混合位宽存储（uint8 / uint16 / int32），
        # 将 928 万×47 全量训练特征内存由 ~1.74 GB 压缩至 ~557 MB，避免低内存环境换页抖动。
        self._u8_cols: list[int] = []
        self._u16_cols: list[int] = []
        self._i32_cols: list[int] = []
        for j, dim in enumerate(self.field_dims):
            if dim <= 255:
                self._u8_cols.append(j)
            elif dim <= 65535:
                self._u16_cols.append(j)
            else:
                self._i32_cols.append(j)

        self._x_u8 = np.empty((n_rows, len(self._u8_cols)), dtype=np.uint8) if self._u8_cols else None
        self._x_u16 = np.empty((n_rows, len(self._u16_cols)), dtype=np.uint16) if self._u16_cols else None
        self._x_i32 = np.empty((n_rows, len(self._i32_cols)), dtype=np.int32) if self._i32_cols else None

        for k, j in enumerate(self._u8_cols):
            self._x_u8[:, k] = table[self.feature_cols[j]].to_numpy(zero_copy_only=False)
        for k, j in enumerate(self._u16_cols):
            self._x_u16[:, k] = table[self.feature_cols[j]].to_numpy(zero_copy_only=False)
        for k, j in enumerate(self._i32_cols):
            self._x_i32[:, k] = table[self.feature_cols[j]].to_numpy(zero_copy_only=False)

        if self.single_target:
            self.labels = table[self.target_cols[0]].to_numpy(zero_copy_only=False).astype(np.uint8, copy=True)
        else:
            self.labels = np.empty((n_rows, len(self.target_cols)), dtype=np.uint8)
            for j, col in enumerate(self.target_cols):
                self.labels[:, j] = table[col].to_numpy(zero_copy_only=False)

        self.raw_user_id = table["raw_user_id"].to_numpy(zero_copy_only=False).astype(np.int32, copy=True)
        self.is_new_video = table["is_new_video"].to_numpy(zero_copy_only=False).astype(np.bool_, copy=True)

        if self.seq_len > 0:
            self.hist_end_idx = table["hist_end_idx"].to_numpy(zero_copy_only=False).astype(np.int32, copy=True)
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

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        batch = self.get_batch(np.array([idx], dtype=np.int64))
        return {k: v.squeeze(0) for k, v in batch.items()}

    def get_batch(self, indices: np.ndarray) -> dict[str, torch.Tensor]:
        """根据一维样本索引数组做向量化批量取数。"""
        x_buf = np.empty((len(indices), self._n_fields), dtype=np.int64)
        if self._x_u8 is not None:
            x_buf[:, self._u8_cols] = self._x_u8[indices]
        if self._x_u16 is not None:
            x_buf[:, self._u16_cols] = self._x_u16[indices]
        if self._x_i32 is not None:
            x_buf[:, self._i32_cols] = self._x_i32[indices]

        batch: dict[str, torch.Tensor] = {
            "x": torch.from_numpy(x_buf),
            "y": torch.from_numpy(self.labels[indices].astype(np.float32)),
            "raw_user_id": torch.from_numpy(self.raw_user_id[indices]),
            "is_new_video": torch.from_numpy(self.is_new_video[indices]),
        }
        if self.seq_len > 0 and self.history_store is not None and self.hist_end_idx is not None:
            seq = self.history_store.slice_batch(
                self.raw_user_id[indices],
                self.hist_end_idx[indices],
                self.seq_len,
            )
            batch["hist_video_id"] = torch.from_numpy(seq["hist_video_id"].astype(np.int64, copy=False))
            batch["hist_author_id"] = torch.from_numpy(seq["hist_author_id"].astype(np.int64, copy=False))
            batch["hist_primary_tag"] = torch.from_numpy(seq["hist_primary_tag"].astype(np.int64, copy=False))
            batch["hist_mask"] = torch.from_numpy(seq["hist_mask"])
        return batch


class BatchDataLoader:
    """基于 KuaiRandDataset 的单进程向量化批次迭代器。"""

    def __init__(
        self,
        dataset: KuaiRandDataset,
        batch_size: int = 4096,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self._epoch = 0

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.dataset)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self._epoch)
            indices = rng.permutation(n)
            self._epoch += 1
        else:
            indices = np.arange(n, dtype=np.int64)

        limit = (n // self.batch_size) * self.batch_size if self.drop_last else n
        for start in range(0, limit, self.batch_size):
            end = min(start + self.batch_size, n)
            yield self.dataset.get_batch(indices[start:end])
