"""DIN 注意力单元与 DeepFM + DIN 精排模型。"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


class DINAttention(nn.Module):
    """Deep Interest Network (DIN) 局部激活注意力单元。

    根据当前候选物品表征 `query` 与用户历史行为表征序列 `keys`，构造四元交互特征：
        `z_t = [q, k_t, q - k_t, q * k_t]`（维度 `4 * D`）
    经局部激活 MLP 输出每个历史行为的未归一化相关性打分 `a_t`。

    聚合方式：
    - 默认（`use_softmax=False`）：保留用户历史兴趣的绝对强度，仅将 padding 位置掩码置零后
      加权求和：`u = sum_t (a_t * mask_t) * k_t`。
    - 可选（`use_softmax=True`）：在有效位置上做 softmax 归一化后再加权求和；当整条序列无有效
      行为（`mask` 全 0）时，输出必须为全 0 向量且无 NaN。
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dims: Sequence[int] = (80, 40),
        use_softmax: bool = False,
    ) -> None:
        """初始化 DIN 局部激活注意力单元。

        Args:
            embed_dim: 单个物品（候选或历史行为）的输入表征维度 `D`。
            hidden_dims: 局部激活 MLP 的隐藏层维度序列，例如 `(80, 40)`。
            use_softmax: 是否对有效历史位置的注意力分数做 softmax 归一化。
        """
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.use_softmax = bool(use_softmax)
        in_dims = self.embed_dim*4
        layers = []
        for out_dims in self.hidden_dims:
            layers.extend([
                nn.Linear(in_dims,out_dims),
                nn.PReLU(),
                ])
            in_dims = out_dims
        layers.append(nn.Linear(in_dims,1))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """计算针对候选物品的用户动态兴趣向量。

        Args:
            query: 候选物品表征，形状 `(B, D)`。
            keys: 用户历史行为表征序列，形状 `(B, L, D)`。
            mask: 有效历史行为掩码，形状 `(B, L)`，`1.0`/`True` 表示真实点击，`0.0`/`False` 表示填充位。

        Returns:
            形状为 `(B, D)` 的 FloatTensor，表示用户针对当前候选物品的兴趣向量。
        """
        B,L,D = keys.shape
        query = query.unsqueeze(1).expand(B,L,D)
        feat = torch.concat([query,keys,query-keys,query*keys],dim=-1)  # [B,L,4*D]
        scores = self.mlp(feat).squeeze(-1)   # [B,L]
        if not self.use_softmax:
            weights = scores*mask.float()  # [B,L]
            return (weights.unsqueeze(-1)*keys).sum(dim=1)
        scores = scores.masked_fill(mask==0,-1e9)
        weights = torch.softmax(scores,dim=1)*mask.float()
        return (weights.unsqueeze(-1)*keys).sum(dim=1)



class DeepFMDIN(nn.Module):
    """融合用户历史行为序列建模的 DeepFM + DIN 精排模型。

    在 DeepFM（一阶线性 + 二阶 FM 特征交叉 + 深层 MLP）的基础上，将候选视频的
    `(video_id, author_id, primary_tag)` 表征与用户历史点击序列的对应字段表征通过
    共享 Embedding 表映射至同一语义空间，经序列聚合模块得到动态兴趣向量并拼接进
    深层 MLP 输入：
    - `seq_pooling="attention"`：通过 `DINAttention` 按候选视频动态加权历史点击序列。
    - `seq_pooling="mean"`：按 `hist_mask` 对有效历史点击做平均池化（全空序列输出全 0）。

    最终输出为原始 logit（形状 `(B,)`），配合 `nn.BCEWithLogitsLoss()` 使用。
    """

    def __init__(
        self,
        field_dims: list[int],
        target_field_indices: Sequence[int],
        embed_dim: int = 32,
        mlp_dims: Sequence[int] = (256, 128, 64),
        att_dims: Sequence[int] = (80, 40),
        dropout: float = 0.3,
        seq_pooling: str = "attention",
        use_softmax: bool = False,
        seq_fields: Sequence[str] = ("video_id", "author_id", "primary_tag"),
    ) -> None:
        """初始化 DeepFM + DIN 模型结构。

        Args:
            field_dims: 全量静态/上下文特征域的词表大小列表 `[V_0, ..., V_{F-1}]`。
            target_field_indices: 候选物品参与历史序列匹配的特征域索引，与 `seq_fields` 一一对应。
            embed_dim: 共享特征 Embedding 维度 `K`。
            mlp_dims: 深层 MLP 各隐藏层的输出维度序列，例如 `(256, 128, 64)`。
            att_dims: `DINAttention` 局部激活网络的隐藏层维度序列，例如 `(80, 40)`。
            dropout: 深层 MLP 隐藏层的 Dropout 比例。
            seq_pooling: 历史序列聚合方式，支持 `"attention"` 或 `"mean"`。
            use_softmax: 仅在 `seq_pooling="attention"` 时生效，是否对注意力权重做 softmax。
            seq_fields: 参与历史序列匹配的字段名称序列，为 `("video_id", "author_id", "primary_tag")` 的非空子集。

        Raises:
            ValueError: 当 `seq_fields` 非法、`target_field_indices` 长度不匹配，或 `seq_pooling` 非法时抛出。
        """
        super().__init__()
        valid_seq_fields = {"video_id", "author_id", "primary_tag"}
        seq_fields_tuple = tuple(seq_fields)
        if not seq_fields_tuple or any(f not in valid_seq_fields for f in seq_fields_tuple):
            raise ValueError(
                f"seq_fields 必须为 {sorted(valid_seq_fields)} 的非空子集，当前收到 {seq_fields_tuple!r}"
            )
        if len(target_field_indices) != len(seq_fields_tuple):
            raise ValueError(
                f"target_field_indices 长度（{len(target_field_indices)}）必须与 "
                f"seq_fields 长度（{len(seq_fields_tuple)}）一致"
            )
        if seq_pooling not in ("attention", "mean"):
            raise ValueError(f"不支持的 seq_pooling: {seq_pooling!r}，可选 'attention' 或 'mean'")

        self.field_dims = list(field_dims)
        self.seq_fields = seq_fields_tuple
        self.target_field_indices = tuple(int(i) for i in target_field_indices)
        self.embed_dim = int(embed_dim)
        self.mlp_dims = tuple(int(d) for d in mlp_dims)
        self.att_dims = tuple(int(d) for d in att_dims)
        self.dropout = float(dropout)
        self.seq_pooling = seq_pooling
        self.use_softmax = bool(use_softmax)

        n_seq_fields = len(self.seq_fields)
        vocab_size = sum(self.field_dims)
        self.linear = nn.Embedding(vocab_size, 1)
        self.bias = nn.Parameter(torch.zeros(1))
        self.emb = nn.Embedding(vocab_size, self.embed_dim)
        layers = []
        in_dim = (len(self.field_dims) + n_seq_fields) * self.embed_dim
        for out_dim in self.mlp_dims:
            layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
            ])
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, 1))
        self.dnn = nn.Sequential(*layers)
        if self.seq_pooling == "attention":
            self.din = DINAttention(n_seq_fields * self.embed_dim, self.att_dims, self.use_softmax)

        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.01)

        offsets = torch.cumsum(
            torch.tensor([0] + self.field_dims[:-1], dtype=torch.long), dim=0
        )
        self.register_buffer("offsets", offsets)
        self.register_buffer("target_offsets", offsets[list(self.target_field_indices)])

    def forward(
        self,
        x: torch.Tensor,
        hist_video_id: torch.Tensor,
        hist_author_id: torch.Tensor,
        hist_primary_tag: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        """前向计算样本的原始 logit。

        Args:
            x: 静态与上下文特征 ID，形状 `(B, F)` 的 LongTensor。
            hist_video_id: 历史点击视频 ID 序列，形状 `(B, L)` 的 LongTensor。
            hist_author_id: 历史点击作者 ID 序列，形状 `(B, L)` 的 LongTensor。
            hist_primary_tag: 历史点击一级标签 ID 序列，形状 `(B, L)` 的 LongTensor。
            hist_mask: 历史序列有效掩码，形状 `(B, L)` 的 FloatTensor（真实点击为 1.0，填充位为 0.0）。

        Returns:
            形状为 `(B,)` 的 FloatTensor，表示各样本的原始 logit。
        """
        feat_ids = x + self.offsets
        v = self.emb(feat_ids)
        linear_part = self.linear(feat_ids).sum(dim=1).squeeze(-1)  # [B,]
        square_of_sum = v.sum(dim=1).pow(2)  # [B, emb_dim]
        sum_of_square = v.pow(2).sum(dim=1)  # [B, emb_dim]
        cross = 0.5 * (square_of_sum - sum_of_square).sum(dim=1)  # [B,]

        hist_map = {
            "video_id": hist_video_id,
            "author_id": hist_author_id,
            "primary_tag": hist_primary_tag,
        }
        query = v[:, self.target_field_indices, :].flatten(1)
        hist_ids = torch.stack([hist_map[f] for f in self.seq_fields], dim=-1)  # [B, L, M]
        keys = self.emb(hist_ids + self.target_offsets).flatten(2)  # [B, L, M*emb_dim]

        if self.seq_pooling == "attention":
            hist_interest = self.din(query, keys, hist_mask)
        else:
            mask_f = hist_mask.float().unsqueeze(-1)  # (B, L, 1)
            valid_len = mask_f.sum(dim=1).clamp(min=1)
            hist_interest = (keys * mask_f).sum(dim=1) / valid_len  # (B, M*K)
        dnn_in = torch.concat([v.flatten(1), hist_interest], dim=-1)
        dnn_out = self.dnn(dnn_in).squeeze(-1)  # [B,]

        return self.bias + linear_part + cross + dnn_out
