"""DSSM 双塔召回模型与召回对比损失函数。"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

def make_tower(input_dim,hidden,output_dim,dropout):
    layers = []
    for h in hidden:
        layers.extend([
            nn.Linear(input_dim,h),
            nn.BatchNorm1d(h),
            nn.ReLU(),
            nn.Dropout(dropout)
        ])
        input_dim = h
    layers.append(nn.Linear(input_dim,output_dim))
    return nn.Sequential(*layers)

class DSSM(nn.Module):
    """Deep Structured Semantic Model (DSSM) 双塔召回模型。

    结构说明：
    - 用户塔（User Tower）：将静态用户特征 Embedding 展平，并与可选的历史点击序列
      Masked Mean Pooling 表征拼接，经多层感知机投影至 `output_dim` 维稠密向量。
      为与视频塔共享同一语义空间，历史序列复用视频塔中对应字段的 Embedding 表
      （通过 `seq_item_indices` 指定共享字段在 `item_field_dims` 中的下标）。
    - 视频塔（Item Tower）：将视频特征 Embedding 展平，经多层感知机投影至 `output_dim`
      维稠密向量。
    - 两塔在编码阶段完全解耦，仅在最终计算相似度时做内积；当 `l2_norm=True` 时，
      两塔输出均做 L2 归一化，此时内积等价于余弦相似度。
    """

    def __init__(
        self,
        user_field_dims: Sequence[int],
        item_field_dims: Sequence[int],
        seq_item_indices: Sequence[int] = (),
        embed_dim: int = 32,
        user_mlp_dims: Sequence[int] = (256, 128),
        item_mlp_dims: Sequence[int] = (256, 128),
        output_dim: int = 64,
        dropout: float = 0.1,
        l2_norm: bool = True,
    ) -> None:
        """初始化双塔 Embedding 层与独立的用户塔、视频塔 MLP。

        Args:
            user_field_dims: 用户侧各特征域的词表大小列表 `[V_0, ..., V_{F_u-1}]`。
            item_field_dims: 视频侧各特征域的词表大小列表 `[V_0, ..., V_{F_i-1}]`。
            seq_item_indices: 历史点击序列字段在 `item_field_dims` 中的对应下标序列
                （长度 `S`；为空时表示不使用历史序列）。
            embed_dim: 特征 Embedding 维度 `K`。
            user_mlp_dims: 用户塔隐藏层维度序列，例如 `(256, 128)`。
            item_mlp_dims: 视频塔隐藏层维度序列，例如 `(256, 128)`。
            output_dim: 两塔最终输出向量的统一维度 `D`。
            dropout: 隐藏层 Dropout 比例。
            l2_norm: 是否对两塔输出向量执行 L2 单位归一化。
        """
        super().__init__()
        self.user_field_dims = [int(d) for d in user_field_dims]
        self.item_field_dims = [int(d) for d in item_field_dims]
        self.seq_item_indices = tuple(int(i) for i in seq_item_indices)
        self.embed_dim = int(embed_dim)
        self.user_mlp_dims = tuple(int(d) for d in user_mlp_dims)
        self.item_mlp_dims = tuple(int(d) for d in item_mlp_dims)
        self.output_dim = int(output_dim)
        self.dropout = float(dropout)
        self.l2_norm = bool(l2_norm)

        self.uf_size = sum(user_field_dims)
        self.if_size = sum(item_field_dims)
        self.user_emb = nn.Embedding(self.uf_size,embed_dim)
        self.item_emb = nn.Embedding(self.if_size,embed_dim)
        self.user_tower = make_tower((len(self.user_field_dims)+len(self.seq_item_indices))*embed_dim,user_mlp_dims,output_dim,dropout)
        self.item_tower = make_tower(len(self.item_field_dims)*embed_dim,item_mlp_dims,output_dim,dropout)


        user_offsets = torch.cumsum(torch.tensor([0]+self.user_field_dims[:-1],dtype=torch.long),dim=0)
        item_offsets = torch.cumsum(torch.tensor([0]+self.item_field_dims[:-1],dtype=torch.long),dim=0)
        nn.init.normal_(self.user_emb.weight,mean=0,std=0.1)
        nn.init.normal_(self.item_emb.weight,mean=0,std=0.1)
        self.register_buffer("user_offsets",user_offsets)
        self.register_buffer("item_offsets",item_offsets)

    def encode_user(
        self,
        user_x: torch.Tensor,
        hist_ids: torch.Tensor | None = None,
        hist_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """编码用户侧特征与可选历史点击序列，输出用户召回向量。

        历史序列聚合约定（当 `self.seq_item_indices` 非空时）：
        - 从共享的视频侧 Embedding 表查询 `hist_ids`（形状 `(B, L, S)`），展平为 `(B, L, S * K)`。
        - 使用 `hist_mask`（形状 `(B, L)`，`1.0` 为有效点击，`0.0` 为 `<PAD>`）做 Masked Mean Pooling：
          `h = sum_t (mask_t * e_t) / clamp(sum_t mask_t, min=1.0)`。
          当整条历史序列全为填充（`mask` 全 0）时，聚合向量必须为全 0 且无 NaN。

        Args:
            user_x: 用户特征 ID，形状 `(B, F_u)` 的 LongTensor。
            hist_ids: 可选历史点击序列特征 ID，形状 `(B, L, S)` 的 LongTensor。
            hist_mask: 可选历史有效位掩码，形状 `(B, L)` 的 FloatTensor。

        Returns:
            形状为 `(B, output_dim)` 的 FloatTensor（若 `l2_norm=True`，每行 L2 范数为 1）。
        """
        u_feat = self.user_emb(user_x+self.user_offsets).flatten(1)  # [B,F_u*K]
        if self.seq_item_indices:
            hist_emb = self.item_emb(hist_ids+self.item_offsets[list(self.seq_item_indices)]).flatten(2)  # [B, L , S*K]
            mask = hist_mask.unsqueeze(-1).float()  # [B, L, 1]
            hist_pool = ((hist_emb*mask).sum(dim=1))/(mask.sum(dim=1).clamp(min=1.0))  # [B, S*K] / [B,1]
            u_feat = torch.cat([u_feat,hist_pool],dim=-1)  # [B, (F_u+S)*K]
        out = self.user_tower(u_feat)
        if self.l2_norm:
            out = F.normalize(out, p=2, dim=-1)
        return out


    def encode_item(self, item_x: torch.Tensor) -> torch.Tensor:
        """编码视频侧特征，输出视频召回向量。

        Args:
            item_x: 视频特征 ID，形状 `(N, F_i)` 的 LongTensor。

        Returns:
            形状为 `(N, output_dim)` 的 FloatTensor（若 `l2_norm=True`，每行 L2 范数为 1）。
        """
        i_feat = self.item_emb(item_x+self.item_offsets).flatten(1)  # [N,F_i*K]
        out = self.item_tower(i_feat)
        if self.l2_norm:
            out = F.normalize(out,p=2,dim=-1)
        return out  # [N, output_dim]
    def forward(
        self,
        user_x: torch.Tensor,
        item_x: torch.Tensor,
        hist_ids: torch.Tensor | None = None,
        hist_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """同时编码用户塔与视频塔表征。

        Args:
            user_x: 用户特征 ID，形状 `(B, F_u)`。
            item_x: 视频特征 ID，形状 `(B, F_i)`。
            hist_ids: 可选历史点击序列 ID，形状 `(B, L, S)`。
            hist_mask: 可选历史有效位掩码，形状 `(B, L)`。

        Returns:
            `(user_emb, item_emb)` 二元组，形状均为 `(B, output_dim)`。
        """
        u_o = self.encode_user(user_x,hist_ids,hist_mask)
        i_o = self.encode_item(item_x)
        return u_o,i_o


def random_neg_softmax_loss(
    user_emb: torch.Tensor,
    pos_item_emb: torch.Tensor,
    neg_item_emb: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """基于均匀随机负采样的 Sampled Softmax（InfoNCE）对比损失。

    对于批次内第 `i` 个用户向量 `u_i`、对应正样本视频向量 `v_i^+` 与批次共享的 `M` 个
    随机负样本视频向量 `{v_j^-}_{j=1}^M`：
        `s_i^+ = (u_i · v_i^+) / temperature`
        `s_{i,j}^- = (u_i · v_j^-) / temperature`
        `L = - (1 / B) * sum_i log( exp(s_i^+) / (exp(s_i^+) + sum_j exp(s_{i,j}^-)) )`

    Args:
        user_emb: 用户向量，形状 `(B, D)`。
        pos_item_emb: 正样本视频向量，形状 `(B, D)`。
        neg_item_emb: 批次共享的随机负样本视频向量，形状 `(M, D)`。
        temperature: 温度缩放系数 `tau > 0`。

    Returns:
        标量 FloatTensor，表示当前批次的平均交叉熵损失。

    Raises:
        ValueError: `temperature <= 0` 或输入张量形状不匹配时抛出。
    """
    if temperature <= 0:
        raise ValueError(f"temperature 必须大于 0，当前收到 {temperature}")
    if (
        user_emb.ndim != 2
        or pos_item_emb.ndim != 2
        or neg_item_emb.ndim != 2
        or user_emb.shape != pos_item_emb.shape
        or neg_item_emb.size(1) != user_emb.size(1)
    ):
        raise ValueError(
            f"输入向量形状不匹配：user_emb={tuple(user_emb.shape)}, "
            f"pos_item_emb={tuple(pos_item_emb.shape)}, neg_item_emb={tuple(neg_item_emb.shape)}"
        )

    pos_scores = (user_emb*pos_item_emb).sum(dim=1,keepdim=True)  # [B,1]
    neg_scores = user_emb@neg_item_emb.T  # [B, M]
    logits = (torch.cat([pos_scores,neg_scores],dim=1))/temperature  # [B, 1+M]
    targets = torch.zeros(pos_scores.size(0), dtype=torch.long, device=user_emb.device)
    return F.cross_entropy(logits,targets)


def inbatch_softmax_loss(
    user_emb: torch.Tensor,
    item_emb: torch.Tensor,
    temperature: float = 0.07,
    item_log_q: torch.Tensor | None = None,
    item_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """批内负采样（In-Batch Softmax）对比损失，支持 logQ 采样纠偏与同视频假负样本掩码。

    计算流程：
    1. 计算批次内全量两两相似度矩阵并按温度缩放：
       `logits = (user_emb @ item_emb.T) / temperature`，形状 `(B, B)`。
       其中对角线 `(i, i)` 为正样本对，非对角线 `(i, j)`（`j != i`）为批内负样本对。
    2. 若提供 `item_log_q`（形状 `(B,)`，表示每个视频在训练集点击流中的对数采样概率 `log Q(v_j)`），
       对每一列执行采样偏差修正（Yi et al., RecSys 2019）：
       `logits = logits - item_log_q.unsqueeze(0)`。
    3. 若提供 `item_ids`（形状 `(B,)`），将非对角线上与当前正样本属于同一视频的位置
       （`item_ids[i] == item_ids[j]` 且 `i != j`）掩码为极小值（如 `-1e9`），
       避免热门视频在同批次重复出现时被误当成负样本推开。
    4. 以对角线索引 `0, 1, ..., B - 1` 为目标类别，计算平均交叉熵损失。

    Args:
        user_emb: 用户向量，形状 `(B, D)`。
        item_emb: 与用户一一对应的正样本视频向量，形状 `(B, D)`。
        temperature: 温度缩放系数 `tau > 0`。
        item_log_q: 可选视频对数采样概率 `log Q(v)`，形状 `(B,)`。
        item_ids: 可选视频原始 ID，形状 `(B,)`，用于屏蔽批内同视频假负样本。

    Returns:
        标量 FloatTensor，表示当前批次的平均交叉熵损失。

    Raises:
        ValueError: `temperature <= 0` 或输入张量形状不匹配时抛出。
    """
    if temperature <= 0:
        raise ValueError(f"temperature 必须大于 0，当前收到 {temperature}")
    if user_emb.ndim != 2 or item_emb.ndim != 2 or user_emb.shape != item_emb.shape:
        raise ValueError(
            f"user_emb 与 item_emb 必须为同形二维张量，当前收到 {tuple(user_emb.shape)} 与 {tuple(item_emb.shape)}"
        )
    if item_log_q is not None and (item_log_q.ndim != 1 or item_log_q.size(0) != item_emb.size(0)):
        raise ValueError(
            f"item_log_q 形状必须为 ({item_emb.size(0)},)，当前收到 {tuple(item_log_q.shape)}"
        )
    if item_ids is not None and (item_ids.ndim != 1 or item_ids.size(0) != item_emb.size(0)):
        raise ValueError(
            f"item_ids 形状必须为 ({item_emb.size(0)},)，当前收到 {tuple(item_ids.shape)}"
        )
    logits = (user_emb @ item_emb.T)/temperature  # [B,B]
    if item_log_q is not None:
        logits = logits - item_log_q.unsqueeze(0)
    if item_ids is not None:
        same_item = item_ids.unsqueeze(1) == item_ids.unsqueeze(0)  # [B,B]
        diag = torch.eye(item_ids.size(0),dtype=torch.bool,device=user_emb.device)
        logits = logits.masked_fill(same_item & ~diag,-1e9)
    targets = torch.arange(user_emb.size(0),device=user_emb.device)
    return F.cross_entropy(logits,targets)

