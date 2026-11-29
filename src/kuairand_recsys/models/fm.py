"""PyTorch 因子分解机（Factorization Machine, FM）精排模型。"""

from __future__ import annotations

import torch
import torch.nn as nn


class FactorizationMachine(nn.Module):
    """基于多域离散/分桶特征的二阶因子分解机模型。

    给定形状为 `(B, F)` 的离散特征索引张量 `x`（第 `j` 个特征域的取值范围为
    `[0, field_dims[j])`），模型计算一阶线性项与二阶隐向量交互项之和：

        logit = b + sum_{i=0}^{F-1} w_{i, x_i}
                  + 0.5 * sum_{k=0}^{K-1} [ (sum_{i=0}^{F-1} v_{i, k})^2
                                           - sum_{i=0}^{F-1} (v_{i, k})^2 ]

    其中二阶交互项经代数化简后复杂度由 `O(F^2 K)` 降至 `O(F K)`。
    输出形状为 `(B,)` 的未经过 Sigmoid 的原始 logit，配合 `nn.BCEWithLogitsLoss()` 使用。
    """

    def __init__(self, field_dims: list[int], embed_dim: int = 16) -> None:
        """初始化偏置项、一阶稀疏权重与二阶隐向量表。

        Args:
            field_dims: 各特征域的词表大小列表 `[V_0, V_1, ..., V_{F-1}]`。
            embed_dim: 二阶特征隐向量维度 `K`。
        """
        super().__init__()
        self.field_dims = list(field_dims)
        self.embed_dim = int(embed_dim)
        self.w0 = nn.Parameter(torch.zeros(1))
        self.linear = nn.Embedding(sum(self.field_dims),1)
        self.emb = nn.Embedding(sum(self.field_dims),embed_dim)
        offsets = torch.cumsum(
            torch.tensor([0]+self.field_dims[:-1],dtype=torch.long),dim=0
        )
        self.register_buffer("offsets",offsets)
        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.01)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向计算样本的原始 logit。

        Args:
            x: 形状为 `(B, F)` 的 LongTensor，满足 `F == len(self.field_dims)`。

        Returns:
            形状为 `(B,)` 的 FloatTensor，表示各样本的原始 logit。
        """
        x = self.offsets+x
        linear_part = self.linear(x).sum(dim=1).squeeze(dim=-1)  # [B,]
        v = self.emb(x)  # [B,F,embed_dim]
        square_of_sum = v.sum(dim=1).pow(2)  # [B,embed_dim]
        sum_of_square = v.pow(2).sum(dim=1)  # [B,embed_dim]
        cross = 0.5*(square_of_sum-sum_of_square).sum(dim=1)  # [B,]
        return self.w0+linear_part+cross
        
