"""PyTorch 稀疏逻辑回归（一阶线性精排基线模型）。"""

from __future__ import annotations

import torch
import torch.nn as nn


class LogisticRegression(nn.Module):
    """基于多域离散/分桶特征的稀疏逻辑回归模型。

    给定形状为 `(B, F)` 的离散特征索引张量 `x`（第 `j` 个特征域的取值范围为
    `[0, field_dims[j])`），计算一阶线性 logit：

        logit = bias + sum_{j=0}^{F-1} w_{j, x[:, j]}

    输出形状为 `(B,)` 的未经过 Sigmoid 的原始 logit，配合 `nn.BCEWithLogitsLoss()`
    以保证数值稳定性。
    """

    def __init__(self, field_dims: list[int]) -> None:
        """初始化稀疏特征权重与标量偏置项。

        Args:
            field_dims: 各特征域的词表大小列表 `[V_0, V_1, ..., V_{F-1}]`。
        """
        super().__init__()
        self.field_dims = list(field_dims)
        self.emb = nn.Embedding(sum(self.field_dims),1)
        nn.init.zeros_(self.emb.weight)
        self.b = nn.Parameter(torch.zeros(1))
        offsets = torch.cumsum(
            torch.tensor([0] + self.field_dims[:-1], dtype=torch.long), dim=0
        )
        self.register_buffer("offsets", offsets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向计算样本的原始 logit。

        Args:
            x: 形状为 `(B, F)` 的 LongTensor，满足 `F == len(self.field_dims)`。

        Returns:
            形状为 `(B,)` 的 FloatTensor，表示各样本的原始 logit。
        """
        x = x+self.offsets
        logit = self.emb(x).sum(dim=1).squeeze(-1)+self.b

        return logit
