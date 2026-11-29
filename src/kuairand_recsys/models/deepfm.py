"""PyTorch DeepFM 精排模型。"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


class DeepFM(nn.Module):
    """结合 FM 低阶特征交互与 MLP 高阶非线性交互的 DeepFM 精排模型。

    FM 部分与 Deep（MLP）部分共享同一套特征 Embedding 参数：
    - 一阶线性部分：汇总各特征域的标量权重与全局偏置。
    - 二阶交互部分：通过 `0.5 * (sum^2 - square_sum)` 计算 `O(F K)` 阶特征交叉。
    - 深层非线性部分：将各特征域的 Embedding 展平为 `(B, F * K)` 后输入多层感知机，
      输出标量深层交互 logit。

    最终输出为三部分之和（形状 `(B,)` 的原始 logit），配合 `nn.BCEWithLogitsLoss()` 使用。
    """

    def __init__(
        self,
        field_dims: list[int],
        embed_dim: int = 16,
        mlp_dims: Sequence[int] = (256, 128, 64),
        dropout: float = 0.1,
    ) -> None:
        """初始化 DeepFM 的线性层、共享 Embedding 层与深层 MLP。

        Args:
            field_dims: 各特征域的词表大小列表 `[V_0, V_1, ..., V_{F-1}]`。
            embed_dim: 共享特征 Embedding 维度 `K`。
            mlp_dims: 深层 MLP 各隐藏层的输出维度序列，例如 `(256, 128, 64)`。
            dropout: MLP 隐藏层的 Dropout 比例。
        """
        super().__init__()
        self.field_dims = list(field_dims)
        self.embed_dim = int(embed_dim)
        self.mlp_dims = tuple(int(d) for d in mlp_dims)
        self.dropout = float(dropout)
        self.w0 = nn.Parameter(torch.zeros(1))
        self.linear = nn.Embedding(sum(self.field_dims),1)
        self.emb = nn.Embedding(sum(self.field_dims),self.embed_dim)
        in_dim = len(self.field_dims)*self.embed_dim
        layers = []
        for out_dim in self.mlp_dims:
            layers.extend([
                nn.Linear(in_dim,out_dim),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
            ])
            in_dim = out_dim
        layers.append(nn.Linear(in_dim,1))
        self.dnn = nn.Sequential(*layers)

        offsets = torch.cumsum(
            torch.tensor([0]+self.field_dims[:-1],dtype=torch.long),dim=0
        )
        self.register_buffer("offsets",offsets)
        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.emb.weight,mean=0.0,std=0.01)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向计算样本的原始 logit。

        Args:
            x: 形状为 `(B, F)` 的 LongTensor，满足 `F == len(self.field_dims)`。

        Returns:
            形状为 `(B,)` 的 FloatTensor，表示各样本的原始 logit。
        """
        x = x+self.offsets
        linear_part = self.linear(x).sum(dim=1).squeeze(-1) #[B,]
        v = self.emb(x)
        square_of_sum = v.sum(dim=1).pow(2)  # [B,emb_dim]
        sum_of_square = v.pow(2).sum(dim=1)  # [B,emb_dim]
        cross = 0.5*(square_of_sum-sum_of_square).sum(dim=1)  # [B,]
        dnn_output = self.dnn(v.flatten(1)).squeeze(1)  # [B, ]
        return self.w0+linear_part+cross+dnn_output


