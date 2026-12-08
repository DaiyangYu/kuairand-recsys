"""多目标精排模块：Shared-Bottom、MMoE 与多目标 DeepFM + DIN 封装模型。"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from kuairand_recsys.models.din import DINAttention
from kuairand_recsys.models.ple import CGCLayer

def _build_mlp(input_dim,expert_dims,dropout,out_dim=None):
    layers = []
    in_dim = input_dim
    for hidden_dim in expert_dims:
        layers.append(nn.Sequential(
            nn.Linear(in_dim,hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        ))
        in_dim = hidden_dim
    if out_dim is not None:
        layers.append(nn.Linear(in_dim,out_dim))
    return nn.Sequential(*layers)

class SharedBottomLayer(nn.Module):
    """硬参数共享多任务层（Shared-Bottom）。

    所有任务共享同一个底层 MLP 表征提取网络，其输出分别送入各自独立的任务塔（Tower），
    输出每个任务的原始 logit。

    结构约定：
    - 共享底层：按 `bottom_dims` 逐层构建 `Linear -> BatchNorm1d -> ReLU -> Dropout`。
    - 任务塔（共 `num_tasks` 个独立子网络）：按 `tower_dims` 逐层构建
      `Linear -> BatchNorm1d -> ReLU -> Dropout`，末尾接 `Linear(last_dim, 1)` 输出标量 logit。
    """

    def __init__(
        self,
        input_dim: int,
        num_tasks: int,
        bottom_dims: Sequence[int] = (256, 128),
        tower_dims: Sequence[int] = (64,),
        dropout: float = 0.3,
    ) -> None:
        """初始化 Shared-Bottom 多任务层。

        Args:
            input_dim: 输入共享特征向量的维度。
            num_tasks: 任务数量 `T`（必须 >= 1）。
            bottom_dims: 共享底层 MLP 各隐藏层输出维度序列，例如 `(256, 128)`。
            tower_dims: 各任务塔隐藏层输出维度序列，例如 `(64,)`；可为空元组。
            dropout: 隐藏层 Dropout 比例。

        Raises:
            ValueError: 当 `input_dim <= 0`、`num_tasks <= 0` 或 `bottom_dims` 为空时抛出。
        """
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim 必须为正整数，当前收到 {input_dim}")
        if num_tasks <= 0:
            raise ValueError(f"num_tasks 必须为正整数，当前收到 {num_tasks}")
        if not bottom_dims:
            raise ValueError("bottom_dims 不能为空")

        self.mlp = _build_mlp(input_dim,bottom_dims,dropout)
        self.tasks = nn.ModuleList([_build_mlp(bottom_dims[-1],tower_dims,dropout,1) for _ in range(num_tasks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向计算各任务的原始 logit。

        Args:
            x: 共享输入特征张量，形状 `(B, input_dim)`。

        Returns:
            形状为 `(B, num_tasks)` 的 FloatTensor，第 `k` 列对应第 `k` 个任务的原始 logit。
        """
        mlp_out = self.mlp(x)  # [B,dim]
        out = torch.concat([task(mlp_out) for task in self.tasks],dim=1) 
        return out


class MMoELayer(nn.Module):
    """Multi-gate Mixture-of-Experts (MMoE) 多目标层。

    通过 `num_experts` 个并行专家子网络提取多样化底表征，并为每个任务配置独立的线性门控
    （Softmax 归一化），按任务自适应加权融合各专家输出：

        h_k = sum_{e=1}^{E} g_{k, e}(x) * f_e(x),   g_k(x) = softmax(W_k x + b_k)

    每个任务的融合向量 `h_k` 随后送入对应的独立任务塔 `Tower_k`，输出原始 logit。

    结构约定：
    - 专家网络（共 `num_experts` 个）：每个专家按 `expert_dims` 逐层构建
      `Linear -> BatchNorm1d -> ReLU -> Dropout`，输出维度为 `expert_dims[-1]`。
    - 门控网络（共 `num_tasks` 个）：每个任务对应一个 `nn.Linear(input_dim, num_experts)`，
      前向时在最后一维做 `softmax` 得到专家权重分布。
    - 任务塔（共 `num_tasks` 个）：每个任务塔按 `tower_dims` 逐层构建
      `Linear -> BatchNorm1d -> ReLU -> Dropout`，末尾接 `Linear(last_dim, 1)`。
    """

    def __init__(
        self,
        input_dim: int,
        num_tasks: int,
        num_experts: int = 4,
        expert_dims: Sequence[int] = (256, 128),
        tower_dims: Sequence[int] = (64,),
        dropout: float = 0.3,
    ) -> None:
        """初始化 MMoE 多目标层。

        Args:
            input_dim: 输入特征向量的维度。
            num_tasks: 任务数量 `T`（必须 >= 1）。
            num_experts: 专家网络数量 `E`（必须 >= 1）。
            expert_dims: 单个专家 MLP 各隐藏层输出维度序列，例如 `(256, 128)`。
            tower_dims: 各任务塔隐藏层输出维度序列，例如 `(64,)`；可为空元组。
            dropout: 隐藏层 Dropout 比例。

        Raises:
            ValueError: 当 `input_dim <= 0`、`num_tasks <= 0`、`num_experts <= 0` 或 `expert_dims` 为空时抛出。
        """
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim 必须为正整数，当前收到 {input_dim}")
        if num_tasks <= 0:
            raise ValueError(f"num_tasks 必须为正整数，当前收到 {num_tasks}")
        if num_experts <= 0:
            raise ValueError(f"num_experts 必须为正整数，当前收到 {num_experts}")
        if not expert_dims:
            raise ValueError("expert_dims 不能为空")

        self.experts = nn.ModuleList([_build_mlp(input_dim,expert_dims,dropout) for _ in range(num_experts)])
        self.tasks = nn.ModuleList([_build_mlp(expert_dims[-1],tower_dims,dropout,1) for _ in range(num_tasks)])
        self.gates = nn.ModuleList([nn.Linear(input_dim,num_experts) for _ in range(num_tasks)])


    def forward(
        self,
        x: torch.Tensor,
        return_gates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """前向计算各任务的原始 logit，可选返回各任务的专家门控权重分布。

        Args:
            x: 输入特征张量，形状 `(B, input_dim)`。
            return_gates: 为 `True` 时额外返回门控权重张量，用于分析不同任务的专家路由分布。

        Returns:
            - 当 `return_gates=False` 时：返回 `logits`，形状 `(B, num_tasks)`。
            - 当 `return_gates=True` 时：返回 `(logits, gates)`，其中 `gates` 形状为
              `(B, num_tasks, num_experts)`，满足非负且最后一维求和为 1。
        """
        experts_output = torch.stack([expert(x) for expert in self.experts],dim=1)  # [B,num_experts,dim]
        weights = [torch.softmax(gate(x),dim=-1) for gate in self.gates]  # List of [B,num_experts]
        z = [(experts_output * weight[:,:,None]).sum(dim=1) for weight in weights]  # List of [B,expert_dims[-1]]
        output = torch.concat([task(z_i) for task,z_i in zip(self.tasks,z)],dim=-1)  
        if return_gates:
            return output,torch.stack(weights,dim=1)
        return output

        


class MultiTaskDeepFMDIN(nn.Module):
    """基于 DeepFM + DIN 表征的多目标精排模型（支持 Shared-Bottom、MMoE 与单层 PLE）。

    底层复用共享 Embedding 表与 DIN 局部激活注意力单元提取静态特征与动态行为兴趣表征；
    低阶部分为每个任务保留独立的一阶线性偏置与按任务加权的二阶 FM 交叉输出；
    深层部分由 `SharedBottomLayer`、`MMoELayer` 或 `CGCLayer` 输出各任务的深层 logit 并与低阶残差相加。
    """

    def __init__(
        self,
        field_dims: list[int],
        target_field_indices: Sequence[int],
        num_tasks: int = 3,
        arch: str = "mmoe",
        embed_dim: int = 32,
        expert_dims: Sequence[int] = (256, 128),
        tower_dims: Sequence[int] = (64,),
        num_experts: int = 4,
        num_specific_experts: int = 1,
        num_shared_experts: int = 1,
        att_dims: Sequence[int] = (80, 40),
        dropout: float = 0.3,
        seq_pooling: str = "attention",
        use_softmax: bool = False,
        seq_fields: Sequence[str] = ("primary_tag",),
    ) -> None:
        """初始化多目标 DeepFM + DIN 模型。

        Args:
            field_dims: 全量静态/上下文特征域的词表大小列表。
            target_field_indices: 候选物品参与历史序列匹配的特征域索引，与 `seq_fields` 一一对应。
            num_tasks: 联合预测的任务数 `T`（默认 3，对应点击/长播/点赞）。
            arch: 多目标深层结构，可选 `"shared_bottom"`、`"mmoe"` 或 `"ple"`。
            embed_dim: 共享特征 Embedding 维度 `K`。
            expert_dims: Shared-Bottom 共享底层或 MMoE/PLE 单个专家的隐藏层维度序列。
            tower_dims: 各任务塔的隐藏层维度序列。
            num_experts: 仅在 `arch="mmoe"` 时生效，表示专家网络数量 `E`。
            num_specific_experts: 仅在 `arch="ple"` 时生效，表示每个任务的专属专家数量 `Es`。
            num_shared_experts: 仅在 `arch="ple"` 时生效，表示共享专家数量 `Esh`。
            att_dims: `DINAttention` 局部激活网络隐藏层维度序列。
            dropout: MLP 隐藏层 Dropout 比例。
            seq_pooling: 历史点击序列聚合方式，支持 `"attention"` 或 `"mean"`。
            use_softmax: 仅在 `seq_pooling="attention"` 时生效，是否对注意力权重做 softmax。
            seq_fields: 参与历史序列匹配的字段名称序列。

        Raises:
            ValueError: 当 `arch`、`seq_fields`、`seq_pooling` 或 `num_tasks` 参数非法时抛出。
        """
        super().__init__()
        if arch not in ("shared_bottom", "mmoe", "ple"):
            raise ValueError(f"不支持的多目标结构 arch={arch!r}，可选 'shared_bottom'、'mmoe' 或 'ple'")
        if num_tasks <= 0:
            raise ValueError(f"num_tasks 必须为正整数，当前收到 {num_tasks}")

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
        self.target_field_indices = tuple(int(i) for i in target_field_indices)
        self.seq_fields = seq_fields_tuple
        self.num_tasks = int(num_tasks)
        self.arch = arch
        self.embed_dim = int(embed_dim)
        self.num_experts = int(num_experts)
        self.num_specific_experts = int(num_specific_experts)
        self.num_shared_experts = int(num_shared_experts)
        self.seq_pooling = seq_pooling
        self.use_softmax = bool(use_softmax)

        vocab_size = sum(self.field_dims)
        n_seq_fields = len(self.seq_fields)

        # 低阶部分：每任务独立一阶线性项与偏置、按任务加权的二阶 FM 交叉
        self.linear = nn.Embedding(vocab_size, self.num_tasks)
        self.bias = nn.Parameter(torch.zeros(self.num_tasks))
        self.emb = nn.Embedding(vocab_size, self.embed_dim)
        self.fm_proj = nn.Linear(self.embed_dim, self.num_tasks, bias=False)

        if self.seq_pooling == "attention":
            self.din = DINAttention(n_seq_fields * self.embed_dim, att_dims, self.use_softmax)

        mtl_in_dim = (len(self.field_dims) + n_seq_fields) * self.embed_dim
        if self.arch == "shared_bottom":
            self.mtl_head: nn.Module = SharedBottomLayer(
                input_dim=mtl_in_dim,
                num_tasks=self.num_tasks,
                bottom_dims=expert_dims,
                tower_dims=tower_dims,
                dropout=dropout,
            )
        elif self.arch == "mmoe":
            self.mtl_head = MMoELayer(
                input_dim=mtl_in_dim,
                num_tasks=self.num_tasks,
                num_experts=self.num_experts,
                expert_dims=expert_dims,
                tower_dims=tower_dims,
                dropout=dropout,
            )
        else:
            self.mtl_head = CGCLayer(
                input_dim=mtl_in_dim,
                num_tasks=self.num_tasks,
                num_specific_experts=self.num_specific_experts,
                num_shared_experts=self.num_shared_experts,
                expert_dims=expert_dims,
                tower_dims=tower_dims,
                dropout=dropout,
            )

        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.01)
        nn.init.ones_(self.fm_proj.weight)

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
        return_gates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """前向计算各任务的原始 logit，MMoE 与 PLE 模式下可选返回门控权重分布。

        Args:
            x: 静态与上下文特征 ID，形状 `(B, F)` 的 LongTensor。
            hist_video_id: 历史点击视频 ID 序列，形状 `(B, L)` 的 LongTensor。
            hist_author_id: 历史点击作者 ID 序列，形状 `(B, L)` 的 LongTensor。
            hist_primary_tag: 历史点击一级标签 ID 序列，形状 `(B, L)` 的 LongTensor。
            hist_mask: 历史序列有效掩码，形状 `(B, L)` 的 FloatTensor。
            return_gates: 为 `True` 且 `arch` 为 `"mmoe"` 或 `"ple"` 时返回 `(logits, gates)`。

        Returns:
            `logits` 形状 `(B, num_tasks)`；若返回门控权重，则 `gates` 形状为
            `(B, num_tasks, num_experts)`（MMoE）或 `(B, num_tasks, num_specific_experts + num_shared_experts)`（PLE）。
        """
        feat_ids = x + self.offsets
        v = self.emb(feat_ids)  # (B, F, K)

        linear_part = self.linear(feat_ids).sum(dim=1)  # (B, T)
        fm_vec = 0.5 * (v.sum(dim=1).pow(2) - v.pow(2).sum(dim=1))  # (B, K)
        cross_part = self.fm_proj(fm_vec)  # (B, T)

        hist_map = {
            "video_id": hist_video_id,
            "author_id": hist_author_id,
            "primary_tag": hist_primary_tag,
        }
        query = v[:, self.target_field_indices, :].flatten(1)
        hist_ids = torch.stack([hist_map[f] for f in self.seq_fields], dim=-1)
        keys = self.emb(hist_ids + self.target_offsets).flatten(2)

        if self.seq_pooling == "attention":
            hist_interest = self.din(query, keys, hist_mask)
        else:
            mask_f = hist_mask.float().unsqueeze(-1)
            valid_len = mask_f.sum(dim=1).clamp(min=1.0)
            hist_interest = (keys * mask_f).sum(dim=1) / valid_len

        mtl_in = torch.cat([v.flatten(1), hist_interest], dim=-1)

        if self.arch in ("mmoe", "ple") and return_gates:
            deep_logits, gates = self.mtl_head(mtl_in, return_gates=True)
            logits = self.bias + linear_part + cross_part + deep_logits
            return logits, gates

        deep_logits = self.mtl_head(mtl_in)
        return self.bias + linear_part + cross_part + deep_logits
