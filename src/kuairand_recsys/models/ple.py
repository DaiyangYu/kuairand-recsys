"""单层 PLE（Customized Gate Control, CGC）多目标精排模块。"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

def make_expert(input_dim,expert_dim,dropout,out_dim=None):
    layers = []
    in_dim = input_dim
    for hidden_dim in expert_dim:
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
    

class CGCLayer(nn.Module):
    """单层 Progressive Layered Extraction（Customized Gate Control, CGC）多目标层。

    将底层专家网络显式划分为各任务独享的专属专家（Task-Specific Experts）与全体任务共用的
    共享专家（Shared Experts），在保留跨任务知识迁移的同时对专属特征提取路径进行物理梯度隔离。

    对于第 `k` 个任务，其候选专家集合由该任务的 `num_specific_experts` 个专属专家与
    `num_shared_experts` 个共享专家拼接构成，共 `M = num_specific_experts + num_shared_experts` 个专家：

        S_k(x) = [f_{k, 0}^{spec}(x), ..., f_{k, Es-1}^{spec}(x),
                  f_0^{shared}(x), ..., f_{Esh-1}^{shared}(x)]
        g_k(x) = softmax(W_k x + b_k)   # 形状 (B, M)
        h_k    = sum_{m=1}^{M} g_{k, m}(x) * S_{k, m}(x)

    每个任务的融合向量 `h_k` 随后送入对应的独立任务塔 `Tower_k`，输出原始 logit。

    结构与属性约定：
    - `self.specific_experts`：`nn.ModuleList`（长度 `num_tasks`），第 `k` 项为包含
      `num_specific_experts` 个专家子网络的 `nn.ModuleList`；单个专家按 `expert_dims` 逐层构建
      `Linear -> BatchNorm1d -> ReLU -> Dropout`，输出维度为 `expert_dims[-1]`。
    - `self.shared_experts`：`nn.ModuleList`（长度 `num_shared_experts`），单个专家结构同上。
    - `self.gates`：`nn.ModuleList`（长度 `num_tasks`），第 `k` 项为
      `nn.Linear(input_dim, num_specific_experts + num_shared_experts)`，前向时在最后一维做
      `softmax`；其中前 `num_specific_experts` 维对应专属专家权重，后 `num_shared_experts` 维对应共享专家权重。
    - 任务塔（共 `num_tasks` 个独立子网络）：按 `tower_dims` 逐层构建
      `Linear -> BatchNorm1d -> ReLU -> Dropout`，末尾接 `Linear(last_dim, 1)` 输出标量 logit。
    """

    def __init__(
        self,
        input_dim: int,
        num_tasks: int,
        num_specific_experts: int = 1,
        num_shared_experts: int = 1,
        expert_dims: Sequence[int] = (256, 128),
        tower_dims: Sequence[int] = (64,),
        dropout: float = 0.3,
    ) -> None:
        """初始化单层 PLE（CGC）多目标层。

        Args:
            input_dim: 输入特征向量的维度。
            num_tasks: 任务数量 `T`（必须 >= 1）。
            num_specific_experts: 每个任务的专属专家数量 `Es`（必须 >= 1）。
            num_shared_experts: 全体任务共享的专家数量 `Esh`（必须 >= 1）。
            expert_dims: 单个专家 MLP 各隐藏层输出维度序列，例如 `(256, 128)`。
            tower_dims: 各任务塔隐藏层输出维度序列，例如 `(64,)`；可为空元组。
            dropout: 隐藏层 Dropout 比例。

        Raises:
            ValueError: 当 `input_dim <= 0`、`num_tasks <= 0`、`num_specific_experts <= 0`、
                `num_shared_experts <= 0` 或 `expert_dims` 为空时抛出。
        """
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim 必须为正整数，当前收到 {input_dim}")
        if num_tasks <= 0:
            raise ValueError(f"num_tasks 必须为正整数，当前收到 {num_tasks}")
        if num_specific_experts <= 0:
            raise ValueError(f"num_specific_experts 必须为正整数，当前收到 {num_specific_experts}")
        if num_shared_experts <= 0:
            raise ValueError(f"num_shared_experts 必须为正整数，当前收到 {num_shared_experts}")
        if not expert_dims:
            raise ValueError("expert_dims 不能为空")
        self.num_tasks = num_tasks
        self.specific_experts = nn.ModuleList([
            nn.ModuleList([make_expert(input_dim,expert_dims,dropout) for _ in range(num_specific_experts)]) for _ in range(num_tasks)
        ])
        self.shared_experts = nn.ModuleList([
            make_expert(input_dim,expert_dims,dropout) for _ in range(num_shared_experts)
        ])
        self.gates = nn.ModuleList([
            nn.Linear(input_dim,num_specific_experts+num_shared_experts) for _ in range(num_tasks)
        ])
        self.tasks = nn.ModuleList([
            make_expert(expert_dims[-1],tower_dims,dropout,1) for _ in range(num_tasks)
        ])

    def forward(
        self,
        x: torch.Tensor,
        return_gates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """前向计算各任务的原始 logit，可选返回各任务在专属与共享专家上的门控权重分布。

        Args:
            x: 输入特征张量，形状 `(B, input_dim)`。
            return_gates: 为 `True` 时额外返回门控权重张量。

        Returns:
            - 当 `return_gates=False` 时：返回 `logits`，形状 `(B, num_tasks)`。
            - 当 `return_gates=True` 时：返回 `(logits, gates)`，其中 `gates` 形状为
              `(B, num_tasks, num_specific_experts + num_shared_experts)`，满足非负且最后一维求和为 1；
              前 `num_specific_experts` 列对应专属专家，后 `num_shared_experts` 列对应共享专家。
        """
        shared_output = [expert(x) for expert in self.shared_experts] # list of [B,expert_dim]
        if return_gates:
            weights_list = []
        outputs_list = []
        for k in range(self.num_tasks):
            specific_outputs = [expert(x) for expert in self.specific_experts[k]]  # List of [B,expert_dim]
            task_input_logit = torch.stack(specific_outputs+shared_output,dim=1) # [B,n_spe_e+n_sha_e,expert_dim]
            weights = torch.softmax(self.gates[k](x),dim=-1)  # [B,n_spe_e+n_sha_e]
            task_input = (weights[:,:,None]*task_input_logit).sum(dim=1) # [B,expert_dim]
            task_output = (self.tasks[k](task_input))  # [B,1]
            if return_gates:
                weights_list.append(weights)
            outputs_list.append(task_output)
        if return_gates:
            return torch.concat(outputs_list,dim=-1),torch.stack(weights_list,dim=1)
        return torch.concat(outputs_list,dim=-1)