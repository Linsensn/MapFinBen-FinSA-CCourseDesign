"""配套 · 命令行入口
文件：src/losses.py

多分类 Focal Loss 实现，供 FinBERT+Focal 实验（src/train_transformer.py）使用。
gamma=0 且 alpha=None 时，退化为普通交叉熵；支持 inverse_freq 类别权重。

用法：
  from src.losses import focal_loss, inverse_frequency_alpha
  loss = focal_loss(logits, labels, gamma=1.0, alpha=alpha_tensor)

输出：无直接文件输出，返回标量 loss。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    alpha: torch.Tensor | None = None,
) -> torch.Tensor:
    # 先做 log_softmax，数值上比先 softmax 再 log 稳
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    target_log = log_probs.gather(1, targets.view(-1, 1)).squeeze(1)
    target_prob = probs.gather(1, targets.view(-1, 1)).squeeze(1)
    loss = -((1.0 - target_prob) ** gamma) * target_log
    if alpha is not None:
        loss = alpha[targets] * loss
    return loss.mean()


def inverse_frequency_alpha(labels: torch.Tensor, num_classes: int = 3) -> torch.Tensor:
    # 类别越少，权重越大；最后除以均值，避免整体 loss 被放大
    counts = torch.bincount(labels, minlength=num_classes).float()
    weights = 1.0 / counts.clamp_min(1.0)
    weights = weights / weights.mean()
    return weights
