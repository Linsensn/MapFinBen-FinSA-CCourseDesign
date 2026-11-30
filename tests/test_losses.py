# -*- coding: utf-8 -*-
# 本文件：检查 Focal Loss 在 gamma=0、alpha=None 时和交叉熵一致。

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.losses import focal_loss, inverse_frequency_alpha


def test_focal_matches_ce_when_gamma_zero() -> None:
    logits = torch.tensor([[2.0, 0.5, -1.0], [0.2, 1.5, 0.1]], dtype=torch.float32)
    targets = torch.tensor([0, 2], dtype=torch.long)
    ce = F.cross_entropy(logits, targets)
    focal = focal_loss(logits, targets, gamma=0.0, alpha=None)
    assert torch.allclose(ce, focal, atol=1e-6)


def test_focal_alpha_and_finite() -> None:
    logits = torch.randn(8, 3)
    targets = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
    alpha = inverse_frequency_alpha(targets)
    loss = focal_loss(logits, targets, gamma=2.0, alpha=alpha)
    assert torch.isfinite(loss)
    assert alpha.shape == (3,)
    assert alpha.min() > 0
