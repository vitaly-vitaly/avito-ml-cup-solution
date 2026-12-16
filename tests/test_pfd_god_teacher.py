"""Unit tests for Breakthrough #1 (PFD-Avito God-Teacher & OOM-safe Privileged Feature Builder)."""

from __future__ import annotations

import numpy as np
import torch

from avito.muon_tabr_ranker import equal_feed_listwise_loss
from tools.train_pfd_god_teacher_gpu import PositionBiasHead, center_per_feed_np


def test_position_bias_head_zero_init_and_grad():
    head = PositionBiasHead(hidden=32)
    pos = torch.tensor([[0, 1, 2, 3, 0, 0], [0, 1, 2, 0, 0, 0]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    f_rel = torch.randn(2, 6, requires_grad=True)
    p_rand = torch.tensor([0.0, 0.9], dtype=torch.float32)
    target = torch.tensor([[0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], dtype=torch.float32)

    g_pos = head(pos, mask) * mask.float()
    assert g_pos.shape == (2, 6)
    assert torch.allclose(g_pos, torch.zeros_like(g_pos), atol=1e-7)

    logits = f_rel + (1.0 - p_rand[:, None]) * g_pos
    loss = equal_feed_listwise_loss(logits, target, mask, max_feeds=2)
    loss.backward()
    assert torch.isfinite(loss)
    assert f_rel.grad is not None and torch.isfinite(f_rel.grad).all()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())


def test_center_per_feed_np():
    m = np.array([3, 4], dtype=np.int64)
    sc = np.array([1.0, 2.0, 6.0, 10.0, 10.0, 14.0, 14.0], dtype=np.float32)
    c = center_per_feed_np(sc, m)
    assert abs(float(c[:3].mean())) < 1e-5
    assert abs(float(c[3:].mean())) < 1e-5


def test_train_pfd_script_uses_position_key():
    from pathlib import Path

    src = Path("tools/train_pfd_god_teacher_gpu.py").read_text()
    assert "with_positions=True" in src
    assert 'b["position"]' in src
    assert 'b["cand_pos"]' not in src
