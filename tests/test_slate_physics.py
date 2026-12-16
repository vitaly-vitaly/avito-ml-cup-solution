"""Unit tests for SlatePhysicsSetTransformer (exact null-invariance, permutation equivariance, gradients)."""
from __future__ import annotations

import torch

from tools.train_slate_physics_gpu import SlatePhysicsSetTransformer


def _batch(B: int = 3, M: int = 12, n_st: int = 27, n_lv: int = 76):
    torch.manual_seed(42)
    mask = torch.ones(B, M, dtype=torch.bool)
    mask[1, 8:] = False
    emb = torch.randn(B, M, 128)
    emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return dict(
        static_x=torch.randn(B, M, n_st),
        live_x=torch.randn(B, M, n_lv),
        cat=torch.randint(0, 54, (B, M)),
        cand_unit=emb,
        edge_static_raw=torch.randn(B, M, 3),
        edge_live_raw=torch.randn(B, M, 4),
        mask=mask,
    )


def test_exact_null_invariance_and_equivariance():
    mdl = SlatePhysicsSetTransformer(n_static=27, n_live=76, d_model=64, n_heads=4, n_layers=2, dropout=0.0)
    # Set nonzero head weights to test non-trivial equivariance & null invariance!
    torch.manual_seed(7)
    torch.nn.init.normal_(mdl.head[-1].weight, std=0.1)
    torch.nn.init.normal_(mdl.live_wide.weight, std=0.1)
    mdl.eval()
    b = _batch()

    # 1. Exact zero delta when live_x == 0 and edge_live_raw == 0!
    b0 = dict(b, live_x=torch.zeros_like(b["live_x"]), edge_live_raw=torch.zeros_like(b["edge_live_raw"]))
    d0 = mdl.predict_delta(**b0)
    assert d0.abs().max().item() < 1e-6, f"Null invariance failed: {d0.abs().max().item()}"

    # 2. Non-trivial delta when live features are present
    d1 = mdl.predict_delta(**b)
    assert d1.abs().max().item() > 1e-3

    # 3. Strict permutation equivariance on feed 0 (all M valid)
    perm = torch.randperm(12)
    bp = {
        k: (v[:, perm] if k != "mask" else v[:, perm])
        for k, v in b.items()
    }
    dp = mdl.predict_delta(**bp)
    err = (d1[0, perm] - dp[0]).abs().max().item()
    assert err < 1e-4, f"Permutation equivariance failed: {err}"


def test_backward_and_drop_live_gradients():
    mdl = SlatePhysicsSetTransformer(n_static=27, n_live=76, d_model=64, n_heads=4, n_layers=2, dropout=0.1)
    mdl.train()
    b = _batch()
    drop_live = torch.tensor([False, True, False])
    out = mdl(**b, drop_live=drop_live)
    tgt = torch.zeros_like(out)
    tgt[:, 0] = 1.0
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, tgt)
    loss.backward()
    assert mdl.live_in[0].weight.grad is not None and mdl.live_in[0].weight.grad.abs().sum() > 0
    assert mdl.static_in[0].weight.grad is not None and mdl.static_in[0].weight.grad.abs().sum() > 0
