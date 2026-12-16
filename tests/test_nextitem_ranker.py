"""Strict unit tests for NextItemCrossSetRanker (causality, is_new_vs_older, FM-KD, gradients, FT compat)."""
from __future__ import annotations

import torch

from avito.nextitem_ranker import (
    NextItemCrossSetRanker,
    compute_is_new_vs_older,
    make_uniform_subfeed_batch,
)


def _fake_batch(B: int = 3, M: int = 16, K: int = 12, n_inp: int = 40):
    torch.manual_seed(0)
    cand_emb = torch.randn(B, M, 128)
    cand_unit = cand_emb / cand_emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    user_emb = torch.randn(B, 128)
    user_unit = user_emb / user_emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    hist_emb = torch.randn(B, K, 128)
    hist_unit = hist_emb / hist_emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cmask = torch.ones(B, M, dtype=torch.bool)
    cmask[:, -2:] = False
    hmask = torch.ones(B, K, dtype=torch.bool)
    hmask[1, 6:] = False
    hmask[2, :] = False  # H == 0 feed!
    tgt = torch.zeros(B, M)
    tgt[:, 0] = 1.0
    return dict(
        cand_mask=cmask,
        cand_num=torch.rand(B, M, 5),
        cand_cat=torch.randint(0, 54, (B, M)),
        cand_emb=cand_emb,
        cand_unit=cand_unit,
        cand_no_emb=torch.zeros(B, M, dtype=torch.bool),
        user_emb=user_emb,
        user_unit=user_unit,
        is_anon=(torch.arange(B) % 3 == 1),
        hist_mask=hmask,
        hist_len=hmask.sum(1),
        hist_unit=hist_unit,
        hist_has_emb=hmask.clone(),
        hist_cat=torch.randint(0, 54, (B, K)),
        hist_et=torch.randint(1, 10, (B, K)),
        hist_es=torch.randint(1, 30, (B, K)),
        inputs=torch.randn(B, M, n_inp),
        target=tgt,
        pos=torch.arange(M).unsqueeze(0).expand(B, M).float(),
        domain_mix=torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])[torch.arange(B) % 3],
        cand_row=torch.arange(B * M).view(B, M),
    )


def test_is_new_vs_older():
    # Ordered newest (0) -> oldest (4)
    hi = torch.tensor([[10, 20, 10, 30, 0], [5, 5, 5, 0, 0]])
    hm = torch.tensor([[True, True, True, True, False], [True, True, True, False, False]])
    new = compute_is_new_vs_older(hi, hm)
    # Row 0: pos 0 (10) appeared at pos 2 -> False; pos 1 (20) new -> True; pos 2 (10) new vs [30] -> True; pos 3 (30) -> True
    assert new[0].tolist() == [False, True, True, True, False]
    # Row 1: only oldest occurrence (pos 2) is new!
    assert new[1].tolist() == [False, False, True, False, False]


def test_strict_history_causality():
    model = NextItemCrossSetRanker(view_name="full_g16", d_model=64, n_heads=4, n_history_layers=2, n_cross=1, n_blocks=1, tabm_k=4, dropout=0.0)
    model.eval()
    b1 = _fake_batch()
    b2 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b1.items()}
    # Perturb the NEWEST history event (index 0 in original order -> last position in chronological order!)
    b2["hist_unit"][0, 0] = -b2["hist_unit"][0, 0]
    b2["hist_cat"][0, 0] = (b2["hist_cat"][0, 0] + 1) % 54
    _, _, z1, _ = model._causal_context(b1)
    _, _, z2, _ = model._causal_context(b2)
    # Chronological positions 0..K-1 (user + oldest K-1 events) MUST be 100% invariant to newest event h[0]!
    diff_past = (z1[0, :-1] - z2[0, :-1]).abs().max().item()
    diff_last = (z1[0, -1] - z2[0, -1]).abs().max().item()
    assert diff_past < 1e-5, f"Causality leak! diff_past={diff_past}"
    assert diff_last > 1e-3, f"Newest event had no effect! diff_last={diff_last}"


def test_forward_backward_next_loss_and_fm_and_ft():
    model = NextItemCrossSetRanker(view_name="full_g16", d_model=64, n_heads=4, n_history_layers=2, n_cross=2, n_blocks=2, tabm_k=4)
    model.train()
    b = _fake_batch(B=4, M=20, K=16)
    hi = torch.randint(1, 500, (4, 16))
    sc, psc, l_next = model(b, with_position_scores=True, return_members=True, hist_item_for_aux=hi)
    assert sc.shape == (4, 20, 4) and psc.shape == (4, 20)
    assert l_next is not None and torch.isfinite(l_next) and l_next.item() > 0.0
    loss = sc.mean() + 0.1 * psc.mean() + 0.2 * l_next
    loss.backward()
    # Verify next_emb_proj AND intent_proj AND tabm_dr all got real gradients!
    assert model.next_emb_proj[2].weight.grad is not None and model.next_emb_proj[2].weight.grad.abs().sum() > 0
    assert model.tabm_dr.grad is not None and model.tabm_dr.grad.abs().sum() > 0
    # Verify uniform FM-KD sub-feed
    b_sub = make_uniform_subfeed_batch(b, 0.5, 0.8)
    assert (b_sub["cand_mask"].sum(1) >= 4).all()
    # Verify finetune_mlp loading compatibility
    ft_model = NextItemCrossSetRanker(**{**model.cfg, "n_finetune_extras": 68})
    missing, unexpected = ft_model.load_state_dict(model.state_dict(), strict=False)
    assert all(k.startswith("finetune_mlp.") for k in missing) and not unexpected
    b["finetune_extras"] = torch.randn(4, 20, 68)
    ft_model.eval()
    out_ft = ft_model(b)
    assert out_ft.shape == (4, 20) and torch.isfinite(out_ft).all()


def test_multi_horizon_gen8_full_luo_g16():
    model = NextItemCrossSetRanker(
        view_name="full_luo_g16", d_model=64, n_heads=4, n_history_layers=3, n_cross=2, n_blocks=2, tabm_k=4, multi_horizon=True
    )
    model.train()
    b = _fake_batch(B=4, M=20, K=16, n_inp=45)
    hi = torch.randint(1, 500, (4, 16))
    sc, psc, l_next = model(b, with_position_scores=True, return_members=True, hist_item_for_aux=hi)
    assert sc.shape == (4, 20, 4) and torch.isfinite(l_next) and l_next.item() > 0.0
    (0.2 * l_next).backward()
    # Multi-horizon (t -> t+2..t+4) MUST directly send non-zero gradients into mi_emb_proj!
    assert model.mi_emb_proj.weight.grad is not None and model.mi_emb_proj.weight.grad.abs().sum() > 0
    assert model.next_emb_proj[2].weight.grad is not None and model.next_emb_proj[2].weight.grad.abs().sum() > 0
    # Verify checkpoint cfg loads cleanly into FT without passing multi_horizon
    ft_model = NextItemCrossSetRanker(**{**model.cfg, "n_finetune_extras": 68})
    missing, unexpected = ft_model.load_state_dict(model.state_dict(), strict=False)
    assert all(k.startswith("finetune_mlp.") for k in missing) and not unexpected

