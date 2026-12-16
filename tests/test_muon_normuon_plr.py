"""Unit tests for NorMuon optimizer, PLR periodic embeddings, and MuonTabR Gen-3 views."""

from __future__ import annotations

import torch

from avito.muon_opt import MuonCompat, build_muon_adamw
from avito.muon_tabr_ranker import MuonTabRRanker, VIEW_SPECS


def test_normuon_step_finite_and_updates_weights():
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.SiLU(), torch.nn.Linear(32, 1))
    w0 = m[0].weight.detach().clone()
    opts = build_muon_adamw(m, learning_rate=1e-2, weight_decay=0.01, normuon=True)
    assert isinstance(opts[1], MuonCompat)
    for _ in range(3):
        for o in opts:
            o.zero_grad()
        loss = m(torch.randn(8, 16)).pow(2).mean()
        loss.backward()
        for o in opts:
            o.step()
    assert torch.isfinite(m[0].weight).all()
    assert not torch.allclose(w0, m[0].weight)


def test_muon_tabr_plr_and_knots_gen3_views():
    torch.manual_seed(1)
    B, M, K = 2, 10, 12
    for vn in ("full_luo_pre2", "poplight_pre2", "full_luo_g16_pre2"):
        model = MuonTabRRanker(
            view_name=vn, d_model=32, n_heads=4, n_blocks=1, use_knots=True, use_plr=True
        )
        batch = dict(
            cand_mask=torch.ones(B, M, dtype=torch.bool),
            cand_num=torch.rand(B, M, 5),
            cand_no_emb=torch.zeros(B, M, dtype=torch.bool),
            cand_emb=torch.randn(B, M, 128),
            cand_unit=torch.nn.functional.normalize(torch.randn(B, M, 128), dim=-1),
            cand_cat=torch.randint(0, 54, (B, M)),
            user_emb=torch.randn(B, 128),
            user_unit=torch.nn.functional.normalize(torch.randn(B, 128), dim=-1),
            hist_mask=torch.ones(B, K, dtype=torch.bool),
            hist_has_emb=torch.ones(B, K, dtype=torch.bool),
            hist_unit=torch.nn.functional.normalize(torch.randn(B, K, 128), dim=-1),
            hist_cat=torch.randint(0, 54, (B, K)),
            hist_et=torch.randint(0, 11, (B, K)),
            hist_es=torch.randint(0, 31, (B, K)),
            hist_len=torch.full((B,), K, dtype=torch.long),
            is_anon=torch.zeros(B, dtype=torch.bool),
            inputs=torch.randn(B, M, VIEW_SPECS[vn]["n_inputs"]),
        )
        out = model(batch)
        assert out.shape == (B, M)
        assert torch.isfinite(out).all()
        out.pow(2).mean().backward()
        assert model.plr_freq.grad is not None


def test_muon_tabr_tabm_mini_head_and_normuon_routing():
    torch.manual_seed(2)
    B, M, K, TK = 2, 10, 8, 8
    model = MuonTabRRanker(
        view_name="poplight", d_model=32, n_heads=4, n_blocks=1, use_knots=True, use_plr=True, tabm_k=TK
    )
    opts = build_muon_adamw(model, learning_rate=1e-2, weight_decay=0.01, normuon=True)
    # Ensure TabM adapter params stay in AdamW (not Muon orthogonalization!)
    muon_ids = {id(p) for g in opts[1].param_groups for p in g["params"]}
    assert id(model.tabm_dr) not in muon_ids
    assert id(model.tabm_ds) not in muon_ids
    assert id(model.tabm_out) not in muon_ids
    assert id(model.tabm_fc1.weight) in muon_ids
    batch = dict(
        cand_mask=torch.ones(B, M, dtype=torch.bool),
        cand_num=torch.rand(B, M, 5),
        cand_no_emb=torch.zeros(B, M, dtype=torch.bool),
        cand_emb=torch.randn(B, M, 128),
        cand_unit=torch.nn.functional.normalize(torch.randn(B, M, 128), dim=-1),
        cand_cat=torch.randint(0, 54, (B, M)),
        user_emb=torch.randn(B, 128),
        user_unit=torch.nn.functional.normalize(torch.randn(B, 128), dim=-1),
        hist_mask=torch.ones(B, K, dtype=torch.bool),
        hist_has_emb=torch.ones(B, K, dtype=torch.bool),
        hist_unit=torch.nn.functional.normalize(torch.randn(B, K, 128), dim=-1),
        hist_cat=torch.randint(0, 54, (B, K)),
        hist_et=torch.randint(0, 11, (B, K)),
        hist_es=torch.randint(0, 31, (B, K)),
        hist_len=torch.full((B,), K, dtype=torch.long),
        is_anon=torch.zeros(B, dtype=torch.bool),
        inputs=torch.randn(B, M, VIEW_SPECS["poplight"]["n_inputs"]),
    )
    model.eval()
    members = model(batch, return_members=True)
    assert members.shape == (B, M, TK)
    avg = model(batch)
    assert avg.shape == (B, M)
    assert torch.allclose(avg, members.mean(dim=-1), atol=1e-5)
    model.train()
    loss = model(batch, return_members=True).pow(2).mean()
    loss.backward()
    for o in opts:
        o.step()
    assert torch.isfinite(model.tabm_dr).all() and model.tabm_dr.grad is not None


def test_muon_tabr_drop_raw_idx_pre2_v2():
    torch.manual_seed(3)
    B, M, K = 2, 10, 8
    model = MuonTabRRanker(view_name="full_luo_pre2_v2", d_model=32, n_heads=4, n_blocks=1)
    batch = dict(
        cand_mask=torch.ones(B, M, dtype=torch.bool),
        cand_num=torch.rand(B, M, 5),
        cand_no_emb=torch.zeros(B, M, dtype=torch.bool),
        cand_emb=torch.randn(B, M, 128),
        cand_unit=torch.nn.functional.normalize(torch.randn(B, M, 128), dim=-1),
        cand_cat=torch.randint(0, 54, (B, M)),
        user_emb=torch.randn(B, 128),
        user_unit=torch.nn.functional.normalize(torch.randn(B, 128), dim=-1),
        hist_mask=torch.ones(B, K, dtype=torch.bool),
        hist_has_emb=torch.ones(B, K, dtype=torch.bool),
        hist_unit=torch.nn.functional.normalize(torch.randn(B, K, 128), dim=-1),
        hist_cat=torch.randint(0, 54, (B, K)),
        hist_et=torch.randint(0, 11, (B, K)),
        hist_es=torch.randint(0, 31, (B, K)),
        hist_len=torch.full((B,), K, dtype=torch.long),
        is_anon=torch.zeros(B, dtype=torch.bool),
        inputs=torch.randn(B, M, VIEW_SPECS["full_luo_pre2_v2"]["n_inputs"]),
    )
    out = model(batch)
    assert out.shape == (B, M) and torch.isfinite(out).all()


def test_muon_tabr_edge_bias():
    torch.manual_seed(4)
    B, M, K = 2, 10, 8
    model = MuonTabRRanker(view_name="full_luo_pre2_v2", d_model=32, n_heads=4, n_blocks=2, edge_bias=True)
    batch = dict(
        cand_mask=torch.ones(B, M, dtype=torch.bool),
        cand_num=torch.rand(B, M, 5),
        cand_no_emb=torch.zeros(B, M, dtype=torch.bool),
        cand_emb=torch.randn(B, M, 128),
        cand_unit=torch.nn.functional.normalize(torch.randn(B, M, 128), dim=-1),
        cand_cat=torch.randint(0, 54, (B, M)),
        user_emb=torch.randn(B, 128),
        user_unit=torch.nn.functional.normalize(torch.randn(B, 128), dim=-1),
        hist_mask=torch.ones(B, K, dtype=torch.bool),
        hist_has_emb=torch.ones(B, K, dtype=torch.bool),
        hist_unit=torch.nn.functional.normalize(torch.randn(B, K, 128), dim=-1),
        hist_cat=torch.randint(0, 54, (B, K)),
        hist_et=torch.randint(0, 11, (B, K)),
        hist_es=torch.randint(0, 31, (B, K)),
        hist_len=torch.full((B,), K, dtype=torch.long),
        is_anon=torch.zeros(B, dtype=torch.bool),
        inputs=torch.randn(B, M, VIEW_SPECS["full_luo_pre2_v2"]["n_inputs"]),
    )
    assert all(torch.allclose(b.attention.edge_proj.weight, torch.zeros_like(b.attention.edge_proj.weight)) for b in model.set_blocks)
    out = model(batch)
    assert out.shape == (B, M) and torch.isfinite(out).all()
    out.pow(2).mean().backward()
    assert model.set_blocks[0].attention.edge_proj.weight.grad is not None
    assert torch.isfinite(model.set_blocks[0].attention.edge_proj.weight.grad).all()
