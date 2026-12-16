"""Unit tests for Gen-6 MuonTabR-v2 flags and non-Transformer DCNTabMRanker."""

from __future__ import annotations

import torch

from avito.dcn_tabm_ranker import DCNTabMRanker, dcn_view_n_dense
from avito.muon_opt import build_muon_adamw
from avito.muon_tabr_ranker import VIEW_SPECS, MuonTabRRanker, unit_length, view_n_dense


def _make_batch(B: int, M: int, K: int, view: str, hzero: bool = False, n_ft: int = 0) -> dict[str, torch.Tensor]:
    n_inp = VIEW_SPECS[view]["n_inputs"]
    cm = torch.ones(B, M, dtype=torch.bool)
    if M > 2:
        cm[0, -1] = False
    hm = torch.zeros(B, K, dtype=torch.bool) if hzero else torch.ones(B, K, dtype=torch.bool)
    ce = torch.randn(B, M, 128)
    he = torch.randn(B, K, 128)
    ue = torch.randn(B, 128)
    b = dict(
        feed_idx=torch.arange(B),
        feed_size=cm.sum(1),
        hist_len=hm.sum(1),
        is_anon=torch.zeros(B, dtype=torch.bool),
        cand_mask=cm,
        cand_row=torch.arange(B * M).view(B, M),
        cand_emb=ce,
        cand_unit=unit_length(ce),
        cand_no_emb=torch.zeros(B, M, dtype=torch.bool),
        cand_cat=torch.randint(0, 54, (B, M)),
        cand_num=torch.rand(B, M, 5),
        hist_mask=hm,
        hist_unit=unit_length(he),
        hist_has_emb=hm.clone(),
        hist_cat=torch.randint(0, 54, (B, K)),
        hist_et=torch.randint(1, 11, (B, K)),
        hist_es=torch.randint(0, 31, (B, K)),
        user_emb=ue,
        user_unit=unit_length(ue),
        inputs=torch.randn(B, M, n_inp),
    )
    if n_ft > 0:
        b["finetune_extras"] = torch.randn(B, M, n_ft)
    return b


def test_muon_tabr_gen6_flags_and_ft_compat():
    torch.manual_seed(0)
    assert view_n_dense("poplight", rich_feats=True) == view_n_dense("poplight", rich_feats=False) + 32
    m = MuonTabRRanker(
        view_name="full_g16",
        d_model=64,
        n_heads=4,
        n_history_layers=1,
        n_blocks=2,
        use_knots=True,
        use_plr=True,
        tabm_k=4,
        edge_bias=True,
        rich_feats=True,
        cross_edge=True,
        use_swiglu=True,
    )
    opts = build_muon_adamw(m, learning_rate=1e-3, weight_decay=0.02, normuon=True)
    for b in (_make_batch(2, 8, 6, "full_g16"), _make_batch(2, 1, 1, "full_g16"), _make_batch(2, 6, 4, "full_g16", hzero=True)):
        sc, ps = m(b, with_position_scores=True, return_members=True)
        assert sc.shape == (b["cand_mask"].shape[0], b["cand_mask"].shape[1], 4)
        assert torch.isfinite(sc).all() and torch.isfinite(ps).all()
        loss = sc.mean() + ps.mean()
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        for o in opts:
            o.step()
    sc_ps = m(_make_batch(2, 6, 4, "full_g16"), skip_set=True)
    assert sc_ps.shape == (2, 6) and torch.isfinite(sc_ps).all()

    m_ft = MuonTabRRanker(**dict(m.cfg, n_finetune_extras=68))
    miss, unexp = m_ft.load_state_dict(m.state_dict(), strict=False)
    assert all(k.startswith("finetune_mlp.") for k in miss) and len(unexp) == 0


def test_dcn_tabm_ranker_forward_backward_and_ft_compat():
    torch.manual_seed(1)
    assert dcn_view_n_dense("poplight") == view_n_dense("poplight", rich_feats=True) + 19
    for view in ("poplight", "full_g16"):
        m = DCNTabMRanker(view_name=view, d_model=64, n_cross=2, n_blocks=2, n_hist_conv=2, tabm_k=4)
        opts = build_muon_adamw(m, learning_rate=1e-3, weight_decay=0.02, normuon=True)
        for b in (_make_batch(2, 8, 6, view), _make_batch(2, 1, 1, view), _make_batch(2, 6, 4, view, hzero=True)):
            sc, ps = m(b, with_position_scores=True, return_members=True)
            assert sc.shape == (b["cand_mask"].shape[0], b["cand_mask"].shape[1], 4)
            assert torch.isfinite(sc).all() and torch.isfinite(ps).all()
            loss = sc.mean() + ps.mean()
            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            for o in opts:
                o.step()
        sc_ps = m(_make_batch(2, 6, 4, view), skip_set=True)
        assert sc_ps.shape == (2, 6) and torch.isfinite(sc_ps).all()
        m_ft = DCNTabMRanker(**dict(m.cfg, n_finetune_extras=68))
        miss, unexp = m_ft.load_state_dict(m.state_dict(), strict=False)
        assert all(k.startswith("finetune_mlp.") for k in miss) and len(unexp) == 0
        assert torch.isfinite(m_ft(_make_batch(2, 6, 4, view, n_ft=68))).all()
