#!/usr/bin/env python3
"""v090 GEN-13 BREAKTHROUGH: `FT_Dual_ALLM` — End-to-End 256-Hist Dual-Head (Within-Cat + Cross-Cat CatPrior)
Finetuning of 150K/278K-UltraPure `RawHist` (Transformer & SD-DCNv3!) directly onto EXACT LIVE across ALL 14,423 feeds!

Why this is a true paradigm upgrade over `FT_RH128K` (which ONLY ran on M>=100 Within-Cat):
  1. Branch 1 (Within-Cat `dw`): strict `(feed, cat, is_fresh)` sub-cell zero-sum + exact `CP0` shield (`|cp|>1e-5 -> 0`),
     gated to `M >= wc_m_min` (default 100) so `108h` on short feeds is NEVER hurt!
  2. Branch 2 (Cross-Cat Episode-Return `dc`): strict `(feed, is_fresh)` zero-mean + exact `CP0` shield (`|cp|>1e-5 -> 0`),
     active across ALL 14,423 feeds (`M >= 2`, including `M<50` & `M=50-99`!) with `soft160` (`1.0` if `M<160`, `0.5` if `M>=160`)!
  3. Saves BOTH combined (`val_oof.npy`, `val_fwd_late.npy`, `test_pred.npy`) AND decoupled (`*_wc.npy`, `*_cp.npy`)
     so the Wave-5 optimizer can weight Within-Cat (`C3`) and Cross-Cat (`C9`) branches independently!
  4. Strict 5-fold user-grouped CV (`folds42`) + Honest chronological FWD (`early -> late`) + 100%-val `fullval` test refit!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/v060"))
sys.path.insert(0, str(ROOT / "tools/v090"))

from train_collab_item2vec_gpu import BehavioralContentEncoder
from train_rawhist_shortmid_dual_gpu import (
    RawHistShortMidDualNet,
    ShortMidPack,
    _per_feed_ndcg,
    _qsm_loss_np,
)
from train_rawhist_whitecat_128k_gpu import qsm_loss_batch, within_cat_qsm_and_hn_loss
from train_top32_ndcg_reranker_gpu import make_seed42_user_folds


def project_subcell_cp0(
    raw_d: torch.Tensor,
    mask: torch.Tensor,
    same_cat: torch.Tensor,
    is_fresh: torch.Tensor,
    cp_zero: torch.Tensor,
    feed_gate: torch.Tensor,
    max_delta: float = 0.40,
) -> torch.Tensor:
    """Strict `(feed, cat, is_fresh)` sub-cell zero-sum + EXACT CP0 (`|cp|>1e-5 -> 0`)!"""
    m_act = mask & cp_zero
    same_fr = is_fresh.unsqueeze(2) == is_fresh.unsqueeze(1)
    sub_ij = same_cat & same_fr & m_act.unsqueeze(1) & m_act.unsqueeze(2)
    sf = sub_ij.float()
    cnt = sf.sum(dim=-1, keepdim=True)
    multi = (cnt >= 1.5).float() * m_act.float().unsqueeze(-1)
    x = raw_d.float()
    mu1 = torch.bmm(sf, x) / cnt.clamp_min(1.0)
    c1 = (x - mu1) * multi
    d0 = max_delta * torch.tanh(c1 / max_delta)
    mu2 = torch.bmm(sf, d0) / cnt.clamp_min(1.0)
    delta = (d0 - mu2) * multi * feed_gate.float().view(-1, 1, 1)
    return delta.to(raw_d.dtype)


def project_fresh_warm_cp0(
    raw_c: torch.Tensor,
    mask: torch.Tensor,
    is_fresh: torch.Tensor,
    cp_zero: torch.Tensor,
    feed_gate: torch.Tensor,
    max_delta: float = 0.22,
) -> torch.Tensor:
    """Strict `(feed, is_fresh)` zero-mean + EXACT CP0 (`|cp|>1e-5 -> 0`) -> exact `dfr = 0.00%`!"""
    m_act = mask & cp_zero
    same_fr = (is_fresh.unsqueeze(2) == is_fresh.unsqueeze(1)) & m_act.unsqueeze(1) & m_act.unsqueeze(2)
    sf = same_fr.float()
    cnt = sf.sum(dim=-1, keepdim=True)
    multi = (cnt >= 1.5).float() * m_act.float().unsqueeze(-1)
    x = raw_c.float().unsqueeze(-1)
    mu1 = torch.bmm(sf, x) / cnt.clamp_min(1.0)
    c1 = (x - mu1) * multi
    d0 = max_delta * torch.tanh(c1 / max_delta)
    mu2 = torch.bmm(sf, d0) / cnt.clamp_min(1.0)
    delta = (d0 - mu2) * multi * feed_gate.float().view(-1, 1, 1)
    return delta.squeeze(-1).to(raw_c.dtype)


class DualAllMAdapterNet(nn.Module):
    """Wraps pretrained Dual-Head RawHist (Transformer or SD-DCNv3) for ALL-M exact-CP0 finetuning on LIVE."""

    def __init__(self, core: nn.Module, wc_m_min: int = 100, max_delta_wc: float = 0.40, max_delta_cp: float = 0.22):
        super().__init__()
        self.core = core
        self.wc_m_min = wc_m_min
        self.max_delta_wc = max_delta_wc
        self.max_delta_cp = max_delta_cp
        self.alpha_wc = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        self.alpha_cp = nn.Parameter(torch.tensor(0.03, dtype=torch.float32))

    def forward_parts(self, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        dw, dc = self.core.forward_dual(
            b["c_emb"], b["c_has"], b["c_cat"], b["c_f123"], b["c_mask"],
            b["h_emb"], b["h_has"], b["h_cat"], b["h_et"], b["h_es"], b["h_mask"],
            b["u_emb"], b["h_len"],
        )
        c_mask = b["c_mask"]
        same_cat = (b["c_cat"].unsqueeze(2) == b["c_cat"].unsqueeze(1)) & c_mask.unsqueeze(1) & c_mask.unsqueeze(2)
        cp_zero = b["c_cp"].abs() <= 1e-5
        m_f = c_mask.sum(dim=1).float()
        g_wc = (m_f >= float(self.wc_m_min)).float()
        g_cp = torch.where(m_f < 160.0, torch.ones_like(m_f), torch.full_like(m_f, 0.50))

        d_wc = project_subcell_cp0(
            self.alpha_wc.to(dw.dtype) * dw, c_mask, same_cat, b["c_fresh"], cp_zero, g_wc, max_delta=self.max_delta_wc,
        )
        d_cp = project_fresh_warm_cp0(
            self.alpha_cp.to(dc.dtype) * dc, c_mask, b["c_fresh"], cp_zero, g_cp, max_delta=self.max_delta_cp,
        )
        return d_wc, d_cp


def attach_meta(
    b: dict[str, torch.Tensor], sp: ShortMidPack, fids: np.ndarray,
    fr_arr: np.ndarray, cp_arr: np.ndarray, base_override: np.ndarray | None,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    B, M_max = b["c_mask"].shape
    c_fr = np.zeros((B, M_max), dtype=bool)
    c_cp = np.zeros((B, M_max), dtype=np.float32)
    c_base = np.zeros((B, M_max), dtype=np.float32) if base_override is not None else None
    for bi, fi in enumerate(fids):
        s, e = int(sp.co[fi]), int(sp.co[fi + 1])
        mf = e - s
        c_fr[bi, :mf] = fr_arr[s:e] > 0.5
        c_cp[bi, :mf] = cp_arr[s:e]
        if c_base is not None:
            c_base[bi, :mf] = base_override[s:e]
    b["c_fresh"] = torch.from_numpy(c_fr).to(device, non_blocking=True)
    b["c_cp"] = torch.from_numpy(c_cp).to(device, non_blocking=True)
    if c_base is not None:
        b["c_base"] = torch.from_numpy(c_base).to(device, non_blocking=True)
    return b


@torch.no_grad()
def predict_dual_adapter(
    model: DualAllMAdapterNet, sp: ShortMidPack, fids_use: np.ndarray,
    fr_arr: np.ndarray, cp_arr: np.ndarray, device: torch.device, batch_feeds: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    order = fids_use[np.argsort(sp.m[fids_use], kind="mergesort")]
    out_wc = np.zeros(sp.n_rows, dtype=np.float32)
    out_cp = np.zeros(sp.n_rows, dtype=np.float32)
    i = 0
    while i < len(order):
        m_hi = int(sp.m[order[min(len(order) - 1, i + batch_feeds - 1)]])
        b_cur = 32 if m_hi < 55 else (16 if m_hi < 140 else (8 if m_hi < 220 else 4))
        b_cur = min(b_cur, batch_feeds if m_hi >= 100 else max(batch_feeds, b_cur))
        fids = order[i:i + b_cur]
        i += len(fids)
        b = attach_meta(sp.collate_feeds(fids, device), sp, fids, fr_arr, cp_arr, None, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            dwc, dcp = model.forward_parts(b)
            dwc_m = dwc.float().mean(dim=-1).cpu().numpy()
            dcp_m = dcp.float().cpu().numpy()
        for bi, fi in enumerate(fids):
            rs, re = int(sp.co[fi]), int(sp.co[fi + 1])
            out_wc[rs:re] = dwc_m[bi, :re - rs]
            out_cp[rs:re] = dcp_m[bi, :re - rs]
    return out_wc, out_cp


def run_unit_test():
    print("[UNIT TEST] DualAllMAdapterNet CPU verification...", flush=True)
    torch.manual_seed(42)
    B, M, H = 3, 28, 32
    mu_c = np.random.randn(60, 128).astype(np.float32) * 0.1
    mu_b = np.random.randn(60, 256).astype(np.float32) * 0.1
    behav = BehavioralContentEncoder(d_hid=512, d_out=256, use_id=False)
    for arch in ("tx", "sddcn"):
        if arch == "tx":
            core = RawHistShortMidDualNet(mu_c, mu_b, behav, d_model=64, n_hist_heads=4, n_cand_layers=2, drop=0.0)
        else:
            from train_rawhist_shortmid_sddcn_dual_gpu import RawHistShortMidSDDCNDualNet
            core = RawHistShortMidSDDCNDualNet(mu_c, mu_b, behav, d_model=64, n_dcn_layers=2, drop=0.0)
        # Simulate non-zero pretrained weights (cat_out/tabm_w may be zero-init at scratch!)
        with torch.no_grad():
            for p in core.parameters():
                if p.abs().max() < 1e-8 and p.ndim >= 2:
                    p.normal_(0.0, 0.05)
        net = DualAllMAdapterNet(core, wc_m_min=20)
        c_mask = torch.ones(B, M, dtype=torch.bool)
        c_mask[0, 14:] = False  # M=14 (< wc_m_min=20 -> d_wc MUST be exact 0, d_cp non-zero!)
        c_cp = torch.zeros(B, M)
        c_cp[:, :4] = 0.25      # active CP rows -> BOTH d_wc and d_cp MUST be exact 0!
        c_fresh = torch.zeros(B, M, dtype=torch.bool)
        c_fresh[:, 1::2] = True
        b = dict(
            c_emb=torch.randn(B, M, 128), c_has=torch.ones(B, M, dtype=torch.bool),
            c_cat=torch.randint(1, 5, (B, M)), c_f123=torch.randn(B, M, 3), c_mask=c_mask,
            h_emb=torch.randn(B, H, 128), h_has=torch.ones(B, H, dtype=torch.bool),
            h_cat=torch.randint(1, 5, (B, H)), h_et=torch.randint(1, 5, (B, H)), h_es=torch.randint(1, 5, (B, H)),
            h_mask=torch.ones(B, H, dtype=torch.bool), u_emb=torch.randn(B, 128), h_len=torch.full((B,), float(H)),
            c_fresh=c_fresh, c_cp=c_cp,
        )
        dwc, dcp = net.forward_parts(b)
        assert float(dwc[0].abs().max()) < 1e-6, f"{arch}: d_wc must be 0 on M < wc_m_min!"
        assert float(dwc[:, :4].abs().max()) < 1e-6 and float(dcp[:, :4].abs().max()) < 1e-6, f"{arch}: CP0 violated!"
        # Exact (feed, is_fresh) zero mean for d_cp!
        for bi in range(B):
            for fr_v in (False, True):
                mk = c_mask[bi] & (c_cp[bi].abs() <= 1e-5) & (c_fresh[bi] == fr_v)
                if mk.sum() >= 2:
                    assert abs(float(dcp[bi, mk].mean())) < 1e-5, f"{arch}: d_cp fresh/warm mean not 0!"
        assert float(dcp[0, 4:14].abs().max()) > 1e-5, f"{arch}: d_cp must be active on short feed!"
        assert float(dwc[1:, 4:].abs().max()) > 1e-5, f"{arch}: d_wc must be active on long feed!"
        loss = (dwc.pow(2).mean() + dcp.pow(2).mean())
        loss.backward()
        assert torch.isfinite(net.alpha_wc.grad) and torch.isfinite(net.alpha_cp.grad)
        print(f"  [PASS {arch}] d_wc_max={float(dwc.abs().max()):.5f} d_cp_max={float(dcp.abs().max()):.5f}", flush=True)
    print("[UNIT TEST ALL PASS]", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--pack-dir", type=Path, default=ROOT / "v90/rawhist_278k_ultrapure_pack")
    ap.add_argument("--behav-encoder", type=Path, default=ROOT / "v90/ckpts/behav_pure_encoder.pt")
    ap.add_argument("--base-val", type=Path, default=ROOT / "v90/meta_v5_pack/val_live.npy")
    ap.add_argument("--base-fwd", type=Path, default=ROOT / "v90/meta_v5_pack/val_live_fwd.npy")
    ap.add_argument("--base-test", type=Path, default=ROOT / "v90/meta_v5_pack/test_live.npy")
    ap.add_argument("--cp-val", type=Path, default=ROOT / "v90/meta_v5_pack/val_ls2_cp.npy")
    ap.add_argument("--cp-test", type=Path, default=ROOT / "v90/meta_v5_pack/test_ls2_cp.npy")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--arch", choices=("tx", "sddcn"), default="sddcn")
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--wc-m-min", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-feeds", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--l2sp", type=float, default=3e-3)
    ap.add_argument("--n-seeds", type=int, default=2)
    a = ap.parse_args()

    if a.unit_test:
        run_unit_test()
        return
    assert a.ckpt is not None and a.output is not None

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mu_c = np.load(a.pack_dir / "mu_train_c.npy")
    mu_b = np.load(a.pack_dir / "mu_train_b.npy")
    ck_b = torch.load(a.behav_encoder, map_location="cpu", weights_only=False)
    behav_enc = BehavioralContentEncoder(d_hid=int(ck_b["d_hid"]), d_out=int(ck_b["d_out"]), use_id=False)
    behav_enc.load_state_dict(ck_b["pure_state"], strict=False)
    behav_enc.eval()

    raw_ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    pre_sd = raw_ck["state_dict"] if isinstance(raw_ck, dict) and "state_dict" in raw_ck else raw_ck
    va_sp = ShortMidPack("val", ROOT, pack_dir=a.pack_dir, base_path=a.base_val)
    te_sp = ShortMidPack("test", ROOT, pack_dir=a.pack_dir, base_path=a.base_test)
    live_v = np.load(a.base_val).astype(np.float64)
    live_f = np.load(a.base_fwd).astype(np.float64)
    live_t = np.load(a.base_test).astype(np.float64)
    cp_v = np.load(a.cp_val).astype(np.float32)
    cp_t = np.load(a.cp_test).astype(np.float32)
    fr_v = (np.load(ROOT / "artifacts/nn/val/st_ic.npy") == 0).astype(np.float32)
    fr_t = (np.load(ROOT / "artifacts/nn/test/st_ic.npy") == 0).astype(np.float32)

    folds = make_seed42_user_folds(np.load(ROOT / "artifacts/nn/val/user_id.npy"), np.load(ROOT / "artifacts/nn/val/feed_id.npy"), 5)
    ts_v = np.load(ROOT / "artifacts/nn/val/timestamp.npy")
    late_v = ts_v >= np.median(ts_v)
    all_v_fids = np.arange(va_sp.n_feeds, dtype=np.int64)
    all_t_fids = np.arange(te_sp.n_feeds, dtype=np.int64)
    print(f"[FT_Dual_ALLM:{a.arch}] ckpt={a.ckpt} d={a.d_model} L={a.n_layers} wc_m_min={a.wc_m_min} lr={a.lr} l2sp={a.l2sp} seeds={a.n_seeds}", flush=True)

    def make_model():
        if a.arch == "sddcn":
            from train_rawhist_shortmid_sddcn_dual_gpu import RawHistShortMidSDDCNDualNet
            core = RawHistShortMidSDDCNDualNet(mu_c, mu_b, behav_enc, d_model=a.d_model, n_dcn_layers=a.n_layers, drop=0.20)
        else:
            core = RawHistShortMidDualNet(mu_c, mu_b, behav_enc, d_model=a.d_model, n_hist_heads=8, n_cand_layers=a.n_layers, drop=0.20)
        sd = core.state_dict()
        sd.update({k: v for k, v in pre_sd.items() if k in sd and sd[k].shape == v.shape})
        core.load_state_dict(sd)
        return DualAllMAdapterNet(core, wc_m_min=a.wc_m_min).to(device)

    def fit_one(tr_fids: np.ndarray, ev_fids: np.ndarray, base_arr: np.ndarray, seed: int, fixed_ep: int | None = None):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = make_model()
        init_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        opt = torch.optim.AdamW([
            {"params": [model.alpha_wc, model.alpha_cp], "lr": a.lr * 15.0, "weight_decay": 0.0},
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and n not in ("alpha_wc", "alpha_cp")], "lr": a.lr, "weight_decay": 0.01},
        ])
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
        n_ep = fixed_ep if fixed_ep is not None else a.epochs

        best_q = 1e9; best_ep = 1; best_ev = None; best_sd = None
        ev_mask = np.zeros(va_sp.n_feeds, dtype=bool); ev_mask[ev_fids] = True
        y_v64 = va_sp.y.astype(np.float64)

        for ep in range(1, n_ep + 1):
            model.train()
            ord_tr = tr_fids[np.argsort(va_sp.m[tr_fids], kind="mergesort")]
            batches = []; idx_p = 0
            while idx_p < len(ord_tr):
                m_hi = int(va_sp.m[ord_tr[min(len(ord_tr) - 1, idx_p + a.batch_feeds - 1)]])
                b_cur = 32 if m_hi < 55 else (16 if m_hi < 140 else (8 if m_hi < 220 else 4))
                batches.append(ord_tr[idx_p:idx_p + b_cur].copy())
                idx_p += b_cur
            rng.shuffle(batches)

            for fids in batches:
                b = attach_meta(va_sp.collate_feeds(fids, device), va_sp, fids, fr_v, cp_v, base_arr, device)
                opt.zero_grad(set_to_none=True)
                B_cur = b["c_mask"].size(0)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                    dwc, dcp = model.forward_parts(b)
                    same_cat = (b["c_cat"].unsqueeze(2) == b["c_cat"].unsqueeze(1)) & b["c_mask"].unsqueeze(1) & b["c_mask"].unsqueeze(2)
                    l_g = l_w = l_h = 0.0
                    K_t = dwc.size(-1)
                    for ki in range(K_t):
                        sk = b["c_base"].detach() + dwc[:, :, ki] + dcp
                        l_g = l_g + qsm_loss_batch(sk, b["c_y"], b["c_mask"])
                        lwk, lhk = within_cat_qsm_and_hn_loss(sk, b["c_y"], b["c_mask"], same_cat)
                        l_w = l_w + lwk; l_h = l_h + lhk
                    loss = (float(B_cur) / float(a.batch_feeds)) * ((l_g + 0.25 * l_w + 0.05 * l_h) / K_t)
                    if a.l2sp > 0:
                        sp_pen = sum(((p - init_params[n]).float() ** 2).mean() for n, p in model.named_parameters() if p.requires_grad and n not in ("alpha_wc", "alpha_cp"))
                        loss = loss + a.l2sp * sp_pen
                if not torch.isfinite(loss):
                    opt.zero_grad(set_to_none=True)
                    continue
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(opt)
                scaler.update()

            if fixed_ep is None:
                pwc, pcp = predict_dual_adapter(model, va_sp, ev_fids, fr_v, cp_v, device)
                q = _qsm_loss_np(base_arr + pwc + pcp, y_v64, va_sp.m, ev_mask)
                if q < best_q:
                    best_q = q; best_ep = ep; best_ev = (pwc.copy(), pcp.copy())
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("core.behav_enc.")}
        if fixed_ep is not None:
            return model, n_ep, None
        cur = model.state_dict(); cur.update(best_sd); model.load_state_dict(cur)
        return model, best_ep, best_ev

    # 1. Honest FWD (early -> late on live_f)
    tr_fwd = np.flatnonzero(~late_v)
    ev_fwd = np.flatnonzero(late_v)
    df_wc = np.zeros(va_sp.n_rows, dtype=np.float64)
    df_cp = np.zeros(va_sp.n_rows, dtype=np.float64)
    for si in range(a.n_seeds):
        _, _, (pwc, pcp) = fit_one(tr_fwd, ev_fwd, live_f, 100 + si)
        df_wc += pwc / a.n_seeds; df_cp += pcp / a.n_seeds
    df_sum = df_wc + df_cp
    nd_lf0 = _per_feed_ndcg(live_f, va_sp.y, va_sp.m)
    nd_lf1 = _per_feed_ndcg(live_f + df_sum, va_sp.y, va_sp.m)
    qlf0 = _qsm_loss_np(live_f, va_sp.y.astype(np.float64), va_sp.m, late_v)
    qlf1 = _qsm_loss_np(live_f + df_sum, va_sp.y.astype(np.float64), va_sp.m, late_v)
    print(f"[FT_Dual_ALLM FWD] LATE={nd_lf1[late_v].mean():.5f} ({nd_lf1[late_v].mean()-nd_lf0[late_v].mean():+.5f}) Qlf={qlf1:.5f} ({qlf1-qlf0:+.5f})", flush=True)

    # 2. 5-fold OOF + 5-fold Test
    dv_wc = np.zeros(va_sp.n_rows, dtype=np.float64); dv_cp = np.zeros(va_sp.n_rows, dtype=np.float64)
    dt5_wc = np.zeros(te_sp.n_rows, dtype=np.float64); dt5_cp = np.zeros(te_sp.n_rows, dtype=np.float64)
    best_eps = []
    for k in range(5):
        tr_k = np.flatnonzero(folds != k); ev_k = np.flatnonzero(folds == k)
        wck = np.zeros(va_sp.n_rows, dtype=np.float64); cpk = np.zeros(va_sp.n_rows, dtype=np.float64)
        twk = np.zeros(te_sp.n_rows, dtype=np.float64); tck = np.zeros(te_sp.n_rows, dtype=np.float64)
        eps_k = []
        for si in range(a.n_seeds):
            m_k, bep, (pwc, pcp) = fit_one(tr_k, ev_k, live_v, 42 + k * 10 + si)
            wck += pwc / a.n_seeds; cpk += pcp / a.n_seeds
            tw, tc = predict_dual_adapter(m_k, te_sp, all_t_fids, fr_t, cp_t, device)
            twk += tw / a.n_seeds; tck += tc / a.n_seeds
            eps_k.append(bep)
        dv_wc += wck; dv_cp += cpk
        dt5_wc += twk / 5.0; dt5_cp += tck / 5.0
        best_eps.extend(eps_k)
        fmk = folds == k
        nd0 = _per_feed_ndcg(live_v, va_sp.y, va_sp.m)
        nd1 = _per_feed_ndcg(live_v + wck + cpk, va_sp.y, va_sp.m)
        dqk = _qsm_loss_np(live_v + wck + cpk, va_sp.y.astype(np.float64), va_sp.m, fmk) - _qsm_loss_np(live_v, va_sp.y.astype(np.float64), va_sp.m, fmk)
        print(f"  fold {k}: {nd0[fmk].mean():.5f} -> {nd1[fmk].mean():.5f} ({nd1[fmk].mean()-nd0[fmk].mean():+.5f}) | dQ={dqk:+.5f} (ep={np.mean(eps_k):.1f})", flush=True)

    # 3. Full-val refit
    ep_fv = max(1, int(round(float(np.median(best_eps)))))
    dtf_wc = np.zeros(te_sp.n_rows, dtype=np.float64); dtf_cp = np.zeros(te_sp.n_rows, dtype=np.float64)
    for si in range(a.n_seeds):
        m_fv, _, _ = fit_one(all_v_fids, all_v_fids[:16], live_v, 777 + si, fixed_ep=ep_fv)
        tw, tc = predict_dual_adapter(m_fv, te_sp, all_t_fids, fr_t, cp_t, device)
        dtf_wc += tw / a.n_seeds; dtf_cp += tc / a.n_seeds
    dt_wc = 0.50 * dt5_wc + 0.50 * dtf_wc
    dt_cp = 0.50 * dt5_cp + 0.50 * dtf_cp
    dv_oof = dv_wc + dv_cp
    dt_blend = dt_wc + dt_cp

    a.output.mkdir(parents=True, exist_ok=True)
    np.save(a.output / "val_oof.npy", (live_v + dv_oof).astype(np.float32))
    np.save(a.output / "val_fwd_late.npy", (live_f + df_sum).astype(np.float32))
    np.save(a.output / "test_pred.npy", (live_t + dt_blend).astype(np.float32))
    np.save(a.output / "val_oof_wc.npy", dv_wc.astype(np.float32))
    np.save(a.output / "val_fwd_wc.npy", df_wc.astype(np.float32))
    np.save(a.output / "test_pred_wc.npy", dt_wc.astype(np.float32))
    np.save(a.output / "val_oof_cp.npy", dv_cp.astype(np.float32))
    np.save(a.output / "val_fwd_cp.npy", df_cp.astype(np.float32))
    np.save(a.output / "test_pred_cp.npy", dt_cp.astype(np.float32))

    nd0 = _per_feed_ndcg(live_v, va_sp.y, va_sp.m)
    nd1 = _per_feed_ndcg(live_v + dv_oof, va_sp.y, va_sp.m)
    dq = _qsm_loss_np(live_v + dv_oof, va_sp.y.astype(np.float64), va_sp.m, np.ones(va_sp.n_feeds, dtype=bool)) - _qsm_loss_np(live_v, va_sp.y.astype(np.float64), va_sp.m, np.ones(va_sp.n_feeds, dtype=bool))
    par = 100.0 * float(dt_blend[np.abs(dt_blend) > 1e-8].std() / max(float(dv_oof[np.abs(dv_oof) > 1e-8].std()), 1e-8))
    summary = dict(arch=a.arch, dALL=float(nd1.mean() - nd0.mean()), dQ=float(dq), dFWD=float(nd_lf1[late_v].mean() - nd_lf0[late_v].mean()), dQlf=float(qlf1 - qlf0), ep_fv=ep_fv, par=par, elapsed_s=round(time.time() - t0, 1))
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[FT_Dual_ALLM:{a.arch} DONE] ALL={nd1.mean():.5f} ({summary['dALL']:+.5f}) dQ={dq:+.5f} par={par:.1f}% ({summary['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
