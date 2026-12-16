#!/usr/bin/env python3
"""v090 PILLAR-3 BREAKTHROUGH #3: `CP_LG_v26_BehavSemProp`!

Upgrades over verified `CP_LG_v25_CatProp` (VAL ALL=0.40783, dM160=+0.00093 above LIVE!):
  1. Adds 8 ZERO-LAG `BehavMetric-256` WITHIN-FEED SEMANTIC TRANSDUCTIVE EXPLAINING-AWAY FEATURES (`sem_prop8`, strictly 0 in `X_null`!):
       - `sem_peer_has_fut`      : BehavMetric-256 softmax-weighted `has_fut` density of peers (works on 100% COLD / `~has_fut` items!)
       - `sem_peer_bayes_wmean`  : BehavMetric-256 softmax-weighted `bayes_exact_lr` of OTHER items in the feed
       - `bayes_vs_sem_peer`     : `bayes_exact_lr - sem_peer_bayes_wmean` (fine-grained behavioral-twin explaining-away!)
       - `sem_twin_bayes_max`    : max `bayes_exact_lr` among behavioral twins (`cos > 0.72`) in the same feed
       - `bayes_vs_sem_twin_max` : dominance over strongest behavioral twin!
       - `sem_peer_dphi_wmean`   : BehavMetric-256 softmax-weighted `dphi_first_clean` of peers
       - `dphi_vs_sem_peer`      : behavioral-twin impression velocity dominance!
       - `sem_peer_fav_sim`      : behavioral-neighbor weighted future `fav+sim`!
  2. Keeps all 6 `cat_prop6` within-category explaining-away features from `v25` + 2 feed-level 2nd-best rival gap features (`rival_gap2`):
       - `bayes_vs_feed_rival`   : `bayes_exact_lr - max_other_in_feed(bayes_exact_lr)` (positive ONLY for the #1 bayes item in the feed!)
       - `dphi_vs_feed_rival`    : `dphi_first_clean - max_other_in_feed(dphi_first_clean)` (positive ONLY for the #1 velocity item!)
  3. 4 orthogonal tree families (`XGB d7`, `XGB lg63`, `LGB Leafwise`, `LGB ExtraTrees`) with exact 2D `v090` deconfounding,
     balanced `1/IDCG(K) * M^0.15` (lifts BOTH `M<50` AND `M>160`!), and exact Counterfactual Null-Invariance `f(X_full) - f(X_null)`!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "24")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "24")

import argparse
import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.v060.train_collab_item2vec_gpu import BehavioralContentEncoder, open_int8_memmap
from tools.v080.gpu.train_cplg_v23_round2_gpu import build_features_v23, calibrate_prior_temp
from tools.v090.train_cplg_v24_omega_cpu import compute_2d_deconf_292k, exact_idcg_qsm_obj_factory
from tools.v090.train_cplg_v25_catprop_cpu import compute_cat_prop6

OUT80 = ROOT / "scratch/v080"
V070 = ROOT / "scratch/v070_assets"
BEHAV_CKPT = OUT80 / "gpu_outputs/behav_metric_256/behav_pure_encoder.pt"


def load_behav256() -> BehavioralContentEncoder:
    bck = torch.load(BEHAV_CKPT, map_location="cpu", weights_only=False)
    enc = BehavioralContentEncoder(d_hid=int(bck.get("d_hid", 512)), d_out=int(bck.get("d_out", 256)), use_id=False)
    enc.load_state_dict(bck.get("pure_state", bck.get("state", bck)), strict=False)
    enc.eval()
    return enc


def compute_rival_gap2(lgv4_64: np.ndarray, m: np.ndarray, null_transductive: bool = False) -> np.ndarray:
    """Exact leave-one-out max rival gap within each feed for bayes_exact_lr (col 57) & dphi_first_clean (col 52)."""
    N = int(m.sum())
    if null_transductive:
        return np.zeros((N, 2), dtype=np.float32)
    lg = np.nan_to_num(lgv4_64.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    b = lg[:, 57]
    d = lg[:, 52]
    out = np.zeros((N, 2), dtype=np.float32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        if e - s < 2:
            continue
        for j, v in enumerate((b[s:e], d[s:e])):
            i1 = int(np.argmax(v))
            m1 = float(v[i1])
            # 2nd max
            tmp = v.copy()
            tmp[i1] = -1e9
            m2 = float(tmp.max())
            rival = np.full(e - s, m1, dtype=np.float32)
            rival[i1] = m2
            out[s:e, j] = v - rival
    return out


@torch.no_grad()
def compute_sem_prop8(
    enc: BehavioralContentEncoder,
    emb_mm: np.ndarray,
    eidx: np.ndarray,
    cat: np.ndarray,
    lgv4_64: np.ndarray,
    m: np.ndarray,
    cache_path: Path | None = None,
    batch_feeds: int = 128,
) -> np.ndarray:
    """Bucketed torch.bmm BehavMetric-256 within-feed semantic transductive explaining-away (8 cols).
    Peak RAM < 2 GB even on 27.2M train_292k rows!
    """
    if cache_path is not None and cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape == (int(m.sum()), 8):
            print(f"  [sem_prop8] loaded cached {cache_path.name} {arr.shape}", flush=True)
            return arr.astype(np.float32)

    t0 = time.time()
    N = int(m.sum())
    n_feeds = len(m)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    out = np.zeros((N, 8), dtype=np.float32)

    # Sort feeds by size so padded width W is tight (minimum wasted FLOPs!)
    order = np.argsort(m, kind="stable")
    d_out = enc.d_out

    for bi in range(0, n_feeds, batch_feeds):
        fids = order[bi:bi + batch_feeds]
        B = len(fids)
        ms = m[fids]
        W = int(ms.max())
        if W <= 1:
            continue

        # Gather flat row indices for this bucket
        tot_r = int(ms.sum())
        row_flat = np.empty(tot_r, dtype=np.int64)
        b_idx = np.empty(tot_r, dtype=np.int64)
        w_idx = np.empty(tot_r, dtype=np.int64)
        pos = 0
        for i, f in enumerate(fids):
            s, e = int(co[f]), int(co[f + 1])
            L = e - s
            row_flat[pos:pos + L] = np.arange(s, e, dtype=np.int64)
            b_idx[pos:pos + L] = i
            w_idx[pos:pos + L] = np.arange(L, dtype=np.int64)
            pos += L

        ei = np.asarray(eidx[row_flat], dtype=np.int64)
        ca = np.asarray(cat[row_flat], dtype=np.int64)
        ok = ei >= 0

        # Encode valid items in this bucket through BehavMetric-256
        z_flat = torch.zeros((tot_r, d_out), dtype=torch.float32)
        ok_pos = np.flatnonzero(ok)
        if len(ok_pos) > 0:
            em_np = np.asarray(emb_mm[ei[ok_pos]], dtype=np.float32) * (1.0 / 127.0)
            z_ok = enc.encode_pure(torch.from_numpy(em_np), torch.from_numpy(ca[ok_pos]))
            z_flat[torch.from_numpy(ok_pos)] = z_ok

        # Scatter into [B, W, D] and value matrix V [B, W, 4]
        Z = torch.zeros((B, W, d_out), dtype=torch.float32)
        V = torch.zeros((B, W, 4), dtype=torch.float32)
        ok_pad = torch.zeros((B, W), dtype=torch.bool)

        bi_t = torch.from_numpy(b_idx)
        wi_t = torch.from_numpy(w_idx)
        Z[bi_t, wi_t] = z_flat
        ok_pad[bi_t, wi_t] = torch.from_numpy(ok)

        lg_sub = np.nan_to_num(np.asarray(lgv4_64[row_flat], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        v_np = np.column_stack([
            lg_sub[:, 44],                  # 0: has_fut
            lg_sub[:, 57],                  # 1: bayes_exact_lr
            lg_sub[:, 52],                  # 2: dphi_first_clean
            lg_sub[:, 1] + lg_sub[:, 2],    # 3: fav + sim
        ]).astype(np.float32)
        V[bi_t, wi_t] = torch.from_numpy(v_np)

        # Exact BehavMetric-256 pairwise cosine within each feed: [B, W, W]
        S = torch.bmm(Z, Z.transpose(1, 2))
        eye = torch.eye(W, dtype=torch.bool).unsqueeze(0)
        pair_ok = ok_pad.unsqueeze(2) & ok_pad.unsqueeze(1) & (~eye)
        has_peer = pair_ok.any(dim=-1)  # [B, W]

        # Softmax peer attention over all valid behavioral peers (tau = 0.12)
        logits = ((S - 1.0) / 0.12).masked_fill(~pair_ok, -1e4)
        W_att = torch.softmax(logits, dim=-1) * pair_ok.float()  # zero when ~has_peer
        peer_v = torch.bmm(W_att, V)  # [B, W, 4]

        # Behavioral twins (cos > 0.72) max bayes_exact_lr
        twin_m = pair_ok & (S > 0.72)
        has_twin = twin_m.any(dim=-1)
        b_mat = V[:, :, 1].unsqueeze(1).expand(B, W, W)
        twin_bmax = b_mat.masked_fill(~twin_m, -1e4).max(dim=-1).values
        twin_bmax = torch.where(has_twin, twin_bmax, peer_v[:, :, 1])

        res = torch.zeros((B, W, 8), dtype=torch.float32)
        res[:, :, 0] = peer_v[:, :, 0]                      # sem_peer_has_fut
        res[:, :, 1] = peer_v[:, :, 1]                      # sem_peer_bayes_wmean
        res[:, :, 2] = V[:, :, 1] - peer_v[:, :, 1]         # bayes_vs_sem_peer
        res[:, :, 3] = twin_bmax                            # sem_twin_bayes_max
        res[:, :, 4] = V[:, :, 1] - twin_bmax               # bayes_vs_sem_twin_max
        res[:, :, 5] = peer_v[:, :, 2]                      # sem_peer_dphi_wmean
        res[:, :, 6] = V[:, :, 2] - peer_v[:, :, 2]         # dphi_vs_sem_peer
        res[:, :, 7] = peer_v[:, :, 3]                      # sem_peer_fav_sim
        res = res * has_peer.unsqueeze(-1).float()

        out[row_flat] = res[bi_t, wi_t].numpy()
        if (bi // batch_feeds) % 400 == 0 and bi > 0:
            print(f"    [sem_prop8] {bi:,}/{n_feeds:,} feeds ({time.time()-t0:.1f}s)", flush=True)

    print(f"  [sem_prop8] DONE {n_feeds:,} feeds ({N:,} rows) in {time.time()-t0:.1f}s", flush=True)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, out.astype(np.float16))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nn-dir", type=Path, default=ROOT / "artifacts/nn")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/competition")
    ap.add_argument("--f32-dir", type=Path, default=Path("/data/avito_v042/f32"))
    ap.add_argument("--tg1-dir", type=Path, default=V070 / "transgraph_v1")
    ap.add_argument("--tg2-dir", type=Path, default=OUT80 / "transgraph_v2")
    ap.add_argument("--fids-292k", type=Path, default=ROOT / "runs/v042/causal_292k_graph_ev/feeds_292k.npy")
    ap.add_argument("--deconf-npz", type=Path, default=ROOT / "runs/v090/v090_deconf_tables.npz")
    ap.add_argument("--p-rand", type=Path, default=ROOT / "runs/v090/train_p_rand_v2.npy")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/v090/cplg_v26_behavsem")
    ap.add_argument("--m-pow", type=float, default=0.15)
    ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    _, _, late_v = val_splits(str(a.nn_dir))
    enc = load_behav256()

    def load_vt(sp: str):
        sd = a.nn_dir / sp
        m = np.load(sd / "m.npy").astype(np.int32)
        y = np.load(sd / "target.npy").astype(np.int8) if (sd / "target.npy").exists() else None
        pr = np.load(a.tg2_dir / f"{sp}_clean_prior.npy").astype(np.float32)
        lg64 = np.load(a.tg2_dir / f"{sp}_lgv4_64.npy").astype(np.float32)
        f1 = np.load(a.f32_dir / f"{sp}_f1.npy"); f2 = np.load(a.f32_dir / f"{sp}_f2.npy")
        f3 = np.load(a.f32_dir / f"{sp}_f3.npy"); f4 = np.load(a.f32_dir / f"{sp}_f4.npy"); f5 = np.load(a.f32_dir / f"{sp}_f5.npy")
        cat = np.load(sd / "category_id.npy"); stic = np.load(sd / "st_ic.npy")
        eidx = np.load(sd / "item_id__embedding_idx.npy")
        emb_mm = open_int8_memmap(a.data_dir / sp / "item_embeddings")
        sem8 = compute_sem_prop8(enc, emb_mm, eidx, cat, lg64, m, cache_path=a.out / f"{sp}_sem_prop8.npy")
        cat6 = compute_cat_prop6(lg64, m, cat, False)
        rg2 = compute_rival_gap2(lg64, m, False)
        Xf = np.hstack([build_features_v23(lg64, m, pr, f1, f2, f3, f4, f5, cat, stic, False), cat6, sem8, rg2])
        Xn = np.hstack([build_features_v23(lg64, m, pr, f1, f2, f3, f4, f5, cat, stic, True), np.zeros((len(cat), 16), dtype=np.float32)])
        return m, y, pr, Xf, Xn

    vm, vy, vpr, Xv_f, Xv_n = load_vt("val")
    tm, _, tpr, Xt_f, Xt_n = load_vt("test")

    m292 = np.load(a.tg1_dir / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(a.tg1_dir / "train_292k_y.npy").astype(np.int8)
    ws = np.load(a.tg2_dir / "train_292k_win_shard_4d.npy")
    fids292 = np.load(a.fids_292k).astype(np.int64)
    pr292_raw = np.load(a.tg2_dir / "train_292k_clean_prior.npy").astype(np.float32)
    off_292k = compute_2d_deconf_292k(a.nn_dir, a.deconf_npz, a.p_rand, fids292, m292)

    ok_f = ws >= 0
    tr_f = np.flatnonzero(ok_f & ((ws % 6) != 0))
    ho_f = np.flatnonzero(ok_f & ((ws % 6) == 0))
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    tr_sample_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f[:40000]])
    T_opt = calibrate_prior_temp(pr292_raw[tr_sample_rows], y292[tr_sample_rows], m292[tr_f[:40000]], offset=off_292k[tr_sample_rows])
    pr292 = (pr292_raw * T_opt).astype(np.float32)

    lg292 = np.load(a.tg2_dir / "train_292k_lgv4_64.npy", mmap_mode="r")
    cat292 = np.load(a.tg1_dir / "train_292k_cat.npy")
    eidx292 = np.load(a.tg1_dir / "train_292k_eidx_compact.npy")
    emb292 = np.load(a.tg1_dir / "train_292k_emb_compact.npy", mmap_mode="r")
    sem292 = compute_sem_prop8(enc, emb292, eidx292, cat292, lg292, m292, cache_path=a.out / "train_292k_sem_prop8.npy")
    del emb292, eidx292, enc; gc.collect()

    lg292_mem = np.asarray(lg292, dtype=np.float32)
    del lg292
    X292 = np.hstack([
        build_features_v23(
            lg292_mem, m292, pr292,
            np.load(a.tg1_dir / "train_292k_f1.npy"), np.load(a.tg1_dir / "train_292k_f2.npy"),
            np.load(a.tg1_dir / "train_292k_f3.npy"), np.load(a.tg1_dir / "train_292k_f4.npy"),
            np.load(a.tg1_dir / "train_292k_f5.npy"), cat292, np.load(a.tg1_dir / "train_292k_stic.npy"), False,
        ),
        compute_cat_prop6(lg292_mem, m292, cat292, False),
        sem292,
        compute_rival_gap2(lg292_mem, m292, False),
    ])
    del lg292_mem, cat292, sem292; gc.collect()

    def slice_feeds(fids):
        rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in fids])
        return m292[fids], y292[rows], pr292[rows], X292[rows], rows

    tr_m, tr_y, tr_pr, X_tr, tr_rows = slice_feeds(tr_f)
    ho_m, ho_y, ho_pr, X_ho_f, ho_rows = slice_feeds(ho_f)
    X_ho_n = X_ho_f.copy(); X_ho_n[:, 16:] = 0.0
    del X292; gc.collect()

    tr_pr_fit = (tr_pr + off_292k[tr_rows]).astype(np.float32)
    ho_pr_fit = (ho_pr + off_292k[ho_rows]).astype(np.float32)
    print(f"[CP_LG_v26_BehavSemProp] T_opt={T_opt:.4f} X_dim={X_tr.shape[1]} (90 + 6 cat + 8 sem_b256 + 2 rival!) ({time.time()-t0:.1f}s)", flush=True)

    obj_tr = exact_idcg_qsm_obj_factory(tr_m, tr_y, m_pow=a.m_pow)
    def eval_ho_qsm(preds, dmat):
        return "qsm", float(qsm_loss_np(preds.astype(np.float64), ho_y, ho_m, ho_m > 0))
    def eval_lgb(preds, dset):
        return "qsm", float(qsm_loss_np(preds.astype(np.float64), ho_y, ho_m, ho_m > 0)), False

    # 1. XGBoost (d7 + lg63)
    dtr = xgb.QuantileDMatrix(X_tr, label=tr_y.astype(np.float32), max_bin=256); dtr.set_base_margin(tr_pr_fit)
    dho = xgb.QuantileDMatrix(X_ho_f, label=ho_y.astype(np.float32), ref=dtr, max_bin=256); dho.set_base_margin(ho_pr_fit)
    xgb_v = np.zeros(len(vy), dtype=np.float64); xgb_t = np.zeros(len(tpr), dtype=np.float64)
    for nm, p in [
        ("d7", dict(max_depth=7, grow_policy="depthwise", min_child_weight=80.0, subsample=0.80, colsample_bytree=0.70, reg_lambda=28.0, eta=0.04, seed=961)),
        ("lg63", dict(max_depth=0, max_leaves=63, grow_policy="lossguide", min_child_weight=100.0, subsample=0.80, colsample_bytree=0.70, reg_lambda=32.0, eta=0.04, seed=962)),
    ]:
        t1 = time.time()
        bst = xgb.train(dict(tree_method="hist", device="cpu", nthread=a.threads, max_bin=256, disable_default_eval_metric=1, **p),
                        dtr, num_boost_round=1600, obj=obj_tr, custom_metric=eval_ho_qsm, evals=[(dho, "clone")], early_stopping_rounds=70, verbose_eval=200)
        bi = bst.best_iteration + 1
        d_ho = bst.inplace_predict(X_ho_f, iteration_range=(0, bi)) - bst.inplace_predict(X_ho_n, iteration_range=(0, bi))
        d_v = bst.inplace_predict(Xv_f, iteration_range=(0, bi)) - bst.inplace_predict(Xv_n, iteration_range=(0, bi))
        d_t = bst.inplace_predict(Xt_f, iteration_range=(0, bi)) - bst.inplace_predict(Xt_n, iteration_range=(0, bi))
        xgb_v += 0.5 * d_v; xgb_t += 0.5 * d_t
        print(f"  [XGB-v26 {nm:4s} it={bi} {time.time()-t1:.0f}s] CLONE Q={qsm_loss_np(ho_pr_fit+d_ho,ho_y,ho_m,ho_m>0):.5f} | VAL ALL={ndcg_by_group(vy,vpr+d_v,vm,(None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+d_v,vy,vm,vm>0):.5f} Ql={qsm_loss_np(vpr+d_v,vy,vm,late_v):.5f}", flush=True)
    del dtr, dho; gc.collect()
    np.save(a.out / "val_v26_xgb_qsm.npy", xgb_v.astype(np.float32))
    np.save(a.out / "test_v26_xgb_qsm.npy", xgb_t.astype(np.float32))

    # 2. LightGBM Leafwise + LightGBM ExtraTrees!
    ds_tr = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), init_score=tr_pr_fit, free_raw_data=False)
    ds_ho = lgb.Dataset(X_ho_f, label=ho_y.astype(np.float32), init_score=ho_pr_fit, reference=ds_tr, free_raw_data=False)
    out_l = {}
    for nm, extra, nl, sd in [("lgb", False, 63, 963), ("lgb_et", True, 95, 964)]:
        t1 = time.time()
        bst_l = lgb.train(
            dict(objective=obj_tr, learning_rate=0.045, num_leaves=nl, extra_trees=extra, min_child_samples=400,
                 subsample=0.80, subsample_freq=1, colsample_bytree=0.70, reg_lambda=28.0,
                 num_threads=a.threads, seed=sd, verbose=-1),
            ds_tr, num_boost_round=1600, valid_sets=[ds_ho], valid_names=["clone"],
            feval=eval_lgb, callbacks=[lgb.early_stopping(70, verbose=False), lgb.log_evaluation(200)],
        )
        bi = bst_l.best_iteration
        dh = bst_l.predict(X_ho_f, num_iteration=bi) - bst_l.predict(X_ho_n, num_iteration=bi)
        dv = bst_l.predict(Xv_f, num_iteration=bi) - bst_l.predict(Xv_n, num_iteration=bi)
        dt = bst_l.predict(Xt_f, num_iteration=bi) - bst_l.predict(Xt_n, num_iteration=bi)
        np.save(a.out / f"val_v26_{nm}_qsm.npy", dv.astype(np.float32))
        np.save(a.out / f"test_v26_{nm}_qsm.npy", dt.astype(np.float32))
        out_l[nm] = (dv, dt)
        print(f"  [LGB-v26 {nm:6s} it={bi} {time.time()-t1:.0f}s] CLONE Q={qsm_loss_np(ho_pr_fit+dh,ho_y,ho_m,ho_m>0):.5f} | VAL ALL={ndcg_by_group(vy,vpr+dv,vm,(None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+dv,vy,vm,vm>0):.5f} Ql={qsm_loss_np(vpr+dv,vy,vm,late_v):.5f}", flush=True)
    del ds_tr, ds_ho; gc.collect()

    ens_v = 0.35 * xgb_v + 0.35 * out_l["lgb"][0] + 0.30 * out_l["lgb_et"][0]
    ens_t = 0.35 * xgb_t + 0.35 * out_l["lgb"][1] + 0.30 * out_l["lgb_et"][1]
    np.save(a.out / "val_v26_ens_qsm.npy", ens_v.astype(np.float32))
    np.save(a.out / "test_v26_ens_qsm.npy", ens_t.astype(np.float32))
    print(f"\n[DONE CP_LG_v26_BehavSemProp in {(time.time()-t0)/60:.1f}m] VAL ALL={ndcg_by_group(vy,vpr+ens_v,vm,(None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+ens_v,vy,vm,vm>0):.5f} Ql={qsm_loss_np(vpr+ens_v,vy,vm,late_v):.5f}", flush=True)


if __name__ == "__main__":
    main()
