#!/usr/bin/env python3
"""v080 STAGE-3 ENGINE: `Tree Sniper v5` (4-Family Context-Gated Smooth-QSM Top-K Meta-GBDT w/ ALL v080 FreshPack + Found-v2 + Behav-256 + Forensic CP Lag!).

Upgrades over v060 `Tree Sniper v4`:
  1. Full v080 70+ model Panel (`NextItem-v2.5-RoPE-512`, `FT_reg_GOLD6/7`, `800k GPU GBDTs`, `S1_TREES_KD420`, `CP_LG_v18/v19`, `TransGraph v2.3`)
  2. ALL verified v080 FreshPack v1-v7 signals (`live_ctr_v7`, `repost_sem20`, `hist_taste16`, `seen_train2`, `dup_micro4`,
     plus strictly within-(feed, is_fresh)-centered `emb_drift14`, `freshpack_v2_20`, `edrift_v3_10`, `bdrift10`, `tr2cur_f_drift6`, `g16_v3_delta`!)
  3. Brand-new `Foundation-584M-v2 (6L d=512, 0.35741)` + `BehavMetric-256 (0.35405)`!
  4. 6 verified forensic CP lag physics features (`dt<=600s` lag flag, `df5_clean_gt600`, `bayes_cp_credit`, etc.)!
  5. Explicit 12-col non-z-scored feed-level context (`H`, `H==0`, `H<=15`, `M`, `fresh_frac`, `has_fut_frac`, `cp_top1`, `panel_disagree`, etc.)!
  6. 4 Orthogonal Exact-QSM Tree Families (`lgb_qsm5`, `lgb_et_qsm5`, `xgb_qsm5`, `cb_qsm5`) strictly early-stopped on smooth val_QSM + strict FWD audit!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import paired
from tools.v080.build_v080_stage2_anchors import feed_fresh_z
from tools.v080.gpu.train_cplg_v18_gbdt_gpu import augment_lgv3_forensic54

SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
FRESH = OUT80 / "freshpack"
GPU = OUT80 / "gpu_outputs"


def open_emb(split: str) -> np.ndarray:
    d = ROOT / "data/competition" / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def make_exact_fold42(uid: np.ndarray, fid: np.ndarray, n_folds: int = 5) -> np.ndarray:
    cl = np.where(uid > 0, uid, -1 - fid)
    uniq = np.unique(cl)
    rng = np.random.default_rng(42)
    perm = rng.permutation(uniq)
    c2f = {int(c): int(i % n_folds) for i, c in enumerate(perm)}
    return np.array([c2f[int(c)] for c in cl], dtype=np.int32)


def build_table_v5(
    split: str,
    base_s: np.ndarray,
    panel_x: np.ndarray,
    cp_s: np.ndarray,
    has_fut: np.ndarray,
    K: int = 64,
):
    t0 = time.time()
    sd = ROOT / "artifacts/nn" / split
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.float32)
    fr = (np.load(sd / "st_ic.npy") == 0)
    cat = np.load(sd / "category_id.npy").astype(np.int32)
    ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    y = np.load(sd / "target.npy").astype(np.float32) if (sd / "target.npy").exists() else None
    emb = open_emb(split)
    f5 = np.column_stack([np.load(f"/data/avito_v042/f32/{split}_f{k}.npy").astype(np.float32) for k in (1, 2, 3, 4, 5)])
    N = len(base_s)

    # 1. Core proven v060 + v070 + v080 packs
    pack_raw = [
        ("v080_panel", panel_x.astype(np.float32)),
        ("behav_v1", np.load(SCRATCH / f"outputs/behav_metric/{split}_behav12.npy").astype(np.float32)[:, [6, 7, 8]]),
        ("behav_ind", np.load(SCRATCH / f"v060_feats_fp16/{split}_behav_ind.npy").astype(np.float32)),
        ("found_v1", np.load(SCRATCH / f"outputs/foundation_rope_584m/{split}_found12.npy").astype(np.float32)[:, [0, 1, 4, 6, 8]]),
        ("pos_coec8", np.load(SCRATCH / f"v060_feats_fp16/{split}_pos_coec10.npy").astype(np.float32)[:, [0, 1, 2, 3, 4, 5, 6, 9]]),
        ("ind_ex10", np.load(SCRATCH / f"v060_feats_fp16/{split}_ind_ex10.npy").astype(np.float32)),
        ("slatephys11", np.load(SCRATCH / f"v060_feats_fp16/{split}_slatephys11.npy").astype(np.float32)),
        ("fdecomp6", np.load(SCRATCH / f"v060_feats_fp16/{split}_fdecomp6.npy").astype(np.float32)),
        ("markov4", np.load(SCRATCH / f"v060_feats_fp16/{split}_markov4.npy").astype(np.float32)),
        ("ui_ind6", np.load(SCRATCH / f"v060_feats_fp16/{split}_ui_ind6.npy").astype(np.float32)),
        ("sem_markov", np.load(SCRATCH / f"v060_feats_fp16/{split}_sem_markov.npy").astype(np.float32)),
        ("ctx21", np.load(f"/data/avito_v045/hivaze_feats/{split}/ctx21_f32.npy").astype(np.float32)),
        ("covis3", np.load(f"/data/avito_v045/hivaze_feats/{split}/covis3_f32.npy").astype(np.float32)),
        ("gsvd64", np.load(ROOT / f"runs/v042/graph_svd64/{split}_graph_svd64.npy").astype(np.float32)),
        ("new7", np.load(SCRATCH / f"r7_v060_feats/{split}_v060_40c.npy").astype(np.float32)[:, 33:40]),
        ("cath6", np.load(SCRATCH / f"v060_feats_fp16/{split}_cat_horizon6.npy").astype(np.float32)),
        ("crowd7", np.load(ASSETS / f"crowd_f15_v1/{split}_crowd8.npy").astype(np.float32)[:, :7]),
        ("hgran8", np.load(ASSETS / f"hgran20_v1/{split}_hgran20.npy").astype(np.float32)[:, [0, 1, 3, 6, 8, 11, 15, 19]]),
        # Brand-new v080 FreshPack v1-v7 non-drift packs
        ("repost7", np.load(FRESH / f"{split}_repost_sem20.npy").astype(np.float32)[:, [5, 8, 11, 13, 16, 17, 19]]),
        # Strictly purge drifted hist_taste16[8..11]!
        ("hist_taste8", np.load(FRESH / f"{split}_hist_taste16.npy").astype(np.float32)[:, [0, 1, 2, 3, 7, 13, 14, 15]]),
        ("dup_micro4", np.load(FRESH / f"{split}_dup_micro4.npy").astype(np.float32)),
        ("live_ctr_v7", feed_fresh_z(np.load(FRESH / f"{split}_live_ctr_v7.npy").astype(np.float32), m, fr)),
    ]
    h583_p = FRESH / f"{split}_hist583m_stats8.npy"
    if h583_p.exists():
        pack_raw.append(("hist583m_stats8", feed_fresh_z(np.load(h583_p).astype(np.float32), m, fr)))
    eb_p = FRESH / f"{split}_scrollmle_itemeb8.npy"
    if eb_p.exists():
        pack_raw.append(("scrollmle_itemeb7", feed_fresh_z(np.load(eb_p).astype(np.float32)[:, [0, 1, 2, 4, 5, 6, 7]], m, fr)))
    kr_p = FRESH / f"{split}_scrollmle_krig14.npy"
    if kr_p.exists():
        pack_raw.append(("scrollmle_krig4", feed_fresh_z(np.load(kr_p).astype(np.float32)[:, [5, 10, 11, 13]], m, fr)))
    ue_p = FRESH / f"{split}_scrollmle_usereb6.npy"
    if ue_p.exists():
        pack_raw.append(("scrollmle_usereb4", feed_fresh_z(np.load(ue_p).astype(np.float32)[:, :4], m, fr)))
    tg2_p = OUT80 / f"transgraph_v2/{split}_lgv4_64.npy"
    if tg2_p.exists():
        lg64 = np.load(tg2_p).astype(np.float32)
        pack_raw.append(("tgv2_new17", feed_fresh_z(lg64[:, [41] + list(range(48, 64))], m, fr)))
    cp23_d = OUT80 / "colab_outputs/cplg_v23_round2_tgv2"
    cp23_cols = [np.load(cp23_d / f"{split}_v18_{k}_qsm.npy").astype(np.float32)[:, None] for k in ("lgb", "xgb", "cb") if (cp23_d / f"{split}_v18_{k}_qsm.npy").exists()]
    if cp23_cols:
        pack_raw.append(("cplg_v23_r2", np.hstack(cp23_cols)))
    m6_zs_p = OUT80 / f"colab_outputs/meta_v6_pre292k_mt24_solo/{split}_zeroshot.npy"
    if m6_zs_p.exists():
        pack_raw.append(("meta_v6_zeroshot", feed_fresh_z(np.load(m6_zs_p).astype(np.float32), m, fr)))
    # Brand-new GPU Foundation-584M-v2 (6L d=512) & BehavMetric-256
    f2p = GPU / f"foundation_v2_512/{split}_found12.npy"
    if f2p.exists():
        pack_raw.append(("found_v2_512", np.load(f2p).astype(np.float32)[:, [0, 1, 2, 3, 4, 6, 8, 9]]))
    b2p = GPU / f"behav_metric_256/{split}_behav12.npy"
    if b2p.exists():
        pack_raw.append(("behav_v2_256", feed_fresh_z(np.load(b2p).astype(np.float32)[:, [1, 2, 6, 7, 8, 9]], m, fr)))

    # 6 verified forensic CP lag features (dt<=600s, df5_clean_gt600, bayes_cp_credit) + key lgv3 cols
    lgv3_p = ASSETS / f"transgraph_v1/{split}_lgv3_48.npy"
    seq_p = ASSETS / f"transgraph_v1/{split}_seq_active.npz"
    if lgv3_p.exists() and seq_p.exists():
        lg54 = augment_lgv3_forensic54(np.load(lgv3_p), seq_p, N)
        pack_raw.append(("lgv3_forensic", lg54[:, [1, 2, 3, 5, 6, 12, 13, 21, 22, 23, 48, 49, 50, 51, 52, 53]]))

    # Strictly within-(feed, is_fresh)-centered drift & g16_v3_delta packs (prevents warm/cold dfr bias!)
    g16_d = np.clip(np.load(ASSETS / f"g16_v3_clean/{split}_g16.npy").astype(np.float32) - np.load(f"/data/avito_v042/global16/{split}_g16.npy").astype(np.float32), -5.0, 5.0)
    xp_d = np.clip(np.load(ASSETS / f"g16_v3_clean/{split}_xp_imp_c50_ref.npy").astype(np.float32) - np.load(f"/data/avito_v049_cpu/hfeat/{split}/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None]
    drift_raw = np.hstack([
        g16_d, xp_d,
        np.load(FRESH / f"{split}_emb_drift14.npy").astype(np.float32)[:, [1, 2, 3, 4, 5, 6, 7, 10, 12]],
        np.load(FRESH / f"{split}_freshpack_v2_20.npy").astype(np.float32)[:, [8, 9, 10, 11, 13, 19]],
        np.load(FRESH / f"{split}_edrift_v3_10.npy").astype(np.float32)[:, [2, 3, 4, 5, 6, 7]],
        np.load(FRESH / f"{split}_bdrift10.npy").astype(np.float32)[:, [0, 2, 3, 5, 7]],
        np.load(FRESH / f"{split}_tr2cur_f_drift6.npy").astype(np.float32)[:, [1, 2, 3]],
    ])
    pack_raw.append(("fresh_centered_drift", feed_fresh_z(drift_raw, m, fr)))

    parts = []
    for _, arr in pack_raw:
        if arr.ndim == 1:
            arr = arr[:, None]
        parts.append(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))
    extra_x = np.hstack(parts).astype(np.float32)

    # Panel z-normalized for clean disagreement stats
    pn_sd = np.maximum(panel_x.std(axis=0, keepdims=True), 1e-4)
    pn_z = (panel_x / pn_sd).astype(np.float32)

    d_fctx = 10
    d_tot = 24 + extra_x.shape[1] + d_fctx
    n_feeds = len(m)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    groups = np.minimum(m, K).astype(np.int32)
    total_rows = int(groups.sum())
    X = np.empty((total_rows, d_tot), dtype=np.float32)
    row_idx = np.empty(total_rows, dtype=np.int64)
    base_top = np.empty(total_rows, dtype=np.float32)
    y_top = np.empty(total_rows, dtype=np.float32) if y is not None else None
    qid_top = np.empty(total_rows, dtype=np.int32)

    pos = 0
    for f in range(n_feeds):
        s, e = int(co[f]), int(co[f + 1])
        M = e - s
        kk = int(groups[f])
        bf = base_s[s:e]
        ord_f = np.argsort(-bf, kind="mergesort")
        sel = s + ord_f[:kk]
        bs = base_s[sel].astype(np.float32)

        row_idx[pos:pos + kk] = sel
        base_top[pos:pos + kk] = bs
        qid_top[pos:pos + kk] = f
        if y is not None:
            y_top[pos:pos + kk] = y[sel]

        eif = ei[sel]
        has_e = eif >= 0
        em = np.asarray(emb[np.maximum(eif, 0)], dtype=np.float32)
        em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
        em *= has_e[:, None].astype(np.float32)
        cos_m = em @ em.T
        cats = cat[sel]
        same_c = cats[:, None] == cats[None, :]

        upper = np.triu(np.ones((kk, kk), dtype=bool), k=1).T
        cos_hi = np.where(upper, cos_m, -2.0)
        rk = np.arange(kk, dtype=np.float32)
        max_hi_cos = np.where(rk > 0, np.maximum(cos_hi.max(axis=1), 0.0), 0.0)
        cnt_hi85 = np.where(upper & (cos_m > 0.85), 1.0, 0.0).sum(axis=1)
        cos_hi_sc = np.where(upper & same_c, cos_m, -2.0)
        max_hi_sc = np.where(rk > 0, np.maximum(cos_hi_sc.max(axis=1), 0.0), 0.0)

        cos_ns = cos_m.copy(); np.fill_diagonal(cos_ns, -2.0)
        mean_cos_t5 = np.maximum(cos_ns[:, :min(5, kk)], -1.0).mean(axis=1)
        max_cos_t3 = np.maximum(cos_ns[:, :min(3, kk)].max(axis=1), 0.0)

        b_mean = float(bs.mean()); b_std = max(0.1, float(bs.std()))
        p_sm = np.exp(bs - bs[0]); p_sm /= p_sm.sum()
        ent = float(-(p_sm * np.log(np.maximum(p_sm, 1e-9))).sum())
        gap_top2 = bs - (bs[1] if kk > 1 else bs[0])
        t12_gap = float(bs[0] - (bs[1] if kk > 1 else bs[0]))

        rk_in_cat = np.zeros(kk, dtype=np.float32)
        gap_best_cat = np.zeros(kk, dtype=np.float32)
        uniq_c, inv_c, cnt_c = np.unique(cats, return_inverse=True, return_counts=True)
        psum_c = np.bincount(inv_c, weights=p_sm, minlength=len(uniq_c))
        seen_c: dict[int, tuple[int, float]] = {}
        for i in range(kk):
            c = int(cats[i])
            if c not in seen_c:
                seen_c[c] = (0, float(bs[i]))
            else:
                cp_i, bb = seen_c[c]; cp_i += 1; seen_c[c] = (cp_i, bb)
                rk_in_cat[i] = float(cp_i); gap_best_cat[i] = float(bs[i] - bb)

        f5s = f5[sel]
        f5n = np.clip((f5s - f5s.mean(0, keepdims=True)) / np.maximum(f5s.std(0, keepdims=True), 1e-4), -5.0, 5.0)

        blk = X[pos:pos + kk]
        blk[:, 0] = (bs - b_mean) / b_std
        blk[:, 1] = bs - bs[0]
        blk[:, 2] = gap_top2
        blk[:, 3] = p_sm
        blk[:, 4] = rk / float(K)
        blk[:, 5] = np.log1p(rk)
        blk[:, 6] = max_hi_cos
        blk[:, 7] = cnt_hi85
        blk[:, 8] = max_hi_sc
        blk[:, 9] = mean_cos_t5
        blk[:, 10] = max_cos_t3
        blk[:, 11] = rk_in_cat
        blk[:, 12] = gap_best_cat
        blk[:, 13] = psum_c[inv_c].astype(np.float32)
        blk[:, 14] = cnt_c[inv_c].astype(np.float32) / float(kk)
        blk[:, 15] = (cats == cats[0]).astype(np.float32)
        blk[:, 16] = np.log1p(float(M))
        blk[:, 17] = ent
        blk[:, 18] = t12_gap
        blk[:, 19:24] = f5n

        ex = extra_x[sel]
        end_ex = 24 + extra_x.shape[1]
        blk[:, 24:end_ex] = np.clip((ex - ex.mean(0, keepdims=True)) / np.maximum(ex.std(0, keepdims=True), 1e-4), -5.0, 5.0)

        # Explicit 10-col non-z-scored feed-level context (strictly freshness-neutral -> zero dfr drift!)
        hf = float(h[f])
        p_top = pn_z[sel[:min(10, kk)]]
        dis_top1 = float(p_top[0].std())
        dis_mean = float(p_top.std(axis=1).mean())
        cp_f = cp_s[s:e]
        fctx = np.array([
            np.log1p(hf),
            1.0 if hf == 0.0 else 0.0,
            1.0 if (1.0 <= hf <= 15.0) else 0.0,
            np.log1p(float(M)),
            float(has_fut[s:e].mean()),
            float(cp_f.std()),
            dis_top1,
            dis_mean,
            float(f5s[0, 4] - f5s[:min(10, kk), 4].mean()),
            float((~has_e).mean()),
        ], dtype=np.float32)
        blk[:, end_ex:] = fctx
        pos += kk

    print(f"[build_sniper5:{split} K={K}] rows={total_rows:,} cols={d_tot} ({time.time()-t0:.1f}s)", flush=True)
    return {"X": X, "row_idx": row_idx, "base": base_top, "y": y_top, "qid": qid_top, "groups": groups, "m": m}


def slice_feeds(tbl: dict, fids: np.ndarray):
    g = tbl["groups"]
    co = np.r_[0, np.cumsum(g, dtype=np.int64)]
    rows = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in fids])
    gf = g[fids]
    n_f = len(fids)
    qid = np.repeat(np.arange(n_f, dtype=np.int32), gf)
    co_s = np.r_[0, np.cumsum(gf, dtype=np.int64)]
    y_sub = tbl["y"][rows]
    pos_sum = np.bincount(qid, weights=y_sub.astype(np.float64), minlength=n_f)
    has_pos = pos_sum > 0.0
    yp = np.zeros(len(rows), dtype=np.float64)
    hp_row = has_pos[qid]
    yp[hp_row] = y_sub[hp_row].astype(np.float64) / pos_sum[qid[hp_row]]
    return {
        "X": tbl["X"][rows], "base": tbl["base"][rows], "y": y_sub, "yp": yp,
        "row_idx": tbl["row_idx"][rows], "groups": gf, "qid": qid, "co": co_s,
        "has_pos_row": hp_row, "n_pos": float(has_pos.sum()),
    }


def vec_qsm_obj(preds: np.ndarray, tr: dict):
    qid = tr["qid"]; starts = tr["co"][:-1]
    p64 = preds.astype(np.float64)
    gmax = np.maximum.reduceat(p64, starts)
    ex = np.exp(p64 - gmax[qid])
    prob = ex / np.add.reduceat(ex, starts)[qid]
    hp = tr["has_pos_row"]
    return np.where(hp, prob - tr["yp"], 0.0), np.where(hp, np.maximum(prob * (1.0 - prob), 1e-4), 1e-6)


def vec_qsm_loss(preds: np.ndarray, ev: dict) -> float:
    qid = ev["qid"]; starts = ev["co"][:-1]
    p64 = preds.astype(np.float64)
    gmax = np.maximum.reduceat(p64, starts)
    diff = p64 - gmax[qid]
    lse = np.log(np.add.reduceat(np.exp(diff), starts))
    hp = ev["has_pos_row"]
    return -float((ev["yp"][hp] * (diff[hp] - lse[qid[hp]])).sum()) / max(ev["n_pos"], 1.0)


def scatter_pred(base_full: np.ndarray, row_idx: np.ndarray, pred_top: np.ndarray, clip_delta: float = 1.6) -> np.ndarray:
    out = base_full.copy()
    delta = np.clip(pred_top.astype(np.float32) - base_full[row_idx], -clip_delta, clip_delta)
    out[row_idx] = base_full[row_idx] + delta
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--base-val", type=Path, required=True)
    ap.add_argument("--base-test", type=Path, required=True)
    ap.add_argument("--panel-val", type=Path, required=True)
    ap.add_argument("--panel-test", type=Path, required=True)
    ap.add_argument("--cp-val", type=Path, required=True)
    ap.add_argument("--cp-test", type=Path, required=True)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--n-jobs", type=int, default=26)
    ap.add_argument("--with-lambda", action="store_true", help="Add 5th orthogonal family: direct Top-20 LambdaRank early-stopped on smooth val_QSM")
    ap.add_argument("--fullval-test", action="store_true", help="Blend 50/50 5-fold CV test pred with 100%-val full refit at CV mean_iter")
    a = ap.parse_args()

    t0 = time.time()
    out_dir = OUT80 / f"tree_sniper_v5_{a.tag}_k{a.topk}"
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    _, _, late_v = val_splits(str(ROOT / "artifacts/nn"))
    uid_v = np.load(ROOT / "artifacts/nn/val/user_id.npy")
    fid_v = np.load(ROOT / "artifacts/nn/val/feed_id.npy")
    h_v = np.load(ROOT / "artifacts/nn/val/h.npy").astype(np.int32)
    h15_v = (h_v >= 1) & (h_v <= 15)
    folds = make_exact_fold42(uid_v, fid_v, 5)

    bv = fc(np.load(a.base_val).astype(np.float64), m_v).astype(np.float32)
    bt = fc(np.load(a.base_test).astype(np.float64), m_t).astype(np.float32)
    pv_x = np.load(a.panel_val).astype(np.float32)
    pt_x = np.load(a.panel_test).astype(np.float32)
    cp_v = np.load(a.cp_val).astype(np.float32)
    cp_t = np.load(a.cp_test).astype(np.float32)

    vtbl = build_table_v5("val", bv, pv_x, cp_v, (A["has_v"] > 0.5), K=a.topk)
    ttbl = build_table_v5("test", bt, pt_x, cp_t, (A["has_t"] > 0.5), K=a.topk)

    nd_b = ndcg_by_group(y_v, bv, m_v, (None,))["ndcg"]
    q_b = float(qsm_loss_np(bv, y_v, m_v, m_v > 0))
    ql_b = float(qsm_loss_np(bv, y_v, m_v, late_v))
    h1_b = hit_at_1(y_v, bv, m_v, m_v > 0)
    print(f"[BASE {a.tag} K={a.topk}] ALL={nd_b.mean():.5f} LATE={nd_b[late_v].mean():.5f} H15={nd_b[h15_v].mean():.5f} Q={q_b:.5f} Ql={ql_b:.5f} H1={h1_b:.5f}", flush=True)

    def audit(tag, pv, pt, fwd=None):
        nd = ndcg_by_group(y_v, pv, m_v, (None,))["ndcg"]
        da, se = paired(nd - nd_b, cluster=cl)
        dl, sel = paired(nd[late_v] - nd_b[late_v], cluster=cl[late_v])
        dh15 = nd[h15_v].mean() - nd_b[h15_v].mean()
        q = float(qsm_loss_np(pv, y_v, m_v, m_v > 0))
        ql = float(qsm_loss_np(pv, y_v, m_v, late_v))
        h1 = hit_at_1(y_v, pv, m_v, m_v > 0)
        fl = audit_top1_flips_pub(pt, bt, m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        par = 100.0 * float((pt - bt).std() / max(float((pv - bv).std()), 1e-8))
        fs = ""
        if fwd is not None:
            ndf = ndcg_by_group(y_v, fwd, m_v, (None,))["ndcg"]
            fs = f" | FWD={ndf[late_v].mean()-nd_b[late_v].mean():+.5f}(dQlf={qsm_loss_np(fwd,y_v,m_v,late_v)-ql_b:+.5f})"
        print(
            f"  {tag:20s} | dALL={da:+.5f}±{se:.5f} dLA={dl:+.5f}±{sel:.5f} dH15={dh15:+.5f} "
            f"| dQ={q-q_b:+.5f} dQl={ql-ql_b:+.5f} dH1={h1-h1_b:+.5f} | par={par:.1f}% "
            f"| df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}%{fs}",
            flush=True,
        )

    tr_fwd = slice_feeds(vtbl, np.where(~late_v)[0])
    ev_fwd = slice_feeds(vtbl, np.where(late_v)[0])
    fold_sl = [(slice_feeds(vtbl, np.where(folds != f)[0]), slice_feeds(vtbl, np.where(folds == f)[0])) for f in range(5)]

    fams = [("lgb_qsm5", 3), ("lgb_et_qsm5", 3), ("xgb_qsm5", 2), ("cb_qsm5", 2)]
    if a.with_lambda:
        fams.append(("lgb_lam20", 3))
    res_oof, res_test, res_fwd = {}, {}, {}
    for fam, n_s in fams:
        tf = time.time()
        fwd_acc = np.zeros_like(bv, dtype=np.float64)
        oof_acc = np.zeros_like(bv, dtype=np.float64)
        test_acc = np.zeros_like(bt, dtype=np.float64)
        bis = []

        def run_one(tr, ev, seed, fixed_iters: int | None = None):
            if fam in ("lgb_qsm5", "lgb_et_qsm5", "lgb_lam20"):
                dtr = lgb.Dataset(tr["X"], label=tr["y"], group=tr["groups"], init_score=tr["base"], free_raw_data=False)
                params = {
                    "boosting_type": "gbdt", "learning_rate": 0.025 if fam != "lgb_lam20" else 0.020,
                    "num_leaves": 31 if fam == "lgb_et_qsm5" else 23, "max_depth": 5,
                    "extra_trees": (fam == "lgb_et_qsm5"),
                    "min_child_samples": 260, "min_sum_hessian_in_leaf": 2.5, "reg_lambda": 55.0, "reg_alpha": 2.5,
                    "colsample_bytree": 0.28, "subsample": 0.75, "subsample_freq": 1,
                    "n_jobs": a.n_jobs, "seed": seed, "verbose": -1,
                }
                if fam == "lgb_lam20":
                    params.update({"objective": "lambdarank", "lambdarank_truncation_level": 20, "lambdarank_norm": True, "label_gain": [0, 1], "metric": "None"})
                else:
                    params["objective"] = lambda p, _d: vec_qsm_obj(p, tr)
                if fixed_iters is not None:
                    bst = lgb.train(params, dtr, num_boost_round=fixed_iters)
                    return None, ttbl["base"] + bst.predict(ttbl["X"]).astype(np.float32), fixed_iters
                dev = lgb.Dataset(ev["X"], label=ev["y"], group=ev["groups"], init_score=ev["base"], reference=dtr, free_raw_data=False)
                bst = lgb.train(
                    params, dtr, num_boost_round=650, valid_sets=[dev],
                    feval=lambda p, _d: ("val_qsm", vec_qsm_loss(p, ev), False),
                    callbacks=[lgb.early_stopping(50, verbose=False)],
                )
                bi = max(1, bst.best_iteration)
                return ev["base"] + bst.predict(ev["X"], num_iteration=bi).astype(np.float32), ttbl["base"] + bst.predict(ttbl["X"], num_iteration=bi).astype(np.float32), bi
            elif fam == "xgb_qsm5":
                dtr = xgb.DMatrix(tr["X"], label=tr["y"]); dtr.set_base_margin(tr["base"])
                dte = xgb.DMatrix(ttbl["X"]); dte.set_base_margin(ttbl["base"])
                params = {
                    "tree_method": "hist", "learning_rate": 0.025, "max_depth": 4, "min_child_weight": 3.5,
                    "reg_lambda": 55.0, "reg_alpha": 2.5, "colsample_bytree": 0.28, "subsample": 0.75,
                    "nthread": a.n_jobs, "seed": seed, "disable_default_eval_metric": 1,
                }
                if fixed_iters is not None:
                    bst = xgb.train(params, dtr, num_boost_round=fixed_iters, obj=lambda p, _d: vec_qsm_obj(p, tr))
                    return None, bst.predict(dte).astype(np.float32), fixed_iters
                dev = xgb.DMatrix(ev["X"], label=ev["y"]); dev.set_base_margin(ev["base"])
                bst = xgb.train(
                    params, dtr, num_boost_round=650, obj=lambda p, _d: vec_qsm_obj(p, tr),
                    custom_metric=lambda p, _d: ("val_qsm", vec_qsm_loss(p, ev)),
                    evals=[(dev, "ev")], early_stopping_rounds=50, verbose_eval=False,
                )
                bi = int(bst.best_iteration) + 1
                return bst.predict(dev, iteration_range=(0, bi)).astype(np.float32), bst.predict(dte, iteration_range=(0, bi)).astype(np.float32), bi
            else:
                p_tr = Pool(tr["X"], label=tr["y"], group_id=tr["qid"], baseline=tr["base"])
                p_te = Pool(ttbl["X"], group_id=ttbl["qid"], baseline=ttbl["base"])
                if fixed_iters is not None:
                    cb = CatBoostRanker(
                        loss_function="QuerySoftMax", iterations=fixed_iters, learning_rate=0.035, depth=5, l2_leaf_reg=60.0,
                        rsm=0.30, subsample=0.75, random_seed=seed, thread_count=a.n_jobs, verbose=False,
                    )
                    cb.fit(p_tr, verbose=False)
                    return None, cb.predict(p_te).astype(np.float32), fixed_iters
                p_ev = Pool(ev["X"], label=ev["y"], group_id=ev["qid"], baseline=ev["base"])
                cb = CatBoostRanker(
                    loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
                    iterations=750, learning_rate=0.035, depth=5, l2_leaf_reg=60.0,
                    rsm=0.30, subsample=0.75, random_seed=seed, thread_count=a.n_jobs, verbose=False,
                )
                cb.fit(p_tr, eval_set=p_ev, early_stopping_rounds=60, verbose=False)
                bi = int(cb.get_best_iteration()) + 1
                return cb.predict(p_ev).astype(np.float32), cb.predict(p_te).astype(np.float32), bi

        for sd_i in range(n_s):
            pf, _, _ = run_one(tr_fwd, ev_fwd, 401 + 37 * sd_i)
            fwd_acc += scatter_pred(bv, ev_fwd["row_idx"], pf).astype(np.float64) / n_s
            oof_s = bv.copy()
            for fold in range(5):
                tr_d, ev_d = fold_sl[fold]
                pe, pt, bi = run_one(tr_d, ev_d, 142 + 19 * fold + 97 * sd_i)
                bis.append(bi)
                oof_s = scatter_pred(oof_s, ev_d["row_idx"], pe)
                test_acc += scatter_pred(bt, ttbl["row_idx"], pt).astype(np.float64) / (5.0 * n_s)
            oof_acc += oof_s.astype(np.float64) / n_s

        if a.fullval_test:
            full_iters = max(10, int(round(np.mean(bis) * 1.05)))
            full_d = slice_feeds(vtbl, np.arange(len(m_v)))
            fv_acc = np.zeros_like(bt, dtype=np.float64)
            for sd_i in range(n_s):
                _, pt_f, _ = run_one(full_d, None, 901 + 43 * sd_i, fixed_iters=full_iters)
                fv_acc += scatter_pred(bt, ttbl["row_idx"], pt_f).astype(np.float64) / n_s
            np.save(out_dir / f"{fam}_test_fullval_pred.npy", fv_acc.astype(np.float32))
            test_acc = 0.50 * test_acc + 0.50 * fv_acc

        oof_f = oof_acc.astype(np.float32); test_f = test_acc.astype(np.float32); fwd_f = fwd_acc.astype(np.float32)
        np.save(out_dir / f"{fam}_val_oof.npy", oof_f)
        np.save(out_dir / f"{fam}_val_fwd_late.npy", fwd_f)
        np.save(out_dir / f"{fam}_test_pred.npy", test_f)
        res_oof[fam] = oof_f; res_test[fam] = test_f; res_fwd[fam] = fwd_f
        print(f"\n[{fam}] done in {time.time()-tf:.1f}s | seeds={n_s} mean_iter={np.mean(bis):.0f} dstd={(oof_f-bv).std():.4f}", flush=True)
        audit(fam, oof_f, test_f, fwd_f)

    if a.with_lambda:
        w_fams = [("lgb_qsm5", 0.22), ("lgb_et_qsm5", 0.22), ("xgb_qsm5", 0.20), ("cb_qsm5", 0.20), ("lgb_lam20", 0.16)]
    else:
        w_fams = [("lgb_qsm5", 0.25), ("lgb_et_qsm5", 0.25), ("xgb_qsm5", 0.25), ("cb_qsm5", 0.25)]
    ens_v = bv + sum(w * (res_oof[f] - bv) for f, w in w_fams)
    ens_t = bt + sum(w * (res_test[f] - bt) for f, w in w_fams)
    ens_f = bv + sum(w * (res_fwd[f] - bv) for f, w in w_fams)
    np.save(out_dir / "tree_qsm5_ens_val_oof.npy", ens_v.astype(np.float32))
    np.save(out_dir / "tree_qsm5_ens_val_fwd_late.npy", ens_f.astype(np.float32))
    np.save(out_dir / "tree_qsm5_ens_test_pred.npy", ens_t.astype(np.float32))
    print(f"\n=== 4-FAMILY SMOOTH-QSM TREE SNIPER V5 (K={a.topk}) ENSEMBLE ===", flush=True)
    audit(f"TREE_V5_K{a.topk}_ENS", ens_v, ens_t, ens_f)
    print(f"[ALL DONE] {time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
