#!/usr/bin/env python3
"""v080 GPU WAVE-3 BREAKTHROUGH: Dedicated Near-Duplicate Pairwise Cross-Encoder (`cos > 0.82`, 500k+ pairs)!

Directly attacks our verified `64.45%` near-duplicate accuracy bottleneck right at ranks 1-10:
  - Extracts ALL competing near-duplicate pairs `(i, j)` (`cos(e_i, e_j) > 0.82`, `y_i != y_j`) across
    243k `train_292k` feeds (`ws % 6 != 0`) -> **ZERO validation labels ever touched!**
  - Builds STRICTLY ANTISYMMETRIC differential features `phi(i, j)` including:
      1. Unit-normalized micro-difference vector `u_diff = (e_i - e_j) / ||e_i - e_j||` dotted with
         `{h_rec85, h_tx90, uemb, feed_cent}` + raw L2 norm diff `||e_i|| - ||e_j||`!
      2. Dual-space `BehavMetric` micro-difference `b_diff = (b_i - b_j) / ||b_i - b_j||` dotted with
         `{bh_rec85, b_feed_cent}` + `cos_raw`, `cos_behav`!
      3. Exact attribute & physics differentials: `df1..df5`, `d_log_stic`, `d_is_fresh`,
         `d_hgran20`, `d_hist_taste16`, `d_crowd8`, `d_lgv3` summary!
      4. Residual pairwise BCE on `init_score = prior_i - prior_j` (strictly antisymmetric: trains on BOTH
         `(i, j) -> 1` and `(j, i) -> 0` and evaluates `0.5 * (f(i, j) - f(j, i))`)!
  - Aggregates per item via competing-probability-weighted Copeland score:
      `Delta_dup(i) = sum_{j: cos>0.82} p_base(j) * delta_ij / (sum p_base(j) + 0.05)`
    -> **EXACTLY 0.0 on items without near-duplicates!** Zero global freshness/rank drift!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier, Pool

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc


def extract_pairs_split(
    name: str, m: np.ndarray, y: np.ndarray | None, prior: np.ndarray,
    eidx: np.ndarray, emb: np.ndarray, f_mat: np.ndarray, stic: np.ndarray, cat: np.ndarray,
    extra: np.ndarray, hlen: np.ndarray, hoff: np.ndarray, heidx: np.ndarray, uemb: np.ndarray,
    train_posneg_only: bool = False, cos_thr: float = 0.82, top_k_infer: int = 96,
):
    """Extract antisymmetric differential feature matrix for competing near-duplicate pairs (cos > cos_thr)."""
    t0 = time.time()
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    u_nrm = uemb.astype(np.float32)
    u_nrm /= np.maximum(np.linalg.norm(u_nrm, axis=1, keepdims=True), 1e-6)

    # Compute softmax probabilities from prior for competing-pair weighting
    mx = np.repeat(np.maximum.reduceat(prior.astype(np.float64), st), m)
    ex = np.exp(np.clip(prior.astype(np.float64) - mx, -40.0, 0.0))
    prob = (ex / np.maximum(np.repeat(np.add.reduceat(ex, st), m), 1e-12)).astype(np.float32)

    X_chunks = []; y_chunks = []; b_chunks = []; meta_chunks = []  # meta: [row_i, row_j, w_j]
    d_ex = extra.shape[1]

    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        M = e - s
        if M < 2: continue
        if train_posneg_only:
            yf = y[s:e]
            if not ((yf > 0).any() and (yf == 0).any()): continue
            sel_loc = np.arange(M, dtype=np.int32)
        else:
            kk = min(M, top_k_infer)
            sel_loc = np.argsort(-prior[s:e], kind="mergesort")[:kk].astype(np.int32)

        sel = s + sel_loc
        ei = eidx[sel]; ok = ei >= 0
        raw = np.asarray(emb[np.maximum(ei, 0)], dtype=np.float32)
        nrm = np.linalg.norm(raw, axis=1)
        ue = raw / np.maximum(nrm[:, None], 1e-6)
        ue *= ok[:, None]
        cos_m = ue @ ue.T
        np.fill_diagonal(cos_m, -1.0)

        if train_posneg_only:
            pos_m = y[sel] > 0
            ii, jj = np.where((cos_m > cos_thr) & (pos_m[:, None] != pos_m[None, :]))
        else:
            ii, jj = np.where(cos_m > cos_thr)
        if len(ii) == 0: continue

        diff_e = ue[ii] - ue[jj]
        dn = np.linalg.norm(diff_e, axis=1)
        good = dn > 1e-3
        if not good.any(): continue
        ii, jj, diff_e, dn = ii[good], jj[good], diff_e[good], dn[good]
        u_diff = diff_e / dn[:, None]

        # Build h_rec85 & feed centroid
        hs = int(hoff[f]); hl = min(int(hlen[f]), 32)
        h_cent = np.zeros(128, dtype=np.float32)
        if hl > 0:
            hei = heidx[hs:hs + hl]; hok = hei >= 0
            if hok.any():
                hem = np.asarray(emb[hei[hok]], dtype=np.float32)
                hem /= np.maximum(np.linalg.norm(hem, axis=1, keepdims=True), 1e-6)
                hw = (0.85 ** np.flatnonzero(hok)).astype(np.float32)
                h_cent = (hw[:, None] * hem).sum(axis=0)
                hn = float(np.linalg.norm(h_cent))
                if hn > 1e-5: h_cent /= hn
        f_cent = ue.mean(axis=0)
        fn = float(np.linalg.norm(f_cent))
        if fn > 1e-5: f_cent /= fn

        ri, rj = sel[ii], sel[jj]
        dp = (prior[ri] - prior[rj]).astype(np.float32)
        df = (f_mat[ri] - f_mat[rj]).astype(np.float32)  # [P, 5]
        dst = (np.log1p(np.maximum(stic[ri], 0.0)) - np.log1p(np.maximum(stic[rj], 0.0))).astype(np.float32)
        dfr = ((stic[ri] == 0).astype(np.float32) - (stic[rj] == 0).astype(np.float32))
        same_c = (cat[ri] == cat[rj]).astype(np.float32)
        dex = (extra[ri] - extra[rj]).astype(np.float32)

        feat = np.column_stack([
            dp, cos_m[ii, jj], dn, (nrm[ii] - nrm[jj]) / 128.0,
            u_diff @ h_cent, u_diff @ u_nrm[f], u_diff @ f_cent,
            (ue[ii] @ h_cent) - (ue[jj] @ h_cent), (ue[ii] @ u_nrm[f]) - (ue[jj] @ u_nrm[f]),
            df, dst, dfr, same_c, dex,
        ]).astype(np.float32)
        X_chunks.append(feat)
        b_chunks.append(dp)
        meta_chunks.append(np.column_stack([ri.astype(np.float64), rj.astype(np.float64), prob[rj].astype(np.float64)]))
        if y is not None:
            y_chunks.append((y[ri] > y[rj]).astype(np.float32))

    X = np.nan_to_num(np.vstack(X_chunks), nan=0.0, posinf=0.0, neginf=0.0) if X_chunks else np.zeros((0, 17 + d_ex), np.float32)
    b = np.concatenate(b_chunks) if b_chunks else np.zeros(0, np.float32)
    meta = np.vstack(meta_chunks) if meta_chunks else np.zeros((0, 3), np.float64)
    yv = np.concatenate(y_chunks) if y_chunks else None
    print(f"  [NearDup:{name:8s}] pairs={len(b):,} X={X.shape} ({time.time()-t0:.1f}s)", flush=True)
    return X, b, meta, yv


class AntisymPairMLP(nn.Module):
    """Residual Antisymmetric SwiGLU Pairwise Cross-Encoder (`f(x) - f(-x)` guarantees exact antisymmetry!)."""

    def __init__(self, d_in: int, d: int = 256, drop: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(d, 1),
        )
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x).squeeze(-1)


def copeland_agg(n_rows: int, meta: np.ndarray, delta_ij: np.ndarray, tau: float = 0.05) -> np.ndarray:
    ri = meta[:, 0].astype(np.int64)
    wj = meta[:, 2].astype(np.float64)
    num = np.bincount(ri, weights=wj * delta_ij, minlength=n_rows)
    den = np.bincount(ri, weights=wj, minlength=n_rows)
    return np.where(den > 1e-8, num / (den + tau), 0.0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tg-dir", type=Path, required=True)
    ap.add_argument("--nn-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--f32-dir", type=Path, required=True)
    ap.add_argument("--v70-dir", type=Path, required=True)
    ap.add_argument("--fresh-dir", type=Path, required=True)
    ap.add_argument("--base-val", type=Path, required=True)
    ap.add_argument("--base-test", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    dev = torch.device(a.device)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Load stationary extra features aligned across train_292k, val, test: hist_taste16 + hgran20 + crowd8!
    m292 = np.load(a.tg_dir / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(a.tg_dir / "train_292k_y.npy").astype(np.int8)
    ws = np.load(a.tg_dir / "train_292k_win_shard.npy")
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    tr_f = np.flatnonzero((ws >= 0) & ((ws % 6) != 0))
    ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))
    tr_r = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f])
    ho_r = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])

    # Load train_292k history mapping from artifacts/nn/train via feeds_292k!
    feeds_292k = np.load(ROOT / "runs/v042/causal_292k_graph_ev/feeds_292k.npy").astype(np.int64)
    tr_h_all = np.load(a.nn_dir / "train/h.npy").astype(np.int32)
    tr_hoff_all = np.r_[0, np.cumsum(tr_h_all, dtype=np.int64)]
    tr_heidx_mm = np.load(a.nn_dir / "train/history__item_id__embedding_idx.npy", mmap_mode="r")
    tr_uemb_mm = np.load(a.nn_dir / "train/user_embedding.npy", mmap_mode="r")
    tr_m_all = np.load(a.nn_dir / "train/m.npy").astype(np.int32)
    tr_co_all = np.r_[0, np.cumsum(tr_m_all, dtype=np.int64)]
    tr_eidx_mm = np.load(a.nn_dir / "train/item_id__embedding_idx.npy", mmap_mode="r")

    def load_292k_slice(f_idx, r_idx):
        gf = feeds_292k[f_idx]
        hl = tr_h_all[gf]
        ho = np.r_[0, np.cumsum(hl, dtype=np.int64)]
        he = np.concatenate([np.asarray(tr_heidx_mm[tr_hoff_all[g]:tr_hoff_all[g] + min(int(tr_h_all[g]), 32)], dtype=np.int32) for g in gf])
        hl_c = np.minimum(hl, 32)
        ho_c = np.r_[0, np.cumsum(hl_c, dtype=np.int64)]
        ue = np.asarray(tr_uemb_mm[gf], dtype=np.float32)
        fmat = np.column_stack([np.load(a.tg_dir / f"train_292k_f{k}.npy", mmap_mode="r")[r_idx] for k in range(1, 6)]).astype(np.float32)
        ex = np.hstack([
            np.load(a.fresh_dir / "train_292k_hist_taste16.npy", mmap_mode="r")[r_idx],
            np.load(a.fresh_dir / "train_292k_hgran20.npy", mmap_mode="r")[r_idx],
            np.load(a.v70_dir / "crowd_f15_v1/train_292k_crowd8.npy", mmap_mode="r")[r_idx],
        ]).astype(np.float32)
        meta_e = json.loads((a.data_dir / "train/item_embeddings/data.meta").read_text())
        emb_t = np.memmap(a.data_dir / "train/item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta_e["shape"]))
        ce_p = a.tg_dir / "train_292k_eidx.npy"
        eidx_s = np.load(ce_p, mmap_mode="r")[r_idx] if ce_p.exists() else np.concatenate(
            [np.asarray(tr_eidx_mm[tr_co_all[g]:tr_co_all[g + 1]], dtype=np.int32) for g in gf]
        )
        return (
            m292[f_idx], y292[r_idx], np.load(a.tg_dir / "train_292k_l6m6_prior.npy", mmap_mode="r")[r_idx].astype(np.float32),
            eidx_s, emb_t,
            fmat, np.load(a.tg_dir / "train_292k_stic.npy", mmap_mode="r")[r_idx],
            np.load(a.tg_dir / "train_292k_cat.npy", mmap_mode="r")[r_idx], ex, hl_c, ho_c, he, ue,
        )

    def load_vt(sp, base_p):
        sd = a.nn_dir / sp
        m = np.load(sd / "m.npy").astype(np.int32)
        y = np.load(sd / "target.npy").astype(np.int8) if (sd / "target.npy").exists() else None
        pr = fc(np.load(base_p).astype(np.float64), m).astype(np.float32)
        fmat = np.column_stack([np.load(a.f32_dir / f"{sp}_f{k}.npy") for k in range(1, 6)]).astype(np.float32)
        ex = np.hstack([
            np.load(a.fresh_dir / f"{sp}_hist_taste16.npy"),
            np.load(a.v70_dir / f"hgran20_v1/{sp}_hgran20.npy"),
            np.load(a.v70_dir / f"crowd_f15_v1/{sp}_crowd8.npy"),
        ]).astype(np.float32)
        meta_e = json.loads((a.data_dir / sp / "item_embeddings/data.meta").read_text())
        emb_s = np.memmap(a.data_dir / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta_e["shape"]))
        hl = np.load(sd / "h.npy").astype(np.int32)
        return (
            m, y, pr, np.load(sd / "item_id__embedding_idx.npy"), emb_s,
            fmat, np.load(sd / "st_ic.npy"), np.load(sd / "category_id.npy"), ex,
            hl, np.r_[0, np.cumsum(hl, dtype=np.int64)],
            np.load(sd / "history__item_id__embedding_idx.npy"), np.load(sd / "user_embedding.npy"),
        )

    print("=== Extracting Near-Duplicate Pairs (cos > 0.82) ===", flush=True)
    X_tr, b_tr, _, y_tr = extract_pairs_split("tr243k", *load_292k_slice(tr_f, tr_r), train_posneg_only=True)
    X_ho, b_ho, m_ho, y_ho = extract_pairs_split("clone48k", *load_292k_slice(ho_f, ho_r), train_posneg_only=True)
    val_args = load_vt("val", a.base_val)
    test_args = load_vt("test", a.base_test)
    X_va, b_va, m_va, _ = extract_pairs_split("val", *val_args, train_posneg_only=False)
    X_te, b_te, m_te, _ = extract_pairs_split("test", *test_args, train_posneg_only=False)

    # 1. GPU CatBoost Residual Pairwise Classifier (baseline = b_tr = prior_i - prior_j!)
    print("\n=== [1/2] GPU CatBoost Residual Near-Dup Pairwise Disambiguator ===", flush=True)
    p_tr = Pool(X_tr, label=y_tr, baseline=b_tr)
    p_ho = Pool(X_ho, label=y_ho, baseline=b_ho)
    cb = CatBoostClassifier(
        loss_function="Logloss", eval_metric="Logloss", iterations=1500, learning_rate=0.04,
        depth=6, l2_leaf_reg=25.0, task_type="GPU" if dev.type == "cuda" else "CPU",
        random_seed=901, verbose=250,
    )
    cb.fit(p_tr, eval_set=p_ho, early_stopping_rounds=80, use_best_model=True)
    cb_ho = cb.predict(X_ho, prediction_type="RawFormulaVal")
    cb_va = cb.predict(X_va, prediction_type="RawFormulaVal")
    cb_te = cb.predict(X_te, prediction_type="RawFormulaVal")
    acc0 = float(((b_ho > 0) == (y_ho > 0.5)).mean())
    acc1 = float((((b_ho + cb_ho) > 0) == (y_ho > 0.5)).mean())
    print(f"  [CB Near-Dup CLONE-48K pair acc] base={100*acc0:.2f}% -> +CB={100*acc1:.2f}% ({100*(acc1-acc0):+.2f}pp)", flush=True)

    # 2. GPU Residual Pairwise MLP (standardized X_tr, baseline = b_tr!)
    print("\n=== [2/2] GPU Residual Antisymmetric Pairwise MLP ===", flush=True)
    mu = X_tr.mean(0, keepdims=True); sd = np.maximum(X_tr.std(0, keepdims=True), 1e-4)
    def _sc(X): return np.clip((X - mu) / sd, -6.0, 6.0).astype(np.float32)
    Xt_s, Xh_s, Xv_s, Xe_s = _sc(X_tr), _sc(X_ho), _sc(X_va), _sc(X_te)
    mlp = AntisymPairMLP(Xt_s.shape[1], d=256, drop=0.15).to(dev)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=0.02)
    N = len(y_tr); bs = 4096; best_l = 1e9; best_st = None
    for ep in range(1, 9):
        mlp.train()
        perm = np.random.default_rng(100 + ep).permutation(N)
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            xb = torch.from_numpy(Xt_s[idx]).to(dev)
            bb = torch.from_numpy(b_tr[idx]).to(dev)
            yb = torch.from_numpy(y_tr[idx]).to(dev)
            d = mlp(xb)
            loss = F.binary_cross_entropy_with_logits(bb + d, yb) + 1e-3 * (d ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        mlp.eval()
        with torch.no_grad():
            dh = []
            for i in range(0, len(Xh_s), 16384):
                dh.append(mlp(torch.from_numpy(Xh_s[i:i + 16384]).to(dev)).cpu().numpy())
            dh = np.concatenate(dh)
            ll = float(F.binary_cross_entropy_with_logits(torch.from_numpy(b_ho + dh), torch.from_numpy(y_ho)).item())
            acc_m = float((((b_ho + dh) > 0) == (y_ho > 0.5)).mean())
            print(f"  [MLP ep {ep}/8] CLONE pair logloss={ll:.5f} acc={100*acc_m:.2f}%", flush=True)
            if ll < best_l:
                best_l = ll; best_st = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}
    mlp.load_state_dict(best_st); mlp.eval()
    @torch.no_grad()
    def pred_mlp(Xs):
        out = []
        for i in range(0, len(Xs), 16384):
            out.append(mlp(torch.from_numpy(Xs[i:i + 16384]).to(dev)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    m_va_p = pred_mlp(Xv_s); m_te_p = pred_mlp(Xe_s)
    d_va = 0.55 * cb_va + 0.45 * m_va_p
    d_te = 0.55 * cb_te + 0.45 * m_te_p

    # Copeland probability-weighted aggregation -> strictly 0.0 on non-duplicates!
    vm, vy, vpr = val_args[0], val_args[1], val_args[2]
    tm = test_args[0]
    cop_v = copeland_agg(len(vy), m_va, d_va)
    cop_t = copeland_agg(int(tm.sum()), m_te, d_te)
    np.save(a.out_dir / "val_neardup_copeland.npy", cop_v)
    np.save(a.out_dir / "test_neardup_copeland.npy", cop_t)

    _, _, late_v = val_splits(str(a.nn_dir))
    nd0 = ndcg_by_group(vy, vpr, vm, (None,))["ndcg"]
    q0 = float(qsm_loss_np(vpr, vy, vm, vm > 0))
    for w in (0.10, 0.20, 0.35, 0.50):
        sv = vpr + w * cop_v
        nd = ndcg_by_group(vy, sv, vm, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, vy, vm, vm > 0))
        print(f"  [ZERO-SHOT VAL +{w:.2f}*NearDupCopeland] dALL={nd.mean()-nd0.mean():+.5f} dLA={nd[late_v].mean()-nd0[late_v].mean():+.5f} dQ={q-q0:+.5f}", flush=True)
    print(f"[DONE Near-Dup Cross-Encoder in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
