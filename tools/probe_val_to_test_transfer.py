"""Rigorous STRICT-FORWARD Audit of Val->Test Knowledge Transfer Signals!
Tests ONLY strictly forward (fit+tune [Days 14-15] -> unseen future late [Day 16]) so ZERO leakage:
  1. Upgraded val->test Empirical Bayes using v042a's better-calibrated prior (including Global+Graph QSM!)
  2. Val->Test Embedding-Space Residual Kernel (for FRESH items never seen in val or train!):
       For every candidate c in late (or test), find top-K nearest items in fit+tune (or val) by 128-dim cosine
       (restricted to same category, cos > 0.72), and compute weighted click residual sum(w * (y - p0)) / (sum(w) + a)!
  3. Val->Test Category-Level Residual Shift (does category CTR shift from train -> val -> test?)
  4. Val->Test Recent-History Augmentation (adding fit+tune's unlabeled histories -> late, or val's 2.5M histories -> test!):
       - fresh-item other-user history count in prior 48h!
       - exact item-item co-history with prior 48h histories!
  5. Test-Val Embedding Drift (||emb_test - emb_val||_2 for items in both val & test — check coverage!).
"""

import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

from avito.metrics import ndcg_by_group
from tools.make_sub3 import zscore
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn")
DATA = Path("data/competition")


def load_emb(sp):
    import json
    meta = json.loads((DATA / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(DATA / sp / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))


def main():
    t0 = time.time()
    V = np.load("runs/v041/val.npz")
    y_v, m_v = V["y"], V["m"]
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)

    # Reconstruct exact v042a score on val (using saved OOF from make_sub_v042a? Let's load v037 base + check!)
    s37 = V["s"] + 0.95 * V["b1"] + 1e3 * V["hits"] - 3.0 * V["neg"]
    qsm = np.load("runs/v042/global_qsm_v2/oof_all_qsm_r500.npy")
    s_base = s37 + qsm
    nd_b = ndcg_by_group(y_v, s_base, m_v, (None,))["ndcg"]
    print(f"Base (v037+QSM) late={nd_b[late_v].mean():.6f} llong={nd_b[llong_v].mean():.6f}", flush=True)

    # Calibrate p0 strictly on fit+tune!
    r_ft = np.repeat(fit_v | tune_v, m_v)
    r_lt = np.repeat(late_v, m_v)
    from scipy.optimize import minimize
    from tools.make_sub_v037 import raw_ens_stats
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    X_cal = np.column_stack([V["z"] * sd_rv, mu_rv, qsm, np.ones(len(y_v))])
    w_cal = minimize(lambda w: np.mean(np.logaddexp(0, X_cal[r_ft] @ w) - y_v[r_ft] * (X_cal[r_ft] @ w)), [1, 1, 1, 0], method="BFGS").x
    p0 = expit(np.clip(X_cal @ w_cal, -20.0, 20.0))
    print(f"Strict fit+tune cal weights={w_cal.round(4)}, late logloss={np.mean(np.logaddexp(0, X_cal[r_lt]@w_cal)-y_v[r_lt]*(X_cal[r_lt]@w_cal)):.6f}", flush=True)

    # 1. Strict forward EB (fit+tune -> late) comparing old v037 p0 vs upgraded v042a p0!
    iid_v = np.load(NN / "val/item_id.npy")
    agg_ft = pl.DataFrame({"i": iid_v[r_ft], "y": y_v[r_ft].astype(np.float64), "p": p0[r_ft]}).group_by("i").agg([
        pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("epos"),
    ])
    j_lt = pl.DataFrame({"row": np.arange(len(iid_v), dtype=np.int32), "i": iid_v}).join(agg_ft, on="i", how="left").fill_null(0.0).sort("row")
    cnt_ft = j_lt["cnt"].to_numpy()
    pos_ft = j_lt["pos"].to_numpy()
    epos_ft = j_lt["epos"].to_numpy()
    print(f"Exact item overlap fit+tune -> late: {(cnt_ft[r_lt] > 0).mean():.3f}", flush=True)
    for a_eb in (0.15, 0.25, 0.40):
        eb = np.where(cnt_ft > 0, np.log((pos_ft + a_eb) / (epos_ft + a_eb)), 0.0)
        for w_eb in (0.25, 0.35, 0.50):
            nd = ndcg_by_group(y_v, s_base + w_eb * eb, m_v, (None,))["ndcg"]
            print(f"  EB(a={a_eb:.2f}, w={w_eb:.2f}) -> late {nd[late_v].mean()-nd_b[late_v].mean():+.6f} (llong {nd[llong_v].mean()-nd_b[llong_v].mean():+.5f})", flush=True)

    # 2. Embedding-space residual kernel (fit+tune -> late) per category!
    # For each category c, take all unique items in fit+tune with total residual r_i = sum(y - p0), n_i = sum(p0*(1-p0))!
    emb_v = load_emb("val")
    eidx_v = np.load(NN / "val/item_id__embedding_idx.npy")
    cat_v = np.load(NN / "val/category_id.npy")

    # Group fit+tune by (cat, eidx) -> aggregate sum(y - p0) and sum(p0)
    df_ft_e = pl.DataFrame({
        "c": cat_v[r_ft], "e": eidx_v[r_ft],
        "res": (y_v[r_ft] - p0[r_ft]).astype(np.float64),
        "var": (p0[r_ft] * (1.0 - p0[r_ft])).astype(np.float64),
        "pos": y_v[r_ft].astype(np.float64),
        "cnt": np.ones(int(r_ft.sum()), dtype=np.float64),
    }).filter(pl.col("e") >= 0).group_by(["c", "e"]).agg([
        pl.col("res").sum().alias("res"), pl.col("var").sum().alias("var"),
        pl.col("pos").sum().alias("pos"), pl.col("cnt").sum().alias("cnt"),
    ])

    # Compute cosine similarity within each category between late candidates and fit+tune items (vectorized BLAS!)
    ker_res = np.zeros(len(y_v), dtype=np.float32)
    ker_pos_max = np.zeros(len(y_v), dtype=np.float32)
    ker_neg_max = np.zeros(len(y_v), dtype=np.float32)
    lt_rows = np.flatnonzero(r_lt & (eidx_v >= 0))
    lt_cats = cat_v[lt_rows]
    lt_eidx = eidx_v[lt_rows]

    for c_id in np.unique(lt_cats):
        sub_ft = df_ft_e.filter(pl.col("c") == int(c_id))
        if len(sub_ft) == 0:
            continue
        ft_e = sub_ft["e"].to_numpy()
        ft_r = sub_ft["res"].to_numpy().astype(np.float32)
        ft_v = sub_ft["var"].to_numpy().astype(np.float32)
        ft_pos = sub_ft["pos"].to_numpy() > 0
        ft_neg = (~ft_pos) & (sub_ft["cnt"].to_numpy() >= 2)

        E_ft = np.asarray(emb_v[ft_e], dtype=np.float32)
        E_ft /= np.maximum(np.linalg.norm(E_ft, axis=1, keepdims=True), 1e-6)

        m_c = lt_cats == c_id
        q_rows = lt_rows[m_c]
        E_q = np.asarray(emb_v[lt_eidx[m_c]], dtype=np.float32)
        E_q /= np.maximum(np.linalg.norm(E_q, axis=1, keepdims=True), 1e-6)

        # Chunked BLAS matmul!
        for s in range(0, len(q_rows), 4096):
            S = E_q[s : s + 4096] @ E_ft.T  # [B, N_ft]
            # Exclude exact self-item (cos > 0.9999) so we measure PURE embedding-neighbor transfer beyond exact EB!
            S = np.where(S > 0.9995, -1.0, S)
            # Soft kernel weight: exp(14 * (S - 0.80)) for S > 0.72!
            W = np.where(S > 0.72, np.exp(np.clip(14.0 * (S - 0.80), -10.0, 5.0)), 0.0)
            num = W @ ft_r
            den = W @ ft_v + 0.50
            ker_res[q_rows[s : s + 4096]] = num / den
            if ft_pos.any():
                ker_pos_max[q_rows[s : s + 4096]] = S[:, ft_pos].max(axis=1)
            if ft_neg.any():
                ker_neg_max[q_rows[s : s + 4096]] = S[:, ft_neg].max(axis=1)

    # Audit pure embedding-kernel residual on late!
    st = np.r_[0, np.cumsum(m_v)[:-1]]
    ex = np.exp(np.clip(s_base - np.repeat(np.maximum.reduceat(s_base, st), m_v), -30, 0))
    pr = ex / np.repeat(np.add.reduceat(ex, st), m_v)
    ky = np.repeat(np.add.reduceat(y_v, st), m_v)
    resid = y_v - pr * ky
    for nm, arr in [
        ("ker_res", ker_res),
        ("ker_pos_max", ker_pos_max),
        ("ker_pos_m_neg", ker_pos_max - ker_neg_max),
    ]:
        fz = zscore(arr, m_v)
        z_lt = (resid[r_lt] * fz[r_lt]).sum() / np.sqrt(((resid[r_lt] * fz[r_lt]) ** 2).sum() + 1e-12)
        print(f"  [EmbKernel fit+tune->late] {nm:16s}: listwise z={z_lt:+.2f}σ | nz={(arr[r_lt]!=0).mean():.3f}", flush=True)
    for w_k in (0.15, 0.30, 0.50):
        nd = ndcg_by_group(y_v, s_base + w_k * ker_res, m_v, (None,))["ndcg"]
        print(f"  +ker_res w={w_k:.2f} -> late {nd[late_v].mean()-nd_b[late_v].mean():+.6f} (llong {nd[llong_v].mean()-nd_b[llong_v].mean():+.5f})", flush=True)

    # 3. Check val->test exact item overlap & val->test embedding drift!
    iid_t = np.load(NN / "test/item_id.npy")
    eidx_t = np.load(NN / "test/item_id__embedding_idx.npy")
    v_u, v_first = np.unique(iid_v[eidx_v >= 0], return_index=True)
    v_ok_rows = np.flatnonzero(eidx_v >= 0)[v_first]
    pos_vt = np.searchsorted(v_u, iid_t)
    ok_vt = (eidx_t >= 0) & (pos_vt < len(v_u)) & (v_u[np.minimum(pos_vt, len(v_u) - 1)] == iid_t)
    emb_t = load_emb("test")
    ev_m = np.asarray(emb_v[eidx_v[v_ok_rows[pos_vt[ok_vt]]]], dtype=np.float32)
    et_m = np.asarray(emb_t[eidx_t[ok_vt]], dtype=np.float32)
    l2_vt = np.linalg.norm(et_m - ev_m, axis=1)
    print(f"\n[val->test overlap] exact item match={ok_vt.mean():.3f}, emb changed (L2>0)={(l2_vt>0).mean():.3f}, mean L2={l2_vt.mean():.2f}, log1p(L2) mean={np.log1p(l2_vt).mean():.3f}", flush=True)
    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
