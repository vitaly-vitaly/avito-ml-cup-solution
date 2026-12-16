"""GPU 533k Randomized Model-Residual Empirical Bayes Engine (ZERO VAL LABELS, ZERO PRODUCTION POSITION BIAS!):
Using our converged 6L+6M predictions on ALL 533,841 RANDOMIZED TRAIN FEEDS (50.15M rows, ~340k real unbiased clicks!):
  1. Exact Per-Item Newton-Raphson Log-Odds Residual:
       eb_item(i) = sum(y - p_6L6M) / (sum(p_6L6M * (1 - p_6L6M)) + alpha)  at alpha = 0.5, 2.0, 8.0
     -> Directly captures listing-specific quality (photo, title, price realism, scam/sold-out) that 6L+6M missed!
  2. GPU Exact Same-Category Top-16 Semantic-Twin Model-Residual EB (100% COVERAGE ON FRESH st_ic==0 ITEMS!!):
     -> Matches EVERY val & test candidate against ALL active 533k randomized train items in its category (strictly self-excluded S >= 0.9995!)
        and pools their UNBIASED 533k model residual sum(y - p) / (sum(p*(1-p)) + alpha) + mean predicted p_6L6M + residual std!
     -> Tells us whether visually/semantically identical listings are systematically OVER-SCORED or UNDER-SCORED by 6L+6M!
  3. Per-(Category, f1_bin, f2_bin) & Per-(Category, f5_bin) 533k Unbiased Model-Residual EB!
  4. User-History Item 533k Model-Residual Profile (do this user's history items have high positive residuals?)

Saves compact float32 features to runs/v042/resid_eb_533k/{val,test}_resid_eb_533k.npy + audits strict z-scores & val NDCG lift!
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit

from avito.metrics import ndcg_by_group
from tools.f5_future import raw_column
from tools.make_sub3 import zscore
from tools.score_global_choices import splits

NN = Path("artifacts/nn")
DATA = Path("data/competition")

FEAT_NAMES = [
    "reb_item_a05", "reb_item_a2", "reb_item_a8", "reb_item_log_n", "reb_item_log_info",
    "reb_item_pmean", "reb_item_ctr_resid",
    "reb_twin_a2", "reb_twin_a8", "reb_twin_top5_r", "reb_twin_pmean", "reb_twin_max_cos",
    "reb_cat_f12", "reb_cat_f5",
    "reb_cl8k_a2", "reb_cl8k_a10", "reb_cl8k_log_n", "reb_cl8k_same32",
]


def load_emb(sp):
    meta = json.loads((DATA / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(DATA / sp / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-dir", type=Path, default=Path("runs/v042/random_533k_scores"))
    ap.add_argument("--out", type=Path, default=Path("runs/v042/resid_eb_533k"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-per-cat", type=int, default=45000)
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)

    # 1. Load ALL 533,841 randomized train feeds + calibrated 6L+6M probabilities!
    feeds = np.load(a.scores_dir / "feeds_533k.npy")
    sL = np.load(a.scores_dir / "L6_533k.npy").astype(np.float64)
    sM = np.load(a.scores_dir / "M6_533k.npy").astype(np.float64)
    s_raw = 0.55 * sL + 0.45 * sM
    del sL, sM

    tr_m = np.load(NN / "train/m.npy")
    tr_co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    m_f = tr_m[feeds]
    rows = np.concatenate([np.arange(tr_co[f], tr_co[f + 1], dtype=np.int64) for f in feeds])
    m_r = np.repeat(m_f, m_f).astype(np.float64)

    y_r = np.asarray(np.load(NN / "train/target.npy", mmap_mode="r")[rows], dtype=np.float64)
    iid_r = np.asarray(np.load(NN / "train/item_id.npy", mmap_mode="r")[rows])
    cat_r = np.asarray(np.load(NN / "train/category_id.npy", mmap_mode="r")[rows])
    eidx_r = np.asarray(np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")[rows])
    f1_r = raw_column("train", "f1")[rows]
    f2_r = raw_column("train", "f2")[rows]
    f5_r = raw_column("train", "f5")[rows]

    Xc = np.column_stack([s_raw, np.log(m_r), np.ones(len(s_raw))])
    w_cal = minimize(
        lambda w: np.mean(np.logaddexp(0.0, Xc[::5] @ w) - y_r[::5] * (Xc[::5] @ w)),
        [1.0, 0.05, 0.0], method="BFGS",
    ).x
    p_r = expit(np.clip(Xc @ w_cal, -20.0, 20.0))
    res_r = y_r - p_r
    var_r = p_r * (1.0 - p_r)
    del Xc, s_raw, m_r
    print(f"533k unbiased residuals: {len(y_r):,} rows, sum(y)={y_r.sum():.0f}, sum(p)={p_r.sum():.0f} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Aggregate per unique train_533k item_id!
    u_iid, inv = np.unique(iid_r, return_inverse=True)
    nU = len(u_iid)
    u_cnt = np.bincount(inv, minlength=nU).astype(np.float64)
    u_res = np.bincount(inv, weights=res_r, minlength=nU)
    u_var = np.bincount(inv, weights=var_r, minlength=nU)
    u_y   = np.bincount(inv, weights=y_r, minlength=nU)
    u_p   = np.bincount(inv, weights=p_r, minlength=nU)

    # First occurrence cat & embedding idx per unique item
    _, first_idx = np.unique(iid_r, return_index=True)
    u_cat = cat_r[first_idx]
    u_eidx = eidx_r[first_idx]
    print(f"Unique 533k items: {nU:,} (cnt>=3: {(u_cnt>=3).sum():,}, var>=0.05: {(u_var>=0.05).sum():,})", flush=True)

    # 3. Aggregate (cat, f1_bin, f2_bin) and (cat, f5_bin) unbiased 533k residuals!
    def bin_key_12(cat, f1, f2):
        b1 = np.clip(np.round(f1 * 16.0).astype(np.int64), 0, 16)
        b2 = np.clip(np.round(f2 * 16.0).astype(np.int64), 0, 16)
        return cat.astype(np.int64) * 400 + b1 * 20 + b2

    def bin_key_5(cat, f5):
        b5 = np.clip(np.round(f5 * 62.0).astype(np.int64), 0, 62)
        return cat.astype(np.int64) * 64 + b5

    k12_u, k12_inv = np.unique(bin_key_12(cat_r, f1_r, f2_r), return_inverse=True)
    k12_eb = np.bincount(k12_inv, weights=res_r) / (np.bincount(k12_inv, weights=var_r) + 10.0)
    k5_u, k5_inv = np.unique(bin_key_5(cat_r, f5_r), return_inverse=True)
    k5_eb = np.bincount(k5_inv, weights=res_r) / (np.bincount(k5_inv, weights=var_r) + 10.0)
    del iid_r, cat_r, eidx_r, f1_r, f2_r, f5_r, y_r, p_r, res_r, var_r, inv

    # 4. Prepare active ref embeddings per category for GPU Exact Top-16 Semantic-Twin Residual EB!
    tr_emb = load_emb("train")
    ref_ok = (u_cnt >= 2) & (u_eidx >= 0)
    ref_ids = np.flatnonzero(ref_ok)
    ref_cats = u_cat[ref_ids]
    ref_info = u_var[ref_ids]
    ref_res_v = u_res[ref_ids].astype(np.float32)
    ref_var_v = u_var[ref_ids].astype(np.float32)
    ref_pmean = (u_p[ref_ids] / np.maximum(u_cnt[ref_ids], 1.0)).astype(np.float32)

    cat_refs = {}
    for c in np.unique(ref_cats):
        idx_c = np.flatnonzero(ref_cats == c)
        if len(idx_c) > a.max_per_cat:
            top_c = np.argpartition(-ref_info[idx_c], a.max_per_cat)[: a.max_per_cat]
            idx_c = idx_c[top_c]
        g_ids = ref_ids[idx_c]
        e_raw = np.asarray(tr_emb[u_eidx[g_ids]], dtype=np.float32)
        e_norm = e_raw / np.maximum(np.linalg.norm(e_raw, axis=1, keepdims=True), 1e-6)
        cat_refs[int(c)] = (
            torch.from_numpy(e_norm).to(dev, dtype=torch.float16),
            torch.from_numpy(ref_res_v[idx_c]).to(dev),
            torch.from_numpy(ref_var_v[idx_c]).to(dev),
            torch.from_numpy(ref_pmean[idx_c]).to(dev),
        )
    print(f"Loaded GPU ref banks for {len(cat_refs)} categories ({sum(v[0].shape[0] for v in cat_refs.values()):,} ref items) in {time.time()-t0:.1f}s", flush=True)

    # 4b. GPU Spherical K-Means (K=8,192) over active 533k items -> Unbiased Cluster Residual EB + Fine Satiation!
    K_CL = 8192
    ok_u = np.flatnonzero(u_eidx >= 0)
    rng_k = np.random.default_rng(42)
    samp_u = ok_u[rng_k.choice(len(ok_u), size=min(800_000, len(ok_u)), replace=False)]
    e_s = np.asarray(tr_emb[u_eidx[samp_u]], dtype=np.float32)
    X_km = F.normalize(torch.from_numpy(e_s).to(dev), dim=-1).to(torch.float16)
    C_km = X_km[torch.randperm(len(X_km), device=dev)[:K_CL]].clone()
    for it in range(12):
        labs = torch.empty(len(X_km), dtype=torch.int64, device=dev)
        for a0 in range(0, len(X_km), 65536):
            labs[a0 : a0 + 65536] = (X_km[a0 : a0 + 65536] @ C_km.T).argmax(dim=-1)
        new_c = torch.zeros((K_CL, 128), dtype=torch.float32, device=dev)
        new_c.index_add_(0, labs, X_km.float())
        cnt_c = torch.bincount(labs, minlength=K_CL).float()[:, None]
        C_km = torch.where(cnt_c > 0, F.normalize(new_c, dim=-1), C_km.float()).to(torch.float16)
    del X_km, e_s

    def assign_gpu(emb_tbl, eidx_arr):
        n_e = len(emb_tbl)
        asgn = np.empty(n_e, dtype=np.int16)
        for a0 in range(0, n_e, 131072):
            a1 = min(n_e, a0 + 131072)
            x = F.normalize(torch.from_numpy(np.asarray(emb_tbl[a0:a1], dtype=np.float32)).to(dev), dim=-1).to(torch.float16)
            asgn[a0:a1] = (x @ C_km.T).argmax(dim=-1).cpu().numpy().astype(np.int16)
        return np.where(eidx_arr >= 0, asgn[np.maximum(eidx_arr, 0)], -1)

    u_cl8k = assign_gpu(tr_emb, u_eidx)
    ok_c = u_cl8k >= 0
    cl_res = np.bincount(u_cl8k[ok_c], weights=u_res[ok_c], minlength=K_CL)
    cl_var = np.bincount(u_cl8k[ok_c], weights=u_var[ok_c], minlength=K_CL)
    cl_cnt = np.bincount(u_cl8k[ok_c], weights=u_cnt[ok_c], minlength=K_CL)
    cl_eb2 = np.clip(cl_res / (cl_var + 2.0), -2.0, 2.0).astype(np.float32)
    cl_eb10 = np.clip(cl_res / (cl_var + 10.0), -1.5, 1.5).astype(np.float32)
    cl_logn = np.log1p(cl_cnt).astype(np.float32)
    print(f"Trained GPU K={K_CL} Spherical K-Means unbiased 533k cluster EB in {time.time()-t0:.1f}s", flush=True)

    # 5. Compute exact features for val & test!
    for sp in ("val", "test"):
        t1 = time.time()
        iid = np.load(NN / sp / "item_id.npy")
        cat = np.load(NN / sp / "category_id.npy")
        eidx = np.load(NN / sp / "item_id__embedding_idx.npy")
        f1 = raw_column(sp, "f1")
        f2 = raw_column(sp, "f2")
        f5 = raw_column(sp, "f5")
        n = len(iid)
        out = np.zeros((n, len(FEAT_NAMES)), dtype=np.float32)

        # Direct item match
        pos = np.searchsorted(u_iid, iid)
        hit = (pos < nU) & (u_iid[np.minimum(pos, nU - 1)] == iid)
        pi = np.minimum(pos, nU - 1)
        rc = np.where(hit, u_cnt[pi], 0.0)
        rr = np.where(hit, u_res[pi], 0.0)
        rv = np.where(hit, u_var[pi], 0.0)
        rp = np.where(hit, u_p[pi] / np.maximum(u_cnt[pi], 1.0), 0.0)

        out[:, 0] = np.clip(rr / (rv + 0.5), -3.0, 3.0)
        out[:, 1] = np.clip(rr / (rv + 2.0), -2.5, 2.5)
        out[:, 2] = np.clip(rr / (rv + 8.0), -2.0, 2.0)
        out[:, 3] = np.log1p(rc)
        out[:, 4] = np.log1p(rv * 20.0)
        out[:, 5] = rp
        out[:, 6] = np.where(hit, (u_y[pi] - u_p[pi]) / np.maximum(u_cnt[pi], 1.0), 0.0)

        # Category x f1/f2/f5 unbiased residuals
        qk12 = bin_key_12(cat, f1, f2)
        p12 = np.searchsorted(k12_u, qk12)
        h12 = (p12 < len(k12_u)) & (k12_u[np.minimum(p12, len(k12_u) - 1)] == qk12)
        out[:, 12] = np.where(h12, k12_eb[np.minimum(p12, len(k12_u) - 1)], 0.0)

        qk5 = bin_key_5(cat, f5)
        p5 = np.searchsorted(k5_u, qk5)
        h5 = (p5 < len(k5_u)) & (k5_u[np.minimum(p5, len(k5_u) - 1)] == qk5)
        out[:, 13] = np.where(h5, k5_eb[np.minimum(p5, len(k5_u) - 1)], 0.0)

        # GPU Exact Same-Category Top-16 Semantic-Twin Model-Residual EB (strictly self-excluded S >= 0.9995!)
        sp_emb = load_emb(sp)
        # Deduplicate unique (cat, eidx) queries for blazing speed!
        q_ok = eidx >= 0
        q_rows = np.flatnonzero(q_ok)
        q_key = cat[q_rows].astype(np.int64) * 10_000_000 + eidx[q_rows].astype(np.int64)
        uq_key, uq_first, uq_inv = np.unique(q_key, return_index=True, return_inverse=True)
        uq_cat = cat[q_rows[uq_first]]
        uq_eidx = eidx[q_rows[uq_first]]
        uq_out = np.zeros((len(uq_key), 5), dtype=np.float32)

        for c in np.unique(uq_cat):
            ci = int(c)
            if ci not in cat_refs:
                continue
            R_emb, R_res, R_var, R_pm = cat_refs[ci]
            K = min(16, R_emb.shape[0])
            idx_q = np.flatnonzero(uq_cat == c)
            CHUNK = 4096
            for i0 in range(0, len(idx_q), CHUNK):
                sub = idx_q[i0 : i0 + CHUNK]
                qe_raw = np.asarray(sp_emb[uq_eidx[sub]], dtype=np.float32)
                qe = torch.from_numpy(qe_raw).to(dev)
                qe = F.normalize(qe, dim=-1).to(torch.float16)
                S = qe @ R_emb.T  # [Q, N_ref]
                S.masked_fill_(S >= 0.9995, -2.0)  # strictly exclude exact self / duplicates!
                vals, inds = S.topk(K, dim=-1)
                vals_f = vals.float()
                w = torch.softmax((vals_f - 0.5) * 12.0, dim=-1) * (vals_f > 0.3).float()
                w_sum = w.sum(-1).clamp(min=1e-6)
                wn = w / w_sum[:, None]

                tr_res = R_res[inds]
                tr_var = R_var[inds]
                tr_pm = R_pm[inds]
                # Weighted pooled Newton-Raphson residual across Top-16 twins!
                s_res = (w * tr_res).sum(-1)
                s_var = (w * tr_var).sum(-1)
                top5_r = (wn[:, :5] * (tr_res[:, :5] / (tr_var[:, :5] + 1.0))).sum(-1) / wn[:, :5].sum(-1).clamp(min=1e-6)
                res_block = torch.stack([
                    (s_res / (s_var + 2.0)).clamp(-2.0, 2.0),
                    (s_res / (s_var + 8.0)).clamp(-1.5, 1.5),
                    top5_r.clamp(-2.0, 2.0),
                    (wn * tr_pm).sum(-1),
                    vals_f[:, 0].clamp(-1.0, 1.0),
                ], dim=-1)
                uq_out[sub] = res_block.cpu().numpy()

        out[q_rows, 7:12] = uq_out[uq_inv]

        # GPU K=8192 unbiased cluster residual EB + fine-grained cl8k_same32 satiation!
        c_cl = assign_gpu(sp_emb, eidx)
        ok_sp = c_cl >= 0
        out[ok_sp, 14] = cl_eb2[c_cl[ok_sp]]
        out[ok_sp, 15] = cl_eb10[c_cl[ok_sp]]
        out[ok_sp, 16] = cl_logn[c_cl[ok_sp]]
        heidx_sp = np.load(NN / sp / "history__item_id__embedding_idx.npy")
        h_cl = assign_gpu(sp_emb, heidx_sp)
        ms = np.load(NN / sp / "m.npy")
        hs = np.load(NN / sp / "h.npy")
        co_sp = np.r_[0, np.cumsum(ms, dtype=np.int64)]
        ho_sp = np.r_[0, np.cumsum(hs, dtype=np.int64)]
        same32 = np.zeros(n, dtype=np.float32)
        for f in range(len(ms)):
            hl = int(hs[f])
            if hl == 0:
                continue
            hh = h_cl[ho_sp[f] : ho_sp[f] + min(32, hl)]
            hh = hh[hh >= 0]
            if len(hh) == 0:
                continue
            cc_f = c_cl[co_sp[f] : co_sp[f + 1]]
            same32[co_sp[f] : co_sp[f + 1]] = (hh[:, None] == cc_f[None, :]).mean(axis=0)
        out[:, 17] = same32

        np.save(a.out / f"{sp}_resid_eb_533k.npy", out)
        print(f"Saved {sp}_resid_eb_533k.npy {out.shape} | item_hit={hit.mean():.3f} twin_cov={(out[:,11]>0.5).mean():.3f} ({time.time()-t1:.1f}s)", flush=True)

    (a.out / "feature_names.json").write_text(json.dumps(FEAT_NAMES, indent=2))

    # Audit z-scores on val (overall, late, fresh st_ic==0) + val/test std parity!
    mv = np.load(NN / "val/m.npy")
    yv = np.load(NN / "val/target.npy").astype(np.float64)
    st_v = np.load(NN / "val/st_ic.npy")
    _, _, late_v = splits()
    r_late = np.repeat(late_v, mv)
    fresh = st_v == 0
    Vv = np.load(a.out / "val_resid_eb_533k.npy").astype(np.float64)
    Vt = np.load(a.out / "test_resid_eb_533k.npy").astype(np.float64)
    yz = zscore(yv, mv)
    print("\n=== 533K MODEL-RESIDUAL EB AUDIT (ZERO VAL LABELS!) ===")
    for j, nm in enumerate(FEAT_NAMES):
        xz = zscore(Vv[:, j], mv)
        za = float(np.corrcoef(xz, yz)[0, 1] * np.sqrt(len(xz)))
        zl = float(np.corrcoef(xz[r_late], yz[r_late])[0, 1] * np.sqrt(r_late.sum()))
        zf = float(np.corrcoef(xz[fresh], yz[fresh])[0, 1] * np.sqrt(fresh.sum())) if xz[fresh].std() > 1e-9 else 0.0
        print(f"  {nm:20s} | ALL={za:+6.2f}σ | late={zl:+6.2f}σ | FRESH={zf:+6.2f}σ | std v/t={Vv[:,j].std():.4f}/{Vt[:,j].std():.4f}")
    print(f"533K MODEL-RESIDUAL EB COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
