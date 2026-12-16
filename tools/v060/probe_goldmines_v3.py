#!/usr/bin/env python3
"""Deep-Dive Laser Probe on TWO Proven Goldmines Found in v2:
  GOLDMINE A: History Direction + Multi-Horizon (cat, et, es) User Affinity (cat_cnt_last15 hit +2.60σ ALL / +3.39σ NF!)
  GOLDMINE B: Full 584M-History Item (es=1..5, et=1..10) + Organic-Demand-Per-Impression + 100% Inductive Ridge!
              (tr_hist_search_share hit +2.00σ ALL / +1.98σ LATE / +4.33σ NF; feed_vs_search hit -4.79σ NF!)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch/gpu_v060"
NN = ROOT / "artifacts/nn"
DATA = ROOT / "data/competition"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRATCH))
from avito.megaranker_v2 import val_splits
from train_collab_item2vec_gpu import BehavioralContentEncoder


def open_emb(split: str) -> np.ndarray:
    d = DATA / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


@torch.no_grad()
def encode_behav(enc: BehavioralContentEncoder, emb_mm: np.ndarray, eidx: np.ndarray, cat: np.ndarray, batch: int = 131072) -> np.ndarray:
    N = len(eidx)
    out = np.zeros((N, enc.d_out), dtype=np.float32)
    for s in range(0, N, batch):
        e = min(N, s + batch)
        ei = eidx[s:e]
        ok = (ei >= 0)
        em = np.asarray(emb_mm[np.maximum(ei, 0)], dtype=np.float32) * (1.0 / 127.0)
        em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
        z = enc.encode_pure(torch.from_numpy(em), torch.from_numpy(cat[s:e].astype(np.int64))).numpy()
        z *= ok[:, None].astype(np.float32)
        out[s:e] = z
    return out


def rao_audit(name: str, x_v: np.ndarray, y_norm: np.ndarray, p_v: np.ndarray, m_v: np.ndarray,
              late_f: np.ndarray, nofut_r: np.ndarray, x_t: np.ndarray | None = None, pub_r: np.ndarray | None = None):
    co = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    xv = np.nan_to_num(x_v.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu_p = np.add.reduceat(xv * p_v, co[:-1])
    xc = xv - np.repeat(mu_p, m_v)
    res = y_norm - p_v
    num_f = np.add.reduceat(xc * res, co[:-1])
    z_all = float(np.sum(num_f) / np.sqrt(np.sum(num_f * num_f) + 1e-18))
    vl = num_f[late_f]
    z_late = float(np.sum(vl) / np.sqrt(np.sum(vl * vl) + 1e-18))
    # Pure no-fut feeds (feeds with ZERO has_fut rows -> zero cross-subset bias!)
    nf_cnt_f = np.add.reduceat((1.0 - nofut_r), co[:-1])
    pure_nf_f = (nf_cnt_f < 0.5)
    vnf = num_f[pure_nf_f]
    z_nf = float(np.sum(vnf) / np.sqrt(np.sum(vnf * vnf) + 1e-18))
    vhf = num_f[~pure_nf_f]
    z_hf = float(np.sum(vhf) / np.sqrt(np.sum(vhf * vhf) + 1e-18))
    par = ""
    if x_t is not None and pub_r is not None:
        xt = np.nan_to_num(x_t.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        par = f" | sd={xv.std():.3f}/{xt[pub_r].std():.3f}/{xt[~pub_r].std():.3f}"
    flag = " ***GOLD***" if (abs(z_all) >= 2.2 and abs(z_late) >= 1.5 and np.sign(z_all) == np.sign(z_late)) else ""
    print(f"  {name:32s} | zALL={z_all:+6.2f} zLATE={z_late:+6.2f} zPNF={z_nf:+6.2f} zMHF={z_hf:+6.2f}{par}{flag}", flush=True)


def main():
    t0 = time.time()
    torch.set_num_threads(6)
    ck = torch.load(SCRATCH / "outputs/behav_metric/behav_pure_encoder.pt", map_location="cpu", weights_only=False)
    enc = BehavioralContentEncoder(d_out=int(ck.get("d_out", 128)), n_cats=int(ck["pure_state"]["cat_emb.weight"].shape[0]))
    enc.load_state_dict(ck["pure_state"], strict=False)
    enc.eval()

    s_v053 = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float64)
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    ts_tf = np.load(NN / "test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), m_t)
    _, _, late_f = val_splits(str(NN))
    v12_v = np.load("/data/avito_v049_cpu/counter_v12_clean/val_V12_CAVITY_BP_ENS4.npy")
    nofut_r = (np.abs(v12_v) < 1e-12).astype(np.float64)

    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    p_v = np.empty_like(s_v053)
    y_norm = np.zeros_like(y_v)
    for f in range(len(m_v)):
        s, e = int(co_v[f]), int(co_v[f + 1])
        z = s_v053[s:e] - s_v053[s:e].max()
        ez = np.exp(z)
        p_v[s:e] = ez / ez.sum()
        ys = y_v[s:e].sum()
        if ys > 0:
            y_norm[s:e] = y_v[s:e] / ys

    # ============================================================
    # PART 1: CHECK EXACT HISTORY DIRECTION & MULTI-HORIZON CAT/ET/ES PROFILE
    # ============================================================
    print("\n=== PART 1: HISTORY ORDERING & MULTI-HORIZON USER-CATEGORY AFFINITY ===", flush=True)
    # Check raw CTR of cand_cat == hcat[0] vs cand_cat == hcat[-1] on val!
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    ho_v = np.r_[0, np.cumsum(h_v, dtype=np.int64)]
    cat_v = np.load(NN / "val/category_id.npy").astype(np.int32)
    hcat_v = np.load(NN / "val/history__category_id.npy").astype(np.int32)
    het_v = np.load(NN / "val/history__event_type.npy").astype(np.int32)
    hes_v = np.load(NN / "val/history__event_source.npy").astype(np.int32)

    m0 = np.zeros(len(cat_v), bool); m1 = np.zeros(len(cat_v), bool)
    for f in range(len(m_v)):
        if h_v[f] >= 20:
            cs, ce = int(co_v[f]), int(co_v[f + 1])
            hs, he = int(ho_v[f]), int(ho_v[f + 1])
            m0[cs:ce] = (cat_v[cs:ce] == hcat_v[hs])
            m1[cs:ce] = (cat_v[cs:ce] == hcat_v[he - 1])
    print(f"  History direction check (H>=20): CTR(cat==h[0])={y_v[m0].mean():.5f} (n={m0.sum():,}) vs CTR(cat==h[-1])={y_v[m1].mean():.5f} (n={m1.sum():,})", flush=True)
    print(f"  Unique history event_types in val: {np.unique(het_v, return_counts=True)}", flush=True)
    print(f"  Unique history event_sources in val: {np.unique(hes_v, return_counts=True)}", flush=True)

    # Extract multi-horizon cat features on BOTH ends (head [:k] and tail [-k:] and ALL!)
    def extract_cat_horizons(split: str) -> dict[str, np.ndarray]:
        sd = NN / split
        m = np.load(sd / "m.npy").astype(np.int32)
        h = np.load(sd / "h.npy").astype(np.int32)
        co = np.r_[0, np.cumsum(m, dtype=np.int64)]
        ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
        cat = np.load(sd / "category_id.npy").astype(np.int32)
        hcat = np.load(sd / "history__category_id.npy").astype(np.int32)
        het = np.load(sd / "history__event_type.npy").astype(np.int32)
        hes = np.load(sd / "history__event_source.npy").astype(np.int32)
        N = len(cat)
        out = {k: np.zeros(N, dtype=np.float32) for k in [
            "head5_share", "head15_share", "head30_share", "head60_share",
            "tail5_share", "tail15_share", "tail30_share", "tail60_share",
            "all_cat_share", "all_cat_logcnt", "all_cat_es1_share", "all_cat_es2_share",
            "all_cat_es4_share", "all_cat_et1_share", "all_cat_et2p_share",
            "head15_logcnt", "tail15_logcnt", "tail15_minus_head15",
            "exp_head_cat", "exp_tail_cat",
        ]}
        for f in range(len(m)):
            H = int(h[f])
            if H == 0: continue
            cs, ce = int(co[f]), int(co[f + 1])
            hs, he = int(ho[f]), int(ho[f + 1])
            cf = cat[cs:ce]
            hcf = hcat[hs:he]
            hetf = het[hs:he]
            hesf = hes[hs:he]
            wh = np.exp(-0.08 * np.arange(H, dtype=np.float32))
            wt = wh[::-1]
            wh_s = wh.sum() + 1e-6
            for c_u in np.unique(cf):
                idx = np.flatnonzero(cf == c_u)
                eq = (hcf == c_u)
                if not eq.any(): continue
                out["all_cat_share"][cs + idx] = float(eq.mean())
                out["all_cat_logcnt"][cs + idx] = np.log1p(float(eq.sum()))
                out["all_cat_es1_share"][cs + idx] = float((eq & (hesf == 1)).sum()) / max(1, H)
                out["all_cat_es2_share"][cs + idx] = float((eq & (hesf == 2)).sum()) / max(1, H)
                out["all_cat_es4_share"][cs + idx] = float((eq & (hesf >= 4)).sum()) / max(1, H)
                out["all_cat_et1_share"][cs + idx] = float((eq & (hetf == 1)).sum()) / max(1, H)
                out["all_cat_et2p_share"][cs + idx] = float((eq & (hetf >= 2)).sum()) / max(1, H)
                out["exp_head_cat"][cs + idx] = float(wh[eq].sum() / wh_s)
                out["exp_tail_cat"][cs + idx] = float(wt[eq].sum() / wh_s)
                for k in (5, 15, 30, 60):
                    kk = min(k, H)
                    out[f"head{k}_share"][cs + idx] = float(eq[:kk].mean())
                    out[f"tail{k}_share"][cs + idx] = float(eq[-kk:].mean())
                out["head15_logcnt"][cs + idx] = np.log1p(float(eq[:min(15, H)].sum()))
                out["tail15_logcnt"][cs + idx] = np.log1p(float(eq[-min(15, H):].sum()))
                out["tail15_minus_head15"][cs + idx] = float(eq[-min(15, H):].mean() - eq[:min(15, H)].mean())
        return out

    cv_d = extract_cat_horizons("val")
    ct_d = extract_cat_horizons("test")
    for k in cv_d:
        rao_audit(k, cv_d[k], y_norm, p_v, m_v, late_f, nofut_r, ct_d[k], pub_r)

    # ============================================================
    # PART 2: FULL 584M-HISTORY ITEM (es=1..5, et=1..10) + TRAIN IMP + INDUCTIVE RIDGE!
    # ============================================================
    print("\n=== PART 2: 584M-HISTORY ITEM SURFACE (es=1..5, et=1..10) & ORGANIC DEMAND ===", flush=True)
    MAX_IID = 111_320_000
    eval_mask = np.zeros(MAX_IID, dtype=np.bool_)
    for sp in ("val", "test"):
        eval_mask[np.load(NN / sp / "item_id.npy", mmap_mode="r")] = True
    tr_ci = np.load(NN / "train/item_id.npy", mmap_mode="r")
    rng = np.random.default_rng(202603)
    tr_sample_rows = rng.integers(0, len(tr_ci), size=450_000)
    tr_sample_iids = np.asarray(tr_ci[tr_sample_rows], dtype=np.int32)
    eval_mask[tr_sample_iids] = True

    keep_iids = np.flatnonzero(eval_mask)
    lut = np.zeros(MAX_IID, dtype=np.int32)
    lut[keep_iids] = np.arange(1, len(keep_iids) + 1, dtype=np.int32)
    n_v = len(keep_iids) + 1
    del eval_mask

    # Accumulate: [tot_h, es1, es2, es3, es4, es5, et1, et2, et3, et4, et5p, tr_imp, tr_clk]
    st = np.zeros((n_v, 13), dtype=np.float32)
    hi = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    het = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    hes = np.load(NN / "train/history__event_source.npy", mmap_mode="r")
    t1 = time.time()
    for s in range(0, len(hi), 25_000_000):
        e = min(len(hi), s + 25_000_000)
        vid = lut[np.asarray(hi[s:e], dtype=np.int32)]
        mk = vid > 0
        if not mk.any(): continue
        vm = vid[mk]
        etm = np.asarray(het[s:e][mk], dtype=np.int8)
        esm = np.asarray(hes[s:e][mk], dtype=np.int8)
        st[:, 0] += np.bincount(vm, minlength=n_v).astype(np.float32)
        for j, esv in enumerate((1, 2, 3, 4, 5)):
            st[:, 1 + j] += np.bincount(vm, weights=(esm == esv).astype(np.float32), minlength=n_v).astype(np.float32)
        for j, etv in enumerate((1, 2, 3, 4)):
            st[:, 6 + j] += np.bincount(vm, weights=(etm == etv).astype(np.float32), minlength=n_v).astype(np.float32)
        st[:, 10] += np.bincount(vm, weights=(etm >= 5).astype(np.float32), minlength=n_v).astype(np.float32)

    tr_y = np.load(NN / "train/target.npy", mmap_mode="r")
    for s in range(0, len(tr_ci), 25_000_000):
        e = min(len(tr_ci), s + 25_000_000)
        vid = lut[np.asarray(tr_ci[s:e], dtype=np.int32)]
        mk = vid > 0
        if not mk.any(): continue
        vm = vid[mk]
        ym = np.asarray(tr_y[s:e][mk], dtype=np.float32)
        st[:, 11] += np.bincount(vm, minlength=n_v).astype(np.float32)
        st[:, 12] += np.bincount(vm, weights=ym, minlength=n_v).astype(np.float32)
    print(f"  Streamed 584M hist + 246M train cands in {time.time()-t1:.1f}s", flush=True)

    def make_item_feats(split: str) -> dict[str, np.ndarray]:
        iid = np.load(NN / split / "item_id.npy").astype(np.int32)
        f4 = np.load(f"/data/avito_v042/f32/{split}_f4.npy").astype(np.float32)
        s = st[lut[iid]]
        tot = s[:, 0]
        imp = s[:, 11]
        clk = s[:, 12]
        age_d = np.expm1(np.clip(7.0 * np.nan_to_num(f4, nan=0.0), 0.0, 10.0))
        d = {
            "h_log_tot": np.log1p(tot),
            "h_es0_sh": (np.maximum(tot - s[:, 1] - s[:, 2] - s[:, 3] - s[:, 4] - s[:, 5], 0.0) + 2.0) / (tot + 5.0),
            "h_es1_sh": (s[:, 1] + 1.5) / (tot + 5.0),
            "h_es2_sh": (s[:, 2] + 1.5) / (tot + 5.0),
            "h_es3_sh": (s[:, 3] + 0.5) / (tot + 5.0),
            "h_es4_sh": (s[:, 4] + 0.5) / (tot + 5.0),
            "h_es5_sh": (s[:, 5] + 0.5) / (tot + 5.0),
            "h_et1_sh": (s[:, 6] + 3.0) / (tot + 5.0),
            "h_et2_sh": (s[:, 7] + 0.5) / (tot + 5.0),
            "h_et3_sh": (s[:, 8] + 0.5) / (tot + 5.0),
            "h_et4_sh": (s[:, 9] + 0.2) / (tot + 5.0),
            "h_et5p_sh": (s[:, 10] + 0.2) / (tot + 5.0),
            "h_es2_log": np.log1p(s[:, 2]),
            "h_es1_log": np.log1p(s[:, 1]),
            "h_es2_minus_es1": np.log1p(s[:, 2]) - np.log1p(s[:, 1]),
            "h_organic_per_imp": np.log1p(tot) - np.log1p(imp),
            "h_es2_per_imp": np.log1p(s[:, 2]) - np.log1p(imp),
            "h_es1_per_imp": np.log1p(s[:, 1]) - np.log1p(imp),
            "h_tot_per_age": np.log1p(tot) - np.log1p(age_d),
            "h_es2_per_age": np.log1p(s[:, 2]) - np.log1p(age_d),
            "tr_emp_ctr": (clk + 0.15) / (imp + 10.0),
            "h_es1_vs_tr_clk": np.log1p(s[:, 1]) - np.log1p(clk),
            "h_es2_vs_tr_clk": np.log1p(s[:, 2]) - np.log1p(clk),
        }
        return {k: v.astype(np.float32) for k, v in d.items()}

    iv_d = make_item_feats("val")
    it_d = make_item_feats("test")
    for k in iv_d:
        rao_audit(k, iv_d[k], y_norm, p_v, m_v, late_f, nofut_r, it_d[k], pub_r)

    # Also build 100% LAG-FREE INDUCTIVE Ridge(raw_emb128 + behav128 + cat54 + f4 + f5) -> [h_es2_sh, h_es2_minus_es1, h_organic_per_imp, h_es2_per_imp, tr_emp_ctr]!
    sv = lut[tr_sample_iids]
    ss = st[sv]
    ok = (ss[:, 0] >= 5.0) & (ss[:, 11] >= 3.0)
    rows_ok = tr_sample_rows[ok]; ss_ok = ss[ok]
    tr_ei = np.asarray(np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")[rows_ok], dtype=np.int64)
    tr_cat = np.asarray(np.load(NN / "train/category_id.npy", mmap_mode="r")[rows_ok], dtype=np.int32)
    tr_f4 = np.asarray(np.load("/data/avito_v042/f32/train_f4.npy", mmap_mode="r")[rows_ok], dtype=np.float32)
    tr_f5 = np.asarray(np.load("/data/avito_v042/f32/train_f5.npy", mmap_mode="r")[rows_ok], dtype=np.float32)
    emb_tr = open_emb("train")

    def build_ind_X(emb_mm, ei, cat, f4, f5):
        cat = np.asarray(cat, dtype=np.int32)
        ei = np.asarray(ei, dtype=np.int64)
        N = len(ei)
        ok_e = (ei >= 0)
        R = np.asarray(emb_mm[np.maximum(ei, 0)], dtype=np.float32) * (1.0 / 127.0)
        R /= np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-6)
        R *= ok_e[:, None].astype(np.float32)
        Z = encode_behav(enc, emb_mm, ei, cat)
        X = np.zeros((N, 128 + 128 + 54 + 3), dtype=np.float32)
        X[:, :128] = R
        X[:, 128:256] = Z
        ok_c = (cat >= 0) & (cat < 54)
        X[np.flatnonzero(ok_c), 256 + cat[ok_c]] = 1.0
        X[:, 310] = np.nan_to_num(f4, nan=0.0)
        X[:, 311] = np.nan_to_num(f5, nan=0.0)
        X[:, 312] = 1.0
        return X

    Xtr = build_ind_X(emb_tr, tr_ei, tr_cat, tr_f4, tr_f5)
    Ytr = np.column_stack([
        (ss_ok[:, 2] + 1.5) / (ss_ok[:, 0] + 5.0),
        np.log1p(ss_ok[:, 2]) - np.log1p(ss_ok[:, 1]),
        np.log1p(ss_ok[:, 0]) - np.log1p(ss_ok[:, 11]),
        np.log1p(ss_ok[:, 2]) - np.log1p(ss_ok[:, 11]),
        np.log((ss_ok[:, 12] + 0.15) / (ss_ok[:, 11] + 10.0)),
    ]).astype(np.float64)
    W = np.linalg.solve(Xtr.astype(np.float64).T @ Xtr.astype(np.float64) + 80.0 * np.eye(Xtr.shape[1]), Xtr.astype(np.float64).T @ Ytr).astype(np.float32)
    Ptr = Xtr @ W
    r2s = [1.0 - float(np.var(Ytr[:, j] - Ptr[:, j]) / max(np.var(Ytr[:, j]), 1e-9)) for j in range(5)]
    print(f"\n=== PART 3: 100% LAG-FREE INDUCTIVE RIDGE (R2={[round(r,3) for r in r2s]}) ===", flush=True)
    ind_names = ["ind2_es2_sh", "ind2_es2_minus_es1", "ind2_organic_per_imp", "ind2_es2_per_imp", "ind2_log_emp_ctr"]
    Xv = build_ind_X(open_emb("val"), np.load(NN / "val/item_id__embedding_idx.npy"), cat_v,
                     np.load("/data/avito_v042/f32/val_f4.npy"), np.load("/data/avito_v042/f32/val_f5.npy"))
    Xt = build_ind_X(open_emb("test"), np.load(NN / "test/item_id__embedding_idx.npy"), np.load(NN / "test/category_id.npy"),
                     np.load("/data/avito_v042/f32/test_f4.npy"), np.load("/data/avito_v042/f32/test_f5.npy"))
    Pv = Xv @ W; Pt = Xt @ W
    for j, nm in enumerate(ind_names):
        rao_audit(nm, Pv[:, j], y_norm, p_v, m_v, late_f, nofut_r, Pt[:, j], pub_r)

    print(f"\nTotal done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
