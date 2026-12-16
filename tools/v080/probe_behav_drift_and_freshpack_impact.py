#!/usr/bin/env python3
"""v080 Breakthrough Probe #4 (4 threads, ~45s):
  1. BehavMetric-128 Projected Embedding Drift (`B(e_cur) - B(e_prev)`) + Orthogonal Drift Decomposition
     (`de_perp` vs `de_par`) + `p_s1`-Weighted Feed-Bullseye Drift (`bdrift10`)!
  2. Strict Unified `fold42` 5-Fold CV + Chronological `FWD` (`fit+tune -> late`) + `test_pub` flip audit
     measuring the EXACT out-of-fold NDCG & QSM gain of `v080` FreshPack signals directly on top of `v060_FINAL`!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
COMP = ROOT / "data/competition"
NN = ROOT / "artifacts/nn"
SCR60 = ROOT / "scratch/gpu_v060"
OUT = ROOT / "scratch/v080/freshpack"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.v060.train_collab_item2vec_gpu import BehavioralContentEncoder
from tools.v070.build_v070_clean_stage2_anchors import feed_z, fit_sum_sm_w, make_exact_fold42
from tools.make_sub_v043 import fc


@torch.no_grad()
def encode_behav_table(enc: BehavioralContentEncoder, emb_i8: np.ndarray, unique_eidx: np.ndarray, cat_of_eidx: np.ndarray) -> np.ndarray:
    """Encode unique embedding rows through BehavioralContentEncoder in fast CPU chunks."""
    N = len(unique_eidx)
    out = np.zeros((N, 128), dtype=np.float32)
    bs = 16384
    for s in range(0, N, bs):
        e = min(s + bs, N)
        raw = torch.from_numpy(np.asarray(emb_i8[unique_eidx[s:e]], dtype=np.int8)).float()
        raw = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cat_t = torch.from_numpy(cat_of_eidx[s:e].astype(np.int64)).clamp(0, 53)
        z = enc.encode_pure(raw, cat_t)
        z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        out[s:e] = z.numpy()
    return out


def extract_bdrift10(sp: str, enc: BehavioralContentEncoder, need_items: np.ndarray, tr_eidx: np.ndarray,
                     emb_tr: np.ndarray, s1_prior: np.ndarray) -> np.ndarray:
    t0 = time.time()
    sd = NN / sp
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    co_m = np.r_[0, np.cumsum(m, dtype=np.int64)]
    co_h = np.r_[0, np.cumsum(h, dtype=np.int64)]
    N = int(co_m[-1])

    c_iid = np.load(sd / "item_id.npy").astype(np.int32)
    c_cat = np.load(sd / "category_id.npy").astype(np.int32).clip(0, 53)
    c_ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    h_cat = np.load(sd / "history__category_id.npy").astype(np.int32).clip(0, 53)
    h_ei = np.load(sd / "history__item_id__embedding_idx.npy").astype(np.int64)

    pos_i = np.searchsorted(need_items, c_iid)
    pos_ic = np.minimum(pos_i, len(need_items) - 1)
    hit_i = (pos_i < len(need_items)) & (need_items[pos_ic] == c_iid)
    c_eip = np.full(N, -1, dtype=np.int64)
    c_eip[hit_i] = tr_eidx[pos_ic[hit_i]]

    meta = json.loads((COMP / sp / "item_embeddings/data.meta").read_text())
    emb_cur = np.memmap(COMP / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))

    # Pre-encode ONLY drifted candidates (both cur & prev!) AND all feed/hist embeddings needed -> blazing fast!
    # Check raw drift mask first (only ~11-15% of candidates drifted!)
    hp_rows = np.flatnonzero((c_ei >= 0) & (c_eip >= 0))
    ec_hp = np.asarray(emb_cur[c_ei[hp_rows]], dtype=np.int8)
    ep_hp = np.asarray(emb_tr[c_eip[hp_rows]], dtype=np.int8)
    is_dr = np.any(ec_hp != ep_hp, axis=1)
    dr_rows = hp_rows[is_dr]
    print(f"  [bdrift10:{sp}] drifted_rows={len(dr_rows):,}/{N:,} ({100*len(dr_rows)/N:.1f}%)", flush=True)

    # Encode drifted candidates cur & prev in BehavMetric-128 space!
    b_cur_dr = encode_behav_table(enc, emb_cur, c_ei[dr_rows], c_cat[dr_rows])
    b_prv_dr = encode_behav_table(enc, emb_tr, c_eip[dr_rows], c_cat[dr_rows])
    b_de_dr = b_cur_dr - b_prv_dr
    b_l2_dr = np.linalg.norm(b_de_dr, axis=1)

    # Raw unit cur & prev for drifted rows -> orthogonal decomposition de = de_par + de_perp!
    u_cur_dr = ec_hp[is_dr].astype(np.float32)
    u_cur_dr /= np.maximum(np.linalg.norm(u_cur_dr, axis=1, keepdims=True), 1e-6)
    u_prv_dr = ep_hp[is_dr].astype(np.float32)
    u_prv_dr /= np.maximum(np.linalg.norm(u_prv_dr, axis=1, keepdims=True), 1e-6)
    u_de_dr = u_cur_dr - u_prv_dr
    # Parallel component along u_cur (= (1 - cos) * u_cur) vs strictly orthogonal tangent direction de_perp!
    par_coef = (u_de_dr * u_cur_dr).sum(axis=1, keepdims=True)
    u_de_perp_dr = u_de_dr - par_coef * u_cur_dr
    del ec_hp, ep_hp

    row_to_dr = np.full(N, -1, dtype=np.int32)
    row_to_dr[dr_rows] = np.arange(len(dr_rows), dtype=np.int32)

    # Encode unique history & candidate embeddings for feeds that have >=1 drifted candidate!
    dr_feeds = np.flatnonzero(np.add.reduceat((row_to_dr >= 0).astype(np.int32), co_m[:-1]) > 0)
    # Build cache of BehavMetric vectors for needed (eidx, cat) pairs in cur table
    need_c_rows = np.concatenate([np.arange(co_m[f], co_m[f + 1], dtype=np.int64) for f in dr_feeds])
    need_h_rows = np.concatenate([np.arange(co_h[f], min(co_h[f] + 32, co_h[f + 1]), dtype=np.int64) for f in dr_feeds])
    all_ei = np.concatenate([c_ei[need_c_rows], h_ei[need_h_rows]])
    all_ca = np.concatenate([c_cat[need_c_rows], h_cat[need_h_rows]])
    ok_a = all_ei >= 0
    keys = (all_ei[ok_a] << 6) | all_ca[ok_a].astype(np.int64)
    ukeys, inv_u = np.unique(keys, return_inverse=True)
    u_ei = ukeys >> 6
    u_ca = (ukeys & 63).astype(np.int32)
    b_table = encode_behav_table(enc, emb_cur, u_ei, u_ca)

    def lookup_b(eidx_arr, cat_arr):
        ok = eidx_arr >= 0
        res = np.zeros((len(eidx_arr), 128), dtype=np.float32)
        if ok.any():
            kk = (eidx_arr[ok] << 6) | cat_arr[ok].astype(np.int64)
            ps = np.searchsorted(ukeys, kk)
            res[ok] = b_table[ps]
        return res

    # Output 10 cols:
    #  0: bdrift_L2            (||B(cur) - B(prev)||_2)
    #  1: bdrift_dot_hrec12    (B_de . mean B(h<12))
    #  2: bdrift_dot_hcat      (B_de . mean B(h same cat))
    #  3: bdrift_dot_feedcat   (B_de . mean B(same-cat feed peers))
    #  4: bdrift_dot_feed_p    (B_de . sum_j p_s1(j) B(j)  -- Behav bullseye!)
    #  5: raw_de_dot_feed_p    (u_de . sum_j p_s1(j) u(j)  -- Raw bullseye!)
    #  6: perp_dot_hcat        (de_perp . mean u(h same cat) -- PURE DIRECTION!)
    #  7: perp_dot_feedcat     (de_perp . mean u(same-cat feed peers) -- PURE DIRECTION!)
    #  8: perp_dot_feed_p      (de_perp . sum_j p_s1(j) u(j) -- PURE DIRECTION!)
    #  9: par_dot_feedcat      (de_par . mean u(same-cat feed peers) -- PURE MAGNITUDE * ALIGNMENT!)
    out10 = np.zeros((N, 10), dtype=np.float32)
    out10[dr_rows, 0] = b_l2_dr

    for f in dr_feeds:
        ms, me = int(co_m[f]), int(co_m[f + 1])
        hs, he = int(co_h[f]), min(int(co_h[f]) + 32, int(co_h[f + 1]))
        d_idx = row_to_dr[ms:me]
        loc_dr = np.flatnonzero(d_idx >= 0)

        # Feed softmax weights p_s1 (leave-one-out later!)
        sf = s1_prior[ms:me].astype(np.float64)
        sf = sf - sf.max()
        ex = np.exp(np.clip(sf, -30.0, 0.0))
        pf = (ex / max(ex.sum(), 1e-12)).astype(np.float32)

        # Raw & Behav feed vectors
        ce_f = c_ei[ms:me]; cc_f = c_cat[ms:me]
        u_f = np.asarray(emb_cur[np.maximum(ce_f, 0)], dtype=np.float32)
        u_f /= np.maximum(np.linalg.norm(u_f, axis=1, keepdims=True), 1e-6)
        u_f *= (ce_f >= 0)[:, None].astype(np.float32)
        b_f = lookup_b(ce_f, cc_f)

        # Raw & Behav history vectors (k < 32)
        if he > hs:
            he_f = h_ei[hs:he]; hc_f = h_cat[hs:he]
            u_h = np.asarray(emb_cur[np.maximum(he_f, 0)], dtype=np.float32)
            u_h /= np.maximum(np.linalg.norm(u_h, axis=1, keepdims=True), 1e-6)
            u_h *= (he_f >= 0)[:, None].astype(np.float32)
            b_h = lookup_b(he_f, hc_f)
            h_ok = he_f >= 0
            b_h12 = b_h[:min(12, len(b_h))][h_ok[:min(12, len(b_h))]].mean(axis=0) if h_ok[:min(12, len(b_h))].any() else None
        else:
            u_h = b_h = hc_f = h_ok = b_h12 = None

        # Total p-weighted feed centroids
        u_p_tot = (pf[:, None] * u_f).sum(axis=0)
        b_p_tot = (pf[:, None] * b_f).sum(axis=0)

        for li in loc_dr:
            di = int(d_idx[li])
            bde = b_de_dr[di]
            ude = u_de_dr[di]
            uperp = u_de_perp_dr[di]
            upar = ude - uperp
            cc = cc_f[li]

            # Leave-one-out p-weighted centroid!
            den_p = max(1.0 - float(pf[li]), 1e-4)
            u_p_loo = (u_p_tot - pf[li] * u_f[li]) / den_p
            b_p_loo = (b_p_tot - pf[li] * b_f[li]) / den_p
            out10[ms + li, 4] = float(bde @ b_p_loo)
            out10[ms + li, 5] = float(ude @ u_p_loo)
            out10[ms + li, 8] = float(uperp @ u_p_loo)

            # Same-cat feed peers
            peers = (cc_f == cc) & (ce_f >= 0)
            peers[li] = False
            if peers.any():
                u_fc = u_f[peers].mean(axis=0)
                u_fc /= max(float(np.linalg.norm(u_fc)), 1e-6)
                b_fc = b_f[peers].mean(axis=0)
                b_fc /= max(float(np.linalg.norm(b_fc)), 1e-6)
                out10[ms + li, 3] = float(bde @ b_fc)
                out10[ms + li, 7] = float(uperp @ u_fc)
                out10[ms + li, 9] = float(upar @ u_fc)

            # History projections
            if b_h12 is not None:
                out10[ms + li, 1] = float(bde @ b_h12)
            if h_ok is not None:
                h_sc = (hc_f == cc) & h_ok
                if h_sc.any():
                    out10[ms + li, 2] = float(bde @ b_h[h_sc].mean(axis=0))
                    out10[ms + li, 6] = float(uperp @ u_h[h_sc].mean(axis=0))

    print(f"  [bdrift10:{sp}] done in {time.time()-t0:.1f}s", flush=True)
    return out10


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    ck = torch.load(SCR60 / "outputs/behav_metric/behav_pure_encoder.pt", map_location="cpu", weights_only=False)
    enc = BehavioralContentEncoder(d_hid=int(ck["d_hid"]), d_out=int(ck["d_out"]), use_id=False)
    enc.load_state_dict(ck["pure_state"], strict=False)
    enc.eval()

    # Build or load cached train item_id -> eidx lookup for unique val+test cands
    cache_p = OUT / "train_eidx_map_vt.npz"
    if cache_p.exists():
        z = np.load(cache_p)
        need_i32, tr_eidx = z["need_i32"], z["tr_eidx"]
    else:
        need_i32 = np.unique(np.concatenate([
            np.load(NN / "val/item_id.npy").astype(np.int32),
            np.load(NN / "test/item_id.npy").astype(np.int32),
        ]))
        tr_eidx = np.full(len(need_i32), -1, dtype=np.int64)
        for fn_id, fn_ei in [("item_id.npy", "item_id__embedding_idx.npy"),
                             ("history__item_id.npy", "history__item_id__embedding_idx.npy")]:
            ids = np.load(NN / "train" / fn_id, mmap_mode="r")
            eis = np.load(NN / "train" / fn_ei, mmap_mode="r")
            for s in range(0, len(ids), 25_000_000):
                e = min(s + 25_000_000, len(ids))
                b_id = np.asarray(ids[s:e], dtype=np.int32)
                p = np.searchsorted(need_i32, b_id)
                ok = p < len(need_i32)
                po = p[ok]
                ht = need_i32[po] == b_id[ok]
                if ht.any():
                    ph = po[ht]
                    bei = np.asarray(eis[s:e], dtype=np.int64)[ok][ht]
                    vld = (bei >= 0) & (tr_eidx[ph] < 0)
                    tr_eidx[ph[vld]] = bei[vld]
        np.savez(cache_p, need_i32=need_i32, tr_eidx=tr_eidx)

    meta_tr = json.loads((COMP / "train/item_embeddings/data.meta").read_text())
    emb_tr = np.memmap(COMP / "train/item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta_tr["shape"]))
    # Use clean zero-val-label NI2_E60 as s1_prior for p-weighted feed bullseye!
    s1_v = np.load(SCR60 / "outputs/ni2_full_g4_e60/val_scores_qsm.npy").astype(np.float32)
    s1_t = np.load(SCR60 / "outputs/ni2_full_g4_e60/test_scores_qsm.npy").astype(np.float32)

    bv = extract_bdrift10("val", enc, need_i32, tr_eidx, emb_tr, s1_v)
    bt = extract_bdrift10("test", enc, need_i32, tr_eidx, emb_tr, s1_t)
    np.save(OUT / "val_bdrift10.npy", bv)
    np.save(OUT / "test_bdrift10.npy", bt)

    # Rao QSM audit directly above v060_FINAL!
    v60 = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    wcp = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    vy = np.load(NN / "val/target.npy").astype(np.float64)
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    vstic = np.load(NN / "val/st_ic.npy")
    fit_v, tune_v, late_v = val_splits(str(NN))
    late_r = np.repeat(late_v, vm)
    nofut_r = np.abs(wcp) < 1e-8
    cold_r = (vstic == 0)
    co = np.r_[0, np.cumsum(vm)]; st = co[:-1]
    mx = np.repeat(np.maximum.reduceat(v60, st), vm)
    ex = np.exp(v60 - mx)
    p = ex / np.repeat(np.add.reduceat(ex, st), vm)
    K = np.repeat(np.add.reduceat(vy, st), vm)
    resid = vy - K * p
    var = K * p * (1.0 - p)

    names = [
        "bdrift_L2", "bdrift_dot_hrec12", "bdrift_dot_hcat", "bdrift_dot_feedcat",
        "bdrift_dot_feed_p", "raw_de_dot_feed_p", "perp_dot_hcat", "perp_dot_feedcat",
        "perp_dot_feed_p", "par_dot_feedcat",
    ]
    print("\n=== PROBE #4: BEHAVMETRIC DRIFT + ORTHOGONAL DECOMPOSITION ABOVE v060_FINAL ===")
    print(f"  {'#':>2s} {'Feature':20s} | {'val_sd':>7s} {'tst_sd':>7s} {'par%':>5s} | {'z_ALL':>6s} {'z_LA':>6s} {'z_~FUT':>6s} {'z_COLD':>6s}")
    print("  " + "-" * 82)
    for j, nm in enumerate(names):
        av = bv[:, j].astype(np.float64)
        vsd, tsd = float(av.std()), float(bt[:, j].std())
        par = 100.0 * tsd / max(vsd, 1e-9)
        mu = np.repeat(np.add.reduceat(av, st) / vm, vm)
        sd = np.repeat(np.sqrt(np.add.reduceat((av - mu) ** 2, st) / vm) + 1e-6, vm)
        fz = (av - mu) / sd
        def _z(mk):
            return float((fz[mk] * resid[mk]).sum() / np.sqrt(((fz[mk] ** 2) * var[mk]).sum() + 1e-9))
        za, zl, znf, zco = _z(slice(None)), _z(late_r), _z(nofut_r), _z(cold_r)
        flag = " <-- HIT!" if (abs(za) >= 2.0 or abs(zl) >= 2.0 or abs(zco) >= 2.0) else ""
        print(f"  {j:2d} {nm:20s} | {vsd:7.4f} {tsd:7.4f} {par:5.1f} | {za:+6.2f} {zl:+6.2f} {znf:+6.2f} {zco:+6.2f}{flag}", flush=True)

    # Strict unified fold42 5-fold CV + FWD test of combined v080 FreshPack directly on top of v060_FINAL!
    print("\n=== STRICT UNIFIED FOLD42 5-FOLD CV + FWD LIFT OF v080 FRESHPACK DIRECTLY ON v060_FINAL ===", flush=True)
    packs = [
        (OUT / "val_emb_drift14.npy", OUT / "test_emb_drift14.npy", [1, 2, 3, 4, 5, 6, 7, 10, 12]),
        (OUT / "val_freshpack_v2_20.npy", OUT / "test_freshpack_v2_20.npy", [8, 9, 10, 11, 13, 19]),
        (OUT / "val_edrift_v3_10.npy", OUT / "test_edrift_v3_10.npy", [2, 3, 4, 5, 6, 7]),
        (OUT / "val_bdrift10.npy", OUT / "test_bdrift10.npy", list(range(10))),
        (OUT / "val_hist_taste16.npy", OUT / "test_hist_taste16.npy", list(range(16))),
        (OUT / "val_ih583_18.npy", OUT / "test_ih583_18_tronly.npy", [1, 11]),
    ]
    Fv = np.hstack([feed_z(np.load(vp)[:, cols], vm) for vp, _, cols in packs]).astype(np.float32)
    Ft = np.hstack([feed_z(np.load(tp)[:, cols], tm) for _, tp, cols in packs]).astype(np.float32)
    folds = make_exact_fold42(np.load(NN / "val/user_id.npy"), np.load(NN / "val/feed_id.npy"), 5)
    early_v = fit_v | tune_v
    m80 = vm > 80
    nofut_f = np.add.reduceat((np.abs(wcp) > 1e-8).astype(np.int32), st) == 0
    nd0 = ndcg_by_group(vy, v60, vm, (None,))["ndcg"]
    q0 = float(qsm_loss_np(v60, vy, vm, vm > 0))
    ql0 = float(qsm_loss_np(v60, vy, vm, late_v))

    for reg in (25000.0, 50000.0, 100000.0):
        oof = np.zeros(len(vy), dtype=np.float64)
        for k in range(5):
            w = fit_sum_sm_w(v60, Fv, vy, vm, folds != k, reg=reg)
            pk = Fv @ w
            for f in np.flatnonzero(folds == k):
                oof[co[f]:co[f + 1]] = pk[co[f]:co[f + 1]]
        w_fwd = fit_sum_sm_w(v60, Fv, vy, vm, early_v, reg=reg)
        fwd = Fv @ w_fwd
        sc_o = v60 + oof
        sc_f = v60 + fwd
        ndo = ndcg_by_group(vy, sc_o, vm, (None,))["ndcg"]
        ndf = ndcg_by_group(vy, sc_f, vm, (None,))["ndcg"]
        qo = float(qsm_loss_np(sc_o, vy, vm, vm > 0))
        qlo = float(qsm_loss_np(sc_o, vy, vm, late_v))
        qlf = float(qsm_loss_np(sc_f, vy, vm, late_v))
        print(f"  [reg={reg:7.0f} ({Fv.shape[1]}f)] ALL={ndo.mean():.5f} ({ndo.mean()-nd0.mean():+.5f}) "
              f"LA={ndo[late_v].mean():.5f} ({ndo[late_v].mean()-nd0[late_v].mean():+.5f}) "
              f"FWD={ndf[late_v].mean():.5f} ({ndf[late_v].mean()-nd0[late_v].mean():+.5f}) "
              f"M80={ndo[m80].mean()-nd0[m80].mean():+.5f} ~F={ndo[nofut_f].mean()-nd0[nofut_f].mean():+.5f} | "
              f"dQ={qo-q0:+.5f} dQl={qlo-ql0:+.5f} dQlf={qlf-ql0:+.5f}", flush=True)
    print(f"[DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
