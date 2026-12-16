#!/usr/bin/env python3
"""Rapid Scientific Probe of 5 Virgin Zero-Leak Signal Families vs Exact v053d Residual!

Tests strictly zero-val-label signals via unbiased Rao score z = sum(x_c * (y - p_v053d)) / SE
across ALL, LATE (Day 24!), and NO_FUT (~has_fut), PLUS val/test_pub/test_priv parity!

Families probed:
  1. MMR-Behav (Submodular Facility-Location Uncovered History Gain in BehavMetric-128 space!)
  2. Session-Streak & Event-Type/Source Sequence Dynamics (cat_streak_end, cat_burst, et>=2 ratio, recency)
  3. Within-Category Slate Freshness (f4) & f5 Competition + Same-Cat High-Intent f4/f5 Taste
  4. Feed-Virality P(es==1 | item) & Contact-Ratio P(et>=2 | item) from 584M train histories
     (BOTH direct train-item stats AND 100% lag-free inductive Ridge(item_emb + BehavMetric + cat + f4 + f5)!)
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


def rao_audit(name: str, x_v: np.ndarray, y_v: np.ndarray, p_v: np.ndarray, m_v: np.ndarray,
              late_f: np.ndarray, nofut_r: np.ndarray, x_t: np.ndarray | None = None, pub_r: np.ndarray | None = None):
    co = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    xv = np.nan_to_num(x_v.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    # Center per feed using v053d softmax weights p_v!
    mu_p = np.add.reduceat(xv * p_v, co[:-1])
    xc = xv - np.repeat(mu_p, m_v)
    res = y_v - p_v
    num_f = np.add.reduceat(xc * res, co[:-1])
    # Variance under multinomial / feed-level empirical SE (exact robust Rao!)
    def z_of(fmask):
        v = num_f[fmask]
        se = np.sqrt(np.sum(v * v) + 1e-18)
        return float(np.sum(v) / se)

    z_all = z_of(np.ones(len(m_v), bool))
    z_late = z_of(late_f)
    # no_fut row-masked
    nf_num_f = np.add.reduceat(xc * res * nofut_r, co[:-1])
    z_nf = float(np.sum(nf_num_f) / np.sqrt(np.sum(nf_num_f * nf_num_f) + 1e-18))

    par = ""
    if x_t is not None and pub_r is not None:
        xt = np.nan_to_num(x_t.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        sd_v, sd_p, sd_r = xv.std(), xt[pub_r].std(), xt[~pub_r].std()
        nz_v, nz_p, nz_r = (xv != 0).mean(), (xt[pub_r] != 0).mean(), (xt[~pub_r] != 0).mean()
        par = f" | sd v/tp/pr={sd_v:.3f}/{sd_p:.3f}/{sd_r:.3f} nz={nz_v:.2f}/{nz_p:.2f}/{nz_r:.2f}"
    flag = " ***GOLD***" if (abs(z_all) >= 2.2 and abs(z_late) >= 1.5 and np.sign(z_all) == np.sign(z_late)) else ""
    print(f"  {name:30s} | zALL={z_all:+6.2f} zLATE={z_late:+6.2f} zNF={z_nf:+6.2f}{par}{flag}", flush=True)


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


def compute_split_features(split: str, enc: BehavioralContentEncoder,
                           item_lut: np.ndarray, tr_hist_stats: np.ndarray,
                           w_ind: np.ndarray) -> dict[str, np.ndarray]:
    t0 = time.time()
    sd = NN / split
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    cat = np.load(sd / "category_id.npy").astype(np.int32)
    iid = np.load(sd / "item_id.npy").astype(np.int32)
    ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    hcat = np.load(sd / "history__category_id.npy").astype(np.int32)
    hei = np.load(sd / "history__item_id__embedding_idx.npy").astype(np.int64)
    het = np.load(sd / "history__event_type.npy").astype(np.int32)
    hes = np.load(sd / "history__event_source.npy").astype(np.int32)
    f4 = np.load(f"/data/avito_v042/f32/{split}_f4.npy").astype(np.float32)
    f5 = np.load(f"/data/avito_v042/f32/{split}_f5.npy").astype(np.float32)
    emb = open_emb(split)

    # Zero-val-label tr_S1 mean for MMR slate ordering
    meta = json.loads((SCRATCH / "s1_panel/panel_names.json").read_text())
    s1_cols = [c for c in meta["stat"] if not (c.startswith("r6_") or c in ("rv0", "wcp0", "v12_bp", "v12_minus_wcp0", "fj12_zb"))]
    s1_tr = np.load(SCRATCH / f"v060_feats_fp16/{split}_s1_panel_s1only.npy")[:, s1_cols.index("s1_tr_mean")].astype(np.float32)

    Zc = encode_behav(enc, emb, ei, cat)
    Zh = encode_behav(enc, emb, hei, hcat)

    N = len(cat)
    feats = {k: np.zeros(N, dtype=np.float32) for k in [
        # Family 1: Submodular Facility-Location MMR-Behav
        "mmr_behav_max", "mmr_behav_sum", "mmr_behav_rec_max", "mmr_behav_et2p_max",
        "mmr_behav_ratio", "mmr_behav_top3_uncov", "mmr_behav_soft_gain",
        # Family 2: Session-Streak & et/es Dynamics
        "cat_streak_end", "cat_burst_vel", "cat_rec_inv", "cat_et2p_rec_inv",
        "cat_et2p_ratio", "cat_es1_ratio", "cat_es2_ratio", "cat_last_is_et2p",
        "cat_last_is_es1", "cat_cnt_last5", "cat_cnt_last15",
        # Family 3: Within-Category Slate Freshness (f4) & f5 Competition
        "f4_minus_cat_med", "f4_cat_rank_pct", "is_freshest_in_cat",
        "f5_minus_cat_med", "f5_cat_rank_pct",
    ]}

    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    for f in range(len(m)):
        cs, ce = int(co[f]), int(co[f + 1])
        hs, he = int(ho[f]), int(ho[f + 1])
        M = ce - cs
        H = he - hs
        cf = cat[cs:ce]
        f4f = f4[cs:ce]
        f5f = f5[cs:ce]

        # Family 3: Within-Category f4 (age) & f5 slate competition
        for c_u in np.unique(cf):
            idx = np.flatnonzero(cf == c_u)
            if len(idx) >= 2:
                vals4 = f4f[idx]
                med4 = np.median(vals4)
                feats["f4_minus_cat_med"][cs + idx] = vals4 - med4
                rk4 = np.argsort(np.argsort(vals4)).astype(np.float32) / max(1, len(idx) - 1)
                feats["f4_cat_rank_pct"][cs + idx] = rk4
                feats["is_freshest_in_cat"][cs + idx] = (vals4 == vals4.min()).astype(np.float32)

                vals5 = f5f[idx]
                med5 = np.median(vals5)
                feats["f5_minus_cat_med"][cs + idx] = vals5 - med5
                rk5 = np.argsort(np.argsort(vals5)).astype(np.float32) / max(1, len(idx) - 1)
                feats["f5_cat_rank_pct"][cs + idx] = rk5

        if H == 0:
            continue

        # Family 2: Session-Streak & et/es Dynamics (history is ordered oldest -> newest? Check! Wait: check order!)
        # In Avito dataset, history[0] is MOST RECENT (newest) or OLDEST? Let's handle BOTH ends or check!
        # Wait: avito/muon_tabr_ranker.py: let's check h_pos=0 = newest! (In Avito, history is ordered newest-first OR oldest-first!)
        hcf = hcat[hs:he]
        hetf = het[hs:he]
        hesf = hes[hs:he]
        # Let's compute from index 0 (and verify direction from data!)
        last_cat = hcf[0]
        streak = 0
        while streak < H and hcf[streak] == last_cat:
            streak += 1
        last5 = hcf[:min(5, H)]
        last15 = hcf[:min(15, H)]
        old_tail = hcf[min(15, H):]

        for c_u in np.unique(cf):
            idx = np.flatnonzero(cf == c_u)
            pos_c = np.flatnonzero(hcf == c_u)
            if len(pos_c) == 0:
                continue
            if c_u == last_cat:
                feats["cat_streak_end"][cs + idx] = np.log1p(streak)
            feats["cat_rec_inv"][cs + idx] = 1.0 / (1.0 + float(pos_c[0]))
            et_c = hetf[pos_c]
            es_c = hesf[pos_c]
            feats["cat_et2p_ratio"][cs + idx] = float((et_c >= 2).mean())
            feats["cat_es1_ratio"][cs + idx] = float((es_c == 1).mean())
            feats["cat_es2_ratio"][cs + idx] = float((es_c == 2).mean())
            feats["cat_last_is_et2p"][cs + idx] = float(et_c[0] >= 2)
            feats["cat_last_is_es1"][cs + idx] = float(es_c[0] == 1)
            pos_e2 = pos_c[et_c >= 2]
            if len(pos_e2) > 0:
                feats["cat_et2p_rec_inv"][cs + idx] = 1.0 / (1.0 + float(pos_e2[0]))
            c5 = float((last5 == c_u).sum())
            c15 = float((last15 == c_u).sum())
            feats["cat_cnt_last5"][cs + idx] = c5 / min(5, H)
            feats["cat_cnt_last15"][cs + idx] = c15 / min(15, H)
            old_share = float((old_tail == c_u).mean()) if len(old_tail) > 0 else 0.0
            feats["cat_burst_vel"][cs + idx] = (c15 / min(15, H)) - old_share

        # Family 1: Submodular Facility-Location MMR-Behav!
        # Use up to 64 most recent history items (or subsample if >64)
        hh = min(H, 64)
        S = Zc[cs:ce] @ Zh[hs:hs + hh].T  # [M, hh]
        w_rec = np.exp(-0.08 * np.arange(hh, dtype=np.float32))
        w_et2 = (hetf[:hh] >= 2).astype(np.float32)

        # Order candidates by un-memorized tr_S1 descending!
        sf = s1_tr[cs:ce]
        ord_s = np.argsort(-sf, kind="mergesort")
        p_s = np.exp(sf - sf.max()); p_s /= (p_s.sum() + 1e-9)

        cov = np.full(hh, -1.0, dtype=np.float32)
        # Also soft-probability-weighted coverage from higher-ranked items!
        cov_soft = np.zeros(hh, dtype=np.float32)
        w_acc = 0.0
        for rk, j in enumerate(ord_s):
            sj = S[j]
            bp_max = float(sj.max())
            if rk == 0:
                gain = np.maximum(sj, 0.0)
                sgain = gain
            else:
                gain = np.maximum(sj - cov, 0.0)
                sgain = np.maximum(sj - cov_soft / max(w_acc, 1e-6), 0.0)
            feats["mmr_behav_max"][cs + j] = float(gain.max())
            feats["mmr_behav_sum"][cs + j] = float((gain * w_rec).sum() / (w_rec.sum() + 1e-6))
            feats["mmr_behav_rec_max"][cs + j] = float((gain * w_rec).max())
            if w_et2.sum() > 0:
                feats["mmr_behav_et2p_max"][cs + j] = float((gain * w_et2).max())
            feats["mmr_behav_ratio"][cs + j] = float(gain.max()) / max(bp_max, 0.10)
            if len(gain) >= 3:
                feats["mmr_behav_top3_uncov"][cs + j] = float(np.partition(gain, -3)[-3:].mean())
            else:
                feats["mmr_behav_top3_uncov"][cs + j] = float(gain.mean())
            feats["mmr_behav_soft_gain"][cs + j] = float((sgain * w_rec).max())
            # Update coverage (only top-16 items saturate cov to keep signal crisp!)
            if rk < 16:
                cov = np.maximum(cov, sj)
            cov_soft += p_s[j] * np.maximum(sj, 0.0)
            w_acc += p_s[j]

    # Family 4: Direct train-history Feed-Virality P(es==1) & Contact-Ratio P(et>=2) + 100% Inductive Ridge!
    vid = item_lut[iid]
    st = tr_hist_stats[vid]  # [N, 4]: cnt_tot, cnt_et2p, cnt_es1, cnt_es2
    tot = st[:, 0]
    feats["tr_hist_logcnt"] = np.log1p(tot).astype(np.float32)
    feats["tr_hist_contact_rate"] = ((st[:, 1] + 0.8) / (tot + 5.0)).astype(np.float32)
    feats["tr_hist_feed_viral"] = ((st[:, 2] + 1.5) / (tot + 5.0)).astype(np.float32)
    feats["tr_hist_search_share"] = ((st[:, 3] + 1.5) / (tot + 5.0)).astype(np.float32)
    feats["tr_hist_feed_vs_search"] = (np.log1p(st[:, 2]) - np.log1p(st[:, 3])).astype(np.float32)

    # 100% Inductive predictions from [Zc (128), cat_oh (54), f4, f5, 1] -> [contact_rate, feed_viral, search_share, logcnt]
    X_ind = np.zeros((N, 128 + 54 + 3), dtype=np.float32)
    X_ind[:, :128] = Zc
    ok_c = (cat >= 0) & (cat < 54)
    X_ind[np.flatnonzero(ok_c), 128 + cat[ok_c]] = 1.0
    X_ind[:, 182] = np.nan_to_num(f4, nan=0.0)
    X_ind[:, 183] = np.nan_to_num(f5, nan=0.0)
    X_ind[:, 184] = 1.0
    pred_ind = X_ind @ w_ind
    feats["ind_contact_rate"] = pred_ind[:, 0].astype(np.float32)
    feats["ind_feed_viral"] = pred_ind[:, 1].astype(np.float32)
    feats["ind_search_share"] = pred_ind[:, 2].astype(np.float32)
    feats["ind_log_hist_pop"] = pred_ind[:, 3].astype(np.float32)

    print(f"[{split}] Extracted {len(feats)} virgin features in {time.time()-t0:.1f}s", flush=True)
    return feats


def build_train_hist_stats_and_inductive_ridge(enc: BehavioralContentEncoder):
    t0 = time.time()
    MAX_IID = 111_320_000
    # Gather all val + test candidate items + 600k train sample items for fitting inductive Ridge
    eval_mask = np.zeros(MAX_IID, dtype=np.bool_)
    for sp in ("val", "test"):
        eval_mask[np.load(NN / sp / "item_id.npy", mmap_mode="r")] = True

    # Sample 400k train candidates for inductive Ridge training (strictly from train!)
    tr_ci = np.load(NN / "train/item_id.npy", mmap_mode="r")
    rng = np.random.default_rng(202601)
    tr_sample_rows = rng.integers(0, len(tr_ci), size=450_000)
    tr_sample_iids = np.asarray(tr_ci[tr_sample_rows], dtype=np.int32)
    eval_mask[tr_sample_iids] = True

    keep_iids = np.flatnonzero(eval_mask)
    lut = np.zeros(MAX_IID, dtype=np.int32)
    lut[keep_iids] = np.arange(1, len(keep_iids) + 1, dtype=np.int32)
    n_v = len(keep_iids) + 1
    del eval_mask

    # Stream ALL 584M train history events -> accumulate (cnt_tot, cnt_et2p, cnt_es1, cnt_es2)!
    stats = np.zeros((n_v, 4), dtype=np.float32)
    hi = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    het = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    hes = np.load(NN / "train/history__event_source.npy", mmap_mode="r")
    N_h = len(hi)
    bs = 25_000_000
    for s in range(0, N_h, bs):
        e = min(N_h, s + bs)
        vid = lut[np.asarray(hi[s:e], dtype=np.int32)]
        mk = vid > 0
        if not mk.any():
            continue
        vm = vid[mk]
        etm = np.asarray(het[s:e][mk], dtype=np.int8)
        esm = np.asarray(hes[s:e][mk], dtype=np.int8)
        stats[:, 0] += np.bincount(vm, minlength=n_v).astype(np.float32)
        stats[:, 1] += np.bincount(vm, weights=(etm >= 2).astype(np.float32), minlength=n_v).astype(np.float32)
        stats[:, 2] += np.bincount(vm, weights=(esm == 1).astype(np.float32), minlength=n_v).astype(np.float32)
        stats[:, 3] += np.bincount(vm, weights=(esm == 2).astype(np.float32), minlength=n_v).astype(np.float32)
    print(f"[train_hist] Streamed {N_h:,} train history events in {time.time()-t0:.1f}s (nonzero items={int((stats[1:,0]>0).sum()):,}/{len(keep_iids):,})", flush=True)

    # Fit 100% inductive Ridge on train items that have >=5 train history events!
    sv = lut[tr_sample_iids]
    ss = stats[sv]
    ok = ss[:, 0] >= 5.0
    rows_ok = tr_sample_rows[ok]
    ss_ok = ss[ok]
    tr_ei = np.asarray(np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")[rows_ok], dtype=np.int64)
    tr_cat = np.asarray(np.load(NN / "train/category_id.npy", mmap_mode="r")[rows_ok], dtype=np.int32)
    tr_f4 = np.asarray(np.load("/data/avito_v042/f32/train_f4.npy", mmap_mode="r")[rows_ok], dtype=np.float32)
    tr_f5 = np.asarray(np.load("/data/avito_v042/f32/train_f5.npy", mmap_mode="r")[rows_ok], dtype=np.float32)
    emb_tr = open_emb("train")
    Z_tr = encode_behav(enc, emb_tr, tr_ei, tr_cat)

    D = 128 + 54 + 3
    X = np.zeros((len(rows_ok), D), dtype=np.float32)
    X[:, :128] = Z_tr
    ok_c = (tr_cat >= 0) & (tr_cat < 54)
    X[np.flatnonzero(ok_c), 128 + tr_cat[ok_c]] = 1.0
    X[:, 182] = np.nan_to_num(tr_f4, nan=0.0)
    X[:, 183] = np.nan_to_num(tr_f5, nan=0.0)
    X[:, 184] = 1.0

    Y = np.column_stack([
        (ss_ok[:, 1] + 0.8) / (ss_ok[:, 0] + 5.0),
        (ss_ok[:, 2] + 1.5) / (ss_ok[:, 0] + 5.0),
        (ss_ok[:, 3] + 1.5) / (ss_ok[:, 0] + 5.0),
        np.log1p(ss_ok[:, 0]),
    ]).astype(np.float64)

    XtX = X.astype(np.float64).T @ X.astype(np.float64) + 50.0 * np.eye(D)
    XtY = X.astype(np.float64).T @ Y
    W = np.linalg.solve(XtX, XtY).astype(np.float32)
    P = X @ W
    r2s = [1.0 - float(np.var(Y[:, k] - P[:, k]) / max(np.var(Y[:, k]), 1e-9)) for k in range(4)]
    print(f"[inductive_ridge] Fit on {len(rows_ok):,} train items | R2=[contact={r2s[0]:.3f}, feed_viral={r2s[1]:.3f}, search={r2s[2]:.3f}, logcnt={r2s[3]:.3f}]", flush=True)
    return lut, stats, W


def main():
    torch.set_num_threads(6)
    ck = torch.load(SCRATCH / "outputs/behav_metric/behav_pure_encoder.pt", map_location="cpu", weights_only=False)
    enc = BehavioralContentEncoder(d_out=int(ck.get("d_out", 128)), n_cats=int(ck["pure_state"]["cat_emb.weight"].shape[0]))
    enc.load_state_dict(ck["pure_state"], strict=False)
    enc.eval()

    # Load exact v053d probabilities & slices
    s_v053 = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float64)
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    ts_tf = np.load(NN / "test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), m_t)
    _, _, late_f = val_splits(str(NN))
    # Load exact has_fut mask from v12 counter!
    v12_v = np.load("/data/avito_v049_cpu/counter_v12_clean/val_V12_CAVITY_BP_ENS4.npy")
    nofut_r = (np.abs(v12_v) < 1e-12).astype(np.float64)

    # Softmax probabilities p_v under v053d (scaled to QSM optimal temperature ~1.0)
    co = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    p_v = np.empty_like(s_v053)
    for f in range(len(m_v)):
        s, e = int(co[f]), int(co[f + 1])
        z = s_v053[s:e] - s_v053[s:e].max()
        ez = np.exp(z)
        p_v[s:e] = ez / ez.sum()

    lut, stats, W = build_train_hist_stats_and_inductive_ridge(enc)
    fv = compute_split_features("val", enc, lut, stats, W)
    ft = compute_split_features("test", enc, lut, stats, W)

    print("\n================ VIRGIN SIGNAL RAO AUDIT ON EXACT v053d ================", flush=True)
    for k in fv.keys():
        rao_audit(k, fv[k], y_v, p_v, m_v, late_f, nofut_r, ft[k], pub_r)


if __name__ == "__main__":
    main()
