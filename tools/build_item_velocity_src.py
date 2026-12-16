"""Build & Audit 584M Item Recency-Velocity, History-to-Impression Conversion Ratio,
AND User-Item Event-Type / Event-Source Affinity Matching!

Signals (100% zero-leakage train-only + current feed user history, exact val/test parity):
  1. Item History Recency Profile across 584M events:
       - vel_mean_hpos: mean position (0=newest..255=oldest) of item in train users' histories
       - vel_frac_top16: fraction of item's train history events in top-16 most recent positions!
       - vel_late_ratio: fraction of item's train history events in LAST 4 days of train vs full 14 days!
       - vel_log_late_cnt: log1p(item history count in last 4 days of train)
       - vel_hist_over_imp: log((train_hist_cnt + 1) / (train_imp_cnt + 5)) (global 584M-hist-to-246M-imp ratio!)
       - vel_tx_over_imp: log((train_tx_cnt + 0.5) / (train_imp_cnt + 5))
  2. User-Item Event-Type (10-d) & Event-Source (16-d) Distribution Match:
       - ui_type_cos: cosine(user's history event_type dist, item's 584M train event_type dist)
       - ui_src_cos:  cosine(user's history event_source dist, item's 584M train event_source dist)
       - ui_src_top_match: item's share of user's #1 dominant event_source!
       - item_type_entropy & item_src_entropy (specialist vs generalist listing!)
  3. Within-Category Relative Item Event-Source Ratios (s0, s1, s2, s3) & Type Ratios (t1, t2, t3, t4, t5, t7)!

Saves runs/v042/item_vel_src/{val,test}_vel_src.npy + immediate listwise audit over v037!
"""

import json
import time
from pathlib import Path

import numpy as np

from tools.make_sub3 import zscore
from tools.score_global_choices import splits

NN = Path("artifacts/nn")
OUT = Path("runs/v042/item_vel_src")


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    v_ci, t_ci = np.load(NN / "val/item_id.npy"), np.load(NN / "test/item_id.npy")
    C_vocab = np.unique(np.concatenate([v_ci[v_ci > 0], t_ci[t_ci > 0]]))
    n_C = len(C_vocab)

    # 1. Stream 584M train history -> accumulate total_cnt, pos_sum, top16_cnt, late4d_cnt, tx_cnt, 11-type, 16-src!
    tr_h = np.load(NN / "train/h.npy")
    tr_ts = np.load(NN / "train/timestamp.npy").astype(np.int64)
    ho = np.r_[0, np.cumsum(tr_h, dtype=np.int64)]
    ts_cut_late = int(tr_ts.max()) - 4 * 86400
    is_late_f = tr_ts >= ts_cut_late

    hi_mm = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    ht_mm = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    hs_mm = np.load(NN / "train/history__event_source.npy", mmap_mode="r")

    h_cnt = np.zeros(n_C, dtype=np.int32)
    h_pos_sum = np.zeros(n_C, dtype=np.int64)
    h_top16 = np.zeros(n_C, dtype=np.int32)
    h_late = np.zeros(n_C, dtype=np.int32)
    h_tx = np.zeros(n_C, dtype=np.int32)
    t_cnt = np.zeros((n_C, 11), dtype=np.int32)
    s_cnt = np.zeros((n_C, 16), dtype=np.int32)

    CHUNK_F = 150_000
    n_tf = len(tr_h)
    for f0 in range(0, n_tf, CHUNK_F):
        f1 = min(n_tf, f0 + CHUNK_F)
        hs, he = int(ho[f0]), int(ho[f1])
        if hs == he:
            continue
        hi = np.asarray(hi_mm[hs:he])
        pos_v = np.searchsorted(C_vocab, hi)
        ok = (hi > 0) & (pos_v < n_C) & (C_vocab[np.minimum(pos_v, n_C - 1)] == hi)
        if not ok.any():
            continue
        p = pos_v[ok]
        hp = np.minimum(np.arange(hs, he, dtype=np.int64) - np.repeat(ho[f0:f1], tr_h[f0:f1]), 255)[ok]
        ht = np.clip(np.asarray(ht_mm[hs:he])[ok], 0, 10)
        hsrc = np.clip(np.asarray(hs_mm[hs:he])[ok], 0, 15)
        late = np.repeat(is_late_f[f0:f1], tr_h[f0:f1])[ok]

        np.add.at(h_cnt, p, 1)
        np.add.at(h_pos_sum, p, hp)
        np.add.at(h_top16, p[hp < 16], 1)
        if late.any():
            np.add.at(h_late, p[late], 1)
        is_tx = ht != 1
        if is_tx.any():
            np.add.at(h_tx, p[is_tx], 1)
        np.add.at(t_cnt, (p, ht), 1)
        np.add.at(s_cnt, (p, hsrc), 1)

    print(f"Accumulated 584M velocity + type/src profiles in {time.time()-t0:.1f}s", flush=True)

    # Also get total train impression count per C_vocab item (246.7M rows, fast!)
    imp_cnt = np.zeros(n_C, dtype=np.int32)
    iid_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    CH = 25_000_000
    for a in range(0, len(iid_mm), CH):
        ii = np.asarray(iid_mm[a : a + CH])
        pos_v = np.searchsorted(C_vocab, ii)
        ok = (ii > 0) & (pos_v < n_C) & (C_vocab[np.minimum(pos_v, n_C - 1)] == ii)
        if ok.any():
            np.add.at(imp_cnt, pos_v[ok], 1)
    print(f"Accumulated 246.7M imp counts in {time.time()-t0:.1f}s", flush=True)

    # Normalize item type (1..10) and src (0..15) distributions + entropies
    t_f = t_cnt[:, 1:].astype(np.float32)  # 10 types
    t_tot = t_f.sum(1, keepdims=True)
    t_p = t_f / np.maximum(t_tot, 1.0)
    t_norm = t_p / np.maximum(np.linalg.norm(t_p, axis=1, keepdims=True), 1e-6)
    t_ent = -np.sum(t_p * np.log(np.maximum(t_p, 1e-7)), axis=1).astype(np.float32)

    s_f = s_cnt.astype(np.float32)
    s_tot = s_f.sum(1, keepdims=True)
    s_p = s_f / np.maximum(s_tot, 1.0)
    s_norm = s_p / np.maximum(np.linalg.norm(s_p, axis=1, keepdims=True), 1e-6)
    s_ent = -np.sum(s_p * np.log(np.maximum(s_p, 1e-7)), axis=1).astype(np.float32)

    has_h = h_cnt > 0
    mean_hpos = np.where(has_h, h_pos_sum / np.maximum(h_cnt, 1), 0.0).astype(np.float32)
    frac_top16 = np.where(has_h, (h_top16 + 0.3) / (h_cnt + 3.0), 0.0).astype(np.float32)
    late_rat = np.where(has_h, (h_late + 1.0) / (h_cnt + 4.0), 0.0).astype(np.float32)
    hist_over_imp = np.log((h_cnt + 1.0) / (imp_cnt + 5.0)).astype(np.float32)
    tx_over_imp = np.log((h_tx + 0.5) / (imp_cnt + 5.0)).astype(np.float32)

    names = [
        "vel_mean_hpos", "vel_frac_top16", "vel_late_rat", "vel_log_late",
        "vel_hist_over_imp", "vel_tx_over_imp",
        "ui_type_cos", "ui_src_cos", "ui_src_dom_share",
        "item_type_ent", "item_src_ent",
        "s0_rat", "s1_rat", "s2_rat", "s3_rat", "s4_rat",
        "t1_rat", "t2_rat", "t3_rat", "t4_rat",
    ]

    res = {}
    for sp, ci in (("val", v_ci), ("test", t_ci)):
        ms = np.load(NN / sp / "m.npy")
        hs = np.load(NN / sp / "h.npy")
        ht = np.clip(np.load(NN / sp / "history__event_type.npy"), 0, 10)
        hsrc = np.clip(np.load(NN / sp / "history__event_source.npy"), 0, 15)
        n_f = len(ms)
        h_f = np.repeat(np.arange(n_f, dtype=np.int32), hs)
        c_f = np.repeat(np.arange(n_f, dtype=np.int32), ms)

        # User history type (10-d) & src (16-d) distributions per feed!
        u_t = np.zeros((n_f, 10), dtype=np.float32)
        ok_t = ht >= 1
        np.add.at(u_t, (h_f[ok_t], ht[ok_t] - 1), 1.0)
        u_tn = u_t / np.maximum(np.linalg.norm(u_t, axis=1, keepdims=True), 1e-6)

        u_s = np.zeros((n_f, 16), dtype=np.float32)
        np.add.at(u_s, (h_f, hsrc), 1.0)
        u_sn = u_s / np.maximum(np.linalg.norm(u_s, axis=1, keepdims=True), 1e-6)
        u_dom_s = np.argmax(u_s, axis=1)
        u_has_h = (hs > 0)[c_f]

        pos_v = np.searchsorted(C_vocab, ci)
        ok = (ci > 0) & (pos_v < n_C) & (C_vocab[np.minimum(pos_v, n_C - 1)] == ci)
        p = np.where(ok, pos_v, 0)
        has_i = ok & has_h[p]

        ui_tcos = np.where(has_i & u_has_h, (u_tn[c_f] * t_norm[p]).sum(1), 0.0)
        ui_scos = np.where(has_i & u_has_h, (u_sn[c_f] * s_norm[p]).sum(1), 0.0)
        ui_sdom = np.where(has_i & u_has_h, s_p[p, u_dom_s[c_f]], 0.0)

        mat = np.column_stack([
            np.where(has_i, mean_hpos[p], 0.0),
            np.where(has_i, frac_top16[p], 0.0),
            np.where(has_i, late_rat[p], 0.0),
            np.where(has_i, np.log1p(h_late[p]), 0.0),
            np.where(ok, hist_over_imp[p], 0.0),
            np.where(ok, tx_over_imp[p], 0.0),
            ui_tcos, ui_scos, ui_sdom,
            np.where(has_i, t_ent[p], 0.0),
            np.where(has_i, s_ent[p], 0.0),
            np.where(has_i, s_p[p, 0], 0.0),
            np.where(has_i, s_p[p, 1], 0.0),
            np.where(has_i, s_p[p, 2], 0.0),
            np.where(has_i, s_p[p, 3], 0.0),
            np.where(has_i, s_p[p, 4], 0.0),
            np.where(has_i, t_p[p, 0], 0.0),
            np.where(has_i, t_p[p, 1], 0.0),
            np.where(has_i, t_p[p, 2], 0.0),
            np.where(has_i, t_p[p, 3], 0.0),
        ]).astype(np.float32)
        res[sp] = mat
        np.save(OUT / f"{sp}_vel_src.npy", mat)

    (OUT / "feature_names.json").write_text(json.dumps(names, indent=2))

    # Immediate audit over v037!
    V = np.load("runs/v041/val.npz")
    y_v, m_v = V["y"], V["m"]
    s37 = V["s"] + 0.95 * V["b1"] + 1e3 * V["hits"] - 3.0 * V["neg"]
    fit_v, tune_v, late_v = splits()
    r_late = np.repeat(late_v, m_v)
    st = np.r_[0, np.cumsum(m_v)[:-1]]
    ex = np.exp(np.clip(s37 - np.repeat(np.maximum.reduceat(s37, st), m_v), -30, 0))
    pr = ex / np.repeat(np.add.reduceat(ex, st), m_v)
    ky = np.repeat(np.add.reduceat(y_v, st), m_v)
    resid = y_v - pr * ky

    print("\n=== 584M ITEM VELOCITY + USER-ITEM SOURCE/TYPE MATCH AUDIT OVER v037 ===")
    for j, nm in enumerate(names):
        fv, ft = res["val"][:, j].astype(np.float64), res["test"][:, j].astype(np.float64)
        fz = zscore(fv, m_v)
        z_a = (resid * fz).sum() / np.sqrt(((resid * fz) ** 2).sum() + 1e-12)
        z_l = (resid[r_late] * fz[r_late]).sum() / np.sqrt(((resid[r_late] * fz[r_late]) ** 2).sum() + 1e-12)
        print("  %-18s | z=%+6.2fσ (late=%+5.2fσ) | nz v/t=%.3f/%.3f mean v/t=%+.3f/%+.3f std v/t=%.3f/%.3f" % (
            nm, z_a, z_l, (fv != 0).mean(), (ft != 0).mean(), fv.mean(), ft.mean(), fv.std(), ft.std()
        ))
    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
