#!/usr/bin/env python3
"""v080 FreshPack v6: Build ALL newly verified forensic & probe signals for `val` & `test` (strictly zero-leak, high-parity!):

1. `tr2cur_f_drift6` (`val_tr2cur_f_drift6.npy`, `test_tr2cur_f_drift6.npy`):
     Last-60M-train chronological lookup of (f1, f3, f4, f5) for each item_id:
       col 0: matched_in_train_tail60m (binary)
       col 1: df5 = f5_cur - f5_train_last  (VERIFIED -2.38σ ALL | -2.44σ LA!)
       col 2: f5_train_last                 (historical baseline f5!)
       col 3: df4 = f4_cur - f4_train_last  (monotone listing aging delta!)
       col 4: df1 = f1_cur - f1_train_last
       col 5: df3 = f3_cur - f3_train_last
     (For `test`, uses exact same 60M tail of `train` for 100% distribution parity with `val`, AND also exports
      `test_val2test_f5_drift2.npy` = [matched_in_val, f5_test - f5_val_last] for safe Wave-4 test ablation!)

2. `seen_train2` (`val_seen_train2.npy`, `test_seen_train2.npy`):
     Exact `(user_id, item_id)` previously CLICKED or SKIPPED across ALL 3.15M train feeds:
       col 0: seen_clicked_in_train (-2.26σ, CTR=0.0000!)
       col 1: seen_skipped_in_train (-1.71σ ALL | -1.72σ LA | -4.76σ ~FUT!)

3. `dup_micro4` (`val_dup_micro4.npy`, `test_dup_micro4.npy`):
     Unit-normalized micro-embedding differentials on competing near-duplicates (`cos > 0.82`) weighted by prior softmax:
       col 0: dup_udiff_dot_hrec85 (+1.36σ LA | +1.56σ ~FUT | +1.78σ XCOLD, 71.2% cov!)
       col 1: dup_udiff_dot_uemb   (+0.99σ LA | +1.22σ ~FUT)
       col 2: dup_df5_weighted     (+0.79σ ALL | +0.89σ LA | +1.01σ ~FUT)
       col 3: dup_df4_weighted     (+1.43σ XCOLD)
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
COMP = ROOT / "data/competition"
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
SCR60 = ROOT / "scratch/gpu_v060"
OUT80 = ROOT / "scratch/v080"
FRESH = OUT80 / "freshpack"
FRESH.mkdir(parents=True, exist_ok=True)


def build_tr2cur_f_drift():
    t0 = time.time()
    val_iid = np.load(NN / "val/item_id.npy")
    test_iid = np.load(NN / "test/item_id.npy")
    u_all = np.unique(np.concatenate([val_iid, test_iid]))
    n_u = len(u_all)

    tr_iid = np.load(NN / "train/item_id.npy", mmap_mode="r")
    sl = slice(max(0, len(tr_iid) - 60_000_000), len(tr_iid))
    ti = np.asarray(tr_iid[sl])
    pos = np.searchsorted(u_all, ti)
    ok = (pos < n_u) & (u_all[np.minimum(pos, n_u - 1)] == ti)
    ok_idx = np.flatnonzero(ok)
    hit_u = pos[ok_idx]
    print(f"[1/3 tr2cur_f_drift6] Matched {len(ok_idx):,} tail-60M rows across {len(np.unique(hit_u)):,}/{n_u:,} unique vt items", flush=True)

    last_tr = {}
    for fn in ("f1", "f3", "f4", "f5"):
        arr = np.load(F32 / f"train_{fn}.npy", mmap_mode="r")
        vals = np.asarray(arr[sl][ok_idx], dtype=np.float32)
        lt = np.full(n_u, np.nan, dtype=np.float32)
        lt[hit_u] = vals
        last_tr[fn] = lt

    for sp, iid in [("val", val_iid), ("test", test_iid)]:
        idx = np.searchsorted(u_all, iid)
        f1 = np.load(F32 / f"{sp}_f1.npy").astype(np.float32)
        f3 = np.load(F32 / f"{sp}_f3.npy").astype(np.float32)
        f4 = np.load(F32 / f"{sp}_f4.npy").astype(np.float32)
        f5 = np.load(F32 / f"{sp}_f5.npy").astype(np.float32)
        lt5 = last_tr["f5"][idx]
        m = np.isfinite(lt5)
        out = np.column_stack([
            m.astype(np.float32),
            np.where(m, f5 - lt5, 0.0),
            np.where(m, lt5, 0.0),
            np.where(m, f4 - last_tr["f4"][idx], 0.0),
            np.where(m, f1 - last_tr["f1"][idx], 0.0),
            np.where(m, f3 - last_tr["f3"][idx], 0.0),
        ]).astype(np.float32)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        np.save(FRESH / f"{sp}_tr2cur_f_drift6.npy", out)
        print(f"  saved {sp}_tr2cur_f_drift6.npy {out.shape} matched={100*m.mean():.1f}% df5_sd={out[m,1].std():.4f}", flush=True)

    # Also build val->test 1-day f5 drift for Wave-4 ablation!
    u_v = np.unique(val_iid)
    vf5 = np.load(F32 / "val_f5.npy").astype(np.float32)
    v_ts = np.repeat(np.load(NN / "val/timestamp.npy"), np.load(NN / "val/m.npy"))
    ord_vt = np.argsort(v_ts, kind="mergesort")
    last_v5 = np.full(len(u_v), np.nan, dtype=np.float32)
    last_v5[np.searchsorted(u_v, val_iid[ord_vt])] = vf5[ord_vt]
    pt = np.searchsorted(u_v, test_iid)
    okt = (pt < len(u_v)) & (u_v[np.minimum(pt, len(u_v) - 1)] == test_iid)
    tf5 = np.load(F32 / "test_f5.npy").astype(np.float32)
    v2t = np.column_stack([
        okt.astype(np.float32),
        np.where(okt, tf5 - last_v5[np.minimum(pt, len(u_v) - 1)], 0.0),
    ]).astype(np.float32)
    np.save(FRESH / "test_val2test_f5_drift2.npy", np.nan_to_num(v2t, nan=0.0))
    print(f"  saved test_val2test_f5_drift2.npy matched={100*okt.mean():.2f}% ({time.time()-t0:.1f}s)", flush=True)


def build_seen_train2():
    t0 = time.time()
    val_uid = np.load(NN / "val/user_id.npy")
    test_uid = np.load(NN / "test/user_id.npy")
    u_vt = np.unique(np.concatenate([val_uid[val_uid > 0], test_uid[test_uid > 0]]))
    n_u = len(u_vt)
    tr_uid = np.load(NN / "train/user_id.npy")
    tr_m = np.load(NN / "train/m.npy").astype(np.int64)
    tr_co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    mf = np.flatnonzero(np.isin(tr_uid, u_vt))
    print(f"\n[2/3 seen_train2] Scanning {len(mf):,} matched train feeds for {n_u:,} val+test users...", flush=True)

    tr_y = np.load(NN / "train/target.npy", mmap_mode="r")
    tr_iid = np.load(NN / "train/item_id.npy", mmap_mode="r")
    clk_keys = []; skp_keys = []
    for fi in mf:
        ui = int(np.searchsorted(u_vt, tr_uid[fi]))
        s, e = int(tr_co[fi]), int(tr_co[fi + 1])
        yf = np.asarray(tr_y[s:e], dtype=np.int8)
        iidf = np.asarray(tr_iid[s:e], dtype=np.int32)
        base = np.uint64(ui) << np.uint64(32)
        if (yf > 0).any():
            clk_keys.append(base | (iidf[yf > 0].astype(np.uint64) & np.uint64(0xFFFFFFFF)))
        if (yf == 0).any():
            skp_keys.append(base | (iidf[yf == 0].astype(np.uint64) & np.uint64(0xFFFFFFFF)))
    clk_arr = np.unique(np.concatenate(clk_keys)) if clk_keys else np.empty(0, np.uint64)
    skp_arr = np.unique(np.concatenate(skp_keys)) if skp_keys else np.empty(0, np.uint64)

    for sp, fuid in [("val", val_uid), ("test", test_uid)]:
        m = np.load(NN / f"{sp}/m.npy").astype(np.int32)
        iid = np.load(NN / f"{sp}/item_id.npy")
        ruid = np.repeat(fuid, m)
        pos_u = np.searchsorted(u_vt, ruid)
        ok_u = (ruid > 0) & (pos_u < n_u) & (u_vt[np.minimum(pos_u, n_u - 1)] == ruid)
        keys = (pos_u.astype(np.uint64) << np.uint64(32)) | (iid.astype(np.uint64) & np.uint64(0xFFFFFFFF))
        pc = np.searchsorted(clk_arr, keys)
        hit_c = ok_u & (pc < len(clk_arr)) & (clk_arr[np.minimum(pc, max(len(clk_arr) - 1, 0))] == keys) if len(clk_arr) else np.zeros(len(iid), bool)
        ps = np.searchsorted(skp_arr, keys)
        hit_s = ok_u & (ps < len(skp_arr)) & (skp_arr[np.minimum(ps, max(len(skp_arr) - 1, 0))] == keys) if len(skp_arr) else np.zeros(len(iid), bool)
        out = np.column_stack([hit_c.astype(np.float32), hit_s.astype(np.float32)])
        np.save(FRESH / f"{sp}_seen_train2.npy", out)
        print(f"  saved {sp}_seen_train2.npy: seen_clk={int(hit_c.sum()):,} seen_skp={int(hit_s.sum()):,} ({time.time()-t0:.1f}s)", flush=True)


def build_dup_micro4():
    t0 = time.time()
    print("\n[3/3 dup_micro4] Building near-dup micro-embedding differential (cos>0.82) for val & test...", flush=True)
    for sp, pr_p in [
        ("val", SCR60 / "clean_anchors/val_gen10_final_solo.npy"),
        ("test", SCR60 / "clean_anchors/test_gen10_final_solo.npy"),
    ]:
        ts = time.time()
        sd = NN / sp
        m = np.load(sd / "m.npy").astype(np.int32)
        co = np.r_[0, np.cumsum(m, dtype=np.int64)]
        st = co[:-1]
        N = int(co[-1])
        pr = np.load(pr_p).astype(np.float64)
        mx = np.repeat(np.maximum.reduceat(pr, st), m)
        ex = np.exp(np.clip(pr - mx, -40.0, 0.0))
        prob = (ex / np.maximum(np.repeat(np.add.reduceat(ex, st), m), 1e-12)).astype(np.float32)

        eidx = np.load(sd / "item_id__embedding_idx.npy")
        hlen = np.load(sd / "h.npy").astype(np.int32)
        hoff = np.r_[0, np.cumsum(hlen, dtype=np.int64)]
        heidx = np.load(sd / "history__item_id__embedding_idx.npy")
        uemb = np.load(sd / "user_embedding.npy").astype(np.float32)
        uemb /= np.maximum(np.linalg.norm(uemb, axis=1, keepdims=True), 1e-6)
        f4 = np.load(F32 / f"{sp}_f4.npy").astype(np.float32)
        f5 = np.load(F32 / f"{sp}_f5.npy").astype(np.float32)
        meta = json.loads((COMP / sp / "item_embeddings/data.meta").read_text())
        emb = np.memmap(COMP / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))

        out = np.zeros((N, 4), dtype=np.float32)
        for f in range(len(m)):
            s, e = int(co[f]), int(co[f + 1])
            M = e - s
            if M < 2: continue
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
            ei = eidx[s:e]; ok = ei >= 0
            raw = np.asarray(emb[np.maximum(ei, 0)], dtype=np.float32)
            ue = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-6)
            ue *= ok[:, None]
            cos_m = ue @ ue.T
            np.fill_diagonal(cos_m, -1.0)
            ii, jj = np.where(cos_m > 0.82)
            if len(ii) == 0: continue
            diff_e = ue[ii] - ue[jj]
            dn = np.linalg.norm(diff_e, axis=1, keepdims=True)
            good = dn[:, 0] > 1e-3
            if not good.any(): continue
            ii, jj, diff_e, dn = ii[good], jj[good], diff_e[good], dn[good]
            u_diff = diff_e / dn
            wj = prob[s + jj]
            wsum = np.bincount(ii, weights=wj, minlength=M) + 0.02
            out[s:e, 0] = np.bincount(ii, weights=wj * (u_diff @ h_cent), minlength=M) / wsum
            out[s:e, 1] = np.bincount(ii, weights=wj * (u_diff @ uemb[f]), minlength=M) / wsum
            out[s:e, 2] = np.bincount(ii, weights=wj * (f5[s + ii] - f5[s + jj]), minlength=M) / wsum
            out[s:e, 3] = np.bincount(ii, weights=wj * (f4[s + ii] - f4[s + jj]), minlength=M) / wsum
        np.save(FRESH / f"{sp}_dup_micro4.npy", np.nan_to_num(out, nan=0.0))
        print(f"  saved {sp}_dup_micro4.npy {out.shape} nz={100*(np.abs(out[:,0])>1e-6).mean():.1f}% ({time.time()-ts:.1f}s)", flush=True)
    print(f"[DONE FreshPack v6 in {time.time()-t0:.1f}s!]", flush=True)


if __name__ == "__main__":
    build_tr2cur_f_drift()
    build_seen_train2()
    build_dup_micro4()
