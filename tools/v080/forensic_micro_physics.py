#!/usr/bin/env python3
"""15-second micro-physics & hidden-signal audit:
1. Candidate order (`cand_pos = 0..M-1`) inside raw parquet & NN arrays — is it shuffled or informative?
2. Exact float32 micro-jumps in `f5` (`1e-6` precision!) & `f4` across consecutive appearances (y1==1 vs y1==0)
   + Rao z-scores of micro-df5 & sign(df5) & exact-zero df5 ABOVE v060_FINAL!
3. User embedding drift (`uemb_val - uemb_train` for same user_id) & `uemb` norm/quantization!
4. Feed-level timestamp features (time-of-day, time since user's prev feed in train/val, feed density)!
5. Exact check: what fraction of `val` feeds have a near-dup (`cos>0.85`) OR same-cat mistake at rank 1,
   and what is the exact NDCG gap between `v060_FINAL` and `v060_FINAL + FreshPack` (already verified)?
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
SCR60 = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc


def rao_z(x, p, r, m, late_v):
    x = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    epx = np.add.reduceat(p * x, st)
    u_f = np.add.reduceat(r * (x - np.repeat(epx, m)), st)
    z_a = u_f.mean() / max(u_f.std() / np.sqrt(len(u_f)), 1e-12)
    z_l = u_f[late_v].mean() / max(u_f[late_v].std() / np.sqrt(late_v.sum()), 1e-12)
    return z_a, z_l


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A = ctx["A"]
    y_v, m_v = A["y_v"], A["m_v"]
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    st_v = co_v[:-1]
    _, _, late_v = val_splits(str(NN))
    v60_v = fc(np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64), m_v)
    mx = np.repeat(np.maximum.reduceat(v60_v, st_v), m_v)
    ex = np.exp(np.clip(v60_v - mx, -40.0, 0.0))
    p_v = ex / np.maximum(np.repeat(np.add.reduceat(ex, st_v), m_v), 1e-12)
    pc = np.add.reduceat(y_v.astype(np.float64), st_v)
    r_v = y_v.astype(np.float64) / np.maximum(np.repeat(pc, m_v), 1.0) - p_v

    # 1. CANDIDATE POSITION ORDER IN RAW ARRAYS!
    pos_in_feed = (np.arange(len(y_v), dtype=np.int64) - np.repeat(st_v, m_v)).astype(np.float64)
    pct_pos = pos_in_feed / np.maximum(np.repeat(m_v - 1, m_v), 1.0)
    print("=" * 90)
    print("1. CANDIDATE POSITION ORDER IN FEED (0..M-1) CHECK")
    print("=" * 90)
    print(f"  CTR pos==0: {y_v[pos_in_feed==0].mean():.5f} | pos<5: {y_v[pos_in_feed<5].mean():.5f} | "
          f"pos>=50: {y_v[pos_in_feed>=50].mean():.5f} | corr(pct_pos, y)={np.corrcoef(pct_pos, y_v)[0,1]:+.5f} | "
          f"corr(pct_pos, v60)={np.corrcoef(pct_pos, v60_v)[0,1]:+.5f}", flush=True)
    za, zl = rao_z(pct_pos, p_v, r_v, m_v, late_v)
    print(f"  Rao z(pct_pos above v60): ALL={za:+.2f}σ LA={zl:+.2f}σ", flush=True)
    # Check raw parquet ordering too (did artifacts/nn/val sort candidates by anything?)
    import polars as pl
    df0 = pl.read_parquet(ROOT / "data/competition/val/impressions/part-00000-b97f3a7d-a812-46c8-b086-324d0cb671b2-c000.zstd.parquet", columns=["feed_id", "item_id", "target", "f5"])
    p0_y = []; p0_pos = []; p0_f5 = []
    for row in df0.iter_rows():
        t_l = row[2]; f5_l = row[3]
        L = len(t_l)
        if L < 5: continue
        for idx in range(L):
            p0_y.append(t_l[idx]); p0_pos.append(idx / max(L - 1, 1)); p0_f5.append(f5_l[idx])
    p0_y = np.array(p0_y); p0_pos = np.array(p0_pos); p0_f5 = np.array(p0_f5)
    print(f"  [RAW PARQUET part-00000] corr(raw_pos, y)={np.corrcoef(p0_pos, p0_y)[0,1]:+.5f} | "
          f"corr(raw_pos, f5)={np.corrcoef(p0_pos, p0_f5)[0,1]:+.5f} | "
          f"CTR[raw_pos<0.1]={p0_y[p0_pos<0.1].mean():.5f} vs CTR[raw_pos>0.9]={p0_y[p0_pos>0.9].mean():.5f}", flush=True)

    # 2. MICRO-PRECISION FLOAT32 f5 & f4 JUMPS!
    print("\n" + "=" * 90)
    print("2. EXACT FLOAT32 MICRO-JUMPS OF f5 (`1e-6` PRECISION!) & f4 ON CONSECUTIVE SAME-ITEM PAIRS")
    print("=" * 90)
    iid = np.load(NN / "val/item_id.npy")
    ts = np.repeat(np.load(NN / "val/timestamp.npy").astype(np.int64), m_v)
    uid = np.repeat(np.load(NN / "val/user_id.npy"), m_v)
    f4 = np.load(F32 / "val_f4.npy").astype(np.float64)
    f5 = np.load(F32 / "val_f5.npy").astype(np.float64)
    wcp = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)

    ord_it = np.lexsort((ts, iid))
    si = iid[ord_it]; st = ts[ord_it]; su = uid[ord_it]
    sn = (si[:-1] == si[1:]) & (st[1:] > st[:-1]) & (su[:-1] != su[1:])
    i1 = ord_it[:-1][sn]; i2 = ord_it[1:][sn]
    dt = ts[i2] - ts[i1]
    df5 = f5[i2] - f5[i1]
    df4 = f4[i2] - f4[i1]
    y1 = y_v[i1]

    print(f"  dt<=600s: N={(dt<=600).sum()} | exact df5==0: {((dt<=600)&(df5==0)).sum()} | "
          f"micro df5>0: {((dt<=600)&(df5>0)).sum()} (CTR={y1[(dt<=600)&(df5>0)].mean():.4f}) | "
          f"micro df5<0: {((dt<=600)&(df5<0)).sum()} (CTR={y1[(dt<=600)&(df5<0)].mean():.4f})", flush=True)
    for lo, hi, lbl in [(1, 600, "dt<=10m"), (601, 3600, "10m..1h"), (3601, 21600, "1h..6h"), (21601, 86400, "6h..24h")]:
        mk = (dt >= lo) & (dt <= hi)
        print(f"  [{lbl:8s}] exact0: n={(mk&(df5==0)).sum():5d} CTR={y1[mk&(df5==0)].mean():.4f} (p60={p_v[i1[mk&(df5==0)]].mean():.4f}) | "
              f"0<df5<1/62: n={(mk&(df5>0)&(df5<1/62)).sum():5d} CTR={y1[mk&(df5>0)&(df5<1/62)].mean():.4f} (p60={p_v[i1[mk&(df5>0)&(df5<1/62)]].mean():.4f}) | "
              f"df5>=1/62: n={(mk&(df5>=1/62)).sum():5d} CTR={y1[mk&(df5>=1/62)].mean():.4f} (p60={p_v[i1[mk&(df5>=1/62)]].mean():.4f}) | "
              f"-1/62<df5<0: n={(mk&(df5<0)&(df5>-1/62)).sum():5d} CTR={y1[mk&(df5<0)&(df5>-1/62)].mean():.4f} (p60={p_v[i1[mk&(df5<0)&(df5>-1/62)]].mean():.4f})", flush=True)

    # Rao test of micro-df5 & exact-zero df5 ABOVE v060_FINAL!
    df5_r = np.zeros(len(y_v), np.float64); df5_r[i1] = df5
    has_r = np.zeros(len(y_v), bool); has_r[i1] = True
    dt_r = np.zeros(len(y_v), np.float64); dt_r[i1] = dt
    for nm, vec in [
        ("micro_pos_df5 (0<df5<1/62)", (has_r & (df5_r > 0) & (df5_r < 1 / 62)).astype(float)),
        ("micro_neg_df5 (-1/62<df5<0)", (has_r & (df5_r < 0) & (df5_r > -1 / 62)).astype(float)),
        ("exact_zero_df5 (df5==0)", (has_r & (df5_r == 0)).astype(float)),
        ("sign_df5_10m_6h", np.where(has_r & (dt_r > 600) & (dt_r <= 21600), np.sign(df5_r), 0.0)),
        ("log_pos_df5_micro", np.where(has_r & (df5_r > 0), np.log1p(df5_r * 1000.0), 0.0)),
        ("log_neg_df5_micro", np.where(has_r & (df5_r < 0), np.log1p(-df5_r * 1000.0), 0.0)),
    ]:
        za, zl = rao_z(vec, p_v, r_v, m_v, late_v)
        print(f"  Rao {nm:28s}: ALL={za:+5.2f}σ LA={zl:+5.2f}σ", flush=True)

    # 3. USER EMBEDDING DRIFT (`uemb_val - uemb_train` for same user_id!)
    print("\n" + "=" * 90)
    print("3. USER EMBEDDING DRIFT (`uemb_val` vs `uemb_train`) CHECK")
    print("=" * 90)
    u_v = np.load(NN / "val/user_id.npy")
    ue_v = np.load(NN / "val/user_embedding.npy").astype(np.float32)
    u_tr = np.load(NN / "train/user_id.npy")
    # Check overlap of val users in train!
    u_v_pos = np.unique(u_v[u_v > 0])
    m_tr = np.isin(u_tr, u_v_pos)
    print(f"  val unique users={len(u_v_pos):,} | appear in train={len(np.unique(u_tr[m_tr])):,} ({100*len(np.unique(u_tr[m_tr]))/len(u_v_pos):.1f}%)", flush=True)
    # Check if uemb_val differs from last uemb_train for same user!
    tr_idx = np.flatnonzero(m_tr)
    ue_tr_mm = np.load(NN / "train/user_embedding.npy", mmap_mode="r")
    # Map last train occurrence per val user
    pos_u = np.searchsorted(u_v_pos, u_tr[tr_idx])
    last_tr_idx = np.full(len(u_v_pos), -1, dtype=np.int64)
    last_tr_idx[pos_u] = tr_idx
    ok_u = last_tr_idx >= 0
    tr_uemb_matched = np.asarray(ue_tr_mm[last_tr_idx[ok_u]], dtype=np.float32)
    # Compare with first val occurrence of each ok user
    val_first = np.full(len(u_v_pos), -1, dtype=np.int64)
    for fi, uu in enumerate(u_v):
        if uu > 0:
            p = int(np.searchsorted(u_v_pos, uu))
            if val_first[p] < 0: val_first[p] = fi
    v_uemb_matched = ue_v[val_first[ok_u]]
    udiff = np.linalg.norm(v_uemb_matched - tr_uemb_matched, axis=1)
    print(f"  user_emb L2 diff (val vs last train): frac_changed={100*(udiff>0).mean():.2f}% mean={udiff.mean():.2f} p50={np.median(udiff):.2f}", flush=True)
    # Wait: if user_emb drifted (u_cur - u_train), does `dot(cand_emb, u_cur - u_train)` predict clicks ABOVE v060_FINAL?!
    # Compute du = u_cur - u_train for all val feeds!
    du_feed = np.zeros((len(u_v), 128), dtype=np.float32)
    du_norm = np.zeros(len(u_v), dtype=np.float32)
    # Build lookup u_v_pos -> last_tr_uemb
    tr_lu = np.zeros((len(u_v_pos), 128), dtype=np.float32)
    tr_lu[ok_u] = tr_uemb_matched
    has_tu = np.zeros(len(u_v), bool)
    for fi, uu in enumerate(u_v):
        if uu > 0:
            p = int(np.searchsorted(u_v_pos, uu))
            if ok_u[p]:
                d = ue_v[fi] - tr_lu[p]
                nrm = float(np.linalg.norm(d))
                if nrm > 1e-3:
                    du_feed[fi] = d / nrm
                    du_norm[fi] = nrm
                    has_tu[fi] = True
    import json
    meta = json.loads((ROOT / "data/competition/val/item_embeddings/data.meta").read_text())
    emb_v = np.memmap(ROOT / "data/competition/val/item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))
    ve = np.load(NN / "val/item_id__embedding_idx.npy")
    dot_du = np.zeros(len(y_v), np.float64)
    dot_du_raw = np.zeros(len(y_v), np.float64)
    for f in range(len(m_v)):
        if not has_tu[f]: continue
        s, e = int(co_v[f]), int(co_v[f + 1])
        ei = ve[s:e]; ok = ei >= 0
        em = np.asarray(emb_v[np.maximum(ei, 0)], dtype=np.float32)
        em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
        em *= ok[:, None]
        d = em @ du_feed[f]
        dot_du[s:e] = d
        dot_du_raw[s:e] = d * np.log1p(du_norm[f])
    za1, zl1 = rao_z(dot_du, p_v, r_v, m_v, late_v)
    za2, zl2 = rao_z(dot_du_raw, p_v, r_v, m_v, late_v)
    print(f"  [USER EMBEDDING DRIFT `dot(e_cand, du_user)` ABOVE v060_FINAL!] nz={100*has_tu.mean():.1f}% feeds: "
          f"unit ALL={za1:+5.2f}σ LA={zl1:+5.2f}σ | mag-weighted ALL={za2:+5.2f}σ LA={zl2:+5.2f}σ", flush=True)

    print(f"\n[DONE in {time.time()-t0:.1f}s!]", flush=True)


if __name__ == "__main__":
    main()
