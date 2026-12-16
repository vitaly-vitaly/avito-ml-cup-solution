#!/usr/bin/env python3
"""LIGHTNING FORENSIC PROBE FOR +0.001..+0.003 STRUCTURAL BREAKTHROUGHS DIRECTLY ON TOP OF LIVE LB 0.4037038!

Tests 5 first-principles goldmines strictly against our LIVE LB 0.4037038 champion (`b0`):
  A. Transductive Cross-User `val`/`test` History Clicks (u' != u, split into ALL vs STRICTLY FUTURE t_h > t_feed!)
  B. Same-User Future History Intent (`H_later \\ H_cur` semantic & category transfer, excluding exact item hit!)
  C. Raw `item_id` / `user_id` / `feed_id` monotonicity & age physics vs `st_ic == 0` and residual click `y - p(b0)`!
  D. Semantic / Category / Embedding-kNN Propagation of Counter-Physics (`v18_lgb`) from `has_fut` -> `~has_fut` items!
  E. Greedy Near-Dup Diversity Reranking / Feed-Level Calibration & Exact `E[NDCG]` Ceiling on top of `b0`!
"""
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
OUT = ROOT / "scratch/v080"
GPU = OUT / "gpu_outputs"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc
from tools.plateau_lib import paired

t0 = time.time()
ctx = load_all_assets()
A, B = ctx["A"], ctx["B"]
y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
has_v = A["has_v"] > 0.5
fr_v = np.load(NN / "val/st_ic.npy") == 0
_, _, late_v = val_splits(str(NN))
co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
st_v = co_v[:-1]
nofut_f = np.add.reduceat(has_v.astype(np.int32), st_v) == 0
xcold_f = (np.add.reduceat(fr_v.astype(np.float64), st_v) / m_v) >= 0.50

# Load LIVE LB 0.4037038 predictions & compute exact residual r = y_norm - p(b0)
b0_v = fc(np.load(OUT / "candidates/val_v080_pregpu_eqqsm_hgate.npy").astype(np.float64), m_v)
nd_b0 = ndcg_by_group(y_v, b0_v, m_v, (None,))["ndcg"]
q_b0 = qsm_loss_np(b0_v, y_v, m_v, m_v > 0)
ql_b0 = qsm_loss_np(b0_v, y_v, m_v, late_v)

mx = np.repeat(np.maximum.reduceat(b0_v, st_v), m_v)
ex = np.exp(b0_v - mx)
p_b0 = ex / np.repeat(np.add.reduceat(ex, st_v), m_v)
pos_f = np.add.reduceat(y_v.astype(np.float64), st_v)
has_pos = pos_f > 0
y_norm = np.where(np.repeat(has_pos, m_v), y_v / np.maximum(np.repeat(pos_f, m_v), 1.0), 0.0)
resid = np.where(np.repeat(has_pos, m_v), y_norm - p_b0, 0.0)

def rao_and_lift(name, feat, mask_r=None):
    x = np.nan_to_num(feat.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    # Within-feed center
    mu = np.repeat(np.add.reduceat(x, st_v) / m_v, m_v)
    xc = x - mu
    sd = max(float(xc.std()), 1e-12)
    xz = xc / sd
    if mask_r is not None:
        xz = np.where(mask_r, xz, 0.0)
    # Per-feed Rao score = sum_{i in f} resid_i * xz_i
    g_f = np.add.reduceat(resid * xz, st_v)
    g_pos = g_f[has_pos]
    z_rao = float(g_pos.mean() / max(g_pos.std() / np.sqrt(len(g_pos)), 1e-12))
    # Quick optimal 1-param linear step test (+sign)
    sgn = 1.0 if z_rao >= 0 else -1.0
    best = None
    for alpha in (0.01, 0.03, 0.06, 0.12, 0.25, 0.45):
        sv = b0_v + (sgn * alpha) * xz
        q = qsm_loss_np(sv, y_v, m_v, m_v > 0)
        if best is None or q < best[0]:
            best = (q, sgn * alpha, sv)
    q_opt, a_opt, sv_opt = best
    nd = ndcg_by_group(y_v, sv_opt, m_v, (None,))["ndcg"]
    da, se = paired(nd - nd_b0, cluster=cl)
    ql = qsm_loss_np(sv_opt, y_v, m_v, late_v)
    print(f"  {name:42s} | RaoZ={z_rao:+6.2f} | a*={a_opt:+.2f} | dALL={da:+.5f}±{se:.5f} dLA={nd[late_v].mean()-nd_b0[late_v].mean():+.5f} d~F={nd[nofut_f].mean()-nd_b0[nofut_f].mean():+.5f} dXC={nd[xcold_f].mean()-nd_b0[xcold_f].mean():+.5f} | dQ={q_opt-q_b0:+.5f} dQl={ql-ql_b0:+.5f}", flush=True)

print(f"=== BASE LIVE_0.4037038: ALL={nd_b0.mean():.5f} LA={nd_b0[late_v].mean():.5f} Q={q_b0:.5f} Ql={ql_b0:.5f} ===\n", flush=True)

# -------------------------------------------------------------------------
# GOLDMINE A: TRANSDUCTIVE CROSS-USER HISTORY CLICKS INSIDE VAL (AND CHECK TEST COVERAGE!)
# -------------------------------------------------------------------------
print("=== [GOLDMINE A] Transductive Cross-User History Clicks inside VAL/TEST (u' != u!) ===", flush=True)
def inspect_split_hist_coverage(sp):
    sd = NN / sp
    m = np.load(sd / "m.npy")
    h = np.load(sd / "h.npy")
    uid = np.load(sd / "user_id.npy")
    fid = np.load(sd / "feed_id.npy")
    iid = np.load(sd / "item_id.npy")
    hi = np.load(sd / "history__item_id.npy")
    het = np.load(sd / "history__event_type.npy")
    hes = np.load(sd / "history__event_source.npy")
    # Also check timestamps!
    ts_files = [p.name for p in sd.glob("*time*")] + [p.name for p in sd.glob("*ts*")] + [p.name for p in sd.glob("*day*")]
    # Count unique users appearing in each item's history across the ENTIRE split
    # Build mapping: item_id -> (all_hist_cnt, feed_click_cnt, contact_cnt, unique_users_in_hist)
    # Exclude same user cleanly by tracking sum(all) and subtracting self!
    u_of_h = np.repeat(uid, h)
    # Map item_id to compact index among candidate items in this split
    uniq_c, inv_c = np.unique(iid, return_inverse=True)
    pos_h = np.searchsorted(uniq_c, hi)
    in_c = (pos_h < len(uniq_c))
    pos_h_safe = np.where(in_c, pos_h, 0)
    in_c &= (uniq_c[pos_h_safe] == hi)
    idx_h = pos_h_safe[in_c]
    u_h = u_of_h[in_c]
    et_h = het[in_c]
    es_h = hes[in_c]
    f_of_h = np.repeat(np.arange(len(m), dtype=np.int32), h)[in_c]

    # Total counts per candidate item
    cnt_all = np.bincount(idx_h, minlength=len(uniq_c)).astype(np.float64)
    cnt_es1 = np.bincount(idx_h, weights=(es_h == 1).astype(np.float64), minlength=len(uniq_c))
    cnt_tx  = np.bincount(idx_h, weights=(et_h > 1).astype(np.float64), minlength=len(uniq_c))
    # Subtract SAME-user occurrences (strictly u' != u!)
    # Check exact (user_id, cand_idx) match using sorted keys
    cand_u = np.repeat(uid, m)
    # Only subtract when uid > 0 (for uid==0 anonymous, subtract only same feed!)
    k_h = np.where(u_h > 0, u_h.astype(np.int64) * 10_000_000 + idx_h, -(f_of_h.astype(np.int64) + 1) * 10_000_000 - idx_h)
    k_c = np.where(cand_u > 0, cand_u.astype(np.int64) * 10_000_000 + inv_c, -(np.repeat(np.arange(len(m), dtype=np.int64), m) + 1) * 10_000_000 - inv_c)
    uk_h, uk_inv = np.unique(k_h, return_inverse=True)
    self_all_u = np.bincount(uk_inv).astype(np.float64)
    self_es1_u = np.bincount(uk_inv, weights=(es_h == 1).astype(np.float64))
    self_tx_u  = np.bincount(uk_inv, weights=(et_h > 1).astype(np.float64))
    p_c = np.searchsorted(uk_h, k_c)
    hit_self = (p_c < len(uk_h))
    p_cs = np.where(hit_self, p_c, 0)
    hit_self &= (uk_h[p_cs] == k_c)

    other_all = cnt_all[inv_c] - np.where(hit_self, self_all_u[p_cs], 0.0)
    other_es1 = cnt_es1[inv_c] - np.where(hit_self, self_es1_u[p_cs], 0.0)
    other_tx  = cnt_tx[inv_c]  - np.where(hit_self, self_tx_u[p_cs], 0.0)

    # Also check STRICTLY LATER feed_id (proxy for future time if feed_id is chrono or use ts if exists!)
    # Check what timestamp files exist!
    fr = np.load(sd / "st_ic.npy") == 0
    print(f"  [{sp}] ts_files={ts_files} | n_cand={len(iid):,} n_hist={len(hi):,} | other_all>0: {100*(other_all>0).mean():.2f}% (fresh: {100*(other_all[fr]>0).mean():.2f}%) | other_es1>0: {100*(other_es1>0).mean():.2f}% | other_tx>0: {100*(other_tx>0).mean():.2f}%", flush=True)
    return other_all, other_es1, other_tx, cnt_all[inv_c], hit_self

oa_v, oe1_v, otx_v, _, hs_v = inspect_split_hist_coverage("val")
oa_t, oe1_t, otx_t, _, hs_t = inspect_split_hist_coverage("test")
rao_and_lift("A1. log1p(other_users_hist_ALL)", np.log1p(np.maximum(oa_v, 0.0)))
rao_and_lift("A2. log1p(other_users_hist_ES1_feedck)", np.log1p(np.maximum(oe1_v, 0.0)))
rao_and_lift("A3. log1p(other_users_hist_TX_contact)", np.log1p(np.maximum(otx_v, 0.0)))
rao_and_lift("A4. log1p(other_es1) on ~FUT ONLY", np.log1p(np.maximum(oe1_v, 0.0)), ~has_v)
rao_and_lift("A5. log1p(other_all) on FRESH ONLY", np.log1p(np.maximum(oa_v, 0.0)), fr_v)
rao_and_lift("A6. log1p(other_tx) on ~FUT ONLY", np.log1p(np.maximum(otx_v, 0.0)), ~has_v)

# -------------------------------------------------------------------------
# GOLDMINE C: RAW item_id / user_id / feed_id MONOTONICITY & AGE PHYSICS
# -------------------------------------------------------------------------
print("\n=== [GOLDMINE C] Raw item_id / user_id / feed_id Age & Structure Physics ===", flush=True)
iid_v = np.load(NN / "val/item_id.npy").astype(np.float64)
iid_t = np.load(NN / "test/item_id.npy").astype(np.float64)
uid_v = np.load(NN / "val/user_id.npy").astype(np.float64)
stic_v = np.load(NN / "val/st_ic.npy").astype(np.float64)
print(f"  val item_id: min={iid_v.min():.0f} max={iid_v.max():.0f} corr(iid, fresh)={np.corrcoef(iid_v, fr_v)[0,1]:+.4f} corr(iid, log1p(stic))={np.corrcoef(iid_v, np.log1p(stic_v))[0,1]:+.4f}")
print(f"  test item_id: min={iid_t.min():.0f} max={iid_t.max():.0f} corr(iid, fresh)={np.corrcoef(iid_t, np.load(NN/'test/st_ic.npy')==0)[0,1]:+.4f}")
rao_and_lift("C1. raw item_id (within-feed)", iid_v)
rao_and_lift("C2. log1p(item_id) on FRESH ONLY", np.log1p(np.maximum(iid_v, 0.0)), fr_v)

# Check raw competition parquet schema & exact NN files!
print("\n=== [GOLDMINE B] Same-User Multi-Feed Future History Semantic Intent (H_later \\ H_cur, excl exact hit!) ===", flush=True)
import polars as pl
val_pqs = sorted((ROOT / "data/competition/val").rglob("*.parquet"))
if val_pqs:
    print(f"  Raw competition parquet ({val_pqs[0].name}): {list(pl.scan_parquet(val_pqs[0]).collect_schema().keys())}", flush=True)
print("  NN/val files:", sorted([p.name for p in (NN / "val").glob("*.npy")]), flush=True)

# Exact Goldmine B test: for users with >= 2 feeds in val/test, compute semantic cosine & cat match to STRICTLY LATER feeds' NEW history items (H_later \ H_cur, EXCLUDING exact hits_v)!
ts_v = np.load(NN / "val/timestamp.npy").astype(np.int64)
uid_v_i = np.load(NN / "val/user_id.npy").astype(np.int64)
h_v = np.load(NN / "val/h.npy").astype(np.int32)
ho_v = np.r_[0, np.cumsum(h_v, dtype=np.int64)]
hi_v = np.load(NN / "val/history__item_id.npy")
hei_v = np.load(NN / "val/history__item_id__embedding_idx.npy").astype(np.int64)
hcat_v = np.load(NN / "val/history__category_id.npy").astype(np.int32)
het_v = np.load(NN / "val/history__event_type.npy")
iid_v_i = np.load(NN / "val/item_id.npy")
ei_v = np.load(NN / "val/item_id__embedding_idx.npy").astype(np.int64)
cat_v = np.load(NN / "val/category_id.npy").astype(np.int32)
d_emb = ROOT / "data/competition/val/item_embeddings"
meta = json.loads((d_emb / "data.meta").read_text())
emb = np.memmap(d_emb / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))

# Group feeds by user_id > 0 sorted by timestamp
from collections import defaultdict
u2f = defaultdict(list)
for f_i in range(len(m_v)):
    if uid_v_i[f_i] > 0:
        u2f[int(uid_v_i[f_i])].append((int(ts_v[f_i]), f_i))
for sp in ("val", "test"):
    u = np.load(NN / f"{sp}/user_id.npy")
    uu, cc = np.unique(u[u > 0], return_counts=True)
    multi_u = set(uu[cc >= 2].tolist())
    n_mf = sum(1 for x in u if x in multi_u)
    print(f"  [{sp}] feeds={len(u):,} anon={(u==0).sum():,} multi-feed users={len(multi_u):,} covering {n_mf:,} feeds ({100*n_mf/len(u):.2f}%)", flush=True)

fut_u_cos = np.zeros(len(y_v), dtype=np.float64)
fut_u_cat = np.zeros(len(y_v), dtype=np.float64)
fut_u_hit_nonov = np.zeros(len(y_v), dtype=np.float64)
n_act_feeds = 0
hits_v_m = A["hits_v"] > 0.5
for u_id, flist in u2f.items():
    if len(flist) < 2:
        continue
    flist.sort()
    for idx_k in range(len(flist) - 1):
        t_cur, f_cur = flist[idx_k]
        cur_set = set(hi_v[ho_v[f_cur]:ho_v[f_cur + 1]].tolist())
        # Collect ALL NEW history items from strictly later feeds of this same user!
        new_eidx, new_cats, new_iids = [], [], set()
        for t_lat, f_lat in flist[idx_k + 1:]:
            if t_lat <= t_cur:
                continue
            hs, he = int(ho_v[f_lat]), int(ho_v[f_lat + 1])
            for j in range(hs, he):
                it = int(hi_v[j])
                if it not in cur_set and it not in new_iids:
                    new_iids.add(it)
                    new_cats.append(int(hcat_v[j]))
                    if hei_v[j] >= 0:
                        new_eidx.append(int(hei_v[j]))
        if not new_iids:
            continue
        s, e = int(co_v[f_cur]), int(co_v[f_cur + 1])
        c_iids = iid_v_i[s:e]
        # Exclude exact item hit (already handled by hits_v!) to test PURE semantic/category intent!
        exact_m = np.array([int(x) in new_iids for x in c_iids], dtype=bool)
        if exact_m.any():
            fut_u_hit_nonov[s:e] = (exact_m & (~hits_v_m[s:e])).astype(np.float64)
        n_act_feeds += 1
        cat_set = set(new_cats)
        fut_u_cat[s:e] = np.where(~exact_m, [1.0 if int(c) in cat_set else 0.0 for c in cat_v[s:e]], 0.0)
        if new_eidx:
            he_m = np.asarray(emb[np.array(new_eidx)], dtype=np.float32)
            he_m /= np.maximum(np.linalg.norm(he_m, axis=1, keepdims=True), 1e-6)
            ce_i = ei_v[s:e]
            ok = (ce_i >= 0) & (~exact_m)
            cm = np.asarray(emb[np.maximum(ce_i, 0)], dtype=np.float32)
            cm /= np.maximum(np.linalg.norm(cm, axis=1, keepdims=True), 1e-6)
            sims = (cm @ he_m.T).max(axis=1)
            fut_u_cos[s:e] = np.where(ok, sims, 0.0)

print(f"  [GOLDMINE B] Active multi-feed val feeds w/ future new history = {n_act_feeds:,} ({100*n_act_feeds/len(m_v):.2f}%), new non-hits_v exact matches={(fut_u_hit_nonov>0).sum()}", flush=True)
rao_and_lift("B1. same-user FUTURE hist max_cos (!hit)", fut_u_cos)
rao_and_lift("B2. same-user FUTURE hist same_cat(!hit)", fut_u_cat)
rao_and_lift("B3. same-user FUTURE hist cos>0.75(!hit)", np.maximum(fut_u_cos - 0.70, 0.0))

# Also test STRICTLY FUTURE cross-user history clicks (t_feed_other > t_feed_cur)!
print("\n=== [GOLDMINE A-FUTURE] Strictly Future Cross-User History Clicks (t_h_feed > t_cur!) ===", flush=True)
f_ts_v = ts_v
uniq_c, inv_c = np.unique(iid_v_i, return_inverse=True)
pos_h = np.searchsorted(uniq_c, hi_v)
in_c = (pos_h < len(uniq_c))
pos_hs = np.where(in_c, pos_h, 0)
in_c &= (uniq_c[pos_hs] == hi_v)
f_of_h = np.repeat(np.arange(len(m_v), dtype=np.int32), h_v)[in_c]
t_of_h = f_ts_v[f_of_h]
u_of_h = uid_v_i[f_of_h]
idx_h = pos_hs[in_c]
es_h = np.load(NN / "val/history__event_source.npy")[in_c]
et_h = het_v[in_c]
# Build per-item sorted list of (t_of_h, u_of_h, es_h, et_h)
order_ih = np.lexsort((t_of_h, idx_h))
idx_hs = idx_h[order_ih]; t_hs = t_of_h[order_ih]; u_hs = u_of_h[order_ih]; es_hs = es_h[order_ih]; et_hs = et_h[order_ih]
starts_i = np.searchsorted(idx_hs, np.arange(len(uniq_c)))
ends_i = np.searchsorted(idx_hs, np.arange(len(uniq_c)), side="right")
cand_f = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
cand_t = f_ts_v[cand_f]; cand_u = uid_v_i[cand_f]
fut_xh_all = np.zeros(len(y_v), dtype=np.float64)
fut_xh_es1 = np.zeros(len(y_v), dtype=np.float64)
fut_xh_tx  = np.zeros(len(y_v), dtype=np.float64)
for r in range(len(y_v)):
    ic = inv_c[r]
    a_i, b_i = starts_i[ic], ends_i[ic]
    if a_i == b_i:
        continue
    # Strictly future feed AND different user!
    tc = cand_t[r]; uc = cand_u[r]
    # binary search for t > tc inside [a_i, b_i)
    lo = a_i + np.searchsorted(t_hs[a_i:b_i], tc, side="right")
    if lo < b_i:
        us = u_hs[lo:b_i]
        m_o = (us != uc) if uc > 0 else np.ones(b_i - lo, dtype=bool)
        if m_o.any():
            fut_xh_all[r] = m_o.sum()
            fut_xh_es1[r] = (m_o & (es_hs[lo:b_i] == 1)).sum()
            fut_xh_tx[r]  = (m_o & (et_hs[lo:b_i] > 1)).sum()
print(f"  [val] Strictly-future cross-user hist>0: all={100*(fut_xh_all>0).mean():.2f}% es1={100*(fut_xh_es1>0).mean():.2f}% tx={100*(fut_xh_tx>0).mean():.2f}%", flush=True)
rao_and_lift("AF1. log1p(FUTURE cross-user hist ALL)", np.log1p(fut_xh_all))
rao_and_lift("AF2. log1p(FUTURE cross-user hist ES1)", np.log1p(fut_xh_es1))
rao_and_lift("AF3. log1p(FUTURE cross-user hist TX)", np.log1p(fut_xh_tx))
rao_and_lift("AF4. log1p(FUTURE x-user ES1) ~FUT ONLY", np.log1p(fut_xh_es1), ~has_v)
rao_and_lift("AF5. log1p(FUTURE x-user ALL) FRESH ONLY", np.log1p(fut_xh_all), fr_v)

# -------------------------------------------------------------------------
# GOLDMINE D: SEMANTIC / EMBEDDING-kNN PROPAGATION OF COUNTER-PHYSICS (v18_lgb) WITHIN FEED & ACROSS SPLIT!
# -------------------------------------------------------------------------
print("\n=== [GOLDMINE D] Semantic Propagation of CP_LG_v18 to ~FUT / Fresh Items ===", flush=True)
v18 = np.load(GPU / "cplg_v18_gpu/val_v18_lgb_qsm.npy").astype(np.float64)
v18_h = np.where(has_v, v18, 0.0)

prop_cos = np.zeros(len(y_v), dtype=np.float64)
prop_max = np.zeros(len(y_v), dtype=np.float64)
prop_cat = np.zeros(len(y_v), dtype=np.float64)
for f in range(len(m_v)):
    s, e = int(co_v[f]), int(co_v[f + 1])
    hf = has_v[s:e]
    if not hf.any():
        continue
    cp_f = v18_h[s:e]
    eif = ei_v[s:e]
    ok = eif >= 0
    em = np.asarray(emb[np.maximum(eif, 0)], dtype=np.float32)
    em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
    em *= ok[:, None].astype(np.float32)
    cm = em @ em.T
    np.fill_diagonal(cm, 0.0)
    # Weight only from OTHER items with has_fut!
    w_cos = np.maximum(cm - 0.65, 0.0) * hf[None, :]
    den = w_cos.sum(axis=1)
    prop_cos[s:e] = np.where(den > 1e-6, (w_cos @ cp_f) / np.maximum(den, 1e-6), 0.0)
    # Nearest has_fut neighbor's CP * cos
    cm_h = np.where(hf[None, :], cm, -1.0)
    best_j = np.argmax(cm_h, axis=1)
    best_c = cm_h[np.arange(e - s), best_j]
    prop_max[s:e] = np.where(best_c > 0.72, best_c * cp_f[best_j], 0.0)
    # Same-category mean CP of other has_fut items
    cf = cat_v[s:e]
    sc_m = (cf[:, None] == cf[None, :]) & (~np.eye(e - s, dtype=bool)) & hf[None, :]
    dc = sc_m.sum(axis=1)
    prop_cat[s:e] = np.where(dc > 0, (sc_m @ cp_f) / np.maximum(dc, 1.0), 0.0)

rao_and_lift("D1. in-feed cos>0.65 CP prop (ALL)", prop_cos)
rao_and_lift("D2. in-feed cos>0.65 CP prop (~FUT ONLY)", prop_cos, ~has_v)
rao_and_lift("D3. in-feed top1-NN cos>0.72 CP (~FUT)", prop_max, ~has_v)
rao_and_lift("D4. in-feed same-cat CP prop (~FUT)", prop_cat, ~has_v)

# -------------------------------------------------------------------------
# GOLDMINE E: GREEDY NEAR-DUP DIVERSITY / CALIBRATION / EXACT E[NDCG] CHECK ON TOP OF b0!
# -------------------------------------------------------------------------
print("\n=== [GOLDMINE E] Greedy Top-15 Near-Dup Diversity Reranking & Softmax-Temp Calibration on b0 ===", flush=True)
# Test greedy diversification on Top-20: penalize choosing item j if cos(j, already_picked) > thresh!
for lam, thr in [(0.15, 0.88), (0.30, 0.88), (0.50, 0.88), (0.30, 0.80), (-0.25, 0.88)]:
    sc_div = b0_v.copy()
    for f in range(len(m_v)):
        s, e = int(co_v[f]), int(co_v[f + 1])
        M = e - s
        kk = min(M, 20)
        bf = b0_v[s:e]
        ord_f = np.argsort(-bf, kind="mergesort")[:kk]
        sel = s + ord_f
        eif = ei_v[sel]
        ok = eif >= 0
        em = np.asarray(emb[np.maximum(eif, 0)], dtype=np.float32)
        em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
        em *= ok[:, None].astype(np.float32)
        cm = em @ em.T
        picked = []
        rem = list(range(kk))
        bs = bf[ord_f].copy()
        new_order = []
        for _ in range(kk):
            best_i, best_v = None, -1e18
            for idx in rem:
                pen = 0.0
                if picked:
                    mx_c = max(cm[idx, p] for p in picked)
                    if mx_c > thr:
                        pen = lam * (mx_c - thr) / (1.0 - thr)
                val = bs[idx] - pen
                if val > best_v:
                    best_v = val; best_i = idx
            picked.append(best_i); rem.remove(best_i); new_order.append(best_i)
        # Re-assign strictly decreasing scores among top-kk preserving tie-free order!
        sorted_bs = np.sort(bs)[::-1]
        for r, idx in enumerate(new_order):
            sc_div[sel[idx]] = sorted_bs[r]
    nd_d = ndcg_by_group(y_v, sc_div, m_v, (None,))["ndcg"]
    da, se = paired(nd_d - nd_b0, cluster=cl)
    print(f"  E. Greedy div lam={lam:+.2f} thr={thr:.2f} | dALL={da:+.5f}±{se:.5f} dLA={nd_d[late_v].mean()-nd_b0[late_v].mean():+.5f}", flush=True)

print(f"\n[PROBE DONE in {time.time()-t0:.1f}s!]", flush=True)
