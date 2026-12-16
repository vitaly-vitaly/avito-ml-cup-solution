#!/usr/bin/env python3
"""20-SECOND ULTRA-FORENSIC PROBE FOR HIDDEN +0.001..+0.003 STRUCTURAL GOLDMINES!
Checks:
  1. Future Counter-Physics on f1, f2, f3, f4 (do f1..f4 change between t1 < t2 for same item_id? Rao-Z on top of LIVE 0.4037038!)
  2. Exact (user_id, item_id) repeat-exposure in train (clicked vs skipped!) AND earlier val/test feed repeat-exposure!
  3. Exact user_id / item_id overlap between train (3.15M feeds) and val/test + global16 contents!
  4. Exact residual error anatomy of LIVE_LB_0.4037038 across slices (where are the biggest NDCG losses hiding?)!
  5. Exact timestamp / hour-of-day / feed-density / inter-feed dt signals!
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
h_v = np.load(NN / "val/h.npy")
_, _, late_v = val_splits(str(NN))
co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
st_v = co_v[:-1]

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
    mu = np.repeat(np.add.reduceat(x, st_v) / m_v, m_v)
    xc = x - mu
    sd = max(float(xc.std()), 1e-12)
    xz = xc / sd
    if mask_r is not None:
        xz = np.where(mask_r, xz, 0.0)
    g_f = np.add.reduceat(resid * xz, st_v)
    g_pos = g_f[has_pos]
    z_rao = float(g_pos.mean() / max(g_pos.std() / np.sqrt(len(g_pos)), 1e-12))
    sgn = 1.0 if z_rao >= 0 else -1.0
    best = None
    for alpha in (0.01, 0.03, 0.08, 0.16, 0.30):
        sv = b0_v + (sgn * alpha) * xz
        q = qsm_loss_np(sv, y_v, m_v, m_v > 0)
        if best is None or q < best[0]:
            best = (q, sgn * alpha, sv)
    q_opt, a_opt, sv_opt = best
    nd = ndcg_by_group(y_v, sv_opt, m_v, (None,))["ndcg"]
    da, se = paired(nd - nd_b0, cluster=cl)
    ql = qsm_loss_np(sv_opt, y_v, m_v, late_v)
    print(f"  {name:42s} | RaoZ={z_rao:+6.2f} | a*={a_opt:+.2f} | dALL={da:+.5f}±{se:.5f} dLA={nd[late_v].mean()-nd_b0[late_v].mean():+.5f} | dQ={q_opt-q_b0:+.5f} dQl={ql-ql_b0:+.5f}", flush=True)

# 1. FUTURE COUNTER-PHYSICS ON f1, f2, f3, f4, f5 (DO f1..f4 CHANGE BETWEEN t1 < t2?!)
print("=== [1] FUTURE COUNTER-PHYSICS ON f1, f2, f3, f4, f5 (t1 < t2 FOR SAME item_id IN VAL!) ===", flush=True)
iid_v = np.load(NN / "val/item_id.npy")
ts_v = np.repeat(np.load(NN / "val/timestamp.npy").astype(np.int64), m_v)
f_arrs = [np.load(f"/data/avito_v042/f32/val_f{k}.npy").astype(np.float64) for k in range(1, 6)]
# Sort by (item_id, timestamp)
order = np.lexsort((ts_v, iid_v))
iid_s = iid_v[order]
ts_s = ts_v[order]
same_next = np.zeros(len(iid_v), dtype=bool)
same_next[:-1] = (iid_s[:-1] == iid_s[1:]) & (ts_s[1:] > ts_s[:-1])
dt_next = np.zeros(len(iid_v), dtype=np.float64)
dt_next[:-1] = np.where(same_next[:-1], ts_s[1:] - ts_s[:-1], 0.0)
inv_ord = np.empty_like(order)
inv_ord[order] = np.arange(len(order))

for k in range(5):
    fk_s = f_arrs[k][order]
    df_s = np.zeros(len(iid_v), dtype=np.float64)
    df_s[:-1] = np.where(same_next[:-1], fk_s[1:] - fk_s[:-1], 0.0)
    # Also check LAST occurrence minus current!
    df_orig = df_s[inv_ord]
    has_nxt = same_next[inv_ord]
    n_chg = int((np.abs(df_orig[has_nxt]) > 1e-6).sum())
    print(f"  f{k+1}: next_fut_rows={has_nxt.sum():,} | changed(>1e-6)={n_chg:,} ({100*n_chg/max(has_nxt.sum(),1):.2f}%) | mean|df|={np.abs(df_orig[has_nxt]).mean():.6f} max|df|={np.abs(df_orig[has_nxt]).max():.4f}", flush=True)
    if n_chg > 100:
        rao_and_lift(f"1.{k+1} next_fut df{k+1} (all)", df_orig)
        rao_and_lift(f"1.{k+1}b next_fut sign(df{k+1})", np.sign(df_orig))
        rao_and_lift(f"1.{k+1}c next_fut df{k+1} (dt>600s)", np.where(dt_next[inv_ord] > 600, df_orig, 0.0))

# Also check if f1..f4 EVER change when f5 DOES NOT change (or when dt <= 600s)!
df5_o = np.zeros(len(iid_v), dtype=np.float64); df5_o[:-1] = np.where(same_next[:-1], f_arrs[4][order][1:] - f_arrs[4][order][:-1], 0.0); df5_o = df5_o[inv_ord]
for k in range(4):
    fk_s = f_arrs[k][order]
    df_s = np.zeros(len(iid_v), dtype=np.float64); df_s[:-1] = np.where(same_next[:-1], fk_s[1:] - fk_s[:-1], 0.0)
    df_o = df_s[inv_ord]
    m_f5z = same_next[inv_ord] & (np.abs(df5_o) <= 1e-6) & (np.abs(df_o) > 1e-6)
    if m_f5z.sum() > 100:
        print(f"  f{k+1} changes while df5==0: {m_f5z.sum():,} rows | click rate df>0={y_v[m_f5z & (df_o>0)].mean():.4f} vs df<0={y_v[m_f5z & (df_o<0)].mean():.4f}", flush=True)
        rao_and_lift(f"1.{k+1}d df{k+1} WHEN df5==0", np.where(m_f5z, df_o, 0.0))

# 2. CHECK global16 FEATURES + TRAIN USER/ITEM OVERLAP!
print("\n=== [2] global16 Contents & Train-Val-Test User/Item Overlap ===", flush=True)
g16_fn = Path("/data/avito_v042/global16/feature_names.json")
if g16_fn.exists():
    print("  global16:", json.loads(g16_fn.read_text()), flush=True)
u_tr = np.unique(np.load(NN / "train/user_id.npy"))
u_va = np.load(NN / "val/user_id.npy")
u_te = np.load(NN / "test/user_id.npy")
va_in_tr = np.isin(u_va, u_tr) & (u_va > 0)
te_in_tr = np.isin(u_te, u_tr) & (u_te > 0)
print(f"  user_id overlap w/ train ({len(u_tr):,} uniq): val={va_in_tr.mean()*100:.2f}% | test={te_in_tr.mean()*100:.2f}%", flush=True)

# 3. EXACT ERROR ANATOMY OF LIVE_LB_0.4037038 ON VAL!
print("\n=== [3] EXACT NDCG ERROR ANATOMY OF LIVE_LB_0.4037038 (WHERE IS THE 0.591 LOSS?) ===", flush=True)
nofut_f = np.add.reduceat(has_v.astype(np.int32), st_v) == 0
has_hit_f = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), st_v) > 0
fr_frac_f = np.add.reduceat(fr_v.astype(np.float64), st_v) / m_v
for nm, mask in [
    ("ALL feeds", np.ones(len(m_v), dtype=bool)),
    ("Zero-positive feeds (NDCG=1.0)", ~has_pos),
    ("Positive feeds (pos>=1)", has_pos),
    ("  pos==1 (single click)", pos_f == 1),
    ("  pos>=2 (multi-click)", pos_f >= 2),
    ("  M <= 30 (short)", has_pos & (m_v <= 30)),
    ("  30 < M <= 100 (mid)", has_pos & (m_v > 30) & (m_v <= 100)),
    ("  M > 100 (long)", has_pos & (m_v > 100)),
    ("  H == 0 (cold user)", has_pos & (h_v == 0)),
    ("  1 <= H <= 15", has_pos & (h_v >= 1) & (h_v <= 15)),
    ("  H > 15", has_pos & (h_v > 15)),
    ("  user IN train", has_pos & va_in_tr),
    ("  user NOT in train", has_pos & (~va_in_tr)),
    ("  ~FUT feed (0 fut items)", has_pos & nofut_f),
    ("  HAS_FUT feed (>=1 fut item)", has_pos & (~nofut_f)),
    ("  X-COLD (fresh_frac>=50%)", has_pos & (fr_frac_f >= 0.50)),
    ("  WARM (fresh_frac<50%)", has_pos & (fr_frac_f < 0.50)),
]:
    if mask.sum() == 0: continue
    print(f"  {nm:32s} | n={mask.sum():6d} ({100*mask.mean():5.1f}%) | mean_NDCG={nd_b0[mask].mean():.5f} | loss_share={100*((1.0-nd_b0[mask]).sum()/((1.0-nd_b0).sum())):5.1f}%", flush=True)

# 4. CHECK EXACT TEST TIME / GAP STRUCTURE & B3_T / NEG_T / HITS_T!
print("\n=== [4] TIMESTAMP & FEED-LEVEL STRUCTURE CHECK ===", flush=True)
ts_vf = np.load(NN / "val/timestamp.npy").astype(np.int64)
ts_tf = np.load(NN / "test/timestamp.npy").astype(np.int64)
ts_trf = np.load(NN / "train/timestamp.npy").astype(np.int64)
print(f"  train ts: [{ts_trf.min()}, {ts_trf.max()}] span={(ts_trf.max()-ts_trf.min())/86400:.2f}d | val ts: [{ts_vf.min()}, {ts_vf.max()}] span={(ts_vf.max()-ts_vf.min())/86400:.2f}d | test ts: [{ts_tf.min()}, {ts_tf.max()}] span={(ts_tf.max()-ts_tf.min())/86400:.2f}d", flush=True)
print(f"  gap train->val={(ts_vf.min()-ts_trf.max())/3600:.2f}h | gap val->test={(ts_tf.min()-ts_vf.max())/3600:.2f}h", flush=True)
print(f"[DONE in {time.time()-t0:.1f}s]", flush=True)
