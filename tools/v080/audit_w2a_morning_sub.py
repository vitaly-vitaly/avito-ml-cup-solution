#!/usr/bin/env python3
"""Forensic 1-variable & surgical blend audit of ALL completed Wave-1 + Wave-2A GPU assets directly vs LIVE LB 0.4037038!"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import paired

ctx = load_all_assets()
A, B = ctx["A"], ctx["B"]
y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
has_v, has_t = A["has_v"] > 0.5, A["has_t"] > 0.5
NN = Path(__file__).resolve().parents[2] / "artifacts/nn"
h_v = np.load(NN / "val/h.npy").astype(np.int32)
h_t = np.load(NN / "test/h.npy").astype(np.int32)
fr_v = np.load(NN / "val/st_ic.npy") == 0
fr_t = np.load(NN / "test/st_ic.npy") == 0
_, _, late_v = val_splits(str(NN))
co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
fr_frac_f = np.add.reduceat(fr_v.astype(np.float64), co_v[:-1]) / m_v
xcold_f = fr_frac_f >= 0.50
w_pub = np.clip((m_v / 96.0) ** 0.25, 0.7, 1.5)
w_prv = np.clip((m_v / 96.0) ** 0.35, 0.65, 1.65) * np.where(xcold_f, 1.25, 0.90)
h15_v = (h_v >= 1) & (h_v <= 15)
nofut_f = np.add.reduceat(has_v.astype(np.int32), co_v[:-1]) == 0
f5_t, pub_f, cp5_t, fr_t_a = ctx["f5_t"], ctx["pub_f"], A["cp5_t"], A["fr_t"]

SCR = Path(__file__).resolve().parents[2] / "scratch/gpu_v060/clean_anchors"
OUT = Path(__file__).resolve().parents[2] / "scratch/v080"
S2A = OUT / "stage2_anchors"
GPU = OUT / "gpu_outputs"

v60_s2_v = np.load(SCR / "val_gen10_final_solo.npy").astype(np.float64)
v60_s2_t = np.load(SCR / "test_gen10_final_solo.npy").astype(np.float64)
v60_f_v = np.load(SCR / "val_v060_solo_final.npy").astype(np.float64)
v60_f_t = np.load(SCR / "test_v060_solo_final.npy").astype(np.float64)
dS3_v = v60_f_v - v60_s2_v
dS3_t = v60_f_t - v60_s2_t
g_h_v = np.repeat(np.where(h_v == 0, 0.0, np.where(h_v <= 15, 0.30, 1.0)), m_v)
g_h_t = np.repeat(np.where(h_t == 0, 0.0, np.where(h_t <= 15, 0.30, 1.0)), m_t)

# LIVE LB 0.4037038 champion (`v080_pregpu_eqqsm_hgate`)
m10_v = np.load(S2A / "val_v080_m10_eqqsm_solo.npy").astype(np.float64)
m10_t = np.load(S2A / "test_v080_m10_eqqsm_solo.npy").astype(np.float64)
m10_f = np.load(S2A / "val_v080_m10_eqqsm_solo_fwd.npy").astype(np.float64)
m08_v = np.load(S2A / "val_v080_m08_xgb_livectr_solo.npy").astype(np.float64)
m08_t = np.load(S2A / "test_v080_m08_xgb_livectr_solo.npy").astype(np.float64)
m08_f = np.load(S2A / "val_v080_m08_xgb_livectr_solo_fwd.npy").astype(np.float64)

b0_v = fc(0.35 * v60_s2_v + 0.45 * m10_v + 0.20 * m08_v + g_h_v * dS3_v, m_v)
b0_f = fc(0.35 * v60_s2_v + 0.45 * m10_f + 0.20 * m08_f + g_h_v * dS3_v, m_v)
b0_t = fc(0.35 * v60_s2_t + 0.45 * m10_t + 0.20 * m08_t + g_h_t * dS3_t, m_t)

# Brand new w2a Stage-2 anchors (solo & priv)
w2s_v = np.load(S2A / "val_v080_w2a_found2_solo.npy").astype(np.float64)
w2s_f = np.load(S2A / "val_v080_w2a_found2_solo_fwd.npy").astype(np.float64)
w2s_t = np.load(S2A / "test_v080_w2a_found2_solo.npy").astype(np.float64)
w2p_v = np.load(S2A / "val_v080_w2a_found2_priv.npy").astype(np.float64)
w2p_f = np.load(S2A / "val_v080_w2a_found2_priv_fwd.npy").astype(np.float64)
w2p_t = np.load(S2A / "test_v080_w2a_found2_priv.npy").astype(np.float64)

# Freshness-(mean,std)-aligned Wave-1 CP upgrades
wcp0_v, wcp0_t = ctx["wcp0"]
def align_ms(vv, vt):
    vh = np.where(has_v, vv, 0.0).astype(np.float64)
    th = np.where(has_t, vt, 0.0).astype(np.float64)
    for arr, ref, hm, fm in [(vh, wcp0_v, has_v, fr_v), (th, wcp0_t, has_t, fr_t)]:
        for grp in (hm & fm, hm & (~fm)):
            if grp.sum() >= 10:
                arr[grp] = (arr[grp] - arr[grp].mean()) * (ref[grp].std() / max(arr[grp].std(), 1e-8)) + ref[grp].mean()
    return vh, th

v18l_v, v18l_t = align_ms(np.load(GPU / "cplg_v18_gpu/val_v18_lgb_qsm.npy"), np.load(GPU / "cplg_v18_gpu/test_v18_lgb_qsm.npy"))
v18x_v, v18x_t = align_ms(np.load(GPU / "cplg_v18_gpu/val_v18_xgb_qsm.npy"), np.load(GPU / "cplg_v18_gpu/test_v18_xgb_qsm.npy"))
tg23_v, tg23_t = align_ms(np.load(GPU / "tgv23_gpu/val_tgv2.npy"), np.load(GPU / "tgv23_gpu/test_tgv2.npy"))
dl_lgb_v, dl_lgb_t = v18l_v - wcp0_v, v18l_t - wcp0_t
dl_lx_v = (0.65 * v18l_v + 0.25 * v18x_v + 0.10 * tg23_v) - wcp0_v
dl_lx_t = (0.65 * v18l_t + 0.25 * v18x_t + 0.10 * tg23_t) - wcp0_t

# Foundation-v2 (6L d=512, 0.35741) & BehavMetric-256 (0.35405) direct zero-shot delta vs v1!
f2v = np.load(GPU / "foundation_v2_512/val_found12.npy").astype(np.float64)
f2t = np.load(GPU / "foundation_v2_512/test_found12.npy").astype(np.float64)
f1v = np.load(SCR.parent / "outputs/foundation_rope_584m/val_found12.npy").astype(np.float64)
f1t = np.load(SCR.parent / "outputs/foundation_rope_584m/test_found12.npy").astype(np.float64)
df2_v = fc(f2v[:, 0] - f1v[:, 0], m_v); df2_t = fc(f2t[:, 0] - f1t[:, 0], m_t)
sc_f2 = b0_v.std() / max(df2_v.std(), 1e-8)
df2_v *= sc_f2; df2_t *= sc_f2

b2v = np.load(GPU / "behav_metric_256/val_behav12.npy").astype(np.float64)
b2t = np.load(GPU / "behav_metric_256/test_behav12.npy").astype(np.float64)
b1v = np.load(SCR.parent / "outputs/behav_metric/val_behav12.npy").astype(np.float64)
b1t = np.load(SCR.parent / "outputs/behav_metric/test_behav12.npy").astype(np.float64)
db2_v = fc(b2v[:, 6] - b1v[:, 6], m_v); db2_t = fc(b2t[:, 6] - b1t[:, 6], m_t)
sc_b2 = b0_v.std() / max(db2_v.std(), 1e-8)
db2_v *= sc_b2; db2_t *= sc_b2

# Clean 7-flagship GPU FT_reg_GOLD6 ensemble (both 5-fold bagged & full-val test!)
g6_specs = [("ni2_e60", 0.30), ("ni2_pop", 0.25), ("dcn_e60", 0.12), ("dcn_w1", 0.11), ("slate_e52", 0.08), ("sim_e34", 0.07), ("mt18", 0.07)]
g6_v = np.zeros_like(b0_v); g6_f = np.zeros_like(b0_v); g6_t = np.zeros_like(b0_t); g6_tfv = np.zeros_like(b0_t)
for nm, wt in g6_specs:
    d = GPU / f"ftreg_gold6/ftreg_gold6_{nm}"
    vv = fc(np.load(d / "val_ft_scores.npy").astype(np.float64), m_v)
    vf = fc(np.load(d / "val_fwd_scores.npy").astype(np.float64), m_v)
    vt = fc(np.load(d / "test_ft_scores.npy").astype(np.float64), m_t)
    vtf = fc(np.load(d / "test_ft_fullval_scores.npy").astype(np.float64), m_t) if (d / "test_ft_fullval_scores.npy").exists() else vt
    sd = max(vv.std(), 1e-8)
    g6_v += wt * vv / sd; g6_f += wt * vf / sd; g6_t += wt * vt / sd; g6_tfv += wt * vtf / sd
sc_g6 = b0_v.std() / max(g6_v.std(), 1e-8)
g6_v *= sc_g6; g6_f *= sc_g6; g6_t *= sc_g6; g6_tfv *= sc_g6

# Compare DIRECTLY against BOTH v060_FINAL (0.4035723) AND LIVE_LB_0.4037038!
nd_60 = ndcg_by_group(y_v, v60_f_v, m_v, (None,))["ndcg"]
nd_b0 = ndcg_by_group(y_v, b0_v, m_v, (None,))["ndcg"]
q_b0 = qsm_loss_np(b0_v, y_v, m_v, m_v > 0)
ql_b0 = qsm_loss_np(b0_v, y_v, m_v, late_v)
qlf_b0 = qsm_loss_np(b0_f, y_v, m_v, late_v)

print(f"REF v060_FINAL  (0.4035723 LB): ALL={nd_60.mean():.5f} LA={nd_60[late_v].mean():.5f} Q={qsm_loss_np(v60_f_v,y_v,m_v,m_v>0):.5f} Ql={qsm_loss_np(v60_f_v,y_v,m_v,late_v):.5f}")
print(f"REF LIVE_0.4037 (0.4037038 LB): ALL={nd_b0.mean():.5f} LA={nd_b0[late_v].mean():.5f} Q={q_b0:.5f} Ql={ql_b0:.5f} Qlf={qlf_b0:.5f}\n")
print("DELTAS SHOWN BELOW ARE DIRECTLY VS LIVE_0.4037038 (and d60 is vs v060_FINAL!):")

def ev(nm, sv, sf, st):
    sv = fc(sv, m_v); sf = fc(sf, m_v); st = fc(st, m_t)
    nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
    ndf = ndcg_by_group(y_v, sf, m_v, (None,))["ndcg"]
    q = qsm_loss_np(sv, y_v, m_v, m_v > 0)
    ql = qsm_loss_np(sv, y_v, m_v, late_v)
    qlf = qsm_loss_np(sf, y_v, m_v, late_v)
    fl = audit_top1_flips_pub(st, v60_f_t, m_t, pub_f, f5_t, cp5_t, fr_t_a)
    d60 = nd.mean() - nd_60.mean()
    dA, seA = paired(nd - nd_b0, cluster=cl)
    dP = np.average(nd - nd_b0, weights=w_pub)
    dV = np.average(nd - nd_b0, weights=w_prv)
    dL = nd[late_v].mean() - nd_b0[late_v].mean()
    dF = ndf[late_v].mean() - ndcg_by_group(y_v, b0_f, m_v, (None,))["ndcg"][late_v].mean()
    dNF = nd[nofut_f].mean() - nd_b0[nofut_f].mean()
    dXC = nd[xcold_f].mean() - nd_b0[xcold_f].mean()
    print(f"{nm:34s} | d60={d60:+.5f} | vs_b0: ALL={dA:+.5f}±{seA:.5f} PUB={dP:+.5f} PRV={dV:+.5f} LA={dL:+.5f} FWD={dF:+.5f} ~F={dNF:+.5f} XC={dXC:+.5f} | dQ={q-q_b0:+.5f} dQl={ql-ql_b0:+.5f} dQlf={qlf-qlf_b0:+.5f} | dfr={fl['dfr']:+5.2f}% dcp={fl['dcp']:+.3f}", flush=True)

ev("0. b0 (LIVE_0.4037038)", b0_v, b0_f, b0_t)
ev("1. b0 + 0.30*dl_lgb", b0_v + 0.30 * dl_lgb_v, b0_f + 0.30 * dl_lgb_v, b0_t + 0.30 * dl_lgb_t)
ev("2. b0 + 0.35*dl_lx(lgb+xgb+tg23)", b0_v + 0.35 * dl_lx_v, b0_f + 0.35 * dl_lx_v, b0_t + 0.35 * dl_lx_t)
ev("3. b0 + 0.03*df2 (Found-v2-512)", b0_v + 0.03 * df2_v, b0_f + 0.03 * df2_v, b0_t + 0.03 * df2_t)
ev("4. b0 + 0.03*db2 (Behav-256)", b0_v + 0.03 * db2_v, b0_f + 0.03 * db2_v, b0_t + 0.03 * db2_t)
ev("5. 0.92*b0 + 0.08*g6_7flag", 0.92 * b0_v + 0.08 * g6_v, 0.92 * b0_f + 0.08 * g6_f, 0.92 * b0_t + 0.08 * g6_t)
ev("6. 0.70*b0 + 0.30*(w2s+Hg)", 0.70 * b0_v + 0.30 * (w2s_v + g_h_v * dS3_v), 0.70 * b0_f + 0.30 * (w2s_f + g_h_v * dS3_v), 0.70 * b0_t + 0.30 * (w2s_t + g_h_t * dS3_t))
ev("7. 0.55*b0 + 0.45*(w2s+Hg)", 0.55 * b0_v + 0.45 * (w2s_v + g_h_v * dS3_v), 0.55 * b0_f + 0.45 * (w2s_f + g_h_v * dS3_v), 0.55 * b0_t + 0.45 * (w2s_t + g_h_t * dS3_t))
ev("8. 0.65*b0 + 0.35*(w2p+Hg)", 0.65 * b0_v + 0.35 * (w2p_v + g_h_v * dS3_v), 0.65 * b0_f + 0.35 * (w2p_f + g_h_v * dS3_v), 0.65 * b0_t + 0.35 * (w2p_t + g_h_t * dS3_t))
ev("9. 0.60*b0+0.25*w2s+0.15*w2p+Hg", 0.60 * b0_v + 0.25 * (w2s_v + g_h_v * dS3_v) + 0.15 * (w2p_v + g_h_v * dS3_v), 0.60 * b0_f + 0.25 * (w2s_f + g_h_v * dS3_v) + 0.15 * (w2p_f + g_h_v * dS3_v), 0.60 * b0_t + 0.25 * (w2s_t + g_h_t * dS3_t) + 0.15 * (w2p_t + g_h_t * dS3_t))
ev("10. (9) + 0.20*dl_lgb + 0.02*df2", 0.60 * b0_v + 0.25 * (w2s_v + g_h_v * dS3_v) + 0.15 * (w2p_v + g_h_v * dS3_v) + 0.20 * dl_lgb_v + 0.02 * df2_v, 0.60 * b0_f + 0.25 * (w2s_f + g_h_v * dS3_v) + 0.15 * (w2p_f + g_h_v * dS3_v) + 0.20 * dl_lgb_v + 0.02 * df2_v, 0.60 * b0_t + 0.25 * (w2s_t + g_h_t * dS3_t) + 0.15 * (w2p_t + g_h_t * dS3_t) + 0.20 * dl_lgb_t + 0.02 * df2_t)
ev("11. b0+0.30*dl_lgb+0.02*df2+0.05g6", 0.95 * b0_v + 0.05 * g6_v + 0.30 * dl_lgb_v + 0.02 * df2_v, 0.95 * b0_f + 0.05 * g6_f + 0.30 * dl_lgb_v + 0.02 * df2_v, 0.95 * b0_t + 0.05 * g6_t + 0.30 * dl_lgb_t + 0.02 * df2_t)
ev("12. 0.70*(b0+0.30*dl_lgb)+0.30w2p", 0.70 * (b0_v + 0.30 * dl_lgb_v) + 0.30 * (w2p_v + g_h_v * dS3_v), 0.70 * (b0_f + 0.30 * dl_lgb_v) + 0.30 * (w2p_f + g_h_v * dS3_v), 0.70 * (b0_t + 0.30 * dl_lgb_t) + 0.30 * (w2p_t + g_h_t * dS3_t))
