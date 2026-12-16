#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc

ctx = load_all_assets()
A, B = ctx["A"], ctx["B"]
y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]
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
f5_t = ctx["f5_t"]
pub_f, cp5_t, fr_t = ctx["pub_f"], A["cp5_t"], A["fr_t"]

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

m10_v = np.load(S2A / "val_v080_m10_eqqsm_solo.npy").astype(np.float64)
m10_t = np.load(S2A / "test_v080_m10_eqqsm_solo.npy").astype(np.float64)
m10_fw = np.load(S2A / "val_v080_m10_eqqsm_solo_fwd.npy").astype(np.float64)
m08_v = np.load(S2A / "val_v080_m08_xgb_livectr_solo.npy").astype(np.float64)
m08_t = np.load(S2A / "test_v080_m08_xgb_livectr_solo.npy").astype(np.float64)
m08_fw = np.load(S2A / "val_v080_m08_xgb_livectr_solo_fwd.npy").astype(np.float64)
w1_v = np.load(S2A / "val_v080_w1_stdal_solo.npy").astype(np.float64)
w1_t = np.load(S2A / "test_v080_w1_stdal_solo.npy").astype(np.float64)
w1_fw = np.load(S2A / "val_v080_w1_stdal_solo_fwd.npy").astype(np.float64)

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
dcp_v18_v = (0.60 * v18l_v + 0.30 * v18x_v + 0.10 * tg23_v) - wcp0_v
dcp_v18_t = (0.60 * v18l_t + 0.30 * v18x_t + 0.10 * tg23_t) - wcp0_t

g6_v = fc(
    0.35 * fc(np.load(GPU / "ftreg_gold6/ftreg_gold6_ni2_e60/val_ft_scores.npy").astype(np.float64), m_v)
    + 0.25 * fc(np.load(GPU / "ftreg_gold6/ftreg_gold6_ni2_pop/val_ft_scores.npy").astype(np.float64), m_v)
    + 0.15 * fc(np.load(GPU / "ftreg_gold6/ftreg_gold6_dcn_e60/val_ft_scores.npy").astype(np.float64), m_v)
    + 0.15 * fc(np.load(GPU / "ftreg_gold6/ftreg_gold6_dcn_w1/val_ft_scores.npy").astype(np.float64), m_v)
    + 0.10 * fc(np.load(GPU / "ftreg_gold6/ftreg_gold6_sim_e34/val_ft_scores.npy").astype(np.float64), m_v),
    m_v,
)
g6_fw = fc(
    0.35 * fc(np.load(GPU / "ftreg_gold6/ftreg_gold6_ni2_e60/val_fwd_scores.npy").astype(np.float64), m_v)
    + 0.25 * fc(np.load(GPU / "ftreg_gold6/ftreg_gold6_ni2_pop/val_fwd_scores.npy").astype(np.float64), m_v)
    + 0.15 * fc(np.load(GPU / "ftreg_gold6/ftreg_gold6_dcn_e60/val_fwd_scores.npy").astype(np.float64), m_v)
    + 0.15 * fc(np.load(GPU / "ftreg_gold6/ftreg_gold6_dcn_w1/val_fwd_scores.npy").astype(np.float64), m_v)
    + 0.10 * fc(np.load(GPU / "ftreg_gold6/ftreg_gold6_sim_e34/val_fwd_scores.npy").astype(np.float64), m_v),
    m_v,
)
g6_t = fc(
    0.35 * fc(np.load(GPU / "ftreg_gold6/ftreg_gold6_ni2_e60/test_ft_scores.npy").astype(np.float64), m_t)
    + 0.25 * fc(np.load(GPU / "ftreg_gold6/ftreg_gold6_ni2_pop/test_ft_scores.npy").astype(np.float64), m_t)
    + 0.15 * fc(np.load(GPU / "ftreg_gold6/ftreg_gold6_dcn_e60/test_ft_scores.npy").astype(np.float64), m_t)
    + 0.15 * fc(np.load(GPU / "ftreg_gold6/ftreg_gold6_dcn_w1/test_ft_scores.npy").astype(np.float64), m_t)
    + 0.10 * fc(np.load(GPU / "ftreg_gold6/ftreg_gold6_sim_e34/test_ft_scores.npy").astype(np.float64), m_t),
    m_t,
)
sc_g6 = v60_s2_v.std() / max(g6_v.std(), 1e-8)
g6_v *= sc_g6; g6_fw *= sc_g6; g6_t *= sc_g6

tx_v = np.load(GPU / "stage3_k256_w1/val_v080_w1_clean_solo_k256_txgpu.npy").astype(np.float64)
tx_fw = np.load(GPU / "stage3_k256_w1/val_v080_w1_clean_solo_k256_txgpu_fwd.npy").astype(np.float64)
tx_t = np.load(GPU / "stage3_k256_w1/test_v080_w1_clean_solo_k256_txgpu.npy").astype(np.float64)

nd_r = ndcg_by_group(y_v, v60_f_v, m_v, (None,))["ndcg"]
q_r = qsm_loss_np(v60_f_v, y_v, m_v, m_v > 0)
ql_r = qsm_loss_np(v60_f_v, y_v, m_v, late_v)

def ev(nm, sv, sf, st):
    sv = fc(sv, m_v); sf = fc(sf, m_v); st = fc(st, m_t)
    nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
    ndf = ndcg_by_group(y_v, sf, m_v, (None,))["ndcg"]
    q = qsm_loss_np(sv, y_v, m_v, m_v > 0)
    ql = qsm_loss_np(sv, y_v, m_v, late_v)
    qlf = qsm_loss_np(sf, y_v, m_v, late_v)
    fl = audit_top1_flips_pub(st, v60_f_t, m_t, pub_f, f5_t, cp5_t, fr_t)
    dA = nd.mean() - nd_r.mean()
    dP = np.average(nd - nd_r, weights=w_pub)
    dV = np.average(nd - nd_r, weights=w_prv)
    dL = nd[late_v].mean() - nd_r[late_v].mean()
    dF = ndf[late_v].mean() - nd_r[late_v].mean()
    dX = nd[xcold_f].mean() - nd_r[xcold_f].mean()
    dH = nd[h15_v].mean() - nd_r[h15_v].mean()
    dfr, df5, dcp = fl["dfr"], fl["df5"], fl["dcp"]
    print(f"{nm:34s} | dALL={dA:+.5f} dPUB={dP:+.5f} dPRV={dV:+.5f} dLA={dL:+.5f} dFWD={dF:+.5f} dXC={dX:+.5f} dH15={dH:+.5f} | dQ={q-q_r:+.5f} dQl={ql-ql_r:+.5f} Qlf={qlf:.5f} | dfr={dfr:+5.2f}% df5={df5:+.4f} dcp={dcp:+.4f}", flush=True)

b0_v = 0.35 * v60_s2_v + 0.45 * m10_v + 0.20 * m08_v + g_h_v * dS3_v
b0_f = 0.35 * v60_s2_v + 0.45 * m10_fw + 0.20 * m08_fw + g_h_v * dS3_v
b0_t = 0.35 * v60_s2_t + 0.45 * m10_t + 0.20 * m08_t + g_h_t * dS3_t

ev("0. LIVE_LB_0.4037038 (base)", b0_v, b0_f, b0_t)
ev("1. base + 0.25*dcp_v18", b0_v + 0.25 * dcp_v18_v, b0_f + 0.25 * dcp_v18_v, b0_t + 0.25 * dcp_v18_t)
ev("2. base + 0.40*dcp_v18", b0_v + 0.40 * dcp_v18_v, b0_f + 0.40 * dcp_v18_v, b0_t + 0.40 * dcp_v18_t)
ev("3. 0.90*base+0.10*g6+0.35*dcp", 0.90 * b0_v + 0.10 * g6_v + 0.35 * dcp_v18_v, 0.90 * b0_f + 0.10 * g6_fw + 0.35 * dcp_v18_v, 0.90 * b0_t + 0.10 * g6_t + 0.35 * dcp_v18_t)
ev("4. 0.85*base+0.15*g6+0.35*dcp", 0.85 * b0_v + 0.15 * g6_v + 0.35 * dcp_v18_v, 0.85 * b0_f + 0.15 * g6_fw + 0.35 * dcp_v18_v, 0.85 * b0_t + 0.15 * g6_t + 0.35 * dcp_v18_t)
ev("5. 0.30*v60+0.35*m10+0.35*w1+Hg", 0.30 * v60_s2_v + 0.35 * m10_v + 0.35 * w1_v + g_h_v * dS3_v, 0.30 * v60_s2_v + 0.35 * m10_fw + 0.35 * w1_fw + g_h_v * dS3_v, 0.30 * v60_s2_t + 0.35 * m10_t + 0.35 * w1_t + g_h_t * dS3_t)
ev("6. (5) + 0.25*dcp_v18", 0.30 * v60_s2_v + 0.35 * m10_v + 0.35 * w1_v + g_h_v * dS3_v + 0.25 * dcp_v18_v, 0.30 * v60_s2_v + 0.35 * m10_fw + 0.35 * w1_fw + g_h_v * dS3_v + 0.25 * dcp_v18_v, 0.30 * v60_s2_t + 0.35 * m10_t + 0.35 * w1_t + g_h_t * dS3_t + 0.25 * dcp_v18_t)
ev("7. (3) + 0.08*EdgeSetTx_K256", 0.90 * b0_v + 0.10 * g6_v + 0.35 * dcp_v18_v + 0.08 * tx_v, 0.90 * b0_f + 0.10 * g6_fw + 0.35 * dcp_v18_v + 0.08 * tx_fw, 0.90 * b0_t + 0.10 * g6_t + 0.35 * dcp_v18_t + 0.08 * tx_t)
ev("8. (3) + 0.05*EdgeSetTx_K256", 0.90 * b0_v + 0.10 * g6_v + 0.35 * dcp_v18_v + 0.05 * tx_v, 0.90 * b0_f + 0.10 * g6_fw + 0.35 * dcp_v18_v + 0.05 * tx_fw, 0.90 * b0_t + 0.10 * g6_t + 0.35 * dcp_v18_t + 0.05 * tx_t)
