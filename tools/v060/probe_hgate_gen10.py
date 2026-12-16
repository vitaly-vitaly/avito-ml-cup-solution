#!/usr/bin/env python3
import copy, json, os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import evaluate_config, load_all_assets
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc

NN = Path(__file__).resolve().parents[2] / "artifacts/nn"
SC = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
V053D_CFG = json.loads(Path(__file__).resolve().parents[2] / "/configs/v053d_live_slg.json"[1:].read_text())["pipeline_config"]

ctx = load_all_assets()
A = ctx["A"]; y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]
h_v = np.load(NN / "val/h.npy"); h_t = np.load(NN / "test/h.npy")
ts_t = np.load(NN / "test/timestamp.npy"); pub_f = ts_t <= np.quantile(ts_t, 0.30)
print(f"H==0 fraction : val={(h_v==0).mean():.4f} | test_pub={(h_t[pub_f]==0).mean():.4f} | test_priv={(h_t[~pub_f]==0).mean():.4f}", flush=True)
print(f"H1-15 fraction: val={((h_v>=1)&(h_v<=15)).mean():.4f} | test_pub={((h_t[pub_f]>=1)&(h_t[pub_f]<=15)).mean():.4f} | test_priv={((h_t[~pub_f]>=1)&(h_t[~pub_f]<=15)).mean():.4f}", flush=True)

r7d = SC / "outputs/r7_v060_orth"
for nm in ("R7_LGB_ExactQSM", "R7_POPLIGHT_LGB_QSM", "R7_XGB_ExactQSM_d6"):
    vv = fc(np.load(r7d / f"val_{nm}.npy").astype(np.float64), m_v)
    tt = fc(np.load(r7d / f"test_{nm}.npy").astype(np.float64), m_t)
    ctx["r6_parts"][nm] = (vv / (vv.std() + 1e-8), tt / (tt.std() + 1e-8))
wcp0_v, _ = ctx["wcp0"]; hv = A["has_v"]
v13_v = np.load(SC / "outputs/counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
v13_t = np.load(SC / "outputs/counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
sc2 = float(wcp0_v[hv].std()) / max(float(v13_v[hv].std()), 1e-8)
ctx["v12_bp"] = (v13_v * sc2, v13_t * sc2)

ls_v = fc(np.load(SC / "outputs/lupi_mt18/val_scores.npy").astype(np.float64), m_v)
ls_t = fc(np.load(SC / "outputs/lupi_mt18/test_scores.npy").astype(np.float64), m_t)
ctx["M"]["LUPI_MT18"] = dict(tr_v=ls_v, tr_t=ls_t, ft_v=ls_v, fw_v=ls_v, ft_t=ls_t, ftr_v=ls_v, fwr_v=ls_v, ftr_t=ls_t)

def reg(key, trv, trt, ftv, fwv, ftt):
    trv, trt = fc(np.load(trv).astype(np.float64), m_v), fc(np.load(trt).astype(np.float64), m_t)
    ftv, fwv, ftt = fc(np.load(ftv).astype(np.float64), m_v), fc(np.load(fwv).astype(np.float64), m_v), fc(np.load(ftt).astype(np.float64), m_t)
    ctx["M"][key] = dict(tr_v=trv, tr_t=trt, ft_v=ftv, fw_v=fwv, ft_t=ftt, ftr_v=ftv, fwr_v=fwv, ftr_t=ftt)

reg("NI2_E60_B", SC/"outputs/ni2_full_g4_e60/val_scores_qsm.npy", SC/"outputs/ni2_full_g4_e60/test_scores_qsm.npy",
    SC/"outputs/ftreg_base_ni2_full_g4_e60/val_ft_scores.npy", SC/"outputs/ftreg_base_ni2_full_g4_e60/val_fwd_scores.npy", SC/"outputs/ftreg_base_ni2_full_g4_e60/test_ft_scores.npy")
reg("SLATE_E52", SC/"outputs/slatepair_v2_g4_e52/val_scores_qsm.npy", SC/"outputs/slatepair_v2_g4_e52/test_scores_qsm.npy",
    SC/"outputs/ftreg_live_slatepair_v2_g4_e52/val_ft_scores.npy", SC/"outputs/ftreg_live_slatepair_v2_g4_e52/val_fwd_scores.npy", SC/"outputs/ftreg_live_slatepair_v2_g4_e52/test_ft_scores.npy")

c0 = copy.deepcopy(V053D_CFG)
c0["r6_weights"] = {"R7_LGB_ExactQSM": 0.45, "R7_XGB_ExactQSM_d6": 0.35, "R7_POPLIGHT_LGB_QSM": 0.20}
c0["w_r6"] = 0.20; c0["cp_weights"] = {"wcp0": 0.65, "v12_bp": 0.35}
c0["w_mt"]["LUPI_MT18"] = c0["w_mt"].pop("MT18_edge_g16_pfdclean_s972")
c0["ft_w_map"] = {"LUPI_MT18": 0.0}
r0 = evaluate_config(ctx, "C0_M1_base", c0, verbose=False, use_cached_v049_s2=True)
h0 = hit_at_1(y_v, r0["vc"], m_v, m_v > 0)

c_mt = copy.deepcopy(c0)
for k in list(c_mt["w_mt"]):
    if "poplight" not in k:
        c_mt["w_mt"][k] *= 0.72
c_mt["w_mt"]["NI2_E60_B"] = 0.12
c_mt["w_mt"]["MT20_full_g16_v2_d256_3L_g6_s982"] = 0.08
c_mt["ft_w_map"] = {"LUPI_MT18": 0.0, "MT20_full_g16_v2_d256_3L_g6_s982": 0.0}
r1 = evaluate_config(ctx, "1. +12%NI2_E60_B +8%MT20_tr", c_mt, ref=r0, verbose=False, use_cached_v049_s2=True)

h0_rv = np.repeat(h_v == 0, m_v); h0_rt = np.repeat(h_t == 0, m_t)
h15_rv = np.repeat((h_v >= 1) & (h_v <= 15), m_v); h15_rt = np.repeat((h_t >= 1) & (h_t <= 15), m_t)
sl_v = ctx["M"]["SLATE_E52"]["ft_v"]; sl_fw = ctx["M"]["SLATE_E52"]["fw_v"]; sl_t = ctx["M"]["SLATE_E52"]["ft_t"]
mt20_v = ctx["M"]["MT20_full_g16_v2_d256_3L_g6_s982"]["tr_v"]; mt20_t = ctx["M"]["MT20_full_g16_v2_d256_3L_g6_s982"]["tr_t"]
s44_v = ctx["s1_44_v"]; s44_t = ctx["s1_44_t"]
s1_sd = float(r1["s1_vo"].std()); s1_sdt = float(r1["s1_to"].std())

def apply_hgate(r, w_sl_h0=0.45, w_s44_h0=0.20, w_mt20_h15=0.15):
    d_h0_v = w_sl_h0 * (sl_v * (s1_sd / sl_v.std()) - r["s1_vo"]) + w_s44_h0 * (s44_v * (s1_sd / s44_v.std()) - r["s1_vo"])
    d_h0_f = w_sl_h0 * (sl_fw * (s1_sd / sl_fw.std()) - r["s1_vo"]) + w_s44_h0 * (s44_v * (s1_sd / s44_v.std()) - r["s1_vo"])
    d_h0_t = w_sl_h0 * (sl_t * (s1_sdt / sl_t.std()) - r["s1_to"]) + w_s44_h0 * (s44_t * (s1_sdt / s44_t.std()) - r["s1_to"])
    d_15_v = w_mt20_h15 * (mt20_v * (s1_sd / mt20_v.std()) - r["s1_vo"])
    d_15_t = w_mt20_h15 * (mt20_t * (s1_sdt / mt20_t.std()) - r["s1_to"])
    vc = r["vc"] + np.where(h0_rv, d_h0_v, 0.0) + np.where(h15_rv, d_15_v, 0.0)
    vf = r["vf"] + np.where(h0_rv, d_h0_f, 0.0) + np.where(h15_rv, d_15_v, 0.0)
    tc = fc(r["tc"] + np.where(h0_rt, d_h0_t, 0.0) + np.where(h15_rt, d_15_t, 0.0), m_t)
    return vc, vf, tc

_, _, late_v = val_splits("artifacts/nn")
wp, wr = ctx["W"]["pub"], ctx["W"]["priv"]
wp = wp / wp.sum(); wr = wr / wr.sum()
def show(nm, vc, vf, tc):
    nd = ndcg_by_group(y_v, vc, m_v, (None,))["ndcg"]
    ndf = ndcg_by_group(y_v, vf, m_v, (None,))["ndcg"]
    q = qsm_loss_np(vc, y_v, m_v, m_v > 0); ql = qsm_loss_np(vf, y_v, m_v, late_v)
    h1 = hit_at_1(y_v, vc, m_v, m_v > 0)
    fl = audit_top1_flips_pub(tc, r0["tc"], m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    d_all = nd.mean() - r0["all"]
    d_pub = float((wp * (nd - r0["nd"])).sum())
    d_prv = float((wr * (nd - r0["nd"])).sum())
    d_fwd = float((ndf[late_v] - r0["ndf"][late_v]).mean())
    d_h0 = float(nd[h_v == 0].mean() - r0["nd"][h_v == 0].mean())
    print(f"  {nm:42s} | ALL={nd.mean():.5f}({d_all:+.5f}) PUB={d_pub:+.5f} PRV={d_prv:+.5f} FWD={d_fwd:+.5f} | dQ={q-r0['q']:+.5f} dQl={ql-r0['ql']:+.5f} dH1={h1-h0:+.5f} | H==0:{d_h0:+.5f} | df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f}", flush=True)

show("0. C0_M1_base", r0["vc"], r0["vf"], r0["tc"])
show("1. +12%NI2_E60_B +8%MT20_tr(ft=0)", r1["vc"], r1["vf"], r1["tc"])
vc2, vf2, tc2 = apply_hgate(r1, 0.45, 0.20, 0.15)
show("2. +H-gate(H=0:SLATE45+s44_20, H15:MT20)", vc2, vf2, tc2)
vc3, vf3, tc3 = apply_hgate(r1, 0.55, 0.25, 0.20)
show("3. +H-gate(H=0:SLATE55+s44_25, H15:MT20)", vc3, vf3, tc3)
# Add BLGQ_nh (+0.18) + LV4_nh (+0.08) on top of H-gate!
md = SC / "outputs/blg_v060/models"
blgq_v = np.where(~A["has_v"], fc(0.5 * (np.load(md/"val_BLG24_LGB_QSM.npy") + np.load(md/"val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)
blgq_t = np.where(~A["has_t"], fc(0.5 * (np.load(md/"test_BLG24_LGB_QSM.npy") + np.load(md/"test_BLG24_CB_QSM.npy")).astype(np.float64), m_t), 0.0)
lv4_v = np.where(~A["has_v"], fc(np.load(md/"val_LIVE4_LGB_QSM.npy").astype(np.float64), m_v), 0.0)
lv4_t = np.where(~A["has_t"], fc(np.load(md/"test_LIVE4_LGB_QSM.npy").astype(np.float64), m_t), 0.0)
show("4. H-gate +0.18*BLGQ_nh +0.08*LV4_nh", vc2 + 0.18*blgq_v + 0.08*lv4_v, vf2 + 0.18*blgq_v + 0.08*lv4_v, fc(tc2 + 0.18*blgq_t + 0.08*lv4_t, m_t))
