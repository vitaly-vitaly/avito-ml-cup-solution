#!/usr/bin/env python3
import copy, json, os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import val_splits
from tools.audit_and_build_v053 import evaluate_config, load_all_assets
from tools.audit_v045_muon_fusion import hit_at_1
from tools.make_sub_v043 import fc

SCRATCH = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
V053D_CFG = json.loads(Path(__file__).resolve().parents[2] / "/configs/v053d_live_slg.json"[1:].read_text())["pipeline_config"]

ctx = load_all_assets()
A = ctx["A"]; y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]

r7d = SCRATCH / "outputs/r7_v060_orth"
for nm in ("R7_LGB_ExactQSM", "R7_POPLIGHT_LGB_QSM", "R7_XGB_ExactQSM_d6"):
    vv = fc(np.load(r7d / f"val_{nm}.npy").astype(np.float64), m_v)
    tt = fc(np.load(r7d / f"test_{nm}.npy").astype(np.float64), m_t)
    ctx["r6_parts"][nm] = (vv / (vv.std() + 1e-8), tt / (tt.std() + 1e-8))
r8v = fc(np.load(SCRATCH / "outputs/r8_v060_ndcg/val_R8_LGB_ExtraTrees_QSM.npy").astype(np.float64), m_v)
r8t = fc(np.load(SCRATCH / "outputs/r8_v060_ndcg/test_R8_LGB_ExtraTrees_QSM.npy").astype(np.float64), m_t)
ctx["r6_parts"]["R8_ET_QSM"] = (r8v / (r8v.std() + 1e-8), r8t / (r8t.std() + 1e-8))

wcp0_v, _ = ctx["wcp0"]; hv = A["has_v"]
v13_v = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
v13_t = np.load(SCRATCH / "outputs/counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
sc2 = float(wcp0_v[hv].std()) / max(float(v13_v[hv].std()), 1e-8)
ctx["v12_bp"] = (v13_v * sc2, v13_t * sc2)

def reg(key, trv, trt, ftv, fwv, ftt):
    trv, trt = fc(np.load(trv).astype(np.float64), m_v), fc(np.load(trt).astype(np.float64), m_t)
    ftv, fwv, ftt = fc(np.load(ftv).astype(np.float64), m_v), fc(np.load(fwv).astype(np.float64), m_v), fc(np.load(ftt).astype(np.float64), m_t)
    ctx["M"][key] = dict(tr_v=trv, tr_t=trt, ft_v=ftv, fw_v=fwv, ft_t=ftt, ftr_v=ftv, fwr_v=fwv, ftr_t=ftt)

ls_v = fc(np.load(SCRATCH / "outputs/lupi_mt18/val_scores.npy").astype(np.float64), m_v)
ls_t = fc(np.load(SCRATCH / "outputs/lupi_mt18/test_scores.npy").astype(np.float64), m_t)
ctx["M"]["LUPI_MT18"] = dict(tr_v=ls_v, tr_t=ls_t, ft_v=ls_v, fw_v=ls_v, ft_t=ls_t, ftr_v=ls_v, fwr_v=ls_v, ftr_t=ls_t)
reg("MT18_FTLIVE", SCRATCH/"outputs/lupi_mt18/val_scores.npy", SCRATCH/"outputs/lupi_mt18/test_scores.npy",
    SCRATCH/"outputs/ftreg_live_mt18/val_ft_scores.npy", SCRATCH/"outputs/ftreg_live_mt18/val_fwd_scores.npy", SCRATCH/"outputs/ftreg_live_mt18/test_ft_scores.npy")
reg("NI2_E60_B", SCRATCH/"outputs/ni2_full_g4_e60/val_scores_qsm.npy", SCRATCH/"outputs/ni2_full_g4_e60/test_scores_qsm.npy",
    SCRATCH/"outputs/ftreg_base_ni2_full_g4_e60/val_ft_scores.npy", SCRATCH/"outputs/ftreg_base_ni2_full_g4_e60/val_fwd_scores.npy", SCRATCH/"outputs/ftreg_base_ni2_full_g4_e60/test_ft_scores.npy")
reg("NI2_E60_L", SCRATCH/"outputs/ni2_full_g4_e60/val_scores_qsm.npy", SCRATCH/"outputs/ni2_full_g4_e60/test_scores_qsm.npy",
    SCRATCH/"outputs/ftreg_live_ni2_full_g4_e60/val_ft_scores.npy", SCRATCH/"outputs/ftreg_live_ni2_full_g4_e60/val_fwd_scores.npy", SCRATCH/"outputs/ftreg_live_ni2_full_g4_e60/test_ft_scores.npy")
reg("SLATE_E52", SCRATCH/"outputs/slatepair_v2_g4_e52/val_scores_qsm.npy", SCRATCH/"outputs/slatepair_v2_g4_e52/test_scores_qsm.npy",
    SCRATCH/"outputs/ftreg_live_slatepair_v2_g4_e52/val_ft_scores.npy", SCRATCH/"outputs/ftreg_live_slatepair_v2_g4_e52/val_fwd_scores.npy", SCRATCH/"outputs/ftreg_live_slatepair_v2_g4_e52/test_ft_scores.npy")

c0 = copy.deepcopy(V053D_CFG)
c0["r6_weights"] = {"R7_LGB_ExactQSM": 0.45, "R7_XGB_ExactQSM_d6": 0.35, "R7_POPLIGHT_LGB_QSM": 0.20}
c0["w_r6"] = 0.20; c0["cp_weights"] = {"wcp0": 0.65, "v12_bp": 0.35}
c0["w_mt"]["LUPI_MT18"] = c0["w_mt"].pop("MT18_edge_g16_pfdclean_s972")
c0["ft_w_map"] = {"LUPI_MT18": 0.0}

tests = [("0. C0_M1_base (cached_s2)", c0)]
c1 = copy.deepcopy(c0); c1["r6_weights"] = {"R7_LGB_ExactQSM": 0.35, "R7_XGB_ExactQSM_d6": 0.25, "R7_POPLIGHT_LGB_QSM": 0.20, "R8_ET_QSM": 0.20}; c1["w_r6"] = 0.22
tests.append(("1. +R8_ET_QSM", c1))
c2 = copy.deepcopy(c0); c2["w_mt"]["MT18_FTLIVE"] = c2["w_mt"].pop("LUPI_MT18"); c2["ft_w_map"] = {}
tests.append(("2. swap LUPI_MT18->MT18_FTLIVE", c2))
c3 = copy.deepcopy(c0)
for k in list(c3["w_mt"]):
    if "poplight" not in k: c3["w_mt"][k] *= 0.80
c3["w_mt"]["NI2_E60_B"] = 0.14
tests.append(("3. +14% NI2_E60_B (keep NI1/NI3!)", c3))
c4 = copy.deepcopy(c3); c4["w_mt"]["NI2_E60_L"] = c4["w_mt"].pop("NI2_E60_B")
tests.append(("4. +14% NI2_E60_L (keep NI1/NI3!)", c4))
c5 = copy.deepcopy(c3); c5["w_mt"]["NI2_E60_B"] = 0.10; c5["w_mt"]["SLATE_E52"] = 0.04
tests.append(("5. +10% NI2_E60_B +4% SLATE", c5))
c6 = copy.deepcopy(c0); c6["w_mt"]["NI2_E60_B"] = c6["w_mt"].pop("NI1_full_g16_next")
tests.append(("6. swap NI1 -> NI2_E60_B (12%)", c6))
c7 = copy.deepcopy(c3); c7["ft_w_map"] = {"LUPI_MT18": 0.0, "NI2_E60_B": 0.0}
tests.append(("7. +14% NI2_E60_BASE_ONLY(ft=0)", c7))
c8 = copy.deepcopy(c0)
for k in list(c8["w_mt"]):
    if "poplight" not in k: c8["w_mt"][k] *= 0.72
c8["w_mt"]["NI2_E60_B"] = 0.12; c8["w_mt"]["MT20_full_g16_v2_d256_3L_g6_s982"] = 0.08
tests.append(("8. +12% NI2_E60_B +8% MT20", c8))
# Also test ft_reg_keys on NI1 & NI3 (switching orig_FT -> FT_reg on NI1/NI3!)
c9 = copy.deepcopy(c3); c9["ft_reg_keys"] = ["NI1_full_g16_next", "NI3_full_g16_next_deep"]
tests.append(("9. c3 + FT_reg on NI1/NI3", c9))

r0 = None; h0 = 0.0
for nm, cfg in tests:
    r = evaluate_config(ctx, nm, cfg, ref=r0, verbose=False, use_cached_v049_s2=True)
    h1 = hit_at_1(y_v, r["vc"], m_v, m_v > 0)
    if r0 is None: r0 = r; h0 = h1
    fl = r["delta"]["pub_flips"] if "delta" in r else {"df5": 0.0, "dcp": 0.0, "dfr": 0.0}
    print(f"  {nm:35s} | ALL={r['all']:.5f}({r['all']-r0['all']:+.5f}) PUB={r['pub']-r0['pub']:+.5f} PRV={r['prv']-r0['prv']:+.5f} FWD={r['fwd']-r0['fwd']:+.5f} | dQ={r['q']-r0['q']:+.5f} dQl={r['ql']-r0['ql']:+.5f} dH1={h1-h0:+.5f} | df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.1f}%", flush=True)
