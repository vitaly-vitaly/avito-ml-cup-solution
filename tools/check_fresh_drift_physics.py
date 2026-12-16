"""Check exact time-drift physics of st_ic==0 (fresh) across 6x12h val buckets AND diagnose FWD->late on R292 + QSM!"""
import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from tools.f5_future import fit_init
from tools.global_qsm_v2 import build_all_global_features, fit_predict_qsm, fit_qsm_weights
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import splits

NN = Path("artifacts/nn")
CACHE = Path("artifacts/future_counter/v1")
V7 = Path("runs/v042/pod_pull/counter_v7")
V8 = Path("runs/v042/pod_pull/counter_v8_533k")
FJ = Path("runs/v042/pod_pull/f5_traj_nn")
R292 = Path("runs/v042/pod_pull/rankers_292k_graph")
REB = Path("runs/v042/pod_pull/resid_eb_533k")


def qsm_loss(scores, y, m, mask):
    st = np.r_[0, np.cumsum(m)[:-1]]
    pos = np.add.reduceat(y, st)
    ok = mask & (pos > 0)
    rm = np.repeat(ok, m)
    sf = scores[rm].astype(np.float64); yf = y[rm].astype(np.float64); mf = m[ok]
    stf = np.r_[0, np.cumsum(mf)[:-1]]
    pf = np.repeat(pos[ok], mf)
    mx = np.repeat(np.maximum.reduceat(sf, stf), mf)
    sm = np.repeat(np.add.reduceat(np.exp(sf - mx), stf), mf)
    return float(-np.sum((yf / pf) * ((sf - mx) - np.log(sm))) / len(mf))


def main():
    m_v = np.load(NN / "val/m.npy")
    y_v = np.load(NN / "val/target.npy")
    ts_v = np.load(NN / "val/timestamp.npy")
    ts_t = np.load(NN / "test/timestamp.npy")
    st_ic_v = np.load(NN / "val/st_ic.npy")
    fresh_v = (st_ic_v == 0).astype(np.float64)
    fit_v, tune_v, late_v = splits()

    t_end_tr = int(ts_v.min())
    gap_h_v = (ts_v - t_end_tr) / 3600.0
    gap_h_t = (ts_t - t_end_tr) / 3600.0
    print(f"Val gap after train: {gap_h_v.min():.1f}h .. {gap_h_v.max():.1f}h | Test gap: {gap_h_t.min():.1f}h .. {gap_h_t.max():.1f}h")

    # Base s37
    v023_zv = np.load(CACHE / "val_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    base_zv = v023_zv + 0.075 * (M_zv - L_zv)
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    Xv_cal = np.column_stack([base_zv * sd_rv, mu_rv, np.ones(len(y_v))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    tau_global, _ = fit_init(base_zv, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    tau_fv = 0.25 * tau_global + 0.75 * (res_v.x[0] * sd_rv)
    s1_v = tau_fv * base_zv

    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    def zc(arr, center=False):
        a = arr.astype(np.float64)
        return np.where(has_v, a - a[~has_v].mean() if center else a, 0.0)
    b1 = zc(np.load("runs/mega-counter-v2/val_b1.npy"), True)
    cp5 = (
        0.12 * b1 + 0.10 * zc(np.load("runs/v042/counter_v6/val_V6_LGB31_3s.npy"), True)
        + 0.14 * zc(np.load(V7 / "val_V7_XGB_d6_pure.npy")) + 0.12 * zc(np.load(V7 / "val_V7_XGB_lg47_pure.npy"))
        + 0.05 * zc(np.load(V7 / "val_V7_CB6_pure.npy")) + 0.10 * zc(np.load(FJ / "val_traj_nn.npy"))
        + 0.16 * zc(np.load(V8 / "val_V8_533k_XGB_d6.npy")) + 0.14 * zc(np.load(V8 / "val_V8_533k_XGB_lg63.npy"))
        + 0.07 * zc(np.load(V8 / "val_V8_533k_CB7.npy"))
    )
    hits_v, _, _ = fixed_hits("val")
    neg_v = same_user_repeat_neg_mask("val")

    r292 = (
        0.22 * np.load(R292 / "val_R292_CB_QSM_d6.npy") + 0.20 * np.load(R292 / "val_R292_CB_QSM_d7.npy")
        + 0.24 * np.load(R292 / "val_R292_XGB_BCE_d6.npy") + 0.34 * np.load(R292 / "val_R292_XGB_LG63.npy")
    ).astype(np.float64)

    # 1. Exact optimal fresh_v bias across chronological 6h buckets (skipping gap hours with <50 feeds!)
    print("\n=== [1] OPTIMAL fresh (st_ic==0) BIAS ACROSS CHRONOLOGICAL 6-HOUR VAL BUCKETS ===", flush=True)
    for h0 in range(0, 72, 6):
        mk = (gap_h_v >= h0) & (gap_h_v < h0 + 6)
        if mk.sum() < 50:
            continue
        rm = np.repeat(mk, m_v)
        b_s1 = minimize(lambda w: qsm_loss(s1_v + w[0] * fresh_v, y_v, m_v, mk), [0.0], method="Nelder-Mead").x[0]
        b_37 = minimize(lambda w: qsm_loss(s1_v + 0.95 * b1 + w[0] * fresh_v, y_v, m_v, mk), [0.0], method="Nelder-Mead").x[0]
        b_r2 = minimize(lambda w: qsm_loss(s1_v + 0.95 * cp5 + 0.85 * r292 + w[0] * fresh_v, y_v, m_v, mk), [0.0], method="Nelder-Mead").x[0]
        print(f"  {h0:2d}..{h0+6:2d}h | n_feeds={mk.sum():4d} fresh={fresh_v[rm].mean():.3f} | opt_fresh_bias: s1={b_s1:+.4f}  v037={b_37:+.4f}  V8+R292={b_r2:+.4f}", flush=True)

    # 2. Check FWD->late ablation block-by-block on top of V8_5P + 0.85*R292_4!
    blocks = build_all_global_features()
    m_t = np.load(NN / "test/m.npy")
    evn = json.loads(Path("runs/v042/item_evtype_584m/feature_names.json").read_text())
    Ev = np.load("runs/v042/item_evtype_584m/val_evtype.npy").astype(np.float64)
    keep_ev = ["ev_rat_t3", "ev_rat_t7", "ev_log_s2", "ev_rat_s2", "ev_log_s3", "ev_rat_s3", "ev_log_s9", "ev_rat_s9", "ev_log_s12", "ev_rat_s12"]
    ev_v = np.column_stack([np.clip(zscore(Ev[:, evn.index(k)], m_v), -4.0, 4.0) for k in keep_ev]).astype(np.float32)

    tn = json.loads(Path("runs/v042/semantic_twin/feature_names.json").read_text())
    Tv = np.load("runs/v042/semantic_twin/val_semantic_twin.npy").astype(np.float64)
    keep_tw = ["twin_max_cos", "twin_top5_cos", "twin_cnt_085", "twin_cos_udiff", "twin_cos_hdiff", "twin_f1_resid", "twin_f5_resid", "twin_s9_rate", "twin_s12_rate"]
    tw_v = np.column_stack([np.clip(zscore(Tv[:, tn.index(k)], m_v), -4.0, 4.0) for k in keep_tw]).astype(np.float32)

    K4v_r = np.load("runs/v042/graph_knn_v4/val_graph_knn_v4.npy").astype(np.float64)
    nk4 = json.loads(Path("runs/v042/graph_knn_v4/feature_names.json").read_text())
    k4_keep = ["g4_rp3_b75_log", "g4_rp3_b90_log", "g4_rp3_pow135_b75", "g4_rec_rp3_b75", "g4_s2_rp3_log", "g4_tx2tx_rp3_log", "g4_clk_rp3_b75", "g4_rp3_hist_m_imp", "g4_samecat_rp3_rec"]
    K4v = np.column_stack([np.clip(K4v_r[:, nk4.index(k)] / (float(np.std(K4v_r[:, nk4.index(k)])) + 1e-6), -6.0, 6.0).astype(np.float32) for k in k4_keep])

    dv_cl = pl.read_parquet("artifacts/covis/cl_val.parquet")
    c4v = np.column_stack([np.clip(zscore(np.nan_to_num(dv_cl[c].to_numpy().astype(np.float64)), m_v), -4.0, 4.0) for c in ["cl_pop", "cl_ctr", "cl_imp", "cl_same32"]]).astype(np.float32)

    rn = json.loads((REB / "feature_names.json").read_text())
    Rv = np.load(REB / "val_resid_eb_533k.npy").astype(np.float64)
    r6v = np.column_stack([np.clip(zscore(Rv[:, rn.index(c)], m_v), -4.0, 4.0) for c in ["reb_twin_pmean", "reb_twin_max_cos", "reb_cat_f12", "reb_cat_f5", "reb_cl8k_a10", "reb_cl8k_same32"]]).astype(np.float32)

    s37_e = s1_v + 0.95 * b1 + 1e3 * hits_v - 3.0 * neg_v
    nd37 = ndcg_by_group(y_v, s37_e, m_v, (None,))["ndcg"]
    bv_c = s1_v + 0.95 * cp5 + 0.85 * r292
    bv_e = bv_c + 1e3 * hits_v - 3.0 * neg_v
    nd_b = ndcg_by_group(y_v, bv_e, m_v, (None,))["ndcg"]
    print(f"\n=== [2] BLOCK-BY-BLOCK FWD->LATE ABLATION ON TOP OF V8_5P + 0.85*R292_4 ===", flush=True)
    print(f"  BASE V8+0.85*R292 (NO QSM!) | QSM_all={qsm_loss(bv_c,y_v,m_v,m_v>0):.5f} QSM_late={qsm_loss(bv_c,y_v,m_v,late_v):.5f} | val={nd_b.mean():.6f} late={nd_b[late_v].mean():.6f} (vs37 {nd_b[late_v].mean()-nd37[late_v].mean():+.5f})", flush=True)

    for tag, X in [
        ("ONLY_NEW (tw+c4+r6)", np.hstack([tw_v, c4v, r6v])),
        ("NEW + K4", np.hstack([K4v, tw_v, c4v, r6v])),
        ("NEW + K4 + ev", np.hstack([K4v, ev_v, tw_v, c4v, r6v])),
        ("FULL (v123+K4+ev+tw+c4+r6)", np.hstack([blocks["v123"][0], K4v, ev_v, tw_v, c4v, r6v])),
        ("FULL reg=2500", np.hstack([blocks["v123"][0], K4v, ev_v, tw_v, c4v, r6v])),
        ("ONLY_NEW reg=1500", np.hstack([tw_v, c4v, r6v])),
    ]:
        reg = 2500.0 if "2500" in tag else (1500.0 if "1500" in tag else 1100.0)
        oq, _, _ = fit_predict_qsm(bv_e, np.zeros(1), X, X[:1], y_v, m_v, reg=reg)
        wf = fit_qsm_weights(bv_e, X, y_v, m_v, fit_v | tune_v, reg=reg)
        fw = X @ wf
        nd_o = ndcg_by_group(y_v, bv_e + oq, m_v, (None,))["ndcg"]
        nd_f = ndcg_by_group(y_v, bv_e + fw, m_v, (None,))["ndcg"]
        print(
            f"  {tag:28s} | QSM_all={qsm_loss(bv_c+oq,y_v,m_v,m_v>0):.5f} QSM_late={qsm_loss(bv_c+oq,y_v,m_v,late_v):.5f} fwdQSM_L={qsm_loss(bv_c+fw,y_v,m_v,late_v):.5f} | "
            f"val={nd_o.mean():.6f} FWD->late={nd_f[late_v].mean():.6f} (vs37 {nd_f[late_v].mean()-nd37[late_v].mean():+.5f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
