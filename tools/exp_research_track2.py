"""Parallel Research Track 2:
  Part 1: Orthogonal Non-MuonTabR Stage-1 Anchor v2 (+DIR2_DeepInt_G16, +HC1_HierCat_G16, +MR3_MegaV2_d384)
  Part 2: Alibaba PRM / SetRank Post-Stage-1 Slate Competition (12 OpenMP C++ features)
          + MuonTabR View-Disagreement + TrajEnc 11-col + hivaze Residuals in Stage-2:
          - 2A: High-Reg Linear QSM (reg=20k/30k/50k)
          - 2B: Shallow Heavy-Reg CatBoostRanker QuerySoftMax (5-fold user-grouped OOF + strict FWD->L!)
          - 2C: Permutation-Invariant SetRank Residual Self-Attention Network (no pos-enc, QSM loss!)
Strictly gated against exact v046c (0.402133 LB) on val_clean, val_eval, pub_mix, priv_mix, FWD->L, Q4, m<=30, m<50, QSM, fwdL QSM, cp/b, s2p!
"""

from __future__ import annotations

import ctypes as C
import json
import time
from pathlib import Path

import numpy as np
from catboost import CatBoostRanker, Pool

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import eval_suite, hit_at_1, load_v044a_assets
from tools.audit_v046_overnight import load_mt
from tools.audit_v046c_waveA import fz_sd, load_cp_pair
from tools.make_sub3 import zscore
from tools.make_sub_v043 import cv_user_qsm, fc, fit_qsm_w
from tools.make_sub_v046c import MT_NAMES, PRESETS
from tools.private_mix_audit import get_mix_weights, wstats

NN = Path("artifacts/nn")
DATA = Path("data/competition")
D44 = Path("/data/avito_v044")
D45 = Path("/data/avito_v045")


def load_prm_lib() -> C.CDLL:
    lib = C.CDLL(str(Path("tools/lib_prm_slate_feats.so").resolve()))
    lib.build_prm_slate_12.argtypes = [
        C.c_int64,
        C.POINTER(C.c_int64),
        C.POINTER(C.c_int32),
        C.POINTER(C.c_float),
        C.POINTER(C.c_int32),
        C.POINTER(C.c_int8),
        C.POINTER(C.c_int8),
        C.POINTER(C.c_float),
        C.c_int,
    ]
    return lib


def extract_prm12(lib: C.CDLL, sp: str, s: np.ndarray, m: np.ndarray, threads: int = 32) -> np.ndarray:
    t0 = time.time()
    sd = NN / sp
    m32 = np.ascontiguousarray(m, dtype=np.int32)
    co = np.ascontiguousarray(np.r_[0, np.cumsum(m32[:-1], dtype=np.int64)], dtype=np.int64)
    s32 = np.ascontiguousarray(s, dtype=np.float32)
    eidx = np.ascontiguousarray(np.load(sd / "item_id__embedding_idx.npy"), dtype=np.int32)
    cat = np.ascontiguousarray(np.load(sd / "category_id.npy"), dtype=np.int8)
    meta = json.loads((DATA / sp / "item_embeddings/data.meta").read_text())
    emb = np.ascontiguousarray(np.memmap(DATA / sp / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"])))
    out = np.zeros((len(s32), 12), dtype=np.float32)
    lib.build_prm_slate_12(
        len(m32),
        co.ctypes.data_as(C.POINTER(C.c_int64)),
        m32.ctypes.data_as(C.POINTER(C.c_int32)),
        s32.ctypes.data_as(C.POINTER(C.c_float)),
        eidx.ctypes.data_as(C.POINTER(C.c_int32)),
        cat.ctypes.data_as(C.POINTER(C.c_int8)),
        emb.ctypes.data_as(C.POINTER(C.c_int8)),
        out.ctypes.data_as(C.POINTER(C.c_float)),
        threads,
    )
    print(f"  [PRM12] {sp}: {len(m32):,} feeds, {len(s32):,} rows extracted in {time.time()-t0:.2f}s | cos_top1={out[:,0].mean():.3f} p_mass={out[:,2].mean():.3f} clus_top={out[:,6].mean():.3f}", flush=True)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def zclip(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    return np.clip(zscore(np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0), m), -4.0, 4.0).astype(np.float32)


def user_folds(uid: np.ndarray, n_folds: int = 5) -> np.ndarray:
    # Deterministic user-grouped 5-fold matching cv_user_qsm!
    f = np.empty(len(uid), dtype=np.int32)
    kn = uid > 0
    f[kn] = (uid[kn].astype(np.int64) * 2654435761 % n_folds).astype(np.int32)
    f[~kn] = (np.arange((~kn).sum(), dtype=np.int64) % n_folds).astype(np.int32)
    return f


def main():
    A = load_v044a_assets()
    y_v, m_v, ts_v = A["y_v"], A["m_v"], A["ts_v"]
    m_t, pub_r, has_v, has_t = A["m_t"], A["pub_r"], A["has_v"], A["has_t"]
    fit_v, tune_v, late_v, w_pub_old = A["fit_v"], A["tune_v"], A["late_v"], A["w_pub"]
    W = get_mix_weights(m_v, m_t, pub_r)
    w_pub, w_priv = W["pub"], W["priv"]

    M = {k: load_mt(k, m_v, m_t) for k in MT_NAMES}
    s1_44_v, s1_44_t = fc(A["s1_44a_v"], m_v), fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())
    wts = PRESETS["w8_star"]
    ftw = 0.50

    # Exact v046c 8-MT fzsd Stage-1
    go = fc(sum(w * ((1-ftw)*(M[k]["tr_v"]/M[k]["tr_v"].std()) + ftw*(M[k]["ft_v"]/M[k]["ft_v"].std())) for k, w in wts.items()), m_v)
    gf = fc(sum(w * ((1-ftw)*(M[k]["tr_v"]/M[k]["tr_v"].std()) + ftw*(M[k]["fw_v"]/M[k]["ft_v"].std())) for k, w in wts.items()), m_v)
    gt = fc(sum(w * ((1-ftw)*(M[k]["tr_t"]/M[k]["tr_v"].std()) + ftw*(M[k]["ft_t"]/M[k]["ft_v"].std())) for k, w in wts.items()), m_t)
    _, sdo = fz_sd(go, m_v); _, sdf = fz_sd(gf, m_v); _, sdt = fz_sd(gt, m_t)
    to_zv = sum(w * fz_sd(M[k]["tr_v"], m_v)[0] for k, w in wts.items())
    ft_zv = sum(w * fz_sd(M[k]["ft_v"], m_v)[0] for k, w in wts.items())
    fw_zv = sum(w * fz_sd(M[k]["fw_v"], m_v)[0] for k, w in wts.items())
    to_zt = sum(w * fz_sd(M[k]["tr_t"], m_t)[0] for k, w in wts.items())
    ft_zt = sum(w * fz_sd(M[k]["ft_t"], m_t)[0] for k, w in wts.items())
    mt_vo = fc(fz_sd((1-ftw)*fz_sd(to_zv,m_v)[0] + ftw*fz_sd(ft_zv,m_v)[0], m_v)[0] * sdo, m_v)
    mt_vf = fc(fz_sd((1-ftw)*fz_sd(to_zv,m_v)[0] + ftw*fz_sd(fw_zv,m_v)[0], m_v)[0] * sdf, m_v)
    mt_to = fc(fz_sd((1-ftw)*fz_sd(to_zt,m_t)[0] + ftw*fz_sd(ft_zt,m_t)[0], m_t)[0] * sdt, m_t)
    mt_sc = s1_std / float(mt_vo.std())

    fj9_v, fj9_t = load_cp_pair(D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy", D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy", has_v, has_t, pub_r)
    cp_v = 0.88 * A["cp5_v"] + 0.14 * fj9_v
    cp_t = 0.88 * A["cp5_t"] + 0.14 * fj9_t

    ref_c = ref_e = None
    def eval_full(tag, s1o, s1f, s1t, Xv, Xt, reg1=20000.0, reg2=30000.0):
        nonlocal ref_c, ref_e
        bco, bcf, bct = s1o + A["resid44a_v"] + 0.95*cp_v, s1f + A["resid44a_v"] + 0.95*cp_v, s1t + A["resid44a_t"] + 0.95*cp_t
        beo, bef = bco + 1e3*A["hits_v"] - 3.0*A["neg_v"], bcf + 1e3*A["hits_v"] - 3.0*A["neg_v"]
        o1, t1 = cv_user_qsm(beo, Xv, Xt, y_v, m_v, reg=reg1)
        o2, t2 = cv_user_qsm(beo, Xv, Xt, y_v, m_v, reg=reg2)
        wf1 = fit_qsm_w(bef, Xv, y_v, m_v, fit_v | tune_v, reg=reg1)
        wf2 = fit_qsm_w(bef, Xv, y_v, m_v, fit_v | tune_v, reg=reg2)
        s2o, s2t = fc(0.55*o1 + 0.45*o2, m_v), fc(0.55*t1 + 0.45*t2, m_t)
        s2f = fc(0.55*(Xv@wf1) + 0.45*(Xv@wf2), m_v)
        vc, ve, fcs, fes = bco+s2o, beo+s2o, bcf+s2f, bef+s2f
        obs_pub = pub_r & has_t
        cp_obs = float((0.95*cp_t[obs_pub]).std() / (s1t + A["resid44a_t"])[obs_pub].std())
        r = eval_suite(tag, vc, ve, fcs, fes, y_v, m_v, ts_v, fit_v, tune_v, late_v, w_pub_old,
                       ref_nd_clean=ref_c, ref_nd_eval=ref_e,
                       extra_tag=f" | @1={hit_at_1(y_v,vc,m_v,m_v>0):.5f} cp/b={cp_obs:.3f} s2std={s2o.std():.4f} s2p={100*s2t.std()/s2o.std():.1f}%")
        if ref_c is None: ref_c, ref_e = r["nd_clean"], r["nd_eval"]
        else:
            dv, sv = wstats(r["nd_clean"]-ref_c); dp, sp = wstats(r["nd_clean"]-ref_c, w_pub); dr, sr = wstats(r["nd_clean"]-ref_c, w_priv)
            print(f"    -> MIX vs v046c: val={dv:+.5f}+-{sv:.5f} | pub_mix={dp:+.5f}+-{sp:.5f} | priv_mix={dr:+.5f}+-{sr:.5f}", flush=True)
        return (bco, bcf, bct, beo, bef, s2o, s2f, s2t)

    # Exact v046c reference
    s1o_ref = 0.15*s1_44_v + 0.85*(mt_vo*mt_sc)
    s1f_ref = 0.15*s1_44_v + 0.85*(mt_vf*mt_sc)
    s1t_ref = 0.15*s1_44_t + 0.85*(mt_to*mt_sc)
    fac0 = s1_std / float(s1o_ref.std()); s1o_ref *= fac0; s1f_ref *= fac0; s1t_ref *= fac0
    print("\n=== PART 1: ORTHOGONAL NON-MUONTABR STAGE-1 ANCHOR v2 (DIR2_DeepInt_G16 + HC1_HierCat_G16 + MR3) ===", flush=True)
    base_pack = eval_full("v046c_ref (0.402133 LB)", s1o_ref, s1f_ref, s1t_ref, A["XQv"], A["XQt"])

    # Load unused orthogonal zero-val-label architectures!
    dir2_v = fc(0.5*np.load(D45/"DIR2_DeepInt_G16/val_scores.npy") + 0.5*np.load(D45/"DIR2_DeepInt_G16/val_scores_qsm.npy"), m_v)
    dir2_t = fc(0.5*np.load(D45/"DIR2_DeepInt_G16/test_scores.npy") + 0.5*np.load(D45/"DIR2_DeepInt_G16/test_scores_qsm.npy"), m_t)
    hc1_v = fc(np.load(D45/"HC1_HierCat_G16/val_scores.npy").astype(np.float64), m_v)
    hc1_t = fc(np.load(D45/"HC1_HierCat_G16/test_scores.npy").astype(np.float64), m_t)
    mr3_v = fc(np.load(D44/"MR3_MegaV2_d384/val_scores.npy").astype(np.float64), m_v)
    mr3_t = fc(np.load(D44/"MR3_MegaV2_d384/test_scores.npy").astype(np.float64), m_t)

    # Neutralize DIR2 global scale decay cleanly via feed_z * s1_44_sd!
    _, sd44_v = fz_sd(s1_44_v, m_v); _, sd44_t = fz_sd(s1_44_t, m_t)
    dir2_vn, dir2_tn = fc(fz_sd(dir2_v, m_v)[0]*sd44_v, m_v), fc(fz_sd(dir2_t, m_t)[0]*sd44_t, m_t)
    hc1_vn, hc1_tn = fc(fz_sd(hc1_v, m_v)[0]*sd44_v, m_v), fc(fz_sd(hc1_t, m_t)[0]*sd44_t, m_t)
    mr3_vn, mr3_tn = fc(fz_sd(mr3_v, m_v)[0]*sd44_v, m_v), fc(fz_sd(mr3_t, m_t)[0]*sd44_t, m_t)

    for tag, w_44, w_d2, w_hc, w_m3, a_mt in [
        ("orth: +4%HC1 (96.3% par)", 0.11, 0.00, 0.04, 0.00, 0.85),
        ("orth: +4%DIR2_fz +4%HC1",  0.10, 0.04, 0.04, 0.00, 0.82),
        ("orth: +5%DIR2 +4%HC1 +2%MR3", 0.09, 0.05, 0.04, 0.02, 0.80),
        ("orth: +6%DIR2_fz +5%HC1",  0.07, 0.06, 0.05, 0.00, 0.82),
    ]:
        s1o = w_44*s1_44_v + w_d2*dir2_vn + w_hc*hc1_vn + w_m3*mr3_vn + a_mt*(mt_vo*mt_sc)
        s1f = w_44*s1_44_v + w_d2*dir2_vn + w_hc*hc1_vn + w_m3*mr3_vn + a_mt*(mt_vf*mt_sc)
        s1t = w_44*s1_44_t + w_d2*dir2_tn + w_hc*hc1_tn + w_m3*mr3_tn + a_mt*(mt_to*mt_sc)
        f = s1_std / float(s1o.std()); s1o *= f; s1f *= f; s1t *= f
        print(f"  [{tag}] S1 parity: all={100*s1t.std()/s1o.std():.1f}% pub={100*s1t[pub_r].std()/s1o.std():.1f}% priv={100*s1t[~pub_r].std()/s1o.std():.1f}%", flush=True)
        eval_full(tag, s1o, s1f, s1t, A["XQv"], A["XQt"])

    # === PART 2: ALIBABA PRM SLATE COMPETITION + MT DISAGREEMENT + TRAJENC 11-COL IN STAGE-2 ===
    print("\n=== PART 2: ALIBABA PRM SLATE COMPETITION + UPGRADED STAGE-2 (ON EXACT v046c BASE!) ===", flush=True)
    lib = load_prm_lib()
    bco, bcf, bct, beo, bef, s2o_ref, s2f_ref, s2t_ref = base_pack
    prm_v = extract_prm12(lib, "val", s1o_ref + A["resid44a_v"], m_v, 32)
    prm_f = extract_prm12(lib, "val", s1f_ref + A["resid44a_v"], m_v, 32)
    prm_t = extract_prm12(lib, "test", s1t_ref + A["resid44a_t"], m_t, 32)

    # Standardize prm12 within feed for Linear QSM
    prm_vz = np.column_stack([zclip(prm_v[:, j], m_v) for j in range(12)])
    prm_tz = np.column_stack([zclip(prm_t[:, j], m_t) for j in range(12)])

    # MT view disagreements + TrajEnc 11-col + hivaze key cols
    pre_v = np.load(D45 / "hivaze_feats/traj_enc/val_pre.npy").astype(np.float64)
    pre_t = np.load(D45 / "hivaze_feats/traj_enc/test_pre.npy").astype(np.float64)
    luo_v = np.load(D45 / "hivaze_feats/val/luo11.npy").astype(np.float64)
    luo_t = np.load(D45 / "hivaze_feats/test/luo11.npy").astype(np.float64)
    cov_v = np.load(D45 / "hivaze_feats/val/covis3_f32.npy").astype(np.float64)
    cov_t = np.load(D45 / "hivaze_feats/test/covis3_f32.npy").astype(np.float64)
    hm_v = np.load(D45 / "hivaze_feats/val/hmatch3.npy").astype(np.float64)
    hm_t = np.load(D45 / "hivaze_feats/test/hmatch3.npy").astype(np.float64)

    def make_dis(is_test=False):
        m_a = m_t if is_test else m_v
        tr_k = "tr_t" if is_test else "tr_v"
        ft_k = "ft_t" if is_test else "ft_v"
        zs = [0.5*fz_sd(M[k][tr_k], m_a)[0] + 0.5*fz_sd(M[k][ft_k], m_a)[0] for k in MT_NAMES]
        Z = np.column_stack(zs)
        z_pop = (zs[1] + zs[5] + zs[7]) / 3.0
        z_ful = (zs[0] + zs[2] + zs[3] + zs[4]) / 4.0
        z_tr = sum(wts[k] * fz_sd(M[k][tr_k], m_a)[0] for k in MT_NAMES)
        z_ft = sum(wts[k] * fz_sd(M[k][ft_k], m_a)[0] for k in MT_NAMES)
        z_44 = fz_sd(s1_44_t if is_test else s1_44_v, m_a)[0]
        z_d2 = fz_sd(dir2_t if is_test else dir2_v, m_a)[0]
        z_hc = fz_sd(hc1_t if is_test else hc1_v, m_a)[0]
        pre = pre_t if is_test else pre_v
        luo = luo_t if is_test else luo_v
        cov = cov_t if is_test else cov_v
        hm = hm_t if is_test else hm_v
        cols = [
            z_pop - z_ful,
            zs[4] - zs[3],          # MT5_g16 - MT4_luo
            z_ft - z_tr,            # FT - tr delta
            zs[7] - zs[1],          # MT8_pseudo - MT2
            zs[6] - zs[3],          # MT7_d256 - MT4
            Z.std(axis=1),          # 8-MT epistemic std
            z_ful - z_44,           # MuonTabR - legacy
            z_d2 - z_ful,           # DIR2_G16 - MuonTabR
            z_hc - z_ful,           # HC1_G16 - MuonTabR
            pre[:, 1],              # pre_fe_z
            pre[:, 3],              # pre_new_z
            pre[:, 4],              # pre_hmax32
            pre[:, 7],              # pre_id_contrib
            np.log1p(np.maximum(luo[:, 0], 0.0)),
            np.log1p(np.maximum(cov[:, 0], 0.0)),
            hm[:, 0],
        ]
        return np.column_stack([zclip(c, m_a) for c in cols])

    dis_v, dis_t = make_dis(False), make_dis(True)

    # 2A. Linear QSM ablations: +PRM12 alone, +DIS16 alone, +BOTH!
    eval_full("S2 Linear: XQ + PRM12", s1o_ref, s1f_ref, s1t_ref, np.hstack([A["XQv"], prm_vz]), np.hstack([A["XQt"], prm_tz]), 25000.0, 40000.0)
    eval_full("S2 Linear: XQ + DIS16", s1o_ref, s1f_ref, s1t_ref, np.hstack([A["XQv"], dis_v]), np.hstack([A["XQt"], dis_t]), 25000.0, 40000.0)
    eval_full("S2 Linear: XQ + PRM12+DIS16", s1o_ref, s1f_ref, s1t_ref, np.hstack([A["XQv"], prm_vz, dis_v]), np.hstack([A["XQt"], prm_tz, dis_t]), 30000.0, 50000.0)

    # 2B. Shallow Heavy-Reg CatBoostRanker QuerySoftMax (5-fold user-grouped OOF + strict chronological fit+tune -> late!)
    print("\n=== PART 2B: SHALLOW HEAVY-REG CATBOOST QSM STAGE-2 (5-FOLD USER OOF + STRICT FWD->L!) ===", flush=True)
    # Compact rich feature matrix: base_s1_z, resid, cp, m_log, h_log, fresh, prm12, dis16, XQv
    m_vr = np.repeat(np.log(m_v.astype(np.float32)), m_v)[:, None]
    m_tr = np.repeat(np.log(m_t.astype(np.float32)), m_t)[:, None]
    fr_vr = (np.load(NN/"val/st_ic.npy") == 0).astype(np.float32)[:, None]
    fr_tr = (np.load(NN/"test/st_ic.npy") == 0).astype(np.float32)[:, None]
    Xc_v = np.hstack([fz_sd(s1o_ref, m_v)[0][:, None], A["resid44a_v"][:, None], cp_v[:, None], m_vr, fr_vr, prm_v, dis_v, A["XQv"]]).astype(np.float32)
    Xc_t = np.hstack([fz_sd(s1t_ref, m_t)[0][:, None], A["resid44a_t"][:, None], cp_t[:, None], m_tr, fr_tr, prm_t, dis_t, A["XQt"]]).astype(np.float32)

    u_v = np.load(NN / "val/user_id.npy")
    folds_f = user_folds(u_v, 5)
    folds_r = np.repeat(folds_f, m_v)
    gid_v = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
    ft_r = np.repeat(fit_v | tune_v, m_v)

    for depth, l2, n_it in [(3, 250.0, 450), (4, 300.0, 450)]:
        t1 = time.time()
        oof_cb = np.zeros(len(y_v), dtype=np.float64)
        tst_cb = np.zeros(len(m_t.sum() if False else s1t_ref), dtype=np.float64)
        for fd in range(5):
            tr_m = folds_r != fd
            va_m = folds_r == fd
            p_tr = Pool(Xc_v[tr_m], label=y_v[tr_m], group_id=gid_v[tr_m], baseline=beo[tr_m].astype(np.float32))
            cb = CatBoostRanker(
                loss_function="QuerySoftMax", iterations=n_it, learning_rate=0.03, depth=depth,
                l2_leaf_reg=l2, random_seed=42 + fd, thread_count=32, verbose=0,
            )
            cb.fit(p_tr)
            oof_cb[va_m] = cb.predict(Xc_v[va_m])
            tst_cb += cb.predict(Xc_t) / 5.0
        # Strict chronological fit+tune -> late model!
        cb_f = CatBoostRanker(
            loss_function="QuerySoftMax", iterations=n_it, learning_rate=0.03, depth=depth,
            l2_leaf_reg=l2, random_seed=142, thread_count=32, verbose=0,
        )
        cb_f.fit(Pool(Xc_v[ft_r], label=y_v[ft_r], group_id=gid_v[ft_r], baseline=bef[ft_r].astype(np.float32)))
        fwd_cb = cb_f.predict(Xc_v)

        oof_cb = fc(oof_cb, m_v); tst_cb = fc(tst_cb, m_t); fwd_cb = fc(fwd_cb, m_v)
        print(f"  [CB_QSM d={depth} l2={int(l2)}] trained 5+1 folds in {time.time()-t1:.1f}s | std v/t={oof_cb.std():.4f}/{tst_cb.std():.4f} ({100*tst_cb.std()/oof_cb.std():.1f}%)", flush=True)
        for blend_tag, w_lin, w_cb in [("pure CB", 0.0, 1.0), ("50Lin+50CB", 0.5, 0.5), ("70Lin+30CB", 0.7, 0.3)]:
            so = w_lin*s2o_ref + w_cb*oof_cb
            sf = w_lin*s2f_ref + w_cb*fwd_cb
            st = w_lin*s2t_ref + w_cb*tst_cb
            vc, ve, fcs, fes = bco+so, beo+so, bcf+sf, bef+sf
            r = eval_suite(f"CB d{depth} {blend_tag}", vc, ve, fcs, fes, y_v, m_v, ts_v, fit_v, tune_v, late_v, w_pub_old,
                           ref_nd_clean=ref_c, ref_nd_eval=ref_e,
                           extra_tag=f" | @1={hit_at_1(y_v,vc,m_v,m_v>0):.5f} s2std={so.std():.4f} s2p={100*st.std()/so.std():.1f}%")
            dv, sv = wstats(r["nd_clean"]-ref_c); dp, sp = wstats(r["nd_clean"]-ref_c, w_pub); dr, sr = wstats(r["nd_clean"]-ref_c, w_priv)
            print(f"    -> MIX vs v046c: val={dv:+.5f}+-{sv:.5f} | pub_mix={dp:+.5f}+-{sp:.5f} | priv_mix={dr:+.5f}+-{sr:.5f}", flush=True)


if __name__ == "__main__":
    main()
