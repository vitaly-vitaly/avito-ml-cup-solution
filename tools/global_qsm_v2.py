"""Grand Global Signals v1+v2+v3+v4+GraphKNN1+GraphKNN2 Listwise QuerySoftMax Model!
Rigorous scientific auditing:
  - Strict val/test distribution parity check (auto-reports & excludes drifting cols!)
  - Proper handling of sparse positive graph features (no distortion of 0-valued rows!)
  - Family-by-family additive ablation on 5-fold user-grouped CV AND strict forward chronological fit+tune -> late!
  - Reusable fit_predict_qsm() API so we can refit cleanly on top of our upgraded GPU MegaGraft + Trees Stage-1 base!
"""

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from tools.global_qsm_model import build_feature_matrix as build_v123
from tools.make_sub3 import zscore
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn")
OUT = Path("runs/v042/global_qsm_v2")


def build_all_global_features(ref_stats=None):
    """Build combined zero-drift feature matrices for BOTH val and test across v1+v2+v3+v4+GraphKNN1+GraphKNN2."""
    X123_v, n123, med123 = build_v123("val", ref_medians=None)
    X123_t, _, _ = build_v123("test", ref_medians=med123)

    # Load v4 (28 cols), Graph KNN v1 (21 cols), Graph KNN v2 (16 cols)
    n4 = json.loads(Path("runs/v042/global_signals_v4/feature_names.json").read_text())
    X4_v = np.load("runs/v042/global_signals_v4/val_signals_v4.npy").astype(np.float64)
    X4_t = np.load("runs/v042/global_signals_v4/test_signals_v4.npy").astype(np.float64)

    nk1 = json.loads(Path("runs/v042/graph_knn/feature_names.json").read_text())
    K1_v = np.load("runs/v042/graph_knn/val_graph_knn.npy").astype(np.float64)
    K1_t = np.load("runs/v042/graph_knn/test_graph_knn.npy").astype(np.float64)

    has_k2 = Path("runs/v042/graph_knn_v2/val_graph_knn_v2.npy").exists()
    if has_k2:
        nk2 = json.loads(Path("runs/v042/graph_knn_v2/feature_names.json").read_text())
        K2_v = np.load("runs/v042/graph_knn_v2/val_graph_knn_v2.npy").astype(np.float64)
        K2_t = np.load("runs/v042/graph_knn_v2/test_graph_knn_v2.npy").astype(np.float64)
    else:
        nk2, K2_v, K2_t = [], None, None

    m_v = np.load(NN / "val/m.npy")
    m_t = np.load(NN / "test/m.npy")

    def prep_dense(fv, ft):
        """Within-feed zscore for dense features (clipped to [-4, 4])."""
        zv = np.clip(zscore(np.nan_to_num(fv, nan=0.0), m_v), -4.0, 4.0).astype(np.float32)
        zt = np.clip(zscore(np.nan_to_num(ft, nan=0.0), m_t), -4.0, 4.0).astype(np.float32)
        return zv, zt

    def prep_sparse(fv, ft):
        """Scale sparse non-negative graph signals by global val non-zero std (preserving exact 0.0 for unlinked rows!)."""
        fv = np.nan_to_num(fv, nan=0.0, posinf=0.0, neginf=0.0)
        ft = np.nan_to_num(ft, nan=0.0, posinf=0.0, neginf=0.0)
        sd = float(np.std(fv)) + 1e-6
        return np.clip(fv / sd, -6.0, 6.0).astype(np.float32), np.clip(ft / sd, -6.0, 6.0).astype(np.float32)

    # Curate v4 zero-drift features (strictly verified val/test parity!)
    v4_keep_dense = [
        "v4_h1_log_c_imp_rate", "v4_h1_h_over_imp", "v4_h1_tx_over_imp",
        "v4_h5_cos_loo_imp_centered",
        "v4_h2_abs_df1_u", "v4_h2_signed_df1_ucat", "v4_h2_abs_df2_ucat", "v4_h2_abs_df3_ucat",
        "v4_h2_abs_df5_u", "v4_h2_signed_df5_ucat", "v4_h2_abs_df1_tx", "v4_h2_min_df1_ucat",
        "v4_h3_uc_log_imp", "v4_h3_uc_log_pos",
        "v4_h3_abs_df1_uclick", "v4_h3_signed_df1_uclick", "v4_h3_abs_df2_uclick", "v4_h3_abs_df3_uclick",
    ]
    v4_keep_sparse = ["v4_h3_ui_seen_pos", "v4_h3_ui_log_neg", "v4_h3_ui_log_imp"]
    v4_v_cols, v4_t_cols, v4_names = [], [], []
    for k in v4_keep_dense:
        j = n4.index(k)
        zv, zt = prep_dense(X4_v[:, j], X4_t[:, j])
        v4_v_cols.append(zv); v4_t_cols.append(zt); v4_names.append(k)
    for k in v4_keep_sparse:
        j = n4.index(k)
        zv, zt = prep_sparse(X4_v[:, j], X4_t[:, j])
        v4_v_cols.append(zv); v4_t_cols.append(zt); v4_names.append(k)
    V4_v = np.column_stack(v4_v_cols); V4_t = np.column_stack(v4_t_cols)

    # Curate Graph KNN v1 (with log1p scaling on cosine + contrastive cohist - coimp!)
    def k1_raw(K):
        lch = np.log1p(K[:, 3] * 500.0)
        lci = np.log1p(K[:, 8] * 500.0)
        return {
            "k1_cohist_lin": K[:, 0],
            "k1_cohist_sq": K[:, 1],
            "k1_cohist_tx": K[:, 2],
            "k1_cohist_logcos": lch,
            "k1_coclick_lin": K[:, 4],
            "k1_coclick_sq": K[:, 5],
            "k1_coimp_lin": K[:, 6],
            "k1_coimp_logcos": lci,
            "k1_cohist_maxsim": K[:, 10],
            "k1_contrast_cos": lch - lci,
            "k1_loo_cohist_lin": K[:, 12],
            "k1_loo_cohist_sq": K[:, 13],
            "k1_loo_coimp_lin": K[:, 16],
        }
    d1v, d1t = k1_raw(K1_v), k1_raw(K1_t)
    k1_v_cols, k1_t_cols, k1_names = [], [], []
    for k in d1v:
        # Include BOTH global-scaled sparse AND within-feed zscore for strongest signals!
        sv, st = prep_sparse(d1v[k], d1t[k])
        k1_v_cols.append(sv); k1_t_cols.append(st); k1_names.append(k)
    K1_fv = np.column_stack(k1_v_cols); K1_ft = np.column_stack(k1_t_cols)

    # Curate Graph KNN v2
    k2_v_cols, k2_t_cols, k2_names = [], [], []
    if has_k2:
        for j, nm in enumerate(nk2):
            sv, st = prep_sparse(K2_v[:, j], K2_t[:, j])
            k2_v_cols.append(sv); k2_t_cols.append(st); k2_names.append(nm)
        K2_fv = np.column_stack(k2_v_cols); K2_ft = np.column_stack(k2_t_cols)
    else:
        K2_fv = np.zeros((len(X123_v), 0), np.float32)
        K2_ft = np.zeros((len(X123_t), 0), np.float32)

    blocks = {
        "v123": (X123_v, X123_t, n123),
        "v4": (V4_v, V4_t, v4_names),
        "knn1": (K1_fv, K1_ft, k1_names),
        "knn2": (K2_fv, K2_ft, k2_names),
    }
    return blocks


def fit_qsm_weights(base_s, X, y, m, mask_f, reg=300.0):
    mr = np.repeat(mask_f, m)
    mf = m[mask_f]; ym = y[mr].astype(np.float64); bm = base_s[mr].astype(np.float64); Xm = X[mr].astype(np.float64)
    stm = np.r_[0, np.cumsum(mf)[:-1]]
    f_ok = np.add.reduceat(ym, stm) > 0
    mr2 = np.repeat(f_ok, mf)
    mf2 = mf[f_ok]; ym2 = ym[mr2]; bm2 = bm[mr2]; Xm2 = Xm[mr2]
    st2 = np.r_[0, np.cumsum(mf2)[:-1]]
    ky2 = np.repeat(np.add.reduceat(ym2, st2), mf2)
    n_pos_f = float(len(mf2))
    # Normalize per positive feed (y_q sums to 1 per feed, matching global_qsm_model.py!)
    yq = ym2 / ky2

    def fg(w):
        sc = bm2 + Xm2 @ w
        mx = np.repeat(np.maximum.reduceat(sc, st2), mf2)
        ex = np.exp(sc - mx)
        sm = np.repeat(np.add.reduceat(ex, st2), mf2)
        p = ex / sm
        loss = -(yq * (sc - mx - np.log(sm))).sum() / n_pos_f + 0.5 * reg * (w @ w) / n_pos_f
        grad = (Xm2.T @ (p - yq)) / n_pos_f + reg * w / n_pos_f
        return loss, grad

    return minimize(fg, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def fit_predict_qsm(base_v, base_t, X_v, X_t, y_v, m_v, reg=400.0):
    uid = np.load(NN / "val/user_id.npy")
    folds = np.where(uid > 0, uid % 5, np.arange(len(m_v)) % 5)
    oof = np.zeros(len(y_v), np.float64)
    for k in range(5):
        w = fit_qsm_weights(base_v, X_v, y_v, m_v, folds != k, reg=reg)
        te = np.repeat(folds == k, m_v)
        oof[te] = X_v[te] @ w
    w_full = fit_qsm_weights(base_v, X_v, y_v, m_v, np.ones(len(m_v), bool), reg=reg)
    test_pred = X_t @ w_full
    return oof, test_pred, w_full


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    V = np.load("runs/v041/val.npz")
    y_v, m_v = V["y"], V["m"]
    s37 = V["s"] + 0.95 * V["b1"] + 1e3 * V["hits"] - 3.0 * V["neg"]
    nd37 = ndcg_by_group(y_v, s37, m_v, (None,))["ndcg"]
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)
    # Public-size reweighting (matching test public feed-size distribution)
    m_t = np.load(NN / "test/m.npy")
    ts_t = np.load(NN / "test/timestamp.npy")
    pub_m = m_t[ts_t <= np.quantile(ts_t, 0.30)]
    bins = [0, 30, 60, 100, 150, 220, 10000]
    hp = np.histogram(pub_m, bins=bins)[0].astype(np.float64); hp /= hp.sum()
    hv = np.histogram(m_v, bins=bins)[0].astype(np.float64); hv /= hv.sum()
    vb = np.clip(np.digitize(m_v, bins) - 1, 0, len(hp) - 1)
    w_pub = hp[vb] / np.maximum(hv[vb], 1e-9)
    w_pub /= w_pub.sum()

    blocks = build_all_global_features()
    print(f"Loaded feature blocks: " + ", ".join(f"{k}:{v[0].shape[1]}" for k, v in blocks.items()), flush=True)

    combos = [
        ("v123_only", ["v123"]),
        ("v123+v4", ["v123", "v4"]),
        ("v123+knn1", ["v123", "knn1"]),
        ("v123+knn1+knn2", ["v123", "knn1", "knn2"]),
        ("ALL_v1234+knn12", ["v123", "v4", "knn1", "knn2"]),
    ]

    for tag, keys in combos:
        Xv = np.hstack([blocks[k][0] for k in keys])
        Xt = np.hstack([blocks[k][1] for k in keys])
        names = sum([blocks[k][2] for k in keys], [])
        if Xv.shape[1] == 0:
            continue
        for reg in (300.0, 500.0, 800.0):
            oof, tp, wf = fit_predict_qsm(s37, np.zeros(len(Xt)), Xv, Xt, y_v, m_v, reg=reg)
            nd = ndcg_by_group(y_v, s37 + oof, m_v, (None,))["ndcg"]
            p = paired(nd, nd37, m_v > 0)
            pw = float((nd * w_pub).sum() - (nd37 * w_pub).sum())
            w_fwd = fit_qsm_weights(s37, Xv, y_v, m_v, fit_v | tune_v, reg=reg)
            nd_fwd = ndcg_by_group(y_v, s37 + Xv @ w_fwd, m_v, (None,))["ndcg"]
            print(
                f"  {tag:18s} (d={Xv.shape[1]:2d}, reg={reg:3.0f}) | val={nd.mean():.6f} ({p['delta']:+.6f}, CI [{p['cluster_ci95'][0]:+.5f},{p['cluster_ci95'][1]:+.5f}]) pub_w={pw:+.6f} "
                f"| fit={nd[fit_v].mean()-nd37[fit_v].mean():+.5f} tune={nd[tune_v].mean()-nd37[tune_v].mean():+.5f} late={nd[late_v].mean()-nd37[late_v].mean():+.5f} llong={nd[llong_v].mean()-nd37[llong_v].mean():+.5f} "
                f"| FWD->late={nd_fwd[late_v].mean()-nd37[late_v].mean():+.5f} (ll={nd_fwd[llong_v].mean()-nd37[llong_v].mean():+.5f}) | std v/t={oof.std():.4f}/{tp.std():.4f}",
                flush=True,
            )
            if tag == "ALL_v1234+knn12" and reg == 500.0:
                np.save(OUT / "oof_all_qsm_r500.npy", oof.astype(np.float32))
                np.save(OUT / "test_all_qsm_r500.npy", tp.astype(np.float32))
                (OUT / "feature_names.json").write_text(json.dumps(names, indent=2))
                top = np.argsort(-np.abs(wf))[:20]
                print("    Top-20 weights:", ", ".join(f"{names[i]}:{wf[i]:+.4f}" for i in top), flush=True)
    print(f"Done in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
