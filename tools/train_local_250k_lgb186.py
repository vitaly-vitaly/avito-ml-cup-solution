"""Local 16-core CPU Standalone 250k-Randomized-Feed 186-Feature (X170 + Causal Global-16) GBDT Suite!
Runs locally while our RTX 4090 pod trains MegaRanker v2 — 100% parallel CPU+GPU throughput!
  - ZERO L1..L6 leakage, ZERO production stopping bias (250k highest-adv feeds with sdays >= 5!)
  - Includes ALL 170 exact float32 C++ slate features + ALL 16 strictly causal Global Signals!
  - Trains 2 diverse LightGBM listwise paradigms:
      L186_soft127: Soft-NDCG CrossEntropy (y/IDCG(K), leaves=127, 1800 trees, native category_id)
      L186_xendcg95: Direct Listwise rank_xendcg (leaves=95, 1400 trees, native category_id)
  - Also caches compact /data/avito_v042/trees_186/{val,test}_X186.npy and audits corr(6L) + v037 lift!
"""

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from avito.metrics import ndcg_by_group
from avito.seqrank import STAT_CUTOFFS
from avito.valstack import soft_target
from tools.build_causal_global16 import G16_NAMES
from tools.make_sub3 import blend as ms_blend, zscore
from tools.score_global_choices import paired, splits
from tools.train_533k_gpu_trees import extract_186
from tools.train_533k_standalone import FEAT_NAMES

NN = Path("artifacts/nn")
F32 = "/data/avito_v042/f32"
G16 = "/data/avito_v042/global16"
OUT = Path("runs/v042/local_lgb186")
BIG = Path("/data/avito_v042/trees_186")


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    BIG.mkdir(parents=True, exist_ok=True)
    names_186 = list(FEAT_NAMES[:-1]) + list(G16_NAMES) + [FEAT_NAMES[-1]]
    assert len(names_186) == 186
    (OUT / "feature_names.json").write_text(json.dumps(names_186, indent=2))
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)

    X_v, m_v, _ = extract_186("val", None, F32, G16, phi_knots, threads=24)
    X_t, m_t, _ = extract_186("test", None, F32, G16, phi_knots, threads=24)
    np.save(BIG / "val_X186.npy", X_v)
    np.save(BIG / "test_X186.npy", X_t)

    adv = np.load("artifacts/random_feeds/train_adv.npy")
    ts_tr = np.load(NN / "train/timestamp.npy")
    cand_feeds = np.flatnonzero((adv > 0.50) & (ts_tr >= STAT_CUTOFFS[0]))
    sel_feeds = np.sort(cand_feeds[np.argsort(-adv[cand_feeds])[:250_000]])
    print(f"Selected {len(sel_feeds):,} randomized feeds (sdays>=5, min_adv={adv[sel_feeds].min():.3f})", flush=True)
    X_tr, m_tr, y_tr, _ = extract_186("train", sel_feeds, F32, G16, phi_knots, threads=24)
    cat_idx = 185

    y_v = np.load(NN / "val/target.npy")
    V = np.load("runs/v041/val.npz")
    s37 = V["s"] + 0.95 * V["b1"] + 1e3 * V["hits"] - 3.0 * V["neg"]
    nd37 = ndcg_by_group(y_v, s37, m_v, (None,))["ndcg"]
    z6L, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)

    def audit(tag, vp, tp):
        vz = zscore(vp, m_v)
        nd = ndcg_by_group(y_v, vp, m_v, (None,))["ndcg"]
        c6 = float(np.corrcoef(vz, z6L)[0, 1])
        print(f"\n=== {tag} STANDALONE | val={nd.mean():.6f} fit={nd[fit_v].mean():.5f} tune={nd[tune_v].mean():.5f} late={nd[late_v].mean():.5f} llong={nd[llong_v].mean():.5f} | corr(6L)={c6:.4f} ===", flush=True)
        for w in (0.05, 0.10, 0.15, 0.20):
            sc = V["tau"] * ((1.0 - w) * V["z"] + w * vz) + 0.95 * V["b1"] + 1e3 * V["hits"] - 3.0 * V["neg"]
            ndb = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
            p = paired(ndb, nd37, m_v > 0)
            print(f"    +v037 w={w:.2f}: all={ndb.mean():.6f} ({p['delta']:+.6f}) fit={ndb[fit_v].mean()-nd37[fit_v].mean():+.5f} tune={ndb[tune_v].mean()-nd37[tune_v].mean():+.5f} late={ndb[late_v].mean()-nd37[late_v].mean():+.5f} llong={ndb[llong_v].mean()-nd37[llong_v].mean():+.5f}", flush=True)
        np.save(OUT / f"val_{tag}.npy", vp.astype(np.float32))
        np.save(OUT / f"test_{tag}.npy", tp.astype(np.float32))

    # 1. LightGBM Soft-NDCG CrossEntropy (leaves=127, 1800 trees, native category_id!)
    t1 = time.time()
    y_soft = soft_target(y_tr, m_tr)
    dtr1 = lgb.Dataset(X_tr, label=y_soft, categorical_feature=[cat_idx], free_raw_data=False)
    p1 = dict(
        objective="cross_entropy", learning_rate=0.035, num_leaves=127, min_data_in_leaf=500,
        feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1, lambda_l2=40.0,
        max_bin=255, verbose=-1, num_threads=24, force_col_wise=True, seed=101,
    )
    m1 = lgb.train(p1, dtr1, 1800)
    vp1 = m1.predict(X_v, raw_score=True, num_threads=24)
    tp1 = m1.predict(X_t, raw_score=True, num_threads=24)
    print(f"L186_soft127 trained in {time.time()-t1:.0f}s", flush=True)
    imp = m1.feature_importance(importance_type="gain")
    tot = imp.sum() + 1e-9
    print("  Top-20 gain:", ", ".join(f"{names_186[i]}:{100*imp[i]/tot:.1f}%" for i in np.argsort(-imp)[:20]), flush=True)
    audit("L186_soft127", vp1, tp1)
    del dtr1

    # 2. LightGBM rank_xendcg (direct listwise NDCG on 250k randomized slates!)
    t1 = time.time()
    dtr2 = lgb.Dataset(X_tr, label=y_tr.astype(np.float32), group=m_tr, categorical_feature=[cat_idx], free_raw_data=False)
    p2 = dict(
        objective="rank_xendcg", learning_rate=0.035, num_leaves=95, min_data_in_leaf=500,
        feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1, lambda_l2=40.0,
        max_bin=255, verbose=-1, num_threads=24, force_col_wise=True, seed=202,
    )
    m2 = lgb.train(p2, dtr2, 1400)
    vp2 = m2.predict(X_v, raw_score=True, num_threads=24)
    tp2 = m2.predict(X_t, raw_score=True, num_threads=24)
    print(f"L186_xendcg95 trained in {time.time()-t1:.0f}s", flush=True)
    audit("L186_xendcg95", vp2, tp2)
    del dtr2

    # 3. LightGBM binary (calibrated log-odds paradigm on 250k randomized slates!)
    t1 = time.time()
    dtr3 = lgb.Dataset(X_tr, label=y_tr.astype(np.float32), categorical_feature=[cat_idx], free_raw_data=True)
    p3 = dict(
        objective="binary", learning_rate=0.035, num_leaves=127, min_data_in_leaf=500,
        feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1, lambda_l2=50.0,
        max_bin=255, verbose=-1, num_threads=24, force_col_wise=True, seed=303,
    )
    m3 = lgb.train(p3, dtr3, 1800)
    vp3 = m3.predict(X_v, raw_score=True, num_threads=24)
    tp3 = m3.predict(X_t, raw_score=True, num_threads=24)
    print(f"L186_bin127 trained in {time.time()-t1:.0f}s", flush=True)
    audit("L186_bin127", vp3, tp3)

    ve = 0.45 * zscore(vp1, m_v) + 0.30 * zscore(vp2, m_v) + 0.25 * zscore(vp3, m_v)
    te = 0.45 * zscore(tp1, m_t) + 0.30 * zscore(tp2, m_t) + 0.25 * zscore(tp3, m_t)
    audit("L186_ENS3", ve, te)
    print(f"\nLOCAL 250k 186-FEAT GBDT SUITE COMPLETE in {time.time()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
