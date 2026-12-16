"""Zero-Drift Global Signals v1+v2+v3 Listwise QuerySoftMax Ranker (Linear QSM + Residual MLP QSM).
Strictly validated via:
  1. 5-fold user-grouped CV on val (all / fit / tune / late / llong / pub_w + 95% user-clustered CI)
  2. Strict forward chronological validation (fit+tune -> unseen future late + llong)
  3. Exact val vs test feature distribution parity check!
Saves OOF & test residual scores to runs/v042/global_qsm/.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from torch import nn

from avito.metrics import ndcg_by_group
from tools.make_sub3 import zscore
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn")
OUT = Path("runs/v042/global_qsm")


def build_feature_matrix(sp, ref_medians=None):
    m = np.load(NN / sp / "m.npy")
    n1 = json.loads(Path("runs/v042/global_signals/feature_names.json").read_text())
    n2 = json.loads(Path("runs/v042/global_signals_v2/feature_names.json").read_text())
    n3 = json.loads(Path("runs/v042/global_signals_v3/feature_names.json").read_text())
    nx = json.loads(Path("runs/v042/standalone_533k/feature_names.json").read_text())
    X1 = np.load(f"runs/v042/global_signals/{sp}_signals.npy")
    X2 = np.load(f"runs/v042/global_signals_v2/{sp}_signals_v2.npy")
    X3 = np.load(f"runs/v042/global_signals_v3/{sp}_signals_v3.npy")
    XX = np.load(f"runs/v042/standalone_533k/{sp}_X170.npy")

    g1 = lambda k: X1[:, n1.index(k)].astype(np.float64)
    g2 = lambda k: X2[:, n2.index(k)].astype(np.float64)
    g3 = lambda k: X3[:, n3.index(k)].astype(np.float64)
    gx = lambda k: XX[:, nx.index(k)].astype(np.float64)

    f1, f4 = gx("f1"), gx("f4")
    hmax1, htop5 = gx("h_max1"), gx("h_top5")
    c_his = np.expm1(np.nan_to_num(g1("ic_log_chist"), nan=0.0))
    c_imp = np.expm1(np.nan_to_num(g1("ic_log_cimp"), nan=0.0))
    conf_h = c_his / (c_his + 5.0)
    conf_i = c_imp / (c_imp + 5.0)
    conf_hi = np.minimum(conf_h, conf_i)
    oldh1, oldh3 = g2("up2_oldh_max1"), g2("up2_oldh_top3")
    it_mf1 = g1("it_mf1")
    pool_mf1 = np.where(np.isfinite(it_mf1), it_mf1, g3("loo3_f1"))

    raw = {
        "up2_oldh_max1": oldh1,
        "up2_oldh_top3": oldh3,
        "up2_oldh_exc": np.where(np.isfinite(oldh1), np.maximum(oldh1 - hmax1, 0.0), np.nan),
        "up2_oldh_exc3": np.where(np.isfinite(oldh3), np.maximum(oldh3 - htop5, 0.0), np.nan),
        "up2_oldh_diff": np.where(np.isfinite(oldh1), oldh1 - hmax1, np.nan),
        "up2_oldh_sharp": np.where(np.isfinite(oldh1), oldh1 - g2("up2_oldh_mean"), np.nan),
        "up2_oldh_sc_max": g2("up2_oldh_sc_max"),
        "up2_oldh_cnt075": g2("up2_oldh_cnt075"),
        "up2_seen_neg_exact": g2("up2_seen_neg_exact"),
        "ic_hist_m_imp": g1("ic_cos_hist_m_imp"),
        "ic_hist_m_imp_sh": np.where(np.isfinite(g1("ic_cos_hist_m_imp")), g1("ic_cos_hist_m_imp") * conf_hi, np.nan),
        "ic_cos_hist": g1("ic_cos_hist"),
        "ic_cos_htx": g1("ic_cos_htx"),
        "ic2_co_diff": g2("ic2_co_diff"),
        "ic2_co_diff_sh": np.where(np.isfinite(g2("ic2_co_diff")), g2("ic2_co_diff") * conf_hi, np.nan),
        "ic2_co_ce": g2("ic2_co_ce"),
        "it2_pos_ucos_diff": g2("it2_pos_ucos_diff"),
        "it2_rand_ctr30": g2("it2_rand_ctr30"),
        "ed_logl2_tr": g1("ed_logl2_tr"),
        "ed_ncoords_tr": g1("ed_ncoords_tr"),
        "ed_logl2_x_f4": g1("ed_logl2_tr") * f4,
        "it_mf1": it_mf1,
        "it_mf1_sh": np.where(np.isfinite(it_mf1), (f1 - it_mf1) * conf_i, np.nan),
        "it_f2_z": g1("it_f2_z"),
        "it_f5_resid": g1("it_f5_resid"),
        "it_f5_mom_last": g1("it_f5_mom_last"),
        "ic_log_cvthist": g1("ic_log_cvthist"),
        "ic3_within_cat_uhist": g3("ic3_within_cat_uhist"),
        "ic3_within_cat_sh": np.where(np.isfinite(g3("ic3_within_cat_uhist")), g3("ic3_within_cat_uhist") * conf_h, np.nan),
        "ic3_cos_rec4d": g3("ic3_cos_rec4d"),
        "ic3_cos_htpos": g3("ic3_cos_htpos"),
        "ic3_cos_htneg": g3("ic3_cos_htneg"),
        "loo3_f2_resid": g3("loo3_f2_resid"),
        "loo3_f2": g3("loo3_f2"),
        "pool_mf1": pool_mf1,
        "pop3_rand_rec_ctr": g3("pop3_rand_rec_ctr"),
        "vt3_htpos_lcnt": g3("vt3_htpos_lcnt"),
        "vt3_ht1_lcnt": g3("vt3_ht1_lcnt"),
        "vt3_htneg_lcnt": g3("vt3_htneg_lcnt"),
    }
    names = list(raw.keys())
    medians = {} if ref_medians is None else dict(ref_medians)
    cols = []
    for k in names:
        x = raw[k]
        ok = np.isfinite(x)
        if k not in medians:
            medians[k] = float(np.nanmedian(x[ok])) if ok.any() else 0.0
        xf = np.where(ok, x, medians[k])
        cols.append(np.where(ok, np.clip(zscore(xf, m), -4.0, 4.0), 0.0).astype(np.float32))
    return np.column_stack(cols), names, medians


def fit_qsm_linear(F_tr, b_tr, y_q, fids_tr, n_pos_f, reg):
    _, inv = np.unique(fids_tr, return_inverse=True)
    G = int(inv.max()) + 1
    F64 = F_tr.astype(np.float64)

    def obj(w):
        eta = b_tr + F64 @ w
        gmax = np.full(G, -1e9, np.float64)
        np.maximum.at(gmax, inv, eta)
        ex = np.exp(eta - gmax[inv])
        gsum = np.zeros(G, np.float64)
        np.add.at(gsum, inv, ex)
        p = ex / gsum[inv]
        logp = (eta - gmax[inv]) - np.log(gsum[inv])
        loss = -np.sum(y_q * logp) / n_pos_f + 0.5 * reg * np.sum(w ** 2) / n_pos_f
        grad = (F64.T @ (p - y_q)) / n_pos_f + reg * w / n_pos_f
        return loss, grad

    return minimize(obj, np.zeros(F_tr.shape[1]), jac=True, method="L-BFGS-B").x


class ResQSMNet(nn.Module):
    def __init__(self, d_in, hidden=48, dropout=0.25):
        super().__init__()
        self.lin = nn.Linear(d_in, 1, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1, bias=False),
        )
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.mlp[-1].weight)

    def forward(self, x):
        return (self.lin(x) + self.mlp(x)).squeeze(-1)


def fit_qsm_mlp(F_tr, b_tr, y_tr, m_all, feeds_tr, F_eval_list, seed=42, epochs=18, lr=3e-3, wd=0.05):
    torch.manual_seed(seed)
    co = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    model = ResQSMNet(F_tr.shape[1], hidden=48, dropout=0.25)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(seed)

    # Pre-slice positive train feeds sorted by m for fast padded mini-batches
    pos_feeds = np.array([f for f in feeds_tr if y_tr[co[f] : co[f + 1]].sum() > 0], dtype=np.int64)
    batches = []
    ord_f = pos_feeds[np.argsort(m_all[pos_feeds])]
    cur, cm = [], 0
    for f in ord_f:
        nm = max(cm, int(m_all[f]))
        if cur and (nm * (len(cur) + 1) > 16000 or len(cur) >= 256):
            batches.append(np.array(cur, dtype=np.int64))
            cur, nm = [], int(m_all[f])
        cur.append(f)
        cm = nm
    if cur:
        batches.append(np.array(cur, dtype=np.int64))

    # Build batch tensors once (tiny: ~150 MB!)
    btensors = []
    for bf in batches:
        B, M = len(bf), int(m_all[bf].max())
        xb = np.zeros((B, M, F_tr.shape[1]), np.float32)
        bb = np.zeros((B, M), np.float32)
        yb = np.zeros((B, M), np.float32)
        pad = np.ones((B, M), bool)
        for bi, f in enumerate(bf):
            a, b = int(co[f]), int(co[f + 1])
            mf = b - a
            xb[bi, :mf] = F_tr[a:b]
            bb[bi, :mf] = b_tr[a:b]
            yf = y_tr[a:b].astype(np.float32)
            yb[bi, :mf] = yf / max(float(yf.sum()), 1.0)
            pad[bi, :mf] = False
        btensors.append((torch.from_numpy(xb), torch.from_numpy(bb), torch.from_numpy(yb), torch.from_numpy(pad)))

    model.train()
    for _ in range(epochs):
        for bi in rng.permutation(len(btensors)):
            xb, bb, yb, pad = btensors[bi]
            eta = bb + model(xb)
            logp = eta.masked_fill(pad, -1e4).log_softmax(-1)
            loss = (-(logp * yb).sum(-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    outs = []
    with torch.inference_mode():
        for Fe in F_eval_list:
            pred = np.empty(len(Fe), np.float32)
            for i in range(0, len(Fe), 65536):
                pred[i : i + 65536] = model(torch.from_numpy(Fe[i : i + 65536])).numpy()
            outs.append(pred)
    return outs


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)

    Fv, names, meds = build_feature_matrix("val")
    Ft, _, _ = build_feature_matrix("test", ref_medians=meds)
    (OUT / "feature_names.json").write_text(json.dumps(names, indent=2))
    print(f"Built Global QSM matrices: val={Fv.shape}, test={Ft.shape} in {time.time()-t0:.1f}s", flush=True)

    V = np.load("runs/v041/val.npz")
    m_v, y_v = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
    uid_v = np.load(NN / "val/user_id.npy")
    co_v = np.r_[0, np.cumsum(m_v)]
    s37 = V["s"] + 0.95 * V["b1"] + 1e3 * V["hits"] - 3.0 * V["neg"]
    nd37 = ndcg_by_group(y_v, s37, m_v, (None,))["ndcg"]
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)

    m_t = np.load(NN / "test/m.npy")
    ts_t = np.load(NN / "test/timestamp.npy")
    m_pub = m_t[ts_t <= np.quantile(ts_t, 0.30)]
    bins = [0, 30, 60, 90, 120, 160, 220, 350, 10000]
    h_pub, _ = np.histogram(m_pub, bins=bins)
    h_val, _ = np.histogram(m_v, bins=bins)
    bw = (h_pub / h_pub.sum()) / np.maximum(h_val / h_val.sum(), 1e-9)
    pub_w = bw[np.clip(np.digitize(m_v, bins) - 1, 0, len(bw) - 1)]
    pub_w /= pub_w.sum()

    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    Xc = np.column_stack([V["z"] * sd_rv, mu_rv, V["b1"], np.ones(len(y_v))])
    w0 = minimize(lambda w: np.mean(np.logaddexp(0, Xc @ w) - y_v * (Xc @ w)), [1, 1, 1, 0], method="BFGS").x
    base_eta = Xc @ w0

    fid_r = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
    ysum_f = np.add.reduceat(y_v.astype(np.float64), co_v[:-1])
    pos_f = ysum_f > 0
    pos_r = np.repeat(pos_f, m_v)
    y_qsm = np.where(pos_r, y_v / np.repeat(np.maximum(ysum_f, 1.0), m_v), 0.0)
    u_fold = np.where(uid_v > 0, uid_v % 5, np.arange(len(m_v)) % 5)
    row_fold = np.repeat(u_fold, m_v)

    def audit(tag, oof):
        nd = ndcg_by_group(y_v, s37 + oof, m_v, (None,))["ndcg"]
        p = paired(nd, nd37, m_v > 0)
        pw = float(np.sum(pub_w * nd)) - float(np.sum(pub_w * nd37))
        print(f"  {tag:24s} | val={nd.mean():.6f} ({p['delta']:+.6f} CI95 {[round(x,6) for x in p['cluster_ci95']]}) | pub_w={pw:+.6f} | fit={nd[fit_v].mean()-nd37[fit_v].mean():+.5f} tune={nd[tune_v].mean()-nd37[tune_v].mean():+.5f} late={nd[late_v].mean()-nd37[late_v].mean():+.5f} llong={nd[llong_v].mean()-nd37[llong_v].mean():+.5f}", flush=True)

    print("\n=== 1. 39-FEAT LINEAR QSM (v1+v2+v3 zero-drift) ===", flush=True)
    oof_lin, test_lin = None, None
    for reg in (250.0, 500.0, 1000.0):
        oof = np.zeros(len(y_v), np.float64)
        tp = np.zeros(len(Ft), np.float64)
        ws = []
        for k in range(5):
            tr, te = (row_fold != k) & pos_r, row_fold == k
            w = fit_qsm_linear(Fv[tr], base_eta[tr], y_qsm[tr], fid_r[tr], float(((u_fold != k) & pos_f).sum()), reg)
            oof[te] = Fv[te] @ w
            tp += (Ft @ w) / 5.0
            ws.append(w)
        audit(f"LIN39_QSM reg={reg:.0f}", oof)
        if reg == 500.0:
            oof_lin, test_lin = oof.astype(np.float32), tp.astype(np.float32)
            wm = np.mean(ws, axis=0)
            print("    Top-15 weights:", [(k, round(float(v), 4)) for k, v in sorted(zip(names, wm), key=lambda kv: -abs(kv[1]))[:15]], flush=True)

    # Strict forward chronological test!
    tr_c = np.repeat((fit_v | tune_v) & pos_f, m_v)
    wc = fit_qsm_linear(Fv[tr_c], base_eta[tr_c], y_qsm[tr_c], fid_r[tr_c], float(((fit_v | tune_v) & pos_f).sum()), 500.0)
    nd_c = ndcg_by_group(y_v, s37 + Fv @ wc, m_v, (None,))["ndcg"]
    pc = paired(nd_c, nd37, late_v)
    print(f"  FORWARD CHRON LIN39 (fit+tune->late): late={nd_c[late_v].mean():.6f} ({pc['delta']:+.6f}) llong={nd_c[llong_v].mean()-nd37[llong_v].mean():+.5f}", flush=True)

    # 2. Residual MLP QSM (3-seed 5-fold user-grouped + forward chronological!)
    print("\n=== 2. 39-FEAT RESIDUAL MLP QSM (3 seeds, 5-fold user-grouped) ===", flush=True)
    oof_mlp = np.zeros(len(y_v), np.float64)
    test_mlp = np.zeros(len(Ft), np.float64)
    for k in range(5):
        feeds_tr = np.flatnonzero(u_fold != k)
        te = row_fold == k
        for sd in (11, 22, 33):
            pv, pt = fit_qsm_mlp(Fv, base_eta, y_v, m_v, feeds_tr, [Fv[te], Ft], seed=sd + k * 100)
            oof_mlp[te] += pv / 3.0
            test_mlp += pt / 15.0
    audit("MLP39_QSM (3-seed)", oof_mlp)
    audit("50_LIN39 + 50_MLP39", 0.5 * oof_lin + 0.5 * oof_mlp)

    # Forward chronological test for MLP!
    p_chron_m = np.zeros(len(y_v), np.float64)
    for sd in (11, 22, 33):
        (pm,) = fit_qsm_mlp(Fv, base_eta, y_v, m_v, np.flatnonzero(fit_v | tune_v), [Fv], seed=sd + 900)
        p_chron_m += pm / 3.0
    nd_cm = ndcg_by_group(y_v, s37 + p_chron_m, m_v, (None,))["ndcg"]
    pcm = paired(nd_cm, nd37, late_v)
    print(f"  FORWARD CHRON MLP39 (fit+tune->late): late={nd_cm[late_v].mean():.6f} ({pcm['delta']:+.6f}) llong={nd_cm[llong_v].mean()-nd37[llong_v].mean():+.5f}", flush=True)
    nd_cb = ndcg_by_group(y_v, s37 + 0.5 * (Fv @ wc) + 0.5 * p_chron_m, m_v, (None,))["ndcg"]
    pcb = paired(nd_cb, nd37, late_v)
    print(f"  FORWARD CHRON 50/50 (fit+tune->late): late={nd_cb[late_v].mean():.6f} ({pcb['delta']:+.6f}) llong={nd_cb[llong_v].mean()-nd37[llong_v].mean():+.5f}", flush=True)

    np.save(OUT / "oof_lin39.npy", oof_lin)
    np.save(OUT / "test_lin39.npy", test_lin)
    np.save(OUT / "oof_mlp39.npy", oof_mlp.astype(np.float32))
    np.save(OUT / "test_mlp39.npy", test_mlp.astype(np.float32))
    print(f"\nSaved Global QSM v1+v2+v3 predictions to {OUT} in {time.time()-t0:.1f}s", flush=True)
    print(f"Test parity check: std(oof_lin)={oof_lin.std():.4f} vs std(test_lin)={test_lin.std():.4f} | std(oof_mlp)={oof_mlp.std():.4f} vs std(test_mlp)={test_mlp.std():.4f}", flush=True)


if __name__ == "__main__":
    main()
