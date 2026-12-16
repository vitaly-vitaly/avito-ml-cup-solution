"""Audit Neural F5TrajNN blended with Counter-Physics v7 (d6, lg47, CB6, BP2) + B1 + V6 + within_feed_prop on 122k 4-win CV + val!"""

from pathlib import Path
import numpy as np
from avito.metrics import ndcg_by_group
from tools.score_global_choices import splits

NN = Path("artifacts/nn")
C = Path("artifacts/future_counter/v1")
V7 = Path("runs/v042/pod_pull/counter_v7")
FJ = Path("runs/v042/pod_pull/f5_traj_nn")
WFP = Path("runs/v042/within_feed_prop")

# Load 122k OOF ground truth & base init
y_tr = np.load(C / "train_y.npy")
m_tr = np.load(C / "train_sizes.npy")
init_tr = np.load(C / "train_init.npy").astype(np.float64)
has_tr = ~np.isnan(np.load(C / "train_x.npy", mmap_mode="r")[:, 0])

# Load val ground truth & calibrated v037 init_v
from scipy.optimize import minimize
from tools.f5_future import fit_init
from tools.make_sub3 import blend as ms_blend
from tools.make_sub_v037 import raw_ens_stats

y_v = np.load(NN / "val/target.npy")
m_v = np.load(NN / "val/m.npy")
has_v = ~np.isnan(np.load(C / "val_x.npy", mmap_mode="r")[:, 0])
v023_zv = np.load(C / "val_z.npy")
L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
bz_v = v023_zv + 0.075 * (M_zv - L_zv)
mu_rv, sd_rv = raw_ens_stats("val", m_v)
Xv_cal = np.column_stack([bz_v * sd_rv, mu_rv, np.ones(len(y_v))])
res_v = minimize(lambda w: np.mean(np.logaddexp(0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1, 1, 0], method="BFGS")
tau_g, _ = fit_init(bz_v, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
tau_fv = 0.25 * tau_g + 0.75 * (res_v.x[0] * sd_rv)
init_v = tau_fv * bz_v + res_v.x[1] * mu_rv + res_v.x[2]
fit_v, tune_v, late_v = splits()
llong_v = late_v & (m_v > 150)

# Load test masks (pub/priv proxy = early/late half of test)
m_t = np.load(NN / "test/m.npy")
has_t = ~np.isnan(np.load(C / "test_x.npy", mmap_mode="r")[:, 0])
ts_t = np.load(NN / "test/timestamp.npy")
med_t = np.median(ts_t)
pub_t = np.repeat(ts_t <= med_t, m_t)
priv_t = ~pub_t

def center(arr, mask):
    a = arr.astype(np.float64)
    return np.where(mask, a - a[~mask].mean() if (~mask).any() else a, 0.0)

def bce(logits, y):
    return float(np.mean(np.logaddexp(0.0, logits) - y * logits))

# Load all counter models
models = {}
for name, p_oof, p_val, p_tst in [
    ("B1",   "runs/mega-counter-v2/oof_b1.npy", "runs/mega-counter-v2/val_b1.npy", "runs/mega-counter-v2/test_b1.npy"),
    ("V6",   "runs/v042/counter_v6/oof_V6_LGB31_3s.npy", "runs/v042/counter_v6/val_V6_LGB31_3s.npy", "runs/v042/counter_v6/test_V6_LGB31_3s.npy"),
    ("d6",   V7 / "oof_V7_XGB_d6_pure.npy", V7 / "val_V7_XGB_d6_pure.npy", V7 / "test_V7_XGB_d6_pure.npy"),
    ("lg47", V7 / "oof_V7_XGB_lg47_pure.npy", V7 / "val_V7_XGB_lg47_pure.npy", V7 / "test_V7_XGB_lg47_pure.npy"),
    ("CB6",  V7 / "oof_V7_CB6_pure.npy", V7 / "val_V7_CB6_pure.npy", V7 / "test_V7_CB6_pure.npy"),
    ("BP2",  V7 / "oof_V7_PASS2_BP_pure.npy", V7 / "val_V7_PASS2_BP_pure.npy", V7 / "test_V7_PASS2_BP_pure.npy"),
    ("TRAJ", FJ / "oof_traj_nn.npy", FJ / "val_traj_nn.npy", FJ / "test_traj_nn.npy"),
]:
    if not Path(p_oof).exists():
        print(f"SKIP missing {name}: {p_oof}")
        continue
    o, v, t = np.load(p_oof).astype(np.float64), np.load(p_val).astype(np.float64), np.load(p_tst).astype(np.float64)
    # Note: B1 & V6 are raw residuals (centered on ~has); V7 pure & TRAJ are already 0 on ~has!
    if name in ("B1", "V6"):
        o, v, t = center(o, has_tr), center(v, has_v), center(t, has_t)
    else:
        o, v, t = np.where(has_tr, o, 0.0), np.where(has_v, v, 0.0), np.where(has_t, t, 0.0)
    models[name] = (o, v, t)

wfp_o = np.load(WFP / "oof_lin_v040.npy").astype(np.float64)
wfp_v = np.load(WFP / "val_lin_v040.npy").astype(np.float64)
wfp_t = np.load(WFP / "test_lin_v040.npy").astype(np.float64)

# Correlation matrix on has_tr rows
names = list(models.keys())
print("Correlation on 122k has_obs rows:")
M = np.column_stack([models[k][0][has_tr] for k in names])
Cmat = np.corrcoef(M, rowvar=False)
print("      " + " ".join(f"{k:>6s}" for k in names))
for i, k in enumerate(names):
    print(f"{k:5s} " + " ".join(f"{Cmat[i,j]:6.3f}" for j in range(len(names))))

print("\nAudit (122k 4-win CV NDCG + OBS_ll + val NDCG + val_OBS_ll + test PUB_obs/PRIV_obs mean):")
def ev(tag, o, v, t):
    nd4 = ndcg_by_group(y_tr, init_tr + o, m_tr, (None,))["ndcg"].mean()
    ll4 = bce(init_tr[has_tr] + o[has_tr], y_tr[has_tr])
    ndv = ndcg_by_group(y_v, init_v + v, m_v, (None,))["ndcg"]
    llv = bce(init_v[has_v] + v[has_v], y_v[has_v])
    po = t[has_t & pub_t].mean()
    pro = t[has_t & priv_t].mean()
    print(f"  {tag:36s} | 4win={nd4:.6f} 4w_ll={ll4:.6f} | val={ndv.mean():.6f} (late={ndv[late_v].mean():.5f}) v_ll={llv:.6f} | T_pub={po:+.4f} T_priv={pro:+.4f}")

for k in names:
    ev(f"SOLO {k}", *models[k])

# Test blends
o_d6, v_d6, t_d6 = models["d6"]
o_lg, v_lg, t_lg = models["lg47"]
o_cb, v_cb, t_cb = models["CB6"]
o_bp, v_bp, t_bp = models["BP2"]
o_tr, v_tr, t_tr = models["TRAJ"]
o_b1, v_b1, t_b1 = models["B1"]
o_v6, v_v6, t_v6 = models["V6"]

ev("v042a_cp (0.50*B1+0.45*V6)", 0.50*o_b1+0.45*o_v6, 0.50*v_b1+0.45*v_v6, 0.50*t_b1+0.45*t_v6)
ev("V7_trees (.45 d6+.45 lg+.10 CB)", 0.45*o_d6+0.45*o_lg+0.10*o_cb, 0.45*v_d6+0.45*v_lg+0.10*v_cb, 0.45*t_d6+0.45*t_lg+0.10*t_cb)
for w_nn in (0.05, 0.10, 0.15, 0.20, 0.25):
    w_t = 1.0 - w_nn
    o = w_t*(0.45*o_d6+0.45*o_lg+0.10*o_cb) + w_nn*o_tr
    v = w_t*(0.45*v_d6+0.45*v_lg+0.10*v_cb) + w_nn*v_tr
    t = w_t*(0.45*t_d6+0.45*t_lg+0.10*t_cb) + w_nn*t_tr
    ev(f"V7_trees + {w_nn:.2f}*TRAJ_NN", o, v, t)

for w_nn in (0.10, 0.15, 0.20):
    o = 0.20*o_b1 + 0.15*o_v6 + 0.25*o_d6 + 0.20*o_lg + 0.08*o_cb + 0.04*o_bp + w_nn*o_tr
    s = 0.20 + 0.15 + 0.25 + 0.20 + 0.08 + 0.04 + w_nn
    o /= s
    v = (0.20*v_b1 + 0.15*v_v6 + 0.25*v_d6 + 0.20*v_lg + 0.08*v_cb + 0.04*v_bp + w_nn*v_tr) / s
    t = (0.20*t_b1 + 0.15*t_v6 + 0.25*t_d6 + 0.20*t_lg + 0.08*t_cb + 0.04*t_bp + w_nn*t_tr) / s
    ev(f"GRAND_CP (nn={w_nn:.2f})", o, v, t)
    ev(f"GRAND_CP (nn={w_nn:.2f}) + 0.7*wfp", o + 0.7*wfp_o, v + 0.7*wfp_v, t + 0.7*wfp_t)
