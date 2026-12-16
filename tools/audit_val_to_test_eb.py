"""Chronological fit+tune -> late audit of exact val->test EB (Item, User-Cat, Same-User Repeat POS)!"""
from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from avito.metrics import ndcg_by_group
from tools.f5_future import fit_init
from tools.make_sub3 import blend as ms_blend
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import splits

NN = Path("artifacts/nn"); CACHE = Path("artifacts/future_counter/v1")
m_v, y_v = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
iid_v = np.load(NN / "val/item_id.npy")
uid_v = np.repeat(np.load(NN / "val/user_id.npy"), m_v)
cat_v = np.load(NN / "val/category_id.npy")
fit_v, tune_v, late_v = splits()
r_ft, r_la = np.repeat(fit_v | tune_v, m_v), np.repeat(late_v, m_v)

v023_zv = np.load(CACHE / "val_z.npy")
L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
bz = v023_zv + 0.075 * (M_zv - L_zv)
mu_rv, sd_rv = raw_ens_stats("val", m_v)
Xv = np.column_stack([bz * sd_rv, mu_rv, np.ones(len(y_v))])
w = minimize(lambda w: np.mean(np.logaddexp(0, Xv @ w) - y_v * (Xv @ w)), [1, 1, 0], method="BFGS").x
tg, _ = fit_init(bz, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
s1 = (0.25 * tg + 0.75 * (w[0] * sd_rv)) * bz
has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
b1 = np.load("runs/mega-counter-v2/val_b1.npy"); b1 = np.where(has_v, b1 - b1[~has_v].mean(), 0.0)
R292 = Path("runs/v042/pod_pull/rankers_292k_graph")
r292 = (
    0.22 * np.load(R292 / "val_R292_CB_QSM_d6.npy") + 0.20 * np.load(R292 / "val_R292_CB_QSM_d7.npy")
    + 0.24 * np.load(R292 / "val_R292_XGB_BCE_d6.npy") + 0.34 * np.load(R292 / "val_R292_XGB_LG63.npy")
).astype(np.float64)
clean = s1 + 0.95 * b1 + 0.80 * r292
hits_v, _, _ = fixed_hits("val"); neg_v = same_user_repeat_neg_mask("val")
ev = clean + 1e3 * hits_v - 3.0 * neg_v

cf = minimize(
    lambda w: np.mean(np.logaddexp(0, w[0] * clean[r_ft] + w[1] * mu_rv[r_ft] + w[2]) - y_v[r_ft] * (w[0] * clean[r_ft] + w[1] * mu_rv[r_ft] + w[2])),
    [1, 0.5, -3.5], method="BFGS",
).x
p_ft = expit(np.clip(cf[0] * clean[r_ft] + cf[1] * mu_rv[r_ft] + cf[2], -20, 20))


def qsm_la(sc):
    st = np.r_[0, np.cumsum(m_v)[:-1]]; pos = np.add.reduceat(y_v, st); ok = late_v & (pos > 0); rm = np.repeat(ok, m_v)
    sf = sc[rm]; yf = y_v[rm].astype(np.float64); mf = m_v[ok]; stf = np.r_[0, np.cumsum(mf)[:-1]]
    pf = np.repeat(pos[ok], mf); mx = np.repeat(np.maximum.reduceat(sf, stf), mf); sm = np.repeat(np.add.reduceat(np.exp(sf - mx), stf), mf)
    return float(-np.sum((yf / pf) * ((sf - mx) - np.log(sm))) / len(mf))


def nd_la(sc):
    return float(ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"][late_v].mean())


q0, nd0 = qsm_la(clean), nd_la(ev)
print(f"BASE late: QSM={q0:.5f} NDCG={nd0:.6f}", flush=True)

df_it = pl.DataFrame({"i": iid_v[r_ft], "y": y_v[r_ft].astype(np.float64), "p": p_ft}).group_by("i").agg([pl.len().alias("c"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("ep")])
j_it = pl.DataFrame({"row": np.arange(len(iid_v), dtype=np.int32), "i": iid_v}).join(df_it, on="i", how="left").fill_null(0.0).sort("row")
cnt_i, pos_i, ep_i = j_it["c"].to_numpy(), j_it["pos"].to_numpy(), j_it["ep"].to_numpy()
print(f"Item overlap on late: {(cnt_i[r_la]>0).mean():.3f}", flush=True)
for pr in (0.15, 0.25, 0.40, 0.70):
    eb = np.where(cnt_i > 0, np.log((pos_i + pr) / (ep_i + pr)), 0.0)
    for a in (0.25, 0.35, 0.50, 0.70):
        print(f"  ItemEB pr={pr:.2f} a={a:.2f}: dQSM_L={qsm_la(clean+a*eb)-q0:+.5f} dNDCG_L={nd_la(ev+a*eb)-nd0:+.6f}", flush=True)

df_uc = pl.DataFrame({"u": uid_v[r_ft], "cat": cat_v[r_ft], "y": y_v[r_ft].astype(np.float64), "p": p_ft}).filter(pl.col("u") > 0).group_by(["u", "cat"]).agg([pl.len().alias("c"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("ep")])
j_uc = pl.DataFrame({"row": np.arange(len(iid_v), dtype=np.int32), "u": uid_v, "cat": cat_v}).join(df_uc, on=["u", "cat"], how="left").fill_null(0.0).sort("row")
cnt_uc, pos_uc, ep_uc = j_uc["c"].to_numpy(), j_uc["pos"].to_numpy(), j_uc["ep"].to_numpy()
print(f"User-Cat overlap on late: {(cnt_uc[r_la]>0).mean():.3f}", flush=True)
for pr in (0.30, 0.60, 1.0):
    eb = np.where(cnt_uc > 0, np.log((pos_uc + pr) / (ep_uc + pr)), 0.0)
    for a in (0.20, 0.40):
        print(f"  UC_EB  pr={pr:.2f} a={a:.2f}: dQSM_L={qsm_la(clean+a*eb)-q0:+.5f} dNDCG_L={nd_la(ev+a*eb)-nd0:+.6f}", flush=True)

df_ui1 = pl.DataFrame({"u": uid_v[r_ft], "i": iid_v[r_ft], "y": y_v[r_ft]}).filter((pl.col("u") > 0) & (pl.col("y") == 1)).select(["u", "i"]).unique().with_columns(pl.lit(1).alias("rpos"))
j_ui1 = pl.DataFrame({"row": np.arange(len(iid_v), dtype=np.int32), "u": uid_v, "i": iid_v}).join(df_ui1, on=["u", "i"], how="left").fill_null(0).sort("row")
rp = (j_ui1["rpos"].to_numpy() > 0) & r_la
print(f"Same-User Repeat POS on late: n={rp.sum()} | true CTR={y_v[rp].mean():.4f} vs pred p={expit(cf[0]*clean[rp]+cf[1]*mu_rv[rp]+cf[2]).mean():.4f}", flush=True)
if rp.sum() > 0:
    rpf = (j_ui1["rpos"].to_numpy() > 0).astype(np.float64)
    for b in (-3.0, -1.5, -0.8, 0.8, 1.5):
        print(f"  RepeatPOS shift={b:+.1f}: dQSM_L={qsm_la(clean+b*rpf)-q0:+.5f} dNDCG_L={nd_la(ev+b*rpf)-nd0:+.6f}", flush=True)
