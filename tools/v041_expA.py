"""Exp A: propagate later-f5 evidence within feed (same category / other categories)."""
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from avito.metrics import ndcg_by_group
from tools.score_global_choices import paired

V = np.load("runs/v041/val.npz")
s, b1, has, hits, neg, y, m = V["s"], V["b1"], V["has"], V["hits"], V["neg"], V["y"], V["m"]
fit, tune, late = V["fit"], V["tune"], V["late"]
cat = np.load("artifacts/nn/val/category_id.npy")
f = np.repeat(np.arange(len(m)), m)

# calibrate intercept for probabilities
def ll(c, x):
    z = x + c
    return np.mean(np.logaddexp(0, z) - y * z)
c0 = minimize(lambda c: ll(c[0], s), [0.0]).x[0]
c1 = minimize(lambda c: ll(c[0], s + 0.95 * b1), [0.0]).x[0]
p0 = expit(s + c0)
p1 = expit(s + 0.95 * b1 + c1)
d = p1 - p0
lo = np.log(p1) - np.log(p0)
df = pl.DataFrame({"f": f, "c": cat, "d": d, "p1": p1, "has": has})
df = df.with_columns(
    (pl.col("d").sum().over(["f", "c"]) - pl.col("d")).alias("dcat"),
    (pl.col("d").sum().over("f") - pl.col("d").sum().over(["f", "c"])).alias("doth"),
    (pl.col("p1").sum().over(["f", "c"]) - pl.col("p1")).alias("pcat"),
    (pl.col("p1").sum().over("f") - pl.col("p1")).alias("pfeed"),
    (pl.col("d").clip(0, None).max().over(["f", "c"])).alias("dmaxcat"),
)
X = {k: df[k].to_numpy() for k in ("dcat", "doth", "pcat", "pfeed", "dmaxcat")}
base = s + 0.95 * b1 + 1e3 * hits - 3.0 * neg
nd0 = ndcg_by_group(y, base, m, (None,))["ndcg"]
print("base", nd0.mean(), nd0[tune].mean(), nd0[late].mean())

def ev(w, keys):
    sc = base + sum(wi * X[k] for wi, k in zip(w, keys))
    return ndcg_by_group(y, sc, m, (None,))["ndcg"]

for keys in (["dcat"], ["doth"], ["dcat", "doth"], ["pcat"], ["pcat", "pfeed"], ["dmaxcat"]):
    for scale in (0.5, 1, 2, 4, 8):
        for sign in (1, -1):
            w = [sign * scale] * len(keys)
            nd = ev(w, keys)
            pf, pt, pl_ = paired(nd, nd0, fit), paired(nd, nd0, tune), paired(nd, nd0, late)
            print(keys, w, f"fit {pf['delta']:+.6f} tune {pt['delta']:+.6f} late {pl_['delta']:+.6f}")
