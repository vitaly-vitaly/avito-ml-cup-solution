"""Test Past-in-Split Counter-Physics Posterior EB & Past-f5 Trajectory on ~has_obs rows (55% of test!)
Strictly audited on 122k 4-window CV (test observer density!) AND val!
Idea: If item i appeared earlier in the SAME 4-day split (t' < t) with future-f5 observations (or f5 grew from t_first -> t),
      its sum of earlier Counter-Physics posterior residuals sum_{t'<t} (p_post - p_prior) reveals whether item i is
      systematically hotter/colder this week than Stage-1 predicted — even when the CURRENT row has has_obs == False!
"""

from pathlib import Path
import numpy as np
from scipy.special import expit
from avito.metrics import ndcg_by_group
from tools.f5_future import DAY, NETS, NN, SOURCES, raw_column

cache = Path("artifacts/future_counter/v1")


def compute_past_obs_eb(win, item, ts, p_prior, p_post, has_obs, a=0.5):
    """Strictly causal (t' < t) per-(win, item) leave-future-out Counter-Physics residual EB!"""
    grp = win.astype(np.int64) * (1 << 31) + item.astype(np.int64)
    order = np.lexsort((ts, grp))
    gs, ts_s = grp[order], ts[order]
    pp_s = np.where(has_obs[order], p_post[order], 0.0).astype(np.float64)
    pr_s = np.where(has_obs[order], p_prior[order], 0.0).astype(np.float64)
    cnt_s = has_obs[order].astype(np.float64)

    # Prefix sums strictly BEFORE current timestamp (handles ties safely via group boundaries!)
    n = len(gs)
    eb_s = np.zeros(n, dtype=np.float64)
    diff_s = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and gs[j] == gs[i]:
            j += 1
        if j - i > 1:
            cum_pp, cum_pr, cum_c = 0.0, 0.0, 0.0
            k = i
            while k < j:
                k2 = k + 1
                while k2 < j and ts_s[k2] == ts_s[k]:
                    k2 += 1
                if cum_c > 0:
                    val = np.log((cum_pp + a) / (cum_pr + a))
                    eb_s[k:k2] = val
                    diff_s[k:k2] = cum_pp - cum_pr
                for u in range(k, k2):
                    cum_pp += pp_s[u]
                    cum_pr += pr_s[u]
                    cum_c += cnt_s[u]
                k = k2
        i = j
    eb = np.zeros(n, dtype=np.float64)
    df = np.zeros(n, dtype=np.float64)
    eb[order] = eb_s
    df[order] = diff_s
    return eb, df


def main():
    tr_y = np.load(cache / "train_y.npy")
    tr_m = np.load(cache / "train_sizes.npy")
    tr_win = np.load(cache / "train_window.npy")
    has_tr = ~np.isnan(np.load(cache / "train_x.npy", mmap_mode="r")[:, 0])
    raw_parts = [np.mean([np.load(f"{NETS}/L{i}_{name}.npy").astype(np.float64) for i in range(1, n_l + 1)], axis=0) for name, n_l in SOURCES]
    tr_init = 1.040436 * np.concatenate(raw_parts) + 0.055641 * np.log(np.repeat(tr_m, tr_m).astype(np.float64)) - 0.070620
    v7_tr = np.load("runs/v042/pod_pull/counter_v7/oof_V7_XGB_d6_pure.npy").astype(np.float64)

    m_all = np.load(f"{NN}/train/m.npy")
    ts_all = np.load(f"{NN}/train/timestamp.npy").astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    item_all = np.load(f"{NN}/train/item_id.npy", mmap_mode="r")
    rows_l, ts_l = [], []
    for name, _ in SOURCES:
        feeds = np.load(f"{NETS}/feeds_{name}.npy")
        rows_l.append(np.concatenate([np.arange(co_all[f], co_all[f + 1]) for f in feeds]))
        ts_l.append(np.repeat(ts_all[feeds], m_all[feeds]))
    q_rows = np.concatenate(rows_l)
    q_ts = np.concatenate(ts_l)
    q_item = np.asarray(item_all[q_rows])

    p_prior = expit(np.clip(tr_init, -20, 20))
    p_post = expit(np.clip(tr_init + v7_tr, -20, 20))

    # Also test FULL LOO (excluding only current row/timestamp, using ALL OTHER observed occurrences in same 4-day window!)
    # Wait: in test we observe ALL 4 days unlabeled! So past AND future observed rows of item i (EXCLUDING current timestamp!) are valid!
    eb_past, df_past = compute_past_obs_eb(tr_win, q_item, q_ts, p_prior, p_post, has_tr, a=0.35)
    print(f"122k ~has_obs coverage of past_obs_eb: {(eb_past[~has_tr] != 0).mean():.4f} (all={(eb_past != 0).mean():.4f})")

    base_s = tr_init + v7_tr
    nd0 = ndcg_by_group(tr_y, base_s, tr_m, (None,))["ndcg"].mean()
    ll0_no = float(np.mean((np.logaddexp(0, base_s) - tr_y * base_s)[~has_tr]))
    ll0_all = float(np.mean(np.logaddexp(0, base_s) - tr_y * base_s))
    print(f"BASE V7_d6: 4win={nd0:.6f} ll_all={ll0_all:.6f} ll_noobs={ll0_no:.6f}")

    for mode, mask_apply in [("~has_obs ONLY", ~has_tr), ("ALL rows", np.ones(len(tr_y), bool))]:
        for w in (0.15, 0.30, 0.50, 0.80, 1.00):
            s = base_s + np.where(mask_apply, w * eb_past, 0.0)
            nd = ndcg_by_group(tr_y, s, tr_m, (None,))["ndcg"].mean()
            ll_no = float(np.mean((np.logaddexp(0, s) - tr_y * s)[~has_tr]))
            ll_all = float(np.mean(np.logaddexp(0, s) - tr_y * s))
            print(f"  [{mode:13s} w={w:.2f}] 4win={nd:.6f} ({nd-nd0:+.6f}) | ll_all={ll_all:.6f} ({ll_all-ll0_all:+.6f}) | ll_noobs={ll_no:.6f} ({ll_no-ll0_no:+.6f})")


if __name__ == "__main__":
    main()
