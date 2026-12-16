"""Hunt TRUE Breakthrough Untapped Signals in Raw Competition Data (6 Key Hypotheses!):
  H1: Inspect raw parquet schemas & history lengths (>256?) in data/competition/{train,val,test}
  H2: Same-user multi-feed user_embedding DRIFT: does cos(cand_emb, u(t2) - u(t1)) reveal Feed-1 clicks?!
  H3: Same-user multi-feed FUTURE HISTORY INTENT: new items added to user history between t1 and t2 -> cos/cat match!
  H4: Transductive OTHER-USER HISTORIES inside val & test (leave-one-user-out item appearance/event_type/event_source
      in OTHER val/test users' histories! Check coverage on 46.2% cold-start st_ic==0 items & residual t-stat!)
  H5: Numeric item_id / feed_id / user_id structure (is item_id monotonic with creation time / f4 / CTR?!)
  H6: Within-split f1, f2, f3, f4 trajectory deltas for SAME item_id across earlier/later feeds!
"""

import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy import stats

DATA = Path("data/competition")
NN = Path("artifacts/nn")


def load_emb(sp):
    meta = json.loads((DATA / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(DATA / sp / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))


def main():
    print("=== [H1] RAW PARQUET SCHEMAS & HISTORY LENGTHS ===", flush=True)
    for sp in ("train", "val", "test"):
        pfiles = sorted((DATA / sp).glob("*.parquet"))
        if not pfiles:
            pfiles = sorted((DATA / sp).rglob("*.parquet"))
        print(f"  {sp}: {len(pfiles)} parquet files; first={pfiles[0] if pfiles else None}", flush=True)
        if pfiles:
            sc = pl.read_parquet_schema(pfiles[0])
            print(f"    schema: {dict(sc)}", flush=True)
    for sp in ("val", "test"):
        h = np.load(NN / sp / "h.npy")
        print(f"  {sp} nn/h.npy: min={h.min()} med={np.median(h):.0f} p95={np.quantile(h,0.95):.0f} max={h.max()} frac==256={(h==256).mean():.3f} frac>256={(h>256).mean():.3f}", flush=True)

    # Load val arrays
    mv = np.load(NN / "val/m.npy"); hv = np.load(NN / "val/h.npy")
    cov = np.r_[0, np.cumsum(mv, dtype=np.int64)]; hov = np.r_[0, np.cumsum(hv, dtype=np.int64)]
    uv = np.load(NN / "val/user_id.npy"); tsv = np.load(NN / "val/timestamp.npy")
    yv = np.load(NN / "val/target.npy"); iiv = np.load(NN / "val/item_id.npy")
    ev = np.load(NN / "val/item_id__embedding_idx.npy"); cv = np.load(NN / "val/category_id.npy")
    uev = np.load(NN / "val/user_embedding.npy").astype(np.float32)
    hev = np.load(NN / "val/history__item_id__embedding_idx.npy")
    hcv = np.load(NN / "val/history__category_id.npy")
    htv = np.load(NN / "val/history__event_type.npy")
    hsv = np.load(NN / "val/history__event_source.npy")
    emb_v = load_emb("val")

    mt = np.load(NN / "test/m.npy"); ut = np.load(NN / "test/user_id.npy"); tst = np.load(NN / "test/timestamp.npy")
    print(f"\n=== [H2 & H3] MULTI-FEED USERS IN VAL & TEST ===", flush=True)
    for nm, u, ts in [("val", uv, tsv), ("test", ut, tst)]:
        ok = u > 0
        _, cnt = np.unique(u[ok], return_counts=True)
        print(f"  {nm}: total feeds={len(u)}, u>0={ok.sum()}, users with >=2 feeds={(cnt>=2).sum()} (feeds in multi-feed users={cnt[cnt>=2].sum()} = {100*cnt[cnt>=2].sum()/len(u):.2f}%)", flush=True)

    # Check H2: user_embedding change across consecutive feeds of same user on val!
    df_u = pl.DataFrame({"f": np.arange(len(uv)), "u": uv, "ts": tsv}).filter(pl.col("u") > 0).sort(["u", "ts"])
    f_arr = df_u["f"].to_numpy(); u_arr = df_u["u"].to_numpy(); ts_arr = df_u["ts"].to_numpy()
    du_norms, cos_pos, cos_neg = [], [], []
    # Also H3: new history items in f2 not in f1!
    h_sim_pos, h_sim_neg = [], []
    same_u_pairs = 0
    for idx in range(len(f_arr) - 1):
        if u_arr[idx] != u_arr[idx + 1]:
            continue
        f1, f2 = int(f_arr[idx]), int(f_arr[idx + 1])
        same_u_pairs += 1
        du = uev[f2] - uev[f1]
        dn = float(np.linalg.norm(du))
        du_norms.append(dn)
        s1, e1 = int(cov[f1]), int(cov[f1 + 1])
        ci = ev[s1:e1]; yy = yv[s1:e1]
        ce = emb_v[np.maximum(ci, 0)].astype(np.float32)
        ce /= (np.linalg.norm(ce, axis=1, keepdims=True) + 1e-6)
        if dn > 1e-4:
            du_n = du / dn
            cs = ce @ du_n
            cos_pos.extend(cs[yy == 1].tolist())
            cos_neg.extend(cs[yy == 0].tolist())
        # H3: items in f2's history that were NOT in f1's history AND NOT exact candidate match!
        h1_set = set(hev[hov[f1] : hov[f1 + 1]].tolist())
        h2_arr = hev[hov[f2] : hov[f2 + 1]]
        new_h = [x for x in h2_arr.tolist() if x >= 0 and x not in h1_set]
        if new_h:
            nh_e = emb_v[np.array(new_h[:32])].astype(np.float32)
            nh_e /= (np.linalg.norm(nh_e, axis=1, keepdims=True) + 1e-6)
            # Exclude exact item match (already in fixed_hits!) so we measure PURE non-exact intent!
            cand_set = set(ci.tolist())
            sim_mat = ce @ nh_e.T  # [M, K]
            # Mask out exact same embedding_idx
            for r_i in range(len(ci)):
                for c_j, hx in enumerate(new_h[:32]):
                    if ci[r_i] == hx:
                        sim_mat[r_i, c_j] = -1.0
            mx_sim = sim_mat.max(axis=1)
            h_sim_pos.extend(mx_sim[yy == 1].tolist())
            h_sim_neg.extend(mx_sim[yy == 0].tolist())
    du_norms = np.array(du_norms)
    print(f"  Val same-user consecutive pairs: {same_u_pairs} | user_emb changed (>1e-4): {(du_norms > 1e-4).mean():.3f} (med norm={np.median(du_norms):.3f})", flush=True)
    if cos_pos:
        t_st, p_val = stats.ttest_ind(cos_pos, cos_neg, equal_var=False)
        print(f"  [H2 user_emb DRIFT] cos(cand, u2-u1): pos={np.mean(cos_pos):+.4f} vs neg={np.mean(cos_neg):+.4f} | t={t_st:+.2f} p={p_val:.2e} (n_pos={len(cos_pos)})", flush=True)
    if h_sim_pos:
        t_st, p_val = stats.ttest_ind(h_sim_pos, h_sim_neg, equal_var=False)
        print(f"  [H3 FUTURE NEW-HIST NON-EXACT SIM] max_cos: pos={np.mean(h_sim_pos):+.4f} vs neg={np.mean(h_sim_neg):+.4f} | t={t_st:+.2f} p={p_val:.2e} (n_pos={len(h_sim_pos)})", flush=True)

    # Check H4: Does artifacts/nn/val/pp_u.npy ALREADY include other val users' histories, or ONLY train?!
    print("\n=== [H4] TRANSDUCTIVE OTHER-USER HISTORIES IN VAL & TEST (COLD-START GOLDMINE CHECK!) ===", flush=True)
    pp_u_v = np.load(NN / "val/pp_u.npy")
    st_ic_v = np.load(NN / "val/st_ic.npy")
    pp_u_t = np.load(NN / "test/pp_u.npy")
    st_ic_t = np.load(NN / "test/st_ic.npy")
    print(f"  val  pp_u>0: all={(pp_u_v>0).mean():.3f} | on fresh (st_ic==0): {(pp_u_v[st_ic_v==0]>0).mean():.3f}", flush=True)
    print(f"  test pp_u>0: all={(pp_u_t>0).mean():.3f} | on fresh (st_ic==0): {(pp_u_t[st_ic_t==0]>0).mean():.3f}", flush=True)

    # Check raw parquet history item_ids on val & test!
    for sp, st_ic, y_arr in [("val", st_ic_v, yv), ("test", st_ic_t, None)]:
        eidx_c = np.load(NN / sp / "item_id__embedding_idx.npy")
        heidx = np.load(NN / sp / "history__item_id__embedding_idx.npy")
        htype = np.load(NN / sp / "history__event_type.npy")
        h_m = np.load(NN / sp / "h.npy")
        m_sp = np.load(NN / sp / "m.npy")
        u_sp = np.load(NN / sp / "user_id.npy")
        # Leave-one-user-out count of eidx in OTHER users' histories inside the SAME split!
        hu = np.repeat(u_sp, h_m)
        ok_h = heidx >= 0
        df_h = pl.DataFrame({"e": heidx[ok_h], "u": hu[ok_h], "t": htype[ok_h]})
        # Total unique users per item, and total tx (t>1) users per item!
        agg_all = df_h.group_by("e").agg([
            pl.col("u").n_unique().alias("n_u"),
            pl.len().alias("n_ev"),
            (pl.col("t") > 1).sum().alias("n_tx"),
            (pl.col("t") == 3).sum().alias("n_t3"),
        ])
        # Also exact user-item membership in self history so we subtract self (LOO!)
        df_self = df_h.group_by(["u", "e"]).agg([
            pl.len().alias("s_ev"), (pl.col("t") > 1).sum().alias("s_tx"), (pl.col("t") == 3).sum().alias("s_t3"),
        ])
        cu = np.repeat(u_sp, m_sp)
        dc = pl.DataFrame({"row": np.arange(len(eidx_c), dtype=np.int32), "u": cu, "e": eidx_c})
        j = dc.join(agg_all, on="e", how="left").join(df_self, on=["u", "e"], how="left").fill_null(0).sort("row")
        oth_u = (j["n_u"] - (j["s_ev"] > 0).cast(pl.Int32)).to_numpy()
        oth_tx = (j["n_tx"] - j["s_tx"]).to_numpy()
        fresh = st_ic == 0
        print(f"  [{sp}] IN-SPLIT OTHER-USER HISTORIES: cov_all={(oth_u>0).mean():.3f} | cov_fresh={(oth_u[fresh]>0).mean():.3f} | tx_cov_fresh={(oth_tx[fresh]>0).mean():.3f}", flush=True)
        if y_arr is not None:
            for nm_m, mk in [("ALL", np.ones(len(y_arr), bool)), ("FRESH (st_ic==0)", fresh)]:
                c0 = y_arr[mk & (oth_u == 0)].mean()
                c1 = y_arr[mk & (oth_u >= 1)].mean()
                c5 = y_arr[mk & (oth_u >= 5)].mean()
                ct1 = y_arr[mk & (oth_tx >= 1)].mean()
                print(f"    {nm_m:16s} CTR: oth_u=0:{c0:.4f}  oth_u>=1:{c1:.4f} ({c1/c0:.2f}x!)  oth_u>=5:{c5:.4f} ({c5/c0:.2f}x!)  oth_tx>=1:{ct1:.4f} ({ct1/c0:.2f}x!)", flush=True)

    # Check H5: Numeric item_id monotonicity with f4 (item age) and CTR!
    print("\n=== [H5] NUMERIC item_id STRUCTURE ===", flush=True)
    f4v = np.load(NN / "val/f4.npy").astype(np.float64)
    print(f"  val item_id min={iiv.min()} max={iiv.max()} | corr(item_id, f4)={np.corrcoef(iiv.astype(np.float64), f4v)[0,1]:+.4f} | corr(item_id, st_ic==0)={np.corrcoef(iiv.astype(np.float64), (st_ic_v==0).astype(np.float64))[0,1]:+.4f}", flush=True)

    # Check H6: Do f1, f2, f3, f4 change over time for the SAME item_id in val?!
    print("\n=== [H6] SAME-ITEM f1..f5 TEMPORAL DYNAMICS IN VAL ===", flush=True)
    ts_r = np.repeat(tsv, mv)
    df_f = pl.DataFrame({
        "i": iiv, "ts": ts_r, "y": yv,
        **{f"f{k}": np.load(NN / f"val/f{k}.npy").astype(np.float32) for k in range(1, 6)},
    }).sort(["i", "ts"])
    # Compare consecutive appearances of same item_id
    for k in range(1, 6):
        diff = df_f.with_columns([
            (pl.col("i") == pl.col("i").shift(-1)).alias("same"),
            (pl.col(f"f{k}").shift(-1) - pl.col(f"f{k}")).alias("df"),
            ((pl.col("ts").shift(-1) - pl.col("ts")) / 3600.0).alias("dt"),
        ]).filter(pl.col("same") & (pl.col("dt") > 0.5))
        a_df = diff["df"].to_numpy(); a_y = diff["y"].to_numpy()
        chg = (np.abs(a_df) > 1e-6).mean()
        pos_m = a_df[a_y == 1].mean(); neg_m = a_df[a_y == 0].mean()
        t_st, _ = stats.ttest_ind(a_df[a_y == 1], a_df[a_y == 0], equal_var=False)
        print(f"  f{k}: frac_changed(dt>0.5h)={chg:.4f} | mean(df|y=1)={pos_m:+.5f} vs mean(df|y=0)={neg_m:+.5f} | t={t_st:+.2f} (n={len(a_df):,})", flush=True)


if __name__ == "__main__":
    main()
