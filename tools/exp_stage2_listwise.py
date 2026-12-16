"""Exp 2.2: Multi-Paradigm Listwise Stage-2 Rerankers on clean 422-feature train-only Stage-2 matrix.

Models tested (all strictly 5-fold USER-GROUPED CV + strict chronological early70 -> late30):
  L1: Residual LGB LambdaRank (tuned lr=0.015, 120/180/250 rounds, 3 seeds, init=s_ens)
  L2: Residual LGB rank_xendcg (listwise cross-entropy NDCG, 3 seeds, init=s_ens)
  L3: Residual CatBoost QuerySoftMax (listwise softmax over feed, baseline=s_ens)
  L4: Residual CatBoost YetiRank (pairwise/listwise NDCG, baseline=s_ens)
  L5: PyTorch Listwise Set-Transformer Reranker (2-layer BiasBlock with candidate-candidate cosine + cat + f2 bias,
      trained directly with NDCG-weighted Listwise Softmax + Pairwise Delta-NDCG LambdaLoss!)
"""

import math
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostRanker, Pool

from avito.data import embedding_table
from avito.metrics import ndcg_by_group
from avito.seqrank import lambda_loss, make_batches
from tools.exp_stage2_reranker import user_grouped_folds
from tools.f5_future import fit_init
from tools.make_sub3 import zscore
from tools.score_global_choices import get_base, paired, splits
from tools.stage2_features import build_stage2_matrix


class Stage2BiasBlock(nn.Module):
    """Cross-candidate self-attention biased by item cosine similarity, same_cat, and same_f2."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads, self.dk = heads, d // heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.b_sim = nn.Parameter(torch.full((heads,), 1.0))
        self.b_cat = nn.Parameter(torch.zeros(heads))
        self.b_f2 = nn.Parameter(torch.zeros(heads))
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad, sim, same_c, same_f2):
        B, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.heads, self.dk).permute(2, 0, 3, 1, 4)
        bias = (
            self.b_sim.view(1, -1, 1, 1) * sim[:, None]
            + self.b_cat.view(1, -1, 1, 1) * same_c[:, None]
            + self.b_f2.view(1, -1, 1, 1) * same_f2[:, None]
        )
        bias = bias.masked_fill(pad[:, None, None, :], -1e4).to(q.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.drop(self.o(y.transpose(1, 2).reshape(B, L, d)))
        return x + self.drop(self.ff(self.n2(x)))


class SetReranker(nn.Module):
    def __init__(self, in_dim, d=64, heads=4, layers=2, dropout=0.15):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Stage2BiasBlock(d, heads, dropout) for _ in range(layers)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        # Zero-init final layer so training starts exactly at the Stage-1 prior!
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, prior, pad, sim, same_c, same_f2):
        h = self.inp(x)
        for blk in self.blocks:
            h = blk(h, pad, sim, same_c, same_f2)
        delta = self.head(h).squeeze(-1)
        return self.scale * prior + delta


def listwise_ndcg_softmax_loss(logits, y, cpad):
    """NDCG-weighted listwise softmax cross-entropy: weight each feed by K / IDCG(K)."""
    logp = logits.masked_fill(cpad, -1e4).log_softmax(-1)
    k = y.sum(-1).clamp(min=1)
    idx = torch.arange(1, logits.shape[1] + 1, device=logits.device).float()
    ideal = torch.cumsum(1.0 / torch.log2(1.0 + idx), 0)
    idcg = ideal[(k.long() - 1).clamp(min=0)]
    per_feed = -(logp * y).sum(-1) / idcg
    return per_feed.mean()


def prep_feed_tensors(X_std, s_ens, y, m, cat, f2_raw, eidx, emb_tbl, feeds):
    """Build padded batch tensors for a list of feeds."""
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    B = len(feeds)
    mf = m[feeds]
    M = int(mf.max())
    F_dim = X_std.shape[1]
    bx = np.zeros((B, M, F_dim), dtype=np.float32)
    bp = np.zeros((B, M), dtype=np.float32)
    by = np.zeros((B, M), dtype=np.float32)
    bpad = np.ones((B, M), dtype=bool)
    be = np.zeros((B, M, 128), dtype=np.float32)
    bcat = np.zeros((B, M), dtype=np.int32)
    bf2 = np.zeros((B, M), dtype=np.float32)
    for r, f in enumerate(feeds):
        a, b = int(co[f]), int(co[f + 1])
        L = b - a
        bx[r, :L] = X_std[a:b]
        bp[r, :L] = s_ens[a:b]
        by[r, :L] = y[a:b]
        bpad[r, :L] = False
        bcat[r, :L] = cat[a:b]
        bf2[r, :L] = f2_raw[a:b]
        idx = eidx[a:b]
        ok = idx >= 0
        if ok.any():
            raw = emb_tbl[idx[ok]].astype(np.float32)
            be[r, :L][ok] = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-6)
    sim = np.einsum("bid,bjd->bij", be, be)
    for r in range(B):
        np.fill_diagonal(sim[r], 0.0)
    same_c = ((bcat[:, :, None] == bcat[:, None, :]) & (bcat[:, :, None] > 0)).astype(np.float32)
    same_f2 = (np.abs(bf2[:, :, None] - bf2[:, None, :]) < 1e-6).astype(np.float32)
    valid = (~bpad).astype(np.float32)
    mask2 = valid[:, :, None] * valid[:, None, :]
    sim *= mask2
    same_c *= mask2
    same_f2 *= mask2
    return (
        torch.from_numpy(bx),
        torch.from_numpy(bp),
        torch.from_numpy(by),
        torch.from_numpy(bpad),
        torch.from_numpy(sim.astype(np.float32)),
        torch.from_numpy(same_c),
        torch.from_numpy(same_f2),
    )


def train_set_reranker_fold(X, s_ens, y, m, cat, f2_raw, eidx, emb_tbl, tr_feeds, te_feeds, seed=42, epochs=12):
    torch.set_num_threads(24)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    tr_rows = np.concatenate([np.arange(co[f], co[f + 1]) for f in tr_feeds])
    # Standardize features strictly on train fold!
    X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    mu = X_clean[tr_rows].mean(axis=0)
    sd = np.maximum(X_clean[tr_rows].std(axis=0), 1e-5)
    X_std = np.clip((X_clean - mu) / sd, -8.0, 8.0).astype(np.float32)

    # Pre-batch validation feeds once
    te_batches = make_batches(m, te_feeds, 8000, None, shuffle=False, max_feeds=64)
    te_tensors = [prep_feed_tensors(X_std, s_ens, y, m, cat, f2_raw, eidx, emb_tbl, b) for b in te_batches]

    # Split 10% of tr_feeds for internal early stopping (never touch te_feeds!)
    perm = rng.permutation(tr_feeds)
    n_es = max(500, len(perm) // 10)
    es_feeds, fit_feeds = np.sort(perm[:n_es]), np.sort(perm[n_es:])
    es_batches = make_batches(m, es_feeds, 8000, None, shuffle=False, max_feeds=64)
    es_tensors = [prep_feed_tensors(X_std, s_ens, y, m, cat, f2_raw, eidx, emb_tbl, b) for b in es_batches]

    # Pre-build fit batches for fast epochs (re-shuffled order each epoch)
    fit_batches = make_batches(m, fit_feeds, 5000, rng, shuffle=True, max_feeds=48)
    fit_tensors = [prep_feed_tensors(X_std, s_ens, y, m, cat, f2_raw, eidx, emb_tbl, b) for b in fit_batches]

    model = SetReranker(X_std.shape[1], d=64, heads=4, layers=2, dropout=0.20)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.03)
    total_steps = epochs * len(fit_tensors)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=5e-5)

    def eval_batches(batches, tensors, feeds_arr):
        model.eval()
        out_map = {}
        with torch.inference_mode():
            for b, (bx, bp, by, bpad, sim, sc, sf2) in zip(batches, tensors):
                lg = model(bx, bp, bpad, sim, sc, sf2).numpy()
                for r, f in enumerate(b):
                    out_map[int(f)] = lg[r, : int(m[f])]
        sc_cat = np.concatenate([out_map[int(f)] for f in feeds_arr])
        y_cat = np.concatenate([y[co[f] : co[f + 1]] for f in feeds_arr])
        return float(ndcg_by_group(y_cat, sc_cat, m[feeds_arr], (None,))["ndcg"].mean()), out_map

    best_es, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(fit_tensors))
        for idx in order:
            bx, bp, by, bpad, sim, sc, sf2 = fit_tensors[idx]
            logits = model(bx, bp, bpad, sim, sc, sf2)
            loss = listwise_ndcg_softmax_loss(logits, by, bpad) + 0.5 * lambda_loss(logits, by, bpad)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
        es_nd, _ = eval_batches(es_batches, es_tensors, es_feeds)
        if es_nd > best_es:
            best_es = es_nd
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    _, out_map = eval_batches(te_batches, te_tensors, te_feeds)
    pred_te = np.concatenate([out_map[int(f)] for f in te_feeds])
    return pred_te, best_es


def main():
    t0 = time.time()
    X, names, s_ens, s_ens_z, m = build_stage2_matrix("val", include_pos_heads_dir="/tmp")
    y = np.load("artifacts/nn/val/target.npy")
    uid = np.load("artifacts/nn/val/user_id.npy")
    fid = np.load("artifacts/nn/val/feed_id.npy")
    cat = np.load("artifacts/nn/val/category_id.npy")
    eidx = np.load("artifacts/nn/val/item_id__embedding_idx.npy")
    emb_tbl = embedding_table(Path("data/competition/val"))
    f2_raw = X[:, names.index("f2")]
    fit_v, tune_v, late_v = splits()
    r_late = np.repeat(late_v, m)
    v026, hits = get_base("val")
    v026_nd = ndcg_by_group(y, v026 + 1e3 * hits, m, (None,))["ndcg"]
    v023_z = np.load("artifacts/future_counter/v1/val_z.npy")
    nd_s1 = ndcg_by_group(y, s_ens, m, (None,))["ndcg"]

    cat_cols = [i for i, n in enumerate(names) if n in ("int_category_id",)]
    folds = user_grouped_folds(fid, uid, n_folds=5, seed=42)
    row_fold = np.repeat(folds, m)
    early_mask = (~late_v) & (~np.isin(uid, np.unique(uid[late_v & (uid > 0)])))
    r_early = np.repeat(early_mask, m)
    feed_id_rows = np.repeat(np.arange(len(m), dtype=np.int32), m)

    out_dir = Path("runs/exp-stage2-v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    # L1: Tuned Residual LGB LambdaRank (check 80, 140, 200 rounds!)
    print("\n=== L1: Tuned Residual LGB LambdaRank ===", flush=True)
    t1 = time.time()
    ckpts = (80, 140, 200)
    oof_l1 = {c: np.zeros(len(y), np.float64) for c in ckpts}
    chr_l1 = {c: np.zeros(r_late.sum(), np.float64) for c in ckpts}
    params_l1 = dict(
        objective="lambdarank", lambdarank_truncation_level=400, label_gain=[0, 1],
        learning_rate=0.015, num_leaves=15, min_data_in_leaf=400,
        feature_fraction=0.30, bagging_fraction=0.8, bagging_freq=1, bagging_by_query=True,
        lambda_l2=50.0, verbosity=-1, num_threads=24, force_col_wise=True,
    )
    for k in range(5):
        tr, te = row_fold != k, row_fold == k
        for s in range(3):
            mdl = lgb.train({**params_l1, "seed": 200 + k * 10 + s}, lgb.Dataset(X[tr], label=y[tr], group=m[folds != k], init_score=s_ens[tr], categorical_feature=cat_cols), max(ckpts))
            for c in ckpts:
                oof_l1[c][te] += (s_ens[te] + mdl.predict(X[te], num_iteration=c, raw_score=True, num_threads=24)) / 3.0
    for s in range(3):
        mdl = lgb.train({**params_l1, "seed": 900 + s}, lgb.Dataset(X[r_early], label=y[r_early], group=m[early_mask], init_score=s_ens[r_early], categorical_feature=cat_cols), max(ckpts))
        for c in ckpts:
            chr_l1[c] += (s_ens[r_late] + mdl.predict(X[r_late], num_iteration=c, raw_score=True, num_threads=24)) / 3.0
    for c in ckpts:
        nd = ndcg_by_group(y, oof_l1[c], m, (None,))["ndcg"]
        ndc = ndcg_by_group(y[r_late], chr_l1[c], m[late_v], (None,))["ndcg"]
        print(f"  L1_lambda r={c:3d} ({time.time()-t1:.0f}s): OOF all={nd.mean():.6f} (d_S1={nd.mean()-nd_s1.mean():+.6f}) tune={nd[tune_v].mean():.6f} late={nd[late_v].mean():.6f} | Chrono late={ndc.mean():.6f}", flush=True)
    np.save(out_dir / "oof_l1_140.npy", oof_l1[140])
    np.save(out_dir / "chr_l1_140.npy", chr_l1[140])
    np.save(out_dir / "oof_l1_80.npy", oof_l1[80])
    np.save(out_dir / "oof_l1_200.npy", oof_l1[200])

    # L2: Residual LGB rank_xendcg (listwise cross-entropy NDCG!)
    print("\n=== L2: Residual LGB rank_xendcg ===", flush=True)
    t1 = time.time()
    ckpts_xe = (100, 180, 260)
    oof_l2 = {c: np.zeros(len(y), np.float64) for c in ckpts_xe}
    chr_l2 = {c: np.zeros(r_late.sum(), np.float64) for c in ckpts_xe}
    params_l2 = dict(
        objective="rank_xendcg", learning_rate=0.015, num_leaves=15, min_data_in_leaf=400,
        feature_fraction=0.30, bagging_fraction=0.8, bagging_freq=1, bagging_by_query=True,
        lambda_l2=40.0, verbosity=-1, num_threads=24, force_col_wise=True,
    )
    for k in range(5):
        tr, te = row_fold != k, row_fold == k
        for s in range(3):
            mdl = lgb.train({**params_l2, "seed": 300 + k * 10 + s}, lgb.Dataset(X[tr], label=y[tr], group=m[folds != k], init_score=s_ens[tr], categorical_feature=cat_cols), max(ckpts_xe))
            for c in ckpts_xe:
                oof_l2[c][te] += (s_ens[te] + mdl.predict(X[te], num_iteration=c, raw_score=True, num_threads=24)) / 3.0
    for s in range(3):
        mdl = lgb.train({**params_l2, "seed": 950 + s}, lgb.Dataset(X[r_early], label=y[r_early], group=m[early_mask], init_score=s_ens[r_early], categorical_feature=cat_cols), max(ckpts_xe))
        for c in ckpts_xe:
            chr_l2[c] += (s_ens[r_late] + mdl.predict(X[r_late], num_iteration=c, raw_score=True, num_threads=24)) / 3.0
    for c in ckpts_xe:
        nd = ndcg_by_group(y, oof_l2[c], m, (None,))["ndcg"]
        ndc = ndcg_by_group(y[r_late], chr_l2[c], m[late_v], (None,))["ndcg"]
        print(f"  L2_xendcg r={c:3d} ({time.time()-t1:.0f}s): OOF all={nd.mean():.6f} (d_S1={nd.mean()-nd_s1.mean():+.6f}) tune={nd[tune_v].mean():.6f} late={nd[late_v].mean():.6f} | Chrono late={ndc.mean():.6f}", flush=True)
    np.save(out_dir / "oof_l2_180.npy", oof_l2[180])
    np.save(out_dir / "chr_l2_180.npy", chr_l2[180])
    np.save(out_dir / "oof_l2_100.npy", oof_l2[100])
    np.save(out_dir / "oof_l2_260.npy", oof_l2[260])

    # L3: Residual CatBoost QuerySoftMax (listwise softmax directly over each feed!)
    print("\n=== L3: Residual CatBoost QuerySoftMax ===", flush=True)
    t1 = time.time()
    oof_l3 = np.zeros(len(y), np.float64)
    for k in range(5):
        tr, te = row_fold != k, row_fold == k
        cb = CatBoostRanker(
            iterations=450, learning_rate=0.03, depth=5, l2_leaf_reg=35.0, rsm=0.35,
            border_count=128, thread_count=24, random_seed=400 + k, verbose=0,
            loss_function="QuerySoftMax",
        )
        cb.fit(Pool(X[tr], label=y[tr].astype(np.float32), group_id=feed_id_rows[tr], baseline=s_ens[tr]))
        oof_l3[te] = s_ens[te] + cb.predict(Pool(X[te], group_id=feed_id_rows[te]))
    cb_chr = CatBoostRanker(
        iterations=450, learning_rate=0.03, depth=5, l2_leaf_reg=35.0, rsm=0.35,
        border_count=128, thread_count=24, random_seed=999, verbose=0,
        loss_function="QuerySoftMax",
    )
    cb_chr.fit(Pool(X[r_early], label=y[r_early].astype(np.float32), group_id=feed_id_rows[r_early], baseline=s_ens[r_early]))
    chr_l3 = s_ens[r_late] + cb_chr.predict(Pool(X[r_late], group_id=feed_id_rows[r_late]))
    nd = ndcg_by_group(y, oof_l3, m, (None,))["ndcg"]
    ndc = ndcg_by_group(y[r_late], chr_l3, m[late_v], (None,))["ndcg"]
    print(f"  L3_CB_QSM ({time.time()-t1:.0f}s): OOF all={nd.mean():.6f} (d_S1={nd.mean()-nd_s1.mean():+.6f}) tune={nd[tune_v].mean():.6f} late={nd[late_v].mean():.6f} | Chrono late={ndc.mean():.6f}", flush=True)
    np.save(out_dir / "oof_l3_qsm.npy", oof_l3)
    np.save(out_dir / "chr_l3_qsm.npy", chr_l3)

    # L4: Residual CatBoost YetiRank (pairwise/listwise NDCG!)
    print("\n=== L4: Residual CatBoost YetiRank ===", flush=True)
    t1 = time.time()
    oof_l4 = np.zeros(len(y), np.float64)
    for k in range(5):
        tr, te = row_fold != k, row_fold == k
        cb = CatBoostRanker(
            iterations=400, learning_rate=0.03, depth=5, l2_leaf_reg=35.0, rsm=0.35,
            border_count=128, thread_count=24, random_seed=500 + k, verbose=0,
            loss_function="YetiRank",
        )
        cb.fit(Pool(X[tr], label=y[tr].astype(np.float32), group_id=feed_id_rows[tr], baseline=s_ens[tr]))
        oof_l4[te] = s_ens[te] + cb.predict(Pool(X[te], group_id=feed_id_rows[te]))
    cb_chr = CatBoostRanker(
        iterations=400, learning_rate=0.03, depth=5, l2_leaf_reg=35.0, rsm=0.35,
        border_count=128, thread_count=24, random_seed=998, verbose=0,
        loss_function="YetiRank",
    )
    cb_chr.fit(Pool(X[r_early], label=y[r_early].astype(np.float32), group_id=feed_id_rows[r_early], baseline=s_ens[r_early]))
    chr_l4 = s_ens[r_late] + cb_chr.predict(Pool(X[r_late], group_id=feed_id_rows[r_late]))
    nd = ndcg_by_group(y, oof_l4, m, (None,))["ndcg"]
    ndc = ndcg_by_group(y[r_late], chr_l4, m[late_v], (None,))["ndcg"]
    print(f"  L4_CB_Yeti ({time.time()-t1:.0f}s): OOF all={nd.mean():.6f} (d_S1={nd.mean()-nd_s1.mean():+.6f}) tune={nd[tune_v].mean():.6f} late={nd[late_v].mean():.6f} | Chrono late={ndc.mean():.6f}", flush=True)
    np.save(out_dir / "oof_l4_yeti.npy", oof_l4)
    np.save(out_dir / "chr_l4_yeti.npy", chr_l4)

    # L5: PyTorch Listwise Set-Transformer Reranker (cross-candidate attention with cos + cat + f2 bias!)
    print("\n=== L5: PyTorch Listwise Set-Transformer Reranker ===", flush=True)
    t1 = time.time()
    # Select compact clean top-120 features for neural Set-Transformer (all models + listwise + diffusion + rt + f1..f5 + top covis/u2u)
    keep_nn = [i for i, nm in enumerate(names) if not nm.startswith(("int_", "aud_", "sf_")) or nm in ("int_category_id", "int_feed_size", "int_history_size", "int_embedding_cosine", "int_history_cosine_max", "int_history_cosine_decay", "int_full_history_max", "int_full_history_category_max", "int_intent_log_decay_05", "int_set_similar_5_count", "int_set_top3_cosine", "int_stat_item_ctr_50", "int_stat_user_ctr_500")]
    X_nn = X[:, keep_nn]
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    oof_l5 = np.zeros(len(y), np.float64)
    for k in range(5):
        tr_f = np.flatnonzero(folds != k)
        te_f = np.flatnonzero(folds == k)
        pred_te, es = train_set_reranker_fold(X_nn, s_ens, y, m, cat, f2_raw, eidx, emb_tbl, tr_f, te_f, seed=700 + k, epochs=12)
        te_rows = np.concatenate([np.arange(co[f], co[f + 1]) for f in te_f])
        oof_l5[te_rows] = pred_te
        print(f"    SetReranker fold {k} done (es={es:.5f}, t={time.time()-t1:.0f}s)", flush=True)
    chr_l5, es_c = train_set_reranker_fold(X_nn, s_ens, y, m, cat, f2_raw, eidx, emb_tbl, np.flatnonzero(early_mask), np.flatnonzero(late_v), seed=799, epochs=12)
    nd = ndcg_by_group(y, oof_l5, m, (None,))["ndcg"]
    ndc = ndcg_by_group(y[r_late], chr_l5, m[late_v], (None,))["ndcg"]
    print(f"  L5_SetTrans ({time.time()-t1:.0f}s): OOF all={nd.mean():.6f} (d_S1={nd.mean()-nd_s1.mean():+.6f}) tune={nd[tune_v].mean():.6f} late={nd[late_v].mean():.6f} | Chrono late={ndc.mean():.6f}", flush=True)
    np.save(out_dir / "oof_l5_set.npy", oof_l5)
    np.save(out_dir / "chr_l5_set.npy", chr_l5)

    # Grand Summary Blend across ALL Stage-2 paradigms!
    d1 = Path("runs/exp-stage2-v1")
    m1, m3 = np.load(d1 / "oof_m1.npy"), np.load(d1 / "oof_m3.npy")
    c1, c3 = np.load(d1 / "chr_m1.npy"), np.load(d1 / "chr_m3.npy")
    s2_all = (
        0.20 * zscore(m1, m)
        + 0.15 * zscore(m3, m)
        + 0.20 * zscore(oof_l1[140], m)
        + 0.15 * zscore(oof_l2[180], m)
        + 0.15 * zscore(oof_l3, m)
        + 0.15 * zscore(oof_l5, m)
    )
    s2_chr = (
        0.20 * zscore(c1, m[late_v])
        + 0.15 * zscore(c3, m[late_v])
        + 0.20 * zscore(chr_l1[140], m[late_v])
        + 0.15 * zscore(chr_l2[180], m[late_v])
        + 0.15 * zscore(chr_l3, m[late_v])
        + 0.15 * zscore(chr_l5, m[late_v])
    )
    nd_s2 = ndcg_by_group(y, s2_all, m, (None,))["ndcg"]
    nd_s2c = ndcg_by_group(y[r_late], s2_chr, m[late_v], (None,))["ndcg"]
    print(f"\n=== MULTI-PARADIGM STAGE-2 ENSEMBLE (M1+M3+Lambda+XENDCG+QSM+SetTrans) ===")
    print(f"  OOF all={nd_s2.mean():.6f} (d_S1={nd_s2.mean()-nd_s1.mean():+.6f}) tune={nd_s2[tune_v].mean():.6f} late={nd_s2[late_v].mean():.6f} | Chrono late={nd_s2c.mean():.6f} (d_S1={nd_s2c.mean()-nd_s1[late_v].mean():+.6f})")

    # Check with ftv_L + v023 + Stage-B Counter-Physics!
    ftv_z = np.mean([zscore(np.load(f"runs/seq/pod_sync2/ftv_L{i}/val_scores.npy"), m) for i in range(1, 7)], 0)
    d_cp = Path("runs/exp-counter-physics-v1")
    cp_val = 0.4 * np.load(d_cp / "val_lgb124.npy") + 0.2 * np.load(d_cp / "val_lgb_aug3.npy") + 0.4 * np.load(d_cp / "val_cb124.npy")
    for w_s2, w_ftv, w_23 in [(0.55, 0.25, 0.20), (0.65, 0.25, 0.10), (0.75, 0.25, 0.00)]:
        comb = w_s2 * s2_all + w_ftv * ftv_z + w_23 * v023_z
        tau_c, _ = fit_init(comb, np.repeat(m, m).astype(np.float64), y.astype(np.float64))
        nd0 = ndcg_by_group(y, comb + 1e3 * hits, m, (None,))["ndcg"]
        nd1 = ndcg_by_group(y, tau_c * comb + 0.80 * cp_val + 1e3 * hits, m, (None,))["ndcg"]
        pa = paired(nd1, v026_nd, m > 0)
        pl = paired(nd1, v026_nd, late_v)
        print(f"  w=({w_s2},{w_ftv},{w_23}) | no_cp={nd0.mean():.6f} (late {nd0[late_v].mean():.6f}) | +cp all={nd1.mean():.6f} ({pa['delta']:+.6f} CI={[round(x,5) for x in pa['cluster_ci95']]}) | tune={nd1[tune_v].mean()-v026_nd[tune_v].mean():+.6f} | late={pl['delta']:+.6f}")
    print(f"Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
