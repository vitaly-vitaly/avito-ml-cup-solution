"""Track 2C Research: Permutation-Invariant SetRank / PRM Residual Slate Transformer on Local 32-Core CPU!

Trains a compact permutation-invariant Multi-Head Self-Attention slate reranker (NO positional encoding!)
strictly as a zero-init residual delta on top of exact v046c (0.402133 LB) base_eval:
  - Input per item: [base_s1_z, resid_z, cp_z, prm12, dis16, key_XQ, m_log, fresh, is_anon]
  - Architecture: Linear(F -> 48) -> LN -> SiLU -> 1x Pre-LN MHSA (4 heads, zero pos-enc) -> FFN -> zero-init Linear(48 -> 1)
  - Loss: Exact QuerySoftMax (equal weight per feed) + strong L2/weight-decay (0.10) + dropout (0.25) + Cosine SWA!
  - Strict Evaluation:
      (1) Strict chronological fit+tune -> late (ZERO late leakage!)
      (2) Full 5-fold user-grouped OOF + test parity (s2p) + pub_mix & priv_mix vs exact v046c!
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import eval_suite, hit_at_1, load_v044a_assets
from tools.audit_v046_overnight import load_mt
from tools.audit_v046c_waveA import fz_sd, load_cp_pair
from tools.exp_research_track2 import extract_prm12, load_prm_lib, user_folds, zclip
from tools.make_sub_v043 import cv_user_qsm, fc, fit_qsm_w
from tools.make_sub_v046c import MT_NAMES, PRESETS
from tools.private_mix_audit import get_mix_weights, wstats

NN = Path("artifacts/nn")
D45 = Path("/data/avito_v045")


class SetRankResidual(nn.Module):
    """Permutation-invariant SetRank residual slate transformer (zero positional encoding!)."""

    def __init__(self, in_dim: int, d: int = 48, n_heads: int = 4, drop: float = 0.25):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(drop))
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=drop, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d), nn.Dropout(drop))
        self.ln_out = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        # Zero-init residual head -> starts at EXACT v046c score!
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, F], pad_mask: [B, L] True where PADDED
        h = self.in_proj(x)
        q = self.ln1(h)
        a, _ = self.attn(q, q, q, key_padding_mask=pad_mask, need_weights=False)
        h = h + a
        h = h + self.ffn(self.ln2(h))
        return self.head(self.ln_out(h)).squeeze(-1)


def pack_feed_batches(feeds: np.ndarray, m: np.ndarray, co: np.ndarray, bs: int, rng: np.random.Generator | None):
    # Length-bucketed mini-batches -> zero wasted padding compute on CPU!
    lens = m[feeds]
    if rng is not None:
        order = np.argsort(lens + rng.uniform(0, 8, size=len(lens)))
        f_ord = feeds[order]
        batches = [f_ord[i : i + bs] for i in range(0, len(f_ord), bs)]
        return [batches[k] for k in rng.permutation(len(batches))]
    order = np.argsort(lens)
    f_ord = feeds[order]
    return [f_ord[i : i + bs] for i in range(0, len(f_ord), bs)]


def make_batch_tensors(bf: np.ndarray, X: np.ndarray, base: np.ndarray, y: np.ndarray | None, m: np.ndarray, co: np.ndarray):
    B = len(bf)
    lens = m[bf]
    L = int(lens.max())
    Fdim = X.shape[1]
    bx = np.zeros((B, L, Fdim), dtype=np.float32)
    bb = np.zeros((B, L), dtype=np.float32)
    by = np.zeros((B, L), dtype=np.float32) if y is not None else None
    pad = np.ones((B, L), dtype=bool)
    for i, f in enumerate(bf):
        a, k = int(co[f]), int(m[f])
        bx[i, :k] = X[a : a + k]
        bb[i, :k] = base[a : a + k]
        if y is not None:
            by[i, :k] = y[a : a + k]
        pad[i, :k] = False
    return (
        torch.from_numpy(bx),
        torch.from_numpy(bb),
        torch.from_numpy(by) if by is not None else None,
        torch.from_numpy(pad),
    )


def train_and_pred_setrank(
    X_tr: np.ndarray,
    base_tr: np.ndarray,
    y_tr: np.ndarray,
    m_tr: np.ndarray,
    co_tr: np.ndarray,
    tr_feeds: np.ndarray,
    X_va: np.ndarray,
    base_va: np.ndarray,
    m_va: np.ndarray,
    co_va: np.ndarray,
    va_feeds: np.ndarray,
    X_te: np.ndarray | None = None,
    base_te: np.ndarray | None = None,
    m_te: np.ndarray | None = None,
    co_te: np.ndarray | None = None,
    epochs: int = 8,
    bs: int = 96,
    lr: float = 1.5e-3,
    wd: float = 0.08,
    d: int = 48,
    seed: int = 42,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SetRankResidual(X_tr.shape[1], d=d, n_heads=4, drop=0.25)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    swa_state = None
    swa_n = 0
    for ep in range(epochs):
        model.train()
        batches = pack_feed_batches(tr_feeds, m_tr, co_tr, bs, rng)
        for step, bf in enumerate(batches):
            frac = (ep * len(batches) + step) / max(1, epochs * len(batches))
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = cur_lr
            bx, bb, by, pad = make_batch_tensors(bf, X_tr, base_tr, y_tr, m_tr, co_tr)
            delta = model(bx, pad)
            logits = (bb + delta).masked_fill(pad, -1e4)
            logp = F.log_softmax(logits, dim=-1)
            pos_sum = by.sum(dim=-1)
            ok = pos_sum > 0.5
            if not ok.any():
                continue
            # Equal-weight per feed QSM loss + mild residual L2 penalty
            loss_qsm = -(by[ok] * logp[ok]).sum(dim=-1) / pos_sum[ok]
            loss = loss_qsm.mean() + 0.02 * (delta[~pad] ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if ep >= epochs - 3:
            if swa_state is None:
                swa_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                for k, v in model.state_dict().items():
                    swa_state[k] += v.detach()
            swa_n += 1

    if swa_state is not None and swa_n > 0:
        for k in swa_state:
            swa_state[k] /= float(swa_n)
        model.load_state_dict(swa_state)

    model.eval()
    def pred_split(X_s, b_s, m_s, co_s, f_sel):
        out = np.zeros(len(b_s), dtype=np.float32)
        with torch.no_grad():
            for bf in pack_feed_batches(f_sel, m_s, co_s, 192, None):
                bx, bb, _, pad = make_batch_tensors(bf, X_s, b_s, None, m_s, co_s)
                d_out = model(bx, pad).numpy()
                for i, f in enumerate(bf):
                    a, k = int(co_s[f]), int(m_s[f])
                    out[a : a + k] = d_out[i, :k]
        return out

    vp = pred_split(X_va, base_va, m_va, co_va, va_feeds)
    tp = pred_split(X_te, base_te, m_te, co_te, np.arange(len(m_te), dtype=np.int64)) if X_te is not None else None
    return vp, tp


def main():
    torch.set_num_threads(32)
    t0 = time.time()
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
    s1o = 0.15*s1_44_v + 0.85*(mt_vo*mt_sc)
    s1f = 0.15*s1_44_v + 0.85*(mt_vf*mt_sc)
    s1t = 0.15*s1_44_t + 0.85*(mt_to*mt_sc)
    fac = s1_std / float(s1o.std()); s1o *= fac; s1f *= fac; s1t *= fac

    fj9_v, fj9_t = load_cp_pair(D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy", D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy", has_v, has_t, pub_r)
    cp_v = 0.88 * A["cp5_v"] + 0.14 * fj9_v
    cp_t = 0.88 * A["cp5_t"] + 0.14 * fj9_t
    bco, bcf, bct = s1o + A["resid44a_v"] + 0.95*cp_v, s1f + A["resid44a_v"] + 0.95*cp_v, s1t + A["resid44a_t"] + 0.95*cp_t
    beo, bef = bco + 1e3*A["hits_v"] - 3.0*A["neg_v"], bcf + 1e3*A["hits_v"] - 3.0*A["neg_v"]

    # Reference v046c Linear QSM
    o1, t1 = cv_user_qsm(beo, A["XQv"], A["XQt"], y_v, m_v, reg=20000.0)
    o2, t2 = cv_user_qsm(beo, A["XQv"], A["XQt"], y_v, m_v, reg=30000.0)
    wf1 = fit_qsm_w(bef, A["XQv"], y_v, m_v, fit_v | tune_v, reg=20000.0)
    wf2 = fit_qsm_w(bef, A["XQv"], y_v, m_v, fit_v | tune_v, reg=30000.0)
    s2o_ref, s2t_ref = fc(0.55*o1 + 0.45*o2, m_v), fc(0.55*t1 + 0.45*t2, m_t)
    s2f_ref = fc(0.55*(A["XQv"]@wf1) + 0.45*(A["XQv"]@wf2), m_v)
    r_ref = eval_suite("v046c_ref (0.402133 LB)", bco+s2o_ref, beo+s2o_ref, bcf+s2f_ref, bef+s2f_ref, y_v, m_v, ts_v, fit_v, tune_v, late_v, w_pub_old,
                       extra_tag=f" | s2std={s2o_ref.std():.4f} s2p={100*s2t_ref.std()/s2o_ref.std():.1f}%")
    rc, re = r_ref["nd_clean"], r_ref["nd_eval"]

    # Compact high-signal SetRank input matrix (~35 normalized features)
    lib = load_prm_lib()
    prm_v = extract_prm12(lib, "val", s1o + A["resid44a_v"], m_v, 32)
    prm_t = extract_prm12(lib, "test", s1t + A["resid44a_t"], m_t, 32)
    pre_v = np.load(D45 / "hivaze_feats/traj_enc/val_pre.npy").astype(np.float64)
    pre_t = np.load(D45 / "hivaze_feats/traj_enc/test_pre.npy").astype(np.float64)
    fr_v = (np.load(NN/"val/st_ic.npy") == 0).astype(np.float32)
    fr_t = (np.load(NN/"test/st_ic.npy") == 0).astype(np.float32)
    an_v = np.repeat((np.load(NN/"val/user_id.npy") == 0).astype(np.float32), m_v)
    an_t = np.repeat((np.load(NN/"test/user_id.npy") == 0).astype(np.float32), m_t)
    lm_v = np.repeat((np.log(m_v.astype(np.float32)) - 4.3), m_v)
    lm_t = np.repeat((np.log(m_t.astype(np.float32)) - 4.3), m_t)

    def build_X(is_test=False):
        m_a = m_t if is_test else m_v
        s1a = s1t if is_test else s1o
        resa = A["resid44a_t"] if is_test else A["resid44a_v"]
        cpa = cp_t if is_test else cp_v
        prma = prm_t if is_test else prm_v
        prea = pre_t if is_test else pre_v
        tr_k, ft_k = ("tr_t", "ft_t") if is_test else ("tr_v", "ft_v")
        zs = [0.5*fz_sd(M[k][tr_k], m_a)[0] + 0.5*fz_sd(M[k][ft_k], m_a)[0] for k in MT_NAMES]
        Z = np.column_stack(zs)
        z_pop = (zs[1] + zs[5] + zs[7]) / 3.0
        z_ful = (zs[0] + zs[2] + zs[3] + zs[4]) / 4.0
        z_44 = fz_sd(s1_44_t if is_test else s1_44_v, m_a)[0]
        feats = [
            zclip(s1a, m_a),
            zclip(resa, m_a),
            np.clip(cpa, -4.0, 4.0).astype(np.float32),
            (has_t if is_test else has_v).astype(np.float32),
            (fr_t if is_test else fr_v),
            (an_t if is_test else an_v),
            (lm_t if is_test else lm_v),
            zclip(z_pop - z_ful, m_a),
            zclip(zs[4] - zs[3], m_a),
            zclip(Z.std(axis=1), m_a),
            zclip(z_ful - z_44, m_a),
            zclip(prea[:, 1], m_a),
            zclip(prea[:, 3], m_a),
            zclip(prea[:, 4], m_a),
            zclip(prea[:, 7], m_a),
        ]
        prmz = np.column_stack([zclip(prma[:, j], m_a) for j in range(12)])
        xqa = (A["XQt"] if is_test else A["XQv"])
        return np.hstack([np.column_stack(feats), prmz, xqa]).astype(np.float32)

    X_v, X_t = build_X(False), build_X(True)
    co_v = np.r_[0, np.cumsum(m_v[:-1], dtype=np.int64)]
    co_t = np.r_[0, np.cumsum(m_t[:-1], dtype=np.int64)]
    print(f"[SetRank] Input shape val={X_v.shape} test={X_t.shape} (built in {time.time()-t0:.1f}s)", flush=True)

    # 1. Strict chronological fit+tune -> late FIRST!
    t1 = time.time()
    ft_feeds = np.flatnonzero(fit_v | tune_v).astype(np.int64)
    la_feeds = np.flatnonzero(late_v).astype(np.int64)
    fwd_sr, _ = train_and_pred_setrank(
        X_v, bef, y_v, m_v, co_v, ft_feeds, X_v, bef, m_v, co_v, la_feeds,
        epochs=8, bs=96, lr=1.5e-3, wd=0.08, d=48, seed=101,
    )
    fwd_sr = fc(fwd_sr, m_v)
    print(f"[SetRank] Strict FWD->L trained in {time.time()-t1:.1f}s | late std={fwd_sr[np.repeat(late_v,m_v)].std():.4f}", flush=True)
    for tag, d_sc in [("v046c ref", s2f_ref), ("pure SetRank", fwd_sr), ("60Lin+40SR", 0.6*s2f_ref+0.4*fwd_sr), ("50Lin+50SR", 0.5*s2f_ref+0.5*fwd_sr)]:
        sc_l = bcf + d_sc
        nd = ndcg_by_group(y_v, sc_l, m_v, (None,))["ndcg"][late_v].mean()
        ql = qsm_loss_np(sc_l, y_v, m_v, late_v)
        print(f"  FWD->L {tag:14s}: late_NDCG={nd:.6f} late_QSM={ql:.6f}", flush=True)

    # 2. Full 5-fold user-grouped OOF + test!
    u_v = np.load(NN / "val/user_id.npy")
    folds_f = user_folds(u_v, 5)
    oof_sr = np.zeros(len(y_v), dtype=np.float64)
    tst_sr = np.zeros(len(s1t), dtype=np.float64)
    t2 = time.time()
    for fd in range(5):
        tr_f = np.flatnonzero(folds_f != fd).astype(np.int64)
        va_f = np.flatnonzero(folds_f == fd).astype(np.int64)
        vp, tp = train_and_pred_setrank(
            X_v, beo, y_v, m_v, co_v, tr_f, X_v, beo, m_v, co_v, va_f,
            X_t, bct, m_t, co_t, epochs=8, bs=96, lr=1.5e-3, wd=0.08, d=48, seed=200 + fd,
        )
        va_r = np.repeat(folds_f == fd, m_v)
        oof_sr[va_r] = vp[va_r]
        tst_sr += tp / 5.0
        print(f"  SetRank fold {fd+1}/5 done ({time.time()-t2:.1f}s)", flush=True)

    oof_sr = fc(oof_sr, m_v); tst_sr = fc(tst_sr, m_t)
    print(f"[SetRank] 5-fold OOF parity: std v/t={oof_sr.std():.4f}/{tst_sr.std():.4f} ({100*tst_sr.std()/oof_sr.std():.1f}%)", flush=True)
    for tag, wl, ws in [("pure SetRank", 0.0, 1.0), ("70Lin+30SetRank", 0.7, 0.3), ("50Lin+50SetRank", 0.5, 0.5), ("100Lin+35SetRank", 1.0, 0.35)]:
        so, sf, st = wl*s2o_ref + ws*oof_sr, wl*s2f_ref + ws*fwd_sr, wl*s2t_ref + ws*tst_sr
        r = eval_suite(tag, bco+so, beo+so, bcf+sf, bef+sf, y_v, m_v, ts_v, fit_v, tune_v, late_v, w_pub_old,
                       ref_nd_clean=rc, ref_nd_eval=re,
                       extra_tag=f" | @1={hit_at_1(y_v,bco+so,m_v,m_v>0):.5f} s2std={so.std():.4f} s2p={100*st.std()/so.std():.1f}%")
        dv, sv = wstats(r["nd_clean"]-rc); dp, sp = wstats(r["nd_clean"]-rc, w_pub); dr, sr = wstats(r["nd_clean"]-rc, w_priv)
        print(f"    -> MIX vs v046c: val={dv:+.5f}+-{sv:.5f} | pub_mix={dp:+.5f}+-{sp:.5f} | priv_mix={dr:+.5f}+-{sr:.5f}", flush=True)


if __name__ == "__main__":
    main()
