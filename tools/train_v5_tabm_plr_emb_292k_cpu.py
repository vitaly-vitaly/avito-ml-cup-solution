"""CPU-Trained Semantic-Embedding + PLR + Top-Weighted Slate-Context + TabM-K8 Ranker (S5_TabM_PLR_Emb_QSM) on 292k Feeds!

Bridges the gap between pure-tabular CPU models (S5_TabM_PLR_QSM = 0.38697) and GPU Transformers (0.400+)
at $0 GPU cost while keeping 100% O(B*M*d) CPU speed and ZERO val labels:
  1. Full 128-dim Semantic & Bilinear Geometry (6 x 128 = 768 dims -> Linear(768, 128) + LN + SiLU):
       - e_cand               : L2-normalized candidate item embedding
       - e_cand - e_feed_mean : within-feed semantic uniqueness / contrast
       - e_cand * user_emb    : 128-dim Hadamard bilinear user-item affinity
       - e_cand * hrec_emb    : 128-dim Hadamard bilinear match to recency-weighted (0.85^j) history centroid
       - e_cand * htx_emb     : 128-dim Hadamard bilinear match to strong-event (event_type>1) history centroid
       - e_cand * hlast3_emb  : 128-dim Hadamard bilinear match to immediate last-3 history centroid
  2. Full 299 Clean Causal Tabular Universe (X170 + g16 + ctx21 + covis3 + gk26 + COEC12 + hdiv8 + is_anon)
     with Periodic Linear Embeddings (PLR, n_freq=4) + category_id embedding.
  3. 2-Head Top-Weighted Softmax Slate Context Pooling (O(B*M*d)):
     combines [x0, x0 - f_mean, x0 - f_max, x0 - f_att1, x0 - f_att2] so every item compares against the feed's
     own top competitors without O(M^2) self-attention cost!
  4. TabM-K8 BatchEnsemble (3 residual layers, 8 independent rank-1 adapted sub-models & heads) trained with
     exact mean Equal-Feed Listwise Softmax CE (QSM) + AdamW + Cosine LR + EMA!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import equal_feed_listwise_loss, plan_bucket_batches
from tools.train_v5_dcn_292k_cpu import standardize_inplace
from tools.train_v5_standalone_292k_cpu import BASE, GK, NN, assemble_matrix
from tools.train_v5_tabm_plr_292k_cpu import TabMLinear

EMB_DIR = BASE / "emb_292k"


class EmbSlateTabMPLRRanker(nn.Module):
    def __init__(self, n_num: int, d: int = 224, k: int = 8, n_freq: int = 4, dropout: float = 0.16):
        super().__init__()
        self.k = k
        self.cat_emb = nn.Embedding(128, 24)
        # Tabular PLR + linear branch
        self.plr_freq = nn.Parameter(torch.randn(n_num, n_freq) * 0.30)
        self.plr_proj = nn.Linear(n_num * 2 * n_freq, d // 2)
        self.lin_proj = nn.Linear(n_num + 24, d)

        # Semantic & Bilinear 128-dim Embedding branch (6 * 128 = 768 -> d // 2)
        self.emb_proj = nn.Sequential(
            nn.Linear(768, d // 2),
            nn.LayerNorm(d // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # Fusion -> d
        self.in_norm = nn.LayerNorm(2 * d)
        self.in_fc = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.SiLU())

        # O(B*M*d) Slate Context: mean + max + 2 learned softmax top-item attention heads!
        self.att_gate = nn.Linear(d, 2)
        self.slate_fc = nn.Sequential(nn.Linear(5 * d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout))

        # TabM-K8 3-layer residual trunk
        self.norm1 = nn.LayerNorm(d)
        self.tm1 = TabMLinear(d, d, k=k)
        self.norm2 = nn.LayerNorm(d)
        self.tm2 = TabMLinear(d, d, k=k)
        self.norm3 = nn.LayerNorm(d)
        self.tm3 = TabMLinear(d, d, k=k)
        self.drop = nn.Dropout(dropout)

        self.out_norm = nn.LayerNorm(d)
        self.out_w = nn.Parameter(torch.empty(k, d).normal_(0.0, 1.0 / math.sqrt(d)))
        self.out_b = nn.Parameter(torch.zeros(k))

    def forward_members(
        self,
        x_num: torch.Tensor,
        cat: torch.Tensor,
        cand_e: torch.Tensor,   # [B, M, 128] float32 (L2-normalized)
        feed_e: torch.Tensor,   # [B, 4, 128] float32: [user, hrec, htx, hlast3]
        mask: torch.Tensor,
    ) -> torch.Tensor:
        w = mask.float().unsqueeze(-1)
        cnt = w.sum(dim=1, keepdim=True).clamp_min(1.0)

        # Semantic + Bilinear embedding features
        e_mean = (cand_e * w).sum(dim=1, keepdim=True) / cnt
        u_e = feed_e[:, 0:1, :]
        hr_e = feed_e[:, 1:2, :]
        ht_e = feed_e[:, 2:3, :]
        hl_e = feed_e[:, 3:4, :]
        e_feat = torch.cat(
            [cand_e, cand_e - e_mean, cand_e * u_e, cand_e * hr_e, cand_e * ht_e, cand_e * hl_e],
            dim=-1,
        )
        e_hid = self.emb_proj(e_feat)

        # Tabular PLR + Linear
        ang = (2.0 * math.pi) * x_num.unsqueeze(-1) * self.plr_freq[None, None, :, :]
        plr = F.silu(self.plr_proj(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).flatten(-2)))
        lin = self.lin_proj(torch.cat([x_num, self.cat_emb(cat.clamp(0, 127))], dim=-1))
        x0 = self.in_fc(self.in_norm(torch.cat([lin, plr, e_hid], dim=-1)))

        # O(B*M*d) Top-Weighted Softmax + Mean + Max Slate Context Pooling
        f_mean = (x0 * w).sum(dim=1, keepdim=True) / cnt
        f_max = x0.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1, keepdim=True).values
        att_logits = self.att_gate(x0).masked_fill(~mask.unsqueeze(-1), -1e9)  # [B, M, 2]
        att_w = torch.softmax(att_logits, dim=1)  # [B, M, 2]
        f_att1 = (x0 * att_w[..., 0:1]).sum(dim=1, keepdim=True)
        f_att2 = (x0 * att_w[..., 1:2]).sum(dim=1, keepdim=True)
        x = x0 + self.slate_fc(torch.cat([x0, x0 - f_mean, x0 - f_max, x0 - f_att1, x0 - f_att2], dim=-1))

        # TabM-K8 BatchEnsemble trunk
        h = x.unsqueeze(-2).expand(-1, -1, self.k, -1)
        h = h + self.drop(F.silu(self.tm1(self.norm1(h))))
        h = h + self.drop(F.silu(self.tm2(self.norm2(h))))
        h = h + self.drop(F.silu(self.tm3(self.norm3(h))))
        h = self.out_norm(h)
        return (h * self.out_w[None, None, :, :]).sum(dim=-1) + self.out_b[None, None, :]

    def forward(self, x_num: torch.Tensor, cat: torch.Tensor, cand_e: torch.Tensor, feed_e: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.forward_members(x_num, cat, cand_e, feed_e, mask).mean(dim=-1)


def load_emb_bundle(sp: str, in_ram: bool = True):
    cand = np.load(EMB_DIR / f"{sp}_cand_emb.npy", mmap_mode=None if in_ram else "r")
    u = np.load(EMB_DIR / f"{sp}_user_emb.npy")
    hr = np.load(EMB_DIR / f"{sp}_hrec_emb.npy")
    ht = np.load(EMB_DIR / f"{sp}_htx_emb.npy")
    hl = np.load(EMB_DIR / f"{sp}_hlast3_emb.npy")
    feed_e = np.stack([u, hr, ht, hl], axis=1)  # [F, 4, 128] float16
    return cand, feed_e


def norm_int8_batch(x_i8: np.ndarray) -> np.ndarray:
    x = x_i8.astype(np.float32)
    nrm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(nrm > 1e-3, x / np.maximum(nrm, 1e-3), 0.0)


@torch.inference_mode()
def predict_all_emb(
    model: nn.Module,
    X: np.ndarray,
    cand_e_all: np.ndarray,
    feed_e_all: np.ndarray,
    m: np.ndarray,
    cat_idx: int,
    num_mask: np.ndarray,
) -> np.ndarray:
    model.eval()
    co = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    batches = plan_bucket_batches(m.astype(np.int64), np.arange(len(m), dtype=np.int64), 16384, 256, shuffle=False)
    n_num = int(num_mask.sum())
    out = np.zeros(len(X), dtype=np.float32)
    for bf in batches:
        sz = m[bf]
        W = int(sz.max())
        B = len(bf)
        xn = np.zeros((B, W, n_num), dtype=np.float32)
        ct = np.zeros((B, W), dtype=np.int64)
        ce_i8 = np.zeros((B, W, 128), dtype=np.int8)
        fe = feed_e_all[bf].astype(np.float32)
        mk = np.zeros((B, W), dtype=bool)
        for ri, f in enumerate(bf):
            k = int(m[f])
            o = int(co[f])
            sl = X[o : o + k]
            xn[ri, :k] = sl[:, num_mask]
            ct[ri, :k] = sl[:, cat_idx].astype(np.int64)
            ce_i8[ri, :k] = cand_e_all[o : o + k]
            mk[ri, :k] = True
        ce_t = F.normalize(torch.from_numpy(ce_i8).float(), p=2, dim=-1, eps=1e-3)
        sc = model(torch.from_numpy(xn), torch.from_numpy(ct), ce_t, torch.from_numpy(fe), torch.from_numpy(mk)).numpy()
        for ri, f in enumerate(bf):
            k = int(m[f])
            o = int(co[f])
            out[o : o + k] = sc[ri, :k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--d", type=int, default=224)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--threads", type=int, default=28)
    ap.add_argument("--seed", type=int, default=20273)
    ap.add_argument("--out", type=Path, default=BASE / "standalone_v5")
    ap.add_argument("--tag", default="S5_TabM_PLR_Emb_QSM")
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)

    feeds_all = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_full = np.load(NN / "train/m.npy")
    co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
    rows_all = np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in feeds_all])

    X_v = np.load(BASE / "val_X299.npy").copy()
    X_t = np.load(BASE / "test_X299.npy").copy()
    X_tr, m_tr, _ = assemble_matrix("train_292k", feeds_all, rows_all)
    y_tr = np.load(BASE / "train_292k_y.npy").astype(np.float32)
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.float32)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    _, _, late_v = val_splits()

    ce_tr, fe_tr = load_emb_bundle("train_292k", in_ram=True)
    ce_v, fe_v = load_emb_bundle("val", in_ram=True)
    ce_t, fe_t = load_emb_bundle("test", in_ram=True)
    print(f"[{a.tag}] Loaded embeddings: tr={ce_tr.shape} ({ce_tr.nbytes/1e9:.2f}GB) + fe={fe_tr.shape}", flush=True)

    cat_idx = 169
    standardize_inplace(X_tr, X_v, X_t, cat_idx)
    num_mask = np.ones(X_tr.shape[1], dtype=bool)
    num_mask[cat_idx] = False
    n_num = int(num_mask.sum())

    model = EmbSlateTabMPLRRanker(n_num=n_num, d=a.d, k=a.k, n_freq=4, dropout=0.16)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[{a.tag}] params={n_par:,} | n_num={n_num} | d={a.d} k={a.k} | feeds={len(m_tr):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.04)
    co_tr = np.r_[0, np.cumsum(m_tr[:-1], dtype=np.int64)]
    all_f = np.arange(len(m_tr), dtype=np.int64)
    steps_per_ep = len(plan_bucket_batches(m_tr.astype(np.int64), all_f, 16384, 256, shuffle=False))
    total_steps = steps_per_ep * a.epochs
    warmup = 150
    step = 0
    ema_state = None
    ema_decay = 0.995

    for ep in range(a.epochs):
        t_ep = time.time()
        batches = plan_bucket_batches(m_tr.astype(np.int64), all_f, 16384, 256, shuffle=True, rng=rng)
        model.train()
        l_acc = 0.0
        for bf in batches:
            w_fac = min(1.0, (step + 1) / warmup)
            c_fac = 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / total_steps))
            lr_now = a.lr * w_fac * c_fac
            for g in opt.param_groups:
                g["lr"] = lr_now

            sz = m_tr[bf]
            W = int(sz.max())
            B = len(bf)
            xn = np.zeros((B, W, n_num), dtype=np.float32)
            ct = np.zeros((B, W), dtype=np.int64)
            ce_i8 = np.zeros((B, W, 128), dtype=np.int8)
            fe = fe_tr[bf].astype(np.float32)
            yt = np.zeros((B, W), dtype=np.float32)
            mk = np.zeros((B, W), dtype=bool)
            for ri, f in enumerate(bf):
                k_f = int(m_tr[f])
                o = int(co_tr[f])
                sl = X_tr[o : o + k_f]
                xn[ri, :k_f] = sl[:, num_mask]
                ct[ri, :k_f] = sl[:, cat_idx].astype(np.int64)
                ce_i8[ri, :k_f] = ce_tr[o : o + k_f]
                yt[ri, :k_f] = y_tr[o : o + k_f]
                mk[ri, :k_f] = True

            ce_batch = F.normalize(torch.from_numpy(ce_i8).float(), p=2, dim=-1, eps=1e-3)
            mem = model.forward_members(
                torch.from_numpy(xn), torch.from_numpy(ct), ce_batch, torch.from_numpy(fe), torch.from_numpy(mk)
            )
            yt_t = torch.from_numpy(yt)
            mk_t = torch.from_numpy(mk)
            loss = sum(equal_feed_listwise_loss(mem[..., m_i], yt_t, mk_t, max_feeds=256) for m_i in range(a.k)) / float(a.k)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            l_acc += float(loss.detach())

            if ep >= 1:
                if ema_state is None:
                    ema_state = {k_: v.detach().clone() for k_, v in model.state_dict().items()}
                else:
                    for k_, v in model.state_dict().items():
                        ema_state[k_].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
            step += 1

        vp = predict_all_emb(model, X_v, ce_v, fe_v, m_v, cat_idx, num_mask)
        nd = ndcg_by_group(y_v, vp, m_v, (None,))["ndcg"]
        qa = qsm_loss_np(vp, y_v, m_v, m_v > 0)
        ql = qsm_loss_np(vp, y_v, m_v, late_v)
        print(
            f"  ep {ep+1}/{a.epochs} ({(time.time()-t_ep)/60:.1f}m) loss={l_acc/len(batches):.4f} | "
            f"val={nd.mean():.6f} late={nd[late_v].mean():.5f} m<=30={nd[m_v<=30].mean():.5f} | QSM={qa:.5f} late={ql:.5f}",
            flush=True,
        )
        torch.save({"state": model.state_dict(), "ema": ema_state, "ep": ep + 1, "args": vars(a)}, a.out / f"{a.tag}.pt")

    if ema_state is not None:
        model.load_state_dict(ema_state)
    torch.save({"state": model.state_dict(), "args": vars(a)}, a.out / f"{a.tag}.pt")
    vp = predict_all_emb(model, X_v, ce_v, fe_v, m_v, cat_idx, num_mask)
    tp = predict_all_emb(model, X_t, ce_t, fe_t, m_t, cat_idx, num_mask)
    nd = ndcg_by_group(y_v, vp, m_v, (None,))["ndcg"]
    qa = qsm_loss_np(vp, y_v, m_v, m_v > 0)
    ql = qsm_loss_np(vp, y_v, m_v, late_v)
    print(f"  [EMA FINAL {a.tag}] val={nd.mean():.6f} late={nd[late_v].mean():.5f} | QSM={qa:.5f} late={ql:.5f} | par={100*tp.std()/vp.std():.1f}%", flush=True)
    np.save(a.out / f"val_{a.tag}.npy", vp.astype(np.float32))
    np.save(a.out / f"test_{a.tag}.npy", tp.astype(np.float32))
    print(f"[{a.tag}] SAVED in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
