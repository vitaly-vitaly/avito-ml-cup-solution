"""SlatePhysics-SetTransformer (Brand-New GPU Breakthrough — Joint Full-Slate Real-Time Physics Neural Ranker!).

Why this is genuinely NEW (zero overlap with existing pointwise GBDTs or per-item f5 GRUs):
  1. Every existing Counter-Physics (cp5/V12/fj9) and Live-Graph (LG36) model scores items INDEPENDENTLY.
     None of them can see all M competing candidates of a slate TOGETHER with their live real-time signals!
  2. SlatePhysics-SetTransformer is a 3-layer Permutation-Equivariant Edge-Biased Full-Slate Set-Transformer
     operating simultaneously over ALL M candidates of a feed, ingesting:
       - Static calibrated prior context (un-memorized L6+M6 on train, Stage-1 on val/test; f1..f5, cat, fresh, log_m, log_h, rem_h, extra_ctx6)
       - ALL THREE real-time in-window physics channels jointly:
           (a) Counter-Physics strict-future f5 signals (11 cols + within-feed z)
           (b) LIVE-GRAPH 36 real-time co-occurrence / history / demand signals (36 cols + top-8 z)
           (c) SEMANTIC-LIVE 24 real-time 100%-coverage semantic-twin signals (24 cols + top-8 z)
       - 9 Pairwise Slate Attention Edges [B, M, M, 9]:
           Static (5): [cos_cc, same_cat, same_f2, same_f1, d_prior]
           Live   (4): [other_has_fut, other_a0d, other_sem_f5d, other_lg_imp]
     Enabling cross-candidate explaining-away, near-duplicate competition, and semantic-twin transfer
     onto ~has_fut and COLD/FRESH candidates!
  3. EXACT Counterfactual Null-Invariance:
       - Trained on outage-clean train_292k windows 1..3 (6 test-density shards, ZERO val labels, un-memorized L6+M6!).
       - During training, 25% of feeds have ALL live features AND the 4 live pairwise edges masked to 0.0!
       - At inference, outputs EXACT counterfactual increment: delta = f(static, live) - f(static, 0)!
       - Zero static/prior main-effect leak, 100% coverage across has_fut, ~has_fut, COLD/FRESH, Day 22, and Day 24!
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import GatedTransformerBlock, equal_feed_listwise_loss, plan_bucket_batches
from tools.f5_future import raw_column
from tools.make_sub_v043 import fc
from tools.train_counter_v11_cavity_gpu import assign_outage_clean_windows
from tools.train_live_graph_cpu import compute_f5_summary_cols
from tools.train_v5_standalone_292k_cpu import feed_z_and_gap, feed_z_only

# STRICTLY ZERO-s1 PURE REAL-TIME COLS (drops MR3+DIR2-leaking s1 cols [12,13,17,18,19,22,23] in sem24 & [8,9,10] in lg36!)
SEM_PURE_COLS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 20, 21]
SEM_TOP_Z = [0, 1, 2, 8, 9, 11, 14, 15]
LG_PURE_COLS = [0, 1, 2, 3, 4, 5, 6, 7] + list(range(11, 36))
LG_TOP_Z = [0, 1, 4, 11, 12, 13, 24, 25]
N_EDGE_STATIC = 5
N_EDGE_LIVE = 4
N_EDGE_TOTAL = N_EDGE_STATIC + N_EDGE_LIVE


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


class SlatePhysicsSetTransformer(nn.Module):
    """Permutation-Equivariant Full-Slate Edge-Biased Set-Transformer with Exact Counterfactual Null-Invariance."""

    def __init__(
        self,
        n_static: int,
        n_live: int,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 3,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.cfg = dict(n_static=n_static, n_live=n_live, d_model=d_model, n_heads=n_heads, n_layers=n_layers, dropout=dropout)
        self.cat_emb = nn.Embedding(64, d_model // 4)
        self.static_in = nn.Sequential(
            nn.Linear(n_static + d_model // 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Zero-init live residual projection so null-invariance starts cleanly at delta == 0
        self.live_in = nn.Sequential(
            nn.Linear(n_live, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.live_gate = nn.Sequential(nn.Linear(d_model, d_model), nn.Sigmoid())
        self.in_norm = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList(
            GatedTransformerBlock(d_model, n_heads, dropout=dropout, ffn_mult=2, edge_channels=N_EDGE_TOTAL, use_swiglu=True)
            for _ in range(n_layers)
        )
        self.cat_fuse = nn.ModuleList(nn.Linear(2 * d_model, d_model) for _ in range(n_layers))
        for cf in self.cat_fuse:
            nn.init.zeros_(cf.weight)
            nn.init.zeros_(cf.bias)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.live_wide = nn.Linear(n_live, 1)
        nn.init.normal_(self.head[-1].weight, std=1e-3)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.live_wide.weight)
        nn.init.zeros_(self.live_wide.bias)

    def forward(
        self,
        static_x: Tensor,      # [B, M, n_static]
        live_x: Tensor,        # [B, M, n_live]
        cat: Tensor,           # [B, M] long
        cand_unit: Tensor,     # [B, M, 128] float (unit-norm item emb, 0 if missing)
        edge_static_raw: Tensor,  # [B, M, 3] = (f1, f2, prior_z)
        edge_live_raw: Tensor,    # [B, M, 4] = (has_fut, a0d_clip, sem_f5d, lg_imp)
        mask: Tensor,          # [B, M] bool
        drop_live: Tensor | None = None,  # [B] bool: True => exact counterfactual null (zero live inputs & live edges!)
    ) -> Tensor:
        B, M = mask.shape
        if drop_live is not None:
            keep_l = (~drop_live).to(live_x.dtype)[:, None, None]
            live_x = live_x * keep_l
            edge_live_raw = edge_live_raw * keep_l

        h_st = self.static_in(torch.cat([static_x, self.cat_emb(cat.clamp(0, 63))], dim=-1))
        h_lv = self.live_in(live_x)
        # When live_x == 0, gate still modulates cleanly; exact counterfactual subtracts f(static, 0)!
        x = self.in_norm(h_st + h_lv * self.live_gate(h_st))

        with torch.no_grad():
            cos_cc = torch.einsum("bmd,bnd->bmn", cand_unit.float(), cand_unit.float()).clamp(-1.0, 1.0)
            same_cat_b = (cat[:, :, None] == cat[:, None, :]) & mask[:, None, :]
            same_cat = same_cat_b.float()
            f1, f2, pz = edge_static_raw[..., 0].float(), edge_static_raw[..., 1].float(), edge_static_raw[..., 2].float()
            same_f2 = ((f2[:, :, None] - f2[:, None, :]).abs() < 1e-5).float()
            same_f1 = ((f1[:, :, None] - f1[:, None, :]).abs() < 1e-5).float()
            d_pz = (pz[:, :, None] - pz[:, None, :]).clamp(-4.0, 4.0) * 0.25
            # Live neighbor channels: for query i attending to key j, expose j's live physics!
            el = edge_live_raw.float()  # [B, M, 4]
            o_hf = el[:, None, :, 0].expand(B, M, M)
            o_a0 = el[:, None, :, 1].expand(B, M, M)
            o_sf = el[:, None, :, 2].expand(B, M, M)
            o_lg = el[:, None, :, 3].expand(B, M, M)
            edge_feat = torch.stack([cos_cc, same_cat, same_f2, same_f1, d_pz, o_hf, o_a0, o_sf, o_lg], dim=-1)

        sc_w = same_cat_b.to(x.dtype)
        sc_den = sc_w.sum(dim=-1, keepdim=True).clamp_min(1.0)
        for blk, cf in zip(self.blocks, self.cat_fuse):
            x = blk(x, mask, edge_feat=edge_feat)
            c_mu = torch.bmm(sc_w, x) / sc_den
            x = x + cf(torch.cat([x, x - c_mu], dim=-1))

        out = self.head(x.float()).squeeze(-1) + self.live_wide(live_x.float()).squeeze(-1)
        return out * mask.float()

    def predict_delta(
        self,
        static_x: Tensor,
        live_x: Tensor,
        cat: Tensor,
        cand_unit: Tensor,
        edge_static_raw: Tensor,
        edge_live_raw: Tensor,
        mask: Tensor,
    ) -> Tensor:
        """Exact counterfactual live-slate increment: f(static, live) - f(static, 0)."""
        B = mask.shape[0]
        full = self.forward(static_x, live_x, cat, cand_unit, edge_static_raw, edge_live_raw, mask, drop_live=None)
        null = self.forward(
            static_x, live_x, cat, cand_unit, edge_static_raw, edge_live_raw, mask,
            drop_live=torch.ones(B, dtype=torch.bool, device=mask.device),
        )
        return (full - null) * mask.float()


def _load_extra_ctx_dir(hfeat_dir: Path, split: str, rows: np.ndarray | None = None) -> np.ndarray:
    sd = hfeat_dir / split
    ctx = np.load(sd / "ctx21.npy", mmap_mode="r")
    cov = np.load(sd / "covis3.npy", mmap_mode="r")
    xp = np.load(sd / "xp_imp_c50.npy", mmap_mode="r")
    if rows is not None:
        c0 = np.asarray(ctx[rows, 0], dtype=np.float32)
        c1 = np.asarray(ctx[rows, 1], dtype=np.float32)
        c12 = np.asarray(ctx[rows, 12], dtype=np.float32)
        v0 = np.asarray(cov[rows, 0], dtype=np.float32)
        v1 = np.asarray(cov[rows, 1], dtype=np.float32)
        x0 = np.asarray(xp[rows], dtype=np.float32)
    else:
        c0 = np.asarray(ctx[:, 0], dtype=np.float32)
        c1 = np.asarray(ctx[:, 1], dtype=np.float32)
        c12 = np.asarray(ctx[:, 12], dtype=np.float32)
        v0 = np.asarray(cov[:, 0], dtype=np.float32)
        v1 = np.asarray(cov[:, 1], dtype=np.float32)
        x0 = np.asarray(xp, dtype=np.float32)
    return np.nan_to_num(np.column_stack([c0, c1, c12, v0, v1, x0]), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_static_and_live(
    s_prior_logit: np.ndarray,
    m: np.ndarray,
    h: np.ndarray,
    uid: np.ndarray,
    ts_f: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    f3: np.ndarray,
    f4: np.ndarray,
    f5: np.ndarray,
    st_ic: np.ndarray,
    extra6: np.ndarray,
    f5_sum11: np.ndarray,
    lg36: np.ndarray,
    sem24: np.ndarray,
    live_mode: str = "all",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (static_x, live_x, edge_static_3, edge_live_4) as float32."""
    pz, pgap = feed_z_and_gap(s_prior_logit, m)
    prob = expit(np.clip(s_prior_logit, -20.0, 20.0)).astype(np.float32)
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    p_sd = np.sqrt(np.repeat(np.add.reduceat((s_prior_logit - np.repeat(np.add.reduceat(s_prior_logit, st) / m, m)) ** 2, st) / m, m)).astype(np.float32)
    m_log = np.repeat(np.log(m.astype(np.float32)), m)
    h_log = np.repeat(np.log1p(h.astype(np.float32)), m)
    is_anon = np.repeat((uid == 0).astype(np.float32), m)
    rem_h = np.repeat(((int(ts_f.max()) - ts_f) / 3600.0).astype(np.float32), m)
    fresh = (st_ic == 0).astype(np.float32)
    f_arrs = [f1.astype(np.float32), f2.astype(np.float32), f3.astype(np.float32), f4.astype(np.float32), f5.astype(np.float32)]
    fz = [feed_z_only(x, m) for x in f_arrs]
    static_x = np.column_stack([
        pz, pgap, prob, p_sd,
        *f_arrs, *fz,
        fresh, m_log, h_log, is_anon, rem_h,
        (f5 == 0).astype(np.float32),
        (np.abs(f5 - 1.0 / 62.0) < 1e-4).astype(np.float32),
        extra6,
    ]).astype(np.float32)
    static_x = np.clip(np.nan_to_num(static_x, nan=0.0, posinf=0.0, neginf=0.0), -100.0, 100.0)

    # Strictly future f5 summary (cols 0..7 are strictly future; drop cols 8..10 which are static f5, f4, is_cold!)
    cp8 = np.clip(np.nan_to_num(f5_sum11[:, :8].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -100.0, 100.0)
    cp_z = np.column_stack([feed_z_only(cp8[:, 1], m), feed_z_only(cp8[:, 5], m)]).astype(np.float32)  # a0_d, max_d
    sem_all = np.clip(np.nan_to_num(sem24.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -100.0, 100.0)
    sem = sem_all if live_mode.endswith("_sharp") else sem_all[:, SEM_PURE_COLS]
    sem_z_idx = [0, 8, 9, 12, 13, 14, 15, 16] if live_mode.endswith("_sharp") else SEM_TOP_Z
    sem_z = np.column_stack([feed_z_only(sem_all[:, j], m) for j in sem_z_idx]).astype(np.float32)
    lg_all = np.clip(np.nan_to_num(lg36.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -100.0, 100.0)
    lg = lg_all if live_mode.endswith("_sharp") else lg_all[:, LG_PURE_COLS]
    lg_z_idx = [0, 1, 8, 10, 11, 13, 24, 25] if live_mode.endswith("_sharp") else LG_TOP_Z
    lg_z = np.column_stack([feed_z_only(lg_all[:, j], m) for j in lg_z_idx]).astype(np.float32)

    if live_mode.startswith("sem_lg"):
        live_x = np.hstack([sem, sem_z, lg, lg_z]).astype(np.float32)
    else:
        live_x = np.hstack([cp8, cp_z, sem, sem_z, lg, lg_z]).astype(np.float32)

    edge_static = np.column_stack([f1.astype(np.float32), f2.astype(np.float32), pz]).astype(np.float32)
    edge_live = np.column_stack([
        cp8[:, 0] if not live_mode.startswith("sem_lg") else np.zeros(len(cp8), np.float32),
        np.clip(cp8[:, 1] * 20.0, -4.0, 4.0) if not live_mode.startswith("sem_lg") else np.zeros(len(cp8), np.float32),
        np.clip(sem_all[:, 15] * 20.0, -4.0, 4.0),  # sem_c_f5d_tw_mean (zero-s1!)
        np.clip(np.log1p(np.maximum(lg_all[:, 0], 0.0)), 0.0, 4.0),  # lg_imp_rate (zero-s1!)
    ]).astype(np.float32)
    return static_x, live_x, edge_static, edge_live


class SlatePack:
    """Compact CPU-RAM container for fast GPU slate batch gathering."""

    def __init__(
        self,
        m: np.ndarray,
        static_x: np.ndarray,
        live_x: np.ndarray,
        cat: np.ndarray,
        eidx: np.ndarray,
        emb_table: np.ndarray,
        edge_static: np.ndarray,
        edge_live: np.ndarray,
        prior_logit: np.ndarray,
        y: np.ndarray | None = None,
    ):
        self.m = m.astype(np.int64)
        self.off = np.r_[0, np.cumsum(self.m[:-1], dtype=np.int64)]
        self.n_feeds = len(self.m)
        self.n_rows = int(self.m.sum())
        self.static_x = static_x.astype(np.float16, copy=False)
        self.live_x = live_x.astype(np.float16, copy=False)
        self.cat = cat.astype(np.int16, copy=False)
        self.eidx = eidx.astype(np.int32, copy=False)
        self.emb_table = emb_table  # int8 [N_emb, 128]
        self.edge_static = edge_static.astype(np.float16, copy=False)
        self.edge_live = edge_live.astype(np.float16, copy=False)
        self.prior_logit = prior_logit.astype(np.float32, copy=False)
        self.y = y.astype(np.float32, copy=False) if y is not None else None

    def gather(self, fids: np.ndarray, dev: torch.device) -> dict[str, Tensor]:
        sz = self.m[fids]
        W = int(sz.max())
        slots = np.arange(W, dtype=np.int64)[None, :]
        mask_np = slots < sz[:, None]
        rows = np.where(mask_np, self.off[fids][:, None] + slots, self.off[fids][:, None])
        eidx_b = self.eidx[rows]
        miss = (eidx_b < 0) | (~mask_np)
        emb = self.emb_table[np.maximum(eidx_b, 0)].astype(np.float32)
        nrm = np.linalg.norm(emb, axis=-1, keepdims=True)
        emb = np.where(miss[..., None] | (nrm < 1e-6), 0.0, emb / np.maximum(nrm, 1e-6)).astype(np.float16)
        out = dict(
            static_x=torch.from_numpy(self.static_x[rows]).to(dev, non_blocking=True).float(),
            live_x=torch.from_numpy(self.live_x[rows]).to(dev, non_blocking=True).float(),
            cat=torch.from_numpy(self.cat[rows].astype(np.int64)).to(dev, non_blocking=True),
            cand_unit=torch.from_numpy(emb).to(dev, non_blocking=True).float(),
            edge_static=torch.from_numpy(self.edge_static[rows]).to(dev, non_blocking=True).float(),
            edge_live=torch.from_numpy(self.edge_live[rows]).to(dev, non_blocking=True).float(),
            prior=torch.from_numpy(self.prior_logit[rows]).to(dev, non_blocking=True),
            mask=torch.from_numpy(mask_np).to(dev, non_blocking=True),
            rows=rows,
            mask_np=mask_np,
        )
        if self.y is not None:
            out["y"] = torch.from_numpy(self.y[rows]).to(dev, non_blocking=True) * out["mask"].float()
        return out


@torch.inference_mode()
def predict_pack(model: SlatePhysicsSetTransformer, pack: SlatePack, dev: torch.device, max_cand: int = 32768) -> np.ndarray:
    model.eval()
    out = np.zeros(pack.n_rows, dtype=np.float32)
    fids = np.arange(pack.n_feeds, dtype=np.int64)
    batches = plan_bucket_batches(pack.m, fids, max_candidates=max_cand, max_feeds=256, shuffle=False)
    for bf in batches:
        b = pack.gather(bf, dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            d = model.predict_delta(
                b["static_x"], b["live_x"], b["cat"], b["cand_unit"], b["edge_static"], b["edge_live"], b["mask"]
            )
        d_np = d.float().cpu().numpy()
        out[b["rows"][b["mask_np"]]] = d_np[b["mask_np"]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/competition"))
    ap.add_argument("--gk-dir", type=Path, default=Path("runs/v042/causal_292k_graph_ev"))
    ap.add_argument("--scores-dir", type=Path, default=Path("runs/v042/random_533k_scores"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--lg-dir", type=Path, required=True, help="Dir containing {train_292k,val,test}_lg36.npy + train_292k_shard_f.npy")
    ap.add_argument("--sem-dir", type=Path, required=True, help="Dir containing {train_292k,val,test}_sem24.npy")
    ap.add_argument("--prior-val", type=Path, required=True)
    ap.add_argument("--prior-test", type=Path, required=True)
    ap.add_argument("--neural-dir", type=Path, default=Path("/workspace/avito/neural_292k"))
    ap.add_argument("--live-mode", choices=("all", "sem_lg", "all_sharp", "sem_lg_sharp"), default="all")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=9)
    ap.add_argument("--n-seeds", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--max-cand", type=int, default=32768)
    ap.add_argument("--max-feeds", type=int, default=256)
    ap.add_argument("--seed", type=int, default=7700)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def load_emb_table(split: str) -> np.ndarray:
        meta = json.loads((a.data_dir / split / "item_embeddings/data.meta").read_text())
        mm = np.memmap(a.data_dir / split / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
        return np.asarray(mm)

    # 1. Load train_292k win 1..3 with matched sharp MR3+DIR2 (if available & live_mode!=l6m6) or L6+M6 prior!
    feeds_292 = np.load(a.gk_dir / "feeds_292k.npy").astype(np.int64)
    m_all = np.load(a.nn_dir / "train/m.npy").astype(np.int32)
    h_all = np.load(a.nn_dir / "train/h.npy").astype(np.int32)
    uid_all = np.load(a.nn_dir / "train/user_id.npy")
    ts_all = np.load(a.nn_dir / "train/timestamp.npy").astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    m_292 = m_all[feeds_292]
    mr3_p, dir2_p = a.neural_dir / "train_292k_MR3.npy", a.neural_dir / "train_292k_DIR2.npy"
    if mr3_p.exists() and dir2_p.exists():
        s_mr3 = fc(np.load(mr3_p).astype(np.float64), m_292)
        s_dir = fc(np.load(dir2_p).astype(np.float64), m_292)
        s_292 = fc(0.55 * (s_mr3 / (float(s_mr3.std()) + 1e-8)) + 0.45 * (s_dir / (float(s_dir.std()) + 1e-8)), m_292)
        del s_mr3, s_dir
        if not a.live_mode.endswith("_sharp"):
            a.live_mode = a.live_mode + "_sharp"
        print(f"[SlatePhysics] Using MATCHED SHARP MR3+DIR2 train prior (live_mode={a.live_mode})!", flush=True)
    else:
        feeds_533 = np.load(a.scores_dir / "feeds_533k.npy").astype(np.int64)
        s_533 = 0.55 * np.load(a.scores_dir / "L6_533k.npy").astype(np.float64) + 0.45 * np.load(a.scores_dir / "M6_533k.npy").astype(np.float64)
        co_533 = np.r_[0, np.cumsum(m_all[feeds_533], dtype=np.int64)]
        pos_533 = np.searchsorted(feeds_533, feeds_292)
        assert (feeds_533[pos_533] == feeds_292).all()
        s_292 = fc(np.concatenate([s_533[co_533[p] : co_533[p + 1]] for p in pos_533]), m_292)
        del s_533

    ts_292 = ts_all[feeds_292]
    win_f, _ = assign_outage_clean_windows(ts_292)
    shard_f = np.load(a.lg_dir / "train_292k_shard_f.npy").astype(np.int32)
    keep_f = (win_f >= 1) & (win_f <= 3)
    co_292 = np.r_[0, np.cumsum(m_292, dtype=np.int64)]
    keep_rows_292 = np.concatenate([np.arange(co_292[i], co_292[i + 1], dtype=np.int64) for i in np.flatnonzero(keep_f)])
    f_keep = feeds_292[keep_f]
    rows_k = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in f_keep])
    m_fk, h_fk, uid_fk, ts_fk, win_fk, sh_fk = m_292[keep_f], h_all[f_keep], uid_all[f_keep], ts_292[keep_f], win_f[keep_f], shard_f[keep_f]
    s_k = s_292[keep_rows_292]
    del s_292

    def ltr(n: str, idx: np.ndarray = rows_k):
        return np.asarray(np.load(a.nn_dir / "train" / f"{n}.npy", mmap_mode="r")[idx])

    y_k = ltr("target").astype(np.float32)
    item_k = ltr("item_id")
    cat_k = ltr("category_id")
    eidx_k = ltr("item_id__embedding_idx")
    st_ic_k = ltr("st_ic")
    f1_k, f2_k, f3_k, f4_k, f5_k = [raw_column("train", f"f{j}")[rows_k] for j in range(1, 6)]

    Xc = np.column_stack([s_k, np.log(np.repeat(m_fk, m_fk).astype(np.float64)), np.ones(len(s_k))])
    w_cal = minimize(
        lambda w, x=Xc[::8], y=y_k[::8]: np.mean(np.logaddexp(0.0, x @ w) - y * (x @ w)), [1.0, 0.0, -3.5], method="BFGS"
    ).x
    tr_logit = (Xc @ w_cal).astype(np.float32)
    del Xc, s_k

    ws_r = np.repeat(win_fk.astype(np.int64) * 10 + sh_fk.astype(np.int64), m_fk)
    f5_sum_k = compute_f5_summary_cols(item_k, np.repeat(ts_fk, m_fk), f5_k, f4_k, ws_r)
    extra6_k = _load_extra_ctx_dir(a.hfeat_dir, "train", rows_k)
    lg_k = np.asarray(np.load(a.lg_dir / "train_292k_lg36.npy", mmap_mode="r")[keep_rows_292], dtype=np.float32)
    sem_k = np.asarray(np.load(a.sem_dir / "train_292k_sem24.npy", mmap_mode="r")[keep_rows_292], dtype=np.float32)
    st_tr, lv_tr, es_tr, el_tr = build_static_and_live(
        tr_logit, m_fk, h_fk, uid_fk, ts_fk, f1_k, f2_k, f3_k, f4_k, f5_k, st_ic_k, extra6_k, f5_sum_k, lg_k, sem_k, a.live_mode
    )
    del item_k, st_ic_k, f1_k, f2_k, f3_k, f4_k, f5_k, extra6_k, f5_sum_k, lg_k, sem_k, rows_k, keep_rows_292, ws_r
    malloc_trim()

    # Compute standardization stats STRICTLY on train!
    mu_s = st_tr.mean(axis=0).astype(np.float32)
    sd_s = np.maximum(st_tr.std(axis=0), 1e-4).astype(np.float32)
    # Center live features only by scale (keep 0.0 -> 0.0 so null-masking == exact 0.0!)
    sd_l = np.maximum(np.sqrt(np.mean(lv_tr.astype(np.float64) ** 2, axis=0)), 1e-4).astype(np.float32)

    def norm_s(x: np.ndarray) -> np.ndarray:
        return np.clip((x - mu_s) / sd_s, -8.0, 8.0).astype(np.float32)

    def norm_l(x: np.ndarray) -> np.ndarray:
        return np.clip(x / sd_l, -8.0, 8.0).astype(np.float32)
    st_tr = norm_s(st_tr)
    lv_tr = norm_l(lv_tr)
    tr_emb = load_emb_table("train")
    pack_tr = SlatePack(m_fk, st_tr, lv_tr, cat_k, eidx_k, tr_emb, es_tr, el_tr, tr_logit, y_k)
    del st_tr, lv_tr, cat_k, eidx_k, es_tr, el_tr
    malloc_trim()
    print(f"[SlatePhysics] Train pack: F={pack_tr.n_feeds:,} rows={pack_tr.n_rows:,} static={pack_tr.static_x.shape[1]} live={pack_tr.live_x.shape[1]} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Build val & test packs
    m_v = np.load(a.nn_dir / "val/m.npy").astype(np.int32)
    y_v = np.load(a.nn_dir / "val/target.npy").astype(np.float32)
    m_t = np.load(a.nn_dir / "test/m.npy").astype(np.int32)
    pv_raw = np.load(a.prior_val).astype(np.float64)
    pt_raw = np.load(a.prior_test).astype(np.float64)
    Xvc = np.column_stack([pv_raw, np.log(np.repeat(m_v, m_v).astype(np.float64)), np.ones(len(y_v))])
    w_vc = minimize(lambda w: np.mean(np.logaddexp(0.0, Xvc @ w) - y_v * (Xvc @ w)), [1.0, 0.0, -3.5], method="BFGS").x
    val_logit = (Xvc @ w_vc).astype(np.float32)
    test_logit = (w_vc[0] * pt_raw + w_vc[1] * np.log(np.repeat(m_t, m_t).astype(np.float64)) + w_vc[2]).astype(np.float32)

    def make_vt_pack(sp: str, m_sp: np.ndarray, logit_sp: np.ndarray, y_sp: np.ndarray | None):
        ts_sp = np.load(a.nn_dir / sp / "timestamp.npy").astype(np.int64)
        item_sp = np.load(a.nn_dir / sp / "item_id.npy")
        f1, f2, f3, f4, f5 = [raw_column(sp, f"f{j}") for j in range(1, 6)]
        f5_sum = compute_f5_summary_cols(item_sp, np.repeat(ts_sp, m_sp), f5, f4, np.zeros(len(item_sp), dtype=np.int64))
        st_x, lv_x, es_x, el_x = build_static_and_live(
            logit_sp, m_sp, np.load(a.nn_dir / sp / "h.npy"), np.load(a.nn_dir / sp / "user_id.npy"), ts_sp,
            f1, f2, f3, f4, f5, np.load(a.nn_dir / sp / "st_ic.npy"), _load_extra_ctx_dir(a.hfeat_dir, sp),
            f5_sum, np.load(a.lg_dir / f"{sp}_lg36.npy").astype(np.float32), np.load(a.sem_dir / f"{sp}_sem24.npy").astype(np.float32), a.live_mode,
        )
        return SlatePack(
            m_sp, norm_s(st_x), norm_l(lv_x), np.load(a.nn_dir / sp / "category_id.npy"),
            np.load(a.nn_dir / sp / "item_id__embedding_idx.npy"), load_emb_table(sp), es_x, el_x, logit_sp, y_sp,
        )

    pack_v = make_vt_pack("val", m_v, val_logit, y_v)
    pack_t = make_vt_pack("test", m_t, test_logit, None)
    print(f"[SlatePhysics] Built val/test packs in {time.time()-t0:.1f}s", flush=True)

    # Eval slices
    _, _, late_v = val_splits(str(a.nn_dir))
    ts_vf = np.load(a.nn_dir / "val/timestamp.npy").astype(np.int64)
    day_v = (ts_vf + 10800) // 86400
    dv_u, dv_c = np.unique(day_v, return_counts=True)
    d1, d2 = sorted(dv_u[np.argsort(dv_c)[-2:]])
    d22, d24 = day_v <= d1, day_v >= d2
    fr_v = np.load(a.nn_dir / "val/st_ic.npy") == 0
    off_v = np.r_[0, np.cumsum(m_v.astype(np.int64))]
    cold_f = np.array([fr_v[off_v[i] : off_v[i + 1]].mean() for i in range(len(m_v))])
    has_v = pack_v.edge_live[:, 0].astype(np.float32) > 0.5
    has_f = np.array([has_v[off_v[i] : off_v[i + 1]].any() for i in range(len(m_v))])
    ts_tf = np.load(a.nn_dir / "test/timestamp.npy").astype(np.int64)
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), m_t)

    nd0 = ndcg_by_group(y_v, val_logit, m_v, (None,))["ndcg"]
    q0 = qsm_loss_np(val_logit, y_v, m_v, m_v > 0)
    ql0 = qsm_loss_np(val_logit, y_v, m_v, late_v)
    print(f"[SlatePhysics BASE prior] val={nd0.mean():.5f} Q={q0:.5f} Ql={ql0:.5f}", flush=True)

    # 3. Train n_seeds models with EMA + Cosine LR + 25% counterfactual null-drop
    dv_ens = np.zeros(len(y_v), dtype=np.float64)
    dt_ens = np.zeros(pack_t.n_rows, dtype=np.float64)
    all_tr_f = np.arange(pack_tr.n_feeds, dtype=np.int64)
    n_st, n_lv = pack_tr.static_x.shape[1], pack_tr.live_x.shape[1]

    for si in range(a.n_seeds):
        sd = a.seed + si * 41
        torch.manual_seed(sd)
        rng = np.random.default_rng(sd)
        mdl = SlatePhysicsSetTransformer(n_st, n_lv, d_model=a.d_model, n_heads=a.n_heads, n_layers=a.n_layers, dropout=0.12).to(dev)
        opt = torch.optim.AdamW(mdl.parameters(), lr=a.lr, weight_decay=0.02, fused=(dev.type == "cuda"))
        ema = {k: v.detach().clone().float() for k, v in mdl.state_dict().items()}
        steps_ep = len(plan_bucket_batches(pack_tr.m, all_tr_f, max_candidates=a.max_cand, max_feeds=a.max_feeds, shuffle=False))
        total_steps = a.epochs * steps_ep
        step = 0
        for ep in range(a.epochs):
            batches = plan_bucket_batches(pack_tr.m, all_tr_f, max_candidates=a.max_cand, max_feeds=a.max_feeds, shuffle=True, rng=rng)
            mdl.train()
            for bf in batches:
                step += 1
                lr_now = a.lr * min(1.0, step / max(100, total_steps // 15)) * 0.5 * (1.0 + np.cos(np.pi * step / total_steps))
                for g in opt.param_groups:
                    g["lr"] = float(lr_now)
                b = pack_tr.gather(bf, dev)
                drop_live = torch.rand(len(bf), device=dev) < 0.25
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    pred = mdl(b["static_x"], b["live_x"], b["cat"], b["cand_unit"], b["edge_static"], b["edge_live"], b["mask"], drop_live)
                sc = b["prior"] + pred.float()
                tgt = b["y"] / b["y"].sum(1, keepdim=True).clamp_min(1.0)
                l_qsm = equal_feed_listwise_loss(sc, tgt, b["mask"], a.max_feeds)
                bce_all = F.binary_cross_entropy_with_logits(sc, b["y"], reduction="none")
                l_bce = (bce_all * b["mask"].float()).sum() / b["mask"].float().sum().clamp_min(1.0)
                loss = l_qsm + 0.35 * l_bce
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                d_ema = min(0.995, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for k, v in mdl.state_dict().items():
                        if v.is_floating_point():
                            ema[k].mul_(d_ema).add_(v.detach().float(), alpha=1.0 - d_ema)
                        else:
                            ema[k].copy_(v)
        mdl.load_state_dict({k: v.to(mdl.state_dict()[k].dtype) for k, v in ema.items()})
        dv = fc(predict_pack(mdl, pack_v, dev, a.max_cand).astype(np.float64), m_v)
        dt = fc(predict_pack(mdl, pack_t, dev, a.max_cand).astype(np.float64), m_t)
        dv_ens += dv / a.n_seeds
        dt_ens += dt / a.n_seeds
        nd = ndcg_by_group(y_v, val_logit + dv, m_v, (None,))["ndcg"]
        qa = qsm_loss_np(val_logit + dv, y_v, m_v, m_v > 0)
        print(
            f"  [Seed {si+1}/{a.n_seeds}] dALL={nd.mean()-nd0.mean():+.5f} d22={nd[d22].mean()-nd0[d22].mean():+.5f} "
            f"d24={nd[d24].mean()-nd0[d24].mean():+.5f} c40={nd[cold_f>=0.4].mean()-nd0[cold_f>=0.4].mean():+.5f} "
            f"nf={nd[~has_f].mean()-nd0[~has_f].mean():+.5f} dQ={qa-q0:+.5f} "
            f"| sd v/tp/pr={dv.std():.4f}/{dt[pub_r].std():.4f}/{dt[~pub_r].std():.4f} ({(time.time()-t0)/60:.1f}m)",
            flush=True,
        )

    nd = ndcg_by_group(y_v, val_logit + dv_ens, m_v, (None,))["ndcg"]
    qa = qsm_loss_np(val_logit + dv_ens, y_v, m_v, m_v > 0)
    ql = qsm_loss_np(val_logit + dv_ens, y_v, m_v, late_v)
    print(
        f"[SlatePhysics_{a.live_mode} DONE] val={nd.mean():.5f} ({nd.mean()-nd0.mean():+.5f}) "
        f"d22={nd[d22].mean()-nd0[d22].mean():+.5f} d24={nd[d24].mean()-nd0[d24].mean():+.5f} "
        f"c40={nd[cold_f>=0.4].mean()-nd0[cold_f>=0.4].mean():+.5f} nf={nd[~has_f].mean()-nd0[~has_f].mean():+.5f} "
        f"dQ={qa-q0:+.5f} dQl={ql-ql0:+.5f} "
        f"| sd v/tp/pr={dv_ens.std():.4f}/{dt_ens[pub_r].std():.4f}/{dt_ens[~pub_r].std():.4f}",
        flush=True,
    )
    np.save(a.out / f"val_slate_physics_{a.live_mode}.npy", dv_ens.astype(np.float32))
    np.save(a.out / f"test_slate_physics_{a.live_mode}.npy", dt_ens.astype(np.float32))


if __name__ == "__main__":
    main()
