"""Standalone PyTorch-2.4 Self-Supervised Causal Trajectory Encoder (384d, 4L RoPE Transformer).

Trains on leak-free user histories (latest train snapshot + earliest val/test snapshot per logged-in user,
every user_id==0 snapshot separately) to predict:
  - head 'fe':  next new item opened from a feed (event_type==1, event_source==1, 1 of next 4)
  - head 'new': next new item of any kind (weight 0.5)
using sampled softmax with logQ correction (exact hivaze architecture: 0.3590 zero-shot val NDCG,
+0.0013..+0.0019 as features, +0.0040 on short feeds m<50!).

Outputs under --out-dir (default /workspace/avito/hivaze_feats/traj_enc):
  val_pre.npy, test_pre.npy  float32 [N_cand, 11]:
    pre_fe, pre_fe_z, pre_new, pre_new_z, pre_hmax32, pre_hmax8, pre_fe_noid,
    pre_id_contrib, pre_idmax32, pre_idmax32_has, pre_hmax32_sent
  (strictly zero-leak: val scored by no_test model trained without test histories; test scored by all model!)
"""

from __future__ import annotations

import argparse
import ctypes as C
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from avito.metrics import ndcg_by_group

N_CAT = 54
N_ET = 11
N_ES = 31
CONTENT_DIM = 128
SENTINEL = -2.0

CPP_SRC = r"""
#include <cstdint>
#include <omp.h>
#include <vector>

extern "C" {

void build_traj_targets(
    int64_t n_seq,
    const int64_t* seq_off,
    const int32_t* item,
    const int8_t* et,
    const int8_t* es,
    int32_t* tgt_new,
    int32_t* tgt_fe4,
    int32_t* start_new,
    int32_t* start_fe,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        std::vector<int32_t> first;
        first.reserve(512);
        #pragma omp for schedule(dynamic, 512)
        for (int64_t s = 0; s < n_seq; ++s) {
            const int64_t a = seq_off[s];
            const int64_t b = seq_off[s + 1];
            const int L = static_cast<int>(b - a);
            start_new[s] = (L > 0) ? item[a] : -1;
            int32_t sfe = -1;
            for (int j = 0; j < L; ++j) {
                if (et[a + j] == 1 && es[a + j] == 1) { sfe = item[a + j]; break; }
            }
            start_fe[s] = sfe;

            first.resize(L);
            for (int j = 0; j < L; ++j) {
                int fj = j;
                int32_t x = item[a + j];
                for (int i = 0; i < j; ++i) {
                    if (item[a + i] == x) { fj = i; break; }
                }
                first[j] = fj;
            }
            for (int t = 0; t < L; ++t) {
                int32_t tn = -1;
                for (int j = t + 1; j < L; ++j) {
                    if (first[j] == j) { tn = item[a + j]; break; }
                }
                tgt_new[a + t] = tn;

                int32_t* out4 = tgt_fe4 + (a + t) * 4;
                out4[0] = out4[1] = out4[2] = out4[3] = -1;
                int n = 0;
                for (int j = t + 1; j < L && n < 4; ++j) {
                    if (et[a + j] == 1 && es[a + j] == 1 && first[j] > t) {
                        int32_t x = item[a + j];
                        bool dup = false;
                        for (int r = 0; r < n; ++r) if (out4[r] == x) dup = true;
                        if (!dup) out4[n++] = x;
                    }
                }
            }
        }
    }
}

void reverse_gather_i32(int64_t n_sel, const int64_t* sel, const int64_t* hist_off, const int32_t* h,
                        const int32_t* src, const int64_t* out_off, int32_t* dst, int n_threads) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(static)
    for (int64_t q = 0; q < n_sel; ++q) {
        int64_t f = sel[q], o = hist_off[f], d = out_off[q];
        int L = h[f];
        for (int k = 0; k < L; ++k) dst[d + k] = src[o + L - 1 - k];
    }
}

void reverse_gather_i8(int64_t n_sel, const int64_t* sel, const int64_t* hist_off, const int32_t* h,
                       const int8_t* src, const int64_t* out_off, int8_t* dst, int n_threads) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(static)
    for (int64_t q = 0; q < n_sel; ++q) {
        int64_t f = sel[q], o = hist_off[f], d = out_off[q];
        int L = h[f];
        for (int k = 0; k < L; ++k) dst[d + k] = src[o + L - 1 - k];
    }
}

void fill_first_emb_g2c(int64_t n, const int32_t* items_g, const int32_t* eidx, const int8_t* cats,
                        const int32_t* g2c, uint8_t* has, int32_t* row_out, uint8_t* icat) {
    for (int64_t k = 0; k < n; ++k) {
        int32_t c = g2c[items_g[k]];
        if (c < 0) continue;
        icat[c] = static_cast<uint8_t>(cats[k]);
        int32_t e = eidx[k];
        if (e >= 0 && !has[c]) {
            has[c] = 1;
            row_out[c] = e;
        }
    }
}

void remap_inplace(int64_t n, int32_t* arr, const int32_t* g2c, int n_threads) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < n; ++k) {
        int32_t v = arr[k];
        if (v >= 0) arr[k] = g2c[v];
    }
}

}
"""


def load_helper_lib(cache_dir: Path) -> C.CDLL:
    src = cache_dir / "traj_helper_v2.cpp"
    so = cache_dir / "lib_traj_helper_v2.so"
    if not so.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        src.write_text(CPP_SRC)
        subprocess.check_call(["g++", "-O3", "-fopenmp", "-march=native", "-shared", "-fPIC", str(src), "-o", str(so)])
    lib = C.CDLL(str(so))
    I64P, I32P, I8P, U8P = C.POINTER(C.c_int64), C.POINTER(C.c_int32), C.POINTER(C.c_int8), C.POINTER(C.c_uint8)
    lib.build_traj_targets.argtypes = [C.c_int64, I64P, I32P, I8P, I8P, I32P, I32P, I32P, I32P, C.c_int]
    lib.reverse_gather_i32.argtypes = [C.c_int64, I64P, I64P, I32P, I32P, I64P, I32P, C.c_int]
    lib.reverse_gather_i8.argtypes = [C.c_int64, I64P, I64P, I32P, I8P, I64P, I8P, C.c_int]
    lib.fill_first_emb_g2c.argtypes = [C.c_int64, I32P, I32P, I8P, I32P, U8P, I32P, U8P]
    lib.remap_inplace.argtypes = [C.c_int64, I32P, I32P, C.c_int]
    return lib


def p64(a): return a.ctypes.data_as(C.POINTER(C.c_int64))
def p32(a): return a.ctypes.data_as(C.POINTER(C.c_int32))
def p8(a): return a.ctypes.data_as(C.POINTER(C.c_int8))
def pu8(a): return a.ctypes.data_as(C.POINTER(C.c_uint8))


# -----------------------------------------------------------------------------
# Model (exact hivaze TrajectoryEncoder: 384d, 4L RoPE, sparse ID emb + bias)
# -----------------------------------------------------------------------------
def rotary_tables(length: int, head_dim: int, device="cpu", base: float = 10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    return ang.cos(), ang.sin()


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None, : x.shape[2]], sin[None, None, : x.shape[2]]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class CausalBlock(nn.Module):
    def __init__(self, d: int, nh: int, drop: float):
        super().__init__()
        self.nh, self.pdrop = nh, drop
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.nh, d // self.nh).permute(2, 0, 3, 1, 4)
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.pdrop if self.training else 0.0)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, L, d)))
        return x + self.drop(self.ff(self.ln2(x)))


class TrajectoryEncoder(nn.Module):
    def __init__(self, n_id: int, d: int = 384, nl: int = 4, nh: int = 6, d_id: int = 64, drop: float = 0.05, id_bias: bool = True):
        super().__init__()
        self.d = d
        self.content = nn.Sequential(nn.Linear(CONTENT_DIM, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.missing = nn.Parameter(torch.zeros(d))
        self.cat = nn.Embedding(N_CAT, d)
        self.id_emb = nn.Embedding(n_id + 1, d_id, sparse=True, padding_idx=0)
        nn.init.normal_(self.id_emb.weight, std=0.02)
        with torch.no_grad():
            self.id_emb.weight[0].zero_()
        self.id_proj = nn.Linear(d_id, d, bias=False)
        self.id_bias = nn.Embedding(n_id + 1, 1, sparse=True, padding_idx=0) if id_bias else None
        if self.id_bias is not None:
            nn.init.zeros_(self.id_bias.weight)
        self.et = nn.Embedding(N_ET, d)
        self.es = nn.Embedding(N_ES, d)
        self.bos = nn.Parameter(torch.randn(d) * 0.02)
        self.blocks = nn.ModuleList([CausalBlock(d, nh, drop) for _ in range(nl)])
        self.lnf = nn.LayerNorm(d)
        self.heads = nn.ModuleDict({"fe": nn.Linear(d, d), "new": nn.Linear(d, d)})
        self.out_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        cos, sin = rotary_tables(320, d // nh)
        self.register_buffer("rcos", cos, persistent=False)
        self.register_buffer("rsin", sin, persistent=False)

    def item_rep(self, emb_i8, has, cat, slot, id_drop: float = 0.0):
        e = emb_i8.float()
        e = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-3)
        r = self.content(e)
        r = torch.where(has[..., None], r, self.missing.to(r.dtype))
        r = r + self.cat(cat)
        if id_drop > 0.0 and self.training:
            slot = torch.where(torch.rand(slot.shape, device=slot.device) < id_drop, torch.zeros_like(slot), slot)
        return r + self.id_proj(self.id_emb(slot))

    def bias(self, slot):
        if self.id_bias is None:
            return torch.zeros(slot.shape, device=slot.device)
        return self.id_bias(slot.long()).squeeze(-1).float()

    def out_vec(self, rep):
        return F.normalize(self.out_proj(rep).float(), dim=-1)

    def encode(self, rep, et, es):
        x = rep + self.et(et) + self.es(es)
        x = torch.cat([self.bos.to(x.dtype).expand(x.shape[0], 1, -1), x], dim=1)
        for blk in self.blocks:
            x = blk(x, self.rcos, self.rsin)
        return self.lnf(x)

    def query(self, h, head: str):
        return F.normalize(self.heads[head](h).float(), dim=-1)


def select_corpus_feeds(nn_dir: Path, include_test: bool):
    """Latest train snapshot per known user + earliest val(/test) snapshot per known user + all anon."""
    sel = {}
    u_tr = np.load(nn_dir / "train/user_id.npy")
    ts_tr = np.load(nn_dir / "train/timestamp.npy")
    h_tr = np.load(nn_dir / "train/h.npy")
    ok = h_tr > 0
    kn = np.flatnonzero(ok & (u_tr > 0))
    ord_tr = np.lexsort((kn, ts_tr[kn], u_tr[kn]))
    kn_s = kn[ord_tr]
    u_s = u_tr[kn_s]
    latest_tr = kn_s[np.r_[u_s[:-1] != u_s[1:], True]]
    sel["train"] = np.sort(np.concatenate([latest_tr, np.flatnonzero(ok & (u_tr == 0))])).astype(np.int64)

    # Earliest across val (+ test if include_test) per known user!
    eval_splits = ("val", "test") if include_test else ("val",)
    eu_l, ets_l, esp_l, ef_l = [], [], [], []
    for code, sp in enumerate(eval_splits):
        u = np.load(nn_dir / f"{sp}/user_id.npy")
        ts = np.load(nn_dir / f"{sp}/timestamp.npy")
        h = np.load(nn_dir / f"{sp}/h.npy")
        kn = np.flatnonzero((h > 0) & (u > 0))
        eu_l.append(u[kn]); ets_l.append(ts[kn]); esp_l.append(np.full(len(kn), code)); ef_l.append(kn)
        sel[sp] = np.flatnonzero((h > 0) & (u == 0)).astype(np.int64)
    eu, ets, esp, ef = np.concatenate(eu_l), np.concatenate(ets_l), np.concatenate(esp_l), np.concatenate(ef_l)
    ord_e = np.lexsort((ef, esp, ets, eu))
    eu_s, esp_s, ef_s = eu[ord_e], esp[ord_e], ef[ord_e]
    is_first = np.r_[True, eu_s[1:] != eu_s[:-1]]
    for code, sp in enumerate(eval_splits):
        pick = ef_s[is_first & (esp_s == code)]
        sel[sp] = np.sort(np.concatenate([sel[sp], pick])).astype(np.int64)
    return sel


def build_item_tables_and_corpus(lib, nn_dir: Path, data_dir: Path, include_test: bool, threads: int, dev: torch.device):
    t0 = time.time()
    splits = ("train", "val", "test") if include_test else ("train", "val")
    sel = select_corpus_feeds(nn_dir, include_test)

    n_items = 0
    for sp in ("train", "val", "test"):
        n_items = max(n_items, int(np.load(nn_dir / f"{sp}/item_id.npy", mmap_mode="r").max()) + 1,
                      int(np.load(nn_dir / f"{sp}/history__item_id.npy", mmap_mode="r").max()) + 1)

    # Reverse-gather sequences (oldest -> newest) with minimal peak CPU RAM (<18 GB)
    import gc, os
    tok_item_l, tok_et_l, tok_es_l, lens_l, sp_l = [], [], [], [], []
    for code, sp in enumerate(splits):
        sd = nn_dir / sp
        h = np.ascontiguousarray(np.load(sd / "h.npy"), dtype=np.int32)
        ho = np.ascontiguousarray(np.r_[0, np.cumsum(h[:-1], dtype=np.int64)], dtype=np.int64)
        s = np.ascontiguousarray(sel[sp], dtype=np.int64)
        hl = h[s]
        out_off = np.ascontiguousarray(np.r_[0, np.cumsum(hl[:-1], dtype=np.int64)], dtype=np.int64)
        tot = int(hl.sum())
        ti = np.empty(tot, dtype=np.int32)
        tet = np.empty(tot, dtype=np.int8)
        tes = np.empty(tot, dtype=np.int8)
        hi_src = np.load(sd / "history__item_id.npy", mmap_mode="r")
        lib.reverse_gather_i32(len(s), p64(s), p64(ho), p32(h), p32(hi_src), p64(out_off), p32(ti), threads)
        del hi_src
        het_src = np.load(sd / "history__event_type.npy", mmap_mode="r")
        lib.reverse_gather_i8(len(s), p64(s), p64(ho), p32(h), p8(het_src), p64(out_off), p8(tet), threads)
        del het_src
        hes_src = np.load(sd / "history__event_source.npy", mmap_mode="r")
        lib.reverse_gather_i8(len(s), p64(s), p64(ho), p32(h), p8(hes_src), p64(out_off), p8(tes), threads)
        del hes_src
        tok_item_l.append(ti); tok_et_l.append(tet); tok_es_l.append(tes)
        lens_l.append(hl); sp_l.append(np.full(len(s), code, dtype=np.int8))

    tok_item = np.ascontiguousarray(np.concatenate(tok_item_l), dtype=np.int32); del tok_item_l
    tok_et = np.ascontiguousarray(np.concatenate(tok_et_l), dtype=np.int8); del tok_et_l
    tok_es = np.ascontiguousarray(np.concatenate(tok_es_l), dtype=np.int8); del tok_es_l
    lens = np.concatenate(lens_l).astype(np.int64); del lens_l
    seq_off = np.ascontiguousarray(np.r_[0, np.cumsum(lens, dtype=np.int64)], dtype=np.int64)
    seq_sp = np.concatenate(sp_l); del sp_l
    gc.collect()

    tgt_new = np.empty(len(tok_item), dtype=np.int32)
    tgt_fe4 = np.empty((len(tok_item), 4), dtype=np.int32)
    start_new = np.empty(len(lens), dtype=np.int32)
    start_fe = np.empty(len(lens), dtype=np.int32)
    lib.build_traj_targets(len(lens), p64(seq_off), p32(tok_item), p8(tok_et), p8(tok_es), p32(tgt_new), p32(tgt_fe4), p32(start_new), p32(start_fe), threads)

    # Compact item vocabulary (only items occurring in corpus OR val/test candidates!)
    item_cnt = np.bincount(tok_item, minlength=n_items).astype(np.int32)
    cnt_fe = np.bincount(tgt_fe4[:, 0][tgt_fe4[:, 0] >= 0], minlength=n_items).astype(np.int32)
    cnt_new = np.bincount(tgt_new[tgt_new >= 0], minlength=n_items).astype(np.int32)

    active = item_cnt > 0
    for sp in ("val", "test"):
        active[np.load(nn_dir / f"{sp}/item_id.npy")] = True
        active[np.load(nn_dir / f"{sp}/history__item_id.npy")] = True
    active_ids = np.flatnonzero(active).astype(np.int32)
    del active
    n_act = len(active_ids)
    g2c = np.full(n_items, -1, dtype=np.int32)
    g2c[active_ids] = np.arange(n_act, dtype=np.int32)

    # Remap ALL corpus arrays IN-PLACE (0 extra bytes!)
    lib.remap_inplace(len(tok_item), p32(tok_item), p32(g2c), threads)
    lib.remap_inplace(len(tgt_new), p32(tgt_new), p32(g2c), threads)
    lib.remap_inplace(tgt_fe4.size, p32(tgt_fe4), p32(g2c), threads)
    lib.remap_inplace(len(start_new), p32(start_new), p32(g2c), threads)
    lib.remap_inplace(len(start_fe), p32(start_fe), p32(g2c), threads)

    # ID slots for items with item_cnt >= 7 (safe VRAM headroom for both no_test and include_test=True!)
    cnt_c = item_cnt[active_ids]; del item_cnt
    fe_c = cnt_fe[active_ids]; del cnt_fe
    new_c = cnt_new[active_ids]; del cnt_new, active_ids
    slot_mask = cnt_c >= 7
    n_id = int(slot_mask.sum())
    slot = np.zeros(n_act, dtype=np.int32)
    slot[slot_mask] = np.arange(1, n_id + 1, dtype=np.int32)
    corpus_items = np.flatnonzero(cnt_c > 0).astype(np.int32)
    p_fe = fe_c.astype(np.float64) / max(1.0, float(fe_c.sum()))
    p_nw = new_c.astype(np.float64) / max(1.0, float(new_c.sum()))
    p_un = np.where(cnt_c > 0, 1.0 / len(corpus_items), 0.0)
    q = (6144.0 * p_fe + 2048.0 * p_nw + 8192.0 * p_un) / (6144.0 + 2048.0 + 8192.0)
    logq = np.log(np.maximum(q, 1e-12)).astype(np.float32)
    del cnt_c, fe_c, new_c, slot_mask, p_fe, p_nw, p_un, q

    # Keep corpus arrays on CPU RAM (~12 GB, well within 57.7 GiB cgroup) so GPU has 20+ GB headroom!
    corpus_c = dict(
        seq_off=torch.from_numpy(seq_off),
        lens=torch.from_numpy(lens),
        item=torch.from_numpy(tok_item),
        et=torch.from_numpy(tok_et),
        es=torch.from_numpy(tok_es),
        tgt_new=torch.from_numpy(tgt_new),
        tgt_fe4=torch.from_numpy(tgt_fe4),
        start_new=torch.from_numpy(start_new),
        start_fe=torch.from_numpy(start_fe),
        lens_np=lens,
        seq_sp=seq_sp,
        n_tok=len(tok_item),
    )
    gc.collect()

    # Build compact content table [n_act, 128] int8 directly on GPU via chunked memmap reads (evicting OS page cache!)
    tab_g = torch.zeros((n_act, 128), dtype=torch.int8, device=dev)
    has = np.zeros(n_act, dtype=np.uint8)
    icat = np.zeros(n_act, dtype=np.uint8)
    for sp in ("test", "val", "train"):
        sd = nn_dir / sp
        mm_path = data_dir / sp / "item_embeddings/data.memmap"
        meta = json.loads((data_dir / sp / "item_embeddings/data.meta").read_text())
        row_src = np.full(n_act, -1, dtype=np.int32)
        seen = has.copy()
        for prefix in (("",) if sp != "train" else ()) + ("history__",):
            its_g = np.load(sd / f"{prefix}item_id.npy", mmap_mode="r")
            eidx = np.load(sd / f"{prefix}item_id__embedding_idx.npy", mmap_mode="r")
            cats = np.load(sd / f"{prefix}category_id.npy", mmap_mode="r")
            lib.fill_first_emb_g2c(len(its_g), p32(its_g), p32(eidx), p8(cats), p32(g2c), pu8(seen), p32(row_src), pu8(icat))
            del its_g, eidx, cats
        new_idx = np.flatnonzero((seen > 0) & (has == 0)).astype(np.int64)
        if len(new_idx) > 0:
            sr = row_src[new_idx]
            ord_sr = np.argsort(sr)
            dst_s = new_idx[ord_sr]
            src_s = sr[ord_sr]
            del sr, ord_sr
            fd = os.open(str(mm_path), os.O_RDONLY)
            emb = np.memmap(mm_path, mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
            ch = 500_000
            for a in range(0, len(dst_s), ch):
                b = min(len(dst_s), a + ch)
                buf = np.ascontiguousarray(emb[src_s[a:b]])
                tab_g[torch.from_numpy(dst_s[a:b]).to(dev)] = torch.from_numpy(buf).to(dev)
                del buf
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
            del emb, dst_s, src_s
            os.close(fd)
        has = seen
        del row_src, new_idx
        gc.collect()

    print(
        f"[corpus] include_test={include_test}: {len(lens):,} seqs, {corpus_c['n_tok']:,} tokens, "
        f"{n_act:,} active items ({n_id:,} ID slots, tab={tab_g.nbytes/1e9:.2f}GB, vram={torch.cuda.memory_allocated()/1e9:.2f}GB) in {time.time()-t0:.1f}s",
        flush=True,
    )
    tables = dict(
        g2c=g2c, n_id=n_id,
        tab=tab_g,
        has=torch.from_numpy(has.astype(np.bool_)).to(dev),
        cat=torch.from_numpy(icat).to(dev),
        slot=torch.from_numpy(slot).to(dev),
        logq=torch.from_numpy(logq).to(dev),
        corpus_items=torch.from_numpy(corpus_items).to(dev),
    )
    return corpus_c, tables


def train_and_score_split(
    lib,
    nn_dir: Path,
    data_dir: Path,
    include_test: bool,
    score_split: str,
    epochs: float,
    d_id: int,
    id_bias: bool,
    threads: int,
    seed: int,
    dev: torch.device,
) -> dict[str, np.ndarray]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    corpus, tables = build_item_tables_and_corpus(lib, nn_dir, data_dir, include_test, threads, dev)

    # Corpus tensors are already on GPU (CPU copies freed!)
    off_g = corpus["seq_off"]
    lens_g = corpus["lens"]
    item_g = corpus["item"]
    et_g = corpus["et"]
    es_g = corpus["es"]
    tnew_g = corpus["tgt_new"]
    tfe4_g = corpus["tgt_fe4"]
    snew_g = corpus["start_new"]
    sfe_g = corpus["start_fe"]
    lens_np, sp_np = corpus["lens_np"], corpus["seq_sp"]
    del corpus

    model = TrajectoryEncoder(tables["n_id"], d=384, nl=4, nh=6, d_id=d_id, drop=0.05, id_bias=id_bias).to(dev)
    dense_p = [p for n, p in model.named_parameters() if not n.startswith(("id_emb", "id_bias"))]
    sparse_p = list(model.id_emb.parameters()) + (list(model.id_bias.parameters()) if model.id_bias is not None else [])
    opt = torch.optim.AdamW(dense_p, lr=1e-3, weight_decay=0.01, betas=(0.9, 0.98), fused=True)
    opt_id = torch.optim.SparseAdam(sparse_p, lr=1e-2)

    def make_batches():
        base = np.arange(len(lens_np))
        eval_idx = np.flatnonzero(sp_np > 0)
        base = np.concatenate([base] + [eval_idx] * 3)  # eval_oversampling=4
        perm = base[rng.permutation(len(base))]
        bkt = (lens_np[perm] + 31) // 32
        ord_b = perm[np.argsort(bkt, kind="stable")]
        bkt_s = bkt[np.argsort(bkt, kind="stable")]
        out = []
        for b in np.unique(bkt_s):
            ids = ord_b[bkt_s == b]
            sz = max(1, 131072 // (int(b) * 32 + 1))
            out += [ids[i : i + sz] for i in range(0, len(ids), sz)]
        return [out[k] for k in rng.permutation(len(out))]

    ep_b = make_batches()
    total = int(round(len(ep_b) * epochs))
    warmup = 300
    print(f"[train] {score_split} (include_test={include_test}, d_id={d_id}, bias={id_bias}): {len(ep_b)} b/ep, total={total} steps", flush=True)

    def item_rep_c(ids, valid=None, id_drop=0.0):
        l = ids.long()
        has = tables["has"][l]
        if valid is not None:
            has = has & valid
        return model.item_rep(tables["tab"][l], has, tables["cat"][l].long(), tables["slot"][l].long(), id_drop=id_drop)

    def sampled_sm(q, pos, pool, scale):
        vp = model.out_vec(item_rep_c(pos, id_drop=0.3))
        vn = model.out_vec(item_rep_c(pool, id_drop=0.3))
        lp = scale * (q * vp).sum(-1) - tables["logq"][pos.long()] + model.bias(tables["slot"][pos.long()])
        pool_adj = -tables["logq"][pool.long()] + model.bias(tables["slot"][pool.long()])
        # Chunked logsumexp to keep peak VRAM < 1.2 GB!
        tot_loss = torch.zeros((), device=q.device, dtype=torch.float32)
        ch = 8192
        n_q = q.shape[0]
        for a in range(0, n_q, ch):
            b = min(n_q, a + ch)
            ln = scale * (q[a:b] @ vn.T) + pool_adj[None, :]
            ln = ln.masked_fill(pool[None, :] == pos[a:b, None], -1e4)
            tot_loss = tot_loss + (torch.logsumexp(torch.cat([lp[a:b, None], ln], dim=1), dim=1) - lp[a:b]).sum()
        return tot_loss / float(n_q)

    t0 = time.time()
    step, ep = 0, 0
    model.train()
    while step < total:
        if ep > 0:
            ep_b = make_batches()
        for bf in ep_b:
            if step >= total:
                break
            fac = min(1.0, (step + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / total))))
            for g in opt.param_groups: g["lr"] = 1e-3 * fac
            for g in opt_id.param_groups: g["lr"] = 1e-2 * fac
            seqs_c = torch.from_numpy(bf)
            L = int(lens_g[seqs_c].max().item())
            ar_c = torch.arange(L)
            mask_c = ar_c[None, :] < lens_g[seqs_c][:, None]
            idx_c = torch.where(mask_c, off_g[seqs_c][:, None] + ar_c[None, :], 0)
            mask = mask_c.to(dev, non_blocking=True)
            b_item = torch.where(mask_c, item_g[idx_c], 0).to(dev, non_blocking=True)
            b_et = et_g[idx_c].to(dev, non_blocking=True).long() * mask
            b_es = es_g[idx_c].to(dev, non_blocking=True).long() * mask
            opens = tfe4_g[idx_c].to(dev, non_blocking=True)
            b_sfe = sfe_g[seqs_c].to(dev, non_blocking=True)
            b_tnew = tnew_g[idx_c].to(dev, non_blocking=True)
            b_snew = snew_g[seqs_c].to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rep = item_rep_c(b_item, valid=mask, id_drop=0.3)
                h = model.encode(rep, b_et, b_es)
            scale = model.logit_scale.exp().clamp(max=100.0)

            # fe targets (random 1 of next 4)
            nv = (opens >= 0).sum(-1)
            pick = (torch.rand(nv.shape, device=dev) * nv).long().clamp_max(3)
            t_fe = torch.where(mask & (nv > 0), opens.gather(-1, pick[..., None])[..., 0], -1)
            t_fe = torch.cat([b_sfe[:, None], t_fe], dim=1)
            v_fe = t_fe >= 0
            st_fe, pos_fe = h[:, : L + 1][v_fe], t_fe[v_fe]
            if len(pos_fe) > 32768:
                kp = torch.randperm(len(pos_fe), device=dev)[:32768]
                st_fe, pos_fe = st_fe[kp], pos_fe[kp]

            t_nw = torch.where(mask, b_tnew, -1)
            t_nw = torch.cat([b_snew[:, None], t_nw], dim=1)
            v_nw = t_nw >= 0
            st_nw, pos_nw = h[:, : L + 1][v_nw], t_nw[v_nw]
            if len(pos_nw) > 32768:
                kp = torch.randperm(len(pos_nw), device=dev)[:32768]
                st_nw, pos_nw = st_nw[kp], pos_nw[kp]

            ci = tables["corpus_items"]
            p1 = pos_fe if len(pos_fe) else ci
            p2 = pos_nw if len(pos_nw) else ci
            pool = torch.cat([
                p1[torch.randint(len(p1), (6144,), device=dev)],
                p2[torch.randint(len(p2), (2048,), device=dev)],
                ci[torch.randint(len(ci), (8192,), device=dev)],
            ])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = sampled_sm(model.query(st_fe.float(), "fe"), pos_fe, pool, scale) if len(pos_fe) else torch.zeros((), device=dev)
                if len(pos_nw):
                    loss = loss + 0.5 * sampled_sm(model.query(st_nw.float(), "new"), pos_nw, pool, scale)
            opt.zero_grad(set_to_none=True); opt_id.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dense_p, 1.0)
            opt.step(); opt_id.step()
            step += 1
            if step % 500 == 0 or step == total:
                print(f"  step {step}/{total} loss={loss.item():.4f} scale={scale.item():.1f} ({(time.time()-t0)/60:.1f}m)", flush=True)
        ep += 1

    # Free corpus & SparseAdam optimizer states BEFORE scoring (~10 GB VRAM freed!)
    del off_g, lens_g, item_g, et_g, es_g, tnew_g, tfe4_g, snew_g, sfe_g, opt, opt_id
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    # Score score_split!
    model.eval()
    sd = nn_dir / score_split
    m = np.load(sd / "m.npy").astype(np.int64)
    h_len = np.ascontiguousarray(np.load(sd / "h.npy"), dtype=np.int32)
    ho = np.ascontiguousarray(np.r_[0, np.cumsum(h_len[:-1], dtype=np.int64)], dtype=np.int64)
    n_feeds = len(m)
    sel_all = np.arange(n_feeds, dtype=np.int64)
    out_off = np.ascontiguousarray(np.r_[0, np.cumsum(h_len[:-1], dtype=np.int64)], dtype=np.int64)
    tot_h = int(h_len.sum())
    hi_rev = np.empty(tot_h, dtype=np.int32)
    het_rev = np.empty(tot_h, dtype=np.int8)
    hes_rev = np.empty(tot_h, dtype=np.int8)
    lib.reverse_gather_i32(n_feeds, p64(sel_all), p64(ho), p32(h_len), p32(np.ascontiguousarray(np.load(sd / "history__item_id.npy"), dtype=np.int32)), p64(out_off), p32(hi_rev), threads)
    lib.reverse_gather_i8(n_feeds, p64(sel_all), p64(ho), p32(h_len), p8(np.ascontiguousarray(np.load(sd / "history__event_type.npy"), dtype=np.int8)), p64(out_off), p8(het_rev), threads)
    lib.reverse_gather_i8(n_feeds, p64(sel_all), p64(ho), p32(h_len), p8(np.ascontiguousarray(np.load(sd / "history__event_source.npy"), dtype=np.int8)), p64(out_off), p8(hes_rev), threads)

    g2c = tables["g2c"]
    hi_c = torch.from_numpy(g2c[hi_rev]).to(dev)
    het_c = torch.from_numpy(het_rev).to(dev)
    hes_c = torch.from_numpy(hes_rev).to(dev)
    hoff_g = torch.from_numpy(out_off).to(dev)
    hlen_g = torch.from_numpy(h_len.astype(np.int64)).to(dev)

    with torch.no_grad():
        q_fe = torch.zeros((n_feeds, model.d), device=dev)
        q_new = torch.zeros((n_feeds, model.d), device=dev)
        hvec = torch.zeros((n_feeds, 32, model.d), device=dev)
        hok = torch.zeros((n_feeds, 32), dtype=torch.bool, device=dev)
        hid = torch.zeros((n_feeds, 32, d_id), device=dev)
        order = np.argsort(h_len, kind="stable")
        bs = 700
        for i in range(0, n_feeds, bs):
            ids = order[i : i + bs]
            S = torch.from_numpy(ids).to(dev)
            L = int(hlen_g[S].max().item())
            if L == 0:
                idx = torch.zeros((len(ids), 1), dtype=torch.long, device=dev)
                mask = torch.zeros_like(idx, dtype=torch.bool)
            else:
                ar = torch.arange(L, device=dev)
                mask = ar[None, :] < hlen_g[S][:, None]
                idx = torch.where(mask, hoff_g[S][:, None] + ar[None, :], 0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                it = torch.where(mask, hi_c[idx], 0)
                rep = item_rep_c(it, valid=mask)
                hs = model.encode(rep, het_c[idx].long() * mask, hes_c[idx].long() * mask)
            last = hlen_g[S]
            rows = torch.arange(len(ids), device=dev)
            st = hs[rows, last].float()
            q_fe[S] = model.query(st, "fe")
            q_new[S] = model.query(st, "new")
            back = torch.arange(32, device=dev)
            pos = last[:, None] - 1 - back[None, :]
            pres = pos >= 0
            hvec[S] = model.out_vec(rep.float()[rows[:, None], pos.clamp_min(0)]) * pres[..., None]
            hok[S] = pres
            nit = torch.where(mask, hi_c[idx], 0).long()[rows[:, None], pos.clamp_min(0)]
            sl = (tables["slot"][nit] * pres).long()
            hid[S] = F.normalize(model.id_emb(sl).float(), dim=-1) * (sl > 0)[..., None]

        scale = model.logit_scale.exp().clamp(max=100.0)
        c_item = torch.from_numpy(g2c[np.load(sd / "item_id.npy")]).to(dev)
        c_feed = torch.from_numpy(np.repeat(np.arange(n_feeds, dtype=np.int64), m)).to(dev)
        nc = len(c_item)
        fe = np.empty(nc, dtype=np.float32)
        nw = np.empty(nc, dtype=np.float32)
        fe_noid = np.empty(nc, dtype=np.float32)
        hmax32 = np.empty(nc, dtype=np.float32)
        hmax8 = np.empty(nc, dtype=np.float32)
        idmax32 = np.empty(nc, dtype=np.float32)
        chunk = 20_000
        for a in range(0, nc, chunk):
            b = min(nc, a + chunk)
            it = c_item[a:b]
            fd = c_feed[a:b]
            itl = it.long()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                r = item_rep_c(it)
                r0 = model.item_rep(tables["tab"][itl], tables["has"][itl], tables["cat"][itl].long(), torch.zeros_like(itl))
            v = model.out_vec(r.float())
            v0 = model.out_vec(r0.float())
            c_slot = tables["slot"][itl].long()
            bias = model.bias(c_slot)
            fe[a:b] = (scale * (q_fe[fd] * v).sum(-1) + bias).cpu().numpy()
            nw[a:b] = (scale * (q_new[fd] * v).sum(-1) + bias).cpu().numpy()
            fe_noid[a:b] = (scale * (q_fe[fd] * v0).sum(-1)).cpu().numpy()
            s = torch.einsum("nd,nkd->nk", v, hvec[fd]).masked_fill(~hok[fd], SENTINEL)
            hmax32[a:b] = s.max(1).values.cpu().numpy()
            hmax8[a:b] = s[:, :8].max(1).values.cpu().numpy()
            c_id = F.normalize(model.id_emb(c_slot).float(), dim=-1)
            ids_h = hid[fd]
            si = torch.einsum("nd,nkd->nk", c_id, ids_h)
            si = si.masked_fill((ids_h.abs().sum(-1) == 0) | (c_slot == 0)[:, None], SENTINEL)
            idmax32[a:b] = si.max(1).values.cpu().numpy()

    if score_split == "val":
        yv = np.load(sd / "target.npy")
        nd_fe = ndcg_by_group(yv, fe, m, (None,))["ndcg"].mean()
        nd_nw = ndcg_by_group(yv, nw, m, (None,))["ndcg"].mean()
        print(f"[zero-shot VAL] fe={nd_fe:.5f}, new={nd_nw:.5f}", flush=True)
    return dict(fe=fe, new=nw, fe_noid=fe_noid, hmax32=hmax32, hmax8=hmax8, idmax32=idmax32)


def pack_11_features(raw: dict[str, np.ndarray], m: np.ndarray) -> np.ndarray:
    co = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    def fz(x):
        out = np.empty_like(x)
        for f in range(len(m)):
            o, k = int(co[f]), int(m[f])
            v = x[o : o + k].astype(np.float64)
            out[o : o + k] = ((v - v.mean()) / (v.std() + 1e-6)).astype(np.float32)
        return out
    fe, nw, fe_noid = raw["fe"], raw["new"], raw["fe_noid"]
    h32, h8, id32 = raw["hmax32"], raw["hmax8"], raw["idmax32"]
    sent32 = (h32 <= -1.9).astype(np.float32)
    h32_c = np.where(sent32 > 0.5, np.nan, h32)
    h8_c = np.where(h8 <= -1.9, np.nan, h8)
    id_has = (id32 > -1.9).astype(np.float32)
    id32_c = np.where(id_has > 0.5, id32, np.nan)
    id_contrib = fe - fe_noid
    return np.column_stack([
        fe, fz(fe), nw, fz(nw), h32_c, h8_c, fe_noid, id_contrib, id32_c, id_has, sent32,
    ]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/avito/hivaze_feats/traj_enc"))
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/competition"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--d-id", type=int, default=64)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    lib = load_helper_lib(a.out_dir)

    # Strictly zero-leak: val scored by no_test encoder; test scored by all encoder!
    import gc
    for include_test, sp in ((False, "val"), (True, "test")):
        out_p = a.out_dir / f"{sp}_pre.npy"
        if out_p.exists():
            print(f"[traj_enc] {out_p} exists, skipping", flush=True)
            continue
        gc.collect()
        torch.cuda.empty_cache()
        raw = train_and_score_split(lib, a.nn_dir, a.data_dir, include_test, sp, a.epochs, d_id=a.d_id, id_bias=True, threads=a.threads, seed=a.seed, dev=dev)
        m = np.load(a.nn_dir / f"{sp}/m.npy")
        mat = pack_11_features(raw, m)
        np.save(out_p, mat)
        del raw, mat
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[traj_enc] SAVED {out_p}", flush=True)


if __name__ == "__main__":
    main()
