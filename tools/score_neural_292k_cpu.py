"""Fast 32-Core CPU Scorer for Modern Stage-1 Neural Models (MT18, MR3, DIR2) on ALL 292,754 Randomized Train Feeds!

Uses ONLY compact train_292k subset tensors in RAM (< 14 GB peak) so we score 292,754 feeds (~27.2M rows)
on CPU in ~18 min (MT18) / ~30 min (MR3/DIR2), powering:
  - R292_v5_Muon (Modern Residual GBDT + DCNv2 stackers directly on MT18+MR3+DIR2 errors!)
  - Counter-Physics v12 (Zero-bridge, exact 16m-floor, modern-prior Counter-Physics on 292k random feeds!)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avito.deep_interact_ranker import DeepInteractRanker, run_dir
from avito.megaranker import MegaSplit, mega_loader, to_device
from avito.megaranker_v2 import MegaRankerV2, run_model
from avito.muon_tabr_ranker import (
    CTX20_SLICE,
    HISTORY_STEP,
    MAX_HISTORY,
    N_EVENT_SOURCES,
    N_EVENT_TYPES,
    SIZE_STEP,
    MuonTabRRanker,
    plan_bucket_batches,
    unit_length,
)
from avito.seqrank import make_batches
from tools.make_sub_v043 import fc

NN = Path("artifacts/nn")
DATA = Path("data/competition")
F32 = Path("/data/avito_v042/f32")
G16 = Path("/data/avito_v042/global16")
GK = Path("runs/v042/causal_292k_graph_ev")
BASE = Path("/data/avito_v049_cpu")


class SubsetMuonSplit:
    """Compact RAM-only FastSplit for train_292k subset (27.2M rows) matching exact full_g16 layout."""

    def __init__(self, feeds: np.ndarray, rows_c: np.ndarray):
        t0 = time.time()
        sd = NN / "train"
        h_all = np.load(sd / "h.npy").astype(np.int64)
        ho_all = np.r_[0, np.cumsum(h_all, dtype=np.int64)]
        rows_h = np.concatenate([np.arange(ho_all[f], ho_all[f + 1], dtype=np.int64) for f in feeds])

        self.feed_sizes = np.load(sd / "m.npy")[feeds].astype(np.int64)
        self.hist_lengths = h_all[feeds]
        self.cand_offsets = np.r_[0, np.cumsum(self.feed_sizes[:-1], dtype=np.int64)]
        hist_offsets = np.r_[0, np.cumsum(self.hist_lengths[:-1], dtype=np.int64)]
        self.user_ids = np.load(sd / "user_id.npy")[feeds].astype(np.int64)
        self.n_feeds = len(self.feed_sizes)
        self.n_cand = int(self.feed_sizes.sum())
        self.n_hist = int(self.hist_lengths.sum())

        self.feed_size = torch.from_numpy(self.feed_sizes.copy())
        self.hist_len = torch.from_numpy(self.hist_lengths.copy())
        self.cand_off = torch.from_numpy(self.cand_offsets.copy())
        self.hist_off = torch.from_numpy(hist_offsets.copy())
        self.user_emb = torch.from_numpy(np.ascontiguousarray(np.load(sd / "user_embedding.npy", mmap_mode="r")[feeds]))
        self.is_anon = torch.from_numpy(self.user_ids == 0)
        self.cand_eidx = torch.from_numpy(np.ascontiguousarray(np.load(sd / "item_id__embedding_idx.npy", mmap_mode="r")[rows_c]))
        self.cand_cat = torch.from_numpy(np.ascontiguousarray(np.load(sd / "category_id.npy", mmap_mode="r")[rows_c]))
        self.cand_num = torch.empty((self.n_cand, 5), dtype=torch.float32)
        for k, col in enumerate(("f1", "f2", "f3", "f4", "f5")):
            arr = np.asarray(np.load(F32 / f"train_{col}.npy", mmap_mode="r")[rows_c], dtype=np.float32)
            self.cand_num[:, k].copy_(torch.from_numpy(arr))

        self.hist_eidx = torch.from_numpy(np.ascontiguousarray(np.load(sd / "history__item_id__embedding_idx.npy", mmap_mode="r")[rows_h]))
        self.hist_cat = torch.from_numpy(np.ascontiguousarray(np.load(sd / "history__category_id.npy", mmap_mode="r")[rows_h]))
        self.hist_et = torch.from_numpy(np.ascontiguousarray(np.load(sd / "history__event_type.npy", mmap_mode="r")[rows_h]))
        self.hist_es = torch.from_numpy(np.ascontiguousarray(np.load(sd / "history__event_source.npy", mmap_mode="r")[rows_h]))

        meta = json.loads((DATA / "train/item_embeddings/data.meta").read_text())
        mm = np.memmap(DATA / "train/item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
        self.item_table = torch.from_numpy(np.array(mm, copy=True))
        del mm

        # full_g16 inputs: covis3 (3) + xp_imp_c50 (1) + ctx20 (20) + g16 (16) = 40 cols fp16 (~2.18 GB!)
        hfd = BASE / "hfeat/train_292k"
        inp = torch.empty((self.n_cand, 40), dtype=torch.float16)
        cov3 = np.nan_to_num(np.asarray(np.load(hfd / "covis3.npy", mmap_mode="r"), dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        xp = np.clip(np.nan_to_num(np.asarray(np.load(hfd / "xp_imp_c50.npy", mmap_mode="r"), dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
        ctx = np.clip(np.nan_to_num(np.asarray(np.load(hfd / "ctx21.npy", mmap_mode="r")[:, CTX20_SLICE], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
        g16 = np.clip(np.nan_to_num(np.asarray(np.load(G16 / "train_g16.npy", mmap_mode="r")[rows_c], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
        inp[:, 0:3].copy_(torch.from_numpy(cov3.astype(np.float16)))
        inp[:, 3].copy_(torch.from_numpy(xp.astype(np.float16)))
        inp[:, 4:24].copy_(torch.from_numpy(ctx.astype(np.float16)))
        inp[:, 24:40].copy_(torch.from_numpy(g16.astype(np.float16)))
        self.inputs = inp
        # Match validation/random domain row = [0, 1, 0] (p_rand=1.0 -> exact inference domain!)
        self.domain_mix = None
        print(f"[SubsetMuonSplit] loaded 292k full_g16 ({self.n_cand:,} rows) in {time.time()-t0:.1f}s", flush=True)

    @torch.no_grad()
    def gather(self, feed_ids: np.ndarray) -> dict[str, torch.Tensor]:
        feed_ids = np.asarray(feed_ids, dtype=np.int64)
        feed = torch.from_numpy(feed_ids)
        size = self.feed_size[feed]
        width = int(((int(self.feed_sizes[feed_ids].max()) + SIZE_STEP - 1) // SIZE_STEP) * SIZE_STEP)
        slot = torch.arange(width)
        cmask = slot[None, :] < size[:, None]
        first_row = self.cand_off[feed][:, None]
        row = torch.where(cmask, first_row + slot[None, :], first_row)

        eidx = self.cand_eidx[row]
        no_emb = eidx < 0
        cemb = self.item_table[eidx.clamp_min(0).long()].float()
        cemb[no_emb] = 0.0

        hlen = self.hist_len[feed].clamp_max(MAX_HISTORY)
        depth = int(np.minimum(self.hist_lengths[feed_ids], MAX_HISTORY).max())
        depth = min(max(((depth + HISTORY_STEP - 1) // HISTORY_STEP) * HISTORY_STEP, HISTORY_STEP), MAX_HISTORY)
        hslot = torch.arange(depth)
        hmask = hslot[None, :] < hlen[:, None]
        fev = self.hist_off[feed][:, None]
        ev = torch.where(hmask, fev + hslot[None, :], fev).clamp_max(self.n_hist - 1)

        heidx = self.hist_eidx[ev]
        hmiss = (heidx < 0) | ~hmask
        hemb = self.item_table[heidx.clamp_min(0).long()].float()
        hemb[hmiss] = 0.0
        uemb = self.user_emb[feed].float()

        return dict(
            feed_idx=feed, feed_size=size, hist_len=hlen, is_anon=self.is_anon[feed],
            cand_mask=cmask, cand_row=row, cand_emb=cemb, cand_unit=unit_length(cemb),
            cand_no_emb=no_emb, cand_cat=self.cand_cat[row].long(), cand_num=self.cand_num[row].float(),
            hist_mask=hmask, hist_unit=unit_length(hemb), hist_has_emb=~hmiss,
            hist_cat=self.hist_cat[ev].long(), hist_et=self.hist_et[ev].long().clamp(0, N_EVENT_TYPES),
            hist_es=self.hist_es[ev].long().clamp(0, N_EVENT_SOURCES - 1),
            user_emb=uemb, user_unit=unit_length(uemb), inputs=self.inputs[row].float(),
        )


@torch.inference_mode()
def score_mt18(feeds: np.ndarray, rows_c: np.ndarray, out_path: Path, threads: int):
    if out_path.exists():
        print(f"[MT18_292k] {out_path} already exists, skipping", flush=True)
        return
    t0 = time.time()
    torch.set_num_threads(threads)
    phi = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    ck = torch.load("/data/avito_v045/MT18_edge_g16_pfdclean_s972/last.pt", map_location="cpu", weights_only=False)
    mod = MuonTabRRanker(**ck["cfg"], phi_knots=phi)
    mod.load_state_dict(ck["state"], strict=True)
    mod.eval()
    sp = SubsetMuonSplit(feeds, rows_c)
    batches = plan_bucket_batches(sp.feed_sizes, np.arange(sp.n_feeds, dtype=np.int64), 16384, 256, shuffle=False)
    out = np.zeros(sp.n_cand, dtype=np.float32)
    t1 = time.time()
    for bi, bf in enumerate(batches):
        b = sp.gather(bf)
        dense = mod.dense_features(b)
        sc = mod(b, dense)
        m = b["cand_mask"]
        out[b["cand_row"][m].numpy()] = sc[m].float().numpy()
        if (bi + 1) % 300 == 0 or (bi + 1) == len(batches):
            el = (time.time() - t1) / 60.0
            eta = el * (len(batches) - bi - 1) / (bi + 1)
            print(f"  [MT18_292k] batch {bi+1}/{len(batches)} | {el:.1f}m elapsed, ETA {eta:.1f}m", flush=True)
    out_c = fc(out.astype(np.float64), sp.feed_sizes).astype(np.float32)
    np.save(out_path, out_c)
    print(f"[MT18_292k] SAVED {out_path} (std={out_c.std():.4f}) in {(time.time()-t0)/60:.1f}m!", flush=True)


@torch.inference_mode()
def score_mega_subset(name: str, fam: str, ck_path: Path, feeds: np.ndarray, out_path: Path, threads: int):
    if out_path.exists():
        print(f"[{name}_292k] {out_path} already exists, skipping", flush=True)
        return
    t0 = time.time()
    torch.set_num_threads(threads)
    phi = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    if fam == "mega":
        mod, rfn = MegaRankerV2(**ck["cfg"], phi_knots=phi), run_model
    else:
        mod, rfn = DeepInteractRanker(**ck["cfg"], phi_knots=phi), run_dir
    mod.load_state_dict(ck["state"], strict=True)
    mod.eval()
    tr_mega = MegaSplit("artifacts/nn", "data/competition", "train", str(F32), str(G16), mmap=True)
    # Build mapping global feed -> local offset in train_292k
    m_sub = tr_mega.m[feeds]
    co_sub = np.r_[0, np.cumsum(m_sub, dtype=np.int64)]
    f2loc = {int(f): i for i, f in enumerate(feeds)}
    batches = make_batches(tr_mega.m, feeds, 16000, None, shuffle=False)
    out = np.zeros(int(co_sub[-1]), dtype=np.float32)
    t1 = time.time()
    dev = torch.device("cpu")
    for bi, b in enumerate(mega_loader(tr_mega, batches, 256, workers=4)):
        fb = b.pop("feeds").numpy()
        lg = rfn(mod, to_device(b, dev)).float().numpy()
        for row, f in enumerate(fb):
            li = f2loc[int(f)]
            out[co_sub[li] : co_sub[li + 1]] = lg[row, : m_sub[li]]
        if (bi + 1) % 300 == 0 or (bi + 1) == len(batches):
            el = (time.time() - t1) / 60.0
            eta = el * (len(batches) - bi - 1) / (bi + 1)
            print(f"  [{name}_292k] batch {bi+1}/{len(batches)} | {el:.1f}m elapsed, ETA {eta:.1f}m", flush=True)
    out_c = fc(out.astype(np.float64), m_sub).astype(np.float32)
    np.save(out_path, out_c)
    print(f"[{name}_292k] SAVED {out_path} (std={out_c.std():.4f}) in {(time.time()-t0)/60:.1f}m!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="MT18,MR3,DIR2")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--out-dir", type=Path, default=BASE / "neural_292k")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    feeds = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_tr = np.load(NN / "train/m.npy")
    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    rows_c = np.concatenate([np.arange(co_tr[f], co_tr[f + 1], dtype=np.int64) for f in feeds])
    want = [s.strip() for s in a.models.split(",") if s.strip()]
    if "MT18" in want:
        score_mt18(feeds, rows_c, a.out_dir / "train_292k_MT18.npy", a.threads)
    if "MR3" in want:
        score_mega_subset("MR3", "mega", Path("/data/avito_v044/MR3_MegaV2_d384/best.pt"), feeds, a.out_dir / "train_292k_MR3.npy", a.threads)
    if "DIR2" in want:
        score_mega_subset("DIR2", "dir", Path("/data/avito_v044/DIR2_DeepInt_G16/best.pt"), feeds, a.out_dir / "train_292k_DIR2.npy", a.threads)


if __name__ == "__main__":
    main()
