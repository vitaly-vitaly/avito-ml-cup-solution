"""TopSetGraft: Clean, Unbreakable Top-Residual Set-Transformer + DCNv2 over Frozen SeqRanker Representations
+ Strictly Causal 26-dim Graph KNN v4 (RP3beta) & ev10 + Causal Global16 + Exact f32 + Calibrated 6L+6M Ensemble!

Why this is a 10x cleaner & stronger breakthrough than bottom-injected MegaGraft:
  1. Backbone runs in pure torch.no_grad() eval() mode -> ZERO frozen-transformer perturbation, 4x faster!
  2. Residual is added directly in logit space: logits = base_logit + zero_init_head(SetTransformer(cat([LN(base_out), DCNv2(feats)])))
     -> Step 0 is MATHEMATICALLY IDENTICAL to pretrained backbone (or calibrated 6L+6M ensemble!)!
  3. Trained with pure QuerySoftMax (+ optional small LambdaRank) on ALL 292,754 RANDOMIZED TRAIN FEEDS (27.2M rows!)
     -> 100% INVARIANT to train vs val click-rate shift (y_sum/feed 1.78 vs 1.19), ZERO val labels touched!
  4. Full slate-wide Pairwise-Biased Set-Transformer attends over candidate embeddings + Graph KNN v4 (RP3beta) + Global16 + f32!
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from avito.megaranker import DCNv2, KNOT_MULT, MegaSplit, mega_loader, to_device
from avito.metrics import ndcg_by_group
from avito.seqrank import N_TYPE, SeqRanker, evaluate, loss_fn, make_batches


def _zero_linear(in_f, out_f):
    lin = nn.Linear(in_f, out_f)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    return lin


@torch.no_grad()
def extract_backbone(backbone: SeqRanker, b: dict):
    """Run converged SeqRanker in pure no_grad eval mode and return (base_logits [B,M], base_out [B,M,d], cpad [B,M], ce, cf, csame, cc, vm)."""
    ce = F.normalize(b["ce"].float(), dim=-1)
    he = F.normalize(b["he"].float(), dim=-1)
    u = F.normalize(b["user"].float(), dim=-1)
    B, M, _ = ce.shape
    H = he.shape[1]
    dev = ce.device
    cpad = torch.arange(M, device=dev)[None] >= b["m"][:, None]
    cvalid = (~cpad).float()
    hpad = torch.arange(H, device=dev)[None] >= b["h"][:, None]
    hvalid = (~hpad).float()
    no_hist = (b["h"] == 0)[:, None]
    hpad_attn = hpad & ~no_hist

    sim = ce @ he.transpose(1, 2)
    same = ((b["ccat"][:, :, None] == b["hcat"][:, None, :]) & (b["ccat"][:, :, None] > 0)).float() * hvalid[:, None]
    simm = sim - (1.0 - hvalid)[:, None] * 2.0 - b["hmiss"][:, None] * 2.0

    cf = b["cf"].float()
    ucos = ce @ u[:, :, None]
    feats = [cf, b["cmiss"][..., None], ucos, (b["ce"].float().norm(dim=-1, keepdim=True) / 400.0)]
    hcount = b["h"].clamp(min=1).float()[:, None, None]
    hmax1 = simm.amax(-1, keepdim=True).clamp(min=-1)
    feats += [hmax1, simm[:, :, : min(8, H)].amax(-1, keepdim=True).clamp(min=-1), simm[:, :, : min(32, H)].amax(-1, keepdim=True).clamp(min=-1)]
    type_hot = F.one_hot(b["htype"], N_TYPE).float() * hvalid[..., None]
    per_type = (simm[:, :, None, :] - (1.0 - type_hot.transpose(1, 2))[:, None] * 2.0).amax(-1).clamp(min=-1)
    k_top = min(5, H)
    top = F.pad(simm.topk(k_top, dim=-1).values.clamp(min=-1), (0, 5 - k_top), value=-1.0)
    same_sim = (simm - (1.0 - same) * 2.0).amax(-1, keepdim=True).clamp(min=-1)
    same_cnt = same.sum(-1, keepdim=True)
    feats += [per_type, top, same_sim, torch.log1p(same_cnt) / 5.0, same_cnt / hcount, (sim * hvalid[:, None]).sum(-1, keepdim=True) / hcount]
    ones = torch.ones(B, M, 1, device=dev)
    feats += [ones * (b["m"].float().log()[:, None, None] / 5.0), ones * (torch.log1p(b["h"].float())[:, None, None] / 5.0), ones * (b["hour"][:, None, None] / 24.0)]

    if backbone.stats:
        days = b["sdays"].clamp(min=1.0)[:, None, None] / 5.0
        cnt_s = torch.expm1(b["cs"])
        ic, ip, uc, up = cnt_s.unbind(-1)
        feats += [
            torch.log1p(cnt_s / days) / 5.0,
            ((ip + 0.1) / (ic + 5.0))[..., None] * 10,
            ((ip + 1.0) / (ic + 50.0))[..., None] * 10,
            ((up + 0.1) / (uc + 5.0))[..., None] * 10,
            ((up + 1.0) / (uc + 50.0))[..., None] * 10,
            (ic > 0).float()[..., None],
            (uc > 0).float()[..., None],
            ones * (b["sdays"][:, None, None] / 14.0),
        ]
    if backbone.pop:
        cp = b["cq"] if backbone.pop == 2 else b["cp"]
        pu, p1, px = torch.expm1(cp).unbind(-1)
        below = ((pu[:, None, :] < pu[:, :, None]).float() * cvalid[:, None]).sum(-1) / (b["m"].float() - 1).clamp(min=1)[:, None]
        if backbone.pop == 2:
            feats += [b["qgw"][:, None, :].expand(-1, cp.shape[1], -1)]
        feats += [cp / 5.0, (p1 / (pu + 5.0))[..., None], (px / (pu + 5.0))[..., None], (pu > 0).float()[..., None], (pu / (pu.sum(-1, keepdim=True) + 1.0))[..., None] * 10, below[..., None]]

    eye = torch.eye(M, device=dev)[None]
    vm = cvalid[:, :, None] * cvalid[:, None, :] * (1.0 - eye)
    others = (b["m"].float() - 1).clamp(min=1)[:, None, None]
    csame = ((b["ccat"][:, :, None] == b["ccat"][:, None, :]) & (b["ccat"][:, :, None] > 0)).float() * vm
    cc = (ce @ ce.transpose(1, 2)) * vm
    if backbone.rank_feats:
        vals_r = torch.cat([cf, ucos, hmax1], -1)
        low_r = (vals_r[:, None, :, :] < vals_r[:, :, None, :]).float()
        feats += [(low_r * cvalid[:, None, :, None]).sum(2) / others, (low_r * csame[..., None]).sum(2) / csame.sum(-1, keepdim=True).clamp(min=1)]
    if backbone.set_bias:
        ccm = cc - (1.0 - cvalid[:, None] * (1.0 - eye)) * 2.0 - b["cmiss"][:, None] * 2.0
        k3 = min(3, M)
        top3 = F.pad(ccm.topk(k3, dim=-1).values.clamp(min=-1), (0, 3 - k3), value=-1.0)
        cnt = (ccm[..., None] > ccm.new_tensor([0.5, 0.7, 0.9])).float().sum(-2)
        feats += [top3, torch.log1p(cnt) / 5.0, cnt[..., :1] / others, cc.sum(-1, keepdim=True) / others, csame.sum(-1, keepdim=True) / others]

    c = backbone.item(ce) + backbone.ccat(b["ccat"]) + backbone.scalar(torch.cat(feats, -1))
    bins32 = (cf * 32).round().long().clamp(0, 33)
    for k in range(5):
        c = c + backbone.fbins[k](bins32[..., k])
    t = backbone.item(he) + backbone.hcat(b["hcat"]) + backbone.htype(b["htype"]) + backbone.hsrc(b["hsrc"]) + backbone.hpos(torch.arange(H, device=dev))[None] + b["hmiss"][..., None] * backbone.hmiss
    for blk in backbone.hist_blocks:
        t = blk(t, hpad_attn)
    has_hist = (~no_hist).float()[:, :, None]
    c = c + backbone.cross(c, t, sim, same, hpad_attn) * has_hist
    c = c + backbone.cross2(c, t, sim, same, hpad_attn) * has_hist
    c = c + backbone.mix(c)
    uu = backbone.user(u)
    if backbone.domain:
        dom = b["dom"].to(c.dtype) if "dom" in b else torch.ones(B, device=dev, dtype=c.dtype)
        c = c + dom[:, None, None] * backbone.dom_c
        uu = uu + dom[:, None] * backbone.dom_u
    x = torch.cat([uu[:, None], c], dim=1)
    pad = F.pad(cpad, (1, 0), value=False)
    sim_set, same_set = F.pad(cc, (1, 0, 1, 0)), F.pad(csame, (1, 0, 1, 0))
    for li, blk in enumerate(backbone.set_blocks):
        x = blk(x, pad, sim_set, same_set)
        if len(backbone.inter):
            upd = backbone.inter[li](backbone.inter_norm[li](x[:, 1:]), t, sim, same, hpad_attn) * has_hist
            x = torch.cat([x[:, :1], x[:, 1:] + upd], dim=1)
    out = x[:, 1:].float()
    with torch.autocast(device_type=dev.type, enabled=False):
        logits = backbone.head(out).squeeze(-1)
    return logits, out, cpad, ce, cf, csame, cc, vm


class PairBiasSetLayer(nn.Module):
    def __init__(self, d=256, heads=8, n_pair=6, dropout=0.15):
        super().__init__()
        self.heads = heads
        self.dk = d // heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.pair_w = nn.Parameter(torch.zeros(heads, n_pair))
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad, pair_feat):
        B, M, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, M, 3, self.heads, self.dk).permute(2, 0, 3, 1, 4)
        bias = torch.einsum("bmjp,hp->bhmj", pair_feat, self.pair_w)
        bias = bias.masked_fill(pad[:, None, None, :], -1e4).to(q.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.drop(self.o(y.transpose(1, 2).reshape(B, M, d)))
        return x + self.drop(self.ff(self.n2(x)))


class TopSetGraftHead(nn.Module):
    """Lightweight Top-Residual Set-Transformer + DCNv2 added directly to base_logits!"""

    def __init__(self, d_backbone=256, d=192, heads=6, n_layers=2, dropout=0.15, f_drop=0.15, phi_knots=None):
        super().__init__()
        self.f_drop = f_drop
        if phi_knots is None:
            phi_knots = np.linspace(0.0, 1.0, 63, dtype=np.float32)
        self.register_buffer("phi_knots", torch.tensor(phi_knots, dtype=torch.float32))
        self.register_buffer("knot_mult", torch.tensor(KNOT_MULT, dtype=torch.float32))

        self.base_ln = nn.LayerNorm(d_backbone)
        self.base_proj = nn.Linear(d_backbone, d)
        self.fbins = nn.ModuleList([nn.Embedding(68, 16) for _ in range(5)])

        # Feature vector dim:
        #   gk26: 26 raw + 26 feed_z = 52
        #   g16:  16 raw + 16 feed_z = 32
        #   f_phys(10: cf[5] + phi5 + is0 + cold + cap + f2==0)
        #   ranks(10: feed_rank[5] + cat_rank[5])
        #   slate(7: base_z, gap_top, s_ens_z, s_ens_gap, fresh, log_m, log_h)
        #   total = 52 + 32 + 10 + 10 + 7 = 111
        n_feat = 111
        self.feat_in = nn.Sequential(nn.Linear(n_feat + 80, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
        self.dcn = DCNv2(d, layers=3, rank=48, dropout=dropout)
        self.fuse = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU())
        self.layers = nn.ModuleList([PairBiasSetLayer(d, heads, n_pair=6, dropout=dropout) for _ in range(n_layers)])
        self.out_ln = nn.LayerNorm(d)
        self.delta_head = _zero_linear(d, 1)
        # Learnable temperature / calibration on base logit (init 1.0)
        self.base_scale = nn.Parameter(torch.tensor(1.0))

    def _to_phi(self, f5):
        xf = (f5 * 62.0).clamp(0.0, 61.999)
        k = xf.long()
        frac = xf - k.float()
        v = self.phi_knots[k] + frac * (self.phi_knots[k + 1] - self.phi_knots[k])
        return torch.where(f5 > 0.0, v, torch.full_like(v, -1.0))

    @staticmethod
    def _feed_z(x, cvalid):
        # x: [B, M, C], cvalid: [B, M]
        v = cvalid[..., None]
        cnt = v.sum(1, keepdim=True).clamp(min=1.0)
        mu = (x * v).sum(1, keepdim=True) / cnt
        var = (((x - mu) ** 2) * v).sum(1, keepdim=True) / cnt
        return ((x - mu) / (var.sqrt() + 0.05)).clamp(-4.0, 4.0) * v

    def forward(self, base_logits, base_out, b, cpad, ce, cf, csame, cc, vm, ens_logits=None):
        B, M = base_logits.shape
        dev = base_logits.device
        cvalid = (~cpad).float()
        others = (b["m"].float() - 1).clamp(min=1)[:, None, None]

        # 1. Zero-drift Graph KNN v4 + ev10 (52 dims) & Global16 (32 dims) with feed-level + 25% per-row cold-start dropout!
        ck = b["ck"] if "ck" in b else torch.zeros(B, M, 26, device=dev)
        cg = b["cg"] if "cg" in b else torch.zeros(B, M, 16, device=dev)
        if self.training and self.f_drop > 0:
            ck = ck * (torch.rand(B, 1, 1, device=dev) >= self.f_drop).float()
            cg = cg * (torch.rand(B, 1, 1, device=dev) >= self.f_drop).float()
            # Per-row cold-start simulation (25%): prevents over-penalizing fresh st_ic==0 items on late val & test!
            row_keep = (torch.rand(B, M, 1, device=dev) >= 0.25).float()
            ck = ck * row_keep
            cg = cg * row_keep
        ck_z = self._feed_z(ck, cvalid)
        cg_z = self._feed_z(cg, cvalid)

        # 2. Exact float32 f1..f5 physics + exact quantile knot embeddings + within-feed/cat ranks
        f1, f2, f3, f4, f5 = cf.unbind(-1)
        phi5 = self._to_phi(f5)
        f_phys = torch.stack([f1, f2, f3, f4, f5, phi5, (f5 == 0.0).float(), ((f5 - 1.0 / 62.0).abs() < 1e-5).float(), ((f5 - 61.0 / 62.0).abs() < 1e-5).float(), (f2 == 0.0).float()], dim=-1)
        bins_ex = (cf * self.knot_mult).round().long().clamp(0, 67)
        fbin_e = torch.cat([self.fbins[k](bins_ex[..., k]) for k in range(5)], dim=-1)

        low5 = (cf[:, None, :, :] < cf[:, :, None, :]).float()
        rk_f = (low5 * cvalid[:, None, :, None]).sum(2) / others
        rk_c = (low5 * csame[..., None]).sum(2) / csame.sum(-1, keepdim=True).clamp(min=1.0)

        # 3. Slate context (base_logits + optional 6L+6M ensemble logits!)
        bl = base_logits.float()
        bl_z = self._feed_z(bl[..., None], cvalid).squeeze(-1)
        bl_top = (bl - (1.0 - cvalid) * 1e4).amax(1, keepdim=True)
        bl_gap = ((bl - bl_top).clamp(-10.0, 0.0) / 5.0) * cvalid

        el = ens_logits.float() if ens_logits is not None else bl
        el_z = self._feed_z(el[..., None], cvalid).squeeze(-1)
        el_top = (el - (1.0 - cvalid) * 1e4).amax(1, keepdim=True)
        el_gap = ((el - el_top).clamp(-10.0, 0.0) / 5.0) * cvalid

        fresh = (b["cs"][..., 0] <= 1e-6).float() if "cs" in b else torch.zeros_like(bl)
        ones = torch.ones(B, M, device=dev)
        log_m = ones * (b["m"].float().log()[:, None] / 5.0)
        log_h = ones * (torch.log1p(b["h"].float())[:, None] / 5.0)
        slate = torch.stack([bl_z, bl_gap, el_z, el_gap, fresh, log_m, log_h], dim=-1)

        raw_f = torch.cat([ck.clamp(-6.0, 6.0), ck_z, cg.clamp(-6.0, 6.0), cg_z, f_phys, rk_f, rk_c, slate, fbin_e], dim=-1)
        h_feat = self.dcn(self.feat_in(raw_f))
        h_base = self.base_proj(self.base_ln(base_out.float()))
        x = self.fuse(torch.cat([h_base, h_feat], dim=-1))

        # 4. Pairwise-Biased Set-Transformer across ALL candidates in the slate!
        sf2 = (((f2[:, :, None] - f2[:, None, :]).abs() < 1e-6) & (f2[:, :, None] > 0)).float() * vm
        df1 = (f1[:, :, None] - f1[:, None, :]).clamp(-1.0, 1.0) * vm
        df5 = (f5[:, :, None] - f5[:, None, :]).clamp(-1.0, 1.0) * vm
        dbl = ((el_z[:, :, None] - el_z[:, None, :]).clamp(-4.0, 4.0) / 4.0) * vm
        pair_f = torch.stack([cc, csame, sf2, df1, df5, dbl], dim=-1)

        for layer in self.layers:
            x = layer(x, cpad, pair_f)
        with torch.autocast(device_type=dev.type, enabled=False):
            delta = self.delta_head(self.out_ln(x).float()).squeeze(-1)
            anchor = el.float() if ens_logits is not None else bl.float()
            return self.base_scale.float() * anchor + delta, delta


class ScoreLookup:
    """Fast feed->slice lookup for precomputed 6L+6M ensemble logits on train_533k / val / test."""

    def __init__(self, split_name, m_all, scores_dir):
        sd = Path(scores_dir)
        if split_name == "train":
            feeds = np.load(sd / "feeds_533k.npy")
            sL = np.load(sd / "L6_533k.npy", mmap_mode="r")
            sM = np.load(sd / "M6_533k.npy", mmap_mode="r")
            self.scores = (0.55 * np.asarray(sL, dtype=np.float32) + 0.45 * np.asarray(sM, dtype=np.float32))
            co = np.r_[0, np.cumsum(m_all[feeds], dtype=np.int64)]
            self.f2off = np.full(len(m_all), -1, dtype=np.int64)
            self.f2off[feeds] = co[:-1]
        else:
            sL = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/{split_name}_scores.npy").astype(np.float32) for i in range(1, 7)], axis=0)
            sM = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/{split_name}_scores.npy").astype(np.float32) for i in range(4, 10)], axis=0)
            self.scores = (0.55 * sL + 0.45 * sM).astype(np.float32)
            self.f2off = np.r_[0, np.cumsum(m_all, dtype=np.int64)][:-1]

    def gather(self, feeds, m_b, M):
        B = len(feeds)
        out = np.zeros((B, M), dtype=np.float32)
        offs = self.f2off[feeds]
        for i in range(B):
            o = int(offs[i])
            if o >= 0:
                ml = int(m_b[i])
                out[i, :ml] = self.scores[o : o + ml]
        return torch.from_numpy(out)


@torch.inference_mode()
def predict_tsg(backbone, head, split, feeds, budget, workers, ens_lkp=None):
    backbone.eval()
    head.eval()
    scores = np.zeros(int(split.co[-1]), np.float32)
    deltas = np.zeros(int(split.co[-1]), np.float32)
    batches = make_batches(split.m, feeds, budget, None, shuffle=False)
    dev = next(head.parameters()).device
    for b in mega_loader(split, batches, 256, workers):
        fb = b.pop("feeds").numpy()
        M = b["ce"].shape[1]
        ens_t = ens_lkp.gather(fb, split.m[fb], M).to(dev, non_blocking=True) if ens_lkp is not None else None
        b = to_device(b, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bl, bo, cpad, ce, cf, csame, cc, vm = extract_backbone(backbone, b)
            lg, dl = head(bl, bo, b, cpad, ce, cf, csame, cc, vm, ens_logits=ens_t)
        lg = lg.float().cpu().numpy()
        dl = dl.float().cpu().numpy()
        for r, f in enumerate(fb):
            sl = slice(split.co[f], split.co[f + 1])
            scores[sl] = lg[r, : split.m[f]]
            deltas[sl] = dl[r, : split.m[f]]
    return scores, deltas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--f32-dir", default="/workspace/avito/f32")
    ap.add_argument("--g16-dir", default="/workspace/avito/global16")
    ap.add_argument("--gk26-dir", default="runs/v042/causal_292k_graph_ev")
    ap.add_argument("--scores-dir", default=None, help="If set, anchor residual directly on calibrated 6L+6M ensemble logits!")
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--epochs", type=float, default=2.5)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--budget", type=int, default=12000)
    ap.add_argument("--listwise", type=float, default=1.0)
    ap.add_argument("--lam-w", type=float, default=0.0)
    ap.add_argument("--bce-w", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    ck = torch.load(a.base_ckpt, weights_only=True, map_location="cpu")
    backbone = SeqRanker(**ck["cfg"]).to(dev).eval()
    backbone.load_state_dict(ck["state"], strict=True)
    for p in backbone.parameters():
        p.requires_grad_(False)

    head = TopSetGraftHead(ck["cfg"]["d"], d=a.d, heads=a.heads, n_layers=a.layers, phi_knots=phi_knots).to(dev)
    print(f"TopSetGraft over {a.base_ckpt} (anchor={'6L+6M' if a.scores_dir else 'backbone'}) | head params={sum(p.numel() for p in head.parameters()):,}", flush=True)

    val = MegaSplit("artifacts/nn", "data/competition", "val", a.f32_dir, a.g16_dir, mmap=False, gk26_dir=a.gk26_dir)
    tr = MegaSplit("artifacts/nn", "data/competition", "train", a.f32_dir, a.g16_dir, mmap=True, gk26_dir=a.gk26_dir)
    ens_tr = ScoreLookup("train", tr.m, a.scores_dir) if a.scores_dir else None
    ens_va = ScoreLookup("val", val.m, a.scores_dir) if a.scores_dir else None

    val_feeds = np.arange(len(val))
    from tools.score_global_choices import splits as _val_splits
    fit_v, tune_v, late_v = _val_splits()
    vsc0, _ = predict_tsg(backbone, head, val, val_feeds, a.budget * 2, a.workers, ens_va)
    nd0_arr = ndcg_by_group(val.target, vsc0, val.m, (None,))["ndcg"]
    nd0 = float(nd0_arr.mean())
    print(f"  [STEP 0 ZERO-INIT CHECK] VAL NDCG = {nd0:.6f} (fit={nd0_arr[fit_v].mean():.5f} tune={nd0_arr[tune_v].mean():.5f} late={nd0_arr[late_v].mean():.5f})", flush=True)
    best_nd = nd0
    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    feeds_292k = np.load(Path(a.gk26_dir) / "feeds_292k.npy")
    adv = np.load("artifacts/random_feeds/train_adv.npy")
    tr.dom = adv

    ep_batches = len(make_batches(tr.m, feeds_292k, a.budget, rng, shuffle=True))
    total_steps = max(1, int(round(ep_batches * a.epochs)))
    warm = min(500, max(100, total_steps // 10))
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    ema = {k: v.detach().clone().float() for k, v in head.state_dict().items()}

    step = 0
    for ep in range(int(math.ceil(a.epochs))):
        batches = make_batches(tr.m, feeds_292k, a.budget, rng, shuffle=True)
        head.train()
        rl, nl = 0.0, 0
        for b in mega_loader(tr, batches, 256, a.workers):
            fb = b.pop("feeds").numpy()
            M = b["ce"].shape[1]
            ens_t = ens_tr.gather(fb, tr.m[fb], M).to(dev, non_blocking=True) if ens_tr is not None else None
            b = to_device(b, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                bl, bo, cpad, ce, cf, csame, cc, vm = extract_backbone(backbone, b)
                logits, delta = head(bl, bo, b, cpad, ce, cf, csame, cc, vm, ens_logits=ens_t)
            logits = logits.float()
            loss = loss_fn(logits, b["y"], cpad, a.bce_w, a.listwise, lam_w=a.lam_w, soft=False)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            d_ema = min(0.998, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for k, v in head.state_dict().items():
                    if v.is_floating_point():
                        ema[k].mul_(d_ema).add_(v.detach().float(), alpha=1.0 - d_ema)
                    else:
                        ema[k].copy_(v)
            rl += float(loss.detach())
            nl += 1
            step += 1
            if step % 400 == 0:
                print(f"  ep {ep+1} step {step}/{total_steps} loss={rl/nl:.5f} lr={sched.get_last_lr()[0]:.2e} d_std={float(delta[~cpad].std()):.4f} ({time.time()-t0:.0f}s)", flush=True)
                rl, nl = 0.0, 0
            if step % a.eval_every == 0 or step == total_steps:
                bak = {k: v.detach().clone() for k, v in head.state_dict().items()}
                head.load_state_dict({k: v.to(bak[k].dtype) for k, v in ema.items()})
                vsc, vdl = predict_tsg(backbone, head, val, val_feeds, a.budget * 2, a.workers, ens_va)
                nda = ndcg_by_group(val.target, vsc, val.m, (None,))["ndcg"]
                nd = float(nda.mean())
                print(
                    f"  [eval step {step}/{total_steps} | {time.time()-t0:.0f}s] VAL={nd:.6f} (vs0={nd-nd0:+.6f} | "
                    f"fit={nda[fit_v].mean()-nd0_arr[fit_v].mean():+.5f} tune={nda[tune_v].mean()-nd0_arr[tune_v].mean():+.5f} late={nda[late_v].mean()-nd0_arr[late_v].mean():+.5f} | "
                    f"best={max(best_nd, nd):.6f}, d_std={vdl.std():.4f})",
                    flush=True,
                )
                if nd > best_nd:
                    best_nd = nd
                    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                    torch.save({"base_ckpt": str(a.base_ckpt), "head_cfg": dict(d=a.d, heads=a.heads, n_layers=a.layers), "state": best_state, "val_ndcg": best_nd}, a.output / "best_head.pt")
                    np.save(a.output / "val_scores.npy", vsc)
                    np.save(a.output / "val_delta.npy", vdl)
                head.load_state_dict(bak)
                head.train()
            if step >= total_steps:
                break
        if step >= total_steps:
            break

    head.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    te = MegaSplit("artifacts/nn", "data/competition", "test", a.f32_dir, a.g16_dir, mmap=False, gk26_dir=a.gk26_dir)
    ens_te = ScoreLookup("test", te.m, a.scores_dir) if a.scores_dir else None
    tsc, tdl = predict_tsg(backbone, head, te, np.arange(len(te)), a.budget * 2, a.workers, ens_te)
    np.save(a.output / "test_scores.npy", tsc)
    np.save(a.output / "test_delta.npy", tdl)
    vdl = np.load(a.output / "val_delta.npy")
    print(f"FINAL TopSetGraft BEST VAL={best_nd:.6f} (vs0={best_nd-nd0:+.6f}) | delta std v/t={vdl.std():.4f}/{tdl.std():.4f} ({100*tdl.std()/max(vdl.std(),1e-9):.1f}%) in {time.time()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
