"""Val NDCG of a checkpoint with parts of the input removed."""
import sys, numpy as np, torch
from avito.seqrank import *
ck = torch.load(sys.argv[1], weights_only=True); dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"
model = SeqRanker(**ck["cfg"]); model.load_state_dict(ck["state"]); model.to(dev).eval()
val = Split("artifacts/nn", "data/competition", "val"); feeds = np.arange(len(val))
def cut(n):
    def f(b):
        b["h"] = b["h"].clamp(max=n); return b
    return f
def zero(k):
    def f(b):
        b[k] = torch.zeros_like(b[k]); return b
    return f
def only_type(keep):
    def f(b):  # drop events of other types by marking them as missing-embedding zero vectors
        m = ~torch.isin(b["htype"], torch.tensor(keep, device=b["htype"].device))
        b["he"] = b["he"] * (~m)[..., None]; b["hmiss"] = torch.maximum(b["hmiss"], m.float()); return b
    return f
mods = {"full": lambda b: b, "no_history": cut(0), "hist8": cut(8), "hist32": cut(32), "hist100": cut(100), "no_user": zero("user"),
        "no_f": zero("cf"), "no_cat": zero("ccat"), "no_item_emb": zero("ce"), "no_hist_type": zero("htype"), "no_hist_src": zero("hsrc")}
batches = make_batches(val.m, feeds, 12000, None, shuffle=False)
with torch.inference_mode():
    for name, mod in mods.items():
        scores = np.zeros(int(val.co[-1]), np.float32)
        for b in loader(val, batches, 256, 4):
            fb = b.pop("feeds").numpy()
            lg = run_model(model, mod(to_device(b, torch.device(dev)))).float().cpu().numpy()
            for r, f in enumerate(fb):
                scores[val.co[f]:val.co[f + 1]] = lg[r, :val.m[f]]
        print(name, round(evaluate(val, scores, feeds), 5), flush=True)
