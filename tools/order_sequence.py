"""Full-slate training on three cohorts matched by original slate length and time period."""

import argparse

import numpy as np
import torch

from tools.order_fingerprint import OUT
from tools.refit_order_head import NAMES
from tools.semantic_sequence import full_slate_train, predict

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "val", "test"])
    p.add_argument("--arm", choices=NAMES, required=True)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    dest = OUT / args.arm
    dest.mkdir(parents=True, exist_ok=True)
    if args.stage == "fit":
        full_slate_train("full_list", np.load(OUT / f"feeds_{args.arm}.npy"), dest)
    else:
        predict(args.stage, "full_list", dest)
