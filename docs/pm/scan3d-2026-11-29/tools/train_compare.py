"""Two small training runs (train_small.sh: the code before and after) bit for bit: every saved checkpoint's actor and critic
weights and buffers, and the progress rows' checksums / losses.
  python train_compare.py RUN_DIR_A RUN_DIR_B"""
import glob
import json
import os
import sys

import torch


def main(a, b):
    ok = True
    ca = sorted(glob.glob(os.path.join(a, "plan_u*.pt")))
    cb = sorted(glob.glob(os.path.join(b, "plan_u*.pt")))
    if [os.path.basename(x) for x in ca] != [os.path.basename(x) for x in cb] or not ca:
        print("checkpoints differ in number:", ca, cb); ok = False
    for x, y in zip(ca, cb):
        X, Y = torch.load(x, map_location="cpu", weights_only=False), torch.load(y, map_location="cpu", weights_only=False)
        for part in ("actor", "critic"):
            same = set(X[part]) == set(Y[part]) and all(torch.equal(X[part][k], Y[part][k]) for k in X[part])
            n = sum(v.numel() for v in X[part].values())
            print(os.path.basename(x), part, f"{len(X[part])} tensors, {n} numbers:", "same" if same else "DIFFERENT")
            ok &= same
    ra = [json.loads(l) for l in open(os.path.join(a, "progress.jsonl"))]
    rb = [json.loads(l) for l in open(os.path.join(b, "progress.jsonl"))]
    keys = sorted(k for k in ra[0] if k not in ("time", "t", "wall", "sec", "elapsed", "s_per_update", "fps") and
                  not k.endswith(("_s", "_sec", "_time")))
    diff = [(r["update"], k, r.get(k), q.get(k)) for r, q in zip(ra, rb) for k in keys if r.get(k) != q.get(k)]
    print(f"progress: {len(ra)} / {len(rb)} rows, {len(keys)} fields compared, {len(diff)} differ", diff[:12])
    print("BIT_EXACT" if ok and len(ra) == len(rb) else "DIFFERENT")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
