"""(2026-12-01, recipe p3_a "explore") how far the training's exploration noise moves the car off the noise-free line, and whether
the same box gets the same-side push lap after lap -- from plan_rl --dump-rollout records (F1SIM_DUMP_BOXES=1) of one
checkpoint driven with each noise (no update is made).
1. Lateral reach (the dodge-signal audit's measure, clone_lab.py CL_MODE=explore / analyze_e5.py): every car's place after the
   first 2 s of its episode, its distance to the nearest point of the noise-free arm's path (every car of that arm after its
   first 2 s, the same track) -- quantiles p50 / p90 / p95 / p99. The noise-free arm is the same checkpoint with
   F1SIM_DUMP_NOISE=none on the same world.
2. Same-box consistency: a pass = a run of decisions with one box slot live and 0 < along-track distance <= APPR_M ahead
   (approaching it); its push = the mean first-step steering noise over the run (u - mean, pre-tanh, the action the policy
   took minus its mean); consecutive passes of the same box by the same car in one episode -- the share with the same sign
   (white noise: ~50 %).
usage: python gsde_reach.py [--skip N] <noise-free dump dir> <name>=<dump dir> [<name>=<dump dir> ...]
  --skip N: leave out each dump's first N rollouts (a gSDE run from a checkpoint without it sets sigma over its first)"""
import glob
import os
import sys

import numpy as np

SKIP_S, DT, APPR_M = 2.0, 0.1, 4.0


def load(d, skip=0):
    """the dump's rollouts end to end (the first `skip` left out): dict of (T, B, ...) arrays"""
    fs = sorted(glob.glob(os.path.join(d, "u*.npz")), key=lambda f: int(os.path.basename(f)[1:-4]))[skip:]
    assert fs, f"no u*.npz in {d}"
    zs = [np.load(f) for f in fs]
    keys = [k for k in zs[0].files if zs[0][k].ndim >= 2 and zs[0][k].shape[0] == zs[0]["pose"].shape[0]]
    return {k: np.concatenate([z[k] for z in zs], 0) for k in keys}


def since_start(rs):
    """(T, B) decisions since the episode began (a restart in decision t: t + 1 is decision 0 of the next)"""
    T, B = rs.shape
    out = np.zeros((T, B), int)
    cur = np.zeros(B, int)
    for t in range(T):
        out[t] = cur
        cur = np.where(rs[t] > 0, 0, cur + 1)
    return out


def nearest(P, Q):
    out = np.empty(len(P))
    for i in range(0, len(P), 2048):
        p = P[i:i + 2048]
        out[i:i + 2048] = np.sqrt(((p[:, None, :] - Q[None, :, :]) ** 2).sum(-1).min(1))
    return out


def reach(ref, arm):
    k0 = int(SKIP_S / DT)
    rq, aq = since_start(ref["restarted"]), since_start(arm["restarted"])
    out = []
    for tid in np.unique(arm["pose"][..., 4]):
        mref = (rq >= k0) & (ref["pose"][..., 4] == tid)
        marm = (aq >= k0) & (arm["pose"][..., 4] == tid)
        if not mref.any() or not marm.any():
            continue
        Q = ref["pose"][..., :2][mref][::2]
        out.append(nearest(arm["pose"][..., :2][marm], Q))
    d = np.concatenate(out)
    return {q: float(np.quantile(d, q)) for q in (0.5, 0.9, 0.95, 0.99)}, len(d)


def consistency(arm):
    if "box_ds" not in arm:
        return None
    ds, live = arm["box_ds"].astype(float), arm["box_live"].astype(bool)
    eps = arm["u"][..., 0].astype(float) - arm["mean"][..., 0].astype(float)      # first-step steering noise (pre-tanh)
    rs = arm["restarted"] > 0
    T, B, C = ds.shape
    same = n = 0
    mags = []
    for b in range(B):
        for c in range(C):
            app = live[:, b, c] & (ds[:, b, c] > 0) & (ds[:, b, c] <= APPR_M)
            ep = np.concatenate([[0], np.cumsum(rs[:-1, b])])                    # the episode each decision is in
            runs, t = [], 0
            while t < T:
                if app[t]:
                    t1 = t
                    while t1 < T and app[t1] and ep[t1] == ep[t]:
                        t1 += 1
                    if t1 - t >= 3:
                        runs.append((ep[t], float(eps[t:t1, b].mean())))
                    t = t1
                else:
                    t += 1
            for (e0, m0), (e1, m1) in zip(runs[:-1], runs[1:]):
                if e0 == e1:
                    n += 1
                    same += int(np.sign(m0) == np.sign(m1))
            mags += [abs(m) for _, m in runs]
    return {"pairs": n, "same_side": same / n if n else float("nan"), "push_mean_abs": float(np.mean(mags)) if mags else float("nan")}


if __name__ == "__main__":
    argv = sys.argv[1:]
    skip = 0
    if argv[:1] == ["--skip"]:
        skip, argv = int(argv[1]), argv[2:]
    if len(argv) < 2:
        sys.exit(__doc__)
    ref = load(argv[0], skip)
    for spec in argv[1:]:
        name, d = spec.split("=", 1)
        arm = load(d, skip)
        q, n = reach(ref, arm)
        c = consistency(arm)
        std = arm["std"][..., 0].astype(float)
        print(f"{name}: lateral distance to the noise-free path ({n} places after {SKIP_S:g} s) p50 {q[0.5]:.3f} p90 {q[0.9]:.3f} "
              f"p95 {q[0.95]:.3f} p99 {q[0.99]:.3f} m | steering std mean {std.mean():.3f}"
              + (f" | same box, consecutive passes: same-side push {c['same_side'] * 100:.1f} % of {c['pairs']} pairs (mean |push| "
                 f"{c['push_mean_abs']:.3f})" if c else ""), flush=True)
