"""Real car vs simulator, lap by lap, measured the same way (drivers/hyu_ws/validate.py).

  python compare.py OUT.json SCENE.npz[:label] ... [--real BAGNAME ...]
Per lap: time (the stack's own lap counter: global_trajectory_publisher on both sides), speed stage (1 / 2 / 3 =
laps 1 / 2-6 / 7+), wheel speed mean / max, the stack's Frenet |d| (MCL-based on both sides), the true |d| (simulator
only), state fractions, avoidance width (max distance of the local path from the line per STATIC_AVOIDANCE episode),
and the mean wheel speed in each head_to_head sector.
"""
import json
import sys

import numpy as np

from f1sim.drivers.hyu_ws import common as C, course as CO, validate as V, bag as HB

STATES = ["GB_TRACK", "TRAILING", "STATIC_AVOIDANCE", "REACTIVE_RECOVERY"]


def stage_of(lap):
    return 1 if lap < 2 else (2 if lap < 7 else 3)


def sim_scene(path):
    z = np.load(path)
    rec = z["rec"]; c = {k: i for i, k in enumerate(list(z["cols"]))}
    args = json.loads(str(z["args"]))
    line, sp, _ = CO.line_for(args["course"], args.get("line", "race_day"))
    bounds = V.sector_bounds_s(line, sp)
    fc = C.FrenetConverter(line)
    t, lap = rec[:, c["t"]], rec[:, c["lap"]].astype(int)
    lr = 0.17145
    xr = rec[:, c["x"]] - lr * np.cos(rec[:, c["yaw"]]); yr = rec[:, c["y"]] - lr * np.sin(rec[:, c["yaw"]])
    true_d = np.array([abs(fc.frenet(a, b).d) for a, b in zip(xr, yr)])
    vw = rec[:, c["v_wheel"]]
    s, d = rec[:, c["s"]], np.abs(rec[:, c["d"]])
    st = rec[:, c["state"]].astype(int)
    dev = rec[:, c["local_dev"]]
    hard = rec[:, c["hard_wall"]] + rec[:, c["hard_prop"]]
    soft = rec[:, c["on_wall"]] + rec[:, c["on_prop"]]
    ch = np.nonzero(np.diff(lap) > 0)[0] + 1
    laps = []
    for a, b in zip(ch[:-1], ch[1:]):
        sel = slice(a, b)
        u, n = np.unique(st[sel], return_counts=True)
        laps.append({"lap": int(lap[a]), "stage": stage_of(int(lap[a])), "time": float(t[b] - t[a]),
                     "v_mean": float(vw[sel].mean()), "v_max": float(vw[sel].max()), "v_min": float(vw[sel].min()),
                     "d_mean": float(d[sel].mean()), "d_p95": float(np.percentile(d[sel], 95)), "d_max": float(d[sel].max()),
                     "true_d_mean": float(true_d[sel].mean()), "true_d_p95": float(np.percentile(true_d[sel], 95)),
                     "true_d_max": float(true_d[sel].max()),
                     "states": {STATES[k]: round(float(m) / (b - a), 3) for k, m in zip(u, n) if k >= 0},
                     "contacts": int(soft[sel].sum()), "hard": int(hard[sel].sum()),
                     "boxes_on": bool(float(z["removed_t"]) < 0 or t[a] < float(z["removed_t"])) and bool(json.loads(str(z["boxes"]))),
                     "sector_v": V.sector_means(s[sel], vw[sel], bounds).tolist()})
    eps = episodes(t, st, dev)
    return {"laps": laps, "avoid_episodes": eps, "v_max": float(vw.max()), "v_mean_moving": float(vw[vw > 0.3].mean()),
            "dwell_s": {STATES[k]: float((st == k).sum() * 0.025) for k in range(4)},
            "hard": int(hard.sum()), "contacts": int(soft.sum()), "args": args}


def episodes(t, st, dev):
    out = []
    sa = st == 2
    i = 0
    n = len(st)
    while i < n:
        if sa[i]:
            j = i
            while j < n and sa[j]:
                j += 1
            m = np.nanmax(dev[i:j]) if np.isfinite(dev[i:j]).any() else float("nan")
            out.append({"t": float(t[i]), "dur_s": float(t[j - 1] - t[i]), "max_dist_from_global_m": float(m)})
            i = j
        else:
            i += 1
    return out


def real_bag(name):
    line = C.read_wpnt_csv("allright_global_trajectory_20260827_423pt.csv")
    sp = C.load_ros_params("sector_tuner_head_to_head.yaml")
    laps = V.real_laps(HB.BAGS + "/" + name, line, sp)
    for L in laps:
        L["stage"] = stage_of(L["lap"])
    return {"laps": laps}


def main():
    out = sys.argv[1]
    res = {"sim": {}, "real": {}}
    argv = sys.argv[2:]
    i = 0
    while i < len(argv):
        if argv[i] == "--real":
            res["real"][argv[i + 1]] = real_bag(argv[i + 1]); i += 2; continue
        p, _, lab = argv[i].partition(":")
        res["sim"][lab or p] = sim_scene(p)
        i += 1
    json.dump(res, open(out, "w"), indent=1, default=float)
    for k, v in list(res["sim"].items()) + list(res["real"].items()):
        print(k)
        for L in v["laps"]:
            print(f"  lap {L['lap']:2d} st{L['stage']} {L['time']:6.2f} s v {L['v_mean']:.2f}/{L['v_max']:.2f} |d| {L['d_mean']:.3f}/{L['d_p95']:.3f}"
                  + (f" true {L['true_d_mean']:.3f}/{L['true_d_p95']:.3f} hard {L['hard']} boxes {L['boxes_on']}" if 'true_d_mean' in L else "")
                  + f" {L['states']}")
        if "avoid_episodes" in v:
            m = [e["max_dist_from_global_m"] for e in v["avoid_episodes"] if e["dur_s"] > 0.1 and np.isfinite(e["max_dist_from_global_m"])]
            print(f"  avoidance episodes {len(m)}: median width {np.median(m) if m else float('nan'):.2f} max {max(m) if m else float('nan'):.2f}; dwell {v['dwell_s']}; vmax {v['v_max']:.2f}")


if __name__ == "__main__":
    main()
