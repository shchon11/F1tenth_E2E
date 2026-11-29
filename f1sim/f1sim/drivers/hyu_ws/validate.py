"""Real car vs simulator for HYU_WS on IFAC 2026, measured the same way on both.

Real: the competition bags (`bag.BAGS`), where HYU_WS itself drove. Per lap (the stack's own lap log): lap time,
speed (`/odom` twist = wheel speed) per sector of the head_to_head sector file (sectors by waypoint index of the
race-day line), the Frenet offset the stack itself measured (`/car_state/frenet/odom` d, MCL-based) and the state
machine's state fractions.
Simulator: the same quantities from a `HyuWsEgoDriver` trace (`record=True`): lap times from the stack's own lap
counter crossings, speed = the car's wheel speed (VESC odometry), d = the stack's own Frenet d (on its MCL stand-in
pose), and in addition the TRUE offset of the car from the line.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from . import common as C


def sector_bounds_s(w: C.Wpnts, sector_params: dict) -> List[tuple]:
    init = sector_params["Initial"]
    out = []
    n = len(w)
    for k in range(int(init["n_sectors"])):
        sec = init[f"Sector{k}"]
        a, b = int(sec["start"]), int(sec["end"])
        b = n - 1 if b < 0 else min(b, n - 1)
        out.append((float(w.s_m[a]), float(w.s_m[b]) + 0.1))
    return out


def sector_means(s: np.ndarray, v: np.ndarray, bounds: List[tuple]) -> np.ndarray:
    m = np.full(len(bounds), np.nan)
    for k, (a, b) in enumerate(bounds):
        sel = (s >= a) & (s < b)
        if sel.sum() >= 2:
            m[k] = float(np.mean(v[sel]))
    return m


def real_laps(path: str, line: C.Wpnts, sector_params: dict) -> List[dict]:
    from . import bag as HB
    bag = HB.open_bag(path)
    d = bag.read(["/odom", "/car_state/frenet/odom"])
    od, fr = d["/odom"], d["/car_state/frenet/odom"]          # t, stamp, x, y, yaw, vx, vy, wz
    laps = HB.lap_log(bag)
    states = HB.read_states(bag)
    ts = np.array([t for t, _ in states]); ss = np.array([s for _, s in states])
    bounds = sector_bounds_s(line, sector_params)
    out = []
    ends = [t for t, _, _ in laps]
    for k in range(1, len(laps)):
        t0, t1 = ends[k - 1], ends[k]
        lap, lt = laps[k][1], laps[k][2]
        mo = (od[:, 0] >= t0) & (od[:, 0] < t1)
        mf = (fr[:, 0] >= t0) & (fr[:, 0] < t1)
        s_at_od = np.interp(od[mo, 0], fr[mf, 0], fr[mf, 2]) if mf.sum() > 2 else np.zeros(mo.sum())
        dd = np.abs(fr[mf, 3])
        msel = (ts >= t0) & (ts < t1)
        u, c = np.unique(ss[msel], return_counts=True)
        out.append({"lap": lap, "time": lt, "v_mean": float(od[mo, 5].mean()), "v_max": float(od[mo, 5].max()),
                    "v_min": float(od[mo, 5].min()), "d_mean": float(dd.mean()), "d_p95": float(np.percentile(dd, 95)),
                    "d_max": float(dd.max()), "sector_v": sector_means(s_at_od, od[mo, 5], bounds).tolist(),
                    "states": {a: round(float(b) / max(msel.sum(), 1), 3) for a, b in zip(u, c)}})
    return out


def bag_boxes(path: str, min_obs: int = 100, t_max: float = float("inf"), gap_s: float = 40.0) -> List[dict]:
    """the static boxes of a race bag: is_static tracks of `/perception/obstacles` grouped by |ds| < 0.7 m and
    |dd| < 0.5 m (the Jetson-side analysis' rule, race_bags/REPORT.md 1), kept with >= `min_obs` observations; per box
    the median s / d, the first and last time it was published while visible [s, bag time]"""
    from . import bag as HB
    bag = HB.open_bag(path)
    L = float(HB.distinct_waypoint_sets(bag, "/global_waypoints")[0][1].s_m[-1]) + 0.1
    cl: List[dict] = []
    for t, _st, lst in HB.read_series(bag, "/perception/obstacles", HB.dec_obstacle_array):
        for o in lst:
            if not o.is_static:
                continue
            for c in cl:
                ds = (o.s_center - c["s0"] + L / 2) % L - L / 2
                if abs(ds) < 0.7 and abs(o.d_center - c["d0"]) < 0.5:
                    c["S"].append(o.s_center); c["D"].append(o.d_center)
                    if o.is_visible and t <= t_max:
                        c["T"].append(t)
                    break
            else:
                cl.append({"s0": o.s_center, "d0": o.d_center, "S": [o.s_center], "D": [o.d_center],
                           "T": [t] if (o.is_visible and t <= t_max) else []})
    out = []
    for c in cl:
        if len(c["T"]) < min_obs:
            continue                    # kept by the tracker while hidden, seldom seen: not a box that stood there
        T = np.sort(np.asarray(c["T"]))
        # the longest run of sightings without a gap over `gap_s` (it is seen only while the car passes it, once a
        # lap; a box seen again much later -- the car standing next to it after the run -- is not the same placement)
        cut = np.nonzero(np.diff(T) > gap_s)[0]
        runs = np.split(T, cut + 1)
        r = max(runs, key=len)
        out.append({"s": float(np.median(c["S"])), "d": float(np.median(c["D"])), "n": len(c["S"]),
                    "n_visible": len(T), "t_first": float(r[0]), "t_last": float(r[-1])})
    return sorted(out, key=lambda b: b["s"])


def first_crossing(path: str) -> float:
    """bag time of the first wrap of the stack's own Frenet s (the first start-line crossing)"""
    from . import bag as HB
    bag = HB.open_bag(path)
    fr = bag.read(["/car_state/frenet/odom"])["/car_state/frenet/odom"]
    s = fr[:, 2]
    j = np.nonzero(np.diff(s) < -10.0)[0]
    return float(fr[j[0] + 1, 0]) if j.size else float("nan")


def sim_laps(trace: List[dict], line: C.Wpnts, sector_params: dict, true_xy_line=None) -> List[dict]:
    """trace rows of one car (`HyuWsEgoDriver.trace`, one row per cycle); lap boundaries = where the stack's lap
    counter steps up"""
    if not trace:
        return []
    t = np.array([r["t"] for r in trace]); lap = np.array([r["lap"] if r["lap"] is not None else -1 for r in trace])
    v = np.array([r["v"] for r in trace]); s = np.array([r["s"] for r in trace]); d = np.abs(np.array([r["d"] for r in trace]))
    st = np.array([str(r["state"]) for r in trace])
    bounds = sector_bounds_s(line, sector_params)
    fc = C.FrenetConverter(line)
    true_d = None
    if "x" in trace[0]:
        lr = 0.17145
        xs = np.array([r["x"] for r in trace]); ys = np.array([r["y"] for r in trace]); yaw = np.array([r["yaw"] for r in trace])
        xr, yr = xs - lr * np.cos(yaw), ys - lr * np.sin(yaw)
        true_d = np.array([abs(fc.frenet(a, b).d) for a, b in zip(xr, yr)])
    out = []
    steps = np.nonzero(np.diff(lap) > 0)[0] + 1
    for a, b in zip(steps[:-1], steps[1:]):
        sel = slice(a, b)
        u, c = np.unique(st[sel], return_counts=True)
        row = {"lap": int(lap[a]), "time": float(t[b] - t[a]), "v_mean": float(v[sel].mean()), "v_max": float(v[sel].max()),
               "v_min": float(v[sel].min()), "d_mean": float(d[sel].mean()), "d_p95": float(np.percentile(d[sel], 95)),
               "d_max": float(d[sel].max()), "sector_v": sector_means(s[sel], v[sel], bounds).tolist(),
               "states": {x: round(float(y) / (b - a), 3) for x, y in zip(u, c)}}
        if true_d is not None:
            row.update(true_d_mean=float(true_d[sel].mean()), true_d_p95=float(np.percentile(true_d[sel], 95)),
                       true_d_max=float(true_d[sel].max()))
        out.append(row)
    return out
