"""진단 실행 결과 요약: 차(=세션)마다 벽 접촉·세게 닿음·멈춤(화면 속도 < 0.5)·스핀·최고 랩·접촉 위치(코너).
python analyze.py [이름 ...]   (없으면 runs/ 전부) -> 표 출력 + /data/pm-app-drive-diag-2026-11-29/summary.json
"""
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
os.environ.setdefault("F1SIM_EXTERNAL", "/home/shchon11/F1tenth_E2E/external")
RUNS = "/data/pm-app-drive-diag-2026-11-29/runs"
HARD = 1.0

_TR = {}


def track(grid=False):
    key = "grid" if grid else "smooth"
    if key not in _TR:
        from f1sim import maps
        tr = maps.load("real:korea26_scan+duct" + ("" if grid else "+smooth"))
        cl = np.asarray(tr.centerline, float)
        pts = np.vstack([cl, cl[:1]])
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        L = s[-1]
        n = int(L / 0.05)
        q = np.linspace(0, L, n, endpoint=False)
        xy = np.stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], 1)
        _TR[key] = (tr, xy, q, L)
    return _TR[key]


def cl_s(x, y, grid=False):
    tr, xy, q, L = track(grid)
    p = np.stack([np.asarray(x, float).ravel(), np.asarray(y, float).ravel()], 1)
    out = np.empty(len(p))
    for i0 in range(0, len(p), 4096):
        d = ((p[i0:i0 + 4096, None, :] - xy[None]) ** 2).sum(-1)
        out[i0:i0 + 4096] = q[d.argmin(1)]
    return out


def wall_dist(x, y, grid=False):
    tr = track(grid)[0]
    edt = np.asarray(tr.edt, float)
    res = float(tr.resolution)
    j = np.clip(((np.asarray(x) - tr.origin[0]) / res).astype(int), 0, edt.shape[1] - 1)
    i = np.clip(((np.asarray(y) - tr.origin[1]) / res).astype(int), 0, edt.shape[0] - 1)
    return edt[i, j] * (res if edt.max() > 50 else 1.0)


# corner zones on the centerline s [m] (start: centerline s = 0), from the hard-contact map of the default runs
ZONES = None


def gates_offline(grid=False):
    """the app's timing lines (quali.QualiSession, no boxes), rebuilt with its own functions on the numpy centerline"""
    from f1sim.server.quali import place_gate_s, lane_half_widths, Progress
    tr = track(grid)[0]
    start = place_gate_s(tr, 0.0, [], 2.5, 3.5, 60.0)
    L = Progress(tr.centerline).L
    secs = []
    for k in (1, 2):
        want = (start + L * k / 3) % L
        got = place_gate_s(tr, want, [], 0.0, 0.0, 5.0)
        secs.append(((got if got is not None else want) - start) % L)
    cl = np.asarray(tr.centerline, float); pts = np.vstack([cl, cl[:1]])
    sg = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    out = []
    for srel in [0.0] + secs:
        sv = (start + srel) % L
        j = int(np.searchsorted(sg, sv, side="right") - 1) % len(cl)
        a, b = pts[j], pts[j + 1]
        f = (sv - sg[j]) / max(sg[j + 1] - sg[j], 1e-9)
        c = a + f * (b - a); yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        wl, wr = lane_half_widths(tr, c[0], c[1], yaw)
        out.append({"c": c.tolist(), "t": [math.cos(yaw), math.sin(yaw)], "wl": wl, "wr": wr})
    return out


def events(mask, t, gap=1.0):
    """start indices of runs of True separated by >= gap s"""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    out = [idx[0]]
    for a, b in zip(idx[:-1], idx[1:]):
        if t[b] - t[a] >= gap:
            out.append(b)
    return out


def laps_from_gates(x, y, t, gates):
    """lap times and lap windows (t0, t1) of one car, the app's rule (all sector lines in order, then the start line)"""
    G = [(np.array(g["c"]), np.array(g["t"]), float(g["wl"]), float(g["wr"])) for g in gates]
    n = np.array([-G[0][1][1], G[0][1][0]])
    lap0, sec, wins = None, 0, []
    for k in range(1, len(x)):
        p0, p1 = np.array([x[k - 1], y[k - 1]]), np.array([x[k], y[k]])
        for gk, (c, tt, wl, wr) in enumerate(G):
            d0, d1 = float(np.dot(p0 - c, tt)), float(np.dot(p1 - c, tt))
            if (d0 < 0) == (d1 < 0) or d1 < 0:
                continue
            f = -d0 / (d1 - d0)
            q = p0 + f * (p1 - p0)
            nn = np.array([-tt[1], tt[0]])
            lat = float(np.dot(q - c, nn))
            if not (-wr - 0.15 <= lat <= wl + 0.15):
                continue
            tc = t[k - 1] + f * (t[k] - t[k - 1])
            if gk == 0:
                if lap0 is None:
                    lap0, sec = tc, 0
                elif sec >= len(G) - 1:
                    wins.append((lap0, tc)); lap0, sec = tc, 0
            elif lap0 is not None and gk == sec + 1:
                sec = gk
    return wins


def car_metrics(D, i, gates, grid=False):
    t = D["t"][i]
    vx, vy = D["vx"][i], D["vy"][i]
    sp = np.hypot(vx, vy)
    beta = np.degrees(np.arctan2(vy, np.maximum(np.abs(vx), 0.3)))
    on = D["on_wall"][i] > 0
    sev = D["c_sev"][i]
    hard = on & (sev >= HARD)
    on_idx = np.where(on)[0]
    cx = np.where(D["c_x"][i][on_idx] != 0, D["c_x"][i][on_idx], D["x"][i][on_idx])
    cy = np.where(D["c_y"][i][on_idx] != 0, D["c_y"][i][on_idx], D["y"][i][on_idx])
    # stops as the HUD shows them: body speed vx < 0.5 m/s after >= 2 m/s within the last 2 s, not in the first 3 s
    k2 = int(round(2.0 / (t[1] - t[0])))
    vmax_prev = np.array([vx[max(0, k - k2):k + 1].max() for k in range(len(vx))])
    st_mask = (vx < 0.5) & (vmax_prev > 2.0) & (t > 3.0)
    st_ev = events(st_mask, t)
    stops = []
    for k in st_ev:
        w = slice(k, min(len(t), k + int(0.5 / (t[1] - t[0]))))
        kk = k + int(np.argmin(vx[w]))
        spin = bool((np.abs(beta[max(0, kk - 20):kk + 20]) > 45).any())
        touching = bool((D["c_kind"][i][max(0, kk - 8):kk + 8] > 0).any()) or bool(on[max(0, kk - 12):kk + 4].any())
        stops.append({"t": float(t[kk]), "vx": float(vx[kk]), "speed": float(sp[kk]), "beta": float(beta[kk]), "spin": spin,
                      "touch": touching, "x": float(D["x"][i][kk]), "y": float(D["y"][i][kk])})
    spin_ev = events((np.abs(beta) > 45) & (sp > 1.0), t)
    wins = laps_from_gates(D["x"][i], D["y"][i], t, gates)
    lt = [b - a for a, b in wins]
    clean = [not on[(t >= a) & (t < b)].any() for a, b in wins]
    streak = best = 0
    for c in clean:
        streak = streak + 1 if c else 0
        best = max(best, streak)
    dist = float(np.sum(np.hypot(np.diff(D["x"][i]), np.diff(D["y"][i]))))
    # driving the wrong way round (after a spin) and standing still
    L = track(grid)[3]
    sc = cl_s(D["x"][i][::8], D["y"][i][::8], grid)
    ds = (np.diff(sc) + L / 2) % L - L / 2
    mv = sp[::8][1:] > 1.0
    rev_frac = float(((ds < -0.05) & mv).sum() / max(1, mv.sum()))
    stuck_s = float(((sp < 0.3) & (t > 3)).sum() * (t[1] - t[0]))
    return {"wall": int(on.sum()), "hard": int(hard.sum()), "stops": stops, "n_stop": len(stops),
            "n_stop_spin": sum(s["spin"] for s in stops), "n_stop_touch": sum(s["touch"] for s in stops),
            "n_spin": len(spin_ev), "laps": len(lt), "best": (min(lt) if lt else None), "clean_laps": int(sum(clean)),
            "best_streak": best, "dist_m": dist, "rev_frac": rev_frac, "stuck_s": stuck_s, "contacts_xy": np.stack([cx, cy, sev[on_idx], t[on_idx]], 1).tolist(),
            "spin_xy": [[float(D["x"][i][k]), float(D["y"][i][k]), float(t[k])] for k in spin_ev]}


def run_summary(name):
    D = dict(np.load(os.path.join(RUNS, name + ".npz")))
    J = json.load(open(os.path.join(RUNS, name + ".json")))
    gates = J.get("gates")
    grid = J["args"].get("walls") == "grid"
    if gates is None:
        gates = gates_offline(grid)
    cars = [car_metrics(D, i, gates, grid) for i in range(D["t"].shape[0])]
    T = float(D["t"][0, -1])
    f = lambda k: np.array([c[k] for c in cars], float)
    best = np.array([c["best"] if c["best"] is not None else np.nan for c in cars])
    out = {"name": name, "n": len(cars), "T": T,
           "wall_per_120": float(f("wall").mean() * 120 / T), "hard_per_120": float(f("hard").mean() * 120 / T),
           "contact_free": float((f("wall") == 0).mean()), "stops_per_120": float(f("n_stop").mean() * 120 / T),
           "stops_spin_share": float(f("n_stop_spin").sum() / max(1, f("n_stop").sum())),
           "stops_touch_share": float(f("n_stop_touch").sum() / max(1, f("n_stop").sum())),
           "spins_per_120": float(f("n_spin").mean() * 120 / T),
           "best_lap_med": float(np.nanmedian(best)) if np.isfinite(best).any() else None,
           "best_lap_min": float(np.nanmin(best)) if np.isfinite(best).any() else None,
           "laps_mean": float(f("laps").mean()), "clean_laps_mean": float(f("clean_laps").mean()),
           "best_streak_mean": float(f("best_streak").mean()), "speed_mean": float(f("dist_m").mean() / T),
           "rev_frac": float(f("rev_frac").mean()), "cars_reversed": int((f("rev_frac") > 0.2).sum()), "stuck_s": float(f("stuck_s").mean()),
           "hard_ci": boot(f("hard") * 120 / T), "stop_ci": boot(f("n_stop") * 120 / T)}
    return out, cars


def boot(x, n=2000, seed=0):
    r = np.random.default_rng(seed)
    m = [x[r.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(RUNS, "*.json")))
    allres = {}
    path = "/data/pm-app-drive-diag-2026-11-29/summary.json"
    if os.path.exists(path):
        allres = json.load(open(path))
    print(f"{'run':34s} {'hard/120':>12s} {'wall':>5s} {'free':>5s} {'stops/120':>13s} {'spin%':>5s} {'tch%':>5s} {'spins':>5s} {'best':>6s} {'laps':>5s} {'clean':>5s} {'v':>5s} {'rev':>4s} {'stuck':>5s}")
    for nm in names:
        if not os.path.exists(os.path.join(RUNS, nm + ".npz")):
            continue
        s, cars = run_summary(nm)
        allres[nm] = {"summary": s, "cars": cars}
        bl = f"{s['best_lap_med']:.2f}" if s["best_lap_med"] else "  -"
        print(f"{nm:34s} {s['hard_per_120']:4.2f}[{s['hard_ci'][0]:.1f},{s['hard_ci'][1]:.1f}] {s['wall_per_120']:5.2f} {s['contact_free']:5.2f} "
              f"{s['stops_per_120']:4.2f}[{s['stop_ci'][0]:.1f},{s['stop_ci'][1]:.1f}] {100 * s['stops_spin_share']:5.0f} {100 * s['stops_touch_share']:5.0f} "
              f"{s['spins_per_120']:5.2f} {bl:>6s} {s['laps_mean']:5.1f} {s['clean_laps_mean']:5.1f} {s['speed_mean']:5.2f} {s['cars_reversed']:4d} {s['stuck_s']:5.1f}", flush=True)
    json.dump(allres, open(path, "w"))
