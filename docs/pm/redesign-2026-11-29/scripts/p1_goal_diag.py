"""보상 거리장(`plan_reward._field_one`) 진단: 지도마다 거리장을 새로 계산해(캐시 안 씀) 그림과 수치로.
 - 그림: 벽(검정), 경로가 다닐 수 있는 칸(벽에서 CLEAR 넘게, 회색), 결승선(빨강), 남은 거리(색), 트랙 중심선(흰 점선), 출발(별)
 - 수치: 한 바퀴(남은 거리의 최댓값) / 중심선 길이, 중심선을 주행 방향으로 따라갈 때 남은 거리가 늘어나는 구간의 몫(5 cm 넘게)
인자: 출력폴더 트랙이름 ...   환경: P1_GOAL_MODE=fixed 이면 고친 판(`_field_one` 의 인자)을 씀"""
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "f1sim"))
from f1sim import maps as MP  # noqa: E402
from f1sim.track import TrackTensors  # noqa: E402
from f1sim.learn import plan_reward as PRW  # noqa: E402


def field_of(tt, k=0):
    res = tt.t_res.cpu().numpy(); org = tt.t_origin.cpu().numpy()
    Hs = tt.t_H.cpu().numpy().astype(int); Ws = tt.t_W.cpu().numpy().astype(int); off = tt.t_off.cpu().numpy()
    edt = tt.edt.float().cpu().numpy()
    xy0, yaw0 = tt.pose_at_s(torch.zeros(1), torch.zeros(1, dtype=torch.long))
    g = edt[off[k]: off[k] + Hs[k] * Ws[k]].reshape(Hs[k], Ws[k])
    chord = PRW._line_runs_along(g, float(res[k]), org[k], xy0[0].numpy(), float(yaw0[0]))
    if os.environ.get("P1_GOAL_MODE") == "goalfield":
        # the field as training reads it (`GoalField`: the cache, and the 11-29 repair of a lap that reads short)
        gf = PRW.GoalField(tt, "cpu")
        D = gf.field.numpy()[off[k]: off[k] + Hs[k] * Ws[k]].reshape(Hs[k], Ws[k])
    else:
        D = PRW._field_one(g, float(res[k]), org[k], xy0[0].numpy(), float(yaw0[0]), chord=chord)
    return g, D, float(res[k]), org[k], xy0[0].numpy(), float(yaw0[0]), chord


def along_check(tt, D, res, org, edt=None, step=0.2):
    """the distance left sampled along the track's own centre line every `step` m, in the driving direction: the share of
    the lap where it GROWS (more than 10 % of the step; the line crossing, a jump by about a lap, excluded), the narrowest
    point (the wall distance on the centre line)"""
    L = float(tt.length[0])
    n = int(L / step)
    s = torch.arange(n) * (L / n)
    xy, _ = tt.pose_at_s(s, torch.zeros(n, dtype=torch.long))
    xy = xy.numpy()
    j = np.round((xy[:, 0] - org[0]) / res).astype(int); i = np.round((xy[:, 1] - org[1]) / res).astype(int)
    H, W = D.shape
    ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
    d = np.full(n, np.nan); d[ok] = D[i[ok], j[ok]]
    dd = np.diff(np.append(d, d[0]))
    lapmax = np.nanmax(D)
    dd = np.where(dd > 0.5 * lapmax, np.nan, dd)                 # the line crossing (a jump by a lap)
    seg = L / n
    up = dd > 0.1 * seg
    r = {"centerline_m": L, "grow_m": float(np.nansum(up) * seg), "grow_share": float(np.nansum(up) * seg / L),
         "grow_max_jump_m": float(np.nanmax(np.where(up, dd, 0.0))), "nan_share": float(np.isnan(d).mean())}
    if up.any():
        k = np.flatnonzero(up)
        r["grow_at_s"] = [round(float(s[k[0]]), 1), round(float(s[k[-1]]), 1)]
    if edt is not None:
        e = np.full(n, np.nan); e[ok] = edt[i[ok], j[ok]]
        r["centre_wall_min_m"] = float(np.nanmin(e))
        r["centre_wall_min_at_s"] = round(float(s[int(np.nanargmin(e))]), 1)
    return r


def route_from(tt, g, res, org, xy0, yaw0, chord, s_from=1.0, clear=None, through=False):
    """(N, 2) the route `_field_one` measures from the centre-line point `s_from` m past the start to the finish line
    (its shortest path through the cells kept `clear` from the walls), as x, y"""
    from scipy import ndimage
    from scipy.sparse.csgraph import dijkstra
    clear = PRW.CLEAR if clear is None else clear
    H, W = g.shape
    free = g > res
    ii, jj = np.mgrid[0:H, 0:W]
    X = org[0] + jj * res; Y = org[1] + ii * res
    i0 = int(round((xy0[1] - org[1]) / res)); j0 = int(round((xy0[0] - org[0]) / res))
    lab, _ = ndimage.label(free); free &= lab == lab[i0, j0]
    wide = free & (g > max(clear, res)); lab, _ = ndimage.label(wide); wide &= lab == lab[i0, j0]
    if chord:
        yaw0 = PRW._chord_normal(free, res, org, xy0, yaw0)
    t = np.array([math.cos(yaw0), math.sin(yaw0)])
    A = (X - xy0[0]) * t[0] + (Y - xy0[1]) * t[1]
    band = free & (np.abs(A) < res)
    if through:
        occ = ~(g > res); lo, _ = ndimage.label(occ, structure=np.ones((3, 3)))
        small = (np.bincount(lo.reshape(-1)) * res * res < PRW.SMALL_OBST_M2)[lo] & occ
        band = (free | small) & (np.abs(A) < res)
    bl, _ = ndimage.label(band, structure=np.ones((3, 3))); barrier = (bl == bl[i0, j0]) & free
    src = wide & ~barrier & ndimage.binary_dilation(barrier, iterations=2) & (A < 0)
    node = wide & ~barrier
    G, idx = PRW._grid_graph(node, res)
    p, _ = tt.pose_at_s(torch.tensor([s_from]), torch.zeros(1, dtype=torch.long))
    p = p[0].numpy()
    ip = int(round((p[1] - org[1]) / res)); jp = int(round((p[0] - org[0]) / res))
    if idx[ip, jp] < 0:                                         # the nearest graph cell
        ni, nj = np.nonzero(node); k = np.argmin((ni - ip) ** 2 + (nj - jp) ** 2); ip, jp = ni[k], nj[k]
    d, pred = dijkstra(G, directed=False, indices=idx[ip, jp], return_predecessors=True)
    flat = np.flatnonzero(node.reshape(-1))
    srcs = idx[src]
    tgt = srcs[np.argmin(d[srcs])]
    path = [tgt]
    while path[-1] != idx[ip, jp] and pred[path[-1]] >= 0:
        path.append(pred[path[-1]])
    cells = flat[np.array(path)]
    return np.stack([org[0] + (cells % W) * res, org[1] + (cells // W) * res], 1), float(d[tgt]), barrier


def repair_note(tt, g, res, org, xy0, yaw0, chord):
    """the note `plan_reward._field_repaired` cached for this field, None when it was not repaired (GoalField mode only)"""
    import hashlib
    if os.environ.get("P1_GOAL_MODE") != "goalfield":
        return None
    key = hashlib.sha1(g.tobytes() + np.array([res, *org, *xy0, yaw0, PRW.CLEAR], np.float64).tobytes()
                       + (b"chord" if chord else b"")).hexdigest()[:20]
    fj = os.path.join(PRW.CACHE, hashlib.sha1((key + "repair1").encode()).hexdigest()[:20] + ".json")
    return json.load(open(fj)) if os.path.exists(fj) else None


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res_all = {}
    for name in sys.argv[2:]:
        tr = MP.load(name)
        tt = TrackTensors([tr], "cpu")
        g, D, res, org, xy0, yaw0, chord = field_of(tt)
        lap = float(np.nanmax(D))
        chk = along_check(tt, D, res, org, edt=g)
        r = dict(track=name, lap_m=lap, ratio=lap / chk["centerline_m"], chord=bool(chord), **chk)
        res_all[name] = r
        H, W = g.shape
        ext = [org[0] - res / 2, org[0] + (W - 0.5) * res, org[1] - res / 2, org[1] + (H - 0.5) * res]
        fig, ax = plt.subplots(figsize=(10, 10 * H / max(W, 1)))
        base = np.zeros((H, W, 3)); base[g > res] = 0.85; base[g > PRW.CLEAR] = 0.65
        ax.imshow(base, origin="lower", extent=ext)
        Dm = np.ma.masked_invalid(D)
        im = ax.imshow(Dm, origin="lower", extent=ext, cmap="turbo", alpha=0.75)
        L = float(tt.length[0]); s = torch.linspace(0, L, 800)
        cl, _ = tt.pose_at_s(s, torch.zeros(800, dtype=torch.long))
        ax.plot(cl[:, 0], cl[:, 1], "w--", lw=0.8)
        if os.environ.get("P1_GOAL_ROUTE", "1") == "1":
            rc = repair_note(tt, g, res, org, xy0, yaw0, chord)
            if rc:
                r["repair"] = {k_: rc[k_] for k_ in ("ok", "line_through_small", "clear") if k_ in rc}
            pth, plen, barrier = route_from(tt, g, res, org, xy0, yaw0, chord, clear=(rc or {}).get("clear"),
                                            through=bool((rc or {}).get("line_through_small")))
            r["route_from_1m_m"] = plen
            ax.plot(pth[:, 0], pth[:, 1], "m-", lw=2.2)
            bi, bj = np.nonzero(barrier)
            ax.plot(org[0] + bj * res, org[1] + bi * res, "r.", ms=1)
        ax.plot([xy0[0]], [xy0[1]], "r*", ms=14)
        t = np.array([math.cos(yaw0), math.sin(yaw0)]); nrm = np.array([-t[1], t[0]])
        ax.plot([xy0[0] - 1.5 * nrm[0], xy0[0] + 1.5 * nrm[0]], [xy0[1] - 1.5 * nrm[1], xy0[1] + 1.5 * nrm[1]], "r-", lw=2)
        ax.arrow(xy0[0], xy0[1], 1.5 * t[0], 1.5 * t[1], color="r", width=0.08)
        plt.colorbar(im, ax=ax, fraction=0.03, label="남은 거리 [m]")
        ax.set_title(f"{name}  한 바퀴 {lap:.1f} m / 중심선 {chk['centerline_m']:.1f} m = {r['ratio']:.2f}, "
                     f"앞으로 갈 때 늘어나는 몫 {chk['grow_share'] * 100:.1f} %")
        fn = os.path.join(out, name.replace(":", "_").replace("+", "_") + ".png")
        fig.savefig(fn, dpi=110, bbox_inches="tight"); plt.close(fig)
        print(json.dumps(r), flush=True)
    json.dump(res_all, open(os.path.join(out, "goal_diag.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
