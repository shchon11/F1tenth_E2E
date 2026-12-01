"""(2026-12-01, recipe p3_a's exam on a venue without an exam bank) the reference line a venue's exam boxes are laid along, from
no policy: the walls-only shortest path the reward's distance field defines (`plan_reward.GoalField` / `_field_one`: the
shortest distance to the finish line through the free space, on its 8 + 8 neighbour grid graph, the route kept CLEAR = 0.5 m
from every wall). The line is that graph's shortest path from just past the finish line round the lap back to it (Dijkstra's
predecessors on the field's own graph and sources), so it is the route the field's lap is measured on -- it hugs the inside of
every bend at 0.5 m from the wall.
Saved like exam_line_layout.py's reference line (exam3_refline.npz): xy (n, 2) a point every ~0.25 m, s (n,) [m] each point's
place along the lap (the field's: L - distance left, 0 at the line), L [m] the field's lap -- the same coordinate the rules
exam's referee and box_rehit.py measure box places in. Also the car's curvature-limited speed along it (`speed_profile`), a
geometry-only expectation of a venue's speed (not a lap time any policy drives).
usage: python walls_line.py <world.json> <out.npz> [<figure.png>]   (the world's first track, its base map; CPU)"""
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "f1sim")))
from f1sim import maps                                         # noqa: E402
from f1sim.track import TrackTensors                           # noqa: E402
from f1sim.learn import plan_reward as PRW                     # noqa: E402

KEEP = 0.25                   # [m] the saved points' spacing


def shortest_lap(edt, res, origin, start_xy, start_yaw):
    """the field's graph (as `plan_reward._field_one` builds it, default clearance) and its shortest path from just past the
    line round to the line: (xy (n, 2) of the path's cells in driving order, their distance left to the line (n,))"""
    from scipy import ndimage
    from scipy.sparse.csgraph import dijkstra
    H, W = edt.shape
    clear = PRW.CLEAR
    free = edt > res
    ii, jj = np.mgrid[0:H, 0:W]
    X = origin[0] + jj * res; Y = origin[1] + ii * res
    i0 = int(round((start_xy[1] - origin[1]) / res)); j0 = int(round((start_xy[0] - origin[0]) / res))
    lab, _ = ndimage.label(free)
    free &= lab == lab[i0, j0]
    wide = free & (edt > max(clear, res))
    lab, _ = ndimage.label(wide)
    wide &= lab == lab[i0, j0]
    yaw = start_yaw
    if PRW._line_runs_along(edt, res, origin, start_xy, start_yaw):
        yaw = PRW._chord_normal(free, res, origin, start_xy, start_yaw)
    t = np.array([math.cos(yaw), math.sin(yaw)])
    A = (X - start_xy[0]) * t[0] + (Y - start_xy[1]) * t[1]
    band = free & (np.abs(A) < res)
    bl, _ = ndimage.label(band, structure=np.ones((3, 3)))
    barrier = (bl == bl[i0, j0]) & free
    near = ndimage.binary_dilation(barrier, iterations=2)
    src = wide & ~barrier & near & (A < 0)
    node = wide & ~barrier
    G, idx = PRW._grid_graph(node, res)
    d, pred, _ = dijkstra(G, directed=False, indices=idx[src], min_only=True, return_predecessors=True)
    after = node & near & (A > 0)                                  # just past the line: a whole lap to go
    cand = idx[after]
    end = int(cand[np.argmin(d[cand])])
    path = [end]
    while pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    flat = np.flatnonzero(node.reshape(-1))
    cells = flat[np.array(path)]
    r, c = np.divmod(cells, W)
    xy = np.stack([origin[0] + c * res, origin[1] + r * res], 1)
    return xy, d[np.array(path)]


def walls_line(world):
    w = json.load(open(world))
    base = str(w["tracks"]).split(",")[0].strip()
    tr = maps.load(base)
    tt = TrackTensors([tr], "cpu")
    g = PRW.GoalField(tt, "cpu")
    L = float(g.lap[0])
    res = float(tt.t_res[0]); org = tt.t_origin[0].cpu().numpy().astype(float)
    H, W = int(tt.t_H[0]), int(tt.t_W[0])
    edt = tt.edt[: H * W].reshape(H, W).float().numpy()
    xy0, yaw0 = tt.pose_at_s(torch.zeros(1), torch.zeros(1, dtype=torch.long))
    P, dl = shortest_lap(edt, res, org, xy0[0].numpy().astype(float), float(yaw0[0]))
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    keep = np.searchsorted(cum, np.arange(0.0, cum[-1], KEEP))
    xy, s = P[keep], np.mod(L - dl[keep], L)
    return dict(xy=xy.astype(np.float32), s=s.astype(np.float32), L=np.float32(L), track=base, path_m=float(cum[-1]),
                graph_m=float(dl[0]), edt=edt, res=res, org=org)


def speed_profile(xy, v_max=7.0, a_lat=6.5, a_lon=4.0):
    """[m/s] the car's curvature-limited speed along a closed polyline (curvature through the points +-0.5 m apart, then
    forward / backward acceleration limits; the teachers' limits `common.teacher_limits(7.0, 6.5, 4.0)`): (v (n,), lap [s])"""
    n = len(xy)
    ds = np.linalg.norm(np.roll(xy, -1, 0) - xy, axis=1)
    m = max(1, int(round(0.5 / max(float(np.median(ds)), 1e-3))))
    a, b, c = np.roll(xy, m, 0), xy, np.roll(xy, -m, 0)
    ab, bc, ca = np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)
    cross = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    kap = 2.0 * cross / np.maximum(ab * bc * ca, 1e-9)
    v = np.minimum(v_max, np.sqrt(a_lat / np.maximum(kap, 1e-6)))
    for _ in range(2):
        for i in range(1, 2 * n):
            j, jp = i % n, (i - 1) % n
            v[j] = min(v[j], math.sqrt(v[jp] ** 2 + 2 * a_lon * ds[jp]))
        for i in range(2 * n, 0, -1):
            j, jn = i % n, (i + 1) % n
            v[j] = min(v[j], math.sqrt(v[jn] ** 2 + 2 * a_lon * ds[j]))
    return v, float((ds / np.maximum(v, 1e-3)).sum())


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out = walls_line(sys.argv[1])
    v, lap_s = speed_profile(out["xy"])
    os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])), exist_ok=True)
    np.savez(sys.argv[2], xy=out["xy"], s=out["s"], L=out["L"], track=np.array(out["track"]), v=v.astype(np.float32),
             path_m=np.float32(out["path_m"]), source=np.array("walls_line.py: the walls-only distance field's shortest path"))
    print(f"{out['track']}: field lap {float(out['L']):.2f} m (this path on the graph {out['graph_m']:.2f} m, as a polyline "
          f"{out['path_m']:.2f} m), {len(out['xy'])} points; curvature-limited speed mean {float(v.mean()):.2f} m/s (min "
          f"{float(v.min()):.2f}), lap {lap_s:.2f} s -> {sys.argv[2]}")
    if len(sys.argv) > 3:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from rec_lib import plt                                 # (Korean fonts)
        edt, res, org = out["edt"], out["res"], out["org"]
        H, W = edt.shape
        ext = [org[0], org[0] + W * res, org[1], org[1] + H * res]
        fig, ax = plt.subplots(figsize=(10, 10 * H / max(W, 1) + 0.6))
        ax.imshow(edt > 0, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1)
        sc = ax.scatter(out["xy"][:, 0], out["xy"][:, 1], c=v, s=4, cmap="viridis", vmin=0, vmax=7)
        ax.plot(out["xy"][0, 0], out["xy"][0, 1], "r*", ms=14)
        plt.colorbar(sc, ax=ax, label="곡률 한계 속도 [m/s]", shrink=0.7)
        ax.set_title(f"{out['track']}: 벽 기준 최단 경로(거리장 한 바퀴 {float(out['L']):.1f} m), 평균 {float(v.mean()):.2f} m/s, "
                     f"한계 바퀴 {lap_s:.1f} s", fontsize=10)
        ax.set_aspect("equal")
        fig.tight_layout(); fig.savefig(sys.argv[3], dpi=80)
        print("그림", sys.argv[3])
