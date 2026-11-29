"""Trajectory figure of one or more HYU_WS sessions (run_scene.py records): the track, the raceline, the car's path
coloured by the state machine's state, the boxes, and every contact (hard = filled).

  python fig_scene.py OUT.png REC.npz[:title] [REC2.npz[:title] ...] [--t0 a --t1 b] [--split]
--split: one panel with the boxes on, one after they were removed.
"""
import json
import math
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib import font_manager

_KO = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
try:
    font_manager.fontManager.addfont(_KO)
except Exception:
    pass

STATE_COLORS = {0: ("#2f6fbf", "GB_TRACK"), 1: ("#e09b1b", "TRAILING"), 2: ("#2a9d4b", "STATIC_AVOIDANCE"),
                3: ("#c0392b", "REACTIVE_RECOVERY"), -1: ("#999999", "?")}


def track_image(track_name):
    from f1sim import maps
    tr = maps.load(maps.smooth_name(track_name))
    occ = np.asarray(tr.occupancy, bool)
    res = float(tr.resolution)
    ox, oy = float(tr.origin[0]), float(tr.origin[1])
    H, W = occ.shape
    return occ, (ox, ox + W * res, oy, oy + H * res)


def draw(ax, z, title, t0=None, t1=None, show_line=True):
    rec = z["rec"]; cols = list(z["cols"])
    c = {k: i for i, k in enumerate(cols)}
    t = rec[:, c["t"]]
    m = np.ones(len(t), bool)
    if t0 is not None:
        m &= t >= t0
    if t1 is not None:
        m &= t < t1
    args = json.loads(str(z["args"]))
    from f1sim.server.library import Library
    course = Library().get("course", args["course"])
    occ, ext = track_image(course["track"])
    ax.imshow(~occ, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1.4, interpolation="nearest")
    if show_line:
        from f1sim.drivers.hyu_ws import course as CO
        w, _, _ = CO.line_for(args["course"], args.get("line", "race_day"))
        ax.plot(np.r_[w.x_m, w.x_m[0]], np.r_[w.y_m, w.y_m[0]], color="#7a3fb0", lw=0.8, ls="--", alpha=0.8)
    x, y, st = rec[:, c["x"]], rec[:, c["y"]], rec[:, c["state"]].astype(int)
    idx = np.nonzero(m)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if b != a + 1:
            continue
        ax.plot(x[a:b + 1], y[a:b + 1], color=STATE_COLORS.get(int(st[a]), STATE_COLORS[-1])[0], lw=1.3)
    boxes = json.loads(str(z["boxes"]))
    rt = float(z["removed_t"])
    boxes_shown = bool(boxes) and (rt < 0 or t0 is None or t0 < rt)
    for b in boxes if boxes_shown else []:
        hw, hd = b["w"] / 2, b["d"] / 2
        cs, sn = math.cos(b["yaw"]), math.sin(b["yaw"])
        pts = [(b["x"] + cs * px - sn * py, b["y"] + sn * px + cs * py) for px, py in ((-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd))]
        ax.add_patch(Polygon(pts, closed=True, fc="#8b5a2b", ec="black", lw=0.8, zorder=5))
    for kind, hard, mk, col in (("on_wall", "hard_wall", "o", "#d62728"), ("on_prop", "hard_prop", "s", "#ff7f0e")):
        on = (rec[:, c[kind]] > 0) & m
        hd = (rec[:, c[hard]] > 0) & m
        cx = np.where(rec[:, c["c_x"]] != 0, rec[:, c["c_x"]], x); cy = np.where(rec[:, c["c_y"]] != 0, rec[:, c["c_y"]], y)
        ax.scatter(cx[on & ~hd], cy[on & ~hd], s=26, facecolors="none", edgecolors=col, lw=1.2, zorder=6, marker=mk)
        ax.scatter(cx[hd], cy[hd], s=40, c=col, edgecolors="black", lw=0.6, zorder=7, marker=mk)
    n_on = int(sum((rec[:, c[k]] > 0)[m].sum() for k in ("on_wall", "on_prop")))
    n_hd = int(sum((rec[:, c[k]] > 0)[m].sum() for k in ("hard_wall", "hard_prop")))
    ax.set_title(f"{title}\n닿음 {n_on} (세게 {n_hd})", fontsize=9)
    ax.set_aspect("equal")
    xs, ys = x[m], y[m]
    ax.set_xlim(min(xs.min(), ext[0] + 0.5) - 0.5, max(xs.max(), 0) + 0.8)
    ax.set_ylim(ys.min() - 0.8, ys.max() + 0.8)
    ax.tick_params(labelsize=7)


def main():
    out = sys.argv[1]
    items, t0, t1, split = [], None, None, False
    argv = sys.argv[2:]
    i = 0
    while i < len(argv):
        if argv[i] == "--t0":
            t0 = float(argv[i + 1]); i += 2; continue
        if argv[i] == "--t1":
            t1 = float(argv[i + 1]); i += 2; continue
        if argv[i] == "--split":
            split = True; i += 1; continue
        p, _, title = argv[i].partition(":")
        items.append((np.load(p, allow_pickle=False), title or p.split("/")[-1]))
        i += 1
    panels = []
    for z, title in items:
        rt = float(z["removed_t"])
        if split and rt > 0:
            panels += [(z, f"{title} · 상자 있음 (0-{rt:.0f} s)", None, rt), (z, f"{title} · 상자 치운 뒤 ({rt:.0f} s-)", rt, None)]
        else:
            panels.append((z, title, t0, t1))
    n = len(panels)
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    fig, axs = plt.subplots(1, n, figsize=(4.2 * n, 9.5), squeeze=False)
    for ax, (z, title, a, b) in zip(axs[0], panels):
        draw(ax, z, title, a, b)
    handles = [plt.Line2D([0], [0], color=v[0], lw=2, label=v[1]) for k, v in STATE_COLORS.items() if k >= 0]
    handles += [plt.Line2D([0], [0], color="#7a3fb0", lw=1, ls="--", label="레이스라인"),
                plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#d62728", markeredgecolor="k", label="벽 세게"),
                plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#ff7f0e", markeredgecolor="k", label="상자 세게"),
                plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#d62728", label="벽 약하게")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
