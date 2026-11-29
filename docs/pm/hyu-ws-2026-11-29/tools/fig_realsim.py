"""Real car and simulator side by side on IFAC 2026: the race bag's path (its MCL pose, moved into the simulator's frame
with course.ALLRIGHT_TO_KR26) coloured by the stack's /state, next to the simulator session (run_scene.py) of the same
box layout, both split into 'boxes on' and 'boxes removed'.
  python fig_realsim.py OUT.png BAGNAME SCENE.npz [t_max_bag]"""
import json
import math
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon

try:
    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
except Exception:
    pass
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]

from f1sim.drivers.hyu_ws import bag as HB, course as CO, common as C, validate as V  # noqa: E402
import fig_scene as FS  # noqa: E402

CODES = {"GB_TRACK": 0, "TRAILING": 1, "STATIC_AVOIDANCE": 2, "REACTIVE_RECOVERY": 3}


def real_path(name, t_max):
    bag = HB.open_bag(HB.BAGS + "/" + name)
    d = bag.read(["/car_state/pose", "/odom"])
    p = d["/car_state/pose"]
    st = HB.read_states(bag)
    ts = np.array([t for t, _ in st]); ss = np.array([CODES.get(s, -1) for _, s in st])
    a = math.radians(CO.ALLRIGHT_TO_KR26["yaw_deg"])
    x = math.cos(a) * p[:, 2] - math.sin(a) * p[:, 3] + CO.ALLRIGHT_TO_KR26["tx"]
    y = math.sin(a) * p[:, 2] + math.cos(a) * p[:, 3] + CO.ALLRIGHT_TO_KR26["ty"]
    code = ss[np.clip(np.searchsorted(ts, p[:, 0]) - 1, 0, len(ss) - 1)]
    m = p[:, 0] <= t_max
    return p[m, 0], x[m], y[m], code[m]


def draw_path(ax, x, y, code):
    for k in range(len(x) - 1):
        ax.plot(x[k:k + 2], y[k:k + 2], color=FS.STATE_COLORS.get(int(code[k]), FS.STATE_COLORS[-1])[0], lw=1.2)


def draw_boxes(ax, boxes):
    for b in boxes:
        hw, hd = b["w"] / 2, b["d"] / 2
        cs, sn = math.cos(b["yaw"]), math.sin(b["yaw"])
        pts = [(b["x"] + cs * px - sn * py, b["y"] + sn * px + cs * py) for px, py in ((-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd))]
        ax.add_patch(Polygon(pts, closed=True, fc="#8b5a2b", ec="black", lw=0.8, zorder=5))


def main():
    out, name, scene = sys.argv[1], sys.argv[2], sys.argv[3]
    t_max = float(sys.argv[4]) if len(sys.argv) > 4 else float("inf")
    z = np.load(scene)
    boxes = json.loads(str(z["boxes"]))
    rt = float(z["removed_t"])
    t, x, y, code = real_path(name, t_max)
    rb = V.bag_boxes(HB.BAGS + "/" + name, t_max=t_max)
    t_real_off = max(b["t_last"] for b in rb) if rb else float("inf")
    occ, ext = FS.track_image(CO_TRACK)
    panels = [("실차 · 상자 있음", (t <= t_real_off)), ("실차 · 상자 치운 뒤", (t > t_real_off))] if np.isfinite(t_real_off) and (t > t_real_off + 5.0).any() \
        else [("실차", np.ones(len(t), bool))]
    n = len(panels) + (2 if rt > 0 else 1)
    fig, axs = plt.subplots(1, n, figsize=(3.9 * n, 9.5), squeeze=False)
    w, _, _ = CO.line_for("kr26-hall")
    for ax, (title, m) in zip(axs[0], panels):
        ax.imshow(~occ, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1.4, interpolation="nearest")
        ax.plot(np.r_[w.x_m, w.x_m[0]], np.r_[w.y_m, w.y_m[0]], color="#7a3fb0", lw=0.8, ls="--")
        draw_path(ax, x[m], y[m], code[m])
        if "치운" not in title:
            draw_boxes(ax, boxes)
        ax.set_title(f"{title}\n{name[:15]} ({t[m][0]:.0f}-{t[m][-1]:.0f} s)", fontsize=9)
        ax.set_aspect("equal"); ax.tick_params(labelsize=7)
        ax.set_xlim(-6.0, 1.6); ax.set_ylim(-7.9, 12.0)
    sim_panels = [(f"시뮬 · 상자 있음 (0-{rt:.0f} s)", None, rt), (f"시뮬 · 상자 치운 뒤 ({rt:.0f} s-)", rt, None)] if rt > 0 \
        else [("시뮬", None, None)]
    for ax, (title, a, b) in zip(axs[0][len(panels):], sim_panels):
        FS.draw(ax, z, title, a, b)
        ax.set_xlim(-6.0, 1.6); ax.set_ylim(-7.9, 12.0)
    handles = [plt.Line2D([0], [0], color=v[0], lw=2, label=v[1]) for k, v in FS.STATE_COLORS.items() if k >= 0]
    handles += [plt.Line2D([0], [0], color="#7a3fb0", lw=1, ls="--", label="레이스라인(08-27 423점)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out, dpi=120)
    print(out)


CO_TRACK = "real:korea26_scan+duct"

if __name__ == "__main__":
    main()
