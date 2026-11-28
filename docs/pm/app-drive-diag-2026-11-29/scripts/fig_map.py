"""지도 위 세게 닿은 곳(벽, ≥1 m/s)과 스핀 시작점: 조건별 패널. python fig_map.py 이름1 이름2 ... -> figs/map_contacts.png"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "/home/shchon11/F1tenth_E2E/docs/pm/app-drive-diag-2026-11-29/scripts")
import analyze as AN

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
names = sys.argv[1:]
S = json.load(open("/data/pm-app-drive-diag-2026-11-29/summary.json"))
tr, xy, q, L = AN.track(False)
occ = np.asarray(tr.occupancy, bool)
res = float(tr.resolution)
ext = [tr.origin[0], tr.origin[0] + occ.shape[1] * res, tr.origin[1], tr.origin[1] + occ.shape[0] * res]
fig, axs = plt.subplots(1, len(names), figsize=(4.2 * len(names), 8.5))
axs = np.atleast_1d(axs)
for ax, nm in zip(axs, names):
    ax.imshow(occ, origin="lower", extent=ext, cmap="Greys", alpha=0.5)
    ax.plot(xy[:, 0], xy[:, 1], color="0.6", lw=0.6)
    cars = S[nm]["cars"]
    hx, hy, sx, sy = [], [], [], []
    for c in cars:
        for x, y, sev, t in c["contacts_xy"]:
            if sev >= 1.0:
                hx.append(x); hy.append(y)
        for x, y, t in c["spin_xy"]:
            sx.append(x); sy.append(y)
    ax.scatter(sx, sy, s=14, marker="x", color="tab:blue", label=f"스핀 시작 {len(sx)}")
    ax.scatter(hx, hy, s=10, color="tab:red", alpha=0.7, label=f"벽 세게 닿음 {len(hx)}")
    s_ = S[nm]["summary"]
    ax.set_title(f"{nm}\n세게 닿음 {s_['hard_per_120']:.1f}/120 s · 스핀 {s_['spins_per_120']:.1f}/120 s", fontsize=9)
    ax.set_aspect("equal"); ax.set_xlim(ext[0] + 1.5, ext[1] - 1.5); ax.set_ylim(ext[2] + 1.0, ext[3] - 1.0)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
# start line
fig.tight_layout()
out = "/home/shchon11/F1tenth_E2E/docs/pm/app-drive-diag-2026-11-29/figs/map_contacts.png"
fig.savefig(out, dpi=110)
print(out)
