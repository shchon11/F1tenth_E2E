"""One session's scene from a compbench record: walls (the record's own distance grid), the car's path over [t0, t1] coloured
by speed, the boxes at t0 (and whether still there at t1), hard contacts (x) and spins (o).
Usage: python scene.py record.npz session t0 t1 out.png "title" [--full]"""
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon

fn, b, t0, t1, out, title = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5], sys.argv[6]
full = "--full" in sys.argv
z = np.load(fn, allow_pickle=False)
dt = float(z["dt"])
k0, k1 = int(round(t0 / dt)), int(round(t1 / dt))
st = z["st"][:, b].astype(float)
k1 = min(k1, st.shape[0] - 1)
tid = int(z["tid"][0, b])
off, H, W = int(z["t_off"][tid]), int(z["t_H"][tid]), int(z["t_W"][tid])
res, org = float(z["t_res"][tid]), z["t_origin"][tid]
g = z["edt"][off: off + H * W].reshape(H, W)
xy = st[k0:k1 + 1, :2]
v = np.abs(st[k0:k1 + 1, 3])
pad = 2.0
if full:
    x_lo, y_lo, x_hi, y_hi = org[0], org[1], org[0] + W * res, org[1] + H * res
else:
    x_lo, y_lo = xy.min(0) - pad
    x_hi, y_hi = xy.max(0) + pad
fig, ax = plt.subplots(figsize=(8, 8))
ax.imshow(np.where(g > 0, 1.0, 0.25), origin="lower", cmap="gray", vmin=0, vmax=1,
          extent=(org[0], org[0] + W * res, org[1], org[1] + H * res), interpolation="nearest")
import os, json
jf = fn[:-4] + ".job.json"
if os.path.exists(jf):
    sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
    from f1sim import maps as _maps
    _cl = np.asarray(_maps.load(json.load(open(jf))["track"]).centerline, float)
    ax.plot(np.r_[_cl[:, 0], _cl[:1, 0]], np.r_[_cl[:, 1], _cl[:1, 1]], "--", color="tab:gray", lw=0.8, label="코스 중심선")
    ax.annotate("", xy=_cl[8], xytext=_cl[0], arrowprops=dict(arrowstyle="->", color="tab:gray", lw=1.5))
seg = np.stack([xy[:-1], xy[1:]], 1)
lc = LineCollection(seg, cmap="viridis", norm=plt.Normalize(0, max(8.0, float(v.max()))), linewidths=2.2)
lc.set_array(v[:-1])
ax.add_collection(lc)
fig.colorbar(lc, ax=ax, fraction=0.04, label="속도 m/s")
ax.plot(*xy[0], "o", color="tab:blue", ms=7, label=f"{t0:.1f} s")
ax.plot(*xy[-1], "s", color="tab:red", ms=7, label=f"{t1:.1f} s")
# boxes at t0
sid, pose = z["sid"][k0, b], z["pose"][k0, b]
for j in np.nonzero(sid >= 0)[0]:
    key = f"fp_{int(sid[j])}"
    if key not in z.files:
        continue
    fp = z[key]
    c, s_ = np.cos(pose[j, 2]), np.sin(pose[j, 2])
    P = np.stack([pose[j, 0] + fp[:, 0] * c - fp[:, 1] * s_, pose[j, 1] + fp[:, 0] * s_ + fp[:, 1] * c], 1)
    ax.add_patch(Polygon(P, closed=True, facecolor="tab:orange", edgecolor="k", alpha=0.8))
# hard contacts and spins in the window
cnt = z["cnt"][:, b].astype(float)
rs = z["rs"][:, b].astype(bool)
d = np.diff(np.concatenate([np.zeros((1, cnt.shape[1])), cnt], 0), axis=0)
d[1:][rs[:-1]] = 0
hard = d[:, 3] + d[:, 4]
for k in range(k0, min(k1, len(hard))):
    if hard[k] > 0:
        ax.plot(*st[k + 1, :2], "x", color="red", ms=12, mew=3)
if "vy" in z.files:
    vy = z["vy"][:, b].astype(float)
    beta = np.degrees(np.arctan2(vy, np.maximum(np.abs(st[:len(vy), 3]), 0.3)))
    sp = (np.abs(beta) > 45) & (np.hypot(st[:len(vy), 3], vy) > 1.0)
    for k in range(k0, min(k1, len(vy))):
        if sp[k]:
            ax.plot(*st[k, :2], "o", mfc="none", mec="magenta", ms=10, mew=2)
ax.set_xlim(x_lo, x_hi); ax.set_ylim(y_lo, y_hi)
ax.set_aspect("equal")
ax.set_title(title, fontsize=10)
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(out, dpi=90)
print("saved", out)
