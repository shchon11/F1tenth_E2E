"""Sessions of a compbench record (exam_record format) drawn with the HYU_WS state machine's state: the car's path
(0.1 s decisions), the boxes as they stood, every contact onset (hard = filled), the removal time.
  python fig_compbench.py OUT.png REC.npz STATES.npy [session ...]   (no sessions: the 3 with most hard contacts
  and a median one)"""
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
import fig_scene as FS  # noqa: E402


def main():
    out, rec, sts = sys.argv[1], sys.argv[2], sys.argv[3]
    z = np.load(rec, allow_pickle=True)
    S = np.load(sts)                                   # (steps, rows) uint8, 40 Hz, ends with the exam
    st, cnt = z["st"], z["cnt"]
    T = cnt.shape[0]
    rep = 4
    S = S[-T * rep:]
    dec_state = S[rep - 1::rep][:T]                    # state at the end of each decision
    cnt = np.diff(np.concatenate([np.zeros_like(cnt[:1]), cnt], 0), axis=0).clip(0)   # cumulative per session -> new per decision
    hard = cnt[..., 3] + cnt[..., 4]
    soft = cnt[..., 0] + cnt[..., 1]
    rm_t = float(z["rm_t"])
    sess = [int(x) for x in sys.argv[4:]]
    if not sess:
        order = np.argsort(-hard.sum(0), kind="stable")
        sess = [int(order[0]), int(order[1]), int(order[2]), int(np.argsort(hard.sum(0) + soft.sum(0))[len(order) // 2])]
    occ, ext = FS.track_image("real:korea26_scan+duct")
    fig, axs = plt.subplots(1, len(sess), figsize=(4.0 * len(sess), 9.5), squeeze=False)
    from f1sim.drivers.hyu_ws import course as CO
    w, _, _ = CO.line_for("kr26-hall")
    for ax, b in zip(axs[0], sess):
        ax.imshow(~occ, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1.4, interpolation="nearest")
        ax.plot(np.r_[w.x_m, w.x_m[0]], np.r_[w.y_m, w.y_m[0]], color="#7a3fb0", lw=0.8, ls="--")
        x, y = st[:T + 1, b, 0], st[:T + 1, b, 1]
        for k in range(T):
            ax.plot(x[k:k + 2], y[k:k + 2], color=FS.STATE_COLORS.get(int(dec_state[k, b]) if dec_state[k, b] < 4 else -1,
                                                                    FS.STATE_COLORS[-1])[0], lw=1.0)
        for j in range(z["sid"].shape[2]):
            if z["sid"][0, b, j] < 0:
                continue
            px, py, pyaw = z["pose"][0, b, j]
            fp = z[f"fp_{int(z['sid'][0, b, j])}"] if f"fp_{int(z['sid'][0, b, j])}" in z.files else None
            if fp is None:
                continue
            cs, sn = math.cos(pyaw), math.sin(pyaw)
            ax.add_patch(Polygon([(px + cs * u - sn * v, py + sn * u + cs * v) for u, v in fp], closed=True,
                                 fc="#8b5a2b", ec="black", lw=0.8, zorder=5))
        for k in np.nonzero(soft[:, b] > 0)[0]:
            hk = hard[k, b] > 0
            ax.scatter([x[k + 1]], [y[k + 1]], s=46 if hk else 26, marker="o",
                       facecolors="#d62728" if hk else "none", edgecolors="black" if hk else "#d62728", zorder=7)
        n_h, n_s = int(hard[:, b].sum()), int(soft[:, b].sum())
        ax.set_title(f"세션 {b} (배치 {b % 64})\n닿음 {n_s} (세게 {n_h}) · 상자 {rm_t:.0f} s에 치움", fontsize=9)
        ax.set_aspect("equal"); ax.tick_params(labelsize=7)
        ax.set_xlim(-6.0, 1.6); ax.set_ylim(-7.9, 12.0)
    handles = [plt.Line2D([0], [0], color=v[0], lw=2, label=v[1]) for k, v in FS.STATE_COLORS.items() if k >= 0]
    handles += [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#d62728", markeredgecolor="k", label="세게 닿음"),
                plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#d62728", label="약하게 닿음")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out, dpi=120)
    print(out, sess)


if __name__ == "__main__":
    main()
