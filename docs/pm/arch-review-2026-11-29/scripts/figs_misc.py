"""그림: 기억 구조 기울기 통로(mem_grad.json), critic 직전 손실 몫(critic_pool.json), 계획의 상자 관통(output_head.json)"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/data/pm-arch-review-2026-11-29"
FIG = "/home/shchon11/F1tenth_E2E/docs/pm/arch-review-2026-11-29/figs"
os.makedirs(FIG, exist_ok=True)
g = json.load(open(f"{D}/mem_grad.json"))
fig, ax = plt.subplots(figsize=(6.4, 4))
for k, r in g["res"].items():
    lags = [int(x) for x in r["ratio"]][1:]
    ax.semilogy(lags, [max(r["ratio"][str(l)], 1e-20) for l in lags], "o-" if k != "gru_trained_hs43b" else "k*-", ms=3, label=k)
ax.axvline(73, color="gray", ls=":"); ax.axvline(146, color="gray", ls=":")
ax.set_ylim(1e-12, 2); ax.set_xlabel("decisions back (73 = one lap)"); ax.set_ylabel("|d state / d input(then)| / |d state / d input(now)|")
ax.legend(fontsize=6, ncol=2); ax.grid(alpha=0.3); ax.set_title("gradient path at initialisation (recorded inputs)")
fig.tight_layout(); fig.savefig(f"{FIG}/mem_grad.png", dpi=120); plt.close(fig)
if os.path.exists(f"{D}/critic_pool.json"):
    c = json.load(open(f"{D}/critic_pool.json"))
    W = ["0.3-0.6s", "0.7-1.0s", "1.1-1.5s", "1.6-3.0s"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for m, r in c["models"].items():
        if m.endswith("@1") or m.endswith("_risk"):
            continue
        y = [r[w]["frac"] for w in W]; lo = [r[w]["frac"] - r[w]["ci90"][0] for w in W]; hi = [r[w]["ci90"][1] - r[w]["frac"] for w in W]
        ax.errorbar(np.arange(len(W)) + 0.05 * len(ax.lines), y, yerr=[lo, hi], fmt="o-", ms=3, capsize=2, label=m)
    ax.set_xticks(range(len(W))); ax.set_xticklabels(W); ax.set_xlabel("time before the hard contact")
    ax.set_ylabel("share of the lost return in the value"); ax.grid(alpha=0.3); ax.legend(fontsize=7); ax.set_title("critic: imminent-loss capture (4 folds, 90% CI)")
    fig.tight_layout(); fig.savefig(f"{FIG}/critic_capture.png", dpi=120); plt.close(fig)
o = json.load(open(f"{D}/output_head.json"))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
B = ["0.3-1.5m", "1.5-2.5m", "2.5-3.5m", "3.5-5.0m"]
for i, r in enumerate(("solo_ideal_s", "solo_map")):
    for oc in ("hard", "graze", "clean"):
        ax[i].plot(range(4), [o[r][oc][f"through_box@{b}"] for b in B], "o-", label=f"{oc} (n={o[r][oc]['approaches']})")
    ax[i].set_xticks(range(4)); ax[i].set_xticklabels(B); ax[i].set_title(f"{r}: plan passes through the box"); ax[i].grid(alpha=0.3); ax[i].legend(fontsize=7)
    ax[i].set_xlabel("box distance ahead")
fig.tight_layout(); fig.savefig(f"{FIG}/plan_through_box.png", dpi=120); plt.close(fig)
print("figs done")
