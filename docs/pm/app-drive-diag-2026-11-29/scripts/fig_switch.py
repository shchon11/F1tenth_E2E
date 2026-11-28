"""PM 추가 과제 그림: (위) 완만한 구간 3 s의 조향 명령·실제 조향각·요레이트, 결정(계획 전환) 시점 표시 — 새 프로필 / 옛 물리 / 이상 실행
(아래) 완만한 구간 조향 명령·실제 조향각·요레이트의 스펙트럼(switch.json).
python fig_switch.py 새 옛 이상 -> figs/switch_spectrum.png"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
R = "/data/pm-app-drive-diag-2026-11-29/runs/"
S = json.load(open("/data/pm-app-drive-diag-2026-11-29/switch.json"))
names = sys.argv[1:4]
labels = ["새 기본 프로필 + MAP", "옛 물리(params.py) + MAP", "새 기본 프로필, 이상 실행"][:len(names)]
fig = plt.figure(figsize=(15, 10))
DT = 0.025
for c, (nm, lab) in enumerate(zip(names, labels)):
    D = dict(np.load(R + nm + ".npz"))
    i = 1
    t = D["t"][i]; sp = np.hypot(D["vx"][i], D["vy"][i])
    kap = np.convolve(D["wz"][i] / np.maximum(sp, 0.5), np.ones(40) / 40, "same")
    ok = (t > 20) & (sp > 3) & (np.abs(kap) < 0.15)
    # first 3 s stretch that is all gentle
    k0 = None
    for k in range(len(t) - 120):
        if ok[k:k + 120].all():
            k0 = k; break
    if k0 is None:
        k0 = int(np.argmax(ok))
    sl = slice(k0, k0 + 120)
    dec = D["dec"][i][sl] > 0.5 if "dec" in D and D["dec"][i].sum() > 0 else (np.arange(k0, k0 + 120) % 4 == 0)
    ax = fig.add_subplot(3, 3, c + 1)
    tt = t[sl] - t[k0]
    ax.step(tt, np.degrees(D["cmd_steer"][i][sl]), where="post", label="조향 명령 (40 Hz)")
    ax.plot(tt, np.degrees(D["steer"][i][sl]), label="실제 조향각")
    ax.scatter(tt[dec], np.degrees(D["cmd_steer"][i][sl])[dec], s=10, color="r", zorder=3, label="계획 전환 직후 명령")
    ax.set_title(f"{lab}\n(차 {i}, t = {t[k0]:.1f} s부터, 속력 {sp[sl].mean():.1f} m/s)", fontsize=9); ax.set_ylabel("deg")
    ax.legend(fontsize=7)
    ax2 = fig.add_subplot(3, 3, c + 4)
    ax2.plot(tt, np.degrees(D["wz"][i][sl]), color="tab:green", label="요레이트 [deg/s]")
    ax2.set_ylabel("deg/s"); ax2.set_xlabel("s"); ax2.legend(fontsize=7)
F = np.fft.rfftfreq(64, DT)
for j, sig in enumerate(("cmd", "st", "wz")):
    ax = fig.add_subplot(3, 3, 7 + j)
    for nm, lab in zip(names, labels):
        P = S.get(nm, {}).get(f"gentle_{sig}_psd")
        if P is None:
            continue
        ax.semilogy(F[1:], np.sqrt(np.array(P[1:])), label=lab)
    ax.axvspan(1.2, 3.2, color="0.9"); ax.axvline(10, color="k", lw=0.5, ls=":"); ax.axvline(20, color="k", lw=0.5, ls=":")
    ax.set_title({"cmd": "조향 명령", "st": "실제 조향각 (서보 뒤)", "wz": "요레이트"}[sig] + " 스펙트럼(완만한 구간)", fontsize=9)
    ax.set_xlabel("Hz"); ax.set_ylabel("deg/√Hz" if sig != "wz" else "deg/s/√Hz"); ax.legend(fontsize=7)
fig.tight_layout()
out = "/home/shchon11/F1tenth_E2E/docs/pm/app-drive-diag-2026-11-29/figs/switch_spectrum.png"
fig.savefig(out, dpi=95)
print(out)
