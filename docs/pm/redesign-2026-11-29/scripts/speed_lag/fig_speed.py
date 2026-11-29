"""속도 시간 그림: 기록마다 한 칸, 같은 차(번호 CAR)의 T0~T1 s -- 실제 속도(검정), 그 결정 계획의 첫 0.1 s 속도(파랑 점; 잡음 포함
표본), 같은 계획의 평균(잡음 없는) 첫 속도(하늘색), 직전 계획이 말한 0.5 s 뒤 속도를 그 시각에 놓은 것(주황), 세게 닿음(빨강 세로선).
인자: 출력.png 기록폴더 [기록폴더 ...]   환경: CAR(기본 3) T0 T1(기본 20 35)"""
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

for _f in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
    if any(_f == x.name for x in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = _f
        break
CAR = int(os.environ.get("CAR", 3)); T0 = float(os.environ.get("T0", 20)); T1 = float(os.environ.get("T1", 35))


def load(d):
    fs = sorted(glob.glob(os.path.join(d, "u*.npz")), key=lambda f: int(os.path.basename(f)[1:-4]))
    Z = [np.load(f) for f in fs]
    return {k: np.concatenate([z[k] for z in Z], 0) for k in ("pose", "v_samp", "v_mean", "plan_v", "hard")}


ds = sys.argv[2:]
fig, axs = plt.subplots(len(ds), 1, figsize=(13, 2.6 * len(ds)), sharex=True, squeeze=False)
for ax, d in zip(axs[:, 0], ds):
    A = load(d)
    T = A["pose"].shape[0]
    t = np.arange(T) * 0.1
    w = (t >= T0) & (t <= T1)
    vx = A["pose"][:, CAR, 3]
    ax.plot(t[w], vx[w], "k-", lw=1.4, label="실제 속도")
    ax.plot(t[w] + 0.1, A["v_samp"][w, CAR], ".", color="#1971c2", ms=4, label="계획 첫 0.1 s(표본)")
    ax.plot(t[w] + 0.1, A["v_mean"][w, CAR], "-", color="#74c0fc", lw=0.9, label="계획 첫 0.1 s(평균)")
    # plan_v[t] = the plan made at decision t-1: its point 4 is the speed 0.5 s after t-1 = at t*0.1 + 0.4
    ax.plot(t[w] + 0.4, A["plan_v"][w, CAR, 4], "-", color="#e8590c", lw=0.9, label="계획의 0.5 s 뒤 속도(그 시각에)")
    for th in t[w][A["hard"][w, CAR].sum(-1) > 0]:
        ax.axvline(th, color="r", lw=1.2)
    ax.set_ylabel("m/s"); ax.grid(alpha=0.3)
    ax.set_title(os.path.basename(d.rstrip("/")).replace(".dump", ""), fontsize=10, loc="left")
axs[0, 0].legend(fontsize=8, ncol=4, loc="upper right")
axs[-1, 0].set_xlabel("s")
fig.savefig(sys.argv[1], dpi=100, bbox_inches="tight")
print(sys.argv[1])
