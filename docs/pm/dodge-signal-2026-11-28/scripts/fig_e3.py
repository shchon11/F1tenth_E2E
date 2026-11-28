"""실험 3 그림: analyze_e3.py 표(txt 두 개)에서 세게 닿은 상자/세션과 간 거리 차이. 인자: 출력.png 라벨=표.txt ..."""
import sys, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for _f in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
    if any(_f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _f; break
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for j, spec in enumerate(sys.argv[2:]):
    lab, fn = spec.split("=")
    rows = [ln for ln in open(fn) if ln.startswith("| ") and "---" not in ln and not ln.startswith("| 조건")][:3]
    nm, hp, lo, hi, dd = [], [], [], [], []
    for ln in rows:
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) < 6 or "[" not in c[3]:
            continue
        nm.append(c[0]); m = re.findall(r"[-+]?\d*\.\d+", c[3]); hp.append(float(m[0])); lo.append(float(m[1])); hi.append(float(m[2]))
        dd.append(float(re.findall(r"[-+]?\d*\.\d+", c[2])[0]))
    x = np.arange(len(nm)) + 0.35 * j
    ax[0].bar(x, hp, 0.33, yerr=[np.array(hp) - lo, np.array(hi) - hp], capsize=3, label=lab)
    ax[1].bar(x, dd, 0.33, label=lab)
    ax[0].set_xticks(np.arange(len(nm)) + 0.17); ax[0].set_xticklabels(nm); ax[1].set_xticks(np.arange(len(nm)) + 0.17); ax[1].set_xticklabels(nm)
ax[0].set_ylabel("세게 닿은 상자 / 상자 세션 (2-60 s)"); ax[1].set_ylabel("간 거리 차 [m / 58 s] (기준 대비)")
ax[0].legend(); ax[1].legend(); fig.suptitle("속도 상한 5.5 m/s (트랙을 따라 앞 10 m에 상자), 이상 실행 exam3 128세션", fontsize=9)
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=110); print(sys.argv[1])
