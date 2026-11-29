"""그림: 대회 bag 깨끗한 구간 한 토막(10 s) -- 명령, 실제, 모형(지금 학습 값 / 대회 bag 맞춤 / 예전 값). 인자: 출력폴더 [구간 번호] [시작 s]"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_race_speed import sim, DT  # noqa: E402
for _f in ("NanumGothic", "Noto Sans CJK KR"):
    if any(_f == x.name for x in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = _f; break
OUT = sys.argv[1]; i = int(sys.argv[2]) if len(sys.argv) > 2 else 0; t0 = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
Z = np.load(os.path.join(OUT, "race_segs.npz")); R = json.load(open(os.path.join(OUT, "race_speed_fit.json")))
t, cmd, v = Z[f"{i}_t"], Z[f"{i}_cmd"], Z[f"{i}_v"]
fit = next(val["params"] for k, val in R["sets"].items() if k.startswith("race fit all"))
fig, ax = plt.subplots(figsize=(13, 4.5))
w = (t >= t[0] + t0) & (t <= t[0] + t0 + 10)
ax.plot(t[w], cmd[w], color="#adb5bd", lw=1.2, label="명령(/commands/motor/speed)")
ax.plot(t[w], v[w], "k-", lw=2, label="실제(VESC ERPM)")
for lab, p, col in (("지금 학습 값 0.06 / 3.4·3.3 / 0.056", [0.06, 3.4, 3.3, 0.056], "#e8590c"),
                    (f"대회 bag 맞춤 {fit[0]:.3f} / {fit[1]:.1f}·{fit[2]:.1f} / {fit[3]:.3f}", fit, "#1971c2"),
                    ("예전 값 0.02 / 3·4 / 0.08", [0.02, 3.0, 4.0, 0.08], "#2f9e44")):
    m = sim(cmd, v[0], p[0], p[1], p[2], p[3], p[3], DT)
    ax.plot(t[w], m[w], "--", color=col, lw=1.4, label=lab)
ax.set_xlabel("bag 시각 [s]"); ax.set_ylabel("m/s"); ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=2)
ax.set_title(f"대회 bag {R['windows'][i]['bag'][-15:]} 깨끗한 구간 -- 속도 응답 모형 비교", fontsize=10)
fn = os.path.join(OUT, f"race_speed_seg{i}.png"); fig.savefig(fn, dpi=105, bbox_inches="tight"); print(fn)
