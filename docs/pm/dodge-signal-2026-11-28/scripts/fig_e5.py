"""실험 5 그림: 갈래별 옆 도달 폭(p90) 대 대가(서 있음, 세게 벽/분). analyze_e5.py의 표(txt)를 읽음. 인자: e5_an.txt 출력.png"""
import sys, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for _f in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
    if any(_f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _f; break
rows = []
for ln in open(sys.argv[1]):
    if ln.startswith("| ") and not ln.startswith("| 갈래") and "---" not in ln:
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        sp = [float(x) for x in c[2].split("/")]
        rows.append((c[0], sp[1], float(c[4].rstrip(" %")), float(re.search(r"\(([\d.]+)\)", c[6]).group(1))))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for nm, p90, st, hw in rows:
    ax[0].scatter(p90, st, s=40); ax[0].annotate(nm, (p90, st), fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax[1].scatter(p90, hw, s=40); ax[1].annotate(nm, (p90, hw), fontsize=8, xytext=(3, 3), textcoords="offset points")
ax[0].set_xlabel("옆 도달 폭 p90 [m] (원본 길까지 최단 거리)"); ax[0].set_ylabel("서 있는 시간 비율 [%] (v<0.3 m/s)")
ax[1].set_xlabel("옆 도달 폭 p90 [m]"); ax[1].set_ylabel("세게 벽 접촉 [/분]")
fig.suptitle("hs43b u900, 이상 실행, 세션 64개 x 90 s: N = 학습 잡음, O<h>s<cm>[g] = 옆 오프셋 목표 h결정마다 새 마디 (g: 따라가기 이득)", fontsize=9)
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=110); print(sys.argv[2])
