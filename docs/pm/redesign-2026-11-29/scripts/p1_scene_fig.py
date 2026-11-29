"""채점 시험 기록(exam_record npz) 한 세션의 주행 그림: 지도, 상자(치우기 전), 주행 궤적(치우기 전 파랑·뒤 회색), 접촉 자리
(세게: 벽 빨강 X · 상자 주황 X; 스침: 작은 점). 대표 세션 = 상자가 있던 세션 중 세게 닿은 적이 있는 세션들에서 세게 닿은 수가 중앙값인 첫 세션(없으면 전체에서; 인자로 줄 수도 있음).
인자: 기록.npz 출력.png [제목] [세션 번호]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "research", "plan-output-2026-11-01",
                                "tools"))
from rec_lib import Rec, plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402

for _f in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
    if any(_f == x.name for x in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = _f
        break


def main():
    fn, out = sys.argv[1], sys.argv[2]
    title = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(fn)
    R = Rec(fn)
    T, B = R.rs.shape
    hard = R.d[..., 3:6].sum(-1)                                   # (T, B) new hard contacts
    boxed = (R.sid[0] >= 0).any(-1)
    nh = hard.sum(0)
    if len(sys.argv) > 4:
        b = int(sys.argv[4])
    else:
        cand = np.flatnonzero(boxed) if boxed.any() else np.arange(B)
        hit = cand[nh[cand] > 0]
        if hit.size:                                               # contacts are what the picture is for: a session with some
            cand = hit
        med = np.median(nh[cand])
        b = int(cand[np.argmin(np.abs(nh[cand] - med))])
    rm_t = float(R.z["rm_t"]) if "rm_t" in R.z.files else 60.0
    k_rm = int(rm_t / R.dt)
    tid = int(R.tid[0, b])
    fig, ax = plt.subplots(figsize=(9, 9))
    R.draw_map(ax, tid)
    for P in R.boxes(0, b):
        ax.add_patch(Polygon(P, closed=True, fc="#d2a679", ec="k", zorder=4))
    st = R.st[:, b, :2].astype(float)
    jump = np.r_[False, np.linalg.norm(np.diff(st, axis=0), axis=1) > 1.0]   # restarts: break the line
    for seg_lo, seg_hi, col in ((0, min(k_rm, T), "#1971c2"), (min(k_rm, T), T + 1, "#adb5bd")):
        xy = st[seg_lo:seg_hi].copy()
        xy[jump[seg_lo:seg_hi]] = np.nan
        ax.plot(xy[:, 0], xy[:, 1], "-", color=col, lw=0.8, zorder=5)
    for c, (col, lab) in enumerate((("#e03131", "벽"), ("#e8890c", "상자"))):
        k = np.flatnonzero(R.d[:, b, 3 + c] > 0)
        ax.plot(st[k + 1, 0], st[k + 1, 1], "x", color=col, ms=9, mew=2.2, zorder=7, label=f"세게 닿음 {lab} {len(k)}")
        k = np.flatnonzero(R.d[:, b, c] > 0)
        ax.plot(st[k + 1, 0], st[k + 1, 1], ".", color=col, ms=4, zorder=6, label=f"닿음 {lab} {len(k)}")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"{title}\n세션 {b} (세게 닿음 {int(nh[b])}; 전체 세션 중앙값 {np.median(nh):.0f}, 세게 닿은 세션 {int((nh > 0).sum())}/{B}) · 파랑 = {rm_t:.0f} s 치우기 전, 회색 = 뒤",
                 fontsize=10)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(out, "session", b)


if __name__ == "__main__":
    main()
