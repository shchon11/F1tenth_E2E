"""헤어핀 진입의 시간 기록: 스핀 사건 하나(새 프로필)와 같은 코너를 지난 옛 물리 주행 하나를 나란히.
python fig_event.py RUN_NEW RUN_OLD -> figs/hairpin_event.png + 표준 출력에 수치
요구 속도 = MAP 속도 명령(앱 '요구'), 화면 속도 = 차체 앞방향 속도 vx(앱 HUD), 실제 속력 = sqrt(vx²+vy²)."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "/home/shchon11/F1tenth_E2E/docs/pm/app-drive-diag-2026-11-29/scripts")
import analyze as AN

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
R = "/data/pm-app-drive-diag-2026-11-29/runs/"
HP = np.array([-4.6, -5.4])            # the bottom-left hairpin of the video (lab session: stops at (-4.7, -5.0) .. (-4.6, -6.1))


def load(nm):
    return dict(np.load(R + nm + ".npz"))


def pick(D, spin=True):
    """(car, k) of the first pass by the hairpin: with a spin (|beta| > 45 deg within 1 m of HP) or the plain pass"""
    for i in range(D["t"].shape[0]):
        x, y, vx, vy = D["x"][i], D["y"][i], D["vx"][i], D["vy"][i]
        beta = np.degrees(np.arctan2(vy, np.maximum(np.abs(vx), 0.3)))
        near = np.hypot(x - HP[0], y - HP[1]) < 1.2
        cand = np.where(near & (D["t"][i] > 12) & ((np.abs(beta) > 45) if spin else (np.hypot(vx, vy) > 2)))[0]
        if len(cand):
            return i, int(cand[0])
    return None


def series(D, i, k, pre=1.6, post=1.0):
    dt = float(D["t"][0, 1] - D["t"][0, 0])
    a, b = max(0, k - int(pre / dt)), min(D["t"].shape[1], k + int(post / dt))
    g = lambda n: D[n][i, a:b]
    t = g("t") - D["t"][i, k]
    vx, vy = g("vx"), g("vy")
    return dict(t=t, cmd_v=g("cmd_v"), vx=vx, speed=np.hypot(vx, vy), ax=g("ax"), ay=g("ay"), cmd_st=np.degrees(g("cmd_steer")),
                st=np.degrees(g("steer")), beta=np.degrees(np.arctan2(vy, np.maximum(np.abs(vx), 0.3))), wz=g("wz"),
                wall=AN.wall_dist(g("x"), g("y")), sev=g("c_sev") * (g("on_wall") > 0), x=g("x"), y=g("y"), lat=g("lat_acc"))


new_nm, old_nm = sys.argv[1], sys.argv[2]
Dn, Do = load(new_nm), load(old_nm)
pn = pick(Dn, True)
po = pick(Do, False)
Sn = series(Dn, *pn)
# the old run: align on the same spot (closest approach to the new event's spin point)
i_o = po[0]
d = np.hypot(Do["x"][i_o] - Sn["x"][np.argmin(np.abs(Sn["t"]))], Do["y"][i_o] - Sn["y"][np.argmin(np.abs(Sn["t"]))])
d[Do["t"][i_o] < 12] = 1e9
So = series(Do, i_o, int(np.argmin(d)))
fig, axs = plt.subplots(5, 2, figsize=(13, 13), sharex=True)
for col, (S, title) in enumerate(((Sn, f"새 기본 프로필 ({new_nm}, 차 {pn[0]})"), (So, f"옛 물리 params.py ({old_nm}, 차 {i_o})"))):
    a = axs[:, col]
    a[0].plot(S["t"], S["cmd_v"], label="요구 속도(MAP 명령)"); a[0].plot(S["t"], S["vx"], label="화면 속도 vx")
    a[0].plot(S["t"], S["speed"], "--", label="실제 속력"); a[0].set_ylabel("m/s"); a[0].legend(fontsize=8); a[0].set_title(title, fontsize=10)
    a[1].plot(S["t"], S["ax"], label="종가속 ax"); a[1].plot(S["t"], S["ay"], label="횡가속 ay")
    a[1].axhline(-5.0, color="k", lw=0.6, ls=":"); a[1].text(S["t"][0], -4.6, "제동 한계 -5.0", fontsize=7)
    a[1].set_ylabel("m/s²"); a[1].legend(fontsize=8)
    a[2].plot(S["t"], S["cmd_st"], label="조향 명령"); a[2].plot(S["t"], S["st"], label="실제 조향각")
    a[2].axhline(24.0, color="k", lw=0.6, ls=":"); a[2].axhline(-24.0, color="k", lw=0.6, ls=":"); a[2].set_ylabel("deg"); a[2].legend(fontsize=8)
    a[3].plot(S["t"], S["beta"], label="차체 미끄럼각 β [deg]"); a[3].plot(S["t"], np.degrees(S["wz"]) / 10, label="요레이트 [deg/s ÷10]")
    a[3].set_ylabel("deg"); a[3].legend(fontsize=8)
    a[4].plot(S["t"], S["wall"], label="벽까지 거리(무게중심)"); a[4].set_ylabel("m"); a[4].set_xlabel("s (0 = 기준 시점)")
    hit = S["sev"] > 0
    if hit.any():
        a[4].scatter(S["t"][hit], S["wall"][hit], color="r", zorder=3, label="벽 접촉 시작")
    a[4].legend(fontsize=8)
fig.tight_layout()
out = "/home/shchon11/F1tenth_E2E/docs/pm/app-drive-diag-2026-11-29/figs/hairpin_event.png"
fig.savefig(out, dpi=100)
print(out)
for nm, S in (("new", Sn), ("old", So)):
    m = (S["t"] > -1.2) & (S["t"] < 0.05)
    print(nm, "max vx-cmd_v before %.2f m/s" % float((S["vx"] - S["cmd_v"])[m].max()),
          "| min ax %.2f" % float(S["ax"][m].min()), "| cmd steer max |%.1f| deg" % float(np.abs(S["cmd_st"][m]).max()),
          "| steer max |%.1f|" % float(np.abs(S["st"][m]).max()), "| ay max |%.1f|" % float(np.abs(S["ay"][m]).max()),
          "| beta at 0: %.1f" % float(S["beta"][np.argmin(np.abs(S["t"]))]), "| min wall %.2f" % float(S["wall"].min()),
          "| speed at -0.6s %.2f" % float(S["speed"][np.argmin(np.abs(S["t"] + 0.6))]),
          "| cmd_v at -0.6s %.2f" % float(S["cmd_v"][np.argmin(np.abs(S["t"] + 0.6))]))
    # required deceleration of the command: the steepest drop of cmd_v over 0.3 s in the window
    cv = S["cmd_v"]; dt = float(S["t"][1] - S["t"][0]); w = int(0.3 / dt)
    drops = [(cv[j] - cv[j + w]) / 0.3 for j in range(len(cv) - w) if S["t"][j] < 0]
    print("   steepest commanded deceleration over 0.3 s: %.1f m/s²" % max(drops))
