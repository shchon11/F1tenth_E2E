"""P2 반증 7단계: 통과당 접촉 확률(세션 기록)과 '비키기가 상자 접촉을 모두 없앨 때 낼 수 있는 시간'의 손익분기,
보상별 접촉 한 번 값의 요약, 그림 p2_fig.png.
손익분기 dt* = p_pass x D / V_t  (p_pass: 통과 창 -0.3..+2.2 s 안에 상자 접촉이 있는 통과의 몫, D: 접촉 한 번의 값, V_t: 1 s의 값)"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for _f in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
    if any(_f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _f; break
plt.rcParams["axes.unicode_minus"] = False
OUT = os.path.dirname(os.path.abspath(__file__))
DATA = "/data/pm-p2-check-2026-11-29"          # 중간 자료(큰 배열)는 저장소 밖에
LOG = open(os.path.join(OUT, "p2_summary.txt"), "w")
S = np.load(os.path.join(DATA, "p2_sessions.npy"), allow_pickle=True).item()
CV = np.load(os.path.join(DATA, "p2_value_cv.npy"), allow_pickle=True).item()
TAB = np.load(os.path.join(DATA, "p2_value_tab.npy"), allow_pickle=True).item()


def say(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)


def pass_rates(keys):
    n = a = h = 0
    for key in keys:
        D = S[key]; dt = D["dt"]
        for row in D["rows"]:
            on = row["on"].astype(int)
            for pk in row["pass_k"]:
                lo, hi = max(0, pk - 3), pk + 22
                n += 1; a += on[lo:hi, 1].sum() > 0; h += on[lo:hi, 4].sum() > 0
    return a / n, h / n, n


R0D = {("hs43b", "hard"): 2.66, ("scan31b", "hard"): 0.61, ("hs43b", "any"): 0.07, ("scan31b", "any"): 0.07}
say("==== 통과당 상자 접촉 확률과 '상자 접촉을 모두 없애는 비키기'가 낼 수 있는 시간 [ms] (손익분기 dt* = p x D / V_t) ====")
say("  (R0의 D: 실험 1 측정 -- hs43b 세게 2.66(끊김), scan31b 세게 0.61, 스침 0.07; V_t: 세션 기록)")
say("  정책 | 조건 | 통과 수 | p 약 포함 % | p 세게 % | 보상 | D any / hard | V_t | dt* any / hard [ms]")
for pol in ("hs43b", "scan31b"):
    for cond in ("ideal", "real"):
        keys = [k for k in S if k[0] == pol and k[1] == cond]
        pa, ph, n = pass_rates(keys)
        rows = sum([CV[k] for k in CV if k[0] == pol and k[1] == cond], [])
        for rw in ("S", "Sg", "R0"):
            if rw == "R0":
                Da, Dh = R0D[(pol, "any")], R0D[(pol, "hard")]
                Vt = np.mean([r["tv"]["R0"] for r in rows])
                Vta = Vth = Vt
            else:
                key = "dS" if rw == "S" else "dSg"
                Da = np.mean([r["res"]["any"][key] for r in rows]); Dh = np.mean([r["res"]["hard"][key] for r in rows])
                Vta = np.mean([r["tv"]["any"][rw] for r in rows]); Vth = np.mean([r["tv"]["hard"][rw] for r in rows])
            # for R0, 'any' break-even uses hard share at the hard price and the rest at the graze price
            if rw == "R0":
                ga = (ph * Dh + (pa - ph) * Da) / Vta
            else:
                ga = pa * Da / Vta
            gh = ph * Dh / Vth
            say(f"  {pol} | {cond} | {n} | {pa * 100:.2f} | {ph * 100:.2f} | {rw} | {Da:.2f} / {Dh:.2f} | {Vta:.3f} | {ga * 1000:.0f} / {gh * 1000:.0f}")

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
cols = {"S": "#1f77b4", "Sg": "#2ca02c", "R0": "#d62728"}
for j, pol in enumerate(("hs43b", "scan31b")):
    rows = sum([CV[k] for k in CV if k[0] == pol and k[1] == "ideal"], [])
    laps = np.array([r["lap"] for r in rows])
    for rw, key in (("S", "dS"), ("Sg", "dSg"), ("R0", "dR0")):
        v = np.array([r["res"]["hard"][key] for r in rows])
        xs = [i for i in range(1, 9) if (laps == i).sum() > 20]
        ax[0].plot(xs, [v[laps == i].mean() for i in xs], "-o" if j == 0 else "--s", color=cols[rw],
                   label=f"{pol} {'S(할인 없음)' if rw == 'S' else ('S, gamma .995' if rw == 'Sg' else '지금 보상(접촉 뒤 시간 손실 제외)')}")
ax[0].set_xlabel("세게 닿은 바퀴 (상자 있는 동안)"); ax[0].set_ylabel("잃는 return [바퀴]"); ax[0].set_title("접촉 한 번의 값 (세션 기록 ideal, 시드 4개)", fontsize=10)
ax[0].legend(fontsize=6.5)
# panel 2: expected session return difference per arm (analytic, with CIs)
names = [("S_any", "S 약 포함"), ("S_hard", "S 세게"), ("Sg_any", "Sg 약 포함 (x10)"), ("Sg_hard", "Sg 세게 (x10)"), ("R0_exp1", "지금 보상 (x10)")]
arms = ("aw3", "aw6", "aw10")
for j, pol in enumerate(("hs43b", "scan31b")):
    for i, (k, lab) in enumerate(names):
        sc = 10 if (k.startswith("Sg") or k.startswith("R0")) else 1
        for a_i, a in enumerate(arms):
            v = TAB[pol][a][k] * sc
            x = i + 0.12 * (a_i - 1) + (0.45 if j else 0) * 0
            xx = i * 2 + j + 0.22 * (a_i - 1)
            ax[1].errorbar([xx], [v[0]], yerr=[[v[0] - np.percentile(v[1:], 2.5)], [np.percentile(v[1:], 97.5) - v[0]]], fmt="o",
                           color=["#9ecae1", "#3182bd", "#08519c"][a_i] if j == 0 else ["#fdae6b", "#e6550d", "#a63603"][a_i], ms=4, capsize=2)
ax[1].axhline(0, color="k", lw=0.6)
ax[1].set_xticks([i * 2 + 0.5 for i in range(len(names))]); ax[1].set_xticklabels([n[1] for n in names], fontsize=7.5, rotation=15)
ax[1].set_ylabel("갈래 - 그대로 [바퀴]"); ax[1].set_title("비키기의 기대 return 차 (파랑 hs43b, 주황 scan31b; 점 3개 = 0.3/0.6/1.0 s)\nS: 세션당, Sg·지금 보상: 통과 결정당 x10", fontsize=9)
# panel 3: break-even
pr = np.linspace(0, 0.03, 50)
for rw, D_, Vt, ls in (("S", 3.5, 0.13, "-"), ("Sg", 1.6, 0.12, "--"), ("R0 scan31b 세게", 0.61, 0.124, ":"), ("R0 hs43b 세게(끊김)", 2.66, 0.126, "-.")):
    ax[2].plot(pr * 100, pr * D_ / Vt * 1000, ls, label=f"{rw}: D {D_} 바퀴")
for pol, c in (("hs43b", "#3182bd"), ("scan31b", "#e6550d")):
    z = dict(np.load(os.path.join(DATA, f"p2_exp1_{pol}.npz")))
    for a, mk in zip(arms, ("o", "s", "^")):
        dp = -(z[f"W25_{a}_all_hard"][:, 0] - z["W25_A_all_hard"].mean(1)).mean()
        dpt = -(z[f"W25_{a}_t_any"][:, 0] - z["W25_A_t_any"].mean(1)).mean()
        dtm = (z[f"W25_{a}_dt"][:, 0].mean() - z["W25_A_dt"].mean()) * 1000
        ax[2].plot([dp * 100], [dtm], mk, color=c, ms=7, label=f"{pol} {a}: 모든 세게 접촉 감소")
        ax[2].plot([dpt * 100], [dtm], mk, color=c, ms=7, mfc="none", label=f"{pol} {a}: 표적 상자 접촉(약 포함) 감소만")
ax[2].axvline(0, color="k", lw=0.5)
ax[2].set_xlabel("통과당 줄어드는 접촉 확률 [%p]"); ax[2].set_ylabel("비키기의 시간 대가 [ms]")
ax[2].set_title("선 위쪽 = 손해. 점 = 실험 1의 비키기 (채운 점: 벽 포함 모든 세게, 빈 점: 표적 상자만)", fontsize=8.5)
ax[2].legend(fontsize=5.5, ncol=2); ax[2].set_xlim(-3.5, 3.2); ax[2].set_ylim(0, 320)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "p2_fig.png"), dpi=110)
say("\n그림 p2_fig.png")
