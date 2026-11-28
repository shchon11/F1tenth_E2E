"""실험 4 분석 (끼임): clone_lab.py CL_MODE=stuck 기록. 사건 = 원본이 1.5 s 넘게 0.3 m/s 아래이고 상자와 여유 0.45 m(차 중심 기준) 안.
갈래: 그대로(src·A), V<v>x<n>(n 결정 동안 조향 0으로 v m/s 후진, 그 뒤 정책).
- 다시 달림: 사건 뒤 트랙을 따라 앞으로 3 m 넘게 간 첫 시각(창 10 s).  다시 닿음: 후진이 끝난 뒤 5 s 안의 상자 접촉(약한 것 포함 / 세게).
- critic: 사건 순간 값; 3 s 뒤 critic 값 차 대 실제 학습 return 차(갈래 - 그대로).
- 후진이 뽑힐 확률: 선 차에서 첫 단계 속도 구간은 0을 가운데로 대칭(±a x 0.1 s)이라 '첫 단계 속도 < 0' ~ Phi(-m10/sd10)
  (m10 = 정책의 첫 단계 속도 출력 평균, tanh 전; sd10 = 학습 탐색 표준편차 0.4). 1 s 내리 나올 확률 = 결정마다 새 잡음이면 그 10제곱.
인자: 출력접두 라벨=기록.npz[,기록.npz...] ... (같은 라벨의 기록은 갈래 이름별로 모음)"""
import sys, os, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dlib import returns, boot, wilson  # noqa: E402

OUT = sys.argv[1]
LOG = open(OUT + ".txt", "w")


def say(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)


def Phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


for spec in sys.argv[2:]:
    lab, files = spec.split("=", 1)
    P = {}                                   # arm kind -> lists of per (event, row) values
    ev_meta = []
    for fn in files.split(","):
        D = dict(np.load(fn, allow_pickle=True))
        arms = [str(a) for a in D["arms"]]
        if D["r"].ndim < 3 or D["r"].shape[0] == 0:
            continue
        E, K, H = D["r"].shape
        G, _ = returns(D)
        cum = np.cumsum(np.nan_to_num(D["prog"].astype(float)), 2)
        v = D["v"].astype(float)
        onb = np.nan_to_num(D["onset"][..., 1]); hb = np.nan_to_num(D["hardk"][..., 1])
        sd10 = float(D["sig10"])
        for e in range(E):
            ev_meta.append((D["V"][e, 0, 0], Phi(-float(D["m10"][e, 0, 0]) / sd10), float(D["m10"][e, 0, 0])))
        for i, a in enumerate(arms):
            kind = "그대로" if a in ("src", "A") else a
            n_rev = int(a.split("x")[1]) if a.startswith("V") else 0
            go = cum[:, i, :] > 3.0
            first = np.where(go.any(1), go.argmax(1), 10 ** 6)
            d = P.setdefault(kind, dict(first=[], selfrev=[], con=[], hcon=[], G0=[], V30=[], G30=[], H=H))
            d["first"] += list(first)
            d["selfrev"] += list((v[:, i, :] < -0.2).any(1))
            w0, w1 = n_rev, min(H, n_rev + 50)
            d["con"] += list(onb[:, i, w0:w1].sum(1) > 0); d["hcon"] += list(hb[:, i, w0:w1].sum(1) > 0)
            d["G0"] += list(G[:, i, 0]); d["V30"] += list(D["V"][:, i, 30]); d["G30"] += list(G[:, i, 30])
    if not ev_meta:
        say(f"\n==== {lab}: 끼임 사건 0개 ===="); continue
    m = np.array(ev_meta)
    say(f"\n==== {lab}: 끼임 사건 {len(m)}개 (같은 자리에서 다시 잡힌 사건 포함) ====")
    say(f"사건 순간 원본: critic 값 중앙 {np.median(m[:, 0]):.3f} 바퀴 (사분위 {np.percentile(m[:, 0], 25):.3f}-{np.percentile(m[:, 0], 75):.3f}), "
        f"첫 단계 속도 출력 평균 중앙 {np.median(m[:, 2]):+.2f}, 후진이 뽑힐 확률 중앙 {np.median(m[:, 1]) * 100:.3f} % "
        f"(최대 {np.max(m[:, 1]) * 100:.2f} %), 1 s(10결정) 내리 {np.median(m[:, 1]) ** 10:.1e}")
    say("| 갈래 | 행-사건 | 10 s 안 다시 달림 | 5 s 안 | 다시 달린 시각 중앙 s | 스스로 후진한 비율 | 후진 끝 5 s 안 상자 접촉 / 세게 | 학습 return G_0 [바퀴] | 3 s 뒤 critic 값 |")
    say("|---|---|---|---|---|---|---|---|---|")
    for k, d in P.items():
        f = np.array(d["first"]); H = d["H"]
        r10 = wilson(int((f < H).sum()), len(f)); r5 = wilson(int((f < 50).sum()), len(f))
        tmed = np.median(f[f < H]) / 10 if (f < H).any() else np.nan
        g0 = boot(np.array(d["G0"], float))
        say(f"| {k} | {len(f)} | {r10[0] * 100:.0f} % [{r10[1] * 100:.0f}-{r10[2] * 100:.0f}] | {r5[0] * 100:.0f} % [{r5[1] * 100:.0f}-{r5[2] * 100:.0f}] | {tmed:.1f} | "
            f"{np.mean(d['selfrev']) * 100:.0f} % | {np.mean(d['con']) * 100:.0f} % / {np.mean(d['hcon']) * 100:.0f} % | "
            f"{g0[0]:.3f} [{g0[1]:.3f}, {g0[2]:.3f}] | {np.nanmean(d['V30']):.3f} |")
    if "그대로" in P:
        base = P["그대로"]
        for k, d in P.items():
            if k == "그대로":
                continue
            say(f"  {k} - 그대로(평균 비교): 학습 return {np.nanmean(d['G0']) - np.nanmean(base['G0']):+.3f} 바퀴, 3 s 뒤 critic 값 차 "
                f"{np.nanmean(d['V30']) - np.nanmean(base['V30']):+.3f} vs 실제 return 차 {np.nanmean(d['G30']) - np.nanmean(base['G30']):+.3f}")
