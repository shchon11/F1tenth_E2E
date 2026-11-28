"""P2 반증 6단계: 학습 신호와 끼임.
(1) 전달: 접촉의 손실 L이 GAE(gamma, lambda 0.95)로 k 결정 앞(0.3-1.5 s)의 advantage에 닿는 크기 L x (gamma lambda)^k.
    보상별 L은 p2_value의 측정(세션 기록) / 실험 1의 측정.  S 보상에서 critic이 세션 시각·지금 연속·최고 연속을 모르면 손실은
    접촉 순간이 아니라 그 뒤 바퀴 끝들에 '빠진 +1'로 나타남 -> 접촉 결정에 닿는 몫을 세션 기록으로 계산.
(2) 사건 하나로 비키기의 부호를 가리는 데 드는 통과 수: 사건 단위 return 차의 평균/표준편차(효과 크기) -> (2/d)^2.
    지금 보상: 실험 1의 G_0 차 그대로. S/Sg: 사건마다 접촉 표시 차 x (세션에서 뽑은 D) - 시간 대가 x V_t.
(3) 끼임(실험 4): 갈래별 10 s 뒤 진행 차 -> S(할인 없음)·Sg(gamma .995, 접촉 뒤 상태)·지금 보상에서의 값.
출력 p2_signal.txt"""
import os
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
DATA = "/data/pm-p2-check-2026-11-29"          # 중간 자료(큰 배열)는 저장소 밖에
RNG = np.random.default_rng(5)
LOG = open(os.path.join(OUT, "p2_signal.txt"), "w")
GAM, LAM, DT, SESS = 0.995, 0.95, 0.1, 120.0


def say(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)


S = np.load(os.path.join(DATA, "p2_sessions.npy"), allow_pickle=True).item()
CV = np.load(os.path.join(DATA, "p2_value_cv.npy"), allow_pickle=True).item()


def streak_rewards(dirty):
    best = cur = 0
    r = np.zeros(len(dirty))
    for k, d in enumerate(dirty):
        cur = 0 if d else cur + 1
        if cur > best:
            r[k] = cur - best; best = cur
    return r


def dirty_of(row, dt, extra_t=None, hard_only=False):
    ends = np.asarray(row["lap_end"]); st = np.concatenate([[row["t_first"]], ends[:-1]])
    on = row["on"].astype(int)
    k = np.nonzero((on[:, 3:5].sum(1) if hard_only else on[:, :2].sum(1)) > 0)[0]
    t = (k + 0.5) * dt
    if extra_t is not None:
        t = np.append(t, extra_t)
    d = np.zeros(len(ends), bool)
    if len(t):
        i = np.searchsorted(ends, t, side="left"); g = i < len(ends)
        g[g] &= t[g] > st[i[g]]; d[i[g]] = True
    return ends, d


# ---------------------------------------------------------------- (1) propagation
say("==== (1) 접촉 손실이 k 결정 앞 결정의 advantage에 닿는 크기 [바퀴] (critic이 미리 모른다고 둘 때: L x (gamma lambda)^k) ====")
L = {}
for pol in ("hs43b", "scan31b"):
    rows = sum([CV[k] for k in CV if k[0] == pol and k[1] == "ideal"], [])
    for kn in ("any", "hard"):
        L[(pol, "S", kn)] = np.mean([r["res"][kn]["dS"] for r in rows])
        L[(pol, "Sg", kn)] = np.mean([r["res"][kn]["dSg"] for r in rows])
L[("hs43b", "R0", "hard")] = 2.66; L[("scan31b", "R0", "hard")] = 0.61          # dodge-signal 실험 1 (측정)
L[("hs43b", "R0", "any")] = 0.07; L[("scan31b", "R0", "any")] = 0.07            # 스침 한 번의 접촉 비용 (0.82 x 0.7 / 7.5)
ks = (3, 5, 10, 15)
say("  정책 | 보상 | 접촉 | L | " + " | ".join(f"k={k} ({k / 10:.1f} s)" for k in ks))
for (pol, rw, kn), v in sorted(L.items()):
    g = 1.0 if rw == "S" else GAM
    say(f"  {pol} | {rw} | {kn} | {v:.2f} | " + " | ".join(f"{v * (g * LAM) ** k:.3f}" for k in ks))

# critic blind to (clock, streak, best): the loss shows up as missing +1 at later lap ends
say("\n  S/Sg에서 critic이 세션 시각·지금 연속·최고 연속을 모를 때: 손실이 그 뒤 바퀴 끝들의 '빠진 +1'로만 나타남.")
say("  접촉 결정(k=0)과 k 결정 앞에 GAE로 닿는 몫 = sum_j lost_j x (gamma lambda)^((tau_j - t_c)/dt + k)  (세션 기록, 통과마다 세게 한 번 넣음)")
for pol in ("hs43b", "scan31b"):
    for gname, g in (("Sg", GAM), ("S", 1.0)):
        vals = {k: [] for k in (0,) + ks}
        full = []
        for key in [k_ for k_ in S if k_[0] == pol and k_[1] == "ideal"]:
            D = S[key]; dt = D["dt"]
            for row in D["rows"][:64]:
                if not len(row["lap_end"]):
                    continue
                ends, d0 = dirty_of(row, dt, hard_only=True)
                r0 = streak_rewards(d0)
                for pk in row["pass_k"][::3]:
                    tc = (pk + 0.5) * dt
                    _, d1 = dirty_of(row, dt, extra_t=tc, hard_only=True)
                    r1 = streak_rewards(d1)
                    lost = r0 - r1; after = ends > tc
                    if not after.any():
                        continue
                    w = (g * LAM) ** ((ends[after] - tc) / DT)
                    for k in vals:
                        vals[k].append(float((lost[after] * w).sum() * (g * LAM) ** k))
                    full.append(float((lost[after] * g ** ((ends[after] - tc) / DT)).sum()))
        say(f"  {pol} {gname}: 실제 손실(할인 return) 평균 {np.mean(full):.2f} 바퀴 | GAE로 닿는 몫: " +
            " | ".join(f"k={k}: {np.mean(vals[k]):.3f}" for k in vals))

# ---------------------------------------------------------------- (2) passes needed to tell the sign
say("\n==== (2) 비키기 하나의 return 차: 효과 크기 d = 평균/표준편차 (사건 단위), 부호를 2 sd로 가리는 데 드는 통과 수 (2/d)^2 ====")
say("  (완벽하게 짝지은 A/B 비교의 하한. PPO는 작은 탐색 잡음으로 같은 것을 재므로 훨씬 더 듦)")
for pol in ("hs43b", "scan31b"):
    z = dict(np.load(os.path.join(DATA, f"p2_exp1_{pol}.npz")))
    rows = sum([CV[k] for k in CV if k[0] == pol and k[1] == "ideal"], [])
    for a in ("aw3", "aw6", "aw10"):
        s = f"  {pol} {a}:"
        g0 = z[f"W25_{a}_G0"][:, 0] - z["W25_A_G0"].mean(1)
        d = g0.mean() / g0.std()
        s += f" 지금 보상(실험 1 G_0) 평균 {g0.mean():+.4f} sd {g0.std():.3f} d {d:+.3f} -> {(2 / abs(d)) ** 2:,.0f}"
        for rw, key, tkey in (("S", "dS", "S"), ("Sg", "dSg", "Sg")):
            for kn, f in (("any", "all_any"), ("hard", "all_hard")):
                Dv = np.array([r["res"][kn][key] for r in rows]); Tv = np.array([r["tv"][kn][tkey] for r in rows])
                E = len(g0)
                xs = []
                for rep in range(20):
                    r_ = RNG.integers(0, 3, E); di = RNG.integers(0, len(Dv), E)
                    dc = z[f"W25_{a}_{f}"][:, 0] - z[f"W25_A_{f}"][np.arange(E), r_]
                    dtt = z[f"W25_{a}_dt"][:, 0] - z["W25_A_dt"][np.arange(E), r_]
                    xs.append(-dc * Dv[di] - dtt * Tv[di])
                x = np.concatenate(xs)
                d = x.mean() / x.std()
                s += f" | {rw}_{kn} 평균 {x.mean():+.4f} sd {x.std():.3f} d {d:+.3f} -> {(2 / abs(d)) ** 2:,.0f}"
        say(s)

# ---------------------------------------------------------------- (3) stuck
say("\n==== (3) 끼임 (실험 4): 후진 1.5 s(V0.8x15) - 그대로, 10 s 창 ====")
for pol, fns in (("scan31b", ["e4_scan31b_u475.npz", "e4big_scan31b_u475.npz"]), ("hs43b", ["e4_hs43b_u900.npz", "e4big_hs43b_u900.npz"])):
    dprog, dcon, dhard, n = [], [], [], 0
    stuck_left = {"그대로": [], "V0.8x15": []}
    for fn in fns:
        z = np.load(os.path.join("/data/pm-dodge-signal-2026-11-28/ace", fn), allow_pickle=True)
        arms = [str(a) for a in z["arms"]]
        prog = np.nan_to_num(z["prog"].astype(float)); ob = np.nan_to_num(z["onset"][..., 1].astype(float))
        hb = np.nan_to_num(z["hardk"][..., 1].astype(float))
        base_i = [i for i, a in enumerate(arms) if a in ("src", "A")]; rv_i = [i for i, a in enumerate(arms) if a == "V0.8x15"]
        for e in range(prog.shape[0]):
            pb = prog[e, base_i].sum(-1).mean(); pr = prog[e, rv_i].sum(-1).mean()
            dprog.append(pr - pb)
            dcon.append(ob[e, rv_i, 15:].sum(-1).clip(0, 1).mean() - ob[e, base_i, 15:].sum(-1).clip(0, 1).mean())
            dhard.append(hb[e, rv_i, 15:].sum(-1).clip(0, 1).mean() - hb[e, base_i, 15:].sum(-1).clip(0, 1).mean())
            cb = np.cumsum(prog[e, base_i], -1); cr = np.cumsum(prog[e, rv_i], -1)
            stuck_left["그대로"] += list((cb[:, -1] < 3.0)); stuck_left["V0.8x15"] += list((cr[:, -1] < 3.0))
            n += 1
    dprog = np.array(dprog)
    Lap, vcr, Tl = 41.82, 5.7, 7.3
    say(f"  {pol}: 사건 {n}, 10 s 뒤 진행 차 평균 {dprog.mean():+.2f} m (중앙 {np.median(dprog):+.2f}) = 약 {dprog.mean() / vcr:+.2f} s; "
        f"10 s 뒤에도 3 m 못 간 몫 그대로 {np.mean(stuck_left['그대로']) * 100:.0f} % / 후진 {np.mean(stuck_left['V0.8x15']) * 100:.0f} %; "
        f"후진 뒤 상자 접촉 차(약 포함) {np.mean(dcon) * 100:+.0f} %p, 세게 {np.mean(dhard) * 100:+.0f} %p")
    say(f"    S(할인 없음): 시간 값 0.13 바퀴/s x {dprog.mean() / vcr:+.2f} s = {0.13 * dprog.mean() / vcr:+.2f} 바퀴 "
        f"(10 s에서 자름; 그대로 행 중 {np.mean(stuck_left['그대로']) * 100:.0f} %는 더 오래 섬 -> 하한). "
        f"끼인 차는 이미 이번 바퀴가 더럽혀져 있어 후진 뒤 같은 바퀴 안의 재접촉은 0, 다음 바퀴로 넘어가면 1바퀴")

# Sg: the value of time right after a hard contact (rewards resume only after the new streak passes the best)
say("\n  Sg(gamma .995): 세게 닿은 직후 상태에서 1 s의 값 (뒤따르는 S 보상이 '새 연속 > 최고'부터라 늦게 옴) — 세션 기록, 통과마다 세게 한 번 넣고")
for pol in ("hs43b", "scan31b"):
    tv_after, tv_before = [], []
    for key in [k_ for k_ in S if k_[0] == pol and k_[1] == "ideal"]:
        D = S[key]; dt = D["dt"]
        for row in D["rows"][:64]:
            if not len(row["lap_end"]):
                continue
            for pk in row["pass_k"][::3]:
                tc = (pk + 0.5) * dt
                ends, d1 = dirty_of(row, dt, extra_t=tc, hard_only=True)
                r1 = streak_rewards(d1)
                after = ends > tc
                G = lambda sh: float((r1[after] * GAM ** ((ends[after] + sh - tc) / DT) * ((ends[after] + sh) <= SESS)).sum())
                tv_after.append((G(0.0) - G(1.0)))
                _, d0 = dirty_of(row, dt, hard_only=True); r0 = streak_rewards(d0)
                G0 = lambda sh: float((r0[after] * GAM ** ((ends[after] + sh - tc) / DT) * ((ends[after] + sh) <= SESS)).sum())
                tv_before.append(G0(0.0) - G0(1.0))
    say(f"  {pol}: 접촉 없는 상태 1 s 값 {np.mean(tv_before):.3f} 바퀴, 세게 닿은 직후 상태 1 s 값 {np.mean(tv_after):.3f} 바퀴 "
        f"(비 {np.mean(tv_after) / np.mean(tv_before):.2f})")
