"""P2 반증 4단계 (ii) 몬테카를로: 세션 기록(ideal, 시드 4개 x 128)을 뼈대로, 상자 통과마다 실험 1의 사건 하나를 뽑아
'그대로' 행(A 3행 중 하나)과 갈래 행의 2.5 s 통과 창 결과(모든 벽·상자 접촉, 약하게 포함 / 세게)와 시간 대가를 그대로 넣는다.
기록의 접촉 가운데 통과 창(-0.3..+2.2 s) 안의 것은 빼고(합성으로 바꿈), 밖의 것(대부분 치운 뒤 벽)은 둔다.
시간 대가는 통과 시각 뒤의 바퀴 끝을 모두 민다(120 s를 넘는 바퀴는 버리고, 기록 밖 한 바퀴를 중앙 바퀴 시간으로 덧붙여 당겨지는 경우도 셈).
갈래: aw3/aw6/aw10, 그리고 '이상화'(갈래의 표적 상자 결과 + 그대로 행의 벽·다른 상자 결과 + 갈래의 시간 대가) -- 비키기가
벽을 더 건드리지 않는다고 쳤을 때의 상한.
같은 뽑기를 그대로/갈래가 함께 씀(공통 난수). 반복마다 실험 1 사건 bootstrap + 세션 배치 군집 bootstrap.
출력: p2_mc.txt"""
import os
import sys
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
DATA = "/data/pm-p2-check-2026-11-29"          # 중간 자료(큰 배열)는 저장소 밖에
sys.path.insert(0, OUT)
RNG = np.random.default_rng(777)
LOG = open(os.path.join(OUT, "p2_mc.txt"), "w")
SESS, WIN = 120.0, (-0.3, 2.2)
W_LIST = (0.5, 2.0, 5.0)
NREP = int(os.environ.get("MC_NREP", "300"))


def say(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)


S = np.load(os.path.join(DATA, "p2_sessions.npy"), allow_pickle=True).item()
ARMS = ("aw3", "aw6", "aw10")


def prep(pol):
    out = []
    for key in [k for k in S if k[0] == pol and k[1] == "ideal"]:
        D = S[key]; dt = D["dt"]
        for row in D["rows"]:
            if not len(row["lap_end"]) or row["rs"]:
                continue
            on = row["on"].astype(int)
            k = np.nonzero(on[:, :2].sum(1) > 0)[0]
            ct = (k + 0.5) * dt; hard = on[k, 3:5].sum(1) > 0
            tp = (row["pass_k"] + 0.5) * dt
            inw = np.zeros(len(ct), bool)
            for t in tp:
                inw |= (ct >= t + WIN[0]) & (ct <= t + WIN[1])
            ends = np.asarray(row["lap_end"], float); lapt = np.asarray(row["lap_t"], float)
            Tm = float(np.median(lapt))
            ends = np.append(ends, ends[-1] + Tm); lapt = np.append(lapt, Tm)          # one lap past the record
            out.append(dict(layout=row["layout"], tf=row["t_first"], ends=ends, lapt=lapt, ct=ct[~inw], ch=hard[~inw],
                            tp=tp, raw_S=None))
    return out


def score(tf, ends, lapt, ct, ch):
    """S (any, hard), best clean lap (any, hard) for laps ending <= SESS"""
    ok = ends <= SESS
    e, lt = ends[ok], lapt[ok]
    if not len(e):
        return 0, 0, np.nan, np.nan
    st = np.concatenate([[tf], e[:-1]])
    res = []
    for m in (np.ones(len(ct), bool), ch):
        t = ct[m]
        dirty = np.zeros(len(e), bool)
        if len(t):
            i = np.searchsorted(e, t, side="left")
            good = (i < len(e))
            good[good] &= t[good] > st[i[good]]
            dirty[i[good]] = True
        best = cur = 0
        for d in dirty:
            cur = 0 if d else cur + 1
            best = max(best, cur)
        cl = lt[~dirty]
        res.append((best, cl.min() if len(cl) else np.nan))
    return res[0][0], res[1][0], res[0][1], res[1][1]


def run_session(s, fa, fh, dts, dmean=0.0):
    """fa, fh: (npass,) synthetic contact flags at the passes; dts (npass,) delays [s] at the passes (they move the lap ends);
    dmean: the arm's MEAN delay, added to the lap times of the laps holding a pass (per-event noise would otherwise lower the
    best lap by the minimum of noisy lap times -- an artefact)"""
    tp = s["tp"]
    sh_e = np.zeros(len(s["ends"])); sh_c = np.zeros(len(s["ct"]))
    lapt = s["lapt"].copy()
    for t, d in zip(tp, dts):
        sh_e += d * (s["ends"] > t); sh_c += d * (s["ct"] > t)
        j = np.searchsorted(s["ends"], t)
        if j < len(lapt):
            lapt[j] += dmean
    ends = s["ends"] + sh_e
    # synthetic contacts at the pass times (shifted by the delays before them)
    cum = np.cumsum(np.concatenate([[0.0], dts[:-1]])) if len(dts) else np.zeros(0)
    tsyn = tp + cum + 0.05
    m = fa | fh
    ct = np.concatenate([s["ct"] + sh_c, tsyn[m]]); ch = np.concatenate([s["ch"], fh[m]])
    return score(s["tf"], ends, lapt, ct, ch)


for pol in ("hs43b", "scan31b"):
    z = dict(np.load(os.path.join(DATA, f"p2_exp1_{pol}.npz")))
    E = int(z["E"])
    W = 25
    A_any, A_hard, A_dt = z[f"W{W}_A_all_any"], z[f"W{W}_A_all_hard"], z[f"W{W}_A_dt"]          # (E, 3)
    A_oth_any = np.maximum(z[f"W{W}_A_o_any"], z[f"W{W}_A_w_any"]); A_oth_hard = np.maximum(z[f"W{W}_A_o_hard"], z[f"W{W}_A_w_hard"])
    X = {a: dict(any=z[f"W{W}_{a}_all_any"][:, 0], hard=z[f"W{W}_{a}_all_hard"][:, 0], dt=z[f"W{W}_{a}_dt"][:, 0],
                 t_any=z[f"W{W}_{a}_t_any"][:, 0], t_hard=z[f"W{W}_{a}_t_hard"][:, 0]) for a in ARMS}
    SS = prep(pol)
    lay = np.array([s["layout"] for s in SS]); ul = np.unique(lay)
    say(f"\n==== {pol}: 세션 {len(SS)}, 통과/세션 {np.mean([len(s['tp']) for s in SS]):.1f}, 반복 {NREP} ====")
    # sanity: the record itself (no synthetic contacts, real in-window contacts restored) vs the A-synthetic sessions
    names = ["A"] + list(ARMS) + [f"{a}_ideal" for a in ARMS]
    recS = []
    for key in [k for k in S if k[0] == pol and k[1] == "ideal"]:
        for row in S[key]["rows"]:
            if not len(row["lap_end"]) or row["rs"]:
                continue
            on = row["on"].astype(int); k = np.nonzero(on[:, :2].sum(1) > 0)[0]
            recS.append(score(row["t_first"], np.asarray(row["lap_end"]), np.asarray(row["lap_t"]), (k + 0.5) * S[key]["dt"],
                              on[k, 3:5].sum(1) > 0))
    recS = np.array(recS, float)
    say(f"  기록 그대로의 세션 평균: 연속(약 포함) {recS[:, 0].mean():.2f}, 연속(세게) {recS[:, 1].mean():.2f}, 최고 무충돌 랩 {np.nanmean(recS[:, 2]):.3f} s")
    REP = {n: [] for n in names}
    for rep in range(NREP):
        ei = RNG.integers(0, E, E)
        ls = RNG.choice(ul, len(ul))
        si = np.concatenate([np.nonzero(lay == l_)[0] for l_ in ls])
        acc = {n: np.zeros(4) for n in names}
        cnt = 0
        for i in si:
            s = SS[i]; n = len(s["tp"])
            e = ei[RNG.integers(0, E, n)]; r = RNG.integers(0, 3, n)
            a_any, a_hard, a_dt = A_any[e, r] > 0, A_hard[e, r] > 0, A_dt[e, r]
            base = run_session(s, a_any, a_hard, a_dt)
            acc["A"] += np.nan_to_num(np.array(base, float), nan=30.0)
            for a in ARMS:
                x = X[a]
                v = run_session(s, x["any"][e] > 0, x["hard"][e] > 0, x["dt"][e], x["dt"].mean() - A_dt.mean())
                acc[a] += np.nan_to_num(np.array(v, float), nan=30.0)
                fa = (x["t_any"][e] > 0) | (A_oth_any[e, r] > 0); fh = (x["t_hard"][e] > 0) | (A_oth_hard[e, r] > 0)
                v = run_session(s, fa, fh, x["dt"][e], x["dt"].mean() - A_dt.mean())
                acc[f"{a}_ideal"] += np.nan_to_num(np.array(v, float), nan=30.0)
            cnt += 1
        for nm in names:
            REP[nm].append(acc[nm] / cnt)
        if rep in (0, 9, 49) or (rep + 1) % 100 == 0:
            print(f"  {pol} 반복 {rep + 1}/{NREP}", flush=True)
    R = {n: np.array(v) for n, v in REP.items()}                    # (NREP, 4): S_any, S_hard, B_any, B_hard
    say(f"  그대로(A 합성) 세션 평균: 연속(약 포함) {R['A'][:, 0].mean():.2f}, 연속(세게) {R['A'][:, 1].mean():.2f}, "
        f"최고 무충돌 랩(약 포함) {R['A'][:, 2].mean():.3f} s, (세게) {R['A'][:, 3].mean():.3f} s")
    say("  갈래 - 그대로 [세션당, 바퀴] 평균 [95 %]: S_any | S_hard | 최고 랩 차 any [s] | 최고 랩 차 hard [s] | "
        + " | ".join(f"S+B{w}_any, S+B{w}_hard" for w in W_LIST))
    for n in names[1:]:
        d = R[n] - R["A"]
        f = lambda x: f"{x.mean():+.3f} [{np.percentile(x, 2.5):+.3f}, {np.percentile(x, 97.5):+.3f}]"
        s = f"  {n:10s} | {f(d[:, 0])} | {f(d[:, 1])} | {f(d[:, 2])} | {f(d[:, 3])}"
        for w in W_LIST:
            s += f" | {f(d[:, 0] - w * d[:, 2])}, {f(d[:, 1] - w * d[:, 3])}"
        say(s)
    np.save(os.path.join(DATA, f"p2_mc_{pol}.npy"), R, allow_pickle=True)
say("\n저장 p2_mc_<정책>.npy")
