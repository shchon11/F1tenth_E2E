"""P2 반증 1단계: 실험 1(비키기 유지) 기록에서 갈래별 통과 결과를 사건 단위로 뽑는다.

읽는 것: /data/pm-dodge-signal-2026-11-28/e12_hs43b_pooled.npz, e12_scan31b_u475.npz (clone_lab.py CL_MODE=box)
갈래: A(그대로, 3행 평균 또는 무작위 1행), away/toward 0.3/0.6/1.0 s (analyze_e12.py와 같은 쪽 정의)
사건마다·갈래마다:
  - 통과 창 W(기본 25결정 = 2.5 s; 15·50으로 민감도) 안의 접촉: 표적 상자(그 결정의 표적 여유 clr <= 3 cm인 상자 접촉),
    다른 상자, 벽 -- 약하게 포함(any) / 세게(hard, >= 1 m/s)
  - 시간 대가: 50결정 창 끝의 누적 진행 차 [m] / A 행의 창 평균 속도 [m/s] -> [s] (양수 = 늦음)
  - 현재 학습 보상 return G_0 (analyze_e12.py의 정의 그대로: gamma 0.995, 5 s 창 + V_H, hs43b는 세게 닿으면 끊김)
출력: p2_exp1_<정책>.npz (사건 x 갈래 배열), 표 p2_exp1.txt"""
import os
import sys
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
DATA = "/data/pm-p2-check-2026-11-29"          # 중간 자료(큰 배열)는 저장소 밖에
SRC = {"hs43b": "/data/pm-dodge-signal-2026-11-28/e12_hs43b_pooled.npz",
       "scan31b": "/data/pm-dodge-signal-2026-11-28/e12_scan31b_u475.npz"}
RNG = np.random.default_rng(1129)
LOG = open(os.path.join(OUT, "p2_exp1.txt"), "w")


def say(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)


def returns(r, V, hard, g, hce):
    E, K, H = r.shape
    term = (hard > 0) if hce else np.zeros_like(hard, bool)
    G = np.zeros((E, K, H + 1)); G[..., H] = V[..., H]
    for k in range(H - 1, -1, -1):
        G[..., k] = r[..., k] + g * np.where(term[..., k], 0.0, G[..., k + 1])
    return G


def boot_mean(x, n=4000):
    x = np.asarray(x, float)
    idx = RNG.integers(0, len(x), (n, len(x)))
    s = x[idx].mean(1)
    return x.mean(), np.percentile(s, 2.5), np.percentile(s, 97.5)


ARMS = ["A", "aw3", "aw6", "aw10", "to3", "to6", "to10"]
for pol, fn in SRC.items():
    z = np.load(fn, allow_pickle=True)
    arms = [str(a) for a in z["arms"]]
    keep = [i for i, a in enumerate(arms) if a == "A" or a[0] in "LR"]
    r = z["r"][:, keep].astype(float); V = z["V"][:, keep].astype(float); hard = z["hard"][:, keep].astype(float)
    on = np.nan_to_num(z["onset"][:, keep].astype(float)); hk = np.nan_to_num(z["hardk"][:, keep].astype(float))
    clr = z["clr"][:, keep].astype(float); yb = z["yb"][:, keep].astype(float)
    prog = np.nan_to_num(z["prog"][:, keep].astype(float)); v = z["v"][:, keep].astype(float)
    lapr = z["lap"][:, keep].astype(float)
    ak = [arms[i] for i in keep]
    g, hce = float(z["gamma"]), bool(z["hce"])
    E, K, H = r.shape
    A_i = [i for i, a in enumerate(ak) if a == "A"]
    G = returns(r, V, hard, g, hce)
    kmin = np.nanargmin(np.where(np.isfinite(clr), clr, np.inf), axis=2)
    ybm = np.take_along_axis(yb, kmin[..., None], 2)[..., 0]
    mc = np.nanmin(np.where(np.isfinite(clr), clr, np.inf), 2)
    awaysgn = -np.sign(np.nanmedian(ybm[:, A_i], 1))
    e = np.arange(E)
    col = {"A": None}
    for n in (3, 6, 10):
        iL, iR = ak.index(f"L{n}"), ak.index(f"R{n}")
        col[f"aw{n}"] = np.where(awaysgn > 0, iL, iR)
        col[f"to{n}"] = np.where(awaysgn > 0, iR, iL)
    tgt = np.isfinite(clr) & (clr <= 0.03)                     # the decision's target-box clearance <= 3 cm
    vA = np.nanmean(v[:, A_i, :H], (1, 2))                      # A rows' mean speed over the window [m/s]
    cumA = np.cumsum(prog[:, A_i], 2).mean(1)                   # (E, H)
    say(f"\n==== {pol}: 사건 {E}, H {H}, gamma {g}, 세게 끊기 {hce}, A 창 평균 속도 {vA.mean():.2f} m/s ====")
    res = {}
    for W in (15, 25, 50):
        D = {}
        for a in ARMS:
            if a == "A":
                rows = A_i
                pick = lambda X: X[:, A_i]                     # (E, 3, ...)
            else:
                pick = lambda X, a=a: X[e, col[a]][:, None]    # (E, 1, ...)
            ob, hb = pick(on[..., 1])[..., :W], pick(hk[..., 1])[..., :W]
            ow, hw = pick(on[..., 0])[..., :W], pick(hk[..., 0])[..., :W]
            tg = pick(tgt)[..., :W]
            d = dict(
                t_any=((ob > 0) & tg).any(-1).astype(float), t_hard=((hb > 0) & tg).any(-1).astype(float),
                o_any=((ob > 0) & ~tg).any(-1).astype(float), o_hard=((hb > 0) & ~tg).any(-1).astype(float),
                w_any=(ow > 0).any(-1).astype(float), w_hard=(hw > 0).any(-1).astype(float),
                n_any=(ob + ow).sum(-1), n_hard=(hb + hw).sum(-1),
                cost=(pick(lapr)[..., :W] - pick(r)[..., :W]).sum(-1))
            d["all_any"] = ((d["n_any"] > 0)).astype(float)
            d["all_hard"] = ((d["n_hard"] > 0)).astype(float)
            cum = np.cumsum(pick(prog), -1)                     # (E, k, H)
            d["dt"] = (cumA[:, None, H - 1] - cum[..., H - 1]) / vA[:, None]          # [s] later than A's mean
            d["dt25"] = (cumA[:, None, 24] - cum[..., 24]) / vA[:, None]
            d["G0"] = pick(G[..., 0])
            d["mclr"] = pick(mc)
            D[a] = d
        res[W] = D
    # tables (W = 25 main)
    for W in (25, 15, 50):
        D = res[W]
        say(f"\n[창 {W}결정 = {W / 10:.1f} s] 갈래 - A (사건 단위 평균 [95 % 사건 bootstrap]); 확률은 통과당 %")
        say("  갈래 | 표적 상자 약하게포함 | 표적 세게 | 다른 상자 약 | 벽 약 | 창 안 모든 접촉(약 포함) | 모든 세게 | 시간 대가 ms (5 s 창 끝) | 여유 cm")
        for a in ARMS:
            d = D[a]
            mA = {k: D["A"][k].mean(1) for k in D["A"]}
            if a == "A":
                say(f"  A(절대값) | {mA['t_any'].mean() * 100:.2f} | {mA['t_hard'].mean() * 100:.2f} | {mA['o_any'].mean() * 100:.2f} | "
                    f"{mA['w_any'].mean() * 100:.2f} | {mA['all_any'].mean() * 100:.2f} | {mA['all_hard'].mean() * 100:.2f} | 0 | {np.median(mA['mclr']) * 100:.1f}")
                continue
            x = {k: d[k][:, 0] - mA[k] for k in d}
            f = lambda k, s=100: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*(np.array(boot_mean(x[k])) * s))
            say(f"  {a} | {f('t_any')} | {f('t_hard')} | {f('o_any')} | {f('w_any')} | {f('all_any')} | {f('all_hard')} | "
                f"{f('dt', 1000)} | {f('mclr')}")
    np.savez_compressed(os.path.join(DATA, f"p2_exp1_{pol}.npz"),
                        **{f"W{W}_{a}_{k}": res[W][a][k] for W in res for a in ARMS for k in res[W][a]},
                        hce=hce, gamma=g, vA=vA, E=E)
say("\n저장: p2_exp1_<정책>.npz")
