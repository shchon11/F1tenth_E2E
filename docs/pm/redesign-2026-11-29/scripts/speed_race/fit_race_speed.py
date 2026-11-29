"""대회 bag(08-26 02:59, 08-27 11:57; ERPM 이득 4204 = 지금 설정)으로 속도 응답을 다시 맞춤·비교 (11-30, 07-22 bag 하나 맞춤의 교차 확인).
명령 = /commands/motor/speed / 4204, 실제 = /sensors/core ERPM / 4204 (race_bags/cache/*.npz). 접촉·MCL 튐을 뺀 가장 긴 깨끗한 구간 둘씩
(race_bags/clean_windows.json, 시각 0 = 첫 /sensors/core), 구간 앞 3 s는 초기 과도라 뺌. 5 ms 격자.
모형 = Jetson speed_response/fit2.py와 같은 구조: 순수 지연 d -> 설정값 기울기 제한(a_up / a_dn) -> 1차 지연 두 단(tau, tau).
구간: 명령 기울기(0.1 s 평활) > +0.3 m/s/s 가속, < -0.3 감속. 감속 편향 = 감속 구간의 (모형 - 실제) 평균; '명령 - 실제' = 감속 구간 평균.
출력: json + 그림(감속 사건 몇 개). 인자: 출력폴더"""
import json, os, sys
import numpy as np
import numba
from scipy.optimize import minimize

C = "/data/tenth/external/jetson_2026-11-29/race_bags"
BAGS = ["f1tenth_all_20260826_025918", "f1tenth_all_20260827_115713"]
GAIN = 4204.0
DT = 0.005


@numba.njit(cache=True)
def sim(cmd, v0, delay, a_up, a_dn, tau1, tau2, DT):
    n = len(cmd); k = int(round(delay / DT)); out = np.empty(n)
    s = v0; x1 = v0; x2 = v0; g1 = 1 - np.exp(-DT / tau1); g2 = 1 - np.exp(-DT / tau2)
    for i in range(n):
        u = cmd[i - k] if i >= k else cmd[0]
        d = u - s
        if d > a_up * DT: d = a_up * DT
        if d < -a_dn * DT: d = -a_dn * DT
        s += d; x1 += (s - x1) * g1; x2 += (x1 - x2) * g2; out[i] = x2
    return out


def windows():
    W = json.load(open(os.path.join(C, "clean_windows.json")))
    segs = []
    for b in BAGS:
        z = np.load(os.path.join(C, "cache", b + ".npz"), allow_pickle=True)
        core, erpm, ack = z["core"], z["erpm"], z["ack"]
        t0 = core[0, 0]
        for w in next(x for x in W if x["bag"] == b)["longest"]:
            t = np.arange(t0 + w["t_start"] + 3.0, t0 + w["t_end"], DT)
            if len(t) < 400:
                continue
            ic = np.clip(np.searchsorted(erpm[:, 0], t, side="right") - 1, 0, len(erpm) - 1)
            cmd = erpm[ic, 1] / GAIN
            v = np.interp(t, core[:, 0], core[:, 2] / GAIN)
            ia = np.clip(np.searchsorted(ack[:, 0], t, side="right") - 1, 0, len(ack) - 1)
            steer = ack[ia, 2]
            segs.append(dict(bag=b, t=t - t0, cmd=cmd, v=v, steer=steer))
    return segs


def phases(cmd):
    dcs = np.convolve(np.gradient(cmd, DT), np.ones(20) / 20, "same")
    return dcs > 0.3, dcs < -0.3


def evaluate(p, segs):
    E, A, D, CD_m, CD_a = [], [], [], [], []
    for s in segs:
        m = sim(s["cmd"], s["v"][0], p[0], p[1], p[2], p[3], p[3] if len(p) < 5 else p[4], DT)
        e = m - s["v"]; acc, dec = phases(s["cmd"])
        E.append(e); A.append(e[acc]); D.append(e[dec]); CD_m.append((s["cmd"] - m)[dec]); CD_a.append((s["cmd"] - s["v"])[dec])
    cat = np.concatenate
    e, a, d = cat(E), cat(A), cat(D)
    return dict(rmse_all=float(np.sqrt(np.mean(e ** 2))), rmse_acc=float(np.sqrt(np.mean(a ** 2))), rmse_dec=float(np.sqrt(np.mean(d ** 2))),
                bias_dec_model_minus_actual=float(d.mean()), bias_acc=float(a.mean()),
                dec_cmd_minus_model=float(cat(CD_m).mean()), dec_cmd_minus_actual=float(cat(CD_a).mean()))


def fit(segs, x0, mask_kind=None):
    B = [(0.0, 0.3), (0.5, 15.0), (0.5, 15.0), (0.005, 0.4)]

    def obj(z):
        tot = 0.0; n = 0
        for s in segs:
            m = sim(s["cmd"], s["v"][0], z[0], z[1], z[2], z[3], z[3], DT)
            e = m - s["v"]
            if mask_kind:
                acc, dec = phases(s["cmd"]); e = e[acc if mask_kind == "acc" else dec]
            tot += float(np.sum(e ** 2)); n += len(e)
        return tot / max(n, 1)
    best = None
    for sc in (1.0, 0.7, 1.4):
        z0 = [min(max(x0[i] * sc, B[i][0]), B[i][1]) for i in range(4)]
        r = minimize(obj, z0, method="Powell", bounds=B, options={"maxiter": 3000, "xtol": 1e-4, "ftol": 1e-9})
        if best is None or r.fun < best.fun:
            best = r
    return [float(x) for x in best.x]


def main():
    out_dir = sys.argv[1]; os.makedirs(out_dir, exist_ok=True)
    segs = windows()
    res = {"windows": [dict(bag=s["bag"], t0=round(float(s["t"][0]), 1), t1=round(float(s["t"][-1]), 1)) for s in segs]}
    SETS = {"07-22 bag fit (0.050, 3.43/3.19, 0.056x2)": [0.050, 3.43, 3.19, 0.056],
            "training now p1_a5..a8 (0.06, 3.4/3.3, 0.056x2)": [0.06, 3.4, 3.3, 0.056],
            "old (0.02, 3.0/4.0, 0.08x2)": [0.02, 3.0, 4.0, 0.08]}
    pf = fit(segs, [0.06, 3.4, 3.3, 0.056]); SETS[f"race fit all ({pf[0]:.3f}, {pf[1]:.2f}/{pf[2]:.2f}, {pf[3]:.3f}x2)"] = pf
    pa = fit(segs, pf, "acc"); SETS[f"race fit accel only ({pa[0]:.3f}, {pa[1]:.2f}/{pa[2]:.2f}, {pa[3]:.3f}x2)"] = pa
    pd = fit(segs, pf, "dec"); SETS[f"race fit decel only ({pd[0]:.3f}, {pd[1]:.2f}/{pd[2]:.2f}, {pd[3]:.3f}x2)"] = pd
    # per bag (consistency)
    for b in BAGS:
        sb = [s for s in segs if s["bag"] == b]
        p = fit(sb, pf); SETS[f"race fit {b[-15:]} ({p[0]:.3f}, {p[1]:.2f}/{p[2]:.2f}, {p[3]:.3f}x2)"] = p
    res["sets"] = {k: dict(params=v, **evaluate(v, segs)) for k, v in SETS.items()}
    for k, v in res["sets"].items():
        print(f"{k:58s} RMSE all {v['rmse_all']:.3f} acc {v['rmse_acc']:.3f} dec {v['rmse_dec']:.3f} | dec bias {v['bias_dec_model_minus_actual']:+.3f}"
              f" | dec cmd-model {v['dec_cmd_minus_model']:+.3f} (bag cmd-actual {v['dec_cmd_minus_actual']:+.3f})", flush=True)
    json.dump(res, open(os.path.join(out_dir, "race_speed_fit.json"), "w"), indent=1)
    np.savez(os.path.join(out_dir, "race_segs.npz"), **{f"{i}_{k}": s[k] for i, s in enumerate(segs) for k in ("t", "cmd", "v", "steer")})


if __name__ == "__main__":
    main()
