"""P2 반증 3단계: 보상 변형별 '접촉 한 번의 값', '시간 1 s의 값', 그리고 실험 1 갈래(그대로 / 0.3 / 0.6 / 1.0 s 비킴)의
세션 기대 return 차 -- (i) 해석 모형(통과마다 실제 세션에 접촉을 넣고/빼서 잰 미분 x 실험 1의 확률·시간 변화),
(ii) 몬테카를로(세션 기록의 통과마다 실험 1의 사건을 뽑아 갈래 결과를 그대로 넣고 바퀴·접촉·시간을 다시 맞춤).

보상 변형 (모두 '판 = 예선 한 세션 120 s, 상자 60 s에 치움'):
  S      연속 기록 증가분만 (+1씩), 할인 없음 -> 판의 합 = 세션 최고 무충돌 연속 바퀴
  S+wB   S + w x (세션 최고 무충돌 랩이 줄어든 초) [w 바퀴/초]
  Sg     S를 지금 할인(gamma 0.995/결정)으로: 통과 결정에서 본 return (결정 단위의 값)
  R0     지금 보상: 바퀴 +1, 접촉마다 0.82 x (0.5 + 세기)/7.5 바퀴, gamma 0.995; R0cut = hs43b처럼 세게 닿으면 return 끝
접촉 정의: any(스친 것 포함 모든 벽·상자 접촉이 연속을 끊음) / hard(1 m/s 이상만 끊음)
불확실도: 실험 1 사건 bootstrap(바깥) x 세션 배치 군집 bootstrap.  출력: p2_value.txt, p2_value.npz"""
import os
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
DATA = "/data/pm-p2-check-2026-11-29"          # 중간 자료(큰 배열)는 저장소 밖에
RNG = np.random.default_rng(20261129)
LOG = open(os.path.join(OUT, "p2_value.txt"), "w")
GAM, DT, SESS = 0.995, 0.1, 120.0
CS, T_REF = 0.82, 7.5
W_LIST = (0.5, 2.0, 5.0)


def say(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)


S = np.load(os.path.join(DATA, "p2_sessions.npy"), allow_pickle=True).item()


# ------------------------------------------------------------------ one session's score
def lap_flags(starts, ends, ct, kind_mask):
    """contacts at times ct (n,) with mask -> (nlaps,) bool dirty"""
    t = ct[kind_mask]
    if len(t) == 0 or len(ends) == 0:
        return np.zeros(len(ends), bool)
    i = np.searchsorted(ends, t, side="left")                 # lap index whose end >= t
    ok = (i < len(ends)) & (t > starts[np.minimum(i, len(ends) - 1)])
    out = np.zeros(len(ends), bool); out[i[ok]] = True
    return out


def streak_rewards(dirty):
    """per-lap reward of the 'record increase' scheme and the final best streak"""
    best = cur = 0
    r = np.zeros(len(dirty))
    for k, d in enumerate(dirty):
        cur = 0 if d else cur + 1
        if cur > best:
            r[k] = cur - best; best = cur
    return r, best


def evaluate(t_first, ends, lapt, ct, c_any, c_hard, c_sev, t0=None, cut=False):
    """ends/lapt: lap end times / lap times (already shifted, already cut at SESS); ct: contact times.
    returns dict per kind: S, best clean lap, Sg from t0 (discounted S rewards after t0), R0 from t0"""
    starts = np.concatenate([[t_first], ends[:-1]]) if len(ends) else np.zeros(0)
    out = {}
    for kn, m in (("any", c_any), ("hard", c_hard)):
        dirty = lap_flags(starts, ends, ct, m)
        r, best = streak_rewards(dirty)
        clean_t = lapt[~dirty]
        out[kn] = dict(S=best, B=(clean_t.min() if len(clean_t) else np.nan), dirty=dirty, r=r)
        if t0 is not None:
            after = ends > t0
            out[kn]["Sg"] = float((r[after] * GAM ** ((ends[after] - t0) / DT)).sum())
    if t0 is not None:
        after = ends > t0
        lapsum = float((GAM ** ((ends[after] - t0) / DT)).sum())
        # bootstrap past the session end as the training does (40 s episodes, truncation -> V): the steady lap stream
        Tl = np.median(lapt) if len(lapt) else 7.3
        nxt = (ends[-1] + Tl) if len(ends) else SESS
        boot = GAM ** ((nxt - t0) / DT) / (1.0 - GAM ** (Tl / DT))
        cm = ct > t0
        cost = CS * (0.5 + c_sev[cm]) / T_REF * GAM ** ((ct[cm] - t0) / DT)
        R0 = lapsum + boot - float(cost.sum())
        if cut:                                                # hs43b: a hard contact ends the return
            hc = ct[cm & c_hard]
            if len(hc):
                tc = hc.min()
                la = after & (ends <= tc)
                cm2 = cm & (ct <= tc)
                R0 = float((GAM ** ((ends[la] - t0) / DT)).sum()) - float(
                    (CS * (0.5 + c_sev[cm2]) / T_REF * GAM ** ((ct[cm2] - t0) / DT)).sum())
        out["R0"] = R0
    return out


def sess_arrays(row, dt):
    on = row["on"].astype(int)                                  # (T, 6) wall, box, car any; wall, box, car hard
    k = np.nonzero(on[:, :2].sum(1) > 0)[0]
    ct = (k + 0.5) * dt
    c_any = np.ones(len(k), bool)
    c_hard = on[k, 3:5].sum(1) > 0
    c_box = on[k, 1] > 0
    sev = np.clip(row["sev"][k].astype(float), 0, None)
    return ct, c_any, c_hard, c_box, sev


# ------------------------------------------------------------------ (A) contact value and time value from the sessions
def contact_values(key, win=(-0.3, 2.2), cut=False):
    """per pass: D = score(no contact at this pass) - score(contact at this pass), others as recorded"""
    D = S[key]; dt = D["dt"]
    rows_out = []
    for row in D["rows"]:
        if not len(row["lap_end"]) or row["rs"]:
            continue
        ct, ca, ch, cb, sev = sess_arrays(row, dt)
        ends, lapt, tf = row["lap_end"], row["lap_t"], row["t_first"]
        for pk in row["pass_k"]:
            tp = (pk + 0.5) * dt
            inw = (ct >= tp + win[0]) & (ct <= tp + win[1])
            keep = ~inw
            base = (ct[keep], ca[keep], ch[keep], sev[keep])
            # no contact at this pass
            e0 = evaluate(tf, ends, lapt, *base[:3], base[3], t0=tp - 0.5, cut=cut)
            # a contact at this pass (graze for 'any', hard for 'hard'); severity 1.5 m/s for R0's hard, 0.2 graze
            res = {}
            for kn, sv, hd in (("any", 0.2, False), ("hard", 1.5, True)):
                ct1 = np.append(base[0], tp); ca1 = np.append(base[1], True); ch1 = np.append(base[2], hd)
                sv1 = np.append(base[3], sv)
                e1 = evaluate(tf, ends, lapt, ct1, ca1, ch1, sv1, t0=tp - 0.5, cut=cut)
                res[kn] = dict(dS=e0[kn]["S"] - e1[kn]["S"], dSg=e0[kn]["Sg"] - e1[kn]["Sg"], dR0=e0["R0"] - e1["R0"],
                               dB={w: (w * (np.nan_to_num(e1[kn]["B"], nan=30) - np.nan_to_num(e0[kn]["B"], nan=30)))
                                   for w in W_LIST})
            # time value: d score / d delay at this pass (finite delay 0.5 s, scaled to per second): final segment strictly best
            dl = 0.5
            sh = ends > tp
            ends2 = ends + dl * sh
            lapt2 = lapt.copy()
            lin = np.nonzero(sh)[0]
            if len(lin):
                lapt2[lin[0]] += dl
            ok = ends2 <= SESS
            ct2 = base[0] + dl * (base[0] > tp)
            e2 = evaluate(tf, ends2[ok], lapt2[ok], ct2, base[1], base[2], base[3], t0=tp - 0.5, cut=cut)
            # expected (phase-averaged) lap loss: the final segment loses dl/T if it is the strict best
            tv = {}
            for kn in ("any", "hard"):
                dirty = e0[kn]["dirty"]
                runs, cur = [], 0
                for d_ in dirty:
                    cur = 0 if d_ else cur + 1
                    runs.append(cur)
                fin = runs[-1] if runs else 0
                prev_best = max([0] + runs[:len(runs) - fin])          # runs before the final segment began
                strict = fin > prev_best
                Tl = np.median(lapt)
                tv[kn] = dict(S=(1.0 / Tl) if strict else 0.0, Sg=(e0[kn]["Sg"] - e2[kn]["Sg"]) / dl)
            tv["R0"] = (e0["R0"] - e2["R0"]) / dl
            lap_i = int(np.searchsorted(ends, tp)) + 1
            rows_out.append(dict(b=row["b"], layout=row["layout"], tp=tp, lap=lap_i, res=res, tv=tv))
    return rows_out


def summarize_cv(key, rows):
    say(f"\n-- {key}: 통과 {len(rows)}개 (세션 {len(set(r['b'] for r in rows))})")
    for kn in ("any", "hard"):
        dS = np.array([r["res"][kn]["dS"] for r in rows]); dSg = np.array([r["res"][kn]["dSg"] for r in rows])
        dR0 = np.array([r["res"][kn]["dR0"] for r in rows])
        say(f"  접촉 한 번의 값 [{kn}] 평균: S(할인 없음) {dS.mean():.2f} 바퀴 (0 인 통과 {np.mean(dS == 0) * 100:.0f} %), "
            f"Sg(gamma .995, 통과 결정에서) {dSg.mean():.2f}, R0(지금 보상, 접촉 비용 + 끊기면 끊김; 접촉 뒤 시간 손실 빠짐) {dR0.mean():.2f}")
        laps = np.array([r["lap"] for r in rows])
        s = "   바퀴별 S 값: " + ", ".join(f"{i}:{dS[laps == i].mean():.2f}" for i in range(1, 10) if (laps == i).sum() > 20)
        s += " | Sg: " + ", ".join(f"{i}:{dSg[laps == i].mean():.2f}" for i in range(1, 10) if (laps == i).sum() > 20)
        say(s)
        for w in W_LIST:
            dB = np.array([r["res"][kn]["dB"][w] for r in rows])
            say(f"   최고 랩 항 w={w}: 접촉 한 번이 최고 랩 항에서 잃는 값 평균 {dB.mean():.3f} 바퀴")
        tS = np.array([r["tv"][kn]["S"] for r in rows]); tSg = np.array([r["tv"][kn]["Sg"] for r in rows])
        say(f"  시간 1 s의 값 [{kn}]: S {tS.mean():.3f} 바퀴/s (마지막 구간이 최고인 통과 {np.mean(tS > 0) * 100:.0f} %), Sg {tSg.mean():.3f}")
    say(f"  시간 1 s의 값 R0: {np.mean([r['tv']['R0'] for r in rows]):.3f} 바퀴/s")


CV = {}
for key in [k for k in S if k[1] == "ideal"] + [("hs43b", "real", 20261112), ("scan31b", "real", 20261112)]:
    CV[key] = contact_values(key, cut=(key[0] == "hs43b"))
for pol in ("hs43b", "scan31b"):
    pooled = sum([CV[k] for k in CV if k[0] == pol and k[1] == "ideal"], [])
    summarize_cv(f"{pol} ideal(시드 4개)", pooled)
    summarize_cv(f"{pol} real(MAP 실행, 시드 20261112)", CV[(pol, "real", 20261112)])

# ------------------------------------------------------------------ (B) the arms
EXP = {pol: dict(np.load(os.path.join(DATA, f"p2_exp1_{pol}.npz"))) for pol in ("hs43b", "scan31b")}
ARMS = ("aw3", "aw6", "aw10")
WIN = 25


def arm_deltas(pol, idx=None, W=WIN):
    z = EXP[pol]
    E = int(z["E"]); idx = np.arange(E) if idx is None else idx
    out = {}
    for a in ARMS:
        o = {}
        for kn, f in (("any", "all_any"), ("hard", "all_hard")):
            o["p_" + kn] = (z[f"W{W}_{a}_{f}"][idx, 0] - z[f"W{W}_A_{f}"][idx].mean(1)).mean()
        o["dt"] = z[f"W{W}_{a}_dt"][idx, 0].mean() - z[f"W{W}_A_dt"][idx].mean()
        o["G0"] = (z[f"W{W}_{a}_G0"][idx, 0] - z[f"W{W}_A_G0"][idx].mean(1)).mean()
        out[a] = o
    return out


say("\n==== (i) 해석 모형: 세션 기대 return 차 = -sum_pass dp x D_pass - n_pass x dt x V_t (갈래 - 그대로) ====")
say("dp, dt: 실험 1의 2.5 s 통과 창(모든 벽·상자 접촉), 5 s 창 끝 시간 대가; D, V_t: 세션 기록(ideal 시드 4개)에서 통과마다.")
say("구간: 실험 1 사건 bootstrap x 세션 배치 군집 bootstrap 95 % (1000회).")
TAB = {}
for pol in ("hs43b", "scan31b"):
    rows = sum([CV[k] for k in CV if k[0] == pol and k[1] == "ideal"], [])
    lay = np.array([r["layout"] for r in rows])
    nsess = len(set((k[2], r["b"]) for k in CV if k[0] == pol and k[1] == "ideal" for r in CV[k]))
    per = {}
    for kn in ("any", "hard"):
        per[kn] = dict(dS=np.array([r["res"][kn]["dS"] for r in rows]), dSg=np.array([r["res"][kn]["dSg"] for r in rows]),
                       tS=np.array([r["tv"][kn]["S"] for r in rows]), tSg=np.array([r["tv"][kn]["Sg"] for r in rows]),
                       dB={w: np.array([r["res"][kn]["dB"][w] for r in rows]) for w in W_LIST})
    tR0 = np.array([r["tv"]["R0"] for r in rows]); dR0h = np.array([r["res"]["hard"]["dR0"] for r in rows])
    dR0a = np.array([r["res"]["any"]["dR0"] for r in rows])
    npass = len(rows) / nsess
    E = int(EXP[pol]["E"])
    ulay = np.unique(lay)
    NB = 1000
    acc = {a: {} for a in ARMS}
    for bi in range(NB + 1):
        if bi == 0:
            ei, ri = None, np.arange(len(rows))
        else:
            ei = RNG.integers(0, E, E)
            ls = RNG.choice(ulay, len(ulay))
            ri = np.concatenate([np.nonzero(lay == l_)[0] for l_ in ls])
        dd = arm_deltas(pol, ei)
        for a in ARMS:
            o = dd[a]
            res = {}
            for kn in ("any", "hard"):
                P_ = per[kn]
                res[f"S_{kn}"] = npass * (-o["p_" + kn] * P_["dS"][ri].mean() - o["dt"] * P_["tS"][ri].mean())
                for w in W_LIST:
                    # best-lap term: dodges add time only to box laps (before 60 s); the best clean lap is after removal in most
                    # sessions -> only the contact part counts (time part of a box lap: measured share of sessions whose best
                    # clean lap is a box lap, see the session table)
                    res[f"S+B{w}_{kn}"] = res[f"S_{kn}"] + npass * (-o["p_" + kn] * P_["dB"][w][ri].mean())
                res[f"Sg_{kn}"] = -o["p_" + kn] * P_["dSg"][ri].mean() - o["dt"] * P_["tSg"][ri].mean()
            res["R0_model"] = -o["p_hard"] * dR0h[ri].mean() - (o["p_any"] - o["p_hard"]) * dR0a[ri].mean() - o["dt"] * tR0[ri].mean()
            res["R0_exp1"] = o["G0"]
            res["dp_any"], res["dp_hard"], res["dt"] = o["p_any"], o["p_hard"], o["dt"]
            for k_, v_ in res.items():
                acc[a].setdefault(k_, []).append(v_)
    TAB[pol] = acc
    say(f"\n-- {pol}: 세션당 통과 {npass:.1f}, 세션 {nsess}")
    keys = ["dp_any", "dp_hard", "dt", "S_any", "S_hard"] + [f"S+B{w}_{k}" for w in W_LIST for k in ("any", "hard")] + \
           ["Sg_any", "Sg_hard", "R0_model", "R0_exp1"]
    for k_ in keys:
        s = f"  {k_:12s}"
        for a in ARMS:
            v = np.array(acc[a][k_]); m, lo, hi = v[0], np.percentile(v[1:], 2.5), np.percentile(v[1:], 97.5)
            sc = 100 if k_.startswith("dp") else (1000 if k_ == "dt" else 1)
            s += f" | {a}: {m * sc:+.4f} [{lo * sc:+.4f}, {hi * sc:+.4f}]"
        say(s)
np.save(os.path.join(DATA, "p2_value_tab.npy"), {p: {a: {k: np.array(v) for k, v in d.items()} for a, d in TAB[p].items()} for p in TAB},
        allow_pickle=True)
np.save(os.path.join(DATA, "p2_value_cv.npy"), CV, allow_pickle=True)
say("\n저장 p2_value_tab.npy, p2_value_cv.npy")
