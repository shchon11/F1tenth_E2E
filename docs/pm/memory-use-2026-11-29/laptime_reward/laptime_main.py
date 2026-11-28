"""(정정된 주 대상) 출발선을 앞으로 지날 때의 보상을 상수 +1 대신 그 바퀴 랩타임 T의 함수 f(T)로 -- 사전 검증, 학습 없음, CPU.
(laptime.py는 첫 지시(덤 항 추가) 기준의 계산. 이 파일이 주 대상.)

지금 보상(plan_reward.py): 앞으로 지나면 +1, 할인 0.995/결정(지평 20 s), 판 끝은 시간 초과 + V(s) bootstrap(사실상 무한 지평), 세게 닿으면 그 뒤
return 끊기, 접촉 비용 세게 약 0.2 / 약하게 0.07바퀴, 거리 보조 보상은 정확한 퍼텐셜 shaping.
f는 기준 랩 T_ref에서 1(지금 +1과 같은 크기)이 되게 맞춤.
 (가) 조건 없음:   P1..P5 = (T_ref/T)^p,  X1.0 / X0.5 = exp(-(T-T_ref)/τ),  LC = 1 + u + u²/2, u = (T_ref - T)/0.5 s (단축분 비례 + 볼록)
 (나) 깨끗한 바퀴만: 그 바퀴에 접촉(약한 것 포함)이 없으면 f(T), 있으면 g (0 또는 0.5)
가치(계속 가치 V = 20 x 바퀴당 기대 보상 r / T; r = f (가), q f + (1-q) g (나)):
  w = 한 번 1 s 잃음의 값 = q_f |f'(T)| + r / T   [이번 바퀴 보상이 줄고(f'), 뒤 보상이 모두 1 s 늦어짐(r/T)]
  H = 세게 한 번 = V + 0.2 (끊김이 이번 바퀴 보상까지 다 가져감)
  S = 약하게 한 번 = 0.07 (+ (나)는 이번 바퀴가 깨끗하던 몫 q_c x (f - g)를 잃음)
  영구 단축 Δ의 값 = |dV/dT| Δ = 20 w Δ / T
출력 laptime_main.txt"""
import os, sys, json
import numpy as np
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/docs/research/plan-output-2026-11-01/tools")
from rec_lib import Rec, along_track  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
D = "/data/pm-memory-use-2026-11-29"
LOG = open(os.path.join(OUT, "laptime_main.txt"), "w")
GAM, LAM, DT = 0.995, 0.95, 0.1
H_COST, S_COST = 0.2, 0.07


def say(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)


def fdf(kind, T, Tref):
    if kind.startswith("P"):
        p = float(kind[1:]); f = (Tref / T) ** p; return f, p * f / T
    if kind.startswith("X"):
        tau = float(kind[1:]); f = np.exp(-(T - Tref) / tau); return f, f / tau
    if kind == "LC":
        u = (Tref - T) / 0.5; f = max(1 + u + u * u / 2, 0.0); return f, (1 + u) / 0.5 if f > 0 else 0.0
    if kind == "C":
        return 1.0, 0.0
    raise ValueError(kind)


def val(name, T, Tref, q):
    """name 'C' (now), 'P3', 'X0.5', 'LC', or with '|g0' / '|g0.5' (clean laps only)"""
    kind, _, g = name.partition("|")
    f, df = fdf(kind, T, Tref)
    if g:
        g = float(g[1:]); r = q * f + (1 - q) * g; qf = q
        S = S_COST + q * (f - g)
    else:
        r = f; qf = 1.0; S = S_COST
    V = 20 * r / T
    w = qf * df + r / T
    return dict(f=f, w=w, H=V + H_COST, S=S, perm=lambda d: 20 * w * d / T, V=V)


VARS = ["C", "P1", "P2", "P3", "P5", "X1.0", "X0.5", "LC", "P1|g0", "P3|g0", "P3|g0.5", "P5|g0"]
VN = {"C": "지금 +1", "P1": "(가) p=1", "P2": "(가) p=2", "P3": "(가) p=3", "P5": "(가) p=5", "X1.0": "(가) 지수 τ1", "X0.5": "(가) 지수 τ0.5",
      "LC": "(가) 단축비례+볼록", "P1|g0": "(나) p=1, 접촉바퀴 0", "P3|g0": "(나) p=3, 0", "P3|g0.5": "(나) p=3, 0.5", "P5|g0": "(나) p=5, 0"}

# ------------------------------------------------------------------ 0. the slope of today's +1
v0 = val("C", 7.3, 7.3, 0.95)
say("==== 0. 지금 +1의 실제 기울기 (T 7.3 s, 할인 0.995/결정 -> 지평 20 s, 판 끝 bootstrap) ====")
say(f"  계속 가치 V = 20/T = {v0['V']:.2f}바퀴 (복제 측정 2.66); 한 번 0.05 s 늦음 {v0['w'] * 0.05:.4f}바퀴; 매 바퀴 0.05 s 빨라짐(영구) {v0['perm'](0.05):.4f}바퀴; "
    f"세게 한 번 {v0['H']:.2f}바퀴 = 한 번 {v0['H'] / v0['w']:.1f} s의 운전 = 매 바퀴 {0.05 * v0['H'] / v0['perm'](0.05):.2f} s 빨라짐과 같음")
say("  판 길이(40 s, 장면 13 s)는 시간 초과 때 V(s)로 bootstrap하므로 기울기를 바꾸지 않음(할인 지평 20 s가 정함)")

# ------------------------------------------------------------------ 1-2. exchange ratios
say("\n==== 1-2. 변형별: 시간 기울기 배율(지금 대비 w/w0), 세게 한 번 = 몇 초(H/w), 약하게 한 번 = 몇 초(S/w), 매 바퀴 0.05 s 단축의 값 ÷ 세게 한 번 ====")
say("  (T_ref 7.3 s, 깨끗한 바퀴 몫 q 0.95 이상 실행 / 0.72 실차 방식)")
for q, qn in ((0.95, "이상"), (0.72, "실차 방식")):
    for T in (9.0, 8.0, 7.5, 7.3, 7.0):
        w0 = val("C", T, 7.3, q)["w"]
        say(f"  [{qn}] T={T}: " + " | ".join(
            f"{VN[n]} x{val(n, T, 7.3, q)['w'] / w0:.1f} 세게 {val(n, T, 7.3, q)['H'] / val(n, T, 7.3, q)['w']:.1f}s 약 {val(n, T, 7.3, q)['S'] / val(n, T, 7.3, q)['w']:.2f}s "
            f"단축비 {val(n, T, 7.3, q)['perm'](0.05) / val(n, T, 7.3, q)['H']:.4f}" for n in VARS))

# ------------------------------------------------------------------ sessions
E = {}
for fn in ("enc_ideal.json", "enc_map.json"):
    E.update(json.load(open(f"{D}/{fn}")))
GROUPS = {"hs43b 이상": ["hs43b_s1112", "hs43b_s1", "hs43b_s1128", "hs43b_s1201"],
          "scan31b 이상": ["scan31b_s1112", "scan31b_s1", "scan31b_s1128", "scan31b_s1201"],
          "hs43b MAP": ["hs43b_map"], "scan31b MAP": ["scan31b_map"]}
RH = {"hs43b 이상": dict(Ph=0.020, Ps=0.040, W2=11.6, W3=4.9, lap=7.10, per_s=0.0172, bp=0.0238, pb=0.0015),
      "scan31b 이상": dict(Ph=0.158, Ps=0.018, W2=11.2, W3=4.3, lap=7.20, per_s=0.0168, bp=0.0230, pb=0.0070),
      "hs43b MAP": dict(Ph=0.485, Ps=0.098, W2=11.9, W3=4.9, lap=7.85, per_s=0.0096, bp=0.0238, pb=0.0247),
      "scan31b MAP": dict(Ph=0.429, Ps=0.157, W2=13.3, W3=6.1, lap=7.90, per_s=0.0089, bp=0.0230, pb=0.0156)}
ST = {}
say("\n==== T의 정의에 쓰는 사실 (세션 기록) ====")
for g, labs in GROUPS.items():
    acc = dict(hb=[], hw=[], sb=[], hb_all=[], hw_all=[], s_all=[], hits=[], q=[], tb=[], te=[], first=[], stop=[], dirty=0, nl=0)
    for lab in labs:
        R = Rec(E[lab]["file"]); rm = E[lab]["rm_k"]
        s, lapi, Lap = along_track(R.z, R.T)
        for b in range(R.B):
            d = R.d[:, b]
            acc["hb"].append(d[:rm, 4].sum()); acc["hw"].append(d[:rm, 3].sum()); acc["sb"].append(max(d[:rm, 1].sum() - d[:rm, 4].sum(), 0))
            acc["hb_all"].append(d[:, 4].sum()); acc["hw_all"].append(d[:, 3].sum()); acc["s_all"].append(max(d[:, :3].sum() - d[:, 3:6].sum(), 0))
            le = np.nonzero(np.diff(lapi[:, b]) > 0)[0] + 1
            if len(le) == 0:
                continue
            acc["first"].append(le[0] * DT)
            anyc = d[:, :3].sum(1) > 0
            for a0, a1 in zip(le[:-1], le[1:]):
                Tl = (a1 - a0) * DT
                (acc["tb"] if a1 <= rm else (acc["te"] if a0 >= rm + 20 else [])).append(Tl)
                if a1 <= rm:
                    ca = np.nonzero(anyc[a0:a1])[0]
                    acc["q"].append(len(ca) == 0); acc["dirty"] += (a1 - a0 - ca[0]) if len(ca) else 0; acc["nl"] += a1 - a0
        acc["hits"] += [sum(1 for e in E[lab]["enc"] if e["b"] == b and (e["any"] > 0 or e["hard"] > 0)) for b in range(R.B)]
    tb, te = np.array(acc["tb"]), np.array(acc["te"])
    med_e = np.median(te)
    ST[g] = dict(hb=np.mean(acc["hb"]), hw=np.mean(acc["hw"]), sb=np.mean(acc["sb"]), h_all=np.mean(acc["hb_all"]) + np.mean(acc["hw_all"]),
                 s_all=np.mean(acc["s_all"]), hits=np.mean(acc["hits"]), q=np.mean(acc["q"]), dirty=acc["dirty"] / acc["nl"], tb=np.median(tb), te=med_e)
    say(f"  {g}: 상자 있는 바퀴 중앙 {np.median(tb):.2f} s (p90 {np.percentile(tb, 90):.2f}), 상자 치운 뒤 {med_e:.2f} s -> 상자 바퀴가 {100 * (np.median(tb) / med_e - 1):.1f} % 느림; "
        f"상자 바퀴 중 1.5배 넘게 긴(멈춘) 바퀴 {100 * np.mean(tb > 1.5 * med_e):.1f} %; 판 첫 부분 바퀴 {np.median(acc['first']):.1f} s; "
        f"상자 바퀴 깨끗한 몫 {100 * ST[g]['q']:.0f} %, 접촉 뒤 남은 시간 몫 {100 * ST[g]['dirty']:.1f} %")
    # what f does to a box lap: f(box lap)/f(empty lap) with a single T_ref
    say("     같은 T_ref 하나로 쳤을 때 상자 바퀴 보상 / 빈 바퀴 보상: " + " ".join(f"{VN[n]} {fdf(n.split('|')[0], np.median(tb), med_e)[0]:.2f}"
                                                         for n in ("P1", "P3", "P5", "X0.5")))

# speed-contact elasticity (box-front cap: -75 % hard for x0.886 speed in the last 4 m) -> contacts ∝ v^11.5
K_EL = 11.5

# ------------------------------------------------------------------ 3. strategies
say(f"\n==== 3. 전략별 세션당 기대 return - (i) 그대로 [바퀴] (상자 단계 60 s; 상한 효과 세게 -75 %, 약하게 -70 %, 벽 세게 -50 %; (vi) +3 % 빠르게 -> 접촉 x{1.03 ** K_EL:.2f}) ====")
SN = {"ii": "(ii)박은뒤어디서나", "iii": "(iii)그무렵", "iv": "(iv)그상자만", "v": "(v)상자구간내내", "vi": "(vi)3%빠르게"}
for g in GROUPS:
    st, rh = ST[g], RH[g]; T = rh["lap"]; nh = st["hits"]; other = rh["W2"] / T * 3 - 1
    eff = {"ii": (-rh["per_s"] * T * rh["W2"] * nh, -nh * (0.75 * 0.9 * rh["Ph"] + 0.75 * other * rh["pb"]), -nh * 0.7 * 0.9 * rh["Ps"]),
           "iii": (-rh["per_s"] * T * rh["W3"] * nh, -nh * 0.75 * 0.8 * rh["Ph"], -nh * 0.7 * 0.8 * rh["Ps"]),
           "iv": (-rh["bp"] * T * nh, -nh * 0.75 * rh["Ph"], -nh * 0.7 * rh["Ps"]),
           "v": (-0.57 * T, -(0.75 * st["hb"] + 0.5 * st["hw"]), -0.7 * st["sb"]),
           "vi": (0.03 * 120.0 / 1.03, (1.03 ** K_EL - 1) * st["h_all"], (1.03 ** K_EL - 1) * st["s_all"])}
    say(f"  {g} (T {T:.2f} s, 상자 바퀴 깨끗한 몫 {100 * st['q']:.0f} %): " + " ; ".join(f"{SN[k]} 시간 {e[0]:+.2f}s 세게 {e[1]:+.3f} 약 {e[2]:+.3f}" for k, e in eff.items()))
    for n in VARS:
        vv = val(n, T, T, st["q"])
        res = {k: e[0] * vv["w"] - e[1] * vv["H"] - e[2] * vv["S"] for k, e in eff.items()}
        best = max(res, key=res.get)
        say(f"    {VN[n]:<16} " + " | ".join(f"{SN[k]} {res[k]:+.2f}" for k in SN) + f"  -> 최선 {SN[best] if res[best] > 0 else '(i)그대로'}")

# ------------------------------------------------------------------ 4. wide pass
say("\n==== 4. 넓게 비키기(이상 실행 복제 실험)의 통과당 값 [바퀴 x 1000] ====")
AW = {"hs43b": {"0.3s": (-0.10, 0.37, 41), "0.6s": (0.12, 0.15, 74), "1.0s": (0.12, 2.08, 108)},
      "scan31b": {"0.3s": (0.61, 0.28, 80), "0.6s": (1.17, 0.98, 123), "1.0s": (3.27, 2.11, 196)}}
for pol, d_ in AW.items():
    T = RH[f"{pol} 이상"]["lap"]; q = ST[f"{pol} 이상"]["q"]
    say(f"  {pol}: " + " || ".join(f"{VN[n]} " + " ".join(f"{k} {1000 * (-dh / 100 * val(n, T, T, q)['H'] - ds_ / 100 * val(n, T, T, q)['S'] - ms / 1000 * val(n, T, T, q)['w']):+.0f}"
                                                         for k, (dh, ds_, ms) in d_.items()) for n in VARS))

# ------------------------------------------------------------------ 5. signal + state dependence
say("\n==== 5. 학습 신호와 상태 의존 ====")
gl = GAM * LAM
n = 73
say(f"  바퀴 끝 보상이 바퀴 안 결정에 닿는 몫((γλ)^k, critic이 이번 바퀴 경과 시간을 모를 때): 끝 직전 1.0, 중간 {gl ** (n // 2):.2f}, 시작 {gl ** (n - 1):.3f}, 평균 {np.mean(gl ** np.arange(n)):.2f}")
for n_ in ("P1", "P3", "P5", "X0.5"):
    k_ = n_
    rows = []
    for lag in (0.3, 1.0, 3.0):
        f1, d1 = fdf(k_, 7.3 + lag, 7.3); f0, d0 = fdf(k_, 7.3, 7.3)
        rows.append(f"{lag:.1f} s 늦은 바퀴 {(d1 + 1 / 7.3) / (d0 + 1 / 7.3):.2f}")
    say(f"  {VN[n_]}: 이번 바퀴의 남은 시간 1 s 값(제 페이스 대비) " + ", ".join(rows) + " -> 최적의 '얼마나 서두를지'가 이번 바퀴 경과 시간에 따라 달라짐")
for g in GROUPS:
    say(f"  {g}: (나)에서 '이번 바퀴는 이미 접촉' 상태 시간 몫 {100 * ST[g]['dirty']:.1f} % (그동안 바퀴 보상은 이미 g로 정해져 시간·약한 접촉의 값이 다음 바퀴 몫만 남음)")
LOG.close()
