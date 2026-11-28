"""'랩타임 보상을 갈수록 가파르게' 사전 검증 -- 학습 없음, CPU, 기존 기록(예선 시험 이상 실행 시드 4개 / 실차 방식 MAP)과 앞 분석의 측정값.

보상 변형 (f는 기준 랩 T_ref에서 1이 되게 맞춤; T_ref = 그 조건의 지금 랩):
  R0  지금: 바퀴마다 +1 (시간당 1/T), 세게 닿으면 그 뒤 return 끊기, 접촉 비용(세게 0.2 / 약하게 0.07바퀴)
  A_p 모든 바퀴에 f(T) = (T_ref/T)^p, p = 2, 3, 5
  B_t 모든 바퀴에 f(T) = exp(-(T - T_ref)/tau), tau = 1.0, 0.5 s
  C_p 모든 바퀴 +1 + 접촉 없는 바퀴에만 덤 f(T) (p = 3)
  D_p 접촉 없는 바퀴에만 f(T), 접촉한 바퀴 0 (p = 3)
  E   R0 + 세션 최고 무충돌 랩이 갱신될 때 f(T)의 증가분(p = 3); 상자가 있는 동안의 바퀴가 최고가 될 확률 0.07(P2 검증: 최고 랩 91-94 %가 치운 뒤)
가치(γ = 0.995/결정 -> 지평 20 s; 계속 가치 V = 20 x 바퀴당 기대 보상 / T):
  시간 1 s 한 번의 값 w, 세게 한 번의 값 H(끊긴 계속 가치 + 비용 + 그 바퀴 덤 잃음), 약한 접촉 S, 영구 랩 단축 Δ의 값 = |dV/dT| Δ.
  교환 비율 = H / w [s] = '세게 한 번이 몇 초의 운전과 같은가'.
전략(상자 단계 60 s, 세션당): (i) 그대로 (ii) 박은 뒤 어디서나 상한 (iii) 한 바퀴 뒤 그 무렵만 (iv) 그 상자 앞만 (v) 상자 구간 내내 상한
  (vi) 지금보다 3 % 빠르게(접촉 증가는 상자 앞 상한 실험에서 얻은 속도-접촉 탄력으로).
출력 laptime.txt (이 폴더)"""
import os, sys, json
import numpy as np
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/docs/research/plan-output-2026-11-01/tools")
from rec_lib import Rec, along_track  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
D = "/data/pm-memory-use-2026-11-29"
LOG = open(os.path.join(OUT, "laptime.txt"), "w")
GAM, LAM, DT = 0.995, 0.95, 0.1
H_COST, S_COST = 0.2, 0.07
P_BEST_BOX = 0.07


def say(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)


# ------------------------------------------------------------------ reward variants: w, H, S, permanent value
def variant(name, T, Tref, q):
    """q = share of laps with no contact (lap-conditioned variants). returns dict(w, H, S, perm(Δ)) in laps"""
    if name == "R0":
        f, df = 1.0, 0.0; rate = 1.0 / T; w = 1.0 / T
        V = 20 * rate; H = V + H_COST; S = S_COST; dV = 20 / T ** 2
    elif name.startswith("A"):
        p = float(name[1:]); f = (Tref / T) ** p; df = p * f / T
        V = 20 * f / T; w = (df + f / T); H = V + H_COST; S = S_COST; dV = 20 * (p + 1) * f / T ** 2
    elif name.startswith("B"):
        tau = float(name[1:]); f = np.exp(-(T - Tref) / tau); df = f / tau
        V = 20 * f / T; w = (df + f / T); H = V + H_COST; S = S_COST; dV = 20 * (df + f / T) / T
    elif name.startswith("C"):
        p = float(name[1:]); f = (Tref / T) ** p; df = p * f / T
        V = 20 * (1 + f * q) / T; w = (1 + f * q) / T + df * q; H = V + H_COST + f * q; S = S_COST + f * q
        dV = 20 * ((1 + f * q) / T + df * q) / T
    elif name.startswith("D"):
        p = float(name[1:]); f = (Tref / T) ** p; df = p * f / T
        V = 20 * f * q / T; w = f * q / T + df * q; H = V + H_COST + f * q; S = S_COST + f * q
        dV = 20 * (f * q / T + df * q) / T
    elif name == "E":
        p = 3.0; f = 1.0; df = p / T
        V = 20 / T; w = 1.0 / T + P_BEST_BOX * df; H = V + H_COST; S = S_COST; dV = 20 / T ** 2
    return dict(w=w, H=H, S=S, dV=dV)


VARS = ["R0", "A2", "A3", "A5", "B1.0", "B0.5", "C3", "D3", "E"]
VN = {"R0": "지금(+1/바퀴)", "A2": "(a) p=2 모든 바퀴", "A3": "(a) p=3", "A5": "(a) p=5", "B1.0": "(b) 지수 τ=1 s", "B0.5": "(b) 지수 τ=0.5 s",
      "C3": "(c) +1 + 깨끗한 바퀴 덤 p=3", "D3": "(d) 깨끗한 바퀴만 p=3", "E": "(e) 최고 랩 갱신분"}

say("==== 1-2. 교환 비율: 세게 한 번 = 몇 초의 운전 (H/w), 약한 접촉 = 몇 초 (S/w), 영구 랩 단축 0.05 / 0.1 / 0.3 s의 값 ÷ 세게 한 번 ====")
say("  (T_ref 7.3 s, 깨끗한 바퀴 몫 q = 0.95)")
for T in (9.0, 8.0, 7.5, 7.0):
    line = f"  T={T:.1f} s:"
    for vn in VARS:
        v = variant(vn, T, 7.3, 0.95)
        line += f" | {vn} 세게 {v['H'] / v['w']:.1f} s, 약 {v['S'] / v['w']:.2f} s, 단축 {v['dV'] * 0.05 / v['H']:.3f}/{v['dV'] * 0.1 / v['H']:.3f}/{v['dV'] * 0.3 / v['H']:.3f}"
    say(line)
say("  변형별 세게 한 번의 값 H [바퀴] at T_ref: " + " ".join(f"{vn} {variant(vn, 7.3, 7.3, 0.95)['H']:.2f}" for vn in VARS))
say("  변형별 시간 1 s의 값 w [바퀴] at T_ref: " + " ".join(f"{vn} {variant(vn, 7.3, 7.3, 0.95)['w']:.3f}" for vn in VARS))

# ------------------------------------------------------------------ session data
E = {}
for fn in ("enc_ideal.json", "enc_map.json"):
    E.update(json.load(open(f"{D}/{fn}")))
GROUPS = {"hs43b 이상": ["hs43b_s1112", "hs43b_s1", "hs43b_s1128", "hs43b_s1201"],
          "scan31b 이상": ["scan31b_s1112", "scan31b_s1", "scan31b_s1128", "scan31b_s1201"],
          "hs43b MAP": ["hs43b_map"], "scan31b MAP": ["scan31b_map"]}
# from the rehit check (rehit.txt B-D): re-contact after a contact (hard, soft-only), hits/session, windows, cap cost
RH = {"hs43b 이상": dict(Ph=0.020, Ps=0.040, W2=11.6, W3=4.9, lap=7.10, per_s=0.0172, bp=0.0238, pb=0.0015),
      "scan31b 이상": dict(Ph=0.158, Ps=0.018, W2=11.2, W3=4.3, lap=7.20, per_s=0.0168, bp=0.0230, pb=0.0070),
      "hs43b MAP": dict(Ph=0.485, Ps=0.098, W2=11.9, W3=4.9, lap=7.85, per_s=0.0096, bp=0.0238, pb=0.0247),
      "scan31b MAP": dict(Ph=0.429, Ps=0.157, W2=13.3, W3=6.1, lap=7.90, per_s=0.0089, bp=0.0230, pb=0.0156)}
ST = {}
for g, labs in GROUPS.items():
    hb, hw, sb, sw, hits, qa, qh, dirty, nl = [], [], [], [], [], [], [], [], []
    hb_all, hw_all, sb_all, sw_all = [], [], [], []
    for lab in labs:
        R = Rec(E[lab]["file"]); rm = E[lab]["rm_k"]
        s, lapi, Lap = along_track(R.z, R.T)
        for b in range(R.B):
            d = R.d[:, b]
            hb.append(d[:rm, 4].sum()); hw.append(d[:rm, 3].sum())
            sb.append(max(d[:rm, 1].sum() - d[:rm, 4].sum(), 0)); sw.append(max(d[:rm, 0].sum() - d[:rm, 3].sum(), 0))
            hb_all.append(d[:, 4].sum()); hw_all.append(d[:, 3].sum())
            sb_all.append(max(d[:, 1].sum() - d[:, 4].sum(), 0)); sw_all.append(max(d[:, 0].sum() - d[:, 3].sum(), 0))
            le = np.nonzero(np.diff(lapi[:, b]) > 0)[0] + 1
            st_ = np.concatenate([[0], le[:-1]])
            anyc = d[:, :3].sum(1) > 0; hc = d[:, 3:6].sum(1) > 0
            for a0, a1 in zip(st_, le):
                if a1 > rm:
                    continue
                ca = np.nonzero(anyc[a0:a1])[0]
                qa.append(len(ca) == 0); qh.append(not hc[a0:a1].any()); nl.append(a1 - a0)
                dirty.append((a1 - a0 - ca[0]) if len(ca) else 0)
        hits += [sum(1 for e in E[lab]["enc"] if e["b"] == b and (e["any"] > 0 or e["hard"] > 0)) for b in range(R.B)]
    ST[g] = dict(hb=np.mean(hb), hw=np.mean(hw), sb=np.mean(sb), sw=np.mean(sw), hits=np.mean(hits), q=np.mean(qa), qh=np.mean(qh),
                 dirty=np.sum(dirty) / np.sum(nl), hb_all=np.mean(hb_all), hw_all=np.mean(hw_all), sb_all=np.mean(sb_all), sw_all=np.mean(sw_all))
    say(f"  {g}: 상자 단계(0-60 s) 세션당 세게 상자 {ST[g]['hb']:.2f} 벽 {ST[g]['hw']:.2f}, 약하게만 상자 {ST[g]['sb']:.2f} 벽 {ST[g]['sw']:.2f}; 박은 통과 {ST[g]['hits']:.2f}; "
        f"깨끗한 바퀴 몫(모든 접촉) {100 * ST[g]['q']:.0f} %, (세게) {100 * ST[g]['qh']:.0f} %; 접촉이 이미 난 바퀴에 남은 시간 몫 {100 * ST[g]['dirty']:.1f} % | "
        f"120 s 전체 세게 {ST[g]['hb_all'] + ST[g]['hw_all']:.2f}, 약하게만 {ST[g]['sb_all'] + ST[g]['sw_all']:.2f}")

# speed-contact elasticity from the box-front cap (dodge-signal exp. 3: box hard -74..-76 %)
el = {}
for pol in ("hs43b", "scan31b"):
    z = np.load(f"{D}/mem_{pol}_s1112.npz"); bv = np.load(f"{D}/mem_{pol}_s1112_boxvis.npz")
    v = np.abs(z["st"][20:600, :, 3].astype(float)); ds = bv["ds"][20:600].astype(float); lv = bv["live"][20:600]
    near = (lv & (ds > 0) & (ds < 4)).any(-1) & (v > 0.5)                 # the last 4 m before a box
    r = np.mean(v[near]) / np.mean(np.minimum(v[near], 5.5))
    el[pol] = np.log(1 / 0.25) / np.log(r)
    say(f"  속도-접촉 탄력({pol}): 상자 4 m 앞 평균 속도 {np.mean(v[near]):.2f} m/s, 5.5 상한이면 {np.mean(np.minimum(v[near], 5.5)):.2f} (x{1 / r:.3f}) "
        f"-> 세게 x0.25이므로 접촉 ∝ 속도^{el[pol]:.1f}")
K_EL = float(np.mean(list(el.values())))

# ------------------------------------------------------------------ 3. strategies
say(f"\n==== 3. 전략별 세션당 기대 return - (i) [바퀴] (상자 단계; 상한 효과 세게 -75 %, 약하게 -70 %, 벽 세게 -50 %; (vi) +3 % 빠르게, 접촉 x{1.03 ** K_EL:.2f}) ====")
STR = ["ii", "iii", "iv", "v", "vi"]
SN = {"ii": "(ii) 박은 뒤 어디서나", "iii": "(iii) 그 무렵만", "iv": "(iv) 그 상자만", "v": "(v) 상자 구간 내내", "vi": "(vi) 3 % 빠르게"}
for g in GROUPS:
    st, rh = ST[g], RH[g]
    T = rh["lap"]
    eff = {}
    other = rh["W2"] / T * 3 - 1
    # (dt seconds gained (+) / lost (-), d hard, d soft) per session
    nh = st["hits"]
    eff["ii"] = (-rh["per_s"] * T * rh["W2"] * nh, -nh * (0.75 * 0.9 * rh["Ph"] + 0.75 * other * rh["pb"]), -nh * 0.7 * 0.9 * rh["Ps"])
    eff["iii"] = (-rh["per_s"] * T * rh["W3"] * nh, -nh * 0.75 * 0.8 * rh["Ph"], -nh * 0.7 * 0.8 * rh["Ps"])
    eff["iv"] = (-rh["bp"] * T * nh, -nh * 0.75 * rh["Ph"], -nh * 0.7 * rh["Ps"])
    eff["v"] = (-0.57 * T, -(0.75 * st["hb"] + 0.5 * st["hw"]), -0.7 * st["sb"])
    m = 1.03 ** K_EL - 1
    eff["vi"] = (0.03 * 120.0 / 1.03, m * (st["hb_all"] + st["hw_all"]), m * (st["sb_all"] + st["sw_all"]))
    say(f"  {g} (T {T:.2f} s, 깨끗한 바퀴 {100 * st['q']:.0f} %): " + " ; ".join(f"{SN[k]} 시간 {v_[0]:+.2f} s, 세게 {v_[1]:+.3f}, 약하게 {v_[2]:+.3f}" for k, v_ in eff.items()))
    for vn in VARS:
        vv = variant(vn, T, T, st["q"])
        res = {k: e[0] * vv["w"] - e[1] * vv["H"] - e[2] * vv["S"] for k, e in eff.items()}
        best = max(res, key=res.get)
        say(f"    {VN[vn]:<22} " + " | ".join(f"{SN[k]} {res[k]:+.2f}" for k in STR) + f"  -> 가장 큰 것 {SN[best] if res[best] > 0 else '(i) 그대로'}")

# ------------------------------------------------------------------ 4. wide pass
say("\n==== 4. 넓게 비키기(이상 실행 복제 실험)의 통과당 값 [바퀴 x 1000] ====")
AW = {"hs43b": {"0.3 s": (-0.10, 0.37, 41), "0.6 s": (0.12, 0.15, 74), "1.0 s": (0.12, 2.08, 108)},
      "scan31b": {"0.3 s": (0.61, 0.28, 80), "0.6 s": (1.17, 0.98, 123), "1.0 s": (3.27, 2.11, 196)}}     # (d hard %p, d soft %p, ms)
for pol, d_ in AW.items():
    T = RH[f"{pol} 이상"]["lap"]; q = ST[f"{pol} 이상"]["q"]
    for vn in VARS:
        vv = variant(vn, T, T, q)
        say(f"  {pol} {VN[vn]:<22} " + " | ".join(f"{k}: {1000 * (-dh / 100 * vv['H'] - ds_ / 100 * vv['S'] - ms / 1000 * vv['w']):+.1f}" for k, (dh, ds_, ms) in d_.items()))

# ------------------------------------------------------------------ 5. learning signal
say("\n==== 5. 바퀴 끝 보상이 바퀴 안 결정에 닿는 크기 ((γλ)^k, critic이 이번 바퀴 경과 시간을 모를 때) ====")
gl = GAM * LAM
for T in (7.1, 7.9):
    n = int(round(T / DT))
    k = np.arange(n)
    say(f"  T {T} s: 바퀴 끝 직전 1.0, 바퀴 중간 {gl ** (n // 2):.2f}, 바퀴 시작 {gl ** (n - 1):.3f}, 바퀴 평균 {np.mean(gl ** k):.2f}")
for g in GROUPS:
    say(f"  {g}: (c)(d)에서 '이번 바퀴는 이미 접촉' 상태로 남은 시간 몫 {100 * ST[g]['dirty']:.1f} % -- 그동안은 덤이 이미 없어 다시 닿아도 덤 손해 0 (세게 끊김만 남음)")
LOG.close()
