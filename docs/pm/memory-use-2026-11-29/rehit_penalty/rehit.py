"""재접촉 벌점("같은 상자에 n번째로 닿으면 벌점이 더 큼") 사전 검증 -- 학습 없음, CPU, 기존 기록만.

기본 보상 = 지금 hs43b 보상: 세게 닿으면 그 뒤 return 끊기(값 V1 = 2.66바퀴, 비키기 신호 복제 측정), 약한 접촉 비용 Vs = 0.07바퀴.
추가 벌점: 같은 세션·같은 상자에 '닿은 통과'의 k번째(k = 1이 첫 접촉)에 (a) 선형 (k-1)c, (b) 고정 c(k >= 2), (c) 상한 min(k-1, 2)c.
c = m x V1, m in {0.5, 1, 2, 4}. 세는 방식: 세게만 / 약한 것 포함. 통과(만남) 단위로 셈(끼인 채 같은 만남 안 재접촉은 같은 k) -- 접촉
시작 단위로 세면 어떻게 되는지는 G에서.
A. 이유의 크기: 다시 닿음을 없애는 정책의 추가 return [바퀴/상자 세션], 지금 보상 대비 배율, update 단위(상자-분 환산).
B. 닿음 -> 다음 통과 시간 간격의 분포(시계로 다음 접근을 맞힐 수 있나).
C. 5.5 m/s 상한의 시간 대가: 기록의 속도로 근사, 상자 앞 상한 실측(비키기 신호 실험 3)으로 보정.
D. 전략 (i) 그대로 (ii) 박은 뒤 어디서나 상한 (iii) 박은 뒤 '한 바퀴 뒤 그 무렵'만 상한 (iv) 그 상자 앞에서만 상한 -- 박음 한 번당 기대 return.
E. 신호 대 잡음: 다시 만남 결정의 advantage(c별), critic이 '그 상자의 지난 결과'를 알 때와 모를 때.
F. 대회 점수(최고 연속 무접촉 바퀴): 접촉 하나를 지웠을 때 점수 변화 -- 첫 접촉 대 다시 닿음.
G. 끼임: 닿은 만남 하나 안의 접촉 시작 수, 접촉 시작 단위로 셀 때의 벌점.
출력 rehit.txt (이 폴더)"""
import os, sys, json
import numpy as np
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/docs/research/plan-output-2026-11-01/tools")
from rec_lib import Rec, along_track  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
D = "/data/pm-memory-use-2026-11-29"
LOG = open(os.path.join(OUT, "rehit.txt"), "w")
rng = np.random.default_rng(3)
V1, VS, DT = 2.66, 0.07, 0.1
MS = [0.0, 0.5, 1.0, 2.0, 4.0]
VARS = {"선형": lambda k, c: (k - 1) * c, "고정": lambda k, c: c * (k >= 2), "상한": lambda k, c: min(k - 1, 2) * c}


def say(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)


E = {}
for fn in ("enc_ideal.json", "enc_map.json"):
    E.update(json.load(open(f"{D}/{fn}")))
GROUPS = {"hs43b 이상": ["hs43b_s1112", "hs43b_s1", "hs43b_s1128", "hs43b_s1201"],
          "scan31b 이상": ["scan31b_s1112", "scan31b_s1", "scan31b_s1128", "scan31b_s1201"],
          "hs43b MAP": ["hs43b_map"], "scan31b MAP": ["scan31b_map"]}

# ------------------------------------------------------------------ per-session tables
SESS = {}
for g, labs in GROUPS.items():
    rows = []
    for lab in labs:
        R = Rec(E[lab]["file"]); rm_k = E[lab]["rm_k"]
        s, lapi, Lap = along_track(R.z, R.T)
        by = {}
        for e in E[lab]["enc"]:
            by.setdefault((e["b"], e["j"]), []).append(e)
        for b in range(R.B):
            encs = [(j, sorted(L, key=lambda e: e["t0"])) for (bb, j), L in by.items() if bb == b]
            le = np.nonzero(np.diff(lapi[:, b]) > 0)[0] + 1
            ons = {"any": np.nonzero(R.d[:, b, :3].sum(1) > 0)[0], "hard": np.nonzero(R.d[:, b, 3:6].sum(1) > 0)[0]}
            box_on = {"any": np.nonzero(R.d[:, b, 1] > 0)[0], "hard": np.nonzero(R.d[:, b, 4] > 0)[0]}
            passes = []
            for j, L in encs:
                k_any = k_hard = 0
                for i, e in enumerate(L):
                    a = (e["any"] > 0) or (e["hard"] > 0); h = e["hard"] > 0
                    win = (e["t0"] - 1, e["t1"] + 1)
                    on_a = [int(t) for t in box_on["any"] if win[0] <= t <= win[1]]
                    on_h = [int(t) for t in box_on["hard"] if win[0] <= t <= win[1]]
                    if a:
                        k_any += 1
                    if h:
                        k_hard += 1
                    passes.append(dict(j=j, i=i, t0=e["t0"], t1=e["t1"], tmin=e["tmin"], any=a, hard=h, clear=e["clear"],
                                       k_any=k_any if a else 0, k_hard=k_hard if h else 0, on_a=on_a, on_h=on_h,
                                       prev_any=(i > 0 and ((L[i - 1]["any"] > 0) or (L[i - 1]["hard"] > 0))),
                                       prev_hard=(i > 0 and L[i - 1]["hard"] > 0), v=e["v"]))
            v = np.abs(R.st[:R.T, b, 3].astype(float))
            rows.append(dict(lab=lab, b=b, le=le, ons=ons, passes=passes, v=v, rm_k=rm_k, T=R.T))
    SESS[g] = rows

# ------------------------------------------------------------------ A. size of the reason
say("==== A. 다시 닿음을 없애는 정책의 추가 return [바퀴/상자 세션 120 s, 상자 60 s] (세게 V1 2.66, 약하게 0.07) ====")
A_res = {}
for g, rows in SESS.items():
    for cnt in ("hard", "any"):
        base = []; extra = {(vn, m): [] for vn in VARS for m in MS}
        for r in rows:
            b0 = 0.0; ex = {(vn, m): 0.0 for vn in VARS for m in MS}
            for p in r["passes"]:
                k = p["k_hard"] if cnt == "hard" else p["k_any"]
                if k >= 2:
                    b0 += V1 if p["hard"] else VS
                    for vn, f in VARS.items():
                        for m in MS:
                            ex[(vn, m)] += f(k, m * V1)
            base.append(b0)
            for kk in ex:
                extra[kk].append(ex[kk])
        base = np.array(base)
        A_res[(g, cnt)] = dict(base=base.mean(), extra={kk: float(np.mean(v)) for kk, v in extra.items()})
        line = f"  {g} [{'세게만' if cnt == 'hard' else '약한 것 포함'} 셈] 지금 보상 이득 {base.mean():.3f}"
        for vn in VARS:
            line += f" | {vn}: " + " ".join(f"m{m}: {base.mean() + np.mean(extra[(vn, m)]):.2f}(x{(base.mean() + np.mean(extra[(vn, m)])) / max(base.mean(), 1e-9):.1f})" for m in MS[1:])
        say(line)
# k distribution among re-contacts
for g, rows in SESS.items():
    ks = [p["k_any"] for r in rows for p in r["passes"] if p["k_any"] >= 2]
    kh = [p["k_hard"] for r in rows for p in r["passes"] if p["k_hard"] >= 2]
    say(f"  {g}: 다시 닿음의 k 분포(약 포함) 2: {np.mean(np.array(ks) == 2) * 100:.0f} %, 3: {np.mean(np.array(ks) == 3) * 100:.0f} %, 4+: {np.mean(np.array(ks) >= 4) * 100:.0f} % (n {len(ks)}); "
        f"세게만 n {len(kh)}, 평균 k-1 {np.mean(np.array(kh) - 1) if kh else float('nan'):.2f}")
# per update (box-minute scaling)
say("\n  update 단위 (상자-분으로 환산; 시험 상자 단계 58 s = 0.97 상자-분; update return = 결정 x 0.0128바퀴)")
CFG = {"hs43b 지금(40 s 판, 상자 판 50 %)": (470 * 0.5, 376e3 * 0.0128), "hs43b 새 판(120 s, 상자 판 80 %, 60 s에 치움)": (470 * 0.8 * 0.5, 376e3 * 0.0128),
       "hs43b 새 판(120 s, 상자 판 80 %, 안 치움)": (470 * 0.8, 376e3 * 0.0128)}
for cfg, (bm, Rupd) in CFG.items():
    for g in ("hs43b 이상", "scan31b 이상", "hs43b MAP"):
        a = A_res[(g, "hard")]; n_sess = bm / 0.97
        cur = a["base"] * n_sess
        say(f"  {cfg}, 접촉률은 '{g}' 기준: 지금 보상 {cur:.1f}바퀴/update ({100 * cur / Rupd:.2f} %) | 고정 벌점 m1: {(a['base'] + a['extra'][('고정', 1.0)]) * n_sess:.1f} "
            f"({100 * (a['base'] + a['extra'][('고정', 1.0)]) * n_sess / Rupd:.2f} %) | 고정 m4: {(a['base'] + a['extra'][('고정', 4.0)]) * n_sess:.1f} "
            f"({100 * (a['base'] + a['extra'][('고정', 4.0)]) * n_sess / Rupd:.2f} %) | 선형 m4: {(a['base'] + a['extra'][('선형', 4.0)]) * n_sess:.1f}")
say("  (학습 중 상자 접촉률은 이상 실행 시험의 약 1.5-1.7배: hs43b 0.26 대 0.15, scan31b 0.40 대 0.27 /상자-분)")

# ------------------------------------------------------------------ B. timing hit -> next pass
say("\n==== B. 닿음 -> 같은 상자 다음 통과 간격 [s] (시계로 다음 접근을 맞힐 수 있나) ====")
B_res = {}
for g, rows in SESS.items():
    d_hit, d_leave, d_clean = [], [], []
    for r in rows:
        byj = {}
        for p in r["passes"]:
            byj.setdefault(p["j"], []).append(p)
        for L in byj.values():
            for a, b2 in zip(L[:-1], L[1:]):
                if a["any"]:
                    d_hit.append((b2["tmin"] - a["tmin"]) * DT); d_leave.append((b2["t0"] - a["t1"]) * DT)
                else:
                    d_clean.append((b2["tmin"] - a["tmin"]) * DT)
    d_hit, d_leave, d_clean = map(np.array, (d_hit, d_leave, d_clean))
    q = lambda x, p: float(np.percentile(x, p))
    B_res[g] = dict(q5=q(d_hit, 5), q10=q(d_hit, 10), q50=q(d_hit, 50), q90=q(d_hit, 90), q95=q(d_hit, 95), clean50=q(d_clean, 50),
                    clean_iqr=q(d_clean, 75) - q(d_clean, 25), n=len(d_hit))
    say(f"  {g} (닿은 쌍 {len(d_hit)}): 닿음 가장 가까운 순간 -> 다음 통과 중앙 {q(d_hit, 50):.1f} s, p10-p90 {q(d_hit, 10):.1f}-{q(d_hit, 90):.1f} "
        f"(폭 {q(d_hit, 90) - q(d_hit, 10):.1f} s), p5-p95 폭 {q(d_hit, 95) - q(d_hit, 5):.1f} s | 상자를 벗어난 뒤 -> 다시 2 m 안 중앙 {q(d_leave, 50):.1f}, "
        f"p10-p90 폭 {q(d_leave, 90) - q(d_leave, 10):.1f} s | 안 닿은 쌍 중앙 {q(d_clean, 50):.1f}, IQR {q(d_clean, 75) - q(d_clean, 25):.2f} s")

# ------------------------------------------------------------------ C. cap cost
say("\n==== C. 5.5 m/s 상한의 시간 대가 ====")
C_res = {}
for g in ("hs43b 이상", "scan31b 이상", "hs43b MAP", "scan31b MAP"):
    dil_all, lapt = [], []
    for r in SESS[g]:
        v = r["v"][620:]                                     # boxes gone: the empty-track laps
        v = v[v > 1.0]
        if len(v):
            dil_all.append(np.mean(v / np.minimum(v, 5.5) - 1.0))
        le = r["le"][r["le"] > 620]
        if len(le) > 2:
            lapt.append(np.median(np.diff(le)) * DT)
    C_res[g] = dict(dil=float(np.mean(dil_all)), lap=float(np.median(lapt)))
# calibration on the box-front cap (mem records with boxvis): approx cost while a box is <= 10 m ahead in 2-60 s
cal = {}
for pol, meas in (("hs43b", 0.583), ("scan31b", 0.555)):
    z = np.load(f"{D}/mem_{pol}_s1112.npz"); bv = np.load(f"{D}/mem_{pol}_s1112_boxvis.npz")
    v = np.abs(z["st"][20:600, :, 3].astype(float)); ds = bv["ds"][20:600].astype(float); lv = bv["live"][20:600]
    on = (lv & (ds > 0) & (ds < 10)).any(-1)
    ext = (np.where(on & (v > 0.5), v / np.minimum(v, 5.5) - 1.0, 0.0)).sum(0) * DT        # extra seconds per session
    lap = C_res[f"{pol} 이상"]["lap"]
    approx = float(np.mean(ext) / lap)
    cal[pol] = dict(approx=approx, meas=meas, k=meas / approx, on_share=float(on.mean()))
    say(f"  {pol}: 상자 앞 10 m 상한(2-60 s) 근사 {approx:.3f}바퀴/세션 대 실측 {meas:.3f} -> 보정 {meas / approx:.2f}배; 상한이 걸린 시간 몫 {100 * on.mean():.0f} %")
for g, c in C_res.items():
    pol = g.split()[0]
    per_s = c["dil"] * cal[pol]["k"] / c["lap"]               # laps lost per second of cap anywhere
    c["per_s"] = per_s
    say(f"  {g}: 바퀴 {c['lap']:.2f} s, 어디서나 상한 1 s당 {per_s:.4f}바퀴 (한 바퀴 내내 {per_s * c['lap']:.3f}바퀴); 상자 하나 앞(10 m) 한 번 "
        f"{cal[pol]['meas'] / (58.0 / C_res[pol + ' 이상']['lap'] * 3):.4f}바퀴")

# ------------------------------------------------------------------ D. strategies
say("\n==== D. 박음 한 번 뒤 다음 통과까지, 전략별 기대 return - (i) [바퀴] (세게 기준; 상한의 효과 r = 0.75: 실측 -74~-76 %) ====")
R_EFF = 0.75
D_res = {}
for g in ("hs43b 이상", "scan31b 이상", "hs43b MAP", "scan31b MAP"):
    rows = SESS[g]
    pp = [p for r in rows for p in r["passes"] if p["prev_any"]]
    pc = [p for r in rows for p in r["passes"] if (not p["prev_any"]) and p["i"] > 0]
    P_h = np.mean([p["hard"] for p in pp]); P_s = np.mean([p["any"] and not p["hard"] for p in pp])
    p_base = np.mean([p["hard"] for p in pc])
    Bq = B_res[g]; Cc = C_res[g]; pol = g.split()[0]
    lap = Cc["lap"]
    W2 = Bq["q90"] + 0.5                                       # (ii) hold from the hit until the box is passed again (90 %)
    W3_80 = (Bq["q90"] - Bq["q10"]) + 1.5; W3_90 = (Bq["q95"] - Bq["q5"]) + 1.5
    box_pass = cal[pol]["meas"] / (58.0 / C_res[pol + " 이상"]["lap"] * 3)
    other = W2 / lap * 3 - 1                                    # other box passes inside (ii)'s window
    say(f"  {g}: 닿은 뒤 다음 통과 세게 {100 * P_h:.1f} %, 약하게만 {100 * P_s:.1f} % (n {len(pp)}); 다른 통과의 세게 {100 * p_base:.2f} %; "
        f"(ii) 창 {W2:.1f} s, (iii) 80 % 창 {W3_80:.1f} s / 90 % {W3_90:.1f} s")
    tab = []
    for m in MS:
        c = m * V1
        L_h, L_s = V1 + c, VS + c                              # the 2nd contacted pass: every variant charges c
        loss = P_h * L_h + P_s * L_s
        g2 = R_EFF * 0.9 * loss + R_EFF * other * p_base * V1 - Cc["per_s"] * W2
        g3 = R_EFF * 0.8 * loss - Cc["per_s"] * W3_80
        g3b = R_EFF * 0.9 * loss - Cc["per_s"] * W3_90
        g4 = R_EFF * 1.0 * loss - box_pass
        tab.append((m, c, loss, g2, g3, g3b, g4))
        say(f"    m={m} (c {c:.2f}): (i) 기대 손실 {loss:.3f} | (ii) 어디서나 {g2:+.3f} (대가 {Cc['per_s'] * W2:.3f}) | (iii) 그 무렵 80 % {g3:+.3f} / 90 % {g3b:+.3f} "
            f"(대가 {Cc['per_s'] * W3_80:.3f}) | (iv) 그 상자만 {g4:+.3f} (대가 {box_pass:.3f}) | (iv)-(ii) {g4 - g2:+.3f}, (iii)-(ii) {g3 - g2:+.3f}")
    # break-even c for (ii) vs (i)
    cost2 = Cc["per_s"] * W2 - R_EFF * other * p_base * V1
    c_star = (cost2 / (R_EFF * 0.9) - (P_h * V1 + P_s * VS)) / max(P_h + P_s, 1e-9)
    say(f"    (ii)가 (i)보다 이득이 되는 c > {c_star:.2f}바퀴 (= {c_star / V1:.2f} V1)")
    D_res[g] = dict(tab=tab, c_star=c_star, P_h=P_h, P_s=P_s, W2=W2)
# exposure of a "slow after any hit" policy
say("  '박은 뒤 어디서나 느리게'의 노출: 상자 세션(상자 60 s)당 박음(약 포함 첫 접촉 + 다시) 수 x (ii) 창")
for g in ("hs43b 이상", "scan31b 이상", "hs43b MAP", "scan31b MAP"):
    n_hits = np.mean([sum(p["any"] for p in r["passes"]) for r in SESS[g]])
    W2 = D_res[g]["W2"]
    say(f"    {g}: 박음 {n_hits:.2f}/세션 -> 상자 단계의 {100 * min(1, n_hits * W2 / 58):.0f} %를 상한으로 달림, 잃는 바퀴 {n_hits * C_res[g]['per_s'] * W2:.2f}/세션 "
        f"(학습 접촉률 1.6배면 {100 * min(1, 1.6 * n_hits * W2 / 58):.0f} %)")

# ------------------------------------------------------------------ E. signal to noise
say("\n==== E. 다시 만남 결정 하나의 신호 대 잡음 (조향 잡음 1 sd = 여유 1.8 cm, 다른 잡음 sd 0.14바퀴) ====")
for g in ("hs43b 이상", "scan31b 이상", "hs43b MAP", "scan31b MAP"):
    pp = [p for r in SESS[g] for p in r["passes"] if p["prev_any"]]
    cl = np.array([p["clear"] for p in pp if not p["any"]])
    f0 = np.mean((cl >= 0) & (cl < 0.02)) * (1 - np.mean([p["any"] for p in pp])) / 2.0     # per cm, of all re-passes
    pc = [p for r in SESS[g] for p in r["passes"] if (not p["prev_any"]) and p["i"] > 0]
    p_b = np.mean([p["hard"] for p in pc]); p = D_res[g]["P_h"]
    dp = f0 * 1.8
    out = []
    for m in MS:
        L = V1 + m * V1
        var_c = 0.14 ** 2 + L ** 2 * p * (1 - p)
        var_n = var_c + ((p - p_b) * L) ** 2
        d_c, d_n = dp * L / np.sqrt(var_c), dp * L / np.sqrt(var_n)
        out.append(f"m{m}: 신호 {dp * L:.3f} / 잡음 sd {np.sqrt(var_n):.2f} -> d {d_n:.3f} (critic이 지난 결과 알면 {d_c:.3f}), 부호 2σ에 결정 {(2 / d_n) ** 2:,.0f} / {(2 / d_c) ** 2:,.0f}")
    say(f"  {g}: 여유 0-2 cm 밀도 {100 * f0:.1f} %p/cm -> 1 sd 잡음의 접촉 확률 변화 {100 * dp:.1f} %p; 다시 만남 세게 {100 * p:.1f} % (보통 {100 * p_b:.2f} %)")
    for o in out:
        say("    " + o)

# ------------------------------------------------------------------ F. competition score
say("\n==== F. 대회 점수(세션 최고 연속 무접촉 바퀴): 닿은 통과 하나를 지웠을 때 점수가 오르는 양 ====")


def best_streak(le, on):
    cur = best = 0; prev = -1
    on = np.asarray(on)
    for te in le:
        clean = not np.any((on > prev) & (on <= te))
        cur = cur + 1 if clean else 0; best = max(best, cur); prev = te
    return best


for g in ("hs43b 이상", "scan31b 이상", "hs43b MAP", "scan31b MAP"):
    for mode in ("any", "hard"):
        dk = {1: [], 2: [], 3: []}; t_k = {1: [], 2: [], 3: []}
        for r in SESS[g]:
            base_on = r["ons"][mode]
            s0 = best_streak(r["le"], base_on)
            for p in r["passes"]:
                k = p["k_any"] if mode == "any" else p["k_hard"]
                if k == 0:
                    continue
                rm = set(p["on_a"] if mode == "any" else p["on_h"])
                # all onsets of this encounter window (box + walls hit while dodging it)
                rm |= {int(t) for t in base_on if p["t0"] - 1 <= t <= p["t1"] + 1}
                on2 = [t for t in base_on if int(t) not in rm]
                dk[min(k, 3)].append(best_streak(r["le"], on2) - s0); t_k[min(k, 3)].append(p["tmin"] * DT)
        say(f"  {g} [{'모든 접촉' if mode == 'any' else '세게만'}이 연속을 끊음]: " + " | ".join(
            f"{'첫' if k == 1 else ('2번째' if k == 2 else '3번째+')} 접촉 지움 +{np.mean(v):.2f} (n {len(v)}, 평균 시각 {np.mean(t_k[k]):.0f} s)" for k, v in dk.items() if v))

# ------------------------------------------------------------------ G. stuck
say("\n==== G. 끼임: 닿은 통과 하나 안의 상자 접촉 시작 수 (같은 만남 안 재접촉) ====")
for g in ("hs43b 이상", "scan31b 이상", "hs43b MAP", "scan31b MAP"):
    na = np.array([len(p["on_a"]) for r in SESS[g] for p in r["passes"] if p["any"]])
    nh = np.array([len(p["on_h"]) for r in SESS[g] for p in r["passes"] if p["hard"]])
    tot_extra = np.sum(np.maximum(na - 1, 0)); n_re_pass = sum(1 for r in SESS[g] for p in r["passes"] if p["k_any"] >= 2)
    lin_on = np.mean([sum(range(1, int(x))) for x in na]) if len(na) else 0
    say(f"  {g}: 닿은 통과 {len(na)}개, 접촉 시작 2개 이상 {100 * np.mean(na >= 2):.0f} % (5개 이상 {100 * np.mean(na >= 5):.0f} %, 최대 {na.max() if len(na) else 0}); "
        f"같은 통과 안 추가 접촉 {tot_extra}개 대 '다음 통과에서 다시 닿음' {n_re_pass}개; 접촉 시작 단위 선형 벌점이면 닿은 통과 하나에 평균 {lin_on:.1f}c "
        f"(세게 시작 2개 이상 {100 * np.mean(nh >= 2) if len(nh) else 0:.0f} %)")
LOG.close()
