"""실험 3 분석: 속도 상한 시험(cap_exam.py) 대 같은 시드·같은 배치의 상한 없는 시험(감사 C 기록).
세션마다 상자가 있는 0-60 s: 간 거리, 세게 닿은 상자·벽 수. 세게 닿은 상자 사건은 직전 분석의 events.py + classify.cls로
'일찍 보임 / 늦게 보임 / 끼임' x '첫 만남 / 아는 상자'로 나눔.
보상 환산: 학습 보상 = 바퀴(+1) - 접촉 비용. 상한으로 잃은 거리[바퀴]와 줄어든 세게 닿음으로 손익분기 '세게 닿음 한 번의 값'을 냄.
인자: 출력접두 라벨=기록.npz:events.json[:키] ... (첫째가 기준)"""
import sys, os, json
import numpy as np
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/docs/pm/ideal-collisions-2026-11-28/scripts")
from classify import cls

OUT = sys.argv[1]
LOG = open(OUT + ".txt", "w")
RNG = np.random.default_rng(0)


def say(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)


def boot_mean(x, cl, n=2000):
    x = np.asarray(x, float); cl = np.asarray(cl)
    u = np.unique(cl); idx = {c: np.nonzero(cl == c)[0] for c in u}
    s = [x[np.concatenate([idx[c] for c in RNG.choice(u, len(u))])].mean() for _ in range(n)]
    return x.mean(), np.percentile(s, 2.5), np.percentile(s, 97.5)


def load(spec):
    lab, rest = spec.split("=", 1)
    parts = rest.split(":")
    fn, ev = parts[0], parts[1]
    key = parts[2] if len(parts) > 2 else None
    z = np.load(fn, allow_pickle=True)
    T, B = z["lap"].shape
    rm_k = int(round(float(z["rm_t"]) / float(z["dt"])))
    L = float(z["lapL"][0])
    rem = z["rem"].astype(float)                                   # (T+1?, B)
    lapc = np.cumsum(z["lap"], 0)
    k = min(rm_k, T) - 1
    r0 = rem[0]; rk = rem[k]
    dist = lapc[k] * L + (r0 - rk)
    cnt = z["cnt"]                                                 # cumulative (T, B, 6)
    COLS = list(z["cols"])
    hp = cnt[k, :, COLS.index("hard_prop")] - cnt[19, :, COLS.index("hard_prop")]
    hw = cnt[k, :, COLS.index("hard_wall")] - cnt[19, :, COLS.index("hard_wall")]
    sp = cnt[k, :, COLS.index("onsets_prop")]
    sw = cnt[k, :, COLS.index("onsets_wall")]
    E = json.load(open(ev))
    E = E[key] if key else E[list(E)[0]]
    H = [h for h in E["hard"] if 20 <= h["t"] < rm_k]           # the first 2 s left out: cars spawned against a box (exam defect)
    rows = []
    for h in H:
        vis, hist, _ = cls(h)
        rows.append((h["b"] if "b" in h else h.get("sess", -1), vis, hist))
    return dict(lab=lab, B=B, dist=dist, hp=hp, hw=hw, sp=sp, sw=sw, L=L, T60=k + 1, dt=float(z["dt"]), H=rows, nenc=len(E["enc"]))


S = [load(s) for s in sys.argv[2:]]
base = S[0]
lay = np.arange(base["B"]) % 64
say(f"기준 = {base['lab']}; 상자가 있는 2-{base['T60'] * base['dt']:.0f} s, 세션 {base['B']}개 (구간: 배치 단위 bootstrap 95 %)")
say("| 조건 | 간 거리 m/세션 | 차이 m | 세게 상자/세션 | 세게 벽/세션 | 약하게 포함 상자 접촉/세션 |")
say("|---|---|---|---|---|---|")
for s in S:
    d = boot_mean(s["dist"], lay); dd = boot_mean(s["dist"] - base["dist"], lay)
    hp = boot_mean(s["hp"], lay); hw = boot_mean(s["hw"], lay); sp = boot_mean(s["sp"], lay)
    say(f"| {s['lab']} | {d[0]:.1f} [{d[1]:.1f}, {d[2]:.1f}] | {dd[0]:+.1f} [{dd[1]:+.1f}, {dd[2]:+.1f}] | {hp[0]:.3f} [{hp[1]:.3f}, {hp[2]:.3f}] | "
        f"{hw[0]:.3f} [{hw[1]:.3f}, {hw[2]:.3f}] | {sp[0]:.2f} |")
say("\n세게 닿은 상자 사건 분류 (events.py + classify.cls; 상자 있는 동안)")
cats = ["일찍 보임: 0.3 s 늦게 반응해도 가능", "늦게 보임: 즉시 반응해야 가능", "늦게 보임: 물리적으로 불가", "안 보임", "끼임 중 재충돌"]
say("| 조건 | 전체 | " + " | ".join(cats) + " | 첫 만남 | 아는 상자(둘째 만남부터) |")
say("|---" * (len(cats) + 4) + "|")
for s in S:
    vis = [r[1] for r in s["H"]]; hist = [r[2] for r in s["H"]]
    first = sum(h == "첫 만남" for h in hist)
    say(f"| {s['lab']} | {len(vis)} | " + " | ".join(str(sum(v == c for v in vis)) for c in cats) + f" | {first} | {len(vis) - first} |")
# break-even: laps lost per hit avoided
say("\n손익분기 (학습 보상 단위 = 바퀴): 상한으로 잃은 거리 / 줄어든 세게 닿음")
for s in S[1:]:
    lost = (base["dist"] - s["dist"]).mean() / base["L"]
    dh = (base["hp"] + base["hw"] - s["hp"] - s["hw"]).mean()
    be = lost / dh if dh > 0 else float("inf")
    say(f"  {s['lab']}: 세션당 잃은 진행 {lost:.3f} 바퀴, 줄어든 세게 닿음 {dh:.3f}/세션 -> 세게 한 번이 {be:.2f} 바퀴(≈{be * 7.2:.1f} s) 넘게 "
        f"비싸야 상한이 보상상 이득")
say("\n참고: 세게 닿음 한 번의 학습 보상상 값 = 접촉 비용 (0.5 s + 1 s x 충돌 속도)/7.5 s x 0.82 [바퀴] (1-2 m/s: 0.16-0.27) + 그 뒤 잃는 시간"
    " (직전 분석: 5-30 s) + hs43b는 return 끊김(끊긴 가치 ≈ critic 값 2.6 바퀴).")
