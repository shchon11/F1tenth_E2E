"""P1 검증 2의 표: 같은 시험(exam3 줄 위 상자, 120 s, 60 s에 치움, 시드 20261112) 기록들을 세션 단위로 채점.
- 채점: 감사 C의 comp_metrics.score(실행 격차 분석의 stage_table.py와 같음): 한 번도 세게 안 닿은 세션(벽·상자), 세게/세션, 최고 랩,
  완주 실패, 무충돌 연속 바퀴.
- 통과당 접촉 확률: P2 반증 시험(p2_sessions/p2_summary)과 같은 정의 -- 차 중심이 상자 중심 2 m 안에 든 구간의 가장 가까운 결정을
  '통과'로, 그 앞 0.3 s ~ 뒤 2.2 s 안에 상자 접촉(약하게 포함 / 세게) 시작이 있으면 접촉 통과. 상자 중심은 ideal-collisions
  보고서의 사건표(배치 = 세션 % 64), 상자를 치우기 전(60 s)만.
- 구간: 상자 배치 단위 부트스트랩 95 %(2000번).
인자: 출력.json 라벨=npz ..."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/shchon11/F1tenth_E2E/docs/pm/audit-2026-11-28/C_scripts")
import comp_metrics as CM  # noqa: E402

RNG = np.random.default_rng(0)
EVJ = json.load(open("/data/pm-ideal-collisions-2026-11-28/events_ideal.json"))
CEN = {}
for lab in ("hs43b", "scan31b"):
    for e in EVJ[lab]["enc"]:
        CEN.setdefault((e["b"] % 64, e["j"]), (e["cx"], e["cy"]))
NEAR = 2.0


def passes(st, b, rm_k, live):
    out = []
    for (lay, j), (cx, cy) in CEN.items():
        if lay != b % 64 or not live[j]:
            continue
        d = np.hypot(st[:rm_k, b, 0] - cx, st[:rm_k, b, 1] - cy)
        idx = np.nonzero(d < NEAR)[0]
        if not len(idx):
            continue
        for r in np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1):
            out.append((int(r[np.argmin(d[r])]), j))
    return sorted(out)


def boot_cl(v, cl, stat=np.nanmean, n=2000):
    v = np.asarray(v, float); cl = np.asarray(cl)
    u = np.unique(cl); idx = {c: np.nonzero(cl == c)[0] for c in u}
    bs = []
    for _ in range(n):
        s = np.concatenate([idx[c] for c in RNG.choice(u, len(u))])
        bs.append(stat(v[s]))
    return [float(stat(v)), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]


def one(fn):
    S = CM.score(fn)["sessions"]
    g = lambda k: np.array([s[k] for s in S], float)
    cl = np.arange(len(S)) % 64
    z = np.load(fn, allow_pickle=False)
    dt = float(z["dt"]); rs = z["rs"].astype(bool); T, B = rs.shape
    rm_k = int(round(float(z["rm_t"]) / dt))
    st = z["st"].astype(np.float32)
    d = CM.new_counts(z["cnt"].astype(np.float32), rs)
    sid = z["sid"]
    pa, ph, pcl = [], [], []
    tr = {"hh": 0, "h": 0, "ch": 0, "c": 0}                 # same box, consecutive passes: after a hit / after a clean pass
    for b in range(B):
        live = (sid[0, b] >= 0) if sid.ndim == 3 else np.ones(8, bool)
        last = {}
        for pk, j in passes(st, b, rm_k, live):
            lo, hi = max(0, pk - 3), pk + 22
            a_ = float(d[lo:hi, b, 1].sum() > 0)
            pa.append(a_); ph.append(float(d[lo:hi, b, 4].sum() > 0)); pcl.append(b % 64)
            if j in last:
                if last[j] > 0:
                    tr["h"] += 1; tr["hh"] += int(a_ > 0)
                else:
                    tr["c"] += 1; tr["ch"] += int(a_ > 0)
            last[j] = a_
    clean = ((g("wall_hard") + g("box_hard")) == 0).astype(float)
    r = {"n": int(len(S)), "clean": boot_cl(clean, cl), "wall_hard": boot_cl(g("wall_hard"), cl), "box_hard": boot_cl(g("box_hard"), cl),
         "best": boot_cl(g("best"), cl, np.nanmedian), "dnf": boot_cl(g("dnf"), cl), "streak": boot_cl(g("streak_hard"), cl),
         "passes": len(pa), "p_any": boot_cl(pa, pcl), "p_hard": boot_cl(ph, pcl), "pairs": tr,
         "rehit_ratio": ((tr["hh"] / tr["h"]) / (tr["ch"] / tr["c"])) if (tr["h"] and tr["c"] and tr["ch"]) else float("nan")}
    return r, clean, cl


if __name__ == "__main__":
    outj = sys.argv[1]
    res, cleans = {}, {}
    for it in sys.argv[2:]:
        lab, fn = it.split("=", 1)
        if not os.path.exists(fn):
            print("없음", lab, fn); continue
        res[lab], cleans[lab], _ = one(fn)
    json.dump(res, open(outj, "w"), ensure_ascii=False, indent=1)
    f = lambda v, p=2, s=1.0: f"{v[0] * s:.{p}f} [{v[1] * s:.{p}f}–{v[2] * s:.{p}f}]"
    print("| 조건 | 세션 | 한 번도 세게 안 닿은 세션 | 세게/세션 벽 | 상자 | 최고 랩 s | 완주 실패 | 무충돌 연속 바퀴 | 통과 수 | 통과당 상자 접촉 약포함 | 세게 | 재접촉 비 (닿은 뒤 쌍) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for lab, r in res.items():
        print(f"| {lab} | {r['n']} | {f(r['clean'], 0, 100)} % | {f(r['wall_hard'])} | {f(r['box_hard'])} | {f(r['best'])} | "
              f"{f(r['dnf'], 0, 100)} % | {f(r['streak'], 1)} | {r['passes']} | {f(r['p_any'], 1, 100)} % | {f(r['p_hard'], 1, 100)} % | "
              f"{r['rehit_ratio']:.0f} ({r['pairs']['hh']}/{r['pairs']['h']}) |")
