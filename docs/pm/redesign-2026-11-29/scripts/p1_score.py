"""대회 형식 시험 기록(exam_record.py npz + F1SIM_EXAM_SAVE_BOXVIS=1의 _boxvis.npz) 하나를 채점해 한 줄로. 자동 채점기와
기준선 측정에 같이 씀. 정의는 RUN_PLAN.md 1절.
  streak          무충돌(세게) 연속 바퀴의 세션 평균 (감사 C comp_metrics)
  clean           한 번도 세게(벽·상자) 안 닿은 세션의 몫
  best            세션 최고 랩의 중앙값 [s]
  dnf             완주 실패 몫
  rehit           재접촉 비: 같은 상자의 연속 두 통과에서 P(이번 닿음 | 직전 닿음) / P(이번 닿음 | 직전 깨끗); 통과 = 그 상자의
                  트랙 따라 앞 거리(ds)가 양에서 0 이하로 바뀐 결정(치우기 전), 닿음 = 그 결정 앞 0.3 s ~ 뒤 2.2 s 안의 상자 접촉
                  시작(약하게 포함) -- P2 반증 시험의 통과 창과 같음
  v_empty         빈 구간 속도 [m/s]: 트랙 따라 1 m 뒤 ~ 10 m 앞에 살아 있는 상자가 없는 결정(첫 출발선 통과 전·재시작 뒤 1 s 제외)
  lap_empty       빈 구간 랩 [s]: 0.5 m 구간마다 빈 결정 평균 속도로 sum(0.5 / v), 빈 결정이 없는 구간은 빼고 덮은 몫으로 나눔
  lap_after_rm    상자 치운 뒤 랩 [s]: 치운 뒤 첫 바퀴 둘을 빼고 그 뒤 완주 바퀴의 중앙값
인자: rec.npz [label]  -> stdout 한 줄 json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "audit-2026-11-28", "C_scripts"))
import comp_metrics as CM  # noqa: E402

EMPTY_AHEAD, EMPTY_BEHIND, BIN = 10.0, 1.0, 0.5


def score(fn: str) -> dict:
    S = CM.score(fn)["sessions"]
    g = lambda k: np.array([s[k] for s in S], float)
    z = np.load(fn, allow_pickle=False)
    bv = np.load(fn[:-4] + "_boxvis.npz")
    dt = float(z["dt"]); rs = z["rs"].astype(bool); T, B = rs.shape
    rm_k = int(round(float(z["rm_t"]) / dt))
    L = float(z["lapL"][int(z["tid"][0, 0])])
    d = CM.new_counts(z["cnt"].astype(np.float32), rs)           # (T, B, 6): onsets wall/box/car, hard wall/box/car
    ds = bv["ds"].astype(np.float32); live = bv["live"].astype(bool)
    T2 = min(T, ds.shape[0])
    v = np.abs(z["st"][:T2, :, 3].astype(np.float32))
    rem = z["rem"][:T2].astype(np.float32)
    P = CM.progress(z["rem"], L)
    # --- re-hit ratio over consecutive passes of the same box
    tr = {"hh": 0, "h": 0, "ch": 0, "c": 0}
    for b in range(B):
        for j in range(ds.shape[2]):
            lv = live[:rm_k, b, j]
            x = ds[:rm_k, b, j]
            cross = np.nonzero(lv[1:] & lv[:-1] & (x[:-1] > 0) & (x[1:] <= 0))[0] + 1
            last = None
            for k in cross:
                hit = d[max(0, k - 3):k + 22, b, 1].sum() > 0
                if last is not None:
                    if last:
                        tr["h"] += 1; tr["hh"] += int(hit)
                    else:
                        tr["c"] += 1; tr["ch"] += int(hit)
                last = hit
    rehit = (tr["hh"] / tr["h"]) / (tr["ch"] / tr["c"]) if (tr["h"] and tr["c"] and tr["ch"]) else float("nan")
    # --- empty sections
    near = (live[:T2] & (ds[:T2] > -EMPTY_BEHIND) & (ds[:T2] <= EMPTY_AHEAD)).any(2)
    ok = np.ones((T2, B), bool)
    for b in range(B):
        fc = np.nonzero(z["lap"][:, b] > 0)[0]                  # the first start-line crossing
        ok[: (int(fc[0]) + 1 if len(fc) else T2), b] = False
        for k in np.nonzero(rs[:T2, b])[0]:
            ok[k:k + int(round(1.0 / dt)) + 1, b] = False
    emp = ok & ~near & np.isfinite(rem)
    s_pos = np.clip(L - rem, 0, L)
    nb = int(np.ceil(L / BIN))
    bi = np.clip((s_pos / BIN).astype(int), 0, nb - 1)
    vs = np.bincount(bi[emp], weights=v[emp], minlength=nb); vn = np.bincount(bi[emp], minlength=nb)
    m = vn > 0
    vb = vs[m] / vn[m]
    lap_empty = float((BIN / np.clip(vb, 0.05, None)).sum() / m.mean()) if m.any() else float("nan")
    # --- laps after the boxes went
    after = []
    for b in range(B):
        laps, lt = CM.laps_from_progress(z["lap"][:, b], P[:, b], L, dt)
        a = [t for (s0, e0), t in zip(laps, lt) if s0 >= rm_k]
        after += a[2:]
    out = {"sessions": int(B), "streak": float(np.nanmean(g("streak_hard"))),
           "clean": float(np.mean((g("wall_hard") + g("box_hard")) == 0)), "best": float(np.nanmedian(g("best"))),
           "dnf": float(np.mean(g("dnf"))), "wall_hard": float(np.mean(g("wall_hard"))), "box_hard": float(np.mean(g("box_hard"))),
           "rehit": rehit, "rehit_pairs": tr, "v_empty": float(v[emp].mean()) if emp.any() else float("nan"),
           "empty_share": float(emp.mean()), "lap_empty": lap_empty, "lap_empty_cover": float(m.mean()),
           "lap_after_rm": float(np.median(after)) if after else float("nan"), "laps_after_rm": len(after)}
    return out


if __name__ == "__main__":
    r = score(sys.argv[1])
    if len(sys.argv) > 2:
        r["label"] = sys.argv[2]
    print(json.dumps(r, ensure_ascii=False))
