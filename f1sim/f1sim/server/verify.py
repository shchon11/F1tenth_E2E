"""결과 화면 숫자의 독립 검산: 같은 세션의 제어 주기 기록(`<id>.steps.npz`)만으로 다시 채점해 결과 json과 대조한다.

서버의 채점(`rules.QualiScorer`)은 사건 방식이고, 바퀴는 계시선(선분)을 차 위치가 지나는 순간으로 잰다. 여기서는 그 코드를
쓰지 않고, 기록 배열에 **대회 형식 벤치마크(`f1sim.compbench.score`)의 함수**를 그대로 적용한다(다른 작업자의 모듈, import만):
  - 남은 거리 rem = 계시선까지의 최단 거리 장(벽에서 0.5 m 떨어진 길, 학습 보상의 `plan_reward._field_one`과 같은 계산,
    5 cm 칸)에서 읽은 값  ->  `progress`, `first_crossing`, `laps_from_progress`(바퀴와 바퀴 시간)
  - 누적 접촉 수(벽·상자·차, 그중 세게)  ->  `new_counts`(주기마다 새 접촉)  ->  바퀴마다 합  ->  `streak`
compbench는 첫 통과 시각을 기록 간격(25 ms)으로 자르고 그 위치를 기준선으로 삼으므로 바퀴 시간이 몇 ms 다를 수 있다.

사용:  python -m f1sim.server.verify /data/tenth/results/<id>.json
"""
from __future__ import annotations

import json
import sys

import numpy as np


def distance_field(track_name: str, gate0) -> tuple:
    """(필드 D[H, W] m, 원점, 칸 크기, 한 바퀴 거리): 계시선까지 차로 안으로 잰 최단 거리, 5 cm 칸.
    계시선 = gate0(x, y, yaw, 왼쪽 폭, 오른쪽 폭)의 선분. 선분 뒤쪽 칸이 0에서 시작해 거꾸로 한 바퀴 돌아 선분 앞쪽에 닿으면
    한 바퀴 거리가 된다(학습 보상의 `plan_reward._field_one`과 같은 생각, 장벽만 선분으로 한정 — 무한 직선은 접힌 코스의
    옆 차로까지 잘랐다). 이웃 그래프는 `plan_reward._grid_graph`를 그대로 쓴다."""
    from scipy import ndimage
    from scipy.sparse.csgraph import dijkstra
    from .. import maps
    from ..learn.plan_reward import _grid_graph
    tr = maps.load(maps.smooth_name(str(track_name)))
    occ = np.asarray(tr.occupancy, bool)
    f = max(1, int(round(0.05 / float(tr.resolution))))
    H, W = occ.shape[0] // f, occ.shape[1] // f
    free = ~occ[:H * f, :W * f].reshape(H, f, W, f).any((1, 3))
    res = float(tr.resolution) * f
    origin = (float(tr.origin[0]) + 0.5 * (res - float(tr.resolution)), float(tr.origin[1]) + 0.5 * (res - float(tr.resolution)))
    x0, y0, yaw = float(gate0[0]), float(gate0[1]), float(gate0[2])
    wl, wr = (float(gate0[3]), float(gate0[4])) if len(gate0) >= 5 else (3.0, 3.0)
    ii, jj = np.mgrid[0:H, 0:W]
    X = origin[0] + jj * res
    Y = origin[1] + ii * res
    t = np.array([np.cos(yaw), np.sin(yaw)])
    A = (X - x0) * t[0] + (Y - y0) * t[1]
    lat = -(X - x0) * t[1] + (Y - y0) * t[0]
    i0, j0 = int(round((y0 - origin[1]) / res)), int(round((x0 - origin[0]) / res))
    lab, _ = ndimage.label(free)
    free &= lab == lab[i0, j0]
    within = (lat >= -wr - 0.1) & (lat <= wl + 0.1)
    barrier = free & (np.abs(A) < res) & within
    src = free & ~barrier & ndimage.binary_dilation(barrier, iterations=2) & (A < 0) & within
    node = free & ~barrier
    G, idx = _grid_graph(node, res)
    d = dijkstra(G, directed=False, indices=idx[src], min_only=True)
    D = np.full((H, W), np.nan, np.float32)
    D[node] = d
    D[~np.isfinite(D)] = np.nan
    D[barrier] = 0.0
    return D, origin, res, float(np.nanmax(D))


def rescore(steps_npz: str, breaks_on: str = "any") -> dict:
    z = np.load(steps_npz)
    return rescore_xy(str(z["track"]), z["gate0"], z["x"].astype(float), z["y"].astype(float),
                      z["counts"].astype(np.float32), float(z["dt"]), breaks_on)


def rescore_xy(track: str, gate0, x, y, counts, dt: float, breaks_on: str = "any", kinds=(0, 1)) -> dict:
    """차 한 대의 위치·누적 접촉 기록으로 다시 채점(위 설명). kinds: 바퀴 무충돌을 끊는 접촉 열(0 벽, 1 상자, 2 차)."""
    from ..compbench import score as CB
    D, origin, res, Lf = distance_field(track, gate0)
    j = np.floor((x - origin[0]) / res + 0.5).astype(int); i = np.floor((y - origin[1]) / res + 0.5).astype(int)
    ok = (i >= 0) & (i < D.shape[0]) & (j >= 0) & (j < D.shape[1])
    rem = np.full(len(x), np.nan); rem[ok] = D[i[ok], j[ok]]
    rem = rem[:, None]                                       # (T+1, 1) 계시선까지 남은 거리
    L = Lf
    P = CB.progress(rem, L)
    k0 = CB.first_crossing(rem[:, 0], L)
    laps, lt = CB.laps_from_progress(k0, P[:, 0], L, dt)
    cnt = np.asarray(counts, np.float32)[1:, None, :]        # (T, 1, 6) 누적: 시작 상태(0번) 다음부터
    rs = np.zeros(cnt.shape[:2], bool)
    d = CB.new_counts(cnt, rs)                               # (T, 1, 6) 주기마다 새 접촉: 벽·상자·차, 세게 벽·상자·차
    # 기록 배열의 시각 t[k]는 k번째 상태; 주기 k(상태 k -> k+1)의 접촉은 d[k]
    ka = list(kinds)
    kh = [k + 3 for k in kinds]
    any_l = [float(d[a:b, 0, ka].sum()) for a, b in laps]
    hard_l = [float(d[a:b, 0, kh].sum()) for a, b in laps]
    bad = hard_l if breaks_on == "hard" else any_l
    ends = [float(b * dt) for a, b in laps]
    return {"n_laps": len(lt), "lap_times": [float(x) for x in lt], "best_lap": (min(lt) if lt else None),
            "best_clean_streak": int(CB.streak(bad)), "contacts_per_lap": any_l, "hard_per_lap": hard_l,
            "contacts_total": float(d[:, 0, ka].sum()), "hard_total": float(d[:, 0, kh].sum()),
            "first_crossing_t": (float(k0 * dt) if k0 is not None else None), "lap_end_t": ends,
            "progress_end_m": float(P[-1, 0]) if len(P) else None}


def compare_race(result_json: str) -> dict:
    """(M7-A 본선) 두 차를 따로 다시 채점: 차마다 자기 계시선의 거리 장으로 바퀴 수·바퀴 시간·바퀴마다 접촉(벽·상자·차)을 재고,
    서버 결과와 대조. 승자는 독립 쪽 바퀴 수와 목표 바퀴를 채운 시각(바퀴 끝 기록 시각, 25 ms 단위)으로 다시 판정.
    판정 규칙은 예선과 같다(바퀴 수 같음 — 경주가 끝난 순간 바퀴는 하나 적어도 됨 — , 첫 바퀴 0.1 s) 다만 그 뒤 바퀴는
    0.05 s(예선 0.03 s): 계시선(선분)과 거리 장의 같은 거리 선은 중심선에서 떨어진 자리에서 어긋나는데, 혼자 달리면 늘 같은
    옆 위치로 지나 앞뒤 통과에서 지워지지만 본선은 앞차를 따라가거나 비켜 가며 바퀴마다 다른 옆 위치로 지난다
    (11-30 흐름 A: 0.22 m 왼쪽으로 지난 바퀴에서 36 ms)."""
    from . import race_rules as RR
    res = json.load(open(result_json, encoding="utf-8"))
    z = np.load(result_json[:-5] + ".steps.npz")
    dt = float(z["dt"])
    X, Y, C = z["x"].astype(float), z["y"].astype(float), z["counts"].astype(np.float32)
    gates = z["gates"]
    out = {"cars": []}
    agree = True
    ind_laps, ind_fin = [], []
    M = int(res.get("laps_target") or 0)
    end_t = float(res.get("t_end", 0.0))
    for ci, car in enumerate(res["cars"]):
        kinds = tuple(i for i, k in enumerate(("wall", "box", "car")) if k in (car.get("kinds") or ["wall", "box", "car"]))
        ind = rescore_xy(str(z["track"]), gates[ci], X[:, ci], Y[:, ci], C[:, ci, :], dt, car.get("breaks_on", "any"), kinds)
        srv = [r["time"] for r in car["laps"]]
        n = min(len(srv), len(ind["lap_times"]))
        diffs = [abs(srv[i] - ind["lap_times"][i]) for i in range(n)]
        last_end = car["laps"][-1]["t_end"] if car["laps"] else None
        edge_ok = (len(srv) == len(ind["lap_times"]) or
                   (len(srv) == len(ind["lap_times"]) + 1 and last_end is not None and end_t - last_end < 0.1))
        cpl_ok = [int(r["contacts"]) for r in car["laps"]][:n] == [int(round(b)) for b in ind["contacts_per_lap"][:n]]
        ok = bool(edge_ok and cpl_ok and (diffs[0] if diffs else 0.0) < 0.1 and (max(diffs[1:]) if len(diffs) > 1 else 0.0) < 0.05)
        agree &= ok
        out["cars"].append({"server_laps": len(srv), "independent_laps": ind["n_laps"], "lap_time_max_abs_diff_s":
                            max(diffs) if diffs else None, "same_contacts_per_lap": cpl_ok, "n_laps_ok": bool(edge_ok),
                            "agree": ok, "server_lap_times": srv, "independent_lap_times": ind["lap_times"]})
        ind_laps.append(ind["n_laps"] if edge_ok else len(srv))
        fin = ind["lap_end_t"][M - 1] if M and len(ind["lap_end_t"]) >= M else None
        if fin is None and M and len(srv) >= M and edge_ok:
            fin = float(car["laps"][M - 1]["t_end"])            # 경주가 끝난 주기의 바퀴(독립 쪽이 못 셈): 서버 값
        ind_fin.append(fin)
    v = RR.decide(ind_laps, [c.get("dist_m", 0.0) for c in res["cars"]], ind_fin, M,
                  tie_m=float(res.get("tie_m", 0.5)), tie_t=0.03)
    out["independent_winner"] = v["winner"]
    out["server_winner"] = res.get("winner")
    # 두 차가 기록 간격(25 ms) 안에서 함께 목표를 채우면 독립 쪽은 가를 수 없다(서버는 주기 안에서 보간한 통과 시각으로 가름)
    unresolved = (len([f for f in ind_fin if f is not None]) == 2 and abs(ind_fin[0] - ind_fin[1]) < dt + 1e-9)
    out["winner_unresolved_by_record"] = bool(unresolved)
    out["same_winner"] = None if unresolved else (v["winner"] == res.get("winner"))
    out["agree"] = bool(agree and (unresolved or out["same_winner"]))
    return out


def compare(result_json: str) -> dict:
    """서버 결과와 독립 계산을 대조한다. 판정 규칙(두 방법의 정의 차이만 허용):
    - 바퀴 수: 같아야 한다. 단 서버의 마지막 바퀴가 세션 끝 0.1 s 안에 끝났으면 독립 쪽이 하나 적어도 된다
      (compbench는 첫 통과를 25 ms 기록 간격에 맞춰 늦게 잡고 그만큼 선을 앞으로 옮긴다).
    - 바퀴 시간: 첫 바퀴(서 있다 출발: 선 근처 속도가 느려 위 차이가 커짐)는 0.1 s, 그 뒤는 0.03 s 안.
      계시선(선분)과 거리 장의 같은 거리 선은 모양이 조금 달라 차가 선을 지나는 옆 위치마다 수 ms~20 ms 다르다.
    - 무충돌 연속 바퀴: 두 쪽이 공통으로 센 바퀴들에서 같아야 한다. 바퀴마다 접촉 수도 같아야 한다."""
    from .rules import streak as _streak
    res = json.load(open(result_json, encoding="utf-8"))
    if res.get("format") == "head_to_head":
        return compare_race(result_json)
    steps = result_json[:-5] + ".steps.npz"
    ind = rescore(steps, res.get("breaks_on", "any"))
    srv_laps = [r["time"] for r in res["laps"]]
    n = min(len(srv_laps), len(ind["lap_times"]))
    diffs = [abs(srv_laps[i] - ind["lap_times"][i]) for i in range(n)]
    srv_contacts = res.get("contacts_counted", 0)
    end_t = float(res.get("t_end", 0.0))
    last_end = res["laps"][-1]["t_end"] if res["laps"] else None
    edge_ok = (len(srv_laps) == len(ind["lap_times"]) or
               (len(srv_laps) == len(ind["lap_times"]) + 1 and last_end is not None and end_t - last_end < 0.1))
    srv_clean = [0.0 if r["clean"] else 1.0 for r in res["laps"]][:n]
    ind_bad = (ind["hard_per_lap"] if res.get("breaks_on") == "hard" else ind["contacts_per_lap"])[:n]
    srv_cpl = [r["contacts"] for r in res["laps"]][:n]
    out = {
        "server": {"best_clean_streak": res["score"]["best_clean_streak"], "best_lap": res["score"]["best_lap"],
                   "n_laps": res["n_laps"], "contacts": srv_contacts, "lap_times": srv_laps,
                   "contacts_per_lap": [r["contacts"] for r in res["laps"]]},
        "independent": ind,
        "lap_time_max_abs_diff_s": max(diffs) if diffs else None,
        "lap1_abs_diff_s": diffs[0] if diffs else None,
        "later_laps_max_abs_diff_s": max(diffs[1:]) if len(diffs) > 1 else None,
        "same_streak": res["score"]["best_clean_streak"] == ind["best_clean_streak"],
        "same_streak_common_laps": _streak(srv_clean) == _streak([float(x > 0) for x in ind_bad]),
        "same_contacts_per_lap": [int(a) for a in srv_cpl] == [int(round(b)) for b in ind["contacts_per_lap"][:n]],
        "same_n_laps": len(srv_laps) == len(ind["lap_times"]),
        "n_laps_ok": bool(edge_ok),
        "best_lap_diff_s": (abs(res["score"]["best_lap"] - ind["best_lap"])
                            if res["score"]["best_lap"] is not None and ind["best_lap"] is not None else None),
    }
    out["agree"] = bool(out["n_laps_ok"] and out["same_streak_common_laps"] and out["same_contacts_per_lap"]
                        and (out["lap1_abs_diff_s"] or 0.0) < 0.1 and (out["later_laps_max_abs_diff_s"] or 0.0) < 0.03)
    return out


if __name__ == "__main__":
    from . import data_paths                    # 서버와 같은 지도 자리(library 먼저): 새로 받은 저장소에서도 코스 지도를 찾게
    data_paths.setup()
    print(json.dumps(compare(sys.argv[1]), ensure_ascii=False, indent=1))
