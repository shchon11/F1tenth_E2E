"""정리한 대회 지도마다 코스 자료(library/courses/<id>.course.yaml)를 쓴다. 서버 코드(f1sim.server)로 지도를 읽어
출발선을 정하고(가장 긴 직선의 시작 쪽), 화면용 기하를 만들어(디스크 캐시: 앱이 그대로 씀) 길이·최소 폭·크기를 잰다.

실행(3 GB 상한 scope 안에서): PYTHONPATH=f1sim .venv/bin/python make_courses.py <map id ...|all> [--dirs dirs.json]
"""
import argparse
import json
import math
import os
import runpy
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "f1sim"))

META = runpy.run_path(os.path.join(HERE, "course_meta.py"))
COURSES = META["COURSES"]


def straight_runs(cl: np.ndarray, step: float = 0.1, half: float = 1.5, max_deg: float = 15.0):
    """중심선 s마다 앞뒤 half m 방향 차이가 max_deg 미만이면 곧음(계시선 규칙 `quali.place_gate_s`와 같은 기준).
    -> (s 배열, 곧음 bool, 전체 길이)"""
    pts = np.vstack([cl, cl[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(s[-1])
    q = np.arange(0.0, L, step)

    def yaw(sv):
        sv = sv % L
        j = np.clip(np.searchsorted(s, sv, side="right") - 1, 0, len(cl) - 1)
        a, b = pts[j], pts[j + 1]
        return np.arctan2(b[:, 1] - a[:, 1], b[:, 0] - a[:, 0])
    d = yaw(q + half) - yaw(q - half)
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return q, np.abs(d) < math.radians(max_deg), L


def longest_run(flag: np.ndarray):
    """원형 배열에서 가장 긴 참 구간 (시작 인덱스, 길이)."""
    n = len(flag)
    if flag.all():
        return 0, n
    k0 = int(np.argmin(flag))
    best = (0, 0)
    run_start, run = None, 0
    for i in range(1, n + 1):
        idx = (k0 + i) % n
        if flag[idx]:
            if run_start is None:
                run_start = idx
            run += 1
            if run > best[1]:
                best = (run_start, run)
        else:
            run_start, run = None, 0
    return best


def pick_start(track):
    from f1sim.server.courses import pose_at
    from f1sim.server.quali import gate_ok
    cl = np.asarray(track.centerline, float)
    q, ok, L = straight_runs(cl)
    i0, n = longest_run(ok)
    step = q[1] - q[0]
    run_len = n * step
    # 출발 자리(계시선 1 m 뒤)도 같은 직선 위: 직선 시작 + 1.5 m. 계시선이 놓이지 않으면(넓은 곳) 0.25 m씩 앞으로
    for k in range(0, int(max(0.0, run_len - 1.5) / 0.25) + 1):
        sv = (q[i0] + 1.5 + 0.25 * k) % L
        x, y, yaw = pose_at(track, sv)
        if gate_ok(track, x, y, yaw) is not None:
            return {"x": round(x, 3), "y": round(y, 3)}, {"straight_start_s": round(float(q[i0]), 2),
                                                         "straight_len_m": round(run_len, 2), "start_s": round(sv, 2)}
    sv = (q[i0] + 1.5) % L
    x, y, yaw = pose_at(track, sv)
    return {"x": round(x, 3), "y": round(y, 3)}, {"straight_start_s": round(float(q[i0]), 2),
                                                 "straight_len_m": round(run_len, 2), "start_s": round(sv, 2),
                                                 "gate": "계시선이 양쪽 벽에 닿지 않음"}


def q(v) -> str:
    """YAML 큰따옴표 문자열(콜론·# 등이 있어도 안전)."""
    return json.dumps(str(v), ensure_ascii=False)


def course_yaml(mid, cid, name, order, summary, track, start, st, med_w, boxes_ok, direction, dir_note, extra):
    lines = [
        "schema: tenth.course/1",
        f"id: {cid}",
        f"name: {q(name)}",
        f"summary: {q(summary)}",
        f"order: {order}",
        f"track: {track}",
        "walls: smooth",
        "duct_diameter: {v: 0.30, u: m, src: assumed}",
        f"direction: {direction}",
        f"direction_note: {q(dir_note)}",
        f"start: {{x: {start['x']}, y: {start['y']}}}",
        "start_rule: " + q("가장 긴 직선(앞뒤 1.5 m 방향 차이 15° 미만이 이어진 구간)의 시작 + 1.5 m, 계시선이 양쪽 벽에 닿는 첫 자리"),
        "sectors: 3",
        f"measured: {{length_m: {st['length_m']}, min_width_m: {st['min_width_m']}, median_width_m: {med_w}, "
        f"size_m: [{st['size_m'][0]}, {st['size_m'][1]}]}}",
        "map_files: " + q(f"library/course_maps/{extra['folder']} ({mid}.yaml, {mid}_centerline.csv, original/{mid}/, source.yaml)"),
        "layouts:",
    ]
    if boxes_ok:
        lines += ["  random:", "    refline: centerline",
                  "    note: " + q("중심선 위에 구간마다 하나씩 무작위로 놓음. 지나갈 수 있는지는 검사하지 않음.")]
    else:
        lines += ["  none_reason: " + q(f"차로가 좁아 상자를 두지 않습니다(최소 폭 {st['min_width_m']} m, 중앙 폭 {med_w} m; "
                                     f"기준 최소 {META['BOX_MIN_WIDTH']} m · 중앙 {META['BOX_MEDIAN_WIDTH']} m).")]
    lines += ["trained_here: []", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--dirs", default=os.path.join(HERE, "directions.json"))
    ap.add_argument("--out", default=os.path.join(REPO, "library", "courses"))
    ap.add_argument("--log", default=os.path.join(HERE, "..", "courses_made.jsonl"))
    a = ap.parse_args()
    from f1sim import maps
    from f1sim.server.library import Library
    from f1sim.server.courses import Courses, lane_widths
    dirs = json.load(open(a.dirs)) if os.path.isfile(a.dirs) else {}
    lib = Library()
    cs = Courses(lib)
    ids = list(COURSES) if a.ids == ["all"] else a.ids
    for mid in ids:
        cid, name, order, summary = COURSES[mid]
        folder = maps.COMPETITION_MAPS[mid][0]
        track = f"real:{mid}"
        t0 = time.time()
        tmp = {"id": cid, "name": name, "track": track, "duct_diameter": {"v": 0.30, "u": "m", "src": "assumed"},
               "layouts": {}, "sectors": 3}
        tr = cs.track(tmp)
        start, sinfo = pick_start(tr)
        tmp["start"] = start
        v = cs.view(tmp)
        st = v["stats"]
        w = lane_widths(tr)
        med_w = round(float(np.median(w)), 2)
        boxes_ok = st["min_width_m"] >= META["BOX_MIN_WIDTH"] and med_w >= META["BOX_MEDIAN_WIDTH"]
        d = dirs.get(mid) or {}
        direction = d.get("direction") or "unknown"
        dir_note = d.get("note") or "원 저장소에 경로 파일이 없어 주행 방향을 모름. 중심선은 반시계(지도 좌표)로 둠."
        txt = course_yaml(mid, cid, name, order, summary, track, start, st, med_w, boxes_ok, direction, dir_note,
                          {"folder": folder})
        with open(os.path.join(a.out, f"{cid}.course.yaml"), "w", encoding="utf-8") as f:
            f.write(txt)
        rec = {"map": mid, "course": cid, "name": name, "stats": st, "median_width_m": med_w, "boxes": boxes_ok,
               "start": start, "start_info": sinfo, "start_pose": {k: (round(float(x), 3) if isinstance(x, float) else x)
                                                                    for k, x in v["start"].items()},
               "n_hoses": len(v["hoses"]), "n_walls": len(v["walls_poly"]), "resolution_m": float(tr.resolution),
               "seconds": round(time.time() - t0, 1)}
        with open(a.log, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        cs.release()
        import gc
        gc.collect()


if __name__ == "__main__":
    main()
