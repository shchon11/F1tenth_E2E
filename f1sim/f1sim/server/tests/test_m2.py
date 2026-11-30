"""M2 서버 시험: 상자 배치 파일(저장·불러오기·복제·삭제), 검사(벽·상자 겹침, 출발 자리, 차가 지나갈 틈), 코스 재는 값·고정 출발선,
그리고 CPU 세션 한 번으로 상자의 위치·크기·방향·시각이 물리·LiDAR에 정확히 들어가는지.
실행: python3 game/tools/tenth.py test
"""
import math
import os

import numpy as np
import pytest

from f1sim.server import boxes as BX
from f1sim.server import library as LIB
from f1sim.server.courses import Courses


@pytest.fixture()
def layouts_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(BX, "LAYOUT_ROOT", str(tmp_path))
    return tmp_path


@pytest.fixture(scope="module")
def kr26():
    lib = LIB.Library()
    cs = Courses(lib)
    course = lib.get("course", "kr26-hall")
    return lib, cs, course


def _ahead(st, along, lateral=0.0):
    t = np.array([math.cos(st["spawn_yaw"]), math.sin(st["spawn_yaw"])])
    n = np.array([-t[1], t[0]])
    p = np.array([st["spawn_x"], st["spawn_y"]]) + along * t + lateral * n
    return float(p[0]), float(p[1])


# ------------------------------------------------------------------ 파일
def test_layout_files_roundtrip(layouts_tmp):
    doc = BX.save_layout("kr26-hall", {"name": "시험 배치", "boxes": [
        {"x": 1.0, "y": 2.0, "yaw": 0.3, "w": 0.29, "d": 0.23, "h": 0.30},
        {"x": 2.0, "y": 2.5, "yaw": 0.0, "w": 9.0, "d": 0.01, "h": 0.2, "on": 5, "off": 40},
        {"x": 3.0, "y": 2.5, "yaw": 7.0, "off": "never"}]})
    assert doc["id"] and os.path.isfile(doc["_file"])
    back = BX.load_layout("kr26-hall", doc["id"])
    assert back["name"] == "시험 배치" and len(back["boxes"]) == 3
    b0, b1, b2 = back["boxes"]
    assert (b0["w"], b0["d"], b0["h"], b0["on"], b0["off"]) == (0.29, 0.23, 0.30, 0.0, "rule")
    assert b1["w"] == BX.LIMITS["w"][1] and b1["d"] == BX.LIMITS["d"][0]          # 범위 안으로
    assert (b1["on"], b1["off"]) == (5.0, 40.0) and b2["off"] == "never"
    assert -math.pi <= b2["yaw"] <= math.pi
    cp = BX.copy_layout("kr26-hall", doc["id"])
    assert cp["name"] == "시험 배치 2" and len(BX.list_layouts("kr26-hall")) == 2
    with pytest.raises(LIB.LibraryError):
        BX.save_layout("kr26-hall", {"name": "시험 배치", "boxes": []})            # 같은 이름의 다른 배치
    BX.delete_layout("kr26-hall", cp["id"])
    assert [d["id"] for d in BX.list_layouts("kr26-hall")] == [doc["id"]]
    t = BX.resolve_times(back["boxes"], 30.0, 60.0)
    assert t[0]["off_t"] == 30.0 and t[1]["off_t"] == 40.0 and t[2]["off_t"] is None
    assert BX.alive_at(t[1], 4.9) is False and BX.alive_at(t[1], 5.0) and not BX.alive_at(t[1], 40.0)


# ------------------------------------------------------------------ 코스·검사
def test_course_stats_and_fixed_start(kr26):
    lib, cs, course = kr26
    v = cs.view(course)
    st = v["stats"]
    assert 40 < st["length_m"] < 55 and 1.2 < st["min_width_m"] < 2.5
    s = v["start"]
    assert s["wl"] > 0.3 and s["wr"] > 0.3 and abs(math.hypot(s["x"] - s["spawn_x"], s["y"] - s["spawn_y"]) - 1.0) < 0.05
    # 고정 출발선: 코스 파일의 start{x, y}를 중심선에 투영
    moved = dict(course, start={"x": s["x"] + 2.0 * math.cos(s["yaw"]), "y": s["y"] + 2.0 * math.sin(s["yaw"])})
    s2 = cs.start(moved)
    assert s2["fixed"] and abs(((s2["s"] - s["s"]) % st["length_m"]) - 2.0) < 0.15


def test_checker_flags_wall_box_start_and_gap(kr26):
    lib, cs, course = kr26
    st = cs.start(course)
    chk = cs.checker(course)
    x, y = _ahead(st, 3.0)
    one = {"x": x, "y": y, "yaw": st["yaw"], "w": 0.29, "d": 0.23, "h": 0.30}
    assert chk.check([one])["status"] == "ok"
    # 겹친 두 상자
    two = dict(one, x=x + 0.05)
    r = chk.check([one, two])
    assert r["status"] == "blocked" and {p["i"] for p in r["problems"] if "box" in p["kinds"]} == {0, 1}
    # 출발 자리 위
    sp = {"x": st["spawn_x"], "y": st["spawn_y"], "yaw": st["yaw"], "w": 0.3, "d": 0.3, "h": 0.3}
    assert "start" in chk.check([sp])["problems"][0]["kinds"]
    # 벽(차로 밖)과 겹침: 왼쪽 벽까지 거리 + 0.05 m
    from f1sim.server.quali import lane_half_widths
    px, py = _ahead(st, 3.0)
    wl, _ = lane_half_widths(cs.track(course), px, py, st["spawn_yaw"])
    wx, wy = _ahead(st, 3.0, lateral=wl + 0.05)
    r = chk.check([{"x": wx, "y": wy, "yaw": st["yaw"], "w": 0.3, "d": 0.3, "h": 0.3}])
    assert "wall" in r["problems"][0]["kinds"]
    # 차로를 가로질러 막는 상자 줄: 틈이 차 폭 + 여유보다 좁다
    px, py = _ahead(st, 4.0)
    wl4, wr4 = lane_half_widths(cs.track(course), px, py, st["spawn_yaw"])
    k = int(math.ceil((wl4 + wr4) / 0.40)) + 1
    row = []
    for i in range(k):
        lat = -wr4 + 0.20 + i * 0.40
        bx, by = _ahead(st, 4.0, lateral=lat)
        row.append({"x": bx, "y": by, "yaw": st["spawn_yaw"] + math.pi / 2, "w": 0.40, "d": 0.30, "h": 0.30})
    r = chk.check(row)
    assert r["status"] == "blocked" and any("gap" in p["kinds"] for p in r["problems"])



def test_checker_start_spot_by_mode(kr26):
    """(12-01) 출발 자리 검사는 차가 서는 자리만: 예선 = 내 출발 자리, 1대1 = 상대 출발 자리도(other_starts)."""
    lib, cs, course = kr26
    chk = cs.checker(course)
    sb = cs.opp_start(course, 0.5, 1.0)
    on_b = {"x": sb["spawn_x"], "y": sb["spawn_y"], "yaw": sb["spawn_yaw"], "w": 0.3, "d": 0.3, "h": 0.3}
    assert chk.check([on_b])["status"] == "ok"                       # 예선: 상대 자리는 아무 뜻 없음
    r = chk.check([on_b], (sb,))
    assert r["status"] == "blocked" and r["problems"][0]["kinds"] == ["start"]
    # 출발선에서 1 m 넘게 떨어진 곳(내 차가 서는 자리 밖)은 예선에서 막히지 않음: 출발 거리 규칙은 없다
    st = cs.start(course)
    x, y = _ahead(st, 1.2)
    assert chk.check([{"x": x, "y": y, "yaw": st["yaw"], "w": 0.29, "d": 0.23, "h": 0.30}])["status"] == "ok"


def test_spec_with_placed_list(kr26):
    """(12-01) 주행 준비에서 직접 놓은 상자(저장 전): boxes {source: list} -> 세션의 배치 그대로, 이름과 함께."""
    from f1sim.server.quali import resolve_boxes, resolve_spec, SpecError
    lib, cs, course = kr26
    st = cs.start(course)
    x, y = _ahead(st, 3.0)
    one = {"x": x, "y": y, "yaw": 0.4, "w": 0.29, "d": 0.23, "h": 0.30}
    r = resolve_spec(lib, {"course": course["id"], "boxes": {"source": "list", "list": [one], "name": "무작위 #1 수정"}})
    assert r["boxes"]["source"] == "list" and r["boxes"]["count"] == 1
    lay = resolve_boxes(lib, course, r["boxes"], None)
    assert lay["name"] == "무작위 #1 수정" and len(lay["boxes"]) == 1 and abs(lay["boxes"][0]["yaw"] - 0.4) < 1e-9
    assert resolve_spec(lib, {"course": course["id"], "boxes": {"source": "list", "list": []}})["boxes"]["source"] == "none"
    with pytest.raises(SpecError):
        resolve_spec(lib, {"course": course["id"], "boxes": {"source": "list", "list": [one] * 19}})


# ------------------------------------------------------------------ 물리·LiDAR (CPU 세션 한 번)
def test_boxes_enter_physics_and_lidar_exactly(kr26, layouts_tmp, tmp_path, monkeypatch):
    if not os.path.isfile(os.path.expanduser("~/f1sim_runs/pick_scan31b_u475/state_latest.pt")):
        pytest.skip("드라이버 저장 파일이 없음")
    from f1sim.server import quali as Q
    lib, cs, course = kr26
    monkeypatch.setattr(Q, "RESULTS", str(tmp_path / "results"))
    st = cs.start(course)
    ax, ay = _ahead(st, 2.2)
    bx, by = _ahead(st, 3.2, lateral=0.45)
    A = {"x": ax, "y": ay, "yaw": st["spawn_yaw"], "w": 0.30, "d": 0.22, "h": 0.30, "on": 0.0, "off": "rule"}
    B = {"x": bx, "y": by, "yaw": st["spawn_yaw"] + 0.5, "w": 0.26, "d": 0.20, "h": 0.25, "on": 0.5, "off": "never"}
    from f1sim.server.courses import pose_at
    cx_, cy_, cyaw = pose_at(cs.track(course), st["s"] + 5.0)
    C = {"x": cx_, "y": cy_, "yaw": cyaw, "w": 0.30, "d": 0.30, "h": 0.30, "on": 0.0, "off": "rule"}
    doc = BX.save_layout("kr26-hall", {"name": "물리 시험", "boxes": [A, B, C]})
    q = Q.QualiSession(lib, {"course": "kr26-hall", "driver": "ftg", "duration_s": 3.0, "remove_at_s": 1.0,
                             "boxes": {"source": "layout", "id": doc["id"]}}, device="cpu", courses=cs)
    try:
        proc = q.engine.env.procedural
        # 슬롯에 쓴 크기·높이·자세: 반평면 = 직사각형 w × d, 높이 = h
        d0 = sorted(float(v) for v in proc.p_d[0, 0].tolist() if math.isfinite(v))
        assert np.allclose(d0, sorted([0.15, 0.15, 0.11, 0.11]), atol=1e-5)
        assert abs(float(proc.p_zhi[0, 0]) - 0.30) < 1e-6 and float(proc.p_zhi[0, 1]) < float(proc.p_zlo[0, 1])  # B는 아직 없음
        assert np.allclose(proc.p_poses[0, 0].tolist(), [ax, ay, st["spawn_yaw"]], atol=1e-5)
        car = q.engine.last
        assert math.hypot(car["x"] - st["spawn_x"], car["y"] - st["spawn_y"]) < 0.05       # 고정 출발선 1 m 뒤
        assert q.alive == [True, False, True]

        def scan_points():
            snap = q.engine.snapshot()
            P_ = snap.get("P") or {}
            x, y, yaw = q.engine.last["x"], q.engine.last["y"], q.engine.last["yaw"]
            mx = float(np.asarray(P_.get("mount_x", 0.0)).reshape(-1)[0])
            sx, sy = x + mx * math.cos(yaw), y + mx * math.sin(yaw)
            r = np.asarray(snap["scan"], float).reshape(-1)
            n = len(r)
            fov = float(q.engine.sim.cfg.lidar.fov)
            ang = yaw + np.linspace(-fov / 2, fov / 2, n)
            ok = np.isfinite(r) & (r > 0)
            return np.stack([sx + r * np.cos(ang), sy + r * np.sin(ang)], 1)[ok], r, (sx, sy, yaw)

        def near(pts, box, pad=0.04):
            c, s_ = math.cos(box["yaw"]), math.sin(box["yaw"])
            d = pts - np.array([box["x"], box["y"]])
            lx = d[:, 0] * c + d[:, 1] * s_
            ly = -d[:, 0] * s_ + d[:, 1] * c
            return int(((np.abs(lx) <= box["w"] / 2 + pad) & (np.abs(ly) <= box["d"] / 2 + pad)).sum())

        q.step()
        pts, r, (sx, sy, syaw) = scan_points()
        mid = r[len(r) // 2]
        want = math.hypot(ax - sx, ay - sy) - A["w"] / 2           # 앞 빔: 센서 -> A의 가까운 면
        assert abs(mid - want) < 0.03, (mid, want)
        assert near(pts, A) > 5 and near(pts, B) == 0
        while q.t < 0.6:
            q.step()
        assert q.alive == [True, True, True]
        pts, _, _ = scan_points()
        assert near(pts, B) > 0                                     # 0.5 s에 놓인 B가 LiDAR에 보인다
        while q.t < 1.05:
            q.step()
        assert q.alive == [False, True, False]
        assert float(proc.p_zhi[0, 0]) < float(proc.p_zlo[0, 0]) and int(proc.p_sid[0, 0]) == -1
        pts, _, _ = scan_points()
        assert near(pts, A) == 0                                    # 치운 A는 안 보인다
        assert [p[0] for p in q.engine.box_poses()] == [1]
        assert near(pts, C) == 0
        # 치운 뒤에는 C 자리(출발선 5 m 앞 중심선 위)를 지나도 상자 접촉이 없다
        passed_t = None
        box_hits_at_c = 0
        while not q.done:
            for ev in q.step():
                if ev["type"] == "contact" and ev["kind"] == "box" and math.hypot(ev["x"] - cx_, ev["y"] - cy_) < 0.5:
                    box_hits_at_c += 1
            if passed_t is None and math.hypot(q.engine.last["x"] - cx_, q.engine.last["y"] - cy_) < 0.5:
                passed_t = q.t
        assert passed_t is not None and passed_t > 1.0 and box_hits_at_c == 0, (passed_t, box_hits_at_c)
        res = q.result()
        assert res["labels"]["layout"] == "물리 시험" and len(res["boxes"]) == 3 and res["remove_ticks"] == [1.0]
        assert "score_hard_only" in res
    finally:
        q.close()


def test_course_names_unique_and_registered():
    """화면 이름 규칙: 대회 이름 또는 등록 이름 그대로, 같은 이름이 두 번 나오지 않는다(IFAC 2026은 bag 스캔 지도 하나)."""
    cat = LIB.Library().catalog()
    allnames = [c["name"] for c in cat["courses"]]
    assert len(allnames) == len(set(allnames))
    names = [c["name"] for c in cat["courses"] if not c.get("user")]   # M4: 사용자가 만든 코스는 따로 묶인다
    assert len(names) == len(set(names))
    # 11-29 PM: 현장 스캔(SLAM) 지도만 남김. ICRA 2026 결승 Ground·예선, IROS 2026, RoboRacer China 2026(도면·그림), CPS-IoT Week 2023·CPS Week 2018·
    # ESWeek 2018·CPS-IoT Week 2019(대회 근거 약함)는 library/courses_hold/로 보류(docs/pm/maps-register-2026-11-29/FILTER)
    assert names == ["IFAC 2026", "ICCAS 2025", "ICRA 2022",           # 실제 대회 지도만(PM 11-29)
                     # 11-29 등록(docs/pm/maps-register-2026-11-29): 공개 저장소에서 모은 대회장 스캔 지도, order = 연도 내림차순
                     "IV 2026", "ICRA 2026 Classic", "ICRA 2025", "PNU-HYUNSONG Championship 2025", "ICCAS 2024", "IV 2024",
                     "CDC 2024", "ICRA 2023 긴 배치", "ICRA 2023 짧은 배치", "German Open 2022"]
    ifac = next(c for c in cat["courses"] if c["name"] == "IFAC 2026")
    assert "korea26_scan" in ifac["detail"]["track"]
    shorts = [r["short"] for r in cat["rules"] if r["available"] and r["format"] == "qualifier"]
    assert len(shorts) == len(set(shorts)) and "예선" in shorts            # 방식 줄 표기가 겹치지 않게
    assert [e["name"] for e in cat["execs"]] == ["궤적 그대로", "차 반응 포함", "실차"]
    phys = next(p for p in cat["physics"] if p["default"])
    assert phys["car_label"] == "Traxxas Slash 4x4"


def test_size_presets():
    ps = BX.size_presets()
    measured = [p for p in ps if p["kind"] == "measured"]
    assert 3 <= len(measured) <= 4 and all(0.22 <= p["w"] <= 0.36 and 0.18 <= p["d"] <= 0.30 for p in measured)
    assert ps[-1]["kind"] == "rule_max" and (ps[-1]["w"], ps[-1]["d"], ps[-1]["h"]) == (0.35, 0.32, 0.30)


def test_severity_labels_graze():
    from f1sim.server.rules import QualiScorer, severity_label
    assert severity_label(0.0, 1.0) == "스침" and severity_label(0.4, 1.0) == "약하게 닿음" and severity_label(1.2, 1.0) == "세게 닿음"
    sc = QualiScorer({"clean_lap": {"breaks_on": "any", "kinds": ["wall", "box"], "hard_mps": 1.0}}, 40.0, [])
    sc.on_cross(0.0, True)
    sc.on_contact(1.0, 1, 1.5, 0, 0, 1.0)                     # 1바퀴: 세게
    sc.on_cross(8.0, True)
    ev = sc.on_contact(9.0, 1, 0.0, 0, 0, 1.0)                # 2바퀴: 스침
    assert ev["graze"] and ev["severity_label"] == "스침"
    sc.on_cross(16.0, True)
    sc.on_cross(24.0, True)
    r = sc.result()
    assert r["score"]["best_clean_streak"] == 1                 # 한 번이라도 닿으면 끊김(대표)
    assert r["score_hard_only"]["best_clean_streak"] == 2       # 세게 닿은 것만 셌을 때(한 단계 안쪽)


def test_replay_roundtrip(tmp_path):
    """다시 보기: 서버가 쓴 기록 틀을 읽어 자세 줄로."""
    from f1sim.server import protocol as P, wire
    from f1sim.server.replay import load_replay
    path = tmp_path / "x.tenthrec"
    msgs = [P.hello("tenth-sim", 40.0, "tcp"), P.msg(P.K_SESSION, gen=1, duration_s=10.0, boxes=[{"i": 0}]),
            P.msg(P.K_TRACK, gen=1, hoses=[], name="IFAC 2026")]
    for k in range(5):
        msgs.append(P.state_frame(gen=1, seq=k, t=0.025 * k, rt=1.0, status="running",
                                  cars=[{"x": float(k), "y": 0.0, "yaw": 0.0, "v": 1.0, "lap": 0, "lap_t": None}], scans=[]))
        msgs[-1].update(boxes=[[0, 1.0, 2.0, 0.0]] if k < 3 else [], boxes_on=k < 3, t_left=10.0 - 0.025 * k)
    with open(path, "wb") as f:
        for m in msgs:
            f.write(wire.frame(wire.packb(m)))
    r = load_replay(str(path))
    assert r["n"] == 5 and list(r["frames"]["x"]) == [0, 1, 2, 3, 4]
    assert len(r["boxes_track"]) == 2 and r["boxes_track"][1][1] == []        # 치움이 한 번 기록됨
    assert r["track"]["name"] == "IFAC 2026"
