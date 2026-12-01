"""M3 서버 시험: 조향표 이중 보정 방지(11-29 PM 진단), 스핀 기록, 차 자료(차고), 관측 쪽 지연, 기록.
실행: python3 game/tools/tenth.py test
"""
import math
import types

import numpy as np
import pytest
import torch


# ------------------------------------------------------------------ 조향표(11-29 PM 진단: 이중 보정 -> 직진 부근 ±1.3° 계단)
def _fake_sim(profile="default_comp_car_pre_place"):
    from f1sim import map_controller as M
    from f1sim.profiles.loader import config_from_profile
    nominal, wheel, dt = M.config_nominal(config_from_profile(profile))
    return types.SimpleNamespace(params=types.SimpleNamespace(nominal=nominal), wheel_model=wheel, dt=dt,
                                 state=torch.zeros(1, 8)), nominal


def _wheel_near_zero(lut, nominal, v=4.0):
    """추종기가 바라는 횡가속 a(직진 부근 ±0.3 m/s²) -> 조향표 명령 -> env 보정((raw − 트림)/이득) -> 서보(이득 × 명령 + 트림) = 바퀴 각"""
    from f1sim import map_controller as M
    a = torch.linspace(-0.3, 0.3, 61)
    raw = lut.lookup(a, torch.full_like(a, v), torch.full_like(a, M.GRIP_LEVELS.index(1.0), dtype=torch.long))
    gain, bias = float(nominal["steer_gain"]), float(nominal["steer_bias"])
    cmd = (raw - bias) / gain
    return a.numpy(), (gain * cmd + bias).numpy()


def test_steer_table_has_no_step_near_straight():
    from f1sim import map_controller as M
    from f1sim.server.engine import _neutral_lut
    sim, nominal = _fake_sim()
    assert abs(nominal["steer_gain"] - 1.0) > 0.02 and abs(nominal["steer_bias"]) > 0.01      # 기본 차는 서보 보정이 있음
    a, w_fix = _wheel_near_zero(_neutral_lut(sim, device="cpu"), nominal)
    jump_fix = np.degrees(np.abs(np.diff(w_fix)).max())
    assert jump_fix < 0.25, f"고친 조향표: 직진 부근 바퀴 각 계단 {jump_fix:.2f}°"
    assert np.degrees(np.abs(w_fix[np.abs(a) < 0.011]).max()) < 0.25          # 바라는 횡가속 0이면 바퀴도 0 근처
    # 코어(map_controller.lut_for의 servo_neutral, 11-29 PM 커밋)도 같은 수정을 갖게 됐다: 코어의 표도 계단이 없어야 한다.
    # (고치기 전 표에서 이 시험이 1.25° 계단을 잡는 것은 코어 수정 전에 확인함: lutfix/steer_step.png)
    a, w_core = _wheel_near_zero(M.nominal_lut(sim, device="cpu"), nominal)
    if hasattr(M, "servo_neutral"):
        assert np.degrees(np.abs(np.diff(w_core)).max()) < 0.25
    else:
        assert np.degrees(np.abs(np.diff(w_core)).max()) > 1.0


def test_spin_event_rule():
    from f1sim.server.quali import QualiSession
    q = QualiSession.__new__(QualiSession)
    q.spins, q._spin_last_t = [], -1e9
    q.scorer = types.SimpleNamespace(laps=[], t_lap0=None)
    st = lambda t, vx, vy: {"t": t, "v": vx, "vy": vy, "x": 0.0, "y": 0.0}
    assert q._spin_check(st(0.0, 4.0, 0.5)) is None                         # 7°: 스핀 아님
    ev = q._spin_check(st(1.0, 0.2, 4.9))                                     # 옆으로 4.9 m/s
    assert ev and ev["type"] == "spin" and ev["n"] == 1 and ev["speed"] > 4.8
    assert q._spin_check(st(1.5, 0.1, 3.0)) is None                           # 같은 스핀(1 s 안에 이어짐)
    assert q._spin_check(st(1.6, 0.1, 0.5)) is None                           # 느림(1 m/s 아래): 스핀 아님
    assert q._spin_check(st(3.0, -0.5, -3.0))["n"] == 2                        # 1 s 넘게 끊긴 뒤: 새 스핀
    assert abs(QualiSession.slip_deg(0.0, 5.0) - math.degrees(math.atan2(5.0, 0.3))) < 1e-9


# ------------------------------------------------------------------ 차 자료(차고)
def test_default_car_is_the_profile_with_corrected_cmd_delay():
    from f1sim.profiles.loader import load_profile, overrides
    from f1sim.server import cars as C
    car = C.default_car_doc()
    C.validate(car, "default")
    ov, rt = C.compose(car)
    prof, _ = overrides(load_profile(C.PROFILE))
    # (M7-C, PM 확정 11-30) 실측 값이 프로필 값을 대신하는 것: 속도 응답(대회 bag 맞춤 두 단 모형을 시뮬 구조로 옮긴 값),
    # LiDAR 자체 잡음 0(실측 잡음 표는 스캔 모형으로) -- test_m7c.py가 값을 따로 확인함
    measured = {("actuator", "motor_tau"): 0.1455, ("actuator", "motor_delay"): 0.0655, ("lidar", "noise_std"): 0.0,
                ("lidar", "noise_std_rel"): 0.0}
    for g, kv in prof.items():
        if g == "rand":
            continue
        for k, v in kv.items():
            want = 0.033 if (g, k) == ("actuator", "cmd_delay") else measured.get((g, k), float(v))
            assert abs(ov[g][k] - want) < 1e-9, (g, k, ov[g][k], want)
    assert car["steering"]["cmd_delay"]["v"] == 0.033 and "delay-budget" in car["steering"]["cmd_delay"]["ref"]
    assert ov["lidar"]["mount_x"] == pytest.approx(0.12555)
    assert rt["obs_delay"]["inference"] == (0.003, 0.017) and rt["obs_delay"]["scan_rx"] == (0.0, 0.0116)
    for key, f in C.FIELDS.items():                                    # 줄마다 값과 출처
        q = C._get(car, key)
        assert q is not None and q.get("src") in ("measured", "estimated", "spec", "assumed"), key


def test_car_edit_save_copy_delete(tmp_path):
    from f1sim.server import cars as C
    from f1sim.server.library import LibraryError
    root = str(tmp_path)
    C.ensure_default(root)
    base = C.default(root)
    with pytest.raises(LibraryError):
        C.save(base, {"lidar.mount_pitch": 0.05}, base["name"], as_new=False, root=root)   # 기본 차는 덮어쓰지 않음
    with pytest.raises(LibraryError):
        C.save(base, {"lidar.beams": 720}, "x", as_new=True, root=root)                      # 읽기 전용
    new = C.save(base, {"lidar.mount_pitch": math.radians(2.0), "compute.inference": 0.030}, "시험 차", as_new=True, root=root)
    assert new["id"] != base["id"] and set(new["_changed"]) == {"lidar.mount_pitch", "compute.inference"}
    q = C.get(new["id"], root)["lidar"]["mount_pitch"]
    assert q["src"] == "assumed" and q["edited"] and "원래" in q["note"] and "가정" in q["note"]
    assert C.get(new["id"], root)["lidar"]["mount_x"]["src"] == "measured"                 # 안 고친 값은 출처 그대로
    ov, rt = C.compose(C.get(new["id"], root))
    assert ov["lidar"]["mount_pitch"] == pytest.approx(math.radians(2.0)) and rt["obs_delay"]["inference"] == (0.030, 0.030)
    same = C.save(C.get(new["id"], root), {"lidar.mount_pitch": math.radians(2.0)}, "시험 차", as_new=False, root=root)
    assert same["_changed"] == []                                                             # 같은 값: 바뀐 것 없음
    cp = C.copy_car(new["id"], root)
    assert cp["name"].startswith("시험 차 (") and cp["id"] != new["id"]
    preset = C.save(C.get(new["id"], root), {"compute.model": "Jetson Orin Nano"}, "시험 차", as_new=False, root=root)
    assert C.get(preset["id"], root)["compute"]["inference"]["range"] == [0.021, 0.117]
    assert C.reset_values(C.get(new["id"], root))["lidar.mount_pitch"] == 0.0
    C.delete(new["id"], root)
    with pytest.raises(LibraryError):
        C.delete(base["id"], root)
    assert {c["id"] for c in C.load_all(root)} == {base["id"], cp["id"]}


def test_driver_compat_from_sensor_requirements():
    import copy
    from f1sim.server import cars as C
    from f1sim.server.library import Library
    lib = Library()
    car = C.default_car_doc()
    lv = lambda c: {d["id"]: C.check_driver(c, d)["level"] for d in lib.drivers}
    assert set(lv(car).values()) == {"ok"}
    tilt = copy.deepcopy(car)
    tilt["lidar"]["mount_pitch"]["v"] = math.radians(3.0)                  # 학습 무작위 범위(±1.15°) 밖: 달릴 수 있으나 경고
    assert lv(tilt) == {"scan31b-u475": "warn", "hs43b-u900": "warn", "ftg": "ok", "hyu-ws-5398fba": "ok"}
    fov = copy.deepcopy(car)
    fov["lidar"]["fov"]["v"] = math.radians(180.0)                         # 학습과 다른 시야: 고를 수 없음
    assert lv(fov) == {"scan31b-u475": "no", "hs43b-u900": "no", "ftg": "ok", "hyu-ws-5398fba": "no"}
    from f1sim.server.quali import SpecError, resolve_spec
    import f1sim.server.cars as CM
    orig = CM.get
    CM.get = lambda ident, root=None: fov if ident == "fov" else orig(ident, root)
    try:
        with pytest.raises(SpecError):
            resolve_spec(lib, {"course": "kr26-hall", "driver": "scan31b-u475", "car": "fov"})
        assert resolve_spec(lib, {"course": "kr26-hall", "driver": "ftg", "car": "fov"})["car"] is fov
    finally:
        CM.get = orig


# ------------------------------------------------------------------ 기록
def _fake_result(d, rid, course="kr26-hall", lap_times=(8.0, 7.5), sectors=((2.5, 3.0, 2.5), (2.4, 2.8, 2.3))):
    import json, os
    laps = [{"n": i + 1, "time": t, "sectors": list(s), "clean": True, "contacts": 0} for i, (t, s) in enumerate(zip(lap_times, sectors))]
    xs = [float(i) for i in range(30)]
    doc = {"schema": "tenth.result/1", "id": rid, "labels": {"course": "IFAC 2026", "driver": "scan31b u475", "car": "Traxxas Slash 4x4"},
           "spec": {"course": course, "driver": "scan31b-u475"}, "score": {"best_lap": min(lap_times), "best_clean_streak": 2},
           "n_laps": 2, "laps": laps, "contacts_counted": 0, "spins": 1,
           "track_xy": {"x": xs, "y": [0.0] * 30, "lap": [0] * 5 + [1] * 12 + [2] * 13, "t": xs}}
    os.makedirs(os.path.join(d, "results"), exist_ok=True)
    with open(os.path.join(d, "results", rid + ".json"), "w") as f:
        json.dump(doc, f)


def test_records_list_filter_compare_delete(tmp_path):
    import os
    from f1sim.server import records as R
    from f1sim.server.library import LibraryError
    root = str(tmp_path)
    _fake_result(root, "20261129-000700-scan31b-u475")
    _fake_result(root, "20261129-000900-scan31b-u475", lap_times=(7.9, 7.3), sectors=((2.5, 3.0, 2.4), (2.3, 2.7, 2.3)))
    _fake_result(root, "20261129-001000-ftg", course="kr25-iccas")
    os.makedirs(os.path.join(root, "replays"))
    open(os.path.join(root, "replays", "20261129-000900-scan31b-u475.tenthrec"), "wb").close()
    q = R.query(root=root)
    assert q["total"] == 3 and [x["id"] for x in q["items"]][0] == "20261129-001000-ftg"        # 최근 먼저
    it = {x["id"]: x for x in q["items"]}
    assert it["20261129-000900-scan31b-u475"]["replay"] and not it["20261129-000700-scan31b-u475"]["replay"]
    assert it["20261129-000700-scan31b-u475"]["when"] == "11-29 00:07" and it["20261129-000700-scan31b-u475"]["spins"] == 1
    assert R.query(course="IFAC 2026", root=root)["n"] == 3                                     # 이름 기준
    assert R.load("20261129-000900-scan31b-u475", root)["files"]["replay"].endswith(".tenthrec")
    c = R.compare("20261129-000700-scan31b-u475", "20261129-000900-scan31b-u475", root)
    assert c["sides"][0]["lap"] == 2 and c["sides"][1]["lap"] == 2 and len(c["sides"][0]["xy"]) == 13
    assert c["lap_diff"] == pytest.approx(-0.2) and c["sector_diff"] == pytest.approx([-0.1, -0.1, 0.0])
    with pytest.raises(LibraryError):
        R.compare("20261129-000700-scan31b-u475", "20261129-001000-ftg", root)                  # 다른 코스
    R.delete("20261129-000900-scan31b-u475", root)
    assert R.query(root=root)["total"] == 2 and not os.listdir(os.path.join(root, "replays"))
    with pytest.raises(LibraryError):
        R.load("../etc/passwd", root)


# ------------------------------------------------------------------ 차 값이 실제로 시뮬에 들어감(CPU 세션 둘)
def _session(monkeypatch, tmp_path, driver, values, follower="map"):
    """(12-01 밤) 실차 방식의 기본 추종기는 계획 추종이 됐다 -- 이 시험은 MAP 쪽 지연 층(PlanDelay)과 외부 명령으로 세우는 제동을
    보므로 MAP을 고른다(계획 추종 쪽은 test_follower.py)"""
    import os
    from f1sim.server import cars as C
    from f1sim.server import quali as Q
    from f1sim.server.library import Library
    if not os.path.isfile(os.path.expanduser("~/f1sim_runs/pick_scan31b_u475/state_latest.pt")):
        pytest.skip("드라이버 저장 파일이 없음")
    root = str(tmp_path)
    monkeypatch.setattr(C, "CARS_ROOT", root)
    monkeypatch.setattr(Q, "RESULTS", os.path.join(root, "results"))
    C.ensure_default()
    car = C.save(C.default(), values, "시험 차", as_new=True) if values else C.default()
    q = Q.QualiSession(Library(), {"course": "kr26-hall", "driver": driver, "car": car["id"], "duration_s": 30.0,
                                   "boxes": {"source": "none"}, "follower": follower}, device="cpu")
    return q, car


def _brake_decel(q):
    """2.5 m/s 넘게 달린 뒤 속도 명령 0: 1.0 s 동안의 평균 감속 [m/s²]
    (M7-C: 기본 차의 실측 속도 응답 -- 지연 0.05 + 두 단 0.097, 설정값 기울기 -- 으로 0.6 s 창은 지연·기울기가 대부분 -> 1.0 s)"""
    while q.engine.last["v"] < 2.5 and q.t < 12.0:
        q.step()
    v0, t0 = q.engine.last["v"], q.t
    for _ in range(40):
        q.engine.env.set_external_command(0, 0.0, 0.0)
        q.step()
    return (v0 - q.engine.last["v"]) / (q.t - t0)


def test_car_values_reach_the_simulator_and_obs_delay(monkeypatch, tmp_path):
    from f1sim.server import obs_delay as OD
    # 차 B: LiDAR 장착 위치 0.20 m(학습 0.12555), 제동 한계 1.5(M7-C: 실측 속도 응답에서 2.5는 1 s 창 차이가 0.8 아래),
    # 추론 50 ms(한 값), 스캔 수신 0
    vals = {"lidar.mount_x": 0.20, "drive.brake_max": 1.5, "compute.inference": 0.050, "compute.scan_rx": [0.0, 0.0],
            "lidar.mount_pitch": math.radians(1.0)}
    qb, car_b = _session(monkeypatch, tmp_path, "scan31b-u475", vals)
    eng = qb.engine
    assert qb.car_check["checked"] > 30 and not qb.car_check["differs"], qb.car_check["differs"]
    assert float(eng.sim.P["mount_x"][0]) == pytest.approx(0.20)               # 실행기가 학습 자리로 옮긴 것을 되돌림
    assert float(eng.sim.P["a_brake"][0]) == pytest.approx(1.5)
    assert float(eng.sim.P["cmd_delay"][0]) == pytest.approx(0.033)
    # 스캔 원점 = 차 자세 + 장착 위치(차 앞방향 0.20 m)
    qb.step()
    sm = qb.scan_message(eng.snapshot())
    x, y, yaw = eng.last["x"], eng.last["y"], eng.last["yaw"]
    assert math.hypot(sm["pose"][0] - x, sm["pose"][1] - y) == pytest.approx(0.20, abs=1e-4)
    # 관측 쪽 지연: 계획 드라이버 -> 계획이 50 ms(제어 2주기) 뒤에 추종기로
    pd = qb.delay
    assert isinstance(pd, OD.PlanDelay)
    for _ in range(40):
        qb.step()
    st = pd.stats()
    assert st["decisions"] >= 10 and st["steps_mean"] == pytest.approx(2.0) and st["released"] >= st["decisions"] - 1
    k_dec = [p[0] for p in pd.pending]
    assert all(k > pd.k for k in k_dec)                                         # 아직 안 넘어간 계획은 미래 주기에
    dec_b = _brake_decel(qb)
    qb.close()
    # 기본 차(제동 5.0, 장착 0.12555) + 기준선: 지연은 명령 드라이버 쪽(가정 범위 3~17 + 0~11.6 ms)
    qa, _ = _session(monkeypatch, tmp_path, "ftg", None)
    assert float(qa.engine.sim.P["mount_x"][0]) == pytest.approx(0.12555)
    assert isinstance(qa.delay, OD.CommandDelay)
    dec_a = _brake_decel(qa)
    sa = qa.delay.stats()
    assert 3.0 <= sa["delay_ms_mean"] <= 28.6
    qa.close()
    assert dec_a > dec_b + 0.8, (dec_a, dec_b)                                  # 제동 한계가 감속을 바꿈


def test_zero_delay_installs_nothing():
    from f1sim.server import obs_delay as OD
    s = OD.DelaySampler({"inference": (0.0, 0.0), "scan_rx": (0.0, 0.0)}, 0.025)
    assert not s.active
    s = OD.DelaySampler({"inference": (0.030, 0.030)}, 0.025, seed=1)
    n = [s.steps() for _ in range(4000)]
    assert set(n) == {1, 2} and np.mean(n) * 25 == pytest.approx(30.0, abs=0.6)       # 확률 반올림: 평균이 정확히 30 ms
