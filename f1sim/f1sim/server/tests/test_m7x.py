"""M7-X 본선 서버 시험: 서로 다른 학습된 드라이버(행마다 자기 실행기, env 계약 검사), 서로 다른 차(행마다 값·조향표, 함께 못
달리는 이유 문장), 준비 화면 검사(race_check), 상대 출발선(미리 보기와 세션이 같은 자리), 그리고 CPU 세션 한 번(scan31b u475
대 hs43b u900, 차 B는 질량·마찰이 다른 차: 행마다 자기 저장 파일·자기 관측·차 B의 조향표).
실행: python3 game/tools/tenth.py test
"""
import math
import os
import shutil
import types

import numpy as np
import pytest

from f1sim.server import library as LIB

CK_A = os.path.expanduser("~/f1sim_runs/pick_scan31b_u475/state_latest.pt")
CK_B = os.path.expanduser("~/f1sim_runs/pick_hs43b_u900/state_latest.pt")
CK_OLD = os.path.expanduser("~/f1sim_runs/pick_hs43b_u650/state_latest.pt")


def _need(*paths):
    for p in paths:
        if not os.path.isfile(p):
            pytest.skip(f"드라이버 저장 파일이 없음: {p}")


def _drv(ident, name, path):
    return {"id": ident, "name": name, "kind": "learned", "checkpoint": {"path": path}}


# ------------------------------------------------------------------ 차 짝
def test_car_pair_reasons_and_row_values():
    from f1sim.server.race import car_pair, sim_param_names
    names = sim_param_names()
    a = {"vehicle": {"m": 3.5, "mu": 1.0, "length": 0.58, "width": 0.31},
         "lidar": {"n_beams": 1081, "fov": math.radians(270), "rate": 40.0, "mount_x": 0.12555, "noise_std": 0.0}}
    b = {"vehicle": {"m": 4.1, "mu": 0.85, "length": 0.58, "width": 0.31},
         "lidar": {"n_beams": 1081, "fov": math.radians(270), "rate": 40.0, "mount_x": 0.10, "noise_std": 0.004}}
    out, why = car_pair(a, b, names)
    assert why == [] and out == {"m": 4.1, "mu": 0.85, "mount_x": 0.10, "noise_std": 0.004}   # 차체·타이어·장착·잡음: 행마다
    s2 = dict(b, lidar={"n_beams": 3200, "fov": math.radians(360), "rate": 10.0, "mount_x": 0.1, "noise_std": 0.0})
    _, why = car_pair(a, s2, names)
    assert len(why) == 1 and why[0].startswith("LiDAR 기종이 다릅니다") and "빔 1081 / 3200" in why[0] \
        and "시야 270° / 360°" in why[0]
    big = dict(a, vehicle={"m": 3.5, "mu": 1.0, "length": 0.62, "width": 0.33})
    _, why = car_pair(a, big, names)
    assert why == ["차체 크기가 다릅니다(길이 0.58 m / 0.62 m, 폭 0.31 m / 0.33 m): 벽·상자 접촉에 차체 한 모양"]
    _, why = car_pair({"imu": {"imu_rate": 50.0}}, {"imu": {"imu_rate": 100.0}}, names)
    assert why and why[0].startswith("IMU 주기가 다릅니다")


# ------------------------------------------------------------------ 학습된 드라이버 짝
def test_pair_problems_env_contract(monkeypatch):
    from f1sim.server import race_drivers as RD
    env = {"action_mode": "plan", "decision_every": 4, "plan_follower_map": {"m_l1": 0.37, "q_l1": -0.49}}
    infos = {"/a.pt": {"kind": "plan", "env": env, "contract": {"beams": 1081}},
             "/b.pt": {"kind": "plan", "env": dict(env), "contract": {"beams": 1081}},
             "/c.pt": {"kind": "plan", "env": dict(env, decision_every=2, plan_follower_map={"m_l1": 0.4, "q_l1": -0.49}),
                       "contract": {"beams": 1081}},
             "/t.pt": {"kind": "teacher", "env": {}, "contract": {"beams": 36}},
             "/x.pt": {"kind": "", "error": "저장 파일이 이 PC에 없습니다"}}
    monkeypatch.setattr(RD, "ck_info", lambda p: infos[p])
    a, b, c = _drv("a", "A", "/a.pt"), _drv("b", "B", "/b.pt"), _drv("c", "C", "/c.pt")
    assert RD.pair_problems(a, a) == []                          # 같은 저장 파일: 늘 됨(읽지도 않음)
    assert RD.pair_problems(a, b) == []                          # 다른 저장 파일, 같은 env 계약
    why = RD.pair_problems(a, c)
    assert len(why) == 1 and "계획 추종 설정이 다릅니다" in why[0] and "decision_every" in why[0] \
        and "plan_follower_map.m_l1" in why[0]
    assert "궤적을 내는 드라이버" in RD.pair_problems(a, _drv("t", "T", "/t.pt"))[0]
    assert RD.pair_problems(a, _drv("x", "X", "/x.pt")) == ["X: 저장 파일이 이 PC에 없습니다"]
    assert RD.env_diff({"k": {"a": 1.0}}, {"k": {"a": 1.0 + 1e-12}}) == []


def test_real_checkpoints_share_env_contract():
    """scan31b u475 · hs43b u900 · hs43b u650(같은 실행의 옛 저장): 같은 env 계약 -> 함께 달림. 형식·기억 크기를 읽음"""
    _need(CK_A, CK_B, CK_OLD)
    from f1sim.server import race_drivers as RD
    a, b, old = _drv("a", "scan31b u475", CK_A), _drv("b", "hs43b u900", CK_B), _drv("o", "hs43b u650", CK_OLD)
    assert RD.pair_problems(a, b) == [] and RD.pair_problems(b, old) == []
    i = RD.ck_info(CK_B)
    assert i["kind"] == "plan" and i["format"] == "plan_steps2" and i["contract"]["beams"] == 1081 and i["memory"] == 128
    assert RD.ck_info(CK_B) is i                                 # 파일 시각·크기로 캐시


# ------------------------------------------------------------------ 행마다 보는 env, 실행기 묶음, 조향표
def test_row_view_and_policy_rows():
    import torch
    from f1sim.server import race_drivers as RD
    env = types.SimpleNamespace(learner_ids=torch.tensor([0, 1]), B=2, act_dim=2, device=torch.device("cpu"),
                                tracker=types.SimpleNamespace(nominal={"mu": 1.0}, map=types.SimpleNamespace(lut="A", p=7)),
                                ext_plan_kv=None)
    tv = RD.TrackerView(env.tracker, {"mu": 0.8}, "B")
    v = RD.RowView(env, torch.tensor([1]), tv)
    assert v.learner_ids.tolist() == [1] and v.B == 2                 # 행만 바뀌고 나머지는 env 그대로
    assert v.tracker.nominal == {"mu": 0.8} and v.tracker.map.lut == "B" and v.tracker.map.p == 7
    v.ext_plan_kv = ("k", "v")                                       # 쓰기는 env로
    assert env.ext_plan_kv == ("k", "v")
    assert RD.RowView(env, torch.tensor([0])).tracker is env.tracker

    class R:
        def __init__(self, row):
            self.kk, self.vv, self.calls, self.row = torch.zeros(2, 10), torch.zeros(2, 10), 0, row

        def __call__(self, scan=None, ego=None):
            self.calls += 1
            self.kk[self.row] = self.row + 1.0                       # 실행기는 자기 행만 쓴다
    r0, r1 = R(0), R(1)
    pr = RD.PolicyRows(env, {1: r1, 0: r0})
    assert r1.kk is r0.kk and r1.vv is r0.vv                         # 계획 표 한 벌을 나눠 씀
    out = pr()
    assert out.shape == (2, 2) and r0.calls == r1.calls == 1
    assert r0.kk[:, 0].tolist() == [1.0, 2.0]                         # 두 행의 계획이 한 표에
    assert pr.pred_row(0) == -1 and pr.runner_of(1) is r1


def test_row_lut_reads_each_car_table():
    import torch
    from f1sim import map_controller as M
    from f1sim.server import race_drivers as RD
    steers = torch.linspace(0.0, 0.4, 9)
    vels = torch.linspace(0.5, 8.0, 4)
    G = len(M.GRIP_LEVELS)
    acc = torch.arange(9, dtype=torch.float32)[None, :, None].expand(G, 9, 4).contiguous()   # 각 = 가속 0..8에 비례
    lut_a = M.SteerLUT(steers, vels, acc.clone())
    lut_b = M.SteerLUT(steers, vels, acc * 2.0)                       # 차 B: 같은 가속에 각이 절반
    P = {"mu": torch.tensor([1.0, 0.8]), "mu_f_scale": torch.tensor([1.0, 1.0])}
    rl = RD.RowLUT(lut_a, {1: (lut_b, {"mu": 0.8, "mu_f_scale": 1.0})}, lambda: P, 2, torch.device("cpu"))
    a = torch.tensor([4.0, 4.0])
    v = torch.tensor([2.0, 2.0])
    g = M.grip_index(P, {"mu": 1.0, "mu_f_scale": 1.0})               # 차 A 기준이면 행 1은 0.8 단계
    out = rl.lookup(a, v, g, "linear")
    assert out[0] == pytest.approx(float(lut_a.lookup(a[:1], v[:1], g[:1], "linear")[0]))
    assert out[1] == pytest.approx(float(lut_b.lookup(a[1:], v[1:], torch.tensor([M.GRIP_LEVELS.index(1.0)]), "linear")[0]))
    assert out[1] == pytest.approx(0.5 * float(out[0]), rel=1e-5)     # 행 1 = 차 B의 표, 차 B 명목 마찰 기준 1.0 단계
    assert rl.table is lut_a.table and rl.to("cpu") is rl


def test_lut_overrides_only_dynamics():
    from f1sim.server import race_drivers as RD
    group = {"m": "vehicle", "servo_tau": "actuator", "speed_gain": "odom", "noise_std": "lidar", "gyro_noise": "imu"}
    assert RD.lut_overrides({"m": 4.0, "noise_std": 0.01, "gyro_noise": 0.1}, group) == {"m": 4.0}
    assert RD.lut_overrides({"noise_std": 0.01, "mount_x": 0.1}, dict(group, mount_x="lidar")) == {}


# ------------------------------------------------------------------ 상대 출발선(미리 보기 = 세션)
def test_opp_start_half_lap_and_preview():
    from f1sim.server.courses import Courses
    from f1sim.server.server import RaceServer
    lib = LIB.Library()
    co = Courses(lib)
    course = lib.get("course", "kr26-hall")
    tr = co.track(course)
    st = co.start(course, 1.0)
    sb = co.opp_start(course, 0.5, 1.0)
    cl = np.asarray(tr.centerline, float)
    L = float(np.linalg.norm(np.diff(np.vstack([cl, cl[:1]]), axis=0), axis=1).sum())
    d = (sb["s"] - st["s"]) % L
    assert abs(d - 0.5 * L) <= 5.0 + 1e-6                            # 반 바퀴(곧은 자리로 옮긴 만큼만 다름)
    assert math.hypot(sb["x"] - st["x"], sb["y"] - st["y"]) > 3.0
    assert math.hypot(sb["spawn_x"] - sb["x"], sb["spawn_y"] - sb["y"]) == pytest.approx(1.0, abs=0.05)   # 선 1 m 뒤
    assert co.opp_start(course, 0.5, 1.0) == sb                       # 기억
    fake = types.SimpleNamespace(lib=lib, courses=co)
    pv = RaceServer.preview(fake, {"course": "kr26-hall", "boxes": {"source": "none"}, "rules": "kr-event-h2h"})
    assert pv["start_b"]["x"] == pytest.approx(sb["x"]) and pv["start_b"]["spawn_y"] == pytest.approx(sb["spawn_y"])
    pv = RaceServer.preview(fake, {"course": "kr26-hall", "boxes": {"source": "none"}, "rules": "kr-event-quali"})
    assert "start_b" not in pv
    pv = RaceServer.preview(fake, {"course": "kr26-hall", "boxes": {"source": "none"}})
    assert "start_b" not in pv


# ------------------------------------------------------------------ 준비 화면 검사
@pytest.fixture
def car_lib(tmp_path, monkeypatch):
    """임시 차고: 기본 차 + 질량·마찰이 다른 차(행마다) + S2 LiDAR 차(함께 못 달림) + 길이가 다른 차(함께 못 달림)"""
    from f1sim.server import cars as CARS
    src = CARS.default()
    os.makedirs(tmp_path / "cars")
    shutil.copy(src["_file"], tmp_path / "cars" / os.path.basename(src["_file"]))
    monkeypatch.setattr(CARS, "CARS_ROOT", str(tmp_path))
    base = CARS.default()
    ids = {"heavy": CARS.save(base, {"chassis.mass": 4.2, "tires.grip": 0.85}, "무거운 차", True)["id"],
           "s2": CARS.save(base, {"lidar.model": "SLAMTEC RPLIDAR S2"}, "S2 차", True)["id"],
           "long": CARS.save(base, {"chassis.length": 0.64}, "긴 차", True)["id"], "base": base["id"]}
    return ids


def test_race_check(car_lib):
    _need(CK_A, CK_B)
    from f1sim.server.race import race_check
    lib = LIB.Library()
    ok = race_check(lib, {"driver": "scan31b-u475", "driver_b": "hs43b-u900", "car": car_lib["base"],
                          "car_b": car_lib["heavy"], "exec": "real"})
    assert ok == {"ok": True, "reasons": []}                          # 다른 학습된 드라이버 + 다른 차(행마다 값)
    r = race_check(lib, {"driver": "scan31b-u475", "driver_b": "ftg", "car": car_lib["base"], "car_b": car_lib["s2"]})
    assert not r["ok"] and [x["row"] for x in r["reasons"]] == ["car_b"] and "LiDAR 기종이 다릅니다" in r["reasons"][0]["text"]
    r = race_check(lib, {"driver": "scan31b-u475", "driver_b": "hs43b-u900", "car": car_lib["base"], "car_b": car_lib["s2"]})
    rows = [x["row"] for x in r["reasons"]]
    assert not r["ok"] and rows[0] == "driver_b" and "car_b" in rows     # 상대 드라이버가 S2를 못 몲 + LiDAR 기종
    r = race_check(lib, {"driver": "ftg", "driver_b": "ftg", "car": car_lib["base"], "car_b": car_lib["long"]})
    assert not r["ok"] and r["reasons"][0]["text"].startswith("차체 크기가 다릅니다")
    r = race_check(lib, {"driver": "ftg", "driver_b": "없는-드라이버"})
    assert not r["ok"] and r["reasons"][0]["row"] == ""


def test_race_problems_response_speed(monkeypatch):
    """(M7-C) '차 반응 포함'은 속도 응답 설정이 시뮬 한 벌에 하나: 두 차의 값이 다르면 거절, 실차 방식이면 됨(행마다 VESC 기울기)"""
    from f1sim.server import cars as CARS
    from f1sim.server import race as RA
    rts = {"a": {"response_speed": {"loop_tau": 0.097}}, "b": {"response_speed": {"loop_tau": 0.09}}}
    monkeypatch.setattr(CARS, "compose", lambda doc: ({"vehicle": {"m": 3.7}}, rts[doc["id"]]))
    monkeypatch.setattr(CARS, "check_driver", lambda car, drv: {"level": "ok", "reasons": []})
    ftg = {"id": "ftg", "name": "FTG", "kind": "baseline"}
    learned = _drv("l", "L", "/l.pt")
    r = {"driver": learned, "car": {"id": "a", "name": "A"}, "driver_b": ftg, "car_b": {"id": "b", "name": "B"}}
    assert RA.race_problems(r, "real") == []
    why = RA.race_problems(r, "response")
    assert [w["row"] for w in why] == ["car_b"] and "속도 반응이 같아야" in why[0]["text"]
    assert RA.race_problems(dict(r, driver=ftg), "response") == []          # 학습된 드라이버가 없으면 실행 방식은 실차 방식뿐


# ------------------------------------------------------------------ CPU 세션: 서로 다른 학습된 드라이버, 서로 다른 차
def test_cpu_race_two_learned_drivers_two_cars(car_lib, monkeypatch, tmp_path):
    """scan31b u475(내 차, 기본 차) 대 hs43b u900(상대, 무거운 차): 행마다 자기 저장 파일의 실행기(자기 행, 다른 가중치), 계획
    표 한 벌, 차 B의 값은 행 1에, 차 B의 조향표는 MAP의 행 1에(RowLUT; CPU에서 표를 새로 만들지 않게 같은 크기의 표로 바꿔 끼움),
    상대 출발선 = 미리 보기 자리, 두 차 모두 자기 드라이버로 달림."""
    _need(CK_A, CK_B)
    import torch
    from f1sim.server import race as RA
    from f1sim.server import race_drivers as RD
    made = {}

    def fake_lut(sim, nominal, device=None):                         # CPU에서 표 빌드(수 분)를 피함: 기본 표의 사본
        made["nominal"] = dict(nominal)
        from f1sim import map_controller as M
        lut = M.nominal_lut(sim)
        return M.SteerLUT(lut.steers, lut.vels, lut.table.clone())
    monkeypatch.setattr(RD, "car_lut", fake_lut)
    monkeypatch.setattr(RA, "RESULTS", str(tmp_path))
    s = RA.RaceSession(LIB.Library(), {"course": "kr26-hall", "driver": "scan31b-u475", "driver_b": "hs43b-u900",
                                       "car": car_lib["base"], "car_b": car_lib["heavy"], "rules": "kr-event-h2h",
                                       "exec": "real", "laps": 2, "duration_s": 3.0, "boxes": {"source": "none"}}, device="cpu")
    eng = s.engine
    env = eng.env
    act = eng.session["act_fn"]
    pr = getattr(act, "runner", act)                                   # 관측 지연이 감쌌으면 그 안
    assert isinstance(pr, RD.PolicyRows) and sorted(pr.runners) == [0, 1]
    r0, r1 = pr.runners[0], pr.runners[1]
    assert r0.lid.tolist() == [0] and r1.lid.tolist() == [1]          # 실행기마다 자기 행
    assert r0.kk is r1.kk and r0.vv is r1.vv                          # 계획 표 한 벌
    assert r0.obs.scans.shape[0] == 1 and r1.obs.scans.shape[0] == 1  # 관측도 행마다(자기 스캔 세 장)
    w0, w1 = next(r0.actor.parameters()).detach(), next(r1.actor.parameters()).detach()
    assert w0.shape == w1.shape and float((w0 - w1).abs().max()) > 1e-3   # 다른 저장 파일 = 다른 가중치
    # 차 B: 값은 행 1에, 조향표는 MAP의 행 1에, 실행기 1의 명목값도 차 B
    assert s.row1_params.get("m") == pytest.approx(4.2) and float(eng.sim.P["m"][1]) == pytest.approx(4.2)
    assert float(eng.sim.P["m"][0]) != pytest.approx(4.2)
    assert made["nominal"]["m"] == pytest.approx(4.2) and made["nominal"]["mu"] == pytest.approx(0.85)
    assert r1.lim is not r0.lim
    assert isinstance(env.tracker.map.lut, RD.RowLUT) and s.row_luts == {1: "car_b"}
    sm = s.session_message()
    assert [p["driver"] for p in sm["detail"]["policy_rows"]] == ["scan31b-u475", "hs43b-u900"]
    assert all(p["own_runner"] for p in sm["detail"]["policy_rows"]) and sm["facts"]["row_luts"] == {"1": "car_b"}
    # (M7-C) 차의 실측 모형: 차마다 자기 행 실행기의 관측에 스캔 모형, 실차 방식이면 VESC 기울기(같은 기울기면 한 감싸개에 두 행)
    from f1sim.server import car_runtime as CRT
    for r, runner in ((0, r0), (1, r1)):
        if s.car_rts[r].get("scan_model"):
            assert runner.obs.scan_model is not None and runner.obs.scan_model.B == 1, r
            assert s.car_runtime[r]["scan_model"]["kind"] == "policy"
    assert r0.obs.scan_model is not r1.obs.scan_model                  # 차마다 자기 모형(자기 씨앗)
    ramps = [s.car_rts[r].get("vesc_ramp") for r in (0, 1)]
    if ramps[0] and ramps[0] == ramps[1]:
        vr = s.car_runtime[0]["vesc_ramp"]
        assert isinstance(vr, CRT.VescRamp) and vr is s.car_runtime[1]["vesc_ramp"] and vr.rows.tolist() == [0, 1]
    facts = sm["facts"]["car_runtime"]
    assert [f["car"] for f in facts] == [0, 1]
    # 상대 출발선 = 미리 보기 자리(지도 중심선에서 고른 자리를 시뮬 중심선에 투영)
    g = s.cars[1].gates[0]
    assert math.hypot(g.c[0] - s.start_b["x"], g.c[1] - s.start_b["y"]) < 0.15
    x0 = [(r["x"], r["y"]) for r in eng.last_rows]
    while not s.done:
        s.step()
    moved = [math.hypot(r["x"] - p[0], r["y"] - p[1]) for r, p in zip(eng.last_rows, x0)]
    assert min(moved) > 1.0, moved                                    # 두 차 모두 자기 드라이버로 달림
    if s.car_runtime[0]["vesc_ramp"] is not None:
        assert s.car_runtime[0]["vesc_ramp"].steps > 0                 # 기울기 감싸개가 매 주기 돎
    res = s.result()
    # (11-30) 세션 씨앗과 차 설정 지문(차마다): 다른 차 = 다른 지문
    assert res["seed"] == s.seed and [f["seed"] for f in facts] == [s.seed, s.seed + 7]
    assert res["car_fingerprint"] != res["car_fingerprint_b"]
    assert [c["driver_id"] for c in res["cars"]] == ["scan31b-u475", "hs43b-u900"]
    assert res["cars"][1]["car_id"] == car_lib["heavy"]
    s.close()
