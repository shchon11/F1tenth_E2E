"""M7-C: 실차 측정 값(PM 확정 11-30)을 앱 기본 차에 -- 값·출처, 시뮬로 옮기는 법(속도 응답·스캔 모형·IMU 진동), 옛 차 파일,
세션 감싸기 층(스캔 모형·VESC 설정값 기울기·차의 응답 방식), 드라이버 호환이 그대로인지. 속도 응답 = 대회 bag(08-26~27) 맞춤.
11-30 추가: 차 설정 지문(기록·랩 비교의 '차 설정'), 세션 씨앗(세션마다 다르고, 같은 씨앗이면 같은 결과)."""
import dataclasses
import math
import os
import types

import numpy as np
import pytest
import torch
import yaml

from f1sim.server import car_runtime as CRT
from f1sim.server import cars as C

#: 대회 bag 4구간(VESC 속도 명령·바퀴 속도, 5 ms 간격): 속도 응답 맞춤 검산용 자료
RACE_SEGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "race_segs.npz")
CONFIRMED_DOCS = ("docs/pm/realcar-2026-11-29/REPORT.md", "bag_scan_stats.json", "imu_fit2.json", "SERVO_VIDEO.md",
                  "race_speed_fit.json")


def _v(doc, key):
    return C._get(doc, key)["v"]


# ------------------------------------------------------------------ 값과 출처
def test_default_car_has_the_confirmed_measured_values():
    d = C.default_car_doc()
    C.validate(d, "default")
    assert _v(d, "lidar.noise_range") == [5.0, 4.4, 4.9, 6.5, 13.5]
    assert C._get(d, "lidar.noise_range")["edges_m"] == [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
    assert _v(d, "lidar.noise_incidence") == [1.0, 1.4, 3.2, 4.0]
    assert C._get(d, "lidar.noise_incidence")["edges_deg"] == [0.0, 50.0, 65.0, 80.0, 90.0]
    assert _v(d, "lidar.dropout") == 0.0001 and _v(d, "lidar.occlusion") == []
    assert _v(d, "lidar.noise") == 0.0 and _v(d, "lidar.noise_rel") == 0.0
    assert _v(d, "imu.rate") == 50.0 and _v(d, "imu.vibration") == "ground_fit2"
    assert {k: d["imu"][k]["v"] for k in C.IMU_VIB} == C.IMU_VIB
    assert _v(d, "drive.esc") == "VESC 6 MkVI" and _v(d, "drive.battery").startswith("4S")
    assert _v(d, "drive.erpm_gain") == 4204.0
    assert _v(d, "steering.servo_center") == 0.405
    # 속도 응답 = 대회 bag(08-26~27) 맞춤: 지연 0.05, 기울기 5.3 / 5.1, 루프 0.097 x2 (PM 확정 11-30)
    assert (_v(d, "drive.speed_model"), _v(d, "drive.speed_delay"), _v(d, "drive.speed_tau")) == ("ramp_2lag", 0.05, 0.097)
    assert (_v(d, "drive.speed_ramp_up"), _v(d, "drive.speed_ramp_down")) == (5.3, 5.1)
    # 조향 응답은 그대로(기준 값): 명령 지연 0.033, 서보·트림·이득은 프로필의 주행 식별 값
    assert _v(d, "steering.cmd_delay") == 0.033
    assert _v(d, "steering.trim") == pytest.approx(-0.022877) and _v(d, "steering.gain") == pytest.approx(1.035331)
    # 확정 값 줄은 출처 '실측', ref = 문서 + 날짜
    for key in ("lidar.noise_range", "lidar.noise_incidence", "lidar.dropout", "lidar.noise", "imu.rate", "imu.vibration",
                "drive.esc", "drive.battery", "drive.erpm_gain", "steering.servo_center", "drive.speed_model",
                "drive.speed_delay", "drive.speed_tau", "drive.speed_ramp_up", "drive.speed_ramp_down"):
        q = C._get(d, key)
        assert q["src"] == "measured", key
        assert any(s in q["ref"] for s in CONFIRMED_DOCS) and "11-" in q["ref"], (key, q["ref"])
    for k in C.IMU_VIB:
        assert d["imu"][k]["src"] == "measured" and "imu_fit2.json" in d["imu"][k]["ref"]
    assert not any(k in d.get("model", {}) for k in ("accel_range", "quant_gyro", "vib_accel"))   # imu 줄은 imu 아래에만


def test_compose_maps_the_measured_model_to_the_sim():
    ov, rt = C.compose(C.default_car_doc())
    assert ov["lidar"]["noise_std"] == 0.0 and ov["lidar"]["noise_std_rel"] == 0.0 and ov["lidar"]["dropout_prob"] == 0.0001
    assert ov["imu"]["imu_rate"] == 50.0 and all(ov["imu"][k] == v for k, v in C.IMU_VIB.items())
    # 실차 방식 속도 채널: 두 단(각 0.097)을 한 단으로(반 규칙) -- 시간상수 0.1455, 추가 지연 0.05 − 0.033 + 0.0485
    assert ov["actuator"]["motor_tau"] == pytest.approx(0.1455) and ov["actuator"]["motor_delay"] == pytest.approx(0.0655)
    assert ov["actuator"]["cmd_delay"] == 0.033
    assert rt["vesc_ramp"] == (5.3, 5.1)
    assert rt["response_speed"] == {"cmd_delay": 0.05, "loop_tau": 0.097, "ramp_up": 5.3, "ramp_down": 5.1}
    sm = rt["scan_model"]
    assert sm["sectors_deg"] == [] and sm["fill"] == "max" and sm["noise"]["beam_lognormal_sigma"] == 0.0
    assert sm["noise"]["range_sd_mm"] == [5.0, 4.4, 4.9, 6.5, 13.5] and sm["noise"]["incidence_factor"] == [1.0, 1.4, 3.2, 4.0]
    assert sm["noise"]["incidence_edges_deg"][-1] > 90.0


def test_builtin_file_is_the_code_default():
    """저장소의 기본 차 파일(library/cars) = default_car_doc(): 앱이 읽는 파일과 코드가 같은 차"""
    from f1sim.server.library import REPO
    path = os.path.join(REPO, "library", "cars", C.DEFAULT_ID + ".car.yaml")
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    C.fill_missing(doc)
    C.validate(doc, "builtin")
    assert C.compose(doc) == C.compose(C.default_car_doc())
    for key in C.FIELDS:
        assert C._get(doc, key) == C._get(C.default_car_doc(), key), key


def test_garage_rows_show_the_tables():
    v = C.view(C.default_car_doc())
    rows = {r["key"]: r for b in v["branches"] for r in b["rows"]}
    # 값 칸은 줄 폭에 맞게 최소–최대, 표 전체는 펼친 줄(경계 / 값)
    assert rows["lidar.noise_range"]["text"] == "4.4–13.5 mm"
    assert rows["lidar.noise_range"]["detail"][0] == ["0·0.5·1·2·4·8 m", "5·4.4·4.9·6.5·13.5"]
    assert rows["lidar.noise_incidence"]["text"] == "1.0–4.0배"
    assert rows["lidar.noise_incidence"]["detail"][0] == ["0·50·65·80·90°", "1·1.4·3.2·4"]
    assert rows["lidar.noise_range"]["readonly"] and ["출처", "실측"] in rows["lidar.noise_range"]["detail"]
    assert rows["steering.servo_center"]["text"] == "0.405" and rows["steering.servo_center"]["readonly"]
    assert rows["drive.esc"]["text"] == "VESC 6 MkVI" and rows["drive.speed_tau"]["text"] == "0.097 s"
    assert rows["drive.speed_model"]["text"] == "기울기 + 2단 지연" and rows["drive.speed_model"]["readonly"]
    assert not rows["drive.speed_ramp_up"]["readonly"] and rows["drive.speed_ramp_up"]["text"] == "5.30 m/s²"
    assert rows["lidar.dropout"]["text"] == "0.010 %"


def test_current_drivers_stay_selectable_with_the_default_car():
    from f1sim.server.library import Library
    lib = Library()
    car = C.default_car_doc()
    assert {d["id"]: C.check_driver(car, d)["level"] for d in lib.drivers} == {d["id"]: "ok" for d in lib.drivers}


# ------------------------------------------------------------------ 옛 차 파일 / 다른 LiDAR
def test_old_car_file_keeps_its_old_simulation(tmp_path):
    root = str(tmp_path)
    p = C.ensure_default(root)
    d = yaml.safe_load(open(p))
    d["lidar"]["noise"]["v"] = 0.004448                                   # 이 판 전의 값
    for k in ("speed_model", "speed_ramp_up", "speed_ramp_down"):
        d["drive"].pop(k)
    d["drive"]["speed_tau"]["v"], d["drive"]["speed_delay"]["v"] = 0.052656, 0.143776
    d["lidar"].pop("noise_range"); d["lidar"].pop("noise_incidence")
    d["imu"].pop("vibration")
    for k in C.IMU_VIB:
        d["imu"].pop(k)
    open(p, "w").write(yaml.safe_dump(d, allow_unicode=True))
    got = C.default(root)
    ov, rt = C.compose(got)
    assert _v(got, "lidar.noise_range") == [] and rt["scan_model"] is None and ov["lidar"]["noise_std"] == 0.004448
    assert _v(got, "drive.speed_model") == "p_loop" and rt["vesc_ramp"] is None and rt["response_speed"] is None
    assert ov["actuator"]["motor_tau"] == 0.052656 and ov["actuator"]["motor_delay"] == 0.143776
    assert not any(k in ov.get("imu", {}) for k in C.IMU_VIB)                 # 진동: 시뮬 기본값 그대로
    rows = {r["key"]: r for b in C.view(got)["branches"] for r in b["rows"]}
    assert rows["lidar.noise_range"]["text"] == "없음"


def test_other_lidar_part_drops_the_measured_tables(tmp_path, monkeypatch):
    part = {"name": "Test 2D", "values": {"fov": {"v": 2 * math.pi, "u": "rad", "src": "spec", "ref": "t"},
                                          "beams": {"v": 720.0, "u": "-", "src": "spec", "ref": "t"},
                                          "noise": {"v": 0.01, "u": "m", "src": "spec", "ref": "t"}}}
    (tmp_path / "parts").mkdir()
    (tmp_path / "parts" / "lidars.parts.yaml").write_text(yaml.safe_dump({"parts": [part]}, allow_unicode=True))
    monkeypatch.setattr(C, "LIBRARY", str(tmp_path))
    root = str(tmp_path / "cars")
    C.ensure_default(root)
    new = C.save(C.default(root), {"lidar.model": "Test 2D"}, "다른 LiDAR", as_new=True, root=root)
    d = C.get(new["id"], root)
    assert _v(d, "lidar.noise_range") == [] and "lidar.noise_range" in new["_changed"]
    ov, rt = C.compose(d)
    assert rt["scan_model"] is None and ov["lidar"]["noise_std"] == 0.01
    pv = C.view(d)["presets"]["lidar.model"][0]["rows"]
    assert pv["lidar.noise_range"]["text"] == "없음"


# ------------------------------------------------------------------ 속도 응답: 시뮬 구조로 옮긴 것을 대회 bag에 대어 봄
def _bag_rmse(delay, tau, up=None, dn=None, cdt=0.025, DT=0.005):
    """대회 bag 4구간(VESC 속도 명령 -> 바퀴 속도, tests/data/race_segs.npz)에 시뮬 실차 방식 구조: (서버의 설정값 기울기, 제어
    주기마다) -> 지연 -> 1차 지연 한 단(P 루프) -> 모터(a_max 5.604, v_switch 7) / 제동(5.0) 한계. 속도 RMSE [m/s]"""
    z = np.load(RACE_SEGS)
    k, per = int(round(delay / DT)), int(round(cdt / DT))
    err = []
    for i in range(4):
        c, v_true = z[f"{i}_cmd"], z[f"{i}_v"]
        rc = np.array(c, float)
        if up:
            vr = v_true[0]
            for j in range(len(c)):
                if j % per == 0:
                    vr = min(max(c[j], vr - dn * cdt), vr + up * cdt)
                rc[j] = vr
        v, out = v_true[0], np.empty(len(c))
        for j in range(len(c)):
            a = (rc[j - k] if j >= k else rc[0]) - v
            a = max(min(a / tau, 5.604184 * min(1.0, 7.0 / max(abs(v), 1e-3))), -5.0)
            v += a * DT
            out[j] = v
        err.append(out - v_true)
    return float(np.sqrt(np.mean(np.concatenate(err) ** 2)))


def test_speed_mapping_fits_the_race_bags():
    if not os.path.isfile(RACE_SEGS):
        pytest.skip("대회 bag 구간 파일이 없음")
    sp = C.speed_response(C.default_car_doc())
    delay = 0.033 + sp["cfg"]["motor_delay"]                     # 명령 지연 + 속도 채널 추가 지연
    mapped = _bag_rmse(delay, sp["cfg"]["motor_tau"], sp["ramp_up"], sp["ramp_down"])
    profile = _bag_rmse(0.033 + 0.143776, 0.052656)              # 대회 프로필의 P 루프 맞춤(이전 기본 차)
    assert mapped < 0.18, mapped                                 # 측정 0.171 (두 단 모형 자체 0.164)
    assert mapped < profile - 0.02, (mapped, profile)            # 프로필 0.209보다 나음


# ------------------------------------------------------------------ 스캔 모형(학습 환경과 같은 ScanModel)
def test_scan_model_cfg_gives_the_measured_noise():
    from f1sim.scan_model import ScanModel
    cfg = C.scan_model_cfg(C.default_car_doc())
    B, n = 400, 1081
    sm = ScanModel(cfg, n, math.radians(270.0), 10.0, B, "cpu", seed=3)
    for r0, want in ((0.7, 4.4), (1.5, 4.9), (3.0, 6.5), (6.0, 13.5)):
        r = torch.full((B, n), r0)                              # 원 둘레의 벽: 입사각 0 -> 배수 1
        sd = float((sm.apply(r) - r0).std()) * 1e3
        assert sd == pytest.approx(want, rel=0.05), (r0, sd, want)
    r = torch.full((1, n), 2.0)
    r[0, 500] = 65.533                                           # 응답 없음 -> 'max' 채우기(학습·탑재 노드와 같음)
    assert float(ScanModel(cfg, n, math.radians(270.0), 10.0, 1, "cpu").apply(r)[0, 500]) == 10.0


def test_scan_model_cfg_none_for_3d_or_empty():
    d = C.default_car_doc()
    d["lidar"]["kind"] = {"v": "3d", "src": "spec", "ref": "t"}
    assert C.scan_model_cfg(d) is None
    d = C.default_car_doc()
    d["lidar"]["noise_range"]["v"] = []
    assert C.scan_model_cfg(d) is None


class _Inner:
    KIND = "ftg"
    needs_speed = False

    def adapt(self, r):
        return np.asarray(r)

    def describe(self):
        return {"kind": "ftg"}


def test_scan_baseline_proxy_adds_the_same_noise():
    cfg = C.scan_model_cfg(C.default_car_doc())
    p = CRT.ScanDriverProxy(_Inner(), cfg, 1081, math.radians(270.0), 10.0, seed=1)
    assert p.KIND == "ftg" and p.describe() == {"kind": "ftg"}          # 나머지는 원래 드라이버 그대로
    r = np.full((1, 1081), 3.0, np.float32)
    d = np.concatenate([p.adapt(r) - 3.0 for _ in range(20)])
    assert d.shape == (20, 1081) and 1e3 * d.std() == pytest.approx(6.5, rel=0.08)
    assert p.adapt(np.full(1081, 3.0, np.float32)).shape == (1081,)    # 1차원 입력은 1차원으로


@dataclasses.dataclass
class _LR:
    scan: torch.Tensor
    t: float = 0.0


def test_planner_proxy_noises_valid_beams_only_while_called():
    cfg = C.scan_model_cfg(C.default_car_doc())
    seen = {}

    class Planner:
        def command_env(self, env, rows):
            seen["scan"] = env.last_result.scan[rows].clone()
            return torch.zeros(int(rows.numel()), 2)
    scan = torch.full((2, 1081), 1.5)
    scan[0, 10] = float("inf")
    scan[0, 11] = 65.533
    env = types.SimpleNamespace(last_result=_LR(scan.clone()))
    p = CRT.PlannerScanProxy(Planner(), cfg, 1081, math.radians(270.0), 10.0, seed=2)
    p.command_env(env, torch.tensor([0]))
    s = seen["scan"][0]
    assert math.isinf(float(s[10])) and float(s[11]) == pytest.approx(65.533)      # 무효 값은 그대로
    assert 1e3 * float((s[20:] - 1.5).std()) == pytest.approx(4.9, rel=0.15)
    assert torch.equal(env.last_result.scan, scan)                                   # 부른 뒤 원래 결과로


# ------------------------------------------------------------------ VESC 설정값 기울기(실차 방식)·차의 응답 방식
class _FakeSim:
    def __init__(self):
        self.control_dt = 0.025
        self.device = torch.device("cpu")
        self.state = torch.zeros(1, 8)
        self.got = []

    def step(self, cmd):
        self.got.append(cmd.clone())
        return None


def test_vesc_ramp_limits_the_speed_command():
    from f1sim import dynamics as dyn
    sim = _FakeSim()
    env = types.SimpleNamespace(B=1, slot=torch.zeros(1, dtype=torch.long), ep_step=torch.zeros(1, dtype=torch.long))
    eng = types.SimpleNamespace(env=env, sim=sim, exec_mode="real")
    info = CRT.install(eng, {"vesc_ramp": (5.3, 5.1)})
    vr = info["vesc_ramp"]
    assert isinstance(vr, CRT.VescRamp) and sim.step is vr
    for _ in range(20):                                        # 0.5 s 동안 6 m/s 명령: 기울기 5.3 m/s²
        sim.step(torch.tensor([[0.1, 6.0]]))
        env.ep_step += 1
    v = torch.stack([c[0, 1] for c in sim.got])
    assert float(v[0]) == pytest.approx(5.3 * 0.025) and float(v[-1]) == pytest.approx(5.3 * 0.5)
    assert torch.allclose(torch.stack([c[0, 0] for c in sim.got]), torch.full((20,), 0.1))     # 조향은 그대로
    sim.step(torch.tensor([[0.0, 0.0]]))                        # 감속 5.1 m/s²
    assert float(sim.got[-1][0, 1]) == pytest.approx(5.3 * 0.5 - 5.1 * 0.025)
    env.ep_step.zero_(); sim.state[0, dyn.IVX] = 1.0           # 새 판: 설정값은 그 차의 지금 속도에서
    sim.step(torch.tensor([[0.0, 5.0]]))
    assert float(sim.got[-1][0, 1]) == pytest.approx(1.0 + 5.3 * 0.025)
    assert CRT.describe(info)["vesc_ramp"]["limited_frac"] > 0.9
    for mode in ("ideal", "response"):                          # 실차 방식에서만
        s2 = _FakeSim()
        CRT.install(types.SimpleNamespace(env=env, sim=s2, exec_mode=mode), {"vesc_ramp": (5.3, 5.1)})
        assert not isinstance(s2.step, CRT.VescRamp)


def test_response_mode_uses_la5_without_curriculum_and_car_speed():
    from f1sim.server import engine as E
    assert os.path.basename(E.RESPONSE_CONFIG) == "exec_response_la5_curr.json"
    base = E.response_config("/no/such/checkpoint.pt")
    assert "curriculum" not in base["config"] and base["source"] == E.RESPONSE_CONFIG
    sp = base["config"]["speed"]
    assert (sp["cmd_delay"]["nominal"], sp["ramp_up"]["nominal"], sp["ramp_down"]["nominal"], sp["loop_tau"]["nominal"]) == \
        (0.05, 5.3, 5.1, 0.097)                                 # la5 = 기본 차와 같은 값
    _, rt = C.compose(C.default_car_doc())
    with CRT.response_patch(rt):
        d = E.response_config("/no/such/checkpoint.pt")
    assert E.response_config is not None and d["source"] == E.RESPONSE_CONFIG and d["car_speed"]["cmd_delay"] == 0.05
    assert d["config"]["speed"]["loop_tau"] == {"nominal": 0.097, "range": [0.097, 0.097]}    # 차의 한 값
    with CRT.response_patch({"response_speed": None}):
        assert E.response_config("/no/such/checkpoint.pt")["config"]["speed"]["loop_tau"]["range"] == [0.085, 0.11]


# ------------------------------------------------------------------ (11-30) 차 설정 지문
def test_fingerprint_follows_sim_values_only():
    d = C.default_car_doc()
    ov, rt = C.compose(d)
    fp = C.fingerprint(ov, rt)
    assert len(fp) == 12 and fp == C.fingerprint(*C.compose(C.default_car_doc()))          # 같은 값 = 같은 지문
    renamed = dict(d, name="다른 이름", note="메모만 다름")
    assert C.fingerprint(*C.compose(renamed)) == fp                                        # 이름·메모는 지문에 없음
    heavy = C.default_car_doc()
    heavy["chassis"]["mass"]["v"] = 4.2
    assert C.fingerprint(*C.compose(heavy)) != fp                                          # 시뮬 값이 다르면 다름
    noisy = C.default_car_doc()
    noisy["lidar"]["noise_range"]["v"] = [5.0, 4.4, 4.9, 6.5, 14.0]
    assert C.fingerprint(*C.compose(noisy)) != fp                                          # 서버가 넣는 스캔 모형도 지문에
    assert C.fingerprint({"vehicle": {"m": 3.7400000001}}) == C.fingerprint({"vehicle": {"m": 3.74}})   # 표기 차이는 같음


def test_records_compare_car_setting(tmp_path):
    import json
    from f1sim.server import records as R

    def put(rid, fp):
        doc = {"schema": "tenth.result/1", "id": rid, "labels": {"course": "IFAC 2026", "driver": "hs43b u900"},
               "spec": {"course": "kr26-hall"}, "score": {"best_lap": 7.4}, "n_laps": 1,
               "laps": [{"n": 1, "time": 7.4, "sectors": [2.4, 2.6, 2.4]}], "track_xy": {"x": [], "y": [], "lap": []}}
        if fp is not None:
            doc["car_fingerprint"] = fp
        os.makedirs(tmp_path / "results", exist_ok=True)
        (tmp_path / "results" / f"{rid}.json").write_text(json.dumps(doc))
    put("20261130-010000-a", "a1b2c3d4e5f6")
    put("20261130-010100-b", "a1b2c3d4e5f6")
    put("20261130-010200-c", "0f0f0f0f0f0f")
    put("20261129-230000-old", None)                                                       # 지문 전의 기록
    root = str(tmp_path)
    cs = lambda a, b: R.compare(a, b, root)["car_setting"]
    assert cs("20261130-010000-a", "20261130-010100-b") == {"state": "same", "text": "같음"}
    assert cs("20261130-010000-a", "20261130-010200-c") == {"state": "diff", "text": "다름"}
    assert cs("20261130-010000-a", "20261129-230000-old") == {"state": "unknown", "text": "모름"}
    items = {x["id"]: x for x in R.query(root=root)["items"]}
    assert items["20261130-010000-a"]["car_fp"] == "a1b2c3d4e5f6" and items["20261129-230000-old"]["car_fp"] == ""


# ------------------------------------------------------------------ (11-30) 세션 씨앗
def test_session_seed_rules(monkeypatch):
    from f1sim.server import quali as Q
    monkeypatch.delenv(Q.SEED_ENV, raising=False)
    assert Q.session_seed("x", 123) == 123                                                 # 구성의 씨앗(재현)
    a, b = Q.session_seed("20261130-030000-ftg"), Q.session_seed("20261130-030000-ftg")
    assert a != b and 0 <= a < 2 ** 31                                                     # 안 주면 이름 + 시각(ns): 판마다 다름
    monkeypatch.setenv(Q.SEED_ENV, "77")
    assert Q.session_seed("y") == 77 and Q.session_seed("y", 5) == 5                       # 도구가 준 씨앗 < 구성의 씨앗


def _quali(monkeypatch, tmp_path, seed=None, duration=3.0):
    from f1sim.server import quali as Q
    from f1sim.server.library import Library
    root = str(tmp_path)
    monkeypatch.setattr(C, "CARS_ROOT", root)
    monkeypatch.setattr(Q, "RESULTS", os.path.join(root, "results"))
    C.ensure_default()
    spec = {"course": "kr26-hall", "driver": "ftg", "duration_s": duration, "boxes": {"source": "none"}}
    if seed is not None:
        spec["seed"] = seed
    return Q.QualiSession(Library(), spec, device="cpu")


def _drive(q):
    while not q.done:
        q.step()
    return np.stack([np.asarray(q.log["x"]), np.asarray(q.log["y"]), np.asarray(q.log["v"])])


def test_session_seed_same_result_and_varies(monkeypatch, tmp_path):
    """같은 씨앗으로 두 번 = 같은 결과(결과 파일에 씨앗·지문), 씨앗을 안 주면 세션마다 다른 씨앗 = 다른 결과.
    감싸기 층: 기본 차 + 기준선 = 드라이버 입력에 스캔 모형(세션 씨앗)"""
    from f1sim.server import quali as Q
    if not os.path.isfile(os.path.expanduser("~/f1sim_runs/pick_scan31b_u475/state_latest.pt")):
        pytest.skip("드라이버 저장 파일이 없음")
    monkeypatch.delenv(Q.SEED_ENV, raising=False)
    qa = _quali(monkeypatch, tmp_path, seed=123)
    try:
        eng = qa.engine
        assert not qa.car_check["differs"], qa.car_check["differs"]
        assert float(eng.sim.cfg.lidar.noise_std) == 0.0 and eng.sim.gen.initial_seed() == 123      # 시뮬 난수도 세션 씨앗
        assert qa.car_runtime["scan_model"] == {"kind": "scan_baseline"}
        assert isinstance(eng.env.external_drivers[0], CRT.ScanDriverProxy)
        xa = _drive(qa)
        res = qa.result()
        assert res["seed"] == 123 and res["spec"]["seed"] == 123 and len(res["car_fingerprint"]) == 12
        assert res["car_fingerprint"] == C.fingerprint(*C.compose(C.default_car_doc()))
        assert qa.session_message()["facts"]["car_runtime"]["seed"] == 123 and eng.env.external_drivers[0].calls > 50
    finally:
        qa.close()
    qb = _quali(monkeypatch, tmp_path, seed=123)
    try:
        xb = _drive(qb)
    finally:
        qb.close()
    assert np.array_equal(xa, xb), "같은 씨앗 = 같은 결과"
    qc = _quali(monkeypatch, tmp_path)                                 # 씨앗을 안 줌
    try:
        assert qc.seed != 123 and qc.result()["seed"] == qc.seed
        xc = _drive(qc)
    finally:
        qc.close()
    assert xc.shape == xa.shape and not np.array_equal(xa, xc), "다른 씨앗 = 다른 잡음 = 다른 결과"


def test_replay_carries_the_recorded_seed(tmp_path):
    """다시 보기: 기록의 세션 구성에 남은 씨앗(같은 구성 + 이 씨앗 = 같은 주행), 그 전 기록은 None"""
    from f1sim.server import protocol as P, wire
    from f1sim.server.replay import load_replay

    def rec(path, spec):
        msgs = [P.hello("tenth-sim", 40.0, "tcp"), P.msg(P.K_SESSION, gen=1, duration_s=10.0, boxes=[], spec=spec),
                P.msg(P.K_TRACK, gen=1, hoses=[], name="IFAC 2026")]
        for k in range(3):
            msgs.append(P.state_frame(gen=1, seq=k, t=0.025 * k, rt=1.0, status="running",
                                      cars=[{"x": float(k), "y": 0.0, "yaw": 0.0, "v": 1.0, "lap": 0, "lap_t": None}], scans=[]))
        with open(path, "wb") as f:
            for m in msgs:
                f.write(wire.frame(wire.packb(m)))
        return load_replay(str(path))
    assert rec(tmp_path / "a.tenthrec", {"course": "kr26-hall", "seed": 123456})["seed"] == 123456
    assert rec(tmp_path / "b.tenthrec", {"course": "kr26-hall"})["seed"] is None
