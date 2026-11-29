"""M7-A 본선(1대1) 서버 시험: 판정(책임·승자·경주 거리), 구성(상대·목표 바퀴·거절), 차가 다를 때, 세션 종류 고르기,
두 대 다시 보기·기록 요약·프로토콜, 그리고 CPU 세션 두 번(Follow-the-Gap끼리: 반대편 출발·자기 출발선 바퀴·상자 치움·
독립 검산 / 학습된 드라이버 + 기준선: 이상 실행이 정책 행에만, 상대 행은 외부 드라이버).
실행: python3 game/tools/tenth.py test
"""
import math
import os
import types

import numpy as np
import pytest

from f1sim.server import library as LIB
from f1sim.server import protocol as P
from f1sim.server import race_rules as RR

CK = os.path.expanduser("~/f1sim_runs/pick_scan31b_u475/state_latest.pt")


# ------------------------------------------------------------------ 판정
def test_fault_rule_matches_env():
    """학습 환경 `car_contact_charge`: 상대가 0.6 m보다 앞이면 뒤차(나), 0.6 m보다 뒤면 상대, 그 안은 둘 다."""
    assert RR.at_fault(2.0) == [0]              # B가 2 m 앞: 내 차(뒤차) 책임
    assert RR.at_fault(-2.0) == [1]             # B가 2 m 뒤: 상대 책임
    assert RR.at_fault(0.3) == [0, 1]           # 나란히
    assert RR.at_fault(-0.59) == [0, 1]
    assert RR.fault_label([0, 1]) == "나란히" and RR.fault_label([1]) == "상대" and RR.fault_label([0]) == "내 차"
    L = 46.4
    assert RR.wrap_gap(46.0 - 0.5, L) == pytest.approx(-0.9, abs=1e-9)    # 바퀴 이음매를 넘는 간격은 짧은 쪽
    assert RR.wrap_gap(23.0, L) == pytest.approx(23.0)


def test_decide_rules():
    # 목표 바퀴를 먼저 채운 차
    v = RR.decide([5, 4], [230.0, 200.0], [44.5, None], 5)
    assert v["winner"] == 0 and v["reason"] == "laps"
    # 같은 주기에 둘 다: 보간한 통과 시각, 1 ms 안이면 무승부
    assert RR.decide([3, 3], [0, 0], [29.807, 29.812], 3)["winner"] == 0
    assert RR.decide([3, 3], [0, 0], [29.8150, 29.8120], 3)["winner"] == 1
    assert RR.decide([3, 3], [0, 0], [29.8120, 29.8124], 3)["winner"] is None
    # 시간 끝: 바퀴 많은 차, 같으면 경주 거리, 0.5 m 안이면 무승부
    assert RR.decide([4, 3], [190.0, 199.0], [None, None], 10)["winner"] == 0
    v = RR.decide([4, 4], [190.0, 192.0], [None, None], 10)
    assert v["winner"] == 1 and v["basis"] == "distance" and v["margin"] == pytest.approx(2.0)
    v = RR.decide([4, 4], [190.0, 190.3], [None, None], 10, tie_m=0.5)
    assert v["winner"] is None and v["reason"] == "tie"
    assert RR.margin_text({"winner": 0, "margin": 0.005, "unit": "s"}, [0, 0]) == "0.005 초"
    assert RR.margin_text({"winner": 0, "margin": None, "unit": "s"}, [180.0, 158.0]) == "22.0 m"
    assert RR.margin_text({"winner": 1, "margin": 2.0, "unit": "laps"}, [0, 0]) == "2바퀴"


def test_race_distance_unwraps_laps():
    L = 10.0
    d = RR.RaceDistance(L, s_line=2.0, s0=1.0)          # 선 1 m 뒤에서 출발
    assert d.d == pytest.approx(-1.0)
    for s in np.arange(1.0, 1.0 + 25.0, 0.3):           # 2.5바퀴 앞으로(이음매를 두 번 넘음)
        d.update(s % L)
    assert d.d == pytest.approx(-1.0 + 24.9, abs=1e-6)


# ------------------------------------------------------------------ 구성
def test_resolve_race_spec_defaults_and_refusals():
    from f1sim.server.race import resolve_race_spec
    from f1sim.server.quali import SpecError, resolve_spec
    lib = LIB.Library()
    r = resolve_race_spec(lib, {"course": "kr26-hall", "driver": "ftg", "rules": "kr-event-h2h"})
    assert r["driver_b"]["id"] == "ftg" and r["car_b"]["id"] == r["car"]["id"]       # 상대 기본 = 내 드라이버·내 차
    assert r["laps"] == 10 and r["tie_m"] == 0.5                                       # 규칙 파일 win
    assert r["exec"] == "real" and r["plan_limits"] == "car"                           # 학습된 드라이버 없음
    r = resolve_race_spec(lib, {"course": "kr26-hall", "driver": "scan31b-u475", "driver_b": "ftg", "laps": 3,
                                "rules": "kr-event-h2h", "exec": "ideal"})
    assert r["laps"] == 3 and r["exec"] == "ideal" and r["plan_limits"] == "trained"
    # (M7-X) 서로 다른 학습된 드라이버 둘: 행마다 자기 실행기로 달림(거절은 env 계약이 다를 때만 -> test_m7x)
    if os.path.isfile(os.path.expanduser("~/f1sim_runs/pick_hs43b_u900/state_latest.pt")) and os.path.isfile(CK):
        r = resolve_race_spec(lib, {"course": "kr26-hall", "driver": "scan31b-u475", "driver_b": "hs43b-u900",
                                    "rules": "kr-event-h2h"})
        assert r["driver_b"]["id"] == "hs43b-u900" and r["plan_limits"] == "trained"
    with pytest.raises(SpecError):                       # 본선 세션에 예선 규칙
        resolve_race_spec(lib, {"course": "kr26-hall", "driver": "ftg", "rules": "kr-event-quali"})
    with pytest.raises(SpecError):                       # 예선 세션에 본선 규칙
        resolve_spec(lib, {"course": "kr26-hall", "driver": "ftg", "rules": "kr-event-h2h"})
    with pytest.raises(SpecError):
        resolve_race_spec(lib, {"course": "kr26-hall", "driver": "ftg", "rules": "kr-event-h2h", "laps": 0})


def test_car_row_overrides():
    from f1sim.server.race import car_row_overrides
    from f1sim.server.quali import SpecError
    a = {"vehicle": {"m": 3.5, "length": 0.58}, "lidar": {"n_beams": 1081}}
    assert car_row_overrides(a, a, {"m", "length", "n_beams"}) == {}
    b = {"vehicle": {"m": 4.0, "length": 0.58}, "lidar": {"n_beams": 1081}}
    assert car_row_overrides(a, b, {"m", "length", "n_beams"}) == {"m": 4.0}        # 차마다 따로: 행 1에
    with pytest.raises(SpecError):                                                    # LiDAR 빔 수는 시뮬 한 벌에 하나
        car_row_overrides(a, {"vehicle": {"m": 3.5, "length": 0.58}, "lidar": {"n_beams": 3200}}, {"m", "n_beams"})
    with pytest.raises(SpecError):                                                    # 차체 크기도
        car_row_overrides(a, {"vehicle": {"m": 3.5, "length": 0.62}, "lidar": {"n_beams": 1081}}, {"m", "length"})


def test_server_picks_session_kind():
    from f1sim.server.server import RaceServer
    from f1sim.server.quali import QualiSession
    from f1sim.server.race import RaceSession
    fake = types.SimpleNamespace(lib=LIB.Library())
    assert RaceServer.session_class(fake, {"rules": "kr-event-h2h"}) is RaceSession
    assert RaceServer.session_class(fake, {"rules": "kr-event-quali"}) is QualiSession
    assert RaceServer.session_class(fake, {}) is QualiSession                      # 기본 규칙 = 예선


def test_install_slot_driver_mirrors_ego_path():
    """슬롯 1에 외부 드라이버: `F1VecEnv.set_ego_driver`(슬롯 0)와 같은 표들이 슬롯 1의 행으로."""
    import torch
    from f1sim.server.race import install_slot_driver
    env = types.SimpleNamespace(slot=torch.tensor([0, 1]), external_slot_rows={}, external_drivers={},
                                external_driven=torch.zeros(2, dtype=torch.bool), ext_mask=torch.tensor([False, True]),
                                _ext_ids={1}, _all_external=False)
    drv = types.SimpleNamespace(rows=None)
    install_slot_driver(env, 1, drv)
    assert env.external_slot_rows[1].tolist() == [1] and env.external_drivers[1] is drv
    assert env.external_driven.tolist() == [False, True] and not env._all_external
    assert env.ext_mask.tolist() == [False, False] and env._ext_ids == set() and drv.rows.tolist() == [1]


# ------------------------------------------------------------------ 다시 보기·기록·프로토콜
def test_replay_two_cars(tmp_path):
    from f1sim.server import wire
    from f1sim.server.replay import load_replay
    path = tmp_path / "r.tenthrec"
    msgs = [P.hello("tenth-sim", 40.0, "tcp"),
            P.msg(P.K_SESSION, gen=1, duration_s=10.0, boxes=[], format="head_to_head", laps_target=3),
            P.msg(P.K_TRACK, gen=1, hoses=[], name="IFAC 2026")]
    for k in range(4):
        a = {"x": float(k), "y": 0.0, "yaw": 0.0, "v": 1.0, "lap": 0, "lap_t": None, "d": 0.1 * k, "gap_m": 0.5,
             "last_lap": None}
        b = {"x": 10.0 + k, "y": 1.0, "yaw": 3.1, "v": 2.0, "lap": 1, "lap_t": 0.2, "d": 0.05 * k, "gap_m": -0.5,
             "last_lap": 9.3, "best_lap": 9.3}
        msgs.append(P.state_frame(gen=1, seq=k, t=0.025 * k, rt=1.0, status="running", cars=[a, b], scans=[]))
    with open(path, "wb") as f:
        for m in msgs:
            f.write(wire.frame(wire.packb(m)))
    r = load_replay(str(path))
    assert r["cars"] == 2 and r["n"] == 4
    assert list(r["frames"]["x_b"]) == [10, 11, 12, 13] and float(r["frames"]["last_lap_b"][0]) == pytest.approx(9.3)
    assert float(r["frames"]["gap_m"][0]) == pytest.approx(0.5)
    assert r["session"]["laps_target"] == 3


def test_records_summary_race():
    from f1sim.server import records as R
    doc = {"schema": "tenth.result/1", "id": "20261130-010000-h2h-a-b", "format": "head_to_head", "winner": 1,
           "laps_target": 5, "labels": {"course": "IFAC 2026", "driver": "scan31b u475", "driver_b": "HYU_WS 5398fba"},
           "spec": {"course": "kr26-hall", "driver": "scan31b-u475"}, "score": {"best_lap": 7.5, "best_clean_streak": 2},
           "n_laps": 5}
    s = R.summary(doc, "/x/20261130-010000-h2h-a-b.json", "/nonexistent")
    assert s["format"] == "head_to_head" and s["winner"] == 1 and s["driver_b"] == "HYU_WS 5398fba"
    assert s["laps_target"] == 5 and s["best_lap"] == 7.5


def test_protocol_focus_command():
    from f1sim.server import SCHEMA_VERSION
    assert "focus" in P.OPS
    assert P.check_client({"k": "cmd", "v": SCHEMA_VERSION, "op": "focus", "car": 1, "seq": 3}) is None


# ------------------------------------------------------------------ CPU 세션(본선)
def _need_ck():
    if not os.path.isfile(CK):
        pytest.skip("드라이버 저장 파일이 없음")


def test_cpu_race_ftg_vs_ftg(tmp_path, monkeypatch):
    """Follow-the-Gap끼리: 반 바퀴 떨어진 두 출발선, 각자 자기 선으로 센 바퀴, 상자 치움, 목표 1바퀴 = 먼저 채운 차가 이김,
    결과·기록에 두 차, 독립 검산(차마다 자기 계시선의 거리 장)이 서버와 같음."""
    _need_ck()
    from f1sim.server import race as RA
    from f1sim.server import verify as V
    monkeypatch.setattr(RA, "RESULTS", str(tmp_path))
    s = RA.RaceSession(LIB.Library(), {"course": "kr26-hall", "driver": "ftg", "driver_b": "ftg", "rules": "kr-event-h2h",
                                       "laps": 1, "duration_s": 30.0, "remove_at_s": 5.0,
                                       "boxes": {"source": "saved", "index": 2, "count": 3}}, device="cpu")
    eng = s.engine
    assert eng.cars == 2 and int(eng.env.M) == 2 and int(eng.env.B) == 2
    d_line = (eng.line_s[1] - eng.line_s[0]) % eng.L
    assert abs(d_line - 0.5 * eng.L) < 5.5                       # 반 바퀴(곧은 자리로 옮긴 만큼만 다름)
    r0, r1 = eng.last_rows
    assert math.hypot(r0["x"] - r1["x"], r0["y"] - r1["y"]) > 3.0  # 출발 자리가 겹치지 않음
    assert s.cars[0].d == pytest.approx(-1.0, abs=0.05) and s.cars[1].d == pytest.approx(-1.0, abs=0.05)
    assert 1 in s.ext_drivers and eng.session["policy_idle"]        # 둘 다 외부 드라이버: 정책은 돌지 않음
    # (M7-C) 차의 실측 스캔 모형: 외부 드라이버는 슬롯마다 자기 감싸개(행 0 = 내 차 자리, 행 1 = 상대 슬롯)
    from f1sim.server import car_runtime as CRT
    for r in (0, 1):
        if s.car_rts[r].get("scan_model"):
            assert isinstance(eng.env.external_drivers[r], CRT.ScanDriverProxy), r
            assert s.car_runtime[r]["scan_model"]["kind"] == "scan_baseline"
    assert s.ext_drivers[1] is eng.env.external_drivers[1]
    seen = {"timing_start": set(), "removed": False}
    while not s.done:
        for ev in s.step():
            if ev["type"] == "timing_start":
                seen["timing_start"].add(ev["car"])
            seen["removed"] |= ev["type"] == "boxes_removed"
    assert seen["timing_start"] == {0, 1} and seen["removed"]
    assert s.verdict["reason"] in ("laps", "tie")
    res = s.result()
    assert res["format"] == "head_to_head" and len(res["cars"]) == 2 and res["laps_target"] == 1
    assert max(c["laps_done"] for c in res["cars"]) == 1 and res["winner"] in (0, 1, None)
    assert len(res["track_xy"]["x_b"]) == len(res["track_xy"]["x"]) > 10
    st = s.car_states(eng.snapshot())
    assert len(st) == 2 and all(math.isfinite(c[k]) for c in st for k in ("wf", "wr", "d", "gap_m"))
    assert st[0]["gap_m"] == pytest.approx(-st[1]["gap_m"])
    paths = s.save(res)
    cmp_ = V.compare(paths["json"])
    assert cmp_["agree"], cmp_
    s.close()


def test_cpu_race_learned_vs_baseline_ideal_rows():
    """학습된 드라이버(내 차, 이상 실행) + Follow-the-Gap(상대): 상대 행은 외부 드라이버가 몰고, 이상 실행은 정책 행에만."""
    _need_ck()
    from f1sim.server import race as RA
    s = RA.RaceSession(LIB.Library(), {"course": "kr26-hall", "driver": "scan31b-u475", "driver_b": "ftg",
                                       "rules": "kr-event-h2h", "exec": "ideal", "laps": 2, "duration_s": 3.0,
                                       "boxes": {"source": "none"}}, device="cpu")
    env = s.engine.env
    assert env.ideal_cmd is not None and env._ideal_mask().tolist() == [True, False]
    assert env.external_driven.tolist() == [False, True] and not s.engine.session["policy_idle"]
    x0 = [(r["x"], r["y"]) for r in s.engine.last_rows]
    while not s.done:
        s.step()
    moved = [math.hypot(r["x"] - p[0], r["y"] - p[1]) for r, p in zip(s.engine.last_rows, x0)]
    assert min(moved) > 1.0, moved                                # 두 차 모두 자기 드라이버로 달림
    assert s.verdict["ended_by"] == "time"
    s.close()
