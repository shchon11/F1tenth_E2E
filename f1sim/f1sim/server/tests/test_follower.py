"""(12-01 밤) 실차 방식의 추종기: MAP이 기본(계획 추종은 닫힌 고리 벽 접촉이 MAP보다 많아 기본이 아님), 계획 추종
(`plan_follow.PlanFollower`)은 고를 수 있음. 목록·구성·이름표, 관측 지연 층(`obs_delay.FollowerDelay`: 계획의 시계를 관측 시각에서),
CPU 세션 한 번씩(기본 = MAP / 계획 추종)."""
import os

import pytest
import torch

from f1sim import plan_steps as PS
from f1sim.server import library as LIB

CK = os.path.expanduser("~/f1sim_runs/pick_scan31b_u475/state_latest.pt")


def test_catalog_lists_followers_map_default():
    cat = LIB.Library().catalog()
    f = cat["followers"]
    assert [x["id"] for x in f] == ["map", "track"]
    assert [x["name"] for x in f] == ["MAP (기본)", "계획 추종"]
    assert [x["default"] for x in f] == [True, False]
    real = next(e for e in cat["execs"] if e["id"] == "real")
    assert "계획 추종" in real["summary"] and "MAP" in real["summary"]


def test_spec_follower_default_choice_and_refusal():
    from f1sim.server import quali as Q
    from f1sim.server import engine as E
    lib = LIB.Library()
    base = {"course": "kr26-hall", "driver": "scan31b-u475", "boxes": {"source": "none"}}
    assert E.DEFAULT_FOLLOWER == "map" and E.FOLLOWERS == ("map", "track")
    assert Q.resolve_spec(lib, base)["follower"] == "map"
    assert Q.resolve_spec(lib, dict(base, follower="track"))["follower"] == "track"
    with pytest.raises(Q.SpecError):
        Q.resolve_spec(lib, dict(base, follower="pure_pursuit"))
    assert LIB.exec_label_of("real", "track") == "실차 · 계획 추종"
    assert LIB.exec_label_of("real", "map") == "실차 · MAP"
    assert LIB.exec_label_of("ideal", "track") == "궤적 그대로"


class _Runner:
    def __init__(self, n=1):
        from f1sim.plan_follow import PlanFollower
        self.follower = PlanFollower(n, "cpu", lut=None)
        self.follower_dr = True


def _plan_args(n, c):
    t = torch.arange(PS.N_STEP * PS.SUB + 1, dtype=torch.float32) * (PS.DT / PS.SUB)
    D = (c * t)[None].repeat(n, 1)
    z = torch.zeros(n, t.numel())
    return z, z, z, torch.full_like(z, 3.0), D


def test_follower_delay_hands_plans_on_with_their_clock():
    """지연 50 ms(제어 2주기): 첫 계획은 바로(시계 0), 다음 계획은 2주기 뒤에 시계 2에서. 판이 다시 시작하면 줄의 계획은 버림"""
    from f1sim.server import obs_delay as OD
    r = _Runner()
    fd = OD.FollowerDelay(r, OD.DelaySampler({"inference": (0.05, 0.05)}, 0.025))
    assert r.follower is fd
    inner = object.__getattribute__(fd, "_f")
    rows = torch.ones(1, dtype=torch.bool)
    meas = (torch.tensor([3.0]), torch.tensor([0.0]))
    r.follower.observe(*meas)
    r.follower.set_plan(rows, *_plan_args(1, 0.5), k0=0, origin=r.follower.pose())   # 첫 계획: 바로
    r.follower.command_dr()
    assert int(inner.k[0]) == 1 and float(inner.D[0, 4]) == pytest.approx(0.5 * 0.1)
    for _ in range(3):
        r.follower.observe(*meas); r.follower.command_dr()
    r.follower.observe(*meas)
    r.follower.set_plan(rows, *_plan_args(1, -0.5), k0=0, origin=r.follower.pose())  # 두 번째: 2주기 뒤
    r.follower.command_dr()
    assert float(inner.D[0, 4]) > 0 and int(inner.k[0]) == 5          # 아직 첫 계획(그 시계대로)
    r.follower.observe(*meas); r.follower.command_dr()
    assert float(inner.D[0, 4]) > 0
    r.follower.observe(*meas); r.follower.command_dr()                # 넘어감: 시계는 관측에서 2주기 = 2, 명령 뒤 3
    assert float(inner.D[0, 4]) < 0 and int(inner.k[0]) == 3
    st = fd.stats()
    assert st["kind"] == "plan_follower" and st["decisions"] == 2 and st["released"] == 2 and st["steps_mean"] == pytest.approx(2.0)
    r.follower.observe(*meas)
    r.follower.set_plan(rows, *_plan_args(1, 0.25), k0=0, origin=r.follower.pose())
    fd.reset_rows(torch.tensor([0]))                                    # 판이 다시 시작: 줄의 계획은 버림, 다음은 첫 계획
    assert fd.pending == []
    r.follower.observe(*meas)
    r.follower.set_plan(rows, *_plan_args(1, 0.75), k0=0, origin=r.follower.pose())
    r.follower.command_dr()
    assert float(inner.D[0, 4]) == pytest.approx(0.75 * 0.1) and int(inner.k[0]) == 1


def _session(tmp_path, monkeypatch, **spec):
    if not os.path.isfile(CK):
        pytest.skip("드라이버 저장 파일이 없음")
    from f1sim.server import quali as Q
    monkeypatch.setattr(Q, "RESULTS", str(tmp_path))
    return Q.QualiSession(LIB.Library(), dict({"course": "kr26-hall", "driver": "scan31b-u475", "duration_s": 6.0,
                                                 "remove_at_s": None, "boxes": {"source": "none"}}, **spec), device="cpu")


def test_cpu_session_plan_follower_when_chosen(tmp_path, monkeypatch):
    from f1sim.plan_follow import PlanFollower
    from f1sim.server import obs_delay as OD
    q = _session(tmp_path, monkeypatch, follower="track")
    eng = q.engine
    assert eng.exec_mode == "real" and eng.follower == "track" and eng.facts()["follower"] == "track"
    runner = eng.session["act_fn"]
    assert runner.mode == "track" and runner.follower_dr
    inner = object.__getattribute__(runner.follower, "_f") if isinstance(runner.follower, OD.FollowerDelay) else runner.follower
    assert isinstance(inner, PlanFollower) and inner.speed_lead == pytest.approx(0.24)
    assert inner.lut is eng.env.tracker.map.lut                       # MAP이 이 차에 쓰는 조향표
    if (q.car_rt or {}).get("obs_delay"):
        assert isinstance(q.delay, OD.FollowerDelay)                   # 관측 지연: 계획의 시계를 관측 시각에서
    assert q.labels()["exec_label"] == "실차 · 계획 추종" and q.labels()["follower"] == "track"
    dist, t_prev = 0.0, 0.0
    while not q.done:
        q.step()
        dist += abs(q.engine.last["v"]) * max(0.0, q.t - t_prev)
        t_prev = q.t
    assert dist > 4.0, dist                                           # 계획 추종기로 달림
    if isinstance(q.delay, OD.FollowerDelay):
        st = q.delay.stats()
        assert st["decisions"] > 30 and st["released"] >= st["decisions"] - 1
    q.close()


def test_cpu_session_real_default_is_map(tmp_path, monkeypatch):
    from f1sim.server import obs_delay as OD
    q = _session(tmp_path, monkeypatch, duration_s=3.0)
    eng = q.engine
    assert eng.follower == "map" and eng.facts()["follower"] == "map"
    runner = getattr(eng.session["act_fn"], "runner", eng.session["act_fn"])     # 관측 지연(MAP 쪽)이 감쌌으면 그 안
    assert runner.mode == "map" and runner.follower is None and not runner.follower_dr
    if (q.car_rt or {}).get("obs_delay"):
        assert isinstance(q.delay, OD.PlanDelay)
    assert q.labels()["exec_label"] == "실차 · MAP"
    x0 = (eng.last["x"], eng.last["y"])
    while not q.done:
        q.step()
    assert abs(eng.last["x"] - x0[0]) + abs(eng.last["y"] - x0[1]) > 1.0
    q.close()
