"""준비 단계 알림(11-30, sim-stage) 시험: 메시지 형식·차례(start -> end, 앞 단계가 끝난 뒤 다음), 진행 비율, 지난번 시간
(조합마다 저장 -> 다음 일의 expect·last_dt), 실패(failed, 그 단계의 end 없음), 옛 단계 이름 옮기기, 뒤 스레드 알림의 줄,
서버의 세션 준비·출발·다시 보기·코스 자동 생성·훈련 목록·내려받기 일, 미리 준비, 그래프 캡처의 gc 얼리기, 상자 배치 단계.
GPU 없이 돈다(세션 클래스는 가짜). 실행: python3 game/tools/tenth.py test
"""
import gc
import json
import os
import threading
import time
import types

import pytest

from f1sim.server import protocol as P
from f1sim.server import stages as ST
from f1sim.server import wire


def _hub(tmp_path=None):
    out = []
    hub = ST.Hub(lambda m, cid: out.append((m, cid)), store=str(tmp_path / "st.json") if tmp_path else None)
    return hub, out


def _stage_msgs(out):
    return [m for m, _ in out]


# ------------------------------------------------------------------ 일·단계
def test_job_order_and_fields(tmp_path):
    hub, out = _hub(tmp_path)
    job = hub.begin("session", key="k1", values={"코스": "IFAC 2026"}, gen=3)
    with job.active():
        ST.step("course")
        ST.step("course")                     # 같은 코드: 새 단계 아님
        ST.step("boxes")
        ST.value(ST.ROWS["boxes"], "3개")
        ST.progress(0.5, note="반")
    job.finish(ok=True)
    ms = _stage_msgs(out)
    assert [(m["code"], m["state"]) for m in ms] == [
        ("job", "start"), ("course", "start"), ("course", "end"), ("boxes", "start"), ("boxes", "progress"),
        ("boxes", "progress"), ("boxes", "end"), ("job", "end")]
    assert all(m["job"] == "session" and m["id"] == job.id and m["gen"] == 3 for m in ms)
    assert ms[0]["stage"] == "세션 준비" and ms[0]["expect"] == []
    assert ms[0]["values"] == {"코스": "IFAC 2026"}          # 일 시작에 아는 줄 값(아직 오지 않은 줄도 이름을 보이게)
    c = ms[1]
    assert c["stage"] == "코스 맵 불러오기" and c["row"] == "코스" and c["value"] == "IFAC 2026" and "last_dt" not in c
    assert ms[4]["value"] == "3개" and ms[5]["ratio"] == 0.5 and ms[5]["note"] == "반"
    assert ms[6]["ratio"] == 1.0 and ms[6]["dt"] >= 0.0
    end = ms[-1]
    assert end["ok"] is True and [r["code"] for r in end["timing"]] == ["course", "boxes"]
    assert all(set(r) == {"code", "stage", "row", "dt"} for r in end["timing"])
    ts = [m["t"] for m in ms]
    assert ts == sorted(ts)
    # 메시지는 msgpack으로 가고 프로토콜 종류는 stage
    m = P.msg(P.K_STAGE, **ms[1])
    assert wire.unpackb(wire.packb(m))["k"] == "stage"


def test_last_time_is_stored_per_key(tmp_path):
    hub, out = _hub(tmp_path)
    j = hub.begin("session", key="A")
    j.step("course"); time.sleep(0.02); j.step("sim"); j.finish()
    assert os.path.isfile(tmp_path / "st.json")
    # 같은 열쇠: 다른 Hub(서버를 다시 띄운 것)도 파일에서 읽어 expect·last_dt를 준다
    hub2, out2 = _hub(tmp_path)
    j2 = hub2.begin("session", key="A")
    j2.step("course")
    ms = _stage_msgs(out2)
    assert [r["code"] for r in ms[0]["expect"]] == ["course", "sim"] and ms[0]["expect_total"] > 0
    assert ms[1]["last_dt"] >= 0.02
    # 다른 열쇠: 기록 없음 -> 비움
    j3 = hub2.begin("session", key="B")
    j3.step("course")
    assert _stage_msgs(out2)[-2]["expect"] == [] and "last_dt" not in _stage_msgs(out2)[-1]
    # 실패한 일은 저장하지 않는다
    j4 = hub2.begin("session", key="C")
    j4.step("course")
    j4.finish(ok=False, error="x")
    assert hub2.expected("C") is None


def test_failure_reports_stage_without_end():
    hub, out = _hub()
    job = hub.begin("session")
    with pytest.raises(RuntimeError):
        with job.active():
            ST.step("course")
            ST.step("sim")
            raise RuntimeError("지도가 없음")
    ms = _stage_msgs(out)
    assert [(m["code"], m["state"]) for m in ms] == [("job", "start"), ("course", "start"), ("course", "end"),
                                                       ("sim", "start"), ("job", "end")]
    end = ms[-1]
    assert end["ok"] is False and end["error"] == "지도가 없음"
    assert end["failed"]["code"] == "sim" and end["failed"]["stage"] == "시뮬레이터 만들기" and end["failed"]["row"] == "시뮬"
    assert ST.current() is None                     # 일 밖으로 돌아옴


def test_outside_a_job_is_silent():
    ST.step("course"); ST.progress(0.3); ST.value(ST.ROWS["boxes"], "1개"); ST.legacy("env", "")
    assert ST.current() is None


def test_legacy_names_map_to_stages():
    hub, out = _hub()
    job = hub.begin("session")
    with job.active():
        ST.legacy("layout", "상자 배치")             # -> 코스 맵 불러오기(그 뒤 첫 일)
        ST.legacy("engine", "세션 만들기")           # -> 시뮬 코드 불러오기
        ST.legacy("checkpoint", "")
        ST.legacy("map", "real/x")
        ST.legacy("env", "")
        ST.legacy("geometry", "real/x")              # 실행기의 옛 콘솔 메시: 새 단계 아님
        ST.legacy("graph", "인자 기록")
        ST.legacy("graph", "물리")
        ST.legacy("graph", "물리 그래프 4개 캡처")   # 부분이 아닌 글: 비율 없이 진행
        ST.legacy("graph", "프롭 LiDAR 병합")
        ST.legacy("geometry", "코스 그리기")          # 세션 클래스의 것: 코스 기하 만들기
        ST.legacy("lut", "상대 차 조향표")
        ST.legacy("drivers", "드라이버")
        ST.legacy("모르는 단계", "")                  # 표에 없음: 앞 단계가 이어짐
    job.finish()
    starts = [m["code"] for m in _stage_msgs(out) if m["state"] == "start" and m["code"] != "job"]
    assert starts == ["course", "import", "driver_file", "sim_map", "sim", "graph", "geometry", "lut", "drivers"]
    g = [m for m in _stage_msgs(out) if m["code"] == "graph" and m["state"] in ("start", "progress")]
    assert g[0]["ratio"] == 0.0 and g[1]["ratio"] == pytest.approx(0.2) and "ratio" not in g[2]
    assert g[3]["ratio"] == pytest.approx(0.8)
    assert all(m["stage"] for m in _stage_msgs(out))


def test_compile_ratio():
    hub, out = _hub()
    job = hub.begin("session")
    with job.active():
        ST.legacy("compile", "1/8")
        ST.legacy("compile", "5/8")
    ms = [m for m in _stage_msgs(out) if m["code"] == "compile"]
    assert ms[0]["state"] == "start" and ms[0]["ratio"] == 0.0 and ms[1]["ratio"] == 0.5


def test_background_thread_is_queued_until_flush():
    hub, out = _hub()
    job = hub.begin("download")
    n0 = len(out)
    th = threading.Thread(target=lambda: (job.step("fetch"), job.progress(0.4)))
    th.start(); th.join()
    assert len(out) == n0                           # 뒤 스레드는 보내지 않고 쌓음
    assert hub.flush() == 2 and [m["state"] for m in _stage_msgs(out)[n0:]] == ["start", "progress"]


def test_every_code_has_a_korean_name():
    for code, name in ST.STAGES.items():
        assert name and not name.isascii(), code
    for code in ST.LEGACY.values():
        assert code in ST.STAGES
    for code in ST.ROWS:
        assert code in ST.STAGES


# ------------------------------------------------------------------ 서버의 일들
class _Tr:
    def __init__(self):
        self.msgs = []
        self.clients = []

    def send_reliable(self, b, cid=None):
        self.msgs.append(wire.unpackb(b))

    def send_state(self, b):
        self.msgs.append(wire.unpackb(b))

    def joined(self):
        return []

    def poll(self):
        return []

    def dropped(self):
        return 0


class _FakeEngine:
    boxes_on = False

    def snapshot(self):
        return {}

    def box_poses(self):
        return []


class _FakeSession:
    """세션 클래스 자리: 실제 세션 클래스처럼 옛 단계 이름과 단계 알림을 부른다."""
    fail_at = None

    def __init__(self, lib, spec, device, stage=None, courses=None):
        stage("layout", "상자 배치")
        ST.step("boxes")
        ST.value(ST.ROWS["boxes"], "없음")
        if self.fail_at == "boxes":
            raise ValueError("상자 배치가 틀림")
        stage("engine", "세션 만들기")
        stage("env", "")
        stage("graph", "인자 기록")
        stage("geometry", "코스 그리기")
        self.id = "fake-1"
        self.t = 0.0
        self.done = False
        self.engine = _FakeEngine()
        self.r = {"duration_s": 10.0, "remove_at_s": None}
        self.alive = []
        self.steps = 0

    def session_message(self):
        return {"facts": {}, "physics_check": {}}

    def track_message(self):
        return {"name": "x"}

    def plan_message(self, snap):
        return None

    def car_state(self, snap):
        return {}

    def scan_message(self, snap):
        return {}

    def t_left(self):
        return 10.0 - self.t

    def step(self):
        self.t += 0.025
        self.steps += 1
        return []

    def restart(self):
        self.t = 0.0

    def close(self):
        pass


@pytest.fixture
def srv(tmp_path, monkeypatch):
    from f1sim.server import server as S
    monkeypatch.setattr(S, "STAGE_TIMES", str(tmp_path / "stage_times.json"))
    s = S.RaceServer(_Tr(), "cpu", record=False)
    monkeypatch.setattr(s, "session_class", lambda spec: _FakeSession)
    return s


def _stages(tr, job=None):
    return [m for m in tr.msgs if m.get("k") == "stage" and (job is None or m["job"] == job)]


def test_server_session_job(srv):
    srv.start_session({"course": srv.lib.courses[0]["id"]}, False)
    ms = _stages(srv.tr, "session")
    codes = [m["code"] for m in ms if m["state"] == "start"]
    assert codes == ["job", "spec", "course", "boxes", "import", "sim", "graph", "geometry", "send"]
    assert ms[0]["gen"] == srv.gen and ms[0]["stage"] == "세션 준비"
    v0 = ms[0]["values"]                                        # 준비 화면 줄 값: 코스·드라이버·차·시뮬(실행 방식)
    assert v0["코스"] == srv.lib.courses[0]["name"] and v0["시뮬"] == "실차 · MAP" and v0.get("드라이버")   # (12-01 밤) 추종기까지(기본 MAP)
    assert ms[-1]["code"] == "job" and ms[-1]["state"] == "end" and ms[-1]["ok"] is True
    assert any(m.get("value") == "없음" for m in ms if m.get("row") == ST.ROWS["boxes"])
    assert any(m.get("value") == srv.lib.courses[0]["name"] for m in ms if m.get("row") == "코스")
    sess = [m for m in srv.tr.msgs if m.get("k") == "session"][-1]
    assert [r["code"] for r in sess["timing"]] == codes[1:-1]          # 보내기 앞까지
    # 메시지 차례: 단계(마지막 '보내기'의 start) -> session -> track -> 보내기 end -> 일 end
    ks = [(m["k"], m.get("code"), m.get("state")) for m in srv.tr.msgs if m.get("k") in ("stage", "session", "track")]
    i_s = ks.index(("session", None, None))
    assert ks[i_s - 1] == ("stage", "send", "start") and ks[-1] == ("stage", "job", "end")
    # 두 번째: 앞 세션 정리가 첫 단계. 열쇠가 첫 세션(first)과 달라 지난번 시간 없음, 세 번째는 있음
    srv.start_session({"course": srv.lib.courses[0]["id"]}, False)
    m2 = _stages(srv.tr, "session")
    starts2 = [m for m in m2 if m["state"] == "start" and m["id"] == m2[-1]["id"]]
    assert starts2[1]["code"] == "release" and starts2[0]["expect"] == []
    srv.start_session({"course": srv.lib.courses[0]["id"]}, False)
    m3 = _stages(srv.tr, "session")
    starts3 = [m for m in m3 if m["state"] == "start" and m["id"] == m3[-1]["id"]]
    assert starts3[0]["expect"] and all("last_dt" in m for m in starts3[1:])
    assert len({m["id"] for m in _stages(srv.tr, "session")}) == 3


def test_server_session_failure(srv):
    _FakeSession.fail_at = "boxes"
    try:
        srv.start_session({}, False)
    finally:
        _FakeSession.fail_at = None
    ms = _stages(srv.tr, "session")
    end = ms[-1]
    assert end["state"] == "end" and end["ok"] is False and end["failed"]["code"] == "boxes"
    assert "상자 배치가 틀림" in end["error"]
    assert [m for m in srv.tr.msgs if m.get("k") == "error"]
    assert srv.status == "idle"


def test_first_step_job(srv):
    srv.start_session({}, False)
    srv.run()
    srv.anchor = (time.perf_counter() - 0.1, 0.0)     # 0.1 s 늦음 -> 몇 주기 돈다
    srv.tick()
    ms = _stages(srv.tr, "start")
    assert [(m["code"], m["state"]) for m in ms] == [("job", "start"), ("first_step", "start"), ("first_step", "end"),
                                                       ("job", "end")]
    assert ms[1]["stage"] == "첫 제어 주기" and srv.sess.steps >= 2
    srv.tick()
    assert len(_stages(srv.tr, "start")) == 4             # 한 번만


def test_replay_job(srv, tmp_path, monkeypatch):
    monkeypatch.setattr(srv, "replay_message", lambda m: P.msg("replay", name="a.tenthrec", n=3))
    srv.handle(7, {"k": "req", "op": "replay", "v": P.SCHEMA_VERSION if hasattr(P, "SCHEMA_VERSION") else 1})
    ms = _stages(srv.tr, "replay")
    assert [(m["code"], m["state"]) for m in ms] == [
        ("job", "start"), ("read", "start"), ("read", "progress"), ("read", "end"), ("send", "start"), ("send", "end"),
        ("job", "end")]
    assert ms[2]["value"] == "a.tenthrec" and ms[2]["row"] == "기록"
    assert [m["k"] for m in srv.tr.msgs if m.get("k") in ("replay",)] == ["replay"]


def test_course_gen_job(srv, monkeypatch):
    from f1sim.server import course_gen as CG
    from f1sim.server import hoses as HS
    import numpy as np

    def fake_generate(params, seed):
        ST.step("generate", ratio=0.0)
        for k in range(1, 4):
            ST.progress(k / 4, note=f"{k}/4")
        ST.step("turn_check")
        return {"doc": {"hoses": []}, "centerline": np.zeros((4, 2)), "stats": {}, "params": {}, "tries": 4}
    monkeypatch.setattr(CG, "generate", fake_generate)
    monkeypatch.setattr(HS, "check", lambda doc, hint=None, full=False: {"ok": True})
    srv.m4.handle(5, {"op": "course_gen", "params": {}, "seed": 2})
    ms = _stages(srv.tr, "course_gen")
    assert [m["code"] for m in ms if m["state"] == "start"] == ["job", "generate", "turn_check", "check"]
    assert [m["ratio"] for m in ms if m["code"] == "generate" and m["state"] == "progress"] == [0.25, 0.5, 0.75]
    assert ms[-1]["ok"] is True and ms[-1]["tries"] == 4
    assert [m for m in srv.tr.msgs if m.get("k") == "course_gen"]


def test_course_gen_reports_tries():
    """실제 생성기: 시도마다 진행(비율 = 시도 / 최대 시도)과 '차가 돌 수 있는지 보기' 단계."""
    from f1sim.server import course_gen as CG
    hub, out = _hub()
    job = hub.begin("course_gen")
    with job.active():
        try:
            CG.generate({}, 3, max_tries=3)
        except ValueError:
            pass
    ms = _stage_msgs(out)
    gen = [m for m in ms if m["code"] == "generate"]
    assert gen[0]["state"] == "start" and all(0.0 <= m.get("ratio", 0.0) < 1.0 for m in gen if m["state"] != "end")


def test_training_list_and_download_stages(tmp_path):
    from f1sim.server.training import Training
    hub, out = _hub()
    tr = Training.__new__(Training)
    tr.srv = types.SimpleNamespace(stages=hub)
    tr._list_stage = []
    # 원격 둘을 기다리는 목록 읽기: 하나 끝(닿지 않음), 둘째 끝 -> 일 끝
    job = hub.begin("train_list")
    job.step("remote", note="ACE, X")
    tr._list_stage.append((job, {"ACE", "X"}))
    tr._list_done("ACE", "ssh: connect timed out")
    assert _stage_msgs(out)[-1]["code"] == "remote"
    tr._list_done("X", None)
    end = _stage_msgs(out)[-1]
    assert end["code"] == "job" and end["ok"] is True and end["unreachable"] == ["ACE"] and tr._list_stage == []
    # 내려받기: .part 크기 -> 비율과 MB
    part = tmp_path / "plan_u5.pt.part"
    part.write_bytes(b"x" * 2_500_000)
    dj = hub.begin("download", values={"파일": "p1 u5"})
    dj.step("fetch")
    alive = types.SimpleNamespace(is_alive=lambda: True)
    tr.jobs = [{"kind": "download", "stage_job": dj, "part": str(part), "bytes": 5_000_000, "shown": 0.0,
                "thread": alive}]
    tr._download_progress()
    m = _stage_msgs(out)[-1]
    assert m["state"] == "progress" and m["ratio"] == 0.5 and m["note"] == "2.5 / 5.0 MB" and m["value"] == "p1 u5"
    tr._download_progress()                               # 0.5 s 안: 다시 보내지 않음
    assert _stage_msgs(out)[-1] is m


# ------------------------------------------------------------------ 미리 준비·gc·상자 배치
def test_preloader_cpu_and_off(monkeypatch):
    from f1sim.server.preload import Preloader
    p = Preloader("cpu").start()
    assert p.wait(120) and p.done() and p.error == "" and "imports" in p.t
    monkeypatch.setenv("TENTH_PRELOAD", "0")
    q = Preloader("cuda").start()
    assert q.done() and "꺼짐" in q.error


def test_frozen_gc_wraps_capture():
    from f1sim.server.engine import _frozen_gc
    seen = {}

    def prepare(session, gen):
        seen["frozen"] = gc.get_freeze_count()
        return "ok"
    cuda = {"device": types.SimpleNamespace(type="cuda")}
    assert gc.get_freeze_count() == 0
    hub, out = _hub()
    job = hub.begin("session")
    with job.active():
        ST.step("drivers")
        assert _frozen_gc(prepare)(cuda, 1) == "ok"
    assert seen["frozen"] > 0 and gc.get_freeze_count() == 0
    assert _stage_msgs(out)[-1]["code"] == "graph"       # 첫 모음부터 캡처 단계
    seen.clear()
    assert _frozen_gc(prepare)({"device": types.SimpleNamespace(type="cpu")}, 1) == "ok"
    assert seen["frozen"] == 0                           # CPU: 얼리지 않음

    def boom(session, gen):
        raise RuntimeError("x")
    with pytest.raises(RuntimeError):
        _frozen_gc(boom)(cuda, 1)
    assert gc.get_freeze_count() == 0                    # 실패해도 녹임


def test_resolve_boxes_stage():
    from f1sim.server.quali import resolve_boxes
    hub, out = _hub()
    job = hub.begin("session")
    with job.active():
        r = resolve_boxes(None, {"id": "c", "layouts": {}}, {"source": "none"}, None)
    assert r["boxes"] == []
    ms = _stage_msgs(out)
    assert ms[1]["code"] == "boxes" and ms[-1]["value"] == "없음"
    assert resolve_boxes(None, {"id": "c", "layouts": {}}, {"source": "none"}, None)["name"] == "없음"   # 일 밖
