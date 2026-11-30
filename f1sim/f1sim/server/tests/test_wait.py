"""기다림 표시의 서버 쪽(12-01): 앱이 기다리는 자리에 까닭 + 다시를 그리려면 서버가 (1) 요청을 처리하다 난 오류에 그 요청의 op를
붙이고, (2) 허브가 느릴 때 '읽는 중'인 묶음을 처음부터 알리고(처음 읽는 허브 = '허브'), (3) 추이를 못 읽으면 그 실행의 추이 자리에
까닭을 보내야 한다. 가짜 허브(진짜 허브 + 읽기마다 늦춤·실패 주입)로 시험한다.
실행: python3 game/tools/tenth.py test
"""
import time

import pytest

from f1sim.server import library as LIB
from f1sim.server import training as TR
from test_hub import _drain, _hub, _serve
from test_m5 import _Srv, _cfg
from test_stage import _Tr


@pytest.fixture
def srv(tmp_path, monkeypatch):
    from f1sim.server import server as S
    monkeypatch.setattr(S, "STAGE_TIMES", str(tmp_path / "stage_times.json"))
    return S.RaceServer(_Tr(), "cpu", record=False)


def _errors(tr):
    return [m for m in tr.msgs if m.get("k") == "error"]


def test_request_errors_carry_op(srv):
    """요청을 처리하다 난 오류 = 그 요청의 op가 붙은 오류 한 줄(앱의 그 자리 기다림이 실패로). 명령(cmd)·요청 밖 오류는 op 없음."""
    srv.handle(1, {"k": "req", "v": 1, "op": "layouts", "course": "no-such-course"})
    e = _errors(srv.tr)[-1]
    assert e["op"] == "layouts" and e["note"]
    srv.handle(1, {"k": "req", "v": 1, "op": "preview", "course": "no-such-course"})
    e = _errors(srv.tr)[-1]
    assert e["op"] == "preview" and e["note"].startswith("미리 보기를 만들지 못했습니다")
    srv.handle(1, {"k": "req", "v": 1, "op": "replay", "path": "/nonexistent/x.tenthrec"})
    e = _errors(srv.tr)[-1]
    assert e["op"] == "replay" and "다시 보기를 열지 못했습니다" in e["note"]
    n = len(_errors(srv.tr))
    srv.error("요청 밖 오류")
    e = _errors(srv.tr)[-1]
    assert len(_errors(srv.tr)) == n + 1 and "op" not in e
    assert srv._op == ""                         # 요청이 끝나면 비움(뒤따르는 다른 오류에 붙지 않게)


def test_slow_hub_pending_first_then_list(tmp_path, monkeypatch):
    """허브가 느림(읽기마다 0.8 s): 첫 목록은 곧바로(이 PC) + pending '허브'(아직 읽은 묶음이 없음) -> 0.8 s 뒤 허브 묶음, pending 없음.
    추이를 허브에서 못 읽으면 그 실행의 train_trend에 error(앱이 그림 자리에 까닭 + 다시)."""
    h, root, rroot = _hub(tmp_path, monkeypatch)
    h.collect_once()
    hsrv, url = _serve(h)
    try:
        monkeypatch.setenv(TR.HUB_ENV, url)
        monkeypatch.setattr(TR.HubClient, "is_self", lambda self: False)
        monkeypatch.setattr(TR, "CACHE", str(tmp_path / "cache"))
        monkeypatch.setattr(LIB, "USER_ROOT", str(tmp_path / "user"))
        orig = TR.HubClient.get
        delay = {"/v1/sources": 0.8}

        def slow_get(self, path, timeout=TR.HUB_TIMEOUT_S, **q):
            if path == "/v1/trend":
                raise RuntimeError(f"허브에 닿지 않음({self.url}): 시험이 넣은 실패")
            time.sleep(delay.get(path, 0.0))
            return orig(self, path, timeout=timeout, **q)
        monkeypatch.setattr(TR.HubClient, "get", slow_get)
        app = _Srv()
        t = TR.Training(app, _cfg(tmp_path, str(tmp_path / "mine")))
        app.training = t
        t0 = time.time()
        t.handle(1, {"op": "train_list"})
        first = [x for x in app.sent if x.get("k") == "train_list"][0]
        assert time.time() - t0 < 0.5                                     # 이 PC 목록은 허브를 기다리지 않음
        assert first["pending"] == ["허브"]                               # 처음 읽는 허브: 이름부터(앱이 그 자리에 읽는 중)
        assert [s["id"] for s in first["sources"]] == ["local"]
        _drain(t)
        last = [x for x in app.sent if x.get("k") == "train_list"][-1]
        assert time.time() - t0 >= 0.8
        assert last["pending"] == [] and {"hubpc", "FAR"} <= {s["id"] for s in last["sources"]}
        # 두 번째 읽기(허브 묶음을 알고 있음): pending = 그 묶음 id들
        t.handle(1, {"op": "train_list", "force": True})
        again = [x for x in app.sent if x.get("k") == "train_list"][-1]
        assert set(again["pending"]) == {"hubpc", "FAR"}
        _drain(t)
        # 추이를 못 읽음 -> 그 실행의 train_trend에 error
        app.sent.clear()
        t.handle(1, {"op": "train_trend", "source": "FAR", "name": "r1a"})
        _drain(t)
        tr = [x for x in app.sent if x.get("k") == "train_trend"]
        assert tr and tr[-1]["source"] == "FAR" and tr[-1]["name"] == "r1a" and "허브에 닿지 않음" in tr[-1]["error"]
        assert "trend" not in tr[-1]                                      # 읽어 둔 그림을 지우지 않음
    finally:
        hsrv.shutdown()
