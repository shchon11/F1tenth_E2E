"""훈련 허브 시험(12-01): 허브가 이 PC 실행 폴더와 원격(여기서는 이 PC의 bash로 도는 ssh 길)을 모아 읽기 전용 HTTP로 내보내고,
앱 서버(training.Training)가 설정 한 줄(TENTH_TRAINING_HUB)로 그것을 읽는지 -- 다른 PC(허브가 남), 허브 PC(이 PC 묶음은 직접,
같은 값), 허브가 닿지 않을 때(마지막 값 + 읽은 시각).
실행: python3 game/tools/tenth.py test
"""
import json
import os
import threading
import time
import urllib.error
import urllib.request

import pytest

from f1sim.server import hub as HUB
from f1sim.server import library as LIB
from f1sim.server import training as TR
from test_m5 import _Srv, _cfg, _fake_runs, _write_fleet


RULES_HEAD = ("update\tsessions\tfull_autonomy_pct\tq1_pass_pct\tq1_time_med_s\tq2_pass_pct\tq2_time_med_s\t"
              "q2_box_contacts_per_session\tq3_best_lap_med_s\tq3_best_lap_min_s\tstages_3/2/1/0_pct\tunfinished\n")


def _rules(d, rows):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "rules.tsv"), "w") as f:
        f.write(RULES_HEAD)
        for u, box in rows:
            f.write(f"{u}\t128\t93 [87-98]\t100\t23.4\t84\t24.5\t{box}\t7.78 [7.73-7.83]\t7.23\t84/0/16/0\t0\n")


def _hub(tmp_path, monkeypatch, period=30.0):
    """허브 하나: 이 PC 실행 폴더(runs) + 원격 FAR(remote_runs, hops 없음 = 이 PC의 bash로 train_scan을 표준 입력으로)."""
    root, rroot = str(tmp_path / "runs"), str(tmp_path / "remote_runs")
    _fake_runs(root, "h1")
    _fake_runs(rroot, "r1a", cks=(50, 100), upd=110)
    open(os.path.join(rroot, "r1a", "plan_u100.pt"), "wb").write(b"C" * 3_000_000)       # 받기 진행을 볼 만한 크기
    cfg = TR.load_config(_cfg(tmp_path, root, [{"name": "FAR", "hops": [], "runs": rroot, "python": "python3"}]), pc="")
    h = HUB.Hub(cfg=cfg, hub_cfg={"name": "hubpc", "period_s": period}, cache=str(tmp_path / "hubcache"))
    return h, root, rroot


def _serve(h):
    srv = HUB.serve(h, "127.0.0.1", 0, check_bind=False)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read().decode())


def _drain(t, until=None, n=400):
    for _ in range(n):
        t.tick()
        if not t.jobs and (until is None or until()):
            break
        time.sleep(0.05)
    t.tick()


def test_hub_collects_serves_read_only(tmp_path, monkeypatch):
    """모으기: 이 PC + 원격, 목록은 목록 값만(구성·질문·분당 바퀴 없음), 자세히는 그래프·채점 표 전체. 응답마다 주기·모은 시각.
    새 실행과 새 채점 파일(대회 차 규칙 시험 rq_<실행>_comp_car...)은 설정을 고치지 않아도 다음 주기에 보인다. GET만."""
    h, root, rroot = _hub(tmp_path, monkeypatch)
    h.collect_once()
    srv, url = _serve(h)
    try:
        d = _get(url + "/v1/sources")
        assert d["hub"]["period_s"] == 30.0 and d["hub"]["collected_at"] and d["hub"]["name"] == "hubpc"
        by = {s["id"]: s for s in d["sources"]}
        assert by["hubpc"]["kind"] == "host" and by["FAR"]["kind"] == "remote" and by["FAR"]["reachable"] is True
        r = by["FAR"]["runs"][0]
        assert r["name"] == "r1a" and r["checkpoints"] == [50, 100] and r["update"] == 110
        assert not ({"question", "laps_per_min_5", "speed_5", "sec_per_update", "gpu", "lpm_trend", "series"} & set(r))
        assert "recipe" in r                          # (12-01) 새 훈련의 구성 기본값(가장 최근에 쓴 구성)
        run = _get(url + "/v1/run?source=FAR&name=r1a")
        assert run["hub"]["collected_at"] and run["run"]["question"].startswith("질문:")
        assert run["run"]["series"]["update"][:2] == [1, 2] and [c["update"] for c in run["run"]["checkpoint_files"]] == [50, 100]
        # 새 실행 + 대회 차 규칙 시험 표: 다음 주기에(이름을 설정에 넣지 않음)
        _fake_runs(rroot, "r2b")
        _rules(os.path.join(rroot, "rq_r1a_comp_car_map08x23"), [(100, 1.25)])
        _rules(os.path.join(rroot, "rq_r1a"), [(50, 3.5)])
        h.collect_once()
        by = {s["id"]: s for s in _get(url + "/v1/sources")["sources"]}
        names = sorted(x["name"] for x in by["FAR"]["runs"])
        assert names == ["r1a", "r2b"]
        rr = {(x["car"], x["update"]): x["q2_box_contacts"] for x in next(x for x in by["FAR"]["runs"] if x["name"] == "r1a")["rules_rows"]}
        assert rr == {("comp_car_map08x23", 100.0): 1.25, ("", 50.0): 3.5}
        # 대회 차 재접촉 판(<실행>.rehit_<프로필>/<u>.json) -> 열쇠 "<프로필>:<u>"
        os.makedirs(os.path.join(rroot, "r1a.rehit_comp_car_map08x23"))
        json.dump({"rate": 0.1, "pairs": 300, "sessions": 1024}, open(os.path.join(rroot, "r1a.rehit_comp_car_map08x23", "100.json"), "w"))
        h.collect_once()
        r1a = next(x for x in _get(url + "/v1/sources")["sources"] if x["id"] == "FAR")["runs"]
        assert next(x for x in r1a if x["name"] == "r1a")["rehit"]["comp_car_map08x23:100"]["rate"] == 0.1
        assert _get(url + "/v1/run?source=FAR&name=r2b")["run"]["name"] == "r2b"
        # 읽기 전용: 바꾸는 요청은 405, 모르는 주소·실행은 404
        for method in ("POST", "PUT", "DELETE"):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(urllib.request.Request(url + "/v1/sources", method=method, data=b"{}"), timeout=5)
            assert e.value.code == 405
        for bad in ("/v1/stop?source=hubpc&name=h1", "/v1/run?source=FAR&name=../../etc", "/v1/run?source=NOPE&name=x"):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(url + bad, timeout=5)
            assert e.value.code == 404
        # 다시 띄운 허브: 디스크에서 바로 보냄(모으기 전에도)
        h2 = HUB.Hub(cfg=h.cfg, hub_cfg={"name": "hubpc"}, cache=h.cache)
        assert sorted(x["name"] for x in h2.sources_doc()["sources"][1]["runs"]) == ["r1a", "r2b"]
        assert h2.run_doc("FAR", "r1a")["run"]["series"]["update"][:1] == [1]
    finally:
        srv.shutdown()


def test_hub_binds_tailscale_only():
    assert HUB.is_tailscale("100.64.1.2") and HUB.is_tailscale("fd7a:115c:a1e0::1")
    for bad in ("0.0.0.0", "127.0.0.1", "192.168.0.5", "10.0.0.2", "", "::"):
        assert not HUB.is_tailscale(bad)
        with pytest.raises(SystemExit):
            HUB.serve(HUB.Hub(cfg={"local": [], "remote": []}, hub_cfg={"name": "x"}, cache="/nonexistent/hub"), bad, 0)


def test_app_reads_hub_from_another_pc(tmp_path, monkeypatch):
    """다른 PC의 앱 서버: ssh 설정 없이 허브 주소 한 줄로 허브 PC의 실행과 원격 FAR을 본다(멈춤은 이 PC 묶음에만). 실행 자세히,
    체크포인트를 허브에서 받아 드라이버로 등록(받는 동안 .part 크기 = 진행), 학습 차 장면도 허브를 거쳐."""
    h, root, rroot = _hub(tmp_path, monkeypatch)
    _write_fleet(os.path.join(root, "h1"))
    h.collect_once()
    srv, url = _serve(h)
    try:
        monkeypatch.setenv(TR.HUB_ENV, url)
        monkeypatch.setattr(TR.HubClient, "is_self", lambda self: False)           # 허브가 다른 PC
        monkeypatch.setattr(TR, "CACHE", str(tmp_path / "cache"))
        monkeypatch.setattr(TR, "DOWNLOADS", str(tmp_path / "dl"))
        monkeypatch.setattr(LIB, "USER_ROOT", str(tmp_path / "user"))
        app = _Srv()
        mine = str(tmp_path / "mine")                                              # 이 PC에는 실행 폴더가 없음
        t = TR.Training(app, _cfg(tmp_path, mine, [{"name": "FAR", "hops": ["nobody@192.0.2.1"], "runs": "/x", "python": "false"}]))
        app.training = t
        t.handle(1, {"op": "train_list"})
        _drain(t)
        m = [x for x in app.sent if x.get("k") == "train_list"][-1]
        assert [s["id"] for s in m["sources"]] == ["local", "hubpc", "FAR"]          # ssh 원격은 읽지 않음(허브가 대신)
        by = {s["id"]: s for s in m["sources"]}
        assert by["hubpc"]["via"] == "hub" and by["hubpc"]["kind"] == "remote" and by["FAR"]["reachable"] is True
        assert by["FAR"]["runs"][0]["name"] == "r1a" and by["FAR"]["runs"][0]["courses"] == ["kr26-hall"]
        assert m["hub"]["period_s"] == 30.0 and m["hub"]["collected_at"] and m["hub"]["url"] == url
        # 실행 자세히
        t.handle(1, {"op": "train_run", "source": "FAR", "name": "r1a"})
        _drain(t)
        run = [x for x in app.sent if x.get("k") == "train_run"][-1]
        assert run["run"]["series"]["update"][:2] == [1, 2] and run["run"]["question"].startswith("질문:")
        # 체크포인트를 허브에서 받아 등록(원격 FAR = 허브가 ssh 길로 받아 두며 흘려보냄)
        seen_part = []
        orig = TR.Training._download_progress

        def spy(self):
            seen_part.extend(j.get("part") for j in self.jobs if j["kind"] == "download")
            return orig(self)
        monkeypatch.setattr(TR.Training, "_download_progress", spy)
        t.handle(1, {"op": "train_register", "source": "FAR", "name": "r1a", "update": 100})
        _drain(t, until=lambda: any(x.get("k") == "train_registered" for x in app.sent))
        reg = [x for x in app.sent if x.get("k") == "train_registered"]
        assert reg and reg[-1]["driver"] == "r1a-u100"
        dest = os.path.join(str(tmp_path / "dl"), "FAR", "r1a", "plan_u100.pt")
        assert os.path.getsize(dest) == 3_000_000 and seen_part and seen_part[0] == dest + ".part"
        d = LIB.Library().get("driver", "r1a-u100")
        assert d["checkpoint"]["source"] == "FAR" and d["checkpoint"]["path"] == dest
        # 받아 둔 지점이 목록에(허브가 닿지 않아도 달려 볼 수 있음)
        t.handle(1, {"op": "train_list", "force": True})
        _drain(t)
        m = [x for x in app.sent if x.get("k") == "train_list"][-1]
        assert {s["id"]: s for s in m["sources"]}["FAR"]["runs"][0]["downloaded"] == [100]
        # 학습 차 장면: 허브 PC의 실행을 허브를 거쳐(허브가 want를 고쳐 씀)
        app.sent.clear()
        t.handle(1, {"op": "train_watch", "source": "hubpc", "name": "h1", "rep": 2})
        got = None
        for _ in range(200):
            t.tick()
            got = next((x for x in app.sent if x.get("k") == "train_fleet"), None)
            if got:
                break
            time.sleep(0.05)
        assert got is not None and got["n"] == 4 and got["rep"]["i"] == 2
        assert json.load(open(os.path.join(root, "h1", "live_fleet.want")))["rep"] == 2
        t.handle(1, {"op": "train_unwatch"})
        # 멈춤은 이 PC 묶음만(허브 묶음은 거절)
        with pytest.raises(LIB.LibraryError):
            t.handle(1, {"op": "train_stop", "source": "hubpc", "name": "h1"})
    finally:
        srv.shutdown()


def test_app_on_hub_pc_same_as_direct(tmp_path, monkeypatch):
    """허브 PC의 앱 서버: 허브의 host 묶음은 빼고 이 PC 묶음(직접 읽기)을 쓴다 -- 실행 값이 허브가 보내는 것과 같다."""
    h, root, rroot = _hub(tmp_path, monkeypatch)
    h.collect_once()
    srv, url = _serve(h)
    try:
        monkeypatch.setenv(TR.HUB_ENV, url)                                        # 127.0.0.1 = 이 PC
        monkeypatch.setattr(TR, "CACHE", str(tmp_path / "cache"))
        app = _Srv()
        t = TR.Training(app, _cfg(tmp_path, root, [{"name": "FAR", "hops": [], "runs": rroot, "python": "python3"}]))
        assert t.hub.is_self()
        t.handle(1, {"op": "train_list"})
        _drain(t)
        m = [x for x in app.sent if x.get("k") == "train_list"][-1]
        assert [s["id"] for s in m["sources"]] == ["local", "FAR"]
        direct = {k: v for k, v in m["sources"][0]["runs"][0].items() if k in TR.LIST_KEYS}
        via = HUB.Hub.sources_doc(h)["sources"][0]["runs"][0]
        assert direct.pop("eta_s", None) == via.pop("eta_s", None) and direct == via
    finally:
        srv.shutdown()


def test_app_hub_down_keeps_last(tmp_path, monkeypatch):
    """허브가 닿지 않으면: 허브 묶음 모두 닿지 않음, 마지막으로 읽은 실행 그대로(앱이 흐리게), 읽은 시각 그대로. 다시 띄운
    앱 서버도 디스크의 마지막 값으로."""
    h, root, rroot = _hub(tmp_path, monkeypatch)
    h.collect_once()
    srv, url = _serve(h)
    monkeypatch.setenv(TR.HUB_ENV, url)
    monkeypatch.setattr(TR.HubClient, "is_self", lambda self: False)
    monkeypatch.setattr(TR, "CACHE", str(tmp_path / "cache"))
    app = _Srv()
    t = TR.Training(app, _cfg(tmp_path, str(tmp_path / "mine")))
    t.handle(1, {"op": "train_list"})
    _drain(t)
    ok = {s["id"]: s for s in [x for x in app.sent if x.get("k") == "train_list"][-1]["sources"]}
    read_at = ok["FAR"]["read_at"]
    srv.shutdown()
    srv.server_close()                                                             # 허브가 꺼짐
    t.handle(1, {"op": "train_list", "force": True})
    _drain(t)
    m = [x for x in app.sent if x.get("k") == "train_list"][-1]
    by = {s["id"]: s for s in m["sources"]}
    assert by["FAR"]["reachable"] is False and by["hubpc"]["reachable"] is False and "허브에 닿지 않음" in by["FAR"]["error"]
    assert [r["name"] for r in by["FAR"]["runs"]] == ["r1a"] and by["FAR"]["read_at"] == read_at
    assert m["hub"]["reachable"] is False
    t2 = TR.Training(_Srv(), _cfg(tmp_path, str(tmp_path / "mine")))
    s2 = {s["id"]: s for s in t2.sources()}
    assert [r["name"] for r in s2["FAR"]["runs"]] == ["r1a"] and s2["FAR"]["read_at"] == read_at


def test_past_runs_fold():
    """목록: 도는 실행 + 점수가 있는 끝난 실행만. 짧은 시험·점수 없는 실행·부모로만 쓰인 실행은 past(앱이 '지난 실행 n개'로 접음)."""
    runs = [{"name": "live", "status": "running", "update": 3},
            {"name": "done", "status": "finished", "update": 900, "checkpoints": [900], "rules_rows": [{"update": 900.0}]},
            {"name": "noscore", "status": "stopped", "update": 400, "checkpoints": [400]},
            {"name": "short", "status": "stopped", "update": 12, "trial": True, "score_rows": [{"update": 10}]},
            {"name": "mid", "status": "finished", "update": 250, "checkpoints": [250], "extra_rows": [{"update": 250.0}]},
            {"name": "child", "status": "finished", "update": 500, "checkpoints": [500], "rehit": {"500": {}},
             "parent": {"name": "mid", "update": 250}},
            {"name": "baseonly", "status": "finished", "update": 300, "checkpoints": [300],
             "rules_rows": [{"update": "scan31b_u475"}]}]
    TR.mark_past(runs)
    assert [r["name"] for r in runs if not r["past"]] == ["live", "done", "child"]


def test_box_bank_follows_this_install(tmp_path, monkeypatch):
    """(12-01) 상자 배치 은행: 런 설정의 절대 경로가 없으면 서버 HOME(서버 자료 폴더)의 f1sim_runs/<같은 이름>, 그것도 없으면 ""
    (무작위 배치). 실행기의 procedural_settings를 감싸 은행만 바꾼다."""
    from f1sim.server import engine as EN
    home = tmp_path / "srvhome"
    monkeypatch.setenv("HOME", str(home))
    gone = "/nonexistent/f1sim_runs/prop_banks_box2"
    assert EN.resolve_bank(gone) == "" and EN.resolve_bank("") == ""
    (home / "f1sim_runs" / "prop_banks_box2").mkdir(parents=True)
    (home / "f1sim_runs" / "prop_banks_box2" / "kr.pt").write_bytes(b"x")
    assert EN.resolve_bank(gone) == str(home / "f1sim_runs" / "prop_banks_box2")
    assert EN.resolve_bank(str(home / "f1sim_runs" / "prop_banks_box2")) == str(home / "f1sim_runs" / "prop_banks_box2")

    class W:
        @staticmethod
        def procedural_settings(ckpt_path, collision_mode):
            return {"procedural_bank": "/nonexistent/f1sim_runs/prop_banks_other", "procedural_density": 1.5}, "기본값"
    EN._install_bank_resolver(W)
    EN._install_bank_resolver(W)                                     # 두 번 감싸지 않음
    kw, src = W.procedural_settings("/x/plan_u1.pt", "soft")
    assert kw["procedural_bank"] == "" and "무작위 배치" in src and kw["procedural_density"] == 1.5


def test_comp_car_lead_folder_score_md(tmp_path):
    """(12-01) 운영 스크립트의 대회 차 규칙 시험 폴더 rules_lead0.141_comp_car_*: score.md 표(rules_score.py 형식)와 기록마다의
    rules.tsv 줄을 읽는다. 이름 칸 <실행>_u<번호> = 그 실행의 대회 차 점수, 실행 폴더가 없는 이름 = 기준선. 다른 예견은 읽지 않음."""
    from f1sim.server import train_scan as TS
    root = str(tmp_path / "runs")
    _fake_runs(root, "p1n1", cks=(250,))
    d = os.path.join(root, "rules_lead0.141_comp_car_map08x23")
    os.makedirs(d)
    with open(os.path.join(d, "score.md"), "w") as f:
        f.write("\n### 규칙 그대로의 시험 (rules_ifac2026: Q1 -> 완충 -> Q2 상자 2개 -> 완충 -> Q3 60 s)\n\n"
                "| 정책 | 세션 | 완전 자율 % [95 %] | Q1 통과 % [95 %] | Q1 걸린 s (중앙) | Q2 통과 % [95 %] | Q2 걸린 s (중앙) "
                "| Q2 상자 접촉/세션 | Q3 최고 랩 중앙 s [95 %] | 가장 좋은 값 s | 통과 단계 3/2/1/0 % | 순위 키 중앙 세션 | 미완 |\n"
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
                "| p1n1_u250 lead0.141 comp_car_map08x23 | 128 | 95 [90-98] | 100 [100-100] | 23.0 | 90 [84-95] | 24.0 | 1.20 "
                "| 7.90 [7.85-7.95] | 7.40 | 90/0/10/0 | 자율, 3단계, 7.90 | 0 |\n"
                "| scan31b_u475 lead0.141 comp_car_map08x23 | 128 | 97 [94-99] | 100 [100-100] | 23.3 | 88 [82-93] | 24.6 | 4.10 "
                "| 7.80 [7.75-7.85] | 7.30 | 88/0/12/0 | 자율, 3단계, 7.80 | 0 |\n")
    _rules(d, [("p1n1_u300", 0.95)])                                                    # 기록마다 한 줄(있으면)
    _rules(os.path.join(root, "rules_lead0.2_comp_car_map08x23"), [("p1n1_u300", 9.9)])   # 다른 예견: 읽지 않음
    rr = {(r["car"], r["update"]): r for r in TS.summary(root, "p1n1")["rules_rows"]}
    assert set(rr) == {("comp_car_map08x23", 250.0), ("comp_car_map08x23", 300.0)}
    r = rr[("comp_car_map08x23", 250.0)]
    assert r["q2_box_contacts"] == 1.2 and r["autonomy_pct"] == 95.0 and r["q3_best_lap_med_s"] == 7.9 and r["sessions"] == 128.0
    assert rr[("comp_car_map08x23", 300.0)]["q2_box_contacts"] == 0.95
    b = TS.rules_baselines(root)
    assert [(x["update"], x["car"], x["q2_box_contacts"]) for x in b] == [("scan31b_u475", "comp_car_map08x23", 4.1)]


def _exam_log(d, label, car="", lowv=""):
    """시험 기록 로그 머리(exam_record가 찍는 조건 줄)"""
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, label + ".log"), "w") as f:
        f.write("[procedural] bank /x/prop_banks_exam3: 64-64 layouts per track, 1 tracks\n")
        if car:
            f.write(f"[car] {car}: mu 1.35-1.35 · cmd_delay 0.043-0.043\n")
        if lowv:
            f.write(f"MAP 저속 조향: |v| <= {lowv} m/s에서 계획 그대로의 조향 atan(kappa L), 0.75 m/s까지 MAP으로 섞음\n")
        f.write("    1.0 s / 600 s (4 s)\n")


def test_rules_car_tag_from_exam_logs_and_low_speed_apart(tmp_path):
    """(12-01) 차 표시가 이름에 없는 표(예 ACE rq_comp_lowk)는 그 판의 기록 로그(<폴더>.rules/<이름>.log의 [car]·저속 조향 줄)로
    대회 차 + 고친 저속 조향(comp_car_map08x23_lowv05)으로 읽는다(폴더 이름은 그대로). 그 표의 <실행>_u<번호> 줄은 그 실행 폴더가
    있으면 그 실행의 점수, 없으면 기준선. 같은 이름·같은 대회 차라도 저속 조향 여부가 다르면 다른 기준선 줄이고, 앱이 쓰는 첫 줄은
    저속 조향 판. 기본 차 판(로그에 [car] 없음)은 그대로 기본 차"""
    from f1sim.server import train_scan as TS
    root = str(tmp_path / "runs")
    _fake_runs(root, "p1n1", cks=(250, 300))
    _rules(os.path.join(root, "p1n1"), [(200, 3.32)])                                       # 기본 차 채점기
    _exam_log(os.path.join(root, "p1n1.rules"), "200")
    _rules(os.path.join(root, "rq_comp_lowk"), [("p1n1_u300", 1.49), ("scan31b_u475", 3.29)])
    for lab in ("p1n1_u300", "scan31b_u475"):
        _exam_log(os.path.join(root, "rq_comp_lowk.rules"), lab, "comp_car_map08x23", "0.5")
    d = os.path.join(root, "rules_lead0.141_comp_car_map08x23")                             # 저속 조향 없는 대회 차 판
    _rules(d, [("p1n1_u250", 3.51), ("scan31b_u475", 3.79)])
    for lab in ("p1n1_u250", "scan31b_u475"):
        _exam_log(d, lab, "comp_car_map08x23")
    _rules(os.path.join(root, "rq_hs43b"), [("hs43b_u900", 3.18)])                         # 기본 차 기준선, 로그 없음
    rr = {(r["car"], r["update"]): r["q2_box_contacts"] for r in TS.summary(root, "p1n1")["rules_rows"]}
    assert rr == {("", 200.0): 3.32, ("comp_car_map08x23", 250.0): 3.51, ("comp_car_map08x23_lowv05", 300.0): 1.49}
    rr2 = {(r["car"], r["update"]): r["q2_box_contacts"] for x in TS.runs(root) if x["name"] == "p1n1" for r in x["rules_rows"]}
    assert rr2 == rr                                                                        # 목록(한 번 읽어 나눔)도 같음
    b = {(x["update"], x["car"]): x["q2_box_contacts"] for x in TS.rules_baselines(root)}
    assert b == {("scan31b_u475", "comp_car_map08x23_lowv05"): 3.29, ("scan31b_u475", "comp_car_map08x23"): 3.79,
                 ("hs43b_u900", ""): 3.18}
    # 앱 서버의 기준선 줄: 같은 이름·대회 차라도 차 표시가 다르면 두 줄, 저속 조향 판이 앞
    t = TR.Training.__new__(TR.Training)
    t.cfg = {"local": [{"path": root}], "remote": []}
    t.remote_state = {}
    t._remotes = lambda: []
    t._hub_sources = lambda: []
    out = [(x["name"], x["condition"], x["car"], x["box"]) for x in t.rules_baselines() if x["name"] == "scan31b u475"]
    assert out == [("scan31b u475", "comp", "comp_car_map08x23_lowv05", 3.29), ("scan31b u475", "comp", "comp_car_map08x23", 3.79)]
    # (12-01 밤) 계획 추종기로 잰 판(<실행>/rules_comp_car_map08x23_track.tsv, 로그 "[follower] 계획 추종")이 생기면 그 판이 맨 앞
    d2 = os.path.join(root, "rq_comp_track")
    _rules(d2, [("scan31b_u475", 2.1)])
    _exam_log(os.path.join(root, "rq_comp_track.rules"), "scan31b_u475", "comp_car_map08x23")
    with open(os.path.join(root, "rq_comp_track.rules", "scan31b_u475.log"), "a") as f:
        f.write("[follower] 계획 추종 (plan_follow.PlanFollower): 조향 앞섬 0.0495 s\n")
    out = [(x["car"], x["box"]) for x in t.rules_baselines() if x["name"] == "scan31b u475"]
    assert out[0] == ("comp_car_map08x23_track", 2.1) and out[1][0] == "comp_car_map08x23_lowv05"


def _lap_progress(d, upd=40, lap_from=21):
    """랩 시간 보상 실행의 progress.jsonl: lap_from부터 lap_reward 묶음(처음 몇 줄은 NaN = 아직 끝난 랩 없음)"""
    with open(os.path.join(d, "progress.jsonl"), "w") as f:
        for u in range(1, upd + 1):
            e = {"update": u, "speed": 2.0 + u / 100, "laps_per_min": 3.0, "stopped": 0.01, "contacts_wall_per_min": 0.7,
                 "contacts_prop_per_min": 0.1 if u != 5 else None, "contacts_car_per_min": 0.0}
            if u >= lap_from:
                e["lap_reward"] = ({"lap_clean_share": float("nan"), "lap_clean_time_med": float("nan"), "laps_completed": 0.0}
                                   if u == lap_from else {"lap_clean_share": 0.9 + u / 1000, "lap_clean_time_med": 15.0 - u / 100,
                                                          "lap_value_mean": 0.06, "laps_completed": 1000.0})
            f.write(json.dumps(e) + "\n")


def test_trend_columns_through_hub_and_app(tmp_path, monkeypatch):
    """(12-01) 목록의 추이: progress.jsonl의 쓰는 열만(분당 바퀴·속도·분당 접촉 = 벽 + 상자·멈춤 + 랩 시간 보상 실행의 깨끗한 랩
    몫·시간, NaN은 None). 허브 /v1/trend로(원격은 허브가 모은 자세히에서), 앱 서버 train_trend로(이 PC는 직접, 허브 묶음은 허브)."""
    from f1sim.server import train_scan as TS
    h, root, rroot = _hub(tmp_path, monkeypatch)
    _lap_progress(os.path.join(rroot, "r1a"))
    tr = TS.trend(rroot, "r1a")
    assert set(tr) == {"update", *TS.TREND_KEYS} and tr["update"][:3] == [1, 2, 3]
    assert tr["contacts_per_min"][0] == 0.8 and tr["contacts_per_min"][4] is None          # 벽 + 상자, 하나라도 없으면 None
    assert tr["lap_clean_share"][20] is None and tr["lap_clean_share"][21] == pytest.approx(0.922)
    assert tr["lap_clean_time_med"][-1] == pytest.approx(14.6) and tr["lap_clean_share"][:20] == [None] * 20
    assert "lap_clean_share" not in TS.trend(root, "h1")                                   # 예전 보상 실행: 깨끗한 랩 열 없음
    # 같은 읽기를 원격에서(파일을 ssh 표준 입력으로)
    rem = TR.run_scan_remote({"hops": [], "python": "python3"}, ["trend", rroot, "r1a"])["trend"]
    assert rem == json.loads(json.dumps(tr))
    h.collect_once()
    srv, url = _serve(h)
    try:
        d = _get(url + "/v1/trend?source=FAR&name=r1a")
        assert d["hub"]["collected_at"] and d["trend"] == rem and d["read_at"]
        assert _get(url + "/v1/run?source=FAR&name=r1a")["run"]["series"]["lap_clean_time_med"][-1] == pytest.approx(14.6)
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(url + "/v1/trend?source=FAR&name=nope", timeout=5)
        assert e.value.code == 404
        # 앱 서버(다른 PC): 허브 묶음은 허브의 추이, 이 PC 묶음은 직접
        monkeypatch.setenv(TR.HUB_ENV, url)
        monkeypatch.setattr(TR.HubClient, "is_self", lambda self: False)
        monkeypatch.setattr(TR, "CACHE", str(tmp_path / "cache"))
        app = _Srv()
        mine = str(tmp_path / "mine")
        _fake_runs(mine, "loc1")
        t = TR.Training(app, _cfg(tmp_path, mine))
        t.handle(1, {"op": "train_list"})
        _drain(t)
        t.handle(1, {"op": "train_trend", "source": "FAR", "name": "r1a"})
        _drain(t)
        got = [x for x in app.sent if x.get("k") == "train_trend"]
        assert got and got[-1]["name"] == "r1a" and got[-1]["trend"] == rem
        n = len(got)
        t.handle(1, {"op": "train_trend", "source": "FAR", "name": "r1a"})            # 방금 읽은 것: 곧바로, 다시 읽지 않음
        assert not t.jobs and len([x for x in app.sent if x.get("k") == "train_trend"]) == n + 1
        t.handle(1, {"op": "train_trend", "source": "local", "name": "loc1"})
        loc = [x for x in app.sent if x.get("k") == "train_trend"][-1]
        assert loc["source"] == "local" and loc["trend"]["update"][-1] == 60 and loc["trend"]["contacts_per_min"][0] == 2.5
    finally:
        srv.shutdown()


def test_fleet_rep_latest_choice_wins(tmp_path, monkeypatch):
    """(12-01) 관전: 따라가는 차를 바꾸면 그 차의 계획이 내보내진다(허브가 want에 그 번호를 씀 -- 학습은 바꾸지 않음). 두 PC가
    같은 실행을 보면 가장 나중에 고른 것이 이긴다(부를 때마다 서로 덮지 않음). 고른 차가 없는 쪽(-1)은 rep를 보내지 않는다."""
    h, root, rroot = _hub(tmp_path, monkeypatch)
    _write_fleet(os.path.join(root, "h1"))
    h.collect_once()
    srv, url = _serve(h)
    try:
        want = os.path.join(root, "h1", "live_fleet.want")
        d = _get(url + "/v1/fleet?source=hubpc&name=h1&rep=3&rep_t=100.0")
        assert d["rep"] == 3
        assert _get(url + "/v1/fleet?source=hubpc&name=h1&rep=1&rep_t=90.0")["rep"] == 3       # 앞서 고른 PC: 덮지 않음
        assert _get(url + "/v1/fleet?source=hubpc&name=h1")["rep"] == 3                         # rep 없이 부름: 그대로
        assert _get(url + "/v1/fleet?source=hubpc&name=h1&rep=5&rep_t=101.0")["rep"] == 5       # 나중에 고름: 바뀜
        for _ in range(60):
            if os.path.isfile(want) and json.load(open(want)).get("rep") == 5:
                break
            time.sleep(0.05)
        assert json.load(open(want))["rep"] == 5
        # 앱 서버: 고른 차가 없으면 rep를 보내지 않고, 고르면 그 시각과 함께
        monkeypatch.setenv(TR.HUB_ENV, url)
        monkeypatch.setattr(TR.HubClient, "is_self", lambda self: False)
        monkeypatch.setattr(TR, "CACHE", str(tmp_path / "cache"))
        app = _Srv()
        t = TR.Training(app, _cfg(tmp_path, str(tmp_path / "mine")))
        t.handle(1, {"op": "train_list"})
        _drain(t)
        t.handle(1, {"op": "train_watch", "source": "hubpc", "name": "h1", "rep": -1})
        time.sleep(0.6)
        assert h.taps[("hubpc", "h1")].rep == 5
        t.handle(1, {"op": "train_watch", "source": "hubpc", "name": "h1", "rep": 2})
        for _ in range(60):
            if h.taps[("hubpc", "h1")].rep == 2:
                break
            time.sleep(0.05)
        assert h.taps[("hubpc", "h1")].rep == 2
        t.handle(1, {"op": "train_unwatch"})
    finally:
        srv.shutdown()


def test_fleet_skips_to_new_rep_frame():
    """(12-01) 따라가는 차를 바꾸면: 고르게 내보내려 쌓아 둔 묶음 가운데 그 차의 계획이 실린 첫 묶음으로 건너뛴다(그 앞은 버림).
    아직 오지 않았으면 평소대로 차례로 내보낸다."""
    w = TR.FleetWatch(1, "local", "x", "", None, rep=3)
    for i, rep in enumerate([3, 3, 3, 3, 7, 7]):
        w.frames.append({"seq": i, "rep": rep})
        w.made.append(time.time())
    w.last_emit = 0.0
    assert w.next_frame()["seq"] == 0                       # 바꾸기 전: 차례로
    w.set_rep(9)                                            # 아직 그 차의 묶음 없음: 차례로
    w.last_emit = 0.0
    assert w.next_frame()["seq"] == 1 and w.skip_rep is not None
    w.set_rep(7)
    assert w.next_frame()["seq"] == 4 and w.skip_rep is None   # 7의 첫 묶음으로 건너뜀
    assert [f["seq"] for f in w.frames] == [5]
    w.close()


def test_fleet_stream_frames_as_they_come(tmp_path, monkeypatch):
    """학습 차 장면을 허브가 끊지 않고 흘려보냄(/v1/fleet/stream): 새 묶음이 폴링 없이 곧바로 오고, 앱 메시지에 학습 쪽 묶음
    시각(wt)이 실린다. 고른 차를 바꾸면 스트림은 그대로 두고 허브의 want만 바뀐다. 스트림이 없는 옛 허브면 예전 폴링으로."""
    import urllib.request
    h, root, rroot = _hub(tmp_path, monkeypatch)
    d = os.path.join(root, "h1")
    f1 = _write_fleet(d)
    h.collect_once()
    srv, url = _serve(h)
    try:
        r = urllib.request.urlopen(url + "/v1/fleet/stream?source=hubpc&name=h1", timeout=10)
        kinds = []
        while "F" not in kinds:
            kinds.append(r.readline()[:1].decode())
        assert "H" in kinds
        time.sleep(0.3)
        t_w = time.time()
        _write_fleet(d, seq=2)
        ln = b""
        while not ln.startswith(b"F"):
            ln = r.readline()
        assert time.time() - t_w < 0.5                                             # 폴링(0.25 s) 없이
        r.close()
        # 다른 PC의 앱 서버: 스트림으로 받고, 메시지에 wt
        monkeypatch.setenv(TR.HUB_ENV, url)
        monkeypatch.setattr(TR.HubClient, "is_self", lambda self: False)
        monkeypatch.setattr(TR, "CACHE", str(tmp_path / "cache"))
        app = _Srv()
        t = TR.Training(app, _cfg(tmp_path, str(tmp_path / "mine"), []))
        app.training = t
        t.handle(1, {"op": "train_list"})
        _drain(t)
        t.handle(1, {"op": "train_watch", "source": "hubpc", "name": "h1", "rep": 2})
        got = None
        for _ in range(200):
            t.tick()
            got = next((x for x in app.sent if x.get("k") == "train_fleet"), None)
            if got:
                break
            time.sleep(0.05)
        assert got is not None and abs(got["wt"] - f1["t"]) < 60 and got["seq"] == 2
        want = os.path.join(d, "live_fleet.want")
        t.handle(1, {"op": "train_watch", "source": "hubpc", "name": "h1", "rep": 4})
        for _ in range(100):
            if json.load(open(want)).get("rep") == 4:
                break
            time.sleep(0.05)
        assert json.load(open(want))["rep"] == 4
        w = t.watch
        t.handle(1, {"op": "train_unwatch"})
        assert w.closed
        # 옛 허브(스트림 없음): 폴링으로 같은 장면
        orig = HUB.Handler._fleet_stream

        def old(self, *a):
            self._json(404, {"hub": self.hub.meta(), "error": "모르는 주소 /v1/fleet/stream"})
        monkeypatch.setattr(HUB.Handler, "_fleet_stream", old)
        app2 = _Srv()
        t2 = TR.Training(app2, _cfg(tmp_path, str(tmp_path / "mine"), []))
        app2.training = t2
        t2.handle(1, {"op": "train_list"})
        _drain(t2)
        t2.handle(1, {"op": "train_watch", "source": "hubpc", "name": "h1"})
        got = None
        for _ in range(200):
            t2.tick()
            got = next((x for x in app2.sent if x.get("k") == "train_fleet"), None)
            if got:
                break
            time.sleep(0.05)
        assert got is not None and got["n"] == 4
        t2.handle(1, {"op": "train_unwatch"})
        monkeypatch.setattr(HUB.Handler, "_fleet_stream", orig)
    finally:
        srv.shutdown()


def test_fleet_live_passes_frames_at_once():
    """앱이 학습 쪽 시각(wt)으로 재생할 때(train_watch live): 서버는 고르게 다시 내보내지 않고 받은 즉시 넘기며, 크게 밀리면
    가장 최근 3 s만 남긴다. live가 아니면 예전처럼 고르게(옛 앱)."""
    w = TR.FleetWatch(1, "hubpc", "h1", "", None, -1, "")
    w.live = True
    for k in range(10):
        w.frames.append({"seq": k, "t": 100.0 + 0.5 * k})
    got = [w.next_frame() for _ in range(10)]
    assert [f["seq"] for f in got if f] == [3, 4, 5, 6, 7, 8, 9]        # 3 s보다 오래된 것(0..2)은 버림, 나머지는 바로
    assert w.next_frame() is None
    w.live = False
    w.frames.extend({"seq": k, "t": 200.0 + k} for k in range(3))
    first = w.next_frame()
    assert first is not None and w.next_frame() is None                   # 고르게: 한 번에 하나, 다음은 때가 되어야


def test_hub_two_servers(tmp_path, monkeypatch):
    """서버 목록 [ACE, NEO](12-01): 허브가 두 서버의 실행 폴더를 같은 방식으로 읽어 목록·자세히·추이에 낸다(차례는 설정 차례).
    한 서버가 끊기면 그 서버만 닿지 않음(읽어 둔 실행은 그대로), 다른 서버는 제때 읽힌다."""
    root = str(tmp_path / "runs")
    _fake_runs(root, "h1")
    ace, neo = str(tmp_path / "ace_runs"), str(tmp_path / "neo_runs")
    _fake_runs(ace, "p1m1", upd=90)
    _fake_runs(neo, "n1", upd=30)
    rem = [{"name": "ACE", "hops": [], "runs": ace, "python": "python3"}, {"name": "NEO", "hops": [], "runs": neo, "python": "python3"}]
    cfg = TR.load_config(_cfg(tmp_path, root, rem), pc="")
    h = HUB.Hub(cfg=cfg, hub_cfg={"name": "hubpc", "period_s": 30}, cache=str(tmp_path / "hubcache"))
    h.collect_once()
    srv, url = _serve(h)
    try:
        src = _get(url + "/v1/sources")["sources"]
        assert [s["id"] for s in src] == ["hubpc", "ACE", "NEO"]
        by = {s["id"]: s for s in src}
        assert by["NEO"]["kind"] == "remote" and by["NEO"]["reachable"] and by["NEO"]["runs"][0]["name"] == "n1"
        assert by["NEO"]["runs"][0]["update"] == 30 and by["ACE"]["runs"][0]["name"] == "p1m1"
        assert _get(url + "/v1/run?source=NEO&name=n1")["run"]["series"]["update"][:2] == [1, 2]
        assert _get(url + "/v1/trend?source=NEO&name=n1")["trend"]["update"][-1] == 30
        # NEO만 끊김: NEO는 닿지 않음 + 읽어 둔 실행 그대로, ACE는 새 실행까지 읽힘
        h.cfg["remote"][1]["hops"] = ["nobody@host.invalid"]
        _fake_runs(ace, "p1m2")
        h.collect_once()
        by = {s["id"]: s for s in _get(url + "/v1/sources")["sources"]}
        assert by["NEO"]["reachable"] is False and by["NEO"]["runs"][0]["name"] == "n1"
        assert by["ACE"]["reachable"] and sorted(r["name"] for r in by["ACE"]["runs"]) == ["p1m1", "p1m2"]
    finally:
        srv.shutdown()
