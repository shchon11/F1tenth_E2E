"""M5 서버 시험: 훈련 화면(실행 폴더 읽기 -- 이 PC·원격 같은 코드, 원격이 닿지 않을 때 마지막 값, 체크포인트를 드라이버로 등록,
새 실행 명령은 만들기만), 새 구조 체크포인트가 드라이버로 달리는지(있을 때).
실행: python3 game/tools/tenth.py test
"""
import glob
import json
import os
import time

import pytest

from f1sim.server import library as LIB
from f1sim.server import train_scan as TS
from f1sim.server import training as TR


def _fake_runs(root, name="p9x", updates=120, upd=60, cks=(50,), scores=True):
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(root, name + ".log"), "w") as f:
        f.write("질문: 시험용 실행이 읽히는가\n[plan_rl] ...\n")
    json.dump({"args": {"name": name, "updates": updates, "recipe": "p1_a3",
                        "world": os.path.join(LIB.REPO, "f1sim", "f1sim", "learn", "configs", "plan_world_korea26scan_qual.json")}},
              open(os.path.join(d, "args.json"), "w"))
    with open(os.path.join(d, "progress.jsonl"), "w") as f:
        for u in range(1, upd + 1):
            f.write(json.dumps({"update": u, "min": u * 0.6, "speed": 0.5 + u / 100, "laps_per_min": u / 50, "stopped": 0.3,
                                "contacts_wall_per_min": 2.0, "contacts_prop_per_min": 0.5, "contacts_car_per_min": 0.0}) + "\n")
    for u in cks:
        open(os.path.join(d, f"plan_u{u}.pt"), "wb").write(b"not a real checkpoint " + str(u).encode())
    if scores:
        with open(os.path.join(d, "scores.tsv"), "w") as f:
            f.write("update\tcondition\tclean_streak_laps\tno_hard_session_share\trehit_ratio\tbest_lap_s\n")
            f.write("50\treal\t3.5\t0.2\t12.0\t8.1\n")
    return d


class _Srv:
    def __init__(self):
        self.lib = LIB.Library()
        self.sent = []
        self.device = "cpu"
        self.catalog = {}

        class _C:
            lib = None
        self.courses = _C()

    def send(self, m, cid=None):
        self.sent.append(m)

    def error(self, text, cid=None):
        self.sent.append({"k": "error", "text": text})


def _cfg(tmp_path, local, remote=None):
    p = tmp_path / "training.yaml"
    p.write_text(json.dumps({"local": [{"path": local}], "remote": remote or [], "baselines": [
        {"file": "docs/pm/redesign-2026-11-29/p1_out/baseline_scores.jsonl", "course": "kr26-hall", "condition": "real",
         "label_contains": "실차 방식", "names": {"scan31b": "scan31b u475", "hs43b": "hs43b u900"}}],
        "worlds": [{"courses": ["kr26-hall"], "local": "/x/qual.json", "remote": "/r/qual_d1.json"}],
        "standard_args": "--memory 128 --mem-front"}))
    return str(p)


def test_scan_runs_local_and_remote_same(tmp_path):
    """같은 읽기 코드가 이 PC(모듈)와 원격(파일을 ssh 표준 입력으로 보냄; 여기서는 이 PC의 bash)에서 같은 값을 낸다."""
    root = str(tmp_path / "runs")
    _fake_runs(root)
    loc = TS.runs(root)
    assert len(loc) == 1 and loc[0]["name"] == "p9x" and loc[0]["update"] == 60 and loc[0]["updates"] == 120
    assert loc[0]["question"].startswith("질문:") and loc[0]["checkpoints"] == [50]
    assert loc[0]["status"] == "running"                                   # 방금 쓴 progress
    assert loc[0]["last_score"]["clean_streak_laps"] == 3.5 and loc[0]["tracks"] == ["real:korea26_scan+duct+smooth"]
    rem = TR.run_scan_remote({"hops": [], "python": "python3"}, ["list", root])
    assert [r["name"] for r in rem["runs"]] == ["p9x"] and rem["runs"][0]["update"] == 60
    det = TR.run_scan_remote({"hops": [], "python": "python3"}, ["run", root, "p9x"])["run"]
    assert len(det["series"]["update"]) == 60 and det["series"]["speed"][-1] == pytest.approx(1.1)
    # 끝난 실행 / 멈춘 실행
    _fake_runs(root, "p9done", updates=60, upd=60)
    d = _fake_runs(root, "p9stop", updates=500, upd=10)
    old = time.time() - 3600
    os.utime(os.path.join(d, "progress.jsonl"), (old, old))
    st = {r["name"]: r["status"] for r in TS.runs(root)}
    assert st == {"p9x": "running", "p9done": "finished", "p9stop": "stopped"}


def test_training_list_unreachable_keeps_last(tmp_path, monkeypatch):
    """원격이 닿지 않으면 그 사실(reachable False)과 마지막으로 읽은 값을 보낸다. 다시 닿으면 새 값."""
    root = str(tmp_path / "runs")
    _fake_runs(root)
    rroot = str(tmp_path / "remote_runs")
    _fake_runs(rroot, "r1a")
    monkeypatch.setattr(TR, "CACHE", str(tmp_path / "cache"))
    rem = {"name": "FAR", "hops": [], "runs": rroot, "python": "python3"}
    srv = _Srv()
    t = TR.Training(srv, _cfg(tmp_path, root, [rem]))
    srv.training = t
    t.handle(1, {"op": "train_list"})
    first = srv.sent[-1]
    assert [s["id"] for s in first["sources"]] == ["local", "FAR"] and first["pending"] == ["FAR"]
    assert first["sources"][0]["runs"][0]["courses"] == ["kr26-hall"]
    for _ in range(200):
        t.tick()
        if not t.jobs:
            break
        time.sleep(0.05)
    t.tick()
    got = srv.sent[-1]["sources"][1]
    assert got["reachable"] is True and [r["name"] for r in got["runs"]] == ["r1a"]
    # 이제 닿지 않음(명령 실패): 마지막 값이 남고 reachable False
    t.cfg["remote"][0]["python"] = "false"
    t.handle(1, {"op": "train_list", "force": True})
    for _ in range(200):
        t.tick()
        if not t.jobs:
            break
        time.sleep(0.05)
    t.tick()
    got = srv.sent[-1]["sources"][1]
    assert got["reachable"] is False and [r["name"] for r in got["runs"]] == ["r1a"]
    # 새 서버(재시작)도 캐시에서 마지막 값을 읽는다
    t2 = TR.Training(_Srv(), _cfg(tmp_path, root, [rem]))
    assert [r["name"] for r in t2.remote_state["FAR"]["runs"]] == ["r1a"]


def test_register_checkpoint_as_driver(tmp_path, monkeypatch):
    """체크포인트 -> 드라이버(이름 = 실행 이름 u번호, 사용자 드라이버 폴더). 목록에 바로 나오고 레이스 준비에서 고를 수 있다."""
    root = str(tmp_path / "runs")
    _fake_runs(root)
    monkeypatch.setattr(LIB, "USER_ROOT", str(tmp_path / "user"))
    srv = _Srv()
    t = TR.Training(srv, _cfg(tmp_path, root))
    t.handle(1, {"op": "train_run", "source": "local", "name": "p9x"})
    run = srv.sent[-1]
    assert run["run"]["question"].startswith("질문:") and [c["update"] for c in run["run"]["checkpoint_files"]] == [50]
    assert run["baselines"] and run["baselines"][0]["name"] in ("hs43b u900", "scan31b u475")
    t.handle(1, {"op": "train_register", "source": "local", "name": "p9x", "update": 50})
    reg = srv.sent[-1]
    assert reg["driver"] == "p9x-u50" and reg["name"] == "p9x u50"
    lib = LIB.Library()
    d = lib.get("driver", "p9x-u50")
    assert d["user"] and d["kind"] == "learned" and d["checkpoint"]["update"] == 50 and d["trained_on"] == ["kr26-hall"]
    assert d["checkpoint"]["path"].endswith("p9x/plan_u50.pt") and len(d["checkpoint"]["sha256"]) == 64
    cat = lib.catalog()
    assert any(x["id"] == "p9x-u50" and x["available"] for x in cat["drivers"])
    assert not os.path.exists(os.path.join(LIB.REPO, "library", "drivers_user", "p9x-u50.driver.yaml"))


def test_new_run_command_only(tmp_path):
    """새 실행: 명령만 만들고 띄우지 않는다. 이름·질문이 없으면 문제로 알림. 시험용 구성(bis*, measure_*)은 숨김."""
    root = str(tmp_path / "runs")
    _fake_runs(root)
    srv = _Srv()
    t = TR.Training(srv, _cfg(tmp_path, root, [{"name": "FAR", "hops": ["a@h1", "h2"], "runs": "/r/runs",
                                                "launch": "runs/launch.sh"}]))
    t.handle(1, {"op": "train_new"})
    opt = srv.sent[-1]
    ids = [r["id"] for r in opt["recipes"]]
    assert "p1_a3" in ids and not any(i.startswith(("bis", "measure_")) for i in ids)
    assert opt["inits"][0]["name"] == "없음" and any(i["name"] == "p9x u50" for i in opt["inits"])
    t.handle(1, {"op": "train_command", "name": "", "question": "", "courses": ["kr26-hall"], "recipe": "p1_a3",
                 "where": {"kind": "local", "gpu": 0}})
    c = srv.sent[-1]
    assert c["launchable"] is False and set(c["problems"]) == {"이름", "질문"} and c["world"] == "/x/qual.json"
    t.handle(1, {"op": "train_command", "name": "p9y", "question": "덜 박는가", "courses": ["kr26-hall", "iv2024"],
                 "recipe": "p1_a3", "init": {"path": f"{root}/p9x/plan_u50.pt"}, "where": {"kind": "local", "gpu": 0}})
    c = srv.sent[-1]
    assert not c["problems"] and c["mode"] == "기반" and c["world_new"] and "real:iv2024+smooth" in c["command"]
    assert "--recipe p1_a3" in c["command"] and "--init" in c["command"] and "CUDA_VISIBLE_DEVICES=0" in c["command"]
    assert "질문: 덜 박는가" in c["command"] and "--memory 128" in c["command"]
    assert len(c["display"]) < len(c["command"]) and "real:iv2024+smooth" in c["display"]   # 화면용: 세계 본문은 한 줄로
    t.handle(1, {"op": "train_command", "name": "p9z", "question": "q", "courses": ["kr26-hall"], "recipe": "p1_a3",
                 "where": {"kind": "remote", "source": "FAR", "gpu": 2}})
    c = srv.sent[-1]
    assert c["command"].startswith("ssh ") and "a@h1" in c["command"] and "h2" in c["command"] and "GPU=2" in c["command"]
    assert c["command"].rstrip().endswith("< runs/launch.sh") and "/r/qual_d1.json" in c["command"]
    assert not glob.glob(os.path.join(root, "p9y*")) and not glob.glob(os.path.join(root, "p9z*"))    # 띄우지 않음


NEW_RUNS = "/data/p1runs"


def test_new_structure_checkpoint_drives(tmp_path, monkeypatch):
    """새 구조(직전 계획 입력 없음·출력 상한·critic 확대)의 체크포인트(`/data/p1runs`의 plan_u*.pt, 있을 때)를 드라이버로 등록해
    서버 세션이 불러오고 몇 초 달린다(못 달리는 초기 체크포인트여도 불러오기·주행 경로가 돌면 됨)."""
    cks = sorted(glob.glob(os.path.join(NEW_RUNS, "*", "plan_u*.pt")), key=os.path.getmtime)
    if not cks:
        pytest.skip("새 구조 체크포인트가 이 PC에 없음")
    from f1sim.server import quali as Q
    ck = cks[-1]
    name = os.path.basename(os.path.dirname(ck))
    upd = int(os.path.basename(ck)[len("plan_u"):-3])
    monkeypatch.setattr(LIB, "USER_ROOT", str(tmp_path / "user"))
    monkeypatch.setattr(Q, "RESULTS", str(tmp_path / "results"))
    run = TS.detail(NEW_RUNS, name)
    srv = _Srv()
    reg = TR.register(srv.lib, dict(run, courses=["kr26-hall"]), upd, ck, "이 PC")
    lib = LIB.Library()
    for ex in ("real", "response"):
        q = Q.QualiSession(lib, {"course": "kr26-hall", "driver": reg["id"], "exec": ex, "duration_s": 3.0,
                                 "remove_at_s": None, "boxes": {"source": "none"}}, device="cpu")
        assert q.engine.facts()["kind"] == "plan"
        n = 0
        while not q.done:
            q.step()
            n += 1
        assert n >= 100 and all(map(lambda v: v == v, (q.engine.last["x"], q.engine.last["y"])))
        q.close()
