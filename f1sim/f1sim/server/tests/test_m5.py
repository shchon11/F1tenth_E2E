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

    def error(self, text, cid=None, op=""):
        self.sent.append({"k": "error", "text": text, **({"op": op} if op else {})})


def _cfg(tmp_path, local, remote=None):
    p = tmp_path / "training.yaml"
    p.write_text(json.dumps({"local": [{"path": local}], "remote": remote or [], "baselines": [
        {"file": "library/baselines/baseline_scores.jsonl", "course": "kr26-hall", "condition": "real",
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


def test_list_order_running_first_and_trial_flag(tmp_path, monkeypatch):
    """(M7-B) 목록 차례: 도는 실행 먼저, 그다음 최근 것부터. 원격의 옛 캐시(차례가 다름)도 같은 차례로 낸다.
    시험 실행(bis*, t5_/t6_/t7_*, 이름에 _keep)은 trial: true(앱이 한 줄로 접음)."""
    root = str(tmp_path / "runs")
    now = time.time()
    for k, (name, age, planned, upd) in enumerate([("p1new_stop", 100, 1000, 10), ("p1old_run", 600, 1000, 20),
                                                    ("p1mid_stop", 300, 1000, 30), ("t7_next_full", 50, 260, 40)]):
        d = _fake_runs(root, name, updates=planned, upd=upd)
        os.utime(os.path.join(d, "progress.jsonl"), (now - age, now - age))
        open(os.path.join(root, name + ".pid"), "w").write(str(os.getpid() if name in ("p1old_run", "t7_next_full") else 999999999))
    rs = TS.runs(root)
    assert [r["name"] for r in rs] == ["t7_next_full", "p1old_run", "p1new_stop", "p1mid_stop"]
    assert [r["status"] for r in rs] == ["running", "running", "stopped", "stopped"]
    monkeypatch.setattr(TR, "CACHE", str(tmp_path / "cache"))
    srv = _Srv()
    t = TR.Training(srv, _cfg(tmp_path, root, [{"name": "FAR", "hops": [], "runs": "/nowhere", "python": "python3"}]))
    cached = [{"name": "p1a4", "status": "stopped", "updated_at": now - 10}, {"name": "bis4_x", "status": "stopped",
              "updated_at": now - 5}, {"name": "p1a7", "status": "running", "updated_at": now - 100},
              {"name": "p1a3_keep", "status": "stopped", "updated_at": now - 1}, {"name": "t5_noramp", "status": "finished",
              "updated_at": now - 20}, {"name": "t6_std01", "status": "stopped", "updated_at": now - 30}]
    t.remote_state["FAR"]["runs"] = cached
    src = {s["id"]: s for s in t.sources()}
    far = src["FAR"]["runs"]
    assert [r["name"] for r in far] == ["p1a7", "p1a3_keep", "bis4_x", "p1a4", "t5_noramp", "t6_std01"]
    assert {r["name"]: r["trial"] for r in far} == {"p1a7": False, "p1a3_keep": True, "bis4_x": True, "p1a4": False,
                                                     "t5_noramp": True, "t6_std01": True}
    loc = src["local"]["runs"]
    assert [r["name"] for r in loc][:2] == ["t7_next_full", "p1old_run"] and loc[0]["trial"] and not loc[1]["trial"]


def test_recipes_and_template_found_in_install_layout(tmp_path):
    """(M7-B, 11-30) 설치본은 패키지를 <설치본>/server/f1sim/에 두고 library.REPO = <설치본>이다. 구성 목록과 세계 틀은 그 패키지
    안(f1sim/learn/configs)에서 찾아야 한다(예전: REPO/f1sim/f1sim/... -> 설치본에 없어 "새 훈련"의 구성 목록이 비었음)."""
    import shutil
    import subprocess
    import sys
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(TR.__file__)))        # f1sim/f1sim
    app = tmp_path / "TENTH"
    dst = app / "server" / "f1sim"
    (dst / "learn" / "configs").mkdir(parents=True)
    shutil.copy(os.path.join(pkg, "__init__.py"), dst / "__init__.py")
    shutil.copytree(os.path.join(pkg, "server"), dst / "server", ignore=shutil.ignore_patterns("tests", "__pycache__"))
    for fn in ("recipes.json", "plan_world_p1b_base8.json"):
        shutil.copy(os.path.join(TR.CONFIGS, fn), dst / "learn" / "configs" / fn)
    (app / "library").mkdir()
    code = ("import json, sys; from f1sim.server import training as T, library as L; "
            "w = T.world_for({}, 'local', ['iv2024'], type('Lib', (), {'courses': [{'id': 'iv2024', 'track': 'real:iv2024'}]})()); "
            "print(json.dumps({'repo': L.REPO, 'recipes': [r['id'] for r in T.recipes()], 'tmpl_keys': len(w['new'])}))")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TENTH_", "PYTHON"))}
    env.update(TENTH_LIBRARY=str(app / "library"), PYTHONPATH=str(app / "server"))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(tmp_path), timeout=60)
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert os.path.normpath(got["repo"]) == str(app)                               # 설치본 꼴(REPO 아래에 f1sim/f1sim 없음)
    assert not os.path.exists(app / "f1sim")
    assert "p1_a3" in got["recipes"] and not any(i.startswith(("bis", "measure_")) for i in got["recipes"])
    assert got["tmpl_keys"] > 3                                                     # 틀 본문(지도·이름만이 아님)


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
    """새 실행: 명령만 만들고(띄우기는 train_launch, test_train_launch.py) 띄우지 않는다. 이름·질문이 없으면 문제로 알림. 시험용 구성(bis*, measure_*)은 숨김."""
    root = str(tmp_path / "runs")
    _fake_runs(root)
    srv = _Srv()
    t = TR.Training(srv, _cfg(tmp_path, root, [{"name": "FAR", "hops": ["a@h1", "h2"], "runs": "/r/runs",
                                                "scripts": "/r/tenth", "code": "/r/code"}]))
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
    assert not c["problems"] and c["mode"] == "범용" and c["world_new"] and "real:iv2024+smooth" in c["command"]
    assert "--recipe p1_a3" in c["command"] and "--init" in c["command"] and "CUDA_VISIBLE_DEVICES=0" in c["command"]
    assert "질문: 덜 박는가" in c["command"] and "--memory 128" in c["command"]
    assert len(c["display"]) < len(c["command"]) and "real:iv2024+smooth" in c["display"]   # 화면용: 세계 본문은 한 줄로
    t.handle(1, {"op": "train_command", "name": "p9z", "question": "q", "courses": ["kr26-hall"], "recipe": "p1_a3",
                 "where": {"kind": "remote", "source": "FAR", "gpu": 2}})
    c = srv.sent[-1]
    assert c["command"].startswith("ssh ") and "a@h1" in c["command"] and "h2" in c["command"] and "GPU=2" in c["command"]
    assert "bash /r/tenth/launch_run.sh" in c["command"] and "/r/qual_d1.json" in c["command"]   # 그 PC의 실행 스크립트(docs/pm 아님)
    assert c["launchable"] is True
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


# ------------------------------------------------------------------ 학습 중인 차 전부 보기(M5-D)
def _write_fleet(d, n=6, seq=1, rep=2, base_of=None, bases=("real:korea26_scan+duct", "real:iv2024")):
    import numpy as np
    from f1sim.learn import live_fleet as LF
    os.makedirs(d, exist_ok=True)
    json.dump({"version": 1, "bases": list(bases), "n": n, "car": [0.58, 0.31],
               "shapes": [[0.3, 0.3, 0.3]], "plan_points": 10}, open(os.path.join(d, "live_fleet.json"), "w"))
    base = np.array(base_of if base_of is not None else [0, 0, 0, 1, 1, 0], np.uint8)
    flags = np.array([4, 4, 4, 4, 0, 6], np.uint8)
    x = np.arange(n, dtype=np.float32); y = -x; yaw = np.zeros(n, np.float32); v = np.full(n, 2.0, np.float32)
    plan = np.stack([np.linspace(2, 3, 10), np.zeros(10)], 1).astype(np.float32)
    boxes = np.array([[0, 1.0, 2.0, 0.5]], np.float32)
    buf = (LF.HEAD.pack(LF.MAGIC, seq, 7, time.time(), n, rep, 1) + np.concatenate([x, y, yaw, v]).astype("<f4").tobytes()
           + base.tobytes() + flags.tobytes() + np.concatenate([plan.reshape(-1), boxes.reshape(-1)]).astype("<f4").tobytes())
    open(os.path.join(d, "live_fleet.bin"), "wb").write(buf)
    return LF.read(buf)


def test_fleet_watch_local_and_remote(tmp_path):
    """학습 차 묶음: 보는 동안 want를 고쳐 쓰고(대표 차 번호), 새 묶음을 고른 코스의 차만 앱 메시지로(대표 차의 계획·상자 포함).
    원격은 같은 것을 ssh 한 줄 흐름으로(여기서는 이 PC의 bash)."""
    root = str(tmp_path / "runs")
    _fake_runs(root, "p9w")
    d = os.path.join(root, "p9w")
    f = _write_fleet(d)
    assert f["n"] == 6 and f["rep"] == 2 and f["boxes"].shape == (1, 4)
    srv = _Srv()
    t = TR.Training(srv, _cfg(tmp_path, root))
    t.handle(1, {"op": "train_watch", "source": "local", "name": "p9w", "rep": 2})
    got = None
    for _ in range(100):
        t.tick()
        got = next((m for m in srv.sent if m.get("k") == "train_fleet"), None)
        if got:
            break
        time.sleep(0.05)
    assert got is not None
    assert json.load(open(os.path.join(d, "live_fleet.want")))["rep"] == 2          # 학습에 보는 중임을 알림
    assert got["course"] == "kr26-hall" and got["n"] == 4 and list(got["idx"]) == [0, 1, 2, 5]
    assert [c["id"] for c in got["courses"]] == ["kr26-hall", "iv2024"]
    assert got["rep"]["i"] == 2 and len(got["rep"]["plan"]) == 30 and got["rep"]["boxes"][0]["w"] == 0.3
    t.handle(1, {"op": "train_watch", "source": "local", "name": "p9w", "course": "iv2024"})
    _write_fleet(d, seq=2)
    srv.sent.clear()
    for _ in range(100):
        t.tick()
        got = next((m for m in srv.sent if m.get("k") == "train_fleet"), None)
        if got:
            break
        time.sleep(0.05)
    assert got["course"] == "iv2024" and list(got["idx"]) == [3, 4] and "rep" not in got
    t.handle(1, {"op": "train_unwatch"})
    assert not os.path.exists(os.path.join(d, "live_fleet.want"))                  # 그만 보면 학습도 쉼
    # 원격(ssh 흐름) = 이 PC의 bash
    rem = {"name": "FAR", "hops": [], "runs": root, "python": "python3"}
    t2 = TR.Training(srv, _cfg(tmp_path, root, [rem]))
    srv.sent.clear()
    t2.handle(1, {"op": "train_watch", "source": "FAR", "name": "p9w", "rep": 2})
    got = None
    for _ in range(200):
        t2.tick()
        got = next((m for m in srv.sent if m.get("k") == "train_fleet"), None)
        if got:
            break
        time.sleep(0.05)
    assert got is not None and got["n"] == 4 and got["rep"]["i"] == 2
    t2.handle(1, {"op": "train_unwatch"})


def test_fleet_bases_without_real_prefix_map_to_courses(tmp_path):
    """(M7-B, 11-30 ACE p1b4) 학습 쪽 바탕 지도 이름은 "real:"이 빠지기도 한다('iv2026', 'icra2023_short' ...). 그래도 코스에
    맞아야 그 지도의 차가 보이고 위아래로 지도를 바꿀 수 있다."""
    lib = LIB.Library()
    got = [[c["id"] for c in TR.courses_of(lib, [b])] for b in
           ["real:icra2022+duct", "iv2026", "icra2025", "pnu2025", "iccas2024", "iv2024", "cdc2024", "icra2023_short",
            "real:iv2026+smooth"]]
    assert got == [["icra2022"], ["iv2026"], ["icra2025"], ["pnu2025"], ["iccas2024"], ["iv2024"], ["cdc2024"],
                   ["icra2023-short"], ["iv2026"]]
    root = str(tmp_path / "runs")
    _fake_runs(root, "p9b")
    f = _write_fleet(os.path.join(root, "p9b"), bases=("real:korea26_scan+duct", "iv2024"))
    w = TR.FleetWatch(1, "local", "p9b", root, None, 2, "iv2024")
    w.poll_local()
    m = TR.fleet_message(lib, w, f)
    assert [c["id"] for c in m["courses"]] == ["kr26-hall", "iv2024"] and m["course"] == "iv2024" and list(m["idx"]) == [3, 4]
    w.close()


def _loop_alive(d):
    """그 실행 폴더를 보는 원격 고리(python -c ... <폴더>)가 아직 도는가."""
    import subprocess
    out = subprocess.run(["pgrep", "-f", "live_fleet.want.*" + os.path.basename(d)], capture_output=True, text=True).stdout
    return bool(out.strip())


def test_fleet_remote_loop_ends_with_viewer(tmp_path, monkeypatch):
    """(M7-B, 11-30 ACE에서 찾음) 원격 고리는 보는 쪽이 끝나면 끝나고 want를 지운다: 그만 보기(표준 입력 끝) /
    살려 두는 줄이 FLEET_IDLE_S 동안 없음. 예전 고리는 ssh를 끊어도 남아 want를 계속 고쳐 써 학습이 보는 사람 없이 내보냈다."""
    root = str(tmp_path / "runs")
    name = "p9loop" + str(os.getpid())
    _fake_runs(root, name)
    d = os.path.join(root, name)
    _write_fleet(d)
    rem = {"name": "FAR", "hops": [], "runs": root, "python": "python3"}
    srv = _Srv()
    t = TR.Training(srv, _cfg(tmp_path, root, [rem]))
    t.handle(1, {"op": "train_watch", "source": "FAR", "name": name, "rep": 2})
    for _ in range(100):
        t.tick()
        if os.path.exists(os.path.join(d, "live_fleet.want")) and any(m.get("k") == "train_fleet" for m in srv.sent):
            break
        time.sleep(0.05)
    assert os.path.exists(os.path.join(d, "live_fleet.want")) and _loop_alive(d)
    t.handle(1, {"op": "train_unwatch"})
    for _ in range(80):
        if not _loop_alive(d):
            break
        time.sleep(0.05)
    assert not _loop_alive(d), "그만 보면 원격 고리도 끝남"
    assert not os.path.exists(os.path.join(d, "live_fleet.want")), "끝날 때 want를 지움(학습이 바로 쉼)"
    # 보는 쪽이 살려 두는 줄을 보내지 않으면(ssh가 끊겼는데 끝을 못 건넨 경우) idle 초 뒤 스스로 끝남
    monkeypatch.setattr(TR, "FLEET_IDLE_S", 1.0)
    w = TR.FleetWatch(1, "FAR", name, "", rem)
    for _ in range(60):
        if _loop_alive(d):
            break
        time.sleep(0.05)
    assert _loop_alive(d)
    for _ in range(80):
        if not _loop_alive(d):
            break
        time.sleep(0.05)
    assert not _loop_alive(d), "살려 두는 줄이 없으면 끝남"
    w.close()


def test_live_fleet_maps_variant_cars_onto_base():
    """변형 지도(+warp)의 차는 바탕 지도의 같은 진행 비율·같은 옆 거리로 옮겨 적는다(한 판의 차가 지도 하나에 겹침)."""
    import torch
    from f1sim.learn.live_fleet import LiveFleet

    class TB:
        tracks = [type("T", (), {"name": "real:a"})(), type("T", (), {"name": "real:a+warp0"})()]
        n = 400
        th = torch.linspace(0, 2 * 3.14159265, n + 1)[:-1]
        cl = torch.stack([torch.stack([10 * torch.cos(th), 10 * torch.sin(th)], 1),
                          torch.stack([11 * torch.cos(th), 11 * torch.sin(th)], 1)])            # 변형 = 10 % 큼
        seg = torch.roll(cl, -1, 1) - cl
        cl_tangent = seg / seg.norm(dim=2, keepdim=True)
        cl_s = torch.cat([torch.zeros(2, 1), torch.cumsum(seg.norm(dim=2), 1)[:, :-1]], 1)
        length = seg.norm(dim=2).sum(1)
        n_cl = n

        def pose_at_s(self, s, tid):
            L = self.length[tid]
            s = s % L
            idx = (torch.searchsorted(self.cl_s[tid], s[:, None], right=True) - 1).clamp(0, self.n_cl - 1)[:, 0]
            ar = torch.arange(s.shape[0])
            p, t = self.cl[tid, idx], self.cl_tangent[tid, idx]
            return p + t * (s - self.cl_s[tid][ar, idx])[:, None], torch.atan2(t[:, 1], t[:, 0])

    class Sim:
        track = TB()
        tid = torch.tensor([0, 1])
        cl_idx = torch.tensor([100, 100])
        s = torch.stack([TB.cl_s[0, 100], TB.cl_s[1, 100]])
        state = torch.zeros(2, 8)
        contact_counts = torch.zeros(2, 6, dtype=torch.long)
    st = Sim.state
    st[0, :2] = TB.cl[0, 100] * 1.02                     # 바탕 지도: 중심선 바깥 0.2 m
    st[1, :2] = TB.cl[1, 100] * (1 + 0.2 / 11)           # 변형 지도: 같은 자리(비율), 바깥 0.2 m
    st[:, 2] = torch.atan2(TB.cl_tangent[:, 100, 1], TB.cl_tangent[:, 100, 0])

    class Env:
        sim = Sim()
        procedural = None
        cfg = type("C", (), {"vehicle": type("V", (), {"length": 0.58, "width": 0.31})()})()
    import tempfile
    d = tempfile.mkdtemp()
    fl = LiveFleet(Env(), d, torch.tensor([0, 1]))
    open(os.path.join(d, "live_fleet.want"), "w").write('{"rep": 0}')
    fl.record(3)
    from f1sim.learn.live_fleet import read
    f = read(open(os.path.join(d, "live_fleet.bin"), "rb").read())
    assert list(f["flags"]) == [4, 0] and list(f["base"]) == [0, 0]
    assert abs(f["x"][1] - f["x"][0]) < 0.05 and abs(f["y"][1] - f["y"][0]) < 0.05      # 같은 자리로 겹침
    assert abs(f["yaw"][1] - f["yaw"][0]) < 0.02


# ------------------------------------------------------------------ 4차 설계(훈련 화면 05~10)
def test_summary_recent_means_eta_parent_gpu_and_score_rows(tmp_path):
    """(4차 설계 §2) 분당 바퀴·속도 = 최근 5 업데이트 평균, 업데이트당 = 최근 20의 (굴리기 + 갱신) 평균, 남은 시간 = 남은
    업데이트 × 그것(도는 실행만), 부모 = 이어 받은 체크포인트 경로, GPU = 실행 기록 둘째 줄, 채점 줄 = 목록·추이·비교가 쓰는 열."""
    root = str(tmp_path / "runs")
    d = _fake_runs(root, "p9k", updates=100, upd=30)
    with open(os.path.join(root, "p9k.log"), "w") as f:
        f.write("질문: x\ncode: abc world: w.json gpus: 2 envs: 1536 init: /r/p1runs/p9p/plan_u200.pt\n")
    a = json.load(open(os.path.join(d, "args.json")))
    a["args"]["init"] = "/r/p1runs/p9p/plan_u200.pt"
    json.dump(a, open(os.path.join(d, "args.json"), "w"))
    with open(os.path.join(d, "progress.jsonl"), "a") as f:
        for u in range(31, 41):
            f.write(json.dumps({"update": u, "speed": 2.0, "laps_per_min": 4.0, "t_roll": 60.0, "t_upd": 30.0}) + "\n")
    s = TS.summary(root, "p9k")
    assert s["status"] == "running" and s["update"] == 40
    assert abs(s["laps_per_min_5"] - 4.0) < 1e-9 and abs(s["speed_5"] - 2.0) < 1e-9
    assert abs(s["sec_per_update"] - 90.0) < 1e-9 and abs(s["eta_s"] - 60 * 90.0) < 1e-6
    assert s["parent"] == {"name": "p9p", "update": 200} and s["gpu"] == 2
    assert s["score_rows"] == [{"update": 50.0, "condition": "real", "clean_streak_laps": 3.5, "no_hard_session_share": 0.2,
                                "rehit_ratio": 12.0, "best_lap_s": 8.1}]


def test_list_baselines_run_cache_and_downloaded(tmp_path, monkeypatch):
    """(4차 설계 §2·§5) 목록에 기준선, 원격 실행 자세히는 디스크에 남아 서버를 다시 띄워도 닿지 않을 때 보이고, 받아 둔 지점을 안다."""
    root = str(tmp_path / "runs")
    _fake_runs(root)
    rroot = str(tmp_path / "remote_runs")
    _fake_runs(rroot, "r1a")
    monkeypatch.setattr(TR, "CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(TR, "DOWNLOADS", str(tmp_path / "dl"))
    os.makedirs(tmp_path / "dl" / "FAR" / "r1a")
    open(tmp_path / "dl" / "FAR" / "r1a" / "plan_u50.pt", "wb").write(b"x")
    rem = {"name": "FAR", "hops": [], "runs": rroot, "python": "python3"}
    srv = _Srv()
    t = TR.Training(srv, _cfg(tmp_path, root, [rem]))
    t.handle(1, {"op": "train_list"})
    first = srv.sent[-1]
    assert [b["name"] for b in first["baselines"]] == ["hs43b u900", "scan31b u475"]
    t.handle(1, {"op": "train_run", "source": "FAR", "name": "r1a"})
    for _ in range(200):
        t.tick()
        if not t.jobs:
            break
        time.sleep(0.05)
    t.tick()
    runs = [m for m in srv.sent if m.get("k") == "train_run"]
    assert runs and runs[-1]["run"]["name"] == "r1a" and runs[-1]["run"]["downloaded"] == [50]
    assert os.path.isfile(t._run_cache_path("FAR", "r1a"))
    # 다시 띄운 서버, 원격이 닿지 않음: 디스크의 자세히를 stale로
    srv2 = _Srv()
    t2 = TR.Training(srv2, _cfg(tmp_path, root, [dict(rem, python="false")]))
    t2.handle(1, {"op": "train_run", "source": "FAR", "name": "r1a"})
    st = [m for m in srv2.sent if m.get("k") == "train_run"]
    assert st and st[0]["stale"] is True and st[0]["run"]["series"]["update"][:2] == [1, 2]


def test_stop_local_only_the_runs_own_training(tmp_path, monkeypatch):
    """(4차 설계 06 '멈춤') 이 PC 실행만, pid 파일의 프로세스가 그 실행의 plan_rl일 때만 멈춘다(다른 프로세스는 건드리지 않음)."""
    import subprocess
    import sys
    root = str(tmp_path / "runs")
    _fake_runs(root, "p9s")
    srv = _Srv()
    t = TR.Training(srv, _cfg(tmp_path, root))
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        open(os.path.join(root, "p9s.pid"), "w").write(str(p.pid))
        with pytest.raises(LIB.LibraryError):
            t.stop_local("p9s")                       # sleep 프로세스: 그 실행의 학습이 아님
        assert p.poll() is None
        with pytest.raises(LIB.LibraryError):
            t.handle(1, {"op": "train_stop", "source": "FAR", "name": "p9s"})
    finally:
        p.kill()
        p.wait()
    fake = tmp_path / "plan_rl.py"
    fake.write_text("import time\ntime.sleep(30)\n")
    other = subprocess.Popen([sys.executable, str(fake), "--name", "p9s", "--runs", str(tmp_path / "elsewhere")])
    try:                                              # 같은 이름이라도 다른 실행 폴더의 학습은 끝내지 않음
        time.sleep(0.3)
        open(os.path.join(root, "p9s.pid"), "w").write(str(other.pid))
        with pytest.raises(LIB.LibraryError):
            t.stop_local("p9s")
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()
    q = subprocess.Popen([sys.executable, str(fake), "--name", "p9s", "--runs", root])
    try:
        time.sleep(0.3)
        open(os.path.join(root, "p9s.pid"), "w").write(str(q.pid))
        t.handle(1, {"op": "train_stop", "source": "local", "name": "p9s"})
        q.wait(timeout=5)
        assert q.returncode != 0 and srv.sent[-2]["state"] == "stopped"
    finally:
        if q.poll() is None:
            q.kill()


def test_rules_rehit_extra_and_lpm_trend_read_as_written(tmp_path, monkeypatch):
    """(11-30 PM, 대회 규칙 기준 점수) 원격 채점기가 쓰는 형식 그대로: <실행>/rules.tsv와 rq_<실행>/rules.tsv(같은 update는 실행
    폴더의 것, 실패 줄은 뺌), 기준선 = rq_*/rules.tsv의 이름 줄, 재접촉 = <실행>.rehit/<u>.json, 120 s 덧붙임 = scores_extra.tsv,
    분당 바퀴 추이 = 진행 기록 5 업데이트 평균."""
    root = str(tmp_path / "runs")
    _fake_runs(root, "p9r", upd=30)
    head = ("update\tsessions\tfull_autonomy_pct\tq1_pass_pct\tq1_time_med_s\tq2_pass_pct\tq2_time_med_s\t"
            "q2_box_contacts_per_session\tq3_best_lap_med_s\tq3_best_lap_min_s\tstages_3/2/1/0_pct\tunfinished\n")
    os.makedirs(os.path.join(root, "rq_p9r"))
    open(os.path.join(root, "rq_p9r", "rules.tsv"), "w").write(
        head + "300\t128\t91 [85-96]\t100 [100-100]\t28.0\t86 [79-92]\t27.3\t2.41\t8.54 [8.49-8.59]\t8.11\t86/0/14/0\t0\n")
    open(os.path.join(root, "p9r", "rules.tsv"), "w").write(
        head + "400\t128\t95 [90-99]\t100 [100-100]\t27.0\t90 [84-95]\t26.0\t1.20\t8.40 [8.35-8.45]\t8.00\t90/0/10/0\t0\n"
        "500\tFAILED (see x.log)\n")
    os.makedirs(os.path.join(root, "rq_scan31b"))
    open(os.path.join(root, "rq_scan31b", "rules.tsv"), "w").write(
        head + "scan31b_u475\t128\t98 [96-100]\t100 [100-100]\t23.3\t89 [84-94]\t24.6\t4.56\t7.72 [7.70-7.80]\t7.28\t89/0/11/0\t0\n")
    os.makedirs(os.path.join(root, "p9r.rehit"))
    json.dump({"rate": 0.227, "lo": 0.17, "hi": 0.29, "pairs": 203, "rehits": 46, "sessions": 1024, "clean_rate": 0.01,
               "ratio": 20.0}, open(os.path.join(root, "p9r.rehit", "400.json"), "w"))
    open(os.path.join(root, "p9r", "scores_extra.tsv"), "w").write(
        "update\tmap\tbox_contacts_per_session\tstall5_session_pct\n50\tifac\t0.84\t10.2\n")
    s = TS.summary(root, "p9r")
    rr = sorted(s["rules_rows"], key=lambda r: r["update"])
    assert [r["update"] for r in rr] == [300.0, 400.0]
    assert rr[0]["autonomy_pct"] == 91.0 and rr[0]["q2_box_contacts"] == 2.41 and rr[0]["q3_best_lap_med_s"] == 8.54
    assert s["rehit"]["400"]["sessions"] == 1024 and s["rehit"]["400"]["pairs"] == 203
    assert s["extra_rows"] == [{"update": 50.0, "map": "ifac", "box_contacts": 0.84, "stall5_pct": 10.2}]
    assert s["lpm_trend"][0][0] == 1 and s["lpm_trend"][-1][0] == 30 and len(s["lpm_trend"]) <= 61
    assert abs(s["lpm_trend"][-1][1] - sum(u / 50 for u in range(26, 31)) / 5) < 1e-3
    b = TS.rules_baselines(root)
    assert [x["update"] for x in b] == ["scan31b_u475"]
    monkeypatch.setattr(TR, "CACHE", str(tmp_path / "cache"))
    srv = _Srv()
    t = TR.Training(srv, _cfg(tmp_path, root))
    rb = [x for x in t.baselines(None) if x["condition"] == "rules"]
    assert rb == [{"name": "scan31b u475", "condition": "rules", "car": "", "map": "kr26-hall", "box": 4.56, "stall": 2.0, "best": 7.72,
                   "sessions": 128.0}]
