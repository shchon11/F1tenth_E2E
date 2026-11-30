"""실행기 자동 갱신 시험(12-01): 훈련 허브가 배포한 판을 tenth-launch가 시작할 때 받아 바꿔 다는지.

진짜 실행기(packaging/tenth/tenth_launch.py)를 임시 설치 폴더에 두고 `tenth-launch update`를 따로 돌린다(창 없음). 허브는 진짜
hub.py(127.0.0.1), 묶음은 진짜 publish.py가 만든다. 서버 모듈 확인(tenth_boot --check)은 작은 대역으로 바꾼다(진짜는 한 시험만).
같은 판 / 다른 판(사용자 파일·로그·자료 보존, 서버 자료, 상자 경로, 되돌리기) / 허브 없음 / 받다 끊김(이어받기) / sha256 다름 /
파이썬 요구 모자람 / 앱이 열려 있음 / 꺼 둠 / 허브 PC 기본값 / 새 판 서버 모듈이 읽히지 않음 / 조각 크기(TCP_MAXSEG).
실행: python3 game/tools/tenth.py test
"""
import fcntl
import http.server
import importlib.util
import json
import os
import shutil
import site
import socket
import subprocess
import sys
import threading

import pytest

from f1sim.server import hub as HUB

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
PKG = os.path.join(REPO, "packaging", "tenth")
_spec = importlib.util.spec_from_file_location("tenth_publish", os.path.join(PKG, "publish.py"))
PUB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PUB)
_lspec = importlib.util.spec_from_file_location("tenth_launch_copy", os.path.join(PKG, "tenth_launch.py"))
L = importlib.util.module_from_spec(_lspec)      # 화면 문구(NOTE_*)를 시험이 같은 값으로 읽게
_lspec.loader.exec_module(L)

STUB_BOOT = """import sys
if sys.argv[1:2] == ["--check"]:
    import os
    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "BROKEN")):
        print("ImportError: cannot import name 'x' from 'f1sim.server'")
        raise SystemExit(1)
    print("TENTH_CHECK_OK stub")
    raise SystemExit(0)
raise SystemExit("stub")
"""


def _build(root, commit, built, extra=None, requires=None, real_server=False, broken=False):
    """가짜 설치본 폴더(빌드 결과 꼴): 진짜 실행기 + VERSION + REQUIRES + MANIFEST."""
    d = os.path.join(root, f"dist_{commit}")
    os.makedirs(os.path.join(d, "server"))
    shutil.copy(os.path.join(PKG, "tenth_launch.py"), os.path.join(d, "tenth-launch"))
    os.chmod(os.path.join(d, "tenth-launch"), 0o755)
    for n, body in (("tenth.x86_64", "#!/bin/sh\nexit 0\n"), ("tenth.pck", "PCK " + commit)):
        with open(os.path.join(d, n), "w") as f:
            f.write(body)
    os.chmod(os.path.join(d, "tenth.x86_64"), 0o755)
    if real_server:
        shutil.copy(os.path.join(PKG, "server_boot.py"), os.path.join(d, "server", "tenth_boot.py"))
        shutil.copytree(os.path.join(REPO, "f1sim", "f1sim"), os.path.join(d, "server", "f1sim"),
                        ignore=shutil.ignore_patterns("__pycache__", "tests", "*.pyc"))
    else:
        with open(os.path.join(d, "server", "tenth_boot.py"), "w") as f:
            f.write(STUB_BOOT)
        os.makedirs(os.path.join(d, "server", "f1sim"))
        open(os.path.join(d, "server", "f1sim", "__init__.py"), "w").close()
        if broken:
            open(os.path.join(d, "server", "BROKEN"), "w").close()
    files = {"library/courses/hall.course.yaml": "id: hall\nlayouts: {saved: {bank: /data/compbench/banks/hall}}\n",
             "library/cars/base.car.yaml": "id: base\n", "library/training.yaml": "remote: []\n"}
    files.update(extra or {})
    for rel, body in files.items():
        p = os.path.join(d, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(body)
    with open(os.path.join(d, "VERSION"), "w") as f:
        f.write(f"commit {commit}\nsource head\nbuilt {built}\n")
    with open(os.path.join(d, "REQUIRES.json"), "w") as f:
        json.dump(requires if requires is not None else {"python": "3.8", "packages": {"PyYAML": ""}}, f)
    PUB.write_app_manifest(d)
    return d


@pytest.fixture
def env(tmp_path):
    """허브(127.0.0.1) + 이 PC에 깔린 옛 판(사용자 파일·로그·자료 포함) + 설정."""
    hub = HUB.Hub(cfg={"local": [], "remote": []}, hub_cfg={"name": "hubpc", "period_s": 30},
                  cache=str(tmp_path / "hubcache"))
    srv = HUB.serve(hub, "127.0.0.1", 0, check_bind=False)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    old = _build(str(tmp_path), "aaaa00000001", "2026-11-30 10:00:00")
    apps = tmp_path / "apps"
    app = str(apps / "TENTH")
    shutil.copytree(old, app)
    # 그 PC에서 생긴 것: 로그·잠금·자료(설치본 안 기본 자료), 사용자 코스·차, 고친 출발선(빌드가 바꾸지 않은 파일)
    for rel, body in (("logs/launcher.log", "old log\n"), ("data/results/r1.json", "{}"),
                      ("library/courses_user/mine.course.yaml", "id: mine\n"),
                      ("library/cars/my-car.car.yaml", "id: my-car\n")):
        p = os.path.join(app, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(body)
    with open(os.path.join(app, "library", "cars", "base.car.yaml"), "w") as f:
        f.write("id: base\nstart: {x: 1.0}\n")                    # 사용자가 고친 실은 파일
    home = tmp_path / "home"
    (home / ".config" / "tenth").mkdir(parents=True)
    sh = tmp_path / "server_home"
    sh.mkdir()
    cfg = home / ".config" / "tenth" / "config.yaml"

    def write_cfg(hub_url=url, auto="true", server_home=str(sh)):
        with open(cfg, "w") as f:
            f.write(f"python: {sys.executable}\nlibrary: {app}/library\ndata: {tmp_path}/data\nlog_dir: {app}/logs\n"
                    f"server_home: \"{server_home}\"\ntraining_hub: \"{hub_url}\"\n"
                    + (f"auto_update: {auto}\n" if auto is not None else ""))
    write_cfg()

    def run(*args, timeout=180):
        # 홈을 임시로 바꿔도 파이썬 사용자 패키지(torch가 ~/.local에 있을 수 있음)는 진짜 것(실행기·서버도 그렇게 돎)
        e = dict(os.environ, TENTH_CONFIG=str(cfg), HOME=str(home), PYTHONUSERBASE=site.getuserbase())
        e.pop("TENTH_UPDATE_DONE", None)
        r = subprocess.run([sys.executable, os.path.join(app, "tenth-launch")] + list(args), env=e, capture_output=True,
                           text=True, timeout=timeout)
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        return (json.loads(lines[-1]) if lines else {}), r

    def publish(dist, data=None):
        return PUB.build_bundle(dist, hub.app_dir(), level=1, data=data or [])

    yield dict(hub=hub, url=url, srv=srv, app=app, apps=str(apps), old=old, tmp=str(tmp_path), sh=str(sh),
               home=str(home), cfg=str(cfg), write_cfg=write_cfg, run=run, publish=publish)
    srv.shutdown()


def _ver(app):
    return open(os.path.join(app, "VERSION")).read().split("\n")[0]


def _unchanged(e):
    assert _ver(e["app"]) == "commit aaaa00000001"
    assert open(os.path.join(e["app"], "library", "courses_user", "mine.course.yaml")).read() == "id: mine\n"
    assert not os.path.exists(os.path.join(e["apps"], ".TENTH-new"))
    assert not os.path.exists(os.path.join(e["apps"], ".TENTH-prev"))


def test_same_version_no_download(env):
    env["publish"](env["old"])
    res, r = env["run"]("update")
    assert res["state"] == "same", r.stderr
    _unchanged(env)
    assert not os.listdir(os.path.join(env["apps"], ".TENTH-update")) if os.path.isdir(
        os.path.join(env["apps"], ".TENTH-update")) else True


def test_new_version_installs_and_keeps_user_files(env):
    src = os.path.join(env["tmp"], "ckpt.pt")
    with open(src, "wb") as f:
        f.write(os.urandom(300_000))
    new = _build(env["tmp"], "bbbb00000002", "2026-11-30 12:00:00",
                 extra={"library/courses/new.course.yaml": "id: new\n"})
    doc = env["publish"](new, data=[(src, "f1sim_runs/pick/plan_u1.pt")])
    dry, _ = env["run"]("update", "--dry-run")
    assert dry["state"] == "dry" and dry["to"] == doc["id"]
    assert _ver(env["app"]) == "commit aaaa00000001"
    res, r = env["run"]("update")
    assert res["state"] == "installed", r.stderr
    app = env["app"]
    assert _ver(app) == "commit bbbb00000002" and res["now"] == doc["id"]
    assert os.path.isfile(os.path.join(app, "library", "courses", "new.course.yaml"))
    # 사용자 파일(코스·차), 사용자가 고친 실은 파일(빌드가 안 바꿈), 로그·자료는 그대로
    assert open(os.path.join(app, "library", "courses_user", "mine.course.yaml")).read() == "id: mine\n"
    assert open(os.path.join(app, "library", "cars", "my-car.car.yaml")).read() == "id: my-car\n"
    assert "start" in open(os.path.join(app, "library", "cars", "base.car.yaml")).read()
    assert open(os.path.join(app, "data", "results", "r1.json")).read() == "{}"
    assert "old log" in open(os.path.join(app, "logs", "launcher.log")).read()
    # 상자 경로는 그 PC의 server_home/banks로, 서버 자료는 server_home에
    assert os.path.join(env["sh"], "banks") in open(os.path.join(app, "library", "courses", "hall.course.yaml")).read()
    assert open(os.path.join(env["sh"], "f1sim_runs", "pick", "plan_u1.pt"), "rb").read() == open(src, "rb").read()
    # 앞 판은 옆에 남고, 받은 묶음·임시 폴더는 치움
    prev = os.path.join(env["apps"], ".TENTH-prev")
    assert _ver(prev) == "commit aaaa00000001"
    assert not os.path.exists(os.path.join(env["apps"], ".TENTH-new"))
    assert not [f for f in os.listdir(os.path.join(env["apps"], ".TENTH-update")) if f.endswith(".part")]
    # 다시 열면 같은 판
    again, _ = env["run"]("update")
    assert again["state"] == "same"
    # 손으로 되돌리기: 옛 판 + 로그·자료 그대로, 되돌린 판은 다시 받지 않음(bad)
    rb, r = env["run"]("rollback")
    assert rb["state"] == "rolled_back", r.stderr
    assert _ver(app) == "commit aaaa00000001"
    assert open(os.path.join(app, "data", "results", "r1.json")).read() == "{}"
    bad, _ = env["run"]("update")
    assert bad["state"] == "bad" and bad["note"] == L.NOTE_BAD


def test_no_hub_keeps_current(env):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()                                                     # 아무도 듣지 않는 주소
    env["write_cfg"](hub_url=f"http://127.0.0.1:{port}")
    res, r = env["run"]("update")
    assert res["state"] == "failed" and res["note"] == L.NOTE_FAIL, r.stderr
    _unchanged(env)


def test_hub_without_publish(env):
    res, _ = env["run"]("update")
    assert res["state"] == "none" and res["note"] == ""
    _unchanged(env)


class _Half(http.server.BaseHTTPRequestHandler):
    """앞 절반만 보내고 끊는 허브(받다 끊김)."""
    doc = None
    path_ = None

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/v1/app/bundle"):
            data = open(self.path_, "rb").read()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data[: len(data) // 2])
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)
            return
        b = json.dumps({"app": self.doc}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


def test_interrupted_download_resumes(env, monkeypatch):
    big = os.path.join(env["tmp"], "big.bin")
    with open(big, "wb") as f:
        f.write(os.urandom(2_000_000))                            # 압축되지 않는 크기
    new = _build(env["tmp"], "cccc00000003", "2026-11-30 13:00:00")
    doc = env["publish"](new, data=[(big, "f1sim_runs/big.bin")])
    h = type("H", (_Half,), {"doc": doc, "path_": os.path.join(env["hub"].app_dir(), doc["file"])})
    half = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=half.serve_forever, daemon=True).start()
    env["write_cfg"](hub_url=f"http://127.0.0.1:{half.server_address[1]}")
    res, r = env["run"]("update")
    half.shutdown()
    assert res["state"] == "failed" and res["note"] == L.NOTE_FAIL, r.stderr
    assert "끊김" in res["why"]
    _unchanged(env)
    part = os.path.join(env["apps"], ".TENTH-update", doc["sha256"][:16] + ".tar.gz.part")
    have = os.path.getsize(part)
    assert 0 < have < doc["bytes"]
    # 진짜 허브로 다시: 받은 곳부터(Range) 이어받아 끝냄
    ranges = []
    orig = HUB.Handler._bundle

    def spy(self, path):
        ranges.append(self.headers.get("Range"))
        return orig(self, path)
    monkeypatch.setattr(HUB.Handler, "_bundle", spy)
    env["write_cfg"]()
    res, r = env["run"]("update")
    assert res["state"] == "installed", r.stderr
    assert ranges == [f"bytes={have}-"]
    assert _ver(env["app"]) == "commit cccc00000003"


def test_wrong_checksum_rejected(env):
    new = _build(env["tmp"], "dddd00000004", "2026-11-30 14:00:00")
    doc = env["publish"](new)
    d = env["hub"].app_dir()
    fake = "0" * 64
    shutil.copy(os.path.join(d, doc["file"]), os.path.join(d, f"bundle-{fake[:16]}.tar.gz"))
    doc = dict({k: v for k, v in doc.items() if not k.startswith("_")}, sha256=fake)
    with open(os.path.join(d, "latest.json"), "w") as f:
        json.dump(doc, f)
    res, r = env["run"]("update")
    assert res["state"] == "failed" and "sha256" in res["why"], r.stderr
    _unchanged(env)
    assert not [f for f in os.listdir(os.path.join(env["apps"], ".TENTH-update")) if f.endswith(".part")]


def test_python_requirements_block(env):
    new = _build(env["tmp"], "eeee00000005", "2026-11-30 15:00:00",
                 requires={"python": "3.8", "packages": {"torch": "99.0", "no-such-package-tenth": ""}})
    env["publish"](new)
    res, r = env["run"]("update")
    assert res["state"] == "blocked", r.stderr
    assert res["note"].startswith(L.NOTE_NEEDS % "") and "torch 99.0 이상 (지금" in res["note"]
    assert "no-such-package-tenth (없음)" in res["note"]
    _unchanged(env)
    assert not os.path.isdir(os.path.join(env["apps"], ".TENTH-update")) or not os.listdir(
        os.path.join(env["apps"], ".TENTH-update"))


def test_broken_server_modules_not_installed(env):
    new = _build(env["tmp"], "ffff00000006", "2026-11-30 16:00:00", broken=True)
    env["publish"](new)
    res, r = env["run"]("update")
    assert res["state"] == "failed" and "서버 모듈" in res["why"], r.stderr
    _unchanged(env)


def test_running_app_not_replaced(env):
    new = _build(env["tmp"], "abab00000007", "2026-11-30 17:00:00")
    env["publish"](new)
    os.makedirs(os.path.join(env["app"], "run"), exist_ok=True)
    fd = os.open(os.path.join(env["app"], "run", "launcher.lock"), os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)                  # 앱이 열려 있음(실행기가 쥔 잠금)
    try:
        res, _ = env["run"]("update")
    finally:
        os.close(fd)
    assert res["state"] == "running"
    _unchanged(env)
    res, _ = env["run"]("update")                                  # 닫은 뒤 다음 실행에서 바뀜
    assert res["state"] == "installed"


def test_off_and_hub_pc_default(env):
    new = _build(env["tmp"], "acac00000008", "2026-11-30 18:00:00")
    env["publish"](new)
    env["write_cfg"](auto="false")
    assert env["run"]("update")[0]["state"] == "off"
    env["write_cfg"](auto=None)                                    # 설정에 없음 + 허브 PC(hub.yaml) -> 꺼짐
    with open(os.path.join(env["home"], ".config", "tenth", "hub.yaml"), "w") as f:
        f.write("bind: 100.64.0.1\n")
    assert env["run"]("update")[0]["state"] == "off"
    os.remove(os.path.join(env["home"], ".config", "tenth", "hub.yaml"))
    assert env["run"]("update")[0]["state"] == "installed"        # 다른 PC는 기본 켬
    _ = env["run"]("--no-update", "update")


def test_real_server_check(env):
    """진짜 tenth_boot --check(새 판의 서버 모듈 전부를 이 파이썬으로 읽음)."""
    new = _build(env["tmp"], "adad00000009", "2026-11-30 19:00:00", real_server=True)
    env["publish"](new)
    res, r = env["run"]("update", timeout=400)
    assert res["state"] == "installed", r.stderr[-2000:]


def test_note_reaches_app(tmp_path, monkeypatch):
    """허브가 닿지 않으면 지금 판으로 띄우고 앱에 한 줄(--update-note)을 넘긴다."""
    spec = importlib.util.spec_from_file_location("tenth_launch_t", os.path.join(PKG, "tenth_launch.py"))
    L = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(L)
    seen = {}

    class FakeProc:
        def __init__(self, name, argv, env, log_path, memory_max="", cwd=""):
            seen[name] = argv
            self.p = type("P", (), {"returncode": 0, "poll": lambda s: 0})()
            self.pid, self.log_path, self.memory_max = 1, log_path, ""

        def alive(self):
            return False

        def stop(self, timeout=0):
            pass

        def text(self):
            return ""
    monkeypatch.setattr(L, "Proc", FakeProc)
    monkeypatch.setattr(L, "check_setup", lambda cfg: "")
    monkeypatch.setattr(L, "start_server", lambda cfg, port, stamp, log: FakeProc("server", [], {}, ""))
    monkeypatch.setattr(L, "wait_ready", lambda srv, t, p=None: ({"device": "cpu"}, ""))
    monkeypatch.setattr(L, "NO_DIALOG", True)
    cfg = dict(L.DEFAULTS, log_dir=str(tmp_path), port=47990, device="cpu")
    log = L.Log(str(tmp_path / "l.log"))
    assert L.cmd_run(cfg, log, L.NOTE_FAIL) == 0
    assert "--update-note=" + L.NOTE_FAIL in seen["app"]
    L.cmd_run(cfg, log, "")
    assert not [a for a in seen["app"] if a.startswith("--update-note")]


def test_hub_mss_clamped(env):
    """허브가 받아들인 연결은 작은 조각(TCP_MSS)을 쓴다: 연구실 PC의 Tailscale-in-WireGuard 길에서 쪼개지지 않게."""
    s = socket.create_connection(("127.0.0.1", env["srv"].server_address[1]))
    try:
        mss = s.getsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG)
    finally:
        s.close()
    assert mss <= HUB.TCP_MSS, mss


def test_new_build_that_does_not_start_rolls_back(env):
    """바꿔 단 판이 첫 실행에서 서버를 띄우지 못하면 앞 판으로 되돌리고, 그 판은 다시 받지 않는다(창 없는 check로)."""
    new = _build(env["tmp"], "aeae00000010", "2026-11-30 20:00:00")
    env["publish"](new)
    with open(env["cfg"], "a") as f:
        f.write("device: cpu\nmin_free_gb: 0\nready_timeout_s: 30\n")
    res, r = env["run"]("check", timeout=300)
    assert r.returncode == 1                                      # 대역 서버는 뜨지 않음(옛 판도)
    log = open(os.path.join(env["app"], "logs", "launcher.log")).read()
    assert "새 판 달음" in log and "되돌림: aeae00000010" in log, log[-3000:]
    assert _ver(env["app"]) == "commit aaaa00000001"
    assert open(os.path.join(env["app"], "data", "results", "r1.json")).read() == "{}"
    assert open(os.path.join(env["app"], "library", "courses_user", "mine.course.yaml")).read() == "id: mine\n"
    again, _ = env["run"]("update")
    assert again["state"] == "bad" and again["note"] == L.NOTE_BAD
