"""M5 서버 시험(PC마다 다른 것, 11-29 연구실 PC에서 ACE "닿지 않음"·빈 목록이던 원인들):
- 경유 대상의 첫 칸이 그 PC 자신이면 건너뜀(연구실 PC의 터널 주소 10.100.0.2),
- 진짜 홈의 ~/.config/tenth/training.yaml이 공용 training.yaml의 remote를 덮어씀,
- ssh subprocess는 서버의 HOME(server_home)이 아니라 진짜 홈으로,
- 없는 이 PC 실행 폴더(/data/p1runs가 없는 PC)는 오류 없이 건너뜀.
실행: python3 game/tools/tenth.py test
"""
import json
import os
import pwd
import socket

import pytest

from f1sim.server import library as LIB
from f1sim.server import train_scan as TS
from f1sim.server import training as TR

ME = pwd.getpwuid(os.getuid())


class _Srv:
    def __init__(self):
        self.lib = LIB.Library()
        self.sent = []
        self.device = "cpu"
        self.catalog = {}

    def send(self, m, cid=None):
        self.sent.append(m)

    def error(self, text, cid=None):
        self.sent.append({"k": "error", "text": text})


COMMON = {"local": [{"path": "/data/p1runs"}],
          "remote": [{"name": "ACE", "hops": ["shchon11@10.100.0.2", "ACE"], "runs": "/data1/x/p1runs", "python": "python"}]}


# ------------------------------------------------------------------ 자기 자신 칸
def test_self_hop_skipped():
    lab = dict(ips={"10.100.0.2", "192.168.0.2", "fd7a:115c:a1e0::23a:646b"}, names={"shchon11-system-product-name"},
               user="shchon11")
    assert TR.self_hop("shchon11@10.100.0.2", **lab)
    assert TR.self_hop("10.100.0.2", **lab)                                   # 사용자 없음 = 지금 사용자
    assert TR.self_hop("shchon11-System-Product-Name", **lab)                 # 호스트 이름(대소문자 무시)
    assert TR.self_hop("[fd7a:115c:a1e0:0::23a:646b]", **lab)                 # IPv6(다른 표기)
    assert not TR.self_hop("other@10.100.0.2", **lab)                         # 다른 사용자로는 의미가 있음: 그대로
    assert not TR.self_hop("ACE", **lab) and not TR.self_hop("shchon11@10.100.0.3", **lab)
    rem = COMMON["remote"][0]
    # 연구실 PC: 첫 칸(자기 자신)을 빼고 바로 ssh ACE
    argv = TR.remote_argv(rem, "echo hi", **lab)
    assert argv == ["ssh"] + TR.SSH_OPTS + ["ACE", "echo hi"]
    assert TR.effective_hops(rem, **lab) == ["ACE"]
    # 이 PC(10.100.0.2가 아님): 그대로 연구실 PC를 거쳐 ACE
    home = dict(ips={"192.168.0.5"}, names={"desk"}, user="shchon11")
    argv = TR.remote_argv(rem, "echo hi", **home)
    assert argv[:-2] == ["ssh"] + TR.SSH_OPTS and argv[-2] == "shchon11@10.100.0.2"
    assert argv[-1].startswith("ssh ") and " ACE " in argv[-1] and argv[-1].endswith("'echo hi'")
    # 대상이 자기 자신뿐이면 이 PC의 셸
    assert TR.remote_argv({"hops": ["shchon11@10.100.0.2"]}, "true", **lab) == ["bash", "-c", "true"]
    # 새 실행 명령(화면에 보이는 것)도 같은 규칙
    assert TR.remote_argv(rem, "bash -s", **lab)[-2:] == ["ACE", "bash -s"]


def test_self_hop_reads_this_pc():
    """이 PC의 실제 주소·이름(/proc, gethostname)으로: 루프백·호스트 이름은 자기 자신, 남의 주소는 아님."""
    ips, names = TR.local_addrs()
    assert "127.0.0.1" in ips
    assert TR.self_hop(f"{ME.pw_name}@127.0.0.1") and TR.self_hop("localhost")
    assert TR.self_hop(f"{ME.pw_name}@{socket.gethostname()}")
    assert not TR.self_hop("203.0.113.9") and not TR.self_hop("ACE")           # 문서용 주소(TEST-NET-3)
    proc = TR._proc_local_ips()
    if os.path.exists("/proc/net/fib_trie"):
        assert "127.0.0.1" in proc
    for ip in proc:                                                           # 이 PC의 주소면 어느 것이든 건너뜀
        assert TR.self_hop(ip)


# ------------------------------------------------------------------ 이 PC 덮어쓰기
def test_pc_override(tmp_path, monkeypatch):
    common = tmp_path / "training.yaml"
    common.write_text(json.dumps(COMMON))
    pc = tmp_path / "pc_training.yaml"
    pc.write_text("schema: tenth.training.pc/1\nremote:\n  - name: ACE\n    hops: [\"ACE\"]\n"
                  "  - name: NEO\n    hops: [\"NEO\"]\n    runs: /n/runs\nlocal: []\n")
    c = TR.load_config(str(common), pc=str(pc))
    ace = next(r for r in c["remote"] if r["name"] == "ACE")
    assert ace["hops"] == ["ACE"] and ace["runs"] == "/data1/x/p1runs" and ace["python"] == "python"   # 준 키만 바뀜
    assert [r["name"] for r in c["remote"]] == ["ACE", "NEO"] and c["local"] == []
    assert "schema" not in c or c.get("schema") != "tenth.training.pc/1"
    # drop: 공용 항목 빼기
    pc.write_text("remote:\n  - name: ACE\n    drop: true\n")
    assert TR.load_config(str(common), pc=str(pc))["remote"] == []
    # 덮어쓰기 파일이 없으면 공용 그대로
    assert TR.load_config(str(common), pc=str(tmp_path / "none.yaml"))["remote"][0]["hops"][0] == "shchon11@10.100.0.2"
    # path를 준 시험은 이 PC 파일을 읽지 않음(이 PC에 덮어쓰기가 있어도 시험이 흔들리지 않게)
    monkeypatch.setenv("TENTH_TRAINING_PC", str(pc))
    assert TR.load_config(str(common))["remote"][0]["name"] == "ACE"
    # 서버 기본(path 없음): 공용 설정 + 이 PC 덮어쓰기
    pc.write_text("remote:\n  - name: ACE\n    hops: [\"ACE\"]\n")
    monkeypatch.setattr(TR, "CONFIG", str(common))
    monkeypatch.setattr(TR, "CACHE", str(tmp_path / "cache"))
    t = TR.Training(_Srv())
    assert t.cfg["remote"][0]["hops"] == ["ACE"] and t.cfg["local"] == [{"path": "/data/p1runs"}]


def test_pc_override_path_is_real_home(monkeypatch, tmp_path):
    """서버는 HOME = server_home으로 돈다. 덮어쓰기 파일은 그래도 진짜 홈(passwd)에서 찾는다."""
    monkeypatch.delenv("TENTH_TRAINING_PC", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "server_home"))
    assert TR.real_home() == ME.pw_dir
    assert TR.pc_config_path() == os.path.join(ME.pw_dir, ".config", "tenth", "training.yaml")


# ------------------------------------------------------------------ ssh는 진짜 홈으로
def test_ssh_uses_real_home(tmp_path, monkeypatch):
    fake = str(tmp_path / "server_home")
    os.makedirs(fake)
    monkeypatch.setenv("HOME", fake)
    env = TR.ssh_env()
    assert env["HOME"] == ME.pw_dir and os.environ["HOME"] == fake                 # 서버 자신의 HOME은 그대로
    # 실제로 띄운 명령이 보는 HOME(원격 읽기와 같은 길: hops 없음 = 이 PC의 셸)
    rem = {"hops": [], "python": "sh -c 'printf \"{\\\"home\\\": \\\"%s\\\"}\\n\" \"$HOME\"' --"}
    assert TR.run_scan_remote(rem, ["list", "/x"]) == {"home": ME.pw_dir}
    # ssh를 부르는 세 곳 모두 env를 넘긴다
    seen = []

    class _R:
        returncode = 0
        stdout = "{}\n"
        stderr = b""

    def fake_run(argv, **kw):
        seen.append(("run", argv, kw.get("env")))
        return _R()

    class _P:
        def __init__(self, argv, **kw):
            seen.append(("popen", argv, kw.get("env")))
            self.stdout = iter(())
            self.stdin = None

        def terminate(self):
            pass

    monkeypatch.setattr(TR.subprocess, "run", fake_run)
    monkeypatch.setattr(TR.subprocess, "Popen", _P)
    far = {"name": "FAR", "hops": ["u@203.0.113.9", "ACE"], "runs": "/r", "python": "python3"}
    TR.run_scan_remote(far, ["list", "/r"])
    TR.fetch_remote_file(far, "/r/a/plan_u5.pt", str(tmp_path / "dl" / "plan_u5.pt"))
    w = TR.FleetWatch(1, "FAR", "a", "", far)
    w.close()
    assert [s[0] for s in seen] == ["run", "run", "popen"]
    for kind, argv, e in seen:
        assert argv[0] == "ssh" and argv[-2] == "u@203.0.113.9", (kind, argv)
        assert e is not None and e["HOME"] == ME.pw_dir, kind


# ------------------------------------------------------------------ 없는 이 PC 실행 폴더
def test_missing_local_folder(tmp_path, monkeypatch):
    missing = str(tmp_path / "no" / "p1runs")
    assert TS.runs(missing) == [] and TS.runs("") == []
    p = tmp_path / "training.yaml"
    p.write_text(json.dumps({"local": [{"path": missing}, {"path": ""}, {}], "remote": [], "baselines": []}))
    monkeypatch.setattr(TR, "CACHE", str(tmp_path / "cache"))
    srv = _Srv()
    t = TR.Training(srv, str(p))
    assert t.local_runs() == []
    t.handle(1, {"op": "train_list"})
    m = srv.sent[-1]
    assert m["sources"][0]["id"] == "local" and m["sources"][0]["runs"] == []
    t.handle(1, {"op": "train_new"})
    assert srv.sent[-1]["inits"][0]["name"] == "없음"
    assert t._local_root("p9x") == ""
    with pytest.raises(LIB.LibraryError):
        t.handle(1, {"op": "train_run", "source": "local", "name": "p9x"})
    assert TR.courses_of(srv.lib, []) == []
    # 읽는 사이 지워진 실행 하나는 빼고 나머지
    root = tmp_path / "runs"
    for nm in ("ok", "gone"):
        (root / nm).mkdir(parents=True)
        (root / nm / "progress.jsonl").write_text(json.dumps({"update": 3}) + "\n")
    real = TS.summary

    def flaky(r, name, now=None, **kw):
        if name == "gone":
            raise FileNotFoundError(name)
        return real(r, name, now, **kw)
    monkeypatch.setattr(TS, "summary", flaky)
    assert [r["name"] for r in TS.runs(str(root))] == ["ok"]
