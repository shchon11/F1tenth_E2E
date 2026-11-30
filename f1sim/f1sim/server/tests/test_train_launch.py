"""새 훈련 띄우기(12-01): 경로의 끊긴 칸, 실행 스크립트(가짜 학습으로), 살아 있는지 확인, 예상 메모리, GPU 상태 읽기.
진짜 학습은 띄우지 않는다(가짜 파이썬이 progress.jsonl 첫 줄을 쓰고 잠깐 산다)."""
import json
import os
import stat
import time

import pytest

from f1sim.server import train_launch as TL

FAKE_PY = """#!/bin/bash
# 가짜 학습: 인자에서 --runs, --name을 읽어 첫 update 줄을 쓰고 잠깐 산다(MODE=die면 첫 update 전에 끝남).
# 구성 p1_m2에 --plan-hit-share를 주면 진짜 학습처럼 거절(--check-args면 검사만, 아니면 시작하자마자 끝남).
CHECK=""; HIT=""
while [ $# -gt 0 ]; do case "$1" in --runs) R=$2; shift;; --name) N=$2; shift;; --recipe) RC=$2; shift;;
  --check-args) CHECK=1;; --plan-hit-share) HIT=$2; shift;; esac; shift; done
if [ "$RC" = p1_m2 ] && [ -n "$HIT" ]; then
  echo "--recipe p1_m2 sets --plan-hit-share = 0.025; the command line gave $HIT (leave it to the recipe)" >&2; exit 1
fi
[ -n "$CHECK" ] && { echo '{"ok": true}'; exit 0; }
echo "plan_rl fake start $N"
if [ "$MODE" = die ]; then echo "Traceback: boom"; exit 1; fi
sleep 0.5; mkdir -p "$R/$N"; echo '{"update": 1, "laps_per_min": 0.1}' > "$R/$N/progress.jsonl"
sleep 30
"""


def _fake(tmp_path, mode=""):
    code = tmp_path / "code"
    (code / "f1sim" / "f1sim" / "learn" / "configs").mkdir(parents=True)
    (code / "f1sim" / "f1sim" / "learn" / "configs" / "w.json").write_text("{}")
    py = tmp_path / "fakepy"
    py.write_text(FAKE_PY)
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    runs = tmp_path / "runs"
    env = {"NAME": "t1", "RECIPE": "p1_m1", "WORLD": "w.json", "CODE": str(code), "RUNS": str(runs), "GPU": "0", "ENVS": "16",
           "PY": str(py), "QUESTION": "질문: 시험", "ARGS": "--x 1", "UPDATES": "1"}
    return env, runs


def test_unreachable_hop_named():
    rem = {"name": "ACE", "hops": ["nobody@host.invalid", "ACE"], "hop_names": ["연구실 PC", "ACE"]}
    with pytest.raises(TL.Unreachable) as e:
        TL.run_on(rem, "echo hi", hops=["nobody@host.invalid", "ACE"], timeout=20)
    assert e.value.at == "연구실 PC" and str(e.value).startswith("연구실 PC 연결 안 됨")


def test_nested_markers_and_local():
    argv = TL.nested_argv(["a@x", "B"], "echo hi")
    assert argv[0] == "ssh" and "BatchMode=yes" in argv and argv[-2] == "a@x"
    assert "__HOP0__" in argv[-1] and "__HOP1__" in argv[-1] and "ssh" in argv[-1]
    assert TL.run_on(None, "echo __HOP0__; echo ok") == "ok"          # 이 PC: 표지 줄은 빠짐


def test_launch_first_update_and_stop(tmp_path):
    env, runs = _fake(tmp_path)
    os.environ["MODE"] = ""
    script = TL.ensure_script(None, str(tmp_path / "scripts"))
    assert open(script, "rb").read() == open(TL.LAUNCH_SH, "rb").read()
    pid = TL.launch(None, script, env)
    assert pid > 0 and (runs / "t1.pid").read_text().strip() == str(pid)
    assert (runs / "t1.log").read_text().splitlines()[0] == "질문: 시험"
    first = None
    for _ in range(40):
        st = TL.poll(None, str(runs), "t1", pid)
        if st["first"] is not None:
            first = st
            break
        time.sleep(0.25)
    assert first is not None and first["alive"] and first["first"]["update"] == 1
    with pytest.raises(RuntimeError, match="같은 이름"):
        TL.launch(None, script, env)                                   # 같은 이름 다시: 거절
    TL.stop(None, pid)
    for _ in range(20):
        if not TL.poll(None, str(runs), "t1", pid)["alive"]:
            break
        time.sleep(0.2)
    assert not TL.poll(None, str(runs), "t1", pid)["alive"]


def test_launch_dies_before_first_update(tmp_path):
    env, runs = _fake(tmp_path)
    env["NAME"] = "t2"
    script = TL.ensure_script(None, str(tmp_path / "scripts"))
    os.environ["MODE"] = "die"
    try:
        pid = TL.launch(None, script, env)
    finally:
        os.environ["MODE"] = ""
    time.sleep(1.0)
    st = TL.poll(None, str(runs), "t2", pid)
    assert not st["alive"] and st["first"] is None and any("boom" in ln for ln in st["tail"])


def test_expect_mem():
    mem = [{"name": "p1m1", "recipe": "p1_m1", "envs": 1536, "max_mib": 41186, "live": True},
           {"name": "x", "recipe": "p1_a10", "envs": 768, "max_mib": 15000}]
    assert TL.expect_mem(mem, "p1_m1", 1536) == {"mib": 41186, "from": "p1m1", "rough": False}
    e = TL.expect_mem(mem, "p1_a10", 1536)
    assert e["rough"] and e["mib"] == 30000 and e["from"] == "x"      # 같은 구성, 환경 수 비례
    e2 = TL.expect_mem(mem, "p1_new", 1536)
    assert e2["rough"] and e2["mib"] == 41186                          # 다른 구성: 가장 큰 기록
    assert TL.expect_mem([], "p1_m1", 1536) is None


def test_gpu_status_local_shape(tmp_path):
    (tmp_path / "a.gpu_mem.json").write_text(json.dumps({"name": "a", "recipe": "r", "envs": 64, "max_mib": 1234}))
    st = TL.gpu_status(None, str(tmp_path), str(tmp_path))
    assert isinstance(st["gpus"], list) and {"name": "a", "recipe": "r", "envs": 64, "max_mib": 1234, "live": False} in st["mem"]


def test_read_wheres_marks_broken_hop(tmp_path):
    """실행 위치 줄: 경로가 끊기면 그 원천을 down {source, at = 끊긴 칸 이름}으로(학습 시작 잠금은 앱). 이 PC GPU는 그대로."""
    from f1sim.server import training as TR
    cfg = tmp_path / "training.yaml"
    cfg.write_text("local:\n  - path: %s\n    envs: 64\nremote:\n  - name: ACE\n    hops: [nobody@host.invalid, ACE]\n"
                   "    hop_names: [연구실 PC, ACE]\n    runs: /r/pm/runs\n" % (tmp_path / "runs"), encoding="utf-8")

    class _S:
        lib = None

        def send(self, m, cid=None):
            pass
    t = TR.Training(_S(), str(cfg))
    w = t.read_wheres()
    assert {"source": "ACE", "at": "연구실 PC"} in w["down"]
    assert all(x["source"] == "local" for x in w["wheres"])


A6000 = [{"index": i, "name": "NVIDIA RTX A6000", "used_mib": u, "total_mib": 49140, "users": us}
         for i, (u, us) in enumerate([(41192, ["p1m1"]), (1, []), (1, []), (30000, ["minjae"])])]


def _two_servers(tmp_path, ace=None, neo=None):
    """서버 목록 [ACE, NEO](12-01). 가짜 서버 = 이 PC의 bash(hops 없음) + 임시 폴더. 이 PC 실행 폴더는 없음."""
    env, _ = _fake(tmp_path)
    neo_runs = tmp_path / "neo_runs"
    base = {"scripts": str(tmp_path / "scripts"), "code": env["CODE"], "python": env["PY"], "envs": 16}
    cfg = tmp_path / "training.yaml"
    cfg.write_text(json.dumps({"local": [], "remote": [
        dict(base, name="ACE", hops=["nobody@host.invalid", "ACE"], hop_names=["연구실 PC", "ACE"], runs="/r/runs", **(ace or {})),
        dict(base, name="NEO", hops=[], runs=str(neo_runs), **(neo or {}))],
        "worlds": [{"courses": ["kr26-hall"], "local": "/x/qual.json", "remote": "w.json"}], "standard_args": "--x 1"}),
        encoding="utf-8")
    return str(cfg), neo_runs


def test_two_servers_rows_down_per_server(tmp_path, monkeypatch):
    """실행 위치: 서버마다 GPU 줄('NEO GPU 2 · 사용 0 / 48 GB'), 끊김도 서버마다. 서버는 동시에 읽어 느린 서버가 다른 서버를 늦추지 않음."""
    from f1sim.server import training as TR
    from test_m5 import _Srv
    cfg, _ = _two_servers(tmp_path)

    def fake(rem, ours, runs, timeout=20.0):
        time.sleep(1.0)                                                    # 서버마다 1 s(동시에 읽으면 합이 아님)
        if rem["name"] == "ACE":
            raise TL.Unreachable("연구실 PC")
        return {"gpus": A6000, "mem": [{"name": "p1m1", "recipe": "p1_m1", "envs": 1536, "max_mib": 41186, "live": True}]}
    monkeypatch.setattr(TL, "gpu_status", fake)
    t = TR.Training(_Srv(), cfg)
    t0 = time.time()
    w = t.read_wheres()
    assert time.time() - t0 < 1.8
    assert [x["name"] for x in w["wheres"]] == ["NEO GPU 0", "NEO GPU 1", "NEO GPU 2", "NEO GPU 3"]
    neo2 = w["wheres"][2]
    assert neo2["source"] == "NEO" and neo2["total_mib"] == 49140 and neo2["users"] == [] and neo2["envs"] == 16
    assert w["down"] == [{"source": "ACE", "at": "연구실 PC"}] and w["mem"][0]["source"] == "NEO"

    def fake2(rem, ours, runs, timeout=20.0):
        if rem["name"] == "NEO":
            raise TL.Unreachable("NEO")                                    # 연구실 PC는 닿고 NEO에서 끊김
        return {"gpus": A6000, "mem": []}
    monkeypatch.setattr(TL, "gpu_status", fake2)
    w = t.read_wheres()
    assert [x["name"] for x in w["wheres"]][:1] == ["ACE GPU 0"] and w["down"] == [{"source": "NEO", "at": "NEO"}]


def test_launch_on_second_server(tmp_path, monkeypatch):
    """NEO(가짜 서버)에 띄우기: 그 서버의 스크립트 자리·코드·실행 폴더·GPU로, 첫 update에 시작됨. ACE가 끊겨 있어도 상관없음."""
    from f1sim.server import training as TR
    from test_m5 import _Srv
    cfg, neo_runs = _two_servers(tmp_path)
    monkeypatch.setattr(TR, "LAUNCH_POLL_S", 0.2)
    os.environ["MODE"] = ""
    t = TR.Training(_Srv(), cfg)
    t.start_launch(None, {"name": "neo1", "question": "시험", "recipe": "p1_a3", "courses": ["kr26-hall"], "updates": 1,
                          "where": {"kind": "remote", "source": "NEO", "gpu": 2}, "no_scorer": True})
    evs = []
    for _ in range(100):
        evs += t.launches[0]["events"]
        t.launches[0]["events"].clear()
        if any(e["state"] in ("started", "failed") for e in evs):
            break
        time.sleep(0.1)
    last = evs[-1]
    assert last["state"] == "started" and last["update"] == 1, evs
    assert (tmp_path / "scripts" / "launch_run.sh").is_file()
    log = (neo_runs / "neo1.log").read_text()
    assert "gpu: 2" in log and "envs: 16" in log
    rem = next(r for r in t.cfg["remote"] if r["name"] == "NEO")
    TL.stop(rem, int(last["pid"]))


def _wait_launch(t, n=150):
    evs = []
    for _ in range(n):
        evs += t.launches[-1]["events"]
        t.launches[-1]["events"].clear()
        if any(e["state"] in ("started", "failed") for e in evs):
            break
        time.sleep(0.1)
    return evs


def test_recipe_args_left_to_recipe(tmp_path, monkeypatch):
    """(12-01 버그) 표준 인자의 --plan-hit-share 0.0을 구성 p1_m2가 정함: 띄우기 스크립트가 미리 검사해 그 인자를 빼고 띄운다
    (화면 알림에 뺀 인자). 검사를 끄면(예전 동작) 학습이 곧 끝나고, 앱은 '시작됨' 대신 실패 + 로그 끝 줄(그 까닭)."""
    from f1sim.server import training as TR
    from test_m5 import _Srv
    cfg, neo_runs = _two_servers(tmp_path, neo={"scorer_fallback_gpu": "train"})
    monkeypatch.setattr(TR, "LAUNCH_POLL_S", 0.2)
    os.environ["MODE"] = ""
    t = TR.Training(_Srv(), cfg)
    t.cfg["standard_args"] = "--x 1 --plan-hit-share 0.0 --y"
    # 가짜 채점기: 받은 환경을 적음(NEO = 학습 GPU를 FALLBACK_GPU로)
    scorer = tmp_path / "scorer.sh"
    scorer.write_text('echo "CODE=$CODE FALLBACK_GPU=$FALLBACK_GPU TRAIN_GPUS=$TRAIN_GPUS" > "$(dirname "$0")/scorer_env.txt"\n')
    next(r for r in t.cfg["remote"] if r["name"] == "NEO")["scorer"] = str(scorer)
    t.start_launch(None, {"name": "m2a", "question": "시험", "recipe": "p1_m2", "courses": ["kr26-hall"], "updates": 1,
                          "where": {"kind": "remote", "source": "NEO", "gpu": 1}})
    evs = _wait_launch(t)
    assert evs[-1]["state"] == "started", evs
    assert any(e.get("dropped") == ["--plan-hit-share"] and "--plan-hit-share" in e["note"] for e in evs)
    for _ in range(20):
        if (tmp_path / "scorer_env.txt").exists():
            break
        time.sleep(0.1)
    assert (tmp_path / "scorer_env.txt").read_text().split() == [f"CODE={tmp_path / 'code'}", "FALLBACK_GPU=1", "TRAIN_GPUS=1"]
    rem = next(r for r in t.cfg["remote"] if r["name"] == "NEO")
    TL.stop(rem, int(evs[-1]["pid"]))
    # 검사를 끈 띄우기: 학습이 그 까닭으로 곧 끝남 -> 실패(시작됨 아님) + 로그 끝 줄
    monkeypatch.setattr(TL, "launch", lambda rem, script, env, info=None, _f=TL.launch: _f(rem, script, dict(env, CHECK_ARGS="0"), info))
    t.start_launch(None, {"name": "m2b", "question": "시험", "recipe": "p1_m2", "courses": ["kr26-hall"], "updates": 1,
                          "where": {"kind": "remote", "source": "NEO", "gpu": 1}, "no_scorer": True})
    evs = _wait_launch(t)
    assert evs[-1]["state"] == "failed" and evs[-1]["note"] == "첫 update 전에 끝남", evs
    assert any("leave it to the recipe" in ln for ln in evs[-1]["tail"])


def test_other_arg_refusal_before_start(tmp_path, monkeypatch):
    """구성과 겹치는 것이 아닌 거절(예 세계 파일 없음 -> 학습 코드의 --check-args)은 시작 전에 그 까닭으로 실패(학습을 띄우지 않음).
    진짜 학습 코드(이 저장소)의 --check-args로 본다(아무것도 만들지 않고 GPU도 쓰지 않음)."""
    import sys
    from f1sim.server.library import REPO
    runs = tmp_path / "runs"
    py = tmp_path / "py"
    py.write_text(f'#!/bin/bash\nfor a in "$@"; do [ "$a" = --check-args ] && exec {sys.executable} "$@"; done\n'
                  'echo "학습을 띄우면 안 됨" >&2; exit 9\n')
    py.chmod(0o755)
    world = tmp_path / "w.json"
    world.write_text("{}")
    env = {"NAME": "c1", "RECIPE": "p1_m2", "WORLD": str(world), "CODE": REPO, "RUNS": str(runs), "GPU": "0", "ENVS": "16",
           "PY": str(py), "ARGS": "--plan-hit-share 0.0 --init /nonexistent/plan_u1.pt", "UPDATES": "1"}
    script = TL.ensure_script(None, str(tmp_path / "scripts"))
    info = {}
    with pytest.raises(RuntimeError, match=r"인자 검사: .*/nonexistent/plan_u1\.pt"):
        TL.launch(None, script, env, info)
    assert info["dropped"] == ["--plan-hit-share"] and not (runs / "c1.pid").exists()
