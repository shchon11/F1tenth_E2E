"""새 훈련 띄우기(12-01): 경로의 끊긴 칸, 실행 스크립트(가짜 학습으로), 살아 있는지 확인, 예상 메모리, GPU 상태 읽기.
진짜 학습은 띄우지 않는다(가짜 파이썬이 progress.jsonl 첫 줄을 쓰고 잠깐 산다)."""
import json
import os
import stat
import time

import pytest

from f1sim.server import train_launch as TL

FAKE_PY = """#!/bin/bash
# 가짜 학습: 인자에서 --runs, --name을 읽어 첫 update 줄을 쓰고 잠깐 산다(MODE=die면 첫 update 전에 끝남)
while [ $# -gt 0 ]; do case "$1" in --runs) R=$2; shift;; --name) N=$2; shift;; esac; shift; done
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
