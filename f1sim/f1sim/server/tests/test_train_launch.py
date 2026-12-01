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


# ------------------------------------------------------------------------------------- (12-01) 규칙 시험 채점기
FAKE_EXAM_PY = """#!/bin/bash
# 가짜 파이썬: exam_record.py면 기록 파일을 쓰고 받은 시험 조건을 적음, rules_score.py --tsv면 표 한 줄
while [ "${1#-}" != "$1" ]; do [ "$1" = -W ] && shift; shift; done
case "$1" in
  *exam_record.py) echo "car=$F1SIM_EXAM_CAR lowv=$F1SIM_EXAM_MAP_LOWV gpu=$CUDA_VISIBLE_DEVICES world=$F1SIM_EXAM_WORLD ck=$2 args=$4 $5 $6 $7" \
                     >> "$(dirname "$3")/calls.txt"
                   if [ -n "${FAKE_EXAM_FAIL:-}" ]; then echo "loading"; echo "[rules] FAIL $FAKE_EXAM_FAIL"; exit 3; fi
                   echo rec > "$3";;
  *rules_score.py) printf '%s\\t128\\t97 [94-99]\\t100\\t26\\t95\\t27\\t1.25\\t8.10\\t7.80\\t95/0/5/0\\t0\\n' "$4";;
  *box_rehit.py) printf '7/256\\t2.7\\t40.0\\n';;
  *np.load*) echo "icra2022+duct+smooth";;
esac
"""


def _rules_code(tmp_path, where=None):
    """시험 도구를 다 갖춘 가짜 코드 사본(exam_record가 rules_ifac2026·대회 차·저속 조향을 앎, 심판·채점기·comp_metrics)"""
    code = where or tmp_path / "code"
    t = code / "docs" / "research" / "plan-output-2026-11-01" / "tools"
    t.mkdir(parents=True)
    (t / "exam_record.py").write_text("# fake: rules_ifac2026 F1SIM_EXAM_CAR F1SIM_EXAM_MAP_LOWV rules_world command_dr\n")
    (t / "world_of.py").write_text("def rules_world(world, candidates):  # fake\n    pass\n")
    (t / "rules_ifac2026.py").write_text("# fake\n")
    (t / "box_rehit.py").write_text("# fake\n")
    h = code / "docs" / "pm" / "rules-exam-2026-11-30"
    h.mkdir(parents=True)
    (h / "rules_score.py").write_text("# fake\n")
    c = code / "docs" / "pm" / "audit-2026-11-28" / "C_scripts"
    c.mkdir(parents=True)
    (c / "comp_metrics.py").write_text("# fake\n")
    w = code / "f1sim" / "f1sim" / "learn" / "configs"
    w.mkdir(parents=True, exist_ok=True)
    (w / "plan_world_korea26scan_qual_d1.json").write_text("{}")
    py = tmp_path / "exampy"
    py.write_text(FAKE_EXAM_PY)
    py.chmod(0o755)
    return code, py


def _run_rules(tmp_path, env, timeout=60):
    import subprocess
    full = dict(os.environ, **env)
    return subprocess.run(["bash", str(tmp_path / "scripts" / "rules_scorer.sh")], env=full, capture_output=True, text=True,
                          timeout=timeout)


def test_rules_scorer_deployed_and_scores_every_checkpoint(tmp_path):
    """ensure_script가 rules_scorer.sh를 launch_run.sh 옆에 둔다. 채점기는 EVERY의 배수 체크포인트마다 대회 차 + 고친 저속 조향으로
    한 번씩 시험해 허브가 읽는 자리(<실행>/rules_<차 표시>.tsv)에 한 줄씩, 학습이 끝났고 다 채점했으면 멈춘다. 쓰는 중일 수 있는
    (60 s 안에 바뀐) 체크포인트는 다음 차례"""
    TL.ensure_script(None, str(tmp_path / "scripts"))
    assert open(tmp_path / "scripts" / "rules_scorer.sh", "rb").read() == open(TL.RULES_SH, "rb").read()
    code, py = _rules_code(tmp_path)
    runs = tmp_path / "runs"
    run = runs / "r1"
    run.mkdir(parents=True)
    old = time.time() - 600
    for u in (25, 50, 100):
        (run / f"plan_u{u}.pt").write_text("ck")
        os.utime(run / f"plan_u{u}.pt", (old, old))
    (runs / "r1.pid").write_text("999999999")                           # 학습 끝남
    r = _run_rules(tmp_path, {"NAME": "r1", "RUNS": str(runs), "CODE": str(code), "PY": str(py), "EXAM_GPU": "3"})
    assert r.returncode == 0, r.stdout + r.stderr
    tsv = run / "rules_comp_car_map08x23_lowv05.tsv"
    rows = [ln.split("\t") for ln in tsv.read_text().splitlines()]
    assert rows[0][0] == "update" and sorted(x[0] for x in rows[1:]) == ["100", "50"]   # 25: 50의 배수 아님
    (run / "plan_u150.pt").write_text("ck")                             # 방금 쓴 것: 이번 차례엔 안 함
    r = _run_rules(tmp_path, {"NAME": "r1", "RUNS": str(runs), "CODE": str(code), "PY": str(py), "EXAM_GPU": "3",
                              "ONLY": f"150:{run / 'plan_u150.pt'}"})
    assert r.returncode == 0 and "150\t" not in tsv.read_text()
    assert rows[1][1] == "128" and rows[1][7] == "1.25"
    calls = (runs / "r1.rules_comp_car_map08x23_lowv05" / "calls.txt").read_text().splitlines()
    assert len(calls) == 2 and all("car=comp_car_map08x23 lowv=0.5 gpu=3" in c for c in calls)
    assert all("args=map 256 rules_ifac2026 600" in c for c in calls)
    # 허브가 읽는 모양: car = 차 표시, update 수
    from f1sim.server import train_scan as TS
    got = {(x["car"], x["update"]): x for x in TS.rules_rows(str(runs), "r1", leads=[])}
    assert set(got) == {("comp_car_map08x23_lowv05", 50.0), ("comp_car_map08x23_lowv05", 100.0)}
    assert got[("comp_car_map08x23_lowv05", 100.0)]["q2_box_contacts"] == 1.25
    # 다시 돌리면 이미 있는 줄은 건너뜀(이제 60 s 지난 150만)
    os.utime(run / "plan_u150.pt", (old, old))
    r = _run_rules(tmp_path, {"NAME": "r1", "RUNS": str(runs), "CODE": str(code), "PY": str(py), "EXAM_GPU": "3"})
    assert r.returncode == 0 and sorted(ln.split("\t")[0] for ln in tsv.read_text().splitlines()[1:]) == ["100", "150", "50"]


def test_rules_scorer_gpu_choice_and_tag(tmp_path):
    """GPU를 정하지 않으면 학습 GPU 밖의 빈 GPU(< 2000 MiB), 없으면 학습 GPU(nice 19). 차를 비우면 기본 차(rules.tsv). 시험 도구가
    없으면 시작하지 않음"""
    TL.ensure_script(None, str(tmp_path / "scripts"))
    code, py = _rules_code(tmp_path)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    smi = bin_ / "nvidia-smi"
    runs = tmp_path / "runs"
    (runs / "r2").mkdir(parents=True)
    old = time.time() - 600
    for k, (table, want) in enumerate((("0, 21000\n1, 300\n2, 20000\n", "gpu=1"), ("0, 21000\n1, 9000\n", "gpu=0"))):
        smi.write_text("#!/bin/bash\nprintf '%s' '" + table + "'\n")
        smi.chmod(0o755)
        ck = runs / "r2" / f"plan_u{50 * (k + 1)}.pt"
        ck.write_text("ck")
        os.utime(ck, (old, old))
        r = _run_rules(tmp_path, {"NAME": "r2", "RUNS": str(runs), "CODE": str(code), "PY": str(py), "TRAIN_GPUS": "0",
                                  "PATH": f"{bin_}:{os.environ['PATH']}", "PIDFILE": "", "DONE": str(runs / "r2.done"),
                                  "ONLY": f"{50 * (k + 1)}:{ck}"})
        assert r.returncode == 0, r.stderr
        last = (runs / "r2.rules_comp_car_map08x23_lowv05" / "calls.txt").read_text().splitlines()[-1]
        assert want in last and ("nice 19" in r.stdout) == (want == "gpu=0"), (last, r.stdout)
    # 기본 차: CAR·LOWV 비움 -> rules.tsv, 시험 환경에 대회 차 없음
    ck = runs / "r2" / "plan_u200.pt"
    ck.write_text("ck")
    os.utime(ck, (old, old))
    r = _run_rules(tmp_path, {"NAME": "r2", "RUNS": str(runs), "CODE": str(code), "PY": str(py), "EXAM_GPU": "1", "CAR": "", "LOWV": "",
                              "ONLY": f"200:{ck}"})
    assert r.returncode == 0 and (runs / "r2" / "rules.tsv").read_text().splitlines()[1].startswith("200\t")
    assert "car= lowv= gpu=1" in (runs / "r2.rules" / "calls.txt").read_text()
    (code / "docs" / "pm" / "rules-exam-2026-11-30" / "rules_score.py").unlink()
    r = _run_rules(tmp_path, {"NAME": "r2", "RUNS": str(runs), "CODE": str(code), "PY": str(py), "EXAM_GPU": "1"})
    assert r.returncode == 4 and "FAIL 시험 도구" in r.stdout and "rules_score.py" in r.stdout


def test_rules_scorer_falls_back_to_the_exam_copy(tmp_path):
    """(12-01) 실행의 코드 사본이 옛것이라(예 ACE p1env_m: exam_record가 대회 차·저속 조향·rules_ifac2026을 모름) 시험 도구가 없으면
    이 파일 옆의 시험 전용 사본(exam_code/F1tenth_E2E)으로 시험한다 -- 조건 없이 돌거나 곧 끝나지 않게. 둘 다 없으면 그 까닭으로 거절"""
    TL.ensure_script(None, str(tmp_path / "scripts"))
    old = tmp_path / "oldcode"
    t = old / "docs" / "research" / "plan-output-2026-11-01" / "tools"
    t.mkdir(parents=True)
    (t / "exam_record.py").write_text("# old exam_record: line3 only\n")
    (old / "docs" / "pm" / "rules-exam-2026-11-30").mkdir(parents=True)
    (old / "docs" / "pm" / "rules-exam-2026-11-30" / "rules_score.py").write_text("# copied in\n")
    runs = tmp_path / "runs"
    (runs / "r4").mkdir(parents=True)
    ck = runs / "r4" / "plan_u50.pt"
    ck.write_text("ck")
    t0 = time.time() - 600
    os.utime(ck, (t0, t0))
    py = tmp_path / "exampy"
    py.write_text(FAKE_EXAM_PY)
    py.chmod(0o755)
    env = {"NAME": "r4", "RUNS": str(runs), "CODE": str(old), "PY": str(py), "EXAM_GPU": "3", "ONLY": f"50:{ck}"}
    r = _run_rules(tmp_path, env)
    assert r.returncode == 4 and "FAIL 시험 도구" in r.stdout and str(old) in r.stdout
    xc = tmp_path / "scripts" / "exam_code" / "F1tenth_E2E"
    _rules_code(tmp_path, where=xc)
    r = _run_rules(tmp_path, env)
    assert r.returncode == 0 and f"시험 코드: {xc}" in r.stdout, r.stdout
    assert (runs / "r4" / "rules_comp_car_map08x23_lowv05.tsv").read_text().splitlines()[1].startswith("50\t")
    # (12-01 저녁) 시험 세계는 주지 않음: exam_record가 체크포인트의 학습 세계로 정함(대회장 하나 + 시험 은행 -> 그 대회장, 아니면 IFAC)
    assert "world= " in (runs / "r4.rules_comp_car_map08x23_lowv05" / "calls.txt").read_text()


def test_launch_starts_the_rules_scorer_too(tmp_path):
    """launch_run.sh는 옆에 rules_scorer.sh가 있으면 학습과 함께 띄운다(학습 GPU = TRAIN_GPUS = FALLBACK_GPU: 빈 GPU 우선, 없으면
    학습 GPU); RULES_SCORER=0이면 띄우지 않는다. 가짜 코드에는 시험 도구가 없어 채점기는 그 까닭을 로그에 남기고 곧 끝남"""
    env, runs = _fake(tmp_path)
    os.environ["MODE"] = ""
    script = TL.ensure_script(None, str(tmp_path / "scripts"))
    pid = TL.launch(None, script, env)
    for _ in range(40):
        log = runs / "t1.rules_scorer.log"
        if log.exists() and log.read_text().strip():
            break
        time.sleep(0.1)
    assert (runs / "t1.rules_scorer.pid").read_text().strip().isdigit()
    assert "FAIL 시험 도구" in log.read_text() and str(tmp_path / "code") in log.read_text()
    TL.stop(None, pid)
    env["NAME"] = "t3"
    pid = TL.launch(None, script, dict(env, RULES_SCORER="0"))
    time.sleep(0.5)
    assert not (runs / "t3.rules_scorer.pid").exists()
    TL.stop(None, pid)


def test_rules_scorer_ignores_the_training_world_gpu_and_envs(tmp_path):
    """(12-01, p2m2) launch_run.sh가 받은 학습 설정(WORLD = 학습 세계, GPU = 학습 GPU, ENVS = 학습 차 수)이 환경으로 있어도 규칙 시험은
    학습 세계가 새지 않고(시험 세계는 exam_record가 체크포인트로 정함: 대회장 여럿인 p2는 IFAC 2026), 빈 GPU, 256대로 돈다(시험
    설정은 EXAM_ 이름만). launch_run.sh도 그 셋을 지우고 넘긴다"""
    TL.ensure_script(None, str(tmp_path / "scripts"))
    code, py = _rules_code(tmp_path)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "nvidia-smi").write_text("#!/bin/bash\nprintf '%s' '0, 21000\n1, 300\n2, 20000\n'\n")
    (bin_ / "nvidia-smi").chmod(0o755)
    runs = tmp_path / "runs"
    (runs / "p2").mkdir(parents=True)
    ck = runs / "p2" / "plan_u50.pt"
    ck.write_text("ck")
    t0 = time.time() - 600
    os.utime(ck, (t0, t0))
    r = _run_rules(tmp_path, {"NAME": "p2", "RUNS": str(runs), "CODE": str(code), "PY": str(py), "TRAIN_GPUS": "2",
                              "WORLD": str(code / "f1sim" / "f1sim" / "learn" / "configs" / "plan_world_p2_all.json"),
                              "GPU": "2", "ENVS": "1536", "PATH": f"{bin_}:{os.environ['PATH']}", "ONLY": f"50:{ck}"})
    assert r.returncode == 0, r.stdout + r.stderr
    call = (runs / "p2.rules_comp_car_map08x23_lowv05" / "calls.txt").read_text()
    assert "gpu=1" in call and "world= " in call and "plan_world_p2_all" not in call     # (12-01 저녁) exam_record가 정함
    assert "args=map 256 rules_ifac2026 600" in call
    assert "env -u WORLD -u GPU -u ENVS" in open(TL.LAUNCH_SH).read()


def test_rules_scorer_box_rehit_columns(tmp_path):
    """(12-01 저녁, 레시피 p3_a) 표 끝 네 칸: box_rehit.py --tsv의 Q2 상자 닿은 것/만난 것, 첫 지나감에 닿음 %, 닿은 다음 바퀴에 또 닿음 %,
    (12-01 검토) 시험한 대회장(exam_world, 기록의 map). 머리에 네 이름; 이름이 없는 옛 머리의 표는 머리 줄 끝에 붙임(12칸 -> 네 칸,
    세 칸까지 있는 머리 -> exam_world); 시험 코드에 box_rehit.py가 없으면 "-". 허브는 앞 칸을 그대로 읽음.
    EXAM_WORLD를 주면 그 세계로(정한 시험 세계는 그대로 넘어감)"""
    TL.ensure_script(None, str(tmp_path / "scripts"))
    code, py = _rules_code(tmp_path)
    runs = tmp_path / "runs"
    run = runs / "r5"
    run.mkdir(parents=True)
    old = time.time() - 600
    for u in (50, 100):
        (run / f"plan_u{u}.pt").write_text("ck")
        os.utime(run / f"plan_u{u}.pt", (old, old))
    tsv = run / "rules_comp_car_map08x23_lowv05.tsv"
    head12 = ("update\tsessions\tfull_autonomy_pct\tq1_pass_pct\tq1_time_med_s\tq2_pass_pct\tq2_time_med_s\t"
              "q2_box_contacts_per_session\tq3_best_lap_med_s\tq3_best_lap_min_s\tstages_3/2/1/0_pct\tunfinished")
    tsv.write_text(head12 + "\n" + "25\t128\t90\t100\t30\t90\t31\t2.0\t8.5\t8.1\t90/0/10/0\t0\n")     # an old table
    w = tmp_path / "venue.json"
    w.write_text("{}")
    r = _run_rules(tmp_path, {"NAME": "r5", "RUNS": str(runs), "CODE": str(code), "PY": str(py), "EXAM_GPU": "0",
                              "EXAM_WORLD": str(w), "PIDFILE": "", "DONE": str(runs / "r5.done"), "ONLY": f"100:{run / 'plan_u100.pt'}"})
    assert r.returncode == 0, r.stdout + r.stderr
    rows = [ln.split("\t") for ln in tsv.read_text().splitlines()]
    assert rows[0][12:] == ["boxes_hit_met", "first_pass_hit_pct", "next_lap_rehit_pct", "exam_world"]
    assert rows[0][:12] == head12.split("\t")
    assert rows[1][0] == "25" and len(rows[1]) == 12                          # the old row as it was
    assert rows[2][0] == "100" and rows[2][12:] == ["7/256", "2.7", "40.0", "icra2022+duct+smooth"]
    assert f"world={w} " in (runs / "r5.rules_comp_car_map08x23_lowv05" / "calls.txt").read_text()
    from f1sim.server import train_scan as TS
    got = {x["update"]: x for x in TS.rules_rows(str(runs), "r5", leads=[])}
    assert got[100.0]["q2_box_contacts"] == 1.25 and got[25.0]["q2_box_contacts"] == 2.0
    (code / "docs" / "research" / "plan-output-2026-11-01" / "tools" / "box_rehit.py").unlink()     # an exam copy without it
    r = _run_rules(tmp_path, {"NAME": "r5", "RUNS": str(runs), "CODE": str(code), "PY": str(py), "EXAM_GPU": "0",
                              "PIDFILE": "", "DONE": str(runs / "r5.done"), "ONLY": f"50:{run / 'plan_u50.pt'}"})
    assert r.returncode == 0, r.stdout + r.stderr
    last = tsv.read_text().splitlines()[-1].split("\t")
    assert last[0] == "50" and last[12:] == ["-", "-", "-", "icra2022+duct+smooth"]
    assert tsv.read_text().splitlines()[0].count("next_lap_rehit_pct") == 1 and tsv.read_text().splitlines()[0].count("exam_world") == 1
    # a table of the three columns only (ba9f2120's scorer): exam_world is appended once
    tsv.write_text(head12 + "\tboxes_hit_met\tfirst_pass_hit_pct\tnext_lap_rehit_pct\n")
    r = _run_rules(tmp_path, {"NAME": "r5", "RUNS": str(runs), "CODE": str(code), "PY": str(py), "EXAM_GPU": "0",
                              "PIDFILE": "", "DONE": str(runs / "r5.done"), "ONLY": f"50:{run / 'plan_u50.pt'}"})
    assert r.returncode == 0 and tsv.read_text().splitlines()[0].split("\t")[12:] == ["boxes_hit_met", "first_pass_hit_pct",
                                                                                     "next_lap_rehit_pct", "exam_world"]


def test_rules_scorer_needs_rules_world(tmp_path):
    """(12-01 검토) EXAM_WORLD를 주지 않으면 시험 세계는 exam_record가 world_of.rules_world로 정하므로, 그것이 없는 사본(c9ed9298~
    f042bd9d 사이: 대회 차·저속 조향·rules_ifac2026은 앎)은 쓰지 않는다 -- 학습 세계로 시험해 대회장 여러 곳 실행이 "one map"에서 멈춤.
    시험 전용 사본(exam_code)이 있으면 그것, 없으면 그 까닭으로 거절. EXAM_WORLD를 주면 그 사본도 씀(세계를 넘겨 줌)"""
    TL.ensure_script(None, str(tmp_path / "scripts"))
    code, py = _rules_code(tmp_path)
    t = code / "docs" / "research" / "plan-output-2026-11-01" / "tools"
    (t / "exam_record.py").write_text("# fake, between c9ed9298 and f042bd9d (+ command_dr): rules_ifac2026 F1SIM_EXAM_CAR F1SIM_EXAM_MAP_LOWV command_dr\n")
    (t / "world_of.py").write_text("def world_path(ck):  # fake, no rules_world\n    pass\n")
    runs = tmp_path / "runs"
    (runs / "r6").mkdir(parents=True)
    ck = runs / "r6" / "plan_u50.pt"
    ck.write_text("ck")
    t0 = time.time() - 600
    os.utime(ck, (t0, t0))
    env = {"NAME": "r6", "RUNS": str(runs), "CODE": str(code), "PY": str(py), "EXAM_GPU": "0", "PIDFILE": "",
           "DONE": str(runs / "r6.done"), "ONLY": f"50:{ck}"}
    r = _run_rules(tmp_path, env)
    assert r.returncode == 4 and "world_of.rules_world" in r.stdout and str(code) in r.stdout, r.stdout
    w = tmp_path / "ifac.json"
    w.write_text("{}")
    r = _run_rules(tmp_path, dict(env, EXAM_WORLD=str(w)))                  # the world given: that copy can run it
    assert r.returncode == 0 and f"시험 코드: {code}" in r.stdout, r.stdout
    assert f"world={w} " in (runs / "r6.rules_comp_car_map08x23_lowv05" / "calls.txt").read_text()
    xc = tmp_path / "scripts" / "exam_code" / "F1tenth_E2E"
    _rules_code(tmp_path, where=xc)
    (runs / "r6" / "rules_comp_car_map08x23_lowv05.tsv").unlink()
    r = _run_rules(tmp_path, env)
    assert r.returncode == 0 and f"시험 코드: {xc}" in r.stdout, r.stdout


def test_rules_scorer_failed_row_says_why(tmp_path):
    """(12-01 검토) 대회장 하나인 실행의 시험 은행이 이 기계에 없으면 exam_record가 "[rules] FAIL <까닭>"을 남기고 기록 없이 끝나고(IFAC로
    바꾸지 않음), 채점기는 그 줄을 FAILED: <까닭>으로 표에 씀. 허브는 실패 줄을 뺀다"""
    TL.ensure_script(None, str(tmp_path / "scripts"))
    code, py = _rules_code(tmp_path)
    runs = tmp_path / "runs"
    (runs / "r7").mkdir(parents=True)
    ck = runs / "r7" / "plan_u50.pt"
    ck.write_text("ck")
    t0 = time.time() - 600
    os.utime(ck, (t0, t0))
    why = "plan_world_icra2022_qual_d1.json is one venue (real:icra2022+duct+smooth) and its exam bank /x is not on this machine"
    r = _run_rules(tmp_path, {"NAME": "r7", "RUNS": str(runs), "CODE": str(code), "PY": str(py), "EXAM_GPU": "0", "PIDFILE": "",
                              "DONE": str(runs / "r7.done"), "ONLY": f"50:{ck}", "FAKE_EXAM_FAIL": why})
    assert r.returncode == 0, r.stdout + r.stderr
    row = (runs / "r7" / "rules_comp_car_map08x23_lowv05.tsv").read_text().splitlines()[1].split("\t")
    assert row[0] == "50" and row[1].startswith(f"FAILED: [rules] FAIL {why} (see ") and len(row) == 2
    from f1sim.server import train_scan as TS
    assert TS.rules_rows(str(runs), "r7", leads=[]) == []


def test_rules_scorer_map_default_plan_follower_selectable(tmp_path):
    """(12-01 밤) 시험의 추종기: 기본 MAP(MODE map 또는 비움: 고친 저속 조향 0.5, 표 <CAR>_lowv05 -- 옛 줄과 같은 자리), 계획 추종은
    MODE=track(exam_record 제어기 track, 저속 조향 없음, 표 차 표시 <CAR>_track; 두 판은 섞이지 않음). track에 LOWV를 주면 무시.
    계획 추종기를 모르는 옛 시험 코드(command_dr 없음)는 track 시험에 쓰지 않음. 허브는 두 판을 다른 차 표시로 읽음"""
    TL.ensure_script(None, str(tmp_path / "scripts"))
    code, py = _rules_code(tmp_path)
    runs = tmp_path / "runs"
    run = runs / "r8"
    run.mkdir(parents=True)
    ck = run / "plan_u50.pt"
    ck.write_text("ck")
    t0 = time.time() - 600
    os.utime(ck, (t0, t0))
    env = {"NAME": "r8", "RUNS": str(runs), "CODE": str(code), "PY": str(py), "EXAM_GPU": "0", "PIDFILE": "",
           "DONE": str(runs / "r8.done"), "ONLY": f"50:{ck}", "MODE": ""}
    r = _run_rules(tmp_path, dict(env, MODE="track", LOWV="0.5"))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "LOWV=0.5 무시" in r.stdout
    call = (runs / "r8.rules_comp_car_map08x23_track" / "calls.txt").read_text()
    assert "lowv= " in call and "args=track 256 rules_ifac2026 600" in call
    r = _run_rules(tmp_path, env)                                           # 기본 = MAP
    assert r.returncode == 0, r.stdout + r.stderr
    call = (runs / "r8.rules_comp_car_map08x23_lowv05" / "calls.txt").read_text()
    assert "lowv=0.5 " in call and "args=map 256 rules_ifac2026 600" in call
    from f1sim.server import train_scan as TS
    got = {(x["car"], x["update"]) for x in TS.rules_rows(str(runs), "r8", leads=[])}
    assert got == {("comp_car_map08x23_track", 50.0), ("comp_car_map08x23_lowv05", 50.0)}
    # 계획 추종기를 모르는 시험 코드: track은 거절(MAP은 됨)
    t = code / "docs" / "research" / "plan-output-2026-11-01" / "tools"
    (t / "exam_record.py").write_text("# fake, before the plan follower: rules_ifac2026 F1SIM_EXAM_CAR F1SIM_EXAM_MAP_LOWV rules_world\n")
    r = _run_rules(tmp_path, dict(env, MODE="track"))
    assert r.returncode == 4 and "계획 추종기(command_dr)" in r.stdout, r.stdout
    assert _run_rules(tmp_path, env).returncode == 0
    r = _run_rules(tmp_path, dict(env, MODE="pure_pursuit"))
    assert r.returncode == 2 and "MODE" in r.stdout


def test_hub_reads_the_plan_follower_tag_from_the_log(tmp_path):
    """(12-01 밤) 차 표시가 없는 표 폴더(예 ACE rq_)의 판: 시험 기록 로그 머리의 "[follower] 계획 추종" 줄이면 <프로필>_track,
    MAP 저속 조향 줄이면 <프로필>_lowv05(전과 같음)"""
    from f1sim.server import train_scan as TS
    a, b = tmp_path / "a.log", tmp_path / "b.log"
    a.write_text("[car] comp_car_map08x23: mu 1.35-1.35\n[follower] 계획 추종 (plan_follow.PlanFollower): 조향 앞섬 0.0495 s\n")
    b.write_text("[car] comp_car_map08x23: mu 1.35-1.35\nMAP 저속 조향: |v| <= 0.5 m/s에서 계획 그대로의 조향\n")
    assert TS.car_tag("", str(a)) == "comp_car_map08x23_track"
    assert TS.car_tag("", str(b)) == "comp_car_map08x23_lowv05"
    assert TS.car_tag("comp_car_map08x23_track", str(a)) == "comp_car_map08x23_track"
