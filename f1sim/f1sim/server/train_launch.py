"""새 훈련 띄우기(12-01): 실행 위치(GPU) 읽기, 띄우기, 살아 있는지 확인.

경로: 원격(ACE)은 사용자 설정 ~/.config/tenth/training.yaml의 remote.hops 차례로(이 PC -> 연구실 PC(Tailscale 주소) -> ACE;
연구실 PC에서는 자기 칸을 건너뛰어 바로 `ssh ACE`). 한 칸마다 짧은 제한 시간(CONNECT_S)과 키만(BatchMode: 비밀번호 창 없음).
어느 칸에서 끊겼는지 알 수 있게 칸마다 표지(__HOP<i>__)를 찍고, 끊긴 칸의 이름(hop_names, 예 "연구실 PC" / "ACE")을 돌려준다.
이 PC의 GPU는 이 경로와 무관하게 그대로.

띄우기: 실행 스크립트 하나(remote/launch_run.sh)를 그 PC의 한 곳(원격 = remote.scripts, 예 /data1/shchon11_f1sim/pm/tenth)에
같은 내용으로 맞춰 두고(sha256이 다를 때만 씀) 거기서 부른다. 저장소의 docs/pm은 읽지 않는다.
살아 있는지: 학습 pid가 살아 있고 progress.jsonl의 첫 줄(update 1)이 찍혀야 '시작됨'. 그 전에 pid가 죽으면 로그 끝 몇 줄과 함께 실패.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
LAUNCH_SH = os.path.join(HERE, "remote", "launch_run.sh")
#: (12-01) 규칙 시험 채점기: launch_run.sh가 같은 폴더의 이 파일을 학습과 함께 띄운다 -> 둘을 함께 둔다
RULES_SH = os.path.join(HERE, "remote", "rules_scorer.sh")
GPU_STATUS_PY = os.path.join(HERE, "remote", "gpu_status.py")
#: 한 칸의 연결 제한(초). 두 칸이면 최악 두 배: 화면은 비동기로 기다림
CONNECT_S = 4
SSH_OPTS = ["-o", "BatchMode=yes", "-o", f"ConnectTimeout={CONNECT_S}", "-o", "ServerAliveInterval=5",
            "-o", "ServerAliveCountMax=2", "-o", "StrictHostKeyChecking=accept-new"]
#: 첫 update를 기다리는 한도(초): 컴파일·첫 묶음이 길다(p1 실행 ~2-6분)
FIRST_UPDATE_S = 40 * 60


class Unreachable(RuntimeError):
    """경로의 한 칸에 닿지 못함. at = 그 칸의 이름(예 '연구실 PC', 'ACE')."""

    def __init__(self, at: str, detail: str = ""):
        super().__init__(f"{at} 연결 안 됨" + (f": {detail}" if detail else ""))
        self.at = at
        self.detail = detail


def hop_names(rem: dict, hops: List[str]) -> List[str]:
    """지금 쓰는 칸들의 이름: 설정의 hop_names(전체 hops와 같은 길이)에서 뒤쪽, 없으면 마지막 = 원격 이름, 나머지 = 주소."""
    full = [str(h) for h in (rem.get("hops") or [])]
    names = [str(n) for n in (rem.get("hop_names") or [])]
    if len(names) == len(full) and len(hops) <= len(full):
        return names[len(full) - len(hops):]
    out = [h.split("@")[-1] for h in hops]
    if out:
        out[-1] = str(rem.get("name") or out[-1])
    return out


def nested_argv(hops: List[str], shell_cmd: str) -> List[str]:
    """칸마다 표지를 찍는 ssh 겹: ssh h0 'echo __HOP0__; ssh h1 "echo __HOP1__; <명령>"'. 칸이 없으면 이 PC의 bash."""
    if not hops:
        return ["bash", "-c", shell_cmd]
    n = len(hops)
    inner = f"echo __HOP{n - 1}__; {shell_cmd}"
    for i in range(n - 2, -1, -1):
        inner = f"echo __HOP{i}__; " + " ".join(["ssh"] + SSH_OPTS + [hops[i + 1], shlex.quote(inner)])
    return ["ssh"] + SSH_OPTS + [hops[0], inner]


def run_on(rem: Optional[dict], shell_cmd: str, stdin: Optional[str] = None, timeout: float = 20.0,
           hops: Optional[List[str]] = None, env: Optional[dict] = None) -> str:
    """그 PC에서 셸 명령(rem = None이면 이 PC). 닿지 못한 칸이 있으면 Unreachable(그 칸 이름). 표지 줄을 뺀 표준 출력."""
    if rem is None:
        hops = []
    elif hops is None:
        from .training import effective_hops
        hops = effective_hops(rem)
    names = hop_names(rem, hops) if rem is not None else []
    argv = nested_argv(hops, shell_cmd)
    try:
        # 로그 끝을 바이트로 자르면(cut -c) 한글 한 글자가 반으로 끊길 수 있어 깨진 바이트는 바꿔 읽음
        r = subprocess.run(argv, input=stdin, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        raise Unreachable(names[0] if names else "이 PC", "시간 초과")
    reached = -1
    out_lines = []
    for ln in (r.stdout or "").splitlines():
        if ln.startswith("__HOP") and ln.endswith("__"):
            try:
                reached = max(reached, int(ln[5:-2]))
            except ValueError:
                pass
            continue
        out_lines.append(ln)
    if hops and reached < len(hops) - 1:
        err = (r.stderr or "").strip().splitlines()
        raise Unreachable(names[reached + 1], err[-1] if err else "")
    if r.returncode != 0 and not out_lines:
        err = (r.stderr or "").strip().splitlines()
        raise RuntimeError(err[-1] if err else f"종료 코드 {r.returncode}")
    return "\n".join(out_lines)


def _prefix(rem: Optional[dict]) -> str:
    pre = str((rem or {}).get("prefix") or "").strip()
    return (pre + " ; ") if pre else ""


def gpu_status(rem: Optional[dict], ours: str, runs: str, timeout: float = 20.0) -> dict:
    """{gpus, mem} (remote/gpu_status.py). 이 PC는 그대로 import, 원격은 그 PC의 파이썬에 표준 입력으로."""
    if rem is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("tenth_gpu_status", GPU_STATUS_PY)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.status(ours, runs)
    py = str(rem.get("python") or "python3")
    cmd = _prefix(rem) + f"{py} - {shlex.quote(ours)} {shlex.quote(runs)}"
    out = run_on(rem, cmd, stdin=open(GPU_STATUS_PY, encoding="utf-8").read(), timeout=timeout)
    for ln in reversed(out.splitlines()):
        if ln.startswith("{"):
            return json.loads(ln)
    raise RuntimeError("GPU 상태를 읽지 못함")


def script_sha(src: str = LAUNCH_SH) -> str:
    return hashlib.sha256(open(src, "rb").read()).hexdigest()


def ensure_script(rem: Optional[dict], scripts: str) -> str:
    """그 PC의 scripts/launch_run.sh(와 그 옆의 rules_scorer.sh)를 이 판의 내용으로(같으면 그대로). launch_run.sh 경로를 돌려줌."""
    for src in (RULES_SH, LAUNCH_SH):
        f = scripts.rstrip("/") + "/" + os.path.basename(src)
        if rem is None:
            os.makedirs(scripts, exist_ok=True)
            try:
                same = hashlib.sha256(open(f, "rb").read()).hexdigest() == script_sha(src)
            except OSError:
                same = False
            if not same:
                with open(f + ".tmp", "wb") as w:
                    w.write(open(src, "rb").read())
                os.replace(f + ".tmp", f)
            continue
        q = shlex.quote(f)
        cmd = (f"mkdir -p {shlex.quote(scripts)} && if [ \"$(sha256sum {q} 2>/dev/null | cut -c1-64)\" = {script_sha(src)} ]; "
               f"then cat > /dev/null; else cat > {q}.tmp && mv {q}.tmp {q}; fi && echo ENSURED")
        out = run_on(rem, cmd, stdin=open(src, encoding="utf-8").read(), timeout=30.0)
        if "ENSURED" not in out:
            raise RuntimeError("실행 스크립트를 두지 못함")
    return scripts.rstrip("/") + "/launch_run.sh"


def write_file(rem: Optional[dict], path: str, body: str) -> None:
    """새 세계 파일 등(그 실행 폴더 안). 원격은 표준 입력으로."""
    if rem is None:
        with open(path + ".tmp", "w", encoding="utf-8") as w:
            w.write(body)
        os.replace(path + ".tmp", path)
        return
    q = shlex.quote(path)
    run_on(rem, f"cat > {q}.tmp && mv {q}.tmp {q} && echo WROTE", stdin=body, timeout=30.0)


def launch(rem: Optional[dict], script: str, env: Dict[str, str], info: Optional[dict] = None) -> int:
    """launch_run.sh를 env로 부르고 학습 pid를 돌려줌. 스크립트가 거절하면(인자 검사 포함) 그 까닭으로 RuntimeError.
    info가 있으면 info["dropped"] = 구성이 정해서 뺀 표준 인자들(예 ["--plan-hit-share"])."""
    assign = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items())
    # 인자 미리 검사(plan_rl --check-args, 구성과 겹치면 다시)가 그 서버에서 몇 번 돌 수 있어 넉넉히
    out = run_on(rem, f"{assign} bash {shlex.quote(script)} 2>&1", timeout=240.0)
    dropped = [ln.split()[1] for ln in out.splitlines() if ln.startswith("DROPPED ") and len(ln.split()) > 1]
    if info is not None:
        info["dropped"] = dropped
    for ln in out.splitlines():
        if ln.startswith("STARTED "):
            return int(ln.split()[-1])
        if ln.startswith("FAIL "):
            raise RuntimeError(ln[5:].strip())
    tail = [ln for ln in out.splitlines() if ln.strip()][-3:]
    raise RuntimeError("띄우지 못함" + (": " + " / ".join(tail) if tail else ""))


def poll(rem: Optional[dict], runs: str, name: str, pid: int) -> dict:
    """{alive, first: progress 첫 줄(dict) 또는 None, tail: 로그 끝 줄들}"""
    r = shlex.quote(runs.rstrip("/"))
    n = shlex.quote(name)
    cmd = (f"if kill -0 {int(pid)} 2>/dev/null; then echo ALIVE; else echo DEAD; fi; "
           f"head -n 1 {r}/{n}/progress.jsonl 2>/dev/null | cut -c1-400; echo __TAIL__; tail -n 6 {r}/{n}.log 2>/dev/null | cut -c1-200")
    out = run_on(rem, cmd, timeout=20.0)
    head, _, tail = out.partition("__TAIL__")
    lines = [ln for ln in head.splitlines() if ln.strip()]
    alive = bool(lines) and lines[0] == "ALIVE"
    first = None
    for ln in lines[1:]:
        if ln.startswith("{"):
            try:
                first = json.loads(ln)
            except ValueError:
                first = {"update": 1}
    return {"alive": alive, "first": first, "tail": [ln for ln in tail.splitlines() if ln.strip()][-6:]}


def stop(rem: Optional[dict], pid: int) -> None:
    """그 pid 하나만(시험 실행을 끝낼 때). 다른 프로세스는 건드리지 않음."""
    run_on(rem, f"kill {int(pid)} 2>/dev/null; true", timeout=20.0)


def expect_mem(mem: List[dict], recipe: str, envs: int) -> Optional[dict]:
    """예상 메모리: 같은 구성·같은 환경 수로 돈 실행의 실제 최대(지금 도는 것 포함) -> {mib, from, rough: False}.
    없으면 다른 실행에서 어림(같은 구성의 다른 환경 수는 비례, 아니면 가장 큰 기록을 환경 수로 비례) -> rough: True."""
    same = [m for m in mem if m.get("recipe") == recipe and int(m.get("envs") or 0) == int(envs) and int(m.get("max_mib") or 0) > 0]
    if same:
        m = max(same, key=lambda x: int(x["max_mib"]))
        return {"mib": int(m["max_mib"]), "from": str(m.get("name", "")), "rough": False}
    pool = [m for m in mem if m.get("recipe") == recipe and int(m.get("envs") or 0) > 0 and int(m.get("max_mib") or 0) > 0] or \
        [m for m in mem if int(m.get("envs") or 0) > 0 and int(m.get("max_mib") or 0) > 0]
    if not pool:
        return None
    m = max(pool, key=lambda x: int(x["max_mib"]))
    return {"mib": int(round(int(m["max_mib"]) * float(envs) / float(m["envs"]))), "from": str(m.get("name", "")), "rough": True}
