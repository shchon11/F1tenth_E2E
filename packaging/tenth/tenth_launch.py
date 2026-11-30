#!/usr/bin/python3
"""TENTH 실행기(설치본). 아이콘이 이것을 부른다.

  tenth-launch                 시뮬 서버를 띄우고, 준비되면 앱 창을 띄운다. 앱을 닫으면 서버도 끝낸다(PID로).
  tenth-launch check           서버만 띄워 준비되는지 보고 끝낸다(문제 찾기용).
  tenth-launch flow --out DIR  메인 -> 레이스 준비 -> 주행 -> 결과를 자동으로 밟고 화면마다 PNG를 남긴다.
                               --steps FILE: 단계 파일(화면 기다리기·누르기·캡처, game/tools/flows/*.json)을 대신 밟음
                               창은 포커스를 받지 않는 8×8 창(화면을 가로채지 않음). 결과 요약: DIR/flow_summary.json
  tenth-launch update          창 없이 새 판만 확인·받아 바꿔 달고 끝낸다(--dry-run: 확인만). 결과 한 줄 JSON
  tenth-launch rollback        바로 앞 판(<설치 폴더 옆>/.TENTH-prev)으로 되돌린다
  tenth-launch requires        서버 파이썬이 이 판의 REQUIRES.json을 채우는지(모자라면 종료 코드 1)
  공통: --no-dialog            오류를 창 대신 표준 오류로만(ssh에서)   --no-update  이번에는 새 판을 확인하지 않음

자동 갱신(run·check·flow·update): 시작할 때 훈련 허브(training_hub)의 /v1/app을 읽어 자기 VERSION과 다르면 받는다 ->
  sha256 확인 -> 임시 폴더에 풀고 파일마다 확인 -> 서버 파이썬 요구·새 실행기·새 서버 모듈 확인 -> 사용자 파일(library에 더하거나
  고친 코스·차, logs/run/data)을 옮김 -> 바꿔 닮(옛 판은 .TENTH-prev로) -> 새 실행기로 이어서 띄움. 어느 단계든 실패하면 지금 판
  그대로 띄우고 메인 화면 구석에 "업데이트 확인 실패". 설정(~/.config/tenth/*)·체크포인트·기록은 건드리지 않는다. 앱이 열려 있는
  동안(잠금)에는 바꾸지 않는다. 설정 auto_update: false로 끔. 기본은 모든 PC 켬(12-01: 허브 PC도 -- 켤 때 받음; 허브 PC는
  바꿔 단 뒤 훈련 허브 서비스를 새 코드로 다시 띄운다).
설정: ~/.config/tenth/config.yaml 한 곳(파이썬 venv, GPU, 자료·체크포인트·결과 위치, 메모리 상한, 훈련 허브 주소).
로그: 설정의 log_dir(기본 <설치 폴더>/logs): launcher.log, server-<시각>.log, app-<시각>.log
중복 실행은 <설치 폴더>/run/launcher.lock 으로 막는다. 프로세스는 PID로만 끝낸다(pkill 쓰지 않음).
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import glob
import gzip
import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
import urllib.parse

APP_DIR = os.path.dirname(os.path.realpath(__file__))
CONFIG = os.path.expanduser(os.environ.get("TENTH_CONFIG") or "~/.config/tenth/config.yaml")   # TENTH_CONFIG: 시험용 다른 설정
RUN_DIR = os.path.join(APP_DIR, "run")
DEFAULTS = {
    "python": "",                 # 서버를 돌릴 파이썬(torch가 있는 venv)
    "device": "cuda",             # cuda | cpu
    "gpu": "0",                   # 서버의 CUDA_VISIBLE_DEVICES
    "app_gpu_index": "",          # 앱(Godot) --gpu-index. 비우면 Godot이 고름
    "library": os.path.join(APP_DIR, "library"),
    "data": os.path.join(APP_DIR, "data"),
    "external": "",               # F1SIM_EXTERNAL(팀 지도 폴더). 비우면 설정 안 함
    "server_home": "",            # 서버의 HOME. 비우면 보통 HOME
    "port": 47800,
    "server_memory_max": "",      # 예: 3G. 비우면 상한 없음
    "app_memory_max": "",
    "min_free_gb": 0,
    "ready_timeout_s": 300,
    "log_dir": os.path.join(APP_DIR, "logs"),
    "keep_logs": 20,
    "training_hub": "",           # 훈련 탭이 읽는 허브 주소(http://<주소>:<포트>). 비우면 이 PC의 ssh 설정(training.yaml)으로 직접
    "auto_update": None,          # 시작할 때 허브에서 새 판을 받음. 비우면 켬(허브 PC도)
}
NO_DIALOG = False
_children: list = []


# ------------------------------------------------------------------ 설정·로그
def load_config() -> dict:
    cfg = dict(DEFAULTS)
    if os.path.isfile(CONFIG):
        text = open(CONFIG, encoding="utf-8").read()
        try:
            import yaml
            doc = yaml.safe_load(text) or {}
        except ImportError:                       # 평평한 key: value 만 쓰므로 간단히 읽는다
            doc = {}
            for line in text.splitlines():
                line = line.split(" #", 1)[0].strip()
                if not line or line.startswith("#") or ":" not in line:
                    continue
                k, v = line.split(":", 1)
                doc[k.strip()] = v.strip().strip('"').strip("'")
        cfg.update({k: v for k, v in doc.items() if v is not None})
    for k in ("python", "library", "data", "external", "server_home", "log_dir"):
        if cfg.get(k):
            cfg[k] = os.path.expanduser(str(cfg[k]))
    return cfg


class Log:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
        self.f.write(line + "\n")
        self.f.flush()
        print(f"[tenth] {msg}", file=sys.stderr, flush=True)


def rotate_logs(log_dir: str, keep: int) -> None:
    for pat in ("server-*.log", "app-*.log"):
        files = sorted(glob.glob(os.path.join(log_dir, pat)))
        for f in files[:-keep] if keep > 0 else []:
            try:
                os.remove(f)
            except OSError:
                pass


# ------------------------------------------------------------------ 사용자에게 보이는 알림
def _gui_env() -> dict:
    env = dict(os.environ)
    env.setdefault("DISPLAY", ":0")
    return env


def error_box(title: str, text: str) -> None:
    print(f"[tenth] 오류: {title}\n{text}", file=sys.stderr, flush=True)
    if NO_DIALOG:
        return
    for argv in (["zenity", "--error", "--no-wrap", "--title=TENTH", f"--text=<b>{_esc(title)}</b>\n\n{_esc(text)}"],
                 ["xmessage", "-center", f"TENTH: {title}\n\n{text}"],
                 ["notify-send", "-u", "critical", f"TENTH: {title}", text]):
        if shutil.which(argv[0]):
            subprocess.run(argv, env=_gui_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return


def info_box(text: str) -> None:
    print(f"[tenth] {text}", file=sys.stderr, flush=True)
    if NO_DIALOG:
        return
    if shutil.which("zenity"):
        subprocess.run(["zenity", "--info", "--no-wrap", "--title=TENTH", f"--text={_esc(text)}"], env=_gui_env(),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif shutil.which("notify-send"):
        subprocess.run(["notify-send", "TENTH", text], env=_gui_env())


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Progress:
    """서버가 뜨는 동안의 작은 진행 창(zenity). 취소를 누르면 cancelled()가 참."""

    def __init__(self, text: str):
        self.p = None
        self.t0 = time.time()
        if NO_DIALOG or not shutil.which("zenity"):
            return
        self.p = subprocess.Popen(["zenity", "--progress", "--pulsate", "--auto-close", "--title=TENTH", "--width=360",
                                   f"--text={text}"], stdin=subprocess.PIPE, env=_gui_env(),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)

    def cancelled(self) -> bool:
        """사용자가 취소(또는 창 닫기)했으면 참. zenity가 뜨자마자 오류로 끝난 경우(1 s 안)는 취소로 보지 않는다."""
        if self.p is None or self.p.poll() is None:
            return False
        if time.time() - self.t0 < 1.0 or self.p.returncode not in (1, 252):
            self.p = None
            return False
        return True

    def close(self) -> None:
        if self.p is None or self.p.poll() is not None:
            return
        try:
            self.p.stdin.write("100\n")
            self.p.stdin.flush()
            self.p.wait(2)
        except Exception:
            try:
                os.kill(self.p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


# ------------------------------------------------------------------ 프로세스
def _pdeathsig() -> None:
    """실행기가 어떻게 죽든(SIGKILL 포함) 자식이 SIGTERM을 받게 한다."""
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG
    except Exception:
        pass


_scope_ok = None


def scope_ok() -> bool:
    global _scope_ok
    if _scope_ok is None:
        _scope_ok = bool(shutil.which("systemd-run")) and subprocess.run(
            ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=64M", "true"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    return _scope_ok


class Proc:
    def __init__(self, name: str, argv: list, env: dict, log_path: str, memory_max: str = "", cwd: str = APP_DIR):
        self.name = name
        self.memory_max = memory_max
        if memory_max and scope_ok():
            argv = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={memory_max}", "-p", "MemorySwapMax=0"] + list(argv)
        self.log_path = log_path
        self.logf = open(log_path, "w", encoding="utf-8")
        self.p = subprocess.Popen(argv, stdout=self.logf, stderr=subprocess.STDOUT, env=env, cwd=cwd,
                                  start_new_session=True, preexec_fn=_pdeathsig)
        self.pid = self.p.pid
        self.peak_rss = 0.0
        _children.append(self)

    def alive(self) -> bool:
        return self.p.poll() is None

    def text(self) -> str:
        if not self.logf.closed:
            self.logf.flush()
        try:
            return open(self.log_path, encoding="utf-8", errors="replace").read()
        except OSError:
            return ""

    def sample(self) -> None:
        try:
            for line in open(f"/proc/{self.pid}/status"):
                if line.startswith("VmRSS:"):
                    self.peak_rss = max(self.peak_rss, int(line.split()[1]) / 1024.0)
        except OSError:
            pass

    def stop(self, timeout: float = 6.0) -> None:
        if self.p.poll() is None:
            try:
                os.kill(self.pid, signal.SIGTERM)          # PID로만
            except ProcessLookupError:
                pass
            try:
                self.p.wait(timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.kill(self.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.p.wait(3)
        if not self.logf.closed:
            self.logf.close()


def stop_all() -> None:
    for c in reversed(_children):
        c.stop()


def free_gb() -> float:
    with open("/proc/meminfo") as f:
        mi = {l.split(":")[0]: int(l.split()[1]) for l in f}
    return mi["MemAvailable"] / 1024 / 1024


def free_port(start: int) -> int:
    for port in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"{start}~{start + 49} 포트가 모두 쓰이고 있습니다")


def reason_of(text: str, rc, memory_max: str) -> str:
    """서버 로그에서 사용자에게 보일 한 줄 원인."""
    if rc in (-9, 137) and memory_max:
        return f"서버가 메모리 상한 {memory_max}를 넘어 강제 종료됐습니다(설정 server_memory_max를 올리거나 다른 작업을 줄이십시오)."
    m = re.findall(r"TENTH_ERROR (.*)", text)
    if m:
        return m[-1][:300]
    if "CUDA" in text and re.search(r"no CUDA|CUDA unavailable|cuda.*not available|No CUDA GPUs", text, re.I):
        return "CUDA GPU를 쓸 수 없습니다(설정 gpu 번호 또는 드라이버 확인. device: cpu로도 돌 수 있음)."
    m = re.findall(r"^\s*(\w+(?:Error|Exception)\b.*)$", text, re.M)
    if m:
        return m[-1][:300]
    lines = [l for l in text.strip().splitlines() if l.strip()]
    if rc is not None:
        return (lines[-1][:300] if lines else "") + f" (종료 코드 {rc})"
    return lines[-1][:300] if lines else "로그가 비어 있습니다"


def acquire_lock():
    os.makedirs(RUN_DIR, exist_ok=True)
    fd = os.open(os.path.join(RUN_DIR, "launcher.lock"), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    os.ftruncate(fd, 0)
    os.write(fd, str(os.getpid()).encode())
    return fd


def kill_stale_server(log: Log) -> None:
    """지난 실행기가 비정상으로 끝나 남은 서버(pid 파일)를 PID로 끝낸다."""
    pf = os.path.join(RUN_DIR, "server.pid")
    try:
        pid = int(open(pf).read().split()[0])
        cmd = open(f"/proc/{pid}/cmdline").read()
    except (OSError, ValueError, IndexError):
        return
    if "f1sim.server" in cmd and APP_DIR in open(f"/proc/{pid}/environ", errors="replace").read():
        log(f"지난 실행에서 남은 서버 PID {pid}를 끝냅니다")
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


# ------------------------------------------------------------------ 서버·앱 시작
def server_env(cfg: dict) -> dict:
    env = dict(os.environ)
    real_home = os.path.expanduser("~")
    env.update(OMP_NUM_THREADS="1", TORCHINDUCTOR_COMPILE_THREADS="1", F1SIM_RACELINE_CACHE_ONLY="1",
               PYTHONUNBUFFERED="1", PYTHONPATH=os.path.join(APP_DIR, "server"),
               TENTH_LIBRARY=cfg["library"], TENTH_DATA=cfg["data"], TENTH_APP_DIR=APP_DIR)
    env["CUDA_VISIBLE_DEVICES"] = str(cfg["gpu"]) if str(cfg["device"]).startswith("cuda") else ""
    if cfg.get("external"):
        env["F1SIM_EXTERNAL"] = cfg["external"]
    if str(cfg.get("training_hub") or "").strip():
        env["TENTH_TRAINING_HUB"] = str(cfg["training_hub"]).strip()      # 서버 training.py가 원격을 이 허브로만 읽음
    if cfg.get("server_home"):
        # 옛 코드의 ~/.cache/f1sim, ~/f1sim_runs, ~/.f1sim/maps 를 이 폴더 안에서 찾게 한다(기존 폴더를 건드리지 않음).
        # 파이썬 사용자 패키지(~/.local, torch가 여기 있을 수 있음)는 진짜 홈의 것을 그대로 쓴다.
        env["HOME"] = cfg["server_home"]
        env.setdefault("PYTHONUSERBASE", os.path.join(real_home, ".local"))
    return env


def check_setup(cfg: dict) -> str:
    """시작 전에 알 수 있는 설정 문제(한 줄). 없으면 빈 문자열."""
    py = cfg.get("python") or ""
    if not py or not os.access(py, os.X_OK):
        return f"설정한 파이썬이 없습니다: {py or '(비어 있음)'} — {CONFIG}의 python을 고치십시오."
    if not os.path.isdir(cfg["library"]):
        return f"자료 폴더가 없습니다: {cfg['library']} — {CONFIG}의 library를 고치십시오."
    if not os.path.isdir(os.path.join(APP_DIR, "server", "f1sim")):
        return f"서버 코드가 없습니다: {APP_DIR}/server/f1sim — 다시 설치하십시오(packaging/tenth/update.sh)."
    if not os.access(os.path.join(APP_DIR, "tenth.x86_64"), os.X_OK):
        return f"앱 실행 파일이 없습니다: {APP_DIR}/tenth.x86_64 — 다시 설치하십시오."
    if cfg.get("server_home") and not os.path.isdir(cfg["server_home"]):
        return f"server_home 폴더가 없습니다: {cfg['server_home']}"
    need = float(cfg.get("min_free_gb") or 0)
    if need > 0 and free_gb() < need:
        return f"가용 메모리 {free_gb():.1f} GB가 필요한 {need:g} GB보다 적습니다. 다른 작업을 줄이고 다시 여십시오."
    return ""


def start_server(cfg: dict, port: int, stamp: str, log: Log) -> Proc:
    os.makedirs(cfg["data"], exist_ok=True)
    argv = [cfg["python"], "-m", "tenth_boot", "f1sim.server", "--device", str(cfg["device"]), "--port", str(port)]
    srv = Proc("server", argv, server_env(cfg), os.path.join(cfg["log_dir"], f"server-{stamp}.log"),
               memory_max=str(cfg.get("server_memory_max") or ""))
    with open(os.path.join(RUN_DIR, "server.pid"), "w") as f:
        f.write(f"{srv.pid}\n")
    log(f"서버 PID {srv.pid} 포트 {port} 장치 {cfg['device']} gpu={cfg['gpu']} 로그 {srv.log_path}")
    return srv


def wait_ready(srv: Proc, timeout: float, progress: Progress = None):
    t_end = time.time() + timeout
    while time.time() < t_end:
        m = re.search(r"TENTH_SERVER_READY (.*)", srv.text())
        if m:
            return json.loads(m.group(1)), ""
        if not srv.alive():
            return None, reason_of(srv.text(), srv.p.returncode, srv.memory_max)
        if progress is not None and progress.cancelled():
            return None, "취소"
        srv.sample()
        time.sleep(0.2)
    return None, f"서버가 {timeout:.0f} s 안에 준비되지 않았습니다. " + reason_of(srv.text(), None, srv.memory_max)


def cpu_fallback(cfg: dict, ready: dict, log: Log) -> None:
    """설정은 cuda인데 서버가 CPU로 떴으면(GPU 번호가 틀렸거나 CUDA를 못 씀) 알린다. 서버는 그대로 돈다(약 0.4배 느림)."""
    if str(cfg["device"]).startswith("cuda") and ready.get("device") != "cuda":
        msg = f"GPU(gpu: {cfg['gpu']})를 쓸 수 없어 시뮬이 CPU로 돕니다(실시간의 약 0.4배). {CONFIG}의 gpu를 확인하십시오."
        log("주의: " + msg)
        if not NO_DIALOG and shutil.which("notify-send"):
            subprocess.Popen(["notify-send", "-u", "critical", "TENTH", msg], env=_gui_env(),
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def app_env() -> dict:
    env = dict(os.environ)
    env.setdefault("DISPLAY", ":0")
    if "XAUTHORITY" not in env:
        xa = f"/run/user/{os.getuid()}/gdm/Xauthority"
        if os.path.isfile(xa) and not os.path.isfile(os.path.expanduser("~/.Xauthority")):
            env["XAUTHORITY"] = xa
    env.pop("WAYLAND_DISPLAY", None)              # M1은 X11에서 확인함
    return env


def app_argv(cfg: dict, pre: list, user: list, exe: str = "") -> list:
    argv = [exe or os.path.join(APP_DIR, "tenth.x86_64")] + list(pre)
    if str(cfg.get("app_gpu_index", "")).strip() != "":
        argv += ["--gpu-index", str(cfg["app_gpu_index"])]
    return argv + ["--"] + list(user)


# ------------------------------------------------------------------ 자동 갱신(허브에서 새 판)
#: 받는 쪽이 알리는 TCP 조각 크기(hub.py TCP_MSS와 같은 까닭: 연구실 PC의 Tailscale 길은 MTU 1280 WireGuard 터널 안이라
#: 가득 찬 조각이 쪼개져 버려진다. 1100이면 2 MB에 0.28 s, 기본값은 17 s -- 2026-11-30 잼). 옛 허브여도 이 값이 이긴다
UPD_MSS = 1100
#: 그 PC에서 생긴 폴더: 바꿔 달 때 새 판으로 옮긴다(로그·잠금·설치본 안 자료)
KEEP_DIRS = ("logs", "run", "data")
#: 화면 문구(메인 화면 구석 한 줄 · 진행 창 · 오류 창). 앱 문구 표(docs/pm/sim-copy-2026-11-30/COPY.md)의 업데이트·실행기 줄과 1:1
NOTE_FAIL = "업데이트 확인 실패"
NOTE_BAD = "업데이트 실패 · 이전 버전 실행"
NOTE_NEEDS = "업데이트에 필요: %s"
NOTE_DISK = "업데이트에 디스크 %.1f GB 필요"
SAY_DOWNLOAD = "업데이트 받는 중  %s / %s MB"        # 실제로 받는 양(바뀐 파일만이면 그 합)
SAY_CHECK = "확인 중"
SAY_INSTALL = "설치 중"
SAY_SERVER = "서버 시작 중"
ERR_CANT_START = "시작할 수 없습니다"
ERR_SERVER_DOWN = "시뮬 서버를 시작하지 못했습니다"
ERR_APP_EXIT = "앱이 시작하자마자 종료됐습니다"
ERR_SERVER_ENDED = "시뮬 서버가 종료됐습니다"
ERR_LAUNCHER = "런처 오류"


class Cancelled(Exception):
    pass


def side_dir(name: str) -> str:
    """설치 폴더 옆 숨은 폴더(<부모>/.<설치 이름>-<name>): 같은 파일 시스템이라 바꿔 달기가 이름 바꾸기 한 번이다."""
    return os.path.join(os.path.dirname(APP_DIR), f".{os.path.basename(APP_DIR)}-{name}")


def read_version(d: str = APP_DIR) -> dict:
    v = {}
    try:
        with open(os.path.join(d, "VERSION"), encoding="utf-8") as f:
            for line in f:
                k, _, rest = line.strip().partition(" ")
                if k:
                    v[k] = rest
    except OSError:
        pass
    return v


def version_id(d: str = APP_DIR) -> str:
    """판 이름 = "<commit> <빌드 시각>"(publish.py와 같음). VERSION이 없으면 빈 문자열."""
    v = read_version(d)
    return f"{v['commit']} {v['built']}" if v.get("commit") and v.get("built") else ""


def auto_update_on(cfg: dict) -> bool:
    """앱의 설정 화면 값(~/.config/tenth/settings.json auto_update)이 있으면 그것, 없으면 config.yaml, 둘 다 없으면 켬.
    (12-01) 허브 PC(이 PC에서 빌드·update.sh)도 켬: 책임자 요청 '켤 때 자동 업데이트'. 예전엔 허브 PC를 꺼서 앱이 열린 채
    update.sh를 돌리면 그 PC만 손으로 다시 깔아야 했다. 허브 서비스는 바꿔 단 뒤 다시 띄운다(restart_hub)."""
    s = _read_json(os.path.join(os.path.dirname(CONFIG), "settings.json"))
    if s.get("auto_update") is not None:
        return bool(s["auto_update"])
    v = cfg.get("auto_update")
    if v is None or str(v).strip() == "":
        return True
    return str(v).strip().lower() not in ("false", "0", "no", "off")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _read_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


class _Conn(http.client.HTTPConnection):
    """연결하기 전에 TCP_MAXSEG를 건다(UPD_MSS)."""

    def connect(self):
        err = None
        for af, st, pr, _c, sa in socket.getaddrinfo(self.host, self.port, 0, socket.SOCK_STREAM):
            s = socket.socket(af, st, pr)
            try:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG, UPD_MSS)
            except OSError:
                pass
            s.settimeout(self.timeout)
            try:
                s.connect(sa)
            except OSError as exc:
                err = exc
                s.close()
                continue
            self.sock = s
            return
        raise err or OSError(f"{self.host}에 닿지 않음")


def hub_get(base: str, path: str, timeout: float, headers: dict = None):
    u = urllib.parse.urlparse(base if "://" in base else "http://" + base)
    c = _Conn(u.hostname or "", u.port or 80, timeout=timeout)
    c.request("GET", path, headers=dict({"User-Agent": "tenth-launch"}, **(headers or {})))
    return c, c.getresponse()


#: 서버 파이썬에서 돌리는 요구 확인(torch를 가져오지 않고 설치 정보만 읽음). 인자 = requires JSON. 출력 = 모자란 것 목록 JSON
REQ_CHECK = r'''
import json, sys
req = json.loads(sys.argv[1])
def v(s):
    out = []
    for p in str(s).split("+")[0].split(".")[:3]:
        n = ""
        for ch in p:
            if not ch.isdigit():
                break
            n += ch
        out.append(int(n or 0))
    return tuple(out)
need = []
py = str(req.get("python") or "")
if py and sys.version_info[:3] < v(py):
    need.append("python %s 이상 (지금 %s)" % (py, sys.version.split()[0]))
from importlib import metadata as md
for name, minv in (req.get("packages") or {}).items():
    try:
        have = md.version(name)
    except Exception:
        have = None
    if have is None:
        need.append("%s%s (없음)" % (name, (" " + minv + " 이상") if minv else ""))
    elif minv and v(have) < v(minv):
        need.append("%s %s 이상 (지금 %s)" % (name, minv, have.split("+")[0]))
print(json.dumps(need, ensure_ascii=False))
'''


def requires_missing(py: str, req: dict) -> list:
    """서버 파이썬(py)이 요구(req)를 못 채우는 것들. 빈 목록 = 됨."""
    if not req:
        return []
    if not py or not os.access(py, os.X_OK):
        return [f"서버 파이썬 {py or '(설정 없음)'}"]
    try:
        r = subprocess.run([py, "-c", REQ_CHECK, json.dumps(req)], capture_output=True, text=True, timeout=60)
        return list(json.loads(r.stdout.strip().splitlines()[-1]))
    except Exception:
        return [f"서버 파이썬 {py} 확인 못 함"]


class UpdateUI:
    """갱신 진행 창(zenity). 준비 표시와 같은 문턱: 0.3 s 안에 끝나면 띄우지 않고, 띄우면 0.6 s는 둔다. 글자 = 낱말 + 값.
    취소(그 창의 취소·닫기) = 그만: 받던 것은 남겨 두고(다음에 이어받음) 지금 판으로 띄운다."""

    def __init__(self, show: bool):
        self.show = show and not NO_DIALOG and bool(shutil.which("zenity"))
        self.t0 = time.time()
        self.p = None
        self.shown = 0.0
        self.text = ""
        self.pct = 0
        self.last = 0.0

    def say(self, text: str, pct=None, force: bool = False) -> None:
        self.text = text
        if pct is not None:
            self.pct = max(0, min(99, int(pct)))
        if not self.show:
            return
        now = time.time()
        if self.p is None:
            if now - self.t0 < 0.3:
                return
            self.p = subprocess.Popen(["zenity", "--progress", "--title=TENTH", "--width=420", "--auto-close",
                                       f"--text={text}", f"--percentage={self.pct}"], stdin=subprocess.PIPE,
                                      env=_gui_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
            self.shown = now
        if not force and now - self.last < 0.1:
            return
        self.last = now
        try:
            self.p.stdin.write(f"{self.pct}\n# {text}\n")
            self.p.stdin.flush()
        except (OSError, ValueError):
            pass

    def bytes(self, got: int, total: int) -> None:
        f = "%.1f" if total < 20e6 else "%.0f"                    # 작은 갱신은 소수 한 자리(예: 2.1 / 5.8 MB)
        self.say(SAY_DOWNLOAD % (f % (got / 1e6), f % (total / 1e6)), 100.0 * got / max(1, total))

    def cancelled(self) -> bool:
        if self.p is None or self.p.poll() is None:
            return False
        if time.time() - self.shown < 1.5 or self.p.returncode not in (1, 252):
            self.p, self.show = None, False                # 창을 띄우지 못함(화면 없음 등): 취소가 아님, 창 없이 계속
            return False
        return True

    def close(self) -> None:
        if self.p is None:
            return
        if self.p.poll() is None:
            time.sleep(max(0.0, 0.6 - (time.time() - self.shown)))
            try:
                self.p.stdin.write("100\n")
                self.p.stdin.close()
                self.p.wait(2)
            except Exception:
                try:
                    os.kill(self.p.pid, signal.SIGTERM)       # PID로만
                except ProcessLookupError:
                    pass
        self.p = None


def download_bundle(hub: str, app: dict, part: str, ui: UpdateUI, timeout: float = 20.0) -> None:
    """묶음을 part로(있으면 이어받음: Range). 다 받으면 sha256 확인, 다르면 지우고 실패."""
    size = int(app["bytes"])
    have = os.path.getsize(part) if os.path.isfile(part) else 0
    if have > size:
        os.remove(part)
        have = 0
    if have < size:
        c, r = hub_get(hub, "/v1/app/bundle?" + urllib.parse.urlencode({"sha": app["sha256"]}), timeout,
                       {"Range": f"bytes={have}-"} if have else None)
        try:
            if r.status == 200:
                have, mode = 0, "wb"
            elif r.status == 206:
                mode = "ab"
            else:
                raise RuntimeError(f"허브 응답 {r.status}: {r.read()[:200].decode('utf-8', 'replace')}")
            ui.bytes(have, size)
            with open(part, mode) as f:
                while True:
                    if ui.cancelled():
                        raise Cancelled()
                    b = r.read(1 << 18)
                    if not b:
                        break
                    f.write(b)
                    have += len(b)
                    ui.bytes(have, size)
        finally:
            c.close()
    if have != size:
        raise RuntimeError(f"받다 끊김({have / 1e6:.1f} / {size / 1e6:.1f} MB, 다음에 이어받음)")
    ui.say(SAY_CHECK, 99, force=True)
    if _sha256(part) != app["sha256"]:
        os.remove(part)
        raise RuntimeError("묶음 sha256이 다름(지움)")


#: 바뀐 파일만 받는 양이 전체 묶음의 이만큼을 넘으면 전체 묶음(오래된 판·설치본이 목록과 많이 다를 때)
DELTA_MAX_FRAC = 0.6


def _safe_arc(arc: str) -> list:
    parts = arc.split("/")
    if arc.startswith("/") or ".." in parts or len(parts) < 2 or parts[0] not in ("app", "data"):
        raise RuntimeError(f"목록에 모르는 항목: {arc}")
    return parts


def delta_plan(hub: str, app: dict, cfg: dict, timeout: float = 20.0) -> Optional[dict]:
    """(12-01) 바뀐 파일만 받을 계획: 허브의 판 목록(파일마다 sha256·크기·gz 크기)을 이 설치본(app/)·server_home(data/)의
    파일과 견준다(sha256까지). 같은 파일은 그대로 쓰고(reuse), 다르거나 없는 것만 받는다(fetch). 목록이 없는 옛 허브면 None."""
    msha = str(app.get("manifest_sha256") or "")
    if not msha:
        return None
    c, r = hub_get(hub, "/v1/app/manifest?" + urllib.parse.urlencode({"sha": msha}), timeout)
    try:
        body = r.read()
    finally:
        c.close()
    if r.status != 200:
        raise RuntimeError(f"허브 응답 {r.status}")
    if hashlib.sha256(body).hexdigest() != msha:
        raise RuntimeError("목록 sha256이 다름")
    man = json.loads(body.decode("utf-8"))
    if str(man.get("id") or "") != str(app.get("id") or ""):
        raise RuntimeError("목록의 판이 다름")
    sh = cfg.get("server_home")
    reuse, fetch = {}, {}
    for arc, ent in (man.get("files") or {}).items():
        parts = _safe_arc(arc)
        rel = os.path.join(*parts[1:])
        if parts[0] == "app":
            src = os.path.join(APP_DIR, rel)
            if os.path.isfile(src) and not os.path.islink(src) and os.path.getsize(src) == ent["size"] \
                    and _sha256(src) == ent["sha256"]:
                reuse[arc] = src
                continue
        else:
            if not sh:
                continue                                    # server_home이 비면 자료는 그대로(install_server_data와 같음)
            dst = os.path.join(sh, rel)
            if os.path.isfile(dst) and os.path.getsize(dst) == ent["size"] and _sha256(dst) == ent["sha256"]:
                continue
        fetch[arc] = ent
    uniq = {e["sha256"]: e for e in fetch.values()}
    return {"man": man, "reuse": reuse, "fetch": fetch, "bytes": sum(int(e.get("gz") or e["size"]) for e in uniq.values()),
            "files": len(uniq)}


def download_blobs(hub: str, plan: dict, blobs: str, ui: UpdateUI, timeout: float = 20.0) -> None:
    """받을 파일의 gzip을 blobs/<sha>.gz로(있으면 이어받음: Range). 진행 = 받는 양의 합."""
    os.makedirs(blobs, exist_ok=True)
    uniq = {e["sha256"]: e for e in plan["fetch"].values()}
    for fn in os.listdir(blobs):                            # 다른 판을 받다 남은 조각
        if fn.split(".")[0] not in uniq:
            os.remove(os.path.join(blobs, fn))
    total, done_b = int(plan["bytes"]), 0
    ui.bytes(0, total)
    for sha, ent in uniq.items():
        size = int(ent.get("gz") or 0)
        done = os.path.join(blobs, sha + ".gz")
        if os.path.isfile(done) and os.path.getsize(done) == size:
            done_b += size
            continue
        part = done + ".part"
        have = os.path.getsize(part) if os.path.isfile(part) else 0
        if have > size:
            os.remove(part)
            have = 0
        if have < size:
            c, r = hub_get(hub, "/v1/app/file?" + urllib.parse.urlencode({"sha": sha}), timeout,
                           {"Range": f"bytes={have}-"} if have else None)
            try:
                if r.status == 200:
                    have, mode = 0, "wb"
                    n = r.getheader("Content-Length")
                    if n is not None and int(n) != size:
                        raise RuntimeError(f"파일 크기가 다름({sha[:12]}: 목록 {size}, 허브 {n})")
                elif r.status == 206:
                    mode = "ab"
                else:
                    raise RuntimeError(f"허브 응답 {r.status}: {r.read()[:200].decode('utf-8', 'replace')}")
                with open(part, mode) as f:
                    while True:
                        if ui.cancelled():
                            raise Cancelled()
                        b = r.read(1 << 18)
                        if not b:
                            break
                        f.write(b)
                        have += len(b)
                        ui.bytes(done_b + have, total)
            finally:
                c.close()
        if have != size:
            raise RuntimeError(f"받다 끊김({(done_b + have) / 1e6:.1f} / {total / 1e6:.1f} MB, 다음에 이어받음)")
        os.replace(part, done)
        done_b += size
        ui.bytes(done_b, total)
    ui.say(SAY_CHECK, 99, force=True)


def assemble_delta(plan: dict, blobs: str, new_dir: str, data_dir: str, ui: UpdateUI) -> dict:
    """새 판을 임시 폴더에 조립: 같은 파일은 지금 설치본에서, 바뀐 것은 받은 gzip에서. 파일마다 목록의 sha256과 맞춰 봄.
    목록에 없는 파일(새 판에서 지운 것)은 새 폴더에 없다. 반환: 목록(unpack_bundle과 같은 꼴)."""
    for d in (new_dir, data_dir):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    man = plan["man"]
    for arc, ent in (man.get("files") or {}).items():
        parts = _safe_arc(arc)
        if parts[0] == "data" and arc not in plan["fetch"]:
            continue                                        # server_home에 같은 것이 있음
        dst = os.path.join(new_dir if parts[0] == "app" else data_dir, *parts[1:])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if arc in plan["reuse"]:
            src = open(plan["reuse"][arc], "rb")
        elif arc in plan["fetch"]:
            src = gzip.open(os.path.join(blobs, ent["sha256"] + ".gz"), "rb")
        else:
            raise RuntimeError(f"빠진 파일: {arc}")
        h = hashlib.sha256()
        with src, open(dst, "wb") as f:
            for blk in iter(lambda: src.read(1 << 20), b""):
                h.update(blk)
                f.write(blk)
        if h.hexdigest() != ent["sha256"]:
            if arc in plan["fetch"]:
                os.remove(os.path.join(blobs, ent["sha256"] + ".gz"))   # 다음에는 새로 받게
            raise RuntimeError(f"파일 확인 실패: {arc}")
        os.chmod(dst, int(ent.get("mode") or 0o644))
        if ui.cancelled():
            raise Cancelled()
    return man


def unpack_bundle(bundle: str, new_dir: str, data_dir: str, ui: UpdateUI) -> dict:
    """새 판을 임시 폴더에 푼다(app/ -> new_dir, data/ -> data_dir). 파일마다 MANIFEST.json의 sha256과 맞춰 보고, 빠지거나
    모르는 항목(링크·절대 경로·..)이 있으면 실패. 반환: 묶음의 MANIFEST."""
    for d in (new_dir, data_dir):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    man, seen = None, set()
    with tarfile.open(bundle, "r:gz") as tar:
        for m in tar:
            if ui.cancelled():
                raise Cancelled()
            if m.name == "MANIFEST.json" and man is None:
                man = json.load(tar.extractfile(m))
                continue
            if man is None:
                raise RuntimeError("묶음 첫 항목이 MANIFEST.json이 아님")
            name = m.name
            parts = name.split("/")
            ent = (man.get("files") or {}).get(name)
            if not m.isfile() or ent is None or name.startswith("/") or ".." in parts or parts[0] not in ("app", "data") \
                    or len(parts) < 2:
                raise RuntimeError(f"묶음에 모르는 항목: {name}")
            dst = os.path.join(new_dir if parts[0] == "app" else data_dir, *parts[1:])
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            h = hashlib.sha256()
            src = tar.extractfile(m)
            with open(dst, "wb") as f:
                for blk in iter(lambda: src.read(1 << 20), b""):
                    h.update(blk)
                    f.write(blk)
            if h.hexdigest() != ent["sha256"]:
                raise RuntimeError(f"파일 확인 실패: {name}")
            os.chmod(dst, int(ent.get("mode") or 0o644))
            seen.add(name)
            ui.say(SAY_CHECK, 99)
    if man is None:
        raise RuntimeError("묶음에 MANIFEST.json이 없음")
    missing = set(man.get("files") or {}) - seen
    if missing:
        raise RuntimeError(f"묶음에 빠진 파일 {len(missing)}개")
    return man


def carry_user_files(old: str, new: str, new_files: dict) -> list:
    """옛 판 library/에서 사용자가 더하거나 고친 파일을 새 판으로 옮긴다(설정·기록은 설치본 밖이라 그대로).
    기준 = 옛 판의 MANIFEST.json(빌드가 실은 파일과 sha256):
      - 실은 적 없는 파일(사용자 코스·차·지도·드라이버) -> 옮김. 옛 판에 MANIFEST가 없으면(첫 갱신) 새 판에 없는 파일을 다 옮김
      - 실은 파일인데 사용자가 고침(출발선 등) + 새 판이 그 파일을 바꾸지 않음 -> 고친 것을 옮김
      - 새 판이 바꾼 파일 -> 새 판 것(옛 것은 .TENTH-prev에 남음)"""
    old_man = _read_json(os.path.join(old, "MANIFEST.json")).get("files")
    out = []
    for d, _dirs, files in os.walk(os.path.join(old, "library")):
        for fn in files:
            p = os.path.join(d, fn)
            rel = os.path.relpath(p, old)
            if fn.endswith(".tmp") or os.path.islink(p) or not os.path.isfile(p):
                continue
            shipped_new = new_files.get(rel)
            shipped_old = (old_man or {}).get(rel)
            if shipped_new is not None:
                if shipped_old is None or shipped_new["sha256"] != shipped_old["sha256"]:
                    continue
                if _sha256(p) == shipped_old["sha256"]:
                    continue
            elif shipped_old is not None:
                continue                                    # 새 판에서 빠진 파일
            dst = os.path.join(new, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(p, dst)
            out.append(rel)
    return out


def fix_bank_root(new: str, cfg: dict) -> int:
    """install.sh --bank-root와 같은 일: 코스 파일의 /data/compbench/banks를 <server_home>/banks로(그 PC에 자료를 보낸 자리)."""
    sh = cfg.get("server_home")
    if not sh:
        return 0
    n = 0
    for f in glob.glob(os.path.join(new, "library", "courses", "*.course.yaml")):
        t = open(f, encoding="utf-8").read()
        if "/data/compbench/banks" in t:
            with open(f, "w", encoding="utf-8") as g:
                g.write(t.replace("/data/compbench/banks", os.path.join(sh, "banks")))
            n += 1
    return n


def install_server_data(data_dir: str, man: dict, cfg: dict, log: Log) -> tuple:
    """서버 자료(data/)를 server_home에: 없거나 다른 파일만 임시 이름으로 쓴 뒤 바꿔 단다. 지우지 않는다."""
    sh = cfg.get("server_home")
    files = {k[5:]: v for k, v in (man.get("files") or {}).items() if k.startswith("data/")}
    if not files:
        return 0, 0
    if not sh:
        log("server_home이 비어 있어 서버 자료는 그대로 둠")
        return 0, 0
    added = replaced = 0
    for rel, ent in sorted(files.items()):
        dst = os.path.join(sh, rel)
        if os.path.isfile(dst) and os.path.getsize(dst) == ent["size"] and _sha256(dst) == ent["sha256"]:
            continue
        existed = os.path.exists(dst)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(data_dir, rel), dst + ".tenth-tmp")
        os.chmod(dst + ".tenth-tmp", int(ent.get("mode") or 0o644))
        os.replace(dst + ".tenth-tmp", dst)
        replaced += existed
        added += not existed
    return added, replaced


def staged_checks(new: str, cfg: dict) -> str:
    """바꿔 달기 전에: 새 실행기가 도는지, 서버 파이썬으로 새 서버 모듈이 다 읽히는지. 문제면 한 줄, 없으면 빈 문자열."""
    r = subprocess.run([sys.executable, os.path.join(new, "tenth-launch"), "--version"], capture_output=True, text=True,
                       timeout=60)
    if r.returncode != 0:
        return "새 실행기가 돌지 않음: " + reason_of(r.stdout + r.stderr, r.returncode, "")
    env = server_env(cfg)
    env.update(PYTHONPATH=os.path.join(new, "server"), TENTH_APP_DIR=new)
    if os.path.realpath(cfg["library"]) == os.path.realpath(os.path.join(APP_DIR, "library")):
        env["TENTH_LIBRARY"] = os.path.join(new, "library")
    r = subprocess.run([cfg["python"], "-m", "tenth_boot", "--check"], env=env, cwd=new, capture_output=True, text=True,
                       timeout=300)
    if r.returncode != 0 or "TENTH_CHECK_OK" not in r.stdout:
        return "새 서버 모듈을 읽지 못함: " + reason_of(r.stdout + r.stderr, r.returncode, "")
    return ""


def _exchange(a: str, b: str) -> bool:
    """두 폴더를 한 번에 맞바꾼다(renameat2 RENAME_EXCHANGE). 못 하면 거짓."""
    try:
        fn = ctypes.CDLL(None, use_errno=True).renameat2
    except (OSError, AttributeError):
        return False
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    return fn(-100, os.fsencode(a), -100, os.fsencode(b), 2) == 0


def swap_dirs(live: str, other: str) -> None:
    """live 자리에 other의 판을 단다(KEEP_DIRS = 로그·잠금·자료는 live 자리에 남김). 끝나면 other 자리에 예전 live 판."""
    moved = []
    try:
        for k in KEEP_DIRS:
            src, dst = os.path.join(live, k), os.path.join(other, k)
            if os.path.lexists(src) and not os.path.lexists(dst):
                os.rename(src, dst)
                moved.append(k)
        if not _exchange(other, live):
            tmp = live + ".tenth-swap"
            os.rename(live, tmp)
            try:
                os.rename(other, live)
            except OSError:
                os.rename(tmp, live)
                raise
            os.rename(tmp, other)
    except Exception:
        for k in moved:
            try:
                os.rename(os.path.join(other, k), os.path.join(live, k))
            except OSError:
                pass
        raise
    shutil.rmtree(os.path.join(live, "run", "capture_host"), ignore_errors=True)   # 옛 실행 파일의 하드 링크


def recover_interrupted(log: Log) -> None:
    """바꿔 달기가 중간에 끊겼으면(KEEP_DIRS를 새 판 폴더로 옮긴 뒤 맞바꾸기 전) 그 폴더들을 설치 폴더로 되돌린다. 잠금을 쥔 뒤에만."""
    new = side_dir("new")
    for k in KEEP_DIRS:
        src, dst = os.path.join(new, k), os.path.join(APP_DIR, k)
        if not os.path.isdir(src):
            continue
        if os.path.lexists(dst):                         # 그새 다시 생김(로그·잠금): 지우지 않게 옆에 둠
            dst = os.path.join(APP_DIR, f"{k}.recovered-{time.strftime('%Y%m%d-%H%M%S')}")
        os.rename(src, dst)
        log(f"끊긴 갱신에서 {k}/를 되돌림 -> {dst}")


def restart_hub(log: Log) -> None:
    """(12-01) 허브 PC(~/.config/tenth/hub.yaml)에서 새 판을 바꿔 달았으면: 훈련 허브 서비스가 설치 폴더의 서버 코드로 돌므로
    새 코드로 다시 띄운다(돌고 있을 때만, try-restart). 새 판의 실행기가 부른다(바꿔 단 뒤 이어서 띄울 때, 또는 update 명령).
    실패해도 앱은 그대로 뜬다(허브는 옛 코드로 계속)."""
    if not (os.path.isfile(os.path.expanduser("~/.config/tenth/hub.yaml"))
            and os.path.isfile(os.path.expanduser("~/.config/systemd/user/tenth-hub.service"))):   # install_hub.sh가 둔 서비스
        return
    try:
        r = subprocess.run(["systemctl", "--user", "try-restart", "tenth-hub.service"], capture_output=True, text=True, timeout=30)
        log("훈련 허브 다시 띄움(새 판 코드)" if r.returncode == 0 else f"훈련 허브를 다시 띄우지 못함: {(r.stderr or '').strip()[:200]}")
    except (OSError, subprocess.SubprocessError) as exc:
        log(f"훈련 허브를 다시 띄우지 못함: {exc!r}")


def auto_update(cfg: dict, log: Log, show: bool = True, dry: bool = False) -> dict:
    """허브의 최신 판과 다르면 받아 바꿔 단다. 반환 {state, from, to, note, why, ...}.
    state: off | nohub | none(허브에 배포 없음) | same | bad(여기서 뜨지 않았던 판) | blocked(파이썬 요구) | dry | cancelled |
           failed | installed. note = 메인 화면 구석 한 줄(없으면 빈 문자열)."""
    res = {"state": "", "from": version_id(), "to": "", "note": ""}
    if not auto_update_on(cfg):
        return dict(res, state="off")
    hub = str(cfg.get("training_hub") or "").strip()
    if not hub:
        return dict(res, state="nohub")
    work = side_dir("update")
    try:
        c, r = hub_get(hub, "/v1/app", 3.0)
        body = r.read()
        c.close()
        if r.status == 404:
            return dict(res, state="none")
        if r.status != 200:
            raise RuntimeError(f"허브 응답 {r.status}")
        app = json.loads(body.decode("utf-8"))["app"]
    except Exception as exc:
        log(f"새 판 확인 못 함(허브 {hub}): {exc!r}")
        return dict(res, state="failed", note=NOTE_FAIL, why=str(exc) or exc.__class__.__name__)
    res["to"] = str(app.get("id") or "")
    if not res["to"] or res["to"] == res["from"]:
        return dict(res, state="same")
    if _read_json(os.path.join(work, "bad.json")).get("id") == res["to"]:
        log(f"새 판 {res['to']}은 이 PC에서 뜨지 않아 되돌렸던 판: 받지 않음")
        return dict(res, state="bad", note=NOTE_BAD)
    need = requires_missing(cfg.get("python") or "", app.get("requires") or {})
    if need:
        note = NOTE_NEEDS % ", ".join(need)
        log(f"새 판 {res['to']}을 받지 않음(서버 파이썬 {cfg.get('python')}): {note}")
        return dict(res, state="blocked", note=note, needs=need)
    if dry:
        return dict(res, state="dry", bytes=int(app.get("bytes") or 0))
    need_b = int(app.get("bytes") or 0) + 2 * int(app.get("unpacked_bytes") or 0) + (200 << 20)
    try:
        os.makedirs(work, exist_ok=True)
        free = shutil.disk_usage(work).free
    except OSError as exc:
        return dict(res, state="failed", note=NOTE_FAIL, why=str(exc))
    if free < need_b:
        note = NOTE_DISK % (need_b / 1e9)
        log(f"{note} (남은 {free / 1e9:.1f} GB, {work})")
        return dict(res, state="failed", note=note, why="disk")
    ui = UpdateUI(show)
    new_dir, data_dir = side_dir("new"), os.path.join(work, "data")
    part = os.path.join(work, f"{app['sha256'][:16]}.tar.gz.part")
    blobs = os.path.join(work, "blobs")
    t0 = time.time()
    try:
        for f in glob.glob(os.path.join(work, "*.tar.gz.part")):
            if f != part:
                os.remove(f)                                # 지난번 다른 판의 받다 만 것
        # (12-01) 바뀐 파일만: 목록을 받아 이 설치본·server_home과 견주고, 받는 양이 전체의 DELTA_MAX_FRAC 이하면 그것만
        plan = None
        try:
            plan = delta_plan(hub, app, cfg)
        except Exception as exc:
            log(f"바뀐 파일 목록을 쓰지 못함(전체 묶음으로): {exc!r}")
        if plan is not None and plan["bytes"] <= DELTA_MAX_FRAC * int(app["bytes"]):
            res["mode"], res["bytes"] = "delta", int(plan["bytes"])
            log(f"새 판 받기(바뀐 파일만): {res['from'] or '(판 없음)'} -> {res['to']} (파일 {plan['files']}개 "
                f"{plan['bytes'] / 1e6:.1f} MB / 전체 묶음 {int(app['bytes']) / 1e6:.0f} MB, 그대로 쓰는 파일 {len(plan['reuse'])}개, 허브 {hub})")
            download_blobs(hub, plan, blobs, ui)
            t_dl = time.time() - t0
            man = assemble_delta(plan, blobs, new_dir, data_dir, ui)
        else:
            res["mode"], res["bytes"] = "full", int(app["bytes"])
            log(f"새 판 받기: {res['from'] or '(판 없음)'} -> {res['to']} ({int(app['bytes']) / 1e6:.0f} MB, 허브 {hub}"
                + (f"; 바뀐 파일만이면 {plan['bytes'] / 1e6:.0f} MB라 전체로" if plan is not None else "") + ")")
            download_bundle(hub, app, part, ui)
            t_dl = time.time() - t0
            man = unpack_bundle(part, new_dir, data_dir, ui)
        new_files = {k[4:]: v for k, v in (man.get("files") or {}).items() if k.startswith("app/")}
        kept = carry_user_files(APP_DIR, new_dir, new_files)
        nb = fix_bank_root(new_dir, cfg)
        why = staged_checks(new_dir, cfg)
        if why:
            raise RuntimeError(why)
        added, replaced = install_server_data(data_dir, man, cfg, log)
        ui.say(SAY_INSTALL, 99, force=True)
        prev = side_dir("prev")
        shutil.rmtree(prev, ignore_errors=True)
        swap_dirs(APP_DIR, new_dir)
        os.rename(new_dir, prev)
        if os.path.exists(part):
            os.remove(part)
        shutil.rmtree(blobs, ignore_errors=True)
        shutil.rmtree(data_dir, ignore_errors=True)
        log(f"새 판 달음: {res['to']} (받기 {t_dl:.1f} s, 모두 {time.time() - t0:.1f} s; 옮긴 사용자 파일 {len(kept)}개"
            f"{': ' + ', '.join(kept[:8]) if kept else ''}; 상자 경로 {nb}개; 서버 자료 새로 {added}·바뀜 {replaced}; 앞 판 {prev})")
        return dict(res, state="installed", prev=prev, seconds=round(time.time() - t0, 1), download_s=round(t_dl, 1),  # mode·bytes = 받은 길·양
                    kept=kept, data_added=added, data_replaced=replaced)
    except Cancelled:
        log("새 판 받기를 그만둠(받은 것은 다음에 이어받음)")
        shutil.rmtree(new_dir, ignore_errors=True)
        shutil.rmtree(data_dir, ignore_errors=True)
        return dict(res, state="cancelled")
    except Exception as exc:
        log(f"새 판을 달지 못함({res['to']}): {exc!r} -> 지금 판 그대로")
        shutil.rmtree(new_dir, ignore_errors=True)
        shutil.rmtree(data_dir, ignore_errors=True)
        return dict(res, state="failed", note=NOTE_FAIL, why=str(exc) or exc.__class__.__name__)
    finally:
        ui.close()


def rollback(log: Log, why: str = "") -> bool:
    """바로 앞 판으로 되돌린다. 되돌린 판(뜨지 않은 판)의 이름을 bad.json에 적어 같은 판을 다시 받지 않는다."""
    prev = side_dir("prev")
    if not os.path.isfile(os.path.join(prev, "tenth-launch")):
        log("되돌릴 앞 판이 없습니다: " + prev)
        return False
    bad = version_id()
    swap_dirs(APP_DIR, prev)
    os.makedirs(side_dir("update"), exist_ok=True)
    with open(os.path.join(side_dir("update"), "bad.json"), "w", encoding="utf-8") as f:
        json.dump({"id": bad, "why": why, "at": time.strftime("%Y-%m-%d %H:%M:%S")}, f, ensure_ascii=False)
    log(f"되돌림: {bad} -> {version_id()} ({why})")
    return True


def reexec(extra_env: dict) -> None:
    """(바꿔 단 뒤·되돌린 뒤) 지금 설치 폴더의 실행기로 같은 명령을 다시 연다. 잠금 fd는 exec에서 닫힌다(상속 안 됨)."""
    os.environ.update(extra_env)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, [sys.executable, os.path.join(APP_DIR, "tenth-launch")] + sys.argv[1:])


def maybe_rollback(log: Log, why: str) -> None:
    """방금 갱신한 판이 첫 실행에서 서버를 띄우지 못했으면 앞 판으로 되돌려 다시 연다."""
    if os.environ.get("TENTH_UPDATED_FROM") and rollback(log, why):
        stop_all()
        os.environ.pop("TENTH_UPDATED_FROM", None)
        reexec({"TENTH_UPDATE_DONE": "1", "TENTH_UPDATE_NOTE": NOTE_BAD})


# ------------------------------------------------------------------ 명령
def cmd_run(cfg: dict, log: Log, note: str = "") -> int:
    err = check_setup(cfg)
    if err:
        log("설정 문제: " + err)
        error_box(ERR_CANT_START, err + f"\n\n로그: {log.path}")
        return 1
    stamp = time.strftime("%Y%m%d-%H%M%S")
    port = free_port(int(cfg["port"]))
    srv = start_server(cfg, port, stamp, log)
    prog = Progress(SAY_SERVER)
    ready, why = wait_ready(srv, float(cfg["ready_timeout_s"]), prog)
    prog.close()
    if not ready:
        srv.stop()
        if why == "취소":
            log("사용자가 취소함")
            return 0
        log("서버 실패: " + why)
        maybe_rollback(log, why)
        error_box(ERR_SERVER_DOWN, f"{why}\n\n서버 로그: {srv.log_path}")
        return 1
    log("서버 준비: " + json.dumps(ready, ensure_ascii=False))
    cpu_fallback(cfg, ready, log)
    user = [f"--server=127.0.0.1:{port}", "--transport=tcp"] + ([f"--update-note={note}"] if note else [])
    app = Proc("app", app_argv(cfg, [], user), app_env(),
               os.path.join(cfg["log_dir"], f"app-{stamp}.log"), memory_max=str(cfg.get("app_memory_max") or ""))
    log(f"앱 PID {app.pid} 로그 {app.log_path}")
    t0 = time.time()
    warned = False
    while app.alive():
        if not srv.alive() and not warned:
            warned = True
            why = reason_of(srv.text(), srv.p.returncode, srv.memory_max)
            log("주행 중 서버가 끝남: " + why)
            if not NO_DIALOG and shutil.which("zenity"):
                subprocess.Popen(["zenity", "--error", "--no-wrap", "--title=TENTH",
                                  f"--text=<b>{ERR_SERVER_ENDED}</b>\n\n{_esc(why)}\n\n서버 로그: {_esc(srv.log_path)}"],
                                 env=_gui_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        time.sleep(0.5)
    rc = app.p.returncode
    log(f"앱 종료(코드 {rc}, {time.time() - t0:.0f} s) -> 서버 정리")
    srv.stop()
    if rc not in (0, None) and time.time() - t0 < 10:
        error_box(ERR_APP_EXIT, reason_of(app.text(), rc, app.memory_max) + f"\n\n앱 로그: {app.log_path}")
        return 1
    return 0


def cmd_check(cfg: dict, log: Log) -> int:
    err = check_setup(cfg)
    if err:
        log("설정 문제: " + err)
        return 1
    stamp = time.strftime("%Y%m%d-%H%M%S")
    srv = start_server(cfg, free_port(int(cfg["port"])), stamp, log)
    ready, why = wait_ready(srv, float(cfg["ready_timeout_s"]))
    srv.stop()
    if not ready:
        log("서버 실패: " + why)
        maybe_rollback(log, why)
        return 1
    cpu_fallback(cfg, ready, log)
    env = server_env(cfg)
    mod = subprocess.run([cfg["python"], "-m", "tenth_boot", "--where"],
                         env=env, capture_output=True, text=True).stdout.strip()
    print(json.dumps({"ready": ready, "f1sim_torch": mod, "version": version_id()}, ensure_ascii=False))
    return 0


def primary_corner():
    try:
        out = subprocess.run(["xrandr", "--current"], capture_output=True, text=True, timeout=5, env=app_env()).stdout
        m = re.search(r" connected primary (\d+)x(\d+)\+(\d+)\+(\d+)", out) or re.search(r" connected (\d+)x(\d+)\+(\d+)\+(\d+)", out)
        if m:
            w, h, x, y = map(int, m.groups())
            return x + w - 2, y + h - 2
    except Exception:
        pass
    return 0, 0


def capture_host() -> str:
    """화면 밖 캡처용 실행 파일. 내보낸 앱은 실행 파일 폴더의 override.cfg를 읽는다(릴리스 템플릿은 --main-pack/--path를
    막아 둠). 그래서 run/capture_host/ 에 실행 파일·pck를 하드 링크로 두고(심볼릭 링크는 /proc/self/exe가 원래 폴더로 풀려
    안 됨) 그 옆에만 no_focus(override-redirect, 포커스 없음) 8×8 창 설정을 둔다. 사람이 여는 앱은 보통 창 그대로다."""
    host = os.path.join(RUN_DIR, "capture_host")
    os.makedirs(host, exist_ok=True)
    for n in ("tenth.x86_64", "tenth.pck"):              # 갱신 뒤 새 파일을 가리키도록 매번 다시 건다
        dst = os.path.join(host, n)
        if os.path.lexists(dst):
            os.remove(dst)
        try:
            os.link(os.path.join(APP_DIR, n), dst)
        except OSError:
            shutil.copy2(os.path.join(APP_DIR, n), dst)
    with open(os.path.join(host, "override.cfg"), "w") as f:
        f.write("; tenth-launch flow 전용: 포커스를 받지 않는 override-redirect 8x8 창\n"
                "[display]\nwindow/size/no_focus=true\nwindow/size/window_width_override=8\n"
                "window/size/window_height_override=8\n")
    return os.path.join(host, "tenth.x86_64")


def cmd_flow(cfg: dict, log: Log, a) -> int:
    out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(out, exist_ok=True)
    err = check_setup(cfg)
    if err:
        log("설정 문제: " + err)
        return 1
    stamp = time.strftime("%Y%m%d-%H%M%S")
    port = free_port(int(cfg["port"]) + 1)
    srv = start_server(cfg, port, stamp, log)
    ready, why = wait_ready(srv, float(cfg["ready_timeout_s"]))
    if not ready:
        srv.stop()
        log("서버 실패: " + why)
        return 1
    log("서버 준비: " + json.dumps(ready, ensure_ascii=False))
    cpu_fallback(cfg, ready, log)
    src, _, idx = a.layout.partition(":")
    boxes = {"source": src, "count": a.boxes}
    if src == "saved":
        boxes["index"] = int(idx or 0)
    elif src == "random":
        boxes["seed"] = int(idx or 1)
    spec = {"course": a.course, "driver": a.driver, "exec": a.exec_mode, "physics": a.physics, "rules": a.rules,
            "duration_s": a.seconds, "remove_at_s": a.remove if a.remove > 0 else None, "boxes": boxes}
    # 메인 화면은 출발 신호(go_after)의 절반까지, 준비 화면은 그다음 절반 동안 보인다 -> go_after 10 s면 둘 다 3 s에 찍힌다
    plan = a.plan or f"main:3,setup:3,live:{a.live1:g},live:{a.live2:g},result:4"
    x, y = primary_corner()
    metrics = os.path.join(out, "flow_metrics.json")
    if a.steps:                                   # 단계 파일 흐름(훈련 화면 등): 앱이 단계를 차례로 밟고 캡처
        flow = [f"--steps={os.path.abspath(os.path.expanduser(a.steps))}"]
    else:
        flow = [f"--spec={json.dumps(spec, ensure_ascii=False)}", f"--go-after={a.go_after}", f"--capture-plan={plan}"]
    user = ["--offscreen", f"--server=127.0.0.1:{port}", "--transport=tcp"] + flow + [f"--capture-dir={out}", f"--metrics={metrics}"]
    if a.camera:
        user.append("--camera=" + a.camera)
    pre = ["--position", f"{x},{y}", "--resolution", "8x8"]
    app = Proc("app", app_argv(cfg, pre, user, exe=capture_host()), app_env(), os.path.join(cfg["log_dir"], f"app-{stamp}.log"),
               memory_max=str(cfg.get("app_memory_max") or ""))
    log(f"앱(화면 밖) PID {app.pid} -> {out}")
    t_end = time.time() + a.seconds / 0.4 + 240
    while app.alive() and time.time() < t_end:
        srv.sample(); app.sample()
        if not srv.alive() or "TENTH_ERROR" in srv.text():
            log("서버가 오류를 알렸거나 끝났습니다: " + reason_of(srv.text(), srv.p.returncode, srv.memory_max))
            time.sleep(3)
            break
        time.sleep(0.5)
    rc_app = app.p.poll()
    app.stop()
    stext = srv.text()
    srv.stop()
    atext = app.text()
    caps = re.findall(r"TENTH_CAPTURE (\S+)", atext)
    res_line = re.search(r"TENTH_RESULT (.*)", stext)
    stats = [json.loads(s) for s in re.findall(r"TENTH_STATS (.*)", stext)]
    sess = re.search(r"TENTH_SESSION (.*)", stext)
    rts = [s["rt"] for s in stats if s.get("status") == "running" and s.get("rt", 0) > 0]
    summary = {"installed": APP_DIR, "version": open(os.path.join(APP_DIR, "VERSION")).read().split("\n")[0]
               if os.path.isfile(os.path.join(APP_DIR, "VERSION")) else "", "server": ready,
               "captures": caps, "app_exit": rc_app,
               "server_peak_rss_mb": round(srv.peak_rss), "app_peak_rss_mb": round(app.peak_rss),
               "rt_running": rts, "rt_median": sorted(rts)[len(rts) // 2] if rts else None,
               "session": json.loads(sess.group(1)) if sess else None,
               "result": json.loads(res_line.group(1)) if res_line else None,
               "server_log": srv.log_path, "app_log": app.log_path}
    try:
        summary["app_metrics"] = json.load(open(metrics))
    except Exception:
        pass
    if summary["result"] and summary["result"].get("files", {}).get("json"):
        v = subprocess.run([cfg["python"], "-m", "tenth_boot", "f1sim.server.verify", summary["result"]["files"]["json"]],
                           capture_output=True, text=True, env=server_env(cfg), cwd=APP_DIR)
        try:
            summary["verify"] = json.loads(v.stdout)
            log(f"독립 검산: 일치 {summary['verify'].get('agree')}")
        except Exception:
            summary["verify"] = {"error": (v.stdout + v.stderr)[-2000:]}
            log("독립 검산 못 함: " + reason_of(v.stdout + v.stderr, None, ""))
    with open(os.path.join(out, "flow_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: summary.get(k) for k in ("captures", "app_exit", "server_peak_rss_mb", "app_peak_rss_mb",
                                                  "rt_median", "result")}, ensure_ascii=False, indent=1))
    if len(caps) < (1 if a.steps else 3):
        log("캡처가 모자랍니다. 앱 로그 끝:\n" + atext[-2000:] + "\n서버 로그 끝:\n" + stext[-2000:])
        return 1
    return 0


def main(argv=None) -> int:
    global NO_DIALOG
    ap = argparse.ArgumentParser(prog="tenth-launch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-dialog", action="store_true")
    ap.add_argument("--no-update", action="store_true", help="이번에는 허브의 새 판을 확인하지 않음")
    ap.add_argument("--version", action="store_true", help="이 설치본의 판(commit 빌드 시각)을 출력")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("run")
    sub.add_parser("check")
    u = sub.add_parser("update")
    u.add_argument("--dry-run", action="store_true", help="확인만(받지 않음)")
    sub.add_parser("rollback")
    sub.add_parser("requires")
    f = sub.add_parser("flow")
    f.add_argument("--out", required=True)
    f.add_argument("--course", default="kr26-hall")
    f.add_argument("--driver", default="scan31b-u475")
    f.add_argument("--exec", dest="exec_mode", default="real", choices=("real", "ideal"))
    f.add_argument("--physics", default="default-car-pre-place")
    f.add_argument("--rules", default="kr-event-quali")
    f.add_argument("--seconds", type=float, default=60.0)
    f.add_argument("--remove", type=float, default=30.0)
    f.add_argument("--boxes", type=int, default=3)
    f.add_argument("--layout", default="saved:0", help="saved:<번호> | random:<시드>")
    f.add_argument("--go-after", type=float, default=10.0, help="메인 -> 준비(절반) -> 출발까지 초")
    f.add_argument("--live1", type=float, default=16.0)
    f.add_argument("--live2", type=float, default=45.0)
    f.add_argument("--plan", default="")
    f.add_argument("--camera", default="")
    f.add_argument("--steps", default="", help="단계 파일(json): 준비·주행 대신 이 단계를 밟음")
    a = ap.parse_args(argv)
    if a.version:
        print(version_id() or "(VERSION 없음)")
        return 0
    NO_DIALOG = a.no_dialog or a.cmd in ("check", "flow", "update", "rollback", "requires")
    cfg = load_config()
    if a.cmd == "requires":                       # install.sh가 부름(잠금 없이)
        req = _read_json(os.path.join(APP_DIR, "REQUIRES.json"))
        need = requires_missing(cfg.get("python") or "", req)
        print(f"서버 파이썬 {cfg.get('python')}: " + ("요구 충족" if not need else "모자람 -> " + ", ".join(need)))
        return 1 if need else 0
    os.makedirs(cfg["log_dir"], exist_ok=True)
    log = Log(os.path.join(cfg["log_dir"], "launcher.log"))
    fd = acquire_lock()
    if fd is None:
        if a.cmd == "update":
            print(json.dumps({"state": "running", "from": version_id(), "note": "앱이 열려 있어 바꾸지 않음"},
                             ensure_ascii=False))
            return 1
        info_box("TENTH가 이미 실행 중입니다. 열린 창을 쓰거나, 그 창을 닫은 뒤 다시 여십시오.")
        return 0
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, lambda *_: (stop_all(), sys.exit(130)))
    kill_stale_server(log)
    try:
        recover_interrupted(log)
    except OSError as exc:
        log(f"끊긴 갱신 되돌리기 실패: {exc!r}")
    log(f"시작: {a.cmd or 'run'} (설치 {APP_DIR}, 판 {version_id() or '없음'}, "
        f"설정 {CONFIG if os.path.isfile(CONFIG) else '없음 -> 기본값'})")
    try:
        if a.cmd == "rollback":
            ok = rollback(log, "손으로")
            print(json.dumps({"state": "rolled_back" if ok else "no_prev", "now": version_id()}, ensure_ascii=False))
            return 0 if ok else 1
        note = os.environ.pop("TENTH_UPDATE_NOTE", "")
        if os.environ.get("TENTH_UPDATE_DONE") or a.no_update:
            os.environ.pop("TENTH_UPDATE_DONE", None)       # 이 실행기에서 띄우는 자식에게는 넘기지 않음
            if os.environ.get("TENTH_UPDATED_FROM"):        # (되돌리기가 이 값을 씀: 빼지 않음)
                restart_hub(log)                            # 방금 바꿔 단 판(옛 실행기가 달았어도): 허브 PC면 허브도 새 코드로
        else:
            res = auto_update(cfg, log, show=not NO_DIALOG, dry=a.cmd == "update" and a.dry_run)
            if a.cmd == "update" and res["state"] == "installed":
                restart_hub(log)
            if a.cmd == "update":
                res["now"] = version_id()
                print(json.dumps(res, ensure_ascii=False))
                return 1 if res["state"] in ("failed", "blocked", "bad") else 0
            if res["state"] == "installed":
                log("새 판으로 이어서 띄움")
                reexec({"TENTH_UPDATE_DONE": "1", "TENTH_UPDATED_FROM": res["prev"]})
            note = res.get("note") or ""
        if a.cmd == "update":                       # --no-update와 함께 부른 경우
            print(json.dumps({"state": "skipped", "now": version_id()}, ensure_ascii=False))
            return 0
        if a.cmd == "check":
            return cmd_check(cfg, log)
        if a.cmd == "flow":
            return cmd_flow(cfg, log, a)
        return cmd_run(cfg, log, note)
    except Exception as exc:          # 예상 못 한 오류도 사용자에게 한 줄로
        log(f"실행기 오류: {exc!r}")
        error_box(ERR_LAUNCHER, f"{exc}\n\n로그: {log.path}")
        return 1
    finally:
        stop_all()
        try:
            os.remove(os.path.join(RUN_DIR, "server.pid"))
        except OSError:
            pass
        rotate_logs(cfg["log_dir"], int(cfg.get("keep_logs") or 20))


if __name__ == "__main__":
    sys.exit(main())
