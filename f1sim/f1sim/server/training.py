"""훈련 화면(M5, 목업 16·17)의 서버 쪽: 학습 실행 읽기(이 PC + ssh로 원격), 체크포인트를 드라이버로 등록, 새 실행 명령 만들기.

읽는 곳은 `library/training.yaml`(또는 환경 변수 TENTH_TRAINING의 파일: PC와 상관없는 것 -- 세계 파일 이름, 학습 인자, 기준선
채점 파일) + 사용자 설정 `~/.config/tenth/training.yaml`(접근 경로: 이 PC의 실행 폴더, 원격의 ssh 경유 대상·실행 폴더·환경·띄우는
스크립트, 원격 세계 파일. 형식은 `library/training.example.yaml`, 설치가 예전 값을 옮김). 실행 폴더는 읽기만 한다(`train_scan.py`; 원격에는 그 파일을 ssh 표준 입력으로 보내 돌림).

원격은 느리고 닿지 않을 수 있다(11-29: 연구실 침수로 ACE 접속 불가). 읽기는 뒤 스레드에서 하고(ssh 연결 제한 6 s), 다 읽으면
`tick`이 앱에 다시 보낸다. 닿지 않으면 그 사실과 마지막으로 읽은 값(`DATA_ROOT/cache/training/<이름>.json`)을 보낸다.

등록: 체크포인트 하나 = 드라이버 하나. id `<실행>-u<번호>`, 이름 `<실행> u<번호>`(지어낸 이름 없음). 사용자 드라이버 폴더
(`<user_root>/drivers_user/`)에 쓴다. 원격 체크포인트는 `DATA_ROOT/drivers/<원격>/<실행>/`로 내려받아 등록.

새 실행: 이번 단계에서는 명령만 만들어 보인다(띄우지 않음 -- 학습을 띄우는 권한과 진행 중인 실행 보호).

앱 -> 서버  req {op: train_list}                         -> train_list {sources: [{id, name, kind, reachable, read_at, runs}]}
                                                          runs: 도는 것 먼저 -> 최근 것부터, 시험 실행은 trial: true(앱이 접음)
            req {op: train_run, source, name}            -> train_run {source, run, baselines}
            req {op: train_trend, source, name}          -> train_trend {source, name, trend, read_at} (12-01 목록의 추이
                                                          그래프: progress.jsonl의 쓰는 열만, train_scan.TREND_KEYS. 이 PC는
                                                          곧바로, 허브·원격은 읽어 둔 것을 곧바로 + 새로 읽은 것을 뒤에)
            req {op: train_register, source, name, update} -> train_registered {driver, name} + catalog (원격은 내려받은 뒤)
            req {op: train_new}                          -> train_new {courses, recipes, inits, wheres}
            req {op: train_command, ...}                 -> train_command {command, world, launchable, problems}
            req {op: train_gpus}                         -> train_gpus {wheres, mem, down}(12-01: 실행 위치를 고를 때마다 새로 읽음)
            req {op: train_launch, ... + where}          -> train_launch {name, state: starting|started|failed, pid, note, tail}
                                                           (살아 있는지: pid + progress 첫 줄이 찍혀야 started)
            req {op: train_watch, source, name, rep?, course?} -> 이후 train_fleet 묶음(학습 차 전부, 고른 코스만; M5-D)
                                                          2 s마다 다시 보내 살려 둠(8 s 끊기면 멈춤). rep = 계획을 내보낼 차
                                                          (관전에서 따라가는 차). 허브에는 고른 시각을 함께 보낸다(여러 PC가 같은
                                                          실행을 보면 가장 나중에 고른 것이 이김)
            req {op: train_unwatch}                      -> 멈춤
            req {op: train_stop, source: local, name}    -> train_status {state: stopped} + train_list (4차 설계: 이 PC의
                                                          도는 실행만. <실행 폴더>/<이름>.pid의 프로세스가 그 실행의
                                                          plan_rl일 때만 SIGTERM)

학습 차 전부 보기(M5-D): 학습이 `<run>/live_fleet.bin`에 결정마다 덮어쓴 것(`learn/live_fleet.py`, 보는 사람이 있을 때만 --
`<run>/live_fleet.want`를 1 s마다 고쳐 씀)을 읽어 앱에 보낸다. 이 PC는 파일을 직접, 원격은 ssh 한 줄 흐름(원격 쪽은 표준
라이브러리만 쓰는 작은 고리: want를 고치고 bin이 바뀌면 base64 한 줄). 학습은 굴리기(결정) 뒤 갱신(멈춤)을 되풀이하므로
결정이 몰려 오고 끊긴다: 받은 묶음을 쌓아 두고 지난 60 s의 평균 빠르기로 고르게 내보낸다(0.2~10 Hz, 늦어도 20 s치까지만).

PC마다 다른 것(11-29 연구실 PC에서 ACE가 "닿지 않음"이던 원인):
- 경유 대상의 첫 칸이 그 PC 자신일 수 있다(예: 연구실 PC 자신의 터널 주소 `me@192.0.2.2`). 앞쪽의 자기 자신 칸은 건너뛴다
  (`self_hop`: 그 PC의 IP·호스트 이름과 비교).
- PC마다 원격 설정을 덮어쓰는 파일: 진짜 홈의 `~/.config/tenth/training.yaml`(환경 변수 TENTH_TRAINING_PC로 바꿀 수 있음).
  remote는 이름이 같은 항목의 키만 바꾸고(없는 이름은 덧붙임, `drop: true`면 뺌), 다른 최상위 키(local 등)는 통째로 바꾼다.
- 설치본 서버는 HOME을 server_home으로 바꿔 돈다. ssh는 늘 진짜 홈(passwd)의 ~/.ssh(설정·키·known_hosts)를 쓰게
  그 subprocess에만 HOME을 되돌린다(`ssh_env`).

훈련 허브(12-01, `hub.py`): 설정 `~/.config/tenth/config.yaml`의 `training_hub: http://<주소>:<포트>` 한 줄(실행기가 환경 변수
TENTH_TRAINING_HUB로 넘김)이 있으면 원격을 ssh로 읽지 않고 허브의 묶음(허브 PC의 실행 + 허브가 읽는 원격)을 보인다. 이 PC의
실행 폴더(local)는 그대로 직접 읽는다. 허브가 이 PC 자신이면(주소가 이 PC의 IP) 허브의 "host" 묶음은 빼고 이 PC 묶음(직접,
같은 train_scan 읽기라 같은 값)을 쓴다 -- 멈춤(이 PC의 실행만)은 그대로 이 PC 묶음에서만. 허브가 닿지 않으면 허브 묶음 모두
"닿지 않음" + 마지막으로 읽은 값(캐시 hub.json)과 그 읽은 시각. 허브는 읽기만: 멈추기·띄우기 요청은 보내지 않는다.
목록 값은 `LIST_KEYS`만(이 PC 묶음도 같은 모양), 나머지는 실행 자세히(train_run)에서.
"""
from __future__ import annotations

import hashlib
import contextlib
import ipaddress
import json
import os
import pwd
import re
import shlex
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, Iterable, List, Optional

import yaml

from . import protocol as P
from . import stages as ST
from . import train_scan as TS
from .library import DATA_ROOT, LIBRARY, REPO, LibraryError, dump

CONFIG = os.environ.get("TENTH_TRAINING", os.path.join(LIBRARY, "training.yaml"))
CACHE = os.path.join(DATA_ROOT, "cache", "training")
DOWNLOADS = os.path.join(DATA_ROOT, "drivers")
DRIVERS_USER = "drivers_user"
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2"]
#: 원격 목록을 다시 읽는 간격(앱이 목록을 열 때마다 읽되 이보다 자주는 아님) [s]
REMOTE_EVERY_S = 30.0
#: 구성 목록에서 숨기는 것(시험용)
HIDDEN_RECIPES = re.compile(r"^(bis|measure_)")
#: 시험 실행(M7-B): 목록에서 "시험 실행 N개" 한 줄로 접는다(누르면 펼침). bis*, t5_/t6_/t7_*, 이름에 _keep
TRIAL_RUNS = re.compile(r"^(bis|t5_|t6_|t7_)|_keep")
#: 학습 구성·세계 틀 파일(f1sim/learn/configs). 저장소 기준(REPO/f1sim/f1sim/...)이 아니라 이 패키지 기준으로 찾는다:
#: 설치본은 패키지를 <설치본>/server/f1sim/에 두고 REPO가 <설치본>이 되므로, 저장소 기준 경로는 설치본에 없다
#: (11-30: 설치본 "새 훈련"의 구성 목록이 비어 있던 원인)
CONFIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "learn", "configs")
#: 원격 보기 고리: 보는 쪽에서 이만큼 아무 줄도 오지 않으면 고리가 스스로 끝남 [s] (앱 쪽은 2 s마다 줄을 보냄)
FLEET_IDLE_S = 15.0
#: (12-01) 새 훈련을 띄운 뒤 첫 update를 확인하는 간격 [s]
LAUNCH_POLL_S = 10.0
FLEET_KEEPALIVE_S = 2.0
MODS = ("+smooth", "+duct", "~rev", "~mir")
#: 이 PC 주소·이름을 다시 읽는 간격(터널이 나중에 올라올 수 있음) [s]
LOCAL_ADDRS_EVERY_S = 60.0
#: (12-01) 훈련 허브 주소(실행기가 config.yaml의 training_hub에서 넘김)
HUB_ENV = "TENTH_TRAINING_HUB"
HUB_TIMEOUT_S = 6.0
#: 허브 목록을 다시 읽는 간격(허브는 디스크에 모아 둔 것을 보내므로 싸다; 허브 자신은 period_s마다 모음) [s]
HUB_EVERY_S = 5.0
#: (12-01) 추이(목록 그래프)를 허브·원격에서 다시 읽는 간격: 이보다 새 것은 읽어 둔 것만 보냄 [s]
TREND_EVERY_S = 10.0
#: 목록에 싣는 실행 값(앱의 목록·비교·서버의 등록이 쓰는 것만; 12-01 "쓰잘데기 없는 값" 정리). 구성·자리·update당 초·질문·
#: 분당 바퀴·속도·그래프·채점 표 전체는 실행 자세히(train_run)에서만. 허브(/v1/sources)와 이 PC 묶음이 같은 모양
LIST_KEYS = ("name", "root", "status", "update", "updates", "updated_at", "eta_s", "tracks", "parent", "checkpoints",
             "score_rows", "rules_rows", "rehit", "extra_rows", "recipe")
#: 실행이 짧은 시험으로 보이는 update 수(이보다 적고 점수가 없으면 '지난 실행'으로 접음)
SHORT_UPDATES = 50


def list_view(run: dict) -> dict:
    """실행 요약 -> 목록 값만(LIST_KEYS)."""
    return {k: run[k] for k in LIST_KEYS if k in run}


def has_scores(r: dict) -> bool:
    """채점 결과가 하나라도 있나: 120 s 채점·규칙 시험(수 update)·재접촉·덧붙임"""
    rules = [x for x in r.get("rules_rows") or [] if not isinstance(x.get("update"), str)]
    return bool(r.get("score_rows") or rules or r.get("rehit") or r.get("extra_rows"))


def mark_past(runs: List[dict]) -> List[dict]:
    """(12-01) 목록에 보이는 실행 = 지금 도는 것 + 점수가 있는 끝난 실행. 나머지(시험 삼아 돌린 짧은 실행·죽은 실행·점수 없는
    실행·부모로만 쓰인 중간 실행)는 past: true -> 앱이 맨 아래 '지난 실행 n개' 한 줄로 접는다."""
    parents = {str((r.get("parent") or {}).get("name") or "") for r in runs}
    for r in runs:
        running = r.get("status") == "running"
        short = int(r.get("update") or 0) < SHORT_UPDATES and not r.get("checkpoints")
        r["past"] = not running and (bool(r.get("trial")) or short or not has_scores(r) or r.get("name") in parents)
    return runs


#: (12-01) 규칙 시험 대회 차 판의 차 표시 차례: 시험 기본 추종기(MAP, 고친 저속 조향 _lowv)의 판이 먼저, 그다음 계획 추종(_track).
#: 앱의 대회 차 열(train.gd `RULES_TAG_ORDER`)도 같은 차례
RULES_TAG_ORDER = ("_lowv", "_track")


class HubClient:
    """훈련 허브 읽기(GET만). 주소 = http://<주소>:<포트>(앞의 http://는 없어도 됨)."""

    def __init__(self, url: str):
        u = str(url).strip()
        p = urllib.parse.urlparse(u if "://" in u else "http://" + u)
        self.url = f"{p.scheme}://{p.netloc}"
        self.host = p.hostname or ""

    def is_self(self) -> bool:
        """허브가 이 PC 자신인가(주소가 이 PC의 IP·이름)."""
        return bool(self.host) and self_hop(self.host)

    def _open(self, path: str, timeout: float, q: dict):
        u = self.url + path + ("?" + urllib.parse.urlencode(q) if q else "")
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "tenth-app"}), timeout=timeout)
        except urllib.error.HTTPError as exc:
            try:
                msg = json.loads(exc.read().decode("utf-8")).get("error") or ""
            except (ValueError, OSError):
                msg = ""
            raise RuntimeError(f"허브: {msg or exc}")
        except (urllib.error.URLError, OSError) as exc:
            raise RuntimeError(f"허브에 닿지 않음({self.url}): {getattr(exc, 'reason', exc)}")

    def get(self, path: str, timeout: float = HUB_TIMEOUT_S, **q) -> dict:
        with self._open(path, timeout, q) as r:
            return json.loads(r.read().decode("utf-8"))

    def download(self, source: str, name: str, update: int, dest: str, timeout: float = 60.0) -> None:
        """체크포인트를 dest로(받는 동안 dest.part -- 진행 표시가 그 크기를 읽음). 크기가 모자라면 실패."""
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = dest + ".part"
        got = 0
        with self._open("/v1/checkpoint", timeout, {"source": source, "name": name, "update": int(update)}) as r:
            want = r.headers.get("X-Size") or r.headers.get("Content-Length")
            with open(tmp, "wb") as f:
                for blk in iter(lambda: r.read(1 << 20), b""):
                    f.write(blk)
                    got += len(blk)
        if (want is not None and got != int(want)) or got == 0:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise RuntimeError(f"허브에서 받다 끊김({got / 1e6:.1f}" + (f" / {int(want) / 1e6:.1f}" if want else "") + " MB)")
        os.replace(tmp, dest)


def real_home() -> str:
    """진짜 사용자 홈(passwd 항목). 설치본 서버는 HOME을 server_home으로 바꿔 돌므로 ~ 대신 이것을 쓴다."""
    try:
        return pwd.getpwuid(os.getuid()).pw_dir
    except (KeyError, OSError):
        return os.path.expanduser("~")


def pc_config_path() -> str:
    """이 PC만의 덮어쓰기 파일(진짜 홈 기준)."""
    return os.environ.get("TENTH_TRAINING_PC") or os.path.join(real_home(), ".config", "tenth", "training.yaml")


def _read_yaml(p: str) -> dict:
    try:
        with open(p, encoding="utf-8") as f:
            c = yaml.safe_load(f) or {}
    except OSError:
        return {}
    return c if isinstance(c, dict) else {}


def merge_pc(c: dict, pc: dict) -> dict:
    """공용 설정 c 위에 이 PC 설정 pc를 덮어씀. remote: 이름이 같은 항목은 준 키만 바꿈(`drop: true`면 뺌), 없는 이름은 덧붙임.
    다른 최상위 키(local, worlds ...)는 통째로 바꿈. schema는 무시."""
    out = dict(c)
    for k, v in (pc or {}).items():
        if k == "schema":
            continue
        if k != "remote":
            out[k] = v
            continue
        rem = [dict(r) for r in (out.get("remote") or [])]
        for o in v or []:
            if not isinstance(o, dict) or not o.get("name"):
                continue
            i = next((j for j, r in enumerate(rem) if r.get("name") == o["name"]), None)
            if o.get("drop"):
                if i is not None:
                    rem.pop(i)
                continue
            if i is None:
                rem.append(dict(o))
            else:
                rem[i].update(o)
        out["remote"] = rem
    return out


def load_config(path: Optional[str] = None, pc: Optional[str] = None) -> dict:
    """공용 설정(library/training.yaml 또는 path) + 이 PC 덮어쓰기. 덮어쓰기는 path를 주지 않았을 때(서버가 쓰는 기본) 진짜 홈의
    ~/.config/tenth/training.yaml, path를 준 시험에서는 pc를 준 때만."""
    c = _read_yaml(path or CONFIG)
    pc_path = pc if pc is not None else (pc_config_path() if path is None else "")
    if pc_path:
        c = merge_pc(c, _read_yaml(pc_path))
    # 빈 값(예시 파일 library/training.example.yaml을 그대로 복사한 것)은 읽지 않는다: 경로 없는 폴더, 이름·실행 폴더 없는 원격
    c["local"] = [x for x in (c.get("local") or []) if isinstance(x, dict) and str(x.get("path") or "").strip()]
    c["remote"] = [r for r in (c.get("remote") or []) if isinstance(r, dict) and str(r.get("name") or "").strip()
                   and str(r.get("runs") or "").strip()]
    c["baselines"] = list(c.get("baselines") or [])
    return c


def track_base(t: str) -> str:
    """지도 이름의 바탕(변형 표시 +smooth·+duct·~rev·~mir와 앞의 "real:"을 뗌). 학습 쪽 Track.name은 "real:"을 떼고 적기도
    한다(11-30 ACE p1b4의 live_fleet.json bases: 'real:icra2022+duct', 'iv2026', 'icra2025' ...): 떼지 않으면 8개 지도 가운데
    하나만 코스에 맞아 나머지 7개 지도의 차가 보기에서 빠지고 위아래로 지도를 바꿀 수 없었다."""
    t = str(t)
    changed = True
    while changed:
        changed = False
        for m in MODS:
            if m in t:
                t = t.replace(m, "")
                changed = True
    return t[len("real:"):] if t.startswith("real:") else t


def courses_of(lib, tracks: List[str]) -> List[dict]:
    """학습 지도 이름 -> 대회 코스(같은 지도 바탕). 없는 지도는 빠짐."""
    by = {track_base(c["track"]): c for c in lib.courses if not c.get("user")}
    out = []
    for t in tracks:
        c = by.get(track_base(t))
        if c is not None and c not in out:
            out.append(c)
    return out


# ------------------------------------------------------------------ 원격(ssh 경유)
def ssh_env() -> dict:
    """ssh subprocess의 환경: HOME만 진짜 홈으로(서버의 HOME = server_home이어도 ~/.ssh의 설정·키·known_hosts를 찾게)."""
    env = dict(os.environ)
    env["HOME"] = real_home()
    return env


def _proc_local_ips() -> set:
    """이 PC의 IP 전부(/proc: IPv4 = fib_trie의 'host LOCAL', IPv6 = if_inet6). 외부 명령 없음."""
    ips = set()
    try:
        last = ""
        for ln in open("/proc/net/fib_trie", encoding="ascii", errors="replace"):
            s = ln.strip()
            if s.startswith("|--"):
                last = s[3:].strip()
            elif "host LOCAL" in s and last:
                ips.add(last)
    except OSError:
        pass
    try:
        for ln in open("/proc/net/if_inet6", encoding="ascii", errors="replace"):
            p = ln.split()
            if p and len(p[0]) == 32:
                ips.add(str(ipaddress.IPv6Address(int(p[0], 16))))
    except (OSError, ValueError):
        pass
    return ips


_LOCAL = {"t": 0.0, "ips": set(), "names": set()}


def local_addrs() -> tuple:
    """(IP 집합, 호스트 이름 집합(소문자)). 60 s마다 다시 읽음."""
    now = time.time()
    if now - _LOCAL["t"] > LOCAL_ADDRS_EVERY_S:
        ips = _proc_local_ips() | {"127.0.0.1", "::1"}
        names = {"localhost"}
        try:
            hn = socket.gethostname().lower()
            names |= {hn, hn.split(".")[0]}
        except OSError:
            pass
        _LOCAL.update(t=now, ips=ips, names=names)
    return _LOCAL["ips"], _LOCAL["names"]


def _hop_user_host(hop: str) -> tuple:
    user, _, host = str(hop).rpartition("@")
    host = host.strip()
    if host.startswith("[") and "]" in host:              # [IPv6]
        host = host[1:host.index("]")]
    return user, host


def self_hop(hop: str, ips: Optional[Iterable[str]] = None, names: Optional[Iterable[str]] = None,
             user: Optional[str] = None) -> bool:
    """경유 대상 한 칸이 이 PC 자신인가: 주소가 이 PC의 IP이거나 이름이 이 PC의 호스트 이름이고, 사용자가 없거나 지금 사용자."""
    if ips is None or names is None:
        li, ln = local_addrs()
        ips = li if ips is None else ips
        names = ln if names is None else names
    if user is None:
        try:
            user = pwd.getpwuid(os.getuid()).pw_name
        except KeyError:
            user = ""
    u, h = _hop_user_host(hop)
    if not h or (u and u != user):
        return False
    try:
        addr = ipaddress.ip_address(h)
    except ValueError:                                  # 이름(ssh 별칭일 수도): 이 PC의 호스트 이름과만 비교
        return h.lower() in {str(n).lower() for n in names}
    mine = set()
    for x in ips:
        try:
            mine.add(ipaddress.ip_address(str(x)))
        except ValueError:
            pass
    return addr in mine


def effective_hops(rem: dict, **kw) -> List[str]:
    """설정의 hops에서 앞쪽의 자기 자신 칸을 뺀 것(연구실 PC에서 자기 터널 주소를 거치지 않고 바로 `ssh ACE`)."""
    hops = [str(h) for h in (rem.get("hops") or [])]
    while hops and self_hop(hops[0], **kw):
        hops.pop(0)
    return hops


def remote_argv(rem: dict, shell_cmd: str, **kw) -> List[str]:
    """hops = [대상1, 대상2, ...]: ssh 대상1 "ssh 대상2 '<명령>'" (안쪽부터 한 겹씩 따옴표). 앞쪽의 자기 자신 칸은 건너뜀."""
    hops = effective_hops(rem, **kw)
    if not hops:                                       # 시험용, 또는 대상이 이 PC 자신뿐: 이 PC의 셸
        return ["bash", "-c", shell_cmd]
    cmd = shell_cmd
    for h in reversed(hops[1:]):
        cmd = " ".join(["ssh"] + SSH_OPTS + [h, shlex.quote(cmd)])
    return ["ssh"] + SSH_OPTS + [hops[0], cmd]


def remote_python(rem: dict, args: List[str]) -> str:
    pre = str(rem.get("prefix") or "").strip()
    py = str(rem.get("python") or "python3")
    core = py + " - " + " ".join(shlex.quote(a) for a in args)
    return (pre + " ; " + core) if pre else core


def run_scan_remote(rem: dict, args: List[str], timeout: float = 25.0) -> dict:
    src = open(TS.__file__, encoding="utf-8").read()
    r = subprocess.run(remote_argv(rem, remote_python(rem, args)), input=src, capture_output=True, text=True, timeout=timeout,
                       env=ssh_env())
    if r.returncode != 0:
        err = (r.stderr or "").strip().splitlines()
        raise RuntimeError(err[-1] if err else f"ssh 종료 코드 {r.returncode}")
    lines = [ln for ln in r.stdout.strip().splitlines() if ln.startswith("{")]
    if not lines:
        raise RuntimeError("원격 응답이 비었습니다")
    return json.loads(lines[-1])


def fetch_remote_file(rem: dict, path: str, dest: str, timeout: float = 900.0) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        r = subprocess.run(remote_argv(rem, "cat " + shlex.quote(path)), stdout=f, stderr=subprocess.PIPE, timeout=timeout,
                           env=ssh_env())
    if r.returncode != 0:
        try:
            os.remove(tmp)
        except OSError:
            pass
        err = (r.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(err[-1] if err else f"ssh 종료 코드 {r.returncode}")
    os.replace(tmp, dest)


# ------------------------------------------------------------------ 드라이버 등록
def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def requires_of(ck_path: str) -> dict:
    """저장 파일의 args·world에서 센서 요구 사항(기존 드라이버 파일과 같은 꼴: 빔 수·장착 x는 저장 파일, 장착 높이·기울기·방향의
    범위는 학습 기본 무작위 범위)."""
    beams, mount_x, src = 1081, 0.12555, "기본값"
    try:
        import torch
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        a = dict((ck or {}).get("args") or {})
        del ck
        if a.get("lidar_mount_x") is not None:
            mount_x = float(a["lidar_mount_x"])
        w = a.get("world")
        if w and os.path.isfile(w):
            wj = json.load(open(w))
            if wj.get("beams"):
                beams = int(wj["beams"])
        src = f"checkpoint args: beams {beams}, lidar_mount_x {mount_x:g}; params.RandomizationConfig lidar.mount_z/pitch/yaw"
    except Exception:
        pass
    return {"control_rate_hz": 40,
            "lidar": {"adapt": "none", "beams": beams, "fov_deg": 270, "rate_hz": 40, "range_max_m": 10.0, "mount_x_m": mount_x,
                      "mount_z_m": [0.095, 0.125], "pitch_deg": [-1.146, 1.146], "yaw_deg": [-0.859, 0.859]},
            "source": src}


def driver_id(run: str, update: int) -> str:
    s = re.sub(r"[^0-9A-Za-z_-]+", "-", run).strip("-").lower() or "run"
    return f"{s}-u{int(update)}"


def register(lib, run: dict, update: int, ck_path: str, source_name: str, root: Optional[str] = None) -> dict:
    """체크포인트 하나를 드라이버로(사용자 드라이버 폴더). 있으면 덮어씀(같은 파일이면 같은 내용)."""
    from .library import user_root
    ident = driver_id(run["name"], update)
    name = f"{run['name']} u{int(update)}"
    trained = [c["id"] for c in courses_of(lib, run.get("tracks") or [])]
    cnames = [c["name"] for c in courses_of(lib, run.get("tracks") or [])]
    doc = {"schema": "tenth.driver/1", "id": ident, "name": name, "kind": "learned", "order": 50,
           "summary": "학습된 드라이버(궤적 + 속도)." + (f" {', '.join(cnames)} 지도에서 훈련." if cnames else ""),
           "note": f"훈련 화면에서 등록({time.strftime('%Y-%m-%d %H:%M')}): {source_name} {run.get('root', '')}/{run['name']}, "
                   f"구성 {run.get('recipe', '')}",
           "output": {"kind": "plan", "follower": "map"},
           "checkpoint": {"path": ck_path, "run": run["name"], "update": int(update), "sha256": sha256_of(ck_path),
                          "source": source_name},
           "trained_on": trained, "requires": requires_of(ck_path), "user": True, "created": time.time()}
    d = os.path.join(root or user_root(), DRIVERS_USER)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{ident}.driver.yaml")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(dump(doc))
    os.replace(path + ".tmp", path)
    return {"id": ident, "name": name, "path": path}


# ------------------------------------------------------------------ 새 실행 명령
def recipes() -> List[dict]:
    p = os.path.join(CONFIGS, "recipes.json")
    try:
        d = json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for k, v in d.items():
        if k.startswith("_") or HIDDEN_RECIPES.match(k) or not isinstance(v, dict):
            continue
        out.append({"id": k, "extends": v.get("extends", "")})
    return out


def world_for(cfg: dict, where_kind: str, course_ids: List[str], lib) -> dict:
    """고른 코스들의 학습 세계 파일: 정해진 것이 있으면 그 파일, 없으면 틀(template)에서 지도만 바꿔 새로 만듦."""
    key = ",".join(sorted(course_ids))
    for w in cfg.get("worlds", []):
        if ",".join(sorted(w.get("courses", []))) == key:
            path = (w.get("remote") if where_kind == "remote" else w.get("local")) or w.get("local")
            if path and not os.path.isabs(str(path)) and where_kind != "remote":
                path = os.path.join(CONFIGS, str(path))            # 저장소의 세계 파일 이름(f1sim/learn/configs 안)
            return {"path": path, "new": None}
    tmpl = os.path.join(CONFIGS, str(cfg.get("world_template", "plan_world_p1b_base8.json")))
    try:
        w = json.load(open(tmpl, encoding="utf-8"))
    except (OSError, ValueError):
        w = {}
    by = {c["id"]: c for c in lib.courses}
    tracks = []
    for cid in course_ids:
        c = by.get(cid)
        if c is not None:
            t = str(c["track"])
            tracks.append(t if t.endswith("+smooth") else t + "+smooth")
    w["tracks"] = ",".join(tracks)
    w["name"] = "world_" + "_".join(course_ids)
    for k in [k for k in w if k.startswith("_note")]:
        w.pop(k)
    return {"path": None, "new": w}


def command(cfg: dict, spec: dict, lib) -> dict:
    """{command, world, launchable: False, problems: [이름표]} -- 띄우지 않는다."""
    name = re.sub(r"[^0-9A-Za-z_-]+", "", str(spec.get("name") or ""))
    question = str(spec.get("question") or "").strip()
    recipe = str(spec.get("recipe") or "")
    courses = [str(c) for c in (spec.get("courses") or [])]
    init = spec.get("init") or None
    where = dict(spec.get("where") or {})
    problems = []
    if not name:
        problems.append("이름")
    if not question:
        problems.append("질문")
    if not courses:
        problems.append("코스")
    if not recipe:
        problems.append("구성")
    kind = where.get("kind", "local")
    wl = world_for(cfg, kind, courses, lib)
    nm = name or "<이름>"
    q = "질문: " + (question or "<질문>")
    std = str(cfg.get("standard_args", "")).split()
    if kind == "remote":
        rem = next((r for r in cfg.get("remote", []) if r.get("name") == where.get("source")), {})
        runs = rem.get("runs", "")
        world = wl["path"] or f"{runs}/{nm}.world.json"
        env = {"NAME": nm, "RECIPE": recipe, "WORLD": world, "GPU": str(where.get("gpu", "")), "QUESTION": q,
               "CODE": str(rem.get("code") or "<code>"), "RUNS": runs, "ENVS": str(rem.get("envs") or 1536)}
        if init:
            env["INIT"] = str(init.get("path", ""))
        # (12-01) 그 PC의 한 곳에 둔 실행 스크립트(remote/launch_run.sh를 앱이 맞춰 둠)를 거기서 부른다(저장소의 docs/pm은 읽지 않음)
        scripts = str(rem.get("scripts") or "")
        if not scripts:
            problems.append("실행 스크립트 자리")
            scripts = "<scripts>"
        inner = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items()) + f" ARGS=<표준 인자> bash {scripts}/launch_run.sh"
        cmd = " ".join(shlex.quote(a) for a in remote_argv(rem, inner))
        if wl["new"] is not None:
            pre = " ".join(shlex.quote(a) for a in remote_argv(rem, "cat > " + shlex.quote(world)))
            cmd = pre + " <<'EOF'\n" + json.dumps(wl["new"], ensure_ascii=False, indent=1) + "\nEOF\n" + cmd
    else:
        loc = (cfg.get("local") or [{}])[0]
        runs = os.path.expanduser(str(loc.get("path", "/data/p1runs")))
        world = wl["path"] or f"{runs}/{nm}.world.json"
        py = os.path.join(REPO, ".venv", "bin", "python")
        args = ["--name", nm, "--runs", runs, "--recipe", recipe, "--world", world, "--envs", str(loc.get("envs", 768)),
                "--updates", "1000", "--save-every", "50", "--seed", "1"] + std
        if init:
            args += ["--init", str(init.get("path", "")), "--init-critic", "--lr-warmup", "10"]
        log = f"{runs}/{nm}.log"
        parts = [f"echo {shlex.quote(q)} > {shlex.quote(log)}"]
        if wl["new"] is not None:
            parts.insert(0, f"cat > {shlex.quote(world)} <<'EOF'\n" + json.dumps(wl["new"], ensure_ascii=False, indent=1) + "\nEOF")
        parts.append(f"cd {shlex.quote(REPO)} && PYTHONPATH=f1sim CUDA_DEVICE_ORDER=PCI_BUS_ID "
                     f"CUDA_VISIBLE_DEVICES={where.get('gpu', '')} setsid nohup nice -n 10 {shlex.quote(py)} -u -W ignore "
                     f"-m f1sim.learn.plan_rl " + " ".join(shlex.quote(a) for a in args) +
                     f" >> {shlex.quote(log)} 2>&1 < /dev/null &")
        cmd = "\n".join(parts)
    disp = cmd
    if wl["new"] is not None:                          # 화면용: 새 세계 파일 본문(수백 줄)은 지도 목록 한 줄로
        body = json.dumps(wl["new"], ensure_ascii=False, indent=1)
        disp = disp.replace(body, "{... \"tracks\": \"" + wl["new"]["tracks"] + "\" ...}")
    return {"command": cmd, "display": disp, "world": wl["path"] or "새로 만듦", "world_new": wl["new"] is not None,
            "mode": "특화" if len(courses) == 1 else "범용", "launchable": not problems, "problems": problems}


# ------------------------------------------------------------------ 학습 차 전부 보기(M5-D)
# 원격 고리는 보는 쪽이 끊기면 끝나야 한다(11-30 ACE에서 확인: 예전 고리는 ssh를 끊어도 남아 want를 1 초마다 고쳐 썼다 -> 학습이
# 보는 사람 없이 계속 내보냄. 끊긴 출력의 BrokenPipeError도 `except OSError`가 삼켰다). 끝나는 길 셋: 표준 입력 끝(보는 쪽이
# 닫음), 출력 끊김, idle 초 동안 줄이 없음(보는 쪽은 FLEET_KEEPALIVE_S마다 대표 차 번호 줄을 보냄). 끝날 때 want를 지운다.
FLEET_REMOTE = r'''
import base64, json, os, sys, threading, time
d = sys.argv[1]; rep = [int(sys.argv[2])]; idle = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0
seen = [time.time()]
def inp():
    for ln in sys.stdin:
        seen[0] = time.time()
        try:
            rep[0] = int(ln.strip())
        except ValueError:
            pass
    seen[0] = 0.0
threading.Thread(target=inp, daemon=True).start()
want, binp, head = os.path.join(d, "live_fleet.want"), os.path.join(d, "live_fleet.bin"), os.path.join(d, "live_fleet.json")
last, hm, tw = None, None, 0.0
try:
    while time.time() - seen[0] < idle:
        now = time.time()
        if now - tw > 1.0:
            open(want, "w").write(json.dumps({"rep": rep[0]})); tw = now
        try:
            m = os.stat(head).st_mtime
            if m != hm:
                hm = m; print("H" + open(head).read().replace("\n", " "), flush=True)
            m = os.stat(binp).st_mtime_ns
            if m != last:
                last = m; print("F" + base64.b64encode(open(binp, "rb").read()).decode(), flush=True)
        except BrokenPipeError:
            break
        except OSError:
            pass
        time.sleep(0.05)
finally:
    try:
        os.remove(want)
    except OSError:
        pass
'''


class FleetWatch:
    """한 실행의 학습 차 전부 보기. 이 PC: 파일 직접, 원격: ssh 흐름(뒤 스레드)."""

    def __init__(self, cid, source: str, name: str, root: str, rem: Optional[dict], rep: int = -1, course: str = "",
                 hub: Optional[HubClient] = None):
        import collections
        self.cid, self.source, self.name = cid, source, name
        self.dir = os.path.join(root, name) if root else ""
        self.rem = rem
        self.hub = hub
        self.rep, self.course = int(rep), str(course or "")
        self.rep_t = time.time()                              # 그 차를 고른 시각(허브: 가장 나중에 고른 것이 이김)
        self.skip_rep = None                                  # (번호, 고른 시각): 그 차의 계획이 실린 묶음으로 건너뛸 때까지
        self.alive_at = time.time()
        self.head: Optional[dict] = None
        self.frames = collections.deque(maxlen=400)
        self.made = collections.deque(maxlen=2000)            # 받은 시각(빠르기 재기)
        self.last_mtime = None
        self.last_emit = 0.0
        self.t_want = 0.0
        self.proc = None
        self.dead = False
        self.closed = False
        self._after, self._last_seq = 0, None                 # 허브: 받은 묶음 번호, 학습 쪽 마지막 seq
        self.live = False                                     # 앱이 wt로 재생(train_watch live): 고르게 다시 내보내지 않음
        if hub is not None:
            threading.Thread(target=self._hub_loop, daemon=True).start()
        elif rem is not None:
            self._start_remote()

    # 허브: /v1/fleet/stream 한 줄 흐름(묶음이 허브에 오는 즉시; 0.25 s 폴링의 몰림·늦음 없음). 허브 시각 -> 이 PC 시각으로 옮겨
    # 빠르기를 잼(K 줄로 시계를 맞춤). 같은 묶음(seq)은 한 번만. 스트림이 없는 옛 허브면 예전처럼 0.25 s 폴링. 10 s 넘게 못 읽으면 끝
    def _hub_loop(self) -> None:
        import base64
        t_ok, off, poll = time.time(), 0.0, False
        while not self.closed:
            try:
                # 아직 고른 차가 없으면(-1) rep를 보내지 않음: 다른 PC가 고른 차를 덮지 않는다
                q = {"rep": self.rep, "rep_t": f"{self.rep_t:.3f}"} if self.rep >= 0 else {}
                if poll:
                    d = self.hub.get("/v1/fleet", timeout=8.0, source=self.source, name=self.name, after=self._after, **q)
                    t_ok = time.time()
                    if d.get("head") is not None:
                        self.head = d["head"]
                    off = time.time() - float(d.get("now") or time.time())
                    for fr in d.get("frames") or []:
                        self._after = max(self._after, int(fr.get("n", 0)))
                        self._got_once(base64.b64decode(fr["b"]), float(fr.get("t", 0.0)) + off)
                    time.sleep(0.25)
                    continue
                with self.hub._open("/v1/fleet/stream", 10.0, dict(source=self.source, name=self.name, **q)) as r:
                    for ln in r:
                        if self.closed:
                            break
                        t_ok = time.time()
                        c = ln[:1]
                        if c == b"F":
                            n, t, b = ln[1:].split(b" ", 2)
                            self._after = max(self._after, int(n))
                            self._got_once(base64.b64decode(b), float(t) + off)
                        elif c == b"K":
                            off = time.time() - float(ln[1:])
                        elif c == b"H":
                            self.head = json.loads(ln[1:].decode("utf-8"))
            except RuntimeError as exc:
                if "404" in str(exc) or "모르는 주소" in str(exc):
                    poll = True                                # 옛 허브(스트림 없음)
                elif time.time() - t_ok > 10.0:
                    break
                else:
                    time.sleep(1.0)
            except Exception:
                if time.time() - t_ok > 10.0:
                    break
                time.sleep(1.0)
        self.dead = True

    def _got_once(self, buf: bytes, t: float) -> None:
        """허브에서 온 묶음: 학습 쪽 번호(seq)가 앞의 것과 같으면 버림(스트림을 다시 열 때 마지막 것이 한 번 더 옴)."""
        from ..learn.live_fleet import HEAD
        try:
            seq = HEAD.unpack_from(buf, 0)[1]
        except Exception:
            return
        if seq == self._last_seq:
            return
        self._last_seq = seq
        self._got(buf, t)

    # 원격: ssh로 작은 고리를 띄우고 줄을 읽음
    def _start_remote(self) -> None:
        pre = str(self.rem.get("prefix") or "").strip()
        core = " ".join([str(self.rem.get("python") or "python3"), "-u", "-c", shlex.quote(FLEET_REMOTE),
                         shlex.quote(f"{self.rem['runs']}/{self.name}"), str(self.rep), f"{FLEET_IDLE_S:g}"])
        argv = remote_argv(self.rem, (pre + " ; " + core) if pre else core)
        try:
            self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                         text=True, bufsize=1, env=ssh_env())
        except OSError:
            self.dead = True
            return

        def reader():
            import base64
            for ln in self.proc.stdout:
                if ln.startswith("H"):
                    try:
                        self.head = json.loads(ln[1:])
                    except ValueError:
                        pass
                elif ln.startswith("F"):
                    try:
                        self._got(base64.b64decode(ln[1:].strip()))
                    except Exception:
                        pass
            self.dead = True
        threading.Thread(target=reader, daemon=True).start()

    def set_rep(self, rep: int) -> None:
        if int(rep) == self.rep:
            return
        self.rep = int(rep)
        self.rep_t = time.time()
        self.skip_rep = (self.rep, time.time()) if self.rep >= 0 else None
        self.t_want = 0.0
        self._send_rep()
        if self.hub is not None and self.rep >= 0:            # 허브 스트림은 그대로 두고 고른 차만 알림(한 번)
            rep, rep_t = self.rep, self.rep_t

            def tell():
                try:
                    self.hub.get("/v1/fleet", timeout=8.0, source=self.source, name=self.name, after=1 << 62, rep=rep,
                                 rep_t=f"{rep_t:.3f}")
                except Exception:
                    pass
            threading.Thread(target=tell, daemon=True).start()

    def _send_rep(self) -> None:
        """원격 고리에 대표 차 번호 한 줄(살려 두기 겸)."""
        if self.proc is not None and self.proc.stdin is not None:
            try:
                self.proc.stdin.write(f"{self.rep}\n")
                self.proc.stdin.flush()
            except (OSError, ValueError):
                pass

    def poll_remote(self) -> None:
        """원격: FLEET_KEEPALIVE_S마다 한 줄(고리는 FLEET_IDLE_S 동안 줄이 없으면 끝남)."""
        now = time.time()
        if now - self.t_want > FLEET_KEEPALIVE_S:
            self.t_want = now
            self._send_rep()

    def _got(self, buf: bytes, t: Optional[float] = None) -> None:
        from ..learn.live_fleet import read
        self.frames.append(read(buf))
        self.made.append(time.time() if t is None else t)

    def poll_local(self) -> None:
        now = time.time()
        if now - self.t_want > 1.0:
            try:
                with open(os.path.join(self.dir, "live_fleet.want"), "w") as f:
                    json.dump({"rep": self.rep}, f)
            except OSError:
                pass
            self.t_want = now
        try:
            if self.head is None:
                self.head = json.load(open(os.path.join(self.dir, "live_fleet.json")))
            m = os.stat(os.path.join(self.dir, "live_fleet.bin")).st_mtime_ns
        except (OSError, ValueError):
            return
        if m != self.last_mtime:
            self.last_mtime = m
            try:
                self._got(open(os.path.join(self.dir, "live_fleet.bin"), "rb").read())
            except Exception:
                pass

    def rate(self) -> float:
        now = time.time()
        recent = [t for t in self.made if now - t < 60.0]
        if len(recent) < 2:
            return 5.0
        span = max(now - recent[0], 1.0)
        return min(10.0, max(0.2, len(recent) / span))

    def next_frame(self) -> Optional[dict]:
        """고르게 내보낼 다음 묶음(때가 아니면 None). 20 s치 넘게 밀리면 오래된 것을 버림. (12-01) 따라가는 차를 바꾼 뒤 그 차의
        계획이 실린 첫 묶음이 오면 그 앞의 쌓인 묶음을 버리고 거기로 건너뜀: 고르게 내보내려 쌓아 둔 몫(롤아웃 동안 최대 십여 초)을
        기다리지 않고 그 차의 계획이 곧바로 보이게(장면은 한 번 앞으로 뜀). 30 s 안에 오지 않으면 그만 기다림."""
        if self.live:                                        # 앱이 학습 쪽 시각(wt)으로 재생: 쌓지 않고 받은 즉시, 크게 밀리면 최근 3 s만
            if not self.frames:
                return None
            newest = float(self.frames[-1].get("t") or 0.0)
            while len(self.frames) > 1 and float(self.frames[0].get("t") or 0.0) < newest - 3.0:
                self.frames.popleft()
            self.skip_rep = None
            return self.frames.popleft()
        r = self.rate()
        sk = getattr(self, "skip_rep", None)
        if sk is not None:
            k = next((i for i, f in enumerate(self.frames) if int(f.get("rep", -1)) == sk[0]), None)
            if k is not None:
                for _ in range(k):
                    self.frames.popleft()
                self.skip_rep = None
                self.last_emit = 0.0
            elif time.time() - sk[1] > 30.0:
                self.skip_rep = None
        while len(self.frames) > r * 20:
            self.frames.popleft()
        now = time.time()
        if not self.frames or now - self.last_emit < 1.0 / r:
            return None
        self.last_emit = now
        return self.frames.popleft()

    def close(self) -> None:
        self.closed = True
        p = self.proc
        if p is not None:
            # 표준 입력을 닫아 원격 고리가 want를 지우고 끝나게 한 뒤(ssh가 그 끝을 건네고 스스로 끝남), 3 s 안에 안 끝나면
            # 이 쪽 ssh를 끝냄. 서버 고리를 막지 않게 뒤 스레드에서
            def end():
                try:
                    p.stdin.close()
                except (OSError, ValueError, AttributeError):
                    pass
                try:
                    p.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    try:
                        p.terminate()
                    except OSError:
                        pass
            threading.Thread(target=end, daemon=True).start()
        if self.rem is None and self.hub is None and self.dir:
            try:
                os.remove(os.path.join(self.dir, "live_fleet.want"))
            except OSError:
                pass


def fleet_message(lib, w: FleetWatch, f: dict) -> dict:
    """묶음 하나 -> 앱 메시지: 고른 코스(바탕 지도)의 차만, 대표 차의 계획·상자."""
    import numpy as np
    head = w.head or {}
    bases = list(head.get("bases") or [])
    shapes = list(head.get("shapes") or [])
    courses = []
    for k, b in enumerate(bases):
        cs = courses_of(lib, [b])
        if cs:
            courses.append({"id": cs[0]["id"], "name": cs[0]["name"], "base": k, "n": int(np.sum(f["base"] == k))})
    pick = next((c for c in courses if c["id"] == w.course), courses[0] if courses else None)
    out = {"source": w.source, "name": w.name, "seq": int(f["seq"]), "update": int(f["update"]), "wt": float(f["t"]),
           "courses": [{k: c[k] for k in ("id", "name", "n")} for c in courses], "rate": round(w.rate(), 2),
           "car": head.get("car", [0.58, 0.31])}
    if pick is None:
        out.update(course="", n=0)
        return out
    m = f["base"] == pick["base"]
    idx = np.nonzero(m)[0].astype(np.int32)
    out.update(course=pick["id"], n=int(idx.size), idx=idx, x=f["x"][m].astype(np.float32), y=f["y"][m].astype(np.float32),
               yaw=f["yaw"][m].astype(np.float32), spd=f["v"][m].astype(np.float32), flags=f["flags"][m].astype(np.uint8))
    # 속도는 "spd": 메시지의 "v"는 규약 판 번호(protocol.msg)
    r = int(f["rep"])
    if 0 <= r < f["n"] and bool(m[r]) and bool(f["flags"][r] & 4):
        plan = np.concatenate([f["plan"].astype(np.float32), np.full((10, 1), 3.0, np.float32)], 1).reshape(-1)
        boxes = []
        for k, (sid, bx, by, byaw) in enumerate(f["boxes"].tolist()):
            sh = shapes[int(sid)] if 0 <= int(sid) < len(shapes) else [0.3, 0.3, 0.3]
            boxes.append({"i": k, "x": bx, "y": by, "yaw": byaw, "w": sh[0], "d": sh[1], "h": sh[2]})
        out["rep"] = {"i": r, "x": float(f["x"][r]), "y": float(f["y"][r]), "yaw": float(f["yaw"][r]), "v": float(f["v"][r]),
                      "plan": plan, "boxes": boxes}
    return out


@contextlib.contextmanager
def _null():
    yield None


# ------------------------------------------------------------------ 서버 쪽
class Training:
    def __init__(self, srv, config: Optional[str] = None):
        self.srv = srv
        self.cfg = load_config(config)
        self.remote_state: Dict[str, dict] = {}         # 이름 -> {reachable, read_at, error, runs, gpus}
        self.remote_runs: Dict[tuple, dict] = {}        # (원격, 실행) -> 자세히(마지막으로 읽은 것)
        self.jobs: List[dict] = []                      # 뒤 스레드 일: {kind, cid, thread, out, ...}
        self.trends: Dict[tuple, dict] = {}             # (12-01) (원천, 실행) -> {trend, read_at, t}: 허브·원격의 추이
        self._local_trend: Dict[str, tuple] = {}        # 이 PC progress 경로 -> (수정 시각, 크기, 추이)
        self._last_remote = {}
        self._list_stage: List[tuple] = []              # (11-30) (훈련 목록 읽기 일, 아직 읽는 원격 이름들)
        self.watch: Optional[FleetWatch] = None
        self.launches: List[dict] = []                  # (12-01) 새 훈련 띄우기: {cid, thread, events}
        # (12-01) 훈련 허브: 있으면 원격은 허브로만(ssh 안 씀). 마지막으로 읽은 허브 목록은 캐시 hub.json
        url = os.environ.get(HUB_ENV, "").strip()
        self.hub: Optional[HubClient] = HubClient(url) if url else None
        self.hub_state: dict = dict(self._cache_read("hub") or {"sources": [], "hub": None, "read_at": None},
                                    reachable=None, error="")
        for rem in self._remotes():
            c = self._cache_read(rem["name"])
            self.remote_state[rem["name"]] = dict(c or {"runs": [], "gpus": []}, reachable=None, error="")

    def _remotes(self) -> List[dict]:
        """ssh로 읽는 원격(허브가 있으면 없음: 원격은 허브가 읽는다)."""
        return [] if self.hub is not None else list(self.cfg["remote"])

    def _hub_sources(self) -> List[dict]:
        """허브가 보낸 묶음(허브가 이 PC 자신이면 허브의 host 묶음은 빼고 이 PC 묶음을 쓴다)."""
        if self.hub is None:
            return []
        me = self.hub.is_self()
        return [s for s in self.hub_state.get("sources") or [] if not (me and s.get("kind") == "host")]

    def _is_hub(self, src: str) -> bool:
        return self.hub is not None and any(s.get("id") == src for s in self._hub_sources())

    # -------------------------------------------------------------- 캐시
    def _cache_path(self, name: str) -> str:
        return os.path.join(CACHE, re.sub(r"[^0-9A-Za-z_-]+", "_", name) + ".json")

    def _cache_read(self, name: str) -> Optional[dict]:
        try:
            return json.load(open(self._cache_path(name)))
        except (OSError, ValueError):
            return None

    def _cache_write(self, name: str, d: dict) -> None:
        try:
            os.makedirs(CACHE, exist_ok=True)
            p = self._cache_path(name)
            with open(p + ".tmp", "w") as f:
                json.dump(d, f, ensure_ascii=False)
            os.replace(p + ".tmp", p)
        except OSError:
            pass

    # -------------------------------------------------------------- 읽기
    def local_runs(self) -> List[dict]:
        """이 PC의 실행 폴더들. 없는 폴더(연구실 PC에는 /data/p1runs가 없음)·읽을 수 없는 폴더는 조용히 건너뜀."""
        out = []
        for loc in self.cfg["local"]:
            root = os.path.expanduser(str((loc or {}).get("path") or ""))
            if not root or not os.path.isdir(root):
                continue
            try:
                out += TS.runs(root)
            except OSError as exc:
                print(f"[training] 이 PC 실행 폴더를 읽지 못함 {root}: {exc}", flush=True)
        return out

    def _decorate(self, runs: List[dict], source: str = "local", full: bool = False) -> List[dict]:
        """앱에 보낼 실행: 코스 이름·시험 실행 표시·(원격) 받아 둔 지점. full이 아니면 목록 값만(LIST_KEYS)."""
        if not full:
            runs = [list_view(r) for r in runs]
        for r in runs:
            cs = courses_of(self.srv.lib, r.get("tracks") or [])
            r["courses"] = [c["id"] for c in cs]
            r["course_names"] = [c["name"] for c in cs]
            r["trial"] = bool(TRIAL_RUNS.search(str(r.get("name", ""))))
            if source != "local":
                # (4차 설계 §5) 원격이 닿지 않아도 '달려 보기'는 이미 받아 둔 체크포인트로 된다: 받아 둔 지점들
                d = os.path.join(DOWNLOADS, source, str(r.get("name", "")))
                got = []
                try:
                    for f in os.listdir(d):
                        m = TS.CK_RE.match(f)
                        if m:
                            got.append(int(m.group(1)))
                except OSError:
                    pass
                r["downloaded"] = sorted(got)
        return runs

    # (4차 설계 §5) 원격 실행 자세히(그래프·채점)도 디스크에 남겨, 서버를 다시 띄운 뒤 원격이 닿지 않아도 읽어 둔 것을 보인다
    def _run_cache_path(self, source: str, name: str) -> str:
        return os.path.join(CACHE, re.sub(r"[^0-9A-Za-z_-]+", "_", source) + "__" +
                            re.sub(r"[^0-9A-Za-z_.-]+", "_", name) + ".run.json")

    def _run_cache_read(self, source: str, name: str) -> Optional[dict]:
        try:
            return json.load(open(self._run_cache_path(source, name)))
        except (OSError, ValueError):
            return None

    def _run_cache_write(self, source: str, name: str, run: dict) -> None:
        try:
            os.makedirs(CACHE, exist_ok=True)
            p = self._run_cache_path(source, name)
            with open(p + ".tmp", "w") as f:
                json.dump(dict(run, read_at=time.time()), f, ensure_ascii=False)
            os.replace(p + ".tmp", p)
        except OSError:
            pass

    def sources(self) -> List[dict]:
        """실행 묶음(이 PC + 원격). 묶음마다 도는 실행 먼저, 그다음 최근 것부터(원격의 옛 캐시·옛 사본이 읽은 것도 같은 차례로)."""
        out = [{"id": "local", "name": "이 PC", "kind": "local", "reachable": True, "read_at": time.time(),
                "runs": self._decorate(TS.order(self.local_runs())), "gpus": TS.gpus()}]
        for rem in self._remotes():
            st = self.remote_state.get(rem["name"], {})
            out.append({"id": rem["name"], "name": rem["name"], "kind": "remote", "reachable": st.get("reachable"),
                        "read_at": st.get("read_at"), "error": st.get("error", ""),
                        "runs": self._decorate(TS.order(list(st.get("runs") or [])), rem["name"]),
                        "gpus": st.get("gpus") or []})
        hs = self.hub_state
        for s in self._hub_sources():
            # 허브가 닿지 않으면 그 묶음 모두 닿지 않음(읽음 시각 = 허브가 그 묶음을 마지막으로 읽은 때)
            reach = s.get("reachable") if hs.get("reachable") is not False else False
            out.append({"id": s["id"], "name": s.get("name") or s["id"], "kind": "remote", "via": "hub", "reachable": reach,
                        "read_at": s.get("read_at"), "error": hs.get("error") if hs.get("reachable") is False else s.get("error", ""),
                        "runs": self._decorate(TS.order(list(s.get("runs") or [])), s["id"]), "gpus": s.get("gpus") or []})
        for s in out:
            s["runs"] = mark_past(s["runs"])
        return out

    def list_message(self) -> dict:
        """train_list: 묶음 + 아직 읽는 원격 + 기준선(목록의 작은 추이·비교 화면의 가로선, 코스마다)."""
        pend = []
        for j in self.jobs:
            if j["kind"] == "list":
                # 허브를 처음 읽는 중(읽어 둔 묶음이 없음)이면 '허브' 한 이름: 앱이 그 자리에 묶음 이름 + 읽는 중을 보인다
                pend += ([s["id"] for s in self._hub_sources()] or ["허브"]) if j["source"] == "hub" else [j["source"]]
        hub = None
        if self.hub is not None:                           # (12-01) 허브 주소·모으는 주기·마지막으로 모은 시각(허브가 보낸 것)
            hub = dict(self.hub_state.get("hub") or {}, url=self.hub.url, reachable=self.hub_state.get("reachable"),
                       read_at=self.hub_state.get("read_at"))
        return P.msg("train_list", sources=self.sources(), pending=pend, baselines=self.baselines(None), hub=hub)

    def _start(self, kind: str, cid, fn, **meta) -> None:
        job = dict(meta, kind=kind, cid=cid, out=None, err=None)

        def run():
            try:
                job["out"] = fn()
            except Exception as exc:          # 원격이 닿지 않음 등: 그대로 앱에 알림
                job["err"] = str(exc) or exc.__class__.__name__
        t = threading.Thread(target=run, daemon=True)
        job["thread"] = t
        self.jobs.append(job)
        t.start()

    def refresh_remote(self, cid, force: bool = False) -> None:
        if self.hub is not None:
            if any(j["kind"] == "list" for j in self.jobs):
                return
            if not force and time.time() - self._last_remote.get("hub", 0.0) < HUB_EVERY_S:
                return
            self._last_remote["hub"] = time.time()
            self._start("list", cid, lambda: self.hub.get("/v1/sources"), source="hub")
            return
        for rem in self._remotes():
            nm = rem["name"]
            if any(j["kind"] == "list" and j.get("source") == nm for j in self.jobs):
                continue
            if not force and time.time() - self._last_remote.get(nm, 0.0) < REMOTE_EVERY_S:
                continue
            self._last_remote[nm] = time.time()
            self._start("list", cid, lambda rem=rem: run_scan_remote(rem, ["list", rem["runs"]]), source=nm)

    # -------------------------------------------------------------- 요청
    def handle(self, cid, m: dict) -> bool:
        op = m.get("op", "")
        if not op.startswith("train_"):
            return False
        srv = self.srv
        if op == "train_list":
            # (11-30) 단계: 이 PC 실행 폴더 읽기(곧바로) -> 원격 실행 읽기(뒤 스레드, 끝나면 tick이 일을 끝냄)
            hub = getattr(srv, "stages", None)
            job = hub.begin("train_list", cid=cid, key="train_list|" + (
                "hub" if self.hub is not None else ",".join(r["name"] for r in self.cfg["remote"]))) if hub is not None else None
            with (job.active() if job is not None else _null()):
                ST.step("local")
                self.refresh_remote(cid, force=bool(m.get("force")))
                srv.send(self.list_message(), cid)
            if job is not None:
                pend = sorted({j["source"] for j in self.jobs if j["kind"] == "list"})
                if pend:
                    job.step("remote", note=", ".join(pend))
                    self._list_stage.append((job, set(pend)))
                else:
                    job.finish(ok=True)
        elif op == "train_run":
            src, name = str(m.get("source") or "local"), str(m.get("name") or "")
            if src == "local":
                run = self._find_local(name)
                srv.send(P.msg("train_run", source=src, run=run, baselines=self.baselines(run)), cid)
            else:
                rem = None if self._is_hub(src) else self._remote(src)
                cached = self.remote_runs.get((src, name))
                if cached is None:
                    cached = self._run_cache_read(src, name)
                    if cached is not None:
                        cached = self._decorate([cached], src, full=True)[0]
                if cached is not None:
                    srv.send(P.msg("train_run", source=src, run=cached, baselines=self.baselines(cached), stale=True), cid)
                if self._is_hub(src):
                    self._start("run", cid, lambda: self.hub.get("/v1/run", timeout=20.0, source=src, name=name)["run"],
                                source=src, name=name)
                else:
                    self._start("run", cid, lambda: run_scan_remote(rem, ["run", rem["runs"], name])["run"], source=src, name=name)
        elif op == "train_trend":
            self._trend(cid, str(m.get("source") or "local"), str(m.get("name") or ""))
        elif op == "train_register":
            src, name, upd = str(m.get("source") or "local"), str(m.get("name") or ""), int(m.get("update"))
            if src == "local":
                run = self._find_local(name)
                ck = next((c["path"] for c in run.get("checkpoint_files", []) if c["update"] == upd), None)
                if ck is None:
                    raise LibraryError(f"{name} u{upd} 체크포인트가 없습니다")
                self._registered(cid, register(srv.lib, run, upd, ck, "이 PC"))
            else:
                via_hub = self._is_hub(src)
                rem = None if via_hub else self._remote(src)
                listed = (next((x for x in self._hub_sources() if x.get("id") == src), {}) if via_hub
                          else self.remote_state.get(src, {})).get("runs", [])
                run = self.remote_runs.get((src, name)) or next((r for r in listed if r["name"] == name), None)
                if run is None:
                    raise LibraryError(f"{src}의 {name}을 아직 읽지 못했습니다")
                path = f"{rem['runs']}/{name}/plan_u{upd}.pt" if rem is not None else ""
                dest = os.path.join(DOWNLOADS, src, name, f"plan_u{upd}.pt")

                def dl(rem=rem, run=run, path=path, dest=dest, upd=upd, src=src, name=name, via_hub=via_hub):
                    if not os.path.isfile(dest):
                        if via_hub:                     # (12-01) 허브가 내보내는 체크포인트(원격은 허브가 받아 두며 흘려보냄)
                            self.hub.download(src, name, upd, dest)
                        else:
                            fetch_remote_file(rem, path, dest)
                    return {"run": run, "update": upd, "path": dest, "source": src}
                # (11-30) 단계: 저장 파일 받기(받은 바이트, 크기를 알면 비율 -- tick이 .part 크기를 봄) -> 드라이버 등록
                hub = getattr(srv, "stages", None)
                sj = None
                if hub is not None:
                    sj = hub.begin("download", cid=cid, key=f"download|{src}", values={"파일": f"{name} u{upd}"})
                    sj.step("fetch")
                size = next((c.get("bytes") for c in (run.get("checkpoint_files") or []) if int(c.get("update", -1)) == upd),
                            None)
                self._start("download", cid, dl, source=src, name=name, update=upd, stage_job=sj, part=dest + ".part",
                            bytes=size, shown=0.0)
                srv.send(P.msg("train_status", state="downloading", source=src, name=name, update=upd), cid)
        elif op == "train_watch":
            src, name = str(m.get("source") or "local"), str(m.get("name") or "")
            w = self.watch
            if w is None or w.source != src or w.name != name or w.dead:
                if w is not None:
                    w.close()
                root, rem, hubc = "", None, None
                if src == "local":
                    root = self._local_root(name)
                    if not root:
                        raise LibraryError(f"실행 {name}이 이 PC에 없습니다")
                elif self._is_hub(src):
                    hubc = self.hub
                else:
                    rem = self._remote(src)
                self.watch = w = FleetWatch(cid, src, name, root, rem, int(m.get("rep", -1)), str(m.get("course") or ""),
                                            hub=hubc)
            w.cid = cid
            w.alive_at = time.time()
            if m.get("rep") is not None:
                w.set_rep(int(m["rep"]))
            if m.get("course") is not None:
                w.course = str(m["course"])
            w.live = bool(m.get("live"))                      # 앱이 학습 쪽 시각(wt)으로 재생하면 받은 즉시 넘김
        elif op == "train_unwatch":
            if self.watch is not None:
                self.watch.close()
                self.watch = None
        elif op == "train_stop":
            name = str(m.get("name") or "")
            if str(m.get("source") or "local") != "local":
                raise LibraryError("원격 실행은 이 앱에서 멈추지 않습니다")
            pid = self.stop_local(name)
            srv.send(P.msg("train_status", state="stopped", source="local", name=name, pid=pid), cid)
            srv.send(self.list_message(), cid)
        elif op == "train_new":
            srv.send(P.msg("train_new", **self.new_options()), cid)
        elif op == "train_command":
            srv.send(P.msg("train_command", **command(self.cfg, m, srv.lib)), cid)
        elif op == "train_gpus":
            if not any(j["kind"] == "gpus" for j in self.jobs):
                self._start("gpus", cid, self.read_wheres)
        elif op == "train_launch":
            self.start_launch(cid, dict(m))
        else:
            raise LibraryError(f"모르는 훈련 요청 {op}")
        return True

    # -------------------------------------------------------------- (12-01) 추이(목록의 그래프)
    def _trend_local(self, root: str, name: str) -> dict:
        """이 PC 실행의 추이: progress.jsonl이 바뀌었을 때만 다시 읽음(목록에서 줄을 오갈 때마다 수 MB를 읽지 않게)"""
        p = os.path.join(root, name, "progress.jsonl")
        try:
            st = os.stat(p)
        except OSError:
            return TS.trend_of({})
        c = self._local_trend.get(p)
        if c is not None and c[0] == st.st_mtime_ns and c[1] == st.st_size:
            return c[2]
        tr = TS.trend(root, name)
        self._local_trend[p] = (st.st_mtime_ns, st.st_size, tr)
        return tr

    def _trend(self, cid, src: str, name: str) -> None:
        """train_trend: 이 PC는 곧바로. 허브·원격은 읽어 둔 것을 곧바로 보내고, TREND_EVERY_S보다 오래됐으면 뒤에서 다시 읽어 보냄"""
        if src == "local":
            root = self._local_root(name)
            if not root:
                raise LibraryError(f"실행 {name}이 이 PC에 없습니다")
            self.srv.send(P.msg("train_trend", source=src, name=name, trend=self._trend_local(root, name), read_at=time.time()), cid)
            return
        key = (src, name)
        c = self.trends.get(key)
        if c is None:                                     # 읽어 둔 자세히(이번 실행 중 또는 디스크)의 진행 곡선에서
            run = self.remote_runs.get(key) or self._run_cache_read(src, name)
            if run is not None and run.get("series"):
                c = self.trends[key] = {"trend": TS.trend_of(run.get("series")), "read_at": run.get("read_at"), "t": 0.0}
        if c is not None:
            self.srv.send(P.msg("train_trend", source=src, name=name, trend=c["trend"], read_at=c.get("read_at"),
                                stale=time.time() - float(c.get("t") or 0.0) > TREND_EVERY_S), cid)
        if c is not None and time.time() - float(c.get("t") or 0.0) <= TREND_EVERY_S:
            return
        if any(j["kind"] == "trend" and j.get("source") == src and j.get("name") == name for j in self.jobs):
            return
        if self._is_hub(src):
            self._start("trend", cid, lambda: self.hub.get("/v1/trend", timeout=20.0, source=src, name=name), source=src, name=name)
        else:
            rem = self._remote(src)
            self._start("trend", cid, lambda: dict(run_scan_remote(rem, ["trend", rem["runs"], name]), read_at=time.time()),
                        source=src, name=name)

    def stop_local(self, name: str) -> int:
        """이 PC의 도는 실행을 멈춘다: <실행 폴더>/<이름>.pid의 프로세스가 그 실행의 학습(plan_rl, --name <이름>, --runs <이 실행
        폴더>)이면 그 PID 하나에만 SIGTERM. 원격은 멈추지 않는다(요청이 거절됨)."""
        import signal
        root = self._local_root(name)
        if not root:
            raise LibraryError(f"실행 {name}이 이 PC에 없습니다")
        try:
            pid = int(open(os.path.join(root, name + ".pid")).read().split()[0])
        except (OSError, ValueError, IndexError):
            raise LibraryError(f"{name}의 프로세스 번호 파일이 없습니다")
        try:
            argv = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
        except OSError:
            raise LibraryError(f"{name}은 이미 돌지 않습니다")
        args = [a.decode("utf-8", "replace") for a in argv]
        if not any("plan_rl" in a for a in args) or name not in args:
            raise LibraryError(f"{name}의 프로세스 번호가 그 실행의 학습이 아닙니다(pid {pid})")
        # 우리 실행 폴더의 학습만: 명령줄의 --runs가 이 실행 폴더여야 한다(이름 맞추기로 다른 프로세스를 끝내지 않음, PID 하나만)
        runs = args[args.index("--runs") + 1] if "--runs" in args and args.index("--runs") + 1 < len(args) else ""
        if not runs or os.path.realpath(os.path.expanduser(runs)) != os.path.realpath(root):
            raise LibraryError(f"{name}의 프로세스(pid {pid})가 이 실행 폴더({root})의 학습이 아닙니다")
        os.kill(pid, signal.SIGTERM)
        print(f"TENTH_TRAIN_STOP {name} pid {pid}", flush=True)
        return pid

    def _local_root(self, name: str) -> str:
        """그 실행이 있는 이 PC 실행 폴더(없거나 비운 폴더는 건너뜀; 빈 경로가 작업 폴더 기준으로 읽히지 않게)."""
        for loc in self.cfg["local"]:
            root = os.path.expanduser(str((loc or {}).get("path") or ""))
            if root and name and os.path.isfile(os.path.join(root, name, "progress.jsonl")):
                return root
        return ""

    def _find_local(self, name: str) -> dict:
        root = self._local_root(name)
        if not root:
            raise LibraryError(f"실행 {name}이 이 PC에 없습니다")
        return self._decorate([TS.detail(root, name)], full=True)[0]

    def _remote(self, name: str) -> dict:
        rem = next((r for r in self.cfg["remote"] if r.get("name") == name), None)
        if rem is None:
            raise LibraryError(f"원격 {name}이 설정에 없습니다")
        return rem

    def _registered(self, cid, d: dict) -> None:
        srv = self.srv
        from .library import Library
        srv.lib = Library()
        srv.courses.lib = srv.lib
        srv.catalog = srv.lib.catalog()
        print("TENTH_DRIVER_REGISTERED " + json.dumps(d, ensure_ascii=False), flush=True)
        srv.send(P.msg(P.K_CATALOG, **srv.catalog, device=srv.device), cid)
        srv.send(P.msg("train_registered", driver=d["id"], name=d["name"]), cid)

    def rules_baselines(self) -> List[dict]:
        """(IFAC 2026 규칙 시험) 기준선: 실행 폴더들(이 PC + 원격에서 읽어 둔 것)의 rq_*/rules.tsv에서 update 칸이 이름인 줄.
        점수 = Q2 상자 접촉(세션당), 5초 넘게 멈춘 세션 %(= 100 - 완전 자율 %), Q3 최고 랩 중앙값."""
        rows = []
        for loc in self.cfg["local"]:
            root = os.path.expanduser(str((loc or {}).get("path") or ""))
            if root and os.path.isdir(root):
                rows += TS.rules_baselines(root)
        for rem in self._remotes():
            rows += list(self.remote_state.get(rem["name"], {}).get("rules_baselines") or [])
        for s in self._hub_sources():
            rows += list(s.get("rules_baselines") or [])
        out, seen = [], set()
        for r in rows:
            name = str(r.get("update", "")).replace("_u", " u")
            cond = "comp" if r.get("car") else "rules"          # (12-01) 대회 차 물리로 잰 판 = comp, 기본 차 = rules
            car = str(r.get("car") or "")
            # (12-01) 같은 이름·조건이라도 차 표시(예 고친 저속 조향 _lowv05, 계획 추종 _track)가 다르면 다른 줄
            if not name or (name, cond, car) in seen:
                continue
            seen.add((name, cond, car))
            a = r.get("autonomy_pct")
            out.append({"name": name, "condition": cond, "car": car, "map": "kr26-hall", "box": r.get("q2_box_contacts"),
                        "stall": (100.0 - float(a)) if a is not None else None, "best": r.get("q3_best_lap_med_s"),
                        "sessions": r.get("sessions")})
        # 앱은 이름·조건이 맞는 첫 줄을 기준으로 쓴다: 시험 기본 추종기의 판을 앞에 -- 고친 저속 조향 MAP 판(차 표시 _lowv), 그다음
        # 계획 추종 판(_track), 그 이름의 다른 판은 뒤에 (`RULES_TAG_ORDER`)
        def rank(b):
            car = str(b.get("car") or "")
            return next((i for i, t in enumerate(RULES_TAG_ORDER) if t in car), len(RULES_TAG_ORDER))
        return sorted(out, key=rank)

    def baselines(self, run: Optional[dict]) -> List[dict]:
        """그 실행의 코스에 맞는 기준선 줄(같은 채점기: 120 s 실차 방식 + 규칙 시험)."""
        out = []
        cs = set((run or {}).get("courses") or [])            # run이 None이면 모든 코스의 기준선(목록·비교)
        for b in self.cfg.get("baselines", []):
            if b.get("course") and cs and b["course"] not in cs:
                continue
            p = os.path.join(REPO, b["file"]) if not os.path.isabs(b["file"]) else b["file"]
            try:
                rows = [json.loads(ln) for ln in open(p, encoding="utf-8") if ln.strip()]
            except (OSError, ValueError):
                continue
            for r in rows:
                lab = str(r.get("label", ""))
                if b.get("label_contains") and b["label_contains"] not in lab:
                    continue
                name = (b.get("names") or {}).get(lab.split()[0], lab.split()[0] if lab else "기준선")
                out.append({"name": name, "condition": b.get("condition", "real"), "map": b.get("course", ""),
                            "clean_streak_laps": r.get("streak"), "no_hard_session_share": r.get("clean"),
                            "rehit_ratio": r.get("rehit"), "best_lap_s": r.get("best"), "best": r.get("best"),
                            "v_empty_mps": r.get("v_empty"),
                            "lap_empty_s": r.get("lap_empty"), "lap_after_removal_s": r.get("lap_after_rm"),
                            "dnf_share": r.get("dnf"), "sessions": r.get("sessions")})
        for b in self.rules_baselines():
            if not cs or b["map"] in cs:
                out.append(b)
        return out

    def new_options(self) -> dict:
        lib = self.srv.lib
        courses = [{"id": c["id"], "name": c["name"]} for c in lib.courses if not c.get("user")]
        inits = [{"id": "", "name": "없음"}]
        wheres = []
        for s in self.sources():
            for r in s["runs"]:
                for u in r.get("checkpoints") or []:
                    path = (f"{r['root']}/{r['name']}/plan_u{u}.pt")
                    inits.append({"id": f"{s['id']}:{r['name']}:{u}", "name": f"{r['name']} u{u}", "source": s["id"],
                                  "path": path})
            if s["reachable"] is False:
                continue
            for g in s.get("gpus") or []:
                free = int(g.get("used_mb", 0)) < 2000
                if not free:
                    continue
                label = ("이 PC" if s["kind"] == "local" else s["name"]) + f" GPU {g['index']}"
                wheres.append({"id": f"{s['id']}:{g['index']}", "name": label, "kind": s["kind"], "source": s["id"],
                               "gpu": g["index"], "gpu_name": g.get("name", "")})
        # (12-01) 구성 기본값 = 가장 최근에 바뀐 실행의 구성(목록 요약의 recipe; 없으면 앱이 첫 구성)
        recent = sorted([r for s in self.sources() for r in s["runs"] if r.get("recipe")],
                        key=lambda r: -float(r.get("updated_at") or 0.0))
        return {"courses": courses, "recipes": recipes(), "inits": inits, "wheres": wheres,
                "recipe_default": str(recent[0]["recipe"]) if recent else "",
                "unreachable": [s["name"] for s in self.sources() if s["reachable"] is False]}

    # -------------------------------------------------------------- (12-01) 실행 위치·띄우기
    def _launch_targets(self) -> List[tuple]:
        """[(원천 id, 이름, 원격 설정 | None, 우리 폴더, 실행 폴더)]: 이 PC(설정 local 첫 줄) + 설정의 원격 전부(허브가 있어도 띄우기는 ssh)."""
        out = []
        loc = (self.cfg.get("local") or [{}])[0]
        if str(loc.get("path") or "").strip():
            out.append(("local", "이 PC", None, REPO, os.path.expanduser(str(loc["path"]))))
        for rem in self.cfg.get("remote") or []:
            runs = str(rem["runs"])
            ours = str(rem.get("ours") or os.path.dirname(os.path.dirname(runs.rstrip("/"))))
            out.append((str(rem["name"]), str(rem["name"]), rem, ours, runs))
        return out

    def read_wheres(self) -> dict:
        """실행 위치 줄: 그 PC들의 GPU 전부(쓰는 사람·사용량) + 메모리 기록. 닿지 않는 원격은 down[{source, at}]."""
        from . import train_launch as TL
        wheres, mem, down = [], [], []
        targets = self._launch_targets()
        got = [None] * len(targets)

        def read(i, rem, ours, runs):
            try:
                got[i] = TL.gpu_status(rem, ours, runs)
            except Exception as exc:                      # noqa: BLE001 -- 서버마다 끊긴 칸으로
                got[i] = exc
        # 서버(이 PC, ACE, NEO ...)마다 동시에: 한 서버가 닿지 않아(칸마다 제한 시간) 다른 서버 줄이 늦지 않게
        ths = [threading.Thread(target=read, args=(i, x[2], x[3], x[4]), daemon=True) for i, x in enumerate(targets)]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        for (sid, label, rem, ours, runs), st in zip(targets, got):
            if isinstance(st, TL.Unreachable):
                down.append({"source": sid, "at": st.at})
                continue
            if isinstance(st, Exception) or st is None:
                down.append({"source": sid, "at": label, "error": str(st)})
                continue
            for g in st.get("gpus") or []:
                wheres.append({"id": f"{sid}:{g['index']}", "name": f"{label} GPU {g['index']}", "kind": "local" if rem is None else "remote",
                               "source": sid, "gpu": g["index"], "gpu_name": g.get("name", ""), "used_mib": g.get("used_mib"),
                               "total_mib": g.get("total_mib"), "users": g.get("users") or [],
                               "envs": int((rem or {}).get("envs") or (self.cfg.get("local") or [{}])[0].get("envs") or 0)
                               if rem is not None else int((self.cfg.get("local") or [{}])[0].get("envs") or 768)})
            for x in st.get("mem") or []:
                mem.append(dict(x, source=sid))
        for sid, rec in (self.cfg.get("mem_records") or {}).items():      # 설정의 옛 기록(기록기가 생기기 전 실행)
            for x in rec if isinstance(rec, list) else []:
                mem.append(dict(x, source=sid, live=False))
        return {"wheres": wheres, "mem": mem, "down": down}

    def start_launch(self, cid, spec: dict) -> None:
        """뒤 스레드: 확인 -> 스크립트 두기 -> (새 세계 파일) -> 띄우기 -> 첫 update까지 살아 있는지. 알림은 events로(tick이 보냄)."""
        from . import train_launch as TL
        L = {"cid": cid, "events": []}
        name = re.sub(r"[^0-9A-Za-z_-]+", "", str(spec.get("name") or ""))

        def say(state, **kw):
            L["events"].append(dict(kw, name=name, state=state))

        def run():
            try:
                c = command(self.cfg, spec, self.srv.lib)
                if c["problems"]:
                    say("failed", note="빠진 값: " + ", ".join(c["problems"]))
                    return
                where = dict(spec.get("where") or {})
                kind = str(where.get("kind", "local"))
                tgt = next((x for x in self._launch_targets() if x[0] == (where.get("source") if kind == "remote" else "local")), None)
                if tgt is None:
                    say("failed", note="실행 위치를 모름")
                    return
                sid, label, rem, ours, runs = tgt
                if rem is not None and not str(rem.get("scripts") or "").strip():
                    say("failed", note="설정에 실행 스크립트 자리(scripts)가 없음")
                    return
                scripts = str(rem.get("scripts")) if rem is not None else os.path.join(os.path.expanduser("~"), ".local", "share",
                                                                                        "tenth", "scripts")
                say("starting", note="스크립트 확인")
                script = TL.ensure_script(rem, scripts)
                world = c["world"] if c["world"] != "새로 만듦" else ""
                if c["world_new"]:
                    wl = world_for(self.cfg, kind, [str(x) for x in spec.get("courses") or []], self.srv.lib)
                    world = runs.rstrip("/") + f"/{name}.world.json"
                    TL.write_file(rem, world, json.dumps(wl["new"], ensure_ascii=False, indent=1))
                if rem is not None:
                    code, py = str(rem.get("code") or ""), str(rem.get("python") or "python")
                    env_sh = str(rem.get("env_sh") or "")
                    envs = int(spec.get("envs") or rem.get("envs") or 1536)
                    scorer = str(rem.get("scorer") or "") if not spec.get("no_scorer") else ""
                    # 채점기가 빈 GPU를 못 찾을 때 쓸 GPU(NEO: 학습 GPU = "train"; 비우면 채점기 기본값)
                    fb = str(rem.get("scorer_fallback_gpu") if rem.get("scorer_fallback_gpu") is not None else "").strip()
                    scorer_fb = str(where.get("gpu", "")) if fb == "train" else fb
                else:
                    loc = (self.cfg.get("local") or [{}])[0]
                    # 이 PC: 저장소 사본(설정 local.code·local.python; 설치본 안의 서버 사본은 학습 코드 자리 모양이 달라 쓰지 않음)
                    code = str(loc.get("code") or (REPO if os.path.isdir(os.path.join(REPO, "f1sim", "f1sim", "learn")) else ""))
                    py = str(loc.get("python") or os.path.join(code or REPO, ".venv", "bin", "python"))
                    env_sh = ""
                    envs = int(spec.get("envs") or loc.get("envs") or 768)
                    scorer = str(loc.get("scorer") or "") if not spec.get("no_scorer") else ""
                    scorer_fb = ""
                if not code:
                    say("failed", note="설정에 코드 사본 자리(code)가 없음")
                    return
                q = str(spec.get("question") or "").strip()
                env = {"NAME": name, "RECIPE": str(spec.get("recipe") or ""), "WORLD": world, "CODE": code, "RUNS": runs,
                       "GPU": str(where.get("gpu", "")), "ENVS": str(envs), "PY": py, "ENV_SH": env_sh,
                       "QUESTION": q if q.startswith("질문") else "질문: " + q,
                       "ARGS": " ".join(str(self.cfg.get("standard_args", "")).split()),
                       "UPDATES": str(int(spec.get("updates") or 1000)), "SAVE_EVERY": str(int(spec.get("save_every") or 50)),
                       "SEED": str(int(spec.get("seed") or 1)), "SCORER": scorer, "SCORER_FALLBACK_GPU": scorer_fb}
                init = spec.get("init") or None
                if isinstance(init, dict) and init.get("path"):
                    env["INIT"] = str(init["path"])
                say("starting", note="인자 확인 · 띄우는 중")
                info = {}
                pid = TL.launch(rem, script, env, info)
                dropped = list(info.get("dropped") or [])
                say("starting", pid=pid, note="첫 update를 기다림" + (f" (구성이 정해서 뺀 인자: {' '.join(dropped)})" if dropped else ""),
                    dropped=dropped)
                t0 = time.time()
                while time.time() - t0 < TL.FIRST_UPDATE_S:
                    time.sleep(LAUNCH_POLL_S)
                    try:
                        st = TL.poll(rem, runs, name, pid)
                    except Exception as exc:              # 잠깐 끊김·읽기 오류: 학습은 그대로, 다음 확인에서 다시
                        say("starting", pid=pid, note=str(exc) or exc.__class__.__name__)
                        continue
                    if st["first"] is not None:
                        say("started", pid=pid, update=int(st["first"].get("update", 1)), note="첫 update")
                        return
                    if not st["alive"]:
                        say("failed", pid=pid, note="첫 update 전에 끝남", tail=st["tail"])
                        return
                    say("starting", pid=pid, note="첫 update를 기다림", waited=int(time.time() - t0), tail=st["tail"][-1:])
                say("failed", pid=pid, note=f"{TL.FIRST_UPDATE_S // 60}분 안에 첫 update 없음")
            except TL.Unreachable as exc:
                say("failed", note=str(exc), at=exc.at)
            except Exception as exc:
                say("failed", note=str(exc) or exc.__class__.__name__)
        th = threading.Thread(target=run, daemon=True)
        L["thread"] = th
        self.launches.append(L)
        th.start()

    # -------------------------------------------------------------- 주기
    def tick(self) -> None:
        w = self.watch
        if w is not None:
            if time.time() - w.alive_at > 8.0:                # 앱이 더 보지 않음
                w.close()
                self.watch = None
            else:
                if w.hub is not None:
                    pass                                  # 허브: 뒤 스레드가 읽음
                elif w.rem is None:
                    w.poll_local()
                else:
                    w.poll_remote()
                f = w.next_frame()
                if f is not None:
                    try:
                        self.srv.send(P.msg("train_fleet", **fleet_message(self.srv.lib, w, f)), w.cid)
                    except Exception as exc:
                        print(f"[training] 학습 차 묶음을 보내지 못함: {exc}", flush=True)
        self._download_progress()
        for L in list(self.launches):                  # (12-01) 띄우기 진행(뒤 스레드가 쌓은 알림)을 앱에
            while L["events"]:
                ev = L["events"].pop(0)
                try:
                    self.srv.send(P.msg("train_launch", **ev), L["cid"])
                except Exception as exc:
                    print(f"[training] 띄우기 알림을 보내지 못함: {exc}", flush=True)
                if ev.get("state") == "started":
                    self.refresh_remote(L["cid"], force=True)
            if not L["thread"].is_alive() and not L["events"]:
                self.launches.remove(L)
        done = [j for j in self.jobs if not j["thread"].is_alive()]
        if not done:
            return
        self.jobs = [j for j in self.jobs if j["thread"].is_alive()]
        srv = self.srv
        for j in done:
            try:
                if j["kind"] == "list" and j["source"] == "hub" and self.hub is not None:
                    self._list_done(j["source"], j["err"])
                    hs = self.hub_state
                    if j["err"] is None:
                        hs.update(reachable=True, error="", read_at=time.time(), sources=list(j["out"].get("sources") or []),
                                  hub=j["out"].get("hub"))
                        self._cache_write("hub", {"sources": hs["sources"], "hub": hs["hub"], "read_at": hs["read_at"]})
                    else:
                        hs.update(reachable=False, error=j["err"])
                    srv.send(self.list_message(), j["cid"])
                elif j["kind"] == "list":
                    self._list_done(j["source"], j["err"])
                    st = self.remote_state.setdefault(j["source"], {"runs": [], "gpus": []})
                    if j["err"] is None:
                        st.update(reachable=True, read_at=time.time(), error="", runs=j["out"].get("runs", []),
                                  gpus=j["out"].get("gpus", []), rules_baselines=j["out"].get("rules_baselines", []))
                        self._cache_write(j["source"], {"runs": st["runs"], "gpus": st["gpus"], "read_at": st["read_at"],
                                                        "rules_baselines": st["rules_baselines"]})
                    else:
                        st.update(reachable=False, error=j["err"])
                    srv.send(self.list_message(), j["cid"])
                elif j["kind"] == "gpus":
                    o = j["out"] or {"wheres": [], "mem": [], "down": [{"source": "?", "at": str(j["err"])}]}
                    srv.send(P.msg("train_gpus", **o), j["cid"])
                elif j["kind"] == "trend":
                    if j["err"] is None:
                        o = j["out"] or {}
                        c = self.trends[(j["source"], j["name"])] = {"trend": o.get("trend"), "read_at": o.get("read_at"),
                                                                     "t": time.time()}
                        srv.send(P.msg("train_trend", source=j["source"], name=j["name"], trend=c["trend"],
                                       read_at=c["read_at"]), j["cid"])
                    else:                                  # 추이를 못 읽음: 목록의 닿음 표시는 목록 읽기가 정한다
                        print(f"[training] {j['source']} {j['name']} 추이를 읽지 못함: {j['err']}", flush=True)
                        # 앱의 그림 자리 기다림이 까닭 + 다시를 그리게(읽어 둔 그림은 그대로 둔다)
                        srv.send(P.msg("train_trend", source=j["source"], name=j["name"], error=str(j["err"])), j["cid"])
                elif j["kind"] == "run":
                    if j["err"] is None:
                        run = self._decorate([j["out"]], j["source"], full=True)[0]
                        self.remote_runs[(j["source"], j["name"])] = run
                        self._run_cache_write(j["source"], j["name"], j["out"])
                        srv.send(P.msg("train_run", source=j["source"], run=run, baselines=self.baselines(run)), j["cid"])
                    else:
                        if self._is_hub(j["source"]):
                            self.hub_state.update(reachable=False, error=j["err"])
                        else:
                            st = self.remote_state.setdefault(j["source"], {"runs": [], "gpus": []})
                            st.update(reachable=False, error=j["err"])
                        srv.send(P.msg("train_status", state="unreachable", source=j["source"], name=j["name"]), j["cid"])
                elif j["kind"] == "download":
                    sj = j.get("stage_job")
                    if j["err"] is None:
                        o = j["out"]
                        if sj is not None:
                            sj.step("register")
                        self._registered(j["cid"], register(srv.lib, o["run"], o["update"], o["path"], o["source"]))
                        if sj is not None:
                            sj.finish(ok=True)
                    else:
                        if sj is not None:
                            sj.finish(ok=False, error=j["err"])
                        srv.send(P.msg("train_status", state="download_failed", source=j["source"], name=j["name"],
                                       update=j["update"], error=j["err"]), j["cid"])
            except Exception as exc:
                if j.get("stage_job") is not None:
                    j["stage_job"].finish(ok=False, error=str(exc))
                srv.error(f"훈련 자료를 다루지 못했습니다: {exc}", j["cid"],
                          op={"list": "train_list", "trend": "train_trend", "run": "train_run",
                              "download": "train_register"}.get(j["kind"], ""))

    # -------------------------------------------------------------- (11-30) 단계 알림
    def _list_done(self, source: str, err: Optional[str]) -> None:
        """원격 하나를 다 읽음: 그 원격을 기다리던 '훈련 목록 읽기' 일에서 빼고, 기다릴 것이 없으면 일을 끝냄."""
        keep = []
        for job, srcs in self._list_stage:
            srcs.discard(source)
            if err is not None:
                job.__dict__.setdefault("_unreachable", []).append(source)
            if srcs:
                keep.append((job, srcs))
            else:
                bad = job.__dict__.get("_unreachable") or []
                job.finish(ok=True, **({"unreachable": bad} if bad else {}))
        self._list_stage = keep

    def _download_progress(self) -> None:
        """받는 중인 파일(.part)의 크기: 0.5 s마다 진행 메시지(크기를 알면 비율, 아니면 받은 MB만)."""
        now = time.time()
        for j in self.jobs:
            sj = j.get("stage_job")
            if j["kind"] != "download" or sj is None or now - float(j.get("shown") or 0.0) < 0.5:
                continue
            j["shown"] = now
            try:
                got = os.path.getsize(j["part"])
            except OSError:
                continue
            total = j.get("bytes")
            note = f"{got / 1e6:.1f} / {total / 1e6:.1f} MB" if total else f"{got / 1e6:.1f} MB"
            sj.progress(got / float(total) if total else None, note=note)
