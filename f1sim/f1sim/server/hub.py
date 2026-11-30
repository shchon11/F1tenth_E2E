"""훈련 허브: 학습 실행의 상태·결과를 한 주소에서 내보내는 작은 읽기 전용 HTTP 프로세스(12-01).

PC마다 ssh 경로(`~/.config/tenth/training.yaml`의 hops)로 ACE를 직접 읽던 것을 한 곳(허브를 띄운 PC)으로 모은다. 다른 PC의 앱은
`~/.config/tenth/config.yaml`의 `training_hub: http://<주소>:<포트>` 한 줄로 이 허브를 읽는다(`training.py`의 HubClient).

모으기(주기 `period_s`, 기본 30 s): 지금 서버가 하는 읽기 그대로(`train_scan.py`) --
  - 이 PC(허브 PC)의 실행 폴더(training.yaml local): 실행 요약·GPU·규칙 시험 기준선, 바뀐 실행의 자세히
  - 원격(training.yaml remote 목록: ACE, NEO ..., ssh 경유): 같은 것을 ssh 한 번(list) + 바뀐 실행만 한 번에(details, 한 번에
    12개까지). 서버마다 따로(동시에) 읽어 한 서버가 닿지 않아도 다른 서버는 제때 읽힌다
  실행은 실행 폴더를 훑어 스스로 찾는다(설정에 이름 없음). 새 채점(scores.tsv)·규칙 시험(rules.tsv, rq_*)·재접촉(.rehit)·
  덧붙임(scores_extra.tsv) 파일은 다음 주기에 요약이 바뀌어 같이 읽힌다. 모은 것은 디스크(<자료>/hub/)에 두고, 다시 띄우면 그것부터 보낸다.

내보내기(GET만, 바꾸는 요청 없음 -- 멈추기·띄우기는 받지 않는다). 응답마다 hub = {name, period_s, collected_at, started_at}:
  GET /v1/sources                              -> {hub, sources: [{id, name, kind, reachable, read_at, error, gpus,
                                                   rules_baselines, runs: [목록 값만(training.LIST_KEYS)]}]}
  GET /v1/run?source=&name=                    -> {hub, source, run: 자세히(그래프·채점 표 전체·체크포인트 파일·구성·자리·질문)}
  GET /v1/trend?source=&name=                  -> {hub, source, name, read_at, trend: 추이 열만(train_scan.TREND_KEYS,
                                                   업데이트마다; 자세히를 아직 못 읽었으면 null)} 훈련 목록의 추이 그래프
  GET /v1/fleet?source=&name=&rep=&rep_t=&after= -> {hub, now, head, rep, frames: [{n, t, b: base64(live_fleet.bin)}]} 학습 차
                                                   장면. 부른 동안만 학습에 보는 사람이 있다고 알린다(live_fleet.want, 15 s 안
                                                   부르면 끝). rep = 계획을 내보낼 차 하나(학습은 바꾸지 않음): 여러 PC가 같은
                                                   실행을 보면 가장 나중에 고른 것(rep_t = 고른 시각)이 이긴다 -- 매번 부를 때마다
                                                   서로 덮어쓰지 않게. rep_t가 없으면(예전 앱) 부를 때마다 그 값
  GET /v1/fleet/stream?source=&name=&rep=&rep_t= -> 같은 장면을 끊지 않고 흘려보냄(줄: H<json>, F<번호> <시각> <base64>,
                                                   K<허브 시각> 1 s마다). 폴링(0.25 s)의 몰림·늦음 없이 묶음이 오는 즉시
  GET /v1/checkpoint?source=&name=&update=     -> 체크포인트 파일(원격은 허브가 ssh로 받아 두며 흘려보냄; X-Size = 크기)
  GET /v1/app                                  -> {hub, app: 최신 설치본(id·commit·built·bytes·sha256·requires...)} 실행기
                                                   (tenth-launch)가 시작할 때 읽어 자기 VERSION과 다르면 받는다. 없으면 404
  GET /v1/app/bundle?sha=<sha256>              -> 그 설치본 묶음(tar.gz: app/ + data/ + MANIFEST.json). Range: bytes=N- 를
                                                   받아 이어받기(206). 배포는 packaging/tenth/publish.py가 <자료>/hub/app/에
  GET /v1/app/manifest?sha=<sha256>            -> 그 판의 파일 목록(publish.py manifest-*.json: 파일마다 sha256·크기·gz 크기)
  GET /v1/app/file?sha=<sha256>                -> 파일 하나의 gzip(내용 주소). Range 이어받기. 실행기가 바뀐 파일만 받는다(12-01)
  GET /v1/health                               -> {hub}
묶음 id: 허브 PC 자신의 실행 = 허브 이름(kind "host", 설정 name, 비우면 호스트 이름), 원격 = training.yaml의 원격 이름(kind "remote").

주소: Tailscale 주소에만 묶는다(100.64.0.0/10, fd7a:115c:a1e0::/48). 설정 `~/.config/tenth/hub.yaml`(설치가 `tailscale ip -4`로 씀):
  bind: <이 PC의 Tailscale 주소>   port: 47900   period_s: 30   name: ""
띄우기: systemd 사용자 서비스 tenth-hub.service(`packaging/tenth/install_hub.sh`), 손으로는
  python -m f1sim.server.hub [--config 파일] [--once]
"""
from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import ipaddress
import json
import os
import re
import shlex
import socket
import subprocess
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional

import yaml

from . import train_scan as TS
from . import training as TR
from .library import DATA_ROOT

SCHEMA = "tenth.hub/1"
CONFIG = os.path.join(TR.real_home(), ".config", "tenth", "hub.yaml")
DEFAULT_PORT = 47900
DEFAULT_PERIOD_S = 30.0
#: 원격 자세히를 한 번의 ssh로 읽는 실행 수
DETAIL_BATCH = 12
#: 학습 차 장면: 이만큼 아무도 부르지 않으면 그 실행의 보기를 끝냄 [s]
FLEET_IDLE_S = 15.0
FLEET_KEEP = 120
TAILSCALE_NETS = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))
NAME_RE = re.compile(r"^[0-9A-Za-z_.+-]{1,200}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
#: 받는 쪽으로 가는 TCP 조각의 최대 크기(TCP_MAXSEG, 듣는 소켓에 걸면 받아들인 연결이 물려받음). 2026-11-30 잰 것: 연구실 PC의
#: Tailscale 길은 WireGuard 터널(wg0, MTU 1280) 안을 지나는데 Tailscale 자신도 MTU 1280이라, 가득 찬 조각(1240 + Tailscale 머리
#: 60 = 1340 B)이 터널에 들어가지 않아 쪼개지고 버려진다: 기본값·1200은 2 MB에 17.4 s(0.12 MB/s, 5 MB 체크포인트 44 s), 1100은
#: 0.28 s(7.3 MB/s). 1180 이하면 들어감; 1100은 여유(IPv6 머리까지). 바로 닿는 길에서는 조각 수가 11 % 늘 뿐이다.
TCP_MSS = 1100


def is_tailscale(addr: str) -> bool:
    try:
        a = ipaddress.ip_address(str(addr).strip("[]"))
    except ValueError:
        return False
    return any(a in n for n in TAILSCALE_NETS)


def tailscale_ip() -> str:
    """이 PC의 Tailscale IPv4(없으면 빈 문자열)."""
    try:
        out = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True, timeout=5).stdout.split()
    except (OSError, subprocess.SubprocessError):
        out = []
    return next((x for x in out if is_tailscale(x)), "")


def load_hub_config(path: Optional[str] = None) -> dict:
    try:
        with open(path or CONFIG, encoding="utf-8") as f:
            c = yaml.safe_load(f) or {}
    except OSError:
        c = {}
    c = c if isinstance(c, dict) else {}
    return {"bind": str(c.get("bind") or "").strip(), "port": int(c.get("port") or DEFAULT_PORT),
            "period_s": float(c.get("period_s") or DEFAULT_PERIOD_S),
            "name": str(c.get("name") or "").strip() or socket.gethostname()}


def _safe(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", str(s))


#: 자세히의 꼴이 바뀌면 올림: 디스크에 남은 예전 자세히를 한 번 다시 읽는다(12-01 판 2: 진행 곡선에 깨끗한 랩 열)
DETAIL_VERSION = 2


def _sig(run: dict) -> str:
    """요약이 바뀌었나(바뀌면 자세히를 다시 읽음): 시각에 따라 바뀌는 남은 시간은 뺌. 자세히의 꼴(DETAIL_VERSION)도 넣는다."""
    d = {k: v for k, v in run.items() if k != "eta_s"}
    d["_detail_version"] = DETAIL_VERSION
    return hashlib.sha1(json.dumps(d, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


# ------------------------------------------------------------------ 학습 차 장면(보는 동안만)
class FleetTap:
    """한 실행의 live_fleet.bin을 받아 번호를 붙여 쌓아 둔다. 이 PC는 파일 직접, 원격은 ssh 고리(training.FLEET_REMOTE)."""

    def __init__(self, run_dir: str, rem: Optional[dict], rep: int = -1, rep_t: Optional[float] = None):
        self.dir, self.rem = run_dir, rem
        self.rep = int(rep)
        self.rep_t = float(rep_t) if rep_t is not None else 0.0      # 그 차를 고른 시각(보는 쪽 시계): 늦게 고른 것이 이김
        self.seen = time.time()
        self.head: Optional[dict] = None
        self.frames = collections.deque(maxlen=FLEET_KEEP)     # (n, t, bytes)
        self.n = 0
        self.closed = False
        self.proc = None
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)            # 새 묶음이 오면 스트림(/v1/fleet/stream)을 깨움
        threading.Thread(target=self._remote if rem is not None else self._local, daemon=True).start()

    def touch(self, rep: Optional[int], rep_t: Optional[float] = None) -> None:
        """보는 쪽이 불렀음(살려 둠) + 계획을 내보낼 차. rep_t(고른 시각)가 있으면 지금 것보다 나중에 고른 것만 받는다(여러 PC가
        같은 실행을 볼 때 부를 때마다 서로 덮어쓰지 않게). 학습에 닿는 것은 want 파일의 그 번호 하나뿐(내보내는 차만 바뀜)."""
        self.seen = time.time()
        if rep is None:
            return
        if rep_t is not None:
            if float(rep_t) < self.rep_t:
                return
            self.rep_t = float(rep_t)
        if int(rep) != self.rep:
            self.rep = int(rep)
            self._send_rep()

    def idle(self) -> bool:
        return self.closed or time.time() - self.seen > FLEET_IDLE_S

    def _add(self, buf: bytes) -> None:
        with self.cond:
            self.n += 1
            self.frames.append((self.n, time.time(), buf))
            self.cond.notify_all()

    def wait_new(self, after: int, timeout: float) -> None:
        """after 뒤의 묶음이 오거나 timeout이 지날 때까지 기다림."""
        with self.cond:
            if self.n <= after:
                self.cond.wait(timeout)

    def since(self, after: int) -> List[tuple]:
        with self.lock:
            return [f for f in self.frames if f[0] > after]

    def _local(self) -> None:
        last, hm, tw = None, None, 0.0
        want = os.path.join(self.dir, "live_fleet.want")
        while not self.idle():
            now = time.time()
            if now - tw > 1.0:
                try:
                    with open(want, "w") as f:
                        json.dump({"rep": self.rep}, f)
                except OSError:
                    pass
                tw = now
            try:
                m = os.stat(os.path.join(self.dir, "live_fleet.json")).st_mtime
                if m != hm:
                    hm = m
                    self.head = json.load(open(os.path.join(self.dir, "live_fleet.json")))
                m = os.stat(os.path.join(self.dir, "live_fleet.bin")).st_mtime_ns
                if m != last:
                    last = m
                    self._add(open(os.path.join(self.dir, "live_fleet.bin"), "rb").read())
            except (OSError, ValueError):
                pass
            time.sleep(0.05)
        self.closed = True
        try:
            os.remove(want)
        except OSError:
            pass

    def _send_rep(self) -> None:
        p = self.proc
        if p is not None and p.stdin is not None:
            try:
                p.stdin.write(f"{self.rep}\n")
                p.stdin.flush()
            except (OSError, ValueError):
                pass

    def _remote(self) -> None:
        rem = self.rem
        pre = str(rem.get("prefix") or "").strip()
        core = " ".join([str(rem.get("python") or "python3"), "-u", "-c", shlex.quote(TR.FLEET_REMOTE),
                         shlex.quote(self.dir), str(self.rep), f"{TR.FLEET_IDLE_S:g}"])
        try:
            self.proc = subprocess.Popen(TR.remote_argv(rem, (pre + " ; " + core) if pre else core), stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
                                         env=TR.ssh_env())
        except OSError:
            self.closed = True
            return

        def reader():
            for ln in self.proc.stdout:
                if ln.startswith("H"):
                    try:
                        self.head = json.loads(ln[1:])
                    except ValueError:
                        pass
                elif ln.startswith("F"):
                    try:
                        self._add(base64.b64decode(ln[1:].strip()))
                    except ValueError:
                        pass
            self.closed = True
        threading.Thread(target=reader, daemon=True).start()
        tk = 0.0
        while not self.idle():
            if time.time() - tk > TR.FLEET_KEEPALIVE_S:
                tk = time.time()
                self._send_rep()
            time.sleep(0.2)
        self.closed = True
        try:
            self.proc.stdin.close()                       # 원격 고리가 want를 지우고 끝남
            self.proc.wait(timeout=3.0)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            try:
                self.proc.terminate()
            except OSError:
                pass


# ------------------------------------------------------------------ 모으기
class Hub:
    def __init__(self, cfg: Optional[dict] = None, hub_cfg: Optional[dict] = None, cache: Optional[str] = None,
                 scan_remote=None):
        self.cfg = cfg if cfg is not None else TR.load_config()
        hc = hub_cfg if hub_cfg is not None else load_hub_config()
        self.name = str(hc.get("name") or socket.gethostname())
        self.period_s = float(hc.get("period_s") or DEFAULT_PERIOD_S)
        self.cache = cache or os.path.join(DATA_ROOT, "hub")
        self.scan_remote = scan_remote or TR.run_scan_remote          # 시험에서 바꿈
        self.started_at = time.time()
        self.collected_at: Optional[float] = None
        self.lock = threading.Lock()
        self.sources: Dict[str, dict] = {}                # id -> {id, name, kind, reachable, read_at, error, gpus, rules_baselines, runs}
        self.details: Dict[tuple, dict] = {}              # (id, 실행) -> {sig, run, read_at}
        self.taps: Dict[tuple, FleetTap] = {}
        self.fetches: Dict[str, dict] = {}                # 받는 중인 원격 체크포인트: 경로 -> {thread, error}
        self._load()

    # -------------------------------------------------------------- 디스크
    def _src_path(self) -> str:
        return os.path.join(self.cache, "sources.json")

    def _run_path(self, sid: str, name: str) -> str:
        return os.path.join(self.cache, "runs", _safe(sid) + "__" + _safe(name) + ".json")

    def _write(self, path: str, d) -> None:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False)
            os.replace(path + ".tmp", path)
        except OSError as exc:
            print(f"[hub] 캐시를 쓰지 못함 {path}: {exc}", flush=True)

    def _load(self) -> None:
        try:
            d = json.load(open(self._src_path(), encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.collected_at = d.get("collected_at")
        for s in d.get("sources") or []:
            self.sources[s["id"]] = s
            for r in s.get("runs") or []:
                try:
                    self.details[(s["id"], r["name"])] = json.load(open(self._run_path(s["id"], r["name"]), encoding="utf-8"))
                except (OSError, ValueError, KeyError):
                    pass

    def meta(self) -> dict:
        return {"schema": SCHEMA, "name": self.name, "period_s": self.period_s, "collected_at": self.collected_at,
                "started_at": self.started_at}

    # -------------------------------------------------------------- 한 주기
    def collect_once(self) -> None:
        t0 = time.time()
        self._collect_host()
        # 원격(ACE, NEO ...)은 서버마다 따로 읽는다: 한 서버가 닿지 않아(ssh 제한 시간) 다른 서버가 늦지 않게(12-01)
        ths = [threading.Thread(target=self._collect_remote, args=(rem,), daemon=True) for rem in self.cfg.get("remote") or []]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        with self.lock:
            self.collected_at = time.time()
            snap = {"collected_at": self.collected_at, "sources": list(self.sources.values())}
        self._write(self._src_path(), snap)
        ok = ", ".join(f"{s['id']} {'닿음' if s.get('reachable') else '닿지 않음'} {len(s.get('runs') or [])}개"
                       for s in snap["sources"])
        print(f"[hub] 모음 {time.time() - t0:.1f} s: {ok}", flush=True)

    def _collect_host(self) -> None:
        runs, base = [], []
        for loc in self.cfg.get("local") or []:
            root = os.path.expanduser(str((loc or {}).get("path") or ""))
            if not root or not os.path.isdir(root):
                continue
            try:
                runs += TS.runs(root)
                base += TS.rules_baselines(root)
            except OSError as exc:
                print(f"[hub] 실행 폴더를 읽지 못함 {root}: {exc}", flush=True)
        sid = self.name
        for r in runs:
            key, sig = (sid, r["name"]), _sig(r)
            d = self.details.get(key)
            if d is None or d.get("sig") != sig:
                try:
                    det = TS.detail(r["root"], r["name"])
                except OSError:
                    continue
                d = {"sig": sig, "run": det, "read_at": time.time()}
                self.details[key] = d
                self._write(self._run_path(sid, r["name"]), d)
        self._set_source({"id": sid, "name": self.name, "kind": "host", "reachable": True, "read_at": time.time(),
                          "error": "", "gpus": TS.gpus(), "rules_baselines": base, "runs": TS.order(runs)})

    def _collect_remote(self, rem: dict) -> None:
        sid = str(rem["name"])
        prev = self.sources.get(sid) or {"id": sid, "name": sid, "kind": "remote", "runs": [], "gpus": [], "rules_baselines": [],
                                         "read_at": None}
        try:
            out = self.scan_remote(rem, ["list", rem["runs"]])
        except Exception as exc:                          # 닿지 않음: 읽어 둔 값 그대로 + 그 사실
            self._set_source(dict(prev, reachable=False, error=str(exc) or exc.__class__.__name__))
            return
        runs = TS.order(list(out.get("runs") or []))
        todo = []
        for r in runs:
            d = self.details.get((sid, r["name"]))
            if d is None or d.get("sig") != _sig(r):
                todo.append(r)
        for i in range(0, len(todo), DETAIL_BATCH):
            part = todo[i:i + DETAIL_BATCH]
            try:
                got = self.scan_remote(rem, ["details", rem["runs"]] + [r["name"] for r in part], timeout=90.0).get("runs") or {}
            except Exception as exc:
                print(f"[hub] {sid} 자세히를 읽지 못함: {exc}", flush=True)
                break
            for r in part:
                det = got.get(r["name"])
                if det is None:
                    continue
                d = {"sig": _sig(r), "run": det, "read_at": time.time()}
                self.details[(sid, r["name"])] = d
                self._write(self._run_path(sid, r["name"]), d)
        self._set_source({"id": sid, "name": sid, "kind": "remote", "reachable": True, "read_at": time.time(), "error": "",
                          "gpus": list(out.get("gpus") or []), "rules_baselines": list(out.get("rules_baselines") or []),
                          "runs": runs})

    def _set_source(self, s: dict) -> None:
        with self.lock:
            self.sources[s["id"]] = s

    def loop(self, stop: Optional[threading.Event] = None) -> None:
        stop = stop or threading.Event()
        while not stop.is_set():
            t0 = time.time()
            try:
                self.collect_once()
            except Exception as exc:                      # 한 주기가 실패해도 허브는 계속(다음 주기에 다시)
                print(f"[hub] 모으기 실패: {exc!r}", flush=True)
            for k, tap in list(self.taps.items()):
                if tap.idle():
                    self.taps.pop(k, None)
            stop.wait(max(1.0, self.period_s - (time.time() - t0)))

    # -------------------------------------------------------------- 읽기(요청)
    def sources_doc(self) -> dict:
        order = [str(r.get("name")) for r in self.cfg.get("remote") or []]
        with self.lock:
            src = [dict(s, runs=[TR.list_view(r) for r in s.get("runs") or []]) for s in self.sources.values()]
        # 허브 PC 묶음 먼저, 원격은 설정 차례(ACE, NEO ...): 서버마다 따로 읽어 들어온 차례가 바뀌어도 같은 차례로
        src.sort(key=lambda s: (s.get("kind") != "host", order.index(s["id"]) if s["id"] in order else len(order)))
        return {"hub": self.meta(), "sources": src}

    def _find(self, sid: str, name: str) -> tuple:
        """(묶음, 실행 요약). 모르는 묶음·실행이면 KeyError(파일 경로는 모은 실행에서만 나온다)."""
        s = self.sources.get(sid)
        if s is None or not NAME_RE.match(str(name)):
            raise KeyError(f"모르는 묶음 {sid!r}")
        r = next((x for x in s.get("runs") or [] if x.get("name") == name), None)
        if r is None:
            raise KeyError(f"{sid}에 실행 {name!r}이 없습니다")
        return s, r

    def run_doc(self, sid: str, name: str) -> dict:
        s, r = self._find(sid, name)
        d = self.details.get((sid, name))
        if d is None:                                     # 자세히를 아직 못 읽음: 요약만(그래프 없음)
            return {"hub": self.meta(), "source": sid, "run": r, "partial": True, "read_at": s.get("read_at")}
        return {"hub": self.meta(), "source": sid, "run": d["run"], "read_at": d.get("read_at")}

    def _rem(self, sid: str) -> Optional[dict]:
        return next((r for r in self.cfg.get("remote") or [] if str(r.get("name")) == sid), None)

    def trend_doc(self, sid: str, name: str) -> dict:
        """추이 열만(훈련 목록의 그래프): 모아 둔 자세히의 진행 곡선에서. 자세히를 아직 못 읽었으면 trend = None"""
        self._find(sid, name)
        d = self.details.get((sid, name))
        tr = TS.trend_of((d.get("run") or {}).get("series")) if d is not None else None
        return {"hub": self.meta(), "source": sid, "name": name, "read_at": (d or {}).get("read_at"), "trend": tr}

    def fleet_tap(self, sid: str, name: str, rep: Optional[int], rep_t: Optional[float] = None) -> FleetTap:
        """그 실행의 장면 받기(없거나 끝났으면 새로) + 보는 쪽이 불렀음(살려 둠·계획을 내보낼 차)."""
        s, r = self._find(sid, name)
        key = (sid, name)
        with self.lock:
            tap = self.taps.get(key)
            if tap is None or tap.closed:
                rem = self._rem(sid) if s.get("kind") == "remote" else None
                run_dir = (f"{rem['runs']}/{name}" if rem is not None else os.path.join(r["root"], name))
                tap = self.taps[key] = FleetTap(run_dir, rem, -1 if rep is None else rep, rep_t)
        tap.touch(rep, rep_t)
        return tap

    def fleet_doc(self, sid: str, name: str, rep: Optional[int], after: int, rep_t: Optional[float] = None) -> dict:
        tap = self.fleet_tap(sid, name, rep, rep_t)
        fr = tap.since(int(after))
        return {"hub": self.meta(), "now": time.time(), "head": tap.head, "rep": tap.rep,
                "frames": [{"n": n, "t": t, "b": base64.b64encode(b).decode()} for n, t, b in fr]}

    def checkpoint(self, sid: str, name: str, update: int) -> tuple:
        """(경로, 크기 또는 None, 받는 중이면 fetch 사전). 원격은 허브의 받아 두기 폴더로 받는다(한 파일에 한 번)."""
        s, r = self._find(sid, name)
        if int(update) not in [int(u) for u in r.get("checkpoints") or []]:
            raise KeyError(f"{name} u{update} 체크포인트가 없습니다")
        size = None
        d = self.details.get((sid, name))
        for c in ((d or {}).get("run") or {}).get("checkpoint_files") or []:
            if int(c.get("update", -1)) == int(update):
                size = c.get("bytes")
        if s.get("kind") != "remote":
            p = os.path.join(r["root"], name, f"plan_u{int(update)}.pt")
            return p, os.path.getsize(p), None
        rem = self._rem(sid)
        if rem is None:
            raise KeyError(f"원격 {sid}이 설정에 없습니다")
        dest = os.path.join(self.cache, "ckpt", _safe(sid), _safe(name), f"plan_u{int(update)}.pt")
        if os.path.isfile(dest):
            return dest, os.path.getsize(dest), None
        with self.lock:
            f = self.fetches.get(dest)
            if f is None or (not f["thread"].is_alive() and f.get("error")):
                f = {"error": None, "part": dest + ".part"}

                def run(f=f):
                    try:
                        TR.fetch_remote_file(rem, f"{rem['runs']}/{name}/plan_u{int(update)}.pt", dest)
                    except Exception as exc:
                        f["error"] = str(exc) or exc.__class__.__name__
                f["thread"] = threading.Thread(target=run, daemon=True)
                self.fetches[dest] = f
                f["thread"].start()
        return dest, size, f

    # -------------------------------------------------------------- 설치본 배포(실행기 자동 갱신)
    def app_dir(self) -> str:
        """배포 폴더(<자료>/hub/app): publish.py가 bundle-<sha 앞 16자>.tar.gz와 latest.json을 둔다."""
        return os.path.join(self.cache, "app")

    def app_doc(self) -> dict:
        try:
            with open(os.path.join(self.app_dir(), "latest.json"), encoding="utf-8") as f:
                app = json.load(f)
        except (OSError, ValueError):
            raise KeyError("배포된 설치본이 없습니다")
        return {"hub": self.meta(), "app": app}

    def app_manifest(self, sha: str) -> str:
        """판의 파일 목록(manifest-<sha 앞 16자>.json). 최신·바로 앞 판만 있다."""
        if not SHA_RE.match(str(sha)):
            raise KeyError("목록 sha256이 아닙니다")
        p = os.path.join(self.app_dir(), f"manifest-{sha[:16]}.json")
        if not os.path.isfile(p):
            raise KeyError("그 판의 목록이 없습니다")
        return p

    def app_file(self, sha: str) -> str:
        """파일 하나의 gzip(files/<sha 앞 2자>/<sha>.gz)."""
        if not SHA_RE.match(str(sha)):
            raise KeyError("파일 sha256이 아닙니다")
        p = os.path.join(self.app_dir(), "files", sha[:2], sha + ".gz")
        if not os.path.isfile(p):
            raise KeyError("그 파일이 없습니다")
        return p

    def app_bundle(self, sha: str) -> str:
        """sha256(64자)의 묶음 파일 경로. 최신 것과 바로 앞 것(받는 도중 새로 배포된 경우)이 남아 있다."""
        if not SHA_RE.match(str(sha)):
            raise KeyError("묶음 sha256이 아닙니다")
        p = os.path.join(self.app_dir(), f"bundle-{sha[:16]}.tar.gz")
        if not os.path.isfile(p):
            raise KeyError("그 묶음이 없습니다(새 판이 배포됨)")
        return p


# ------------------------------------------------------------------ HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "tenth-hub/1"
    hub: Hub = None

    def log_message(self, fmt, *args):                    # 요청마다 줄을 남기지 않음(학습 차 장면은 1 s에 몇 번)
        pass

    def _json(self, code: int, d: dict) -> None:
        b = json.dumps(d, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _refuse(self) -> None:
        self._json(405, {"hub": self.hub.meta(), "error": "허브는 읽기만 합니다(멈추기·띄우기는 받지 않음)"})

    do_POST = do_PUT = do_DELETE = do_PATCH = _refuse

    def do_GET(self) -> None:
        u = urllib.parse.urlparse(self.path)
        q = {k: v[-1] for k, v in urllib.parse.parse_qs(u.query).items()}
        h = self.hub
        try:
            if u.path == "/v1/health":
                self._json(200, {"hub": h.meta()})
            elif u.path == "/v1/sources":
                self._json(200, h.sources_doc())
            elif u.path == "/v1/run":
                self._json(200, h.run_doc(q.get("source", ""), q.get("name", "")))
            elif u.path == "/v1/trend":
                self._json(200, h.trend_doc(q.get("source", ""), q.get("name", "")))
            elif u.path == "/v1/fleet":
                rep = int(q["rep"]) if q.get("rep") not in (None, "") else None
                rep_t = float(q["rep_t"]) if q.get("rep_t") not in (None, "") else None
                self._json(200, h.fleet_doc(q.get("source", ""), q.get("name", ""), rep, int(q.get("after") or 0), rep_t))
            elif u.path == "/v1/fleet/stream":
                rep = int(q["rep"]) if q.get("rep") not in (None, "") else None
                rep_t = float(q["rep_t"]) if q.get("rep_t") not in (None, "") else None
                self._fleet_stream(q.get("source", ""), q.get("name", ""), rep, rep_t)
            elif u.path == "/v1/checkpoint":
                self._checkpoint(q.get("source", ""), q.get("name", ""), int(q.get("update") or -1))
            elif u.path == "/v1/app":
                self._json(200, h.app_doc())
            elif u.path == "/v1/app/bundle":
                self._bundle(h.app_bundle(q.get("sha", "")))
            elif u.path == "/v1/app/manifest":
                self._bundle(h.app_manifest(q.get("sha", "")))
            elif u.path == "/v1/app/file":
                self._bundle(h.app_file(q.get("sha", "")))
            else:
                self._json(404, {"hub": h.meta(), "error": f"모르는 주소 {u.path}"})
        except KeyError as exc:
            self._json(404, {"hub": h.meta(), "error": str(exc.args[0] if exc.args else exc)})
        except (ValueError, OSError) as exc:
            try:
                self._json(400, {"hub": h.meta(), "error": str(exc)})
            except OSError:
                pass

    def _fleet_stream(self, sid: str, name: str, rep: Optional[int], rep_t: Optional[float]) -> None:
        """학습 차 장면을 끊지 않고 흘려보냄(묶음이 허브에 오는 즉시). 한 줄씩(본문 길이 없음, 받는 쪽이 끊으면 끝):
          H<json>                 live_fleet.json(처음 + 바뀔 때)
          F<번호> <허브가 받은 시각> <base64(live_fleet.bin)>
          K<허브 시각>            1 s마다(살아 있음 + 시계 맞추기)
        처음에는 가장 최근 묶음 하나부터. 계획을 내보낼 차를 바꾸려면 /v1/fleet?rep=&rep_t= 를 한 번 부른다(스트림은 그대로)."""
        tap = self.hub.fleet_tap(sid, name, rep, rep_t)
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.close_connection = True
        after = max(0, tap.n - 1)
        head, t_k = None, 0.0
        try:
            while True:
                if tap.closed:                              # 원격 고리가 끝남: 새로 받기(보는 쪽은 그대로)
                    tap = self.hub.fleet_tap(sid, name, None)
                    after = 0
                tap.touch(None)
                out = []
                if tap.head is not None and tap.head is not head:
                    head = tap.head
                    out.append("H" + json.dumps(head, ensure_ascii=False) + "\n")
                for n, t, b in tap.since(after):
                    after = n
                    out.append(f"F{n} {t:.3f} {base64.b64encode(b).decode()}\n")
                now = time.time()
                if now - t_k >= 1.0:
                    t_k = now
                    out.append(f"K{now:.3f}\n")
                if out:
                    self.wfile.write("".join(out).encode("utf-8"))
                    self.wfile.flush()
                tap.wait_new(after, 1.0)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return                                          # 보는 쪽이 끊음

    def _bundle(self, path: str) -> None:
        """설치본 묶음: 통째로(200) 또는 Range: bytes=N- 부터(206, 이어받기). 커널이 파일에서 바로 보냄(sendfile)."""
        size = os.path.getsize(path)
        start = 0
        m = re.match(r"^bytes=(\d+)-$", str(self.headers.get("Range") or "").strip())
        if m:
            start = int(m.group(1))
            if start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(206 if start else 200)
        self.send_header("Content-Type", "application/gzip")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size - start))
        if start:
            self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
            try:
                self.connection.sendfile(f, start)
            except (BrokenPipeError, ConnectionResetError):
                pass                                       # 받는 쪽이 끊음(다음에 이어받음)

    def _checkpoint(self, sid: str, name: str, update: int) -> None:
        path, size, fetch = self.hub.checkpoint(sid, name, update)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        if size is not None:
            self.send_header("Content-Length", str(int(size)))
            self.send_header("X-Size", str(int(size)))
        self.end_headers()
        sent = 0
        if fetch is None:                                  # 다 있는 파일
            with open(path, "rb") as f:
                for blk in iter(lambda: f.read(1 << 20), b""):
                    self.wfile.write(blk)
            return
        # 허브가 원격에서 받는 중: 받은 만큼 흘려보냄(.part가 자라는 동안), 다 받으면 나머지
        t_quiet = time.time()
        while True:
            src = path if os.path.isfile(path) else fetch["part"]
            try:
                with open(src, "rb") as f:
                    f.seek(sent)
                    blk = f.read(1 << 20)
            except OSError:
                blk = b""
            if blk:
                self.wfile.write(blk)
                sent += len(blk)
                t_quiet = time.time()
                continue
            if os.path.isfile(path) and sent >= os.path.getsize(path):
                return
            if not fetch["thread"].is_alive() and not os.path.isfile(path):
                return                                     # 받기 실패: 짧게 끊음(받는 쪽이 크기로 알아챔)
            if time.time() - t_quiet > 120.0:
                return
            time.sleep(0.1)


def serve(hub: Hub, bind: str, port: int, check_bind: bool = True) -> ThreadingHTTPServer:
    if check_bind and not is_tailscale(bind):
        raise SystemExit(f"허브는 Tailscale 주소에만 묶습니다: bind {bind!r} ({CONFIG}의 bind를 tailscale ip -4 값으로)")
    h = type("HubHandler", (Handler,), {"hub": hub})

    def server_bind(self):
        try:                                               # 받아들인 연결이 물려받는 조각 크기(TCP_MSS의 까닭)
            self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG, TCP_MSS)
        except (OSError, AttributeError):
            pass
        ThreadingHTTPServer.server_bind(self)
    attrs = {"server_bind": server_bind}
    if ":" in bind:
        attrs["address_family"] = socket.AF_INET6
    cls = type("HubServer", (ThreadingHTTPServer,), attrs)
    srv = cls((bind, int(port)), h)
    srv.daemon_threads = True
    return srv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m f1sim.server.hub", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--once", action="store_true", help="한 번 모으고 끝냄(내보내지 않음)")
    a = ap.parse_args(argv)
    hc = load_hub_config(a.config)
    hub = Hub(hub_cfg=hc)
    if a.once:
        hub.collect_once()
        print(json.dumps(hub.meta(), ensure_ascii=False))
        return 0
    bind = hc["bind"] or tailscale_ip()
    srv = serve(hub, bind, hc["port"])
    print(f"TENTH_HUB_READY http://{bind}:{hc['port']} 이름 {hub.name} 주기 {hub.period_s:g} s "
          f"원격 {', '.join(str(r['name']) for r in hub.cfg.get('remote') or []) or '없음'}", flush=True)
    threading.Thread(target=hub.loop, daemon=True).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
