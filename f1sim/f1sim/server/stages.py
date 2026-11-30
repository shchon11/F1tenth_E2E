"""준비 단계 알림(11-30, sim-stage): 서버가 시간이 걸리는 일을 하는 동안 앱에 단계마다 시작·끝, 알 수 있으면 진행 비율을 알린다.
메시지는 하나(`stage`, 형식은 protocol.py "준비 단계"). 앱의 준비 표시(설계 docs/pm/sim-design-2026-11-30/SPEC.md §1)가 읽는다.

일(job)과 단계(code -> 이름은 STAGES, 줄(대상)은 ROWS)
  session    세션 준비   release spec course boxes car import driver_file sim_map raceline sim warmup drivers compile graph
                         boxes_place car_apply lut drivers geometry restart send (실제로 하는 차례 그대로; 없는 일은 건너뜀)
  start      출발        first_step(출발 뒤 첫 제어 주기)
  train_list 훈련 목록 불러오기  local(이 PC 학습 폴더) remote(원격, ssh)
  download   체크포인트 내려받기  fetch(받기: 크기를 알면 받은 바이트 비율) register(드라이버 등록)
  course_gen 코스 자동 생성  generate(무작위 트랙 찾기: 시도 비율) turn_check(차가 돌 수 있는지) check(호스 검사)
  replay     리플레이 불러오기  read(기록 불러오기) send(전송)

쓰는 법
  job = hub.begin("session", key=...)     # 일 시작: {code: job, stage: "세션 준비", state: start, expect: 지난번 단계 표,
                                          #          values: 줄 -> 값(아직 단계가 오지 않은 줄도 처음부터 이름을 보이게)}
  with job.active():                      # 이 스레드에서 아래가 부르는 step / progress / value가 이 일로 감
      step("course")                      # 앞 단계를 끝내고 "코스 맵 불러오기" 시작(지난번 시간 last_dt를 함께)
      progress(0.5)                       # 지금 단계 진행 비율(0..1)
  job.finish()                            # 마지막 단계 끝 + 일 끝(단계마다 걸린 시간 timing) + 이 조합의 시간을 저장

- 한 일의 단계는 차례로 하나씩: 새 단계가 시작되면 앞 단계가 끝난다. 지금 단계와 같은 코드를 다시 부르면 이어지는 것(새 단계 아님).
- 일 밖에서 부른 step / progress / value는 아무것도 하지 않는다: 같은 함수(코스 읽기 등)가 미리 보기에서도 불린다.
- 앱에 보내는 것은 서버 고리(주 스레드)만 한다. 뒤 스레드의 알림은 줄에 쌓였다가 `flush()`(서버 tick)가 보낸다.
- 지난번 시간: 일의 열쇠(key, 같은 조합)마다 마지막으로 성공한 일의 단계 시간을 `<DATA>/cache/stage_times.json`에 둔다.
  일 시작에 expect(지난번 단계 표), 단계 시작마다 last_dt. 기록이 없으면 비움(앱은 지어낸 진행률을 그리지 않는다).
- 일이 끝나면 서버 로그에 `TENTH_STAGE_TIMING {json}` 한 줄. 최근 일들은 `hub.history`에.
"""
from __future__ import annotations

import collections
import contextlib
import json
import os
import threading
import time
from typing import Callable, Deque, Dict, List, Optional

#: 일 이름(앱에 보이는 이름). 앱 문구 표(docs/pm/sim-copy-2026-11-30/COPY.md)의 준비·로딩·실패 줄과 1:1
JOBS = {"session": "세션 준비", "start": "출발", "train_list": "훈련 목록 불러오기", "download": "체크포인트 내려받기",
        "course_gen": "코스 자동 생성", "replay": "리플레이 불러오기"}

#: 단계 코드 -> 이름(하는 일 그대로, 짧게)
STAGES = {
    # 세션 준비(server.py / quali.py / race.py / engine.py, 실행기 viewer/sim_worker.build_session의 단계)
    "release": "이전 세션 정리",
    "spec": "구성 확인",                  # 코스·드라이버·차·규칙 자료 맞추기, 차-드라이버 호환
    "course": "코스 맵 불러오기",           # 지도 파일 -> 매끄러운 벽 격자(처음 한 번, 다음부터 메모리)
    "boxes": "장애물 배치",               # 배치 고르기(사람 배치 | 무작위 #), 출발선, 배치 검사
    "car": "차 데이터 불러오기",           # 차고의 차 -> 시뮬 설정 값
    "import": "시뮬 코드 불러오기",        # 서버를 띄운 뒤 첫 세션만(미리 준비가 끝났으면 거의 0)
    "preload_wait": "사전 준비 완료 대기",    # 서버가 띄우자마자 시작한 미리 준비(코드·CUDA·물리 커널)가 아직이면 끝나기를 기다림
    "driver_file": "드라이버 파일 불러오기",
    "sim_map": "시뮬 맵 준비",             # 실행기가 지도를 가져옴(코스 지도 읽기에서 읽은 것을 그대로)
    "raceline": "레이싱 라인 불러오기",
    "sim": "시뮬레이터 만들기",            # 물리·LiDAR·조향표·상자 자리, 첫 리셋(프로세스에서 처음이면 물리 커널 컴파일 포함)
    "warmup": "시뮬 예열",                 # IMU 단계마다 버리는 주기 한 번(상태는 되돌림)
    "drivers": "드라이버 불러오기",        # 정책 실행기(본선: 행마다 자기 저장 파일의 실행기)
    "compile": "드라이버 컴파일",
    "graph": "CUDA 그래프 캡처",           # 인자 기록 -> 물리(IMU 단계마다) -> 계획 솔버 -> 상자 접촉 -> 상자 LiDAR
    "controller": "제어기 설치",
    "ros2": "ROS2 연결",
    "boxes_place": "장애물 놓기",          # 사람이 놓은 상자를 시뮬의 상자 자리에 정확한 크기로
    "car_apply": "차 설정 적용",           # 시뮬이 가진 값 확인, 스캔 모형·관측 지연
    "lut": "상대 차 조향표 만들기",
    "geometry": "코스 형상 만들기",        # 화면용 관·벽·바닥 + 계시선
    "restart": "출발 위치로 이동",         # 리셋, 계시·채점 준비
    "send": "전송",
    # 출발
    "first_step": "첫 제어 주기",
    # 훈련 목록
    "local": "이 PC 학습 폴더 불러오기",
    "remote": "원격 학습 불러오기",
    # 체크포인트 내려받기
    "fetch": "체크포인트 받기",
    "register": "드라이버 등록",
    # 코스 자동 생성
    "generate": "무작위 트랙 찾기",
    "turn_check": "회전 가능 여부 확인",
    "check": "호스 검사",
    # 다시 보기
    "read": "기록 불러오기",
}

#: 단계 코드 -> 그 단계가 만드는 대상(준비 화면의 줄 이름). 없는 코드는 줄 없음(앞 줄이 이어짐)
ROWS = {
    "course": "코스", "sim_map": "코스", "raceline": "코스", "geometry": "코스",
    "boxes": "장애물", "boxes_place": "장애물",
    "car": "차", "car_apply": "차",
    "import": "시뮬", "preload_wait": "시뮬", "sim": "시뮬", "warmup": "시뮬", "graph": "시뮬", "controller": "시뮬",
    "ros2": "시뮬", "restart": "시뮬",
    "driver_file": "드라이버", "drivers": "드라이버", "compile": "드라이버",
    "lut": "상대",
    "first_step": "시뮬",
    "local": "이 PC", "remote": "원격",
    "fetch": "파일", "register": "드라이버",
    "generate": "코스", "turn_check": "코스", "check": "코스",
    "read": "기록",
}

#: 실행기(viewer/sim_worker)·세션 클래스가 부르는 옛 단계 이름(name, note) -> 코드. 표에 없는 이름 = 새 단계 아님(앞 단계가 이어짐)
LEGACY = {
    # quali.py / race.py
    "layout": "course",        # 그 뒤 첫 일이 코스 지도 읽기(Courses.track) -> 상자 배치는 resolve_boxes가 따로 알림
    "engine": "import",
    "lut": "lut",
    "drivers": "drivers",
    # 실행기
    "checkpoint": "driver_file",
    "map": "sim_map",
    "raceline": "raceline",
    "env": "sim",
    "warmup": "warmup",
    "controller": "controller",
    "ros2": "ros2",
}
#: 그래프 캡처의 부분(실행기가 note로 알림) -> 진행 비율. 상대차 teacher는 상대가 있을 때만
GRAPH_PARTS = ("인자 기록", "물리", "plan 솔버", "프롭 접촉", "프롭 LiDAR 병합", "상대차 teacher")

_tls = threading.local()


def current() -> Optional["Job"]:
    return getattr(_tls, "job", None)


def step(code: str, note: str = "", ratio: Optional[float] = None) -> None:
    """이 스레드의 일에 새 단계(일이 없으면 아무것도 안 함)."""
    j = current()
    if j is not None:
        j.step(code, note=note, ratio=ratio)


def progress(ratio: Optional[float], note: str = "") -> None:
    j = current()
    if j is not None:
        j.progress(ratio, note=note)


def value(row: str, text: str) -> None:
    """줄(대상)의 값(이름)을 알게 됐을 때: 그 줄의 다음 메시지부터 value로(지금 단계가 그 줄이면 곧바로 진행 메시지 하나)."""
    j = current()
    if j is not None:
        j.set_value(row, text)


def legacy(name: str, note: str = "") -> None:
    """옛 단계 알림(name, note)을 이 스레드의 일로: 표(LEGACY)에 있는 이름만, 그래프 캡처는 부분마다 진행 비율."""
    j = current()
    if j is None:
        return
    if name == "geometry":
        # 세션 클래스의 "코스 그리기"만 단계. 실행기의 geometry(옛 콘솔 메시)는 서버가 빈 것으로 바꿔 끼워 하는 일이 없다
        if note == "코스 그리기":
            j.step("geometry")
        return
    if name == "raceline" and j.cur is not None and j.cur["code"] == "raceline":
        j.progress(None, note=note)            # 최소 시간 풀이 진행 글(캐시가 없을 때만)
        return
    if name == "graph":
        part = next((i for i, p in enumerate(GRAPH_PARTS) if note == p), None)
        if j.cur is None or j.cur["code"] != "graph":
            j.step("graph", note=note, ratio=0.0)
        elif part is not None:
            j.progress(part / (len(GRAPH_PARTS) - 1), note=note)
        else:
            j.progress(None, note=note)
        return
    if name == "compile":                     # "3/8"
        try:
            a, b = note.split("/")
            r = (int(a) - 1) / max(1, int(b))
        except ValueError:
            r = None
        if j.cur is not None and j.cur["code"] == "compile":
            j.progress(r, note=note)
        else:
            j.step("compile", note=note, ratio=r)
        return
    code = LEGACY.get(name)
    if code is None:
        return
    j.step(code, note=note if code not in ("import", "course") else "")


class Job:
    """일 하나: 단계를 차례로, 끝나면 단계마다 걸린 시간 표."""

    def __init__(self, hub: "Hub", job: str, cid=None, title: str = "", gen: Optional[int] = None, note: str = "",
                 key: str = "", values: Optional[Dict[str, str]] = None):
        self.hub = hub
        self.job = job
        self.id = hub._next_id()
        self.cid = cid
        self.gen = gen
        self.key = key or job
        self.title = title or JOBS.get(job, job)
        self.values: Dict[str, str] = {k: str(v) for k, v in (values or {}).items() if v not in (None, "")}
        self.t0 = time.perf_counter()
        self.cur: Optional[dict] = None
        self.rows: List[dict] = []
        self.done = False
        self.ok: Optional[bool] = None
        prev = hub.expected(self.key)
        # 지난번 표의 이름·줄은 지금 표로(이름을 바꾼 뒤에도 옛 이름 줄이 생기지 않게)
        self.expect: List[dict] = [dict(r, stage=STAGES.get(r.get("code"), r.get("stage", "")), row=ROWS.get(r.get("code"), ""))
                                   for r in ((prev or {}).get("stages") or [])]
        self._last = {}
        for r in self.expect:
            self._last[r["code"]] = round(self._last.get(r["code"], 0.0) + float(r["dt"]), 3)
        self._emit("job", self.title, "start", note=note, expect=self.expect, values=dict(self.values),
                   **({"expect_total": prev.get("total_s")} if prev else {}))

    def t(self) -> float:
        return time.perf_counter() - self.t0

    def _emit(self, code: str, stage: str, state: str, ratio: Optional[float] = None, note: str = "", **extra) -> None:
        m = {"job": self.job, "id": self.id, "code": code, "stage": stage, "state": state, "t": round(self.t(), 3)}
        row = ROWS.get(code, "") if code != "job" else ""
        if row:
            m["row"] = row
            if row in self.values:
                m["value"] = self.values[row]
        if ratio is not None:
            m["ratio"] = round(min(1.0, max(0.0, float(ratio))), 4)
        if note:
            m["note"] = str(note)
        if self.gen is not None:
            m["gen"] = int(self.gen)
        m.update(extra)
        self.hub._out(m, self.cid)

    def step(self, code: str, note: str = "", ratio: Optional[float] = None) -> None:
        if self.done:
            return
        if self.cur is not None and self.cur["code"] == code:
            if ratio is not None or note:
                self.progress(ratio, note=note)
            return
        self._end_cur()
        self.cur = {"code": code, "stage": STAGES.get(code, code), "t0": time.perf_counter()}
        extra = {"last_dt": self._last[code]} if code in self._last else {}
        self._emit(code, self.cur["stage"], "start", ratio=ratio, note=note, **extra)

    def progress(self, ratio: Optional[float], note: str = "") -> None:
        if self.done or self.cur is None:
            return
        self._emit(self.cur["code"], self.cur["stage"], "progress", ratio=ratio, note=note)

    def set_value(self, row: str, text: str) -> None:
        if not text or self.values.get(row) == text:
            return
        self.values[row] = str(text)
        if self.cur is not None and ROWS.get(self.cur["code"]) == row:
            self.progress(None)

    def _end_cur(self, ratio: Optional[float] = None) -> None:
        c = self.cur
        if c is None:
            return
        dt = time.perf_counter() - c["t0"]
        self.rows.append({"code": c["code"], "stage": c["stage"], "row": ROWS.get(c["code"], ""), "dt": round(dt, 3)})
        self._emit(c["code"], c["stage"], "end", ratio=ratio, dt=round(dt, 3))
        self.cur = None

    def timing(self) -> List[dict]:
        """단계마다 걸린 시간, 일어난 차례대로(같은 코드가 떨어져 두 번 나오면 두 줄)."""
        return [dict(r) for r in self.rows]

    def finish(self, ok: bool = True, error: str = "", **extra) -> List[dict]:
        """일을 끝낸다. 실패면 지금 단계는 end 없이 일의 end에 failed{code, stage, row}로."""
        if self.done:
            return self.timing()
        failed = None
        if ok:
            self._end_cur(ratio=1.0)
        elif self.cur is not None:
            failed = {"code": self.cur["code"], "stage": self.cur["stage"], "row": ROWS.get(self.cur["code"], ""),
                      "dt": round(time.perf_counter() - self.cur["t0"], 3)}
            self.cur = None
        self.done = True
        self.ok = bool(ok)
        tm = self.timing()
        total = round(self.t(), 3)
        out = dict(ok=bool(ok), dt=total, timing=tm)
        if error:
            out["error"] = str(error)
        if failed:
            out["failed"] = failed
        out.update(extra)
        self._emit("job", self.title, "end", **out)
        rec = {"job": self.job, "id": self.id, "key": self.key, "title": self.title, "ok": bool(ok), "total_s": total,
               "stages": tm, "t": round(time.time(), 1)}
        if failed:
            rec["failed"] = failed
        rec.update({k: v for k, v in extra.items() if isinstance(v, (str, int, float, bool))})
        self.hub.history.append(rec)
        if ok:
            self.hub.remember(self.key, rec)
        print("TENTH_STAGE_TIMING " + json.dumps(rec, ensure_ascii=False), flush=True)
        return tm

    @contextlib.contextmanager
    def active(self):
        """이 블록 동안 이 스레드의 step / progress / value / legacy가 이 일로 간다. 예외면 일을 실패로 끝내고 다시 던진다."""
        prev = getattr(_tls, "job", None)
        _tls.job = self
        try:
            yield self
        except BaseException as exc:
            self.finish(ok=False, error=str(exc) or type(exc).__name__)
            raise
        finally:
            _tls.job = prev


class Hub:
    """일 번호를 매기고 메시지를 앱에 보낸다. 주 스레드(서버 고리)에서 난 알림은 곧바로, 뒤 스레드의 알림은 줄에 쌓았다가 flush().
    store: 조합(key)마다 마지막으로 성공한 일의 단계 시간을 둘 json 파일(None = 메모리만)."""

    KEEP_KEYS = 200

    def __init__(self, send: Callable[[dict, object], None], main_ident: Optional[int] = None, keep: int = 32,
                 store: Optional[str] = None):
        self.send = send
        self.main = main_ident if main_ident is not None else threading.get_ident()
        self._lock = threading.Lock()
        self._id = 0
        self._q: Deque[tuple] = collections.deque()
        self.history: Deque[dict] = collections.deque(maxlen=keep)
        self.store = store
        self._times: Optional[Dict[str, dict]] = None

    def _next_id(self) -> int:
        with self._lock:
            self._id += 1
            return self._id

    def begin(self, job: str, cid=None, title: str = "", gen: Optional[int] = None, note: str = "", key: str = "",
              values: Optional[Dict[str, str]] = None) -> Job:
        return Job(self, job, cid=cid, title=title, gen=gen, note=note, key=key, values=values)

    # -------------------------------------------------------------- 지난번 시간
    def _load(self) -> Dict[str, dict]:
        if self._times is None:
            self._times = {}
            if self.store and os.path.isfile(self.store):
                try:
                    with open(self.store, encoding="utf-8") as f:
                        d = json.load(f)
                    if isinstance(d, dict):
                        self._times = {k: v for k, v in d.items() if isinstance(v, dict)}
                except (OSError, ValueError):
                    pass
        return self._times

    def expected(self, key: str) -> Optional[dict]:
        with self._lock:
            return self._load().get(key)

    def remember(self, key: str, rec: dict) -> None:
        with self._lock:
            d = self._load()
            d.pop(key, None)
            d[key] = {"total_s": rec["total_s"], "stages": rec["stages"], "t": rec["t"]}
            while len(d) > self.KEEP_KEYS:
                d.pop(next(iter(d)))
            if not self.store:
                return
            try:
                os.makedirs(os.path.dirname(self.store), exist_ok=True)
                tmp = f"{self.store}.{os.getpid()}.tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(d, f, ensure_ascii=False)
                os.replace(tmp, self.store)
            except OSError:
                pass

    # -------------------------------------------------------------- 보내기
    def _out(self, m: dict, cid) -> None:
        if threading.get_ident() == self.main:
            self.flush()
            self.send(m, cid)
        else:
            with self._lock:
                self._q.append((m, cid))

    def flush(self) -> int:
        """뒤 스레드에서 쌓인 알림을 보낸다(주 스레드에서 부름). 보낸 수."""
        n = 0
        while True:
            with self._lock:
                if not self._q:
                    return n
                m, cid = self._q.popleft()
            self.send(m, cid)
            n += 1

    def last(self, job: str) -> Optional[dict]:
        for r in reversed(self.history):
            if r["job"] == job:
                return r
        return None
