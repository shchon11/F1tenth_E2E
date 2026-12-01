"""TENTH 세션 프로토콜 v1 (스파이크). 모든 메시지는 사전 하나이고 `k`(종류)와 `v`(스키마 버전)를 가진다.

서버 -> 앱
  hello  : 서버 이름, 스키마 버전, 제어 주기, 지원 명령
  track  : 코스 지오메트리(덕트 관·벽·바닥 메시 = 기존 viewer.geometry 배열 그대로), 중심선, 출발선, LiDAR·차 치수
  state  : 매 제어 주기(40 Hz) 한 장. 차마다 자세·속도·조향·랩 계시, 보는 차의 LiDAR 거리 배열. **버려도 되는** 흐름
  event  : 랩 완료·접촉 같은 사건. 버리지 않는다
  ack    : 명령 확인(seq 그대로)
  pong   : ping에 즉시 답(왕복 지연 측정)
앱 -> 서버
  hello  : 앱 이름, 스키마 버전
  cmd    : {op: start|stop|pause|resume|reset|end|speed|focus, seq, x(배속, speed일 때: 0 = 가능한 한 빨리), car(focus일 때)}
  ping   : {t: 앱 시각}

M1 추가(레이스 화면: 준비 -> 주행 -> 결과)
  앱 -> 서버  req     : {op: catalog}                       -> catalog(코스·드라이버·규칙·물리 프로필·실행 방식·추종기)
                        {op: preview, course, boxes}       -> preview(미니맵 윤곽 + 상자 배치 미리 보기)
              session : {op: start, spec{...}, autostart}  -> stage(만드는 단계) ... session(표기·상자·규칙) + track + state
                        spec.boxes = {source: none | random(seed, count) | layout(id) | list(list[상자], name)}; list = 주행 준비에서
                        직접 놓은 상자(저장 전, 12-01). 기록에는 그 상자가 남는다
                        spec.follower = map(MAP, 기본) | track(계획 추종): 실차 방식(exec real)의 추종기(12-01)
  서버 -> 앱  stage   : 준비 단계 알림(아래 "준비 단계" 형식; 11-30부터 이 형식 하나)
              session : 세션 정보(사람용 이름, 상자, 치우는 시각, 채점 항목, 물리 프로필 적용 확인)
              result  : 세션이 끝나면 대회 채점 결과(바퀴 표, 접촉 목록, 저장 경로)
              error   : 문장 하나(한국어)
M2 추가(코스 고르기·장애물 편집·다시 보기)
  앱 -> 서버  req {op: preview, course, boxes, have}   -> preview(코스 기하 + 재는 값 + 출발선 + 상자 + 검사). have = 이미 가진
                                                        기하의 열쇠(같으면 기하를 빼고 보낸다)
              req {op: layouts, course}              -> layouts(배치 목록, 크기 빠른 선택, 상자 수 상한)
              req {op: layout_get|layout_copy|layout_delete, course, id} -> layout / layouts
              req {op: layout_save, course, layout{id?, name, boxes}, start?{x, y}} -> layout(저장 + 검사 결과)
              req {op: layout_check, course, boxes, start?, rules?} -> check(검사만; 1대1 규칙이면 상대 출발 자리도)
              req {op: start_save, course, start{x, y}} -> preview(출발선을 코스 파일에 저장)
              req {op: course_reverse, course}        -> catalog + preview(주행 방향 뒤집기: 지도 이름에 ~rev 붙이기·떼기)
              req {op: replay, path?}                -> replay(기록 파일을 화면이 재생할 자세 줄로: 차·상자·사건)

M3 추가(차고·기록)
  앱 -> 서버  req {op: cars}                              -> cars(차 목록 + 드라이버마다 호환: ok | warn | no)
              req {op: car_get, id}                      -> car(갈래마다 줄: 이름표·값 글·범위·출처·읽기 전용·바꾸는 칸)
              req {op: car_check, id?, values}           -> car_check(고친 값으로 본 드라이버 호환, 저장 안 함)
              req {op: car_save, id, name, values, as_new} -> car(저장된 차) + cars. 손으로 고친 값의 출처는 서버가 "가정"으로
              req {op: car_copy|car_delete, id}          -> car / cars
              req {op: car_reset, id}                    -> car_reset(이 차가 나온 차의 값: {key: 값})
              req {op: records, course?, driver?, offset?, limit?} -> records(세션 목록 + 좁혀 보기 값)
              req {op: record_get, id}                   -> record(그 세션의 결과 = result와 같은 모양)
              req {op: record_delete, id}                -> records
              req {op: lap_compare, a, b}                -> lap_compare(두 세션 최고 랩의 선과 구간 시간 차)

M4 추가(호스 편집·새 코스·bag에서 가져오기) — 자세한 것은 `m4.py`·`bag_import.py`
  앱 -> 서버  req {op: hoses_get, course}                 -> hoses(코스의 호스 선 문서 + 검사)
              req {op: hoses_check, course?, doc, seq, full?} -> hose_check(닫힘·길이·최소 폭·좁은 곳·[최소 반지름])
              req {op: course_save, course?, doc, name}    -> course_saved + catalog(사용자 코스. 대회 코스는 새 코스로)
              req {op: course_delete, course}              -> catalog
              req {op: course_gen, params, seed}           -> course_gen(무작위 트랙의 호스 선 문서)
              req {op: bag_list|bag_start|bag_status|bag_cancel|bag_diff|bag_save, ...} -> bag_*(가져오기 작업)

M7-A 추가(본선 1대1, race.py) — 규칙 형식 head_to_head면 서버가 본선 세션을 만든다
  session.spec  : 예선 구성 + driver_b(상대 드라이버), car_b(상대 차), laps(목표 바퀴)
  state         : cars = [내 차, 상대](차마다 바퀴·이번 랩·직전·최고·경주 거리 d·간격 gap_m), scans = [보는 차의 스캔],
                  race = {laps_target, gap_m(+ = 내 차 앞섬), leader, laps, d, focus, car_contacts, verdict}
  event         : lap·sector·timing_start·contact·spin에 car(0 | 1). 차끼리 접촉 = {type: contact, kind: car, car: -1,
                  pair: true, at_fault: [책임 차], severity, gap_m}. finish{car}(목표 바퀴), race_end{winner, reason}
  result        : format head_to_head, winner(0 | 1 | null = 무승부), winner_text, verdict, cars[2](차마다 바퀴 표·접촉),
                  car_contacts, assumptions. 점수·바퀴 자리(score, laps ...)는 내 차 것(기록 목록이 읽음)

M7-X 추가(본선: 서로 다른 학습된 드라이버·서로 다른 차, 준비 화면)
  앱 -> 서버  req {op: race_check, key, driver, car, driver_b, car_b, exec} -> race_check{key, ok, reasons: [{row, text}]}
                (row = 이유가 걸린 준비 화면 줄: driver | car | driver_b | car_b)
              req {op: preview, ..., rules}            -> preview에 start_b(본선 규칙이면 상대 출발선·출발 자리: 세션과 같은 자리)
  session.detail.policy_rows : 정책 행마다 [{row, driver, format, memory, path}] (행마다 자기 저장 파일의 실행기)
  session.facts.row_luts     : {행: "car_b"} 차 B의 조향표를 쓰는 행

준비 단계(11-30, sim-stage; `stages.py`) — 시간이 걸리는 일마다 같은 메시지 하나
  서버 -> 앱  stage : {job, id, code, stage, row?, value?, state, t, ratio?, last_dt?, dt?, note?, gen?}
     job    일 종류: session(세션 준비) | start(출발 뒤 첫 제어 주기) | train_list(훈련 목록 읽기: 이 PC·원격) |
            download(체크포인트 내려받기) | course_gen(코스 자동 생성) | replay(다시 보기 불러오기)
     id     일 번호(서버가 매김, 같은 일의 메시지는 같은 id). 세션 준비는 gen도 같이
     code   단계 열쇠(앱이 읽는 고정 낱말: course, boxes, car, sim, graph, drivers ...). code "job" = 일 전체의 시작·끝
     stage  단계 이름(한국어, 하는 일 그대로: "코스 맵 불러오기", "CUDA 그래프 캡처" ...). code job이면 일 이름("세션 준비")
     row    그 단계가 만드는 대상(준비 화면의 줄 이름: 코스 | 상자 | 차 | 시뮬 | 드라이버 | 상대 | 기록 | 목록 | 파일 ...)
     value  대상의 이름(코스 이름, "3개"/"없음", 차 이름, 드라이버 이름 ...). 모르면 없음
     state  start | progress | end
     t      일이 시작된 뒤 지난 시간 [s](서버 시계)
     ratio  진행 비율 0..1 — 알 때만(받은 바이트, 시도 수, 그래프 캡처 부분, 파일 읽은 비율). 모르면 없음
     last_dt (start) 같은 조합(세션: 형식·코스·드라이버·상대·실행 방식·상자 유무·서버를 띄운 뒤 첫 세션인지)에서 지난번에 잰
            이 단계의 시간 [s]. 기록이 없으면 없음 — 앱은 지어낸 진행률을 그리지 않는다
     dt     (end) 이 단계에 걸린 시간 [s]. code job의 end면 일 전체 시간
     note   덧붙임(그래프 캡처의 부분 이름, 받은 MB 등)
  code job의 start에는 expect = 지난번 같은 조합의 단계 목록 [{code, stage, row, dt}]과 expect_total [s](기록이 없으면 빈 목록),
  values = 줄 -> 값(이 일이 시작할 때 아는 것: 세션이면 코스·드라이버·상대·차·시뮬(실행 방식)·상자 없음),
  end에는 ok(true | false), error(실패 사유 한 줄), timing = 이번 단계마다 걸린 시간 [{code, stage, row, dt}](일어난 차례).
  단계는 한 일 안에서 차례로 하나씩(새 단계의 start가 앞 단계의 end 뒤에 온다). 같은 코드가 떨어져 두 번 올 수 있다(본선의
  drivers: 실행기의 기본 실행기, 그다음 행마다 실행기). 실패하면 그 단계의 end 없이 일의 end(ok false, failed{code, stage, row, dt}).
  세션 준비의 마지막 단계 뒤에 session·track이 온다. session.timing = 그때까지의 단계 시간.

세대(gen): 리셋·새 세션마다 1 증가. 앱은 지난 gen의 state를 버린다(기존 콘솔 protocol.py와 같은 규칙).
좌표: 시뮬 세계 좌표(x, y [m], yaw [rad], z 위). Godot 쪽에서 (x, z, -y)로 바꾼다.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from . import SCHEMA_VERSION

K_HELLO, K_TRACK, K_STATE, K_EVENT, K_ACK, K_PONG, K_CMD, K_PING, K_ERROR = (
    "hello", "track", "state", "event", "ack", "pong", "cmd", "ping", "error")
K_REQ, K_SESSION, K_CATALOG, K_PREVIEW, K_STAGE, K_RESULT = ("req", "session", "catalog", "preview", "stage", "result")
OPS = ("start", "stop", "pause", "resume", "reset", "end", "speed",
       "focus")                 # M7-A 본선: {op: focus, car: 0 | 1} 보는 차(스캔·궤적)
REQ_OPS = ("catalog", "preview", "layouts", "layout_get", "layout_save", "layout_copy", "layout_delete", "layout_check",
           "start_save", "replay", "course_reverse",
           # M3: 차고(차 자료)와 기록
           "cars", "car_get", "car_save", "car_copy", "car_delete", "car_reset", "car_check",
           "records", "record_get", "record_delete", "lap_compare",
           # M4: 호스 편집·새 코스·bag에서 가져오기
           "hoses_get", "hoses_check", "course_save", "course_delete", "course_gen",
           "bag_list", "bag_start", "bag_status", "bag_cancel", "bag_save", "bag_diff",
           # M5: 훈련 화면(실행 읽기, 체크포인트를 드라이버로, 새 실행 명령)
           "train_list", "train_run", "train_register", "train_new", "train_command", "train_watch", "train_unwatch",
           "train_stop", "train_trend", "train_gpus", "train_launch",
           # M7-X: 본선 두 드라이버·두 차를 함께 달릴 수 있나(준비 화면)
           "race_check")
SESSION_OPS = ("start",)
STATUS = ("idle", "building", "ready", "running", "paused", "finished", "stopped")


def msg(message_kind: str, **fields: Any) -> Dict[str, Any]:
    d = {"k": message_kind, "v": SCHEMA_VERSION}
    d.update(fields)
    return d


def hello(server: str, control_rate: float, transport: str, **extra) -> Dict[str, Any]:
    return msg(K_HELLO, server=server, control_rate=float(control_rate), transport=transport,
               ops=list(OPS), ts=time.time(), **extra)


def ack(seq: int, op: str, ok: bool = True, note: str = "") -> Dict[str, Any]:
    return msg(K_ACK, seq=int(seq), op=op, ok=bool(ok), note=note)


def pong(t_client: float) -> Dict[str, Any]:
    return msg(K_PONG, t=t_client, ts=time.time())


def event(event_type: str, **fields: Any) -> Dict[str, Any]:
    return msg(K_EVENT, type=event_type, ts=time.time(), **fields)


def check_client(m: Any) -> Optional[str]:
    """앱이 보낸 메시지의 형식 오류를 문장으로(없으면 None)."""
    if not isinstance(m, dict):
        return "메시지가 사전이 아닙니다"
    if m.get("v") != SCHEMA_VERSION:
        return f"스키마 버전이 다릅니다: 앱 {m.get('v')!r}, 서버 {SCHEMA_VERSION}"
    k = m.get("k")
    if k not in (K_HELLO, K_CMD, K_PING, K_REQ, K_SESSION):
        return f"모르는 메시지 종류 {k!r}"
    if k == K_CMD and m.get("op") not in OPS:
        return f"모르는 명령 {m.get('op')!r} (가능: {', '.join(OPS)})"
    if k == K_REQ and m.get("op") not in REQ_OPS:
        return f"모르는 요청 {m.get('op')!r} (가능: {', '.join(REQ_OPS)})"
    if k == K_SESSION and m.get("op") not in SESSION_OPS:
        return f"모르는 세션 명령 {m.get('op')!r}"
    if k == K_SESSION and not isinstance(m.get("spec", {}), dict):
        return "세션 구성(spec)은 사전이어야 합니다"
    return None


def state_frame(*, gen: int, seq: int, t: float, rt: float, status: str, cars: List[dict],
                scans: List[dict]) -> Dict[str, Any]:
    return msg(K_STATE, gen=int(gen), seq=int(seq), t=float(t), ts=time.time(), rt=float(rt),
               status=status, cars=cars, scans=scans)
