"""`python -m f1sim.server` : TENTH 시뮬 서버.

M1(기본): 레이스 화면 서버. 앱이 자료 목록을 받고(catalog), 구성(spec)으로 예선 세션을 만들고(session.start),
달리고(cmd start/pause/resume/reset/speed/end), 끝나면 대회 채점 결과(result)를 받는다. 채점은 시뮬 시간 기준.
  python -m f1sim.server --device cuda --port 47800
  python -m f1sim.server --device cpu --spec '{"driver": "ftg"}' --autostart      # 앱 없이 한 세션(시험용)

스파이크(--spike): 2026-11-28 기술 검증 그대로(Korea 2026 + Follow-the-Gap, 세션 구성 없음).

준비가 끝나면 표준 출력에 `TENTH_SERVER_READY {json}` 한 줄을 쓴다(실행기가 이 줄을 기다린다).
연산 장치: `--device cuda`는 CUDA_VISIBLE_DEVICES로 고른 카드(실행기는 5060 = 1)에서 CUDA 그래프로 돈다(실시간 1.0배 안팎).
`--device cpu`는 실시간의 약 0.4배(11-28 측정). 배속은 상태 프레임의 `rt`로 앱에 정직하게 보낸다.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import traceback
from typing import Optional

import numpy as np

from . import protocol as P
from . import stages as ST
from . import transports, wire

REPLAYS = os.path.join(os.environ.get("TENTH_DATA", "/data/tenth"), "replays")
#: (11-30 sim-stage) 조합마다 지난번 단계 시간(앱의 준비 표시가 칸을 채우는 기준)
STAGE_TIMES = os.path.join(os.environ.get("TENTH_DATA", "/data/tenth"), "cache", "stage_times.json")
#: [s] 진행 중 상태 프레임의 최소 간격(60 Hz): 화면은 이 이상 받지 않는다
FRAME_MIN_S = 1.0 / 60.0


class Recorder:
    """리플레이 기록: 서버가 보낸 메시지를 u32 길이 접두 틀 그대로 이어 쓴다. 첫 메시지는 hello."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.f = open(path, "wb")

    def write(self, payload: bytes) -> None:
        self.f.write(wire.frame(payload))

    def close(self) -> None:
        self.f.close()


class RaceServer:
    """M1 레이스 서버: 세션 하나를 들고, 앱 명령을 처리하고, 실시간(× 배속)에 맞춰 진행한다."""

    def __init__(self, tr, device: str, record_dir: str = REPLAYS, record: bool = True):
        from .library import Library
        from .courses import Courses
        self.tr = tr
        self.device = device
        self.lib = Library()
        self.courses = Courses(self.lib)
        self.catalog = self.lib.catalog()
        self.sess = None
        self.status = "idle"
        self.gen = 0
        self.seq = 0
        self.speed = float(os.environ.get("TENTH_SPEED", "1.0"))   # 시작 배속(측정용 환경변수: 0 = 기다리지 않고 최대)
        self.rt = 0.0
        self.rec = None
        self.record_dir = record_dir
        self.record = record
        self.preview_cache = {}
        self.last_result = None
        self.hello = wire.packb(P.hello("tenth-sim", 40.0, "tcp", pid=os.getpid(), device=device, m1=True))
        self.last_frame_wall = 0.0
        from .m4 import M4
        self.m4 = M4(self)            # M4: 호스 편집·새 코스·bag에서 가져오기
        from .training import Training
        self.training = Training(self)  # M5: 훈련 화면(실행 읽기·드라이버 등록·새 실행 명령)
        self.anchor = None            # (wall, sim) 배속 기준점
        self.win = (time.perf_counter(), 0.0)
        self.step_ms = []
        # (11-30 sim-stage) 준비 단계 알림(stages.py): 일마다 단계 시작·끝·진행 비율 + 조합마다 지난번 시간
        self.stages = ST.Hub(self._send_stage, store=STAGE_TIMES)
        self.sessions_built = 0       # 이 프로세스에서 만든 세션 수(0 = 다음이 서버를 띄운 뒤 첫 세션: 지난번 시간의 열쇠가 다름)
        self._first_pending = False   # 출발 뒤 첫 제어 주기를 "출발" 일로 알릴 차례
        self.preloader = None         # 미리 준비(preload.py): main_m1이 READY 뒤에 시작
        self._op = ""                 # 지금 처리하는 요청(op): 그 사이 난 오류에 붙인다

    # ------------------------------------------------------------------ 보내기
    def send(self, msg: dict, cid=None, reliable: bool = True, record: bool = True) -> None:
        b = wire.packb(msg)
        if reliable:
            self.tr.send_reliable(b, cid)
        else:
            self.tr.send_state(b)
        if record and self.rec is not None and cid is None:
            self.rec.write(b)

    def _send_stage(self, m: dict, cid) -> None:
        """준비 단계 메시지(stages.Hub가 부름, 주 스레드). 리플레이 기록에는 넣지 않는다(세션의 일이 아님)."""
        self.send(P.msg(P.K_STAGE, **m), cid, record=False)
        if self.status == "building":
            self.pump(only_ping=True)          # 세션을 만드는 동안 새로 붙은 앱에 hello·목록

    def stage(self, name: str, note: str) -> None:
        """세션 클래스·실행기가 부르는 옛 단계 알림(name, note) -> 지금 일의 단계(stages.LEGACY 표)."""
        ST.legacy(name, note)

    # ------------------------------------------------------------------ 미리 준비
    def start_preload(self) -> None:
        from .preload import Preloader
        self.preloader = Preloader(self.device).start()

    def preload_wait(self) -> None:
        if self.preloader is not None:
            self.preloader.wait()

    def _session_key(self, spec: dict) -> str:
        """지난번 시간의 열쇠: 형식·코스·드라이버(·상대)·실행 방식·상자 유무·서버를 띄운 뒤 첫 세션인지."""
        try:
            rules = self.lib.get("rules", spec.get("rules") or self.lib.default("rules")["id"])
            fmt = str(rules.get("format", ""))
            course = str(spec.get("course") or self.lib.courses[0]["id"])
            driver = str(spec.get("driver") or self.lib.drivers[0]["id"])
        except Exception:
            fmt, course, driver = "", str(spec.get("course") or ""), str(spec.get("driver") or "")
        rival = str(spec.get("driver_b") or driver) if fmt == "head_to_head" else ""
        boxes = "nobox" if (dict(spec.get("boxes") or {}).get("source") == "none") else "box"
        first = "first" if self.sessions_built == 0 else "again"
        ex = str(spec.get("exec") or "real")
        if ex == "real":                                       # (12-01) 실차 방식의 추종기
            from .engine import DEFAULT_FOLLOWER
            ex += ":" + str(spec.get("follower") or DEFAULT_FOLLOWER)
        return "|".join(["session", fmt, course, driver, rival, ex, boxes, first])

    def _session_values(self, spec: dict) -> dict:
        """준비 화면 줄의 값(대상의 이름): 코스·드라이버·상대·차·상자(상자 수는 배치를 고른 뒤 다시 알림)·시뮬(실행 방식)."""
        out = {}
        try:
            out["코스"] = self.lib.get("course", spec.get("course") or self.lib.courses[0]["id"])["name"]
            d = self.lib.get("driver", spec.get("driver") or self.lib.drivers[0]["id"])
            out["드라이버"] = d["name"]
            rules = self.lib.get("rules", spec.get("rules") or self.lib.default("rules")["id"])
            if rules.get("format") == "head_to_head":
                out["상대"] = self.lib.get("driver", spec.get("driver_b") or d["id"])["name"]
            if (dict(spec.get("boxes") or {}).get("source")) == "none":
                out[ST.ROWS["boxes"]] = "없음"
            from . import cars as CARS
            out["차"] = (CARS.get(str(spec["car"])) if spec.get("car") else CARS.default())["name"]
        except Exception:
            pass
        # (4차 설계) 시뮬 줄(시뮬레이터 만들기·그래프 캡처 등)의 값 = 그 시뮬이 도는 실행 방식의 이름
        ex = {e["id"]: e["name"] for e in self.catalog.get("execs", [])}
        out["시뮬"] = ex.get(str(spec.get("exec") or "real"), str(spec.get("exec") or "real"))
        if str(spec.get("exec") or "real") == "real":            # (12-01) 실차 방식: 추종기까지(실차 · 계획 추종 / 실차 · MAP)
            from .library import FOLLOWER_SHORT
            from .engine import DEFAULT_FOLLOWER
            f_ = str(spec.get("follower") or DEFAULT_FOLLOWER)
            out["시뮬"] += " · " + FOLLOWER_SHORT.get(f_, f_)
        return out

    def error(self, text: str, cid=None, op: str = "") -> None:
        """오류 한 줄. 요청을 처리하다 난 오류면 그 요청의 op를 붙인다(앱의 기다림 표시가 그 자리에 까닭 + 다시를 그린다)."""
        print("TENTH_ERROR " + text, flush=True)
        op = op or getattr(self, "_op", "")
        self.send(P.msg(P.K_ERROR, note=text, **({"op": op} if op else {})), cid)

    # ------------------------------------------------------------------ 요청
    def preview(self, m: dict) -> dict:
        """준비·코스·편집 화면의 장면(세션 없이): 코스 기하 + 재는 값 + 고정 출발선 + 고른 배치의 상자 + 검사.
        기하는 디스크 캐시(`courses.Courses.view`). 앱이 같은 기하를 이미 가졌으면(have) 빼고 보낸다."""
        from .quali import resolve_boxes, resolve_spec
        course = self.lib.get("course", m.get("course") or self.lib.courses[0]["id"])
        v = self.courses.view(course)
        key = f"{course['id']}:{self.courses._cache_path(course)[-16:-4]}"
        out = {"course": course["id"], "name": course["name"], "geom_key": key, "stats": v["stats"],
               "start": v["start"], "bounds": v["bounds"], "length_m": v["length_m"]}
        if m.get("have") != key:
            out.update(hoses=v["hoses"], walls_poly=v["walls_poly"], outline=v["outline"], lane=v["lane"], blocks=v.get("blocks", []),
                       duct_height=v["duct_height"], centerline=v["centerline"])
        # (M7-X) 본선 규칙을 고른 준비 화면: 상대 출발선·출발 자리(세션과 같은 함수 `Courses.opp_start`, 규칙의 반 바퀴·1 m 뒤)
        if m.get("rules"):
            try:
                rl = self.lib.get("rules", str(m["rules"]))
                if rl.get("format") == "head_to_head":
                    stt = rl.get("start") or {}
                    out["start_b"] = self.courses.opp_start(course, float(stt.get("offset_lap_frac", 0.5)),
                                                            float(stt.get("behind_m", 1.0)))
            except Exception:
                traceback.print_exc()
        b = dict(m.get("boxes") or {})
        if "list" in b:                                   # 편집 중인 상자(저장 전)
            boxes, name = [_box(x) for x in b["list"]], ""
        else:
            try:
                r = resolve_spec(self.lib, {"course": course["id"], "boxes": b})
                lay = resolve_boxes(self.lib, course, r["boxes"], self.courses.track(course)
                                    if r["boxes"]["source"] == "random" else None)
                boxes, name = lay["boxes"], lay["name"]
            except Exception as exc:
                boxes, name = [], str(exc)
        out["boxes"] = [dict(x, i=i) for i, x in enumerate(boxes)]
        out["layout"] = name
        if boxes and m.get("check", True):
            try:
                out["check"] = self.courses.checker(course).check(boxes, (out.get("start_b"),) if out.get("start_b") else ())
            except Exception as exc:
                traceback.print_exc()
                out["check"] = {"status": "unknown", "problems": [], "error": str(exc)}
        else:
            out["check"] = {"status": "ok", "problems": []}
        return P.msg(P.K_PREVIEW, **out)

    def layouts_message(self, course_id: str) -> dict:
        from . import boxes as BX
        course = self.lib.get("course", course_id)
        lay = course.get("layouts") or {}
        n_random = LY_bank_count(lay)
        return P.msg("layouts", course=course["id"], items=[BX.summary(d) for d in BX.list_layouts(course["id"])],
                     random=bool(lay.get("saved") or lay.get("random")), random_n=n_random,
                     presets=BX.size_presets(), limits=BX.LIMITS, rule_max=list(BX.RULE_MAX), max_boxes=18,
                     need_gap_m=None)

    # ------------------------------------------------------------------ M3: 차고·기록
    def cars_message(self) -> dict:
        from . import cars as CARS
        items = []
        for c in CARS.load_all():
            compat = CARS.compat_table(c, self.lib.drivers)
            items.append({"id": c["id"], "name": c["name"], "builtin": bool(c.get("builtin")), "parts": c.get("parts", {}),
                          "compat": {k: v["level"] for k, v in compat.items()},
                          "why": {k: v["reasons"] for k, v in compat.items() if v["reasons"]},
                          "runnable": sum(1 for d in self.lib.drivers if compat[d["id"]]["level"] != "no")})
        self.catalog["cars"] = items                    # 다시 붙는 앱도 새 목록을 받게
        return P.msg("cars", items=items, drivers=len(self.lib.drivers))

    def handle_m3(self, cid, m: dict) -> bool:
        from . import cars as CARS
        from . import records as REC
        op = m["op"]
        if op == "cars":
            self.send(self.cars_message(), cid)
        elif op == "car_get":
            doc = CARS.get(str(m.get("id") or CARS.default()["id"]))
            self.send(P.msg("car", car=self._car_view(doc), compat=self._compat_counts(doc), lidar_scan=self._lidar_scan(doc)), cid)
        elif op == "car_check":
            base = CARS.get(str(m.get("id") or CARS.default()["id"]))
            doc, _ = CARS.apply_edits(base, dict(m.get("values") or {}), base["name"])
            self.send(P.msg("car_check", id=base["id"], compat=self._compat_counts(doc), seq=m.get("seq"),
                             lidar_scan=self._lidar_scan(doc)), cid)
        elif op == "car_save":
            base = CARS.get(str(m.get("id") or CARS.default()["id"]))
            saved = CARS.save(base, dict(m.get("values") or {}), str(m.get("name") or base["name"]), bool(m.get("as_new")))
            print("TENTH_CAR_SAVED " + json.dumps({"id": saved["id"], "name": saved["name"], "changed": saved.get("_changed", [])},
                                                  ensure_ascii=False), flush=True)
            self.send(P.msg("car", car=self._car_view(saved), compat=self._compat_counts(saved), saved=True,
                                 lidar_scan=self._lidar_scan(saved)), cid)
            self.send(self.cars_message(), cid)
        elif op == "car_copy":
            saved = CARS.copy_car(str(m.get("id") or ""))
            self.send(P.msg("car", car=self._car_view(saved), compat=self._compat_counts(saved), saved=True,
                                 lidar_scan=self._lidar_scan(saved)), cid)
            self.send(self.cars_message(), cid)
        elif op == "car_delete":
            CARS.delete(str(m.get("id") or ""))
            self.send(self.cars_message(), cid)
        elif op == "car_reset":
            doc = CARS.get(str(m.get("id") or ""))
            self.send(P.msg("car_reset", id=doc["id"], values=CARS.reset_values(doc)), cid)
        elif op == "records":
            self.send(P.msg("records", **REC.query(str(m.get("course") or ""), str(m.get("driver") or ""),
                                                   int(m.get("offset") or 0), int(m.get("limit") or 400))), cid)
        elif op == "record_get":
            self.send(P.msg("record", **REC.load(str(m.get("id") or ""))), cid)
        elif op == "record_delete":
            REC.delete(str(m.get("id") or ""))
            self.send(P.msg("records", **REC.query(str(m.get("course") or ""), str(m.get("driver") or ""))), cid)
        elif op == "lap_compare":
            self.send(P.msg("lap_compare", **REC.compare(str(m.get("a") or ""), str(m.get("b") or ""))), cid)
        else:
            return False
        return True

    @staticmethod
    def _car_view(doc: dict) -> dict:
        """차고에 보낼 차 view + (M6-S) 기종 고르기(LiDAR·IMU)의 고를 것마다 규격서 이름(pdf)과 대조 결과(verdict).
        앱은 기종 줄의 출처를 이것으로 쓴다: 규격서가 있으면 "제원" + 그 문서, 없으면(no_pdf) "제원" + "미확인"."""
        from . import cars as CARS
        v = CARS.view(doc)
        for key in getattr(CARS, "PART_FILES", {}):
            by = {p.get("name"): p for p in CARS.parts(key)}
            for e in (v.get("presets") or {}).get(key, []):
                p = by.get(e.get("name"))
                if p is not None:
                    e.setdefault("pdf", p.get("pdf") or "")
                    e.setdefault("verdict", p.get("verdict") or "")
        return v

    def _lidar_scan(self, doc: dict):
        """(M6-S 3단계) 3D LiDAR 차면 차고 그림용 '둥근 방' 점(그 기종의 실제 빔 표, server/lidar_preview.py), 아니면 None"""
        from . import lidar_preview as LP
        try:
            return LP.preview(doc)
        except Exception as exc:                  # 그림 보조: 실패해도 차고는 그대로(그림용 무늬로 그림)
            print(f"TENTH_WARN 차고 LiDAR 점 만들기 실패: {type(exc).__name__}: {exc}", flush=True)
            return None

    def _compat_counts(self, doc: dict) -> dict:
        from . import cars as CARS
        t = CARS.compat_table(doc, self.lib.drivers)
        return {"levels": {k: v["level"] for k, v in t.items()}, "why": {k: v["reasons"] for k, v in t.items() if v["reasons"]},
                "runnable": sum(1 for v in t.values() if v["level"] != "no"), "total": len(t)}

    def _opp_start_for(self, course: dict, rules_id) -> Optional[dict]:
        """1대1 규칙이면 그 코스의 상대 출발 자리(미리 보기·세션과 같은 함수), 아니면 None."""
        try:
            rl = self.lib.get("rules", str(rules_id))
        except Exception:
            return None
        if rl.get("format") != "head_to_head":
            return None
        stt = rl.get("start") or {}
        return self.courses.opp_start(course, float(stt.get("offset_lap_frac", 0.5)), float(stt.get("behind_m", 1.0)))

    def handle_layout(self, cid, m: dict) -> None:
        from . import boxes as BX
        op = m["op"]
        course = self.lib.get("course", m.get("course") or "")
        if op == "layouts":
            self.send(self.layouts_message(course["id"]), cid)
        elif op == "layout_get":
            doc = BX.load_layout(course["id"], str(m.get("id") or ""))
            chk = self.courses.checker(course).check(doc["boxes"]) if doc["boxes"] else {"status": "ok", "problems": []}
            self.send(P.msg("layout", course=course["id"], layout=_public(doc), check=chk), cid)
        elif op == "layout_check":
            boxes = [BX.clean_box(b) for b in (m.get("boxes") or [])]
            # (12-01) 1대1 규칙을 고른 주행 준비: 상대 출발 자리도 비어야 함(예선은 내 출발 자리만)
            others = (self._opp_start_for(course, m.get("rules")),) if m.get("rules") else ()
            chk = self.courses.checker(course).check(boxes, tuple(o for o in others if o)) if boxes else {"status": "ok", "problems": []}
            self.send(P.msg("check", course=course["id"], check=chk, seq=m.get("seq")), cid)
        elif op == "layout_save":
            doc = dict(m.get("layout") or {})
            boxes = [BX.clean_box(b) for b in (doc.get("boxes") or [])]
            if len(boxes) > 18:
                raise BX.LibraryError("상자는 18개까지 놓을 수 있습니다")
            if m.get("start"):
                self._save_start(course, m["start"])
                course = self.lib.get("course", course["id"])
            chk = self.courses.checker(course).check(boxes) if boxes else {"status": "ok", "problems": []}
            saved = BX.save_layout(course["id"], dict(doc, boxes=boxes), chk)
            print("TENTH_LAYOUT_SAVED " + json.dumps({"course": course["id"], "id": saved["id"], "n": len(boxes),
                                                      "status": chk["status"]}, ensure_ascii=False), flush=True)
            self.send(P.msg("layout", course=course["id"], layout=_public(saved), check=chk, saved=True), cid)
            self.send(self.layouts_message(course["id"]), cid)
        elif op == "layout_copy":
            saved = BX.copy_layout(course["id"], str(m.get("id") or ""))
            self.send(P.msg("layout", course=course["id"], layout=_public(saved), check=saved.get("check") or {}), cid)
            self.send(self.layouts_message(course["id"]), cid)
        elif op == "layout_delete":
            BX.delete_layout(course["id"], str(m.get("id") or ""))
            self.send(self.layouts_message(course["id"]), cid)
        elif op == "course_reverse":
            self._reverse_course(course)
            course = self.lib.get("course", course["id"])
            self.send(P.msg(P.K_CATALOG, **self.catalog, device=self.device), cid)
            self.send(self.preview({"course": course["id"], "boxes": m.get("boxes") or {"source": "none"}}), cid)
        elif op == "start_save":
            self._save_start(course, m.get("start") or {})
            course = self.lib.get("course", course["id"])
            self.send(self.preview({"course": course["id"], "boxes": m.get("boxes") or {"source": "none"}}), cid)

    def _reverse_course(self, course: dict) -> None:
        """주행 방향 뒤집기(코스 편집, 11-29 PM): 코스 파일의 지도 이름에 `~rev`(maps.load: 같은 지도를 반대로)를 붙이거나 뗀다.
        방향 표기(ccw <-> cw)를 바꾸고 근거 줄에 손으로 뒤집었다고 남긴다. 출발선 자리는 그대로(방향만 반대)."""
        import datetime as _dt
        from .library import LIBRARY, dump
        path = self._course_path(course)
        import yaml
        with open(path, encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
        tr = str(doc["track"])
        doc["track"] = tr[: -len("~rev")] if tr.endswith("~rev") else tr + "~rev"
        d = str(doc.get("direction", "unknown"))
        doc["direction"] = {"ccw": "cw", "cw": "ccw"}.get(d, d)
        note = str(doc.get("direction_note", "")).split(" / 코스 편집에서 뒤집음")[0]
        if doc["track"].endswith("~rev"):
            note = (note + " / " if note else "") + f"코스 편집에서 뒤집음({_dt.date.today().isoformat()}): 지도 기록과 반대 방향"
        doc["direction_note"] = note
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write(dump(doc))
        os.replace(path + ".tmp", path)
        print("TENTH_COURSE_REVERSED " + json.dumps({"course": course["id"], "track": doc["track"], "direction": doc["direction"]},
                                                    ensure_ascii=False), flush=True)
        from .library import Library
        self.lib = Library()
        self.courses.lib = self.lib
        self.catalog = self.lib.catalog()

    def _course_path(self, course: dict) -> str:
        from .library import LIBRARY
        if course.get("_path") and os.path.isfile(course["_path"]):
            return course["_path"]
        path = os.path.join(os.path.dirname(LIBRARY), course["_file"]) if not os.path.isabs(course["_file"]) else course["_file"]
        if not os.path.isfile(path):
            path = os.path.join(LIBRARY, "courses", os.path.basename(course["_file"]))
        return path

    def _save_start(self, course: dict, st: dict) -> None:
        """출발선을 코스 파일에 고정값으로 쓴다(중심선에 투영한 점). 코스 목록·기하 캐시를 다시 읽는다."""
        from .library import dump
        x, y = float(st["x"]), float(st["y"])
        path = self._course_path(course)
        import yaml
        with open(path, encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
        doc["start"] = {"x": round(x, 3), "y": round(y, 3), "behind_m": float((doc.get("start") or {}).get("behind_m", 1.0))}
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write(dump(doc))
        os.replace(path + ".tmp", path)
        from .library import Library
        self.lib = Library()
        self.courses.lib = self.lib
        self.catalog = self.lib.catalog()

    def replay_message(self, m: dict) -> dict:
        from .replay import load_replay
        path = str(m.get("path") or "")
        if not path and m.get("id"):                     # 기록 화면: 세션 이름으로
            from .records import replay_of
            path = replay_of(str(m["id"]))
        if not path and self.last_result is not None:
            path = (self.last_result.get("files") or {}).get("replay", "")
        if not path or not os.path.isfile(path):
            raise FileNotFoundError("다시 볼 기록이 없습니다")
        return P.msg("replay", **load_replay(path))

    def session_class(self, spec: dict):
        """규칙 형식으로 세션 종류를 고른다: 예선(quali.QualiSession) | 본선 1대1(race.RaceSession, M7-A)."""
        from .quali import QualiSession
        try:
            rules = self.lib.get("rules", spec.get("rules") or self.lib.default("rules")["id"])
        except Exception:
            return QualiSession
        if rules.get("format") == "head_to_head":
            from .race import RaceSession
            return RaceSession
        return QualiSession

    def start_session(self, spec: dict, autostart: bool) -> None:
        """세션 준비(11-30: 단계마다 stage 메시지, stages.py). 단계: 앞 세션 정리 -> (미리 준비 마치기) -> 구성 확인 -> 세션
        클래스가 알리는 단계들 -> 보내기. 실패하면 그 단계에서 일이 끝나고(ok false) error 한 줄."""
        from .quali import SpecError
        job = self.stages.begin("session", gen=self.gen + 1, key=self._session_key(spec), values=self._session_values(spec))
        t0 = time.perf_counter()
        try:
            with job.active():
                if self.sess is not None:
                    ST.step("release")
                    self.sess.close()
                    self.sess = None
                self.gen += 1
                self.status = "building"
                self.send_state(force=True)
                t0 = time.perf_counter()
                if self.preloader is not None and not self.preloader.done():
                    ST.step("preload_wait")             # 띄우자마자 시작한 미리 준비가 아직이면(같은 커널을 둘이 컴파일하지 않게)
                    self.preloader.wait()
                ST.step("spec")
                self.sess = self.session_class(spec)(self.lib, spec, self.device, stage=self.stage, courses=self.courses)
                build_s = time.perf_counter() - t0
                ST.step("send")
                if self.record:
                    if self.rec is not None:
                        self.rec.close()
                    self.rec = Recorder(os.path.join(self.record_dir, self.sess.id + ".tenthrec"))
                    self.rec.write(self.hello)
                sm = self.sess.session_message()
                sm["build_s"] = round(build_s, 2)
                sm["timing"] = job.timing()                     # 보내기 앞까지의 단계 시간
                self.send(P.msg(P.K_SESSION, gen=self.gen, **sm))
                self.send(P.msg(P.K_TRACK, gen=self.gen, **self.sess.track_message()))
        except (SpecError, ValueError) as exc:
            self.status = "idle"
            self.error(str(exc))
            return
        except Exception as exc:     # 세션을 못 만들면 사실 한 문장 + 서버 로그에 자세히
            traceback.print_exc()
            self.status = "idle"
            self.error(f"세션을 만들지 못했습니다: {type(exc).__name__}: {exc}")
            return
        job.finish(ok=True, session=self.sess.id)
        self.sessions_built += 1
        print("TENTH_SESSION " + json.dumps({"id": self.sess.id, "build_s": round(build_s, 2), "facts": sm["facts"],
                                              "physics_check": {k: v for k, v in sm["physics_check"].items() if k != "skipped"}},
                                             ensure_ascii=False), flush=True)
        self.status = "ready"
        self.last_result = None
        self._first_pending = True
        if autostart:
            self.run()
        self.send_state(force=True)

    def run(self) -> None:
        if self.sess is None or self.sess.done:
            return
        self.status = "running"
        self.anchor = (time.perf_counter(), self.sess.t)
        self.win = (time.perf_counter(), self.sess.t)

    def finish(self) -> None:
        s = self.sess
        if s is None:
            return
        self.status = "finished"
        measured = {"rt_mean": round(s.t / max(sum(s.wall_steps), 1e-9), 3) if s.wall_steps else None,
                    "step_ms_median": round(1000 * float(np.median(s.wall_steps)), 1) if s.wall_steps else None,
                    "step_ms_mean": round(1000 * float(np.mean(s.wall_steps)), 1) if s.wall_steps else None,
                    "device": self.device, "speed_setting": self.speed}
        res = s.result(measured)
        try:
            paths = s.save(res)
        except OSError as exc:
            paths = {"error": str(exc)}
        res["files"] = paths
        if self.rec is not None:
            res["files"]["replay"] = self.rec.path          # 결과 파일에도(기록 화면이 다시 보기를 찾게)
        try:
            if "json" in paths:
                with open(paths["json"], "w", encoding="utf-8") as f:
                    from .quali import _json_default
                    json.dump(res, f, ensure_ascii=False, indent=1, default=_json_default)
        except OSError:
            pass
        if self.rec is not None:
            res["files"]["replay"] = self.rec.path
        self.last_result = res
        self.send(P.msg(P.K_RESULT, gen=self.gen, **res))
        line = {"id": res["id"], "score": res["score"], "n_laps": res["n_laps"], "contacts": res["contacts_counted"],
                "files": res["files"], "measured": measured}
        if res.get("format") == "head_to_head":          # 본선: 승자·두 차의 바퀴·차끼리 접촉
            line.update(format="head_to_head", winner=res.get("winner"), winner_text=res.get("winner_text"),
                        verdict=res.get("verdict"), laps=[c["laps_done"] for c in res.get("cars", [])],
                        car_contacts=len(res.get("car_contacts", [])))
        print("TENTH_RESULT " + json.dumps(line, ensure_ascii=False, default=str), flush=True)
        if self.rec is not None:
            self.rec.close()
            self.rec = None

    def handle(self, cid, m: dict) -> None:
        k = m["k"]
        if k == P.K_HELLO:
            return
        if k == P.K_REQ:
            self._op = str(m.get("op") or "")        # 이 요청을 처리하다 난 오류에 op를 붙인다(error)
            try:
                self._handle_req(cid, m)
            finally:
                self._op = ""
            return
        if k == P.K_SESSION:
            self.send(wire_ack(m, "session"), cid)
            self.start_session(dict(m.get("spec") or {}), bool(m.get("autostart", False)))
            return
        if k == P.K_CMD:
            op = m["op"]
            ok = True
            if op in ("start", "resume"):
                if self.status in ("ready", "paused"):
                    self.run()
                else:
                    ok = False
            elif op == "pause":
                if self.status == "running":
                    self.status = "paused"
            elif op == "reset":
                if self.sess is not None:
                    self.gen += 1
                    self.sess.restart()
                    self.status = "ready"
                    self.last_result = None
                    self._first_pending = True
                    if self.rec is None and self.record:
                        self.rec = Recorder(os.path.join(self.record_dir, self.sess.id + f"-g{self.gen}.tenthrec"))
                        self.rec.write(self.hello)
            elif op == "speed":
                self.speed = max(0.0, float(m.get("x", 1.0)))
                if self.status == "running":
                    self.anchor = (time.perf_counter(), self.sess.t)
            elif op in ("end", "stop"):
                if self.sess is not None and self.status in ("running", "paused", "ready"):
                    self.sess.done = True
                    self.finish()
            elif op == "focus":
                # (M7-A 본선) 보는 차: 상태 프레임의 스캔·궤적이 그 차의 것(카메라가 상대를 따라갈 때)
                if self.sess is not None and hasattr(self.sess, "set_focus"):
                    self.sess.set_focus(int(m.get("car", 0) or 0))
                else:
                    ok = False
            self.send(P.ack(m.get("seq", 0), op, ok), cid)
            self.send_state(force=True)

    def _handle_req(self, cid, m: dict) -> None:
        if m["op"] == "catalog":
            self.send(P.msg(P.K_CATALOG, **self.catalog, device=self.device), cid)
        elif m["op"] == "preview":
            try:
                self.send(self.preview(m), cid)
            except Exception as exc:
                traceback.print_exc()
                self.error(f"미리 보기를 만들지 못했습니다: {exc}", cid)
        elif m["op"] == "replay":
            # (11-30) 단계: 기록 파일 읽기(읽고 자세 줄로) -> 보내기
            job = self.stages.begin("replay", cid=cid, key="replay")
            try:
                with job.active():
                    ST.step("read")
                    msg = self.replay_message(m)
                    ST.value("기록", str(msg.get("name") or ""))
                    ST.step("send")
                    self.send(msg, cid)
                job.finish(ok=True)
            except Exception as exc:
                traceback.print_exc()
                self.error(f"다시 보기를 열지 못했습니다: {exc}", cid)
        elif m["op"] == "race_check":
            # (M7-X) 준비 화면: 고른 두 드라이버·두 차가 한 본선 세션에서 달릴 수 있나 + 못 달리면 이유(줄마다)
            from .race import race_check
            spec = {k: m.get(k) for k in ("driver", "car", "driver_b", "car_b", "exec")}
            try:
                res = race_check(self.lib, spec)
            except Exception as exc:
                traceback.print_exc()
                res = {"ok": False, "reasons": [{"row": "", "text": f"검사하지 못했습니다: {type(exc).__name__}"}]}
            self.send(P.msg("race_check", key=m.get("key", ""), **res), cid)
        else:
            try:
                if not self.handle_m3(cid, m) and not self.m4.handle(cid, m) and not self.training.handle(cid, m):
                    self.handle_layout(cid, m)
            except Exception as exc:
                traceback.print_exc()
                self.error(str(exc), cid)

    def pump(self, only_ping: bool = False) -> None:
        for cid in self.tr.joined():
            self.tr.send_reliable(self.hello, cid)
            self.send(P.msg(P.K_CATALOG, **self.catalog, device=self.device), cid)
            if self.sess is not None and not only_ping:
                sm = self.sess.session_message()
                self.send(P.msg(P.K_SESSION, gen=self.gen, **sm), cid)
                self.send(P.msg(P.K_TRACK, gen=self.gen, **self.sess.track_message()), cid)
                if self.last_result is not None:
                    self.send(P.msg(P.K_RESULT, gen=self.gen, **self.last_result), cid)
        if only_ping:
            return
        for cid, m in self.tr.poll():
            err = P.check_client(m)
            if err:
                self.error(err, cid)
                continue
            try:
                self.handle(cid, m)
            except Exception as exc:
                traceback.print_exc()
                self.error(f"명령을 처리하지 못했습니다: {type(exc).__name__}: {exc}", cid,
                           op=str(m.get("op") or "") if m.get("k") == P.K_REQ else "")

    # ------------------------------------------------------------------ 상태
    def send_state(self, force: bool = False) -> None:
        now = time.perf_counter()
        if not force and now - self.last_frame_wall < 1.0 / 40.0:
            return
        self.last_frame_wall = now
        self.seq += 1
        s = self.sess
        if s is None:
            self.send(P.state_frame(gen=self.gen, seq=self.seq, t=0.0, rt=0.0, status=self.status, cars=[], scans=[]),
                      reliable=False)
            return
        snap = s.engine.snapshot()
        plan = s.plan_message(snap)
        cars = s.car_states(snap) if hasattr(s, "car_states") else [s.car_state(snap)]
        fr = P.state_frame(gen=self.gen, seq=self.seq, t=s.t, rt=self.rt if self.status == "running" else 0.0,
                           status=self.status, cars=cars, scans=[s.scan_message(snap)])
        if hasattr(s, "race_info"):                      # 본선: 목표 바퀴·간격·보는 차·판정
            fr["race"] = s.race_info()
        fr.update(t_left=s.t_left(), duration_s=s.r["duration_s"], remove_at_s=s.r["remove_at_s"],
                  boxes_on=bool(s.engine.boxes_on), boxes=s.engine.box_poses(), alive=list(s.alive), speed=self.speed,
                  plan=plan if plan is not None else None, device=self.device)
        self.send(fr, reliable=False)

    def tick(self) -> None:
        """진행 중이면 배속에 맞춰 몇 주기를 돌리고, 상태 프레임을 보낸다."""
        s = self.sess
        self.m4.tick()
        self.training.tick()
        self.stages.flush()                    # 뒤 스레드(원격 읽기·내려받기)가 쌓은 단계 알림
        if self.status != "running" or s is None:
            self.send_state()
            return
        now = time.perf_counter()
        w0, s0 = self.anchor
        target = s.t + 0.025 if self.speed <= 0 else s0 + (now - w0) * self.speed
        budget_end = now + 0.030
        n = 0
        while s.t < target - 1e-9 and not s.done:
            fj = None
            if self._first_pending:            # (11-30) 출발(또는 처음부터) 뒤 첫 제어 주기: "출발" 일 하나
                self._first_pending = False
                fj = self.stages.begin("start", gen=self.gen, key="start|" + str(getattr(s, "format", "qualifier")))
                fj.step("first_step")
            a = time.perf_counter()
            try:
                evs = s.step()
            except Exception as exc:
                if fj is not None:
                    fj.finish(ok=False, error=f"{type(exc).__name__}: {exc}")
                raise
            for ev in evs:
                ev = dict(ev)
                kind = ev.pop("type")
                self.send(P.event(kind, gen=self.gen, **ev))
            if fj is not None:
                fj.finish(ok=True)
            self.step_ms.append((time.perf_counter() - a) * 1e3)
            n += 1
            if time.perf_counter() > budget_end:
                break
        if self.speed > 0 and s.t < target - 0.25:          # 따라잡지 않는다(폭주 방지): 지금부터 다시 센다
            self.anchor = (time.perf_counter(), s.t)
        if now - self.win[0] >= 1.0:
            self.rt = (s.t - self.win[1]) / (now - self.win[0])
            self.win = (now, s.t)
        # 상태 프레임: 주기를 돌린 tick마다 보내되 60 Hz를 넘지 않게(11-30: 배속 > 1에서 주기마다 스냅샷·직렬화·기록을 하던 것;
        # 실시간 1배는 주기 간격 25 ms > 16.7 ms라 그대로 주기마다 한 장)
        self.send_state(force=n > 0 and time.perf_counter() - self.last_frame_wall >= FRAME_MIN_S)
        if s.done:
            self.finish()


def _box(b: dict) -> dict:
    from .boxes import clean_box
    return clean_box(b)


def _public(doc: dict) -> dict:
    return {k: v for k, v in doc.items() if not k.startswith("_")}


def LY_bank_count(lay: dict) -> int:
    from . import layouts as LY
    n = 0
    if lay.get("saved"):
        try:
            n = LY.bank_count(lay["saved"]["bank"])
        except Exception:
            n = 0
        if n > 0:
            return n
    # (새 저장소) 저장된 배치 은행이 이 PC에 없으면 무작위 배치(번호 = 씨앗, 화면은 '저장 배치 없음'을 붙임)
    return 999 if lay.get("random") else 0


def wire_ack(m: dict, op: str) -> dict:
    return P.ack(m.get("seq", 0), op, True)


def main_m1(a) -> int:
    tr = transports.make("tcp", a.host, a.port)
    tr.start()
    srv = RaceServer(tr, a.device, record=not a.no_record)
    gpu = ""
    if a.device.startswith("cuda"):
        import torch
        gpu = torch.cuda.get_device_name(0)
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    print("TENTH_SERVER_READY " + json.dumps({"mode": "m1", "transport": "tcp", "host": a.host, "port": a.port,
                                              "pid": os.getpid(), "device": a.device, "gpu": gpu,
                                              "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                                              "courses": len(srv.catalog["courses"]), "drivers": len(srv.catalog["drivers"])},
                                             ensure_ascii=False), flush=True)
    # (11-30 sim-stage) READY 뒤 뒤 스레드로 미리 준비(모듈·CUDA·물리 커널 컴파일, preload.py): 첫 세션이 그만큼 짧아진다
    srv.start_preload()
    if a.spec:
        srv.start_session(json.loads(a.spec), a.autostart)
    t_end = time.perf_counter() + a.duration if a.duration > 0 else None
    t_stats = time.perf_counter()
    while not stop["flag"]:
        if t_end is not None and time.perf_counter() >= t_end:
            break
        srv.pump()
        try:
            srv.tick()
        except Exception as exc:          # 한 주기의 오류가 서버를 끝내지 않게: 세션을 멈추고 알린다
            traceback.print_exc()
            srv.status = "paused"
            srv.error(f"진행 중 오류로 멈췄습니다: {type(exc).__name__}: {exc}")
        if a.stats_every > 0 and time.perf_counter() - t_stats >= a.stats_every and srv.sess is not None:
            t_stats = time.perf_counter()
            sm = sorted(srv.step_ms) or [0.0]
            print("TENTH_STATS " + json.dumps({"t_sim": round(srv.sess.t, 2), "rt": round(srv.rt, 3), "status": srv.status,
                                               "speed": srv.speed, "step_ms_med": round(sm[len(sm) // 2], 2),
                                               "step_ms_mean": round(float(np.mean(sm)), 2),
                                               "clients": len(tr.clients), "dropped": tr.dropped()}), flush=True)
            srv.step_ms.clear()
        if srv.status != "running":
            time.sleep(0.01)
        else:
            time.sleep(0.0005)
        if a.exit_after_result and srv.status == "finished":
            time.sleep(1.0)
            break
    if srv.sess is not None:
        srv.sess.close()
    tr.close()
    print("TENTH_SERVER_BYE", flush=True)
    return 0


def main_spike(a) -> int:
    from .session import SimSession
    t_boot = time.perf_counter()
    sess = SimSession(a.track, n_cars=a.cars, ftg_max_speed=a.ftg_speed, compile_cpu=a.compile, threads=a.threads)
    if a.compile:
        sess.step(); sess.reset()
    t0 = time.perf_counter()
    track_payload = wire.packb(sess.track_message())
    geom_ms = (time.perf_counter() - t0) * 1e3
    tr = transports.make(a.transport, a.host, a.port)
    tr.start()
    rec = Recorder(a.record) if a.record else None
    hello = wire.packb(P.hello("tenth-sim", 1.0 / sess.control_dt, a.transport, track=a.track, cars=a.cars,
                               pid=os.getpid()))
    if rec:
        rec.write(hello); rec.write(track_payload)
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    print("TENTH_SERVER_READY " + json.dumps({
        "mode": "spike", "transport": a.transport, "host": a.host, "port": a.port, "pid": os.getpid(),
        "boot_s": round(time.perf_counter() - t_boot, 2), "track_bytes": len(track_payload),
        "geometry_ms": round(geom_ms, 1)}), flush=True)
    status = "running" if a.autostart else "ready"
    seq = 0
    dt = sess.control_dt
    t_next = time.perf_counter()
    t_end = time.perf_counter() + a.duration if a.duration > 0 else None
    win_wall, win_sim, step_ms = time.perf_counter(), sess.t, []
    rt = 1.0
    t_stats = time.perf_counter()
    while not stop["flag"]:
        now = time.perf_counter()
        if t_end is not None and now >= t_end:
            break
        for cid in tr.joined():
            tr.send_reliable(hello, cid)
            tr.send_reliable(track_payload, cid)
        for cid, m in tr.poll():
            err = P.check_client(m)
            if err:
                tr.send_reliable(wire.packb(P.msg(P.K_ERROR, note=err)), cid)
                continue
            if m["k"] == P.K_CMD:
                op = m["op"]
                if op in ("start", "resume"):
                    status = "running"
                elif op == "pause":
                    status = "paused"
                elif op in ("stop", "end"):
                    status = "stopped"
                elif op == "reset":
                    sess.reset()
                    status = "ready"
                tr.send_reliable(wire.packb(P.ack(m.get("seq", 0), op)), cid)
        if status == "running":
            a0 = time.perf_counter()
            sess.step()
            step_ms.append((time.perf_counter() - a0) * 1e3)
            for ev in sess.events:
                p = wire.packb(P.event(ev.pop("type"), gen=sess.gen, **ev))
                tr.send_reliable(p)
                if rec:
                    rec.write(p)
            sess.events.clear()
        if now - win_wall >= 1.0:
            rt = (sess.t - win_sim) / (now - win_wall) if status == "running" else 0.0
            win_wall, win_sim = now, sess.t
        seq += 1
        frame = wire.packb(P.state_frame(gen=sess.gen, seq=seq, t=sess.t, rt=rt, status=status,
                                         cars=sess.cars(), scans=sess.scans([sess.focus])))
        tr.send_state(frame)
        if rec:
            rec.write(frame)
        if a.stats_every > 0 and now - t_stats >= a.stats_every:
            t_stats = now
            sm = sorted(step_ms) if step_ms else [0.0]
            print("TENTH_STATS " + json.dumps({
                "t_sim": round(sess.t, 2), "rt": round(rt, 3), "status": status,
                "step_ms_med": round(sm[len(sm) // 2], 2), "frame_bytes": len(frame),
                "frames_sent": tr.frames_sent, "dropped": tr.dropped(), "clients": len(tr.clients),
                "laps": [c["lap"] for c in sess.cars()], "best": [c["best_lap"] for c in sess.cars()]}), flush=True)
            step_ms.clear()
        t_next += dt
        sl = t_next - time.perf_counter()
        if sl > 0:
            time.sleep(sl)
        else:
            t_next = time.perf_counter()
    tr.close()
    if rec:
        rec.close()
    print("TENTH_SERVER_BYE", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m f1sim.server", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spike", action="store_true", help="2026-11-28 스파이크 서버(Korea 2026 + FTG)")
    ap.add_argument("--device", default="cuda", help="M1: cuda | cpu")
    ap.add_argument("--spec", default="", help="M1: 시작하자마자 만들 세션 구성(JSON)")
    ap.add_argument("--exit-after-result", action="store_true")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--track", default="real/korea26")
    ap.add_argument("--cars", type=int, default=1)
    ap.add_argument("--transport", default="tcp", choices=("tcp", "ws", "udp", "shm"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=47800)
    ap.add_argument("--autostart", action="store_true", help="앱의 start 명령 없이 바로 달린다")
    ap.add_argument("--ftg-speed", type=float, default=6.0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--duration", type=float, default=0.0, help="이 시간(초, 벽시계) 뒤 스스로 끝남. 0 = 무한")
    ap.add_argument("--record", default="")
    ap.add_argument("--stats-every", type=float, default=5.0)
    a = ap.parse_args(argv)
    if a.spike:
        return main_spike(a)
    # (새 저장소) 코스 지도는 library에서 먼저(등록부 지도·하위 모듈 지도의 사본). 지도 모듈을 쓰는 무엇보다 먼저
    from . import data_paths
    data_paths.setup()
    import torch
    torch.set_num_threads(max(1, int(a.threads)))
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        print("TENTH_WARN CUDA를 쓸 수 없어 CPU로 돕니다", flush=True)
        a.device = "cpu"
    return main_m1(a)


if __name__ == "__main__":
    sys.exit(main())
