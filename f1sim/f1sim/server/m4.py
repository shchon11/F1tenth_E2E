"""M4 요청 처리: 호스 편집(hoses_get / hoses_check / course_save / course_delete), 새 코스(course_gen),
bag에서 가져오기(bag_* — `bag_import.py`).

앱 -> 서버  req {op: hoses_get, course}                   -> hoses {course, doc, check}: 코스의 호스 선(대회 코스는 지도에서 뽑음)
            req {op: hoses_check, course?, doc, seq, full?} -> hose_check {seq, check}: 그리는 동안(빠른 검사) / full = 최소 반지름까지
            req {op: course_save, course?, doc, name}      -> course_saved {id, name, check} + catalog. course가 사용자 코스면 덮어씀,
                                                              대회 코스면 새 코스(원본 보존)
            req {op: course_delete, course}                -> catalog (사용자 코스만)
            req {op: course_gen, params, seed}             -> course_gen {doc, check, stats, seed}: 무작위 트랙(`course_gen.py`)
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import traceback

import numpy as np

from . import protocol as P
from .library import DATA_ROOT, LibraryError

CACHE = os.path.join(DATA_ROOT, "cache", "hoses")
EXTRACT_VERSION = "m4-4"


@contextlib.contextmanager
def _null():
    yield None


class M4:
    def __init__(self, srv):
        self.srv = srv
        self.hints = {}            # 코스 id -> 중심선(호스를 고친 뒤 새 중심선이 같은 고리를 고르게)
        self.bag = None

    # ------------------------------------------------------------------ 호스 선
    def _extract(self, course: dict) -> dict:
        from . import hoses as HS
        key = hashlib.md5(repr((course["track"], course.get("updated"), EXTRACT_VERSION)).encode()).hexdigest()[:12]
        path = os.path.join(CACHE, f"{course['id']}-{key}.json")
        if os.path.isfile(path):
            try:
                with open(path) as f:
                    return json.load(f)
            except Exception:
                pass
        tr = self.srv.courses.track(course)
        doc = HS.extract_from_track(tr, HS.HOSE_D)
        try:
            os.makedirs(CACHE, exist_ok=True)
            with open(path + ".tmp", "w") as f:
                json.dump(doc, f)
            os.replace(path + ".tmp", path)
        except OSError:
            pass
        return doc

    def hoses_doc(self, course: dict) -> dict:
        from . import hoses as HS
        if course.get("hose_doc"):
            hd = course["hose_doc"]
            doc = {"floor": hd["floor"], "direction": hd.get("direction", course.get("direction", "ccw")),
                   "hoses": [dict(h) for h in hd["hoses"]]}
        else:
            doc = self._extract(course)
        tr = self.srv.courses.track(course)
        cl = np.asarray(tr.centerline, float)
        self.hints[course["id"]] = cl
        doc["direction"] = "ccw" if HS._area(cl) > 0 else "cw"
        st = self.srv.courses.start(course)
        doc["start"] = {"x": round(float(st["x"]), 3), "y": round(float(st["y"]), 3)}
        return HS.clean_doc(doc)

    def handle(self, cid, m: dict) -> bool:
        from . import hoses as HS
        from . import course_store as CS
        op = m["op"]
        srv = self.srv
        if op == "hoses_get":
            course = srv.lib.get("course", str(m.get("course") or ""))
            doc = self.hoses_doc(course)
            chk = HS.check(doc, hint=self.hints.get(course["id"]))
            srv.send(P.msg("hoses", course=course["id"], doc=doc, check=chk, user=bool(course.get("user")),
                           d=HS.HOSE_D, min_bend_m=HS.MIN_BEND_R), cid)
        elif op == "hoses_check":
            doc = dict(m.get("doc") or {})
            key = str(m.get("course") or "")
            chk = HS.check(doc, hint=self.hints.get(key), full=bool(m.get("full")))
            srv.send(P.msg("hose_check", course=key, seq=m.get("seq"), check=chk), cid)
        elif op == "course_save":
            doc = dict(m.get("doc") or {})
            key = str(m.get("course") or "")
            based = ""
            if key:
                try:
                    c0 = srv.lib.get("course", key)
                    based = c0["id"] if not c0.get("user") else str(c0.get("based_on") or "")
                except LibraryError:
                    key = ""
            saved = CS.save_hoses(srv.lib, doc, str(m.get("name") or ""), ident=key, based_on=based,
                                  hint=self.hints.get(key), how=str(m.get("how") or "drawn"))
            chk = saved.pop("_check")
            self.reload()
            self.hints[saved["id"]] = self.hints.get(key)
            print("TENTH_COURSE_SAVED " + json.dumps({"id": saved["id"], "name": saved["name"], "based_on": saved.get("based_on"),
                                                     "check": saved["check"]}, ensure_ascii=False), flush=True)
            srv.send(P.msg(P.K_CATALOG, **srv.catalog, device=srv.device), cid)
            srv.send(P.msg("course_saved", id=saved["id"], name=saved["name"], check=chk, was=key), cid)
        elif op == "course_delete":
            CS.delete(srv.lib, str(m.get("course") or ""))
            self.reload()
            srv.send(P.msg(P.K_CATALOG, **srv.catalog, device=srv.device), cid)
        elif op == "course_gen":
            from . import course_gen as CG
            from . import stages as ST
            params = dict(m.get("params") or {})
            seed = int(m.get("seed") or 0)
            # (11-30) 단계: 무작위 트랙 찾기(시도 수 비율) -> 차가 돌 수 있는지 보기 -> 호스 검사. 실패하면 일이 ok false로 끝남
            hub = getattr(srv, "stages", None)
            job = hub.begin("course_gen", cid=cid, key="course_gen") if hub is not None else None
            with (job.active() if job is not None else _null()):
                g = CG.generate(params, seed)
                self.hints["_new"] = g["centerline"]
                ST.step("check")
                chk = HS.check(g["doc"], hint=g["centerline"])
            if job is not None:
                job.finish(ok=True, tries=int(g["tries"]))
            srv.send(P.msg("course_gen", doc=g["doc"], check=chk, stats=g["stats"], seed=seed, params=g["params"],
                           tries=g["tries"]), cid)
        elif op.startswith("bag_"):
            from . import bag_import as BI
            if self.bag is None:
                self.bag = BI.BagJobs(srv)
            return self.bag.handle(cid, m)
        else:
            return False
        return True

    def tick(self) -> None:
        if self.bag is not None:
            try:
                self.bag.poll()
            except Exception:
                traceback.print_exc()

    def reload(self) -> None:
        """코스 파일이 바뀌었을 때: 목록·자료를 다시 읽고, 쥐고 있던 지도를 놓는다(같은 이름의 옛 판이 남지 않게)."""
        from .library import Library
        srv = self.srv
        srv.courses.release()
        srv.lib = Library()
        srv.courses.lib = srv.lib
        srv.courses._mem.clear()
        srv.catalog = srv.lib.catalog()
