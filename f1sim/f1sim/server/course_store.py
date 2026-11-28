"""사용자 코스 저장(M4): 호스 문서(그린 코스·고친 코스·자동 생성) 또는 스캔 지도(bag에서 가져옴) -> `library/courses_user/`.

- 대회 코스 파일과 `library/course_maps/`의 원본은 건드리지 않는다. 고친 대회 코스는 늘 새 코스로 저장한다(based_on에 원래 id).
- 지도 파일 이름에 기하 해시를 붙인다(`<id>-<해시>.yaml`): 같은 코스를 다시 저장해도 이름이 바뀌어, 프로세스 지도 캐시·주행선
  캐시가 옛 모양을 내주지 않는다. 옛 판은 지운다.
- 저장 전 검사(닫힘·폭·최소 반지름)를 코스 파일의 `check`에 남긴다. 닫히지 않은 코스는 저장하지 않는다(달릴 수 없음).
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import time
from typing import Optional

import numpy as np
import yaml

from . import hoses as HS
from . import library as LIBM
from .library import USER_COURSES, USER_MAPS, LibraryError, dump


def _root() -> str:
    return LIBM.user_root()


def _slug(name: str) -> str:
    s = re.sub(r"[^0-9A-Za-z가-힣_-]+", "-", name.strip()).strip("-").lower()
    return s[:40] or "course"


def _check_name(lib, name: str, ident: str) -> str:
    name = str(name or "").strip()
    if not name:
        raise LibraryError("코스 이름이 비었습니다")
    if len(name) > 40:
        raise LibraryError("코스 이름은 40자까지입니다")
    for c in lib.courses:
        if c["name"] == name and c["id"] != ident:
            raise LibraryError(f"같은 이름의 코스가 있습니다: {name}")
    return name


def _new_id(lib, name: str) -> str:
    base = "u-" + _slug(name)
    ids = {c["id"] for c in lib.courses}
    ident, k = base, 2
    while ident in ids or os.path.exists(os.path.join(_root(), USER_COURSES, f"{ident}.course.yaml")):
        ident = f"{base}-{k}"
        k += 1
    return ident


def _write_course(ident: str, doc: dict) -> str:
    d = os.path.join(_root(), USER_COURSES)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{ident}.course.yaml")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(dump(doc))
    os.replace(path + ".tmp", path)
    return path


def _prev(lib, ident: str) -> Optional[dict]:
    for c in lib.courses:
        if c["id"] == ident and c.get("user"):
            return c
    return None


def save_hoses(lib, doc: dict, name: str, ident: str = "", based_on: str = "", hint=None, how: str = "drawn") -> dict:
    """호스 문서 -> 사용자 코스. ident가 사용자 코스면 덮어쓰고, 비었거나 대회 코스면 새 코스. 돌려주는 것: 코스 파일 내용."""
    doc = HS.clean_doc(doc)
    prev = _prev(lib, ident) if ident else None
    if prev is None:
        ident = ""
    name = _check_name(lib, name, ident)
    chk = HS.check(doc, hint=hint, full=True)
    if not chk["closed"]:
        raise LibraryError(f"저장하지 못했습니다: {chk['reason']}")
    b = HS.build(doc, hint=hint)
    if not ident:
        ident = _new_id(lib, name)
    h = HS.doc_hash(doc)
    folder = os.path.join(_root(), USER_MAPS, ident)
    stem = f"{ident}-{h}"
    for old in glob.glob(os.path.join(folder, "*")):
        if not os.path.basename(old).startswith(stem):
            os.remove(old)
    HS.write_map(b, folder, stem)
    ds = [hh["d"] for hh in doc["hoses"]] or [HS.HOSE_D]
    st = doc.get("start")
    if st is None:
        cl = b["centerline"]
        st = {"x": round(float(cl[0, 0]), 3), "y": round(float(cl[0, 1]), 3)}
    now = round(time.time(), 1)
    out = {
        "schema": "tenth.course/1", "id": ident, "name": name,
        "summary": "", "order": 100,
        "track": os.path.join(USER_MAPS, ident, stem + ".yaml"),
        "walls": "smooth",
        "duct_diameter": {"v": float(np.median(ds)), "u": "m", "src": "assumed",
                          "note": "그린 호스 굵기(호스 선 문서의 d). 차와 LiDAR가 닿는 면은 호스 겉면"},
        "direction": doc["direction"],
        "start": {"x": st["x"], "y": st["y"], "behind_m": 1.0},
        "sectors": 3,
        "made": how, "based_on": based_on or (prev or {}).get("based_on", ""),
        "created": (prev or {}).get("created", now), "updated": now,
        "hose_doc": {"floor": doc["floor"], "direction": doc["direction"],
                     "hoses": [{"pts": hh["pts"], "closed": hh["closed"], "d": hh["d"]} for hh in doc["hoses"]]},
        "check": {"closed": True, "length_m": chk["length_m"], "min_width_m": chk["min_width_m"],
                  "narrow": len(chk["narrow"]), "radius_m": chk.get("radius_m"), "radius_need_m": chk.get("radius_need_m"),
                  "radius_ok": chk.get("radius_ok")},
        "layouts": {"random": {"refline": "centerline",
                               "note": "중심선 위에 구간마다 하나씩 무작위로 놓음. 지나갈 수 있는지는 검사하지 않음."}},
        "trained_here": [],
    }
    _write_course(ident, out)
    out["_check"] = chk
    return out


def save_scan(lib, yaml_path: str, centerline: np.ndarray, name: str, direction: str, start_xy, source: dict,
              place: Optional[dict] = None) -> dict:
    """스캔 지도(bag에서 가져와 정리한 판) -> 사용자 코스. 지도 파일을 코스 폴더로 복사하고 중심선 csv를 옆에 둔다."""
    name = _check_name(lib, name, "")
    ident = _new_id(lib, name)
    folder = os.path.join(_root(), USER_MAPS, ident)
    os.makedirs(folder, exist_ok=True)
    with open(yaml_path) as f:
        meta = yaml.safe_load(f)
    img = meta["image"] if os.path.isabs(meta["image"]) else os.path.join(os.path.dirname(yaml_path), meta["image"])
    ext = os.path.splitext(img)[1]
    shutil.copyfile(img, os.path.join(folder, ident + ext))
    meta["image"] = ident + ext
    with open(os.path.join(folder, ident + ".yaml"), "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    cl = HS.resample(np.asarray(centerline, float), True, HS._length(np.asarray(centerline, float)) / 800)
    np.savetxt(os.path.join(folder, ident + "_centerline.csv"), cl, delimiter=",", header="x_m,y_m", comments="# ",
               fmt="%.4f")
    now = round(time.time(), 1)
    out = {
        "schema": "tenth.course/1", "id": ident, "name": name, "summary": "", "order": 100,
        "track": os.path.join(USER_MAPS, ident, ident + ".yaml"),
        "walls": "smooth",
        "duct_diameter": {"v": 0.30, "u": "m", "src": "assumed",
                          "note": "스캔에 보이는 호스 겉면만으로는 굵기를 모름. 차와 LiDAR가 닿는 면은 스캔된 벽 그대로"},
        "direction": direction,
        "start": {"x": round(float(start_xy[0]), 3), "y": round(float(start_xy[1]), 3), "behind_m": 1.0},
        "sectors": 3, "made": "bag", "source": source,
        "created": now, "updated": now,
        "layouts": {"random": {"refline": "centerline",
                               "note": "중심선 위에 구간마다 하나씩 무작위로 놓음. 지나갈 수 있는지는 검사하지 않음."}},
        "trained_here": [],
    }
    if place:
        out["place"] = place
    _write_course(ident, out)
    return out


def set_place(lib, course_id: str, place: dict) -> dict:
    """코스에 딸린 장소 값(그립 하한 등)을 붙이거나 바꾼다. 대회 코스 파일은 건드리지 않으므로 사용자 코스만."""
    c = _prev(lib, course_id)
    if c is None:
        raise LibraryError("장소 값은 사용자 코스에만 붙일 수 있습니다")
    path = os.path.join(_root(), USER_COURSES, f"{course_id}.course.yaml")
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    doc["place"] = place
    doc["updated"] = round(time.time(), 1)
    _write_course(course_id, doc)
    return doc


def delete(lib, course_id: str) -> None:
    c = _prev(lib, course_id)
    if c is None:
        raise LibraryError("대회 코스는 지울 수 없습니다")
    os.remove(os.path.join(_root(), USER_COURSES, f"{course_id}.course.yaml"))
    shutil.rmtree(os.path.join(_root(), USER_MAPS, course_id), ignore_errors=True)
