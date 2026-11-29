"""기록(M3): 지난 세션 목록·결과·지우기·랩 비교. 자료는 `/data/tenth/results/<id>.json`(결과) + `<id>.steps.npz`와
`/data/tenth/replays/<id>.tenthrec`(다시 보기). 세션이 수백 개여도 쓸 만하게 요약을 파일 수정 시각으로 캐시한다(한 번 읽은 결과는
다시 해석하지 않음)."""
from __future__ import annotations

import glob
import json
import os
import re
from typing import Dict, List, Optional

from .library import DATA_ROOT, LibraryError

RESULTS = os.path.join(DATA_ROOT, "results")
REPLAYS = os.path.join(DATA_ROOT, "replays")
_CACHE: Dict[str, tuple] = {}            # path -> (mtime, 요약)


def _dirs(root: Optional[str] = None):
    if root:
        return os.path.join(root, "results"), os.path.join(root, "replays")
    return RESULTS, REPLAYS


def replay_of(rid: str, root: Optional[str] = None) -> str:
    _, rp = _dirs(root)
    p = os.path.join(rp, rid + ".tenthrec")
    if os.path.isfile(p):
        return p
    alt = sorted(glob.glob(os.path.join(rp, rid + "-g*.tenthrec")))
    return alt[-1] if alt else ""


def _when(rid: str) -> str:
    m = re.match(r"(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})", rid)
    return f"{m.group(2)}-{m.group(3)} {m.group(4)}:{m.group(5)}" if m else rid


def summary(doc: dict, path: str, root: Optional[str] = None) -> dict:
    lb = doc.get("labels") or {}
    sp = doc.get("spec") or {}
    sc = doc.get("score") or {}
    rid = str(doc.get("id") or os.path.basename(path)[:-5])
    return {"id": rid, "when": _when(rid), "course": lb.get("course", "—"), "course_id": sp.get("course", ""),
            "driver": lb.get("driver", "—"), "driver_id": sp.get("driver", ""), "car": lb.get("car", "—"),
            "car_id": sp.get("car") or lb.get("car_id", ""), "exec": lb.get("exec_label", ""),
            "best_lap": sc.get("best_lap"), "best_streak": int(sc.get("best_clean_streak", 0) or 0),
            "n_laps": int(doc.get("n_laps", 0) or 0), "contacts": int(doc.get("contacts_counted", 0) or 0),
            "spins": int(doc.get("spins", 0) or 0), "duration_s": doc.get("duration_s"),
            "finished": bool(doc.get("finished", True)), "replay": replay_of(rid, root) != "",
            # (M7-A) 본선: 형식, 상대 드라이버, 승자(0 내 차 | 1 상대 | None 무승부)
            "format": str(doc.get("format", "qualifier")), "driver_b": lb.get("driver_b", ""),
            "winner": doc.get("winner") if doc.get("format") == "head_to_head" else None,
            "laps_target": doc.get("laps_target"),
            # (11-30) 차 설정 지문(시뮬에 들어간 값 묶음)과 세션 씨앗: 그 전 기록에는 없음(빈 글 / None)
            "car_fp": str(doc.get("car_fingerprint") or ""), "seed": doc.get("seed")}


def list_all(root: Optional[str] = None) -> List[dict]:
    res_dir, _ = _dirs(root)
    out = []
    for p in glob.glob(os.path.join(res_dir, "*.json")):
        try:
            mt = os.path.getmtime(p)
        except OSError:
            continue
        hit = _CACHE.get(p)
        if hit is not None and hit[0] == mt:
            s = dict(hit[1])
            s["replay"] = replay_of(s["id"], root) != ""
            out.append(s)
            continue
        try:
            with open(p, encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, ValueError):
            continue
        if doc.get("schema") != "tenth.result/1":
            continue
        s = summary(doc, p, root)
        _CACHE[p] = (mt, s)
        out.append(s)
    out.sort(key=lambda s: s["id"], reverse=True)
    return out


def query(course: str = "", driver: str = "", offset: int = 0, limit: int = 200, root: Optional[str] = None) -> dict:
    """목록(최근 먼저)과 좁혀 보기 값(코스·드라이버 이름 목록, 세션 수 많은 차례)."""
    allr = list_all(root)
    courses: Dict[str, int] = {}
    drivers: Dict[str, int] = {}
    for s in allr:
        courses[s["course"]] = courses.get(s["course"], 0) + 1
        drivers[s["driver"]] = drivers.get(s["driver"], 0) + 1
    sel = [s for s in allr if (not course or s["course"] == course) and (not driver or s["driver"] == driver)]
    return {"total": len(allr), "n": len(sel), "offset": int(offset), "items": sel[int(offset): int(offset) + int(limit)],
            "courses": sorted(courses, key=lambda k: -courses[k]), "drivers": sorted(drivers, key=lambda k: -drivers[k]),
            "course": course, "driver": driver}


def load(rid: str, root: Optional[str] = None) -> dict:
    res_dir, _ = _dirs(root)
    if not re.fullmatch(r"[0-9A-Za-z_.-]+", rid or ""):
        raise LibraryError(f"기록 이름이 틀립니다: {rid!r}")
    p = os.path.join(res_dir, rid + ".json")
    if not os.path.isfile(p):
        raise LibraryError(f"기록 {rid}가 없습니다")
    with open(p, encoding="utf-8") as f:
        doc = json.load(f)
    files = dict(doc.get("files") or {})
    rp = replay_of(rid, root)
    if rp:
        files["replay"] = rp
    else:
        files.pop("replay", None)
    doc["files"] = files
    return doc


def delete(rid: str, root: Optional[str] = None) -> List[str]:
    res_dir, rp_dir = _dirs(root)
    load(rid, root)                                   # 있는지·이름 검사
    gone = []
    for p in [os.path.join(res_dir, rid + ".json"), os.path.join(res_dir, rid + ".steps.npz"),
              os.path.join(rp_dir, rid + ".tenthrec")] + glob.glob(os.path.join(rp_dir, rid + "-g*.tenthrec")):
        if os.path.isfile(p):
            os.remove(p)
            gone.append(p)
            _CACHE.pop(p, None)
    return gone


def _best(doc: dict) -> Optional[dict]:
    laps = doc.get("laps") or []
    if not laps:
        return None
    return min(laps, key=lambda lp: float(lp["time"]))


#: (11-30) 랩 비교의 차 설정 줄: 두 기록의 지문이 같음 / 다름 / 한쪽이라도 없음(지문 전의 기록)
CAR_SETTING_TEXT = {"same": "같음", "diff": "다름", "unknown": "모름"}


def car_setting(fa: str, fb: str) -> dict:
    """두 기록의 차 설정 지문 -> {state: same | diff | unknown, text: 값 칸 글}(이름표는 앱의 '차 설정')"""
    state = "unknown" if not fa or not fb else ("same" if fa == fb else "diff")
    return {"state": state, "text": CAR_SETTING_TEXT[state]}


def compare(a: str, b: str, root: Optional[str] = None) -> dict:
    """두 세션의 최고 랩: 코스 위 선(0.1 s 간격)과 구간 시간 차(b − a). 같은 코스일 때만.
    (11-30) 차 설정: 두 기록의 지문(`car_fingerprint`)이 다르면 '다름', 지문이 없는 옛 기록이 끼면 '모름'."""
    da, db = load(a, root), load(b, root)
    ca, cb = (da.get("spec") or {}).get("course"), (db.get("spec") or {}).get("course")
    if ca != cb:
        raise LibraryError("코스가 다른 두 세션은 비교할 수 없습니다")
    out = {"course": (da.get("labels") or {}).get("course", ""), "course_id": ca, "sides": []}
    for d in (da, db):
        lp = _best(d)
        tx = d.get("track_xy") or {}
        n = int(lp["n"]) if lp else -1
        xs, ys, ls = tx.get("x", []), tx.get("y", []), tx.get("lap", [])
        pts = [[float(xs[i]), float(ys[i])] for i in range(len(xs)) if i < len(ls) and int(ls[i]) == n]
        out["sides"].append({"id": d["id"], "when": _when(str(d["id"])), "driver": (d.get("labels") or {}).get("driver", ""),
                             "car": (d.get("labels") or {}).get("car", ""), "lap": n,
                             "car_fp": str(d.get("car_fingerprint") or ""),
                             "best": float(lp["time"]) if lp else None,
                             "sectors": [float(x) for x in (lp.get("sectors") or [])] if lp else [], "xy": pts})
    sa, sb = out["sides"]
    k = min(len(sa["sectors"]), len(sb["sectors"]))
    out["sector_diff"] = [sb["sectors"][i] - sa["sectors"][i] for i in range(k)]
    out["lap_diff"] = (sb["best"] - sa["best"]) if (sa["best"] is not None and sb["best"] is not None) else None
    out["car_setting"] = car_setting(sa["car_fp"], sb["car_fp"])
    return out
