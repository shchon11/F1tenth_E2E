"""코스 서비스(M2): 코스마다 지도(매끄러운 판) 한 벌, 고정 출발선, 화면용 기하(관·벽·바닥·윤곽·중심선), 재는 값(길이·최소 폭·크기).

- 출발선은 코스의 고정값이다. 코스 파일의 `start: {x, y}`(편집 화면에서 옮긴 자리)를 중심선에 투영한 곳.
  없으면 중심선 s = 0에서 가장 가까운, 곧고(앞뒤 1.5 m 방향 차이 < 15°) 선분이 양쪽 벽에 닿는 곳(`quali.place_gate_s`).
  M1은 상자 배치마다 출발선을 옮겼다. 이제 배치가 출발 자리와 겹치면 검사가 "막힘"으로 알린다(`boxes.Checker`).
- 메모리(11-29 측정): ICCAS 2025의 1.25 cm 지도 한 벌이 약 150~220 MB다. 코스를 넘겨 볼 때마다 지도를 쥐고 있으면
  쌓이므로, 화면용 기하는 디스크 캐시(`<DATA>/cache/course/`)에 두고 지도는 지금 코스 하나만 메모리에 둔다.
"""
from __future__ import annotations

import hashlib
import math
import os
import pickle
from typing import Dict, Optional

import numpy as np

from .library import DATA_ROOT

CACHE = os.path.join(DATA_ROOT, "cache", "course")
GEOM_VERSION = "m2-1"


def _smooth_heading(cl: np.ndarray, k: int = 6) -> np.ndarray:
    nxt = np.roll(cl, -k, 0)
    prv = np.roll(cl, k, 0)
    t = nxt - prv
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)


def lane_widths(track, step: float = 0.10) -> np.ndarray:
    """중심선을 따라 step마다 차로 폭(양쪽 벽까지 거리의 합) [m]."""
    from ..procedural_obstacles import _lane_halves
    cl = np.asarray(track.centerline, float)
    pts = np.vstack([cl, cl[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(16, int(s[-1] / step))
    q = np.linspace(0.0, s[-1], n, endpoint=False)
    xy = np.stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], 1)
    t = _smooth_heading(xy, k=max(2, int(0.3 / step)))
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    left, right = _lane_halves(track, xy, nrm, limit=4.0)
    return np.asarray(left) + np.asarray(right)


def stats(track, geom: dict) -> dict:
    w = lane_widths(track)
    # 한 점 튐(교차로처럼 법선이 다른 차로로 빠지는 곳)을 빼려고 0.5 m 이동 중앙값의 최솟값
    k = 5
    pad = np.concatenate([w[-k:], w, w[:k]])
    med = np.array([np.median(pad[i:i + 2 * k + 1]) for i in range(len(w))])
    b = geom["content_bounds"]
    return {"length_m": round(float(geom["length_m"]), 1), "min_width_m": round(float(med.min()), 2),
            "size_m": [round(b[2] - b[0], 1), round(b[3] - b[1], 1)]}


def default_start_s(track) -> float:
    from .quali import place_gate_s
    s0 = place_gate_s(track, 0.0, [], 0.0, 0.0, 60.0)
    return float(s0) if s0 is not None else 0.0


def project_s(track, x: float, y: float) -> float:
    cl = np.asarray(track.centerline, float)
    pts = np.vstack([cl, cl[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    a, b = pts[:-1], pts[1:]
    ab = b - a
    p = np.array([x, y])
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
    d = np.linalg.norm(a + ab * t[:, None] - p, axis=1)
    j = int(np.argmin(d))
    return float(s[j] + t[j] * seg[j])


def pose_at(track, sv: float):
    cl = np.asarray(track.centerline, float)
    pts = np.vstack([cl, cl[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    sv = sv % s[-1]
    j = int(np.searchsorted(s, sv, side="right") - 1) % len(cl)
    f = (sv - s[j]) / max(seg[j], 1e-9)
    p = pts[j] + f * (pts[j + 1] - pts[j])
    return float(p[0]), float(p[1]), float(math.atan2(pts[j + 1][1] - pts[j][1], pts[j + 1][0] - pts[j][0]))


def start_pose(course: dict, track, behind_m: float = 1.0) -> dict:
    """{s, x, y, yaw, wl, wr, spawn_x, spawn_y, fixed}: 출발·결승선(계시선)과 그 behind_m 뒤의 출발 자리."""
    from .quali import lane_half_widths
    st = course.get("start") or {}
    fixed = "x" in st and "y" in st
    sv = project_s(track, float(st["x"]), float(st["y"])) if fixed else default_start_s(track)
    x, y, yaw = pose_at(track, sv)
    wl, wr = lane_half_widths(track, x, y, yaw)
    sx, sy, syaw = pose_at(track, sv - behind_m)
    return {"s": sv, "x": x, "y": y, "yaw": yaw, "wl": float(wl), "wr": float(wr), "spawn_x": sx, "spawn_y": sy,
            "spawn_yaw": syaw,
            "behind_m": behind_m, "fixed": fixed}


class Courses:
    """지도·기하·검사기를 코스마다 만들고, 지도는 지금 코스 하나만 쥔다."""

    def __init__(self, lib):
        self.lib = lib
        self._track_key = None
        self._track = None
        self._checker = {}
        self._mem: Dict[str, dict] = {}

    # -------------------------------------------------------------- 지도
    def track(self, course: dict):
        from .. import maps
        name = maps.smooth_name(course["track"])
        if self._track_key != name:
            # 앞 코스 지도를 놓는다(maps의 프로세스 캐시까지): 세션이 쓰는 지도는 세션이 다시 읽는다
            if self._track_key is not None:
                for k in [k for k in list(maps._BASE_CACHE) if k[0] == self._track_key]:
                    maps._BASE_CACHE.pop(k, None)
            self._track = maps.load(name)
            self._track_key = name
            self._checker.clear()
        return self._track

    def release(self) -> None:
        """세션을 만들기 전에: 편집·미리 보기용 지도를 놓는다(세션이 같은 이름으로 다시 읽으면 그 한 벌만 남는다)."""
        from .. import maps
        if self._track_key is not None:
            for k in [k for k in list(maps._BASE_CACHE) if k[0] == self._track_key]:
                maps._BASE_CACHE.pop(k, None)
        self._track = None
        self._track_key = None
        self._checker.clear()

    def car_dims(self) -> dict:
        from ..params import Config
        v = Config().vehicle
        return {"length": float(v.length), "width": float(v.width)}

    def start(self, course: dict, behind_m: float = 1.0) -> dict:
        return start_pose(course, self.track(course), behind_m)

    def checker(self, course: dict, behind_m: float = 1.0):
        from .boxes import Checker
        key = (course["id"], repr(course.get("start")))
        if key not in self._checker:
            cd = self.car_dims()
            self._checker[key] = Checker(self.track(course), cd["width"], self.start(course, behind_m), cd["length"])
        return self._checker[key]

    # -------------------------------------------------------------- 화면용 기하 + 재는 값 (디스크 캐시)
    def _cache_path(self, course: dict) -> str:
        key = hashlib.md5(repr((course["track"], (course.get("duct_diameter") or {}).get("v", 0.30),
                                course.get("start"), GEOM_VERSION, course.get("updated"))).encode()).hexdigest()[:12]
        return os.path.join(CACHE, f"{course['id']}-{key}.pkl")

    def view(self, course: dict) -> dict:
        """화면이 코스를 그리는 데 필요한 것 전부(세션 없이). 처음 한 번 1~3 s, 다음부터 디스크에서."""
        path = self._cache_path(course)
        if path in self._mem:
            return self._mem[path]
        if os.path.isfile(path):
            try:
                with open(path, "rb") as f:
                    v = pickle.load(f)
                self._mem = {path: v}
                return v
            except Exception:
                pass
        from . import course_geometry as CG
        tr = self.track(course)
        g = CG.build(tr, duct_diameter=float((course.get("duct_diameter") or {}).get("v", 0.30)), step=0.04)
        st = start_pose(course, tr)
        cl = np.asarray(tr.centerline, np.float32)
        v = {"hoses": g["hoses"], "walls_poly": g["walls"], "outline": g["outline"], "lane": g["lane"],
             "bounds": g["content_bounds"], "length_m": g["length_m"], "duct_height": float(tr.duct_height),
             "centerline": cl[:: max(1, len(cl) // 600)], "start": st, "stats": stats(tr, g)}
        try:
            os.makedirs(CACHE, exist_ok=True)
            with open(path + ".tmp", "wb") as f:
                pickle.dump(v, f, protocol=4)
            os.replace(path + ".tmp", path)
        except OSError:
            pass
        self._mem = {path: v}
        return v
