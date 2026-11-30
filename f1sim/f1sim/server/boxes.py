"""상자 배치(M2): 사람이 편집한 배치 파일, 검사(벽·상자 겹침, 차가 지나갈 틈, 출발 자리), 시뮬 슬롯에 정확한 크기로 쓰기.

배치 파일 `library/layouts/<코스 id>/<배치 id>.layout.yaml` (서버만 읽고 쓴다)
  schema: tenth.layout/1
  id, name, course
  boxes: [{x, y, yaw, w, d, h, on, off}]     # m, rad. on = 놓이는 시각[s](기본 0), off = 치우는 시각:
                                             #   "rule"(기본: 규칙의 치움 시각) | 숫자[s] | "never"
  check: {status: ok|blocked, ...}           # 저장할 때 서버가 쓴 검사 결과(읽을 때 다시 잼)

상자 = 바닥에 놓인 직육면체(가로 w = 상자 자세의 x 방향, 세로 d = y 방향, 높이 h). 그리는 것 = 닿는 것:
`write_slots`가 학습 생성기(`procedural_obstacles.ProceduralObstacles`)의 슬롯 텐서에 그 직사각형의 반평면과 높이를
그대로 쓴다. LiDAR·접촉·출발 거절이 모두 이 텐서를 읽는다(`viewer.prop_layout`과 같은 방법, 크기만 자유).
"""
from __future__ import annotations

import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from .library import LIBRARY, LibraryError, dump

SCHEMA = "tenth.layout/1"
#: 대회장 bag 스캔 지도 4장에서 잰 상자 크기(`procedural_obstacles.REAL_BOX_SHAPES`, 11-23): 0.22~0.36 × 0.18~0.30 m.
#: 빠른 선택은 그 범위의 대표 넷(가장 작은 것, 작은 쪽, 중앙값, 가장 큰 것) + 규정 최대(PM 11-29 확정)
MEASURED_SIZES = [(0.22, 0.18), (0.25, 0.20), (0.29, 0.23), (0.36, 0.30)]
MEASURED_H = 0.30
RULE_MAX = (0.35, 0.32, 0.30)          # 규정 최대 가로 × 세로 × 높이 [m]
LIMITS = {"w": (0.10, 0.45), "d": (0.10, 0.45), "h": (0.10, 0.40)}
MASS_KG = 1.2                          # 골판지 상자(`procedural_obstacles.STYLE_MASS`)
CAR_MARGIN = 0.05                      # 차 폭 양옆 여유 [m]: 틈 = 차 폭 + 2 × 0.05
#: 배치 파일 뿌리(시험이 바꾼다). None = 자료 서비스의 library/
LAYOUT_ROOT: Optional[str] = None


def size_presets() -> List[dict]:
    out = [{"w": w, "d": d, "h": MEASURED_H, "kind": "measured"} for w, d in MEASURED_SIZES]
    out.append({"w": RULE_MAX[0], "d": RULE_MAX[1], "h": RULE_MAX[2], "kind": "rule_max"})
    return out


# ------------------------------------------------------------------ 파일
def layout_dir(course_id: str, root: Optional[str] = None) -> str:
    return os.path.join(root or LAYOUT_ROOT or LIBRARY, "layouts", course_id)


def _slug(name: str) -> str:
    s = re.sub(r"[^0-9A-Za-z가-힣_-]+", "-", name.strip()).strip("-").lower()
    return s[:40] or "layout"


def clean_box(b: dict) -> dict:
    """앱이 보낸 상자 하나를 숫자로 고르고 범위 안으로. 틀리면 LibraryError(한국어)."""
    try:
        out = {"x": float(b["x"]), "y": float(b["y"]), "yaw": float(b.get("yaw", 0.0))}
        for k in ("w", "d", "h"):
            lo, hi = LIMITS[k]
            v = float(b.get(k, {"w": 0.29, "d": 0.23, "h": MEASURED_H}[k]))
            if not math.isfinite(v):
                raise ValueError
            out[k] = round(min(max(v, lo), hi), 3)
        on = b.get("on", 0.0)
        out["on"] = max(0.0, float(on or 0.0))
        off = b.get("off", "rule")
        if off in (None, "", "rule"):
            out["off"] = "rule"
        elif off == "never":
            out["off"] = "never"
        else:
            out["off"] = max(0.0, float(off))
    except (KeyError, TypeError, ValueError):
        raise LibraryError(f"상자 값이 틀렸습니다: {b!r}") from None
    if not all(math.isfinite(out[k]) for k in ("x", "y", "yaw")):
        raise LibraryError(f"상자 자리가 숫자가 아닙니다: {b!r}")
    out["yaw"] = math.atan2(math.sin(out["yaw"]), math.cos(out["yaw"]))
    return out


def validate_doc(doc: dict, fname: str = "?") -> None:
    bad = []
    if doc.get("schema") != SCHEMA:
        bad.append(f"schema가 {SCHEMA!r}이 아닙니다")
    for k in ("id", "name", "course", "boxes"):
        if k not in doc:
            bad.append(f"필수 키 {k!r}가 없습니다")
    if not isinstance(doc.get("boxes", []), list):
        bad.append("boxes는 목록이어야 합니다")
    if bad:
        raise LibraryError(f"{fname}: " + "; ".join(bad))


def list_layouts(course_id: str, root: Optional[str] = None) -> List[dict]:
    d = layout_dir(course_id, root)
    out = []
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".layout.yaml"):
            continue
        try:
            doc = load_layout(course_id, fn[: -len(".layout.yaml")], root)
        except LibraryError:
            continue
        out.append(doc)
    out.sort(key=lambda x: (x.get("created", 0), x["name"]))
    return out


def load_layout(course_id: str, layout_id: str, root: Optional[str] = None) -> dict:
    path = os.path.join(layout_dir(course_id, root), f"{layout_id}.layout.yaml")
    if not os.path.isfile(path):
        raise LibraryError(f"배치 {layout_id!r}가 없습니다")
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    validate_doc(doc, os.path.basename(path))
    doc["boxes"] = [clean_box(b) for b in doc["boxes"]]
    doc["_file"] = path
    return doc


def save_layout(course_id: str, doc: dict, check: Optional[dict] = None, root: Optional[str] = None) -> dict:
    """저장(새 id면 이름에서 만든다). 같은 이름의 다른 배치가 있으면 이름 뒤에 번호를 붙이지 않고 거부한다."""
    name = str(doc.get("name") or "").strip()
    if not name:
        raise LibraryError("배치 이름이 비었습니다")
    if len(name) > 40:
        raise LibraryError("배치 이름은 40자까지입니다")
    boxes = [clean_box(b) for b in doc.get("boxes", [])]
    existing = list_layouts(course_id, root)
    ident = str(doc.get("id") or "")
    for e in existing:
        if e["name"] == name and e["id"] != ident:
            raise LibraryError(f"같은 이름의 배치가 있습니다: {name}")
    if not ident:
        base = _slug(name)
        ident = base
        k = 2
        ids = {e["id"] for e in existing}
        while ident in ids:
            ident = f"{base}-{k}"
            k += 1
    prev = next((e for e in existing if e["id"] == ident), None)
    out = {"schema": SCHEMA, "id": ident, "name": name, "course": course_id,
           "created": (prev or {}).get("created", round(time.time(), 1)), "updated": round(time.time(), 1),
           "boxes": [dict(b) for b in boxes]}
    if check is not None:
        out["check"] = {"status": check["status"], "min_gap_m": check.get("min_gap_m"),
                        "problems": [{"i": p["i"], "kinds": p["kinds"]} for p in check.get("problems", [])]}
    d = layout_dir(course_id, root)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{ident}.layout.yaml")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(dump(out))
    os.replace(tmp, path)
    out["_file"] = path
    return out


def delete_layout(course_id: str, layout_id: str, root: Optional[str] = None) -> None:
    path = os.path.join(layout_dir(course_id, root), f"{layout_id}.layout.yaml")
    if not os.path.isfile(path):
        raise LibraryError(f"배치 {layout_id!r}가 없습니다")
    os.remove(path)


def copy_layout(course_id: str, layout_id: str, root: Optional[str] = None) -> dict:
    src = load_layout(course_id, layout_id, root)
    names = {e["name"] for e in list_layouts(course_id, root)}
    k = 2
    while f"{src['name']} {k}" in names:
        k += 1
    doc = {"name": f"{src['name']} {k}", "boxes": src["boxes"]}
    return save_layout(course_id, doc, src.get("check"), root)


def summary(doc: dict) -> dict:
    """목록에 보낼 것: 이름·상자 수·상태."""
    return {"id": doc["id"], "name": doc["name"], "n": len(doc.get("boxes", [])),
            "status": (doc.get("check") or {}).get("status", "ok")}


# ------------------------------------------------------------------ 시각
def resolve_times(boxes: List[dict], remove_at: Optional[float], duration: float) -> List[dict]:
    """상자마다 실제로 놓이는 시각 on과 치우는 시각 off[s 또는 None(끝까지)]."""
    out = []
    for i, b in enumerate(boxes):
        on = float(b.get("on", 0.0) or 0.0)
        off = b.get("off", "rule")
        if off == "rule":
            off_t = remove_at
        elif off == "never" or off is None:
            off_t = None
        else:
            off_t = float(off)
        if off_t is not None and off_t >= duration:
            off_t = None
        out.append(dict(b, i=i, on=on, off_t=off_t))
    return out


def alive_at(b: dict, t: float) -> bool:
    return t >= float(b["on"]) - 1e-9 and (b.get("off_t") is None or t < float(b["off_t"]) - 1e-9)


# ------------------------------------------------------------------ 기하
def corners(b: dict) -> np.ndarray:
    """(4, 2) 꼭짓점, 반시계."""
    hw, hd = 0.5 * float(b["w"]), 0.5 * float(b["d"])
    c, s = math.cos(float(b["yaw"])), math.sin(float(b["yaw"]))
    loc = np.array([[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd]])
    R = np.array([[c, -s], [s, c]])
    return loc @ R.T + np.array([float(b["x"]), float(b["y"])])


def _sat_overlap(a: np.ndarray, b: np.ndarray, gap: float = 0.0) -> bool:
    """두 볼록 다각형이 겹치는지(분리축). gap > 0이면 그만큼 떨어져 있지 않아도 겹침으로 본다."""
    for poly in (a, b):
        e = np.roll(poly, -1, 0) - poly
        for n in np.stack([e[:, 1], -e[:, 0]], 1):
            n = n / max(np.linalg.norm(n), 1e-12)
            pa, pb = a @ n, b @ n
            if pa.max() + gap <= pb.min() or pb.max() + gap <= pa.min():
                return False
    return True


def _raster(track, polys: List[np.ndarray], res: float) -> np.ndarray:
    """다각형들을 지도 격자(res, 지도 원점)에 칠한다."""
    from skimage.draw import polygon as _poly
    H = int(math.ceil(track.occupancy.shape[0] * float(track.resolution) / res))
    W = int(math.ceil(track.occupancy.shape[1] * float(track.resolution) / res))
    out = np.zeros((H, W), bool)
    ox, oy = float(track.origin[0]), float(track.origin[1])
    for p in polys:
        rr, cc = _poly((p[:, 1] - oy) / res, (p[:, 0] - ox) / res, shape=(H, W))
        out[rr, cc] = True
    return out


class Checker:
    """한 코스의 검사기: 막힌 칸(벽) 격자를 2.5 cm로 한 번 만들어 두고, 배치마다 상자를 칠해 다시 잰다."""

    RES = 0.025

    def __init__(self, track, car_width: float, start: Dict[str, float], car_length: float = 0.55):
        from scipy import ndimage
        self.track = track
        occ = np.asarray(track.occupancy, bool)
        f = max(1, int(round(self.RES / float(track.resolution))))
        self.res = float(track.resolution) * f
        H, W = occ.shape[0] // f, occ.shape[1] // f
        self.occ = occ[:H * f, :W * f].reshape(H, f, W, f).any(axis=(1, 3))
        self.ox, self.oy = float(track.origin[0]), float(track.origin[1])
        self.half = 0.5 * float(car_width) + CAR_MARGIN
        self.need_gap = float(car_width) + 2 * CAR_MARGIN
        self.start = dict(start)
        self.car_length = float(car_length)
        self._ndi = ndimage
        cl = np.asarray(track.centerline, float)
        self.cl = cl
        seg = np.linalg.norm(np.diff(np.vstack([cl, cl[:1]]), axis=0), axis=1)
        self.cl_s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        self.L = float(seg.sum())

    def _cell(self, x, y):
        return int(math.floor((y - self.oy) / self.res)), int(math.floor((x - self.ox) / self.res))

    def start_footprint(self, st: Optional[Dict[str, float]] = None) -> np.ndarray:
        """출발 자리의 차(출발선 뒤 behind, 차 길이 × 폭) 다각형. st = 다른 출발 자리(1대1의 상대), 없으면 내 출발 자리."""
        st = st or self.start
        b = {"x": st["spawn_x"], "y": st["spawn_y"], "yaw": st.get("spawn_yaw", st["yaw"]), "w": self.car_length + 0.10,
             "d": 2 * self.half}
        return corners(b)

    def check(self, boxes: List[dict], other_starts: Tuple[Dict[str, float], ...] = ()) -> dict:
        """상자마다 문제(wall 벽과 겹침, box 다른 상자와 겹침, start 출발 자리, gap 차가 지나갈 틈 없음)와 배치 상태.
        출발 자리 = 차가 서는 자리(차 크기)만: 예선은 내 차 하나, 1대1은 other_starts(상대 출발 자리)도. 그 밖의 거리 규칙은 없다."""
        feet = [self.start_footprint()] + [self.start_footprint(s) for s in other_starts if s]
        problems: Dict[int, set] = {}
        polys = [corners(b) for b in boxes]
        H, W = self.occ.shape
        for i, p in enumerate(polys):
            one = _raster(self.track, [p], self.res)[:H, :W]
            if (one & self.occ).any():
                problems.setdefault(i, set()).add("wall")
            for j in range(i):
                if _sat_overlap(p, polys[j]):
                    problems.setdefault(i, set()).add("box")
                    problems.setdefault(j, set()).add("box")
            if any(_sat_overlap(p, f) for f in feet):
                problems.setdefault(i, set()).add("start")
        ok, gap = self._passable(polys)
        if not ok:
            # 어느 상자가 길을 막나: 하나씩 빼 보고 지나갈 수 있게 되는 상자
            blockers = [i for i in range(len(polys)) if self._passable(polys[:i] + polys[i + 1:])[0]]
            for i in (blockers or range(len(polys))):
                problems.setdefault(i, set()).add("gap")
        status = "blocked" if problems else "ok"
        return {"status": status, "min_gap_m": gap, "need_gap_m": round(self.need_gap, 3),
                "problems": [{"i": i, "kinds": sorted(k)} for i, k in sorted(problems.items())]}

    def _passable(self, polys: List[np.ndarray]) -> Tuple[bool, Optional[float]]:
        """차 중심이 갈 수 있는 곳(막힌 곳에서 차 폭의 반 + 여유보다 먼 칸)이 출발선을 끊었을 때 앞뒤로 이어지는지.
        고리를 출발선에서 한 번 자르면 띠가 된다. 띠의 양 끝이 이어져 있으면 한 바퀴를 돌 수 있다."""
        ndi = self._ndi
        H, W = self.occ.shape
        blocked = self.occ.copy()
        if polys:
            blocked |= _raster(self.track, polys, self.res)[:H, :W]
        edt = ndi.distance_transform_edt(~blocked) * self.res
        free = edt > self.half
        # 출발선(차로를 가로지르는 선분)을 막는다
        st = self.start
        t = np.array([math.cos(st["yaw"]), math.sin(st["yaw"])])
        n = np.array([-t[1], t[0]])
        c = np.array([st["x"], st["y"]])
        cut = np.zeros_like(free)
        for w in np.arange(-st["wr"] - 0.2, st["wl"] + 0.2, self.res * 0.5):
            for a in (-self.res, 0.0, self.res):
                q = c + w * n + a * t
                i, j = self._cell(q[0], q[1])
                if 0 <= i < H and 0 <= j < W:
                    cut[i, j] = True
        lab, _ = ndi.label(free & ~cut)

        def labels_at(offset):
            out = set()
            for w in np.arange(-st["wr"], st["wl"], self.res):
                q = c + w * n + offset * t
                i, j = self._cell(q[0], q[1])
                if 0 <= i < H and 0 <= j < W and lab[i, j] > 0:
                    out.add(int(lab[i, j]))
            return out
        ahead = labels_at(0.12)
        behind = labels_at(-0.12)
        ok = bool(ahead & behind)
        # 가장 좁은 틈: 상자 둘레에서 잰 차로 폭(벽·상자 사이 빈 곳의 지름) — 상자가 있는 곳만
        gap = None
        if polys:
            free_all = ~blocked
            dist = edt
            gaps = []
            for p in polys:
                cx, cy = p.mean(0)
                r = 0.5 * float(np.max(np.linalg.norm(p - p.mean(0), axis=1))) + 0.6
                i0, j0 = self._cell(cx - r, cy - r)
                i1, j1 = self._cell(cx + r, cy + r)
                sub = dist[max(0, i0):min(H, i1 + 1), max(0, j0):min(W, j1 + 1)]
                sub_free = free_all[max(0, i0):min(H, i1 + 1), max(0, j0):min(W, j1 + 1)]
                if sub.size and sub_free.any():
                    # 상자 옆을 지나는 길의 가장 넓은 지름의 근사: 그 주변 빈 칸 거리의 최댓값 × 2
                    gaps.append(2.0 * float(sub[sub_free].max()))
            gap = round(min(gaps), 3) if gaps else None
        return ok, gap


# ------------------------------------------------------------------ 시뮬 슬롯에 쓰기
class SlotWriter:
    """학습 생성기의 슬롯(B, C, ...)에 상자를 정확한 크기로 쓴다. 슬롯 j = 상자 j. 죽은 슬롯은 생성기가 쓰는 모양 그대로.
    `install()` 뒤에는 생성기가 다시 그릴 때(전체 리셋)마다 지금 살아 있는 상자를 다시 쓴다."""

    def __init__(self, proc, boxes: List[dict]):
        import torch
        from ..prop_math import section_halfplanes
        self.torch = torch
        self.proc = proc
        self.boxes = list(boxes)
        if len(self.boxes) > int(proc.C):
            raise ValueError(f"상자 {len(self.boxes)}개는 이 세션의 자리 {int(proc.C)}개보다 많습니다")
        k_pad = int(proc.k_pad)
        dev = proc.device
        ns, ds = [], []
        for b in self.boxes:
            hw, hd = 0.5 * float(b["w"]), 0.5 * float(b["d"])
            n, d = section_halfplanes(np.array([[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd]]), k_pad)
            ns.append(n)
            ds.append(d)
        self.n = torch.tensor(np.stack(ns), dtype=proc.p_n.dtype, device=dev) if ns else None
        self.d = torch.tensor(np.stack(ds), dtype=proc.p_d.dtype, device=dev) if ds else None
        self.h = torch.tensor([float(b["h"]) for b in self.boxes], dtype=proc.p_zhi.dtype, device=dev)
        self.pose = torch.tensor([[float(b["x"]), float(b["y"]), float(b["yaw"])] for b in self.boxes],
                                 dtype=proc.p_poses.dtype, device=dev) if self.boxes else None
        # 비슷한 모양 번호(아무 계산도 읽지 않지만, 옛 뷰어처럼 sid를 보는 코드가 있으면 상자로 보이게)
        from . import layouts as LY
        cat = LY.catalogue()
        real = [c for c in cat if c["real"]] or cat
        self.sid = [min(real, key=lambda c: abs(c["w"] - float(b["w"])) + abs(c["d"] - float(b["d"])))["sid"]
                    for b in self.boxes]
        self.alive = [False] * len(self.boxes)

    def write(self, alive: List[bool], rows=None, reset_pose: bool = False) -> None:
        torch = self.torch
        p = self.proc
        with torch.no_grad():
            if rows is None:
                rows = torch.arange(int(p.B), device=p.device)
            rows = rows.to(p.device).long()
            C = int(p.C)
            for j in range(C):
                live = j < len(self.boxes) and bool(alive[j])
                was = j < len(self.alive) and self.alive[j]
                if live:
                    if not was or reset_pose:
                        p.p_poses[rows, j] = self.pose[j]
                        p.p_vel[rows, j] = 0.0
                    p.p_n[rows, j] = self.n[j]
                    p.p_d[rows, j] = self.d[j]
                    p.p_zlo[rows, j] = 0.0
                    p.p_zhi[rows, j] = self.h[j]
                    p.p_mass[rows, j] = MASS_KG
                    p.p_sid[rows, j] = int(self.sid[j])
                else:
                    p.p_sid[rows, j] = -1
                    p.p_n[rows, j] = 0.0
                    p.p_d[rows, j] = float("inf")
                    p.p_zlo[rows, j] = 0.0
                    p.p_zhi[rows, j] = -1.0
                    p.p_mass[rows, j] = 0.0
                    p.p_vel[rows, j] = 0.0
        self.alive = [bool(a) for a in alive[: len(self.boxes)]]

    def install(self, initial: List[bool]) -> "SlotWriter":
        self.initial = list(initial)

        def _redraw(draw_tid, dst, src):
            self.alive = [False] * len(self.boxes)
            self.write(self.initial, rows=dst, reset_pose=True)
        self.proc.redraw = _redraw
        self.write(self.initial, reset_pose=True)
        return self

    def poses(self) -> List[list]:
        """살아 있는 상자의 지금 자세(밀리면 움직인다): [[i, x, y, yaw], ...]"""
        if not self.boxes:
            return []
        pose = self.proc.p_poses[0, : len(self.boxes)].detach().cpu().numpy()
        return [[j, float(pose[j, 0]), float(pose[j, 1]), float(pose[j, 2])] for j in range(len(self.boxes)) if self.alive[j]]
