"""호스 선(M4): 코스의 벽을 덕트 호스 한 가닥씩의 선으로 다룬다.

호스 하나 = {pts: [[x, y], ...] 누른 점(조절점), closed, d: 굵기 m}. 곡선은 조절점을 지나는 구심 Catmull-Rom이고, 호스가
그보다 세게 꺾일 수 없으므로 굽힘 반지름 0.3 m 아래인 곳만 이웃 평균으로 펴 준다(`curve`). 앱(`hose_doc.gd`)도 같은 식으로
그린다.

코스 기하로 가는 길(물리·LiDAR·화면이 같은 기하, 11-17 결정): 호스 곡선을 5 cm 격자에 굵기 그대로 칠하고(호스 0), 호스로
둘러싸인 달리는 바닥만 254, 나머지(바깥·안쪽 섬)는 205(모름 = 막힘)로 쓴다. 대회 코스 13개의 정리본과 같은 형식이라
세션은 같은 로더(`maps.load` 경로 이름 + `+smooth`: 1.25 cm 매끄러운 판)로 읽는다. 중심선은 달리는 바닥의 골격에서 고리
하나를 찾아 `<이름>_centerline.csv`로 둔다(로더가 그 파일을 쓴다).

스캔 코스의 호스 뽑기(`extract`): 달리는 바닥(1.25 cm 판) 둘레의 막힌 띠(굵기 d)를 가늘게 해(골격) 선으로 잇는다. 두 차로
사이의 얇은 칸막이는 한 가닥으로, 두꺼운 섬은 둘레 한 바퀴로 나온다. 세 갈래가 만나는 곳은 가장 곧게 이어지는 둘을 한 가닥으로
잇고 나머지는 그 호스에 닿아 끝난다.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

HOSE_D = 0.10            # 기본 굵기 [m] (지름 약 10 cm 주름관)
MIN_BEND_R = 0.30        # 호스가 꺾일 수 있는 가장 작은 반지름 [m]
RES = 0.05               # 지도 파일 격자 [m] (대회 코스 정리본과 같음)
SAMPLE = 0.05            # 곡선 표본 간격 [m]
NARROW_MARGIN = 0.25     # 차 폭 + 양쪽 이만큼보다 좁으면 표시
CLEAR_MARGIN = 0.05      # 최소 반지름 선이 벽에서 둘 여유(차 반폭 + 이만큼)
HOLE_MIN = 0.02          # 이보다 작은 구멍은 격자 잡음(호스로 만든 섬은 1 m 칸막이 한 가닥도 0.1 m²)


# ------------------------------------------------------------------ 곡선
def _cr_segment(p0, p1, p2, p3, n: int) -> np.ndarray:
    """구심(centripetal) Catmull-Rom 한 구간 p1 -> p2, n점(끝점 p2 제외)."""
    def tj(ti, a, b):
        return ti + max(float(np.hypot(*(b - a))) ** 0.5, 1e-6)
    t0 = 0.0
    t1 = tj(t0, p0, p1)
    t2 = tj(t1, p1, p2)
    t3 = tj(t2, p2, p3)
    t = np.linspace(t1, t2, n, endpoint=False)[:, None]
    a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
    a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
    a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
    b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
    b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
    return (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2


def catmull_rom(pts, closed: bool, step: float = SAMPLE) -> np.ndarray:
    P = np.asarray(pts, np.float64).reshape(-1, 2)
    # 겹친 점(0.5 cm 안) 빼기
    keep = [0]
    for i in range(1, len(P)):
        if np.hypot(*(P[i] - P[keep[-1]])) > 0.005:
            keep.append(i)
    P = P[keep]
    if closed and len(P) > 2 and np.hypot(*(P[0] - P[-1])) < 0.005:
        P = P[:-1]
    n = len(P)
    if n < 2:
        return P.copy()
    if n == 2:
        L = float(np.hypot(*(P[1] - P[0])))
        k = max(2, int(math.ceil(L / step)) + 1)
        return np.stack([np.linspace(P[0, 0], P[1, 0], k), np.linspace(P[0, 1], P[1, 1], k)], 1)
    if closed:
        ext = np.vstack([P[-1:], P, P[:2]])
        segs = n
    else:
        ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
        segs = n - 1
    out = []
    for i in range(segs):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        L = float(np.hypot(*(p2 - p1)))
        k = max(2, int(math.ceil(L / step * 1.5)))
        out.append(_cr_segment(p0, p1, p2, p3, k))
    xy = np.vstack(out)
    if not closed:
        xy = np.vstack([xy, P[-1:]])
    return resample(xy, closed, step)


def resample(xy: np.ndarray, closed: bool, step: float) -> np.ndarray:
    pts = np.vstack([xy, xy[:1]]) if closed else xy
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(s[-1])
    if L < 1e-9:
        return xy.copy()
    n = max(2, int(round(L / step)) + (0 if closed else 1))
    q = np.linspace(0.0, L, n, endpoint=not closed)
    return np.stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], 1)


def curvature(xy: np.ndarray, closed: bool) -> np.ndarray:
    """세 점 원의 곡률 [1/m] (부호 없음). 열린 선의 끝은 0."""
    if len(xy) < 3:
        return np.zeros(len(xy))
    if closed:
        a, b, c = np.roll(xy, 1, 0), xy, np.roll(xy, -1, 0)
    else:
        a = np.vstack([xy[:1], xy[:-1]]); b = xy; c = np.vstack([xy[1:], xy[-1:]])
    ab = np.linalg.norm(b - a, axis=1); bc = np.linalg.norm(c - b, axis=1); ca = np.linalg.norm(a - c, axis=1)
    cross = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    k = 2.0 * cross / np.maximum(ab * bc * ca, 1e-12)
    if not closed:
        k[0] = k[-1] = 0.0
    return k


def bend_limit(xy: np.ndarray, closed: bool, r_min: float = MIN_BEND_R, iters: int = 400) -> np.ndarray:
    """굽힘 반지름이 r_min보다 작은 곳만 이웃 평균으로 편다(그 둘레 5점까지). 열린 호스의 두 끝점은 그대로.
    폭이 2·r_min보다 좁은 U자처럼 펴서는 닿을 수 없는 꺾임은 남는다(`tight_spots`가 그 자리를 알린다)."""
    xy = np.asarray(xy, np.float64).copy()
    if len(xy) < 5:
        return xy
    kmax = 1.0 / r_min * 1.02
    from scipy import ndimage
    for _ in range(iters):
        k = curvature(xy, closed)
        bad = k > kmax
        if not bad.any():
            break
        m = ndimage.binary_dilation(bad, iterations=5) if not closed else \
            np.roll(ndimage.binary_dilation(np.roll(bad, 6), iterations=5), -6) | ndimage.binary_dilation(bad, iterations=5)
        if closed:
            lap = 0.5 * (np.roll(xy, 1, 0) + np.roll(xy, -1, 0)) - xy
        else:
            lap = np.zeros_like(xy)
            lap[1:-1] = 0.5 * (xy[:-2] + xy[2:]) - xy[1:-1]
            m[0] = m[-1] = False
        xy = xy + 0.5 * lap * m[:, None]
    return xy


def tight_spots(xy: np.ndarray, closed: bool, r_min: float = MIN_BEND_R) -> List[dict]:
    """굽힘 한계(r_min)보다 세게 꺾인 채 남은 곳(이어진 구간마다 한 점)."""
    k = curvature(xy, closed)
    bad = k > 1.0 / r_min * 1.15
    out = []
    i = 0
    n = len(xy)
    while i < n:
        if bad[i]:
            j = i
            while j + 1 < n and bad[j + 1]:
                j += 1
            m = (i + j) // 2
            out.append({"x": float(xy[m, 0]), "y": float(xy[m, 1])})
            i = j + 1
        else:
            i += 1
    return out


def curve(h: dict, step: float = SAMPLE) -> np.ndarray:
    """호스 하나의 실제 모양: 조절점을 지나는 곡선 + 굽힘 한계."""
    xy = catmull_rom(h["pts"], bool(h.get("closed")), step)
    return bend_limit(xy, bool(h.get("closed")))


def clean_hose(h: dict) -> dict:
    pts = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in (h.get("pts") or [])]
    d = float(h.get("d", HOSE_D))
    if not (0.03 <= d <= 0.40):
        raise ValueError(f"호스 굵기 {d:.2f} m는 0.03~0.40 m 밖입니다")
    closed = bool(h.get("closed")) and len(pts) >= 3
    return {"pts": pts, "closed": closed, "d": round(d, 3)}


def clean_doc(doc: dict) -> dict:
    hoses = [clean_hose(h) for h in (doc.get("hoses") or []) if len(h.get("pts") or []) >= 2]
    fl = [float(x) for x in (doc.get("floor") or [0.0, 0.0, 12.0, 10.0])]
    if fl[2] - fl[0] < 2.0 or fl[3] - fl[1] < 2.0 or fl[2] - fl[0] > 60.0 or fl[3] - fl[1] > 60.0:
        raise ValueError("바닥 크기는 가로·세로 2~60 m여야 합니다")
    st = doc.get("start") or {}
    out = {"hoses": hoses, "floor": [round(x, 3) for x in fl], "direction": "cw" if doc.get("direction") == "cw" else "ccw"}
    if "x" in st and "y" in st:
        out["start"] = {"x": round(float(st["x"]), 3), "y": round(float(st["y"]), 3)}
    return out


def doc_hash(doc: dict) -> str:
    return hashlib.md5(json.dumps(clean_doc(doc), sort_keys=True).encode()).hexdigest()[:12]


# ------------------------------------------------------------------ 격자
def grid_of(floor, res: float = RES, pad: float = 0.5):
    x0, y0, x1, y1 = floor
    ox, oy = x0 - pad, y0 - pad
    W = int(math.ceil((x1 - x0 + 2 * pad) / res))
    H = int(math.ceil((y1 - y0 + 2 * pad) / res))
    return (ox, oy), (H, W)


def rasterize(curves: List[Tuple[np.ndarray, float]], origin, shape, res: float = RES) -> np.ndarray:
    """호스 곡선들을 굵기 그대로 칠한 칸(칸 중심이 곡선에서 d/2 안). 5 cm 격자에서도 새는 틈이 없게 반지름은
    칸 대각 절반(3.5 cm) 이상."""
    from scipy.spatial import cKDTree
    H, W = shape
    mask = np.zeros((H, W), bool)
    for xy, d in curves:
        if len(xy) == 0:
            continue
        r = max(0.5 * d, res * 0.7072)
        dense = resample(xy, False, min(0.01, r * 0.5)) if len(xy) > 1 else xy
        lo = np.floor((dense.min(0) - r - np.array(origin)) / res).astype(int) - 1
        hi = np.ceil((dense.max(0) + r - np.array(origin)) / res).astype(int) + 1
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, [W - 1, H - 1])
        if (hi < lo).any():
            continue
        jj, ii = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        cx = origin[0] + (jj + 0.5) * res
        cy = origin[1] + (ii + 0.5) * res
        d_, _ = cKDTree(dense).query(np.stack([cx.ravel(), cy.ravel()], 1), distance_upper_bound=r + 1e-9)
        hit = np.isfinite(d_).reshape(cx.shape)
        mask[ii[hit], jj[hit]] = True
    return mask


def lane_of(hose_mask: np.ndarray, origin, res: float, floor, start_xy=None) -> Tuple[Optional[np.ndarray], dict]:
    """호스로 둘러싸인 달리는 바닥(4-연결 빈 칸 덩어리 중 하나). {closed, reason}. 닫힘 = 바닥 가장자리에 닿지 않고 안에 섬이
    있음(둘레를 도는 고리). 출발점이 있으면 그 덩어리, 없으면 닫힌 덩어리 중 가장 큰 것."""
    from scipy import ndimage
    H, W = hose_mask.shape
    jj = np.arange(W); ii = np.arange(H)
    cx = origin[0] + (jj + 0.5) * res
    cy = origin[1] + (ii + 0.5) * res
    inside_x = (cx >= floor[0]) & (cx <= floor[2])
    inside_y = (cy >= floor[1]) & (cy <= floor[3])
    inside = inside_y[:, None] & inside_x[None, :]
    free = inside & ~hose_mask
    lab, n = ndimage.label(free)
    if n == 0:
        return None, {"closed": False, "reason": "빈 바닥이 없습니다"}
    edge = np.zeros_like(free)
    edge |= ~ndimage.binary_erosion(inside, border_value=0)
    touch = np.unique(lab[edge & free])
    sizes = np.bincount(lab.ravel())
    cand = []
    for k in range(1, n + 1):
        if sizes[k] * res * res < 1.0:
            continue
        comp = lab == k
        filled = ndimage.binary_fill_holes(comp)
        hole = (filled & ~comp).sum() * res * res
        cand.append({"k": k, "area": float(sizes[k] * res * res), "touch": bool(k in touch), "hole": float(hole)})
    pick = None
    if start_xy is not None:
        j = int(np.floor((start_xy[0] - origin[0]) / res)); i = int(np.floor((start_xy[1] - origin[1]) / res))
        if 0 <= i < H and 0 <= j < W and lab[i, j] > 0:
            pick = next((c for c in cand if c["k"] == lab[i, j]), None)
    if pick is None:
        good = [c for c in cand if not c["touch"] and c["hole"] >= HOLE_MIN]
        if good:
            pick = max(good, key=lambda c: c["area"])
        else:
            inner = [c for c in cand if not c["touch"]]
            pick = max(inner or cand, key=lambda c: c["area"]) if cand else None
    if pick is None:
        return None, {"closed": False, "reason": "호스로 둘러싸인 바닥이 없습니다"}
    lane = lab == pick["k"]
    if pick["touch"]:
        return lane, {"closed": False, "reason": "호스 고리가 끊겨 바깥과 이어집니다"}
    if pick["hole"] < HOLE_MIN:
        return lane, {"closed": False, "reason": "가운데 섬이 없어 도는 길이 없습니다"}
    return lane, {"closed": True, "reason": ""}


# ------------------------------------------------------------------ 중심선
def _ordered_cycle(cycle_mask: np.ndarray) -> Optional[np.ndarray]:
    """고리 모양 골격 칸들 -> 둘레 순서의 (행, 열) 점들(고리가 둘러싼 면의 바깥 윤곽)."""
    from scipy import ndimage
    from skimage.measure import find_contours
    filled = ndimage.binary_fill_holes(cycle_mask)
    cs = find_contours(np.pad(filled.astype(np.float32), 1), 0.5)
    if not cs:
        return None
    c = max(cs, key=len) - 1.0
    return c


def centerline(lane: np.ndarray, origin, res: float, hint: Optional[np.ndarray] = None, direction: str = "ccw",
               n_points: int = 0, fill_m2: float = HOLE_MIN) -> Optional[np.ndarray]:
    """달리는 바닥의 중심선(닫힌 고리, 주행 방향). fill_m2보다 작은 구멍(격자 잡음)은 메우고 골격을 만든 뒤, 가지를 끝에서부터
    잘라 고리만 남긴다. 호스로 만든 섬은 칸막이 한 가닥(0.1 m 폭)도 구멍이라 메우지 않는다. 고리가 여럿이면 hint(이전 중심선)에
    가장 가까운 것, 없으면 가장 넓게 도는 것."""
    from scipy import ndimage
    from skimage.morphology import remove_small_holes, skeletonize
    L = remove_small_holes(lane, area_threshold=max(1, int(fill_m2 / res ** 2)))
    # 골격이 칸 계단을 따라 떨지 않게 2배로 늘려 매끈하게
    up = 2
    Lf = ndimage.zoom(L.astype(np.float32), up, order=1) > 0.5
    sk = skeletonize(Lf)
    # 끝점 잘라내기(고리만 남김)
    k8 = np.ones((3, 3), int)
    for _ in range(4000):
        nb = ndimage.convolve(sk.astype(int), k8, mode="constant") - sk
        ends = sk & (nb <= 1)
        if not ends.any():
            break
        sk &= ~ends
    if not sk.any():
        return None
    lab, n = ndimage.label(sk, structure=np.ones((3, 3)))
    best, best_score = None, None
    rf = res / up
    for k in range(1, n + 1):
        c = _ordered_cycle(lab == k)
        if c is None or len(c) < 20:
            continue
        xy = np.stack([origin[0] + (c[:, 1] + 0.5) * rf, origin[1] + (c[:, 0] + 0.5) * rf], 1)
        if hint is not None and len(hint):
            from scipy.spatial import cKDTree
            d1, _ = cKDTree(xy).query(hint)
            score = -float(np.mean(d1))
        else:
            score = abs(_area(xy))
        if best_score is None or score > best_score:
            best, best_score = xy, score
    if best is None:
        return None
    from scipy.ndimage import gaussian_filter1d
    xy = resample(best, True, 0.05)
    xy = np.stack([gaussian_filter1d(xy[:, i], 4.0, mode="wrap") for i in range(2)], 1)
    if (direction == "ccw") != (_area(xy) > 0):
        xy = xy[::-1]
    if n_points:
        xy = resample(xy, True, _length(xy) / n_points)
    return xy


def _area(xy: np.ndarray) -> float:
    return 0.5 * float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))


def _length(xy: np.ndarray, closed: bool = True) -> float:
    pts = np.vstack([xy, xy[:1]]) if closed else xy
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def rotate_to_start(cl: np.ndarray, start_xy) -> np.ndarray:
    if start_xy is None:
        return cl
    j = int(np.argmin(np.hypot(cl[:, 0] - start_xy[0], cl[:, 1] - start_xy[1])))
    return np.roll(cl, -j, 0)


# ------------------------------------------------------------------ 폭·최소 반지름
def widths(lane: np.ndarray, origin, res: float, cl: np.ndarray, max_w: float = 6.0) -> Tuple[np.ndarray, np.ndarray]:
    """중심선 점마다 차로 폭 [m](법선 양쪽으로 바닥이 끝나는 곳까지) -> (폭, 법선)."""
    t = np.roll(cl, -2, 0) - np.roll(cl, 2, 0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    H, W = lane.shape
    steps = np.arange(0.0, max_w / 2, res * 0.5)
    out = np.zeros(len(cl))
    for sgn in (1.0, -1.0):
        q = cl[:, None, :] + sgn * steps[None, :, None] * nrm[:, None, :]
        j = np.floor((q[..., 0] - origin[0]) / res).astype(int)
        i = np.floor((q[..., 1] - origin[1]) / res).astype(int)
        ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
        v = np.zeros(q.shape[:2], bool)
        v[ok] = lane[i[ok], j[ok]]
        # 처음으로 바닥이 아닌 곳
        first = np.where(~v, np.arange(len(steps))[None, :], len(steps)).min(1)
        out += steps[np.clip(first, 0, len(steps) - 1)]
    return out, nrm


def narrow_spots(cl: np.ndarray, w: np.ndarray, limit: float, min_gap: float = 1.0) -> List[dict]:
    """폭이 limit 아래인 구간마다 가장 좁은 점 하나."""
    bad = w < limit
    if not bad.any():
        return []
    n = len(w)
    out = []
    i = 0
    if bad.all():
        k = int(np.argmin(w))
        return [{"x": float(cl[k, 0]), "y": float(cl[k, 1]), "w": float(w[k])}]
    start = int(np.argmin(bad))           # 좁지 않은 점에서 시작해 한 바퀴
    run = []
    for t in range(n + 1):
        k = (start + t) % n
        if t < n and bad[k]:
            run.append(k)
        elif run:
            j = min(run, key=lambda q: w[q])
            out.append({"x": float(cl[j, 0]), "y": float(cl[j, 1]), "w": round(float(w[j]), 3)})
            run = []
    return out


def min_radius_line(lane: np.ndarray, origin, res: float, cl: np.ndarray, car_width: float,
                    margin: float = CLEAR_MARGIN) -> Tuple[float, dict]:
    """차로 안(벽에서 차 반폭 + margin 이상)에서 곡률 제곱합이 가장 작은 닫힌 선(`raceline.min_curvature_raceline`, 읽기만)의
    가장 작은 반지름 [m]과 그 자리. 차가 그보다 작게 돌 수 없으면 그 자리를 막힌 곳으로 알린다."""
    from ..track import Track
    from ..raceline import min_curvature_raceline
    occ = ~lane
    tr = Track.from_occupancy(occ, res, origin, cl, "hose-check")
    L = _length(cl)
    n = int(np.clip(L / 0.12, 200, 900))
    try:
        line = min_curvature_raceline(cl, track=tr, veh_width=car_width, margin=margin, margin_min=margin,
                                      kappa_max=None, n_points=n, iters=30, _max_seconds=20.0)
    except Exception:
        line = resample(cl, True, L / n)
    pts = resample(line, True, 0.10)
    k = curvature(pts, True)
    from scipy.ndimage import uniform_filter1d
    k = uniform_filter1d(k, 3, mode="wrap")
    j = int(np.argmax(k))
    return (1.0 / max(float(k[j]), 1e-6)), {"x": float(pts[j, 0]), "y": float(pts[j, 1]), "line": pts}


# ------------------------------------------------------------------ 검사(그리는 동안·저장할 때)
def car_dims() -> dict:
    from ..params import Config
    v = Config().vehicle
    return {"width": float(v.width), "length": float(v.length), "wheelbase": float(v.lf + v.lr),
            "s_max": float(v.s_max), "r_min": float((v.lf + v.lr) / math.tan(v.s_max))}


def build(doc: dict, hint: Optional[np.ndarray] = None, res: float = RES) -> dict:
    """호스 문서 -> 격자·바닥·중심선(저장·검사 공용)."""
    doc = clean_doc(doc)
    origin, shape = grid_of(doc["floor"], res)
    curves = [(curve(h), h["d"]) for h in doc["hoses"]]
    hm = rasterize(curves, origin, shape, res)
    st = doc.get("start")
    sxy = (st["x"], st["y"]) if st else None
    lane, info = lane_of(hm, origin, res, doc["floor"], sxy)
    out = {"doc": doc, "origin": origin, "shape": shape, "res": res, "hose_mask": hm, "lane": lane,
           "closed": info["closed"], "reason": info["reason"], "curves": curves, "centerline": None}
    if lane is not None and info["closed"]:
        cl = centerline(lane, origin, res, hint=hint, direction=doc["direction"])
        if cl is None:
            out["closed"] = False
            out["reason"] = "도는 길을 찾지 못했습니다"
        else:
            out["centerline"] = rotate_to_start(cl, sxy)
    return out


def check(doc: dict, hint: Optional[np.ndarray] = None, full: bool = False) -> dict:
    """그리는 동안(빠른 검사) / 저장할 때(full: 최소 반지름까지). 화면에 보낼 값만."""
    b = build(doc, hint)
    car = car_dims()
    limit = car["width"] + 2 * NARROW_MARGIN
    res = b["res"]
    out = {"closed": bool(b["closed"]), "reason": b["reason"], "length_m": None, "min_width_m": None, "narrow": [],
           "limit_m": round(limit, 2), "curves": [c[0].astype(np.float32) for c in b["curves"]]}
    if b["lane"] is not None:
        lane = b["lane"]
        f = 1
        Hc, Wc = lane.shape
        out["lane"] = {"data": lane.astype(np.uint8), "origin": [float(b["origin"][0]), float(b["origin"][1])],
                       "cell": float(res), "shape": [int(Hc), int(Wc)]}
    cl = b["centerline"]
    if cl is not None:
        w, _ = widths(b["lane"], b["origin"], res, cl)
        from scipy.ndimage import median_filter
        wm = median_filter(w, size=9, mode="wrap")
        out["length_m"] = round(_length(cl), 1)
        out["min_width_m"] = round(float(wm.min()), 2)
        out["narrow"] = narrow_spots(cl, wm, limit)
        out["centerline"] = cl[:: max(1, len(cl) // 600)].astype(np.float32)
        if full:
            r, where = min_radius_line(b["lane"], b["origin"], res, cl, car["width"])
            out["radius_m"] = round(r, 2)
            out["radius_at"] = {"x": where["x"], "y": where["y"]}
            out["radius_need_m"] = round(car["r_min"], 2)
            out["radius_ok"] = bool(r >= car["r_min"])
    tight = []
    for c, hh in zip(b["curves"], b["doc"]["hoses"]):
        tight += tight_spots(c[0], hh["closed"])
    out["tight"] = tight
    out["bounds"] = list(b["doc"]["floor"])
    return out


# ------------------------------------------------------------------ 지도 파일로
def write_map(b: dict, folder: str, name: str) -> str:
    """정리본 형식(차로 254, 호스 0, 나머지 205, 0.05 m) yaml + pgm + 중심선 csv. 돌려주는 것: yaml 경로."""
    from PIL import Image
    os.makedirs(folder, exist_ok=True)
    lane, hm = b["lane"], b["hose_mask"]
    img = np.full(lane.shape, 205, np.uint8)
    img[hm] = 0
    img[lane] = 254
    Image.fromarray(np.flipud(img)).save(os.path.join(folder, name + ".pgm"))
    meta = {"image": name + ".pgm", "resolution": float(b["res"]), "origin": [float(b["origin"][0]), float(b["origin"][1]), 0.0],
            "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.196}
    import yaml
    with open(os.path.join(folder, name + ".yaml"), "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    cl = b["centerline"]
    if cl is not None:
        np.savetxt(os.path.join(folder, name + "_centerline.csv"), resample(cl, True, _length(cl) / 800),
                   delimiter=",", header="x_m,y_m", comments="# ", fmt="%.4f")
    return os.path.join(folder, name + ".yaml")


# ------------------------------------------------------------------ 스캔 코스에서 호스 뽑기
def _skeleton_graph(sk: np.ndarray):
    """골격 칸 -> (마디 덩어리 목록, 가지 목록[(마디 a, 마디 b, [(i, j), ...])], 고리 목록[[(i, j), ...]])."""
    from scipy import ndimage
    k8 = np.ones((3, 3), int)
    nb = ndimage.convolve(sk.astype(int), k8, mode="constant") - sk
    node = sk & ((nb == 1) | (nb >= 3))
    nlab, nn = ndimage.label(node, structure=np.ones((3, 3)))
    H, W = sk.shape
    pix = set(map(tuple, np.argwhere(sk)))
    node_of = {}
    for (i, j) in map(tuple, np.argwhere(node)):
        node_of[(i, j)] = int(nlab[i, j])
    visited = set()
    branches = []
    offs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def nbrs(p):
        for di, dj in offs:
            q = (p[0] + di, p[1] + dj)
            if q in pix:
                yield q

    for p in list(node_of):
        for q in nbrs(p):
            if q in node_of or (p, q) in visited:
                continue
            path = [p, q]
            visited.add((p, q))
            prev, cur = p, q
            while cur not in node_of:
                nxt = None
                for r in nbrs(cur):
                    if r != prev and r not in path[-3:]:
                        if r in node_of:
                            nxt = r
                            break
                        if nxt is None:
                            nxt = r
                if nxt is None:
                    break
                path.append(nxt)
                prev, cur = cur, nxt
                if len(path) > 200000:
                    break
            if cur in node_of:
                visited.add((cur, path[-2]))
            for a, b_ in zip(path[:-1], path[1:]):
                visited.add((a, b_)); visited.add((b_, a))
            branches.append((node_of[p], node_of.get(cur, -1), path))
    # 마디 없는 고리
    used = set()
    for _, _, path in branches:
        used.update(path)
    rest = sk.copy()
    for (i, j) in used:
        rest[i, j] = False
    loops = []
    lab, n = ndimage.label(rest, structure=np.ones((3, 3)))
    for k in range(1, n + 1):
        comp = lab == k
        if comp.sum() < 8:
            continue
        c = _ordered_cycle(comp)
        if c is not None:
            loops.append(c)
    # 같은 마디 쌍 사이의 중복 가지(양방향 추적) 빼기
    uniq, seen = [], set()
    for a, b_, path in branches:
        key = (min(a, b_), max(a, b_), len(path), min(path[0], path[-1]), max(path[0], path[-1]))
        if key in seen:
            continue
        seen.add(key)
        uniq.append((a, b_, path))
    return nlab, uniq, loops


def _merge_through(branches, nlab):
    """마디(세 갈래 이상)에서 가장 곧게 이어지는 두 가지를 한 가닥으로 잇는다. 끝점 마디(가지 하나)는 그대로."""
    def direction(path, at_start, k=12):
        P = np.asarray(path, float)
        if at_start:
            a, b = P[0], P[min(k, len(P) - 1)]
        else:
            a, b = P[-1], P[max(-k - 1, -len(P))]
        v = b - a
        return v / max(np.linalg.norm(v), 1e-9)

    lines = [{"pts": list(p), "a": a, "b": b} for a, b, p in branches]
    changed = True
    while changed:
        changed = False
        ends: Dict[int, List[Tuple[int, bool]]] = {}
        for idx, ln in enumerate(lines):
            if ln is None:
                continue
            ends.setdefault(ln["a"], []).append((idx, True))
            ends.setdefault(ln["b"], []).append((idx, False))
        for nd, lst in ends.items():
            if nd < 0 or len(lst) < 2:
                continue
            best, bscore = None, 0.5          # 반대 방향(곧게 이어짐)일수록 점수가 크다
            for x in range(len(lst)):
                for y in range(x + 1, len(lst)):
                    (i1, s1), (i2, s2) = lst[x], lst[y]
                    if i1 == i2:
                        continue
                    d1 = direction(lines[i1]["pts"], s1)
                    d2 = direction(lines[i2]["pts"], s2)
                    sc = -float(np.dot(d1, d2))
                    if sc > bscore:
                        best, bscore = (lst[x], lst[y]), sc
            if best is None:
                continue
            (i1, s1), (i2, s2) = best
            p1 = lines[i1]["pts"][::-1] if s1 else lines[i1]["pts"]          # 마디에서 끝나게
            p2 = lines[i2]["pts"] if s2 else lines[i2]["pts"][::-1]          # 마디에서 시작하게
            na = lines[i1]["b"] if s1 else lines[i1]["a"]
            nb_ = lines[i2]["b"] if s2 else lines[i2]["a"]
            lines[i1] = {"pts": p1 + p2[1:], "a": na, "b": nb_}
            lines[i2] = None
            changed = True
            break
    out = []
    for ln in lines:
        if ln is None:
            continue
        closed = ln["a"] == ln["b"] and ln["a"] >= 0 and len(ln["pts"]) > 10 and \
            np.hypot(*(np.subtract(ln["pts"][0], ln["pts"][-1]))) < 4
        out.append((ln["pts"], closed))
    return out


def control_points(xy: np.ndarray, closed: bool, tol: float = 0.04) -> List[List[float]]:
    """빽빽한 선 -> 조절점(곡률이 크면 촘촘히 0.45 m, 곧으면 1.5 m 간격). Catmull-Rom이 원래 선에서 tol보다 멀면 그 사이에 점을 더한다."""
    xy = resample(xy, closed, 0.02)
    L = _length(xy, closed)
    if L < 0.15:
        return [list(map(float, xy[0])), list(map(float, xy[-1]))]
    from scipy.ndimage import gaussian_filter1d, uniform_filter1d
    k = curvature(resample(xy, closed, 0.10), closed)
    k = uniform_filter1d(k, 5, mode="wrap" if closed else "nearest")
    s10 = np.linspace(0, L, len(k), endpoint=not closed)
    sp = np.clip(0.6 / np.maximum(k, 1e-3), 0.45, 1.5)
    # 간격 함수로 점 고르기
    pts_s = [0.0]
    while True:
        s = pts_s[-1]
        step = float(np.interp(s, s10, sp))
        nxt = s + step
        if nxt >= L - (0.5 * step if closed else 0.05):
            break
        pts_s.append(nxt)
    if not closed:
        pts_s.append(L)
    seg = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]) if closed else xy, axis=0), axis=1)
    s_all = np.concatenate([[0.0], np.cumsum(seg)])
    src = np.vstack([xy, xy[:1]]) if closed else xy

    def at(s):
        return [float(np.interp(s, s_all, src[:, 0])), float(np.interp(s, s_all, src[:, 1]))]

    from scipy.spatial import cKDTree
    tree = cKDTree(xy)
    for _ in range(4):
        P = [at(s) for s in pts_s]
        c = catmull_rom(P, closed, 0.02)
        d, _ = tree.query(c)
        if d.max() <= tol:
            break
        # 먼 곳이 속한 구간에 점 하나 더
        far = c[d > tol]
        add = set()
        for q in far:
            # 가장 가까운 원래 선의 s
            _, j = tree.query(q)
            s = float(s_all[min(j, len(s_all) - 1)])
            for a in range(len(pts_s)):
                b = pts_s[a + 1] if a + 1 < len(pts_s) else (L if closed else pts_s[-1])
                if pts_s[a] <= s <= b and b - pts_s[a] > 0.12:
                    add.add(a)
                    break
        if not add:
            break
        new = []
        for a in range(len(pts_s)):
            new.append(pts_s[a])
            if a in add:
                b = pts_s[a + 1] if a + 1 < len(pts_s) else L
                new.append(0.5 * (pts_s[a] + b))
        pts_s = sorted(set(round(x, 4) for x in new))
    return [[round(p[0], 3), round(p[1], 3)] for p in (at(s) for s in pts_s)]


def extract_from_lane(lane: np.ndarray, origin, res: float, d: float = HOSE_D, min_piece: float = 0.25) -> List[dict]:
    """달리는 바닥 둘레의 호스 선. lane은 차로 칸(True). 칸이 거칠면(5 cm) 먼저 2배로 늘려 매끈하게."""
    from scipy import ndimage
    from skimage.morphology import skeletonize
    up = max(1, int(round(res / 0.0125)))
    if up > 1:
        lf = ndimage.zoom(lane.astype(np.float32), up, order=1)
        lf = ndimage.gaussian_filter(lf, up * 0.5) > 0.5
        rf = res / up
    else:
        lf, rf = lane, res
    pad = int(math.ceil(2 * d / rf)) + 2
    lf = np.pad(lf, pad)
    org = (origin[0] - pad * rf, origin[1] - pad * rf)
    dist = ndimage.distance_transform_edt(~lf) * rf
    band = (~lf) & (dist <= d)
    sk = skeletonize(band)
    nlab, branches, loops = _skeleton_graph(sk)
    # 짧은 가지(끝점에서 시작해 min_piece보다 짧은 잔가지) 빼기 -> 다시 그래프
    from collections import Counter
    deg = Counter()
    for a, b_, _ in branches:
        deg[a] += 1
        deg[b_] += 1
    spur = np.zeros_like(sk)
    for a, b_, path in branches:
        length = len(path) * rf
        if (deg[a] == 1 or deg[b_] == 1) and not (deg[a] == 1 and deg[b_] == 1) and length < min_piece:
            for (i, j) in path[1:-1] if deg[a] != 1 else path[:-1]:
                spur[i, j] = True
            if deg[a] == 1:
                spur[path[0]] = True
            if deg[b_] == 1:
                spur[path[-1]] = True
    if spur.any():
        sk = skeletonize(sk & ~spur)
        nlab, branches, loops = _skeleton_graph(sk)
    pieces = _merge_through(branches, nlab)
    hoses = []
    to_xy = lambda P: np.stack([org[0] + (np.asarray(P, float)[:, 1] + 0.5) * rf, org[1] + (np.asarray(P, float)[:, 0] + 0.5) * rf], 1)
    from scipy.ndimage import gaussian_filter1d
    for pts, closed in pieces:
        xy = to_xy(pts)
        if closed and np.hypot(*(xy[0] - xy[-1])) < 3 * rf:
            xy = xy[:-1]
        if _length(xy, closed) < min_piece:
            continue
        xy = resample(xy, closed, rf)
        sig = max(1.0, 0.02 / rf)
        if closed:
            xy = np.stack([gaussian_filter1d(xy[:, i], sig, mode="wrap") for i in range(2)], 1)
        elif len(xy) > 6:
            inner = np.stack([gaussian_filter1d(xy[:, i], sig, mode="nearest") for i in range(2)], 1)
            inner[0], inner[-1] = xy[0], xy[-1]
            xy = inner
        hoses.append({"pts": control_points(xy, closed), "closed": bool(closed), "d": float(d)})
    for c in loops:
        xy = np.stack([org[0] + (c[:, 1] + 0.5) * rf, org[1] + (c[:, 0] + 0.5) * rf], 1)
        if _length(xy) < min_piece:
            continue
        xy = resample(xy, True, rf)
        xy = np.stack([gaussian_filter1d(xy[:, i], max(1.0, 0.02 / rf), mode="wrap") for i in range(2)], 1)
        hoses.append({"pts": control_points(xy, True), "closed": True, "d": float(d)})
    return hoses


def extract_from_track(track, d: float = HOSE_D) -> dict:
    """코스 지도(매끄러운 판) -> 호스 문서 {hoses, floor, direction, start?}."""
    from .course_geometry import _lane_mask
    lane = _lane_mask(track)
    res = float(track.resolution)
    hoses = extract_from_lane(lane, track.origin, res, d)
    ii, jj = np.nonzero(lane)
    x0 = track.origin[0] + jj.min() * res; x1 = track.origin[0] + (jj.max() + 1) * res
    y0 = track.origin[1] + ii.min() * res; y1 = track.origin[1] + (ii.max() + 1) * res
    m = 1.0
    cl = np.asarray(track.centerline, float)
    return {"hoses": hoses, "floor": [round(x0 - m, 2), round(y0 - m, 2), round(x1 + m, 2), round(y1 + m, 2)],
            "direction": "ccw" if _area(cl) > 0 else "cw"}
