"""새 트랙 생성기(M4, 2차 11-29): 장소 윤곽 -> 안쪽 호스 몇 가닥 -> 닫히고 달릴 수 있는 고리인지 확인. 옛 `trackgen.py`를 대신한다.

실제 대회 코스 13개(현장 스캔, `maps-register-2026-11-29/gallery_clean.png`)의 짜임:
- 바깥 둘레는 장소가 정한다: 방 벽(곧고 모서리가 각짐), 코스를 따라 깐 호스(울퉁불퉁), 또는 둘이 섞임.
- 안쪽은 호스 몇 가닥이다. 가장 흔한 꼴은 길게 굽이치는 한 가닥(섬)을 사이에 두고 갔다 오는 것이다(IFAC, ICRA 2023, PNU,
  CDC, German Open). 바깥에서 들어온 짧은 가닥(반도)이 차로를 좁혀 시케인을 만든다(ICRA 2023 긴 배치, ICCAS 2025). 섬 끝에
  둥근 혹이 달리기도 한다(ICCAS 2025, ICRA 2026).
- 차로 폭은 구간마다 크게 다르고 넓은 빈터가 생긴다(호스를 벽까지 붙이지 않은 곳, 끝 돌이).
- 나선과 빗 모양은 드물다. 완만한 S 굽이에 헤어핀이 0~3개.

만드는 순서:
1. 장소 틀: 바닥 안에 직사각형 팔 1~3개(I, L, U; 팔 두께 = 차로 둘 + 0.6~1.4 m, 길이는 목표 길이에 맞춰 줄임 — 장소가
   코스보다 크면 바닥 일부가 빈다). 섬 줄기 M의 꼭짓점 = 팔 가운데를 잇는 꺾은선.
2. 섬 줄기 M: 꼭짓점 사이에 옆으로 비킨 꺾는 점 0~3개를 넣고 점마다 다른 반지름(0.6~2.5 m)으로 둥글림(곧게 뻗다 굽는 손으로
   깐 호스). 끝은 30 %씩 옆으로 말림(J 끝).
3. 장소 윤곽 두 꼴:
   - 방(30 %): 팔 직사각형이 곧 방. 바닥 가장자리에 닿은 변은 벽(곧고 각진 모서리) 또는 안으로 들인 호스.
   - 둘러 깐 호스(70 %): M 양쪽 차로 폭(w_min~w_max에서 천천히 바뀜, 빈터 0~2곳) + 끝 돌이 터를 크게 다듬은 둘레를
     꺾은선으로 단순화(손으로 깐 곧은 구간 + 꺾임). 벽 가까이 간 쪽은 벽까지 붙임. 섬은 80 %가 굵음(구간마다 0.1~3 m).
   둘 다 호스 쪽 둘레에 움푹·불룩 0~3곳과 작은 혹(3~9 cm).
4. 안쪽 가닥: M(가는 호스 또는 굵은 섬, 끝 혹), 곁가지(0.3~1 m), 작은 덩이(이음매·기둥), 반도(바깥 둘레에서 M 쪽으로
   1 m 넘게, 끝은 w_min 넘게 띄움).
5. 차로 = 방 − 호스. 섬 덩어리가 하나(구멍 하나)인지 보고, 호스 선을 스캔 코스와 같은 길로 뽑아(`hoses.extract_from_lane`)
   벽이 아닌 호스는 조금씩 휜 뒤, 그 호스로 다시 만든 코스를 재서(`course_metrics`) 사용자 값과 실제 코스 범위에 가장 맞는
   것을 고른다(14번 뽑아 봄, 시간이 아니라 횟수라 같은 시드면 같은 코스). 마지막으로 차가 돌 수 있는지(차로 안 최소 곡률 선) 본다.

판정(11-29): 실제 13 + 생성 13을 같은 그림·같은 축척으로 섞은 판을 맥락 없는 판정 에이전트 셋에게 보임(합격 65 % 이하).
1회차 67 %(불합격) -> 2회차 54 % -> 3회차 42 % -> 이 코드(끝 돌이 터 보존·곁가지는 곧은 곳에만·큰 빈터 거름) 4회차 56 %.
FTG 완주 11/13. 도구: docs/pm/sim-m4-2026-11-29/tools/gen_blind.py, blind_score.py, gen_ftg.py, gen_ftg_scene.py.

조절 값: 바닥 크기(가로·세로), 길이, 폭 범위, 헤어핀 수. 시드가 같으면 같은 코스.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import hoses as HS

RES = 0.05
DEFAULTS = {"width_m": 16.0, "height_m": 12.0, "length_m": 50.0, "w_min": 1.4, "w_max": 2.2, "hairpins": 2}
LIMITS = {"width_m": (6.0, 30.0), "height_m": (5.0, 30.0), "length_m": (25.0, 110.0), "w_min": (0.9, 2.6),
          "w_max": (1.1, 3.4), "hairpins": (0, 6)}
# 실제 대회 코스 13개(현장 스캔)의 범위(`course_metrics`, docs/pm/sim-m4-2026-11-29/gen/real_stats.json)에서 조금 넓힘
REAL_RANGE = {"curv_p95": (0.87, 1.30), "straight_frac": (0.30, 0.58), "width_cv": (0.15, 0.46)}
EDGE = 0.15                       # 방 벽(차로 끝)이 바닥 가장자리에서 떨어진 거리


def clean_params(p: dict) -> dict:
    out = dict(DEFAULTS)
    for k, v in (p or {}).items():
        if k in LIMITS and v is not None:
            lo, hi = LIMITS[k]
            out[k] = float(min(hi, max(lo, float(v))))
    out["hairpins"] = int(round(out["hairpins"]))
    if out["w_max"] < out["w_min"] + 0.1:
        out["w_max"] = out["w_min"] + 0.1
    return out


# ------------------------------------------------------------------ 곡선 도구
def _arclen(P: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def _tangent(P: np.ndarray) -> np.ndarray:
    tg = np.gradient(P, axis=0)
    return tg / np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)


def _fillet(P: np.ndarray, rc: np.ndarray) -> np.ndarray:
    """꺾은선의 안쪽 꼭짓점을 2차 베지어(반지름 ~rc)로 둥글림. 촘촘한 선(0.05 m)으로."""
    out = [P[0]]
    for i in range(1, len(P) - 1):
        a, b, c = P[i - 1], P[i], P[i + 1]
        u1 = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        u2 = (c - b) / max(np.linalg.norm(c - b), 1e-9)
        ang = math.acos(float(np.clip(u1 @ u2, -1, 1)))
        d = min(float(rc[i]) * math.tan(ang / 2) if ang > 1e-3 else 0.0, 0.48 * np.linalg.norm(b - a),
                0.48 * np.linalg.norm(c - b))
        p0, p2 = b - u1 * d, b + u2 * d
        out.append(p0)
        for t in np.linspace(0, 1, 24)[1:-1]:
            out.append((1 - t) ** 2 * p0 + 2 * (1 - t) * t * b + t ** 2 * p2)
        out.append(p2)
    out.append(P[-1])
    return HS.resample(np.asarray(out, float), False, 0.05)


def _smooth1(rng, n: int, ds: float, lam: Tuple[float, float], k: int = 3) -> np.ndarray:
    """길이 n(간격 ds) 위의 느린 무작위 곡선, 값 범위 [-1, 1]."""
    s = np.arange(n) * ds
    f = np.zeros(n)
    for _ in range(k):
        L = rng.uniform(*lam)
        f += rng.uniform(0.4, 1.0) * np.sin(2 * math.pi * s / L + rng.uniform(0, 6.3))
    return f / max(np.abs(f).max(), 1e-9)


def _bump(s: np.ndarray, s0: float, sig: float) -> np.ndarray:
    return np.exp(-0.5 * ((s - s0) / sig) ** 2)


# ------------------------------------------------------------------ 격자
def _grid(W: float, H: float):
    Wg, Hg = int(math.ceil(W / RES)), int(math.ceil(H / RES))
    return Wg, Hg


def _xy(shape):
    Hg, Wg = shape
    jj, ii = np.meshgrid(np.arange(Wg), np.arange(Hg))
    return (jj + 0.5) * RES, (ii + 0.5) * RES


def _stamp(mask, pts: np.ndarray, radius) -> None:
    from scipy.spatial import cKDTree
    Hg, Wg = mask.shape
    r = np.broadcast_to(np.asarray(radius, float), (len(pts),))
    rmax = float(r.max())
    lo = np.floor((pts.min(0) - rmax) / RES).astype(int) - 1
    hi = np.ceil((pts.max(0) + rmax) / RES).astype(int) + 1
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [Wg - 1, Hg - 1])
    if (hi < lo).any():
        return
    jj, ii = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    q = np.stack([(jj.ravel() + 0.5) * RES, (ii.ravel() + 0.5) * RES], 1)
    d, k = cKDTree(pts).query(q)
    hit = d <= r[k]
    mask[ii.ravel()[hit], jj.ravel()[hit]] = True


def _smooth_noise2(rng, shape, lam: Tuple[float, float], n: int = 6) -> np.ndarray:
    X, Y = _xy(shape)
    f = np.zeros(shape)
    for _ in range(n):
        L = rng.uniform(*lam)
        th = rng.uniform(0, math.pi)
        f += rng.uniform(0.5, 1.0) * np.cos(2 * math.pi / L * (X * math.cos(th) + Y * math.sin(th)) + rng.uniform(0, 6.3))
    return f / max(np.abs(f).max(), 1e-9)


def _sdist(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage
    return (ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)) * RES


def _available(room: np.ndarray, p: np.ndarray, n: np.ndarray, max_m: float = 6.0) -> float:
    """p에서 n 방향으로 방을 벗어날 때까지의 거리."""
    Hg, Wg = room.shape
    for d in np.arange(0.0, max_m, RES / 2):
        q = p + n * d
        j, i = int(q[0] / RES), int(q[1] / RES)
        if not (0 <= i < Hg and 0 <= j < Wg) or not room[i, j]:
            return float(d)
    return max_m


# ------------------------------------------------------------------ 1. 장소: 방 팔(직사각형)과 섬 줄기 꼭짓점
def _layout(rng, W: float, H: float, p: dict):
    """방 = 직사각형 팔 1~3개(I, L, U). 섬 줄기 M의 꼭짓점 = 팔 가운데를 잇는 꺾은선(끝은 끝벽에서 g만큼 띄움).
    팔 길이는 목표 길이에 맞춰 줄인다(장소가 코스보다 크면 바닥 일부가 빈다)."""
    wmin, wmax = p["w_min"], p["w_max"]
    E = EDGE
    T_lo, T_hi = 2 * wmin + 0.6, 2 * wmax + 0.8
    tgt = 0.5 * p["length_m"] - 2.5
    T = lambda: float(rng.uniform(T_lo, max(T_lo + 0.1, T_hi)))
    gap = lambda: float(rng.uniform(wmin + 0.3, wmax + 0.9))
    Wi, Hi = W - 2 * E, H - 2 * E
    if Hi < T_lo:
        return None
    opts = []
    opts.append(("I", Wi - 2 * wmax, 0.5))
    if Hi >= T_lo + 2.5:
        opts.append(("L", (Wi - wmax - T_lo / 2) + (Hi - wmax - T_lo / 2), 0.3))
    if Hi >= 2 * T_lo + 1.5:
        opts.append(("U", 2 * (Wi - wmax - T_lo / 2) + (Hi - T_lo), 0.25))
    ok = [(k, w) for k, mx, w in opts if mx >= 0.8 * tgt / 1.08]
    if ok:
        kind = ok[int(rng.choice(len(ok), p=np.array([w for _, w in ok]) / sum(w for _, w in ok)))][0]
    else:
        kind = max(opts, key=lambda o: o[1])[0]
    bend = 1.08                                        # S 굽이로 늘어나는 몫(어림)
    need = tgt / bend
    rects, pts = [], []
    if kind == "I":
        t1 = min(Hi, T())
        g0, g1 = gap(), gap()
        A = float(np.clip(need + g0 + g1, 4.0, Wi))
        xa = E + rng.uniform(0, Wi - A) * (0.0 if rng.random() < 0.4 else 1.0)
        ya = E + (Hi - t1) * float(rng.choice([0.0, 1.0, rng.uniform(0, 1)])) if Hi > t1 else E
        rects.append([xa, ya, xa + A, ya + t1])
        yc = ya + t1 / 2
        pts = [[xa + g0, yc], [xa + A - g1, yc]]
    elif kind == "L":
        t1, t2 = min(T(), Hi - 2.0), min(T(), Wi - 2.0)
        g0, g1 = gap(), gap()
        share = rng.uniform(0.45, 0.75)
        A1 = float(np.clip(share * need + t2 / 2 + g0, t2 + 2.0, Wi))
        A2 = float(np.clip(need - (A1 - t2 / 2 - g0) + t1 / 2 + g1, t1 + 2.0, Hi))
        xa = E + (Wi - A1) * rng.uniform(0, 1) * (rng.random() < 0.5)
        ya = E + (Hi - A2) * rng.uniform(0, 1) * (rng.random() < 0.5)
        rects.append([xa, ya, xa + A1, ya + t1])
        rects.append([xa, ya, xa + t2, ya + A2])
        yc, xc = ya + t1 / 2, xa + t2 / 2
        pts = [[xa + A1 - g0, yc], [xc, yc], [xc, ya + A2 - g1]]
    else:
        t1, t2, t3 = T(), T(), T()
        if t1 + t3 + 1.5 > Hi:
            f = (Hi - 1.5) / (t1 + t3)
            t1, t3 = t1 * f, t3 * f
        if min(t1, t3) < T_lo:
            return None
        g0, g1 = gap(), gap()
        Hh = float(np.clip(rng.uniform(t1 + t3 + 1.5, Hi + 0.01), t1 + t3 + 1.5, Hi))
        rest = need - (Hh - t1 / 2 - t3 / 2)
        share = rng.uniform(0.25, 0.75)
        A1 = float(np.clip(share * rest + t2 / 2 + g0, t2 + 2.0, Wi))
        A3 = float(np.clip((1 - share) * rest + t2 / 2 + g1, t2 + 2.0, Wi))
        xa = E + (Wi - max(A1, A3)) * rng.uniform(0, 1) * (rng.random() < 0.5)
        ya = E + (Hi - Hh) * float(rng.uniform(0, 1))
        rects.append([xa, ya, xa + A1, ya + t1])
        rects.append([xa, ya, xa + t2, ya + Hh])
        rects.append([xa, ya + Hh - t3, xa + A3, ya + Hh])
        xc = xa + t2 / 2
        pts = [[xa + A1 - g0, ya + t1 / 2], [xc, ya + t1 / 2], [xc, ya + Hh - t3 / 2], [xa + A3 - g1, ya + Hh - t3 / 2]]
    R = np.asarray(rects, float)
    P = np.asarray(pts, float)
    if rng.random() < 0.5:                             # 좌우·상하 뒤집기
        R[:, [0, 2]] = W - R[:, [2, 0]]
        P[:, 0] = W - P[:, 0]
    if rng.random() < 0.5:
        R[:, [1, 3]] = H - R[:, [3, 1]]
        P[:, 1] = H - P[:, 1]
    return kind, R, P


def _spine(rng, P: np.ndarray, room: Optional[np.ndarray], wmin: float, amp: float = 1.0) -> Optional[np.ndarray]:
    """섬 줄기: 틀의 꼭짓점 사이에 꺾는 점 0~3개(옆으로 비킴)를 넣은 꺾은선을 점마다 다른 반지름(0.6~2.5 m)으로 둥글림.
    손으로 깐 호스는 곧게 뻗다 굽는다(일정한 물결이 아님). 방이 주어지면 양쪽 차로가 w_min 넘게 남도록 옆 여유 안에서,
    없으면 amp까지 비킨다."""
    pts = [P[0]]
    for a_, b_ in zip(P[:-1], P[1:]):
        seg = b_ - a_
        L = float(np.linalg.norm(seg))
        nv = np.array([-seg[1], seg[0]]) / max(L, 1e-9)
        k = int(rng.integers(0, 4)) if L > 3.0 else 0
        us = np.sort(rng.uniform(0.15, 0.85, k))
        for u in us:
            q = a_ + seg * u
            sd = rng.choice([-1.0, 1.0])
            if room is not None:
                lim = _available(room, q, nv * sd) - wmin - 0.3
            else:
                lim = amp
            off = rng.uniform(0.25, 1.0) * max(0.0, lim)
            pts.append(q + nv * sd * off)
        pts.append(b_)
    P2 = np.asarray(pts, float)
    keep = [0]
    for i in range(1, len(P2)):
        if np.linalg.norm(P2[i] - P2[keep[-1]]) > 0.8:
            keep.append(i)
    P2 = P2[keep]
    if len(P2) < 2:
        return None
    rc = rng.uniform(0.6, 2.5, len(P2))
    M = _fillet(P2, rc)
    if len(M) < 20:
        return None
    return HS.resample(HS.bend_limit(M, False, 0.6, iters=200), False, 0.05)


def _hook(rng, M: np.ndarray, at_end: bool) -> np.ndarray:
    """섬 줄기 끝을 옆으로 말기(반지름 0.35~0.7 m, 115~220°): 실제 코스의 J 끝(CDC, ICRA 2022·2023·2025, ICCAS 2024)."""
    Q = M if at_end else M[::-1]
    r = rng.uniform(0.35, 0.7)
    ang = rng.uniform(2.0, 3.8)
    e = Q[-1]
    tg = Q[-1] - Q[-6]
    tg = tg / max(np.linalg.norm(tg), 1e-9)
    nv = np.array([-tg[1], tg[0]]) * rng.choice([-1.0, 1.0])
    c = e + nv * r
    v0 = e - c
    sgn = 1.0 if (np.array([-v0[1], v0[0]]) @ tg) > 0 else -1.0
    th = np.linspace(0, ang, max(3, int(ang * r / 0.05)))[1:] * sgn
    arc = c + np.stack([v0[0] * np.cos(th) - v0[1] * np.sin(th), v0[0] * np.sin(th) + v0[1] * np.cos(th)], 1)
    Q = np.vstack([Q, arc])
    return Q if at_end else Q[::-1]


def _band(M, t, wl, wr, tip0, tip1, shape) -> np.ndarray:
    """M에서 (두께/2 + 그쪽 차로 폭)까지. 끝 너머는 반원(끝 돌이 터)."""
    from scipy.spatial import cKDTree
    X, Y = _xy(shape)
    q = np.stack([X.ravel(), Y.ravel()], 1)
    d, k = cKDTree(M).query(q, distance_upper_bound=float(t.max() / 2 + max(wl.max(), wr.max(), tip0, tip1) + 0.2))
    ok = np.isfinite(d)
    k = np.where(ok, k, 0)
    tg = _tangent(M)
    rel = q - M[k]
    cross = tg[k, 0] * rel[:, 1] - tg[k, 1] * rel[:, 0]
    R = t[k] / 2 + np.where(cross > 0, wl[k], wr[k])
    b0 = (k == 0) & (np.einsum("ij,j->i", rel, tg[0]) < 0)
    b1 = (k == len(M) - 1) & (np.einsum("ij,j->i", rel, tg[-1]) > 0)
    R[b0] = t[0] / 2 + tip0
    R[b1] = t[-1] / 2 + tip1
    return (ok & (d <= R)).reshape(shape)


def _polygonize(mask: np.ndarray, tol_m: float) -> np.ndarray:
    """마스크 바깥 둘레를 꺾은선으로 단순화해 다시 칠함(가장 큰 덩어리)."""
    from skimage.measure import approximate_polygon, find_contours
    from skimage.draw import polygon as draw_polygon
    cs = find_contours(np.pad(mask.astype(np.float32), 1), 0.5)
    if not cs:
        return mask
    c = max(cs, key=len)
    c = approximate_polygon(c, tol_m / RES)
    out = np.zeros(mask.shape, bool)
    rr, cc = draw_polygon(c[:, 0] - 1, c[:, 1] - 1, mask.shape)
    out[rr, cc] = True
    return out


def _snap_walls(rng, room: np.ndarray, p_side: float) -> Tuple[np.ndarray, Dict[str, bool]]:
    """방이 바닥 벽 가까이(0.3~1.5 m) 간 쪽은 그 구간을 벽까지 채움(곧은 벽)."""
    Hg, Wg = room.shape
    e = int(round(EDGE / RES))
    out = room.copy()
    sides = {}
    for side in ("bottom", "top", "left", "right"):
        sides[side] = False
        if rng.random() > p_side:
            continue
        snap = int(round(rng.uniform(0.3, 1.5) / RES))
        a = out if side in ("bottom", "top") else out.T
        a = a if side in ("bottom", "left") else a[::-1]
        n = a.shape[0]
        first = np.where(a.any(0), a.argmax(0), n)
        cols = first <= e + snap
        if cols.sum() < int(1.5 / RES):
            continue
        rows = np.arange(n)[:, None]
        a[(rows >= e) & (rows < first[None, :]) & cols[None, :]] = True
        sides[side] = True
    return out, sides


def _wall_band(shape, W, H, sides: Dict[str, bool], near: float = 0.6) -> np.ndarray:
    X, Y = _xy(shape)
    m = np.zeros(shape, bool)
    if sides.get("left"):
        m |= X < EDGE + near
    if sides.get("right"):
        m |= X > W - EDGE - near
    if sides.get("bottom"):
        m |= Y < EDGE + near
    if sides.get("top"):
        m |= Y > H - EDGE - near
    return m


# ------------------------------------------------------------------ 한 번 뽑기
def _attempt(p: dict, rng) -> Optional[dict]:
    from scipy import ndimage
    Wf, Hf = p["width_m"], p["height_m"]
    swap = Hf > Wf                                   # 정규 방향: 긴 변이 가로
    W, H = (Hf, Wf) if swap else (Wf, Hf)
    wmin, wmax = p["w_min"], p["w_max"]
    Wg, Hg = _grid(W, H)
    shape = (Hg, Wg)
    X, Y = _xy(shape)
    E = EDGE
    inset = (X >= E) & (X <= W - E) & (Y >= E) & (Y <= H - E)
    lay = _layout(rng, W, H, p)
    if lay is None:
        return None
    kind, R, P = lay
    mode = "room" if rng.random() < 0.3 else "ring"
    few = p["hairpins"] <= 1
    if mode == "room":
        # 방 = 직사각형 팔. 바닥 가장자리에 닿은 변은 벽(곧음) 또는 안으로 들인 호스, 그 밖의 변은 호스
        wall_side = {k: rng.random() < 0.6 for k in ("left", "right", "bottom", "top")}
        room = np.zeros(shape, bool)
        for xa, ya, xb, yb in R:
            ins = {}
            for k, on in (("left", xa <= E + 1e-6), ("right", xb >= W - E - 1e-6), ("bottom", ya <= E + 1e-6),
                          ("top", yb >= H - E - 1e-6)):
                ins[k] = 0.0 if (on and wall_side[k]) else (rng.uniform(0.05, 0.6) if on else 0.0)
            room |= (X >= xa + ins["left"]) & (X <= xb - ins["right"]) & (Y >= ya + ins["bottom"]) & (Y <= yb - ins["top"])
        walls_m = _wall_band(shape, W, H, wall_side) & room
        sig = rng.uniform(0.2, 0.7) / RES
        room = ((ndimage.gaussian_filter(room.astype(np.float32), sig) > 0.5) & room) | (room & walls_m)
        M = _spine(rng, P, room, wmin)
        if M is None:
            return None
        for end in (True, False):
            if rng.random() < 0.2:
                M = _hook(rng, M, end)
        n = len(M)
        s = _arclen(M)
        t = np.full(n, HS.HOSE_D)
        if rng.random() < 0.35 and s[-1] > 6:         # 굵은 섬: 양쪽 차로가 w_min 넘게 남는 만큼만
            tg_ = _tangent(M)
            nv_ = np.stack([-tg_[:, 1], tg_[:, 0]], 1)
            idx = np.arange(0, n, 4)
            av = np.array([min(_available(room, M[i], nv_[i]), _available(room, M[i], -nv_[i])) for i in idx])
            tmax = np.interp(np.arange(n), idx, 2 * (av - wmin - 0.2))
            thick = rng.uniform(0.8, 3.0) * (0.5 + 0.5 * _smooth1(rng, n, 0.05, (4.0, 12.0), 3)) - rng.uniform(0.0, 0.8)
            thick *= np.clip(np.minimum(s, s[-1] - s) / 1.0, 0.3, 1.0) ** 0.5
            t = np.maximum(HS.HOSE_D, np.minimum(HS.HOSE_D + np.clip(thick, 0, None), tmax))
    else:
        # 방 = 섬 줄기를 따라 깐 바깥 호스: M 양쪽 차로 폭(천천히 바뀜, 빈터) + 끝 돌이 터를 크게 다듬은 둘레
        M = _spine(rng, P, None, wmin, amp=rng.uniform(0.3, 1.6))
        if M is None:
            return None
        for end in (True, False):
            if rng.random() < 0.2:
                M = _hook(rng, M, end)
        n = len(M)
        s = _arclen(M)
        Lm = float(s[-1])
        t = np.full(n, HS.HOSE_D)
        if rng.random() < 0.8 and Lm > 6:           # 굵은 섬(실제 13개 중 9개): 구간마다 0.1~3 m로 천천히 바뀜
            thick = rng.uniform(0.8, 3.0) * (0.5 + 0.5 * _smooth1(rng, n, 0.05, (4.0, 12.0), 3)) - rng.uniform(0.0, 0.8)
            t = np.maximum(t, HS.HOSE_D + np.clip(thick, 0.0, None))
            t *= np.clip(np.minimum(s, Lm - s) / 1.0, 0.3, 1.0) ** 0.5
            t = np.maximum(t, HS.HOSE_D)
        w0 = float(rng.uniform(wmin, 0.5 * (wmin + wmax) + 0.1))
        wl = w0 + rng.uniform(-0.1, 0.2) + 0.4 * (wmax - wmin) * _smooth1(rng, n, 0.05, (3.0, 9.0))
        wr = w0 + rng.uniform(-0.1, 0.2) + 0.4 * (wmax - wmin) * _smooth1(rng, n, 0.05, (3.0, 9.0))
        for _ in range(int(rng.choice([0, 1, 1, 2]))):
            (wl if rng.random() < 0.5 else wr)[:] += rng.uniform(0.5, 1.5) * _bump(s, rng.uniform(0.1, 0.9) * Lm,
                                                                                 rng.uniform(0.8, 2.0))
        wl = np.maximum(wl, wmin + 0.05)
        wr = np.maximum(wr, wmin + 0.05)
        tips = [max(wl[e_], wr[e_]) + rng.uniform(0.0, 0.5) + (rng.uniform(0.3, 1.0) if few and rng.random() < 0.6 else 0.0)
                for e_ in (0, n - 1)]
        band = _band(M, t, wl, wr, tips[0], tips[1], shape)
        sig = rng.uniform(0.4, 1.3) / RES
        room = ((ndimage.gaussian_filter(band.astype(np.float32), sig) > rng.uniform(0.35, 0.5)) | band) & inset
        # 바깥 호스는 손으로 깐다: 곧게 뻗다 꺾이는 꺾은선(0.25~0.7 m 오차로 단순화) + 꺾인 곳만 조금 둥글게
        core = _band(M, t, np.minimum(wl, wmin + 0.1), np.minimum(wr, wmin + 0.1), tips[0], tips[1], shape)
        room = (_polygonize(room, rng.uniform(0.25, 0.7)) | core) & inset
        room = ndimage.gaussian_filter(room.astype(np.float32), rng.uniform(0.1, 0.3) / RES) > 0.5
        room, wall_side = _snap_walls(rng, room, 0.35)
        walls_m = _wall_band(shape, W, H, wall_side) & room
    walls_m = ndimage.binary_dilation(walls_m, iterations=2) & room
    # 호스 쪽 둘레: 움푹·불룩 0~3곳, 작은 혹(3~9 cm, 파장 0.8~2.5 m). 벽은 곧게
    sd = _sdist(room)
    bnd = np.argwhere((np.abs(sd) < RES) & ~ndimage.binary_dilation(walls_m, iterations=int(0.4 / RES)))
    for _ in range(int(rng.choice([0, 1, 1, 2, 3]))):
        if len(bnd) == 0:
            break
        i, j = bnd[int(rng.integers(len(bnd)))]
        cx, cy = (j + 0.5) * RES, (i + 0.5) * RES
        rx, ry = rng.uniform(0.5, 1.6), rng.uniform(0.3, 1.0)
        th = rng.uniform(0, math.pi)
        u = ((X - cx) * math.cos(th) + (Y - cy) * math.sin(th)) / rx
        v = (-(X - cx) * math.sin(th) + (Y - cy) * math.cos(th)) / ry
        blob = u * u + v * v <= 1.0
        if rng.random() < 0.6:
            room &= ~(blob & ~walls_m)
        else:
            room |= blob & inset
    sd = _sdist(room)
    noise = _smooth_noise2(rng, shape, (0.8, 2.5)) * rng.uniform(0.03, 0.09)
    keep = ndimage.binary_dilation(walls_m, iterations=int(0.3 / RES))
    room = np.where(keep, room, sd + noise > 0) & inset
    room = ndimage.binary_opening(room, iterations=2) | (room & walls_m)
    # 안쪽 호스: 섬 줄기(+끝 혹), 곁가지, 반도
    Lm = float(s[-1])
    knobs = [rng.uniform(0.15, 0.38) if rng.random() < (0.4 if few else 0.15) else 0.0 for _ in range(2)]
    hose = np.zeros(shape, bool)
    _stamp(hose, M, t / 2)
    for end, r in zip((0, n - 1), knobs):
        if r > 0:
            _stamp(hose, M[end:end + 1], r)
    tg = _tangent(M)
    nrm = np.stack([-tg[:, 1], tg[:, 0]], 1)
    # 곁가지·반도는 곧은 곳에만(앞뒤 1.5 m 안 |곡률| < 0.2, 끝에서 2 m 넘게): 굽이에 붙으면 굽이 안쪽이 좁아져 차가 걸린다
    from scipy.ndimage import maximum_filter1d
    kap = maximum_filter1d(np.abs(HS.curvature(M, False)), size=61, mode="nearest")
    straight_i = np.nonzero((kap < 0.2) & (s > 2.0) & (s < s[-1] - 2.0))[0]
    for _ in range(int(rng.choice([0, 0, 1, 1, 2]))):  # 곁가지(섬에서 옆으로 0.3~1 m, ICRA 2022·2023)
        if len(straight_i) == 0:
            break
        i0 = int(straight_i[int(rng.integers(len(straight_i)))])
        nv = nrm[i0] * rng.choice([-1.0, 1.0])
        base = M[i0] + nv * t[i0] / 2
        a_ = _available(room, base + nv * 0.05, nv)
        ln = rng.uniform(0.3, 1.0)
        if a_ - ln < wmin + 0.3:
            continue
        dirv = nv + tg[i0] * rng.uniform(-0.3, 0.3)
        dirv = dirv / np.linalg.norm(dirv)
        Ps = base + dirv * np.linspace(-0.05, ln, max(3, int(ln / 0.02)))[:, None]
        _stamp(hose, Ps, HS.HOSE_D / 2)
        if rng.random() < 0.3:
            _stamp(hose, Ps[-1:], rng.uniform(0.1, 0.2))
    for _ in range(int(rng.choice([0, 0, 0, 1, 2]))):  # 작은 덩이(호스 이음매·기둥, 0.1~0.2 m)를 섬 줄기에
        _stamp(hose, M[int(rng.integers(n))][None, :], rng.uniform(0.1, 0.2))
    n_pen = int(rng.choice([0, 1, 1, 2, 3] if mode == "room" else [0, 1, 1, 2]))
    placed = []
    for _ in range(12):
        if len(placed) >= n_pen:
            break
        if len(straight_i) == 0:
            break
        i0 = int(straight_i[int(rng.integers(len(straight_i)))])
        s0 = float(s[i0])
        if any(abs(s0 - q) < 2.5 for q in placed):
            continue
        nv = nrm[i0] * rng.choice([-1.0, 1.0])
        start = M[i0] + nv * t[i0] / 2
        a = _available(room, start + nv * 0.05, nv)
        if a >= 5.9 or a - 1.0 < wmin + 0.2:
            continue
        g = rng.uniform(wmin + 0.2, max(wmin + 0.2, min(wmax, a - 1.0)))
        L_pen = a - g
        outer = start + nv * (a + 0.12)
        tip = start + nv * g
        mid = 0.5 * (outer + tip) + tg[i0] * rng.uniform(-0.2, 0.2) * L_pen
        Pp = [outer, mid, tip]
        if rng.random() < 0.3:                       # 끝이 옆으로 말림
            Pp.append(tip + tg[i0] * rng.choice([-1, 1]) * rng.uniform(0.25, 0.5) + nv * 0.1)
        Pp = HS.resample(HS.catmull_rom(np.asarray(Pp), False, 0.02), False, 0.02)
        _stamp(hose, Pp, HS.HOSE_D / 2)
        placed.append(s0)
    lane = room & ~hose
    lab, nl = ndimage.label(lane)
    if nl == 0:
        return None
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    lane = lab == int(np.argmax(sizes))
    holes = ndimage.binary_fill_holes(lane) & ~lane
    hl, nh = ndimage.label(holes)
    big = int(np.sum(np.bincount(hl.ravel())[1:] * RES * RES > HS.HOLE_MIN)) if nh else 0
    if big != 1:
        return None
    hoses = HS.extract_from_lane(lane, (0.0, 0.0), RES, HS.HOSE_D)
    _wobble_hoses(rng, hoses, W, H)
    if swap:                                         # 바닥이 세로로 길면 돌려 놓음(x <-> y)
        for hh in hoses:
            hh["pts"] = [[y, x] for x, y in hh["pts"]]
    floor = [0.0, 0.0, round(Wf, 2), round(Hf, 2)]
    direction = "ccw" if rng.random() < 0.5 else "cw"
    return {"doc": {"hoses": hoses, "floor": floor, "direction": direction}, "kind": f"{mode}-{kind}",
            "walls": [k for k, v in wall_side.items() if v], "peninsulas": len(placed),
            "knobs": int(sum(1 for r in knobs if r > 0))}


def _wobble_hoses(rng, hoses: List[dict], W: float, H: float) -> None:
    """호스마다 1~4 cm로 조금씩 옆으로 휨(파장 1.2~4 m). 방 벽(바닥 가장자리 위) 점과 열린 호스의 끝은 그대로."""
    for hh in hoses:
        P = np.asarray(hh["pts"], float)
        if len(P) < 4:
            continue
        seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]) if hh["closed"] else P, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])[: len(P)]
        L = float(seg.sum())
        amp = rng.uniform(0.01, 0.04)
        off = np.zeros(len(P))
        for _ in range(3):
            lam = rng.uniform(1.2, 4.0)
            if hh["closed"]:
                lam = L / max(1, round(L / lam))
            off += rng.uniform(-1, 1) * np.sin(2 * math.pi * s / lam + rng.uniform(0, 6.3))
        off = amp * off / max(np.abs(off).max(), 1e-9)
        if not hh["closed"]:
            off *= np.clip(np.minimum(s, L - s) / 0.6, 0, 1)
        wall = np.minimum.reduce([P[:, 0], W - P[:, 0], P[:, 1], H - P[:, 1]]) < EDGE + 0.02
        off[wall] = 0.0
        tg = _tangent(P)
        P = P + np.stack([-tg[:, 1], tg[:, 0]], 1) * off[:, None]
        hh["pts"] = [[round(float(x), 3), round(float(y), 3)] for x, y in P]


def _bay_area(b: dict, far_m: float = 3.0) -> float:
    """중심선에서 far_m 넘게 떨어진 차로 넓이[m²]: 고리가 지나지 않는 큰 빈터(U 안쪽이 통째로 차로가 된 꼴)."""
    from scipy import ndimage
    lane, res = b["lane"], b["res"]
    ox, oy = b["origin"]
    cl = HS.resample(np.asarray(b["centerline"], float), True, res / 2)
    m = np.zeros(lane.shape, bool)
    j = np.clip(((cl[:, 0] - ox) / res).astype(int), 0, lane.shape[1] - 1)
    i = np.clip(((cl[:, 1] - oy) / res).astype(int), 0, lane.shape[0] - 1)
    m[i, j] = True
    d = ndimage.distance_transform_edt(~m) * res
    return float(np.sum(lane & (d > far_m)) * res * res)


def score(stats: dict, p: dict) -> float:
    """사용자 값에서 얼마나 먼가(작을수록 좋음) + 실제 코스 범위 밖 벌점."""
    s = abs(stats["length_m"] - p["length_m"]) / max(p["length_m"], 1.0)
    s += 0.25 * abs(stats["hairpins"] - p["hairpins"])
    if stats["min_width_m"] < p["w_min"] - 0.2:
        s += 2.0 * (p["w_min"] - 0.2 - stats["min_width_m"])
    for k, (lo, hi) in REAL_RANGE.items():
        v = stats[k]
        if v < lo:
            s += 5.0 * (lo - v) / max(lo, 1e-3)
        elif v > hi:
            s += 5.0 * (v - hi) / max(hi, 1e-3)
    return s


def generate(params: dict, seed: int, max_tries: int = 14, budget_s: float = 0.0) -> dict:
    """{doc, centerline, stats, params, tries}. 시도 중 가장 맞는 것(같은 시드면 같은 결과: 시도 수는 시간이 아니라 횟수로
    끊는다. budget_s > 0이면 그 시간이 지나도 끊지만 결과가 PC 속도에 따라 달라짐)."""
    from . import course_metrics as CM
    from . import stages as ST
    p = clean_params(params)
    rng = np.random.default_rng(int(seed) * 7919 + 17)
    best = None
    cands = []
    t0 = time.time()
    tries = 0
    short = 0.0
    ST.step("generate", ratio=0.0)          # (11-30) 단계 알림(코스 자동 생성 일 안에서만): 시도 수 / 최대 시도
    for _ in range(max_tries):
        if tries:
            ST.progress(tries / max_tries, note=f"{tries}/{max_tries}")
        tries += 1
        a = _attempt(p, np.random.default_rng(rng.integers(1 << 62)))
        if a is None:
            continue
        b = HS.build(a["doc"])
        if not b["closed"] or b["centerline"] is None:
            continue
        if _bay_area(b) > 3.0:                         # 고리 밖 큰 빈터(차가 들어가 헤맴)
            continue
        st = CM.measure(b["lane"], b["origin"], b["res"], b["centerline"])
        if st["min_width_m"] < 0.8 or st["length_m"] < 25.0:
            short = max(short, st["length_m"])
            continue
        sc = score(st, p)
        tight = sum(len(HS.tight_spots(c[0], hh["closed"])) for c, hh in zip(b["curves"], b["doc"]["hoses"]))
        sc += 0.5 * tight                             # 호스가 0.3 m보다 세게 꺾인 곳(실제로 깔 수 없음)
        cands.append((sc, tries, a, b, st))
        if best is None or sc < best[0]:
            best = (sc, a, b, st)
        if sc < 0.10 or (budget_s > 0 and time.time() - t0 > budget_s and best is not None):
            break
    # 차가 돌 수 있는지(차로 안 최소 곡률 선의 반지름 >= 차의 최소 회전 반지름 × 1.15): 점수 차례로 처음 통과하는 것
    ST.step("turn_check")
    car = HS.car_dims()
    for sc, _k, a, b, st in sorted(cands, key=lambda c: (c[0], c[1]))[:4]:
        r, _ = HS.min_radius_line(b["lane"], b["origin"], b["res"], b["centerline"], car["width"])
        if r >= 1.15 * car["r_min"]:
            best = (sc, a, b, st)
            break
    if best is None:
        if short > 0:
            raise ValueError(f"이 바닥에는 {short:.0f} m까지만 들어갑니다(25 m 넘게 만들려면 바닥을 넓히거나 폭을 줄이십시오)")
        raise ValueError("이 바닥 크기와 폭으로는 코스를 만들지 못했습니다")
    sc, a, b, st = best
    doc = a["doc"]
    cl = b["centerline"]
    doc["start"] = {"x": round(float(cl[0, 0]), 3), "y": round(float(cl[0, 1]), 3)}
    return {"doc": HS.clean_doc(doc), "centerline": cl, "stats": st, "params": p, "tries": tries, "score": round(sc, 3),
            "kind": a.get("kind")}
