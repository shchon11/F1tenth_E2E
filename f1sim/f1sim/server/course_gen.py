"""새 트랙 생성기(M4, 설계서 §6): 바닥(방) 위에 덕트 호스로 깐 실내 코스를 무작위로 만든다. 옛 `trackgen.py`를 대신한다.

실제 대회 코스 13개(현장 스캔)를 보면 호스는 방을 칸으로 나누듯 깔린다: 바깥 호스가 방 가장자리를 따라 돌고, 안쪽 칸막이(호스 한
가닥, 때로는 두꺼운 섬)에 차로가 접혀 나란히 달린다(ICCAS 2024의 빗 모양, IV 2024의 뱀 모양, ICCAS 2025의 긴 칸막이 하나).
이 생성기는 그 짜임을 그대로 만든다.

1. 칸 나누기: 바닥을 차로 칸(한 칸 = 차로 폭 + 호스, 줄·칸마다 폭이 다름) 격자로 나누고, 2×2 칸을 한 덩어리로 묶은 성긴 격자에서
   덩어리 몇 개(S, 길이에 맞춰)를 이어 붙인다. 빠진 덩어리는 방의 빈 구석(바깥) 또는 섬.
2. 바퀴: S 위의 무작위 펼친 나무(곧게 가려는 성향을 줌)를 둘러 도는 길 = 고운 칸을 하나씩 한 번 지나는 닫힌 고리. 이 고리에서
   이어지지 않는 맞닿은 두 칸 사이마다 호스 한 가닥(칸막이)이 놓인다: 나무 가지 = 안쪽 칸막이, 그 사이 = 바깥에서 들어온 이빨.
3. 굵은 칸막이: 나무의 가장 긴 길 일부를 두꺼운 섬(0.3~1.4 m, 천천히 굵기가 바뀜)으로. 그 옆 칸은 그만큼 넓혀 차로 폭을 지킨다.
4. 휘기: 느린 무작위 변위 마당으로 전체를 조금 휜다(곧게 깐 호스도 자로 그은 듯 곧지 않다). 바깥 모서리는 둥글게.
5. 호스 선 뽑기: 차로 둘레의 호스 띠를 가늘게 해 선으로(`hoses.extract_from_lane`, 스캔 코스와 같은 길), 호스마다 조금씩 휘게.
6. 호스 선으로 코스를 다시 만들어(`hoses.build`) 재고(`course_metrics`), 사용자 값(길이·헤어핀)과 실제 코스 범위에 가장 맞는 것을
   고른다(몇 번 뽑아 봄).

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
REAL_RANGE = {"curv_p95": (0.80, 1.40), "straight_frac": (0.28, 0.62), "width_cv": (0.12, 0.48)}
EDGE = 0.25                       # 바깥 호스 중심이 바닥 가장자리에서 떨어진 거리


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


# ------------------------------------------------------------------ 격자 위의 고리
def _grow_region(rng, nc: int, nr: int, n_want: int) -> np.ndarray:
    """성긴 격자에서 이어진 덩어리 n_want개(무작위로 붙여 감, 이웃이 많은 칸을 조금 더 좋아함). (nr, nc) bool."""
    S = np.zeros((nr, nc), bool)
    if n_want >= nr * nc:
        S[:] = True
        return S
    start = (int(rng.integers(nr)), int(rng.integers(nc)))
    S[start] = True
    while S.sum() < n_want:
        cand = {}
        for (i, j) in zip(*np.nonzero(S)):
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < nr and 0 <= b < nc and not S[a, b]:
                    nb = sum(1 for e, f in ((1, 0), (-1, 0), (0, 1), (0, -1))
                             if 0 <= a + e < nr and 0 <= b + f < nc and S[a + e, b + f])
                    cand[(a, b)] = nb
        if not cand:
            break
        keys = list(cand)
        w = np.array([1.0 + 1.6 * (cand[k] - 1) for k in keys])
        k = keys[int(rng.choice(len(keys), p=w / w.sum()))]
        S[k] = True
    return S


def _spanning_tree(rng, S: np.ndarray, straight: float) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """S 위의 무작위 펼친 나무(깊이 우선, 곧게 가려는 확률 straight). 가지 수가 적은 긴 길이 나온다."""
    nodes = list(zip(*np.nonzero(S)))
    start = nodes[int(rng.integers(len(nodes)))]
    seen = {start}
    edges = []
    stack = [(start, None)]
    while stack:
        cur, d0 = stack[-1]
        nb = []
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = (cur[0] + d[0], cur[1] + d[1])
            if 0 <= q[0] < S.shape[0] and 0 <= q[1] < S.shape[1] and S[q] and q not in seen:
                nb.append((q, d))
        if not nb:
            stack.pop()
            continue
        pick = None
        if d0 is not None and rng.random() < straight:
            pick = next((x for x in nb if x[1] == d0), None)
        if pick is None:
            pick = nb[int(rng.integers(len(nb)))]
        q, d = pick
        seen.add(q)
        edges.append((cur, q))
        stack.append((q, d))
    return edges


def _cycle_walls(S: np.ndarray, edges) -> Tuple[np.ndarray, List[Tuple[Tuple[int, int], Tuple[int, int]]]]:
    """나무를 둘러 도는 고운 칸 고리 -> (고운 칸 S2 (2nr, 2nc), 이어지지 않은 맞닿은 고운 칸 쌍 = 칸막이 자리)."""
    nr, nc = S.shape
    E = set()
    for a, b in edges:
        E.add((a, b))
        E.add((b, a))
    S2 = np.repeat(np.repeat(S, 2, 0), 2, 1)
    conn = set()

    def link(p, q):
        conn.add((p, q))
        conn.add((q, p))

    for (i, j) in zip(*np.nonzero(S)):
        r0, c0 = 2 * i, 2 * j                 # 고운 칸: (r0, c0) 아래왼, (r0, c0+1) 아래오, (r0+1, c0) 위왼, (r0+1, c0+1) 위오
        if ((i, j), (i + 1, j)) not in E:     # 위로 가는 가지가 없으면 위의 두 칸이 이어짐
            link((r0 + 1, c0), (r0 + 1, c0 + 1))
        if ((i, j), (i - 1, j)) not in E:
            link((r0, c0), (r0, c0 + 1))
        if ((i, j), (i, j - 1)) not in E:
            link((r0, c0), (r0 + 1, c0))
        if ((i, j), (i, j + 1)) not in E:
            link((r0, c0 + 1), (r0 + 1, c0 + 1))
        if ((i, j), (i, j + 1)) in E:         # 오른쪽 덩어리로 건너감(가지 위·아래)
            link((r0, c0 + 1), (r0, c0 + 2))
            link((r0 + 1, c0 + 1), (r0 + 1, c0 + 2))
        if ((i, j), (i + 1, j)) in E:
            link((r0 + 1, c0), (r0 + 2, c0))
            link((r0 + 1, c0 + 1), (r0 + 2, c0 + 1))
    walls = []
    H2, W2 = S2.shape
    for r in range(H2):
        for c in range(W2):
            if not S2[r, c]:
                continue
            for q in ((r + 1, c), (r, c + 1)):
                if q[0] < H2 and q[1] < W2 and S2[q] and ((r, c), q) not in conn:
                    walls.append(((r, c), q))
    return S2, walls


def _longest_path(edges) -> List[Tuple[int, int]]:
    from collections import defaultdict, deque
    g = defaultdict(list)
    for a, b in edges:
        g[a].append(b)
        g[b].append(a)
    if not g:
        return []

    def far(s):
        prev = {s: None}
        dq = deque([s])
        last = s
        while dq:
            u = dq.popleft()
            last = u
            for v in g[u]:
                if v not in prev:
                    prev[v] = u
                    dq.append(v)
        return last, prev
    a, _ = far(next(iter(g)))
    b, prev = far(a)
    path = [b]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])
    return path


# ------------------------------------------------------------------ 무작위 마당
def _smooth_noise2(rng, shape, res, lam_m: float, n: int = 5) -> np.ndarray:
    H, W = shape
    y, x = np.mgrid[0:H, 0:W] * res
    f = np.zeros(shape)
    for _ in range(n):
        lam = lam_m * rng.uniform(0.7, 1.5)
        th = rng.uniform(0, math.pi)
        f += rng.uniform(0.5, 1.0) * np.cos(2 * math.pi / lam * (x * math.cos(th) + y * math.sin(th)) + rng.uniform(0, 6.3))
    return f / max(np.abs(f).max(), 1e-9)


def _stamp(mask, origin, res, pts: np.ndarray, radius) -> None:
    from scipy.spatial import cKDTree
    H, W = mask.shape
    r = np.broadcast_to(np.asarray(radius, float), (len(pts),))
    rmax = float(r.max())
    lo = np.floor((pts.min(0) - rmax - origin) / res).astype(int) - 1
    hi = np.ceil((pts.max(0) + rmax - origin) / res).astype(int) + 1
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [W - 1, H - 1])
    if (hi < lo).any():
        return
    jj, ii = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    q = np.stack([origin[0] + (jj.ravel() + 0.5) * res, origin[1] + (ii.ravel() + 0.5) * res], 1)
    d, k = cKDTree(pts).query(q)
    hit = d <= r[k]
    mask[ii.ravel()[hit], jj.ravel()[hit]] = True


def _wobble_hoses(rng, hoses: List[dict]) -> None:
    """호스마다 1~3.5 cm로 조금씩 옆으로 휨(파장 1.5~4 m). 열린 호스의 끝(다른 호스에 닿은 자리)은 그대로."""
    for hh in hoses:
        P = np.asarray(hh["pts"], float)
        if len(P) < 4:
            continue
        seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]) if hh["closed"] else P, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])[: len(P)]
        L = float(seg.sum())
        amp = rng.uniform(0.01, 0.035)
        off = np.zeros(len(P))
        for _ in range(3):
            lam = rng.uniform(1.5, 4.0)
            if hh["closed"]:
                lam = L / max(1, round(L / lam))
            off += rng.uniform(-1, 1) * np.sin(2 * math.pi * s / lam + rng.uniform(0, 6.3))
        off = amp * off / max(np.abs(off).max(), 1e-9)
        if not hh["closed"]:
            taper = np.clip(np.minimum(s, L - s) / 0.6, 0, 1)
            off *= taper
        tg = np.gradient(P, axis=0)
        tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
        P = P + np.stack([-tg[:, 1], tg[:, 0]], 1) * off[:, None]
        hh["pts"] = [[round(float(x), 3), round(float(y), 3)] for x, y in P]


# ------------------------------------------------------------------ 한 번 뽑기
def _attempt(p: dict, rng) -> Optional[dict]:
    from scipy import ndimage
    Wf, Hf = p["width_m"], p["height_m"]
    h = HS.HOSE_D
    wmin, wmax = p["w_min"], p["w_max"]
    floor = [0.0, 0.0, Wf, Hf]
    Weff, Heff = Wf - 2 * EDGE, Hf - 2 * EDGE
    # 두 짜임: 접힘(나무를 둘러 도는 고리: 칸막이에 차로가 접힘) / 고리(섬 하나를 도는 한 차로: IFAC·CDC·PNU·IV 2026 꼴).
    # 헤어핀을 적게 원할수록 고리를 자주 고른다(접힘은 헤어핀이 둘 이상 생김)
    ring = rng.random() < {0: 0.85, 1: 0.7, 2: 0.4}.get(int(p["hairpins"]), 0.15)
    if ring:
        pbar = 0.5 * (rng.uniform(wmin, wmax) + h)        # 고운 칸 둘이 차로 하나
    else:
        pbar = rng.uniform(wmin, wmax) + h
    nc = max(1, int(Weff // (2 * pbar)))
    nr = max(1, int(Heff // (2 * pbar)))
    if nc * nr < 2:
        nc, nr = (2, 1) if Weff >= Heff else (1, 2)
    if ring:
        if nc < 3 or nr < 3:
            return None
        # 섬(덩어리 몇 개를 이어 붙인 무작위 모양) 둘레 한 겹이 차로. 섬 크기는 길이에 맞춰(둘레 ~ 길이 / 덩어리 간격)
        from scipy import ndimage as _nd
        per = p["length_m"] / (2 * pbar)              # 차로 중심선이 지나는 덩어리 수
        n_hole = int(np.clip(round(max(1.0, per / 4.0 - 1) ** 2 * rng.uniform(0.6, 1.5)), 1, max(1, (nc - 2) * (nr - 2))))
        if rng.random() < 0.5:                         # 길쭉한 섬(IFAC·ICRA 2023처럼)
            n_hole = int(np.clip(round(per / 2 - 3), 1, max(1, (nc - 2) * (nr - 2))))
        hole_in = _grow_region(rng, nc - 2, nr - 2, n_hole)
        if rng.random() < 0.5 and n_hole >= 2:       # 길쭉하게: 한 줄로 다시 뽑음
            hole_in = np.zeros((nr - 2, nc - 2), bool)
            if nc - 2 >= nr - 2:
                r_ = int(rng.integers(0, nr - 2))
                L_ = int(min(n_hole, nc - 2))
                c_ = int(rng.integers(0, nc - 2 - L_ + 1))
                hole_in[r_, c_:c_ + L_] = True
            else:
                c_ = int(rng.integers(0, nc - 2))
                L_ = int(min(n_hole, nr - 2))
                r_ = int(rng.integers(0, nr - 2 - L_ + 1))
                hole_in[r_:r_ + L_, c_] = True
        hole = np.zeros((nr, nc), bool)
        hole[1:-1, 1:-1] = _nd.binary_fill_holes(hole_in)
        S = _nd.binary_dilation(hole, structure=np.ones((3, 3), bool)) & ~hole
        edges = []
        S2 = np.repeat(np.repeat(S, 2, 0), 2, 1)
        wall_pairs = []
    else:
        n_full = nc * nr
        n_want = int(np.clip(round(p["length_m"] / (4 * pbar) * rng.uniform(0.85, 1.15)), 2, n_full))
        S = _grow_region(rng, nc, nr, n_want)
        straight = rng.uniform(0.35, 0.9)
        edges = _spanning_tree(rng, S, straight)
        S2, wall_pairs = _cycle_walls(S, edges)
    nr2, nc2 = S2.shape
    # 굵은 칸막이: 나무의 가장 긴 길 일부
    fat = {}
    if rng.random() < (0.85 if len(edges) <= 4 else 0.55) and len(edges) >= 1:
        path = _longest_path(edges)
        if len(path) >= 2:
            k0 = int(rng.integers(0, max(1, len(path) - 1)))
            k1 = int(min(len(path), k0 + rng.integers(2, max(3, len(path) + 1))))
            tmax = rng.uniform(0.3, 1.6)
            for a, b in zip(path[k0:k1 - 1], path[k0 + 1:k1]):
                fat[(a, b)] = fat[(b, a)] = tmax * rng.uniform(0.55, 1.0)
    # 줄·칸 폭: 차로 폭 무작위 + 호스. 굵은 칸막이 옆은 그만큼 넓힘
    if ring:
        cw = rng.uniform(wmin, wmax, nc2 // 2) + h
        rw = rng.uniform(wmin, wmax, nr2 // 2) + h
        colw = np.repeat(cw / 2, 2)
        roww = np.repeat(rw / 2, 2)
    else:
        colw = rng.uniform(wmin, wmax, nc2) + h
        roww = rng.uniform(wmin, wmax, nr2) + h
    for (a, b), t in fat.items():
        if a[0] == b[0]:          # 가로 가지: 덩어리 가운데 가로선(고운 줄 2i, 2i+1 사이)
            i = a[0]
            for r in (2 * i, 2 * i + 1):
                roww[r] = max(roww[r], wmin + 0.5 * (t + h) + h * 0.5 + 0.05)
        else:
            j = a[1]
            for c in (2 * j, 2 * j + 1):
                colw[c] = max(colw[c], wmin + 0.5 * (t + h) + h * 0.5 + 0.05)
    # 바닥에 맞춤(넘치면 줄이되 차로가 폭 하한 아래로 가면 버림)
    sx = min(1.0, Weff / colw.sum())
    sy = min(1.0, Heff / roww.sum())
    colw *= sx
    roww *= sy
    if not ring and (colw.min() - h < wmin * 0.92 or roww.min() - h < wmin * 0.92):
        return None
    if ring and (2 * colw.min() - h < wmin * 0.92 or 2 * roww.min() - h < wmin * 0.92):
        return None
    X = np.concatenate([[0.0], np.cumsum(colw)]) + EDGE + rng.uniform(0, max(0.0, Weff - colw.sum()))
    Y = np.concatenate([[0.0], np.cumsum(roww)]) + EDGE + rng.uniform(0, max(0.0, Heff - roww.sum()))
    origin = np.array([-0.5, -0.5])
    Hg = int(math.ceil((Hf + 1.0) / RES))
    Wg = int(math.ceil((Wf + 1.0) / RES))
    jj = np.arange(Wg)
    ii = np.arange(Hg)
    cx = origin[0] + (jj + 0.5) * RES
    cy = origin[1] + (ii + 0.5) * RES
    # 고운 칸 번호(칸 밖 = -1)
    ci = np.searchsorted(X, cx, side="right") - 1
    ri = np.searchsorted(Y, cy, side="right") - 1
    okc = (ci >= 0) & (ci < nc2)
    okr = (ri >= 0) & (ri < nr2)
    region = np.zeros((Hg, Wg), bool)
    rr, cc = np.meshgrid(np.clip(ri, 0, nr2 - 1), np.clip(ci, 0, nc2 - 1), indexing="ij")
    region = S2[rr, cc] & okr[:, None] & okc[None, :]
    # 칸막이 선(고운 칸 경계의 선분) -> 점들
    segs = []
    for (r, c), (r2, c2) in wall_pairs:
        if r2 == r:               # 가로로 맞닿음: 세로 선분 x = X[c+1], y in [Y[r], Y[r+1]]
            segs.append((np.array([X[c + 1], Y[r]]), np.array([X[c + 1], Y[r + 1]]), (r, c, "v")))
        else:
            segs.append((np.array([X[c], Y[r + 1]]), np.array([X[c + 1], Y[r + 1]]), (r, c, "h")))
    # 굵은 칸막이 선분(덩어리 가운데 -> 덩어리 가운데)
    fat_lines = []
    done = set()
    for (a, b), t in fat.items():
        if (b, a) in done:
            continue
        done.add((a, b))
        pa = np.array([X[2 * a[1] + 1], Y[2 * a[0] + 1]])
        pb = np.array([X[2 * b[1] + 1], Y[2 * b[0] + 1]])
        fat_lines.append((pa, pb, t))
    # 휘기: 느린 변위 마당
    amp = rng.uniform(0.25, 0.65)
    lam = rng.uniform(8.0, 16.0)
    Dx = amp * _smooth_noise2(rng, (Hg, Wg), RES, lam, 3)
    Dy = amp * _smooth_noise2(rng, (Hg, Wg), RES, lam, 3)
    if rng.random() < 0.25:
        # 긴 축을 따라 물결(ICRA 2023처럼 차로가 통째로 굽이침): 기울기 0.55 rad 안
        lw = rng.uniform(4.0, 8.0)
        aw = rng.uniform(0.2, 0.4 * lw / (2 * math.pi))
        yy0, xx0 = np.mgrid[0:Hg, 0:Wg] * RES
        ph = rng.uniform(0, 6.3)
        if Wf >= Hf:
            Dy = Dy + aw * np.sin(2 * math.pi * xx0 / lw + ph) * np.clip(rng.uniform(0.3, 1.0) + 0.0 * yy0, 0, 1)
        else:
            Dx = Dx + aw * np.sin(2 * math.pi * yy0 / lw + ph)

    def warp_pts(P):
        j_ = np.clip(((P[:, 0] - origin[0]) / RES).astype(int), 0, Wg - 1)
        i_ = np.clip(((P[:, 1] - origin[1]) / RES).astype(int), 0, Hg - 1)
        return P + np.stack([Dx[i_, j_], Dy[i_, j_]], 1)

    yy, xx = np.mgrid[0:Hg, 0:Wg].astype(np.float32)
    region_w = ndimage.map_coordinates(region.astype(np.float32), [yy - Dy / RES, xx - Dx / RES], order=1, mode="constant")
    sig = rng.uniform(0.45, 1.10) / RES
    region_w = ndimage.gaussian_filter(region_w, sig) > 0.5
    walls = np.zeros((Hg, Wg), bool)
    for P in _round_chains([(a, b) for a, b, _ in segs], rng):
        _stamp(walls, origin, RES, warp_pts(HS.resample(P, False, 0.02)), h / 2)
    for a, b, t in fat_lines:
        n = max(2, int(np.linalg.norm(b - a) / 0.02))
        P = a + (b - a) * np.linspace(0, 1, n)[:, None]
        u = np.linspace(0, 1, n)
        prof = 0.5 * t * (0.75 + 0.25 * np.sin(2 * math.pi * u * rng.uniform(0.5, 2.0) + rng.uniform(0, 6.3)))
        nrm = np.array([-(b - a)[1], (b - a)[0]]) / max(np.linalg.norm(b - a), 1e-9)
        P = P + nrm * (rng.uniform(-0.15, 0.15) * t * np.sin(math.pi * u))[:, None]
        _stamp(walls, origin, RES, warp_pts(P), np.maximum(prof, h / 2))
    inside = ((cy[:, None] >= floor[1] + 0.12) & (cy[:, None] <= floor[3] - 0.12) &
              (cx[None, :] >= floor[0] + 0.12) & (cx[None, :] <= floor[2] - 0.12))
    lane = region_w & ~walls & inside
    lab, nl = ndimage.label(lane)
    if nl == 0:
        return None
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    lane = lab == int(np.argmax(sizes))
    hoses = HS.extract_from_lane(lane, (float(origin[0]), float(origin[1])), RES, h)
    _wobble_hoses(rng, hoses)
    direction = "ccw" if rng.random() < 0.5 else "cw"
    return {"doc": {"hoses": hoses, "floor": floor, "direction": direction}, "hint": None,
            "leaves": int(sum(1 for v in _degrees(edges).values() if v == 1)), "nodes": int(S.sum()), "fat": bool(fat),
            "mode": "ring" if ring else "fold"}


def _round_chains(segs, rng) -> List[np.ndarray]:
    """칸막이 선분들을 이어진 선(세 갈래 이상·끝점에서 끊음)으로 묶고, 꺾인 모서리를 둥글게 깎는다(Chaikin 3번, 양 끝 그대로).
    실제 호스는 모서리에서 직각으로 꺾이지 않고 0.5 m 언저리 반지름으로 휜다."""
    from collections import defaultdict
    key = lambda p: (round(float(p[0]), 4), round(float(p[1]), 4))
    adj = defaultdict(list)
    pos = {}
    for a, b in segs:
        ka, kb = key(a), key(b)
        pos[ka], pos[kb] = np.asarray(a, float), np.asarray(b, float)
        adj[ka].append(kb)
        adj[kb].append(ka)
    used = set()
    chains = []

    def walk(start, nxt):
        path = [start, nxt]
        used.add((start, nxt))
        used.add((nxt, start))
        cur, prev = nxt, start
        while len(adj[cur]) == 2:
            q = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
            if (cur, q) in used:
                break
            used.add((cur, q))
            used.add((q, cur))
            path.append(q)
            prev, cur = cur, q
        return path

    for k in list(adj):
        if len(adj[k]) != 2:
            for q in adj[k]:
                if (k, q) not in used:
                    chains.append(walk(k, q))
    for k in list(adj):                      # 끝이 없는 고리
        for q in adj[k]:
            if (k, q) not in used:
                chains.append(walk(k, q))
    out = []
    for ch in chains:
        P = np.array([pos[k] for k in ch])
        closed = len(ch) > 2 and ch[0] == ch[-1]
        cut = rng.uniform(0.22, 0.26)
        for _ in range(4):
            if len(P) < 3:
                break
            Q = [P[0]]
            for i in range(len(P) - 1):
                a, b = P[i], P[i + 1]
                Q.append((1 - cut) * a + cut * b)
                Q.append(cut * a + (1 - cut) * b)
            Q.append(P[-1])
            P = np.asarray(Q)
            if closed:
                P[0] = P[-1] = 0.5 * (P[1] + P[-2])
        out.append(P)
    return out


def _degrees(edges):
    from collections import Counter
    c = Counter()
    for a, b in edges:
        c[a] += 1
        c[b] += 1
    return c


def score(stats: dict, p: dict) -> float:
    """사용자 값에서 얼마나 먼가(작을수록 좋음) + 실제 코스 범위 밖 벌점."""
    s = abs(stats["length_m"] - p["length_m"]) / max(p["length_m"], 1.0)
    s += 0.25 * abs(stats["hairpins"] - p["hairpins"])
    if stats["min_width_m"] < p["w_min"] - 0.2:
        s += 2.0 * (p["w_min"] - 0.2 - stats["min_width_m"])
    for k, (lo, hi) in REAL_RANGE.items():
        v = stats[k]
        if v < lo:
            s += 2.0 * (lo - v) / max(lo, 1e-3)
        elif v > hi:
            s += 2.0 * (v - hi) / max(hi, 1e-3)
    return s


def generate(params: dict, seed: int, max_tries: int = 14, budget_s: float = 6.0) -> dict:
    """{doc, centerline, stats, params, tries}. 시도 중 가장 맞는 것(같은 시드면 같은 결과)."""
    from . import course_metrics as CM
    p = clean_params(params)
    rng = np.random.default_rng(int(seed) * 7919 + 17)
    best = None
    t0 = time.time()
    tries = 0
    for _ in range(max_tries):
        tries += 1
        a = _attempt(p, np.random.default_rng(rng.integers(1 << 62)))
        if a is None:
            continue
        b = HS.build(a["doc"])
        if not b["closed"] or b["centerline"] is None:
            continue
        st = CM.measure(b["lane"], b["origin"], b["res"], b["centerline"])
        if st["min_width_m"] < 0.8:
            continue
        sc = score(st, p)
        if best is None or sc < best[0]:
            best = (sc, a, b, st)
        if sc < 0.10 or (time.time() - t0 > budget_s and best is not None):
            break
    if best is None:
        raise ValueError("이 바닥 크기와 폭으로는 코스를 만들지 못했습니다")
    sc, a, b, st = best
    doc = a["doc"]
    cl = b["centerline"]
    doc["start"] = {"x": round(float(cl[0, 0]), 3), "y": round(float(cl[0, 1]), 3)}
    return {"doc": HS.clean_doc(doc), "centerline": cl, "stats": st, "params": p, "tries": tries, "score": round(sc, 3)}
