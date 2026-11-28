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
REAL_RANGE = {"curv_p95": (0.87, 1.30), "straight_frac": (0.30, 0.58), "width_cv": (0.15, 0.46), "fold_frac": (0.0, 0.94)}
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
    # 실제 13개 중 접힌(빗·뱀) 코스는 셋뿐이고 나머지는 섬 하나를 도는 띠라, 헤어핀이 적으면 거의 띠로
    ring = rng.random() < {0: 0.9, 1: 0.8, 2: 0.6, 3: 0.4}.get(int(p["hairpins"]), 0.2)
    if ring:
        b = _band_attempt(p, rng)
        if b is not None or rng.random() < 0.6:
            return b                                  # 섬 하나를 도는 띠가 안 들어가면(바닥이 좁거나 길이가 길면) 가끔 접힘으로
        ring = False
    wmean = 0.5 * (wmin + wmax)
    if ring:
        pbar = 0.5 * (max(rng.uniform(wmin, wmax), wmean) + h)     # 고운 칸 둘이 차로 하나
        if Weff < 6 * pbar or Heff < 6 * pbar:                      # 섬 하나를 둘러쌀 자리가 없으면 접힘으로
            ring = False
    if not ring:
        pbar = max(rng.uniform(wmin, wmax), wmean) + h
    nc = max(1, int(Weff // (2 * pbar)))
    nr = max(1, int(Heff // (2 * pbar)))
    if nc * nr < 2:
        nc, nr = (2, 1) if Weff >= Heff else (1, 2)
    if ring:
        if nc < 3 or nr < 3:
            return None
        # 섬(덩어리 몇 개를 이어 붙인 무작위 모양) 둘레 한 겹이 차로. 섬 크기는 길이에 맞춰(둘레 ~ 길이 / 덩어리 간격)
        from scipy import ndimage as _nd
        # 차로 중심선이 지나는 덩어리 수(모서리 둥글림·휨·바닥 맞춤으로 약 20 % 짧아지는 것을 미리 더함)
        per = 1.25 * p["length_m"] / (2 * pbar)
        n_hole = int(np.clip(round(max(1.0, per / 4.0 - 1) ** 2 * rng.uniform(0.7, 1.4)), 1, max(1, (nc - 2) * (nr - 2))))
        snake = rng.random() < 0.65 and (per / 2 - 3) <= max(nc, nr) - 2     # 한 줄 섬으로 길이가 나올 때만
        if snake:
            n_hole = int(np.clip(round(per / 2 - 3), 1, max(1, (nc - 2) * (nr - 2))))
        hole_in = _grow_region(rng, nc - 2, nr - 2, n_hole)
        if snake and n_hole >= 2:                     # 길쭉한 섬: 긴 축을 따라 가며 옆으로 비켜 감(띠 전체가 굽이침)
            hole_in = np.zeros((nr - 2, nc - 2), bool)
            T = hole_in.shape[1] < hole_in.shape[0]
            if T:
                hole_in = hole_in.T
            hr, hc = hole_in.shape
            L_ = int(np.clip(n_hole, 2, hc))
            c_ = int(rng.integers(0, hc - L_ + 1))
            r_ = int(rng.integers(0, hr))
            p_side = rng.uniform(0.25, 0.6)
            for cc_ in range(c_, c_ + L_):
                hole_in[r_, cc_] = True
                if hr > 1 and rng.random() < p_side and cc_ < c_ + L_ - 1:
                    r2 = int(np.clip(r_ + rng.choice([-1, 1]), 0, hr - 1))
                    hole_in[r2, cc_] = True
                    r_ = r2
                if hr > 1 and rng.random() < 0.15:             # 군데군데 두꺼운 섬
                    hole_in[int(np.clip(r_ + rng.choice([-1, 1]), 0, hr - 1)), cc_] = True
            if T:
                hole_in = hole_in.T
        hole = np.zeros((nr, nc), bool)
        hole[1:-1, 1:-1] = _nd.binary_fill_holes(hole_in)
        S = _nd.binary_dilation(hole, structure=np.ones((3, 3), bool)) & ~hole
        edges = []
        S2 = np.repeat(np.repeat(S, 2, 0), 2, 1)
        wall_pairs = []
    else:
        n_full = nc * nr
        n_want = int(np.clip(round(1.2 * p["length_m"] / (4 * pbar) * rng.uniform(0.9, 1.15)), 2, n_full))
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
            tmax = rng.uniform(0.62, 1.6)
            for a, b in zip(path[k0:k1 - 1], path[k0 + 1:k1]):
                fat[(a, b)] = fat[(b, a)] = max(0.62, tmax * rng.uniform(0.55, 1.0))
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
    # 바깥 모서리 깎기(실제 바깥 호스는 방 모서리를 비스듬히 질러 감): 볼록한 모서리 칸마다 확률로 대각선 자름
    region = _chamfer(rng, region, S2, X, Y, origin)
    # 모양 바꾸기(격자 냄새 없애기): 전체 기울임·한쪽 좁힘·굽힘 + 느린 무작위 변위. 앞으로(점) / 거꾸로(격자)를 같은 식으로
    cx0, cy0 = 0.5 * (X[0] + X[-1]), 0.5 * (Y[0] + Y[-1])
    sx_ = 0.5 * (X[-1] - X[0])
    sy_ = 0.5 * (Y[-1] - Y[0])
    shx = rng.uniform(-0.22, 0.22) if rng.random() < 0.6 else 0.0
    shy = rng.uniform(-0.22, 0.22) if rng.random() < 0.6 else 0.0
    tz = rng.uniform(-0.22, 0.22) if rng.random() < 0.5 else 0.0      # 한쪽 끝이 좁아짐
    bend = rng.uniform(-0.12, 0.12) if rng.random() < 0.5 else 0.0     # 긴 축 굽힘(짧은 축 길이 비)
    rot = rng.uniform(-0.12, 0.12)
    amp = rng.uniform(0.2, 0.55)
    lam = rng.uniform(8.0, 16.0)
    Nx = amp * _smooth_noise2(rng, (Hg, Wg), RES, lam, 3)
    Ny = amp * _smooth_noise2(rng, (Hg, Wg), RES, lam, 3)
    long_x = (X[-1] - X[0]) >= (Y[-1] - Y[0])

    def disp(Px, Py):
        u = (Px - cx0) / max(sx_, 1e-6)
        v = (Py - cy0) / max(sy_, 1e-6)
        dx = shx * (Py - cy0) + (tz * u * (Px - cx0) * 0 if long_x else tz * v * (Px - cx0))
        dy = shy * (Px - cx0) + (tz * u * (Py - cy0) if long_x else 0.0)
        if long_x:
            dy = dy + bend * sy_ * 2 * (u * u - 0.33)
        else:
            dx = dx + bend * sx_ * 2 * (v * v - 0.33)
        c_, s_ = math.cos(rot), math.sin(rot)
        rx = c_ * (Px - cx0) - s_ * (Py - cy0) + cx0 - Px
        ry = s_ * (Px - cx0) + c_ * (Py - cy0) + cy0 - Py
        j_ = np.clip(((Px - origin[0]) / RES).astype(int), 0, Wg - 1)
        i_ = np.clip(((Py - origin[1]) / RES).astype(int), 0, Hg - 1)
        return dx + rx + Nx[i_, j_], dy + ry + Ny[i_, j_]

    # 바닥에 들게: 바뀐 모양의 경계 상자를 바닥(가장자리 EDGE 안)에 맞춤(줄이기·옮기기)
    bx = np.concatenate([np.linspace(X[0], X[-1], 40), np.full(40, X[-1]), np.linspace(X[-1], X[0], 40), np.full(40, X[0])])
    by = np.concatenate([np.full(40, Y[0]), np.linspace(Y[0], Y[-1], 40), np.full(40, Y[-1]), np.linspace(Y[-1], Y[0], 40)])
    ddx, ddy = disp(bx, by)
    tx, ty = bx + ddx, by + ddy
    fit = min(1.0, (Wf - 2 * EDGE) / max(tx.max() - tx.min(), 1e-6), (Hf - 2 * EDGE) / max(ty.max() - ty.min(), 1e-6))
    if fit < 0.88:
        return None
    ox_ = EDGE + rng.uniform(0, max(0.0, (Wf - 2 * EDGE) - fit * (tx.max() - tx.min()))) - fit * tx.min()
    oy_ = EDGE + rng.uniform(0, max(0.0, (Hf - 2 * EDGE) - fit * (ty.max() - ty.min()))) - fit * ty.min()

    def fwd(P):
        d1, d2 = disp(P[:, 0], P[:, 1])
        return np.stack([fit * (P[:, 0] + d1) + ox_, fit * (P[:, 1] + d2) + oy_], 1)

    def warp_pts(P):
        return fwd(P)

    yy, xx = np.mgrid[0:Hg, 0:Wg].astype(np.float64)
    Qx = origin[0] + (xx + 0.5) * RES
    Qy = origin[1] + (yy + 0.5) * RES
    Px = (Qx - ox_) / fit
    Py = (Qy - oy_) / fit
    Sx, Sy = Px.copy(), Py.copy()
    for _ in range(6):                    # 거꾸로: S + D(S) = P 를 고정점으로
        d1, d2 = disp(Sx, Sy)
        Sx, Sy = Px - d1, Py - d2
    region_w = ndimage.map_coordinates(region.astype(np.float32), [(Sy - origin[1]) / RES - 0.5, (Sx - origin[0]) / RES - 0.5],
                                       order=1, mode="constant")
    sig = rng.uniform(0.45, 1.10) / RES
    region_w = ndimage.gaussian_filter(region_w, sig) > 0.5
    walls = np.zeros((Hg, Wg), bool)
    for P in _round_chains([(a, b) for a, b, _ in segs], rng):
        P = HS.resample(P, False, 0.02)
        if len(P) > 10:
            # 칸막이 호스도 곧게 펴지지 않는다: 양 끝(다른 호스에 닿은 자리)은 그대로, 가운데를 옆으로 천천히(차로 폭이 따라 바뀜)
            seg_ = np.linalg.norm(np.diff(P, axis=0), axis=1)
            sP = np.concatenate([[0.0], np.cumsum(seg_)])
            Lp = float(sP[-1])
            u = sP / max(Lp, 1e-9)
            amp_w = rng.uniform(0.0, min(0.35, 0.12 * Lp)) * rng.choice([-1.0, 1.0])
            prof = amp_w * np.sin(math.pi * u) + rng.uniform(-0.12, 0.12) * np.sin(2 * math.pi * u)
            tg = np.gradient(P, axis=0)
            tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
            P = P + np.stack([-tg[:, 1], tg[:, 0]], 1) * prof[:, None]
        _stamp(walls, origin, RES, warp_pts(P), h / 2)
    for a, b, t in fat_lines:
        n = max(2, int(np.linalg.norm(b - a) / 0.02))
        P = a + (b - a) * np.linspace(0, 1, n)[:, None]
        u = np.linspace(0, 1, n)
        prof = np.maximum(0.31, 0.5 * t * (0.75 + 0.25 * np.sin(2 * math.pi * u * rng.uniform(0.5, 2.0) + rng.uniform(0, 6.3))))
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
    # 바깥 호스·섬 둘레의 혹(밖으로 불룩 / 안으로 들어옴): 실제 코스는 차로 폭이 구간마다 크게 다르고 둘레가 고르지 않다
    lane = _bumps(rng, lane, walls, inside, origin, wmin, wmax, h)
    if lane is None:
        return None
    # 고리가 하나인지(혹이 두 차로를 잇지 않았는지): 차로의 구멍(섬) 수는 늘 하나
    holes = ndimage.binary_fill_holes(lane) & ~lane
    hl, nh = ndimage.label(holes)
    big = int(np.sum(np.bincount(hl.ravel())[1:] * RES * RES > HS.HOLE_MIN)) if nh else 0
    if big != 1:
        return None
    hoses = HS.extract_from_lane(lane, (float(origin[0]), float(origin[1])), RES, h)
    _wobble_hoses(rng, hoses)
    direction = "ccw" if rng.random() < 0.5 else "cw"
    return {"doc": {"hoses": hoses, "floor": floor, "direction": direction}, "hint": None,
            "leaves": int(sum(1 for v in _degrees(edges).values() if v == 1)), "nodes": int(S.sum()), "fat": bool(fat),
            "mode": "ring" if ring else "fold"}


def _band_attempt(p: dict, rng) -> Optional[dict]:
    """섬 하나를 도는 띠(IFAC·ICRA 2023·CDC·PNU·German Open 꼴): 긴 축을 따라 굽이치는 섬(칸막이 한 가닥~1.5 m 두께, 구간마다
    바뀜)을 깔고, 차로 = 섬에서 W(x, y) 안(폭 마당), 바깥 호스 = 그 둘레. 섬이 굽이치면 띠 전체가 따라 굽이치고, 방 벽에 닿는
    곳은 곧게 간다. 섬이 스스로 가까워져 두 차로가 붙지 않게 섬끼리의 거리를 본다."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    Wf, Hf = p["width_m"], p["height_m"]
    h = HS.HOSE_D
    wmin, wmax = p["w_min"], p["w_max"]
    floor = [0.0, 0.0, Wf, Hf]
    long_x = Wf >= Hf
    A, B = (Wf, Hf) if long_x else (Hf, Wf)
    wbar = rng.uniform(wmin, wmax)
    inset = EDGE + h + wbar
    if B - 2 * inset < 0.2 or A - 2 * inset < 2.0:
        return None
    # 섬 등뼈: 다리 1~3개(긴 축을 따라 가다 60~120° 꺾어 다음 다리로: L·U·S 모양 섬), 다리마다 옆으로 굽이침.
    # 길이가 바닥 긴 변보다 길면 다리를 늘린다. 다리끼리는 두 차로 + 섬 두께 + 여유보다 가깝지 않게
    L_t = p["length_m"]
    span = (L_t * rng.uniform(0.95, 1.1) - math.pi * (wbar + 0.4)) / 2.0      # 등뼈 길이(굽이 포함)
    if span < 2.0:
        return None
    U, V = A - 2 * inset, B - 2 * inset
    n_legs = 1 if span <= 0.95 * U else (2 if span <= 0.9 * (U + V) else 3)
    if n_legs > 1 and V < 2 * wbar + 1.5:
        return None
    sep = 2 * wbar + 2 * h + 0.6
    best = None
    for _try in range(6):
        pts = []
        if n_legs == 1:
            L1 = span
            u0 = rng.uniform(0, max(0.0, U - L1))
            v0 = rng.uniform(0.2, 0.8) * V
            pts = [(u0, v0), (u0 + L1, v0 + rng.uniform(-0.3, 0.3) * V)]
        else:
            corner_v = [rng.uniform(0.0, 0.25) * V, rng.uniform(0.75, 1.0) * V]
            if rng.random() < 0.5:
                corner_v = corner_v[::-1]
            if n_legs == 2:                            # L 또는 기울어진 V
                L1 = rng.uniform(0.45, 0.75) * span
                u0 = rng.uniform(0, max(0.0, U - L1))
                a_ = (u0, corner_v[0])
                b_ = (u0 + min(L1, U), corner_v[0] + rng.uniform(-0.15, 0.15) * V)
                rest = span - np.hypot(b_[0] - a_[0], b_[1] - a_[1])
                dv = corner_v[1] - b_[1]
                du = -math.copysign(math.sqrt(max(0.0, rest ** 2 - dv ** 2)), 1.0) * rng.uniform(0.2, 1.0)
                c_ = (float(np.clip(b_[0] + du, 0, U)), corner_v[1])
                pts = [a_, b_, c_]
            else:                                      # S / Z
                L1 = rng.uniform(0.3, 0.45) * span
                a_ = (rng.uniform(0, 0.3) * U, corner_v[0])
                b_ = (min(U, a_[0] + L1), corner_v[0] + rng.uniform(-0.1, 0.1) * V)
                c_ = (rng.uniform(0.0, 0.5) * U, 0.5 * (corner_v[0] + corner_v[1]))
                d_ = (min(U, c_[0] + rng.uniform(0.5, 1.0) * U), corner_v[1])
                pts = [a_, b_, c_, d_]
        Pl = np.array(pts, float)
        dense = HS.resample(Pl, False, 0.05)
        # 다리마다 옆 굽이
        seg_ = np.linalg.norm(np.diff(dense, axis=0), axis=1)
        sd = np.concatenate([[0.0], np.cumsum(seg_)])
        tg = np.gradient(dense, axis=0)
        tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
        nrm = np.stack([-tg[:, 1], tg[:, 0]], 1)
        waves = [(rng.uniform(4.0, 12.0), rng.uniform(0, 6.3), rng.uniform(0.4, 1.0)) for _ in range(3)]
        off = sum(w * np.sin(2 * math.pi * sd / lam + ph) for lam, ph, w in waves)
        off = rng.uniform(0.35, 1.0) * min(V / 2, 2.2) * off / max(np.abs(off).max(), 1e-9)
        Q = dense + nrm * off[:, None]
        from scipy.ndimage import gaussian_filter1d
        Q = np.stack([gaussian_filter1d(Q[:, i], 20, mode="nearest") for i in range(2)], 1)
        Q[:, 0] = np.clip(Q[:, 0], 0, U)
        Q[:, 1] = np.clip(Q[:, 1], 0, V)
        # 스스로 가까워지는지(바퀴를 따라 3·sep 넘게 떨어진 두 점이 sep 안)
        Qs = HS.resample(Q, False, 0.2)
        tree = cKDTree(Qs)
        pairs = tree.query_pairs(r=sep, output_type="ndarray")
        if len(pairs) and np.any(np.abs(pairs[:, 0] - pairs[:, 1]) * 0.2 > 3 * sep):
            continue
        best = Q
        break
    if best is None:
        return None
    P = best + np.array([inset, inset])
    if not long_x:
        P = P[:, ::-1]
    m = len(P)
    t = np.linspace(0, 1, m)
    # 두께: 한 가닥 칸막이 ~ 섬. 구간마다 천천히
    if rng.random() < 0.3:
        thick = np.full(m, h / 2)
    else:
        base = rng.uniform(0.1, 0.7)
        thick = h / 2 + base * np.clip(0.6 + 0.6 * np.sin(2 * math.pi * t * rng.uniform(0.6, 2.2) + rng.uniform(0, 6.3))
                                       + 0.3 * np.sin(2 * math.pi * t * rng.uniform(2.5, 5.0) + rng.uniform(0, 6.3)), 0, None)
        taper = np.clip(np.minimum(t, 1 - t) / 0.08, 0.25, 1.0)
        thick = np.maximum(h / 2, thick * taper)
        # 호스는 0.3 m보다 세게 꺾이지 않으므로 섬은 호스 한 가닥(0.1 m)이거나 0.6 m 넘게(둘레를 호스가 돌 수 있게)
        dd = 2 * thick
        thick = 0.5 * np.where(dd < 0.35, h, np.maximum(dd, 0.62))
    origin = np.array([-0.5, -0.5])
    Hg = int(math.ceil((Hf + 1.0) / RES))
    Wg = int(math.ceil((Wf + 1.0) / RES))
    island = np.zeros((Hg, Wg), bool)
    _stamp(island, origin, RES, P, thick)
    # 꼬리: 가끔 섬 끝이나 가운데에서 짧은 가지(ICCAS 2025의 혹, ICRA 2023의 갈래)
    if rng.random() < 0.4:
        j = int(rng.integers(m // 4, 3 * m // 4))
        tg = P[min(j + 3, m - 1)] - P[max(j - 3, 0)]
        tg /= max(np.linalg.norm(tg), 1e-9)
        nrm = np.array([-tg[1], tg[0]]) * rng.choice([-1, 1])
        ln = rng.uniform(0.4, 1.0) * wbar
        Q = P[j] + nrm[None, :] * np.linspace(0, ln, 20)[:, None]
        _stamp(island, origin, RES, Q, rng.uniform(h / 2, 0.3))
    dist = ndimage.distance_transform_edt(~island) * RES
    Wmap = wmin + (wmax - wmin) * (0.5 + 0.5 * _smooth_noise2(rng, (Hg, Wg), RES, rng.uniform(4.0, 9.0), 4))
    jj = np.arange(Wg)
    ii = np.arange(Hg)
    cx = origin[0] + (jj + 0.5) * RES
    cy = origin[1] + (ii + 0.5) * RES
    inside = ((cy[:, None] >= floor[1] + EDGE) & (cy[:, None] <= floor[3] - EDGE) &
              (cx[None, :] >= floor[0] + EDGE) & (cx[None, :] <= floor[2] - EDGE))
    lane = (~island) & (dist <= Wmap) & inside
    # 섬 끝 언저리는 방 벽까지 차로를 넓힐 수 있다(실제 바깥 호스가 방 모서리를 따라 곧게 가는 곳)
    if rng.random() < 0.25:
        lane |= (~island) & (dist <= Wmap * rng.uniform(1.3, 1.8)) & inside & \
            (ndimage.distance_transform_edt(inside) * RES < rng.uniform(0.6, 1.5))
    # 두 차로가 붙지 않게: 섬 등뼈에서 가장 가까운 점의 거리(바퀴를 따라)가 크게 다른 이웃 칸이 있으면 버림
    lane = ndimage.gaussian_filter(lane.astype(np.float32), rng.uniform(0.3, 0.6) / RES) > 0.5
    lane &= ~island & inside
    lab, nl = ndimage.label(lane)
    if nl == 0:
        return None
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    lane = lab == int(np.argmax(sizes))
    walls = island & False
    lane = _bumps(rng, lane, walls, inside, origin, wmin, wmax, h, k_max=10)
    if lane is None:
        return None
    holes = ndimage.binary_fill_holes(lane) & ~lane
    hl, nh = ndimage.label(holes)
    big = int(np.sum(np.bincount(hl.ravel())[1:] * RES * RES > HS.HOLE_MIN)) if nh else 0
    if big != 1:
        return None
    hoses = HS.extract_from_lane(lane, (float(origin[0]), float(origin[1])), RES, h)
    _wobble_hoses(rng, hoses)
    direction = "ccw" if rng.random() < 0.5 else "cw"
    return {"doc": {"hoses": hoses, "floor": floor, "direction": direction}, "hint": None, "leaves": 2, "nodes": 0,
            "fat": True, "mode": "band"}


def _chamfer(rng, region: np.ndarray, S2: np.ndarray, X, Y, origin) -> np.ndarray:
    """S2 바깥 경계의 볼록한 모서리 칸(두 변이 바깥)을 확률 0.55로 대각선으로 자른다(칸 크기의 25~75 %)."""
    region = region.copy()
    H2, W2 = S2.shape
    Hg, Wg = region.shape
    for r in range(H2):
        for c in range(W2):
            if not S2[r, c]:
                continue
            out_l = c == 0 or not S2[r, c - 1]
            out_r = c == W2 - 1 or not S2[r, c + 1]
            out_d = r == 0 or not S2[r - 1, c]
            out_u = r == H2 - 1 or not S2[r + 1, c]
            for hx, hy in ((out_l, out_d), (out_r, out_d), (out_l, out_u), (out_r, out_u)):
                pass
            corners = []
            if out_l and out_d:
                corners.append((X[c], Y[r], 1, 1))
            if out_r and out_d:
                corners.append((X[c + 1], Y[r], -1, 1))
            if out_l and out_u:
                corners.append((X[c], Y[r + 1], 1, -1))
            if out_r and out_u:
                corners.append((X[c + 1], Y[r + 1], -1, -1))
            for (px, py, sx, sy) in corners:
                if rng.random() > 0.55:
                    continue
                a = rng.uniform(0.25, 0.75) * (X[c + 1] - X[c])
                b = rng.uniform(0.25, 0.75) * (Y[r + 1] - Y[r])
                j0 = int((min(px, px + sx * a) - origin[0]) / RES) - 1
                j1 = int((max(px, px + sx * a) - origin[0]) / RES) + 2
                i0 = int((min(py, py + sy * b) - origin[1]) / RES) - 1
                i1 = int((max(py, py + sy * b) - origin[1]) / RES) + 2
                j0, i0 = max(j0, 0), max(i0, 0)
                j1, i1 = min(j1, Wg), min(i1, Hg)
                jj, ii = np.meshgrid(np.arange(j0, j1), np.arange(i0, i1))
                qx = origin[0] + (jj + 0.5) * RES
                qy = origin[1] + (ii + 0.5) * RES
                u = sx * (qx - px) / a
                v = sy * (qy - py) / b
                cut = (u >= 0) & (v >= 0) & (u + v < 1.0)
                region[ii[cut], jj[cut]] = False
    return region


def _bumps(rng, lane: np.ndarray, walls: np.ndarray, inside: np.ndarray, origin, wmin: float, wmax: float, h: float,
           k_max: int = 7):
    """차로 둘레에 혹 몇 개: 밖으로(차로가 막힌 바깥·섬 쪽으로 불룩, 0.3~0.8 m) 또는 안으로(막힌 쪽이 차로로 들어옴, 폭 하한까지).
    밖으로는 그 너머 1 m 안에 다른 차로가 없을 때만(두 차로를 잇지 않게). 칸막이 호스 자리는 늘 막힌 채로 둔다."""
    from scipy import ndimage
    from skimage.measure import find_contours
    k = int(rng.integers(1, k_max))
    if k == 0:
        return lane
    lane = lane.copy()
    Hg, Wg = lane.shape
    cs = [c for c in find_contours(np.pad(lane.astype(np.float32), 1), 0.5) if len(c) > 40]
    if not cs:
        return lane
    pts = np.vstack(cs) - 1.0
    edt_in = ndimage.distance_transform_edt(lane) * RES          # 차로 안에서 벽까지
    for _ in range(k):
        q = pts[int(rng.integers(len(pts)))]
        i, j = int(round(q[0])), int(round(q[1]))
        if not (2 <= i < Hg - 2 and 2 <= j < Wg - 2):
            continue
        # 바깥쪽 법선(차로 -> 막힘): 차로 거리장의 기울기 반대
        win = edt_in[max(0, i - 3):i + 4, max(0, j - 3):j + 4]
        gy, gx = np.gradient(win)
        g = np.array([gx.mean(), gy.mean()])
        if np.linalg.norm(g) < 1e-6:
            continue
        nrm = -g / np.linalg.norm(g)                            # (열, 행) 방향, 막힌 쪽
        a = rng.uniform(0.8, 2.2) / RES                          # 둘레를 따라 반길이
        outward = rng.random() < 0.55
        if outward:
            d = rng.uniform(0.3, 0.8) / RES
            # 그 너머(깊이 + 1 m)에 다른 차로·칸막이가 없어야
            ok = True
            for t in np.linspace(3, d + 1.0 / RES, 24):
                y_, x_ = int(i + nrm[1] * t), int(j + nrm[0] * t)
                if not (0 <= y_ < Hg and 0 <= x_ < Wg) or lane[y_, x_] or walls[y_, x_] or not inside[y_, x_]:
                    ok = False
                    break
            if not ok:
                continue
            cy_, cx_ = i, j
        else:
            # 안으로: 그 자리 차로 폭(법선 반대쪽으로 벽까지)에서 폭 하한까지만
            t = 0
            while t < 6.0 / RES:
                y_, x_ = int(i - nrm[1] * (t + 2)), int(j - nrm[0] * (t + 2))
                if not (0 <= y_ < Hg and 0 <= x_ < Wg) or not lane[y_, x_]:
                    break
                t += 1
            room = t * RES - wmin
            if room < 0.25:
                continue
            d = rng.uniform(0.2, min(0.7, room)) / RES
            cy_, cx_ = i, j
        yy, xx = np.mgrid[max(0, int(cy_ - a - d) - 2):min(Hg, int(cy_ + a + d) + 3),
                          max(0, int(cx_ - a - d) - 2):min(Wg, int(cx_ + a + d) + 3)]
        du = (xx - cx_) * nrm[0] + (yy - cy_) * nrm[1]          # 법선 방향
        dv = -(xx - cx_) * nrm[1] + (yy - cy_) * nrm[0]          # 둘레 방향
        shape = (dv / a) ** 2 + (du / d) ** 2 <= 1.0
        if outward:
            lane[yy[shape], xx[shape]] = True
        else:
            lane[yy[shape], xx[shape]] = False
    lane = ndimage.gaussian_filter(lane.astype(np.float32), 0.12 / RES) > 0.5
    lane &= ~walls & inside
    lab, nl = ndimage.label(lane)
    if nl == 0:
        return None
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == int(np.argmax(sizes))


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
            s += 5.0 * (lo - v) / max(lo, 1e-3)
        elif v > hi:
            s += 5.0 * (v - hi) / max(hi, 1e-3)
    return s


def generate(params: dict, seed: int, max_tries: int = 24, budget_s: float = 6.0) -> dict:
    """{doc, centerline, stats, params, tries}. 시도 중 가장 맞는 것(같은 시드면 같은 결과)."""
    from . import course_metrics as CM
    p = clean_params(params)
    rng = np.random.default_rng(int(seed) * 7919 + 17)
    best = None
    cands = []
    t0 = time.time()
    tries = 0
    short = 0.0
    for _ in range(max_tries):
        tries += 1
        a = _attempt(p, np.random.default_rng(rng.integers(1 << 62)))
        if a is None:
            continue
        b = HS.build(a["doc"])
        if not b["closed"] or b["centerline"] is None:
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
        if sc < 0.10 or (time.time() - t0 > budget_s and best is not None):
            break
    # 차가 돌 수 있는지(차로 안 최소 곡률 선의 반지름 >= 차의 최소 회전 반지름 × 1.15): 점수 차례로 처음 통과하는 것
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
    return {"doc": HS.clean_doc(doc), "centerline": cl, "stats": st, "params": p, "tries": tries, "score": round(sc, 3)}
