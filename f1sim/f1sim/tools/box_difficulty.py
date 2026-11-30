"""상자 자리별 난이도 지도 -- 정책과 무관하게 지도와 차의 한계만으로, 지도의 모든 빈 칸에 대해 (CPU, 시뮬·정책 없음).

    python -m f1sim.tools.box_difficulty <코스 id | 트랙 이름> [--out 폴더] [--mus 1.05,1.35] [--sizes 0.2,0.3,0.45] [--cell 0.05]

입력: 코스(library/courses/<id>.course.yaml의 track + walls, 출발 = 중심선 s0에서 behind_m 뒤), 차(폭·길이, 타이어 μ, 가속 5.3 /
감속 5.1 m/s², 최고 속도), LiDAR(시야 270°, 거리 10 m, 무게중심 앞 장착 위치), 상자 한 변(정사각형, 트랙 방향으로 놓음),
규칙(남는 통로 0.5 m 이상, 출발 위치 1 m 밖).

계산 (지도를 cell 간격으로 다시 뜬 빈 칸 하나하나 = 상자 중심 후보):
  축     기준선(2)을 ds 간격으로 다시 뜨고, 칸마다 가장 가까운 기준선 점(통로 안에 드는 것)의 호 s와 옆 위치 e(왼쪽 +)로 나타냄.
         통로 폭 w_l, w_r = 기준선 점에서 법선 방향으로 벽까지. 보고하는 "호"는 코스 중심선의 호(가장 가까운 중심선 점).
  1 통로  상자 옆 빈 폭 gap_l = w_l - (e + a/2), gap_r = w_r + (e - a/2). 차 폭 + 양쪽 여유(0.31 + 2 x 0.05)를 넘는 쪽이 "열림".
         규칙: 큰 쪽이 0.5 m 미만이거나 출발 위치에서 1 m 안이면 "놓을 수 없음". 상자가 벽에 걸리면 후보 아님.
  2 기준  상자 없는 가장 빠른 선 대신 최소 곡률 선(`raceline.Raceline.build`, objective min_curvature, 차 폭 + 여유 0.05 m를 벽에서
         뗌; 이 선이 이후 모든 계산의 축 -- 호 s와 옆 위치 e는 이 선 기준), 그 위의 속도 = 마찰원: v <= sqrt(mu g / |kappa|), 앞으로 가속
         a_acc sqrt(1 - (v^2 kappa / mu g)^2), 뒤로 감속 a_dec 같은 꼴, 최고 속도 v_top (한 바퀴를 세 번 돌려 닫음). 랩 T_ref.
  3 손실  상자를 열린 쪽으로 지나는 선 = 기준선 + 옆 이동 de(평평한 구간 = 상자 반변 + 차 반길이, 그 앞뒤 길이 l의 코사인 경사;
         l in {0.5, 1, 1.5, 2, 3, 4, 6} m 중 가장 빠른 것, 통로 밖으로 나가는 부분은 잘림) 그 속도 곡선의 랩 - T_ref.
         정류장(0.25 m)·쪽·de(0.05-2.0 m 13개)·상자 크기·mu마다 미리 계산한 표에서 칸의 de로 선형 보간. 두 쪽이 다 열리면 작은 쪽.
  4 보임  다가오는 차(기준선 위, 0.25 m마다; "가장 이른" 쪽은 통로를 가로질러 5곳도) 무게중심 앞 장착점에서 진행 방향 ±135°,
         10 m까지 광선 1081개를 지도의 벽(덕트 포함, 모든 막힌 칸)에서 멈추게 쏘고, 광선이 지난 칸에서 상자 반변만큼 안에 상자
         중심이 있으면 보임. d_vis = 보이는 가장 먼 시점에서 상자까지의 중심선 호 거리(12 m 안).
  5 피함  d_vis에서 처음 보고, 기준 속도 v로 반응 t_react(0.15 s: 결정 0.1 + 지연 0.05) 뒤 남은 거리 l = d_vis - a/2 - 차 반길이 -
         v t_react 안에 de만큼 옮기는 반 코사인 차선 바꾸기의 최대 횡가속 (pi^2 / 2) de v^2 / l^2에, 그 구간에서 이미 쓰는 코너 횡가속
         v^2 max|kappa|를 더해(같은 방향이 되는 반쪽: 보수적) mu g로 나눈 요구율 D. D > 1 = 처음 보고 기준 속도로는 못 피함("눈먼
         자리"): 미리 늦춰야 하는 속도 v_safe = sqrt(mu g / (max|kappa| + pi^2 de / (2 l^2))), 그 구간(보이는 점 -> 상자)을 v_safe로
         묶은 속도 곡선의 랩 손실(+ 3의 손실) = dT_blind. 안 보이면(12 m 안에서 한 번도) D = inf.
근사(README에도): 중심선 법선을 따라 잰 폭·옆 위치(굽은 곳에서 조금 틀림), 최소 곡률 선을 최단 시간 선 대신, 피하는 선은 정해진 꼴의
모임에서 고른 것(진짜 국소 최적이 아님), 상자는 가림이 아니라 표적만, 차는 점(옆 여유로 폭을 넣음), 마찰원은 앞뒤 같은 mu, 공기·구름
저항 없음, 다른 차 없음. 결과는 정책과 무관한 지도의 성질이고, 어떤 정책이 실제로 닿는지와는 다를 수 있음.
출력: <out>/<코스>.npz (칸 격자: 크기·mu마다 cat, dT, D_ref, D_best, blind, v_safe, dT_blind, dvis_ref, dvis_best; 축·기준선), 그림
<out>/<코스>_mu<mu>.png (크기마다 한 줄: 통로 / dT / D / 눈먼 자리), 어려운 구간 목록 <out>/<코스>_hard.md."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

G = 9.81
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
COURSES = os.path.join(REPO, "library", "courses")

CAT_NONE, CAT_RULE, CAT_ONE, CAT_BOTH, CAT_BLOCKED = 0, 1, 2, 3, 4
CAT_NAMES = {CAT_NONE: "후보 아님", CAT_RULE: "놓을 수 없음(규칙)", CAT_ONE: "한쪽 열림", CAT_BOTH: "양쪽 열림", CAT_BLOCKED: "막힘"}


@dataclass
class Params:
    car_w: float = 0.31                 # [m] 차 폭 (params.py vehicle width)
    car_l: float = 0.58                 # [m] 차 길이
    margin: float = 0.05                # [m] 차 양옆 여유
    mus: Tuple[float, ...] = (1.05, 1.35)
    a_acc: float = 5.3                  # [m/s^2] 대회 bag 맞춤 설정값 기울기
    a_dec: float = 5.1
    v_top: float = 10.0                 # [m/s] 계획 속도 상한(plan_steps.V_FWD)
    fov_deg: float = 270.0
    lidar_range: float = 10.0
    n_beams: int = 1081
    mount_x: float = 0.12555            # [m] LiDAR, 무게중심 앞
    sizes: Tuple[float, ...] = (0.2, 0.3, 0.45)
    passage_min: float = 0.5            # 규칙: 남는 통로
    start_clear: float = 1.0            # 규칙: 출발 위치에서
    cell: float = 0.05                  # [m] 상자 중심 후보 격자
    ds: float = 0.1                     # [m] 중심선·기준선 간격
    station: float = 0.25               # [m] 손실 표의 정류장 간격
    t_react: float = 0.15               # [s] 결정 0.1 + 지연 0.05
    vis_reach: float = 12.0             # [m] 보이는 거리를 찾는 호 거리 한계
    de_grid: Tuple[float, ...] = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0)
    ramps: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    n_lateral_vp: int = 5               # "가장 이른" 보임의 옆 시점 수

    @property
    def c_m(self) -> float:             # 차 중심이 벽에서 떨어져야 하는 거리
        return 0.5 * self.car_w + self.margin


# ---------------------------------------------------------------------------------------------------------------- 지도
@dataclass
class Grid:
    free: np.ndarray                    # (H, W) bool, cell 간격
    edt: np.ndarray                     # (H, W) [m] 벽까지 (지도 원 해상도 거리장을 칸 중심에서 읽음)
    origin: np.ndarray                  # (2,) 칸 (0, 0)의 아래 왼쪽 모서리
    cell: float

    def to_rc(self, xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c = np.floor((xy[..., 0] - self.origin[0]) / self.cell).astype(np.int64)
        r = np.floor((xy[..., 1] - self.origin[1]) / self.cell).astype(np.int64)
        return r, c

    def is_free(self, xy: np.ndarray) -> np.ndarray:
        r, c = self.to_rc(xy)
        H, W = self.free.shape
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        out = np.zeros(r.shape, bool)
        out[ok] = self.free[r[ok], c[ok]]
        return out

    def centers(self) -> np.ndarray:
        H, W = self.free.shape
        x = self.origin[0] + (np.arange(W) + 0.5) * self.cell
        y = self.origin[1] + (np.arange(H) + 0.5) * self.cell
        X, Y = np.meshgrid(x, y)
        return np.stack([X, Y], -1)


def grid_from_track(track, cell: float) -> Grid:
    """the track's distance field read at the centres of a `cell` grid (nearest fine cell); free = distance > 0"""
    edt = np.asarray(track.edt, np.float64)
    res = float(track.resolution)
    o = np.asarray(track.origin, np.float64)[:2]
    Hf, Wf = edt.shape
    W = int(math.ceil(Wf * res / cell)); H = int(math.ceil(Hf * res / cell))
    xs = o[0] + (np.arange(W) + 0.5) * cell; ys = o[1] + (np.arange(H) + 0.5) * cell
    ci = np.clip(np.floor((xs - o[0]) / res).astype(int), 0, Wf - 1)
    ri = np.clip(np.floor((ys - o[1]) / res).astype(int), 0, Hf - 1)
    e = edt[np.ix_(ri, ci)]
    return Grid(free=e > 0.0, edt=e, origin=o.copy(), cell=cell)


def resample_closed(pts: np.ndarray, ds: float) -> np.ndarray:
    seg = np.linalg.norm(np.roll(pts, -1, 0) - pts, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(16, int(round(s[-1] / ds)))
    sn = np.linspace(0.0, s[-1], n, endpoint=False)
    closed = np.vstack([pts, pts[:1]])
    return np.stack([np.interp(sn, s, closed[:, 0]), np.interp(sn, s, closed[:, 1])], 1)


def tangents(p: np.ndarray) -> np.ndarray:
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)


def march(grid: Grid, p0: np.ndarray, d: np.ndarray, reach: float, step: float) -> np.ndarray:
    """[m] from each p0 (N, 2) along unit d (N, 2) to the first blocked cell (reach if none)"""
    r = np.arange(step, reach + 1e-9, step)
    pts = p0[:, None, :] + r[None, :, None] * d[:, None, :]
    blocked = ~grid.is_free(pts)
    first = np.where(blocked.any(1), blocked.argmax(1), len(r))
    return np.where(first < len(r), r[np.minimum(first, len(r) - 1)] - step, reach)


# ---------------------------------------------------------------------------------------------------------------- 선과 속도
def curvature(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(..., N, 2) closed polylines -> signed Menger curvature (..., N) and segment lengths (..., N) (i -> i+1)"""
    a = np.roll(p, 1, -2); b = p; c = np.roll(p, -1, -2)
    ab = b - a; bc = c - b; ac = c - a
    cross = ab[..., 0] * bc[..., 1] - ab[..., 1] * bc[..., 0]
    la = np.linalg.norm(ab, axis=-1); lb = np.linalg.norm(bc, axis=-1); lc = np.linalg.norm(ac, axis=-1)
    k = 2.0 * cross / np.maximum(la * lb * lc, 1e-12)
    return k, lb


def speed_profile(kappa: np.ndarray, seg: np.ndarray, mu: float, P: Params, cap: Optional[np.ndarray] = None) -> np.ndarray:
    """friction-circle speed on closed paths: kappa, seg (B, N) (seg i = i -> i+1) -> v (B, N); cap (B, N) an upper bound"""
    kappa = np.atleast_2d(kappa); seg = np.atleast_2d(seg)
    mg = mu * G
    vlim = np.minimum(P.v_top, np.sqrt(mg / np.maximum(np.abs(kappa), 1e-9)))
    if cap is not None:
        vlim = np.minimum(vlim, cap)
    v = vlim.copy()
    N = v.shape[1]
    ak = np.abs(kappa)
    for _ in range(3):                                  # closed lap: wrap around until it settles
        for i in range(N):                              # forward: accelerate within the circle
            j = (i + 1) % N
            alat = v[:, i] ** 2 * ak[:, i]
            ax = P.a_acc * np.sqrt(np.clip(1.0 - (alat / mg) ** 2, 0.0, 1.0))
            v[:, j] = np.minimum(v[:, j], np.sqrt(v[:, i] ** 2 + 2.0 * ax * seg[:, i]))
        for i in range(N - 1, -1, -1):                  # backward: brake within the circle
            j = (i + 1) % N
            alat = v[:, j] ** 2 * ak[:, j]
            ax = P.a_dec * np.sqrt(np.clip(1.0 - (alat / mg) ** 2, 0.0, 1.0))
            v[:, i] = np.minimum(v[:, i], np.sqrt(v[:, j] ** 2 + 2.0 * ax * seg[:, i]))
    return v


def lap_time(v: np.ndarray, seg: np.ndarray) -> np.ndarray:
    vm = 0.5 * (v + np.roll(v, -1, -1))
    return (seg / np.maximum(vm, 1e-3)).sum(-1)


def min_curvature_offsets(c: np.ndarray, n: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """e (N,) within [lo, hi] minimising sum |p(i+1) - 2 p(i) + p(i-1)|^2, p = c + e n (closed)"""
    from scipy.optimize import lsq_linear
    from scipy.sparse import coo_matrix, vstack
    N = len(c)
    i = np.arange(N); im = (i - 1) % N; ip = (i + 1) % N
    rows, cols, vals = [], [], []
    for comp in (0, 1):
        r = i + comp * N
        rows += [r, r, r]; cols += [im, i, ip]
        vals += [n[im, comp], -2.0 * n[i, comp], n[ip, comp]]
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * N, N)).tocsr()
    d2 = np.roll(c, 1, 0) - 2 * c + np.roll(c, -1, 0)
    b = -np.concatenate([d2[:, 0], d2[:, 1]])
    reg = 1e-4
    A = vstack([A, reg * coo_matrix((np.ones(N), (np.arange(N), np.arange(N))), shape=(N, N))]).tocsr()
    b = np.concatenate([b, np.zeros(N)])
    lo2 = np.minimum(lo, hi - 1e-6)
    res = lsq_linear(A, b, bounds=(lo2, np.maximum(hi, lo2 + 1e-6)), lsmr_tol="auto", max_iter=5000)
    return res.x


# ---------------------------------------------------------------------------------------------------------------- 본체
@dataclass
class Axis:
    c: np.ndarray; t: np.ndarray; n: np.ndarray; s: np.ndarray; L: float
    w_l: np.ndarray; w_r: np.ndarray; lo: np.ndarray; hi: np.ndarray


def build_axis(track, grid: Grid, P: Params) -> Axis:
    """the reference line (2: `raceline.Raceline.build`, minimum curvature, the car's width + margin from the walls) resampled
    every ds, oriented like the course's centreline, with its normals and the walls' distances along them"""
    from ..raceline import Raceline
    rl = Raceline.build(track, veh_width=P.car_w, margin=P.margin, objective="min_curvature", mu=min(P.mus), a_acc=P.a_acc,
                        a_brake=P.a_dec, v_max=P.v_top)
    c = resample_closed(np.asarray(rl.xy, np.float64), P.ds)
    cl = resample_closed(np.asarray(track.centerline, np.float64), P.ds)
    from scipy.spatial import cKDTree
    _, j = cKDTree(cl).query(c[:: max(1, len(c) // 16)])
    if float((tangents(c)[:: max(1, len(c) // 16)] * tangents(cl)[j]).sum(1).mean()) < 0:
        c = c[::-1].copy()
    t = tangents(c); n = np.stack([-t[:, 1], t[:, 0]], 1)
    seg = np.linalg.norm(np.roll(c, -1, 0) - c, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)[:-1]]); L = float(seg.sum())
    w_l = march(grid, c, n, 6.0, 0.5 * P.cell); w_r = march(grid, c, -n, 6.0, 0.5 * P.cell)
    # the shifts a passing line may take: the reference itself is always allowed (it keeps its own margin on the map's finer
    # walls; read on this grid it can sit a cell inside the band)
    lo = np.minimum(-w_r + P.c_m, 0.0); hi = np.maximum(w_l - P.c_m, 0.0)
    return Axis(c=c, t=t, n=n, s=s, L=L, w_l=w_l, w_r=w_r, lo=lo, hi=hi)


def bump(N: int, j: np.ndarray, half: float, ramp: np.ndarray, ds: float) -> np.ndarray:
    """(B, N) plateau of half-width `half` [m] around station index j (B,), cosine ramps of length ramp (B,) [m]; closed"""
    i = np.arange(N)[None, :]
    d = np.abs(((i - j[:, None]) + N // 2) % N - N // 2) * ds
    x = (d - half) / ramp[:, None]
    return np.where(d <= half, 1.0, np.where(x < 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(x, 0, 1))), 0.0))


def loss_table(ax: Axis, e_ref: np.ndarray, size: float, P: Params, T_ref: Dict[float, float], chunk: int = 3000):
    """dT[mu] (J, 2, len(de_grid)) for stations J (every P.station m), sides (+ left, - right): min over ramps"""
    N = len(ax.c)
    k = max(1, int(round(P.station / P.ds)))
    J = np.arange(0, N, k)
    de = np.asarray(P.de_grid); rp = np.asarray(P.ramps)
    jj, sg, dd, rr = np.meshgrid(np.arange(len(J)), np.array([1.0, -1.0]), np.arange(len(de)), np.arange(len(rp)), indexing="ij")
    jj, sg, dd, rr = jj.ravel(), sg.ravel(), dd.ravel(), rr.ravel()
    half = 0.5 * size + 0.5 * P.car_l
    out = {mu: np.full(len(jj), np.inf) for mu in P.mus}
    for a in range(0, len(jj), chunk):
        sl = slice(a, a + chunk)
        jx = J[jj[sl]]
        target = e_ref[jx] + sg[sl] * de[dd[sl]]
        feas = (target <= ax.hi[jx] + 1e-9) & (target >= ax.lo[jx] - 1e-9)
        w = bump(N, jx, half, rp[rr[sl]], P.ds)
        e = np.clip(e_ref[None, :] + (sg[sl] * de[dd[sl]])[:, None] * w, ax.lo[None, :], ax.hi[None, :])
        p = ax.c[None] + e[..., None] * ax.n[None]
        kap, seg = curvature(p)
        for mu in P.mus:
            v = speed_profile(kap, seg, mu, P)
            dt = lap_time(v, seg) - T_ref[mu]
            out[mu][sl] = np.where(feas, np.maximum(dt, 0.0), np.inf)
    res = {}
    for mu in P.mus:
        x = out[mu].reshape(len(J), 2, len(de), len(rp)).min(-1)
        res[mu] = np.minimum.accumulate(x[:, :, ::-1], axis=2)[:, :, ::-1]   # a larger shift never costs less (monotone)
    return J, res


def assign_cells(grid: Grid, ax: Axis) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """each free cell -> (station index, lateral e) of the nearest centreline point whose corridor holds it; (-1 if none)"""
    from scipy.spatial import cKDTree
    X = grid.centers().reshape(-1, 2)
    fr = grid.free.ravel()
    idx = np.nonzero(fr)[0]
    q = X[idx]
    tree = cKDTree(ax.c)
    dist, nb = tree.query(q, k=8)
    st = np.full(len(q), -1); ee = np.zeros(len(q))
    for kk in range(nb.shape[1]):
        j = nb[:, kk]
        rel = q - ax.c[j]
        e = (rel * ax.n[j]).sum(1); along = (rel * ax.t[j]).sum(1)
        ok = (st < 0) & (e <= ax.w_l[j] + 0.05) & (e >= -ax.w_r[j] - 0.05) & (np.abs(along) <= 2.0 * ax.s[1])
        st[ok] = j[ok]; ee[ok] = e[ok]
    return idx, st, ee


def visibility(grid: Grid, ax: Axis, e_ref: np.ndarray, P: Params, cells_xy: np.ndarray, cell_st: np.ndarray, sizes):
    """d_vis on the reference line and the earliest over the corridor: (dict size -> (n,)) each"""
    from scipy.ndimage import maximum_filter
    N = len(ax.c)
    k = max(1, int(round(P.station / P.ds)))
    vps = np.arange(0, N, k)
    H, W = grid.free.shape
    ang = np.radians(np.linspace(-0.5 * P.fov_deg, 0.5 * P.fov_deg, P.n_beams))
    step = 0.5 * P.cell
    r = np.arange(step, P.lidar_range + 1e-9, step)
    cr, cc = grid.to_rc(cells_xy)
    s_cell = ax.s[cell_st]
    p_ref = ax.c + e_ref[:, None] * ax.n
    t_ref = tangents(p_ref)
    rad = {a: max(0, int(math.ceil(0.5 * a / P.cell))) for a in sizes}
    dref = {a: np.zeros(len(cells_xy)) for a in sizes}
    dbest = {a: np.zeros(len(cells_xy)) for a in sizes}
    lat_f = np.linspace(0.0, 1.0, P.n_lateral_vp)
    for j in vps:
        poses = [(p_ref[j], t_ref[j], True)]
        for f in lat_f:
            e = ax.lo[j] + f * (ax.hi[j] - ax.lo[j])
            poses.append((ax.c[j] + e * ax.n[j], ax.t[j], False))
        d_along = np.mod(s_cell - ax.s[j], ax.L)
        near = (d_along > 0.0) & (d_along <= P.vis_reach)
        if not near.any():
            continue
        for pos, tan, is_ref in poses:
            sx = pos + P.mount_x * tan
            h = math.atan2(tan[1], tan[0])
            dirs = np.stack([np.cos(h + ang), np.sin(h + ang)], 1)
            pts = sx[None, None, :] + r[None, :, None] * dirs[:, None, :]
            fr = grid.is_free(pts)
            hit = ~fr
            first = np.where(hit.any(1), hit.argmax(1), len(r))
            m = np.arange(len(r))[None, :] < first[:, None]
            rr_, cc_ = grid.to_rc(pts[m])
            vis = np.zeros((H, W), bool)
            okk = (rr_ >= 0) & (rr_ < H) & (cc_ >= 0) & (cc_ < W)
            vis[rr_[okk], cc_[okk]] = True
            for a in sizes:
                vd = maximum_filter(vis, size=2 * rad[a] + 1) if rad[a] > 0 else vis
                seen = near & vd[cr, cc]
                if is_ref:
                    dref[a] = np.where(seen, np.maximum(dref[a], d_along), dref[a])
                dbest[a] = np.where(seen, np.maximum(dbest[a], d_along), dbest[a])
    return dref, dbest


def window_max(x: np.ndarray, i_from: np.ndarray, i_to: np.ndarray) -> np.ndarray:
    """max of closed-array x over the index ranges i_from .. i_to (inclusive, going forward, wrapping)"""
    N = len(x)
    span = np.mod(i_to - i_from, N)
    out = np.full(len(i_from), -np.inf)
    for d in range(int(span.max()) + 1 if len(span) else 0):
        m = d <= span
        out = np.where(m, np.maximum(out, x[(i_from + d) % N]), out)
    return out


def window_max_lin(a: np.ndarray, b: np.ndarray, coef: np.ndarray, i_from: np.ndarray, i_to: np.ndarray) -> np.ndarray:
    """max over each closed window i_from .. i_to of a[i] + coef * b[i] (coef per window)"""
    N = len(a)
    span = np.mod(i_to - i_from, N)
    out = np.full(len(i_from), -np.inf)
    for d in range(int(span.max()) + 1 if len(span) else 0):
        m = d <= span
        k = (i_from + d) % N
        out = np.where(m, np.maximum(out, a[k] + coef * b[k]), out)
    return out


def analyse(track, P: Params, start_xy: Optional[np.ndarray] = None, log=print) -> dict:
    t0 = time.time()
    grid = grid_from_track(track, P.cell)
    ax = build_axis(track, grid, P)
    e_ref = np.zeros(len(ax.c))                        # the axis IS the reference line
    p_ref = ax.c + e_ref[:, None] * ax.n
    kap_ref, seg_ref = curvature(p_ref[None])
    kap_ref, seg_ref = kap_ref[0], seg_ref[0]
    v_ref = {mu: speed_profile(kap_ref[None], seg_ref[None], mu, P)[0] for mu in P.mus}
    T_ref = {mu: float(lap_time(v_ref[mu][None], seg_ref[None])[0]) for mu in P.mus}
    log(f"[box_difficulty] 축 {len(ax.c)}점 {ax.L:.2f} m, 기준선 랩 " + ", ".join(f"mu {m:g}: {T_ref[m]:.3f} s" for m in P.mus)
        + f" ({time.time() - t0:.0f} s)")
    idx, st, ee = assign_cells(grid, ax)
    on = st >= 0
    idx, st, ee = idx[on], st[on], ee[on]
    X = grid.centers().reshape(-1, 2)[idx]
    edt_c = grid.edt.ravel()[idx]
    from scipy.spatial import cKDTree
    cl = resample_closed(np.asarray(track.centerline, np.float64), P.ds)
    _, jcl = cKDTree(cl).query(X)
    s_cl = jcl * float(np.linalg.norm(np.roll(cl, -1, 0) - cl, axis=1).sum()) / len(cl)
    if start_xy is None:
        start_xy = ax.c[0]
    d_start = np.linalg.norm(X - np.asarray(start_xy)[None], axis=1)
    out = dict(cells=idx, station=st, e=ee, s=ax.s[st], s_cl=s_cl, L_cl=np.array(float(np.linalg.norm(np.roll(cl, -1, 0) - cl, axis=1).sum())),
               shape=np.array(grid.free.shape), origin=grid.origin, cell=np.array(P.cell),
               axis_c=ax.c, axis_n=ax.n, w_l=ax.w_l, w_r=ax.w_r, e_ref=e_ref, kappa_ref=kap_ref, L=np.array(ax.L),
               start=np.asarray(start_xy, float), free=grid.free)
    for mu in P.mus:
        out[f"v_ref_mu{mu:g}"] = v_ref[mu]; out[f"T_ref_mu{mu:g}"] = np.array(T_ref[mu])
    log(f"[box_difficulty] 후보 칸 {len(idx)}개 ({time.time() - t0:.0f} s)")
    dref, dbest = visibility(grid, ax, e_ref, P, X, st, P.sizes)
    log(f"[box_difficulty] 보이는 거리 계산 끝 ({time.time() - t0:.0f} s)")
    N = len(ax.c)
    for a in P.sizes:
        gl = ax.w_l[st] - (ee + 0.5 * a); gr = ax.w_r[st] + (ee - 0.5 * a)
        fits = (gl >= 0) & (gr >= 0) & (edt_c >= 0.5 * a)
        rule = fits & (np.maximum(gl, gr) >= P.passage_min) & (d_start - 0.5 * a >= P.start_clear)
        need = P.car_w + 2 * P.margin
        opl, opr = gl >= need, gr >= need
        cat = np.where(~fits, CAT_NONE, np.where(~rule, CAT_RULE, np.where(opl & opr, CAT_BOTH,
                       np.where(opl | opr, CAT_ONE, CAT_BLOCKED))))
        J, tab = loss_table(ax, e_ref, a, P, T_ref)
        jt = np.clip(np.round(st / max(1, int(round(P.station / P.ds)))).astype(int), 0, len(J) - 1)
        e_nl = ee + 0.5 * a + P.c_m; e_nr = ee - 0.5 * a - P.c_m
        de_l = np.maximum(0.0, e_nl - e_ref[st]); de_r = np.maximum(0.0, e_ref[st] - e_nr)
        dg = np.concatenate([[0.0], np.asarray(P.de_grid)])
        for mu in P.mus:
            def side_dt(de, side):
                tb = np.concatenate([np.zeros((len(J), 1)), tab[mu][:, side, :]], 1)   # (J, 1 + n_de)
                t_ = tb[jt]
                i_ = np.clip(np.searchsorted(dg, de) - 1, 0, len(dg) - 2)
                f_ = np.clip((de - dg[i_]) / (dg[i_ + 1] - dg[i_]), 0, 1)
                a_, b_ = t_[np.arange(len(de)), i_], t_[np.arange(len(de)), i_ + 1]
                fin = np.isfinite(a_) & np.isfinite(b_)
                v_ = np.where(fin, np.where(fin, a_, 0.0) * (1 - f_) + np.where(fin, b_, 0.0) * f_,
                              np.where(f_ <= 0.0, a_, np.inf))          # an infeasible shift stays infeasible (no inf * 0)
                return np.where(de > dg[-1], np.inf, v_)
            dtl = np.where(opl, side_dt(de_l, 0), np.inf); dtr = np.where(opr, side_dt(de_r, 1), np.inf)
            left = dtl <= dtr
            dT = np.minimum(dtl, dtr)
            de = np.where(left, de_l, de_r)
            g_mu = mu * G
            res = {}
            for nm, dv in (("ref", dref[a]), ("best", dbest[a])):
                seen = dv > 0
                j_see = np.mod(st - np.round(dv / P.ds).astype(int), N)
                v = v_ref[mu][j_see]
                kmax = window_max(np.abs(kap_ref), j_see, st)
                lav = dv - 0.5 * a - 0.5 * P.car_l - v * P.t_react
                # the half-cosine shift's curvature (pi^2 / 2) de / l^2 on top of the line's own, at the reference speed of every
                # station from the first sight to the box (the larger of the two: conservative, the same-sign half of the shift)
                cc = np.where(de > 0, (np.pi ** 2 / 2.0) * de / np.maximum(lav, 1e-6) ** 2, 0.0)
                vv = v_ref[mu] ** 2
                D = window_max_lin(vv * np.abs(kap_ref), vv, cc, j_see, st) / g_mu
                # no shift needed (the reference line clears the box): the line's own share, seen or not
                D = np.where(de <= 0, D, np.where(seen & (lav > 0), D, np.inf))
                res[nm] = (D, j_see, kmax, np.maximum(lav, 0.05))
            D, j_see, kmax, lav = res["ref"]
            # blind: a shift is needed and the first sight leaves too little room for it at the reference speed (the line's own
            # corners sit at D = 1 exactly: a tolerance, not a blind spot)
            blind = (cat >= CAT_ONE) & np.isfinite(dT) & (de > 0) & (D > 1.0 + 1e-6)
            v_safe = np.sqrt(g_mu / np.maximum(kmax + np.pi ** 2 * de / (2.0 * lav ** 2), 1e-9))
            v_safe = np.minimum(v_safe, v_ref[mu][j_see])
            dTb = np.full(len(st), np.nan)
            bi = np.nonzero(blind)[0]
            for a0 in range(0, len(bi), 2000):
                b = bi[a0:a0 + 2000]
                cap = np.full((len(b), N), np.inf)
                span = np.mod(st[b] - j_see[b], N)
                for d in range(int(span.max()) + 1 if len(b) else 0):
                    m = d <= span
                    cap[np.nonzero(m)[0], (j_see[b][m] + d) % N] = v_safe[b][m]
                vb = speed_profile(np.repeat(kap_ref[None], len(b), 0), np.repeat(seg_ref[None], len(b), 0), mu, P, cap=cap)
                dTb[b] = lap_time(vb, np.repeat(seg_ref[None], len(b), 0)) - T_ref[mu] + dT[b]
            key = f"a{a:g}_mu{mu:g}"
            out[f"cat_{key}"] = cat.astype(np.int8)
            out[f"dT_{key}"] = np.where(cat >= CAT_ONE, dT, np.nan)
            out[f"D_ref_{key}"] = np.where(cat >= CAT_ONE, res["ref"][0], np.nan)
            out[f"D_best_{key}"] = np.where(cat >= CAT_ONE, res["best"][0], np.nan)
            out[f"blind_{key}"] = blind
            out[f"v_safe_{key}"] = np.where(blind, v_safe, np.nan)
            out[f"dT_blind_{key}"] = dTb
            out[f"side_left_{key}"] = left
            out[f"de_{key}"] = np.where(cat >= CAT_ONE, de, np.nan)
        out[f"dvis_ref_a{a:g}"] = dref[a]; out[f"dvis_best_a{a:g}"] = dbest[a]
        log(f"[box_difficulty] 상자 {a:g} m 끝 ({time.time() - t0:.0f} s)")
    out["seconds"] = np.array(time.time() - t0)
    return out


# ---------------------------------------------------------------------------------------------------------------- 코스·출력
def course_track(course: str) -> Tuple[str, Optional[float], str]:
    """(track name, start 'behind_m' or None, display name) of a library course id; a plain track name passes through"""
    fn = os.path.join(COURSES, f"{course}.course.yaml")
    if not os.path.exists(fn):
        return course, None, course
    import yaml
    y = yaml.safe_load(open(fn))
    name = str(y["track"])
    if str(y.get("walls", "")) == "smooth" and "+smooth" not in name:
        name += "+smooth"
    st = y.get("start") or {}
    return name, float(st.get("behind_m", 0.0)) if st.get("at") == "centerline_s0" else None, str(y.get("name", course))


def hard_sections(R: dict, size: float, mu: float, bin_m: float = 1.0, top: int = 8) -> List[dict]:
    key = f"a{size:g}_mu{mu:g}"
    cat = R[f"cat_{key}"]; ok = cat >= CAT_ONE
    s = R["s_cl"][ok]; dT = R[f"dT_{key}"][ok]; bl = R[f"blind_{key}"][ok]; D = R[f"D_ref_{key}"][ok]
    dTb = np.nan_to_num(R[f"dT_blind_{key}"][ok], nan=0.0)
    L = float(R["L_cl"])
    rows = []
    for b0 in np.arange(0.0, L, bin_m):
        m = (s >= b0) & (s < b0 + bin_m)
        if m.sum() < 50:
            continue
        fin = np.isfinite(dT[m])
        rows.append(dict(s0=float(b0), s1=float(min(b0 + bin_m, L)), cells=int(m.sum()), blind_share=float(bl[m].mean()),
                         dT_med=float(np.median(dT[m][fin])) if fin.any() else float("nan"),
                         D_med=float(np.median(np.where(np.isfinite(D[m]), D[m], 9.99))),
                         dT_blind_med=float(np.median(dTb[m][bl[m]])) if bl[m].any() else 0.0))
    rows.sort(key=lambda r: (-r["blind_share"], -r["dT_blind_med"], -r["dT_med"]))
    return rows[:top]


def figure(R: dict, mu: float, sizes, title: str, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import ListedColormap, BoundaryNorm
    for f_ in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
        if any(f_ == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f_
            break
    plt.rcParams["axes.unicode_minus"] = False
    H, W = (int(x) for x in R["shape"]); c = float(R["cell"]); o = R["origin"]
    ext = [o[0], o[0] + W * c, o[1], o[1] + H * c]
    base = np.where(R["free"], 1.0, 0.0)
    fig, axs = plt.subplots(len(sizes), 4, figsize=(4 * 4.2, len(sizes) * 4.2 * H / max(W, 1) + 1.2), squeeze=False)
    p_ref = R["axis_c"] + R["e_ref"][:, None] * R["axis_n"]
    for i, a in enumerate(sizes):
        key = f"a{a:g}_mu{mu:g}"
        def img(vals, fill=np.nan):
            g = np.full(H * W, fill, float)
            g[R["cells"]] = vals
            return g.reshape(H, W)
        cat = img(R[f"cat_{key}"].astype(float), np.nan)
        panels = [
            (cat, ListedColormap(["#ffffff", "#9e9e9e", "#f4a261", "#2a9d8f", "#e63946"]), BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5, 4.5], 5),
             "(가) 통로: 회색 규칙상 못 놓음 / 주황 한쪽 / 청록 양쪽 / 빨강 막힘"),
            (img(np.clip(R[f"dT_{key}"], 0, 0.5)), "viridis", None, "(나) 지나는 선의 랩 손실 dT [s] (0.5에서 자름)"),
            (img(np.clip(R[f"D_ref_{key}"], 0, 2)), "magma", None, "(다) 보고 나서 피하는 요구율 D (1 = 마찰원, 2에서 자름)"),
            (img(np.where(R[f"blind_{key}"], np.clip(R[f"dT_blind_{key}"], 0, 1.0), np.nan)), "Reds", None,
             "(라) 눈먼 자리(D > 1): 미리 늦춘 손실 dT_blind [s]"),
        ]
        for j, (im, cmap, norm, ttl) in enumerate(panels):
            ax = axs[i][j]
            ax.imshow(base, cmap="gray", origin="lower", extent=ext, vmin=-0.3, vmax=1.0)
            h = ax.imshow(im, cmap=cmap, norm=norm, origin="lower", extent=ext, interpolation="nearest")
            ax.plot(p_ref[:, 0], p_ref[:, 1], "-", color="#1d3557", lw=0.6)
            ax.plot(*R["start"], "k*", ms=8)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
            ax.set_title(f"상자 {a:g} m · {ttl}", fontsize=7)
            if j > 0:
                fig.colorbar(h, ax=ax, fraction=0.035, pad=0.01)
    fig.suptitle(f"{title} · mu {mu:g} · 기준선 랩 {float(R[f'T_ref_mu{mu:g}']):.2f} s (파란 선 = 최소 곡률 기준선, ★ = 출발 위치)", fontsize=10)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("course", help="library 코스 id (예: kr26-hall) 또는 트랙 이름")
    ap.add_argument("--out", default="/data/tenth/media/difficulty")
    ap.add_argument("--mus", default="1.05,1.35")
    ap.add_argument("--sizes", default="0.2,0.3,0.45")
    ap.add_argument("--cell", type=float, default=0.05)
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.join(REPO, "f1sim"))
    from f1sim import maps
    name, behind, disp = course_track(a.course)
    track = maps.load(name)
    P = Params(mus=tuple(float(x) for x in a.mus.split(",")), sizes=tuple(float(x) for x in a.sizes.split(",")), cell=a.cell)
    start = None
    if behind is not None:
        cl = resample_closed(np.asarray(track.centerline, float), P.ds)
        t0 = tangents(cl)[0]
        start = cl[0] - behind * t0
    print(f"[box_difficulty] {disp} ({name}), mu {P.mus}, 상자 {P.sizes}, 칸 {P.cell} m", flush=True)
    R = analyse(track, P, start_xy=start, log=lambda m: print(m, flush=True))
    os.makedirs(a.out, exist_ok=True)
    tag = a.course
    np.savez_compressed(os.path.join(a.out, f"{tag}.npz"), **R, params=np.array(json.dumps(P.__dict__, default=list)))
    md = [f"# {disp}: 어려운 구간 (중심선 호 1 m 구간, 상자 0.3 m 기준; 눈먼 몫 = 놓을 수 있는 칸 중 D > 1)\n"]
    for mu in P.mus:
        figure(R, mu, P.sizes, disp, os.path.join(a.out, f"{tag}_mu{mu:g}.png"))
        sz = 0.3 if 0.3 in P.sizes else P.sizes[0]
        md += [f"\n## mu {mu:g} (기준선 랩 {float(R[f'T_ref_mu{mu:g}']):.2f} s)\n",
               "| 호 구간 m | 칸 | 눈먼 몫 % | dT 중앙 s | D 중앙 | 눈먼 칸의 미리 늦춘 손실 중앙 s |", "|---|---|---|---|---|---|"]
        for r in hard_sections(R, sz, mu):
            md.append(f"| {r['s0']:.0f}-{r['s1']:.0f} | {r['cells']} | {100 * r['blind_share']:.0f} | {r['dT_med']:.3f} | {r['D_med']:.2f} | "
                      f"{r['dT_blind_med']:.2f} |")
    open(os.path.join(a.out, f"{tag}_hard.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[box_difficulty] 저장 {a.out}/{tag}.npz, 그림 {tag}_mu*.png, {float(R['seconds']):.0f} s", flush=True)


if __name__ == "__main__":
    main()
