"""상자 자리별 난이도 지도 -- 어떤 선으로 오든: 정책·기준선·중심선·출발 위치 없이 지도(벽)와 차의 한계, LiDAR 시야만으로, 5 cm 격자의
모든 빈 칸에 대해 (CPU, 시뮬 없음).

    python -m f1sim.tools.box_difficulty <코스 id | 트랙 이름> [--out 폴더] [--mus 1.05,1.35] [--sizes 0.2,0.3,0.45] [--cell 0.05]

단면: 벽으로 흐름이 새지 않는 퍼텐셜 phi(빈 칸 위 라플라스 방정식, 벽은 노이만, 한 바퀴에 1 오름)의 등위선 = 단면(벽과 직각으로 만남).
phi가 1 오르는 자리(끊는 선)는 셈을 적는 곳일 뿐 결과를 바꾸지 않음; 주행 방향만 코스 지도에서 읽음. 진행 거리 = 단면 사이 거리
(d phi / 그 띠의 |grad phi| 중앙값). 0.25 m 띠마다 단면, 그 위 가로 위치 y(왼쪽 +), 양끝 = 벽. 자리는 지도 좌표로 가리킴.
1 통로   상자(한 변 a, 정사각형) 양옆 빈 폭 = 단면 끝 - 상자 끝. 차 폭 + 양쪽 여유(0.31 + 2 x 0.05) 이상인 쪽이 "열림". 열린 쪽이 없으면
         "놓을 수 없음(막힘)".
2 접근   몫(lane): 각 단면에서 차 중심이 벽에서 0.205 m 이상인 띠를 9등분한 자리; 같은 몫을 단면마다 이은 것이 "그 몫으로 오는 길",
         거리는 그 길을 따라 잼. 자세 = 상자보다 상류 12 m 안의 각 단면에서 (몫, 그 길의 방향 + theta), theta in {-20, -10, 0, 10, 20} deg,
         앞 1 m 안에 벽이 있는 방향은 뺌. LiDAR(무게중심 앞 0.126 m, 10 m, 막힌 칸에서 멈춤, 방향 +-135 deg 안)에 상자(광선이 지난 칸에서
         a/2 안)가 보이는 가장 먼 자세에서 상자 단면까지의 길 거리 = d_vis(몫, theta). 접근 상태 = 처음 볼 때의 (몫, theta): 보이는
         자세가 있는 것만 세고, 어디서도 안 보이는 몫은 "못 봄"(d_vis 0) 하나로 셈.
3 v_max  처음 볼 때 속도 v에서: 반응 0.15 s 동안 그대로, 남은 거리 l = d_vis - a/2 - 차 반길이(0.29) - 0.15 v 안에
         (가) 비켜 지나감: 그 몫이 상자 단면에서 있을 가로 위치에서 상자 끝 + 차 반폭 + 여유까지 de를 일정 횡가속으로: a_y = 2 de v^2 / l^2.
             마찰원 |v^2 k + s a_y| <= mu g, 조향 |k + s 2 de / l^2| <= tan(24 deg) / 0.33, 길 자체 v^2 |k| <= mu g
             (k = 그 길의 상자 앞 min(d_vis, 2 m) 안 최대 곡률 -- 비키는 곳; 더 상류의 코너는 원래 도는 몫, s = 옮기는 쪽).
         (나) 그 앞에 섬: 0.15 v + v^2 / (2 a_b) <= d_vis - a/2 - 0.29, a_b = min(5.1, sqrt((mu g)^2 - (v^2 k)^2)).
         v_max = 두 쪽 비켜 감과 섬 중 가장 큰 v(이분법).
4 결과   v_best = 접근 상태 중 가장 큰 v_max(가장 유리하게 와도 이보다 빠르면 처음 보고는 못 피함), v_worst = 가장 작은 것, 민감도 = 차,
         가장 유리한 접근 쪽(그 몫이 왼쪽 / 가운데 / 오른쪽 3분의 1), 서기만 가능한 몫(비켜 갈 수 없고 설 수만 있는 접근 상태의 비율),
         d_vis 최댓값.
근사: 접근 = 같은 몫을 따라오는 길(몫 사이를 가로지르는 길은 안 봄), 방향 theta는 시야에만 넣음(비킴은 길과 나란히 시작), 상자는 표적이지
가림이 아님, 차는 점(옆 여유로 폭을 넣음), 마찰원은 앞뒤 같은 mu, 저항 없음, 일정 횡가속 비킴(감속과 섞기·다시 펴기는 안 봄),
단면 0.25 m·몫 9개·방향 5개로 띄엄띄엄 봄."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Tuple

import numpy as np

G = 9.81
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
COURSES = os.path.join(REPO, "library", "courses")

CAT_NONE, CAT_ONE, CAT_BOTH, CAT_BLOCKED = 0, 2, 3, 4      # (1 unused: no rule-based "not placeable")


@dataclass
class Params:
    car_w: float = 0.31
    car_l: float = 0.58
    margin: float = 0.05
    wheelbase: float = 0.33             # params.py lf + lr
    steer_max: float = 0.4189           # [rad] 24 deg
    mus: Tuple[float, ...] = (1.05, 1.35)
    a_dec: float = 5.1
    v_top: float = 10.0
    fov_deg: float = 270.0
    lidar_range: float = 10.0
    n_rays: int = 1440                  # 360 deg (the field of view is applied per heading)
    mount_x: float = 0.12555
    sizes: Tuple[float, ...] = (0.2, 0.3, 0.45)
    cell: float = 0.05
    section: float = 0.25               # [m] progress band of a cross-section
    n_lanes: int = 9
    headings_deg: Tuple[float, ...] = (-20.0, -10.0, 0.0, 10.0, 20.0)
    wall_ahead: float = 1.0             # [m] a heading with a wall this close straight ahead is not an approach
    t_react: float = 0.15
    reach: float = 12.0                 # [m] how far upstream a first sight is looked for
    shift_zone: float = 2.0             # [m] the stretch before the box whose curvature the shift shares the tyres with

    @property
    def c_m(self) -> float:
        return 0.5 * self.car_w + self.margin

    @property
    def k_max(self) -> float:
        return math.tan(self.steer_max) / self.wheelbase


# ---------------------------------------------------------------------------------------------------------------- 지도
@dataclass
class Grid:
    free: np.ndarray; edt: np.ndarray; origin: np.ndarray; cell: float

    def to_rc(self, xy):
        return (np.floor((xy[..., 1] - self.origin[1]) / self.cell).astype(np.int64),
                np.floor((xy[..., 0] - self.origin[0]) / self.cell).astype(np.int64))

    def is_free(self, xy):
        r, c = self.to_rc(xy)
        H, W = self.free.shape
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        out = np.zeros(r.shape, bool)
        out[ok] = self.free[r[ok], c[ok]]
        return out

    def centers(self):
        H, W = self.free.shape
        X, Y = np.meshgrid(self.origin[0] + (np.arange(W) + 0.5) * self.cell, self.origin[1] + (np.arange(H) + 0.5) * self.cell)
        return np.stack([X, Y], -1)


def grid_from_track(track, cell: float) -> Grid:
    edt = np.asarray(track.edt, np.float64); res = float(track.resolution); o = np.asarray(track.origin, np.float64)[:2]
    Hf, Wf = edt.shape
    W = int(math.ceil(Wf * res / cell)); H = int(math.ceil(Hf * res / cell))
    ci = np.clip(np.floor(((np.arange(W) + 0.5) * cell) / res).astype(int), 0, Wf - 1)
    ri = np.clip(np.floor(((np.arange(H) + 0.5) * cell) / res).astype(int), 0, Hf - 1)
    e = edt[np.ix_(ri, ci)]
    return Grid(free=e > 0.0, edt=e, origin=o.copy(), cell=cell)


def progress_field(grid: Grid, cut: np.ndarray, heading: np.ndarray) -> Tuple[np.ndarray, float]:
    """([m] (H, W) progress, lap length [m]) from walls only: the potential phi of a flow through the corridor (Laplace's
    equation on the free cells, no flow through the walls, phi rises by 1 per lap: the cut through `cut` across `heading` is only
    where that jump is booked and moves nothing). Its level lines are the cross-sections; they meet the walls at right angles.
    Progress = distance between level lines (d phi / median |grad phi| over each level band). NaN off the lap's free space."""
    from scipy.ndimage import label
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    H, W = grid.free.shape
    X = grid.centers()
    rel = X - cut[None, None, :]
    along = rel[..., 0] * heading[0] + rel[..., 1] * heading[1]
    across = -rel[..., 0] * heading[1] + rel[..., 1] * heading[0]
    nrm = np.array([-heading[1], heading[0]])
    wl = float(march(grid, cut[None], nrm[None], 6.0)[0]); wr = float(march(grid, cut[None], -nrm[None], 6.0)[0])
    seam = (across <= wl + grid.cell) & (across >= -wr - grid.cell) & (np.abs(along) <= 2 * grid.cell)
    lab, _ = label(grid.free)
    cr, cc = grid.to_rc(cut)
    ok = lab == lab[int(cr), int(cc)]
    idx = -np.ones((H, W), np.int64)
    n = int(ok.sum())
    idx[ok] = np.arange(n)
    up = along < 0.0
    ia, ib, jump = [], [], []
    for dr, dc in ((0, 1), (1, 0)):
        a = idx[:H - dr, :W - dc]; b = idx[dr:, dc:]
        m = (a >= 0) & (b >= 0)
        sb = seam[:H - dr, :W - dc][m] & seam[dr:, dc:][m]
        ua = up[:H - dr, :W - dc][m]; ub = up[dr:, dc:][m]
        ia.append(a[m]); ib.append(b[m])
        jump.append(np.where(sb & ua & ~ub, 1.0, np.where(sb & ~ua & ub, -1.0, 0.0)))   # phi_b + jump - phi_a ~ 0
    ia = np.concatenate(ia); ib = np.concatenate(ib); jump = np.concatenate(jump)
    deg = np.bincount(ia, minlength=n) + np.bincount(ib, minlength=n)
    rhs = -np.bincount(ia, weights=jump, minlength=n) + np.bincount(ib, weights=jump, minlength=n)
    anchor = int(idx[ok & seam & ~up][0]) if (ok & seam & ~up).any() else 0
    rows = np.concatenate([ia, ib, np.arange(n)]); cols = np.concatenate([ib, ia, np.arange(n)])
    vals = np.concatenate([np.ones(len(ia)), np.ones(len(ib)), -deg.astype(float)])
    keep = (rows != anchor)
    rows = np.concatenate([rows[keep], [anchor]]); cols = np.concatenate([cols[keep], [anchor]]); vals = np.concatenate([vals[keep], [1.0]])
    rhs[anchor] = 0.0
    A = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
    phi = np.mod(spsolve(A, rhs), 1.0)
    full = np.full((H, W), np.nan)
    full[ok] = phi
    z = np.exp(2j * np.pi * full)
    gzy, gzx = np.gradient(z, grid.cell)
    gmag = np.hypot(np.imag(np.conj(z) * gzx), np.imag(np.conj(z) * gzy)) / (2 * np.pi)
    nb = max(200, n // 40)
    b = np.minimum((phi * nb).astype(int), nb - 1)
    gm = gmag[ok]
    good = np.isfinite(gm) & (gm > 0)
    med = np.full(nb, np.nan)
    order = np.argsort(b[good], kind="stable")
    bs = b[good][order]; gs = gm[good][order]
    edges = np.searchsorted(bs, np.arange(nb + 1))
    for q in range(nb):
        if edges[q + 1] > edges[q]:
            med[q] = np.median(gs[edges[q]:edges[q + 1]])
    have = np.isfinite(med)
    med = np.interp(np.arange(nb), np.nonzero(have)[0], med[have])
    s_edge = np.concatenate([[0.0], np.cumsum((1.0 / nb) / med)])
    out = np.full((H, W), np.nan)
    out[ok] = np.interp(phi, np.arange(nb + 1) / nb, s_edge)
    return out, float(s_edge[-1])


@dataclass
class Sections:
    k_of: np.ndarray        # (n_free,) section index of each free cell (-1 none)
    y_of: np.ndarray        # (n_free,) lateral position in its section [m], left +
    main: np.ndarray        # (n_free,) in the section's main run
    centroid: np.ndarray    # (K, 2)
    d: np.ndarray           # (K, 2) forward direction
    n: np.ndarray           # (K, 2) across (left)
    y_lo: np.ndarray; y_hi: np.ndarray   # (K,) the section's ends
    p: np.ndarray           # (K,) the section's progress (band centre)
    L: float


def sections(grid: Grid, prog: np.ndarray, L: float, sec: float, cells_idx: np.ndarray) -> Sections:
    """cross-sections: free cells binned by progress, each band's mean forward direction (the progress gradient, taken on the
    lap's phase so the cut leaves no seam), the cells' positions across it, its main contiguous run"""
    H, W = grid.free.shape
    z = np.exp(2j * np.pi * np.where(np.isfinite(prog), prog, np.nan) / L)
    gzy, gzx = np.gradient(z, grid.cell)
    gx = np.imag(np.conj(z) * gzx) * L / (2 * np.pi); gy = np.imag(np.conj(z) * gzy) * L / (2 * np.pi)
    X = grid.centers().reshape(-1, 2)[cells_idx]
    pv = prog.ravel()[cells_idx]
    gxv = gx.ravel()[cells_idx]; gyv = gy.ravel()[cells_idx]
    okg = np.isfinite(pv) & np.isfinite(gxv) & np.isfinite(gyv)
    K = int(math.ceil(L / sec))
    k = np.where(np.isfinite(pv), np.clip((pv / sec).astype(int), 0, K - 1), -1)
    cen = np.zeros((K, 2)); dd = np.zeros((K, 2)); nn = np.zeros((K, 2)); ylo = np.zeros(K); yhi = np.zeros(K)
    y_of = np.zeros(len(cells_idx)); main = np.zeros(len(cells_idx), bool)
    order = np.argsort(k, kind="stable")
    bounds = np.searchsorted(k[order], np.arange(K + 1))
    for kk in range(K):
        mem = order[bounds[kk]:bounds[kk + 1]]
        mem = mem[k[mem] == kk]
        if len(mem) == 0:
            continue
        g = np.stack([gxv[mem], gyv[mem]], 1)[okg[mem]]
        dv = g.mean(0) if len(g) else np.array([1.0, 0.0])
        dv = dv / max(np.linalg.norm(dv), 1e-9)
        nv = np.array([-dv[1], dv[0]])
        c = X[mem].mean(0)
        y = (X[mem] - c) @ nv
        o = np.argsort(y)
        gaps = np.nonzero(np.diff(y[o]) > 2.5 * grid.cell)[0]
        starts = np.concatenate([[0], gaps + 1]); ends = np.concatenate([gaps + 1, [len(o)]])
        big = int(np.argmax(ends - starts))
        run = o[starts[big]:ends[big]]
        cen[kk] = c; dd[kk] = dv; nn[kk] = nv
        ylo[kk] = y[run].min() - 0.5 * grid.cell; yhi[kk] = y[run].max() + 0.5 * grid.cell
        y_of[mem] = y; main[mem[run]] = True
    return Sections(k_of=k, y_of=y_of, main=main, centroid=cen, d=dd, n=nn, y_lo=ylo, y_hi=yhi,
                    p=(np.arange(K) + 0.5) * sec, L=L)


def march(grid: Grid, p0: np.ndarray, d: np.ndarray, reach: float) -> np.ndarray:
    step = 0.5 * grid.cell
    r = np.arange(step, reach + 1e-9, step)
    pts = p0[:, None, :] + r[None, :, None] * d[:, None, :]
    blocked = ~grid.is_free(pts)
    first = np.where(blocked.any(1), blocked.argmax(1), len(r))
    return np.where(first < len(r), r[np.minimum(first, len(r) - 1)] - step, reach)


def circ_smooth(x: np.ndarray, w: int) -> np.ndarray:
    """moving average over 2w + 1 neighbours of a closed sequence (axis 0)"""
    if w <= 0:
        return x.copy()
    pad = np.concatenate([x[-w:], x, x[:w]], 0)
    k = np.ones(2 * w + 1) / (2 * w + 1)
    return np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 0, pad)


def lanes(S: Sections, P: Params, smooth: int = 3):
    """(K, n_lanes, 2) the lane points: the band where the car's centre keeps c_m from the walls, divided evenly, on cross-
    sections whose centre and direction are smoothed over +-smooth sections (a band's own centre and mean direction jitter by a
    cell); the band's ends are carried over into the smoothed frame"""
    f = (np.arange(P.n_lanes) + 0.5) / P.n_lanes
    c_s = circ_smooth(S.centroid, smooth)
    d_s = circ_smooth(S.d, smooth); d_s = d_s / np.maximum(np.linalg.norm(d_s, axis=1, keepdims=True), 1e-9)
    n_s = np.stack([-d_s[:, 1], d_s[:, 0]], 1)
    e_lo = S.centroid + S.y_lo[:, None] * S.n; e_hi = S.centroid + S.y_hi[:, None] * S.n
    ylo = ((e_lo - c_s) * n_s).sum(1); yhi = ((e_hi - c_s) * n_s).sum(1)
    lo = ylo + P.c_m; hi = yhi - P.c_m
    y = lo[:, None] + f[None, :] * np.maximum(hi - lo, 0.0)[:, None]
    pts = c_s[:, None, :] + y[..., None] * n_s[:, None, :]
    tan = np.roll(pts, -1, 0) - np.roll(pts, 1, 0)
    tan = tan / np.maximum(np.linalg.norm(tan, axis=-1, keepdims=True), 1e-9)
    seg = np.linalg.norm(np.roll(pts, -1, 0) - pts, axis=-1)                     # (K, NL) to the next section
    s_lane = np.concatenate([np.zeros((1, P.n_lanes)), np.cumsum(seg, 0)[:-1]], 0)
    return pts, y, f, tan, s_lane, seg.sum(0)


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def first_sight(grid: Grid, S: Sections, P: Params, cells_xy: np.ndarray, cell_k: np.ndarray, lane_pts: np.ndarray, lane_tan,
                s_lane, L_lane, sizes):
    """d_vis (n_cells, n_lanes, n_headings) per box size: from the farthest upstream pose of each lane / heading that sees the
    box, the distance along that lane to the box's cross-section"""
    from scipy.ndimage import maximum_filter
    K, NL = lane_pts.shape[:2]
    H, W = grid.free.shape
    th = np.radians(np.asarray(P.headings_deg))
    ang = np.linspace(-np.pi, np.pi, P.n_rays, endpoint=False)
    step = 0.5 * grid.cell
    r = np.arange(step, P.lidar_range + 1e-9, step)
    cr, cc = grid.to_rc(cells_xy)
    p_cell = S.p[cell_k]
    rad = {a: int(math.ceil(0.5 * a / grid.cell)) for a in sizes}
    out = {a: np.zeros((len(cells_xy), NL, len(th))) for a in sizes}
    exists = np.zeros((len(cells_xy), NL, len(th)), bool)          # the approach pose exists upstream (room, not into a wall)
    fov = math.radians(0.5 * P.fov_deg)
    for kk in range(K):
        if S.y_hi[kk] - S.y_lo[kk] < 2 * P.c_m:
            continue
        ahead = np.mod(p_cell - S.p[kk], S.L)
        near = np.nonzero((ahead > 0.0) & (ahead <= P.reach))[0]
        if len(near) == 0:
            continue
        for li in range(NL):
            pos = lane_pts[kk, li]
            hd0 = math.atan2(lane_tan[kk, li, 1], lane_tan[kk, li, 0])
            ah = np.mod(s_lane[cell_k[near], li] - s_lane[kk, li], L_lane[li])
            if not grid.is_free(pos[None])[0]:
                continue
            heads = hd0 + th
            okh = march(grid, np.repeat(pos[None], len(th), 0), np.stack([np.cos(heads), np.sin(heads)], 1), P.wall_ahead) \
                >= P.wall_ahead - 1e-9
            if not okh.any():
                continue
            # the scanner sits mount_x ahead of the centre along the heading; the 0-heading's place stands for all five (<= 3 cm)
            sx = pos + P.mount_x * lane_tan[kk, li]
            dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
            pts = sx[None, None, :] + r[None, :, None] * dirs[:, None, :]
            hit = ~grid.is_free(pts)
            first = np.where(hit.any(1), hit.argmax(1), len(r))
            m = np.arange(len(r))[None, :] < first[:, None]
            rr, cc_ = grid.to_rc(pts[m])
            vis = np.zeros((H, W), bool)
            inb = (rr >= 0) & (rr < H) & (cc_ >= 0) & (cc_ < W)
            vis[rr[inb], cc_[inb]] = True
            bearing = np.arctan2(cells_xy[near, 1] - sx[1], cells_xy[near, 0] - sx[0])
            infov = np.abs(wrap_angle(bearing[:, None] - heads[None, :])) <= fov          # (n_near, n_th)
            infov &= okh[None, :]
            exists[near, li, :] |= okh[None, :]
            for a in sizes:
                vd = maximum_filter(vis, size=2 * rad[a] + 1) if rad[a] > 0 else vis
                seen = vd[cr[near], cc[near]][:, None] & infov
                cur = out[a][near, li, :]
                out[a][near, li, :] = np.where(seen, np.maximum(cur, ah[:, None]), cur)
    return out, exists


def bisect_max(feasible, lo: np.ndarray, hi: np.ndarray, it: int = 28) -> np.ndarray:
    """the largest v in [lo, hi] with feasible(v) (feasible is monotone: true below a threshold); lo where even lo fails"""
    ok_hi = feasible(hi)
    a, b = lo.copy(), hi.copy()
    for _ in range(it):
        m = 0.5 * (a + b)
        f = feasible(m)
        a = np.where(f, m, a); b = np.where(f, b, m)
    return np.where(ok_hi, hi, a)


def v_limits(dvis, de, side, kap, a, mu, P: Params):
    """(v_pass, v_stop): the largest entry speed that passes the box (shift de [m] to side s = +1 left / -1 right) / stops before
    it, from the first sight d_vis on a path of curvature kap (left +)"""
    g = mu * G
    room = dvis - 0.5 * a - 0.5 * P.car_l
    v_path = np.minimum(P.v_top, np.sqrt(g / np.maximum(np.abs(kap), 1e-9)))
    seen = dvis > 0

    def pass_ok(v):
        l = room - v * P.t_react
        ay = 2.0 * de * v ** 2 / np.maximum(l, 1e-9) ** 2
        need_shift = de > 1e-9
        ok_fric = np.abs(v ** 2 * kap + side * ay) <= g
        ok_steer = np.abs(kap + side * 2.0 * de / np.maximum(l, 1e-9) ** 2) <= P.k_max
        return seen & (v <= v_path + 1e-9) & ((~need_shift) | ((l > 0) & ok_fric & ok_steer))

    def stop_ok(v):
        ab = np.minimum(P.a_dec, np.sqrt(np.clip(g ** 2 - (v ** 2 * kap) ** 2, 0.0, None)))
        return seen & (v <= v_path + 1e-9) & (v * P.t_react + v ** 2 / (2.0 * np.maximum(ab, 1e-6)) <= room)

    z = np.zeros_like(dvis); top = np.full_like(dvis, P.v_top)
    vp = bisect_max(pass_ok, z, top)
    vs = bisect_max(stop_ok, z, top)
    vp = np.where(pass_ok(np.full_like(dvis, 1e-3)), vp, 0.0)
    vs = np.where(stop_ok(np.full_like(dvis, 1e-3)), vs, 0.0)
    return vp, vs


def cut_of(track) -> Tuple[np.ndarray, np.ndarray]:
    """where the lap is cut for the progress field and which way it is driven: the map's own direction (its stored loop's order),
    cut where that loop is straightest (any place gives the same result; a straight one keeps the cut's barrier thin)"""
    cl = np.asarray(track.centerline, np.float64)
    t = np.roll(cl, -3, 0) - np.roll(cl, 3, 0)
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    turn = np.abs(np.cross(np.roll(t, -5, 0), np.roll(t, 5, 0)))
    i = int(np.argmin(np.convolve(np.concatenate([turn[-10:], turn, turn[:10]]), np.ones(21), "valid")))
    return cl[i], t[i]


def analyse(track, P: Params, log=print) -> dict:
    t0 = time.time()
    grid = grid_from_track(track, P.cell)
    cut_xy, cut_dir = cut_of(track)
    prog, L = progress_field(grid, cut_xy, cut_dir)
    cells = np.nonzero(grid.free.ravel() & np.isfinite(prog.ravel()))[0]
    S = sections(grid, prog, L, P.section, cells)
    log(f"[box_difficulty] 진행 거리 한 바퀴 {S.L:.2f} m, 단면 {len(S.p)}개, 빈 칸 {len(cells)}개 ({time.time() - t0:.0f} s)")
    keep = (S.k_of >= 0) & S.main
    cells, k_of, y_of = cells[keep], S.k_of[keep], S.y_of[keep]
    X = grid.centers().reshape(-1, 2)[cells]
    edt_c = grid.edt.ravel()[cells]
    lane_pts, lane_y, lane_f, lane_tan, s_lane, L_lane = lanes(S, P)
    # each lane's curvature (left +), from its points in consecutive sections
    a_ = np.roll(lane_pts, 2, 0); b_ = lane_pts; c_ = np.roll(lane_pts, -2, 0)          # a 0.5 m stencil
    ab = b_ - a_; bc = c_ - b_; ac = c_ - a_
    cross = ab[..., 0] * bc[..., 1] - ab[..., 1] * bc[..., 0]
    lane_k = 2.0 * cross / np.maximum(np.linalg.norm(ab, axis=-1) * np.linalg.norm(bc, axis=-1) * np.linalg.norm(ac, axis=-1), 1e-9)
    lane_k = circ_smooth(np.clip(lane_k, -P.k_max * 3, P.k_max * 3), 2)
    dvis, exists = first_sight(grid, S, P, X, k_of, lane_pts, lane_tan, s_lane, L_lane, P.sizes)
    log(f"[box_difficulty] 처음 보이는 거리 끝 ({time.time() - t0:.0f} s)")
    K = len(S.p)
    out = dict(cells=cells, xy=X, shape=np.array(grid.free.shape), origin=grid.origin, cell=np.array(P.cell), free=grid.free)
    th = np.radians(np.asarray(P.headings_deg))
    for a in P.sizes:
        ylo, yhi = S.y_lo[k_of], S.y_hi[k_of]
        gl = yhi - (y_of + 0.5 * a); gr = (y_of - 0.5 * a) - ylo
        fits = (gl >= 0) & (gr >= 0) & (edt_c >= 0.5 * a)
        need = P.car_w + 2 * P.margin
        opl, opr = (gl >= need) & fits, (gr >= need) & fits
        cat = np.where(~fits, CAT_NONE, np.where(opl & opr, CAT_BOTH, np.where(opl | opr, CAT_ONE, CAT_BLOCKED)))
        out[f"cat_a{a:g}"] = cat.astype(np.int8)
        out[f"gap_l_a{a:g}"] = gl; out[f"gap_r_a{a:g}"] = gr
        dv = dvis[a]                                                                   # (n, NL, NH)
        out[f"dvis_max_a{a:g}"] = dv.max((1, 2))
        # the lane's sharpest curvature where the shift happens: the last min(d_vis, P.shift_zone) m before the box (the corners
        # further upstream are the car's own driving, not the box's)
        kwin = np.zeros((len(cells), len(lane_f)))
        span = np.ceil(np.minimum(dv.max(2), P.shift_zone) / P.section).astype(int)
        for d in range(int(math.ceil(P.shift_zone / P.section)) + 1):
            kk = (k_of - d) % K
            m = d <= span
            kwin = np.where(m & (np.abs(lane_k[kk]) > np.abs(kwin)), lane_k[kk], kwin)
        # where each lane / heading would be at the box's section without steering, and the shifts to clear the box
        y_lane = (ylo + P.c_m)[:, None] + lane_f[None, :] * np.maximum((yhi - ylo) - 2 * P.c_m, 0.0)[:, None]
        y_ext = np.repeat(y_lane[..., None], len(th), 2)                       # the shift starts parallel to the corridor
        de_l = np.maximum(0.0, (y_of + 0.5 * a + P.c_m)[:, None, None] - y_ext)
        de_r = np.maximum(0.0, y_ext - (y_of - 0.5 * a - P.c_m)[:, None, None])
        kap = np.repeat(kwin[..., None], len(th), 2)
        for mu in P.mus:
            vl, sl = v_limits(dv, de_l, 1.0, kap, a, mu, P)
            vr, _ = v_limits(dv, de_r, -1.0, kap, a, mu, P)
            vl = np.where(opl[:, None, None], vl, 0.0); vr = np.where(opr[:, None, None], vr, 0.0)
            vmax = np.maximum(np.maximum(vl, vr), sl)
            # approach states = the states at first sight: (lane, heading) seen from a pose where that heading is not into a wall;
            # a lane that exists but sees the box from no pose at all counts once, as blind (d_vis 0)
            valid = dv > 0
            blind = exists.any(2) & ~valid.any(2)
            valid[:, :, len(th) // 2] |= blind
            flat = np.where(valid, vmax, -1.0).reshape(len(cells), -1); vflat = valid.reshape(len(cells), -1)
            v_best = np.maximum(flat.max(1), 0.0); v_worst = np.where(vflat, flat, np.inf).min(1)
            v_worst = np.where(np.isfinite(v_worst), v_worst, 0.0)
            ib = flat.argmax(1) // len(th)
            side = np.where(lane_f[ib] > 2 / 3, 0, np.where(lane_f[ib] < 1 / 3, 2, 1))        # 0 left, 1 middle, 2 right (f from the right wall)
            so = (np.maximum(vl, vr) <= 0.0) & (sl > 0.0) & valid
            stop_only = so.reshape(len(cells), -1).sum(1) / np.maximum(vflat.sum(1), 1)
            key = f"a{a:g}_mu{mu:g}"
            placeable = (cat == CAT_ONE) | (cat == CAT_BOTH)
            out[f"v_best_{key}"] = np.where(placeable, v_best, np.nan)
            out[f"v_worst_{key}"] = np.where(placeable, v_worst, np.nan)
            out[f"sens_{key}"] = np.where(placeable, v_best - v_worst, np.nan)
            out[f"best_side_{key}"] = np.where(placeable, side, -1).astype(np.int8)
            out[f"stop_only_{key}"] = np.where(placeable, stop_only, np.nan)
        log(f"[box_difficulty] 상자 {a:g} m 끝 ({time.time() - t0:.0f} s)")
    out["seconds"] = np.array(time.time() - t0)
    return out


# ---------------------------------------------------------------------------------------------------------------- 코스·출력
def course_track(course: str):
    """(track name, display name) of a library course id; a plain track name passes through"""
    fn = os.path.join(COURSES, f"{course}.course.yaml")
    if not os.path.exists(fn):
        return course, course
    import yaml
    y = yaml.safe_load(open(fn))
    name = str(y["track"])
    if str(y.get("walls", "")) == "smooth" and "+smooth" not in name:
        name += "+smooth"
    return name, str(y.get("name", course))


def hard_spots(R: dict, size: float, mu: float, n: int = 6, sep: float = 2.0):
    """the n slowest places (lowest v_best), at least `sep` m apart: map coordinates and values"""
    key = f"a{size:g}_mu{mu:g}"
    vb = R[f"v_best_{key}"]; ok = np.isfinite(vb)
    xy = R["xy"][ok]; v = vb[ok]; vw = R[f"v_worst_{key}"][ok]; so = R[f"stop_only_{key}"][ok]
    order = np.argsort(v, kind="stable")
    picked = []
    for i in order:
        if all(np.linalg.norm(xy[i] - xy[j]) >= sep for j in picked):
            picked.append(i)
        if len(picked) >= n:
            break
    return [dict(x=float(xy[i, 0]), y=float(xy[i, 1]), v_best=float(v[i]), v_worst=float(vw[i]), stop_only=float(so[i])) for i in picked]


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
    asp = H / max(W, 1)
    fig, axs = plt.subplots(len(sizes), 4, figsize=(4 * 3.8, len(sizes) * 3.8 * min(asp, 2.4) + 0.8), squeeze=False,
                            constrained_layout=True)
    for i, a in enumerate(sizes):
        key = f"a{a:g}_mu{mu:g}"

        def img(vals):
            g = np.full(H * W, np.nan)
            g[R["cells"]] = vals
            return g.reshape(H, W)
        vmax_c = float(np.nanpercentile(R[f"v_best_{key}"], 99)) if np.isfinite(R[f"v_best_{key}"]).any() else 10.0
        panels = [
            (img(R[f"cat_a{a:g}"].astype(float)), ListedColormap(["#ffffff", "#ffffff", "#f4a261", "#2a9d8f", "#e63946"]),
             BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5, 4.5], 5), None, "통로: 주황 한쪽 열림 / 청록 양쪽 / 빨강 놓을 수 없음(막힘)"),
            (img(R[f"v_best_{key}"]), "viridis", None, (0, vmax_c), "v_best [m/s]: 가장 유리하게 와도 이보다 빠르면 못 피함"),
            (img(R[f"v_worst_{key}"]), "viridis", None, (0, vmax_c), "v_worst [m/s]: 가장 불리하게 올 때"),
            (img(R[f"sens_{key}"]), "magma", None, (0, vmax_c), "민감도 v_best - v_worst [m/s]"),
        ]
        for j, (im, cmap, norm, lim, ttl) in enumerate(panels):
            ax = axs[i][j]
            ax.imshow(base, cmap="gray", origin="lower", extent=ext, vmin=-0.3, vmax=1.0)
            kw = dict(norm=norm) if norm is not None else dict(vmin=lim[0], vmax=lim[1])
            h = ax.imshow(im, cmap=cmap, origin="lower", extent=ext, interpolation="nearest", **kw)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
            ax.set_title(f"상자 {a:g} m · {ttl}", fontsize=7)
            if j > 0:
                fig.colorbar(h, ax=ax, fraction=0.04, pad=0.01)
            if j == 1:                                     # the slowest places, numbered as in <course>_summary.md
                for q, h_ in enumerate(hard_spots(R, a, mu)):
                    ax.plot(h_["x"], h_["y"], "o", mfc="none", mec="#ff006e", ms=9, mew=1.4)
                    ax.text(h_["x"] + 0.3, h_["y"] + 0.3, str(q + 1), color="#ff006e", fontsize=7, weight="bold")
    fig.suptitle(f"{title} · mu {mu:g} · 어떤 선으로 오든: 처음 보고 피할 수 있는 최고 속도", fontsize=10)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def summary(R: dict, sizes, mus) -> list:
    rows = []
    for a in sizes:
        for mu in mus:
            key = f"a{a:g}_mu{mu:g}"
            ok = np.isfinite(R[f"v_best_{key}"])
            vb, vw = R[f"v_best_{key}"][ok], R[f"v_worst_{key}"][ok]
            rows.append(dict(size=a, mu=mu, cells=int(ok.sum()), v_best_p10=float(np.percentile(vb, 10)), v_best_med=float(np.median(vb)),
                             v_worst_med=float(np.median(vw)), sens_med=float(np.median(vb - vw)),
                             stop_only_mean=float(np.nanmean(R[f"stop_only_{key}"][ok])),
                             left=float(np.mean(R[f"best_side_{key}"][ok] == 0)), right=float(np.mean(R[f"best_side_{key}"][ok] == 2))))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("course")
    ap.add_argument("--out", default="/data/tenth/media/difficulty")
    ap.add_argument("--mus", default="1.05,1.35")
    ap.add_argument("--sizes", default="0.2,0.3,0.45")
    ap.add_argument("--cell", type=float, default=0.05)
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.join(REPO, "f1sim"))
    from f1sim import maps
    name, disp = course_track(a.course)
    track = maps.load(name)
    P = Params(mus=tuple(float(x) for x in a.mus.split(",")), sizes=tuple(float(x) for x in a.sizes.split(",")), cell=a.cell)
    print(f"[box_difficulty] {disp} ({name}), mu {P.mus}, 상자 {P.sizes}, 칸 {P.cell} m", flush=True)
    R = analyse(track, P, log=lambda m: print(m, flush=True))
    os.makedirs(a.out, exist_ok=True)
    tag = a.course
    np.savez_compressed(os.path.join(a.out, f"{tag}.npz"), **R, params=np.array(json.dumps(P.__dict__, default=list)))
    for mu in P.mus:
        figure(R, mu, P.sizes, disp, os.path.join(a.out, f"{tag}_mu{mu:g}.png"))
    rows = summary(R, P.sizes, P.mus)
    md = [f"# {disp}: 자리별 피할 수 있는 최고 속도 (칸 {len(R['cells'])}개)\n",
          "| 상자 m | mu | 놓을 수 있는 칸 | v_best 10 % / 중앙 m/s | v_worst 중앙 | 민감도 중앙 | 서기만 가능한 몫 평균 | 유리한 접근 왼쪽 / 오른쪽 % |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['size']:g} | {r['mu']:g} | {r['cells']} | {r['v_best_p10']:.2f} / {r['v_best_med']:.2f} | {r['v_worst_med']:.2f} | "
                  f"{r['sens_med']:.2f} | {r['stop_only_mean']:.2f} | {100 * r['left']:.0f} / {100 * r['right']:.0f} |")
    sz = 0.3 if 0.3 in P.sizes else P.sizes[0]
    for mu in P.mus:
        md += [f"\n가장 느린 자리 (상자 {sz:g} m, mu {mu:g}; 그림의 v_best 칸 번호, 지도 좌표 m)\n",
               "| # | x | y | v_best m/s | v_worst m/s | 서기만 가능한 몫 |", "|---|---|---|---|---|---|"]
        for q, h_ in enumerate(hard_spots(R, sz, mu)):
            md.append(f"| {q + 1} | {h_['x']:.2f} | {h_['y']:.2f} | {h_['v_best']:.2f} | {h_['v_worst']:.2f} | {h_['stop_only']:.2f} |")
    open(os.path.join(a.out, f"{tag}_summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[box_difficulty] 저장 {a.out}/{tag}.npz, 그림 {tag}_mu*.png, {float(R['seconds']):.0f} s", flush=True)


if __name__ == "__main__":
    main()
