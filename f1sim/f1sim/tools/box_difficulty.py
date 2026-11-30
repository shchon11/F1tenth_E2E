"""상자 자리별 난이도 지도 -- 어떤 선으로 오든: 정책·기준선·출발 위치 없이 지도(벽)와 차의 한계, LiDAR 시야만으로, 5 cm 격자의 모든
빈 칸에 대해 (CPU, 시뮬 없음).

    python -m f1sim.tools.box_difficulty <코스 id | 트랙 이름> [--out 폴더] [--mus 1.05,1.35] [--sizes 0.2,0.3,0.45] [--cell 0.05]

통로의 모양(벽만으로): 벽에서 0.5 m 이상 떨어진 빈 칸(폭 1 m 미만 틈 -- 점선 경계의 블록 사이 -- 은 닫힘, 보상 거리장과 같은 값) 위에서
한 바퀴 도는 흐름의 퍼텐셜 phi(라플라스 방정식, 벽으로 새지 않음, 한 바퀴에 1 오름). 흐름이 고인 곳(막다른 곳, 점선 경계 밖 바닥)은
랩이 아님. 통로가 벽을 사이에 두고 두 갈래로 갈리는 곳은 코스 지도의 바퀴가 지나는 갈래만 씀(코스 지도는 이것과 주행 방향에만 씀).
phi의 등위선 = 단면(벽과 직각), 단면 사이 거리 = 진행 거리, 0.25 m 띠마다 하나. 칸의 왼쪽·오른쪽 벽까지 거리 = 흐름의 법선을 따라
랩 밖 첫 칸까지. 자리는 지도 좌표로 가리킴.
1 통로   상자(한 변 a) 양옆 빈 폭 = 그 벽 거리 - a/2. 차 폭 + 양쪽 여유(0.31 + 2 x 0.05) 이상인 쪽이 "열림". 열린 쪽이 없으면 "놓을 수 없음(막힘)".
2 접근   몫(lane) j: 오른쪽 벽에서 0.205 + f_j (w - 0.41) 떨어진 곡선(w = 그 띠의 통로 폭, f_j = (j + 0.5) / 9) -- 차 중심이 벽에서
         0.205 m 이상인 띠를 9등분; "그 몫으로 오는 길", 거리는 그 길을 따라 잼. 자세 = 상자보다 상류 12 m 안 각 띠에서 (몫, 그 길의
         방향 + theta), theta in {-20, -10, 0, 10, 20} deg, 앞 1 m 안에 벽이 있는 방향은 뺌. LiDAR(무게중심 앞 0.126 m, 10 m, 막힌 칸에서
         멈춤, 방향 +-135 deg 안)에 상자(광선이 지난 칸에서 a/2 안)가 보이는 가장 먼 자세에서 상자 단면까지의 길 거리 = d_vis(몫, theta).
         접근 상태 = 처음 볼 때의 (몫, theta): 보이는 자세가 있는 것만 세고, 어디서도 안 보이는 몫은 "못 봄"(d_vis 0) 하나로 셈.
3 v_max  처음 볼 때 속도 v에서: 반응 0.15 s 동안 그대로, 남은 거리 l = d_vis - a/2 - 차 반길이(0.29) - 0.15 v 안에
         (가) 비켜 지나감: 그 몫이 상자 자리에서 있을 위치에서 상자 끝 + 차 반폭 + 여유까지 de를 일정 횡가속으로: a_y = 2 de v^2 / l^2.
             마찰원 |v^2 k + s a_y| <= mu g, 조향 |k + s 2 de / l^2| <= tan(24 deg) / 0.33, 길 자체 v^2 |k| <= mu g
             (k = 그 길의 상자 앞 min(d_vis, 2 m) 안 최대 곡률(0.75 m 간격 세 점) -- 비키는 곳; 더 상류의 코너는 원래 도는 몫,
             s = 옮기는 쪽).
         (나) 그 앞에 섬: 0.15 v + v^2 / (2 a_b) <= d_vis - a/2 - 0.29, a_b = min(5.1, sqrt((mu g)^2 - (v^2 k)^2)).
         v_max = 두 쪽 비켜 감과 섬 중 가장 큰 v(이분법).
4 결과   v_best = 접근 상태 중 가장 큰 v_max(가장 유리하게 와도 이보다 빠르면 처음 보고는 못 피함), v_worst = 가장 작은 것, 민감도 = 차,
         가장 유리한 접근 쪽(그 몫이 왼쪽 / 가운데 / 오른쪽 3분의 1), 서기만 가능한 몫(비켜 갈 수 없고 설 수만 있는 접근 상태의 비율),
         d_vis 최댓값.
근사: 접근 = 같은 몫을 따라오는 길(몫 사이를 가로지르는 길은 안 봄), 방향 theta는 시야에만 넣음(비킴은 길과 나란히 시작), 상자는 표적이지
가림이 아님, 차는 점(옆 여유로 폭을 넣음), 마찰원은 앞뒤 같은 mu, 저항 없음, 일정 횡가속 비킴(감속과 섞기·다시 펴기는 안 봄),
띠 0.25 m·몫 9개·방향 5개로 띄엄띄엄 봄, 날카로운 안쪽 모서리 바로 뒤 1 m쯤은 몫이 둥글게 돎."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional, Tuple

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


def progress_field(grid: Grid, cut: np.ndarray, heading: np.ndarray, clear: float = 0.5, still: float = 0.05,
                   keep: Optional[np.ndarray] = None):
    """(progress [m] (H, W), lap length [m], forward direction gx, gy (H, W)) from walls only.
    The flow's room: free cells at least `clear` from every wall, the piece that holds `cut` (gaps narrower than 2 clear -- e.g.
    between the blocks of a dotted boundary -- are shut, as in the reward's distance field). On it the potential phi of a flow
    round the lap (Laplace's equation, no flow through the walls, phi rises by 1 per lap: the cut through `cut` across `heading`
    is only where that jump is booked and moves nothing). Its level lines are the cross-sections; they meet the walls at right
    angles. Where the flow stands still (|grad phi| < `still` x its band's median: dead ends, the room behind a dotted boundary)
    is not the lap. Cells nearer than `clear` to a wall take the value of the nearest room cell straight off that wall (not one
    across a thin wall). Progress = distance between level lines (d phi / median |grad phi| over each level band). NaN off the
    lap. `keep` (H, W): limit the room to these cells (a second pass without a parallel way the course does not take)."""
    from scipy.ndimage import distance_transform_edt, label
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
    lab, _ = label(grid.free & (grid.edt >= clear) & (True if keep is None else keep))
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
    dist, (ri, ci) = distance_transform_edt(~ok, return_indices=True)
    z = np.exp(2j * np.pi * full[ri, ci])                 # held constant off the room, so its edge cells get a gradient too
    gzy, gzx = np.gradient(z, grid.cell)
    gx = np.imag(np.conj(z) * gzx) / (2 * np.pi); gy = np.imag(np.conj(z) * gzy) / (2 * np.pi)
    gx = np.where(ok, gx, np.nan); gy = np.where(ok, gy, np.nan)
    gmag = np.hypot(gx, gy)
    nb = max(200, n // 40)
    b = np.minimum((phi * nb).astype(int), nb - 1)

    def band_median(sel):
        gm = gmag[ok]
        good = sel & np.isfinite(gm) & (gm > 0)
        med = np.full(nb, np.nan)
        order = np.argsort(b[good], kind="stable")
        bs = b[good][order]; gs = gm[good][order]
        edges = np.searchsorted(bs, np.arange(nb + 1))
        for q in range(nb):
            if edges[q + 1] > edges[q]:
                med[q] = np.median(gs[edges[q]:edges[q + 1]])
        have = np.isfinite(med)
        return np.interp(np.arange(nb), np.nonzero(have)[0], med[have])
    med = band_median(np.ones(n, bool))
    moving = ~(gmag[ok] < still * med[b])                 # NaN gradients (one-cell slivers) count as moving
    med = band_median(moving)
    s_edge = np.concatenate([[0.0], np.cumsum((1.0 / nb) / med)])
    lap = np.zeros((H, W), bool)
    lap[ok] = moving
    out = np.full((H, W), np.nan)
    out[lap] = np.interp(phi[moving], np.arange(nb + 1) / nb, s_edge)
    # cells nearer than `clear` to a wall: the nearest room cell's values (if that one is on the lap)
    near = grid.free & (grid.edt < clear)
    take = near & lap[ri, ci] & (dist * grid.cell <= clear - grid.edt + 2.5 * grid.cell)
    for f in (out, gx, gy):
        f[take] = f[ri[take], ci[take]]
    inc = lap | take
    gx = np.where(inc, gx, np.nan); gy = np.where(inc, gy, np.nan)
    out = np.where(inc, out, np.nan)
    return out, float(s_edge[-1]), gx, gy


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


def sections(grid: Grid, prog: np.ndarray, L: float, gx: np.ndarray, gy: np.ndarray, sec: float, cells_idx: np.ndarray,
             loop: Optional[np.ndarray] = None) -> Sections:
    """cross-sections: lap cells binned by progress (K equal bands of about `sec`), each band's mean forward direction (the
    flow's), the cells' positions across it, its main contiguous run: where the band crosses two separate ways (a wall between
    them), the one the course's own loop `loop` runs through, else the widest"""
    X = grid.centers().reshape(-1, 2)[cells_idx]
    pv = prog.ravel()[cells_idx]
    gxv = gx.ravel()[cells_idx]; gyv = gy.ravel()[cells_idx]
    okg = np.isfinite(pv) & np.isfinite(gxv) & np.isfinite(gyv)
    K = max(4, int(round(L / sec)))
    sec = L / K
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
        if loop is not None and len(starts) > 1:
            lr, lc = grid.to_rc(loop)
            Hh, Ww = grid.free.shape
            inb = (lr >= 0) & (lr < Hh) & (lc >= 0) & (lc < Ww)
            lid = lr[inb] * Ww + lc[inb]
            on = np.isin(cells_idx[mem[o]], lid)                     # members (sorted across) the loop passes over
            votes = np.array([on[a_:b_].sum() for a_, b_ in zip(starts, ends)])
            if votes.max() > 0:
                big = int(np.argmax(votes))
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


def across(lap: np.ndarray, grid: Grid, X: np.ndarray, nrm: np.ndarray, reach: float = 6.0, chunk: int = 6000):
    """(left, right) [m]: from each point along +-nrm (the flow's left normal) to the first cell off the lap (wall, a gap of a
    dotted boundary, the floor behind it)"""
    step = 0.5 * grid.cell
    r = np.arange(step, reach + 1e-9, step)
    H, W = lap.shape
    out = []
    for sgn in (1.0, -1.0):
        d = np.empty(len(X))
        for i in range(0, len(X), chunk):
            pts = X[i:i + chunk, None, :] + sgn * r[None, :, None] * nrm[i:i + chunk, None, :]
            rr, cc = grid.to_rc(pts)
            ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
            on = np.zeros(rr.shape, bool)
            on[ok] = lap[rr[ok], cc[ok]]
            off = ~on
            first = np.where(off.any(1), off.argmax(1), len(r) - 1)
            d[i:i + chunk] = r[first] - 0.5 * step
        out.append(d)
    return out[0], out[1]


def lanes(X: np.ndarray, k_of: np.ndarray, d_r: np.ndarray, w_band: np.ndarray, K: int, P: Params, smooth: int = 2):
    """(K, n_lanes, 2) lane points: lane j keeps c_m + f_j (w - 2 c_m) from the right wall (f_j = (j + 0.5) / n_lanes, w = the
    band's corridor width), i.e. the band where the car's centre keeps c_m from the walls divided evenly; its point in band k =
    where the band's cells reach that distance from the right wall (a straight-line fit of position against distance through
    the cells near it). Also tangents, distance along each lane from band 0, lane lengths."""
    f = (np.arange(P.n_lanes) + 0.5) / P.n_lanes
    pts = np.full((K, P.n_lanes, 2), np.nan)
    order = np.argsort(k_of, kind="stable")
    bounds = np.searchsorted(k_of[order], np.arange(K + 1))
    for kk in range(K):
        mem = order[bounds[kk]:bounds[kk + 1]]
        if len(mem) == 0:
            continue
        span = max(w_band[kk] - 2 * P.c_m, 0.0)
        tol = max(span / P.n_lanes, 1.5 * P.cell)
        for j in range(P.n_lanes):
            dev = d_r[mem] - (P.c_m + f[j] * span)
            sel = np.abs(dev) <= tol
            if sel.sum() >= 4 and np.ptp(dev[sel]) > 1e-6:
                A = np.stack([np.ones(int(sel.sum())), dev[sel]], 1)
                coef, *_ = np.linalg.lstsq(A, X[mem[sel]], rcond=None)
                pts[kk, j] = coef[0]
            else:
                pts[kk, j] = X[mem[np.argmin(np.abs(dev))]]
    for j in range(P.n_lanes):                              # an empty band: from its neighbours
        for c in range(2):
            v = pts[:, j, c]; good = np.isfinite(v)
            if not good.all():
                idx = np.arange(K)
                pts[:, j, c] = np.interp(idx, idx[good], v[good], period=K)
    pts = circ_smooth(pts, smooth)
    tan = np.roll(pts, -1, 0) - np.roll(pts, 1, 0)
    tan = tan / np.maximum(np.linalg.norm(tan, axis=-1, keepdims=True), 1e-9)
    seg = np.linalg.norm(np.roll(pts, -1, 0) - pts, axis=-1)                     # (K, NL) to the next band
    s_lane = np.concatenate([np.zeros((1, P.n_lanes)), np.cumsum(seg, 0)[:-1]], 0)
    return pts, f, tan, s_lane, seg.sum(0)


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def first_sight(grid: Grid, S: Sections, P: Params, cells_xy: np.ndarray, cell_k: np.ndarray, lane_pts: np.ndarray, lane_tan,
                s_lane, L_lane, w_band, sizes):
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
        if w_band[kk] < 2 * P.c_m:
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


def dense_loop(track, step: float) -> np.ndarray:
    """the course's stored loop at `step` spacing -- used only to tell which way is the course where its free space splits into
    two separate ways (e.g. the floor behind a dotted boundary); never as a line to drive or measure from"""
    cl = np.asarray(track.centerline, np.float64)
    nxt = np.roll(cl, -1, 0)
    pts = [a + (b - a) * t for a, b in zip(cl, nxt) for t in np.arange(0.0, 1.0, step / max(np.linalg.norm(b - a), 1e-9))]
    return np.asarray(pts)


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
    loop = dense_loop(track, P.cell)
    prog, L, gx, gy = progress_field(grid, cut_xy, cut_dir)
    cells = np.nonzero(grid.free.ravel() & np.isfinite(prog.ravel()))[0]
    S = sections(grid, prog, L, gx, gy, P.section, cells, loop=loop)
    keep = np.zeros(grid.free.size, bool); keep[cells[S.main]] = True
    prog, L, gx, gy = progress_field(grid, cut_xy, cut_dir, keep=keep.reshape(grid.free.shape))
    cells = np.nonzero(grid.free.ravel() & np.isfinite(prog.ravel()))[0]
    S = sections(grid, prog, L, gx, gy, P.section, cells, loop=loop)
    log(f"[box_difficulty] 진행 거리 한 바퀴 {S.L:.2f} m, 단면 {len(S.p)}개, 빈 칸 {int(grid.free.sum())}개 중 랩 {len(cells)}개 "
        f"({time.time() - t0:.0f} s)")
    k_of = S.k_of
    X = grid.centers().reshape(-1, 2)[cells]
    edt_c = grid.edt.ravel()[cells]
    K = len(S.p)
    # across the corridor at each cell: along the flow's normal to the first cell off the lap, left and right
    g = np.stack([gx.ravel()[cells], gy.ravel()[cells]], 1)
    g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    lap = np.zeros(grid.free.size, bool); lap[cells] = True
    d_l, d_r = across(lap.reshape(grid.free.shape), grid, X, np.stack([-g[:, 1], g[:, 0]], 1))
    w = d_l + d_r
    w_band = circ_smooth(np.bincount(k_of, weights=w, minlength=K) / np.maximum(np.bincount(k_of, minlength=K), 1), 2)
    lane_pts, lane_f, lane_tan, s_lane, L_lane = lanes(X, k_of, d_r, w_band, K, P)
    # each lane's curvature (left +), from its points in consecutive sections
    a_ = np.roll(lane_pts, 3, 0); b_ = lane_pts; c_ = np.roll(lane_pts, -3, 0)          # a 0.75 m stencil
    ab = b_ - a_; bc = c_ - b_; ac = c_ - a_
    cross = ab[..., 0] * bc[..., 1] - ab[..., 1] * bc[..., 0]
    lane_k = 2.0 * cross / np.maximum(np.linalg.norm(ab, axis=-1) * np.linalg.norm(bc, axis=-1) * np.linalg.norm(ac, axis=-1), 1e-9)
    lane_k = circ_smooth(np.clip(lane_k, -P.k_max * 3, P.k_max * 3), 2)
    dvis, exists = first_sight(grid, S, P, X, k_of, lane_pts, lane_tan, s_lane, L_lane, w_band, P.sizes)
    log(f"[box_difficulty] 처음 보이는 거리 끝 ({time.time() - t0:.0f} s)")
    out = dict(cells=cells, xy=X, shape=np.array(grid.free.shape), origin=grid.origin, cell=np.array(P.cell), free=grid.free)
    th = np.radians(np.asarray(P.headings_deg))
    for a in P.sizes:
        gl = d_l - 0.5 * a; gr = d_r - 0.5 * a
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
        # each lane's distance from the right wall where the box stands, and the shifts to clear the box (the shift starts
        # parallel to the corridor, whatever the heading)
        r_lane = P.c_m + lane_f[None, :] * np.maximum(w_band[k_of] - 2 * P.c_m, 0.0)[:, None]
        r_ext = np.repeat(r_lane[..., None], len(th), 2)
        de_l = np.maximum(0.0, (d_r + 0.5 * a + P.c_m)[:, None, None] - r_ext)
        de_r = np.maximum(0.0, r_ext - (d_r - 0.5 * a - P.c_m)[:, None, None])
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
