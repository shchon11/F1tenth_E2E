"""HYU_WS obstacle perception (`src/obstacle/perception`, commit 5398fba): the C++ `detect` and `tracking` nodes the
final race configuration launched (`perception_launch.xml`, parameters `config/perception_params.yaml`), as plain
Python driven by simulator time.

Ported files
- `include/perception/frenet_utils.hpp`, `src/frenet_utils.cpp` -> `SimpleFrenetConverter`,
  `project_obb_to_frenet_bounds`
- `include/perception/geometry_quality.hpp` -> `GEOMETRY_*` (from `common`)
- `include/perception/detection_core.hpp`, `src/detection_core.cpp` -> the module-level detection functions
- `src/detect.cpp` -> `Detector` (the node shell: token-bucket rate limit, per-beam deskew, fixed wall frame,
  wall-residual anchors, odom-frame cluster centres, output message)
- `include/perception/tracking_core.hpp`, `src/tracking_core.cpp` -> `KalmanTrack` and the module-level tracking
  functions
- `src/tracking.cpp` -> `Tracker` (association, TTLs, visibility check, merge, lap-dependent hidden TTL, the 10 Hz
  viz-timer fallback, output messages)
Dropped: markers, debug topics/strings, latency topic, logging, `obs_monitor.cpp`, the parameter-change callbacks
(parameters are fixed at construction; see `params`).

API
---
    det = Detector(params=None)            # params: overrides, nested ({"detect": {...}}) or flat ("detect.rate")
    det.params                             # effective parameters (flat "detect.*" keys, C++ declare defaults + YAML)
    det.set_path(wpnts, t=None)            # /global_waypoints; returns the empty ObstacleArray the node publishes when
                                           # the geometry of an existing path changes, else None
    det.on_imu_pitch(stamp, pitch)         # IMU orientation pitch [rad] for the pitch guard (off in the race YAML)
    out = det.update(t, scan, laser_pose_start, laser_pose_end=None,
                     odom_laser_pose_start=None, odom_laser_pose_end=None, car_frenet=None)
        -> ObstacleArray (= /perception/detection/raw_obstacles, frame map, stamp = scan.stamp) or None when the node
           publishes nothing for this scan (no path yet, token bucket empty, map pose missing, pitch guard).
        t                      node clock now [s] (used for the token bucket; the C++ used the ROS clock)
        laser_pose_start/end   TF map<-laser at scan.stamp and at scan.stamp + time_increment*(n-1) (the deskew pair);
                               start=None means "transform unavailable" -> scan dropped (returns None)
        odom_laser_pose_*      TF odom<-laser at the same two stamps (odom-frame cluster centres for the tracker's
                               motion evidence); None -> odom_position_valid = False for this scan
        car_frenet             /car_state/frenet/odom (the node only stores s; it is not used by the algorithm)
    laser_pose_from_base(pose)             # base_link pose (Pose2D or Odom) -> laser pose, static TF (0.297, 0, 0.11)

    trk = Tracker(params=None)             # same conventions, "tracking.*" keys
    trk.set_path(wpnts, t=None)            # /global_waypoints; geometry change -> tracks reprojected (or cleared);
                                           # returns the (obstacles, raw) pair the node publishes when it is left
                                           # without tracks, else None
    trk.set_lap(lap)                       # /global_waypoints_profiled current_lap (= completed laps + 1);
                                           # >= 11 latches ttl_hidden_sec = 1.0 (6965e87)
    pub = trk.update(t, raw_obstacles=None, car_frenet=None, car_odom_map=None, car_odom_odomframe=None,
                     scan=None, scan_laser_pose=None)
        -> (obstacles, raw_opponents) = what the node published on /perception/obstacles and
           /perception/raw_obstacles during this call (the last pair if the timer and the detection both published),
           or None if it published nothing.
        Inputs are applied in this order, as callbacks that arrived before the detection message:
        car_frenet (/car_state/frenet/odom -> car s), car_odom_map + car_odom_odomframe (their yaw difference is the
        rotation of TF odom<-map used for the odom-frame track tangent; the latest pair given is kept),
        scan + scan_laser_pose (/scan and TF map<-laser at scan.stamp for the visibility check; the latest is kept).
        Then the 10 Hz viz timer ticks that fell due up to t are run, then the detection message (if given).
    trk.tracks                             # list of KalmanTrack (inspection)

Rates: `detect` is scan-driven (one call per scan; the token bucket caps it at detect.rate = 40 Hz with 2 scans of
burst). `tracking` publishes once per detection message (event-driven) and, from its 10 Hz timer, only when no
detection arrived for > 0.15 s (it then predicts, ages moving tracks and publishes). The timer is emulated with ticks
at t0 + k/viz_rate, t0 = time of the first update() call.

Differences from the original
1. Clock: every wall/ROS-clock read is replaced by the `t` argument; scan/detection stamps stay the message stamps.
   `publish_dt` = clamp(t - last detection stamp, 0, 0.3): call Tracker.update with t later than the scan stamp to
   reproduce the detect+transport latency the car had (otherwise statics are unaffected and moving tracks are not
   extrapolated).
2. TF: the deskew pair comes from the caller. When `laser_pose_end` is None the original would look up the end pose,
   else extrapolate from the pose one scan duration earlier, else use the start pose; here the start pose is used.
   Lookup timeouts (tf_lookup_timeout, tf_optional_lookup_timeout) cannot fail in the simulator and are not modelled;
   a missing pose argument plays the role of a failed lookup. Tracking's odom<-map rotation is taken from the latest
   car_odom_map/car_odom_odomframe pair instead of a TF lookup at the detection stamp, and its visibility transform
   from scan_laser_pose (the original's "newest transform within 50 ms" fallback is not needed).
3. IMU: `Imu` carries no orientation, so the pitch guard takes the pitch through `on_imu_pitch()`. The race YAML sets
   detect.pitch_guard false, so it is inactive by default either way.
4. Floating point: the algorithms, thresholds, comparison directions, tie rules (first minimum / first maximum,
   lowest segment index) and summation order of the decisive sums (box-fit scores, fixed-square costs, line fits)
   follow the C++. Bitwise identity with the car is still not guaranteed: libm/numpy SIMD sin/cos/atan2 can differ by
   1 ulp, the Jetson build may contract multiply-adds (FMA), the Kalman 2x2 inverse and a few means use numpy.
5. Speed-ups that keep the result: the Frenet projection over all segments uses a precomputed candidate grid (each
   cell keeps every segment within D*(centre) + 2 * half-diagonal, which provably contains every minimiser; points
   outside the grid or in crowded cells fall back to the full search); the fixed-square edge search uses sorted
   projections with exact tolerance intervals and a range-min/max table instead of the O(n^2) loops.
   The legacy 90 x 1 degree box scan is evaluated only when no line pair is found (the C++ evaluates it first but uses
   it only then).
6. Not ported (diagnostics only): markers, debug strings/logs, latency, debug ROI, the viz timer's marker publishing,
   parameter-change callbacks, `logConfirmedState` (log-only ids). The `rosbag --loop` time-reversal reset is kept.
7. The Hokuyo/TF base_link->laser offset is (0.297, 0, 0.11) on the car; `laser_pose_from_base` applies it.

Behaviour worth knowing (faithful, not a port artefact)
- `SimpleFrenetConverter` is an OPEN polyline: the allright CSV ends 0.10 m before its first point, so the closing
  gap has no segment and the track length is 42.654 m (the CSV's s_m runs to 42.655).
- Published STATIC obstacles are always HYU's nominal 0.20 m square. Its centre comes from the median fixed-square
  fit when that fit was valid, otherwise from the visible face(s) plus the missing part of 0.20 m. A box seen only
  from its front face (LINE_LIKE) is therefore published at face + 0.10 m, i.e. 0.05 m short of the centre of a
  0.30 m box. Every published obstacle (static or not) has size/extent 0.20 m.
- STATIC needs min_hits (8) matched scans to be published at all and 0.5 s of history with s/d std < 0.25 m; a
  visible static that loses its detection is dropped after ttl_static_sec (0.3 s of frames where the scan reaches
  past it); unseen statics live ttl_hidden_sec (30 s; 1 s from lap 11).

Performance (CPython 3.10, numpy 1.26, this machine, Detector.update + Tracker.update per 1081-beam scan, allright
raceline with walls ray-cast from d_left/d_right): empty track 0.6 ms median; one 0.2 m box 1.5-4 m ahead 1.9 ms
median (p90 2.4); driving at 2 m/s past three boxes 2.3 ms median, p90 4.1 ms. The slow frames are the car passing
within ~0.5 m of a box (~200 points in the cluster: the line-pair split search is O(n^2), as in the C++). One-time
cost: ~0.2-0.3 s per raceline geometry to build the Frenet candidate grid (cached per process).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields as dc_fields
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .common import (GEOMETRY_LINE_PAIR, GEOMETRY_OBSERVED, GEOMETRY_PROVISIONAL, GEOMETRY_UNCONFIRMED, FrenetOdom,
                     Obstacle, ObstacleArray, Odom, Pose2D, Scan, Wpnts, load_ros_params)

K_PI = 3.14159265358979323846
K_HALF_PI = K_PI * 0.5
LASER_OFFSET = (0.297, 0.0, 0.11)        # static TF base_link -> laser on the car

# PointLabel
LABEL_INVALID, LABEL_OUTSIDE, LABEL_WALL, LABEL_AMBIGUOUS, LABEL_CANDIDATE = 0, 1, 2, 3, 4


def _acc(a, axis=-1):
    """sequential sum along `axis` (the C++ accumulation order), returns the last partial sum"""
    a = np.asarray(a)
    if a.shape[axis] == 0:
        return np.zeros(a.shape[:axis] + a.shape[axis + 1:] if axis != -1 else a.shape[:-1])
    return np.take(np.add.accumulate(a, axis=axis), -1, axis=axis)


def _seq_sum0(a):
    """column sums of an (n, k) array in sequential row order (the C++ accumulation order). NumPy reduces a
    C-contiguous array along axis 0 row by row (pairwise summation is only used along the contiguous axis), which is
    sequential per column for k >= 2; a single column would be summed pairwise, so it is accumulated instead.
    Guarded by test_sequential_column_sums."""
    a = np.ascontiguousarray(a)
    if a.ndim == 2 and a.shape[1] >= 2:
        return a.sum(0)
    return np.add.accumulate(a, axis=0)[-1]


def laser_pose_from_base(pose, offset: Tuple[float, float] = LASER_OFFSET[:2]) -> Pose2D:
    """base_link pose (Pose2D or Odom, any frame) -> pose of the laser in that frame"""
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    return Pose2D(getattr(pose, "stamp", 0.0), pose.x + c * offset[0] - s * offset[1],
                  pose.y + s * offset[0] + c * offset[1], pose.yaw)


# ================================================================================================= frenet_utils
def python_modulo(value: float, modulus: float) -> float:
    r = math.fmod(value, modulus)
    if r < 0.0:
        r += modulus
    return r


def _python_modulo_arr(value, modulus):
    r = np.fmod(value, modulus)
    return np.where(r < 0.0, r + modulus, r)


def normalize_s(value: float, track_length: float) -> float:
    r = python_modulo(value, track_length)
    if r > track_length / 2.0:
        r -= track_length
    return r


def _normalize_s_arr(value, track_length):
    r = _python_modulo_arr(value, track_length)
    return np.where(r > track_length / 2.0, r - track_length, r)


def normalize_angle(value: float) -> float:
    return math.atan2(math.sin(value), math.cos(value))


def transform_point_2d(px: float, py: float, tx: float, ty: float, yaw: float) -> Tuple[float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return c * px - s * py + tx, s * px + c * py + ty


def rotate_vector_2d(vx: float, vy: float, yaw: float) -> Tuple[float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return c * vx - s * vy, s * vx + c * vy


_GRID_CACHE: Dict[bytes, tuple] = {}


class SimpleFrenetConverter:
    """`frenet_utils.cpp::SimpleFrenetConverter`: the waypoints as an OPEN polyline (no closing segment), s = chord
    length from waypoint 0, getFrenet = nearest segment over all segments (first one on ties), d left +."""

    GRID_CELL = 0.10          # m
    GRID_MARGIN = 3.0         # m around the waypoints' bounding box
    GRID_MAX_CAND = 24        # cells with more candidates use the full search

    def __init__(self, x_points, y_points):
        xs = np.asarray(x_points, dtype=np.float64).reshape(-1)
        ys = np.asarray(y_points, dtype=np.float64).reshape(-1)
        if xs.shape != ys.shape or xs.size < 2:
            raise ValueError("SimpleFrenetConverter needs at least two waypoints")
        self.px, self.py = xs.copy(), ys.copy()
        dx, dy = xs[1:] - xs[:-1], ys[1:] - ys[:-1]
        length = np.maximum(np.sqrt(dx * dx + dy * dy), 1e-9)
        self.seg_len = length
        self.dir_x, self.dir_y = dx / length, dy / length
        self.s_prefix = np.concatenate([[0.0], np.cumsum(length)])
        self.track_length = float(self.s_prefix[-1])
        self.nseg = int(length.size)
        self._grid = None

    # ---------------------------------------------------------------- helpers
    def trackLength(self) -> float:      # noqa: N802 (C++ name kept)
        return self.track_length

    def _seg_eval(self, qx, qy, idx):
        px, py = self.px[idx], self.py[idx]
        tx, ty = self.dir_x[idx], self.dir_y[idx]
        proj = (qx - px) * tx + (qy - py) * ty
        cl = np.minimum(np.maximum(proj, 0.0), self.seg_len[idx])
        cx, cy = px + tx * cl, py + ty * cl
        ex, ey = qx - cx, qy - cy
        return np.sqrt(ex * ex + ey * ey), cl, ex, ey

    def _brute(self, qx, qy):
        """full search for (M,) queries -> (idx, clamped, ex, ey), chunked"""
        m = qx.shape[0]
        idx = np.zeros(m, np.int64)
        cl = np.zeros(m)
        ex = np.zeros(m)
        ey = np.zeros(m)
        allseg = np.arange(self.nseg)[None, :]
        step = max(1, 200000 // max(self.nseg, 1))
        rows_all = np.arange(m)
        for a in range(0, m, step):
            b = min(m, a + step)
            dist, c, x_, y_ = self._seg_eval(qx[a:b, None], qy[a:b, None], allseg)
            j = np.argmin(dist, axis=1)
            r = rows_all[: b - a]
            idx[a:b], cl[a:b], ex[a:b], ey[a:b] = j, c[r, j], x_[r, j], y_[r, j]
        return idx, cl, ex, ey

    def _build_grid(self):
        key = self.px.tobytes() + self.py.tobytes()
        if key in _GRID_CACHE:
            self._grid = _GRID_CACHE[key]
            return
        h = self.GRID_CELL
        x0 = float(self.px.min()) - self.GRID_MARGIN
        y0 = float(self.py.min()) - self.GRID_MARGIN
        nx = int(math.ceil((float(self.px.max()) + self.GRID_MARGIN - x0) / h)) + 1
        ny = int(math.ceil((float(self.py.max()) + self.GRID_MARGIN - y0) / h)) + 1
        gx, gy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * h, y0 + (np.arange(ny) + 0.5) * h, indexing="ij")
        cx, cy = gx.ravel(), gy.ravel()
        reach = 2.0 * (h * math.sqrt(0.5)) + 1e-9       # 2 * half-diagonal
        kmax = self.GRID_MAX_CAND
        ncell = cx.size
        cand = np.zeros((ncell, kmax), np.int64)
        ok = np.zeros(ncell, bool)
        allseg = np.arange(self.nseg)[None, :]
        step = max(1, 400000 // max(self.nseg, 1))
        for a in range(0, ncell, step):
            b = min(ncell, a + step)
            dist = self._seg_eval(cx[a:b, None], cy[a:b, None], allseg)[0]
            dmin = dist.min(axis=1, keepdims=True)
            inside = dist <= dmin + reach
            cnt = inside.sum(1)
            good = cnt <= kmax
            ok[a:b] = good
            # first kmax candidate indices in ascending order, padded with the largest one
            order = np.argsort(~inside, axis=1, kind="stable")[:, :kmax]
            sel = np.where(np.arange(kmax)[None, :] < cnt[:, None], order,
                           order[np.arange(b - a), np.maximum(np.minimum(cnt, kmax) - 1, 0)][:, None])
            cand[a:b] = sel
        self._grid = (x0, y0, h, nx, ny, cand, ok)
        _GRID_CACHE[key] = self._grid

    def _project(self, qx, qy):
        """(M,) queries -> idx, clamped, ex, ey of the C++ getFrenet loop"""
        qx = np.asarray(qx, dtype=np.float64).reshape(-1)
        qy = np.asarray(qy, dtype=np.float64).reshape(-1)
        m = qx.shape[0]
        idx = np.zeros(m, np.int64)
        cl = np.zeros(m)
        ex = np.zeros(m)
        ey = np.zeros(m)
        finite = np.isfinite(qx) & np.isfinite(qy)
        if not finite.all():
            # C++: no distance compares < inf -> segment 0, clamped 0, closest = first point
            bad = ~finite
            ex[bad] = qx[bad] - self.px[0]
            ey[bad] = qy[bad] - self.py[0]
        if m * self.nseg <= 6000:
            sel = np.nonzero(finite)[0]
            if sel.size:
                idx[sel], cl[sel], ex[sel], ey[sel] = self._brute(qx[sel], qy[sel])
            return idx, cl, ex, ey
        if self._grid is None:
            self._build_grid()
        x0, y0, h, nx, ny, cand, ok = self._grid
        with np.errstate(invalid="ignore"):
            ix = np.floor((qx - x0) / h)
            iy = np.floor((qy - y0) / h)
        ingrid = finite & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        cell = np.where(ingrid, ix * ny + iy, 0).astype(np.int64)
        fast = ingrid & ok[cell]
        fs = np.nonzero(fast)[0]
        if fs.size:
            c = cand[cell[fs]]
            dist, cc, x_, y_ = self._seg_eval(qx[fs, None], qy[fs, None], c)
            j = np.argmin(dist, axis=1)
            r = np.arange(fs.size)
            idx[fs], cl[fs], ex[fs], ey[fs] = c[r, j], cc[r, j], x_[r, j], y_[r, j]
        slow = np.nonzero(finite & ~fast)[0]
        if slow.size:
            idx[slow], cl[slow], ex[slow], ey[slow] = self._brute(qx[slow], qy[slow])
        return idx, cl, ex, ey

    # ---------------------------------------------------------------- C++ API
    def get_frenet_many(self, xs, ys) -> Tuple[np.ndarray, np.ndarray]:
        idx, cl, ex, ey = self._project(xs, ys)
        tx, ty = self.dir_x[idx], self.dir_y[idx]
        d = ex * (-ty) + ey * tx
        s = _python_modulo_arr(self.s_prefix[idx] + cl, self.track_length)
        return s, d

    def get_frenet(self, x: float, y: float) -> Tuple[float, float]:
        s, d = self.get_frenet_many(np.array([x]), np.array([y]))
        return float(s[0]), float(d[0])

    def _seg_index_at_s(self, s):
        wrapped = _python_modulo_arr(np.asarray(s, dtype=np.float64), self.track_length)
        raw = np.searchsorted(self.s_prefix, wrapped, side="right") - 1
        return np.clip(raw, 0, self.nseg - 1), wrapped

    def get_cartesian_many(self, s, d):
        idx, wrapped = self._seg_index_at_s(s)
        tx, ty = self.dir_x[idx], self.dir_y[idx]
        a = wrapped - self.s_prefix[idx]
        bx, by = self.px[idx] + tx * a, self.py[idx] + ty * a
        d = np.asarray(d, dtype=np.float64)
        return bx + (-ty) * d, by + tx * d

    def get_cartesian(self, s: float, d: float) -> Tuple[float, float]:
        x, y = self.get_cartesian_many(np.array([s]), np.array([d]))
        return float(x[0]), float(y[0])

    def tangent_at_s(self, s: float) -> Tuple[float, float]:
        idx, _ = self._seg_index_at_s(np.array([s]))
        return float(self.dir_x[idx[0]]), float(self.dir_y[idx[0]])

    def matches_geometry(self, x_points, y_points) -> bool:
        xs = np.asarray(x_points, dtype=np.float64).reshape(-1)
        ys = np.asarray(y_points, dtype=np.float64).reshape(-1)
        if xs.size != self.px.size or ys.size != self.px.size:
            return False
        return bool(np.array_equal(xs, self.px) and np.array_equal(ys, self.py))


@dataclass
class FrenetBounds:
    s_start: float = 0.0
    s_end: float = 0.0
    d_right: float = 0.0
    d_left: float = 0.0


def project_obb_to_frenet_bounds(converter: SimpleFrenetConverter, center_s: float, center_d: float, theta: float,
                                 extent_1: float, extent_2: float, track_length: float) -> FrenetBounds:
    vals = (center_s, center_d, theta, extent_1, extent_2, track_length)
    if not all(math.isfinite(v) for v in vals) or extent_1 <= 0.0 or extent_2 <= 0.0 or track_length <= 0.0:
        raise ValueError("invalid OBB geometry or track length")
    cx, cy = converter.get_cartesian(center_s, center_d)
    a1x, a1y = math.cos(theta), math.sin(theta)
    a2x, a2y = -math.sin(theta), math.cos(theta)
    h1x, h1y = 0.5 * extent_1 * a1x, 0.5 * extent_1 * a1y
    h2x, h2y = 0.5 * extent_2 * a2x, 0.5 * extent_2 * a2y
    xs, ys = [], []
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            xs.append(cx + s1 * h1x + s2 * h2x)
            ys.append(cy + s1 * h1y + s2 * h2y)
    ps, pd = converter.get_frenet_many(np.array(xs), np.array(ys))
    b = FrenetBounds(math.inf, -math.inf, math.inf, -math.inf)
    for k in range(4):
        us = center_s + normalize_s(float(ps[k]) - center_s, track_length)
        b.s_start = min(b.s_start, us)
        b.s_end = max(b.s_end, us)
        b.d_right = min(b.d_right, float(pd[k]))
        b.d_left = max(b.d_left, float(pd[k]))
    return b


# ================================================================================================= detection_core
@dataclass
class DetectedObstacle:
    center_x: float = 0.0
    center_y: float = 0.0
    size: float = 0.0
    id: int = -1
    theta: float = 0.0
    extent_1: float = 0.0
    extent_2: float = 0.0
    geometry_type: int = GEOMETRY_UNCONFIRMED
    used_line_pair_theta: bool = False
    nominal_center_x: float = 0.0
    nominal_center_y: float = 0.0
    nominal_theta: float = 0.0
    nominal_fit_confidence: float = 0.0
    nominal_fit_valid: bool = False

    def copy(self) -> "DetectedObstacle":
        return DetectedObstacle(**{f.name: getattr(self, f.name) for f in dc_fields(self)})


@dataclass
class FixedSquareFit:
    center_x: float = 0.0
    center_y: float = 0.0
    theta: float = 0.0
    confidence: float = 0.0
    valid: bool = False
    edge_1_support: int = 0
    edge_2_support: int = 0
    edge_1_span: float = 0.0
    edge_2_span: float = 0.0


@dataclass
class BoundaryValues:
    raw_left: float = 0.0
    raw_right: float = 0.0
    inflated_left: float = 0.0
    inflated_right: float = 0.0


def select_valid_scan_beams(ranges, range_min: float, range_max: float) -> Tuple[np.ndarray, np.ndarray]:
    """-> (ranges as float64, scan indices) of the valid beams, in scan order"""
    r = np.asarray(ranges, dtype=np.float32).astype(np.float64)
    lower = max(float(range_min), 0.05)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(r) & (r > lower) & (r < float(range_max))
    idx = np.nonzero(ok)[0]
    return r[idx], idx


def boundary_at_s_many(s, track_length, s_values, raw_left, raw_right, inflated_left, inflated_right, interpolate):
    """vectorised `boundaryAtS`: returns (raw_left, raw_right, inflated_left, inflated_right) arrays"""
    size = s_values.shape[0]
    if size == 0 or raw_left.shape[0] != size or raw_right.shape[0] != size or inflated_left.shape[0] != size or \
            inflated_right.shape[0] != size:
        raise ValueError("boundary arrays must be non-empty and have equal sizes")
    if not (track_length > 0.0):
        raise ValueError("track length must be greater than zero")
    s = np.asarray(s, dtype=np.float64)
    wrapped = np.fmod(s, track_length)
    wrapped = np.where(wrapped < 0.0, wrapped + track_length, wrapped)
    arrays = (raw_left, raw_right, inflated_left, inflated_right)
    if not interpolate:
        index = np.searchsorted(s_values, wrapped, side="left")
        index = np.where(index == size, size - 1, np.where(index != 0, index - 1, index))
        return tuple(a[index] for a in arrays)
    upper = np.searchsorted(s_values, wrapped, side="right")
    at_begin = upper == 0
    at_end = upper == size
    right_idx = np.where(at_begin | at_end, 0, upper)
    left_idx = np.where(at_begin | at_end, size - 1, upper - 1)
    left_s = np.where(at_begin, s_values[size - 1] - track_length, s_values[left_idx])
    right_s = np.where(at_end, s_values[0] + track_length, s_values[right_idx])
    degenerate = (right_s - left_s) <= 1e-9
    query = np.where(wrapped < left_s, wrapped + track_length, wrapped)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.clip((query - left_s) / (right_s - left_s), 0.0, 1.0)
    out = []
    for a in arrays:
        first, second = a[left_idx], a[right_idx]
        out.append(np.where(degenerate, first, first + ratio * (second - first)))
    return tuple(out)


def boundary_at_s(s, track_length, s_values, raw_left, raw_right, inflated_left, inflated_right,
                  interpolate) -> BoundaryValues:
    arr = [np.asarray(a, dtype=np.float64) for a in (s_values, raw_left, raw_right, inflated_left, inflated_right)]
    if np.any(np.diff(arr[0]) < 0):
        raise ValueError("boundary s values must be sorted")
    r = boundary_at_s_many(np.array([s]), track_length, *arr, interpolate)
    return BoundaryValues(*(float(v[0]) for v in r))


class WallReference:
    """`WallReference`: the walls captured once from the first valid waypoint set, in their own Frenet frame"""

    def __init__(self, x_points, y_points, s_values, raw_left, raw_right, inflation: float):
        self.conv = SimpleFrenetConverter(x_points, y_points)
        self.s_values = np.asarray(s_values, dtype=np.float64).copy()
        self.raw_left = np.asarray(raw_left, dtype=np.float64).copy()
        self.raw_right = np.asarray(raw_right, dtype=np.float64).copy()
        n = self.conv.px.size
        if self.s_values.size != n or self.raw_left.size != n or self.raw_right.size != n:
            raise ValueError("WallReference boundary arrays must match the waypoint count")
        if np.any(np.diff(self.s_values) < 0):
            raise ValueError("boundary s values must be sorted")
        self.set_inflation(inflation)

    def set_inflation(self, inflation: float) -> None:
        self.inflation = float(inflation)
        self.inflated_left = self.raw_left - self.inflation
        self.inflated_right = self.raw_right - self.inflation

    def converter(self) -> SimpleFrenetConverter:
        return self.conv

    def track_length(self) -> float:
        return self.conv.track_length

    def boundary_at_many(self, s, interpolate: bool):
        return boundary_at_s_many(s, self.conv.track_length, self.s_values, self.raw_left, self.raw_right,
                                  self.inflated_left, self.inflated_right, interpolate)

    def boundary_at(self, s: float, interpolate: bool) -> BoundaryValues:
        r = self.boundary_at_many(np.array([s]), interpolate)
        return BoundaryValues(*(float(v[0]) for v in r))


def passes_inside_ratio(outside_count: int, sample_count: int, min_inside_ratio: float) -> bool:
    if not (0.0 <= min_inside_ratio <= 1.0):
        raise ValueError("minimum inside ratio must be between zero and one")
    if sample_count == 0 or outside_count > sample_count:
        return False
    return (sample_count - outside_count) / sample_count >= min_inside_ratio


def adaptive_breakpoint_threshold(range_, angle_increment: float, lambda_angle: float, sigma: float):
    denominator = max(math.sin(lambda_angle - angle_increment), 1e-6)
    return (np.asarray(range_) * math.sin(angle_increment) / denominator + 3.0 * sigma) / 2.0


def adaptive_breakpoint_clusters(px, py, ranges, angle_increment, lambda_angle, sigma) -> List[np.ndarray]:
    """legacy ABD over all points -> list of index arrays"""
    px, py, ranges = (np.asarray(a, dtype=np.float64) for a in (px, py, ranges))
    if px.size != ranges.size:
        raise ValueError("point/range sizes differ")
    if px.size == 0:
        return []
    dx, dy = px[1:] - px[:-1], py[1:] - py[:-1]
    dist = np.sqrt(dx * dx + dy * dy)
    brk = dist > adaptive_breakpoint_threshold(ranges[1:], angle_increment, lambda_angle, sigma)
    starts = np.concatenate([[0], np.nonzero(brk)[0] + 1])
    ends = np.concatenate([starts[1:], [px.size]])
    return [np.arange(a, b) for a, b in zip(starts, ends)]


@dataclass
class DualStageResult:
    """clusters / runs as arrays of indices into the candidate arrays"""
    clusters: List[np.ndarray] = field(default_factory=list)
    candidate_runs: List[np.ndarray] = field(default_factory=list)
    stage1_clusters: List[np.ndarray] = field(default_factory=list)
    stage2_remerge_count: int = 0


def build_candidate_runs(scan_index, candidate_run_max_index_gap: int) -> List[np.ndarray]:
    if candidate_run_max_index_gap < 1:
        raise ValueError("candidate run index gap must be at least one")
    si = np.asarray(scan_index, dtype=np.int64)
    if si.size == 0:
        return []
    gap = np.diff(si)
    if np.any(gap <= 0):
        raise ValueError("candidate scan indices must be strictly increasing")
    starts = np.concatenate([[0], np.nonzero(gap > candidate_run_max_index_gap)[0] + 1])
    ends = np.concatenate([starts[1:], [si.size]])
    return [np.arange(a, b) for a, b in zip(starts, ends)]


def _blocked(scan_labels, first: int, last_exclusive: int) -> bool:
    if first >= last_exclusive:
        return False
    seg = scan_labels[first:min(last_exclusive, scan_labels.shape[0])]
    return bool(np.any((seg == LABEL_WALL) | (seg == LABEL_OUTSIDE)))


def nearest_dual_stage_cluster(cur_index: int, cur_x: float, cur_y: float, cluster_ends, scan_labels,
                               dual_stage_merge_dist: float, dual_stage_max_index_gap: int,
                               candidates: Optional[Sequence[int]] = None) -> Optional[int]:
    """`nearestDualStageCluster`. cluster_ends: list of (scan_index, x, y) of each cluster's last point (None = empty);
    `candidates` restricts (in ascending cluster order) which clusters are checked."""
    nearest = None
    nearest_distance = math.inf
    order = range(len(cluster_ends)) if candidates is None else candidates
    for ci in order:
        end = cluster_ends[ci]
        if end is None:
            continue
        e_idx, ex, ey = end
        if cur_index <= e_idx:
            continue
        if cur_index - e_idx > dual_stage_max_index_gap:
            continue
        if _blocked(scan_labels, e_idx + 1, cur_index):
            continue
        dx, dy = cur_x - ex, cur_y - ey
        distance = math.sqrt(dx * dx + dy * dy)
        if distance < dual_stage_merge_dist and distance < nearest_distance:
            nearest_distance = distance
            nearest = ci
    return nearest


def dual_stage_clusters(px, py, ranges, scan_index, scan_labels, angle_increment: float, lambda_angle: float,
                        sigma: float, candidate_run_max_index_gap: int, dual_stage_merge_dist: float,
                        dual_stage_max_index_gap: int, point_labels=None) -> DualStageResult:
    """`dualStageClusters` on candidate arrays (map x, y, range, scan index; strictly increasing indices)"""
    px, py, ranges = (np.asarray(a, dtype=np.float64) for a in (px, py, ranges))
    si = np.asarray(scan_index, dtype=np.int64)
    scan_labels = np.asarray(scan_labels)
    if point_labels is not None:
        pl = np.asarray(point_labels)
        if np.any((pl != LABEL_CANDIDATE) & (pl != LABEL_AMBIGUOUS)):
            raise ValueError("candidate runs can only contain candidate points")
    res = DualStageResult()
    res.candidate_runs = build_candidate_runs(si, candidate_run_max_index_gap)
    n = si.size
    if n == 0:
        return res
    # stage 1: a new fragment at every run start and wherever consecutive points break the ABD threshold
    new_run = np.zeros(n, bool)
    for run in res.candidate_runs:
        new_run[run[0]] = True
    dx, dy = px[1:] - px[:-1], py[1:] - py[:-1]
    dist = np.sqrt(dx * dx + dy * dy)
    with np.errstate(invalid="ignore"):
        match = dist <= adaptive_breakpoint_threshold(ranges[1:], angle_increment, lambda_angle, sigma)
    brk = new_run.copy()
    brk[1:] |= ~match
    starts = np.nonzero(brk)[0]
    ends = np.concatenate([starts[1:], [n]])
    res.stage1_clusters = [np.arange(a, b) for a, b in zip(starts, ends)]

    # stage 2: re-merge fragments of >= 2 points onto the nearest eligible cluster end of >= 2 points
    clusters: List[List[int]] = []
    sizes: List[int] = []
    ends_info: List[Optional[tuple]] = []
    active: List[int] = []           # clusters whose end is still within dual_stage_max_index_gap
    for frag_start, frag_end in zip(starts, ends):
        first = int(frag_start)
        cur = int(si[first])
        active = [c for c in active if ends_info[c][0] >= cur - dual_stage_max_index_gap]
        remerge = None
        if frag_end - frag_start >= 2:
            remerge = nearest_dual_stage_cluster(cur, float(px[first]), float(py[first]), ends_info, scan_labels,
                                                 dual_stage_merge_dist, dual_stage_max_index_gap, active)
            if remerge is not None and sizes[remerge] < 2:
                remerge = None
        last = int(frag_end) - 1
        if remerge is not None:
            clusters[remerge].append((frag_start, frag_end))
            sizes[remerge] += int(frag_end - frag_start)
            ends_info[remerge] = (int(si[last]), float(px[last]), float(py[last]))
            res.stage2_remerge_count += 1
        else:
            clusters.append([(frag_start, frag_end)])
            sizes.append(int(frag_end - frag_start))
            ends_info.append((int(si[last]), float(px[last]), float(py[last])))
            active.append(len(clusters) - 1)
    res.clusters = [np.concatenate([np.arange(a, b) for a, b in parts]) for parts in clusters]
    return res


def adaptive_size_required_point_count(mean_range: float, min_obs_size: int, min_points_floor: int,
                                       min_size_ref_dist: float) -> int:
    required = int(round(min_obs_size * min_size_ref_dist / max(mean_range, 0.2)))   # nearbyint: half to even
    return max(min_points_floor, min(min_obs_size, required))


def _mean_seq(values) -> float:
    v = np.asarray(values, dtype=np.float64)
    return float(_acc(v)) / v.size


def adaptive_size_filter(clusters, cluster_ranges, min_obs_size, min_points_floor, min_size_ref_dist):
    """keeps the clusters (any sequence objects) whose point count reaches the adaptive requirement"""
    if len(clusters) != len(cluster_ranges):
        raise ValueError("cluster/range cluster sizes differ")
    kept = []
    for c, r in zip(clusters, cluster_ranges):
        req = adaptive_size_required_point_count(_mean_seq(r), min_obs_size, min_points_floor, min_size_ref_dist)
        if len(c) >= req:
            kept.append(c)
    return kept


def merge_adjacent_clusters(clusters, cluster_ranges, cluster_merge_dist):
    """legacy merge; clusters as lists/arrays of (x, y) points"""
    if len(clusters) != len(cluster_ranges):
        raise ValueError("cluster/range cluster sizes differ")
    merged, merged_ranges = [], []
    for c, r in zip(clusters, cluster_ranges):
        c = [tuple(p) for p in c]
        if merged:
            bx, by = merged[-1][-1]
            fx, fy = c[0]
            if math.sqrt((bx - fx) ** 2 + (by - fy) ** 2) < cluster_merge_dist:
                merged[-1].extend(c)
                merged_ranges[-1].extend(list(r))
                continue
        merged.append(list(c))
        merged_ranges.append(list(r))
    return merged, merged_ranges


def normalize_quarter_turn(angle):
    period = 0.5 * K_PI
    a = np.fmod(angle, period)
    return np.where(a < 0.0, a + period, a) if isinstance(a, np.ndarray) else (a + period if a < 0.0 else a)


@dataclass
class LineFit:
    center_x: float = 0.0
    center_y: float = 0.0
    dir_x: float = 0.0
    dir_y: float = 0.0
    angle: float = 0.0
    span: float = 0.0
    rms_residual: float = 0.0
    max_residual: float = 0.0


def fit_line(px, py) -> LineFit:
    count = float(px.size)
    cx, cy = float(_acc(px)) / count, float(_acc(py)) / count
    ccx, ccy = px - cx, py - cy
    xx, xy, yy = float(_acc(ccx * ccx)), float(_acc(ccx * ccy)), float(_acc(ccy * ccy))
    angle = 0.5 * math.atan2(2.0 * xy, xx - yy)
    dx, dy = math.cos(angle), math.sin(angle)
    proj = ccx * dx + ccy * dy
    res = np.abs(ccx * (-dy) + ccy * dx)
    return LineFit(cx, cy, dx, dy, angle, float(proj.max() - proj.min()), math.sqrt(float(_acc(res * res)) / count),
                   max(0.0, float(res.max())))


def _line_like(rms, mx, span, abs_rms, rel_rms, abs_max, rel_max):
    return (rms <= np.maximum(abs_rms, rel_rms * span)) & (mx <= np.maximum(abs_max, rel_max * span))


def line_pair_theta(px, py) -> Optional[float]:
    """`linePairTheta`, every split evaluated at once"""
    min_pts, min_span = 4, 0.07
    max_orth = 15.0 * K_PI / 180.0
    n = px.size
    if n < 2 * min_pts:
        return None
    splits = np.arange(min_pts, n - min_pts + 1)
    ns = splits.size
    j = np.arange(n)[:, None]
    m1 = j < splits[None, :]
    # (n, 2*ns): columns 0..ns-1 the first face (points before the split), ns..2ns-1 the second face. Masked-out
    # entries are 0 and lie entirely after (first face) or before (second face) the face's points, so the
    # sequential column sums equal the C++ sums over the face exactly.
    m = np.concatenate([m1, ~m1], 1)
    cnt = np.concatenate([splits, n - splits]).astype(np.float64)
    X, Y = px[:, None], py[:, None]
    with np.errstate(all="ignore"):
        cx = _seq_sum0(np.where(m, X, 0.0)) / cnt
        cy = _seq_sum0(np.where(m, Y, 0.0)) / cnt
        ccx, ccy = X - cx[None, :], Y - cy[None, :]
        xx = _seq_sum0(np.where(m, ccx * ccx, 0.0))
        xy = _seq_sum0(np.where(m, ccx * ccy, 0.0))
        yy = _seq_sum0(np.where(m, ccy * ccy, 0.0))
        ang = 0.5 * np.arctan2(2.0 * xy, xx - yy)
        dx, dy = np.cos(ang), np.sin(ang)
        pr = ccx * dx[None, :] + ccy * dy[None, :]
        rs = np.abs(ccx * (-dy)[None, :] + ccy * dx[None, :])
        pmin = np.where(m, pr, np.inf).min(0)
        pmax = np.where(m, pr, -np.inf).max(0)
        rms = np.sqrt(_seq_sum0(np.where(m, rs * rs, 0.0)) / cnt)
        mres = np.maximum(np.where(m, rs, 0.0).max(0), 0.0)
        sp = pmax - pmin
        straight = _line_like(rms, mres, sp, 0.012, 0.06, 0.025, 0.12)
        f, s_ = slice(0, ns), slice(ns, 2 * ns)
        c1x, c1y, a1, d1x, d1y = cx[f], cy[f], ang[f], dx[f], dy[f]
        mn1, mx1, sp1, rms1 = pmin[f], pmax[f], sp[f], rms[f]
        c2x, c2y, a2, d2x, d2y = cx[s_], cy[s_], ang[s_], dx[s_], dy[s_]
        mn2, mx2, sp2, rms2 = pmin[s_], pmax[s_], sp[s_], rms[s_]
        ok = ~((sp1 < min_span) | (sp2 < min_span)) & straight[f] & straight[s_]
        cr = d1x * d2y - d1y * d2x
        dcross = np.abs(cr)
        ddot = np.abs(d1x * d2x + d1y * d2y)
        orth = np.abs(0.5 * K_PI - np.arctan2(dcross, ddot))
        ok &= ~((orth > max_orth) | (dcross < 1e-6))
        cdx, cdy = c2x - c1x, c2y - c1y
        fp = (cdx * d2y - cdy * d2x) / cr
        ix, iy = c1x + fp * d1x, c1y + fp * d1y

        def outside(cx, cy, dx, dy, mn, mx):
            ip = (ix - cx) * dx + (iy - cy) * dy
            return np.where(ip < mn, mn - ip, np.where(ip > mx, ip - mx, 0.0))

        fo = outside(c1x, c1y, d1x, d1y, mn1, mx1)
        so = outside(c2x, c2y, d2x, d2y, mn2, mx2)
        tol = np.maximum(0.04, 0.20 * np.minimum(sp1, sp2))
        bx1, by1 = ix - px[splits - 1], iy - py[splits - 1]
        bx2, by2 = ix - px[splits], iy - py[splits]
        bd = np.maximum(np.sqrt(bx1 * bx1 + by1 * by1), np.sqrt(bx2 * bx2 + by2 * by2))
        ok &= ~((fo > tol) | (so > tol) | (bd > 2.0 * tol))
        cost = rms1 / sp1 + rms2 / sp2 + orth / (0.5 * K_PI) + (fo + so) / tol
        cost = np.where(ok & ~np.isnan(cost), cost, np.inf)
    if not np.any(cost < np.inf):
        return None
    b = int(np.argmin(cost))
    x = math.cos(4.0 * a1[b]) + math.cos(4.0 * a2[b])
    y = math.sin(4.0 * a1[b]) + math.sin(4.0 * a2[b])
    if math.hypot(x, y) < 1e-6:
        return None
    return float(normalize_quarter_turn(0.25 * math.atan2(y, x)))


def obstacle_at_theta(px, py, theta: float, geometry_type: int, used_line_pair_theta: bool) -> DetectedObstacle:
    c, s = math.cos(theta), math.sin(theta)
    p1 = px * c + py * s
    p2 = px * (-s) + py * c
    mn1, mx1, mn2, mx2 = float(p1.min()), float(p1.max()), float(p2.min()), float(p2.max())
    h1, h2 = (mx1 + mn1) * 0.5, (mx2 + mn2) * 0.5
    return DetectedObstacle(c * h1 + (-s) * h2, s * h1 + c * h2, max(mx1 - mn1, mx2 - mn2), -1, theta,
                            mx1 - mn1, mx2 - mn2, geometry_type, used_line_pair_theta)


_DEG = np.arange(90, dtype=np.float64)
_THETA_90 = _DEG * K_PI / 180.0
_COS_90, _SIN_90 = np.cos(_THETA_90), np.sin(_THETA_90)
# columns 0..89: axis_1 = (cos, sin), columns 90..179: axis_2 = (-sin, cos)
_AX_C = np.concatenate([_COS_90, -_SIN_90])[None, :]
_AX_S = np.concatenate([_SIN_90, _COS_90])[None, :]


def _legacy_best_degree(px, py, min_dist: float) -> int:
    """fitRotatedObstacle's 90 x 1 degree closeness-criterion scan (first maximum)"""
    p = px[:, None] * _AX_C + py[:, None] * _AX_S            # (n, 180)
    mn, mx = p.min(0), p.max(0)
    lo, hi = p - mn, mx - p
    use_lo = np.sqrt(_seq_sum0(lo * lo)) < np.sqrt(_seq_sum0(hi * hi))
    d = np.where(use_lo[None, :], lo, hi)
    score = _seq_sum0(1.0 / np.maximum(np.minimum(d[:, :90], d[:, 90:]), min_dist))
    return int(np.argmax(score))


def fit_rotated_obstacle(px, py, min_dist: float, line_like_max_aspect_ratio: float = 0.4,
                         line_like_absolute_rms_residual: float = 0.012, line_like_relative_rms_residual: float = 0.06,
                         line_like_absolute_max_residual: float = 0.025,
                         line_like_relative_max_residual: float = 0.12) -> DetectedObstacle:
    px = np.asarray(px, dtype=np.float64)
    py = np.asarray(py, dtype=np.float64)
    if px.size == 0:
        raise ValueError("cannot fit an empty point cloud")
    if not (0.0 <= line_like_max_aspect_ratio <= 1.0):
        raise ValueError("line-like aspect ratio must be between zero and one")
    if min(line_like_absolute_rms_residual, line_like_relative_rms_residual, line_like_absolute_max_residual,
           line_like_relative_max_residual) < 0.0:
        raise ValueError("line-like residual thresholds must be non-negative")
    pair = line_pair_theta(px, py)
    if pair is not None:
        return obstacle_at_theta(px, py, pair, GEOMETRY_LINE_PAIR, True)
    # (the C++ runs the legacy scan before the line pair; its result is only used here)
    legacy_theta = float(_legacy_best_degree(px, py, min_dist)) * K_PI / 180.0
    ob = obstacle_at_theta(px, py, legacy_theta, GEOMETRY_UNCONFIRMED, False)
    major, minor = max(ob.extent_1, ob.extent_2), min(ob.extent_1, ob.extent_2)
    ratio = minor / major if major > 0.0 else 1.0
    line = fit_line(px, py)
    single = bool(_line_like(line.rms_residual, line.max_residual, line.span, line_like_absolute_rms_residual,
                             line_like_relative_rms_residual, line_like_absolute_max_residual,
                             line_like_relative_max_residual))
    ob.geometry_type = GEOMETRY_PROVISIONAL if (ratio < line_like_max_aspect_ratio and single) else GEOMETRY_UNCONFIRMED
    return ob


# ------------------------------------------------------------------------------------------- fixed-square fit
_FSQ_HALF = 0.10
_BOUNDARY_TOL = 0.018
_INLIER_DIST = 0.025
_HUBER_DELTA = 0.015
_HUBER_CAP = _HUBER_DELTA * (0.06 - 0.5 * _HUBER_DELTA)
_OUTSIDE_LIM = _FSQ_HALF + 0.035
_K_DEGREE = K_PI / 180.0
_COARSE_THETAS = np.arange(0, 90, 2, dtype=np.float64) * _K_DEGREE


def _offsets(lo: float, hi: float) -> np.ndarray:
    out, o = [], lo
    while o <= hi + 1e-9:
        out.append(o)
        o += 0.25
    return np.array(out)


_SEED_OFFSETS = _offsets(-3.0, 3.0)
_FINE_OFFSETS = _offsets(-2.0, 2.0)


def _first_true(Es, C, guess, pred):
    """smallest j with monotone pred(Es[t, j], C[t, i]) per (t, i), refining `guess` exactly"""
    T, n = Es.shape
    rows = np.arange(T)[:, None]
    g = np.clip(guess, 0, n)
    for _ in range(8):
        down = (g > 0) & pred(Es[rows, np.maximum(g - 1, 0)], C)
        up = (g < n) & ~pred(Es[rows, np.minimum(g, n - 1)], C) & ~down
        if not (down.any() or up.any()):
            return g
        g = g - down + up
    # did not settle: exact count (monotone predicate -> number of leading False)
    return (~pred(Es[:, None, :], C[:, :, None])).sum(2)


def _tol_interval(Es, C, tol):
    """[lo, hi) of positions j in each sorted row Es[t] with |Es[t, j] - C[t, i]| <= tol (exact predicate)"""
    T, n = Es.shape
    span = float(np.max(Es) - np.min(Es)) if Es.size else 0.0
    off = (np.arange(T, dtype=np.float64) * (span + 10.0 * tol + 1.0))[:, None]
    flat = (Es + off).ravel()
    base = (np.arange(T) * n)[:, None]
    lo_g = np.searchsorted(flat, (C - tol + off).ravel(), side="left").reshape(C.shape) - base
    hi_g = np.searchsorted(flat, (C + tol + off).ravel(), side="right").reshape(C.shape) - base
    lo = _first_true(Es, C, lo_g, lambda e, c: (e - c) >= -tol)
    hi = _first_true(Es, C, hi_g, lambda e, c: (e - c) > tol)
    return lo, hi


def _range_minmax(As, lo, hi):
    """min and max of As[t, lo:hi] for every (t, i) (sparse table over [As; -As]); hi > lo"""
    T, n = As.shape
    K = int(n).bit_length()                     # levels 0..K-1, 2^(K-1) <= n
    B = np.full((2 * T, n + (1 << K)), np.inf)
    B[:T, :n] = As
    B[T:, :n] = -As
    levels = [B]
    for k in range(1, K):
        w = 1 << (k - 1)
        prev = levels[-1]
        levels.append(np.minimum(prev[:, :-w], prev[:, w:]))
    tab = np.stack([lv[:, :n] for lv in levels])                       # (K, 2T, n)
    lo = np.clip(lo, 0, n - 1)
    length = np.clip(hi - lo, 1, n - lo)
    lev = np.frexp(length.astype(np.float64))[1].astype(np.int64) - 1      # floor(log2(length)), exact
    second = lo + length - (1 << lev)
    rows = np.arange(2 * T)[:, None]
    lev2, lo2, se2 = np.concatenate([lev, lev]), np.concatenate([lo, lo]), np.concatenate([second, second])
    r = np.minimum(tab[lev2, rows, lo2], tab[lev2, rows, se2])
    return r[:T], -r[T:]


def _visible_boundary_batch(E, A, lidar_proj, prior, sign):
    """`visibleBoundaryEstimate` for T thetas at once -> (coordinate, support, span, valid) arrays"""
    T, n = E.shape
    rows = np.arange(T)
    order = np.argsort(E, axis=1, kind="stable")
    Es = np.take_along_axis(E, order, 1)
    As = np.take_along_axis(A, order, 1)
    lo, hi = _tol_interval(Es, E, _BOUNDARY_TOL)
    cnt = hi - lo
    amin, amax = _range_minmax(As, lo, hi)
    span = amax - amin
    expected = prior + sign * _FSQ_HALF
    quality = 10.0 * cnt + np.minimum(span, 0.20) - 0.05 * np.abs(E - expected[:, None])
    usable = ~(sign[:, None] * (lidar_proj[:, None] - E) < -0.03)
    quality = np.where(usable, quality, -np.inf)
    any_usable = usable.any(1)
    bi = np.argmax(quality, axis=1)
    blo, bcnt = lo[rows, bi], cnt[rows, bi]
    mid = bcnt // 2
    upper = Es[rows, np.minimum(blo + mid, n - 1)]
    lower = Es[rows, np.clip(blo + mid - 1, 0, n - 1)]
    med = np.where(bcnt % 2 != 0, upper, 0.5 * (lower + upper))
    support = np.where(any_usable, (np.abs(E - med[:, None]) <= _BOUNDARY_TOL).sum(1), 0)
    bspan = np.where(any_usable, span[rows, bi], 0.0)
    coord = np.where(any_usable, med, 0.0)
    valid = (support >= 2) & (bspan >= 0.018)
    return coord, support, bspan, valid


def _evaluate_fixed_square_batch(px, py, lidar, observed_center, thetas):
    th = normalize_quarter_turn(np.asarray(thetas, dtype=np.float64))
    a1x, a1y = np.cos(th), np.sin(th)
    a2x, a2y = -a1y, a1x
    # (n, T) layout: column t = theta t, so the residual sums below run over points in sequence
    P1 = px[:, None] * a1x[None, :] + py[:, None] * a1y[None, :]
    P2 = px[:, None] * a2x[None, :] + py[:, None] * a2y[None, :]
    prior1 = observed_center[0] * a1x + observed_center[1] * a1y
    prior2 = observed_center[0] * a2x + observed_center[1] * a2y
    lid1 = lidar[0] * a1x + lidar[1] * a1y
    lid2 = lidar[0] * a2x + lidar[1] * a2y
    s1 = np.where(prior1 >= lid1, -1.0, 1.0)
    s2 = np.where(prior2 >= lid2, -1.0, 1.0)
    T = th.size
    bc, _, _, bv = _visible_boundary_batch(np.ascontiguousarray(np.concatenate([P1, P2], 1).T),
                                           np.ascontiguousarray(np.concatenate([P2, P1], 1).T),
                                           np.concatenate([lid1, lid2]), np.concatenate([prior1, prior2]),
                                           np.concatenate([s1, s2]))
    b1c, b2c, b1v, b2v = bc[:T], bc[T:], bv[:T], bv[T:]
    c1 = np.where(b1v, b1c - s1 * _FSQ_HALF, prior1)
    c2 = np.where(b2v, b2c - s2 * _FSQ_HALF, prior2)
    cenx, ceny = a1x * c1 + a2x * c2, a1y * c1 + a2y * c2
    e1, e2 = c1 + s1 * _FSQ_HALF, c2 + s2 * _FSQ_HALF
    dist1 = np.hypot(np.abs(P1 - e1[None, :]), np.maximum(0.0, np.abs(P2 - c2[None, :]) - _FSQ_HALF))
    dist2 = np.hypot(np.abs(P2 - e2[None, :]), np.maximum(0.0, np.abs(P1 - c1[None, :]) - _FSQ_HALF))
    res = np.minimum(dist1, dist2)
    mag = np.abs(res)
    hub = np.minimum(np.where(mag <= _HUBER_DELTA, 0.5 * mag * mag, _HUBER_DELTA * (mag - 0.5 * _HUBER_DELTA)),
                     _HUBER_CAP)
    robust = _seq_sum0(hub)
    inl = res <= _INLIER_DIST
    nin = inl.sum(0)
    insq = _seq_sum0(np.where(inl, res * res, 0.0))
    outside = ((np.abs(P1 - c1[None, :]) > _OUTSIDE_LIM) | (np.abs(P2 - c2[None, :]) > _OUTSIDE_LIM)).sum(0)
    e1m = (dist1 <= dist2) & (dist1 <= _INLIER_DIST)
    e2m = ~e1m & (dist2 < dist1) & (dist2 <= _INLIER_DIST)
    sup1, sup2 = e1m.sum(0), e2m.sum(0)
    span1 = np.where(sup1 > 1, np.where(e1m, P2, -np.inf).max(0) - np.where(e1m, P2, np.inf).min(0), 0.0)
    span2 = np.where(sup2 > 1, np.where(e2m, P1, -np.inf).max(0) - np.where(e2m, P1, np.inf).min(0), 0.0)
    count = float(px.size)
    inlier_ratio = nin / count
    outside_ratio = outside / count
    with np.errstate(divide="ignore", invalid="ignore"):
        rms = np.where(nin > 0, np.sqrt(insq / np.maximum(nin, 1)), np.inf)
    mins, maxs = np.minimum(span1, span2), np.maximum(span1, span2)
    supp_pen = 0.0004 * (np.where(sup1 < 2, 2 - sup1, 0) + np.where(sup2 < 2, 2 - sup2, 0)).astype(np.float64)
    span_pen = 0.02 * np.maximum(0.0, 0.025 - mins) + 0.01 * np.maximum(0.0, 0.060 - maxs)
    score = robust / count + supp_pen + span_pen + 0.001 * outside_ratio
    span_q = np.minimum(1.0, mins / 0.05) * np.minimum(1.0, maxs / 0.10)
    conf = inlier_ratio * span_q * np.exp(-rms / 0.025) * np.maximum(0.0, 1.0 - outside_ratio)
    required = max(4, int(math.ceil(0.60 * count)))
    valid = (b1v & b2v & (sup1 >= 2) & (sup2 >= 2) & (mins >= 0.018) & (maxs >= 0.055) & (nin >= required) &
             (rms <= 0.022) & (outside_ratio <= 0.35) & (conf >= 0.08))
    return dict(score=score, theta=th, cx=cenx, cy=ceny, conf=conf, valid=valid, sup1=sup1, sup2=sup2,
                span1=span1, span2=span2)


def fit_fixed_square_to_visible_edges(px, py, lidar_position, observed_center,
                                      line_pair_theta_seed: Optional[float] = None) -> FixedSquareFit:
    px = np.asarray(px, dtype=np.float64)
    py = np.asarray(py, dtype=np.float64)
    out = FixedSquareFit()
    lidar = (float(lidar_position[0]), float(lidar_position[1]))
    oc = (float(observed_center[0]), float(observed_center[1]))
    if px.size < 6 or not all(math.isfinite(v) for v in lidar + oc):
        return out
    if not (np.all(np.isfinite(px)) and np.all(np.isfinite(py))):
        return out
    with np.errstate(invalid="ignore", divide="ignore"):
        if line_pair_theta_seed is not None and math.isfinite(line_pair_theta_seed):
            ev = _evaluate_fixed_square_batch(px, py, lidar, oc, line_pair_theta_seed + _SEED_OFFSETS * _K_DEGREE)
            b = int(np.argmin(ev["score"]))
        else:
            coarse = _evaluate_fixed_square_batch(px, py, lidar, oc, _COARSE_THETAS)
            bc = int(np.argmin(coarse["score"]))
            fine = _evaluate_fixed_square_batch(px, py, lidar, oc, float(coarse["theta"][bc]) +
                                                _FINE_OFFSETS * _K_DEGREE)
            bf = int(np.argmin(fine["score"]))
            ev, b = (fine, bf) if fine["score"][bf] < coarse["score"][bc] else (coarse, bc)
    return FixedSquareFit(float(ev["cx"][b]), float(ev["cy"][b]), float(ev["theta"][b]), float(ev["conf"][b]),
                          bool(ev["valid"][b]), int(ev["sup1"][b]), int(ev["sup2"][b]), float(ev["span1"][b]),
                          float(ev["span2"][b]))


def undirected_axis_angle_error(first: float, second: float) -> float:
    return abs(math.remainder(first - second, K_PI))


def wall_residual_geometry_matches(obstacle: DetectedObstacle, wall_tangent_angle: float, max_axis_error: float,
                                   max_aspect_ratio: float) -> bool:
    if max_axis_error < 0.0 or not (0.0 <= max_aspect_ratio <= 1.0):
        return False
    major, minor = max(obstacle.extent_1, obstacle.extent_2), min(obstacle.extent_1, obstacle.extent_2)
    if not (major > 0.0) or minor < 0.0:
        return False
    major_axis = obstacle.theta if obstacle.extent_1 >= obstacle.extent_2 else obstacle.theta + 0.5 * K_PI
    return minor / major <= max_aspect_ratio and \
        undirected_axis_angle_error(major_axis, wall_tangent_angle) <= max_axis_error


def wall_residual_footprint_overlaps(anchor_s, anchor_d, evidence_s, evidence_d, evidence_size, track_length,
                                     along_s_margin, max_d_difference) -> bool:
    if not (track_length > 0.0) or evidence_size < 0.0 or along_s_margin < 0.0 or max_d_difference < 0.0:
        return False
    ds = abs(normalize_s(evidence_s - anchor_s, track_length))
    return ds <= 0.5 * evidence_size + along_s_margin and abs(evidence_d - anchor_d) <= max_d_difference


# ================================================================================================= parameters
def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


DETECT_DEFAULTS = {    # detect.cpp declare_parameter defaults
    "measure": False, "from_bag": False, "detect.rate": 40.0, "detect.viz_rate": 10.0, "detect.deskew": True,
    "detect.tf_lookup_timeout": 0.05, "detect.tf_optional_lookup_timeout": 0.005, "detect.pitch_guard": True,
    "detect.max_pitch_delta_deg": 2.0, "detect.max_pitch_rate_degps": 30.0, "detect.pitch_recovery_scans": 3,
    "detect.imu_timeout": 0.05, "detect.lambda": 10.0, "detect.sigma": 0.03, "detect.min_2_points_dist": 0.05,
    "detect.provisional_aspect_ratio": 0.4, "detect.line_like_absolute_rms_residual": 0.012,
    "detect.line_like_relative_rms_residual": 0.06, "detect.line_like_absolute_max_residual": 0.025,
    "detect.line_like_relative_max_residual": 0.12, "detect.min_obs_size": 10, "detect.min_points_floor": 5,
    "detect.min_size_ref_dist": 5.0, "detect.cluster_merge_dist": 0.1, "detect.max_obs_size": 0.5,
    "detect.max_viewing_distance": 9.0, "detect.boundaries_inflation": 0.1, "detect.min_inside_ratio": 0.7,
    "detect.use_point_filter": True, "detect.use_dual_stage": True, "detect.point_outside_tolerance": 0.03,
    "detect.wall_match_tolerance": 0.06, "detect.min_protrusion_depth": 0.10, "detect.keep_ambiguous_points": True,
    "detect.candidate_run_max_index_gap": 1, "detect.dual_stage_merge_dist": 0.10,
    "detect.dual_stage_max_index_gap": 8, "detect.interpolate_boundaries": True,
    "detect.wall_residual_anchor_enabled": True, "detect.wall_residual_min_clearance": 0.12,
    "detect.wall_residual_max_clearance": 0.30, "detect.wall_residual_max_axis_error_deg": 20.0,
    "detect.wall_residual_max_wall_turn_deg": 12.0, "detect.wall_residual_turn_sample_distance": 0.60,
    "detect.wall_residual_max_aspect_ratio": 0.45, "detect.wall_residual_min_anchor_size": 0.10,
    "detect.wall_residual_min_hits": 3, "detect.wall_residual_confirmation_time": 0.05,
    "detect.wall_residual_observation_gap": 0.25, "detect.wall_residual_max_s_std": 0.15,
    "detect.wall_residual_max_d_std": 0.06, "detect.wall_residual_association_s": 0.40,
    "detect.wall_residual_association_d": 0.12, "detect.wall_residual_oversize_s_margin": 0.45,
    "detect.wall_residual_max_oversize_size": 2.50, "detect.wall_residual_hold_time": 0.45,
    "detect.wall_residual_anchor_ttl": 120.0, "detect.debug_roi_s_centers": [], "detect.debug_roi_s_half_width": 0.8,
    "map_frame": "map", "odom_frame": "odom",
}

TRACKING_DEFAULTS = {  # tracking.cpp declare_parameter defaults
    "measure": False, "tracking.rate": 40.0, "tracking.viz_rate": 10.0, "tracking.tf_optional_lookup_timeout": 0.005,
    "tracking.max_dist": 0.6, "tracking.ttl_static_sec": 0.3, "tracking.ttl_unclassified_sec": 0.3,
    "tracking.ttl_dynamic_candidate_sec": 0.5, "tracking.ttl_confirmed_opponent_sec": 4.0,
    "tracking.min_nb_meas": 5, "tracking.min_hits": 20, "tracking.anchor_confirmation_time": 0.5,
    "tracking.classification_window": 3.0, "tracking.static_confirmation_std_threshold": 0.25,
    "tracking.anchor_release_distance_threshold": 0.30, "tracking.dynamic_speed_threshold": 1.0,
    "tracking.dynamic_speed_min_count": 8, "tracking.early_motion_min_valid_speed_samples": 6,
    "tracking.early_motion_median_forward_speed_threshold": 2.2, "tracking.early_motion_forward_speed_threshold": 1.5,
    "tracking.early_motion_min_forward_speed_samples": 6, "tracking.early_motion_min_clean_forward_displacement": 0.40,
    "tracking.early_motion_min_s_std": 0.14, "tracking.track_merge_dist": 0.5, "tracking.ttl_hidden_sec": 60.0,
    "tracking.dist_infront": 8.0, "tracking.publish_static": True, "tracking.sigma_meas": 0.06,
    "tracking.sigma_accel": 3.0, "tracking.init_vel_std": 2.0, "tracking.static_vel_std": 0.05,
    "tracking.visibility_margin": 0.4, "tracking.max_viewing_distance": 9.0, "tracking.provisional_aspect_ratio": 0.4,
    "tracking.line_pair_upgrade_window": 5, "tracking.line_pair_upgrade_min_count": 3,
    "tracking.reprojection_max_position_error": 0.10, "tracking.reprojection_max_length_change_ratio": 0.20,
    "map_frame": "map", "odom_frame": "odom",
}


def _effective_params(defaults: dict, node: str, overrides: Optional[dict]) -> dict:
    p = dict(defaults)
    p.update(_flatten(load_ros_params("perception_params.yaml", node)))
    if overrides:
        p.update(_flatten(overrides))
    return p


# ================================================================================================= detect node
@dataclass
class _WallObs:
    s: float
    d: float
    clearance: float
    wall_tangent_angle: float = 0.0
    wall_turn_angle: float = 0.0
    side: int = 0


@dataclass
class _WallSample:
    s: float
    d: float
    time: float
    obstacle: DetectedObstacle
    odom_center: Optional[Tuple[float, float]]


@dataclass
class _WallAnchor:
    side: int = 0
    confirmed: bool = False
    s: float = 0.0
    d: float = 0.0
    last_direct_time: float = -1.0
    last_evidence_time: float = -1.0
    samples: List[_WallSample] = field(default_factory=list)
    obstacle: DetectedObstacle = field(default_factory=DetectedObstacle)
    odom_center: Optional[Tuple[float, float]] = None


def _median_nth(values: List[float]) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    m = len(v) // 2
    return v[m] if len(v) % 2 else 0.5 * (v[m - 1] + v[m])


class Detector:
    """`detect.cpp` (node `/detect`), scan-driven. See the module docstring for the call contract."""

    K_SCAN_RATE_BURST = 2.0
    K_MAX_OFF_TRACK_SAMPLES = 16
    K_PITCH_BASELINE_ALPHA = 0.02
    K_PITCH_RECOVERY_ALPHA = 0.05

    def __init__(self, params: Optional[dict] = None):
        p = self.params = _effective_params(DETECT_DEFAULTS, "/detect", params)
        g = lambda k: p["detect." + k]   # noqa: E731
        self.rate = float(g("rate"))
        self.deskew = bool(g("deskew"))
        if g("tf_lookup_timeout") < 0.0 or g("tf_optional_lookup_timeout") < 0.0:
            raise ValueError("detect TF timeouts must be non-negative")
        self.pitch_guard = bool(g("pitch_guard"))
        self.max_pitch_delta = float(g("max_pitch_delta_deg")) * K_PI / 180.0
        self.max_pitch_rate = float(g("max_pitch_rate_degps")) * K_PI / 180.0
        self.pitch_recovery_scans = int(g("pitch_recovery_scans"))
        self.imu_timeout = float(g("imu_timeout"))
        self.lambda_angle = float(g("lambda")) * K_PI / 180.0
        self.sigma = float(g("sigma"))
        self.min_2_points_dist = float(g("min_2_points_dist"))
        self.provisional_aspect_ratio = float(g("provisional_aspect_ratio"))
        if not (0.0 <= self.provisional_aspect_ratio <= 1.0):
            raise ValueError("detect.provisional_aspect_ratio must be between zero and one")
        self.line_like = (float(g("line_like_absolute_rms_residual")), float(g("line_like_relative_rms_residual")),
                          float(g("line_like_absolute_max_residual")), float(g("line_like_relative_max_residual")))
        if min(self.line_like) < 0.0:
            raise ValueError("detect line-like residual thresholds must be non-negative")
        self.min_obs_size = int(g("min_obs_size"))
        self.min_points_floor = int(g("min_points_floor"))
        self.min_size_ref_dist = float(g("min_size_ref_dist"))
        self.cluster_merge_dist = float(g("cluster_merge_dist"))
        self.max_obs_size = float(g("max_obs_size"))
        self.max_viewing_distance = float(g("max_viewing_distance"))
        self.boundaries_inflation = float(g("boundaries_inflation"))
        self.min_inside_ratio = float(g("min_inside_ratio"))
        self.use_point_filter = bool(g("use_point_filter"))
        self.use_dual_stage = bool(g("use_dual_stage"))
        self.point_outside_tolerance = float(g("point_outside_tolerance"))
        self.wall_match_tolerance = float(g("wall_match_tolerance"))
        self.min_protrusion_depth = float(g("min_protrusion_depth"))
        self.keep_ambiguous_points = bool(g("keep_ambiguous_points"))
        self.candidate_run_max_index_gap = int(g("candidate_run_max_index_gap"))
        if self.candidate_run_max_index_gap < 1:
            raise ValueError("detect.candidate_run_max_index_gap must be at least one")
        self.dual_stage_merge_dist = float(g("dual_stage_merge_dist"))
        self.dual_stage_max_index_gap = int(g("dual_stage_max_index_gap"))
        if self.dual_stage_max_index_gap < self.candidate_run_max_index_gap:
            raise ValueError("detect.dual_stage_max_index_gap must be at least candidate_run_max_index_gap")
        self.interpolate_boundaries = bool(g("interpolate_boundaries"))
        self.wr_enabled = bool(g("wall_residual_anchor_enabled"))
        self.wr_min_clearance = float(g("wall_residual_min_clearance"))
        self.wr_max_clearance = float(g("wall_residual_max_clearance"))
        self.wr_max_axis_error = float(g("wall_residual_max_axis_error_deg")) * K_PI / 180.0
        self.wr_max_wall_turn = float(g("wall_residual_max_wall_turn_deg")) * K_PI / 180.0
        self.wr_turn_sample_distance = float(g("wall_residual_turn_sample_distance"))
        self.wr_max_aspect_ratio = float(g("wall_residual_max_aspect_ratio"))
        self.wr_min_anchor_size = float(g("wall_residual_min_anchor_size"))
        self.wr_min_hits = int(g("wall_residual_min_hits"))
        if self.wr_min_hits < 1:
            raise ValueError("detect.wall_residual_min_hits must be at least one")
        self.wr_confirmation_time = float(g("wall_residual_confirmation_time"))
        self.wr_observation_gap = float(g("wall_residual_observation_gap"))
        self.wr_max_s_std = float(g("wall_residual_max_s_std"))
        self.wr_max_d_std = float(g("wall_residual_max_d_std"))
        self.wr_association_s = float(g("wall_residual_association_s"))
        self.wr_association_d = float(g("wall_residual_association_d"))
        self.wr_oversize_s_margin = float(g("wall_residual_oversize_s_margin"))
        self.wr_max_oversize_size = float(g("wall_residual_max_oversize_size"))
        self.wr_hold_time = float(g("wall_residual_hold_time"))
        self.wr_anchor_ttl = float(g("wall_residual_anchor_ttl"))
        if float(g("debug_roi_s_half_width")) <= 0.0:
            raise ValueError("detect.debug_roi_s_half_width must be greater than zero")
        self._validate()

        self.converter: Optional[SimpleFrenetConverter] = None
        self.track_length: Optional[float] = None
        self.wall: Optional[WallReference] = None
        self.car_s = 0.0
        self.wall_ego_s = 0.0
        self.current_stamp = 0.0
        self.current_lidar_map_position = (0.0, 0.0)
        self.current_lidar_position_valid = False
        self.current_scan_odom_valid = False
        self._odom_xy = np.zeros((0, 2))
        self._odom_valid = np.zeros(0, bool)
        self.final_cluster_scan_indices: List[np.ndarray] = []
        self.detected_obstacles: List[DetectedObstacle] = []
        self.detected_odom_centers: List[Optional[Tuple[float, float]]] = []
        self.wall_anchors: List[_WallAnchor] = []
        self.last_process_time = -1.0
        self.scan_budget = self.K_SCAN_RATE_BURST
        self.latest_pitch = 0.0
        self.filtered_pitch = 0.0
        self.pitch_rate = 0.0
        self.latest_imu_stamp: Optional[float] = None
        self.pitch_guard_rejecting = False
        self.stable_pitch_scans = 0

    def _validate(self):
        if self.point_outside_tolerance < 0.0 or self.wall_match_tolerance < 0.0:
            raise ValueError("detect point/wall tolerances must be non-negative")
        if self.min_protrusion_depth < self.wall_match_tolerance:
            raise ValueError("detect.min_protrusion_depth must be at least detect.wall_match_tolerance")
        if self.dual_stage_merge_dist <= 0.0:
            raise ValueError("detect.dual_stage_merge_dist must be greater than zero")
        if not (0.0 <= self.min_inside_ratio <= 1.0):
            raise ValueError("detect.min_inside_ratio must be between 0 and 1")
        if self.wr_min_clearance < 0.0 or self.wr_max_clearance < self.wr_min_clearance:
            raise ValueError("wall residual clearance range must be non-negative and ordered")
        if self.wr_max_axis_error < 0.0 or self.wr_max_wall_turn < 0.0:
            raise ValueError("wall residual angle limits must be non-negative")
        if self.wr_turn_sample_distance <= 0.0:
            raise ValueError("detect.wall_residual_turn_sample_distance must be greater than zero")
        if not (0.0 <= self.wr_max_aspect_ratio <= 1.0):
            raise ValueError("detect.wall_residual_max_aspect_ratio must be between zero and one")
        if self.wr_min_anchor_size <= 0.0 or self.wr_min_anchor_size > self.max_obs_size:
            raise ValueError("wall residual minimum anchor size must be positive and no larger than max_obs_size")
        if (self.wr_confirmation_time < 0.0 or self.wr_observation_gap <= 0.0 or self.wr_max_s_std < 0.0 or
                self.wr_max_d_std < 0.0 or self.wr_association_s <= 0.0 or self.wr_association_d <= 0.0 or
                self.wr_oversize_s_margin < 0.0 or self.wr_hold_time < 0.0 or self.wr_anchor_ttl <= 0.0):
            raise ValueError("wall residual timing, spread, and association limits are invalid")
        if self.wr_max_oversize_size <= self.max_obs_size:
            raise ValueError("detect.wall_residual_max_oversize_size must be greater than max_obs_size")

    # ------------------------------------------------------------------ subscriptions
    def set_path(self, wpnts: Wpnts, t: Optional[float] = None) -> Optional[ObstacleArray]:
        """pathCallback (/global_waypoints)"""
        if len(wpnts) < 2:
            return None
        xs, ys = wpnts.x_m, wpnts.y_m
        had = self.converter is not None
        published = None
        if not had or not self.converter.matches_geometry(xs, ys):
            self.converter = SimpleFrenetConverter(xs, ys)
            self.track_length = self.converter.track_length
            if had:
                self.detected_obstacles = []
                self.last_process_time = -1.0
                if t is not None:
                    self.current_stamp = float(t)
                published = self._obstacles_message()
        if self.wall is None:
            self.wall = WallReference(xs, ys, wpnts.s_m, wpnts.d_left, wpnts.d_right, self.boundaries_inflation)
        return published

    def on_car_frenet(self, car: FrenetOdom) -> None:
        self.car_s = float(car.s)

    def on_imu_pitch(self, stamp: float, pitch: float) -> None:
        """imuCallback with the orientation reduced to its pitch"""
        if self.latest_imu_stamp is None:
            self.filtered_pitch = self.latest_pitch = pitch
            self.pitch_rate = 0.0
            self.latest_imu_stamp = stamp
            return
        dt = stamp - self.latest_imu_stamp
        if dt <= 0.0:
            self.filtered_pitch = self.latest_pitch = pitch
            self.pitch_rate = 0.0
            self.latest_imu_stamp = stamp
            self.pitch_guard_rejecting = False
            self.stable_pitch_scans = 0
            return
        self.pitch_rate = normalize_angle(pitch - self.latest_pitch) / dt
        delta = normalize_angle(pitch - self.filtered_pitch)
        if abs(self.pitch_rate) <= self.max_pitch_rate:
            alpha = self.K_PITCH_BASELINE_ALPHA if abs(delta) <= self.max_pitch_delta else self.K_PITCH_RECOVERY_ALPHA
            self.filtered_pitch += alpha * delta
        self.latest_pitch = pitch
        self.latest_imu_stamp = stamp

    def _pitch_guard_rejects(self, scan_stamp: float) -> bool:
        if not self.pitch_guard or self.latest_imu_stamp is None:
            return False
        if abs(scan_stamp - self.latest_imu_stamp) > self.imu_timeout:
            self.pitch_guard_rejecting = False
            self.stable_pitch_scans = 0
            return False
        delta = normalize_angle(self.latest_pitch - self.filtered_pitch)
        if abs(delta) > self.max_pitch_delta or abs(self.pitch_rate) > self.max_pitch_rate:
            self.pitch_guard_rejecting = True
            self.stable_pitch_scans = 0
        elif self.pitch_guard_rejecting:
            self.stable_pitch_scans += 1
            if self.stable_pitch_scans >= self.pitch_recovery_scans:
                self.pitch_guard_rejecting = False
                self.stable_pitch_scans = 0
        return self.pitch_guard_rejecting

    # ------------------------------------------------------------------ laser callback
    def update(self, t: float, scan: Scan, laser_pose_start: Optional[Pose2D], laser_pose_end: Optional[Pose2D] = None,
               odom_laser_pose_start: Optional[Pose2D] = None, odom_laser_pose_end: Optional[Pose2D] = None,
               car_frenet: Optional[FrenetOdom] = None) -> Optional[ObstacleArray]:
        if car_frenet is not None:
            self.on_car_frenet(car_frenet)
        if self.converter is None or self.track_length is None or self.wall is None:
            return None
        now = float(t)
        if self.last_process_time > 0.0 and now < self.last_process_time:
            self.last_process_time = -1.0
            self.detected_obstacles = []
            self.detected_odom_centers = []
            self.wall_anchors = []
        if self.last_process_time > 0.0:
            self.scan_budget = min(self.K_SCAN_RATE_BURST,
                                   self.scan_budget + (now - self.last_process_time) * self.rate)
        else:
            self.scan_budget = self.K_SCAN_RATE_BURST
        self.last_process_time = now
        if self.scan_budget < 1.0:
            return None
        self.scan_budget -= 1.0
        self.current_stamp = float(scan.stamp)
        if self._pitch_guard_rejects(self.current_stamp):
            self.detected_obstacles = []
            self.detected_odom_centers = []
            return None
        self.current_lidar_position_valid = False
        objects, ok = self._scan_to_clusters(scan, laser_pose_start, laser_pose_end, odom_laser_pose_start,
                                             odom_laser_pose_end)
        if not ok:
            return None          # map pose for this stamp unavailable: drop the scan
        current = [self._fit_detected_obstacle(self._px[c], self._py[c]) for c in objects]
        self._check_obstacles(current)
        return self._obstacles_message()

    @staticmethod
    def _pose_pair(start: Optional[Pose2D], end: Optional[Pose2D], deskew: bool, duration: float):
        if start is None:
            return None
        if not deskew or duration <= 1e-4 or end is None:
            return start, start
        return start, end

    def _scan_to_clusters(self, scan, pose0, pose1, opose0, opose1):
        """scansToObstaclePointClouds -> (clusters as arrays of positions into the valid-beam arrays, map pose ok)"""
        self.final_cluster_scan_indices = []
        self.current_scan_odom_valid = False
        ranges = np.asarray(scan.ranges)
        total = int(ranges.shape[0])
        self._px = self._py = np.zeros(0)
        if total == 0:
            return [], True
        ti = float(scan.time_increment)
        if ti <= 0.0 and scan.scan_time > 0.0:
            ti = float(scan.scan_time) / total
        duration = ti * (total - 1)
        pair = self._pose_pair(pose0, pose1, self.deskew, duration)
        if pair is None:
            return [], False
        p0, p1 = pair
        self.current_lidar_map_position = (float(p0.x), float(p0.y))
        self.current_lidar_position_valid = True
        self.wall_ego_s = self.wall.conv.get_frenet(p0.x, p0.y)[0]
        yaw_delta = normalize_angle(p1.yaw - p0.yaw)
        opair = self._pose_pair(opose0, opose1, self.deskew, duration)
        self.current_scan_odom_valid = opair is not None

        rng, idx = select_valid_scan_beams(ranges, scan.range_min, scan.range_max)
        self._scan_labels = np.full(total, LABEL_INVALID, np.int8)
        self._scan_labels[idx] = LABEL_CANDIDATE
        self._beam_index = idx
        self._ranges = rng
        angle = scan.angle_min + idx.astype(np.float64) * scan.angle_increment
        frac = idx.astype(np.float64) * ti / duration if duration > 1e-9 else np.zeros(idx.size)
        lx, ly = rng * np.cos(angle), rng * np.sin(angle)
        yaw = p0.yaw + frac * yaw_delta
        tx = p0.x + frac * (p1.x - p0.x)
        ty = p0.y + frac * (p1.y - p0.y)
        cy_, sy_ = np.cos(yaw), np.sin(yaw)
        self._px = cy_ * lx - sy_ * ly + tx
        self._py = sy_ * lx + cy_ * ly + ty
        if self.current_scan_odom_valid:
            o0, o1 = opair
            oyaw = o0.yaw + frac * normalize_angle(o1.yaw - o0.yaw)
            otx = o0.x + frac * (o1.x - o0.x)
            oty = o0.y + frac * (o1.y - o0.y)
            co, so = np.cos(oyaw), np.sin(oyaw)
            self._ox = co * lx - so * ly + otx
            self._oy = so * lx + co * ly + oty
        if idx.size < 2:
            return [], True
        if not self.use_point_filter and not self.use_dual_stage:
            return self._legacy_pipeline(scan.angle_increment), True
        cand = self._classify_points()
        if cand.size == 0:
            return [], True
        return self._new_pipeline(cand, scan.angle_increment), True

    def _on_track_many(self, s, d):
        """laserPointOnTrack for arrays (wall-frame s, d)"""
        L = self.wall.track_length()
        ahead = _normalize_s_arr(s - self.wall_ego_s, L)
        _, _, inf_l, inf_r = self.wall.boundary_at_many(s, self.interpolate_boundaries)
        with np.errstate(invalid="ignore"):
            return ~(ahead > self.max_viewing_distance) & ~((d <= -inf_r) | (d >= inf_l))

    def _classify_points(self) -> np.ndarray:
        """classifyScanPoints -> positions (into the valid-beam arrays) of the candidate points"""
        s, d = self.wall.conv.get_frenet_many(self._px, self._py)
        self._s, self._d = s, d
        if self.use_point_filter:
            raw_l, raw_r, _, _ = self.wall.boundary_at_many(s, self.interpolate_boundaries)
            left = raw_l - d
            right = d + raw_r
            nearest = np.minimum(left, right)
            with np.errstate(invalid="ignore"):
                outside = (left < -self.point_outside_tolerance) | (right < -self.point_outside_tolerance)
                lab = np.select([outside, nearest <= self.wall_match_tolerance, nearest >= self.min_protrusion_depth],
                                [LABEL_OUTSIDE, LABEL_WALL, LABEL_CANDIDATE], LABEL_AMBIGUOUS).astype(np.int8)
        else:
            lab = np.full(s.size, LABEL_CANDIDATE, np.int8)
        self._scan_labels[self._beam_index] = lab
        keep = (lab == LABEL_CANDIDATE) | ((lab == LABEL_AMBIGUOUS) & self.keep_ambiguous_points)
        return np.nonzero(keep)[0]

    def _new_pipeline(self, cand: np.ndarray, angle_increment: float) -> List[np.ndarray]:
        if self.use_dual_stage:
            dual = dual_stage_clusters(self._px[cand], self._py[cand], self._ranges[cand], self._beam_index[cand],
                                       self._scan_labels, angle_increment, self.lambda_angle, self.sigma,
                                       self.candidate_run_max_index_gap, self.dual_stage_merge_dist,
                                       self.dual_stage_max_index_gap)
            clusters = [cand[c] for c in dual.clusters]
        else:
            bp = adaptive_breakpoint_clusters(self._px[cand], self._py[cand], self._ranges[cand], angle_increment,
                                              self.lambda_angle, self.sigma)
            clusters = self._merge_adjacent([cand[c] for c in bp])
        sized = [c for c in clusters if c.size >= adaptive_size_required_point_count(
            _mean_seq(self._ranges[c]), self.min_obs_size, self.min_points_floor, self.min_size_ref_dist)]
        if not sized:
            return []
        keep = self._inside_filter(sized)
        inside = [c for c, k in zip(sized, keep) if k]
        self.final_cluster_scan_indices = [self._beam_index[c] for c in inside]
        return inside

    def _merge_adjacent(self, clusters: List[np.ndarray]) -> List[np.ndarray]:
        merged: List[np.ndarray] = []
        for c in clusters:
            if merged:
                b, f = merged[-1][-1], c[0]
                if math.hypot(self._px[b] - self._px[f], self._py[b] - self._py[f]) < self.cluster_merge_dist:
                    merged[-1] = np.concatenate([merged[-1], c])
                    continue
            merged.append(c)
        return merged

    def _sample_positions(self, c: np.ndarray) -> np.ndarray:
        n = c.size
        stride = max(1, n // self.K_MAX_OFF_TRACK_SAMPLES)
        pos = list(range(0, n, stride))
        if (n - 1) % stride != 0:
            pos.append(n - 1)
        return c[np.array(pos, dtype=np.int64)]

    def _inside_filter(self, clusters: List[np.ndarray]) -> List[bool]:
        """evaluateInsideFilter for every cluster, one Frenet call"""
        xs, ys, counts = [], [], []
        for c in clusters:
            sp = self._sample_positions(c)
            n = float(c.size)
            xs.append(self._px[sp])
            ys.append(self._py[sp])
            xs.append(np.array([float(_acc(self._px[c])) / n]))
            ys.append(np.array([float(_acc(self._py[c])) / n]))
            counts.append(sp.size)
        s, d = self.wall.conv.get_frenet_many(np.concatenate(xs), np.concatenate(ys))
        on = self._on_track_many(s, d)
        out, off = [], 0
        for k in counts:
            outside = int(np.count_nonzero(~on[off:off + k]))
            ratio_pass = passes_inside_ratio(outside, k, self.min_inside_ratio)
            out.append(ratio_pass and bool(on[off + k]))
            off += k + 1
        return out

    def _legacy_pipeline(self, angle_increment: float) -> List[np.ndarray]:
        clusters = adaptive_breakpoint_clusters(self._px, self._py, self._ranges, angle_increment, self.lambda_angle,
                                                self.sigma)
        # off-track filter before the merge, then the merge, then the point-count filter
        xs, ys, counts = [], [], []
        for c in clusters:
            sp = self._sample_positions(c)
            xs.append(self._px[sp])
            ys.append(self._py[sp])
            counts.append(sp.size)
        s, d = self.wall.conv.get_frenet_many(np.concatenate(xs), np.concatenate(ys))
        on = self._on_track_many(s, d)
        cx = np.array([float(_acc(self._px[c])) / c.size for c in clusters])
        cy = np.array([float(_acc(self._py[c])) / c.size for c in clusters])
        cs, cd = self.wall.conv.get_frenet_many(cx, cy)
        con = self._on_track_many(cs, cd)
        on_track, off = [], 0
        for i, (c, k) in enumerate(zip(clusters, counts)):
            outside = int(np.count_nonzero(~on[off:off + k]))
            off += k
            if passes_inside_ratio(outside, k, self.min_inside_ratio) and bool(con[i]):
                on_track.append(c)
        merged = self._merge_adjacent(on_track)
        kept = [c for c in merged if c.size >= adaptive_size_required_point_count(
            _mean_seq(self._ranges[c]), self.min_obs_size, self.min_points_floor, self.min_size_ref_dist)]
        self.final_cluster_scan_indices = [self._beam_index[c] for c in kept]
        return kept

    def _fit_detected_obstacle(self, px, py) -> DetectedObstacle:
        ob = fit_rotated_obstacle(px, py, self.min_2_points_dist, self.provisional_aspect_ratio, *self.line_like)
        if ob.geometry_type == GEOMETRY_PROVISIONAL or not self.current_lidar_position_valid:
            return ob
        seed = ob.theta if ob.used_line_pair_theta else None
        fit = fit_fixed_square_to_visible_edges(px, py, self.current_lidar_map_position, (ob.center_x, ob.center_y),
                                                seed)
        ob.nominal_center_x, ob.nominal_center_y = fit.center_x, fit.center_y
        ob.nominal_theta, ob.nominal_fit_confidence, ob.nominal_fit_valid = fit.theta, fit.confidence, fit.valid
        return ob

    # ------------------------------------------------------------------ wall-residual anchors
    def _wall_residual_observation(self, ob: DetectedObstacle) -> Optional[_WallObs]:
        if not self.wr_enabled or self.wall is None:
            return None
        s, d = self.wall.conv.get_frenet(ob.center_x, ob.center_y)
        b = self.wall.boundary_at(s, self.interpolate_boundaries)
        side = 1 if d >= 0.0 else -1
        clearance = b.raw_left - d if side > 0 else d + b.raw_right
        if clearance < self.wr_min_clearance or clearance > self.wr_max_clearance:
            return None
        ss = np.array([s - self.wr_turn_sample_distance, s, s + self.wr_turn_sample_distance])
        rl, rr, _, _ = self.wall.boundary_at_many(ss, self.interpolate_boundaries)
        wx, wy = self.wall.conv.get_cartesian_many(ss, rl if side > 0 else -rr)
        (bx, cx, ax), (by, cy, ay) = wx, wy
        chord = (ax - bx, ay - by)
        first = (cx - bx, cy - by)
        second = (ax - cx, ay - cy)
        if math.hypot(*chord) <= 1e-6 or math.hypot(*first) <= 1e-6 or math.hypot(*second) <= 1e-6:
            return None
        tangent = math.atan2(chord[1], chord[0])
        turn = undirected_axis_angle_error(math.atan2(first[1], first[0]), math.atan2(second[1], second[0]))
        if turn > self.wr_max_wall_turn or not wall_residual_geometry_matches(ob, tangent, self.wr_max_axis_error,
                                                                              self.wr_max_aspect_ratio):
            return None
        return _WallObs(s, d, clearance, tangent, turn, side)

    def _nearest_anchor(self, obs: _WallObs, confirmed_only: bool) -> Optional[int]:
        best, best_distance = None, math.inf
        L = self.wall.track_length()
        for i, a in enumerate(self.wall_anchors):
            if a.side != obs.side or (confirmed_only and not a.confirmed):
                continue
            ds = abs(normalize_s(obs.s - a.s, L))
            dd = abs(obs.d - a.d)
            if ds <= self.wr_association_s and dd <= self.wr_association_d:
                dist = math.hypot(ds / self.wr_association_s, dd / self.wr_association_d)
                if dist < best_distance:
                    best, best_distance = i, dist
        return best

    def _update_anchor(self, obs: _WallObs, ob: DetectedObstacle, odom_center, time: float) -> int:
        m = self._nearest_anchor(obs, False)
        if m is None:
            self.wall_anchors.append(_WallAnchor(side=obs.side, s=obs.s, d=obs.d))
            m = len(self.wall_anchors) - 1
        a = self.wall_anchors[m]
        a.last_direct_time = time
        a.last_evidence_time = time
        if a.confirmed:
            return m
        if a.samples and time - a.samples[-1].time > self.wr_observation_gap:
            a.samples = []
        a.samples.append(_WallSample(obs.s, obs.d, time, ob, odom_center))
        if len(a.samples) > 12:
            a.samples.pop(0)
        L = self.wall.track_length()
        ref = a.samples[0].s
        s_sum = d_sum = 0.0
        for smp in a.samples:
            s_sum += ref + normalize_s(smp.s - ref, L)
            d_sum += smp.d
        count = float(len(a.samples))
        a.s, a.d = s_sum / count, d_sum / count
        sv = dv = 0.0
        for smp in a.samples:
            ds = normalize_s(smp.s - a.s, L)
            sv += ds * ds
            dv += (smp.d - a.d) * (smp.d - a.d)
        s_std, d_std = math.sqrt(sv / count), math.sqrt(dv / count)
        span = a.samples[-1].time - a.samples[0].time
        if len(a.samples) < self.wr_min_hits or span < self.wr_confirmation_time or s_std > self.wr_max_s_std or \
                d_std > self.wr_max_d_std:
            return m
        a.obstacle = a.samples[-1].obstacle.copy()
        mx, my = self.wall.conv.get_cartesian(a.s, a.d)
        a.obstacle.center_x, a.obstacle.center_y = mx, my
        a.obstacle.size = _median_nth([smp.obstacle.size for smp in a.samples])
        a.obstacle.extent_1 = _median_nth([smp.obstacle.extent_1 for smp in a.samples])
        a.obstacle.extent_2 = _median_nth([smp.obstacle.extent_2 for smp in a.samples])
        a.obstacle.id = -1
        oc = [smp.odom_center for smp in a.samples if smp.odom_center is not None]
        if oc:
            sx = sy = 0.0
            for x, y in oc:
                sx += x
                sy += y
            a.odom_center = (sx / len(oc), sy / len(oc))
        a.confirmed = True
        return m

    def _append_anchor(self, index: int) -> None:
        ob = self.wall_anchors[index].obstacle.copy()
        ob.id = -1000 - index
        self.detected_obstacles.append(ob)
        self.detected_odom_centers.append(self.wall_anchors[index].odom_center)

    def _anchor_expected_visible(self, a: _WallAnchor) -> bool:
        forward = normalize_s(a.s - self.wall_ego_s, self.wall.track_length())
        return -0.5 <= forward <= self.max_viewing_distance

    def _prune_anchors(self, time: float) -> None:
        def expired(a: _WallAnchor) -> bool:
            ttl = self.wr_anchor_ttl if a.confirmed else max(1.0, 2.0 * self.wr_observation_gap)
            return a.last_evidence_time >= 0.0 and time - a.last_evidence_time > ttl
        self.wall_anchors = [a for a in self.wall_anchors if not expired(a)]

    def _check_obstacles(self, current: List[DetectedObstacle]) -> None:
        self.detected_obstacles = []
        self.detected_odom_centers = []
        time = self.current_stamp
        if self.wr_enabled:
            self._prune_anchors(time)
        emitted = [False] * len(self.wall_anchors)
        for i, ob in enumerate(current):
            if not (ob.size <= self.max_obs_size):
                continue
            kept = ob.copy()
            kept.id = i
            self.detected_obstacles.append(kept)
            oc = self._odom_center_for_cluster(i)
            self.detected_odom_centers.append(oc)
            if not self.wr_enabled or ob.size < self.wr_min_anchor_size:
                continue
            obs = self._wall_residual_observation(ob)
            if obs is None:
                continue
            ai = self._update_anchor(obs, ob, oc, time)
            if ai >= len(emitted):
                emitted.extend([False] * (len(self.wall_anchors) - len(emitted)))
            if self.wall_anchors[ai].confirmed:
                emitted[ai] = True
        if not self.wr_enabled:
            return
        emitted.extend([False] * (len(self.wall_anchors) - len(emitted)))
        L = self.wall.track_length()
        for ob in current:
            if ob.size <= self.max_obs_size or ob.size > self.wr_max_oversize_size:
                continue
            obs = self._wall_residual_observation(ob)
            if obs is None:
                continue
            for ai, a in enumerate(self.wall_anchors):
                if not a.confirmed or a.side != obs.side or not wall_residual_footprint_overlaps(
                        a.s, a.d, obs.s, obs.d, ob.size, L, self.wr_oversize_s_margin, self.wr_association_d):
                    continue
                a.last_evidence_time = time
                if not emitted[ai]:
                    self._append_anchor(ai)
                    emitted[ai] = True
        for ai, a in enumerate(self.wall_anchors):
            if emitted[ai] or not a.confirmed or time - a.last_evidence_time > self.wr_hold_time or \
                    not self._anchor_expected_visible(a):
                continue
            self._append_anchor(ai)
            emitted[ai] = True

    def _odom_center_for_cluster(self, i: int) -> Optional[Tuple[float, float]]:
        if not self.current_scan_odom_valid or i < 0 or i >= len(self.final_cluster_scan_indices):
            return None
        beams = self.final_cluster_scan_indices[i]
        if beams.size == 0:
            return None
        pos = np.searchsorted(self._beam_index, beams)
        ob = fit_rotated_obstacle(self._ox[pos], self._oy[pos], self.min_2_points_dist, self.provisional_aspect_ratio,
                                  *self.line_like)
        if not (math.isfinite(ob.center_x) and math.isfinite(ob.center_y)):
            return None
        return ob.center_x, ob.center_y

    def _obstacles_message(self) -> ObstacleArray:
        msg = ObstacleArray(stamp=self.current_stamp)
        if not self.detected_obstacles:
            return msg
        s, d = self.converter.get_frenet_many(np.array([o.center_x for o in self.detected_obstacles]),
                                              np.array([o.center_y for o in self.detected_obstacles]))
        lx, ly = self.current_lidar_map_position
        for i, o in enumerate(self.detected_obstacles):
            si, di = float(s[i]), float(d[i])
            oc = self.detected_odom_centers[i] if i < len(self.detected_odom_centers) else \
                self._odom_center_for_cluster(o.id)
            msg.obstacles.append(Obstacle(
                id=o.id, s_start=si - o.size / 2.0, s_end=si + o.size / 2.0, d_right=di - o.size / 2.0,
                d_left=di + o.size / 2.0, is_actually_a_gap=False, s_center=si, d_center=di, size=o.size,
                is_static=True, is_visible=True, theta=o.theta, extent_1=o.extent_1, extent_2=o.extent_2,
                geometry_type=int(o.geometry_type), lidar_x=lx, lidar_y=ly,
                lidar_position_valid=self.current_lidar_position_valid, nominal_center_x=o.nominal_center_x,
                nominal_center_y=o.nominal_center_y, nominal_theta=o.nominal_theta,
                nominal_fit_confidence=o.nominal_fit_confidence, nominal_fit_valid=o.nominal_fit_valid,
                odom_x=oc[0] if oc is not None else 0.0, odom_y=oc[1] if oc is not None else 0.0,
                odom_position_valid=oc is not None))
        return msg


# ================================================================================================= tracking_core
MOTION_UNCONFIRMED, MOTION_STATIC_CANDIDATE, MOTION_STATIC, MOTION_DYNAMIC_CANDIDATE, MOTION_CONFIRMED_OPPONENT = (
    "UNCONFIRMED", "STATIC_CANDIDATE", "STATIC", "DYNAMIC_CANDIDATE", "CONFIRMED_OPPONENT")
REF_KF, REF_STATIC_ANCHOR = "KF", "STATIC_ANCHOR"
EXP_NONE, EXP_UNCLASSIFIED, EXP_STATIC, EXP_DYNAMIC_CANDIDATE, EXP_CONFIRMED_OPPONENT, EXP_HIDDEN = (
    "NONE", "UNCLASSIFIED_TTL", "STATIC_TTL", "DYNAMIC_CANDIDATE_TTL", "CONFIRMED_OPPONENT_TTL", "HIDDEN_TTL")
_EXP_PARAM = {EXP_UNCLASSIFIED: "tracking.ttl_unclassified_sec", EXP_STATIC: "tracking.ttl_static_sec",
              EXP_DYNAMIC_CANDIDATE: "tracking.ttl_dynamic_candidate_sec",
              EXP_CONFIRMED_OPPONENT: "tracking.ttl_confirmed_opponent_sec", EXP_HIDDEN: "tracking.ttl_hidden_sec",
              EXP_NONE: "none"}
MERGE_NONE, MERGE_SURVIVOR, MERGE_ABSORBED = "NONE", "SURVIVOR", "ABSORBED"

K_NOMINAL_STATIC_SIZE = 0.20
K_MIN_RELIABLE_OBB_ASPECT = 0.05
K_MIN_ODOM_DT = 1e-3
K_MAX_ODOM_DT = 0.5
K_ODOM_SPEED_WINDOW = 3
K_CANDIDATE_FORWARD_DISPLACEMENT = 1.0
K_CANDIDATE_MAX_ODOM_STEP_SPEED = 9.0
K_RECOVERY_MIN_VALID_TIME = 0.20
K_RECOVERY_MAX_FORWARD_DISPLACEMENT = 0.15
K_PLANNING_FOOTPRINT = 0.20
K_MAX_VISIBILITY_TRANSFORM_AGE = 0.05


def unmatched_track_expiration_parameter_name(expiration: str) -> str:
    return _EXP_PARAM.get(expiration, "none")


@dataclass
class TrackHistoryEntry:
    time: float = 0.0
    s: float = 0.0
    d: float = 0.0
    size: float = 0.0
    theta: float = 0.0
    extent_1: float = 0.0
    extent_2: float = 0.0
    geometry_type: int = GEOMETRY_UNCONFIRMED
    lidar_x: float = 0.0
    lidar_y: float = 0.0
    lidar_position_valid: bool = False
    nominal_center_x: float = 0.0
    nominal_center_y: float = 0.0
    nominal_theta: float = 0.0
    nominal_fit_confidence: float = 0.0
    nominal_fit_valid: bool = False

    def copy(self) -> "TrackHistoryEntry":
        return TrackHistoryEntry(*(getattr(self, f.name) for f in dc_fields(self)))


@dataclass
class OdomMotionSample:
    x: float = 0.0
    y: float = 0.0
    position_valid: bool = False
    tangent: Tuple[float, float] = (0.0, 0.0)
    tangent_valid: bool = False


@dataclass
class EarlyMotionConfig:
    min_valid_speed_samples: int = 6
    median_forward_speed_threshold: float = 2.2
    forward_speed_threshold: float = 1.5
    min_forward_speed_samples: int = 6
    min_clean_forward_displacement: float = 0.40
    min_s_std: float = 0.14


@dataclass
class TrackPublishState:
    s: float = 0.0
    d: float = 0.0
    size: float = 0.0
    vs: float = 0.0
    vd: float = 0.0
    is_static: bool = False
    theta: float = 0.0
    extent_1: float = 0.0
    extent_2: float = 0.0
    geometry_type: int = GEOMETRY_UNCONFIRMED


@dataclass
class DynamicRecoverySample:
    time: float = 0.0
    dt: float = 0.0
    forward_step: float = 0.0
    abs_speed: float = 0.0


@dataclass
class TrackAssociationMetrics:
    reference_s: float = 0.0
    reference_d: float = 0.0
    kf_distance: float = 0.0
    anchor_distance: Optional[float] = None
    selected_distance: float = 0.0
    selected_reference: str = REF_KF


@dataclass
class EffectiveObb:
    x: float = 0.0
    y: float = 0.0
    extent_1: float = 0.0
    extent_2: float = 0.0


@dataclass
class NominalStaticObb:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0
    extent_1: float = 0.20
    extent_2: float = 0.20


_ANCHOR_FIELDS = ("s", "d", "size", "geometry_s", "geometry_d", "theta", "extent_1", "extent_2", "observed_theta",
                  "observed_extent_1", "observed_extent_2", "nominal_center_x", "nominal_center_y", "nominal_theta",
                  "nominal_fit_confidence", "nominal_fit_valid", "geometry_type", "lidar_x", "lidar_y",
                  "lidar_position_valid", "geometry_degenerate", "geometry_upgraded")


def periodic_difference(value: float, reference: float, period: float) -> float:
    diff = math.fmod(value - reference, period)
    if diff >= period * 0.5:
        diff -= period
    elif diff < -period * 0.5:
        diff += period
    return diff


def normalize_periodic(value: float, period: float) -> float:
    r = math.fmod(value, period)
    return r + period if r < 0.0 else r


def median(values) -> float:
    v = sorted(values)
    if not v:
        raise ValueError("cannot calculate median of empty values")
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) * 0.5


def circular_median(values, track_length: float) -> float:
    if not values:
        raise ValueError("cannot calculate circular median of empty values")
    if track_length <= 0.0:
        raise ValueError("track length must be positive")
    ref = values[0]
    return python_modulo(median([ref + normalize_s(v - ref, track_length) for v in values]), track_length)


def geometry_type_from_message(value) -> int:
    v = int(value)
    return v if v in (GEOMETRY_PROVISIONAL, GEOMETRY_LINE_PAIR, GEOMETRY_OBSERVED) else GEOMETRY_UNCONFIRMED


def _orientation_medoid_index(thetas: List[float]) -> int:
    best, best_cost = 0, math.inf
    for c, tc in enumerate(thetas):
        cost = 0.0
        for t in thetas:
            cost += abs(periodic_difference(t, tc, K_HALF_PI))
        if cost < best_cost:
            best, best_cost = c, cost
    return best


def aggregate_obb_history(history: List[TrackHistoryEntry], prefer_reliable_samples: bool = True):
    """-> (theta, extent_1, extent_2, valid_count, used_count, used_degenerate_fallback)"""
    valid, reliable = [], []
    for it in history:
        smp = (it.theta, it.extent_1, it.extent_2)
        if not (math.isfinite(smp[0]) and math.isfinite(smp[1]) and math.isfinite(smp[2]) and smp[1] > 0.0 and
                smp[2] > 0.0):
            continue
        valid.append(smp)
        if min(smp[1], smp[2]) / max(smp[1], smp[2]) >= K_MIN_RELIABLE_OBB_ASPECT:
            reliable.append(smp)
    if not valid:
        raise ValueError("cannot aggregate history without a valid OBB")
    degenerate = prefer_reliable_samples and not reliable
    samples = valid if (not prefer_reliable_samples or degenerate) else reliable
    ref = samples[_orientation_medoid_index([s[0] for s in samples])][0]
    th, e1, e2 = [], [], []
    for t, a, b in samples:
        direct = periodic_difference(t, ref, K_PI)
        swapped = periodic_difference(t + K_HALF_PI, ref, K_PI)
        swap = abs(swapped) < abs(direct)
        th.append(ref + (swapped if swap else direct))
        e1.append(b if swap else a)
        e2.append(a if swap else b)
    return normalize_periodic(median(th), K_PI), median(e1), median(e2), len(valid), len(samples), degenerate


def provisional_planning_obb(output_x, output_y, direction_center_x, direction_center_y, theta, extent_1, extent_2,
                             lidar_x, lidar_y, lidar_position_valid) -> EffectiveObb:
    r = EffectiveObb(output_x, output_y, extent_1, extent_2)
    major, minor = max(extent_1, extent_2), min(extent_1, extent_2)
    if not (math.isfinite(major) and math.isfinite(minor)) or major <= 0.0 or minor < 0.0:
        return r
    first_short = extent_1 <= extent_2
    sa = theta + (0.0 if first_short else K_HALF_PI)
    hx, hy = math.cos(sa), math.sin(sa)
    if lidar_position_valid:
        if hx * (direction_center_x - lidar_x) + hy * (direction_center_y - lidar_y) < 0.0:
            hx, hy = -hx, -hy
        shift = (major - minor) * 0.5
        r.x += hx * shift
        r.y += hy * shift
    if first_short:
        r.extent_1 = major
    else:
        r.extent_2 = major
    return r


def nominal_static_planning_obb(observed_x, observed_y, observed_theta, observed_extent_1, observed_extent_2,
                                observed_geometry_type, lidar_x, lidar_y, lidar_position_valid) -> NominalStaticObb:
    r = NominalStaticObb(observed_x, observed_y, 0.0, K_NOMINAL_STATIC_SIZE, K_NOMINAL_STATIC_SIZE)
    if not math.isfinite(observed_theta) or not math.isfinite(observed_extent_1) or observed_extent_1 < 0.0 or \
            not math.isfinite(observed_extent_2) or observed_extent_2 < 0.0:
        r.theta = normalize_periodic(observed_theta, K_HALF_PI) if math.isfinite(observed_theta) else 0.0
        return r

    def hidden(axis_theta):
        dx, dy = math.cos(axis_theta), math.sin(axis_theta)
        if lidar_position_valid and dx * (observed_x - lidar_x) + dy * (observed_y - lidar_y) < 0.0:
            dx, dy = -dx, -dy
        return dx, dy

    if observed_geometry_type == GEOMETRY_PROVISIONAL:
        first_long = observed_extent_1 >= observed_extent_2
        long_t = observed_theta + (0.0 if first_long else K_HALF_PI)
        short_t = long_t + K_HALF_PI
        r.theta = normalize_periodic(long_t, K_HALF_PI)
        if lidar_position_valid:
            shift = max(0.0, K_NOMINAL_STATIC_SIZE - min(observed_extent_1, observed_extent_2)) * 0.5
            hx, hy = hidden(short_t)
            r.x, r.y = observed_x + hx * shift, observed_y + hy * shift
        return r
    r.theta = normalize_periodic(observed_theta, K_HALF_PI)
    if lidar_position_valid:
        h1 = hidden(observed_theta)
        k1 = max(0.0, K_NOMINAL_STATIC_SIZE - observed_extent_1) * 0.5
        h2 = hidden(observed_theta + K_HALF_PI)
        k2 = max(0.0, K_NOMINAL_STATIC_SIZE - observed_extent_2) * 0.5
        r.x = observed_x + h1[0] * k1 + h2[0] * k2
        r.y = observed_y + h1[1] * k1 + h2[1] * k2
    return r


def _entry_from_measurement(m: Obstacle, t: float) -> TrackHistoryEntry:
    return TrackHistoryEntry(t, m.s_center, m.d_center, m.size, m.theta, m.extent_1, m.extent_2,
                             geometry_type_from_message(m.geometry_type), m.lidar_x, m.lidar_y, m.lidar_position_valid,
                             m.nominal_center_x, m.nominal_center_y, m.nominal_theta, m.nominal_fit_confidence,
                             m.nominal_fit_valid)


class KalmanTrack:
    """`tracking_core.cpp::KalmanTrack`: Frenet CV Kalman filter [s, vs, d, vd] + motion classification"""

    def __init__(self, track_id: int, measurement: Obstacle, t_sec: float, lap: int, sigma_meas: float,
                 init_vel_std: float, provisional_aspect_ratio: float = 0.4, line_pair_upgrade_window: int = 5,
                 line_pair_upgrade_min_count: int = 3):
        self.id = int(track_id)
        self.x = np.array([measurement.s_center, 0.0, measurement.d_center, 0.0], dtype=np.float64)
        self.covariance = np.diag([sigma_meas * sigma_meas, init_vel_std * init_vel_std,
                                   sigma_meas * sigma_meas, init_vel_std * init_vel_std]).astype(np.float64)
        self.mean = np.array([measurement.s_center, measurement.d_center], dtype=np.float64)
        self.size = measurement.size
        self.theta = measurement.theta
        self.extent_1 = measurement.extent_1
        self.extent_2 = measurement.extent_2
        self.geometry_type = geometry_type_from_message(measurement.geometry_type)
        self.lidar_x = measurement.lidar_x
        self.lidar_y = measurement.lidar_y
        self.lidar_position_valid = measurement.lidar_position_valid
        self.time_since_match = 0.0
        self.time_unseen = 0.0
        self.motion_vs_odom = 0.0
        self.motion_speed_valid = False
        self.last_odom_x = 0.0
        self.last_odom_y = 0.0
        self.last_odom_time = 0.0
        self.last_odom_valid = False
        self.odom_speed_window: List[float] = []
        self.warmup_forward_speeds: List[float] = []
        self.warmup_clean_forward_displacement = 0.0
        self.odom_step_length = 0.0
        self.odom_step_speed = 0.0
        self.odom_forward_step = 0.0
        self.last_odom_tangent = (0.0, 0.0)
        self.last_odom_tangent_valid = False
        self.dynamic_speed_exceed_count = 0
        self.candidate_proof_baseline_valid = False
        self.candidate_forward_displacement = 0.0
        self.candidate_max_odom_step_speed = 0.0
        self.recovery_window: List[DynamicRecoverySample] = []
        self.recovery_elapsed_valid_time = 0.0
        self.recovery_signed_forward_displacement = 0.0
        self.recovery_median_abs_speed = 0.0
        self.hits = 1
        self.current_lap = int(lap)
        self.is_visible = True
        self.is_in_front = True
        self.motion_state = MOTION_UNCONFIRMED
        self.static_flag: Optional[bool] = None
        self.dynamic_latched = False
        self.rollback_static_anchor: Optional[dict] = None
        self.confirmed_log_id: Optional[int] = None
        self.last_logged_motion_state: Optional[str] = None
        self.classification_reason = "UNCLASSIFIED"
        self.motion_std_valid = False
        self.motion_s_std = 0.0
        self.motion_d_std = 0.0
        self.static_anchor_valid = False
        self.static_anchor_s = 0.0
        self.static_anchor_d = 0.0
        self.static_anchor_size = 0.0
        self.static_anchor_geometry_s = 0.0
        self.static_anchor_geometry_d = 0.0
        self.static_anchor_theta = 0.0
        self.static_anchor_extent_1 = 0.0
        self.static_anchor_extent_2 = 0.0
        self.static_anchor_observed_theta = 0.0
        self.static_anchor_observed_extent_1 = 0.0
        self.static_anchor_observed_extent_2 = 0.0
        self.static_anchor_nominal_center_x = 0.0
        self.static_anchor_nominal_center_y = 0.0
        self.static_anchor_nominal_theta = 0.0
        self.static_anchor_nominal_fit_confidence = 0.0
        self.static_anchor_nominal_fit_valid = False
        self.static_anchor_geometry_type = GEOMETRY_UNCONFIRMED
        self.static_anchor_lidar_x = 0.0
        self.static_anchor_lidar_y = 0.0
        self.static_anchor_lidar_position_valid = False
        self.line_pair_upgrade_history: List[TrackHistoryEntry] = []
        self.static_anchor_geometry_degenerate = False
        self.static_anchor_geometry_upgraded = False
        self.static_anchor_geometry_qualifying_run: List[TrackHistoryEntry] = []
        self.provisional_aspect_ratio = 0.4
        self.line_pair_upgrade_window = 5
        self.line_pair_upgrade_min_count = 3
        self.set_geometry_quality_config(provisional_aspect_ratio, line_pair_upgrade_window,
                                         line_pair_upgrade_min_count)
        self.history: List[TrackHistoryEntry] = [_entry_from_measurement(measurement, t_sec)]

    # --------------------------------------------------------------- config / KF
    def set_geometry_quality_config(self, provisional_aspect_ratio, line_pair_upgrade_window,
                                    line_pair_upgrade_min_count) -> None:
        if not (0.0 <= provisional_aspect_ratio <= 1.0):
            raise ValueError("provisional aspect ratio must be between zero and one")
        if line_pair_upgrade_window == 0 or line_pair_upgrade_min_count == 0 or \
                line_pair_upgrade_min_count > line_pair_upgrade_window:
            raise ValueError("invalid line-pair upgrade window/count")
        self.provisional_aspect_ratio = float(provisional_aspect_ratio)
        self.line_pair_upgrade_window = int(line_pair_upgrade_window)
        self.line_pair_upgrade_min_count = int(line_pair_upgrade_min_count)
        while len(self.line_pair_upgrade_history) > self.line_pair_upgrade_window:
            self.line_pair_upgrade_history.pop(0)

    def predict(self, dt: float, sigma_accel: float) -> None:
        F = np.array([[1.0, dt, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, dt], [0.0, 0.0, 0.0, 1.0]])
        av = sigma_accel * sigma_accel
        q11, q12, q22 = 0.25 * dt ** 4 * av, 0.50 * dt ** 3 * av, dt * dt * av
        Q = np.array([[q11, q12, 0.0, 0.0], [q12, q22, 0.0, 0.0], [0.0, 0.0, q11, q12], [0.0, 0.0, q12, q22]])
        self.x = F @ self.x
        self.covariance = F @ self.covariance @ F.T + Q

    def is_confirmed_opponent(self) -> bool:
        return self.dynamic_latched

    def effective_motion_state(self) -> str:
        if self.dynamic_latched:
            return MOTION_CONFIRMED_OPPONENT
        if self.static_flag is False:
            return MOTION_DYNAMIC_CANDIDATE
        if self.static_flag is True:
            return MOTION_STATIC
        return self.motion_state

    def lock_static_velocity(self, static_vel_std: float) -> None:
        self.x[1] = 0.0
        self.x[3] = 0.0
        P = self.covariance
        P[1, :] = 0.0
        P[:, 1] = 0.0
        P[3, :] = 0.0
        P[:, 3] = 0.0
        P[1, 1] = P[3, 3] = static_vel_std * static_vel_std

    # --------------------------------------------------------------- odom motion evidence
    def reset_odom_motion(self) -> None:
        self.motion_vs_odom = 0.0
        self.motion_speed_valid = False
        self.last_odom_valid = False
        self.odom_step_length = self.odom_step_speed = self.odom_forward_step = 0.0
        self.last_odom_tangent_valid = False
        self.odom_speed_window = []

    def reset_dynamic_motion_evidence(self) -> None:
        self.reset_odom_motion()
        self.dynamic_speed_exceed_count = 0
        self.warmup_forward_speeds = []
        self.warmup_clean_forward_displacement = 0.0
        self._clear_dynamic_candidate_proof()

    def break_recovery_run(self) -> None:
        self.recovery_window = []
        self.recovery_elapsed_valid_time = 0.0
        self.recovery_signed_forward_displacement = 0.0
        self.recovery_median_abs_speed = 0.0

    def break_candidate_confirmation_run(self) -> None:
        self.candidate_proof_baseline_valid = False
        self.candidate_forward_displacement = 0.0
        self.candidate_max_odom_step_speed = 0.0

    def _clear_dynamic_candidate_proof(self) -> None:
        self.break_candidate_confirmation_run()
        self.break_recovery_run()

    def _begin_dynamic_candidate_proof(self) -> None:
        self._clear_dynamic_candidate_proof()
        self.candidate_proof_baseline_valid = self.last_odom_valid

    def enter_dynamic_candidate(self, reason: str) -> None:
        self.motion_state = MOTION_DYNAMIC_CANDIDATE
        self.static_flag = False
        self.classification_reason = reason
        self.dynamic_speed_exceed_count = 0
        self._begin_dynamic_candidate_proof()

    def _save_static_anchor_for_rollback(self) -> None:
        if not self.static_anchor_valid:
            return
        snap = {k: getattr(self, "static_anchor_" + k) for k in _ANCHOR_FIELDS}
        snap["line_pair_upgrade_history"] = [e.copy() for e in self.line_pair_upgrade_history]
        snap["geometry_qualifying_run"] = [e.copy() for e in self.static_anchor_geometry_qualifying_run]
        self.rollback_static_anchor = snap

    def _restore_static_anchor_from_rollback(self) -> bool:
        snap = self.rollback_static_anchor
        if snap is None:
            return False
        for k in _ANCHOR_FIELDS:
            setattr(self, "static_anchor_" + k, snap[k])
        self.line_pair_upgrade_history = [e.copy() for e in snap["line_pair_upgrade_history"]]
        self.static_anchor_geometry_qualifying_run = [e.copy() for e in snap["geometry_qualifying_run"]]
        self.static_anchor_valid = True
        self.rollback_static_anchor = None
        return True

    def _push_recovery_sample(self, sample_time: float) -> None:
        dt = 0.0
        forward = 0.0
        if self.recovery_window:
            dt = sample_time - self.recovery_window[-1].time
            if 0.0 < dt <= K_MAX_ODOM_DT:
                forward = self.odom_forward_step
            else:
                self.recovery_window = []
                dt = 0.0
        self.recovery_window.append(DynamicRecoverySample(sample_time, dt, forward, abs(self.motion_vs_odom)))

        def span():
            total = 0.0
            for it in self.recovery_window:
                total += it.dt
            return total

        while len(self.recovery_window) > 2 and span() - self.recovery_window[1].dt >= K_RECOVERY_MIN_VALID_TIME:
            self.recovery_window.pop(0)
            self.recovery_window[0].dt = 0.0
            self.recovery_window[0].forward_step = 0.0
        self.recovery_elapsed_valid_time = span()
        total = 0.0
        for it in self.recovery_window:
            total += it.forward_step
        self.recovery_signed_forward_displacement = total
        self.recovery_median_abs_speed = median([it.abs_speed for it in self.recovery_window])

    def _trim_history_to_recovery_run(self, track_length: float, run_start_time: float) -> int:
        removed = 0
        while len(self.history) > 2 and self.history[0].time < run_start_time:
            self.history.pop(0)
            removed += 1
        if removed:
            self.update_mean(track_length)
        return removed

    def _update_dynamic_candidate_proof(self, track_length: float, static_vel_std: float) -> None:
        sample_time = self.history[-1].time if self.history else self.last_odom_time
        if not self.motion_speed_valid:
            self.break_recovery_run()
            self.break_candidate_confirmation_run()
        else:
            if self.odom_step_speed > K_CANDIDATE_MAX_ODOM_STEP_SPEED:
                self.break_candidate_confirmation_run()
                self.candidate_proof_baseline_valid = True
            elif not self.candidate_proof_baseline_valid:
                self.candidate_proof_baseline_valid = True
            else:
                self.candidate_max_odom_step_speed = max(self.candidate_max_odom_step_speed, self.odom_step_speed)
                self.candidate_forward_displacement += self.odom_forward_step
            self._push_recovery_sample(sample_time)
        if self.candidate_proof_baseline_valid and \
                self.candidate_forward_displacement >= K_CANDIDATE_FORWARD_DISPLACEMENT:
            self.motion_state = MOTION_CONFIRMED_OPPONENT
            self.static_flag = False
            self.dynamic_latched = True
            self.classification_reason = "ODOM_DISPLACEMENT"
            self.rollback_static_anchor = None
            self._clear_dynamic_candidate_proof()
            return
        if len(self.recovery_window) <= 1 or self.recovery_elapsed_valid_time < K_RECOVERY_MIN_VALID_TIME or \
                abs(self.recovery_signed_forward_displacement) > K_RECOVERY_MAX_FORWARD_DISPLACEMENT:
            return
        run_start = self.recovery_window[0].time
        self.dynamic_speed_exceed_count = 0
        self.classification_reason = "FALSE_DYNAMIC_RECOVERED"
        self._clear_dynamic_candidate_proof()
        if self._restore_static_anchor_from_rollback():
            self.motion_state = MOTION_STATIC
            self.static_flag = True
            self.lock_static_velocity(static_vel_std)
            return
        self._trim_history_to_recovery_run(track_length, run_start)
        self.motion_state = MOTION_STATIC_CANDIDATE
        self.static_flag = None

    def update_odom_motion(self, sample: OdomMotionSample, t_sec: float) -> None:
        self.motion_speed_valid = False
        self.odom_step_length = self.odom_step_speed = self.odom_forward_step = 0.0
        if not sample.position_valid:
            return
        if self.last_odom_valid and sample.tangent_valid:
            dt = t_sec - self.last_odom_time
            if K_MIN_ODOM_DT <= dt <= K_MAX_ODOM_DT:
                sx, sy = sample.x - self.last_odom_x, sample.y - self.last_odom_y
                tx, ty = sample.tangent
                projected = (sx / dt) * tx + (sy / dt) * ty
                self.odom_step_length = math.sqrt(sx * sx + sy * sy)
                self.odom_step_speed = self.odom_step_length / dt
                self.odom_forward_step = sx * tx + sy * ty
                self.last_odom_tangent = (tx, ty)
                self.last_odom_tangent_valid = True
                self.odom_speed_window.append(projected)
                if len(self.odom_speed_window) > K_ODOM_SPEED_WINDOW:
                    self.odom_speed_window.pop(0)
                self.motion_vs_odom = median(self.odom_speed_window)
                self.motion_speed_valid = True
                if self.motion_state == MOTION_UNCONFIRMED:
                    self.warmup_forward_speeds.append(projected)
                    if self.odom_step_speed <= K_CANDIDATE_MAX_ODOM_STEP_SPEED:
                        self.warmup_clean_forward_displacement += self.odom_forward_step
            else:
                self.odom_speed_window = []
        self.last_odom_x, self.last_odom_y = sample.x, sample.y
        self.last_odom_time = t_sec
        self.last_odom_valid = True

    # --------------------------------------------------------------- measurement update / classification
    def update(self, measurement: Obstacle, t_sec: float, track_length: float, sigma_meas: float, window: float,
               min_nb_meas: int, min_hits: int, anchor_confirmation_time: float,
               static_confirmation_std_threshold: float, anchor_release_distance_threshold: float,
               dynamic_speed_threshold: float, dynamic_speed_min_count: int, static_vel_std: float,
               odom_sample: Optional[OdomMotionSample] = None,
               early_motion_config: Optional[EarlyMotionConfig] = None) -> None:
        s_meas, d_meas = measurement.s_center, measurement.d_center
        if s_meas - self.history[-1].s < -track_length / 2.0:
            self.current_lap += 1
        x, P = self.x, self.covariance
        z0 = x[0] + normalize_s(s_meas - x[0], track_length)
        iy0, iy1 = z0 - x[0], d_meas - x[2]
        r = sigma_meas * sigma_meas
        s00, s01, s10, s11 = P[0, 0] + r, P[0, 2], P[2, 0], P[2, 2] + r
        invdet = 1.0 / (s00 * s11 - s01 * s10)                  # Eigen's 2x2 inverse
        inv = np.array([[s11 * invdet, -s01 * invdet], [-s10 * invdet, s00 * invdet]])
        PHt = P[:, [0, 2]]
        K = PHt @ inv
        self.x = x + K @ np.array([iy0, iy1])
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 2] = 1.0
        self.covariance = (np.eye(4) - K @ H) @ P
        self.x[0] = python_modulo(float(self.x[0]), track_length)
        self.history.append(_entry_from_measurement(measurement, t_sec))
        cutoff = t_sec - window
        while len(self.history) > 2 and self.history[0].time < cutoff:
            self.history.pop(0)
        self.size = measurement.size
        self.theta = measurement.theta
        self.extent_1 = measurement.extent_1
        self.extent_2 = measurement.extent_2
        self.geometry_type = geometry_type_from_message(measurement.geometry_type)
        self.lidar_x, self.lidar_y = measurement.lidar_x, measurement.lidar_y
        self.lidar_position_valid = measurement.lidar_position_valid
        self.time_since_match = 0.0
        self.time_unseen = 0.0
        self.hits += 1
        self.is_visible = True
        self.update_mean(track_length)
        self.update_odom_motion(odom_sample if odom_sample is not None else OdomMotionSample(), t_sec)
        self.classify(track_length, min_nb_meas, min_hits, anchor_confirmation_time,
                      static_confirmation_std_threshold, anchor_release_distance_threshold, dynamic_speed_threshold,
                      dynamic_speed_min_count, static_vel_std, early_motion_config)

    def update_mean(self, track_length: float) -> None:
        two_pi = 6.28318530717958647692
        d_sum = sin_sum = cos_sum = 0.0
        for it in self.history:
            d_sum += it.d
            a = it.s * two_pi / track_length
            sin_sum += math.sin(a)
            cos_sum += math.cos(a)
        count = float(len(self.history))
        self.mean[1] = d_sum / count
        ms = math.atan2(sin_sum / count, cos_sum / count) * track_length / two_pi
        self.mean[0] = ms if ms >= 0.0 else ms + track_length

    def classify(self, track_length: float, min_nb_meas: int, min_hits: int, anchor_confirmation_time: float,
                 static_confirmation_std_threshold: float, anchor_release_distance_threshold: float,
                 dynamic_speed_threshold: float, dynamic_speed_min_count: int, static_vel_std: float,
                 early_motion_config: Optional[EarlyMotionConfig] = None) -> None:
        em = early_motion_config if early_motion_config is not None else EarlyMotionConfig()
        if self.dynamic_latched:
            self.motion_state = MOTION_CONFIRMED_OPPONENT
            self.static_flag = False
            return
        if self.static_flag is False:
            self.motion_state = MOTION_DYNAMIC_CANDIDATE
        elif self.static_flag is True:
            self.motion_state = MOTION_STATIC
        h = self.history
        time_span = h[-1].time - h[0].time if len(h) > 1 else 0.0
        self.motion_std_valid = len(h) > min_nb_meas
        if self.motion_std_valid:
            ssq = dsum = 0.0
            m0 = float(self.mean[0])
            for it in h:
                ds = normalize_s(it.s - m0, track_length)
                ssq += ds * ds
                dsum += it.d
            count = float(len(h))
            self.motion_s_std = math.sqrt(ssq / count)
            dm = dsum / count
            dsq = 0.0
            for it in h:
                dsq += (it.d - dm) * (it.d - dm)
            self.motion_d_std = math.sqrt(dsq / count)

        if self.motion_state == MOTION_DYNAMIC_CANDIDATE:
            self._update_dynamic_candidate_proof(track_length, static_vel_std)
            return

        if self.motion_state == MOTION_STATIC:
            speed = self.motion_vs_odom
            exceeded = self.motion_speed_valid and speed > dynamic_speed_threshold
            if self.motion_speed_valid:
                self.dynamic_speed_exceed_count = self.dynamic_speed_exceed_count + 1 if exceeded else 0
            anchor_distance = math.inf
            if self.static_anchor_valid:
                ds = normalize_s(h[-1].s - self.static_anchor_s, track_length)
                dd = h[-1].d - self.static_anchor_d
                anchor_distance = math.hypot(ds, dd)
            if exceeded and self.dynamic_speed_exceed_count >= dynamic_speed_min_count and self.static_anchor_valid \
                    and anchor_distance > anchor_release_distance_threshold:
                self._save_static_anchor_for_rollback()
                self.static_anchor_valid = False
                self.enter_dynamic_candidate("SUSTAINED_MOTION")
                return
            self.lock_static_velocity(static_vel_std)
            return

        if self.motion_state == MOTION_UNCONFIRMED:
            self.dynamic_speed_exceed_count = 0
            if self.hits < min_hits:
                return
            w = self.warmup_forward_speeds
            med = median(w) if w else 0.0
            over = sum(1 for v in w if v > em.forward_speed_threshold)
            early = (len(w) >= em.min_valid_speed_samples and med >= em.median_forward_speed_threshold and
                     over >= em.min_forward_speed_samples and
                     self.warmup_clean_forward_displacement >= em.min_clean_forward_displacement and
                     self.motion_std_valid and self.motion_s_std >= em.min_s_std)
            if early:
                self.enter_dynamic_candidate("EARLY_MOTION")
                return
            self.motion_state = MOTION_STATIC_CANDIDATE
            self.static_flag = None
            self.classification_reason = "NO_DYNAMIC_EVIDENCE"
            return

        speed = self.motion_vs_odom
        if self.motion_speed_valid:
            self.dynamic_speed_exceed_count = self.dynamic_speed_exceed_count + 1 \
                if speed > dynamic_speed_threshold else 0
        if self.hits >= min_hits and self.dynamic_speed_exceed_count >= dynamic_speed_min_count:
            self.enter_dynamic_candidate("SPEED")
            return
        if self.motion_state == MOTION_STATIC_CANDIDATE and self.motion_std_valid and \
                time_span >= anchor_confirmation_time and \
                self.motion_s_std < static_confirmation_std_threshold and \
                self.motion_d_std < static_confirmation_std_threshold:
            self.motion_state = MOTION_STATIC
            self.static_flag = True
            self.classification_reason = "STABLE_FOR_CONFIRMATION"
            if not self.static_anchor_valid:
                self.initialize_static_anchor(track_length)
            self.dynamic_speed_exceed_count = 0
            self.lock_static_velocity(static_vel_std)

    def initialize_static_anchor(self, track_length: float) -> None:
        h = self.history
        self.static_anchor_s = circular_median([it.s for it in h], track_length)
        self.static_anchor_d = median([it.d for it in h])
        self.static_anchor_size = median([it.size for it in h])
        self.static_anchor_geometry_s = self.static_anchor_s
        self.static_anchor_geometry_d = self.static_anchor_d
        recent_begin = len(h) - self.line_pair_upgrade_window if len(h) > self.line_pair_upgrade_window else 0
        recent = h[recent_begin:]
        lp_hist = [smp for smp in recent if smp.geometry_type == GEOMETRY_LINE_PAIR]
        from_lp = len(lp_hist) >= self.line_pair_upgrade_min_count
        geom_hist = lp_hist if from_lp else h
        degenerate = False
        try:
            theta, e1, e2, _, _, degenerate = aggregate_obb_history(geom_hist, not from_lp)
            self.static_anchor_theta, self.static_anchor_extent_1, self.static_anchor_extent_2 = theta, e1, e2
            if from_lp:
                self.static_anchor_geometry_s = circular_median([smp.s for smp in lp_hist], track_length)
                self.static_anchor_geometry_d = median([smp.d for smp in lp_hist])
                self.static_anchor_geometry_type = GEOMETRY_LINE_PAIR
            else:
                line_like = bool(geom_hist) and all(smp.geometry_type == GEOMETRY_PROVISIONAL for smp in geom_hist)
                self.static_anchor_geometry_type = GEOMETRY_PROVISIONAL if line_like else GEOMETRY_UNCONFIRMED
        except ValueError:
            self.static_anchor_theta = self.theta
            self.static_anchor_extent_1 = self.extent_1
            self.static_anchor_extent_2 = self.extent_2
            self.static_anchor_geometry_type = GEOMETRY_PROVISIONAL if self.geometry_type == GEOMETRY_PROVISIONAL \
                else GEOMETRY_UNCONFIRMED
        self.static_anchor_nominal_fit_valid = False
        if self.static_anchor_geometry_type != GEOMETRY_PROVISIONAL:
            cands = [smp for smp in recent if smp.geometry_type != GEOMETRY_PROVISIONAL and smp.nominal_fit_valid and
                     math.isfinite(smp.nominal_center_x) and math.isfinite(smp.nominal_center_y) and
                     math.isfinite(smp.nominal_theta) and math.isfinite(smp.nominal_fit_confidence)]
            if cands:
                mi = _orientation_medoid_index([c.nominal_theta for c in cands])
                ref = cands[mi].nominal_theta
                self.static_anchor_nominal_center_x = median([c.nominal_center_x for c in cands])
                self.static_anchor_nominal_center_y = median([c.nominal_center_y for c in cands])
                self.static_anchor_nominal_theta = normalize_periodic(
                    median([ref + periodic_difference(c.nominal_theta, ref, K_HALF_PI) for c in cands]), K_HALF_PI)
                self.static_anchor_nominal_fit_confidence = median([c.nominal_fit_confidence for c in cands])
                self.static_anchor_nominal_fit_valid = True
        self.static_anchor_observed_theta = self.static_anchor_theta
        self.static_anchor_observed_extent_1 = self.static_anchor_extent_1
        self.static_anchor_observed_extent_2 = self.static_anchor_extent_2
        nominal = nominal_static_planning_obb(0.0, 0.0, self.static_anchor_observed_theta,
                                              self.static_anchor_observed_extent_1,
                                              self.static_anchor_observed_extent_2, self.static_anchor_geometry_type,
                                              0.0, 0.0, False)
        self.static_anchor_theta = self.static_anchor_nominal_theta if self.static_anchor_nominal_fit_valid \
            else nominal.theta
        self.static_anchor_extent_1 = self.static_anchor_extent_2 = K_NOMINAL_STATIC_SIZE
        self.static_anchor_size = K_NOMINAL_STATIC_SIZE
        self.static_anchor_geometry_degenerate = degenerate
        self.static_anchor_geometry_upgraded = False
        self.static_anchor_geometry_qualifying_run = []
        self.line_pair_upgrade_history = []
        lidar = next((smp for smp in reversed(geom_hist) if smp.lidar_position_valid), None)
        self.static_anchor_lidar_position_valid = lidar is not None
        if lidar is not None:
            self.static_anchor_lidar_x, self.static_anchor_lidar_y = lidar.lidar_x, lidar.lidar_y
        self.static_anchor_valid = True

    def association_metrics(self, measurement: Obstacle, track_length: float) -> TrackAssociationMetrics:
        m = TrackAssociationMetrics()
        kds = normalize_s(measurement.s_center - float(self.x[0]), track_length)
        kdd = measurement.d_center - float(self.x[2])
        m.kf_distance = math.hypot(kds, kdd)
        if self.static_flag is True and self.static_anchor_valid:
            ads = normalize_s(measurement.s_center - self.static_anchor_s, track_length)
            add = measurement.d_center - self.static_anchor_d
            m.anchor_distance = math.hypot(ads, add)
        if m.anchor_distance is not None and m.anchor_distance < m.kf_distance:
            m.reference_s, m.reference_d = self.static_anchor_s, self.static_anchor_d
            m.selected_distance = m.anchor_distance
            m.selected_reference = REF_STATIC_ANCHOR
        else:
            m.reference_s, m.reference_d = float(self.x[0]), float(self.x[2])
            m.selected_distance = m.kf_distance
            m.selected_reference = REF_KF
        return m

    def gate_distance(self, measurement: Obstacle, track_length: float) -> float:
        return self.association_metrics(measurement, track_length).selected_distance

    def publish_state(self, publish_dt: float, track_length: float) -> TrackPublishState:
        state = self.effective_motion_state()
        if state == MOTION_STATIC and self.static_anchor_valid:
            nominal = nominal_static_planning_obb(0.0, 0.0, self.static_anchor_theta, self.static_anchor_extent_1,
                                                  self.static_anchor_extent_2, self.static_anchor_geometry_type,
                                                  0.0, 0.0, False)
            return TrackPublishState(self.static_anchor_geometry_s, self.static_anchor_geometry_d,
                                     K_NOMINAL_STATIC_SIZE, 0.0, 0.0, True, nominal.theta, K_NOMINAL_STATIC_SIZE,
                                     K_NOMINAL_STATIC_SIZE, self.static_anchor_geometry_type)
        x = self.x
        return TrackPublishState(python_modulo(float(x[0] + x[1] * publish_dt), track_length),
                                 float(x[2] + x[3] * publish_dt), self.size, float(x[1]), float(x[3]),
                                 state in (MOTION_STATIC_CANDIDATE, MOTION_STATIC), self.theta, self.extent_1,
                                 self.extent_2, self.geometry_type)


def _reproject_point(frm: SimpleFrenetConverter, to: SimpleFrenetConverter, s: float, d: float,
                     max_err: float) -> Tuple[Optional[Tuple[float, float]], float]:
    if not (math.isfinite(s) and math.isfinite(d)):
        return None, math.nan
    mx, my = frm.get_cartesian(s, d)
    if not (math.isfinite(mx) and math.isfinite(my)):
        return None, math.nan
    ns, nd = to.get_frenet(mx, my)
    if not (math.isfinite(ns) and math.isfinite(nd)):
        return None, math.nan
    bx, by = to.get_cartesian(ns, nd)
    err = math.hypot(bx - mx, by - my)
    if not math.isfinite(err) or err > max_err:
        return None, err
    return (ns, nd), err


def _reproject_history(samples: List[TrackHistoryEntry], frm, to, max_err) -> Tuple[List[TrackHistoryEntry], int]:
    kept = []
    for smp in samples:
        p, _ = _reproject_point(frm, to, smp.s, smp.d, max_err)
        if p is None:
            continue
        e = smp.copy()
        e.s, e.d = p
        kept.append(e)
    return kept, len(samples) - len(kept)


@dataclass
class TrackReprojectionResult:
    succeeded: bool = False
    dropped_history_samples: int = 0
    dropped_geometry_samples: int = 0
    rollback_anchor_released: bool = False
    position_error: float = 0.0


def reproject_track_to_frenet_frame(track: KalmanTrack, frm: SimpleFrenetConverter, to: SimpleFrenetConverter,
                                    to_track_length: float, max_position_error: float) -> TrackReprojectionResult:
    res = TrackReprojectionResult()
    if not (to_track_length > 0.0) or not (max_position_error >= 0.0):
        return res
    pos, err = _reproject_point(frm, to, float(track.x[0]), float(track.x[2]), max_position_error)
    res.position_error = err
    if pos is None:
        return res
    anchor = anchor_geom = None
    if track.static_anchor_valid:
        anchor, _ = _reproject_point(frm, to, track.static_anchor_s, track.static_anchor_d, max_position_error)
        anchor_geom, _ = _reproject_point(frm, to, track.static_anchor_geometry_s, track.static_anchor_geometry_d,
                                          max_position_error)
        if anchor is None or anchor_geom is None:
            return res
    history, dropped = _reproject_history(track.history, frm, to, max_position_error)
    if not history:
        return res
    ftx, fty = frm.tangent_at_s(float(track.x[0]))
    ttx, tty = to.tangent_at_s(pos[0])
    fnx, fny, tnx, tny = -fty, ftx, -tty, ttx
    R = np.array([[ftx * ttx + fty * tty, fnx * ttx + fny * tty], [ftx * tnx + fty * tny, fnx * tnx + fny * tny]])
    vel = R @ np.array([track.x[1], track.x[3]])
    track.x[0], track.x[2] = pos
    track.x[1], track.x[3] = vel
    J = np.zeros((4, 4))
    J[0, 0], J[0, 2], J[2, 0], J[2, 2] = R[0, 0], R[0, 1], R[1, 0], R[1, 1]
    J[1, 1], J[1, 3], J[3, 1], J[3, 3] = R[0, 0], R[0, 1], R[1, 0], R[1, 1]
    track.covariance = J @ track.covariance @ J.T
    track.history = history
    res.dropped_history_samples = dropped
    track.line_pair_upgrade_history, a = _reproject_history(track.line_pair_upgrade_history, frm, to,
                                                            max_position_error)
    track.static_anchor_geometry_qualifying_run, b = _reproject_history(track.static_anchor_geometry_qualifying_run,
                                                                        frm, to, max_position_error)
    res.dropped_geometry_samples = a + b
    if anchor is not None:
        track.static_anchor_s, track.static_anchor_d = anchor
        track.static_anchor_geometry_s, track.static_anchor_geometry_d = anchor_geom
    snap = track.rollback_static_anchor
    if snap is not None:
        rp, _ = _reproject_point(frm, to, snap["s"], snap["d"], max_position_error)
        rg, _ = _reproject_point(frm, to, snap["geometry_s"], snap["geometry_d"], max_position_error)
        if rp is not None and rg is not None:
            snap["s"], snap["d"] = rp
            snap["geometry_s"], snap["geometry_d"] = rg
            snap["line_pair_upgrade_history"], a = _reproject_history(snap["line_pair_upgrade_history"], frm, to,
                                                                      max_position_error)
            snap["geometry_qualifying_run"], b = _reproject_history(snap["geometry_qualifying_run"], frm, to,
                                                                    max_position_error)
            res.dropped_geometry_samples += a + b
        else:
            track.rollback_static_anchor = None
            res.rollback_anchor_released = True
    track.update_mean(to_track_length)
    res.succeeded = True
    return res


def advance_unmatched_track_lifetime(track: KalmanTrack, dt: float, expected_visible: bool,
                                     ttl_unclassified_sec: float, ttl_static_sec: float,
                                     ttl_dynamic_candidate_sec: float, ttl_confirmed_opponent_sec: float,
                                     ttl_hidden_sec: float) -> str:
    track.time_unseen += dt
    track.break_recovery_run()
    track.break_candidate_confirmation_run()
    state = track.effective_motion_state()
    if state == MOTION_DYNAMIC_CANDIDATE:
        track.time_since_match += dt
        return EXP_DYNAMIC_CANDIDATE if track.time_since_match > ttl_dynamic_candidate_sec else EXP_NONE
    if state == MOTION_CONFIRMED_OPPONENT:
        track.time_since_match += dt
        return EXP_CONFIRMED_OPPONENT if track.time_since_match > ttl_confirmed_opponent_sec else EXP_NONE
    if state in (MOTION_UNCONFIRMED, MOTION_STATIC_CANDIDATE):
        track.time_since_match += dt
        return EXP_UNCLASSIFIED if track.time_since_match > ttl_unclassified_sec else EXP_NONE
    if expected_visible:
        track.time_since_match += dt
    if track.time_since_match > ttl_static_sec:
        return EXP_STATIC
    if track.time_unseen > ttl_hidden_sec:
        return EXP_HIDDEN
    return EXP_NONE


@dataclass
class TrackMergeResult:
    survivor: KalmanTrack
    absorbed: KalmanTrack
    survivor_id_before: int = 0
    absorbed_id_before: int = 0
    anchor_transferred: bool = False
    anchor_conflict: bool = False
    anchor_distance: float = 0.0
    anchored_source: str = MERGE_NONE


_ANCHOR_COPY = ("static_anchor_valid", "static_anchor_s", "static_anchor_d", "static_anchor_size",
                "static_anchor_geometry_s", "static_anchor_geometry_d", "static_anchor_theta", "static_anchor_extent_1",
                "static_anchor_extent_2", "static_anchor_observed_theta", "static_anchor_observed_extent_1",
                "static_anchor_observed_extent_2", "static_anchor_nominal_center_x", "static_anchor_nominal_center_y",
                "static_anchor_nominal_theta", "static_anchor_nominal_fit_confidence",
                "static_anchor_nominal_fit_valid", "static_anchor_geometry_type", "static_anchor_lidar_x",
                "static_anchor_lidar_y", "static_anchor_lidar_position_valid", "static_anchor_geometry_degenerate",
                "static_anchor_geometry_upgraded")


def merge_track_pair(first: KalmanTrack, second: KalmanTrack, track_length: float, track_merge_dist: float,
                     static_vel_std: float) -> TrackMergeResult:
    surv, absb = (first, second) if first.hits >= second.hits else (second, first)
    res = TrackMergeResult(surv, absb, surv.id, absb.id)
    merged_confirmed = surv.dynamic_latched or absb.dynamic_latched

    def is_dynamic(t):
        return t.dynamic_latched or t.static_flag is False

    merged_dynamic = is_dynamic(surv) or is_dynamic(absb)
    if merged_confirmed:
        src = surv if surv.dynamic_latched else absb
    else:
        src = surv if is_dynamic(surv) else absb
    dynamic_reason = src.classification_reason

    def anchored(t):
        return t.static_flag is True and t.static_anchor_valid

    anchored_state = anchored_cov = None
    if not merged_confirmed:
        if anchored(surv):
            res.anchored_source = MERGE_SURVIVOR
            anchored_state, anchored_cov = surv.x.copy(), surv.covariance.copy()
        elif anchored(absb):
            res.anchored_source = MERGE_ABSORBED
            anchored_state, anchored_cov = absb.x.copy(), absb.covariance.copy()
        if surv.static_anchor_valid and absb.static_anchor_valid:
            ds = normalize_s(surv.static_anchor_s - absb.static_anchor_s, track_length)
            dd = surv.static_anchor_d - absb.static_anchor_d
            res.anchor_distance = math.hypot(ds, dd)
            res.anchor_conflict = res.anchor_distance >= track_merge_dist
        if not surv.static_anchor_valid and absb.static_anchor_valid:
            for k in _ANCHOR_COPY:
                setattr(surv, k, getattr(absb, k))
            surv.line_pair_upgrade_history = [e.copy() for e in absb.line_pair_upgrade_history]
            surv.static_anchor_geometry_qualifying_run = [e.copy() for e in absb.static_anchor_geometry_qualifying_run]
            res.anchor_transferred = True
            if absb.static_flag is True:
                surv.static_flag = True
                surv.motion_state = MOTION_STATIC
                surv.classification_reason = absb.classification_reason
                surv.dynamic_speed_exceed_count = 0
    surv.id = min(first.id, second.id)
    surv.hits += absb.hits
    if surv.confirmed_log_id is None and absb.confirmed_log_id is not None:
        surv.confirmed_log_id = absb.confirmed_log_id
        surv.last_logged_motion_state = absb.last_logged_motion_state
    if absb.time_unseen < surv.time_unseen:
        if res.anchored_source == MERGE_NONE:
            surv.x = absb.x.copy()
            surv.covariance = absb.covariance.copy()
        surv.theta, surv.extent_1, surv.extent_2 = absb.theta, absb.extent_1, absb.extent_2
        surv.geometry_type = absb.geometry_type
        surv.lidar_x, surv.lidar_y, surv.lidar_position_valid = absb.lidar_x, absb.lidar_y, absb.lidar_position_valid
        surv.time_since_match, surv.time_unseen, surv.is_visible = absb.time_since_match, absb.time_unseen, \
            absb.is_visible
    if res.anchored_source != MERGE_NONE:
        surv.x, surv.covariance = anchored_state, anchored_cov
    surv.reset_dynamic_motion_evidence()
    if merged_confirmed:
        surv.dynamic_latched = True
        surv.static_flag = False
        surv.motion_state = MOTION_CONFIRMED_OPPONENT
        surv.classification_reason = dynamic_reason
        surv.static_anchor_valid = False
        surv.rollback_static_anchor = None
        surv.static_anchor_geometry_qualifying_run = []
        surv.line_pair_upgrade_history = []
        return res
    if merged_dynamic and surv.static_flag is not True:
        surv.static_flag = False
        surv.motion_state = MOTION_DYNAMIC_CANDIDATE
        surv.classification_reason = dynamic_reason
        surv.static_anchor_valid = False
        surv.static_anchor_geometry_qualifying_run = []
        surv.line_pair_upgrade_history = []
    return res


# ================================================================================================= tracking node
class Tracker:
    """`tracking.cpp` (node `/tracking`, "event-driven Kalman tracker"). See the module docstring."""

    def __init__(self, params: Optional[dict] = None):
        p = self.params = _effective_params(TRACKING_DEFAULTS, "/tracking", params)
        g = lambda k: p["tracking." + k]   # noqa: E731
        self.rate = float(g("rate"))
        self.viz_rate = float(g("viz_rate"))
        self.max_dist = float(g("max_dist"))
        self.ttl_static_sec = float(g("ttl_static_sec"))
        self.ttl_unclassified_sec = float(g("ttl_unclassified_sec"))
        self.ttl_dynamic_candidate_sec = float(g("ttl_dynamic_candidate_sec"))
        self.ttl_confirmed_opponent_sec = float(g("ttl_confirmed_opponent_sec"))
        self.min_nb_meas = int(g("min_nb_meas"))
        self.min_hits = int(g("min_hits"))
        self.anchor_confirmation_time = float(g("anchor_confirmation_time"))
        self.classification_window = float(g("classification_window"))
        self.static_confirmation_std_threshold = float(g("static_confirmation_std_threshold"))
        self.anchor_release_distance_threshold = float(g("anchor_release_distance_threshold"))
        self.dynamic_speed_threshold = float(g("dynamic_speed_threshold"))
        self.dynamic_speed_min_count = int(g("dynamic_speed_min_count"))
        self.early_motion = EarlyMotionConfig(
            int(g("early_motion_min_valid_speed_samples")), float(g("early_motion_median_forward_speed_threshold")),
            float(g("early_motion_forward_speed_threshold")), int(g("early_motion_min_forward_speed_samples")),
            float(g("early_motion_min_clean_forward_displacement")), float(g("early_motion_min_s_std")))
        em = self.early_motion
        if em.min_valid_speed_samples < 1 or em.min_forward_speed_samples < 1 or \
                em.median_forward_speed_threshold < 0.0 or em.forward_speed_threshold < 0.0 or \
                em.min_clean_forward_displacement < 0.0 or em.min_s_std < 0.0:
            raise ValueError("invalid tracking early-motion thresholds")
        self.track_merge_dist = float(g("track_merge_dist"))
        self.ttl_hidden_sec = float(g("ttl_hidden_sec"))
        self.dist_infront = float(g("dist_infront"))
        self.publish_static = bool(g("publish_static"))
        self.sigma_meas = float(g("sigma_meas"))
        self.sigma_accel = float(g("sigma_accel"))
        self.init_vel_std = float(g("init_vel_std"))
        self.static_vel_std = float(g("static_vel_std"))
        self.visibility_margin = float(g("visibility_margin"))
        self.max_viewing_distance = float(g("max_viewing_distance"))
        self.provisional_aspect_ratio = float(g("provisional_aspect_ratio"))
        self.line_pair_upgrade_window = int(g("line_pair_upgrade_window"))
        self.line_pair_upgrade_min_count = int(g("line_pair_upgrade_min_count"))
        self.reprojection_max_position_error = float(g("reprojection_max_position_error"))
        self.reprojection_max_length_change_ratio = float(g("reprojection_max_length_change_ratio"))
        if self.reprojection_max_position_error < 0.0 or self.reprojection_max_length_change_ratio < 0.0:
            raise ValueError("tracking reprojection limits must be non-negative")
        if not (0.0 <= self.provisional_aspect_ratio <= 1.0):
            raise ValueError("tracking.provisional_aspect_ratio must be between zero and one")
        if self.line_pair_upgrade_window < 1 or self.line_pair_upgrade_min_count < 1 or \
                self.line_pair_upgrade_min_count > self.line_pair_upgrade_window:
            raise ValueError("invalid tracking line-pair upgrade window/count")

        self.tracks: List[KalmanTrack] = []
        self.converter: Optional[SimpleFrenetConverter] = None
        self.track_length: Optional[float] = None
        self.car_s = 0.0
        self.last_car_s = 0.0
        self.current_lap = 0
        self.second_phase_entered = False
        self.current_stamp = 0.0
        self.last_meas_time: Optional[float] = None
        self.scan: Optional[Scan] = None
        self.scan_laser_pose: Optional[Pose2D] = None
        self.odom_from_map_yaw: Optional[float] = None
        self.current_id = 1
        self._next_viz: Optional[float] = None
        self._published: Optional[Tuple[ObstacleArray, ObstacleArray]] = None

    # ------------------------------------------------------------------ subscriptions
    def set_path(self, wpnts: Wpnts, t: Optional[float] = None):
        """pathCallback (/global_waypoints)"""
        if len(wpnts) < 2:
            return None
        xs, ys = wpnts.x_m, wpnts.y_m
        had = self.converter is not None
        if had and self.converter.matches_geometry(xs, ys):
            return None
        prev_len = self.track_length or 0.0
        try:
            nxt = SimpleFrenetConverter(xs, ys)
        except ValueError:
            return None
        nlen = nxt.track_length
        if not had:
            self.converter, self.track_length = nxt, nlen
            return None
        comparable = prev_len > 1e-6 and abs(nlen - prev_len) <= self.reprojection_max_length_change_ratio * prev_len
        if comparable:
            self.tracks = [tr for tr in self.tracks if reproject_track_to_frenet_frame(
                tr, self.converter, nxt, nlen, self.reprojection_max_position_error).succeeded]
        else:
            self.tracks = []
        self.converter, self.track_length = nxt, nlen
        self.last_car_s = self.car_s
        if not self.tracks:
            self.last_meas_time = None
            self.current_lap = 0
            if t is not None:
                self.current_stamp = float(t)
            return self._publish_obstacles(0.0)
        return None

    def set_lap(self, lap: int) -> None:
        """lapCallback (/global_waypoints_profiled.current_lap)"""
        if self.second_phase_entered or int(lap) < 11:
            return
        self.ttl_hidden_sec = 1.0
        self.second_phase_entered = True

    def update(self, t: float, raw_obstacles: Optional[ObstacleArray] = None, car_frenet: Optional[FrenetOdom] = None,
               car_odom_map: Optional[Odom] = None, car_odom_odomframe: Optional[Odom] = None,
               scan: Optional[Scan] = None, scan_laser_pose: Optional[Pose2D] = None):
        if car_frenet is not None:
            self.car_s = float(car_frenet.s)
        if car_odom_map is not None and car_odom_odomframe is not None:
            self.odom_from_map_yaw = float(car_odom_odomframe.yaw) - float(car_odom_map.yaw)
        if scan is not None:
            self.scan = scan
            self.scan_laser_pose = scan_laser_pose
        self._published = None
        now = float(t)
        period = 1.0 / self.viz_rate
        if self._next_viz is None:
            self._next_viz = now + period
        while self._next_viz <= now:
            self._on_viz_timer(self._next_viz)
            self._next_viz += period
        if raw_obstacles is not None:
            self._obstacle_callback(raw_obstacles, now)
        return self._published

    # ------------------------------------------------------------------ callbacks
    def _obstacle_callback(self, data: ObstacleArray, now: float) -> None:
        if self.converter is None or self.track_length is None:
            return
        self.current_stamp = float(data.stamp)
        time = float(data.stamp)
        nominal = 1.0 / self.rate
        dt = nominal
        if self.last_meas_time is not None:
            dt = time - self.last_meas_time
            if not (0.001 <= dt <= 0.5):
                dt = nominal
        self.last_meas_time = time
        self._update_tracks(data.obstacles, time, dt)
        self._publish_obstacles(self._publish_dt(now))

    def _on_viz_timer(self, now: float) -> None:
        if self.converter is None or self.track_length is None:
            return
        if self.last_meas_time is not None and now - self.last_meas_time > 0.15:
            dt = min(now - self.last_meas_time, 0.5)
            for tr in self.tracks:
                tr.predict(dt, self.sigma_accel)
                if tr.static_flag is False:
                    tr.time_since_match += dt
            keep = []
            for tr in self.tracks:
                if tr.static_flag is False:
                    ttl = self.ttl_confirmed_opponent_sec if tr.is_confirmed_opponent() else \
                        self.ttl_dynamic_candidate_sec
                    if tr.time_since_match > ttl:
                        continue
                keep.append(tr)
            self.tracks = keep
            self.last_meas_time = now
            self._publish_obstacles(0.0)

    def _publish_dt(self, now: float) -> float:
        if self.last_meas_time is None:
            return 0.0
        return min(max(now - self.last_meas_time, 0.0), 0.3)

    # ------------------------------------------------------------------ tracking
    def _lap_update(self) -> None:
        if self.track_length is not None and self.car_s - self.last_car_s < -self.track_length / 2.0:
            self.current_lap += 1
        self.last_car_s = self.car_s

    def _expected_visible(self, s_track: float, x: float, y: float) -> bool:
        if normalize_s(s_track - self.car_s, self.track_length) > self.max_viewing_distance:
            return False
        if self.scan is None:
            return True
        pose = self.scan_laser_pose
        if pose is None:
            return False
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        dx, dy = x - pose.x, y - pose.y
        px, py = c * dx + s * dy, -s * dx + c * dy           # laser <- map
        rng = math.hypot(px, py)
        if rng < 0.1:
            return True
        bearing = math.atan2(py, px)
        sc = self.scan
        angle_max = sc.angle_max
        if bearing < sc.angle_min + 0.05 or bearing > angle_max - 0.05:
            return False
        index = int((bearing - sc.angle_min) / sc.angle_increment)
        ranges = np.asarray(sc.ranges)
        low, high = max(0, index - 2), min(int(ranges.shape[0]), index + 3)
        found, minimum = False, 0.0
        for i in range(low, high):
            v = float(ranges[i])
            if math.isfinite(v) and (not found or v < minimum):
                minimum, found = v, True
        return found and minimum > rng - self.visibility_margin

    def _associate(self, measurements: List[Obstacle]):
        pairs = []
        L = self.track_length
        for ti, tr in enumerate(self.tracks):
            for mi, ob in enumerate(measurements):
                dist = tr.association_metrics(ob, L).selected_distance
                if dist < self.max_dist:
                    pairs.append((dist, ti, mi))
        pairs.sort(key=lambda p: p[0])
        assignment: Dict[int, int] = {}
        used_m = set()
        for dist, ti, mi in pairs:
            if ti in assignment or mi in used_m:
                continue
            assignment[ti] = mi
            used_m.add(mi)
        unmatched = [i for i in range(len(measurements)) if i not in used_m]
        return assignment, unmatched

    def _odom_sample(self, m: Obstacle) -> OdomMotionSample:
        smp = OdomMotionSample(m.odom_x, m.odom_y, bool(m.odom_position_valid) and math.isfinite(m.odom_x) and
                               math.isfinite(m.odom_y))
        if self.odom_from_map_yaw is not None and self.converter is not None:
            tx, ty = self.converter.tangent_at_s(m.s_center)
            smp.tangent = rotate_vector_2d(tx, ty, self.odom_from_map_yaw)
            smp.tangent_valid = True
        return smp

    def _update_tracks(self, measurements: List[Obstacle], time: float, dt: float) -> None:
        self._lap_update()
        L = self.track_length
        for tr in self.tracks:
            tr.predict(dt, self.sigma_accel)
        assignment, unmatched = self._associate(measurements)
        removals = set()
        for i, tr in enumerate(self.tracks):
            if i in assignment:
                m = measurements[assignment[i]]
                tr.update(m, time, L, self.sigma_meas, self.classification_window, self.min_nb_meas, self.min_hits,
                          self.anchor_confirmation_time, self.static_confirmation_std_threshold,
                          self.anchor_release_distance_threshold, self.dynamic_speed_threshold,
                          self.dynamic_speed_min_count, self.static_vel_std, self._odom_sample(m), self.early_motion)
            else:
                tr.is_visible = False
                state = tr.effective_motion_state()
                moving = state in (MOTION_DYNAMIC_CANDIDATE, MOTION_CONFIRMED_OPPONENT)
                visible = False
                if not moving:
                    cx, cy = self.converter.get_cartesian(float(tr.x[0]), float(tr.x[2]))
                    visible = self._expected_visible(float(tr.x[0]), cx, cy)
                exp = advance_unmatched_track_lifetime(tr, dt, visible, self.ttl_unclassified_sec,
                                                       self.ttl_static_sec, self.ttl_dynamic_candidate_sec,
                                                       self.ttl_confirmed_opponent_sec, self.ttl_hidden_sec)
                if exp != EXP_NONE:
                    removals.add(id(tr))
            ahead = normalize_s(float(tr.x[0]) - self.car_s, L)
            tr.is_in_front = 0.0 < ahead < self.dist_infront
        self.tracks = [tr for tr in self.tracks if id(tr) not in removals]
        self._merge_duplicate_tracks()
        for tr in self.tracks:
            self._resolve_publishable_motion_state(tr)
        for mi in unmatched:
            m = measurements[mi]
            nt = KalmanTrack(self.current_id, m, time, self.current_lap, self.sigma_meas, self.init_vel_std,
                             self.provisional_aspect_ratio, self.line_pair_upgrade_window,
                             self.line_pair_upgrade_min_count)
            nt.update_odom_motion(self._odom_sample(m), time)
            self.tracks.append(nt)
            self.current_id += 1

    def _resolve_publishable_motion_state(self, tr: KalmanTrack) -> None:
        if tr.hits < self.min_hits or tr.effective_motion_state() != MOTION_UNCONFIRMED:
            return
        if tr.dynamic_speed_exceed_count >= self.dynamic_speed_min_count:
            tr.enter_dynamic_candidate("SPEED")
            return
        tr.motion_state = MOTION_STATIC_CANDIDATE
        tr.static_flag = None
        tr.classification_reason = "NO_DYNAMIC_EVIDENCE"

    def _merge_duplicate_tracks(self) -> None:
        removals = set()
        n = len(self.tracks)
        L = self.track_length
        for i in range(n):
            for j in range(i + 1, n):
                a, b = self.tracks[i], self.tracks[j]
                if id(a) in removals or id(b) in removals:
                    continue
                ds = normalize_s(float(a.x[0] - b.x[0]), L)
                dd = float(a.x[2] - b.x[2])
                if math.hypot(ds, dd) >= self.track_merge_dist:
                    continue
                res = merge_track_pair(a, b, L, self.track_merge_dist, self.static_vel_std)
                removals.add(id(res.absorbed))
        if removals:
            self.tracks = [tr for tr in self.tracks if id(tr) not in removals]

    # ------------------------------------------------------------------ output
    def _obstacle_message(self, tr: KalmanTrack, publish_dt: float) -> Obstacle:
        L = self.track_length
        pos = tr.publish_state(publish_dt, L)
        msg = Obstacle(id=tr.id, size=pos.size, theta=pos.theta, extent_1=pos.extent_1, extent_2=pos.extent_2,
                       geometry_type=int(pos.geometry_type), lidar_position_valid=False, vs=pos.vs, vd=pos.vd,
                       is_static=pos.is_static, is_visible=tr.is_visible, is_actually_a_gap=False,
                       s_center=pos.s, d_center=pos.d)
        if tr.effective_motion_state() == MOTION_STATIC and tr.static_anchor_valid:
            ox, oy = self.converter.get_cartesian(pos.s, pos.d)
            raw_ok = tr.static_anchor_observed_extent_1 > 0.0 and tr.static_anchor_observed_extent_2 > 0.0
            if tr.static_anchor_geometry_type != GEOMETRY_PROVISIONAL and tr.static_anchor_nominal_fit_valid:
                nominal = NominalStaticObb(tr.static_anchor_nominal_center_x, tr.static_anchor_nominal_center_y,
                                           tr.static_anchor_nominal_theta)
            else:
                nominal = nominal_static_planning_obb(
                    ox, oy, tr.static_anchor_observed_theta if raw_ok else tr.static_anchor_theta,
                    tr.static_anchor_observed_extent_1 if raw_ok else tr.static_anchor_extent_1,
                    tr.static_anchor_observed_extent_2 if raw_ok else tr.static_anchor_extent_2,
                    tr.static_anchor_geometry_type, tr.static_anchor_lidar_x, tr.static_anchor_lidar_y,
                    tr.static_anchor_lidar_position_valid)
            msg.s_center, msg.d_center = self.converter.get_frenet(nominal.x, nominal.y)
            msg.size = 0.20
            msg.theta, msg.extent_1, msg.extent_2 = nominal.theta, nominal.extent_1, nominal.extent_2
        elif pos.geometry_type == GEOMETRY_PROVISIONAL:
            mx, my = self.converter.get_cartesian(pos.s, pos.d)
            dx, dy = self.converter.get_cartesian(tr.history[-1].s, tr.history[-1].d)
            eff = provisional_planning_obb(mx, my, dx, dy, pos.theta, pos.extent_1, pos.extent_2, tr.lidar_x,
                                           tr.lidar_y, tr.lidar_position_valid)
            msg.s_center, msg.d_center = self.converter.get_frenet(eff.x, eff.y)
            msg.extent_1, msg.extent_2 = eff.extent_1, eff.extent_2
        msg.size = msg.extent_1 = msg.extent_2 = K_PLANNING_FOOTPRINT
        h = K_PLANNING_FOOTPRINT * 0.5
        msg.s_start, msg.s_end = msg.s_center - h, msg.s_center + h
        msg.d_right, msg.d_left = msg.d_center - h, msg.d_center + h
        if math.isfinite(msg.theta):
            b = project_obb_to_frenet_bounds(self.converter, msg.s_center, msg.d_center, msg.theta, msg.extent_1,
                                             msg.extent_2, L)
            msg.s_start, msg.s_end, msg.d_right, msg.d_left = b.s_start, b.s_end, b.d_right, b.d_left
        return msg

    def _publish_obstacles(self, publish_dt: float):
        obstacles = ObstacleArray(stamp=self.current_stamp)
        raw = ObstacleArray(stamp=self.current_stamp)
        for tr in self.tracks:
            if tr.hits < self.min_hits:
                continue
            m = self._obstacle_message(tr, publish_dt)
            if not m.is_static:
                obstacles.obstacles.append(m)
                raw.obstacles.append(m.copy())
            elif self.publish_static:
                obstacles.obstacles.append(m)
        self._published = (obstacles, raw)
        return self._published
