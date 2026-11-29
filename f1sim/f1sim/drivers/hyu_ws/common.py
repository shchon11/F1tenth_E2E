"""Shared pieces of the HYU_WS port: the ROS messages its nodes exchange, as plain Python objects, the parameter files,
and the car-state Frenet converter (`planner_pkg/src/frenet_converter_node.cpp`).

Source: the HYU_WS workspace copied from the team's Jetson Orin (`/data/tenth/external/hyu_ws/src`, commit 5398fba,
2026-08-27, branch gen_racing_adventure). Every module of this package names the C++ file it ports. No ROS: time is
the simulator's time in seconds (the original nodes run on the wall clock; in the simulator the two are the same thing
when it runs in real time).

Conventions kept from the original
- Frenet d is positive to the LEFT of the line; s runs along the raceline from its first waypoint.
- `/car_state/frenet/odom` is an Odometry whose pose.position.x = s, .y = d and twist.linear.x = vs, .y = vd
  (`FrenetOdom` here).
- `/sensors/imu/raw`: angular velocity in rad/s, linear acceleration in g (the VESC driver does not convert; measured
  on the 08-27 race bag: |az| = 1.00 at rest, gyro z p99 2.70 rad/s = /odom yaw rate p99 2.69 rad/s). `Imu` keeps
  those units so the controller reads what it read on the car.
- The state machine publishes `/state` as "StateType.<NAME>" (`state_topic_string`).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, fields, replace
from typing import Dict, List, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------------------------------------- files
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
LIBRARY = os.environ.get("TENTH_LIBRARY", os.path.join(REPO, "library"))
#: the stack's own files (parameter YAMLs, steering table, raceline CSVs), copied verbatim with their origin in
#: `source.yaml` next to them
LIB = os.path.join(LIBRARY, "drivers", "hyu_ws")
COMMIT = "5398fba"


def lib_path(*parts: str) -> str:
    return os.path.join(LIB, *parts)


def load_ros_params(fname: str, node: Optional[str] = None) -> dict:
    """The `ros__parameters` of `node` (default: the file's only node) in a ROS 2 parameter YAML under
    `library/drivers/hyu_ws/params/` (or an absolute path). Nested maps stay nested, as the YAML has them."""
    import yaml
    path = fname if os.path.isabs(fname) else lib_path("params", fname)
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    if node is None:
        if len(doc) != 1:
            raise ValueError(f"{path}: several nodes {list(doc)}; name one")
        node = next(iter(doc))
    return dict((doc[node] or {}).get("ros__parameters") or {})


# ---------------------------------------------------------------------------------------------------------- states
GB_TRACK, TRAILING, STATIC_AVOIDANCE, REACTIVE_RECOVERY = "GB_TRACK", "TRAILING", "STATIC_AVOIDANCE", "REACTIVE_RECOVERY"
OVERTAKE = "OVERTAKE"            # exists in the enum of the original; the race configuration never enters it
STATES = (GB_TRACK, TRAILING, STATIC_AVOIDANCE, REACTIVE_RECOVERY)


def state_topic_string(state: str) -> str:
    """what `/state` carries for `state` (std_msgs/String)"""
    return f"StateType.{state}"


def parse_state(text: str) -> str:
    return text.split(".", 1)[1] if text.startswith("StateType.") else text


# ---------------------------------------------------------------------------------------------------------- messages
WPNT_FIELDS = ("id", "s_m", "d_m", "x_m", "y_m", "d_right", "d_left", "psi_rad", "kappa_radpm", "vx_mps", "ax_mps2")


@dataclass
class Wpnts:
    """f110_msgs/WpntArray, column-wise: each field an (N,) float64 array (`id` int64). `stamp` = header time [s]."""
    id: np.ndarray
    s_m: np.ndarray
    d_m: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    d_right: np.ndarray
    d_left: np.ndarray
    psi_rad: np.ndarray
    kappa_radpm: np.ndarray
    vx_mps: np.ndarray
    ax_mps2: np.ndarray
    stamp: float = 0.0

    def __post_init__(self):
        for k in WPNT_FIELDS:
            v = np.asarray(getattr(self, k), dtype=np.int64 if k == "id" else np.float64).reshape(-1)
            setattr(self, k, v)

    def __len__(self) -> int:
        return int(self.x_m.shape[0])

    @classmethod
    def empty(cls, n: int = 0, stamp: float = 0.0) -> "Wpnts":
        z = np.zeros(n)
        return cls(np.arange(n), *([z.copy() for _ in WPNT_FIELDS[1:]]), stamp=stamp)

    @classmethod
    def from_columns(cls, stamp: float = 0.0, **cols) -> "Wpnts":
        n = len(next(iter(cols.values()))) if cols else 0
        base = {k: (np.arange(n) if k == "id" else np.zeros(n)) for k in WPNT_FIELDS}
        base.update(cols)
        return cls(**base, stamp=stamp)

    def take(self, idx) -> "Wpnts":
        idx = np.asarray(idx)
        return Wpnts(*[getattr(self, k)[idx] for k in WPNT_FIELDS], stamp=self.stamp)

    def copy(self) -> "Wpnts":
        return Wpnts(*[getattr(self, k).copy() for k in WPNT_FIELDS], stamp=self.stamp)

    def with_(self, **kw) -> "Wpnts":
        out = self.copy()
        for k, v in kw.items():
            if k == "stamp":
                out.stamp = float(v)
            else:
                setattr(out, k, np.asarray(v, dtype=np.int64 if k == "id" else np.float64).reshape(-1))
        return out


def read_wpnt_csv(path: str) -> Wpnts:
    """`planner_pkg/trajectories/*.csv` (header id,s_m,d_m,x_m,y_m,d_right,d_left,psi_rad,kappa_radpm,vx_mps,ax_mps2)"""
    if not os.path.isabs(path):
        path = lib_path("trajectories", path)
    a = np.genfromtxt(path, delimiter=",", names=True)
    return Wpnts(*[a[k] for k in WPNT_FIELDS])


def write_wpnt_csv(path: str, w: Wpnts) -> None:
    cols = np.stack([getattr(w, k).astype(np.float64) for k in WPNT_FIELDS], 1)
    with open(path, "w") as f:
        f.write(",".join(WPNT_FIELDS) + "\n")
        for r in cols:
            f.write(str(int(r[0])) + "," + ",".join(repr(float(x)) for x in r[1:]) + "\n")


GEOMETRY_UNCONFIRMED, GEOMETRY_PROVISIONAL, GEOMETRY_LINE_PAIR, GEOMETRY_OBSERVED = 0, 1, 2, 3


@dataclass
class Obstacle:
    """f110_msgs/Obstacle (HYU's extended version), defaults as a fresh ROS message."""
    id: int = 0
    s_start: float = 0.0
    s_end: float = 0.0
    d_right: float = 0.0          # right bound of the obstacle (Frenet d, left +)
    d_left: float = 0.0           # left bound
    is_actually_a_gap: bool = False
    s_center: float = 0.0
    d_center: float = 0.0
    size: float = 0.0
    vs: float = 0.0
    vd: float = 0.0
    is_static: bool = False
    is_visible: bool = False
    theta: float = 0.0            # box yaw in the map frame [rad]
    extent_1: float = 0.0         # box extent along theta [m]
    extent_2: float = 0.0         # box extent along theta + 90 deg [m]
    geometry_type: int = GEOMETRY_UNCONFIRMED
    lidar_x: float = 0.0
    lidar_y: float = 0.0
    lidar_position_valid: bool = False
    nominal_center_x: float = 0.0
    nominal_center_y: float = 0.0
    nominal_theta: float = 0.0
    nominal_fit_confidence: float = 0.0
    nominal_fit_valid: bool = False
    odom_x: float = 0.0
    odom_y: float = 0.0
    odom_position_valid: bool = False

    def copy(self, **kw) -> "Obstacle":
        return replace(self, **kw)


@dataclass
class ObstacleArray:
    stamp: float = 0.0
    obstacles: List[Obstacle] = field(default_factory=list)


@dataclass
class OTWpnts:
    """f110_msgs/OTWpntArray"""
    stamp: float = 0.0
    last_switch_time: float = 0.0
    side_switch: bool = False
    ot_side: str = ""
    ot_line: str = ""
    wpnts: Wpnts = field(default_factory=Wpnts.empty)


@dataclass
class Odom:
    """nav_msgs/Odometry reduced to what the stack reads: pose (x, y, yaw) in `frame`, twist in the body frame."""
    stamp: float = 0.0
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    frame: str = "map"


@dataclass
class FrenetOdom:
    """`/car_state/frenet/odom`: s, d (left +) and their rates"""
    stamp: float = 0.0
    s: float = 0.0
    d: float = 0.0
    vs: float = 0.0
    vd: float = 0.0


@dataclass
class Scan:
    """sensor_msgs/LaserScan. `ranges` float32 (n,), inf / nan kept as the driver sent them."""
    stamp: float = 0.0
    angle_min: float = -2.35619449
    angle_max: float = 2.35619449
    angle_increment: float = 0.004363323
    time_increment: float = 0.0
    scan_time: float = 0.025
    range_min: float = 0.02
    range_max: float = 30.0
    ranges: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))

    def angles(self) -> np.ndarray:
        return self.angle_min + self.angle_increment * np.arange(self.ranges.shape[0], dtype=np.float64)


@dataclass
class Imu:
    """`/sensors/imu/raw` in the units the car's VESC driver published (see the module notes): rad/s and g."""
    stamp: float = 0.0
    wx: float = 0.0
    wy: float = 0.0
    wz: float = 0.0
    ax: float = 0.0
    ay: float = 0.0
    az: float = 1.0


@dataclass
class Pose2D:
    """a TF lookup map->base_link (or map->laser) reduced to the plane"""
    stamp: float = 0.0
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


def wrap_angle(a):
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


# ---------------------------------------------------------------------------------------------------------- Frenet
class _CubicSpline1D:
    """`frenet_converter_node.cpp::CubicSpline1D` (not-a-knot, as SciPy's CubicSpline default)"""

    def __init__(self, xs: np.ndarray, coef: np.ndarray):
        self.xs = xs                       # (n,)
        self.c = coef                      # (n-1, 4): a, b, c, d

    def _idx(self, s):
        s = np.asarray(s, dtype=np.float64)
        i = np.searchsorted(self.xs, s, side="right") - 1
        return np.clip(i, 0, self.xs.shape[0] - 2)

    def eval(self, s):
        i = self._idx(s)
        ds = np.asarray(s, dtype=np.float64) - self.xs[i]
        a, b, c, d = self.c[i, 0], self.c[i, 1], self.c[i, 2], self.c[i, 3]
        return a + b * ds + c * ds * ds + d * ds * ds * ds

    def deriv(self, s):
        i = self._idx(s)
        ds = np.asarray(s, dtype=np.float64) - self.xs[i]
        b, c, d = self.c[i, 1], self.c[i, 2], self.c[i, 3]
        return b + 2.0 * c * ds + 3.0 * d * ds * ds


def _spline_pair(s: np.ndarray, x: np.ndarray, y: np.ndarray):
    """`buildCubicSplinePair`: the same not-a-knot system, solved with SciPy (identical to the Eigen SparseLU solution
    up to round-off)"""
    from scipy.interpolate import CubicSpline
    out = []
    for v in (x, y):
        cs = CubicSpline(s, v, bc_type="not-a-knot")
        # SciPy's c[k, i] multiplies (s - s_i)^(3-k)
        coef = np.stack([cs.c[3], cs.c[2], cs.c[1], cs.c[0]], 1)
        out.append(_CubicSpline1D(np.asarray(s, np.float64), coef))
    return out


@dataclass
class FrenetResult:
    valid: bool = False
    s: float = 0.0
    d: float = 0.0
    vs: float = 0.0
    vd: float = 0.0
    closest_index: int = -1
    projection: float = 0.0
    distance_to_reference: float = 0.0
    track_psi: float = 0.0
    delta_psi: float = 0.0


class FrenetConverter:
    """`frenet_converter_node.cpp` with `config/frenet_converter.yaml` (waypoint_distance_m 0.1, iter_max 3,
    closed_loop true, initial_s_mode eth_index_distance, twist_frame body_eth). Built on `/global_waypoints`
    (the CSV as published): s = cumulative chord length from waypoint 0, splines over the open list."""

    def __init__(self, wpnts: Wpnts, waypoint_distance_m: float = 0.1, iter_max: int = 3, closed_loop: bool = True,
                 initial_s_mode: str = "eth_index_distance", twist_frame: str = "body_eth"):
        self.wd = float(waypoint_distance_m)
        self.iter_max = int(iter_max)
        self.closed = bool(closed_loop)
        self.initial_s_mode = initial_s_mode
        self.twist_frame = twist_frame
        x, y = wpnts.x_m.astype(np.float64), wpnts.y_m.astype(np.float64)
        ds = np.hypot(np.diff(x), np.diff(y))
        if not np.all(np.isfinite(ds)) or np.any(ds <= 1e-9):
            raise ValueError("invalid waypoint spacing")
        self.x, self.y, self.psi = x, y, wpnts.psi_rad.astype(np.float64)
        self.csv_s = wpnts.s_m.astype(np.float64)
        self.s = np.concatenate([[0.0], np.cumsum(ds)])
        self.length = float(self.s[-1])
        self.sx, self.sy = _spline_pair(self.s, x, y)
        self.closest_index = -1

    @classmethod
    def from_params(cls, wpnts: Wpnts, params: Optional[dict] = None) -> "FrenetConverter":
        p = params if params is not None else load_ros_params("frenet_converter.yaml")
        return cls(wpnts, p.get("waypoint_distance_m", 0.1), p.get("iter_max", 3), p.get("closed_loop", True),
                   p.get("initial_s_mode", "eth_index_distance"), p.get("twist_frame", "body_eth"))

    def normalized_s(self, s):
        if self.closed:
            w = np.mod(s, self.length)
            return w
        return np.clip(s, 0.0, self.length)

    def closest(self, x: float, y: float) -> int:
        return int(np.argmin((self.x - x) ** 2 + (self.y - y) ** 2))

    def approx_s(self, i: int) -> float:
        if self.initial_s_mode == "csv_s":
            return float(self.normalized_s(self.csv_s[i]))
        if self.initial_s_mode == "eth_index_distance":
            return float(self.normalized_s(i * self.wd))
        return float(self.normalized_s(self.s[i]))

    def _perp(self, x: float, y: float, s: float):
        se = float(self.normalized_s(s))
        dx, dy = float(self.sx.deriv(se)), float(self.sy.deriv(se))
        n = math.hypot(dx, dy)
        if not math.isfinite(n) or n <= 1e-9:
            return None
        tx, ty = dx / n, dy / n
        ex, ey = x - float(self.sx.eval(se)), y - float(self.sy.eval(se))
        return se, tx * ex + ty * ey, -ty * ex + tx * ey, math.hypot(ex, ey)

    def frenet(self, x: float, y: float) -> FrenetResult:
        """`getFrenet`: nearest waypoint (all of them, every call), initial s from its index, three projection fixes"""
        r = FrenetResult()
        i = self.closest(x, y)
        self.closest_index = i
        cur = self._perp(x, y, self.approx_s(i))
        if cur is None:
            return r
        s, proj, d, dist = cur
        lim = self.wd / (2.0 * max(1, self.iter_max))
        for _ in range(self.iter_max):
            cs = float(self.normalized_s(s + proj))
            cand = self._perp(x, y, cs)
            if cand is None:
                return r
            p_clip = min(max(cand[1], -lim), lim)
            if abs(p_clip) <= abs(proj):
                s, d, proj, dist = cs, cand[2], p_clip, cand[3]
        r.valid, r.s, r.d, r.projection, r.distance_to_reference, r.closest_index = True, float(self.normalized_s(s)), d, proj, dist, i
        return r

    def frenet_odom(self, odom: Odom) -> Optional[FrenetOdom]:
        """one `/car_state/odom` -> `/car_state/frenet/odom` (None where the original publishes nothing)"""
        r = self.frenet(odom.x, odom.y)
        if not r.valid:
            return None
        tp = float(self.psi[r.closest_index])
        dpsi = odom.yaw - tp
        if self.twist_frame == "map":
            vs = odom.vx * math.cos(tp) + odom.vy * math.sin(tp)
            vd = -odom.vx * math.sin(tp) + odom.vy * math.cos(tp)
        else:
            vs = odom.vx * math.cos(dpsi) - odom.vy * math.sin(dpsi)
            vd = odom.vx * math.sin(dpsi) + odom.vy * math.cos(dpsi)
        return FrenetOdom(odom.stamp, r.s, r.d, vs, vd)

    def cartesian(self, s, d):
        """(x, y) of Frenet (s, d) on this converter's spline (a helper; the nodes have their own conversions)"""
        se = self.normalized_s(np.asarray(s, np.float64))
        dx, dy = self.sx.deriv(se), self.sy.deriv(se)
        n = np.hypot(dx, dy)
        return self.sx.eval(se) - np.asarray(d) * dy / n, self.sy.eval(se) + np.asarray(d) * dx / n
