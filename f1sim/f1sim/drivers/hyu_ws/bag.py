"""Reading the team's race bags (rosbag2 sqlite3, CDR) for the stack's own topics, with no ROS installed.

The competition bags (`real_data/01_competition_0826-0827_map08x23/*`, 2026-08-26..27) were recorded while HYU_WS ran
(every one has `/before_allright_controller/future_position`, survey 1.6). Besides the car topics the generic reader
(`f1sim.bag_profile.bagio`) decodes, they carry the stack's messages: `/global_waypoints(_scaled)` (f110_msgs/WpntArray),
`/local_waypoints`, `/state` (std_msgs/String), `/perception/obstacles` (f110_msgs/ObstacleArray, HYU's extended
Obstacle), `/car_state/frenet/odom`, `/car_state/pose`. Each decoder checks that it consumed the whole payload, so a
message layout that differs from the commit's .msg files is refused instead of read wrong.
"""
from __future__ import annotations

import struct
from typing import Dict, List, Optional, Tuple

import numpy as np

from ...bag_profile import bagio as B
from . import common as C

#: the competition bags on this machine
BAGS = "/home/shchon11/F1tenth_E2E/real_data/01_competition_0826-0827_map08x23"
RACE_BAG = BAGS + "/20260827-115713_map08x23_v9.2_161s_fastest-longest"


class _Cur(B.CDR):
    def u8(self) -> int:
        v = self.b[self.o]
        self.o += 1
        return int(v)

    def boolean(self) -> bool:
        return bool(self.u8())

    def done(self) -> bool:
        return len(self.b) - self.o < 4          # trailing padding only


def dec_wpnt_array(b: bytes) -> Tuple[float, C.Wpnts]:
    r = _Cur(b)
    st, _ = r.header()
    n = r.u32()
    rows = np.zeros((n, 11))
    for i in range(n):
        rows[i, 0] = r.i32()
        rows[i, 1:] = r.f64(10)
    if not r.done():
        raise ValueError("WpntArray: payload longer than the commit's layout")
    w = C.Wpnts(*[rows[:, k] for k in range(11)], stamp=st)
    return st, w


def dec_obstacle_array(b: bytes) -> Tuple[float, List[C.Obstacle]]:
    r = _Cur(b)
    st, _ = r.header()
    n = r.u32()
    out = []
    for _ in range(n):
        o = C.Obstacle()
        o.id = r.i32()
        o.s_start, o.s_end, o.d_right, o.d_left = r.f64(4)
        o.is_actually_a_gap = r.boolean()
        o.s_center, o.d_center, o.size, o.vs, o.vd = r.f64(5)
        o.is_static = r.boolean()
        o.is_visible = r.boolean()
        o.theta, o.extent_1, o.extent_2 = r.f64(3)
        o.geometry_type = r.u8()
        o.lidar_x, o.lidar_y = r.f64(2)
        o.lidar_position_valid = r.boolean()
        o.nominal_center_x, o.nominal_center_y, o.nominal_theta, o.nominal_fit_confidence = r.f64(4)
        o.nominal_fit_valid = r.boolean()
        o.odom_x, o.odom_y = r.f64(2)
        o.odom_position_valid = r.boolean()
        out.append(o)
    if not r.done():
        raise ValueError("ObstacleArray: payload longer than the commit's layout")
    return st, out


def dec_frenet_odom(b: bytes):
    st, x, y, _yaw, vx, vy, _wz = B.dec_odom(b)
    return st, x, y, vx, vy


def open_bag(path: str = RACE_BAG):
    return B.open_bag(path)


def read_series(bag, topic: str, decoder) -> List[tuple]:
    """[(t, *decoded)] sorted by record time t [s from bag start]"""
    out = []
    for _n, t, b in bag.iter_raw([topic]):
        try:
            out.append((t,) + tuple(decoder(b)))
        except (struct.error, ValueError, IndexError):
            continue
    out.sort(key=lambda x: x[0])
    return out


def read_states(bag) -> List[Tuple[float, str]]:
    return [(t, C.parse_state(s)) for t, s in read_series(bag, "/state", lambda b: (B.dec_string(b),))]


def distinct_waypoint_sets(bag, topic: str) -> List[Tuple[float, C.Wpnts]]:
    """every distinct array published on `topic` (by content), with the first time it appeared"""
    out, seen = [], set()
    for t, st, w in read_series(bag, topic, dec_wpnt_array):
        key = (len(w), round(float(w.vx_mps.sum()), 6), round(float(w.x_m.sum()), 6))
        if key in seen:
            continue
        seen.add(key)
        out.append((t, w))
    return out


def lap_log(bag) -> List[Tuple[float, int, float]]:
    """(t, lap, lap time) from global_trajectory_publisher's rosout lines 'Completed lap N in X s'"""
    import re
    out = []
    pat = re.compile(r"Completed lap (\d+) in ([0-9.]+) s")
    for _n, t, b in bag.iter_raw(["/rosout"]):
        try:
            r = _Cur(b)
            r.i32(); r.u32()            # stamp
            r.u8()                      # level
            r.o += 0
            name = r.string()
            msg = r.string()
        except Exception:
            continue
        m = pat.search(msg)
        if m and "global_trajectory" in name:
            out.append((t, int(m.group(1)), float(m.group(2))))
    out.sort()
    return out
