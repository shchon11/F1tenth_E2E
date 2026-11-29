"""What HYU_WS needs per course: the raceline CSV (in the simulator's map frame) and the sector speed multipliers.

IFAC 2026 (`kr26-hall`, the simulator's `real:korea26_scan`): the team's own files. The race-day MCL map
`allright_map` (HYU_WS `perception/monte_carlo_localization/maps/allright_map.png`, 167 x 451 cells at 0.05 m, origin
(-6.97, -3.0)) is the `/map` in every competition bag of 2026-08-26/27 (same size, origin and cells), and
`korea26_scan` was rebuilt from the 08-27 bag's scans in another frame. Registered 2026-11-29 by matching the two
lane outlines (free-space IoU, then point-to-point ICP on the lane edges): rotation +3.0779 deg, translation
(+1.45236, -6.49219) m, scale 1.00 (0.99 / 1.01 were worse); lane-edge residual median 4.2 cm, IoU 0.933; the race
bag's scans placed at its MCL poses land on the korea26_scan walls at a median 5.4 cm (on the bag map 4.6 cm).
So the team's CSVs are used as they are, moved by that rigid transform:
  - "race_day" (default): the 423-point line the stack published on `/global_waypoints` in the 08-26 02:59 qualifying
    and the 08-27 11:16 / 11:57 bags (copied from the 08-27 11:57 bag into
    `trajectories/allright_global_trajectory_20260827_423pt.csv`); the head_to_head sector file of commit 5398fba
    (its sectors end at index 402/-1 and it says "ALLRIGHT MAP") applied to it reproduces the scaled profiles of that
    bag (checked in tests/test_course.py).
  - "head": `planner_pkg/trajectories/global_trajectory.csv` of commit 5398fba (428 points; the line of the 08-26
    evening bags; committed 13:35, after the race).
Every other course: a line generated with the team's global planner settings (`global_line.py`,
`trajectories/<course>_mincurv_iqp.csv`). Its sector multipliers are not the team's (they are per waypoint index of
the IFAC line): the head_to_head lap stages (laps 1 / 2-6 / 7+) each get one multiplier, the median of that stage's
multipliers on the IFAC race-day line (0.889, 0.960, 1.066).
"""
from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np

from . import common as C

#: allright_map frame -> korea26_scan frame: p_k26 = R(yaw) p_allright + t
ALLRIGHT_TO_KR26 = {"yaw_deg": 3.077887959546186, "tx": 1.45235703, "ty": -6.49219118}
STAGE_MEDIANS = (0.889, 0.960, 1.066)       # medians of the race-day scaled / raw vx per stage (08-27 11:57 bag)

ORIGINAL = {
    "kr26-hall": {
        "race_day": "allright_global_trajectory_20260827_423pt.csv",
        "head": "allright_global_trajectory.csv",
    },
}
#: race_mode -> the sector file `sqp_planning.launch.py` loads (config/race_strategy/<race_mode>/sector_tuner.yaml)
SECTOR_FILES = {"head_to_head": "sector_tuner_head_to_head.yaml", "timetrials": "sector_tuner_timetrials.yaml"}


def transform(w: C.Wpnts, yaw_deg: float, tx: float, ty: float) -> C.Wpnts:
    a = math.radians(yaw_deg)
    c, s = math.cos(a), math.sin(a)
    x = c * w.x_m - s * w.y_m + tx
    y = s * w.x_m + c * w.y_m + ty
    return w.with_(x_m=x, y_m=y, psi_rad=C.wrap_angle(w.psi_rad + a))


def uniform_sector_params(n_wpnts: int, medians=STAGE_MEDIANS, base: Optional[dict] = None) -> dict:
    """the head_to_head sector file's structure with one sector covering the line and one multiplier per lap stage"""
    p = dict(base or C.load_ros_params("sector_tuner_head_to_head.yaml"))
    init = dict(p["Initial"])
    for k in [k for k in init if k.startswith("Sector")]:
        del init[k]
    init["n_sectors"] = 1
    init["Sector0"] = {"start": 0, "end": -1, "scaling": 1.0, "scalings": [float(m) for m in medians]}
    p["Initial"] = init
    p["generated_note"] = "one sector, per-stage medians of the IFAC race-day multipliers (course.py)"
    return p


def line_for(course_id: str, version: str = "race_day", race_mode: str = "head_to_head"):
    """(Wpnts in the simulator frame, sector-tuner params, provenance dict) for a course. On the team's own lines the
    sector file is the race mode's (the timetrials file was written for the 428-point line: on the 423-point race-day
    line its last sector is shorter than the node's 20-waypoint minimum and the node publishes nothing)"""
    if course_id in ORIGINAL:
        csv = ORIGINAL[course_id][version]
        sec = SECTOR_FILES[race_mode]
        w = transform(C.read_wpnt_csv(csv), **ALLRIGHT_TO_KR26)
        return w, C.load_ros_params(sec), {"line": csv, "sectors": sec, "frame": "allright_map -> korea26_scan",
                                            "transform": dict(ALLRIGHT_TO_KR26), "source": "team"}
    csv = C.lib_path("trajectories", f"{course_id}_mincurv_iqp.csv")
    if not os.path.exists(csv):
        raise FileNotFoundError(f"HYU_WS: no raceline for course {course_id!r} (python -m f1sim.drivers.hyu_ws.global_line "
                                f"{course_id})")
    w = C.read_wpnt_csv(csv)
    return w, uniform_sector_params(len(w)), {"line": os.path.basename(csv), "sectors": "uniform per stage",
                                              "frame": "simulator", "source": "generated (team settings)"}


def course_of_track(track_name: str) -> Optional[str]:
    """the library course whose track is `track_name` (the simulator's map name, with or without +smooth)"""
    from ...server.library import Library
    base = track_name.replace("+smooth", "")
    for c in Library().courses:
        if c["track"].replace("+smooth", "") == base:
            return c["id"]
    # exam / held-out variants of a course's map (e.g. +hose23) drive that course's line
    for c in Library().courses:
        t = c["track"].replace("+smooth", "")
        if base.startswith(t):
            return c["id"]
    return None
