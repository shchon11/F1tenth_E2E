"""`planning/planner_pkg` (HYU_WS 5398fba): the global trajectory publisher (lap counting) and the sector speed tuner,
ported to plain Python.

Ports
- `src/global_trajectory_publisher_node.cpp` -> `GlobalTrajectory`: the CSV as `/global_waypoints`, lap counting on
  `/car_state/odom` (`lap_min_speed_mps`, `lap_arm_distance_m`), lap progress, the `/global_waypoints_profiled`
  message (`msg/ProfiledWpntArray.msg` -> `LapInfo`)
- `src/lap_tracker.cpp` -> `LapTracker`; `src/lap_reference.cpp` -> `build_path_geometry`, `project_point_to_path`,
  `wrap_at_reference`; the parts of `src/trajectory_handover.cpp` the lap progress uses -> `build_handover_path`,
  `project_onto_handover_path`, `forward_handover_distance`
- `src/sector_tuner_node.cpp` + `src/sector_scaling.cpp` -> `SectorTuner` and the sector functions
  (`scale_at_index`, `lap_profile_index`, `blend_lap_boundary_speeds`, the validations)

Race configuration: `config/global_planner.yaml` (copied as `library/.../params/global_planner.yaml`) and
`config/race_strategy/head_to_head/sector_tuner.yaml` or `.../timetrials/sector_tuner.yaml` (copied as
`sector_tuner_head_to_head.yaml` / `sector_tuner_timetrials.yaml`; race_bringup's race_mode picks one).

API
    gt = GlobalTrajectory(csv_or_wpnts="allright_global_trajectory.csv", params=None)   # None: global_planner.yaml
    gt.wpnts                      /global_waypoints (the CSV, unchanged)
    info = gt.update(t, car_odom) one /car_state/odom message (~50 Hz): lap counting + lap progress; returns the
                                  current LapInfo, `info.lap_completed` True when this message completed a lap (the
                                  node then publishes /global_waypoints_profiled at once)
    info = gt.lap_info(t)         what the 10 Hz timer publishes on /global_waypoints_profiled
    tuner = SectorTuner(params=None, wpnts=None)   # params: load_ros_params("sector_tuner_head_to_head.yaml")
    w = tuner.scaled(info)        deliver one /global_waypoints_profiled message and return what
                                  /global_waypoints_scaled carries once the node has published (at once, or at its
                                  next 10 Hz tick); the last valid array while the node holds, the one-time empty
                                  array when the sector file does not fit the waypoints. Shared arrays: read only.
    tuner.on_profiled(info)       the callback alone: returns the array the node publishes immediately (lap or
                                  profile change, first valid output, or the one-time empty array when invalid), else None
    tuner.timer()                 the 10 Hz timer: the last valid scaled array, or None before one exists

Rates and publish behaviour (both nodes run 10 Hz wall timers, `publish_rate_hz: 10.0`)
- GlobalTrajectory publishes /global_waypoints and /global_waypoints_profiled at 10 Hz and once more immediately on a
  lap completion (inside the odom callback).
- SectorTuner recomputes ONLY when a profiled message arrives (so at ~10 Hz plus the lap-completion message); its own
  10 Hz timer republishes the last result. Integration: call `gt.update` per odom, and every 0.1 s
  `tuner.scaled(gt.lap_info(t))`; also when `update` returns `lap_completed`.
- The lap-stage profile (`lapProfileIndex`: number of `speed_change_laps` entries <= the current lap; [2, 7] -> lap 1
  profile 0, laps 2-6 profile 1, lap >= 7 profile 2) scales each waypoint by its sector's scale, blended linearly over
  +-10 waypoints at every sector start and across the CSV seam (last sector -> sector 0), each sector clamped to
  [0, global_limit]; ax is recomputed from the scaled speeds. Near the lap line the WHOLE speed array is blended
  between the two lap profiles: alpha = (progress + T) / 2T after the line, (progress - (L - T)) / 2T before it,
  T = lap_transition_length_m (2.5 m in both race files), quantised to the 10 Hz messages.
- The lap line is where the car is at its FIRST /car_state/odom (projected onto the raceline), not the CSV's s = 0;
  a lap counts when the reference-anchored s drops by more than half the track length while armed (speed >= 0.5 m/s
  and once >= 2 m from the line since the last count).

Waypoint count vs the sector files: the node checks the sectors against the incoming array at every recompute. Only
the final sector may say `end: -1`, resolved to N-1; every other boundary is an absolute waypoint index. Both race
files end with -1, so the HEAD CSV's 428 points are accepted (head_to_head: last sector 403..427 = 25 wp,
timetrials: 404..427 = 24) although the active head_to_head block was written for 423 points (the 08-27 race-day
CSV; the "426 waypoints" header belongs to a commented-out older block). The other boundaries are not moved, so on a
CSV with a different count they fall at other places on the track. A fixed final end != N-1 (or a last sector shorter
than 20 wp) fails validation: the node publishes ONE empty /global_waypoints_scaled and nothing else until a valid
message arrives (`scaled()` then returns that empty array). Example: the timetrials file on the 423-point race-day
CSV (last sector 404..422 = 19 wp). Checked against the car: the race-day 423-point CSV through the head_to_head file
reproduces the three recorded lap-stage profiles (tests/raceday_scaled_20260827.npz) to 1e-15 m/s in vx and 2e-13 in ax.

Differences from the original
- Clock: the lap times use the sim time `t` of `update` (the node used its wall clock).
- The learned-path feature and the CSV switch are not ported: the race configuration disables both
  (`learned_path_enabled: false`, so the feature is off for any race_mode; `switch_csv_path: ""`). The constructors
  raise NotImplementedError when a configuration enables them, and `SectorTuner` raises on a message with
  `handover_active` (only the switch produces it). The Switch sector profile is still parsed and validated, as the
  node does at start-up.
- CSV loading uses `common.read_wpnt_csv`; the node's checks are repeated (>= 4 rows, finite values, strictly
  increasing s_m, valid segments).
- Not ported: RViz markers, the /monitor/lap_info overlay (its numbers are `LapInfo.completed_laps`,
  `current_lap_time`, `last_lap_time`), the parameter services of the sector tuner (parameters fixed at construction),
  log messages, QoS (the last published array is `SectorTuner.topic`).
- The scaled array is computed vectorised; the per-index arithmetic and precedence (seam, then the first matching
  boundary, then the sector) are those of `scaleAtIndex`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .common import Odom, Wpnts, load_ros_params, read_wpnt_csv

INTERPOLATION_HALF_WIDTH = 10           # kInterpolationHalfWidth
MAX_SPEED_SCALING = 1.6                 # kMaxSpeedScaling
_MIN_SEGMENT = 1.0e-9                   # trajectory_handover kMinimumSegmentLength


# ---------------------------------------------------------------------------------------------------------- lap tracker
class LapTracker:
    """`planner_pkg::LapTracker`"""

    def __init__(self):
        self._started = False
        self._completed_laps = 0
        self._lap_start_time_s = 0.0
        self._previous_s: Optional[float] = None
        self._last_lap_time_s: Optional[float] = None

    def update(self, s: float, track_length: float, time_s: float, completion_enabled: bool = True) -> bool:
        if not math.isfinite(s) or not math.isfinite(track_length) or track_length <= 0.0 or \
                not math.isfinite(time_s):
            return False
        if not self._started:
            self._started = True
            self._lap_start_time_s = time_s
            self._previous_s = s
            return False
        if time_s < self._lap_start_time_s:
            self._lap_start_time_s = time_s
            self._previous_s = s
            return False
        if self._previous_s is None:
            self._previous_s = s
            return False
        completed = completion_enabled and self._previous_s - s > track_length / 2.0
        self._previous_s = s
        if not completed:
            return False
        self._last_lap_time_s = time_s - self._lap_start_time_s
        self._lap_start_time_s = time_s
        self._completed_laps += 1
        return True

    def rebase_on_next_sample(self) -> None:
        self._previous_s = None

    def started(self) -> bool:
        return self._started

    def completed_laps(self) -> int:
        return self._completed_laps

    def current_lap(self) -> int:
        return self._completed_laps + 1

    def current_lap_time(self, time_s: float) -> Optional[float]:
        if not self._started or not math.isfinite(time_s):
            return None
        return max(0.0, time_s - self._lap_start_time_s)

    def last_lap_time(self) -> Optional[float]:
        return self._last_lap_time_s


# ---------------------------------------------------------------------------------------------------------- path models
@dataclass
class PathGeometry:
    """`lap_reference.hpp::PathGeometry`: the OPEN polyline (no closing segment), track_length = its length"""
    x: np.ndarray
    y: np.ndarray
    cumulative_s: np.ndarray
    track_length: float


def build_path_geometry(x: np.ndarray, y: np.ndarray) -> PathGeometry:
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    if x.shape[0] < 2:
        raise ValueError("path geometry requires at least two points")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("path geometry contains a non-finite point")
    seg = np.hypot(np.diff(x), np.diff(y))
    if not np.all(np.isfinite(seg)) or np.any(seg <= 1.0e-9):
        raise ValueError("path geometry contains an invalid segment")
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    length = float(cum[-1])
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("path geometry has an invalid track length")
    return PathGeometry(x, y, cum, length)


def _segment_projection(qx, qy, sx, sy, ex, ey, min_sq_len):
    """per segment: ratio, squared distance (inf where skipped), squared length"""
    dx = ex - sx
    dy = ey - sy
    sq_len = dx * dx + dy * dy
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.clip(((qx - sx) * dx + (qy - sy) * dy) / sq_len, 0.0, 1.0)
    px = sx + ratio * dx
    py = sy + ratio * dy
    ex_ = qx - px
    ey_ = qy - py
    sq_d = ex_ * ex_ + ey_ * ey_
    skip = ~np.isfinite(sq_len) | (sq_len <= min_sq_len) | ~np.isfinite(sq_d)
    sq_d = np.where(skip, np.inf, sq_d)
    return ratio, sq_d, sq_len, px, py


@dataclass
class PathProjection:
    s: float = 0.0
    x: float = 0.0
    y: float = 0.0
    distance: float = 0.0


def project_point_to_path(qx: float, qy: float, path: PathGeometry) -> Optional[PathProjection]:
    """`projectPointToPath`: closest point over the open polyline's segments (first strictly smallest)"""
    if not math.isfinite(qx) or not math.isfinite(qy) or path.x.shape[0] < 2 or \
            not math.isfinite(path.track_length) or path.track_length <= 0.0:
        return None
    ratio, sq_d, sq_len, px, py = _segment_projection(qx, qy, path.x[:-1], path.y[:-1], path.x[1:], path.y[1:], 1.0e-18)
    j = int(np.argmin(sq_d))
    best = float(sq_d[j])
    if not math.isfinite(best):
        return None
    s = float(path.cumulative_s[j]) + float(ratio[j]) * math.sqrt(float(sq_len[j]))
    return PathProjection(s, float(px[j]), float(py[j]), math.sqrt(best))


def wrap_at_reference(s: float, reference_s: float, track_length: float) -> Optional[float]:
    if not math.isfinite(s) or not math.isfinite(reference_s) or not math.isfinite(track_length) or \
            track_length <= 0.0:
        return None
    wrapped = math.fmod(s - reference_s, track_length)
    if wrapped < 0.0:
        wrapped += track_length
    if wrapped >= track_length:
        wrapped = 0.0
    return wrapped


@dataclass
class HandoverPath:
    """`trajectory_handover.hpp::HandoverPath`: CLOSED path; length includes the last->first segment"""
    x: np.ndarray
    y: np.ndarray
    cumulative_s: np.ndarray
    length: float


def build_handover_path(w: Wpnts) -> Tuple[Optional[HandoverPath], str]:
    """`buildHandoverPath` on (x, y, psi, kappa, vx) of every waypoint; (None, reason) when invalid"""
    if len(w) < 2:
        return None, "path requires at least two points"
    cols = (w.x_m, w.y_m, w.psi_rad, w.kappa_radpm, w.vx_mps)
    if not all(np.all(np.isfinite(c)) for c in cols):
        return None, "path contains a non-finite point"
    x = w.x_m.astype(np.float64)
    y = w.y_m.astype(np.float64)
    seg = np.hypot(np.diff(x), np.diff(y))
    if not np.all(np.isfinite(seg)) or np.any(seg <= _MIN_SEGMENT):
        return None, "path contains a zero-length internal segment"
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    closing = math.hypot(float(x[0] - x[-1]), float(y[0] - y[-1]))
    if not math.isfinite(closing):
        return None, "path has a non-finite closing segment"
    length = float(cum[-1])
    if closing > _MIN_SEGMENT:
        length += closing
    if not math.isfinite(length) or length <= _MIN_SEGMENT:
        return None, "path has an invalid geometric length"
    return HandoverPath(x, y, cum, length), ""


@dataclass
class HandoverProjection:
    path_s: float = 0.0
    distance: float = 0.0
    segment_start_index: int = 0
    segment_ratio: float = 0.0


def project_onto_handover_path(qx: float, qy: float, path: HandoverPath) -> Optional[HandoverProjection]:
    """`projectOntoHandoverPath`: closest point over all segments including the closing one"""
    n = path.x.shape[0]
    if not math.isfinite(qx) or not math.isfinite(qy) or n < 2 or path.cumulative_s.shape[0] != n or \
            not math.isfinite(path.length) or path.length <= _MIN_SEGMENT:
        return None
    ex = np.roll(path.x, -1)
    ey = np.roll(path.y, -1)
    ratio, sq_d, sq_len, _, _ = _segment_projection(qx, qy, path.x, path.y, ex, ey, _MIN_SEGMENT * _MIN_SEGMENT)
    j = int(np.argmin(sq_d))
    best = float(sq_d[j])
    if not math.isfinite(best):
        return None
    s = float(path.cumulative_s[j]) + float(ratio[j]) * math.sqrt(float(sq_len[j]))
    if s >= path.length:
        s = 0.0
    return HandoverProjection(s, math.sqrt(best), j, float(ratio[j]))


def forward_handover_distance(from_s: float, to_s: float, path_length: float) -> Optional[float]:
    if not math.isfinite(from_s) or not math.isfinite(to_s) or not math.isfinite(path_length) or path_length <= 0.0:
        return None
    d = math.fmod(to_s - from_s, path_length)
    if d < 0.0:
        d += path_length
    if d >= path_length:
        d = 0.0
    return d


# ---------------------------------------------------------------------------------------------------------- global trajectory
@dataclass
class LapInfo:
    """`/global_waypoints_profiled` (planner_pkg/msg/ProfiledWpntArray) plus the lap overlay numbers"""
    stamp: float = 0.0
    profile_id: str = "Initial"
    current_lap: int = 1
    lap_tracking_valid: bool = False
    lap_progress_m: float = 0.0                 # closed-path distance travelled forward from the lap reference
    lap_reference_path_s_m: float = 0.0
    handover_active: bool = False
    handover_start_path_s_m: float = 0.0
    handover_length_m: float = 0.0
    handover_start_speed_mps: float = 0.0
    wpnts: Optional[Wpnts] = None
    # not in the message (the /monitor/lap_info overlay shows them)
    completed_laps: int = 0
    current_lap_time: Optional[float] = None
    last_lap_time: Optional[float] = None
    lap_completed: bool = False                 # set by `update` when that odom message completed a lap


#: declare_parameter defaults of global_trajectory_publisher_node (where the YAML is silent)
GLOBAL_TRAJECTORY_DEFAULTS = {
    "csv_path": "", "switch_csv_path": "", "switch_after_laps": 10, "cartesian_odom_topic": "/car_state/odom",
    "lap_reference_warn_distance_m": 1.0, "lap_min_speed_mps": 0.5, "lap_arm_distance_m": 2.0,
    "switch_common_path_length_m": 8.0, "switch_common_sample_interval_m": 0.1, "switch_position_tolerance_m": 0.05,
    "switch_heading_tolerance_rad": 0.05, "switch_curvature_tolerance_radpm": 0.10,
    "switch_projection_max_distance_m": 1.0, "switch_common_hold_s": 0.2,
    "avoidance_topic": "/planner/avoidance/otwpnts", "switch_avoidance_timeout_s": 0.5,
    "switch_avoidance_clear_hold_s": 0.2, "switch_allow_on_avoidance_stale": True,
    "switch_speed_transition_length_m": 5.0, "publish_rate_hz": 10.0, "frame_id": "map",
    "use_transient_local_qos": True, "publish_debug_markers": False, "race_mode": "legacy",
    "learned_path_enabled": False,
}


class GlobalTrajectory:
    """`global_trajectory_publisher_node` without the learned path and the CSV switch. See the module notes."""

    def __init__(self, csv_or_wpnts: Union[str, Wpnts] = "allright_global_trajectory.csv",
                 params: Optional[dict] = None, race_mode: Optional[str] = None):
        p = dict(GLOBAL_TRAJECTORY_DEFAULTS)
        p.update(load_ros_params("global_planner.yaml") if params is None else params)
        if race_mode is not None:                 # the launch file overrides race_mode
            p["race_mode"] = race_mode
        self.params = p
        if str(p["switch_csv_path"]) != "":
            raise NotImplementedError("switch_csv_path (CSV switch) is not ported; the race configuration leaves it empty")
        if bool(p["learned_path_enabled"]) and str(p["race_mode"]) == "head_to_head":
            raise NotImplementedError("the learned path is not ported; the race configuration disables it")
        self.lap_reference_warn_distance_m = float(p["lap_reference_warn_distance_m"])
        self.lap_min_speed_mps = float(p["lap_min_speed_mps"])
        self.lap_arm_distance_m = float(p["lap_arm_distance_m"])
        self.publish_rate_hz = float(p["publish_rate_hz"])
        if not math.isfinite(self.lap_reference_warn_distance_m) or self.lap_reference_warn_distance_m < 0.0:
            raise ValueError("lap_reference_warn_distance_m must be finite and non-negative")
        if not math.isfinite(self.lap_min_speed_mps) or self.lap_min_speed_mps < 0.0:
            raise ValueError("lap_min_speed_mps must be finite and non-negative")
        if not math.isfinite(self.lap_arm_distance_m) or self.lap_arm_distance_m <= 0.0:
            raise ValueError("lap_arm_distance_m must be finite and positive")

        w = read_wpnt_csv(csv_or_wpnts) if isinstance(csv_or_wpnts, str) else csv_or_wpnts.copy()
        if len(w) < 4:
            raise ValueError("CSV must contain at least 4 waypoint rows")
        for k in ("s_m", "d_m", "x_m", "y_m", "d_right", "d_left", "psi_rad", "kappa_radpm", "vx_mps", "ax_mps2"):
            if not np.all(np.isfinite(getattr(w, k))):
                raise ValueError(f"column {k}: not finite")
        if np.any(np.diff(w.s_m) <= 0.0):
            raise ValueError("s_m must be strictly increasing")
        self.wpnts = w
        self.path_geometry = build_path_geometry(w.x_m, w.y_m)
        self.track_length = self.path_geometry.track_length
        hp, err = build_handover_path(w)
        if hp is None:
            raise ValueError("failed to build handover path: " + err)
        self.handover_path = hp
        if self.lap_arm_distance_m * 2.0 >= self.track_length:
            raise ValueError("lap_arm_distance_m must be less than half of every trajectory length")
        self.reset()

    def reset(self) -> None:
        self.lap_tracker = LapTracker()
        self.lap_references_initialized = False
        self.cartesian_lap_reference: Optional[Tuple[float, float]] = None
        self.lap_reference: Optional[PathProjection] = None
        self.lap_handover_reference_s: Optional[float] = None
        self.lap_detection_armed = False
        self.lap_tracking_valid = False
        self.lap_progress_m = 0.0
        self.anchored_s: Optional[float] = None
        self._last_t: float = 0.0

    # ---------------------------------------------------------------- lap references
    def _initialize_lap_references(self, x: float, y: float) -> bool:
        ref = project_point_to_path(x, y, self.path_geometry)
        if ref is None:
            return False
        href = project_onto_handover_path(x, y, self.handover_path)
        if href is None:
            return False
        self.cartesian_lap_reference = (x, y)
        self.lap_reference = ref
        self.lap_handover_reference_s = href.path_s
        self.lap_references_initialized = True
        return True

    def _update_lap_progress_from_path_s(self, path_s: float) -> None:
        self.lap_tracking_valid = False
        if self.lap_handover_reference_s is None:
            return
        prog = forward_handover_distance(self.lap_handover_reference_s, path_s, self.handover_path.length)
        if prog is None:
            return
        self.lap_progress_m = prog
        self.lap_tracking_valid = True

    def _update_lap_progress(self, x: float, y: float) -> None:
        proj = project_onto_handover_path(x, y, self.handover_path)
        if proj is None:
            self.lap_tracking_valid = False
            return
        self._update_lap_progress_from_path_s(proj.path_s)

    # ---------------------------------------------------------------- callbacks
    def update(self, t: float, car_odom: Odom) -> LapInfo:
        """`onCartesianOdom` for one /car_state/odom message at sim time t"""
        self._last_t = float(t)
        x, y = float(car_odom.x), float(car_odom.y)
        completed = False
        if math.isfinite(x) and math.isfinite(y):
            speed = math.hypot(float(car_odom.vx), float(car_odom.vy))
            if math.isfinite(speed) and (self.lap_references_initialized or self._initialize_lap_references(x, y)):
                proj = project_point_to_path(x, y, self.path_geometry)
                if proj is not None:
                    anchored = wrap_at_reference(proj.s, self.lap_reference.s, self.track_length)
                    if anchored is not None:
                        self.anchored_s = anchored
                        self._update_lap_progress(x, y)
                        dist_ref = min(anchored, self.track_length - anchored)
                        if not self.lap_detection_armed and speed >= self.lap_min_speed_mps and \
                                dist_ref >= self.lap_arm_distance_m:
                            self.lap_detection_armed = True
                        completed = self.lap_tracker.update(anchored, self.track_length, float(t),
                                                            self.lap_detection_armed and
                                                            speed >= self.lap_min_speed_mps)
                        if completed:
                            self.lap_detection_armed = False
        info = self.lap_info(t)
        info.lap_completed = completed
        return info

    def lap_info(self, t: Optional[float] = None) -> LapInfo:
        """`publishWaypoints`: the /global_waypoints_profiled content (10 Hz timer)"""
        t = self._last_t if t is None else float(t)
        valid = self.lap_tracking_valid
        return LapInfo(
            stamp=self.wpnts.stamp, profile_id="Initial",
            current_lap=max(self.lap_tracker.current_lap(), 1),
            lap_tracking_valid=valid,
            lap_progress_m=self.lap_progress_m if valid else 0.0,
            lap_reference_path_s_m=(self.lap_handover_reference_s
                                    if valid and self.lap_handover_reference_s is not None else 0.0),
            handover_active=False, handover_start_path_s_m=0.0, handover_length_m=0.0, handover_start_speed_mps=0.0,
            wpnts=self.wpnts, completed_laps=self.lap_tracker.completed_laps(),
            current_lap_time=self.lap_tracker.current_lap_time(t), last_lap_time=self.lap_tracker.last_lap_time())

    timer = lap_info


# ---------------------------------------------------------------------------------------------------------- sector scaling
@dataclass
class Sector:
    start: int = 0
    end: int = 0
    scaling: float = 1.0
    scalings: List[float] = field(default_factory=list)


@dataclass
class Configuration:
    global_limit: float = 1.0
    sectors: List[Sector] = field(default_factory=list)

    def copy(self) -> "Configuration":
        return Configuration(self.global_limit, [Sector(s.start, s.end, s.scaling, list(s.scalings))
                                                 for s in self.sectors])


@dataclass
class LapSchedule:
    profile_count: int = 1
    change_laps: List[int] = field(default_factory=list)


def validate_lap_schedule(schedule: LapSchedule) -> Tuple[bool, str]:
    if schedule.profile_count == 0:
        return False, "n_lap_speed_profiles must be greater than zero"
    if len(schedule.change_laps) + 1 != schedule.profile_count:
        return False, "speed_change_laps must contain n_lap_speed_profiles - 1 entries"
    for i, lap in enumerate(schedule.change_laps):
        if lap < 2:
            return False, "speed_change_laps entries must be at least 2"
        if i > 0 and lap <= schedule.change_laps[i - 1]:
            return False, "speed_change_laps must be strictly increasing"
    return True, ""


def validate_lap_scalings(configuration: Configuration, schedule: LapSchedule) -> Tuple[bool, str]:
    ok, why = validate_lap_schedule(schedule)
    if not ok:
        return ok, why
    for i, sector in enumerate(configuration.sectors):
        if len(sector.scalings) > schedule.profile_count:
            return False, f"Sector{i}.scalings must contain at most n_lap_speed_profiles entries"
        for s in sector.scalings:
            if not math.isfinite(s) or s < 0.0 or s > MAX_SPEED_SCALING:
                return False, f"Sector{i}.scalings values must be finite and within [0, 1.6]"
    return True, ""


def lap_profile_index(current_lap: int, schedule: LapSchedule) -> int:
    """number of change laps <= max(current_lap, 1) (std::upper_bound)"""
    lap = max(int(current_lap), 1)
    return int(np.searchsorted(np.asarray(schedule.change_laps, dtype=np.int64), lap, side="right"))


def sector_scale_for_profile(sector: Sector, profile_index: int) -> float:
    if not sector.scalings:
        return sector.scaling
    return sector.scalings[min(profile_index, len(sector.scalings) - 1)]


def configuration_for_lap_profile(configuration: Configuration, profile_index: int) -> Configuration:
    selected = configuration.copy()
    for sector in selected.sectors:
        sector.scaling = sector_scale_for_profile(sector, profile_index)
    return selected


def validate_configuration(configuration: Configuration,
                           interpolation_half_width: int = INTERPOLATION_HALF_WIDTH) -> Tuple[bool, str]:
    gl = configuration.global_limit
    if not math.isfinite(gl) or gl < 0.0 or gl > MAX_SPEED_SCALING:
        return False, "global_limit must be finite and within [0, 1.6]"
    if not configuration.sectors:
        return False, "n_sectors must be greater than zero"
    if configuration.sectors[0].start != 0:
        return False, "Sector0.start must be zero"
    minimum = 2 * interpolation_half_width
    n = len(configuration.sectors)
    for i, sector in enumerate(configuration.sectors):
        name = f"Sector{i}"
        dynamic_last = i + 1 == n and sector.end == -1
        if sector.end == -1 and not dynamic_last:
            return False, name + ".end=-1 is only allowed for the final sector"
        if sector.start < 0 or (not dynamic_last and sector.end < sector.start):
            return False, name + " has an invalid inclusive index range"
        if not math.isfinite(sector.scaling) or sector.scaling < 0.0 or sector.scaling > MAX_SPEED_SCALING:
            return False, name + ".scaling must be finite and within [0, 1.6]"
        if not dynamic_last and sector.end - sector.start + 1 < minimum:
            return False, f"{name} must contain at least {minimum} waypoints for interpolation"
        if i > 0 and sector.start != configuration.sectors[i - 1].end + 1:
            return False, name + ".start must equal the previous sector end plus one"
    return True, ""


def validate_configuration_for_waypoints(configuration: Configuration, waypoint_count: int,
                                         interpolation_half_width: int = INTERPOLATION_HALF_WIDTH) -> Tuple[bool, str]:
    ok, why = validate_configuration(configuration, interpolation_half_width)
    if not ok:
        return ok, why
    if waypoint_count == 0:
        return False, "global waypoint array is empty"
    last_index = waypoint_count - 1
    resolved = configuration.copy()
    if resolved.sectors[-1].end == -1:
        resolved.sectors[-1].end = last_index
    if resolved.sectors[-1].end != last_index:
        return False, f"last sector end {resolved.sectors[-1].end} does not match final waypoint index {last_index}"
    minimum = 2 * interpolation_half_width
    for i, sector in enumerate(resolved.sectors):
        if sector.start > last_index or sector.end > last_index or sector.end < sector.start:
            return False, f"Sector{i} is outside waypoint index range [0, {last_index}]"
        if sector.end - sector.start + 1 < minimum:
            return False, f"Sector{i} must contain at least {minimum} waypoints for interpolation"
    return True, ""


def resolve_configuration_for_waypoints(configuration: Configuration, waypoint_count: int,
                                        interpolation_half_width: int = INTERPOLATION_HALF_WIDTH) -> Configuration:
    ok, why = validate_configuration_for_waypoints(configuration, waypoint_count, interpolation_half_width)
    if not ok:
        raise ValueError(why)
    resolved = configuration.copy()
    if resolved.sectors[-1].end == -1:
        resolved.sectors[-1].end = waypoint_count - 1
    return resolved


def effective_sector_scale(sector_scaling: float, global_limit: float) -> float:
    """std::clamp(sector_scaling, 0, global_limit)"""
    return 0.0 if sector_scaling < 0.0 else (global_limit if global_limit < sector_scaling else sector_scaling)


def _lerp(a, b, r):
    return a + r * (b - a)


def scale_at_index(index: int, waypoint_count: int, configuration: Configuration,
                   interpolation_half_width: int = INTERPOLATION_HALF_WIDTH) -> float:
    """`scaleAtIndex` (scalar, for reference and tests; `scales_for_configuration` is the vectorised form)"""
    if index >= waypoint_count:
        raise IndexError("waypoint index is outside the configured trajectory")
    if not configuration.sectors:
        raise ValueError("sector configuration is empty")
    eff = lambda i: effective_sector_scale(configuration.sectors[i].scaling, configuration.global_limit)  # noqa
    hw = interpolation_half_width
    if hw > 0:
        den = float(2 * hw)
        if index <= hw:
            return _lerp(eff(len(configuration.sectors) - 1), eff(0), float(index + hw) / den)
        if index >= waypoint_count - hw:
            return _lerp(eff(len(configuration.sectors) - 1), eff(0), float(index - waypoint_count + hw) / den)
        for i in range(1, len(configuration.sectors)):
            delta = index - configuration.sectors[i].start
            if delta < -hw or delta > hw:
                continue
            return _lerp(eff(i - 1), eff(i), float(delta + hw) / den)
    for i, sector in enumerate(configuration.sectors):
        if sector.start <= index <= sector.end:
            return eff(i)
    raise RuntimeError("validated sector configuration does not contain waypoint index")


def scales_for_configuration(waypoint_count: int, configuration: Configuration,
                             interpolation_half_width: int = INTERPOLATION_HALF_WIDTH) -> np.ndarray:
    """`scaleAtIndex` for every index 0..N-1 of a RESOLVED configuration"""
    n = int(waypoint_count)
    hw = int(interpolation_half_width)
    secs = configuration.sectors
    eff = np.array([effective_sector_scale(s.scaling, configuration.global_limit) for s in secs], dtype=np.float64)
    idx = np.arange(n, dtype=np.int64)
    out = np.full(n, np.nan)
    done = np.zeros(n, dtype=bool)
    if hw > 0:
        den = float(2 * hw)
        m = idx <= hw
        out[m] = eff[-1] + ((idx[m] + hw).astype(np.float64) / den) * (eff[0] - eff[-1])
        done |= m
        m = ~done & (idx >= n - hw)
        out[m] = eff[-1] + ((idx[m] - n + hw).astype(np.float64) / den) * (eff[0] - eff[-1])
        done |= m
        for i in range(1, len(secs)):
            delta = idx - secs[i].start
            m = ~done & (delta >= -hw) & (delta <= hw)
            out[m] = eff[i - 1] + ((delta[m] + hw).astype(np.float64) / den) * (eff[i] - eff[i - 1])
            done |= m
    for i, s in enumerate(secs):
        m = ~done & (idx >= s.start) & (idx <= s.end)
        out[m] = eff[i]
        done |= m
    if not done.all():
        raise RuntimeError("validated sector configuration does not contain waypoint index")
    return out


def blend_lap_boundary_speeds(source: np.ndarray, target: np.ndarray, alpha: float) -> Tuple[bool, str, Optional[np.ndarray]]:
    source = np.asarray(source, np.float64)
    target = np.asarray(target, np.float64)
    if source.shape[0] == 0 or target.shape[0] != source.shape[0]:
        return False, "lap transition speed arrays must be non-empty and equal in length", None
    if not math.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
        return False, "lap transition alpha must be finite and within [0, 1]", None
    if not (np.all(np.isfinite(source)) and np.all(source >= 0.0) and np.all(np.isfinite(target))
            and np.all(target >= 0.0)):
        return False, "lap transition contains a non-finite or negative speed", None
    return True, "", source + alpha * (target - source)


# ---------------------------------------------------------------------------------------------------------- sector tuner
def _param(params: dict, dotted: str, default):
    """a ROS 2 parameter by its dotted name, from nested YAML maps or flat 'a.b.c' keys"""
    if dotted in params:
        return params[dotted]
    node = params
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def _check_speed_scaling_descriptor(name: str, value: float) -> None:
    """speedScalingDescriptor: FloatingPointRange [0, 1.6] step 0.01 (declare_parameter throws otherwise)"""
    from .controller import check_parameter_range
    check_parameter_range(name, value, (0.0, MAX_SPEED_SCALING, 0.01))


#: declare_parameter defaults of sector_tuner_node (top level; per profile: global_limit 0.7, n_sectors 0 (an error),
#: SectorN.start 0, .end 0, .scaling 1.0, .scalings [])
SECTOR_TUNER_DEFAULTS = {
    "n_lap_speed_profiles": 1, "speed_change_laps": [], "lap_transition_length_m": 5.0, "publish_rate_hz": 10.0,
    "use_transient_local_qos": True, "publish_debug_markers": False, "handover_projection_max_distance_m": 1.0,
}


@dataclass
class ProfileConfiguration:
    profile_id: str
    configuration: Configuration
    n_sectors: int


class SectorTuner:
    """`sector_tuner_node`. See the module notes."""

    PROFILE_IDS = ("Initial", "Switch")

    def __init__(self, params: Optional[dict] = None, wpnts: Optional[Wpnts] = None):
        if params is None:
            params = load_ros_params("sector_tuner_head_to_head.yaml")
        params = {**SECTOR_TUNER_DEFAULTS, **params}
        self.params = params                             # effective: YAML over the declare_parameter defaults
        n_profiles = int(_param(params, "n_lap_speed_profiles", 1))
        if n_profiles <= 0:
            raise ValueError("n_lap_speed_profiles must be greater than zero")
        self.lap_schedule = LapSchedule(n_profiles, [int(v) for v in _param(params, "speed_change_laps", [])])
        ok, why = validate_lap_schedule(self.lap_schedule)
        if not ok:
            raise ValueError("Invalid lap speed schedule: " + why)
        self.profiles: Dict[str, ProfileConfiguration] = {pid: self._declare_profile(pid) for pid in self.PROFILE_IDS}
        self.lap_transition_length_m = float(_param(params, "lap_transition_length_m", 5.0))
        if not math.isfinite(self.lap_transition_length_m) or self.lap_transition_length_m <= 0.0:
            raise ValueError("lap_transition_length_m must be finite and positive")
        self.publish_rate_hz = float(_param(params, "publish_rate_hz", 10.0))
        self.handover_projection_max_distance_m = float(_param(params, "handover_projection_max_distance_m", 1.0))
        if not math.isfinite(self.handover_projection_max_distance_m) or self.handover_projection_max_distance_m <= 0:
            raise ValueError("handover_projection_max_distance_m must be finite and positive")
        self.default_wpnts = wpnts
        self.reset()

    def _declare_profile(self, profile_id: str) -> ProfileConfiguration:
        pre = profile_id + "."
        gl = float(_param(self.params, pre + "global_limit", 0.7))
        _check_speed_scaling_descriptor(pre + "global_limit", gl)
        n = int(_param(self.params, pre + "n_sectors", 0))
        if n <= 0:
            raise ValueError(profile_id + ".n_sectors must be greater than zero")
        sectors = []
        for i in range(n):
            sp = f"{pre}Sector{i}."
            sc = float(_param(self.params, sp + "scaling", 1.0))
            _check_speed_scaling_descriptor(sp + "scaling", sc)
            sectors.append(Sector(int(_param(self.params, sp + "start", 0)), int(_param(self.params, sp + "end", 0)),
                                  sc, [float(v) for v in (_param(self.params, sp + "scalings", []) or [])]))
        cfg = Configuration(gl, sectors)
        ok, why = validate_configuration(cfg)
        if not ok:
            raise ValueError(f"Invalid {profile_id} sector configuration: {why}")
        ok, why = validate_lap_scalings(cfg, self.lap_schedule)
        if not ok:
            raise ValueError(f"Invalid {profile_id} lap scaling configuration: {why}")
        return ProfileConfiguration(profile_id, cfg, n)

    def reset(self) -> None:
        self.current_profile_id = ""
        self.current_lap = 0
        self.lap_tracking_valid = False
        self.lap_progress_m = 0.0
        self.handover_active = False
        self.original: Optional[Wpnts] = None
        self.have_scaled = False
        self.output_invalidated = False
        self.scaled_wpnts: Optional[Wpnts] = None
        self.initial_scaled_wpnts: Optional[Wpnts] = None
        self.active_lap_profile_index = 0
        self.active_configuration: Optional[Configuration] = None
        self.topic: Optional[Wpnts] = None               # what /global_waypoints_scaled carries (last message)
        self.last_error = ""
        self.last_alpha: Optional[float] = None         # lap transition blend of the last recompute (None: no blend)
        self._cache_key = None
        self._cache: Dict[Tuple[str, int], Tuple[bool, str, Optional[np.ndarray], Optional[Configuration]]] = {}
        self._path_cache = (None, None, "")

    # ---------------------------------------------------------------- pieces
    def _publish(self, w: Wpnts) -> Wpnts:
        self.topic = w
        return w

    def _invalidate(self, reason: str) -> Optional[Wpnts]:
        self.have_scaled = False
        self.last_error = reason
        out = None
        if not self.output_invalidated:
            out = self._publish(Wpnts.empty(0, stamp=self.original.stamp if self.original is not None else 0.0))
            self.output_invalidated = True
        return out

    def _path_length(self) -> Tuple[Optional[float], str]:
        if self._path_cache[0] is not self.original:
            hp, err = build_handover_path(self.original)
            self._path_cache = (self.original, hp.length if hp is not None else None, err)
        return self._path_cache[1], self._path_cache[2]

    def _profile_speeds(self, profile: ProfileConfiguration, idx: int):
        """buildLapProfileSpeeds: (ok, reason, speeds, resolved configuration), cached per waypoint array"""
        if self._cache_key is not self.original:
            self._cache_key = self.original
            self._cache = {}
        key = (profile.profile_id, idx)
        if key not in self._cache:
            w = self.original
            cfg = configuration_for_lap_profile(profile.configuration, idx)
            ok, why = validate_configuration_for_waypoints(cfg, len(w))
            if not ok:
                self._cache[key] = (False, why, None, None)
            else:
                cfg = resolve_configuration_for_waypoints(cfg, len(w))
                bad = ~np.isfinite(w.x_m) | ~np.isfinite(w.y_m) | ~np.isfinite(w.kappa_radpm) | \
                    ~np.isfinite(w.vx_mps) | (w.vx_mps < 0.0)
                if bad.any():
                    i = int(np.argmax(bad))
                    self._cache[key] = (False, f"waypoint {i} has invalid speed-profile data", None, None)
                else:
                    self._cache[key] = (True, "", w.vx_mps * scales_for_configuration(len(w), cfg), cfg)
        return self._cache[key]

    def _recompute(self) -> Tuple[bool, Optional[Wpnts]]:
        """`recomputeScaledWaypoints`: (success, array published by an invalidation)"""
        if self.original is None:
            return False, None
        profile = self.profiles.get(self.current_profile_id)
        if profile is None:
            return False, self._invalidate("unknown profile_id")
        sel = lap_profile_index(self.current_lap, self.lap_schedule)
        ok, why, current, sel_cfg = self._profile_speeds(profile, sel)
        if not ok:
            return False, self._invalidate(why)
        output = current
        self.last_alpha = None
        length, err = self._path_length()
        if length is None:
            return False, self._invalidate("invalid lap transition path: " + err)
        T = self.lap_transition_length_m
        if 2.0 * T >= length:
            return False, self._invalidate("lap_transition_length_m must be less than half the path length")
        if self.lap_tracking_valid:
            prog = self.lap_progress_m
            if not (math.isfinite(prog) and prog >= 0.0 and prog < length):
                if self.have_scaled:
                    return False, None                  # hold the last valid profile
            else:
                source = target = sel
                alpha = 0.0
                in_transition = False
                if prog <= T and self.current_lap > 1:
                    source = lap_profile_index(self.current_lap - 1, self.lap_schedule)
                    alpha = (prog + T) / (2.0 * T)
                    in_transition = source != target
                if not in_transition and prog >= length - T and self.current_lap < 0xFFFFFFFF:
                    target = lap_profile_index(self.current_lap + 1, self.lap_schedule)
                    alpha = (prog - (length - T)) / (2.0 * T)
                    in_transition = source != target
                if in_transition:
                    transition_error = ""
                    src = tgt = None
                    if source != sel:
                        ok_s, why_s, src, _ = self._profile_speeds(profile, source)
                        if not ok_s:
                            transition_error = why_s
                            if self.have_scaled:
                                return False, None
                    else:
                        src = current
                    if not transition_error:
                        if target != sel:
                            ok_t, why_t, tgt, _ = self._profile_speeds(profile, target)
                            if not ok_t:
                                transition_error = why_t
                                if self.have_scaled:
                                    return False, None
                        else:
                            tgt = current
                    if not transition_error:
                        a = 0.0 if alpha < 0.0 else (1.0 if 1.0 < alpha else alpha)
                        ok_b, why_b, blended = blend_lap_boundary_speeds(src, tgt, a)
                        if not ok_b:
                            if self.have_scaled:
                                return False, None
                        else:
                            output = blended
                            self.last_alpha = a
        # scaled_waypoints_ = original with the new speeds; (applySpeedHandover: handover never active here)
        w = self.original
        n = len(w)
        nxt = (np.arange(n) + 1) % n
        dist = np.hypot(w.x_m[nxt] - w.x_m, w.y_m[nxt] - w.y_m)
        v = np.asarray(output, np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            ax = np.where(dist > 1.0e-9, (v[nxt] * v[nxt] - v * v) / (2.0 * dist), 0.0)
        self.scaled_wpnts = w.with_(vx_mps=v, ax_mps2=ax)
        self.active_lap_profile_index = sel
        self.active_configuration = sel_cfg
        if self.current_profile_id == "Initial":
            self.initial_scaled_wpnts = self.scaled_wpnts
        self.have_scaled = True
        self.output_invalidated = False
        self.last_error = ""
        return True, None

    # ---------------------------------------------------------------- callbacks
    def on_profiled(self, info: LapInfo) -> Optional[Wpnts]:
        """`onProfiledWaypoints`: returns the array published immediately, or None"""
        if info.handover_active:
            raise NotImplementedError("speed handover (CSV switch) is not ported")
        incoming_lap = max(int(info.current_lap), 1)
        profile_changed = self.current_profile_id != "" and self.current_profile_id != info.profile_id
        lap_changed = self.current_lap != 0 and self.current_lap != incoming_lap
        handover_state_changed = self.handover_active != info.handover_active
        had_valid_output = self.have_scaled
        if lap_changed and not info.lap_tracking_valid and had_valid_output and not profile_changed:
            return None                                  # hold the lap's profile while the metadata is invalid
        self.current_profile_id = info.profile_id
        self.current_lap = incoming_lap
        self.lap_tracking_valid = bool(info.lap_tracking_valid)
        self.lap_progress_m = float(info.lap_progress_m)
        self.handover_active = bool(info.handover_active)
        wp = info.wpnts if info.wpnts is not None else self.default_wpnts
        if wp is None:
            raise ValueError("LapInfo.wpnts is None and no default waypoints were given")
        self.original = wp
        if self.current_profile_id not in self.profiles:
            return self._invalidate("profile_id must be Initial or Switch")
        ok, published = self._recompute()
        if not ok:
            return published
        if profile_changed or lap_changed or handover_state_changed or not had_valid_output:
            return self._publish(self.scaled_wpnts)
        return None

    def timer(self) -> Optional[Wpnts]:
        """`publishScaledWaypoints` from the 10 Hz timer"""
        if not self.have_scaled:
            return None
        return self._publish(self.scaled_wpnts)

    def scaled(self, lap_info: LapInfo) -> Wpnts:
        """deliver `lap_info` and return what /global_waypoints_scaled carries afterwards (the arrays are shared:
        do not modify them). Empty Wpnts when nothing valid was ever published."""
        self.on_profiled(lap_info)
        if self.have_scaled:
            return self._publish(self.scaled_wpnts)
        return self.topic if self.topic is not None else Wpnts.empty(0)
