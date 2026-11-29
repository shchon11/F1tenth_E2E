"""HYU_WS behaviour state machine (`planning/hyu_state_machine`, commit 5398fba) in plain Python.

Ports, function by function:
  src/state_machine_node.cpp   -> `StateMachine` (the 40 Hz node: input freshness, path-epoch sync, conditions,
                                  Global Rejoin latch + speed cap, SQP gating, stuck/recovery bookkeeping,
                                  static-avoidance context, /local_waypoints, /state, /trailing/target)
  src/state_machine_core.cpp   -> `transition`
  src/condition_evaluator.cpp  -> `evaluate_conditions`, `nearest_blocking_obstacle`, `avoidance_available`, ...
  src/path_selector.cpp        -> `make_global_local_path`, `make_overtake_local_path_with_reason` (fusion with
                                  entry/exit smoothstep blends, sqrt(a_lat/|kappa|) and forward-acceleration speed
                                  re-limit), `evaluate_candidate_d_at_ego`, `select_path_for_state`
  src/stuck_detector.cpp       -> `StuckDetector`
  src/recovery_rejoin.cpp      -> `recovery_rejoin_frame_satisfied`, `update_rejoin_debounce`
  src/overtake_context.cpp     -> `begin_overtake_context`, `advance_overtake_context`,
                                  `evaluate_overtake_entry_transition`
  src/input_readiness.cpp      -> `evaluate_readiness`
  src/observability.cpp        -> `diagnostic_level`, `STATE_COLORS` (markers dropped)

API
---
    sm = StateMachine()                      # config/state_machine.yaml + the race launch overrides
    sm = StateMachine(params=dict, overrides=dict, race_launch=True)
    sm.params                                # the effective parameter dict (C++ defaults <- YAML <- launch <- overrides)

    # inputs, one setter per subscription; `t` = sim time the message is received [s]
    sm.on_global_waypoints(w: Wpnts, t)      # global_waypoints_topic = /global_waypoints_scaled (sector-scaled vx)
    sm.on_frenet_odom(f: FrenetOdom, t)      # frenet_odom_topic = /car_state/frenet/odom_path_synchronized
    sm.on_map_odom(o: Odom, t)               # map_odom_topic = /car_state/odom (only its yaw is read)
    sm.on_obstacles(a: ObstacleArray, t)     # /perception/obstacles
    sm.on_avoidance(p: OTWpnts, t)           # /planner/avoidance/otwpnts
    sm.update(t, global_waypoints=..., frenet_odom=..., map_odom=..., obstacles=..., avoidance=...)  # all at once

    state, local, trailing = sm.step(t)      # one timer callback; call it at params["publish_rate_hz"] (40 Hz)
        state    : current state (one of common.STATES); `/state` carries state_topic_string(state)
        local    : Wpnts published on /local_waypoints this cycle (n_local_waypoints = 80 points of the scaled path
                   in GB_TRACK/TRAILING, speed-capped to global_rejoin_fallback_speed_mps while the Global Rejoin
                   latch is on; the SQP-fused window in STATIC_AVOIDANCE, or the global window if fusion fails
                   while near the line; an EMPTY array in REACTIVE_RECOVERY), or None when the node published
                   nothing this cycle (stale/missing input, failed path) -- then the controller keeps its previous
                   message, as on the car (its own /local_waypoints timeout is 5 s)
        trailing : ObstacleArray for /trailing/target (0 or 1 obstacle), None when nothing was published
    sm.diag                                  # `Diagnostics` of the last cycle: state, trailing_reason, blocker_kind,
                                             # selected_path_source, last_transition_reason, conditions, stuck/recovery
                                             # counters, readiness/failure reasons, diagnostic level, ...

Path-epoch sync (require_path_epoch_sync: true in the YAML): the Frenet odometry is accepted only when its stamp
equals the stamp of the active global path, exactly as the converter's `/car_state/frenet/odom_path_synchronized`
(stamp = the global path's epoch stamp; `/global_waypoints_scaled` copies the header of `/global_waypoints`).
Feed `synchronized_frenet(fo, path_stamp)` or set overrides={"require_path_epoch_sync": False}. Message ages are
measured from the receive time `t` given to the setter (the node uses the steady-clock receive time, not stamps).

Rate: the original is a 40 Hz wall timer (publish_rate_hz). `step` is one tick; `sm.period_s` = 1/publish_rate_hz.

Integration notes: OTWpnts.last_switch_time must be in sim seconds (0 = never switched; spline_switch_hysteresis_s is
0.0 in the YAML anyway); the SQP path's s must be on the scaled path's s (the node fuses on the global s-grid).

Messages are treated as immutable once handed over (as ROS ConstSharedPtr); outputs are fresh objects.

Differences from the original
-----------------------------
1. Clocks: the steady clock (input ages, stuck detector, recovery dwell) and ROS now() (SQP switch hysteresis,
   output stamps) are both the sim time `t` passed to `step`; receive times are the `t` passed to the setters.
2. No ROS: subscriptions/publishers become setters and the return value of `step`; the caller runs the timer.
3. Dropped: RViz markers (publish_debug_markers is false in the race anyway), the /diagnostics publisher and its
   2 Hz timer, runtime parameter changes (on_set_parameters), log lines. The diagnostic snapshot the node keeps
   is `sm.diag` (plus `diagnostic_level`, the OK/WARN/ERROR the /diagnostics status would carry).
4. Odometry orientation arrives as `Odom.yaw`; it is wrapped to (-pi, pi] like the quaternion atan2.
5. Stamps (path-epoch sync, OTWpntArray.last_switch_time) are compared/split at nanosecond resolution like
   builtin_interfaces/Time; floats otherwise.
6. Parameter values are coerced to the C++ declared types instead of ROS's typed-parameter errors; launch-only
   arguments the node never declares (use_sim_time, disparity_base_frame) are ignored.
7. hypot: numpy/libm for vectors, Python's math.hypot for scalars (may differ from std::hypot in the last ulp).
8. Identical calls inside one cycle (the global window, the SQP fusion without entry blend, the candidate d at
   ego) are computed once and reused; results are the same as recomputing.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import numpy as np

from .common import (GB_TRACK, REACTIVE_RECOVERY, STATES, STATIC_AVOIDANCE, TRAILING, WPNT_FIELDS, FrenetOdom,
                     Obstacle, ObstacleArray, Odom, OTWpnts, Wpnts, load_ros_params, state_topic_string)

# ---------------------------------------------------------------------------------------------------------- enums
TIMETRIALS, HEAD_TO_HEAD = "timetrials", "head_to_head"
TR_NONE, TR_OPPONENT, TR_STATIC = "NONE", "OPPONENT", "STATIC"            # TrailingReason
STUCK_NONE, STUCK_STATIC, STUCK_OPPONENT = "NONE", "STATIC_OBSTACLE", "OPPONENT"   # StuckCause
DIAG_OK, DIAG_WARN, DIAG_ERROR = 0, 1, 2                                   # diagnostic_msgs levels

#: observability.cpp stateColor (r, g, b)
STATE_COLORS = {GB_TRACK: (0.0, 1.0, 0.0), TRAILING: (0.0, 0.0, 1.0), STATIC_AVOIDANCE: (1.0, 1.0, 0.0),
                REACTIVE_RECOVERY: (1.0, 0.0, 1.0)}


class Cause:
    """TransitionCause"""
    STAY_GLOBAL = "STAY_GLOBAL"
    TIMETRIALS_FORCES_GLOBAL = "TIMETRIALS_FORCES_GLOBAL"
    OPPONENT_BLOCKING = "OPPONENT_BLOCKING"
    STATIC_TRAILING_SELECTED = "STATIC_TRAILING_SELECTED"
    STATIC_SPLINE_SELECTED = "STATIC_SPLINE_SELECTED"
    STATIC_WAITING_FOR_SPLINE = "STATIC_WAITING_FOR_SPLINE"
    STATIC_SPLINE_LOST_TRAILING = "STATIC_SPLINE_LOST_TRAILING"
    STUCK_RECOVERY_SELECTED = "STUCK_RECOVERY_SELECTED"
    GLOBAL_REJOINED = "GLOBAL_REJOINED"
    STAY_TRAILING = "STAY_TRAILING"
    STAY_STATIC_AVOIDANCE = "STAY_STATIC_AVOIDANCE"
    HOLD_STATIC_AVOIDANCE_NO_SAFE_PATH = "HOLD_STATIC_AVOIDANCE_NO_SAFE_PATH"
    STAY_REACTIVE_RECOVERY = "STAY_REACTIVE_RECOVERY"
    RECOVERY_GLOBAL_REJOIN_READY = "RECOVERY_GLOBAL_REJOIN_READY"
    FORCED_STATE = "FORCED_STATE"
    STATIC_AVOIDANCE_COMPLETED_GLOBAL_REJOIN = "STATIC_AVOIDANCE_COMPLETED_GLOBAL_REJOIN"
    GLOBAL_REJOIN_SPLINE_SELECTED = "GLOBAL_REJOIN_SPLINE_SELECTED"
    GLOBAL_REJOIN_DIRECT_GLOBAL = "GLOBAL_REJOIN_DIRECT_GLOBAL"
    GLOBAL_REJOIN_ONLY_PATH_COMPLETED = "GLOBAL_REJOIN_ONLY_PATH_COMPLETED"
    UNKNOWN = "UNKNOWN"


def to_wire_string(state: str) -> str:
    if state not in STATES:
        raise ValueError("Unknown state value")
    return state_topic_string(state)


def parse_state(value: str) -> Optional[str]:
    for s in STATES:
        if value == s or value == "StateType." + s:
            return s
    return None


def parse_mode(value: str) -> Optional[str]:
    return value if value in (TIMETRIALS, HEAD_TO_HEAD) else None


# ---------------------------------------------------------------------------------------------------------- small
_EPS_TIE = 1e-12            # kDistanceTieTolerance
_EPS_SUPPORT = 1e-9         # kSupportBoundaryEpsilon
_EPS_ENTRY = 1.0e-9         # kEntryComparisonEpsilon
_MIN_OT_SPAN = 1e-6         # kMinimumMeaningfulOtSpanM / kMinimumMeaningfulPathSpanM
_REVERSE_NOISE = 0.05       # kReactiveReverseNoiseToleranceMps
_PI = 3.14159265358979323846
_TWO_PI = 2.0 * _PI
_FIN_FIELDS = WPNT_FIELDS[1:]                       # waypointIsFinite: every field but id
_LERP_FIELDS = ("d_m", "x_m", "y_m", "d_left", "d_right", "vx_mps", "ax_mps2", "kappa_radpm")
INF = float("inf")
NAN = float("nan")


def _isf(x) -> bool:
    return x is not None and math.isfinite(x)


def _fnn(x) -> bool:
    return x is not None and math.isfinite(x) and x >= 0.0


def _cround(x: float) -> float:
    """std::round (half away from zero)"""
    r = math.floor(x)
    diff = x - r
    if diff > 0.5 or (diff == 0.5 and x >= 0.0):
        r += 1.0
    return float(r)


def _time_parts(t: float) -> Optional[Tuple[int, int]]:
    """builtin_interfaces/Time (sec, nanosec) of a float stamp"""
    if not math.isfinite(t):
        return None
    sec = math.floor(t)
    nsec = int(round((t - sec) * 1e9))
    if nsec >= 1000000000:
        sec, nsec = sec + 1, nsec - 1000000000
    return int(sec), nsec


def _same_stamp(a: float, b: float) -> bool:
    pa, pb = _time_parts(a), _time_parts(b)
    return pa is not None and pa == pb


def _wrap_to_pi(a):
    """path_selector.cpp wrapToPi (scalar or array)"""
    if isinstance(a, np.ndarray):
        w = np.fmod(a + _PI, _TWO_PI)
        w = np.where(w < 0.0, w + _TWO_PI, w)
        return w - _PI
    w = math.fmod(a + _PI, _TWO_PI)
    if w < 0.0:
        w += _TWO_PI
    return w - _PI


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _all_finite(w: Wpnts) -> bool:
    for k in _FIN_FIELDS:
        if not np.isfinite(getattr(w, k)).all():
            return False
    return True


def path_is_valid(w: Optional[Wpnts]) -> bool:
    """pathIsValid: non-empty and every waypoint field finite"""
    return w is not None and len(w) > 0 and _all_finite(w)


def _wp_finite(w: Wpnts, i: int) -> bool:
    return all(math.isfinite(float(getattr(w, k)[i])) for k in _FIN_FIELDS)


def _obs_list(obstacles) -> list:
    if obstacles is None:
        return []
    return list(obstacles.obstacles) if isinstance(obstacles, ObstacleArray) else list(obstacles)


def _av_wpnts(avoidance) -> Optional[Wpnts]:
    if avoidance is None:
        return None
    return avoidance.wpnts if isinstance(avoidance, OTWpnts) else avoidance


# ---------------------------------------------------------------------------------------------------------- track geometry
def normalize_s(s: float, track_length: float) -> Optional[float]:
    if not (_isf(s) and _isf(track_length)) or track_length <= 0.0:
        return None
    n = math.fmod(s, track_length)
    if n < 0.0:
        n += track_length
    return n


def _normalize_vec(s: np.ndarray, L: float) -> np.ndarray:
    n = np.fmod(s, L)
    return np.where(n < 0.0, n + L, n)


def forward_distance(from_s: float, to_s: float, track_length: float, closed_loop: bool) -> Optional[float]:
    if not (_isf(from_s) and _isf(to_s) and _isf(track_length)) or track_length <= 0.0:
        return None
    if not closed_loop:
        d = to_s - from_s
        return d if d >= 0.0 else None
    nf, nt = normalize_s(from_s, track_length), normalize_s(to_s, track_length)
    if nf is None or nt is None:
        return None
    d = nt - nf
    if d < 0.0:
        d += track_length
    return d


def circular_distance(a_s: float, b_s: float, track_length: float) -> Optional[float]:
    na, nb = normalize_s(a_s, track_length), normalize_s(b_s, track_length)
    if na is None or nb is None:
        return None
    direct = abs(nb - na)
    return min(direct, track_length - direct)


def _circular_vec(s: np.ndarray, target: float, L: float) -> np.ndarray:
    """circularDistance(s_i, target, L) for every i; NaN where s_i is not finite"""
    nt = normalize_s(target, L)
    if nt is None:
        return np.full(s.shape, np.nan)
    with np.errstate(invalid="ignore"):
        direct = np.abs(nt - _normalize_vec(s, L))
        return np.minimum(direct, L - direct)


def _closest_index(s: np.ndarray, target: float, closed: bool, L: float) -> Optional[int]:
    """closestWaypointIndex: first minimum of the (circular) s distance"""
    if s.shape[0] == 0 or not _isf(target):
        return None
    if closed:
        if not (_isf(L) and L > 0.0):
            return None
        d = _circular_vec(s, target, L)
    else:
        d = np.abs(s - target)
    d = np.where(np.isnan(d), np.inf, d)
    i = int(np.argmin(d))
    return i if d[i] < INF else None


# ---------------------------------------------------------------------------------------------------------- parameters
@dataclass
class ConditionParameters:
    closed_loop: bool = True
    gb_horizon_m: float = 6.9
    lateral_width_gb_m: float = 1.1
    rejoin_width_m: float = 0.4
    overtaking_horizon_m: float = 6.9
    lateral_width_ot_m: float = 0.3
    avoidance_ttl_s: float = 0.5
    spline_switch_hysteresis_s: float = 0.2
    ot_s_match_tolerance_m: float = 0.5
    terminal_duplicate_tolerance_m: float = 0.01
    overtake_allowed_everywhere: bool = True
    overtake_zone_starts_m: List[float] = field(default_factory=list)
    overtake_zone_ends_m: List[float] = field(default_factory=list)
    overtake_rejoin_width_m: float = 0.15
    obstacle_pass_margin_m: float = 0.30
    global_rejoin_trigger_width_m: float = 0.6
    global_rejoin_heading_dot: float = 0.8
    global_rejoin_fallback_speed_mps: float = 1.0


@dataclass
class PathSelectorParameters:
    terminal_duplicate_tolerance_m: float = 0.01
    ot_global_match_tolerance_m: float = 0.5          # deprecated, validated only
    max_ot_forward_gap_m: float = 0.5
    max_fused_segment_length_m: float = 0.75
    max_fused_lateral_jump_m: float = 0.5
    min_ot_unique_mapping_ratio: float = 0.8          # deprecated, validated only
    ot_entry_blend_length_m: float = 0.75
    ot_exit_blend_length_m: float = 0.75
    ot_min_unblended_span_m: float = 0.5
    ot_max_endpoint_lateral_offset_m: float = 0.15
    ot_lateral_accel_limit_mps2: float = 3.0
    ot_max_acceleration_mps2: float = 2.5
    ot_curvature_epsilon_radpm: float = 0.01


@dataclass
class OvertakeFusionPolicy:
    entry_is_ego_anchored: bool = False


@dataclass
class EgoRelativeEntryBlend:
    active: bool = False
    anchor_s: float = 0.0
    transition_length_m: float = 1.0


@dataclass
class StuckParameters:
    speed_threshold_mps: float = 0.10
    progress_window_s: float = 2.0
    progress_epsilon_m: float = 0.25
    duration_s: float = 3.0
    obstacle_dropout_grace_s: float = 0.30


@dataclass
class RecoveryRejoinParameters:
    minimum_duration_s: float = 0.5
    rejoin_lateral_tolerance_m: float = 0.15
    rejoin_minimum_heading_dot: float = 0.90
    rejoin_backtrack_tolerance_m: float = 0.05
    rejoin_debounce_frames: int = 20


@dataclass
class OvertakeParameters:
    overtake_completion_margin_m: float = 0.30
    overtake_entry_lateral_tolerance_m: float = 0.05
    overtake_entry_transition_length_m: float = 1.00
    overtake_entry_obstacle_clearance_m: float = 0.30


@dataclass
class InputTimeouts:
    global_path_timeout_s: float = 1.0
    frenet_timeout_s: float = 0.2
    obstacle_timeout_s: float = 0.5


def validate_condition_parameters(p: ConditionParameters) -> Tuple[bool, str]:
    if not _isf(p.gb_horizon_m) or p.gb_horizon_m <= 0.0:
        return False, "gb_horizon_m_must_be_positive"
    if not _isf(p.overtaking_horizon_m) or p.overtaking_horizon_m <= 0.0:
        return False, "overtaking_horizon_m_must_be_positive"
    for name in ("lateral_width_gb_m", "rejoin_width_m", "lateral_width_ot_m", "avoidance_ttl_s",
                 "spline_switch_hysteresis_s", "ot_s_match_tolerance_m", "terminal_duplicate_tolerance_m",
                 "overtake_rejoin_width_m", "obstacle_pass_margin_m", "global_rejoin_trigger_width_m",
                 "global_rejoin_fallback_speed_mps"):
        if not _fnn(getattr(p, name)):
            return False, name + "_must_be_finite_and_non_negative"
    if not _isf(p.global_rejoin_heading_dot) or p.global_rejoin_heading_dot < -1.0 or p.global_rejoin_heading_dot > 1.0:
        return False, "global_rejoin_heading_dot_must_be_in_unit_interval"
    if p.global_rejoin_trigger_width_m < p.rejoin_width_m:
        return False, "global_rejoin_trigger_width_m_must_not_be_below_rejoin_width_m"
    if len(p.overtake_zone_starts_m) != len(p.overtake_zone_ends_m):
        return False, "overtake_zone_array_size_mismatch"
    if not all(math.isfinite(v) for v in p.overtake_zone_starts_m) or \
            not all(math.isfinite(v) for v in p.overtake_zone_ends_m):
        return False, "overtake_zone_values_must_be_finite"
    if not p.closed_loop:
        for a, b in zip(p.overtake_zone_starts_m, p.overtake_zone_ends_m):
            if a < 0.0 or b < 0.0 or a > b:
                return False, "open_loop_overtake_sectors_must_be_non_negative_and_non_wrapping"
    return True, "parameters_valid"


def validate_path_selector_parameters(p: PathSelectorParameters) -> Tuple[bool, str]:
    if not _fnn(p.terminal_duplicate_tolerance_m):
        return False, "terminal_duplicate_tolerance_m_must_be_finite_and_non_negative"
    if not _fnn(p.ot_global_match_tolerance_m):
        return False, "ot_global_match_tolerance_m_must_be_finite_and_non_negative"
    for name in ("max_ot_forward_gap_m", "max_fused_segment_length_m", "max_fused_lateral_jump_m"):
        v = getattr(p, name)
        if not _isf(v) or v <= 0.0:
            return False, name + "_must_be_positive"
    if not _isf(p.min_ot_unique_mapping_ratio) or p.min_ot_unique_mapping_ratio <= 0.0 or \
            p.min_ot_unique_mapping_ratio > 1.0:
        return False, "min_ot_unique_mapping_ratio_must_be_in_0_1"
    for name in ("ot_entry_blend_length_m", "ot_exit_blend_length_m", "ot_min_unblended_span_m",
                 "ot_max_endpoint_lateral_offset_m"):
        if not _fnn(getattr(p, name)):
            return False, name + "_must_be_finite_and_non_negative"
    for name in ("ot_lateral_accel_limit_mps2", "ot_max_acceleration_mps2", "ot_curvature_epsilon_radpm"):
        v = getattr(p, name)
        if not _isf(v) or v <= 0.0:
            return False, name + "_must_be_positive"
    return True, "parameters_valid"


def validate_stuck_parameters(p: StuckParameters) -> Tuple[bool, str]:
    if not _fnn(p.speed_threshold_mps):
        return False, "stuck_speed_threshold_mps_must_be_finite_and_non_negative"
    if not _isf(p.progress_window_s) or p.progress_window_s <= 0.0:
        return False, "stuck_progress_window_s_must_be_finite_and_positive"
    if not _fnn(p.progress_epsilon_m):
        return False, "stuck_progress_epsilon_m_must_be_finite_and_non_negative"
    if not _isf(p.duration_s) or p.duration_s <= 0.0:
        return False, "stuck_duration_s_must_be_finite_and_positive"
    if not _fnn(p.obstacle_dropout_grace_s):
        return False, "obstacle_dropout_grace_s_must_be_finite_and_non_negative"
    return True, "parameters_valid"


def validate_recovery_rejoin_parameters(p: RecoveryRejoinParameters) -> Tuple[bool, str]:
    if not _isf(p.minimum_duration_s) or p.minimum_duration_s < 0.0:
        return False, "recovery_minimum_duration_s_must_be_finite_and_non_negative"
    if not _isf(p.rejoin_lateral_tolerance_m) or p.rejoin_lateral_tolerance_m < 0.0:
        return False, "recovery_rejoin_lateral_tolerance_m_must_be_finite_and_non_negative"
    if not _isf(p.rejoin_minimum_heading_dot) or p.rejoin_minimum_heading_dot < -1.0 or \
            p.rejoin_minimum_heading_dot > 1.0:
        return False, "recovery_rejoin_minimum_heading_dot_must_be_in_unit_interval"
    if not _isf(p.rejoin_backtrack_tolerance_m) or p.rejoin_backtrack_tolerance_m < 0.0:
        return False, "recovery_rejoin_backtrack_tolerance_m_must_be_finite_and_non_negative"
    if p.rejoin_debounce_frames == 0:
        return False, "recovery_rejoin_debounce_frames_must_be_positive"
    return True, "parameters_valid"


def validate_overtake_parameters(p: OvertakeParameters) -> Tuple[bool, str]:
    for name in ("overtake_completion_margin_m", "overtake_entry_lateral_tolerance_m",
                 "overtake_entry_transition_length_m", "overtake_entry_obstacle_clearance_m"):
        if not _fnn(getattr(p, name)):
            return False, name + "_must_be_finite_and_non_negative"
    return True, "parameters_valid"


# ---------------------------------------------------------------------------------------------------------- conditions
@dataclass
class Conditions:
    """state_types.hpp Conditions (same defaults: close_to_global_line starts true)"""
    opponent_blocking: bool = False
    static_blocking: bool = False
    global_path_blocked: bool = False
    close_to_global_line: bool = True
    in_overtake_zone: bool = False
    avoidance_available: bool = False
    avoidance_blocked: bool = False
    avoidance_opponent_blocking: bool = False
    spline_usable: bool = False
    close_to_global_for_overtake: bool = False
    overtake_path_completed: bool = False
    active_overtake_context_valid: bool = False
    ego_stuck: bool = False
    global_rejoin_ready: bool = False
    reactive_avoidance_entry_ready: bool = False
    static_avoidance_entry_speed_ready: bool = False
    global_rejoin_needed: bool = False
    global_rejoin_heading_ok: bool = False
    following_rejoin_only_path: bool = False


@dataclass
class TransitionResult:
    next_state: str = GB_TRACK
    reason: str = ""
    cause: str = Cause.UNKNOWN
    trailing_reason: str = TR_NONE


@dataclass
class BlockingObstacleSelection:
    obstacle: Obstacle
    forward_gap_m: float = 0.0


@dataclass
class ConditionInputs:
    global_waypoints: Optional[Wpnts] = None
    ego_s: float = NAN
    ego_d: float = NAN
    obstacles: Optional[ObstacleArray] = None
    have_avoidance_path_message: bool = False
    avoidance_path: Optional[OTWpnts] = None
    avoidance_age_s: float = INF
    ros_now_s: float = NAN


@dataclass
class ConditionEvaluationResult:
    conditions: Conditions = field(default_factory=Conditions)
    track_length_m: Optional[float] = None
    nearest_global_blocker: Optional[BlockingObstacleSelection] = None
    nearest_opponent_blocker: Optional[BlockingObstacleSelection] = None
    nearest_static_blocker: Optional[BlockingObstacleSelection] = None
    nearest_avoidance_blocker: Optional[BlockingObstacleSelection] = None
    nearest_avoidance_opponent_blocker: Optional[BlockingObstacleSelection] = None
    terminal_duplicate_removed: bool = False
    valid: bool = False
    reason: str = ""
    obstacle_endpoint_fallback_count: int = 0


def inspect_global_path(w: Optional[Wpnts], closed_loop: bool,
                        terminal_duplicate_tolerance_m: float = 0.01) -> Optional[Tuple[float, bool]]:
    """analyzeGlobalPath -> (track_length_m, terminal_duplicate) or None"""
    if not _fnn(terminal_duplicate_tolerance_m) or w is None or len(w) < 2:
        return None
    s = w.s_m
    if not np.isfinite(s).all() or (s[1:] < s[:-1]).any():
        return None
    s0, s1 = float(s[0]), float(s[-1])
    s_span = s1 - s0
    endpoint_distance, dup = 0.0, False
    if closed_loop:
        x0, y0, x1, y1 = float(w.x_m[0]), float(w.y_m[0]), float(w.x_m[-1]), float(w.y_m[-1])
        if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
            return None
        endpoint_distance = math.hypot(x0 - x1, y0 - y1)
        dup = endpoint_distance <= terminal_duplicate_tolerance_m and s1 > s0
    L = s_span + (endpoint_distance if (closed_loop and not dup) else 0.0)
    if not math.isfinite(L) or L <= 0.0:
        return None
    return L, dup


def calculate_track_length(w: Wpnts, closed_loop: bool, terminal_duplicate_tolerance_m: float = 0.01) -> Optional[float]:
    r = inspect_global_path(w, closed_loop, terminal_duplicate_tolerance_m)
    return None if r is None else r[0]


@dataclass
class PreparedGlobalPath:
    path: Wpnts
    track_length_m: float
    removed_terminal_duplicate: bool


def prepare_global_path(w: Wpnts, closed_loop: bool, terminal_duplicate_tolerance_m: float = 0.01
                        ) -> Optional[PreparedGlobalPath]:
    r = inspect_global_path(w, closed_loop, terminal_duplicate_tolerance_m)
    if r is None:
        return None
    path = w.take(np.arange(len(w) - 1)) if r[1] else w
    if len(path) == 0:
        return None
    return PreparedGlobalPath(path, r[0], r[1])


def _resolve_obstacle_forward_interval(ob: Obstacle, ego_s: float, L: float, closed: bool, margin: float):
    s_start, s_end, fallback = ob.s_start, ob.s_end, False
    if not (_isf(s_start) and _isf(s_end)):
        if not _isf(ob.s_center):
            return None
        s_start = s_end = ob.s_center
        fallback = True
    if closed:
        span = forward_distance(s_start, s_end, L, True)
        if span is None:
            return None
    else:
        if not (s_start <= s_end):
            return None
        span = s_end - s_start
    if closed:
        gap = forward_distance(ego_s, s_start, L, True)
        if gap is None:
            return None
    else:
        gap = s_start - ego_s
    start_u = ego_s + gap
    end_u = start_u + span + margin
    return start_u, end_u, fallback


def _nearest_blocking(ego_s: float, obstacles, L: float, p: ConditionParameters):
    count = 0
    if not (_isf(ego_s) and _isf(L)) or L <= 0.0:
        return None, 0
    corridor_end = ego_s + p.gb_horizon_m
    best: Optional[BlockingObstacleSelection] = None
    for ob in _obs_list(obstacles):
        if not _isf(ob.d_center) or not (abs(ob.d_center) < p.lateral_width_gb_m):
            continue
        iv = _resolve_obstacle_forward_interval(ob, ego_s, L, p.closed_loop, p.obstacle_pass_margin_m)
        if iv is None:
            continue
        start_u, end_u, fallback = iv
        if fallback:
            count += 1
        blocking = end_u >= ego_s and start_u <= corridor_end
        gap = start_u - ego_s
        if not blocking and p.closed_loop:
            ps, pe = start_u - L, end_u - L
            if pe >= ego_s and ps <= corridor_end:
                blocking = True
                gap = ps - ego_s
        if not blocking:
            continue
        fg = max(0.0, gap)
        if best is None or fg < best.forward_gap_m or (fg == best.forward_gap_m and ob.id < best.obstacle.id):
            best = BlockingObstacleSelection(ob, fg)
    return best, count


def nearest_blocking_obstacle(ego_s: float, obstacles, track_length: float,
                              p: ConditionParameters) -> Optional[BlockingObstacleSelection]:
    """The nearest obstacle blocking the global corridor: |d_center| < lateral_width_gb_m and
    [s_start, s_end + obstacle_pass_margin_m] overlapping [ego_s, ego_s + gb_horizon_m] (inclusive)."""
    return _nearest_blocking(ego_s, obstacles, track_length, p)[0]


def global_path_blocked(ego_s: float, obstacles, track_length: float, p: ConditionParameters) -> bool:
    return nearest_blocking_obstacle(ego_s, obstacles, track_length, p) is not None


def close_to_global_line(ego_d: float, p: ConditionParameters) -> bool:
    return _isf(ego_d) and abs(ego_d) < p.rejoin_width_m


def close_to_global_for_overtake(ego_d: float, p: ConditionParameters) -> bool:
    return _isf(ego_d) and abs(ego_d) <= p.overtake_rejoin_width_m


def in_overtake_zone(ego_s: float, track_length: float, p: ConditionParameters) -> bool:
    if p.overtake_allowed_everywhere:
        return True
    if not (_isf(ego_s) and _isf(track_length)) or track_length <= 0.0 or not p.overtake_zone_starts_m or \
            len(p.overtake_zone_starts_m) != len(p.overtake_zone_ends_m):
        return False
    ne = normalize_s(ego_s, track_length) if p.closed_loop else ego_s
    if ne is None or (not p.closed_loop and (ne < 0.0 or ne > track_length)):
        return False
    for a, b in zip(p.overtake_zone_starts_m, p.overtake_zone_ends_m):
        if p.closed_loop:
            start, end = normalize_s(a, track_length), normalize_s(b, track_length)
        else:
            if not (math.isfinite(a) and math.isfinite(b)) or a < 0.0 or a > track_length or b < 0.0 or b > track_length:
                return False
            start, end = a, b
        if start is None or end is None:
            return False
        if not p.closed_loop and start > end:
            return False
        inside = (start <= ne <= end) if start <= end else (ne >= start or ne <= end)
        if inside:
            return True
    return False


def _meaningful_span(s: np.ndarray, L: float, closed: bool) -> bool:
    if s.shape[0] < 2:
        return False
    first = float(s[0])
    if closed:
        d = _circular_vec(s[1:], first, L)
    else:
        d = np.abs(s[1:] - first)
    with np.errstate(invalid="ignore"):
        return bool((d > _MIN_OT_SPAN).any())


def avoidance_available(have_avoidance_path_message: bool, avoidance_path: Optional[OTWpnts], avoidance_age_s: float,
                        ros_now_s: float, track_length: float, p: ConditionParameters) -> bool:
    """fresh (avoidance_ttl_s), finite, non-degenerate, past the side-switch hysteresis"""
    if not have_avoidance_path_message or avoidance_path is None or len(avoidance_path.wpnts) == 0:
        return False
    if not _fnn(avoidance_age_s) or avoidance_age_s > p.avoidance_ttl_s:
        return False
    w = avoidance_path.wpnts
    if not (np.isfinite(w.s_m).all() and np.isfinite(w.d_m).all()) or \
            not _meaningful_span(w.s_m, track_length, p.closed_loop):
        return False
    parts = _time_parts(avoidance_path.last_switch_time)
    if parts == (0, 0):
        return True
    if parts is None or parts[0] < 0 or not _isf(ros_now_s):
        return False
    last_switch_s = float(parts[0]) + float(parts[1]) / 1e9
    since = ros_now_s - last_switch_s
    return since >= 0.0 and since >= p.spline_switch_hysteresis_s


def nearest_avoidance_blocking_obstacle(ego_s: float, obstacles, avoidance_path: OTWpnts, track_length: float,
                                        p: ConditionParameters, require_dynamic: bool = False
                                        ) -> Optional[BlockingObstacleSelection]:
    """Diagnostic only: an obstacle within overtaking_horizon_m whose nearest SQP waypoint (in s, within
    ot_s_match_tolerance_m) is laterally closer than lateral_width_ot_m."""
    w = avoidance_path.wpnts
    s_arr, d_arr = w.s_m, w.d_m
    nearest: Optional[BlockingObstacleSelection] = None
    for ob in _obs_list(obstacles):
        if not (_isf(ob.s_center) and _isf(ob.d_center)) or (require_dynamic and ob.is_static):
            continue
        gap = forward_distance(ego_s, ob.s_center, track_length, p.closed_loop)
        if gap is None or gap > p.overtaking_horizon_m:
            continue
        if s_arr.shape[0] == 0:
            continue
        if p.closed_loop:
            dist = _circular_vec(s_arr, ob.s_center, track_length)
        else:
            dist = np.abs(s_arr - ob.s_center)
        dist = np.where(np.isnan(dist), np.inf, dist)
        i = int(np.argmin(dist))
        if not dist[i] < INF or dist[i] > p.ot_s_match_tolerance_m:
            continue
        if abs(float(d_arr[i]) - ob.d_center) < p.lateral_width_ot_m:
            if nearest is None or gap < nearest.forward_gap_m or \
                    (gap == nearest.forward_gap_m and ob.id < nearest.obstacle.id):
                nearest = BlockingObstacleSelection(ob, gap)
    return nearest


def avoidance_path_blocked(ego_s: float, obstacles, avoidance_path: OTWpnts, track_length: float,
                           p: ConditionParameters) -> bool:
    w = avoidance_path.wpnts
    if len(w) == 0 or not (np.isfinite(w.s_m).all() and np.isfinite(w.d_m).all()):
        return True
    return nearest_avoidance_blocking_obstacle(ego_s, obstacles, avoidance_path, track_length, p) is not None


def evaluate_conditions(inputs: ConditionInputs, p: ConditionParameters) -> ConditionEvaluationResult:
    """ConditionEvaluator::evaluate"""
    r = ConditionEvaluationResult()
    r.conditions.close_to_global_line = False
    ok, why = validate_condition_parameters(p)
    if not ok:
        r.reason = why
        return r
    if inputs.global_waypoints is None or not _isf(inputs.ego_s) or not _isf(inputs.ego_d):
        r.reason = "invalid_required_condition_inputs"
        return r
    meta = inspect_global_path(inputs.global_waypoints, p.closed_loop, p.terminal_duplicate_tolerance_m)
    if meta is None:
        r.reason = "invalid_track_length"
        return r
    L = meta[0]
    r.track_length_m, r.terminal_duplicate_removed = L, meta[1]
    obstacles = _obs_list(inputs.obstacles)
    r.nearest_global_blocker, r.obstacle_endpoint_fallback_count = _nearest_blocking(inputs.ego_s, obstacles, L, p)
    r.nearest_opponent_blocker = _nearest_blocking(inputs.ego_s, [o for o in obstacles if not o.is_static], L, p)[0]
    r.nearest_static_blocker = _nearest_blocking(inputs.ego_s, [o for o in obstacles if o.is_static], L, p)[0]
    c = r.conditions
    c.opponent_blocking = r.nearest_opponent_blocker is not None
    c.static_blocking = r.nearest_static_blocker is not None
    c.global_path_blocked = r.nearest_global_blocker is not None
    c.close_to_global_line = close_to_global_line(inputs.ego_d, p)
    c.close_to_global_for_overtake = close_to_global_for_overtake(inputs.ego_d, p)
    c.in_overtake_zone = in_overtake_zone(inputs.ego_s, L, p)
    c.avoidance_available = avoidance_available(inputs.have_avoidance_path_message, inputs.avoidance_path,
                                                inputs.avoidance_age_s, inputs.ros_now_s, L, p)
    if c.avoidance_available:
        r.nearest_avoidance_blocker = nearest_avoidance_blocking_obstacle(inputs.ego_s, obstacles,
                                                                          inputs.avoidance_path, L, p)
        r.nearest_avoidance_opponent_blocker = nearest_avoidance_blocking_obstacle(inputs.ego_s, obstacles,
                                                                                   inputs.avoidance_path, L, p, True)
    c.avoidance_blocked = r.nearest_avoidance_blocker is not None
    c.avoidance_opponent_blocking = r.nearest_avoidance_opponent_blocker is not None
    c.spline_usable = c.avoidance_available
    r.valid, r.reason = True, "conditions_evaluated"
    return r


def global_heading_dot(ego_s: float, ego_yaw: float, global_waypoints: Wpnts, closed_loop: bool,
                       track_length: float) -> Optional[float]:
    """cos(ego_yaw - psi) of the global waypoint nearest ego_s in s"""
    if not (_isf(ego_s) and _isf(ego_yaw) and _isf(track_length)) or track_length <= 0.0 or \
            global_waypoints is None or len(global_waypoints) == 0:
        return None
    s, psi = global_waypoints.s_m, global_waypoints.psi_rad
    ok = np.isfinite(s) & np.isfinite(psi)
    d = _circular_vec(s, ego_s, track_length) if closed_loop else np.abs(ego_s - s)
    d = np.where(ok & ~np.isnan(d), d, np.inf)
    i = int(np.argmin(d))
    if not d[i] < INF:
        return None
    return math.cos(ego_yaw - float(psi[i]))


def update_global_rejoin_active(previously_active: bool, ego_d: float, heading_ok: bool,
                                p: ConditionParameters) -> bool:
    """ON above global_rejoin_trigger_width_m; OFF once |d| < rejoin_width_m with a matching heading"""
    if not _isf(ego_d):
        return previously_active
    lat = abs(ego_d)
    if previously_active:
        return not (lat < p.rejoin_width_m and heading_ok)
    return lat > p.global_rejoin_trigger_width_m


def cap_path_speed(path: Wpnts, max_speed_mps: float) -> Wpnts:
    """capPathSpeed on a copy: vx above the cap (or non-finite) -> cap; such a point's positive (or non-finite) ax -> 0"""
    out = path.copy()
    if not _isf(max_speed_mps) or max_speed_mps < 0.0:
        return out
    with np.errstate(invalid="ignore"):
        m = ~np.isfinite(out.vx_mps) | (out.vx_mps > max_speed_mps)
        out.vx_mps[m] = max_speed_mps
        am = m & (~np.isfinite(out.ax_mps2) | (out.ax_mps2 > 0.0))
    out.ax_mps2[am] = 0.0
    return out


# ---------------------------------------------------------------------------------------------------------- core
def transition(current_state: str, mode: str, c: Conditions, enable_static_avoidance: bool,
               current_trailing_reason: str = TR_NONE) -> TransitionResult:
    """StateMachineCore::transition -- the whole transition table"""
    T = TransitionResult
    if mode == TIMETRIALS:
        if current_state == GB_TRACK:
            return T(GB_TRACK, "stay_global_track", Cause.STAY_GLOBAL)
        return T(GB_TRACK, "timetrials_forces_global_track", Cause.TIMETRIALS_FORCES_GLOBAL)
    if mode != HEAD_TO_HEAD:
        return T(GB_TRACK, "unknown_mode_forces_global_track", Cause.UNKNOWN)

    if current_state == GB_TRACK:
        if c.opponent_blocking:
            return T(TRAILING, "opponent_blocking", Cause.OPPONENT_BLOCKING, TR_OPPONENT)
        if c.static_blocking:
            return T(TRAILING, "static_obstacle_controlled_deceleration", Cause.STATIC_TRAILING_SELECTED, TR_STATIC)
        if c.global_rejoin_needed and enable_static_avoidance and c.reactive_avoidance_entry_ready:
            return T(STATIC_AVOIDANCE, "global_rejoin_sqp_aligned_static_avoidance",
                     Cause.GLOBAL_REJOIN_SPLINE_SELECTED, TR_STATIC)
        return T(GB_TRACK, "global_path_clear", Cause.STAY_GLOBAL)

    if current_state == TRAILING:
        if c.opponent_blocking and c.ego_stuck:
            return T(REACTIVE_RECOVERY, "opponent_persistent_ego_stuck_recovery_selected",
                     Cause.STUCK_RECOVERY_SELECTED)
        if c.static_blocking and enable_static_avoidance and c.spline_usable and c.static_avoidance_entry_speed_ready:
            return T(STATIC_AVOIDANCE, "static_spline_usable_at_entry_speed", Cause.STATIC_SPLINE_SELECTED, TR_STATIC)
        if c.opponent_blocking:
            return T(TRAILING, "stay_trailing_opponent", Cause.STAY_TRAILING, TR_OPPONENT)
        if c.static_blocking:
            if c.ego_stuck:
                return T(REACTIVE_RECOVERY, "static_obstacle_persistent_ego_stuck_recovery_selected",
                         Cause.STUCK_RECOVERY_SELECTED)
            return T(TRAILING, "static_obstacle_waiting_for_spline_or_entry_speed", Cause.STATIC_WAITING_FOR_SPLINE,
                     TR_STATIC)
        if current_trailing_reason == TR_STATIC and (c.global_path_blocked or not c.close_to_global_line):
            if not c.global_path_blocked and not c.close_to_global_line:
                if enable_static_avoidance and c.reactive_avoidance_entry_ready:
                    return T(STATIC_AVOIDANCE, "global_rejoin_sqp_aligned_static_avoidance",
                             Cause.GLOBAL_REJOIN_SPLINE_SELECTED, TR_STATIC)
                if c.global_rejoin_heading_ok:
                    return T(GB_TRACK, "global_rejoin_direct_global_speed_capped", Cause.GLOBAL_REJOIN_DIRECT_GLOBAL)
            return T(TRAILING, "static_obstacle_cleared_waiting_for_safe_global_rejoin", Cause.STAY_TRAILING,
                     TR_STATIC)
        return T(GB_TRACK, "static_obstacle_cleared_return_global" if current_trailing_reason == TR_STATIC
                 else "opponent_cleared_return_global", Cause.GLOBAL_REJOINED)

    if current_state == STATIC_AVOIDANCE:
        if c.overtake_path_completed and c.close_to_global_for_overtake and not c.global_path_blocked:
            return T(GB_TRACK, "static_avoidance_completed_global_rejoin",
                     Cause.STATIC_AVOIDANCE_COMPLETED_GLOBAL_REJOIN)
        if c.following_rejoin_only_path and c.close_to_global_line and c.global_rejoin_heading_ok and \
                not c.global_path_blocked:
            return T(GB_TRACK, "global_rejoin_only_path_completed", Cause.GLOBAL_REJOIN_ONLY_PATH_COMPLETED)
        if c.ego_stuck:
            return T(REACTIVE_RECOVERY, "static_avoidance_persistent_ego_stuck_recovery_selected",
                     Cause.STUCK_RECOVERY_SELECTED)
        if c.following_rejoin_only_path and c.avoidance_opponent_blocking:
            return T(TRAILING, "static_avoidance_opponent_on_avoidance_path", Cause.OPPONENT_BLOCKING, TR_OPPONENT)
        if not c.spline_usable:
            return T(TRAILING, "static_avoidance_spline_unusable_controlled_deceleration",
                     Cause.STATIC_SPLINE_LOST_TRAILING, TR_STATIC)
        return T(STATIC_AVOIDANCE, "stay_static_avoidance", Cause.STAY_STATIC_AVOIDANCE)

    if current_state == REACTIVE_RECOVERY:
        if enable_static_avoidance and c.reactive_avoidance_entry_ready:
            return T(STATIC_AVOIDANCE, "recovery_sqp_aligned_static_avoidance", Cause.STATIC_SPLINE_SELECTED,
                     TR_STATIC)
        if c.global_rejoin_ready:
            return T(GB_TRACK, "recovery_global_rejoin_ready", Cause.RECOVERY_GLOBAL_REJOIN_READY)
        return T(REACTIVE_RECOVERY, "stay_reactive_recovery", Cause.STAY_REACTIVE_RECOVERY)
    return T(GB_TRACK, "unknown_state_forces_global_track", Cause.UNKNOWN)


# ---------------------------------------------------------------------------------------------------------- readiness
@dataclass
class InputStatus:
    have_global_waypoints: bool = False
    have_usable_global_waypoint: bool = False
    have_frenet_odom: bool = False
    have_obstacles: bool = False
    have_avoidance_path_message: bool = False
    ego_s: float = NAN
    ego_d: float = NAN
    global_age_s: float = INF
    frenet_age_s: float = INF
    obstacle_age_s: float = INF
    avoidance_age_s: float = INF


def _is_fresh(age: float, timeout: float) -> bool:
    return math.isfinite(age) and age >= 0.0 and age <= timeout


def evaluate_readiness(mode: str, i: InputStatus, to: InputTimeouts) -> Tuple[bool, str]:
    if not i.have_global_waypoints:
        return False, "waiting_for_global_waypoints"
    if not i.have_usable_global_waypoint:
        return False, "invalid_or_empty_global_waypoints"
    if not i.have_frenet_odom:
        return False, "waiting_for_frenet_odom"
    if not _is_fresh(i.global_age_s, to.global_path_timeout_s):
        return False, "stale_global_waypoints"
    if not _is_fresh(i.frenet_age_s, to.frenet_timeout_s):
        return False, "stale_frenet_odom"
    if not (_isf(i.ego_s) and _isf(i.ego_d)):
        return False, "invalid_ego_frenet"
    if mode == HEAD_TO_HEAD:
        if not i.have_obstacles:
            return False, "waiting_for_obstacles"
        if not _is_fresh(i.obstacle_age_s, to.obstacle_timeout_s):
            return False, "stale_obstacles"
    return True, "inputs_ready"


# ---------------------------------------------------------------------------------------------------------- path selector
OT_NONE = "none"
OT_INPUT_INVALID = "OT_INPUT_INVALID"
OT_ORDER_INVALID = "OT_ORDER_INVALID"
OT_SUPPORT_EMPTY = "OT_SUPPORT_EMPTY"
OT_INTERPOLATION_FAILED = "OT_INTERPOLATION_FAILED"
OT_ENTRY_SEAM_INVALID = "OT_ENTRY_SEAM_INVALID"
OT_EXIT_SEAM_INVALID = "OT_EXIT_SEAM_INVALID"
OT_BLEND_SPACE_INSUFFICIENT = "OT_BLEND_SPACE_INSUFFICIENT"
OT_ENDPOINT_OFFSET_TOO_LARGE = "OT_ENDPOINT_OFFSET_TOO_LARGE"
FUSED_LATERAL_JUMP = "FUSED_LATERAL_JUMP"
FUSED_CARTESIAN_JUMP = "FUSED_CARTESIAN_JUMP"
FUSED_PATH_INVALID = "FUSED_PATH_INVALID"
OT_ENTRY_EGO_OUTSIDE_SUPPORT = "OT_ENTRY_EGO_OUTSIDE_SUPPORT"
OT_ENTRY_INTERPOLATION_FAILED = "OT_ENTRY_INTERPOLATION_FAILED"
OT_VELOCITY_INPUT_INVALID = "OT_VELOCITY_INPUT_INVALID"
OT_ENTRY_ANCHOR_PROJECTION_FAILED = "OT_ENTRY_ANCHOR_PROJECTION_FAILED"


@dataclass
class OvertakeFusionResult:
    local_path: Optional[Wpnts] = None
    fused_global_path: Optional[Wpnts] = None
    failure_reason: str = OT_NONE


@dataclass
class OvertakeCandidateDResult:
    candidate_d: Optional[float] = None
    candidate_psi: Optional[float] = None
    failure_reason: str = OT_NONE


@dataclass
class PathDecisionResult:
    publish: bool = False
    final_state: str = GB_TRACK
    local_path: Optional[Wpnts] = None
    reason: str = ""
    uses_overtake_path: bool = False
    overtake_fusion_failed: bool = False


def make_local_window(path: Wpnts, ego_s: float, n_local_waypoints: int, closed_loop: bool, track_length: float,
                      _valid: Optional[bool] = None) -> Optional[Wpnts]:
    """the n points from the waypoint nearest ego_s (wrapping on a closed track)"""
    valid = path_is_valid(path) if _valid is None else _valid
    if not valid or not _isf(ego_s) or n_local_waypoints <= 0:
        return None
    start = _closest_index(path.s_m, ego_s, closed_loop, track_length)
    if start is None:
        return None
    N = len(path)
    if closed_loop:
        idx = (start + np.arange(n_local_waypoints)) % N
    else:
        idx = np.arange(start, min(start + n_local_waypoints, N))
    if idx.shape[0] == 0:
        return None
    return path.take(idx)


def make_global_local_path(global_: Wpnts, ego_s: float, n_local_waypoints: int, closed_loop: bool,
                           terminal_duplicate_tolerance_m: float = 0.01) -> Optional[Wpnts]:
    """GB_TRACK / TRAILING output: the n-point window of the (terminal-duplicate-free) global path at ego_s"""
    if not path_is_valid(global_) or not _isf(ego_s) or n_local_waypoints <= 0:
        return None
    prepared = prepare_global_path(global_, closed_loop, terminal_duplicate_tolerance_m)
    if prepared is None:
        return None
    pv = True if prepared.path is global_ else path_is_valid(prepared.path)
    if not pv:
        return None
    return make_local_window(prepared.path, ego_s, n_local_waypoints, closed_loop, prepared.track_length_m, pv)


def _project_to_unwrapped_support(raw_s: float, ss: float, se: float, L: float) -> Optional[float]:
    n = normalize_s(raw_s, L)
    if n is None or not (_isf(ss) and _isf(se)) or se < ss:
        return None
    mid = ss + 0.5 * (se - ss)
    lap = (mid - n) / L
    nearest = _cround(lap)
    if abs(abs(lap - nearest) - 0.5) <= _EPS_SUPPORT / L:
        return None
    return n + nearest * L


@dataclass
class _PreparedOT:
    prepared_global: Wpnts
    av: Wpnts                    # avoidance waypoints (fields as sent)
    s_norm: np.ndarray           # their s, normalized on a closed track
    unwrapped: np.ndarray
    hi_eps: np.ndarray           # unwrapped[1:] + kSupportBoundaryEpsilon
    support_start: float
    support_end: float


def _prepare_ot(global_: Wpnts, avoidance, ego_s: float, closed: bool, L: float, p: PathSelectorParameters
                ) -> Tuple[Optional[_PreparedOT], str]:
    """prepareOvertakeInputs"""
    av = _av_wpnts(avoidance)
    if not validate_path_selector_parameters(p)[0] or not path_is_valid(global_) or av is None or len(av) == 0 or \
            not _isf(ego_s) or not _isf(L) or L <= 0.0 or not _all_finite(av):
        return None, OT_INPUT_INVALID
    prepared = prepare_global_path(global_, closed, p.terminal_duplicate_tolerance_m)
    if prepared is None or not (prepared.path is global_ or path_is_valid(prepared.path)) or \
            abs(prepared.track_length_m - L) > _EPS_TIE:
        return None, OT_INPUT_INVALID
    pg = prepared.path
    s = av.s_m
    if closed:
        s_norm = _normalize_vec(s, L)
    else:
        if (s < pg.s_m[0]).any() or (s > pg.s_m[-1]).any():
            return None, OT_INPUT_INVALID
        s_norm = s
    # unwrapOvertakeS
    if closed:
        gap = _normalize_vec(s_norm[1:], L) - _normalize_vec(s_norm[:-1], L)
        gap = np.where(gap < 0.0, gap + L, gap)
    else:
        gap = s_norm[1:] - s_norm[:-1]
        if (gap < 0.0).any():
            return None, OT_ORDER_INVALID
    if (gap > p.max_ot_forward_gap_m).any():
        return None, OT_ORDER_INVALID
    u = np.cumsum(np.concatenate(([float(s_norm[0])], gap)))
    ss, se = float(u[0]), float(u[-1])
    sl = se - ss
    if sl <= _MIN_OT_SPAN or (closed and sl >= L):
        return None, OT_SUPPORT_EMPTY
    return _PreparedOT(pg, av, s_norm, u, u[1:] + _EPS_SUPPORT, ss, se), OT_NONE


def _interp_ot(targets: np.ndarray, prep: _PreparedOT) -> Optional[Dict[str, np.ndarray]]:
    """interpolateOvertakeAt for every target (unwrapped s); None if any target has no bracket"""
    u = prep.unwrapped
    m = u.shape[0]
    i = np.searchsorted(prep.hi_eps, targets, side="left")
    if (i >= m - 1).any() or (targets < u[0] - _EPS_SUPPORT).any():
        return None
    lo, hi = u[i], u[i + 1]
    span = hi - lo
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = np.where(span > _EPS_SUPPORT, np.clip((targets - lo) / span, 0.0, 1.0), 0.0)
    av = prep.av
    out = {}
    for k in _LERP_FIELDS:
        col = getattr(av, k)
        a, b = col[i], col[i + 1]
        out[k] = a + (b - a) * alpha
    pa, pb = av.psi_rad[i], av.psi_rad[i + 1]
    out["psi_rad"] = _wrap_to_pi(pa + _wrap_to_pi(pb - pa) * alpha)
    return out


def _geometry_all(x: np.ndarray, y: np.ndarray, closed: bool) -> Tuple[np.ndarray, np.ndarray]:
    """geometryAt for every index: chord heading prev->next and three-point curvature"""
    N = x.shape[0]
    heading, curv = np.zeros(N), np.zeros(N)
    if N < 2:
        return heading, curv
    idx = np.arange(N)
    prv = idx - 1
    prv[0] = N - 1 if closed else 0
    nxt = idx + 1
    nxt[-1] = 0 if closed else N - 1
    dx, dy = x[nxt] - x[prv], y[nxt] - y[prv]
    heading = np.where(np.hypot(dx, dy) > _EPS_TIE, np.arctan2(dy, dx), 0.0)
    if N < 3:
        return heading, curv
    a, b, c = prv.copy(), idx.copy(), nxt.copy()
    if not closed:
        a[0], b[0], c[0] = 0, 1, 2
        a[-1], b[-1], c[-1] = N - 3, N - 2, N - 1
    abx, aby = x[b] - x[a], y[b] - y[a]
    bcx, bcy = x[c] - x[b], y[c] - y[b]
    acx, acy = x[c] - x[a], y[c] - y[a]
    den = np.hypot(abx, aby) * np.hypot(bcx, bcy) * np.hypot(acx, acy)
    with np.errstate(divide="ignore", invalid="ignore"):
        curv = np.where(den > _EPS_TIE, 2.0 * (abx * bcy - aby * bcx) / den, 0.0)
    return heading, curv


def _apply_ot_velocity_profile(f: Dict[str, np.ndarray], g: Wpnts, ot_vx: np.ndarray, w: np.ndarray, ego_s: float,
                               n_local: int, closed: bool, L: float, p: PathSelectorParameters,
                               current_speed: Optional[float]) -> bool:
    """applyOvertakeVelocityProfile: final-geometry psi/kappa, vx = lerp(global, min(global, OT, sqrt(a_lat/|k|)), w),
    forward-only acceleration limit from the current speed through the ego window, ax recomputed"""
    N = f["x_m"].shape[0]
    if N == 0 or len(g) != N or ot_vx.shape[0] != N or w.shape[0] != N:
        return False
    active = w > 0.0
    modified = active.copy()
    if active.any():
        heading, curv = _geometry_all(f["x_m"], f["y_m"], closed)
        h, k = heading[active], curv[active]
        if not (np.isfinite(h).all() and np.isfinite(k).all()):
            return False
        f["psi_rad"][active] = h
        f["kappa_radpm"][active] = k
        gv, ov = g.vx_mps[active], ot_vx[active]
        if (gv < 0.0).any() or (ov < 0.0).any():
            return False
        lim = np.sqrt(p.ot_lateral_accel_limit_mps2 / np.maximum(np.abs(k), p.ot_curvature_epsilon_radpm))
        otv = np.minimum(np.minimum(gv, ov), lim)
        v = gv + (otv - gv) * w[active]
        if not np.isfinite(v).all() or (v < 0.0).any():
            return False
        f["vx_mps"][active] = v
    if current_speed is not None:
        start = _closest_index(f["s_m"], ego_s, closed, L)
        if start is None:
            return False
        local = [(start + o) % N for o in range(n_local)] if closed else \
            [start + o for o in range(n_local) if start + o < N]
        last_active = None
        for o, i in enumerate(local):
            if w[i] > 0.0:
                last_active = o
        if last_active is not None:
            vx = f["vx_mps"].tolist()
            xs, ys = f["x_m"], f["y_m"]
            prev_speed = max(current_speed, 0.0)
            a2 = 2.0 * p.ot_max_acceleration_mps2
            for o in range(last_active + 1):
                ci = local[o]
                po = 0 if o == 0 else o - 1
                no = 1 if o == 0 else o
                if no >= len(local):
                    vx[ci] = min(vx[ci], prev_speed)
                    modified[ci] = True
                    break
                pi, ni = local[po], local[no]
                dist = math.hypot(float(xs[ni] - xs[pi]), float(ys[ni] - ys[pi]))
                lim = math.sqrt(prev_speed * prev_speed + a2 * dist)
                vx[ci] = min(vx[ci], lim)
                if not math.isfinite(vx[ci]):
                    return False
                prev_speed = vx[ci]
                modified[ci] = True
            f["vx_mps"][:] = vx
    mi = np.nonzero(modified)[0]
    if mi.shape[0]:
        nx = mi + 1
        nx[nx >= N] = 0 if closed else N - 1            # next == index (open end, or N == 1): left as is
        keep = nx != mi
        mi, nx = mi[keep], nx[keep]
        x, y, vx = f["x_m"], f["y_m"], f["vx_mps"]
        dist = np.hypot(x[nx] - x[mi], y[nx] - y[mi])
        with np.errstate(divide="ignore", invalid="ignore"):
            ax = np.where(dist > _EPS_TIE, (vx[nx] * vx[nx] - vx[mi] * vx[mi]) / (2.0 * dist), 0.0)
        if not np.isfinite(ax).all():
            return False
        f["ax_mps2"][mi] = ax
    return True


def _continuity_failure(path: Wpnts, closed: bool, p: PathSelectorParameters) -> Optional[str]:
    """fusedPathContinuityFailure: first segment over max_fused_segment_length_m (Cartesian) or
    max_fused_lateral_jump_m (d), Cartesian reported first"""
    n = len(path)
    if n < 2:
        return FUSED_PATH_INVALID
    x, y, d = path.x_m, path.y_m, path.d_m
    if closed:
        nx, ny, nd = np.roll(x, -1), np.roll(y, -1), np.roll(d, -1)
    else:
        x, y, d, nx, ny, nd = x[:-1], y[:-1], d[:-1], x[1:], y[1:], d[1:]
    with np.errstate(invalid="ignore"):
        cart = np.hypot(nx - x, ny - y) > p.max_fused_segment_length_m
        lat = np.abs(nd - d) > p.max_fused_lateral_jump_m
    bad = cart | lat
    if bad.any():
        i = int(np.argmax(bad))
        return FUSED_CARTESIAN_JUMP if cart[i] else FUSED_LATERAL_JUMP
    return None


def _finalize_fusion(res: OvertakeFusionResult, fused: Wpnts, ego_s: float, n_local: int, closed: bool, L: float,
                     p: PathSelectorParameters, policy: OvertakeFusionPolicy) -> None:
    local = make_local_window(fused, ego_s, n_local, closed, L, True)
    if policy.entry_is_ego_anchored and local is not None and len(local) >= 2:
        cf = _continuity_failure(local, False, p)
    else:
        cf = _continuity_failure(fused, closed, p)
    if cf is not None:
        res.failure_reason = cf
        return
    res.failure_reason = OT_NONE
    res.fused_global_path = fused
    res.local_path = local
    if local is None:
        res.failure_reason = FUSED_PATH_INVALID


def _fuse(prep: _PreparedOT, ego_s: float, n_local: int, closed: bool, L: float, p: PathSelectorParameters,
          entry_blend: EgoRelativeEntryBlend, current_speed: Optional[float], policy: OvertakeFusionPolicy
          ) -> OvertakeFusionResult:
    res = OvertakeFusionResult(failure_reason=OT_INPUT_INVALID)
    g = prep.prepared_global
    ss, se = prep.support_start, prep.support_end
    sl = se - ss
    anchor_u = None
    if entry_blend.active:
        if not _isf(entry_blend.anchor_s) or not _fnn(entry_blend.transition_length_m):
            res.failure_reason = OT_ENTRY_ANCHOR_PROJECTION_FAILED
            return res
        anchor_u = _project_to_unwrapped_support(entry_blend.anchor_s, ss, se, L) if closed \
            else float(entry_blend.anchor_s)
        if anchor_u is None:
            res.failure_reason = OT_ENTRY_ANCHOR_PROJECTION_FAILED
            return res
    # pass 1: support membership and the raw OT fields at each covered global s
    s = g.s_m
    N = s.shape[0]
    lo_b, hi_b = ss - _EPS_SUPPORT, se + _EPS_SUPPORT
    in1 = (s >= lo_b) & (s <= hi_b)
    if closed:
        sL = s + L
        in2 = ~in1 & (sL >= lo_b) & (sL <= hi_b)
        eff = np.where(in2, sL, s)
        inside = in1 | in2
    else:
        eff, inside = s, in1
    fused = {k: getattr(g, k).copy() for k in WPNT_FIELDS}
    if not inside.any():
        _finalize_fusion(res, Wpnts(**fused, stamp=g.stamp), ego_s, n_local, closed, L, p, policy)
        return res
    ii = np.nonzero(inside)[0]
    e_in = eff[ii]
    raw = _interp_ot(e_in, prep)
    if raw is None:
        res.failure_reason = OT_INTERPOLATION_FAILED
        return res
    # seams
    entry_seam = exit_seam = None
    if not inside.all():
        prev = np.roll(inside, 1)
        ent, ext = inside & ~prev, ~inside & prev
        if not closed:
            ent[0] = ext[0] = False
        e, x = np.nonzero(ent)[0], np.nonzero(ext)[0]
        if e.shape[0]:
            entry_seam = int((e[-1] + N - 1) % N) if closed else int(e[-1] - 1)
        if x.shape[0]:
            exit_seam = int(x[-1])
    apply_entry = entry_seam is not None and not policy.entry_is_ego_anchored
    eff_entry = p.ot_entry_blend_length_m if apply_entry else 0.0
    eff_exit = p.ot_exit_blend_length_m if exit_seam is not None else 0.0
    if sl < eff_entry + eff_exit + p.ot_min_unblended_span_m:
        res.failure_reason = OT_BLEND_SPACE_INSUFFICIENT
        return res

    def seam(before: int, after: int, seam_i: int, ot_d: float, invalid: str, check: bool) -> Optional[str]:
        if not _wp_finite(g, seam_i):
            return invalid
        gap = forward_distance(float(g.s_m[before]), float(g.s_m[after]), L, closed)
        if gap is None or not (gap > 0.0):
            return invalid
        if not math.isfinite(math.hypot(float(g.x_m[after] - g.x_m[before]), float(g.y_m[after] - g.y_m[before]))):
            return invalid
        lat = abs(ot_d - float(g.d_m[seam_i]))
        if not math.isfinite(lat):
            return invalid
        if check and lat > p.ot_max_endpoint_lateral_offset_m:
            return OT_ENDPOINT_OFFSET_TOO_LARGE
        return None

    if entry_seam is not None:
        first_inside = (entry_seam + 1) % N if closed else entry_seam + 1
        why = seam(entry_seam, first_inside, entry_seam, float(prep.av.d_m[0]), OT_ENTRY_SEAM_INVALID,
                   not policy.entry_is_ego_anchored)
        if why is not None:
            res.failure_reason = why
            return res
    if exit_seam is not None:
        last_inside = (exit_seam + N - 1) % N if closed else exit_seam - 1
        why = seam(last_inside, exit_seam, exit_seam, float(prep.av.d_m[-1]), OT_EXIT_SEAM_INVALID, True)
        if why is not None:
            res.failure_reason = why
            return res
    # pass 2: blend weights (spatial entry/exit smoothstep, ego-relative entry blend) and the fused fields
    w = np.ones(ii.shape[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        if apply_entry:
            t0 = e_in - ss
            m = t0 < p.ot_entry_blend_length_m
            w = np.where(m, np.minimum(w, _smoothstep(t0 / p.ot_entry_blend_length_m)), w)
        if exit_seam is not None:
            t1 = se - e_in
            m = t1 < p.ot_exit_blend_length_m
            w = np.where(m, np.minimum(w, _smoothstep(t1 / p.ot_exit_blend_length_m)), w)
        if anchor_u is not None:
            uu = e_in - anchor_u
            tl = entry_blend.transition_length_m
            ew = np.where(uu <= 0.0, 0.0, np.where(uu < tl, _smoothstep(uu / tl), 1.0))
            w = np.minimum(w, ew)
    blend = np.zeros(N)
    blend[ii] = w
    for k in _LERP_FIELDS:
        gk = fused[k][ii]
        fused[k][ii] = gk + (raw[k] - gk) * w
    gp = fused["psi_rad"][ii]
    fused["psi_rad"][ii] = _wrap_to_pi(gp + _wrap_to_pi(raw["psi_rad"] - gp) * w)
    ot_vx = np.zeros(N)
    ot_vx[ii] = raw["vx_mps"]
    if not _apply_ot_velocity_profile(fused, g, ot_vx, blend, ego_s, n_local, closed, L, p, current_speed):
        res.failure_reason = OT_VELOCITY_INPUT_INVALID
        return res
    out = Wpnts(**fused, stamp=g.stamp)
    if not path_is_valid(out):
        res.failure_reason = FUSED_PATH_INVALID
        return res
    _finalize_fusion(res, out, ego_s, n_local, closed, L, p, policy)
    return res


def make_overtake_local_path_with_reason(global_: Wpnts, avoidance, ego_s: float, n_local_waypoints: int,
                                         closed_loop: bool, track_length: float, p: PathSelectorParameters,
                                         entry_blend: Optional[EgoRelativeEntryBlend] = None,
                                         current_speed_mps: Optional[float] = None,
                                         policy: Optional[OvertakeFusionPolicy] = None,
                                         _prep: Optional[Tuple[Optional[_PreparedOT], str]] = None
                                         ) -> OvertakeFusionResult:
    """STATIC_AVOIDANCE output: the SQP d(s) interpolated onto the global s-grid, smoothstep-blended over
    ot_entry/exit_blend_length_m at the support seams (no entry blend for an ego-anchored path), speed re-limited
    by sqrt(ot_lateral_accel_limit/|kappa|) and ot_max_acceleration from the current speed; then the ego window."""
    entry_blend = entry_blend or EgoRelativeEntryBlend()
    policy = policy or OvertakeFusionPolicy()
    res = OvertakeFusionResult(failure_reason=OT_INPUT_INVALID)
    if n_local_waypoints <= 0:
        return res
    if current_speed_mps is not None and not math.isfinite(current_speed_mps):
        res.failure_reason = OT_VELOCITY_INPUT_INVALID
        return res
    prep, why = _prep if _prep is not None else _prepare_ot(global_, avoidance, ego_s, closed_loop, track_length, p)
    if prep is None:
        res.failure_reason = why
        return res
    return _fuse(prep, ego_s, n_local_waypoints, closed_loop, track_length, p, entry_blend, current_speed_mps, policy)


def make_overtake_local_path(*args, **kw) -> Optional[Wpnts]:
    return make_overtake_local_path_with_reason(*args, **kw).local_path


def evaluate_candidate_d_at_ego(global_: Wpnts, avoidance, ego_s: float, closed_loop: bool, track_length: float,
                                p: PathSelectorParameters,
                                _prep: Optional[Tuple[Optional[_PreparedOT], str]] = None) -> OvertakeCandidateDResult:
    """the SQP path's own d and psi at exactly ego_s (bracket interpolation)"""
    res = OvertakeCandidateDResult(failure_reason=OT_INPUT_INVALID)
    prep, why = _prep if _prep is not None else _prepare_ot(global_, avoidance, ego_s, closed_loop, track_length, p)
    if prep is None:
        res.failure_reason = why
        return res
    lo_b, hi_b = prep.support_start - _EPS_SUPPORT, prep.support_end + _EPS_SUPPORT
    if lo_b <= ego_s <= hi_b:
        target = ego_s
    elif closed_loop and lo_b <= ego_s + track_length <= hi_b:
        target = ego_s + track_length
    else:
        res.failure_reason = OT_ENTRY_EGO_OUTSIDE_SUPPORT
        return res
    f = _interp_ot(np.array([target]), prep)
    if f is None:
        res.failure_reason = OT_ENTRY_INTERPOLATION_FAILED
        return res
    res.candidate_d, res.candidate_psi = float(f["d_m"][0]), float(f["psi_rad"][0])
    res.failure_reason = OT_NONE
    return res


def select_path_for_state(current_state: str, candidate_state: str, candidate_reason: str, c: Conditions,
                          global_: Wpnts, avoidance, ego_s: float, n_local_waypoints: int, closed_loop: bool,
                          track_length: float, p: PathSelectorParameters, candidate_cause: str = Cause.UNKNOWN,
                          entry_blend: Optional[EgoRelativeEntryBlend] = None,
                          current_speed_mps: Optional[float] = None, policy: Optional[OvertakeFusionPolicy] = None,
                          _fusion=None, _global_local=None) -> PathDecisionResult:
    """PathSelector::selectPathForState (`_fusion`/`_global_local`: callables returning the identical result)"""
    r = PathDecisionResult(final_state=current_state, reason=candidate_reason)
    gl = _global_local or (lambda: make_global_local_path(global_, ego_s, n_local_waypoints, closed_loop,
                                                          p.terminal_duplicate_tolerance_m))
    if candidate_cause == Cause.HOLD_STATIC_AVOIDANCE_NO_SAFE_PATH:
        r.reason = candidate_reason + ": publishing_withheld_until_safe_rejoin"
        return r
    if candidate_state == REACTIVE_RECOVERY:
        r.local_path = Wpnts.empty(0, stamp=global_.stamp if global_ is not None else 0.0)
        r.publish, r.final_state = True, REACTIVE_RECOVERY
        return r
    if candidate_state == STATIC_AVOIDANCE:
        attempted, detail = False, ""
        if c.avoidance_available and avoidance is not None:
            attempted = True
            out = _fusion(entry_blend) if _fusion is not None else make_overtake_local_path_with_reason(
                global_, avoidance, ego_s, n_local_waypoints, closed_loop, track_length, p, entry_blend,
                current_speed_mps, policy)
            r.local_path, detail = out.local_path, out.failure_reason
        if r.local_path is not None:
            r.publish, r.final_state, r.uses_overtake_path = True, STATIC_AVOIDANCE, True
            return r
        r.overtake_fusion_failed = True
        suffix = (": " + detail) if attempted else ""
        if current_state == STATIC_AVOIDANCE and not c.close_to_global_line:
            r.reason = "static_avoidance_path_fusion_failed_and_not_close_to_global_line" + suffix
            return r
        r.local_path = gl()
        if r.local_path is None:
            r.reason = "static_avoidance_path_fusion_failed_and_global_path_failed" + suffix
            return r
        r.publish = True
        r.final_state = current_state if current_state in (TRAILING, STATIC_AVOIDANCE) else GB_TRACK
        r.reason = "static_avoidance_path_fusion_failed" + suffix
        return r
    r.local_path = gl()
    if r.local_path is None:
        r.reason = "global_local_path_generation_failed"
        return r
    r.publish, r.final_state = True, candidate_state
    return r


# ---------------------------------------------------------------------------------------------------------- stuck
@dataclass
class StuckInput:
    now_s: float = NAN
    ego_speed_mps: float = NAN
    ego_s: float = NAN
    track_length_m: float = NAN
    closed_loop: bool = True
    cause: str = STUCK_NONE
    obstacle_present: bool = False
    obstacle_id: int = -1


@dataclass
class StuckResult:
    stuck: bool = False
    obstacle_persistent: bool = False
    active_cause: str = STUCK_NONE
    active_obstacle_id: int = -1
    progress_window_ready: bool = False
    progress_m: float = 0.0
    low_motion_duration_s: float = 0.0


def _signed_delta(prev: float, cur: float, L: float, closed: bool) -> Optional[float]:
    if not (_isf(prev) and _isf(cur)):
        return None
    if not closed:
        return cur - prev
    if not _isf(L) or L <= 0.0:
        return None
    d = math.fmod(cur - prev, L)
    if d > 0.5 * L:
        d -= L
    elif d <= -0.5 * L:
        d += L
    return d


class StuckDetector:
    """stuck = a persistent blocker (same cause and id, dropouts up to obstacle_dropout_grace_s) while
    |speed| <= speed_threshold and |progress over progress_window_s| <= progress_epsilon for duration_s"""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.active_cause = STUCK_NONE
        self.active_obstacle_id = -1
        self.last_obstacle_seen_s: Optional[float] = None
        self.last_update_s: Optional[float] = None
        self.last_raw_s: Optional[float] = None
        self.low_motion_since_s: Optional[float] = None
        self.unwrapped_s = 0.0
        self.samples: deque = deque()

    def _start_cause(self, i: StuckInput) -> None:
        self.reset()
        self.active_cause, self.active_obstacle_id = i.cause, i.obstacle_id
        self.last_obstacle_seen_s = self.last_update_s = i.now_s
        self.last_raw_s = i.ego_s
        self.samples.append((i.now_s, 0.0))

    def update(self, i: StuckInput, p: StuckParameters) -> StuckResult:
        r = StuckResult()
        if not validate_stuck_parameters(p)[0] or not (_isf(i.now_s) and _isf(i.ego_s) and _isf(i.ego_speed_mps)) or \
                (i.closed_loop and (not _isf(i.track_length_m) or i.track_length_m <= 0.0)) or \
                (self.last_update_s is not None and i.now_s < self.last_update_s):
            self.reset()
            return r
        if self.last_update_s is not None and i.now_s - self.last_update_s > p.obstacle_dropout_grace_s:
            self.reset()
        if i.obstacle_present:
            if i.cause == STUCK_NONE:
                self.reset()
                return r
            if self.active_cause != i.cause or self.active_obstacle_id != i.obstacle_id:
                self._start_cause(i)
            else:
                self.last_obstacle_seen_s = i.now_s
        else:
            within = self.active_cause != STUCK_NONE and self.last_obstacle_seen_s is not None and \
                i.now_s - self.last_obstacle_seen_s <= p.obstacle_dropout_grace_s
            if not within:
                self.reset()
                return r
        r.obstacle_persistent = self.active_cause != STUCK_NONE
        r.active_cause, r.active_obstacle_id = self.active_cause, self.active_obstacle_id
        if self.last_raw_s is None:
            self.last_raw_s = i.ego_s
        delta = _signed_delta(self.last_raw_s, i.ego_s, i.track_length_m, i.closed_loop)
        if delta is None:
            self.reset()
            return StuckResult()
        self.unwrapped_s += delta
        self.last_raw_s, self.last_update_s = i.ego_s, i.now_s
        if not self.samples or i.now_s > self.samples[-1][0]:
            self.samples.append((i.now_s, self.unwrapped_s))
        else:
            self.samples[-1] = (i.now_s, self.unwrapped_s)
        while len(self.samples) > 1 and i.now_s - self.samples[1][0] >= p.progress_window_s:
            self.samples.popleft()
        n = len(self.samples)
        r.progress_m = abs(self.samples[-1][1] - self.samples[0][1]) if n > 1 else 0.0
        r.progress_window_ready = n > 1 and self.samples[-1][0] - self.samples[0][0] >= p.progress_window_s
        low_speed = abs(i.ego_speed_mps) <= p.speed_threshold_mps
        little = r.progress_m <= p.progress_epsilon_m
        if not low_speed or not little:
            self.low_motion_since_s = None
            return r
        if self.low_motion_since_s is None:
            self.low_motion_since_s = i.now_s
        r.low_motion_duration_s = i.now_s - self.low_motion_since_s
        r.stuck = r.obstacle_persistent and r.progress_window_ready and r.low_motion_duration_s >= p.duration_s
        return r


# ---------------------------------------------------------------------------------------------------------- recovery rejoin
def recovery_rejoin_frame_satisfied(ego_s: float, ego_d: float, ego_vs: float, ego_yaw: float,
                                    previous_ego_s: Optional[float], track_length: float, global_path_clear: bool,
                                    global_local_path_usable: bool, global_waypoints: Wpnts, closed_loop: bool,
                                    p: RecoveryRejoinParameters) -> bool:
    if not (_isf(ego_s) and _isf(ego_d) and _isf(ego_vs) and _isf(ego_yaw) and _isf(track_length)) or \
            track_length <= 0.0 or global_waypoints is None or len(global_waypoints) == 0 or \
            not global_path_clear or not global_local_path_usable or abs(ego_d) > p.rejoin_lateral_tolerance_m or \
            ego_vs < -p.rejoin_backtrack_tolerance_m:
        return False
    if previous_ego_s is not None:
        delta = ego_s - previous_ego_s
        if closed_loop:
            delta = math.fmod(delta, track_length)
            if delta > 0.5 * track_length:
                delta -= track_length
            elif delta <= -0.5 * track_length:
                delta += track_length
        if delta < -p.rejoin_backtrack_tolerance_m:
            return False
    hd = global_heading_dot(ego_s, ego_yaw, global_waypoints, closed_loop, track_length)
    return hd is not None and hd >= p.rejoin_minimum_heading_dot


def update_rejoin_debounce(previous_frames: int, frame_satisfied: bool, required_frames: int) -> Tuple[int, bool]:
    """-> (consecutive_frames, ready)"""
    frames = previous_frames + 1 if frame_satisfied else 0
    return frames, required_frames > 0 and frames >= required_frames


# ---------------------------------------------------------------------------------------------------------- overtake context
@dataclass
class OvertakeContext:
    active: bool = False
    entry_ego_s: float = NAN
    last_ego_s: float = NAN
    active_ot_end_s: float = NAN
    required_progress_m: float = 0.0
    accumulated_progress_m: float = 0.0
    track_length: float = 0.0
    closed_loop: bool = True
    entry_blend_active: bool = False
    entry_blend_anchor_s: float = NAN
    ot_side: str = ""
    completed: bool = False


@dataclass
class OvertakeEntryRequest:
    entry_ego_s: float = NAN
    active_ot_end_s_raw: float = NAN
    closed_loop: bool = True
    track_length: float = 0.0
    completion_margin_m: float = 0.0
    ot_side: str = ""
    entry_blend_active: bool = False
    entry_blend_anchor_s: float = NAN


@dataclass
class OvertakeEntryTransitionDecision:
    reject: bool = False
    blend_active: bool = False
    entry_lateral_mismatch_m: float = NAN
    blocking_obstacle_start_gap_m: Optional[float] = None
    reason: str = ""


def begin_overtake_context(q: OvertakeEntryRequest) -> Optional[OvertakeContext]:
    """latched at a fresh fused STATIC_AVOIDANCE entry: required progress = forward(entry, OT end) + margin"""
    if not (_isf(q.entry_ego_s) and _isf(q.active_ot_end_s_raw) and _isf(q.track_length)) or q.track_length <= 0.0 \
            or not _fnn(q.completion_margin_m):
        return None
    end = q.active_ot_end_s_raw
    if q.closed_loop:
        end = normalize_s(end, q.track_length)
        if end is None:
            return None
    e2e = forward_distance(q.entry_ego_s, end, q.track_length, q.closed_loop)
    if e2e is None or not (e2e >= 0.0):
        return None
    c = OvertakeContext(active=True, entry_ego_s=q.entry_ego_s, last_ego_s=q.entry_ego_s, active_ot_end_s=end,
                        required_progress_m=e2e + q.completion_margin_m, accumulated_progress_m=0.0,
                        track_length=q.track_length, closed_loop=q.closed_loop,
                        entry_blend_active=q.entry_blend_active, entry_blend_anchor_s=q.entry_blend_anchor_s,
                        ot_side=q.ot_side)
    c.completed = c.accumulated_progress_m >= c.required_progress_m
    return c


def advance_overtake_context(prev: OvertakeContext, current_ego_s: float) -> Tuple[OvertakeContext, bool]:
    """-> (context, ignored_non_finite_input); only strictly positive shortest deltas accumulate"""
    c = replace(prev)
    if not _isf(current_ego_s):
        return c, True
    if not (_isf(prev.last_ego_s)):
        delta = None
    elif not prev.closed_loop:
        delta = current_ego_s - prev.last_ego_s
    elif not _isf(prev.track_length) or prev.track_length <= 0.0:
        delta = None
    else:
        L = prev.track_length
        delta = math.fmod(current_ego_s - prev.last_ego_s, L)
        if delta > L / 2.0:
            delta -= L
        elif delta <= -L / 2.0:
            delta += L
    if delta is not None and delta > 0.0:
        c.accumulated_progress_m = prev.accumulated_progress_m + delta
    c.last_ego_s = current_ego_s
    c.completed = c.accumulated_progress_m >= c.required_progress_m
    return c, False


def evaluate_overtake_entry_transition(candidate_d_at_ego: float, ego_d: float,
                                       blocking_obstacle_start_gap_m: Optional[float],
                                       p: OvertakeParameters) -> OvertakeEntryTransitionDecision:
    d = OvertakeEntryTransitionDecision()
    if not (_isf(candidate_d_at_ego) and _isf(ego_d)):
        d.reject, d.reason = True, "OT_ENTRY_INTERPOLATION_FAILED"
        return d
    d.entry_lateral_mismatch_m = abs(candidate_d_at_ego - ego_d)
    if d.entry_lateral_mismatch_m <= p.overtake_entry_lateral_tolerance_m:
        d.blend_active, d.reason = False, "entry_mismatch_within_tolerance"
        return d
    gap = blocking_obstacle_start_gap_m if blocking_obstacle_start_gap_m is not None else INF
    d.blocking_obstacle_start_gap_m = gap
    if gap < p.overtake_entry_transition_length_m + p.overtake_entry_obstacle_clearance_m:
        d.reject, d.reason = True, "OT_ENTRY_TRANSITION_SPACE_INSUFFICIENT"
        return d
    d.blend_active, d.reason = True, "entry_ego_relative_blend_active"
    return d


# ---------------------------------------------------------------------------------------------------------- observability
def diagnostic_level(readiness_ok: bool, path_publish_ok: bool, path_error: bool, mode: str,
                     enable_static_avoidance: bool, conditions: Conditions) -> int:
    """observability.cpp diagnosticLevel: ERROR on missing input / failed path, WARN while a static blocker waits
    for a usable SQP path, else OK (REACTIVE_RECOVERY is not degraded)"""
    if not readiness_ok or not path_publish_ok or path_error:
        return DIAG_ERROR
    waiting = mode == HEAD_TO_HEAD and enable_static_avoidance and conditions.static_blocking and \
        not conditions.spline_usable
    return DIAG_WARN if waiting else DIAG_OK


# ---------------------------------------------------------------------------------------------------------- the node
#: every declare_parameter of state_machine_node.cpp with its C++ default (global_rejoin_finish_width_m defaults to
#: the resolved rejoin_width_m)
NODE_DEFAULTS: Dict[str, object] = dict(
    mode="timetrials", force_state_enabled=False, force_state="GB_TRACK", enable_static_avoidance=True,
    global_path_timeout_s=1.0, frenet_timeout_s=0.2, obstacle_timeout_s=0.5, static_avoidance_entry_speed_mps=3.0,
    n_local_waypoints=80, publish_rate_hz=40.0, closed_loop=True,
    gb_horizon_m=6.9, lateral_width_gb_m=1.1, rejoin_width_m=0.4,
    global_rejoin_trigger_width_m=0.6, global_rejoin_heading_dot=0.8, global_rejoin_fallback_speed_mps=1.0,
    overtaking_horizon_m=6.9, lateral_width_ot_m=0.3, avoidance_ttl_s=0.5, spline_switch_hysteresis_s=0.2,
    ot_s_match_tolerance_m=0.5, terminal_duplicate_tolerance_m=0.01, overtake_allowed_everywhere=True,
    overtake_zone_starts_m=[], overtake_zone_ends_m=[],
    ot_global_match_tolerance_m=0.5, max_ot_forward_gap_m=0.5, max_fused_segment_length_m=0.75,
    max_fused_lateral_jump_m=0.5, min_ot_unique_mapping_ratio=0.8, ot_entry_blend_length_m=0.75,
    ot_exit_blend_length_m=0.75, ot_min_unblended_span_m=0.5, ot_max_endpoint_lateral_offset_m=0.15,
    ot_lateral_accel_limit_mps2=3.0, ot_max_acceleration_mps2=2.5, ot_curvature_epsilon_radpm=0.01,
    avoidance_entry_is_ego_anchored=False, overtake_rejoin_width_m=0.15, obstacle_pass_margin_m=0.30,
    stuck_speed_threshold_mps=0.10, stuck_progress_window_s=2.0, stuck_progress_epsilon_m=0.25, stuck_duration_s=3.0,
    obstacle_dropout_grace_s=0.30,
    recovery_minimum_duration_s=0.5, recovery_rejoin_lateral_tolerance_m=0.15,
    recovery_rejoin_minimum_heading_dot=0.90, recovery_rejoin_backtrack_tolerance_m=0.05,
    recovery_rejoin_debounce_frames=20,
    overtake_completion_margin_m=0.30, overtake_entry_lateral_tolerance_m=0.05,
    overtake_entry_transition_length_m=1.00, overtake_entry_obstacle_clearance_m=0.30,
    publish_debug_markers=False, local_markers_topic="/local_waypoints/markers", state_marker_topic="/state_marker",
    diagnostics_topic="/diagnostics", diagnostics_rate_hz=2.0, marker_frame_id="map", marker_line_width=0.08,
    publish_local_points=True, local_point_scale=0.10, state_marker_scale=0.8, state_marker_x=0.0,
    state_marker_y=0.0, state_marker_z=1.0,
    global_waypoints_topic="/global_waypoints_scaled", frenet_odom_topic="/car_state/frenet/odom",
    map_odom_topic="/car_state/odom", require_path_epoch_sync=False, obstacles_topic="/perception/obstacles",
    avoidance_topic="/planner/avoidance/otwpnts", local_waypoints_topic="/local_waypoints", state_topic="/state",
    trailing_target_topic="/trailing/target",
)

#: hyu_sqp_planner/launch/sqp_planning.launch.py, the state-machine Node in the race bringup
#: (state_machine_mode:=head_to_head, enable_static_avoidance default true, state_machine_debug_viz default false,
#: state_machine_map_odom_topic default /car_state/odom)
RACE_LAUNCH_OVERRIDES: Dict[str, object] = dict(
    mode="head_to_head", avoidance_entry_is_ego_anchored=True, enable_static_avoidance=True,
    publish_debug_markers=False, map_odom_topic="/car_state/odom")


def synchronized_frenet(fo: FrenetOdom, path_stamp: float) -> FrenetOdom:
    """`/car_state/frenet/odom_path_synchronized`: the converter's output re-stamped with the active path epoch"""
    return replace(fo, stamp=path_stamp)


@dataclass
class Diagnostics:
    """state_machine_node.cpp DiagnosticSnapshot (+ published / blocker_kind / level / t)"""
    t: float = NAN
    published: bool = False
    current_state: str = GB_TRACK
    mode: str = TIMETRIALS
    conditions: Conditions = field(default_factory=Conditions)
    enable_static_avoidance: bool = False
    readiness_ok: bool = False
    path_publish_ok: bool = False
    path_error: bool = False
    global_age_s: float = INF
    frenet_age_s: float = INF
    obstacle_age_s: float = INF
    avoidance_age_s: float = INF
    ego_stuck: bool = False
    stuck_progress_m: float = 0.0
    stuck_duration_s: float = 0.0
    recovery_rejoin_frames: int = 0
    recovery_elapsed_s: float = 0.0
    readiness_reason: str = "waiting_for_global_waypoints"
    failure_reason: str = "waiting_for_global_waypoints"
    selected_path_source: str = "NONE"        # GLOBAL / STATIC_AVOIDANCE_FUSED / REACTIVE_RECOVERY_NO_PATH / NONE
    last_transition_reason: str = "initial_state"
    terminal_duplicate_removed: bool = False
    ot_fusion_failure_count: int = 0
    have_successful_publish: bool = False
    last_successful_publish_t: float = NAN
    active_overtake_context: bool = False
    active_ot_end_s: Optional[float] = None
    overtake_entry_ego_s: Optional[float] = None
    overtake_required_progress_m: Optional[float] = None
    overtake_accumulated_progress_m: Optional[float] = None
    overtake_path_completed: bool = False
    close_to_global_for_overtake: bool = False
    entry_lateral_mismatch_m: Optional[float] = None
    entry_transition_active: bool = False
    entry_transition_anchor_s: Optional[float] = None
    blocking_obstacle_start_gap_m: Optional[float] = None
    heading_dot_to_global: Optional[float] = None
    following_rejoin_only_path: bool = False
    global_rejoin_speed_capped: bool = False
    trailing_target_valid: bool = False
    trailing_target_id: int = -1
    trailing_target_forward_gap_m: Optional[float] = None
    trailing_reason: str = TR_NONE
    ego_speed_mps: float = 0.0
    static_obstacle_gap_m: Optional[float] = None
    nearest_avoidance_blocker_id: Optional[int] = None
    last_overtake_completion_reason: str = "unavailable"
    # port additions for figures
    blocker_kind: str = "NONE"                 # FSM view after the stuck grace: NONE / OPPONENT / STATIC / BOTH
    trailing_target_kind: str = "NONE"         # what /trailing/target carries: NONE / OPPONENT / STATIC
    transition_cause: str = Cause.UNKNOWN      # cause of the candidate transition this cycle
    level: int = DIAG_ERROR                    # diagnostic_level of this snapshot


def _bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


class StateMachine:
    """`hyu_state_machine` node. See the module docstring for the API."""

    def __init__(self, params: Optional[dict] = None, overrides: Optional[dict] = None, race_launch: bool = True):
        supplied = dict(load_ros_params("state_machine.yaml") if params is None else params)
        if race_launch:
            supplied.update(RACE_LAUNCH_OVERRIDES)
        supplied.update(overrides or {})
        eff = dict(NODE_DEFAULTS)
        eff.update(supplied)
        if "global_rejoin_finish_width_m" not in supplied:
            eff["global_rejoin_finish_width_m"] = eff["rejoin_width_m"]
        self.params = eff
        P = eff
        fl = lambda k: float(P[k])  # noqa: E731

        mode = parse_mode(str(P["mode"]))
        if mode is None:
            raise ValueError("Invalid mode parameter: %s" % P["mode"])
        self.mode = mode
        fs = parse_state(str(P["force_state"]))
        if fs is None:
            raise ValueError("Invalid force_state parameter: %s" % P["force_state"])
        self.forced_state = fs
        self.force_state_enabled = _bool(P["force_state_enabled"])
        self.enable_static_avoidance = _bool(P["enable_static_avoidance"])
        self.timeouts = InputTimeouts(fl("global_path_timeout_s"), fl("frenet_timeout_s"), fl("obstacle_timeout_s"))
        self.static_avoidance_entry_speed_mps = fl("static_avoidance_entry_speed_mps")
        self.n_local_waypoints = int(P["n_local_waypoints"])
        self.publish_rate_hz = fl("publish_rate_hz")
        self.closed_loop = _bool(P["closed_loop"])
        self.require_path_epoch_sync = _bool(P["require_path_epoch_sync"])
        self.cp = ConditionParameters(
            closed_loop=self.closed_loop, gb_horizon_m=fl("gb_horizon_m"), lateral_width_gb_m=fl("lateral_width_gb_m"),
            rejoin_width_m=fl("global_rejoin_finish_width_m"),
            overtaking_horizon_m=fl("overtaking_horizon_m"), lateral_width_ot_m=fl("lateral_width_ot_m"),
            avoidance_ttl_s=fl("avoidance_ttl_s"), spline_switch_hysteresis_s=fl("spline_switch_hysteresis_s"),
            ot_s_match_tolerance_m=fl("ot_s_match_tolerance_m"),
            terminal_duplicate_tolerance_m=fl("terminal_duplicate_tolerance_m"),
            overtake_allowed_everywhere=_bool(P["overtake_allowed_everywhere"]),
            overtake_zone_starts_m=[float(v) for v in (P["overtake_zone_starts_m"] or [])],
            overtake_zone_ends_m=[float(v) for v in (P["overtake_zone_ends_m"] or [])],
            overtake_rejoin_width_m=fl("overtake_rejoin_width_m"), obstacle_pass_margin_m=fl("obstacle_pass_margin_m"),
            global_rejoin_trigger_width_m=fl("global_rejoin_trigger_width_m"),
            global_rejoin_heading_dot=fl("global_rejoin_heading_dot"),
            global_rejoin_fallback_speed_mps=fl("global_rejoin_fallback_speed_mps"))
        self.pp = PathSelectorParameters(
            terminal_duplicate_tolerance_m=self.cp.terminal_duplicate_tolerance_m,
            ot_global_match_tolerance_m=fl("ot_global_match_tolerance_m"),
            max_ot_forward_gap_m=fl("max_ot_forward_gap_m"), max_fused_segment_length_m=fl("max_fused_segment_length_m"),
            max_fused_lateral_jump_m=fl("max_fused_lateral_jump_m"),
            min_ot_unique_mapping_ratio=fl("min_ot_unique_mapping_ratio"),
            ot_entry_blend_length_m=fl("ot_entry_blend_length_m"), ot_exit_blend_length_m=fl("ot_exit_blend_length_m"),
            ot_min_unblended_span_m=fl("ot_min_unblended_span_m"),
            ot_max_endpoint_lateral_offset_m=fl("ot_max_endpoint_lateral_offset_m"),
            ot_lateral_accel_limit_mps2=fl("ot_lateral_accel_limit_mps2"),
            ot_max_acceleration_mps2=fl("ot_max_acceleration_mps2"),
            ot_curvature_epsilon_radpm=fl("ot_curvature_epsilon_radpm"))
        self.policy = OvertakeFusionPolicy(_bool(P["avoidance_entry_is_ego_anchored"]))
        self.sp = StuckParameters(fl("stuck_speed_threshold_mps"), fl("stuck_progress_window_s"),
                                  fl("stuck_progress_epsilon_m"), fl("stuck_duration_s"), fl("obstacle_dropout_grace_s"))
        frames = int(P["recovery_rejoin_debounce_frames"])
        self.rp = RecoveryRejoinParameters(fl("recovery_minimum_duration_s"), fl("recovery_rejoin_lateral_tolerance_m"),
                                           fl("recovery_rejoin_minimum_heading_dot"),
                                           fl("recovery_rejoin_backtrack_tolerance_m"), frames if frames > 0 else 0)
        self.op = OvertakeParameters(fl("overtake_completion_margin_m"), fl("overtake_entry_lateral_tolerance_m"),
                                     fl("overtake_entry_transition_length_m"), fl("overtake_entry_obstacle_clearance_m"))
        # validateParameters (marker/diagnostics-rate fallbacks dropped with the markers)
        if not math.isfinite(self.publish_rate_hz) or self.publish_rate_hz <= 0.0:
            self.publish_rate_hz = 40.0
        for name in ("global_path_timeout_s", "frenet_timeout_s", "obstacle_timeout_s"):
            v = getattr(self.timeouts, name)
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(name + " must be finite and positive")
        if not math.isfinite(self.static_avoidance_entry_speed_mps) or self.static_avoidance_entry_speed_mps < 0.0:
            raise ValueError("static_avoidance_entry_speed_mps must be finite and non-negative")
        for what, (ok, why) in (("condition", validate_condition_parameters(self.cp)),
                                ("path selector", validate_path_selector_parameters(self.pp)),
                                ("overtake", validate_overtake_parameters(self.op)),
                                ("stuck", validate_stuck_parameters(self.sp)),
                                ("reactive recovery", validate_recovery_rejoin_parameters(self.rp))):
            if not ok:
                raise ValueError("Invalid %s parameters: %s" % (what, why))
        self.period_s = 1.0 / self.publish_rate_hz
        self.reset()

    # ------------------------------------------------------------------------------------------------ state
    def reset(self) -> None:
        """the node as just constructed (no inputs, GB_TRACK)"""
        self._global: Optional[Wpnts] = None
        self._frenet: Optional[FrenetOdom] = None
        self._map_odom: Optional[Odom] = None
        self._obstacles: Optional[ObstacleArray] = None
        self._avoidance: Optional[OTWpnts] = None
        self._pending_global: Optional[Wpnts] = None
        self._pending_frenet: Optional[FrenetOdom] = None
        self._rx = dict(global_=0.0, frenet=0.0, map_odom=0.0, obstacles=0.0, avoidance=0.0)
        self.current_state = GB_TRACK
        self.trailing_reason = TR_NONE
        self.ot_context = OvertakeContext()
        self.stuck_detector = StuckDetector()
        self.global_rejoin_active = False
        self.rejoin_only_path_active = False
        self.recovery_rejoin_frames = 0
        self.previous_recovery_ego_s: Optional[float] = None
        self.recovery_entered_at_s: Optional[float] = None
        self.diag = Diagnostics(mode=self.mode, enable_static_avoidance=self.enable_static_avoidance)

    # ------------------------------------------------------------------------------------------------ inputs
    def on_global_waypoints(self, msg: Wpnts, t: float) -> None:
        if not self.require_path_epoch_sync:
            self._global, self._rx["global_"] = msg, t
            return
        if self._global is not None and _same_stamp(self._global.stamp, msg.stamp):
            self._global, self._rx["global_"] = msg, t
            return
        self._pending_global = msg
        self._activate_pending(t)

    def on_frenet_odom(self, msg: FrenetOdom, t: float) -> None:
        if not self.require_path_epoch_sync:
            self._frenet, self._rx["frenet"] = msg, t
            return
        if self._global is not None and _same_stamp(self._global.stamp, msg.stamp):
            self._frenet, self._rx["frenet"] = msg, t
            return
        self._pending_frenet = msg
        self._activate_pending(t)

    def _activate_pending(self, t: float) -> None:
        if self._pending_global is None or self._pending_frenet is None or \
                not _same_stamp(self._pending_global.stamp, self._pending_frenet.stamp):
            return
        self._global, self._frenet = self._pending_global, self._pending_frenet
        self._pending_global = self._pending_frenet = None
        self._rx["global_"] = self._rx["frenet"] = t

    def on_map_odom(self, msg: Odom, t: float) -> None:
        self._map_odom, self._rx["map_odom"] = msg, t

    def on_obstacles(self, msg: ObstacleArray, t: float) -> None:
        self._obstacles, self._rx["obstacles"] = msg, t

    def on_avoidance(self, msg: OTWpnts, t: float) -> None:
        self._avoidance, self._rx["avoidance"] = msg, t

    def update(self, t: float, global_waypoints: Optional[Wpnts] = None, frenet_odom: Optional[FrenetOdom] = None,
               map_odom: Optional[Odom] = None, obstacles: Optional[ObstacleArray] = None,
               avoidance: Optional[OTWpnts] = None) -> None:
        """deliver any of the five inputs received at `t` (in this order)"""
        if global_waypoints is not None:
            self.on_global_waypoints(global_waypoints, t)
        if frenet_odom is not None:
            self.on_frenet_odom(frenet_odom, t)
        if map_odom is not None:
            self.on_map_odom(map_odom, t)
        if obstacles is not None:
            self.on_obstacles(obstacles, t)
        if avoidance is not None:
            self.on_avoidance(avoidance, t)

    # ------------------------------------------------------------------------------------------------ timer
    def _age(self, t: float, key: str, have: bool) -> float:
        return max(0.0, t - self._rx[key]) if have else INF

    def _not_published(self):
        self.diag.published = False
        self.diag.level = diagnostic_level(self.diag.readiness_ok, self.diag.path_publish_ok, self.diag.path_error,
                                           self.mode, self.enable_static_avoidance, self.diag.conditions)
        return self.current_state, None, None

    def step(self, t: float) -> Tuple[str, Optional[Wpnts], Optional[ObstacleArray]]:
        """one 40 Hz timer callback (onTimer) at sim time t"""
        d = self.diag
        d.t = t
        if self.n_local_waypoints <= 0:
            d.readiness_ok, d.path_publish_ok, d.path_error = False, False, True
            d.failure_reason = "invalid_n_local_waypoints"
            return self._not_published()

        g, fo, mo, obs, av = self._global, self._frenet, self._map_odom, self._obstacles, self._avoidance
        global_age = self._age(t, "global_", g is not None)
        frenet_age = self._age(t, "frenet", fo is not None)
        map_age = self._age(t, "map_odom", mo is not None)
        obstacle_age = self._age(t, "obstacles", obs is not None)
        avoidance_age = self._age(t, "avoidance", av is not None)
        status = InputStatus(
            have_global_waypoints=g is not None,
            have_usable_global_waypoint=g is not None and len(g) > 0 and bool(np.isfinite(g.s_m).all()),
            have_frenet_odom=fo is not None, have_obstacles=obs is not None, have_avoidance_path_message=av is not None,
            ego_s=fo.s if fo is not None else NAN, ego_d=fo.d if fo is not None else NAN,
            global_age_s=global_age, frenet_age_s=frenet_age, obstacle_age_s=obstacle_age,
            avoidance_age_s=avoidance_age)
        ready, why = evaluate_readiness(self.mode, status, self.timeouts)
        # recordInputDiagnostics
        d.current_state, d.mode, d.enable_static_avoidance = self.current_state, self.mode, self.enable_static_avoidance
        d.readiness_ok, d.readiness_reason = ready, why
        d.global_age_s, d.frenet_age_s, d.obstacle_age_s, d.avoidance_age_s = \
            global_age, frenet_age, obstacle_age, avoidance_age
        d.path_publish_ok, d.selected_path_source, d.path_error = False, "NONE", False
        d.trailing_target_valid, d.trailing_target_id, d.trailing_target_forward_gap_m = False, -1, None
        d.trailing_target_kind = "NONE"
        d.trailing_reason, d.ego_speed_mps, d.static_obstacle_gap_m = self.trailing_reason, 0.0, None
        if not ready:
            d.failure_reason = why
            return self._not_published()

        current_s, ego_d, speed = fo.s, fo.d, fo.vs
        n_local, closed = self.n_local_waypoints, self.closed_loop
        ev = evaluate_conditions(ConditionInputs(g, current_s, ego_d, obs, av is not None, av, avoidance_age, t),
                                 self.cp)
        if not ev.valid or ev.track_length_m is None:
            d.path_error, d.failure_reason = True, ev.reason
            return self._not_published()
        c = replace(ev.conditions)
        L = ev.track_length_m

        # per-cycle memo: identical calls inside this cycle are computed once
        memo: dict = {}

        def prep():
            if "prep" not in memo:
                memo["prep"] = _prepare_ot(g, av, current_s, closed, L, self.pp)
            return memo["prep"]

        def fusion(eb: Optional[EgoRelativeEntryBlend]):
            key = ("fusion",) if (eb is None or not eb.active) else ("fusion", eb.anchor_s, eb.transition_length_m)
            if key not in memo:
                memo[key] = make_overtake_local_path_with_reason(g, av, current_s, n_local, closed, L, self.pp, eb,
                                                                 speed, self.policy, _prep=prep())
            return memo[key]

        def candidate():
            if "cand" not in memo:
                memo["cand"] = evaluate_candidate_d_at_ego(g, av, current_s, closed, L, self.pp, _prep=prep())
            return memo["cand"]

        def global_local():
            if "gl" not in memo:
                memo["gl"] = make_global_local_path(g, current_s, n_local, closed, self.cp.terminal_duplicate_tolerance_m)
            return memo["gl"]

        fresh_yaw = None
        if mo is not None and map_age <= self.timeouts.frenet_timeout_s:
            yaw = math.atan2(math.sin(mo.yaw), math.cos(mo.yaw)) if math.isfinite(mo.yaw) else NAN
            if math.isfinite(yaw):
                fresh_yaw = yaw
        # Global Rejoin sub-mode
        hd = global_heading_dot(current_s, fresh_yaw, g, closed, L) if fresh_yaw is not None else None
        c.global_rejoin_heading_ok = hd is not None and hd >= self.cp.global_rejoin_heading_dot - _EPS_ENTRY
        self.global_rejoin_active = update_global_rejoin_active(self.global_rejoin_active, ego_d,
                                                                c.global_rejoin_heading_ok, self.cp)
        c.global_rejoin_needed = self.global_rejoin_active
        c.following_rejoin_only_path = self.current_state == STATIC_AVOIDANCE and self.rejoin_only_path_active
        d.heading_dot_to_global = hd

        # SQP gate: the real fusion result and the entry check feed spline_usable / reactive entry
        rejoin_entry_wanted = self.current_state != STATIC_AVOIDANCE and not c.close_to_global_line
        evaluate_reactive_entry = (self.current_state == REACTIVE_RECOVERY or rejoin_entry_wanted) and \
            c.avoidance_available
        fusion_ready = False
        if (c.spline_usable or evaluate_reactive_entry) and av is not None:
            fusion_ready = fusion(None).local_path is not None
            if c.spline_usable:
                c.spline_usable = fusion_ready
        cand = None
        if (c.spline_usable or evaluate_reactive_entry) and av is not None and self.current_state != STATIC_AVOIDANCE:
            cand = candidate()
            static_gap = ev.nearest_static_blocker.forward_gap_m if ev.nearest_static_blocker is not None else None
            if c.spline_usable:
                c.spline_usable = cand.candidate_d is not None and not evaluate_overtake_entry_transition(
                    cand.candidate_d if cand.candidate_d is not None else 0.0, ego_d, static_gap, self.op).reject
        if evaluate_reactive_entry:
            d.entry_lateral_mismatch_m = None
            if cand is not None and cand.candidate_d is not None:
                mismatch = abs(cand.candidate_d - ego_d)
                d.entry_lateral_mismatch_m = mismatch
                hdot = math.cos(fresh_yaw - cand.candidate_psi) \
                    if (cand.candidate_psi is not None and fresh_yaw is not None) else NAN
                c.reactive_avoidance_entry_ready = (
                    fusion_ready and cand.candidate_psi is not None and fresh_yaw is not None and
                    not c.avoidance_opponent_blocking and
                    mismatch <= self.op.overtake_entry_lateral_tolerance_m + _EPS_ENTRY and
                    speed >= -_REVERSE_NOISE - _EPS_ENTRY and
                    hdot >= self.rp.rejoin_minimum_heading_dot - _EPS_ENTRY)
        c.static_avoidance_entry_speed_ready = math.isfinite(speed) and abs(speed) <= self.static_avoidance_entry_speed_mps
        d.ego_speed_mps = speed
        d.static_obstacle_gap_m = ev.nearest_static_blocker.forward_gap_m if ev.nearest_static_blocker else None
        d.nearest_avoidance_blocker_id = ev.nearest_avoidance_blocker.obstacle.id if ev.nearest_avoidance_blocker \
            else None

        # stuck
        si = StuckInput(now_s=t, ego_speed_mps=speed, ego_s=current_s, track_length_m=L, closed_loop=closed)
        sa_active = self.current_state == STATIC_AVOIDANCE
        if sa_active and ev.nearest_avoidance_blocker is not None:
            b = ev.nearest_avoidance_blocker.obstacle
            si.cause, si.obstacle_present, si.obstacle_id = (STUCK_STATIC if b.is_static else STUCK_OPPONENT), True, b.id
        elif not sa_active and ev.nearest_opponent_blocker is not None:
            si.cause, si.obstacle_present, si.obstacle_id = STUCK_OPPONENT, True, ev.nearest_opponent_blocker.obstacle.id
        elif ev.nearest_static_blocker is not None:
            si.cause, si.obstacle_present, si.obstacle_id = STUCK_STATIC, True, ev.nearest_static_blocker.obstacle.id
        elif ev.nearest_opponent_blocker is not None:
            si.cause, si.obstacle_present, si.obstacle_id = STUCK_OPPONENT, True, ev.nearest_opponent_blocker.obstacle.id
        stuck = self.stuck_detector.update(si, self.sp)
        c.ego_stuck = stuck.stuck
        if not si.obstacle_present and stuck.obstacle_persistent:
            if stuck.active_cause == STUCK_OPPONENT:
                c.opponent_blocking = True
            elif stuck.active_cause == STUCK_STATIC:
                c.static_blocking = True
            c.global_path_blocked = True
        d.ego_stuck, d.stuck_progress_m, d.stuck_duration_s = stuck.stuck, stuck.progress_m, stuck.low_motion_duration_s

        # REACTIVE_RECOVERY -> GB_TRACK gate
        gl_candidate = global_local()
        if self.current_state == REACTIVE_RECOVERY:
            if self.recovery_entered_at_s is None:
                self.recovery_entered_at_s = t
            elapsed = t - self.recovery_entered_at_s
            frame_ready = elapsed >= self.rp.minimum_duration_s
            if frame_ready and fresh_yaw is not None:
                frame_ready = recovery_rejoin_frame_satisfied(
                    current_s, ego_d, speed, fresh_yaw, self.previous_recovery_ego_s, L, not c.global_path_blocked,
                    gl_candidate is not None, g, closed, self.rp)
            else:
                frame_ready = False
            self.recovery_rejoin_frames, c.global_rejoin_ready = update_rejoin_debounce(
                self.recovery_rejoin_frames, frame_ready, self.rp.rejoin_debounce_frames)
            self.previous_recovery_ego_s = current_s
            d.recovery_elapsed_s = elapsed
        else:
            self.recovery_rejoin_frames = 0
            self.previous_recovery_ego_s = None
            self.recovery_entered_at_s = None
            d.recovery_elapsed_s = 0.0
        d.recovery_rejoin_frames = self.recovery_rejoin_frames

        # static-avoidance completion progress
        if self.current_state == STATIC_AVOIDANCE and self.ot_context.active:
            self.ot_context, _ignored = advance_overtake_context(self.ot_context, current_s)
            c.overtake_path_completed, c.active_overtake_context_valid = self.ot_context.completed, True
        else:
            c.overtake_path_completed, c.active_overtake_context_valid = False, False
        d.terminal_duplicate_removed = ev.terminal_duplicate_removed
        d.overtake_path_completed, d.close_to_global_for_overtake = c.overtake_path_completed, \
            c.close_to_global_for_overtake

        # transition
        tr = transition(self.current_state, self.mode, c, self.enable_static_avoidance, self.trailing_reason)
        cs, creason, ccause, ctr = tr.next_state, tr.reason, tr.cause, tr.trailing_reason
        if self.force_state_enabled:
            cs, creason, ccause, ctr = self.forced_state, "force_state_" + self.forced_state, Cause.FORCED_STATE, TR_NONE
            if self.forced_state == TRAILING:
                if ev.nearest_opponent_blocker is not None:
                    ctr = TR_OPPONENT
                elif ev.nearest_static_blocker is not None:
                    ctr = TR_STATIC
        if ccause == Cause.STATIC_AVOIDANCE_COMPLETED_GLOBAL_REJOIN:
            d.last_overtake_completion_reason = creason

        # ego-relative entry blend: decided at a fresh entry, reused as latched afterwards
        entry_blend = EgoRelativeEntryBlend()
        fresh_entry = cs == STATIC_AVOIDANCE and self.current_state != STATIC_AVOIDANCE
        if fresh_entry and av is not None:
            cr = candidate()
            gap = ev.nearest_static_blocker.forward_gap_m if ev.nearest_static_blocker is not None else None
            d.blocking_obstacle_start_gap_m = gap
            if cr.candidate_d is None:
                cs, creason, ccause = TRAILING, cr.failure_reason, Cause.STATIC_WAITING_FOR_SPLINE
                d.entry_lateral_mismatch_m = None
            else:
                dec = evaluate_overtake_entry_transition(cr.candidate_d, ego_d, gap, self.op)
                d.entry_lateral_mismatch_m = dec.entry_lateral_mismatch_m
                if dec.reject:
                    cs, creason, ccause = TRAILING, dec.reason, Cause.STATIC_WAITING_FOR_SPLINE
                else:
                    entry_blend = EgoRelativeEntryBlend(dec.blend_active, current_s,
                                                        self.op.overtake_entry_transition_length_m)
        elif self.current_state == STATIC_AVOIDANCE and self.ot_context.active:
            entry_blend = EgoRelativeEntryBlend(self.ot_context.entry_blend_active, self.ot_context.entry_blend_anchor_s,
                                                self.op.overtake_entry_transition_length_m)
        d.entry_transition_active = entry_blend.active
        d.entry_transition_anchor_s = entry_blend.anchor_s if entry_blend.active else None
        d.conditions = replace(c)
        d.transition_cause = ccause

        pd = select_path_for_state(self.current_state, cs, creason, c, g, av, current_s, n_local, closed, L, self.pp,
                                   ccause, entry_blend, speed, self.policy, _fusion=fusion, _global_local=global_local)
        if pd.overtake_fusion_failed:
            d.ot_fusion_failure_count += 1
        if not pd.publish or pd.local_path is None:
            d.path_error, d.failure_reason = True, pd.reason
            return self._not_published()

        local = pd.local_path.copy()
        local.stamp = t
        prev_state, prev_tr = self.current_state, self.trailing_reason
        self.current_state = pd.final_state
        if self.current_state == TRAILING:
            if ctr != TR_NONE:
                self.trailing_reason = ctr
            elif prev_state != TRAILING:
                self.trailing_reason = TR_NONE
        else:
            self.trailing_reason = TR_NONE

        # static-avoidance context lifecycle
        if self.current_state == STATIC_AVOIDANCE:
            if pd.publish and pd.uses_overtake_path and fresh_entry:
                q = OvertakeEntryRequest(entry_ego_s=current_s, active_ot_end_s_raw=float(av.wpnts.s_m[-1]),
                                         closed_loop=closed, track_length=L,
                                         completion_margin_m=self.op.overtake_completion_margin_m, ot_side=av.ot_side,
                                         entry_blend_active=entry_blend.active,
                                         entry_blend_anchor_s=entry_blend.anchor_s)
                self.rejoin_only_path_active = av.ot_line == "rejoin"
                self.ot_context = begin_overtake_context(q) or OvertakeContext()
        else:
            self.ot_context = OvertakeContext()
            self.rejoin_only_path_active = False
        d.following_rejoin_only_path = self.rejoin_only_path_active
        d.active_overtake_context = self.ot_context.active
        if self.ot_context.active:
            d.active_ot_end_s, d.overtake_entry_ego_s = self.ot_context.active_ot_end_s, self.ot_context.entry_ego_s
            d.overtake_required_progress_m = self.ot_context.required_progress_m
            d.overtake_accumulated_progress_m = self.ot_context.accumulated_progress_m
        else:
            d.active_ot_end_s = d.overtake_entry_ego_s = None
            d.overtake_required_progress_m = d.overtake_accumulated_progress_m = None

        # Global Rejoin priority 3: cap the plain global path while the sub-mode is latched
        cap = c.global_rejoin_needed and self.current_state == GB_TRACK and not pd.uses_overtake_path
        if cap:
            local = cap_path_speed(local, self.cp.global_rejoin_fallback_speed_mps)
        d.global_rejoin_speed_capped = cap

        d.current_state, d.trailing_reason = self.current_state, self.trailing_reason
        d.path_publish_ok, d.path_error, d.failure_reason = True, False, "none"
        d.selected_path_source = "REACTIVE_RECOVERY_NO_PATH" if self.current_state == REACTIVE_RECOVERY else \
            ("STATIC_AVOIDANCE_FUSED" if pd.uses_overtake_path else "GLOBAL")
        d.have_successful_publish, d.last_successful_publish_t = True, t
        if prev_state != self.current_state or prev_tr != self.trailing_reason:
            d.last_transition_reason = pd.reason

        # /trailing/target
        trailing = ObstacleArray(stamp=obs.stamp if obs is not None else local.stamp)
        blocker = None
        if self.current_state == TRAILING:
            if self.trailing_reason == TR_OPPONENT and ev.nearest_opponent_blocker is not None:
                blocker = ev.nearest_opponent_blocker
            elif self.trailing_reason == TR_STATIC and ev.nearest_static_blocker is not None:
                blocker = ev.nearest_static_blocker
        elif self.current_state == STATIC_AVOIDANCE and ev.nearest_avoidance_opponent_blocker is not None:
            blocker = ev.nearest_avoidance_opponent_blocker
        if blocker is not None:
            trailing.obstacles.append(replace(blocker.obstacle))
            d.trailing_target_valid, d.trailing_target_id = True, blocker.obstacle.id
            d.trailing_target_forward_gap_m = blocker.forward_gap_m
            d.trailing_target_kind = TR_STATIC if blocker.obstacle.is_static else TR_OPPONENT
        d.blocker_kind = "BOTH" if (c.opponent_blocking and c.static_blocking) else \
            (TR_OPPONENT if c.opponent_blocking else (TR_STATIC if c.static_blocking else "NONE"))
        d.published = True
        d.level = diagnostic_level(d.readiness_ok, d.path_publish_ok, d.path_error, self.mode,
                                   self.enable_static_avoidance, d.conditions)
        return self.current_state, local, trailing

    @property
    def state_topic(self) -> str:
        """what /state carries now"""
        return state_topic_string(self.current_state)
