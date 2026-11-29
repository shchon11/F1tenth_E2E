"""The car's final controller, `control/before_allright_controller` (HYU_WS 5398fba), ported to plain Python.

Ports, formula for formula:
- `src/before_allright_controller.cpp`  the node (`Controller` here): callbacks, freshness checks, the 40 Hz loop,
  the REACTIVE_RECOVERY branch, the 5 s local-waypoint timeout and the stop command
- `src/utils.cpp`                       `predict_future_pose`, `l1_eta_from_future_anchor`,
  `mean_abs_curvature_window`, `curvature_reduced_l1`, `compute_disparity_target_command`, the steering table
  (`SteeringLUT`) and `MAP_Controller` (`MAPController` here)
- `src/trailing_control.cpp`            `extract_trailing_target`, `calculate_closed_track_length`,
  `calculate_trailing_control`
- `src/disparity_extender.cpp`          `disparity_plan`

Configuration as raced (`scripts/race_bringup.launch.py` -> `controller_launch.py controller_mode:=MAP mod:=real
overtake_control_mode:=lookahead_only`): `config/l1_params.yaml` (copied verbatim to
`library/drivers/hyu_ws/params/l1_params.yaml`) and, for mod=real, `config/SRX1-0427_pacejka_lookup_table.csv` (the
launch file's PythonExpression picks SIM_linear only for mod == 'sim'; the NUC4/UNICORN tables are commented out).
`/frenet/odom` is remapped to `/car_state/frenet/odom`, `/odom` stays `/odom` (VESC wheel odometry).

API
    ctl = Controller(params=None, overrides=None, lut="SRX1-0427_pacejka_lookup_table.csv")
    ctl.params                      the effective parameter dict (YAML + race launch arguments + overrides)
    # inputs, one setter per subscription / TF lookup (t = receive time in sim seconds; default: the message stamp)
    ctl.set_pose(Pose2D | None)     TF map->base_link (rear axle). The node looks up the LATEST transform every cycle,
                                    so the last pose given is used until a new one arrives; None = lookup fails.
    ctl.on_odom(Odom)               /odom: speed_now = twist.linear.x (wheel speed)
    ctl.on_frenet(FrenetOdom)       /car_state/frenet/odom
    ctl.on_local_waypoints(Wpnts)   /local_waypoints (an empty array is ignored, as in the node)
    ctl.on_imu(Imu, t)              /sensors/imu/raw (rad/s and g, as the car's VESC driver published)
    ctl.on_state(str)               /state ("StateType.GB_TRACK" ...)
    ctl.on_trailing_target(ObstacleArray, t)   /trailing/target
    ctl.on_global_waypoints_scaled(Wpnts)      /global_waypoints_scaled (only its closed length is used: trailing)
    ctl.on_scan(Scan, t)            /scan (read only in REACTIVE_RECOVERY)
    cmd = ctl.step(t, pose=..., odom=..., ...)  one 40 Hz timer tick; keyword inputs are applied first with receive
                                    time t. Returns (speed [m/s], steering_angle [rad], acceleration [m/s^2]):
        None                        the node publishes nothing (no TF yet, or /odom, frenet or /local_waypoints missing)
        (0.0, 0.0, -5.0)            `publish_stop_command` (invalid future pose / L1 geometry / steering, or an
                                    invalid or stale scan in REACTIVE_RECOVERY)
        (v, delta, 0.0)             a normal /drive (MAP, trailing or recovery); (0.0, 0.0, 0.0) after 5 s without a
                                    non-empty /local_waypoints (the node zeroes speed and steering but sets no brake)
    ctl.diag                        `ControllerDiag` of the last step: mode (MAP / TRAILING / RECOVERY), L1 distance and
                                    point, a_lat, LUT steering, future pose, nearest indices, profile speed, ...
    SteeringLUT(path).lookup(a_lat, v)  the table inversion on its own

Rate: the node runs a 40 Hz wall timer (`rate_ = 40`); call `step` every 0.025 s of sim time. Inputs arrive at their
own rates on the car (/odom and IMU 50 Hz, frenet 49 Hz, /local_waypoints 40 Hz, /scan 40 Hz).

Steering table (SRX1-0427, 134 x 86)
- row 0, columns 1..85: speed axis 0.5 .. 9.0 m/s (step 0.1012); column 0, rows 1..133: steering axis 0 .. 0.53 rad
  (step 0.002 up to 0.5197, last row 0.53 all NaN); cells: lateral acceleration [m/s^2].
- `lookup(a_lat, v)`: the NEAREST speed column (no interpolation in v; ties to the lower speed). Outside 0.5..9.0 m/s
  (also v < 0) the edge column is used. In that column (cut at its first NaN: the a_lat the tyre model reaches) the
  nearest a_lat cell and its closer neighbour are interpolated linearly. Nearest cell = the first row (a_lat 0): the
  steering is 0 (so |a_lat| below half the first step gives 0). Nearest cell = the last valid row: linear
  EXTRAPOLATION through the last two rows (unbounded; the controller clamps to 0.45 rad later). Sign of a_lat
  restored at the end (a_lat <= 0 -> -steer).

Quirks kept as the car ran them (and where they are)
1. IMU acceleration buffer (`Controller.on_imu`, node `imu_cb`): `acc_now_` is Zero(10) but the shift uses
   window_size 8: `head(7) = tail(7)` copies slots 3..9 to 0..6, then slot 7 = ax, slots 8, 9 stay 0. Verified by
   compiling that statement against Eigen 3 (x86 -O2 and -O3 -march=native): the buffer holds only the last THREE
   samples, at slots 1, 4, 7; `acc_scaling` compares their sum / 10 with +-0.8. (The survey's "8 of 10 slots, mean
   x0.8" is not what Eigen does.) With ax in g, the scalers 1.2 / 0.9 would need a 3-sample sum of 8 g: never on the car.
2. `static bool first_steering_calculation` (utils.cpp `calc_steering_angle`): the first steering of the process skips
   the 0.4 rad/cycle rate limit. Per `MAPController` instance here (one controller per process on the car).
3. `static last_position / same_position_count` (node `map_cycle`): logging only; kept as `diag.same_position_count`.
4. `calc_speed_command` runs BEFORE `calc_L1_point`, so the lateral-error/curvature speed correction uses the
   curvature average (`curvature_waypoints_`) of the PREVIOUS cycle (0 on the first).
5. a_lat and the LUT use the current speed (`speed_now_`), not the profile speed (the "2025.10.31 수정 1/2" edits).
6. The future pose moves only the L1 search anchor and the L1 vector origin; eta uses the CURRENT yaw.
7. `previous_reactive_steering_` is never reset when recovery ends (inert: ftg_steer_ema = 0).
8. The 5 s waypoint timeout zeroes the command but the MAP controller has already stored the computed steering as
   its previous steering (used by the next future-pose prediction).

Differences from the original
- Clock: the wall clock / steady clock are replaced by the sim time `t` of `step` and of the setters (receive time
  defaults to the message stamp). IMU age (<= imu_prediction_timeout_s), trailing-target source and receive age
  (<= trailing_target_timeout_s) and scan age (<= scan_timeout_s) compare against it.
- Not ported: RViz markers (/lookahead_point, /before_allright_controller/future_position), the DisparityPlan debug
  topic, the parameter services and parameter-event updates (parameters are fixed at construction), the SIGINT handler
  (5 stop commands; `stop_command()` gives the command), `wait_for_messages` (no effect on driving: its spin_some
  runs the same timer callback, which itself waits for the inputs), log messages.
- Dead code skipped: the `speed_lookahead_for_steer` waypoint lookup in `calc_steering_angle` feeds only an unused
  value ([[maybe_unused]] speed_for_lu); the ratio, s, psi and ax columns of the waypoint matrix are never read.
- Parameters: the node reads every l1 value from the YAML (yaml-cpp throws on a missing key; there is no other
  default), so keys missing in `params` fall back to the shipped l1_params.yaml. The FloatingPointRange of each
  `declare_double` (from, to, step, rclcpp's 100-ulp equality) and `reactive_parameter_error` are checked at
  construction and raise ValueError where the node would fail to start. YAML keys the node never declares
  (vel_accel_mode, vel_ctr_*, allow_accel_trailing, trailing_mode, prioritize_dyn) stay in `params`, unused as on
  the car. `overtake_control_mode` defaults to the race value lookahead_only (the node's own default is baseline).
- Floating point: Eigen reductions (mean) and possible FMA contraction on the Orin (aarch64) may differ from numpy by
  an ulp; everything else uses the same operation order.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .common import (FrenetOdom, Imu, ObstacleArray, Odom, Pose2D, Scan, Wpnts, lib_path, load_ros_params)

RATE_HZ = 40
STOP_COMMAND = (0.0, 0.0, -5.0)
DEFAULT_LUT = "SRX1-0427_pacejka_lookup_table.csv"
SIM_LUT = "SIM_linear_lookup_table.csv"
MAX_STEERING_ANGLE = 0.45          # utils.cpp calc_steering_angle (comment says 0.48, code says 0.45)
STEERING_RATE_THRESHOLD = 0.4      # rad per 40 Hz cycle
_NAN = float("nan")

#: race launch arguments (controller_launch.py with mod:=real, controller_mode:=MAP, overtake_control_mode:=lookahead_only)
RACE_LAUNCH = {
    "mode": "MAP",
    "overtake_control_mode": "lookahead_only",
    "lookup_table_path": DEFAULT_LUT,
    "map_frame": "map",
    "base_link_frame": "base_link",
    "scan_topic": "/scan",
    "reactive_debug_topic": "/planner/avoidance/disparity_plan",
    "use_sim_time": False,
}

#: declare_l1_dynamic_parameters_from_yaml: FloatingPointRange(from, to, step) of every declared double
L1_PARAMETER_RANGES = {
    "t_clip_min": (0.0, 1.5, 0.01), "t_clip_max": (0.0, 10.0, 0.01), "m_l1": (0.0, 1.0, 0.001),
    "q_l1": (-1.0, 1.0, 0.001), "speed_lookahead": (0.0, 1.0, 0.01), "lat_err_coeff": (0.0, 1.0, 0.01),
    "acc_scaler_for_steer": (0.0, 1.5, 0.01), "dec_scaler_for_steer": (0.0, 1.5, 0.01),
    "start_scale_speed": (0.0, 10.0, 0.01), "end_scale_speed": (0.0, 10.0, 0.01),
    "downscale_factor": (0.0, 0.5, 0.01), "speed_lookahead_for_steer": (0.0, 0.2, 0.01),
    "diff_threshold": (0.0, 20.0, 0.1), "deacc_gain": (0.0, 1.0, 0.01),
    "trailing_gap": (0.0, 20.0, 0.01), "trailing_vel_gain": (0.0, 10.0, 0.01),
    "trailing_p_gain": (0.0, 20.0, 0.001), "trailing_i_gain": (0.0, 20.0, 0.001),
    "trailing_d_gain": (0.0, 20.0, 0.001), "blind_trailing_speed": (0.0, 20.0, 0.01),
    "trailing_target_timeout_s": (0.01, 10.0, 0.01),
    "curvature_factor": (0.0, 1.0, 0.001), "future_constant": (0.0, 1.0, 0.001), "wheelbase": (0.1, 1.0, 0.0001),
    "lambda_weight": (0.0, 1.0, 0.01), "gamma_weight": (0.0, 1.0, 0.01),
    "t_clip_min_overtake": (0.0, 10.0, 0.01), "overtake_lookahead_scale": (0.5, 1.0, 0.01),
    "imu_yaw_rate_sign": (-1.0, 1.0, 2.0), "imu_prediction_timeout_s": (0.001, 10.0, 0.001),
    "scan_timeout_s": (0.001, 10.0, 0.001),
    "disparity_steering_consistency_tolerance_rad": (0.0, 1.0, 0.001),
    "minimum_disparity_control_point_distance_m": (0.0, 10.0, 0.001),
    "ftg_max_lidar_dist": (0.01, 100.0, 0.01), "ftg_max_speed": (0.0, 20.0, 0.01),
    "ftg_track_width": (0.0, 20.0, 0.01), "ftg_front_fov_deg": (0.01, 360.0, 0.01),
    "ftg_smooth_deg": (0.0, 180.0, 0.01), "ftg_disp_thresh": (0.0, 100.0, 0.01),
    "ftg_bubble_m": (0.0, 10.0, 0.01), "ftg_gap_depth_weight": (0.0, 1.0, 0.01),
    "ftg_steer_ema": (0.0, 1.0, 0.01), "ftg_max_steer": (0.0, 1.57, 0.001),
    "ftg_controller_wheelbase": (0.01, 2.0, 0.001), "ftg_compatibility_control_distance": (0.051, 10.0, 0.001),
}


# ---------------------------------------------------------------------------------------------------------- helpers
def _clamp(v, lo, hi):
    """utils::clamp / std::clamp: (v < lo) ? lo : (hi < v) ? hi : v (NaN passes through)"""
    return lo if v < lo else (hi if hi < v else v)


def _doubles_equal(x: float, y: float, ulp: float = 100.0) -> bool:
    """rclcpp node_parameters.cpp __are_doubles_equal"""
    return abs(x - y) <= np.finfo(float).eps * abs(x + y) * ulp


def check_parameter_range(name: str, value: float, rng: Tuple[float, float, float]) -> None:
    """rclcpp's FloatingPointRange check at declare_parameter; raises ValueError where the node would throw"""
    lo, hi, step = rng
    v = float(value)
    if _doubles_equal(v, lo) or _doubles_equal(v, hi):
        return
    if v < lo or v > hi or not math.isfinite(v):
        raise ValueError(f"parameter {name}={v} is outside [{lo}, {hi}]")
    if step == 0.0:
        return
    q = (v - lo) / step                       # std::round: half away from zero
    rounded = math.copysign(math.floor(abs(q) + 0.5), q)
    if _doubles_equal(v, lo + rounded * step):
        return
    raise ValueError(f"parameter {name}={v} is not on the step {step} from {lo}")


def is_overtake_state_string(value: str) -> bool:
    return value in ("STATIC_AVOIDANCE", "StateType.STATIC_AVOIDANCE", "OVERTAKE", "StateType.OVERTAKE")


def parse_overtake_control_mode(value: str) -> Optional[str]:
    return value if value in ("baseline", "lookahead_only") else None


# ---------------------------------------------------------------------------------------------------------- steering table
_NUM_PREFIX = re.compile(r"^[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?|nan)", re.IGNORECASE)


def _stod_or_nan(cell: str) -> float:
    """std::stod (leading number, rest ignored); a cell that does not start with a number is NaN"""
    try:
        return float(cell)
    except ValueError:
        m = _NUM_PREFIX.match(cell)
        return float(m.group(0)) if m else _NAN


def load_csv_matrix(path: str) -> np.ndarray:
    """`LookupSteerAngleImpl::load_csv_matrix`: rows by line, cells by ',', blanks/tabs trimmed at the ends, empty or
    unparsable cells NaN, short rows padded with NaN"""
    rows: List[List[float]] = []
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    lines = text.split("\n")
    if lines and lines[-1] == "":            # std::getline does not return the empty piece after a final newline
        lines.pop()
    for line in lines:
        cols = []
        if line != "":
            pieces = line.split(",")
            if line.endswith(","):           # getline(ss, cell, ',') yields no empty cell after a final ','
                pieces.pop()
            for cell in pieces:
                if cell[:1] in (" ", "\t"):
                    cell = cell.lstrip(" \t\n\r\v\f")
                if cell[-1:] in (" ", "\t"):
                    cell = cell.rstrip(" \t\n\r\v\f")
                cols.append(_NAN if cell == "" else _stod_or_nan(cell))
        rows.append(cols)
    ncol = max((len(r) for r in rows), default=0)
    m = np.full((len(rows), ncol), _NAN)
    for i, r in enumerate(rows):
        m[i, :len(r)] = r
    return m


def _find_nearest(array: np.ndarray, value: float, may_have_nan: bool = True) -> int:
    """`steering_lookup::find_nearest`: first index of the smallest |array - value| (strict <; NaN never wins)"""
    d = np.abs(array - value)
    d0 = d[0]
    if d0 != d0:                              # best_dist NaN: nothing compares smaller
        return 0
    if may_have_nan:
        nan = np.isnan(d)
        if nan.any():
            d = np.where(nan, np.inf, d)
    return int(np.argmin(d))


class SteeringLUT:
    """`utils::SteeringLookup` (steering_lookup::LookupSteerAngleImpl): (lateral acceleration, speed) -> steering.

    `path`: a file name under `library/drivers/hyu_ws/tables/` or a path. See the module notes for the axes and what
    happens outside the table."""

    def __init__(self, path: str = DEFAULT_LUT):
        if not os.path.isabs(path) and not os.path.exists(path):
            path = lib_path("tables", path)
        self.path = path
        self.matrix = load_csv_matrix(path)
        if self.matrix.shape[0] < 2 or self.matrix.shape[1] < 2:
            raise RuntimeError("lookup table size invalid")
        self.speeds = self.matrix[0, 1:].copy()           # lu_vs
        self.steers = self.matrix[1:, 0].copy()           # lu_steers
        self._speeds_nan = bool(np.isnan(self.speeds).any())
        self.columns: List[np.ndarray] = []                # find_closest_neighbors' array: cut at the first NaN
        for j in range(1, self.matrix.shape[1]):
            col = self.matrix[1:, j]
            bad = np.isnan(col)
            n = int(np.argmax(bad)) if bad.any() else col.shape[0]
            self.columns.append(np.ascontiguousarray(col[:n]))

    def lookup(self, accel: float, vel: float) -> float:
        """`lookup_steer_angle(accel, vel)`"""
        sign_accel = 1.0 if accel > 0.0 else -1.0
        accel = abs(accel)
        c_v_idx = _find_nearest(self.speeds, vel, self._speeds_nan)
        array = self.columns[c_v_idx]
        if array.shape[0] == 0:
            raise RuntimeError("find_closest_neighbors: array has only NaNs")
        closest_idx = _find_nearest(array, accel, False)
        last = array.shape[0] - 1
        if closest_idx == 0:                               # lower boundary: clamp to the first row
            second_idx = 0
        elif closest_idx == last:                          # upper boundary: last two points (extrapolation)
            second_idx = last - 1
        else:
            dl = abs(array[closest_idx - 1] - accel)
            dr = abs(array[closest_idx + 1] - accel)
            second_idx = closest_idx + 1 if dr < dl else closest_idx - 1
        if closest_idx == second_idx:
            steer = float(self.steers[closest_idx])
        else:
            x0, x1 = float(array[closest_idx]), float(array[second_idx])
            y0, y1 = float(self.steers[closest_idx]), float(self.steers[second_idx])
            if abs(x1 - x0) < 1e-12:
                steer = y0
            else:
                tt = (accel - x0) / (x1 - x0)
                steer = y0 + (y1 - y0) * tt
        return steer * sign_accel

    __call__ = lookup


# ---------------------------------------------------------------------------------------------------------- utils.cpp
def l1_eta_from_future_anchor(l1_point, future_position, current_yaw: float) -> float:
    lx, ly = float(l1_point[0]), float(l1_point[1])
    fx, fy = float(future_position[0]), float(future_position[1])
    if not (math.isfinite(lx) and math.isfinite(ly) and math.isfinite(fx) and math.isfinite(fy)
            and math.isfinite(current_yaw)):
        return _NAN
    vx, vy = lx - fx, ly - fy
    norm = math.sqrt(vx * vx + vy * vy)
    if norm < 1.0e-9:
        return 0.0
    nx, ny = -math.sin(current_yaw), math.cos(current_yaw)
    return math.asin(_clamp((nx * vx + ny * vy) / norm, -1.0, 1.0))


def predict_future_pose(pose, speed: float, previous_steering_angle: float, future_constant: float,
                        wheelbase: float, yaw_rate: Optional[float] = None, lambda_weight: float = 1.0,
                        gamma_weight: float = 1.0) -> Tuple[float, float, float]:
    """`utils::predict_future_pose`: kinematic-bicycle slip angle from the previous steering (L_r = 0.48 L), fused with
    the IMU slip asin(L r / v) above 2 m/s (lambda) and the IMU yaw (gamma); NaN triple when invalid"""
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    nan3 = (_NAN, _NAN, _NAN)
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)) or not math.isfinite(speed) or \
            not math.isfinite(previous_steering_angle) or not math.isfinite(future_constant) or \
            future_constant < 0.0 or not math.isfinite(wheelbase) or wheelbase <= 0.0 or \
            not math.isfinite(lambda_weight) or lambda_weight < 0.0 or lambda_weight > 1.0 or \
            not math.isfinite(gamma_weight) or gamma_weight < 0.0 or gamma_weight > 1.0:
        return nan3
    L_f = 0.52 * wheelbase
    L_r = 0.48 * wheelbase
    total_length = L_f + L_r
    beta_model = math.atan((L_r / total_length) * math.tan(previous_steering_angle))
    imu_valid = yaw_rate is not None and math.isfinite(yaw_rate)
    effective_lambda = lambda_weight if imu_valid else 1.0
    effective_gamma = gamma_weight if imu_valid else 1.0
    beta_imu = beta_model
    if imu_valid and abs(speed) > 2.0:
        beta_imu = math.asin(_clamp(total_length * yaw_rate / speed, -1.0, 1.0))
    beta = effective_lambda * beta_model + (1.0 - effective_lambda) * beta_imu
    fx = x + speed * math.cos(yaw + beta) * future_constant
    fy = y + speed * math.sin(yaw + beta) * future_constant
    future_yaw_model = yaw + (speed / total_length) * math.sin(beta) * future_constant
    future_yaw_imu = yaw + (yaw_rate if imu_valid else 0.0) * future_constant
    future_yaw = effective_gamma * future_yaw_model + (1.0 - effective_gamma) * future_yaw_imu
    fyaw = math.atan2(math.sin(future_yaw), math.cos(future_yaw))
    if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fyaw)):
        return nan3
    return (fx, fy, fyaw)


def mean_abs_curvature_window(kappa: np.ndarray, nearest_waypoint_index: int) -> float:
    """mean |kappa| over waypoints nearest+10 .. nearest+19 (shorter at the end, 0 when empty)"""
    n = kappa.shape[0]
    if n <= 0 or nearest_waypoint_index < 0 or nearest_waypoint_index >= n:
        return 0.0
    start = nearest_waypoint_index + 10
    if start >= n:
        return 0.0
    count = min(10, n - start)
    return float(np.abs(kappa[start:start + count]).sum() / count)


def curvature_reduced_l1(q_l1: float, m_l1: float, speed: float, curvature_factor: float,
                         mean_abs_curvature: float) -> float:
    return q_l1 + m_l1 * speed - curvature_factor * mean_abs_curvature * speed * speed


@dataclass
class DisparityTargetCommand:
    valid: bool = False
    speed: float = 0.0
    steering: float = 0.0


def compute_disparity_target_command(control_x_m: float, control_y_m: float, target_speed_mps: float,
                                     planner_target_steering_rad: float, wheelbase_m: float,
                                     steering_consistency_tolerance_rad: float,
                                     minimum_control_point_distance_m: float) -> DisparityTargetCommand:
    """`utils::computeDisparityTargetCommand`: pure-pursuit steering through the DE control point, rejected when it
    disagrees with the DE steering by more than the tolerance"""
    cmd = DisparityTargetCommand()
    fin = math.isfinite
    if not fin(control_x_m) or not fin(control_y_m) or control_x_m <= 0.0 or not fin(target_speed_mps) or \
            target_speed_mps < 0.0 or not fin(planner_target_steering_rad) or not fin(wheelbase_m) or \
            wheelbase_m <= 0.0 or not fin(steering_consistency_tolerance_rad) or \
            steering_consistency_tolerance_rad < 0.0 or not fin(minimum_control_point_distance_m) or \
            minimum_control_point_distance_m < 0.0:
        return cmd
    denominator = control_x_m * control_x_m + control_y_m * control_y_m
    minimum_squared = minimum_control_point_distance_m * minimum_control_point_distance_m
    if not fin(denominator) or denominator <= minimum_squared:
        return cmd
    curvature = 2.0 * control_y_m / denominator
    steering = math.atan(wheelbase_m * curvature)
    if not fin(curvature) or not fin(steering) or \
            abs(steering - planner_target_steering_rad) > steering_consistency_tolerance_rad:
        return cmd
    cmd.valid, cmd.speed, cmd.steering = True, target_speed_mps, steering
    return cmd


# ---------------------------------------------------------------------------------------------------------- trailing
@dataclass
class TrailingParameters:
    gap_m: float = 1.5
    velocity_gain: float = 0.25
    p_gain: float = 1.0
    i_gain: float = 0.0
    d_gain: float = 0.2
    blind_speed_mps: float = 1.5


@dataclass
class TrailingTarget:
    s_center_m: float = 0.0
    speed_mps: float = 0.0
    is_visible: bool = False


@dataclass
class TrailingControlInput:
    global_profile_speed_mps: float = 0.0
    measured_speed_mps: float = 0.0
    ego_s_m: float = 0.0
    ego_frenet_speed_mps: float = 0.0
    track_length_m: float = 0.0
    control_rate_hz: float = 40.0
    integral_gap_error: float = 0.0
    target: TrailingTarget = field(default_factory=TrailingTarget)


@dataclass
class TrailingControlResult:
    speed_command_mps: float = 0.0
    integral_gap_error: float = 0.0
    actual_gap_m: float = 0.0
    desired_gap_m: float = 0.0
    gap_error_m: float = 0.0
    relative_speed_mps: float = 0.0


@dataclass
class TrailingControlState:
    active: bool = False
    target: Optional[TrailingTarget] = None
    track_length_m: Optional[float] = None


def extract_trailing_target(target_array: ObstacleArray) -> Optional[TrailingTarget]:
    """exactly one obstacle with finite s_center and vs"""
    if len(target_array.obstacles) != 1:
        return None
    o = target_array.obstacles[0]
    if not math.isfinite(o.s_center) or not math.isfinite(o.vs):
        return None
    return TrailingTarget(float(o.s_center), float(o.vs), bool(o.is_visible))


def calculate_closed_track_length(w: Wpnts, terminal_duplicate_tolerance_m: float = 0.01) -> Optional[float]:
    """s span plus the closing segment (unless the last waypoint duplicates the first within the tolerance)"""
    if not math.isfinite(terminal_duplicate_tolerance_m) or terminal_duplicate_tolerance_m < 0.0:
        return None
    n = len(w)
    if n < 2:
        return None
    s = w.s_m
    if not np.all(np.isfinite(s)) or np.any(s[1:] < s[:-1]):
        return None
    fx, fy, lx, ly = float(w.x_m[0]), float(w.y_m[0]), float(w.x_m[-1]), float(w.y_m[-1])
    if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(lx) and math.isfinite(ly)):
        return None
    s_span = float(s[-1]) - float(s[0])
    endpoint_distance = math.hypot(fx - lx, fy - ly)
    terminal_duplicate = endpoint_distance <= terminal_duplicate_tolerance_m and float(s[-1]) > float(s[0])
    track_length = s_span + (0.0 if terminal_duplicate else endpoint_distance)
    if not math.isfinite(track_length) or track_length <= 0.0:
        return None
    return track_length


def _positive_modulo(value: float, modulus: float) -> float:
    r = math.fmod(value, modulus)
    if r < 0.0:
        r += modulus
    return r


def calculate_trailing_control(inp: TrailingControlInput, p: TrailingParameters) -> Optional[TrailingControlResult]:
    """`calculateTrailingControl`: desired gap gap_m + velocity_gain * v, PID on the Frenet gap (I clamped to +-10),
    command clamped to [0, profile]; invisible target behind its desired gap -> at least blind_speed_mps"""
    fin = math.isfinite
    if not (fin(p.gap_m) and fin(p.velocity_gain) and fin(p.p_gain) and fin(p.i_gain) and fin(p.d_gain)
            and fin(p.blind_speed_mps)) or p.gap_m < 0.0 or p.velocity_gain < 0.0 or p.p_gain < 0.0 or \
            p.i_gain < 0.0 or p.d_gain < 0.0 or p.blind_speed_mps < 0.0 or \
            not fin(inp.global_profile_speed_mps) or inp.global_profile_speed_mps < 0.0 or \
            not fin(inp.measured_speed_mps) or not fin(inp.ego_s_m) or not fin(inp.ego_frenet_speed_mps) or \
            not fin(inp.track_length_m) or inp.track_length_m <= 0.0 or not fin(inp.control_rate_hz) or \
            inp.control_rate_hz <= 0.0 or not fin(inp.integral_gap_error) or not fin(inp.target.s_center_m) or \
            not fin(inp.target.speed_mps) or inp.target.speed_mps < 0.0:
        return None
    r = TrailingControlResult()
    r.actual_gap_m = _positive_modulo(inp.target.s_center_m - inp.ego_s_m, inp.track_length_m)
    if r.actual_gap_m > 0.5 * inp.track_length_m:      # wrapped over half a lap: ego has passed the target
        r.actual_gap_m = 0.0
    r.desired_gap_m = p.velocity_gain * inp.measured_speed_mps + p.gap_m
    r.gap_error_m = r.desired_gap_m - r.actual_gap_m
    r.relative_speed_mps = inp.ego_frenet_speed_mps - inp.target.speed_mps
    r.integral_gap_error = _clamp(inp.integral_gap_error + r.gap_error_m / inp.control_rate_hz, -10.0, 10.0)
    r.speed_command_mps = _clamp(inp.target.speed_mps - p.p_gain * r.gap_error_m - p.i_gain * r.integral_gap_error
                                 - p.d_gain * r.relative_speed_mps, 0.0, inp.global_profile_speed_mps)
    if not inp.target.is_visible and r.actual_gap_m > r.desired_gap_m:
        r.speed_command_mps = min(inp.global_profile_speed_mps, max(p.blind_speed_mps, r.speed_command_mps))
    return r


# ---------------------------------------------------------------------------------------------------------- disparity extender
_K_PI = 3.14159265358979323846
_K_ULTRA_STRAIGHT = _K_PI / 60.0
_K_STRAIGHT = _K_PI / 18.0
_K_MILD_CURVE = _K_PI / 6.0
_K_MIN_BUBBLE_RANGE = 0.05
_K_TARGET_RANGE_EPS = 1e-6


@dataclass
class DisparityParameters:
    """`disparity_extender::Parameters` (header defaults; the controller fills them from the ftg_* YAML values)"""
    max_lidar_distance_m: float = 4.0
    max_speed_mps: float = 2.0
    track_width_m: float = 2.0
    front_fov_deg: float = 80.0
    smooth_deg: float = 1.0
    disparity_threshold_m: float = 0.5
    bubble_radius_m: float = 0.3
    gap_depth_weight: float = 0.5
    steering_ema: float = 0.0
    max_steering_rad: float = 0.4
    controller_wheelbase_m: float = 0.328
    compatibility_control_distance_m: float = 1.0


@dataclass
class DisparityResult:
    valid: bool = False
    target_speed: float = 0.0
    target_steering: float = 0.0
    target_angle: float = 0.0
    target_range: float = 0.0
    control_point: Tuple[float, float] = (0.0, 0.0)
    selected_gap: Tuple[int, int, float, float] = (0, 0, 0.0, 0.0)   # begin_index, end_index, begin_angle, end_angle
    crop_begin_index: int = 0
    selected_index: int = 0
    used_farthest_fallback: bool = False
    processed_ranges: np.ndarray = field(default_factory=lambda: np.zeros(0))
    free_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))


def _valid_de_parameters(p: DisparityParameters) -> bool:
    f = math.isfinite
    return (f(p.max_lidar_distance_m) and p.max_lidar_distance_m > 0.0 and f(p.max_speed_mps) and p.max_speed_mps >= 0.0
            and f(p.track_width_m) and p.track_width_m >= 0.0 and f(p.front_fov_deg) and p.front_fov_deg > 0.0
            and f(p.smooth_deg) and p.smooth_deg >= 0.0 and f(p.disparity_threshold_m) and p.disparity_threshold_m >= 0.0
            and f(p.bubble_radius_m) and p.bubble_radius_m >= 0.0 and f(p.gap_depth_weight)
            and p.gap_depth_weight >= 0.0 and p.gap_depth_weight <= 1.0 and f(p.steering_ema)
            and f(p.max_steering_rad) and p.max_steering_rad >= 0.0 and f(p.controller_wheelbase_m)
            and p.controller_wheelbase_m > 0.0 and f(p.compatibility_control_distance_m)
            and p.compatibility_control_distance_m > 0.05)


def _centered_moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """mean over [i - window//2, i + (window-1)//2], cut at the ends; summed in the same order as the C++ loop"""
    n = values.shape[0]
    if window <= 1 or n == 0:
        return values.copy()
    before, after = window // 2, (window - 1) // 2
    acc = np.zeros(n)
    for k in range(-before, after + 1):        # adds values[i+k] for k ascending: begin..end-1 as in the C++ loop
        if k < 0:
            acc[-k:] += values[:n + k]
        elif k > 0:
            acc[:n - k] += values[k:]
        else:
            acc += values
    idx = np.arange(n)
    begin = np.where(idx > before, idx - before, 0)
    end = np.minimum(n, idx + after + 1)
    return acc / (end - begin).astype(np.float64)


def _speed_for_steering(steering: float, p: DisparityParameters) -> float:
    m = abs(steering)
    if m > _K_MILD_CURVE:
        return 0.3 * p.max_speed_mps
    if m > _K_STRAIGHT:
        return 0.45 * p.max_speed_mps
    if m > _K_ULTRA_STRAIGHT:
        return 0.8 * p.max_speed_mps
    return p.max_speed_mps


def _compatibility_control_point(steering: float, p: DisparityParameters) -> Tuple[float, float]:
    curvature = math.tan(steering) / p.controller_wheelbase_m
    distance = p.compatibility_control_distance_m
    if abs(curvature) * distance >= 1.8:
        distance = 1.8 / abs(curvature)
    y = 0.5 * curvature * distance * distance
    x_squared = max(0.0, distance * distance - y * y)
    return (math.sqrt(x_squared), y)


def disparity_plan(ranges: Sequence[float], angle_min: float, angle_increment: float,
                   previous_target_steering: Optional[float] = None,
                   p: Optional[DisparityParameters] = None) -> DisparityResult:
    """`disparity_extender::plan`: clip to max range (non-finite = open), smooth the full scan, crop the front FOV
    (+-front_fov_deg/2), mark beams >= track_width/2 free, close a bubble behind every disparity, pick the middle of
    the best-scored free run (length x (1 + w mean/max)) or the farthest beam, steering = its angle clamped"""
    p = p if p is not None else DisparityParameters()
    res = DisparityResult()
    if not _valid_de_parameters(p):
        return res
    r_in = np.asarray(ranges, dtype=np.float64).reshape(-1)
    beam_count = r_in.shape[0]
    if not math.isfinite(angle_increment) or angle_increment <= 0.0:
        if beam_count == 0:
            return res
        angle_increment = 1.5 * _K_PI / float(beam_count)
        angle_min = -float(beam_count - 1) * angle_increment / 2.0
    r = np.where(np.isfinite(r_in), r_in, p.max_lidar_distance_m)
    r = np.clip(r, 0.0, p.max_lidar_distance_m)

    front_fov = p.front_fov_deg * _K_PI / 360.0
    lower = math.ceil((-front_fov - angle_min) / angle_increment)
    upper = math.floor((front_fov - angle_min) / angle_increment) + 1
    crop_begin = int(_clamp(lower, 0, beam_count))
    crop_end = int(_clamp(upper, 0, beam_count))
    res.crop_begin_index = crop_begin
    base_angle = angle_min + float(crop_begin) * angle_increment
    if crop_end <= crop_begin or crop_end - crop_begin < 3:
        res.valid = True
        res.target_speed = _speed_for_steering(0.0, p)
        res.target_steering = 0.0
        res.target_angle = 0.0
        res.target_range = p.max_lidar_distance_m
        res.control_point = _compatibility_control_point(0.0, p)
        return res

    smooth_rad = p.smooth_deg * _K_PI / 180.0
    rounded_window = int(np.rint(smooth_rad / angle_increment))     # std::nearbyint (round half to even)
    smoothing_window = max(1, rounded_window)
    processed = _centered_moving_average(r, smoothing_window)[crop_begin:crop_end].copy()
    n = processed.shape[0]

    free = (processed >= p.track_width_m / 2.0).astype(np.uint8)
    diff = processed[1:] - processed[:-1]
    for i in np.nonzero(np.abs(diff) > p.disparity_threshold_m)[0]:
        i = int(i)
        if diff[i] > 0.0:
            near = max(float(processed[i]), _K_MIN_BUBBLE_RANGE)
            bubble = int(math.ceil(math.atan2(p.bubble_radius_m, near) / angle_increment))
            free[i + 1:min(n, i + 1 + bubble)] = 0
        else:
            near = max(float(processed[i + 1]), _K_MIN_BUBBLE_RANGE)
            bubble = int(math.ceil(math.atan2(p.bubble_radius_m, near) / angle_increment))
            begin = i + 1 - bubble if i + 1 > bubble else 0
            free[begin:i + 1] = 0

    # bestScoredRun
    best_begin = best_end = 0
    best_score = 0.0
    if free.any():
        f = free.astype(np.int8)
        edges = np.diff(np.concatenate(([0], f, [0])))
        starts = np.nonzero(edges == 1)[0]
        stops = np.nonzero(edges == -1)[0]
        for b, e in zip(starts, stops):
            b, e = int(b), int(e)
            length = e - b
            range_sum = float(np.add.accumulate(processed[b:e])[-1])     # sequential sum, as the C++ loop
            mean_range = range_sum / float(length)
            depth_factor = 1.0 + p.gap_depth_weight * mean_range / p.max_lidar_distance_m
            score = float(length) * depth_factor
            if score > best_score:
                best_begin, best_end, best_score = b, e - 1, score
    has_multi_beam_gap = best_end > best_begin
    selected = (best_begin + best_end) // 2 if has_multi_beam_gap else int(np.argmax(processed))
    selected_angle = base_angle + float(selected) * angle_increment
    raw_steering = _clamp(selected_angle, -p.max_steering_rad, p.max_steering_rad)
    steering = (p.steering_ema * previous_target_steering + (1.0 - p.steering_ema) * raw_steering
                if previous_target_steering is not None else raw_steering)

    res.valid = True
    res.target_speed = _speed_for_steering(steering, p)
    res.target_steering = steering
    res.target_angle = selected_angle
    res.target_range = max(float(processed[selected]), _K_TARGET_RANGE_EPS)
    res.control_point = _compatibility_control_point(steering, p)
    res.selected_gap = (crop_begin + best_begin, crop_begin + best_end,
                        base_angle + float(best_begin) * angle_increment, base_angle + float(best_end) * angle_increment)
    res.selected_index = crop_begin + selected
    res.used_farthest_fallback = not has_multi_beam_gap
    res.processed_ranges = processed
    res.free_mask = free
    return res


# ---------------------------------------------------------------------------------------------------------- MAP controller
@dataclass
class OvertakeControlParameters:
    mode: str = "baseline"           # baseline | lookahead_only
    t_clip_min_m: float = 1.0
    lookahead_scale: float = 0.7


@dataclass
class MAPResult:
    speed: float = 0.0
    acceleration: float = 0.0
    jerk: float = 0.0
    steering_angle: float = 0.0
    L1_point: Tuple[float, float] = (0.0, 0.0)
    L1_distance: float = 0.0
    idx_nearest_waypoint: int = -1
    future_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    geometry_valid: bool = False
    # diagnostics (not in the C++ struct)
    lat_acc: float = _NAN
    steering_lut: float = _NAN
    eta: float = _NAN
    profile_speed: float = _NAN
    idx_lookahead_speed: int = -1
    idx_future_nearest: int = -1
    curvature_waypoints: float = _NAN
    l1_curvature: float = _NAN
    lat_e_norm: float = _NAN
    startup_blend: bool = False
    rate_limited: bool = False
    trailing: Optional[TrailingControlResult] = None


class _Waypoints:
    """the columns of `waypoint_array_in_map_` the controller reads (x, y, vx, kappa)"""
    __slots__ = ("x", "y", "vx", "kappa", "n")

    def __init__(self, x, y, vx, kappa):
        self.x = np.array(x, dtype=np.float64)          # copies, as the node copies the message into its matrix
        self.y = np.array(y, dtype=np.float64)
        self.vx = np.array(vx, dtype=np.float64)
        self.kappa = np.array(kappa, dtype=np.float64)
        self.n = int(self.x.shape[0])

    @classmethod
    def from_wpnts(cls, w: Wpnts) -> "_Waypoints":
        return cls(w.x_m, w.y_m, w.vx_mps, w.kappa_radpm)

    def nearest(self, px: float, py: float) -> int:
        """`MAP_Controller::nearest_waypoint`: first index of the smallest Euclidean norm (NaN never wins)"""
        if self.n <= 0:
            return 0
        dx = px - self.x
        dy = py - self.y
        d = np.sqrt(dx * dx + dy * dy)
        i = int(np.argmin(d))
        if d[i] != d[i]:                          # a NaN distance: numpy returns it, the C++ loop (d < best) skips it
            i = int(np.argmin(np.where(np.isnan(d), np.inf, d)))
        return i


def waypoint_at_distance_before_car(distance: float, wp: _Waypoints, idx_waypoint_behind_car: int):
    """the waypoint BEFORE the one where the accumulated segment length from `idx` first reaches `distance` (last
    waypoint when it is never reached); NaN on a non-finite segment"""
    if not math.isfinite(distance) or distance < 0.0 or wp.n <= 0 or idx_waypoint_behind_car < 0:
        return (_NAN, _NAN)
    last = wp.n - 1
    start = min(idx_waypoint_behind_car, last)
    if start >= last:
        return (float(wp.x[last]), float(wp.y[last]))
    dx = wp.x[start + 1:] - wp.x[start:-1]
    dy = wp.y[start + 1:] - wp.y[start:-1]
    seg = np.sqrt(dx * dx + dy * dy)
    cum = np.cumsum(seg)                               # sequential, as the C++ accumulation
    hit = np.nonzero(cum >= distance)[0]
    k_hit = int(hit[0]) if hit.shape[0] else -1
    bad = ~np.isfinite(seg)
    if bad.any():
        k_bad = int(np.argmax(bad))
        if k_hit < 0 or k_bad <= k_hit:
            return (_NAN, _NAN)
    offset = k_hit if k_hit >= 0 else last - start
    offset = min(offset, last - start)
    return (float(wp.x[start + offset]), float(wp.y[start + offset]))


class MAPController:
    """`MAP_Controller` (utils.cpp). Constructor arguments in the C++ order; `lut` a SteeringLUT or a table path."""

    def __init__(self, t_clip_min, t_clip_max, m_l1, q_l1, speed_lookahead, lat_err_coeff, acc_scaler_for_steer,
                 dec_scaler_for_steer, start_scale_speed, end_scale_speed, downscale_factor,
                 speed_lookahead_for_steer, diff_threshold, deacc_gain, control_rate_hz,
                 trailing_parameters: TrailingParameters, curvature_factor, future_constant, wheelbase,
                 lambda_weight, gamma_weight, overtake_parameters: OvertakeControlParameters, lut=DEFAULT_LUT):
        self.t_clip_min = float(t_clip_min)
        self.t_clip_max = float(t_clip_max)
        self.m_l1 = float(m_l1)
        self.q_l1 = float(q_l1)
        self.speed_lookahead = float(speed_lookahead)
        self.lat_err_coeff = float(lat_err_coeff)
        self.acc_scaler_for_steer = float(acc_scaler_for_steer)
        self.dec_scaler_for_steer = float(dec_scaler_for_steer)
        self.start_scale_speed = float(start_scale_speed)
        self.end_scale_speed = float(end_scale_speed)
        self.downscale_factor = float(downscale_factor)
        self.speed_lookahead_for_steer = float(speed_lookahead_for_steer)   # only feeds dead code
        self.diff_threshold = float(diff_threshold)
        self.deacc_gain = float(deacc_gain)
        self.control_rate_hz = float(control_rate_hz)
        self.trailing_parameters = trailing_parameters
        self.curvature_factor = float(curvature_factor)
        self.future_constant = float(future_constant)
        self.wheelbase = float(wheelbase)
        self.lambda_weight = float(lambda_weight)
        self.gamma_weight = float(gamma_weight)
        self.overtake_parameters = overtake_parameters
        self.steer_lookup = lut if isinstance(lut, SteeringLUT) else SteeringLUT(lut)
        # state
        self.position = (0.0, 0.0, 0.0)
        self.waypoints: Optional[_Waypoints] = None
        self.speed_now = 0.0
        self.frenet = (0.0, 0.0, 0.0, 0.0)
        self.acc_now = np.zeros(10)
        self.speed_command: Optional[float] = None
        self.idx_nearest_waypoint: Optional[int] = None
        self.curvature_waypoints = 0.0
        self.trailing_integral_gap_error = 0.0
        self.future_pose = (0.0, 0.0, 0.0)
        self.curr_steering_angle = 0.0
        # function-local `static bool first_steering_calculation` of calc_steering_angle (process-wide in C++)
        self.first_steering_calculation = True

    def main_loop(self, position_in_map, waypoints, speed_now: float, position_in_map_frenet, acc_now,
                  trailing_state: Optional[TrailingControlState] = None, yaw_rate: Optional[float] = None,
                  overtake_active: bool = False) -> MAPResult:
        """one cycle. `waypoints`: a Wpnts or `_Waypoints`; `position_in_map_frenet` (s, d, vs, vd)"""
        trailing_state = trailing_state if trailing_state is not None else TrailingControlState()
        self.position = (float(position_in_map[0]), float(position_in_map[1]), float(position_in_map[2]))
        self.waypoints = waypoints if isinstance(waypoints, _Waypoints) else _Waypoints.from_wpnts(waypoints)
        self.speed_now = float(speed_now)
        self.frenet = tuple(float(v) for v in position_in_map_frenet)
        self.acc_now = acc_now
        wp = self.waypoints
        out = MAPResult()

        self.future_pose = predict_future_pose(self.position, self.speed_now, self.curr_steering_angle,
                                               self.future_constant, self.wheelbase, yaw_rate,
                                               self.lambda_weight, self.gamma_weight)
        fp = self.future_pose
        if not (math.isfinite(fp[0]) and math.isfinite(fp[1]) and math.isfinite(fp[2])) or wp.n <= 0:
            out.future_pose = fp
            return out

        yaw = self.position[2]
        v = (math.cos(yaw) * self.speed_now, math.sin(yaw) * self.speed_now)
        lat_e_norm, lateral_error = self._calc_lateral_error_norm()
        out.lat_e_norm = lat_e_norm

        self.speed_command = self._calc_speed_command(v, lat_e_norm, trailing_state, out)
        speed = max(0.0, self.speed_command) if self.speed_command is not None else 0.0
        acceleration = jerk = 0.0

        apply_overtake = overtake_active and self.overtake_parameters.mode == "lookahead_only"
        L1_point, L1_distance = self._calc_L1_point(lateral_error, apply_overtake, out)
        if not (math.isfinite(L1_point[0]) and math.isfinite(L1_point[1])) or not math.isfinite(L1_distance) or \
                L1_distance <= 0.0:
            out.future_pose = fp                   # `MAPResult invalid`: zero command, geometry_valid false
            return out

        # startup blend: |profile at the nearest waypoint - v| >= diff_threshold -> deacc_gain * (cmd + v)
        if not trailing_state.active and self.idx_nearest_waypoint is not None:
            ni = self.idx_nearest_waypoint
            if 0 <= ni < wp.n:
                profile_speed = float(wp.vx[ni])
                if abs(profile_speed - self.speed_now) >= self.diff_threshold:
                    speed = self.deacc_gain * (speed + self.speed_now)
                    out.startup_blend = True

        steering_angle = self._calc_steering_angle(L1_point, L1_distance, yaw, lat_e_norm, v, out)
        if not math.isfinite(steering_angle):
            out.future_pose = fp
            return out

        out.speed = speed
        out.acceleration = acceleration
        out.jerk = jerk
        out.steering_angle = steering_angle
        out.L1_point = L1_point
        out.L1_distance = L1_distance
        out.idx_nearest_waypoint = self.idx_nearest_waypoint if self.idx_nearest_waypoint is not None else -1
        out.future_pose = fp
        out.geometry_valid = True
        return out

    # ---------------------------------------------------------------- pieces of main_loop
    def _calc_lateral_error_norm(self) -> Tuple[float, float]:
        lateral_error = abs(self.frenet[1])
        max_lat_e, min_lat_e = 2.0, 0.0
        lat_e_clip = _clamp(lateral_error, min_lat_e, max_lat_e)
        lat_e_norm = 0.5 * ((lat_e_clip - min_lat_e) / (max_lat_e - min_lat_e))
        return lat_e_norm, lateral_error

    def _speed_adjust_lat_err(self, global_speed: float, lat_e_norm: float) -> float:
        lat_e_coeff = self.lat_err_coeff
        lat_e_norm *= 2.0
        curv = _clamp(2.0 * (self.curvature_waypoints / 0.8) - 2.0, 0.0, 1.0)
        global_speed *= (1.0 - lat_e_coeff + lat_e_coeff * math.exp(-lat_e_norm * curv))
        return global_speed

    def _calc_speed_command(self, v, lat_e_norm, trailing_state: TrailingControlState, out: MAPResult):
        wp = self.waypoints
        adv = self.speed_lookahead
        idx = wp.nearest(self.position[0] + v[0] * adv, self.position[1] + v[1] * adv)
        global_profile_speed = float(wp.vx[idx])
        out.idx_lookahead_speed = idx
        out.profile_speed = global_profile_speed
        if not trailing_state.active:
            self.trailing_integral_gap_error = 0.0
            return self._speed_adjust_lat_err(global_profile_speed, lat_e_norm)
        if trailing_state.target is None or trailing_state.track_length_m is None:
            self.trailing_integral_gap_error = 0.0
            return 0.0
        inp = TrailingControlInput(
            global_profile_speed_mps=global_profile_speed, measured_speed_mps=self.speed_now,
            ego_s_m=self.frenet[0], ego_frenet_speed_mps=self.frenet[2],
            track_length_m=float(trailing_state.track_length_m), control_rate_hz=self.control_rate_hz,
            integral_gap_error=self.trailing_integral_gap_error, target=trailing_state.target)
        tr = calculate_trailing_control(inp, self.trailing_parameters)
        out.trailing = tr
        if tr is None:
            self.trailing_integral_gap_error = 0.0
            return 0.0
        self.trailing_integral_gap_error = tr.integral_gap_error
        return self._speed_adjust_lat_err(tr.speed_command_mps, lat_e_norm)

    def _calc_L1_point(self, lateral_error: float, apply_overtake: bool, out: MAPResult):
        wp = self.waypoints
        self.idx_nearest_waypoint = wp.nearest(self.position[0], self.position[1])
        start_idx = self.idx_nearest_waypoint
        remaining = max(0, wp.n - start_idx)
        n = int(math.floor(self.speed_now * self.speed_lookahead * 1.25 * 10.0))
        n = _clamp(n, 1, remaining)
        if remaining > 0 and n > 0:
            self.curvature_waypoints = float(np.abs(wp.kappa[start_idx:start_idx + n]).sum() / n)
        else:
            self.curvature_waypoints = 0.0
        out.curvature_waypoints = self.curvature_waypoints

        future_idx = wp.nearest(self.future_pose[0], self.future_pose[1])
        out.idx_future_nearest = future_idx
        l1_curvature = mean_abs_curvature_window(wp.kappa, start_idx)
        out.l1_curvature = l1_curvature
        L1_distance = curvature_reduced_l1(self.q_l1, self.m_l1, self.speed_now, self.curvature_factor, l1_curvature)
        if apply_overtake:
            L1_distance *= self.overtake_parameters.lookahead_scale
        lateral_multiplier = 2.0 if lateral_error > 1.0 else math.sqrt(2.0)
        active_t_clip_min = self.overtake_parameters.t_clip_min_m if apply_overtake else self.t_clip_min
        lower_bound = max(active_t_clip_min, lateral_multiplier * lateral_error)
        L1_distance = _clamp(L1_distance, lower_bound, self.t_clip_max)
        L1_point = waypoint_at_distance_before_car(L1_distance, wp, future_idx)
        return L1_point, L1_distance

    def _acc_scaling(self, steer: float) -> float:
        mean_acc = float(self.acc_now.sum() / self.acc_now.shape[0]) if self.acc_now.shape[0] > 0 else 0.0
        if mean_acc >= 0.8:
            return steer * self.acc_scaler_for_steer
        if mean_acc <= -0.8:
            return steer * self.dec_scaler_for_steer
        return steer

    def _speed_steer_scaling(self, steer: float, speed: float) -> float:
        speed_diff = max(0.1, self.end_scale_speed - self.start_scale_speed)
        factor = 1.0 - _clamp((speed - self.start_scale_speed) / speed_diff, 0.0, 1.0) * self.downscale_factor
        return steer * factor

    def _calc_steering_angle(self, L1_point, L1_distance, yaw, lat_e_norm, v, out: MAPResult) -> float:
        # (the speed_lookahead_for_steer waypoint lookup of the original only feeds an unused value: skipped)
        eta = l1_eta_from_future_anchor(L1_point, self.future_pose, yaw)
        out.eta = eta
        if L1_distance == 0.0 or math.sin(eta) == 0.0:
            lat_acc = 0.0
        else:
            lat_acc = 2.0 * self.speed_now * self.speed_now / L1_distance * math.sin(eta)
        out.lat_acc = lat_acc
        steering_angle = self.steer_lookup.lookup(lat_acc, self.speed_now)
        out.steering_lut = steering_angle
        steering_angle = self._speed_steer_scaling(steering_angle, self.speed_now)
        steering_angle = self._acc_scaling(steering_angle)
        steering_angle *= _clamp(1.0 + (self.speed_now / 10.0), 1.0, 1.25)
        threshold = STEERING_RATE_THRESHOLD
        if self.first_steering_calculation:
            self.first_steering_calculation = False
        elif abs(steering_angle - self.curr_steering_angle) > threshold:
            steering_angle = _clamp(steering_angle, self.curr_steering_angle - threshold,
                                    self.curr_steering_angle + threshold)
            out.rate_limited = True
        steering_angle = _clamp(steering_angle, -MAX_STEERING_ANGLE, MAX_STEERING_ANGLE)
        self.curr_steering_angle = steering_angle
        return steering_angle


# ---------------------------------------------------------------------------------------------------------- the node
@dataclass
class ControllerDiag:
    """what the node computed in the last `step` (markers and logs of the original, as data)"""
    t: float = 0.0
    state: str = ""
    mode: str = ""                # MAP | TRAILING | RECOVERY | "" (nothing ran)
    published: str = "none"       # drive | stop | timeout_zero | none
    reason: str = ""
    command: Optional[Tuple[float, float, float]] = None
    L1_distance: float = _NAN
    L1_point: Tuple[float, float] = (_NAN, _NAN)
    lat_acc: float = _NAN
    steering_lut: float = _NAN
    eta: float = _NAN
    future_pose: Tuple[float, float, float] = (_NAN, _NAN, _NAN)
    idx_nearest: int = -1
    idx_lookahead_speed: int = -1
    idx_future_nearest: int = -1
    profile_speed: float = _NAN
    curvature_waypoints: float = _NAN
    l1_curvature: float = _NAN
    startup_blend: bool = False
    rate_limited: bool = False
    overtake_lookahead: bool = False
    imu_yaw_rate: Optional[float] = None
    acc_mean: float = 0.0
    trailing_target_fresh: bool = False
    trailing: Optional[TrailingControlResult] = None
    disparity: Optional[DisparityResult] = None
    waypoint_safety_counter: int = 0
    same_position_count: int = 0


class Controller:
    """`before_allright_controller_manager` (node). See the module notes."""

    rate_hz = RATE_HZ

    def __init__(self, params: Optional[dict] = None, overrides: Optional[dict] = None, lut: str = DEFAULT_LUT):
        eff = load_ros_params("l1_params.yaml", "before_allright_controller")
        if params:
            eff.update(params)
        eff.update(RACE_LAUNCH)
        eff["lookup_table_path"] = lut
        if overrides:
            eff.update(overrides)
        self.params = eff
        for name, rng in L1_PARAMETER_RANGES.items():
            if name not in eff:
                raise KeyError(f"l1 parameter {name} missing (yaml-cpp would throw)")
            check_parameter_range(name, eff[name], rng)
        if eff["mode"] != "MAP":
            raise ValueError(f"Invalid mode: {eff['mode']} (MAP only)")
        mode = parse_overtake_control_mode(str(eff["overtake_control_mode"]))
        if mode is None:
            raise ValueError("Invalid overtake_control_mode. Expected baseline or lookahead_only")
        g = lambda k: float(eff[k])  # noqa: E731
        self.lut = SteeringLUT(str(eff["lookup_table_path"]))
        trailing = TrailingParameters(g("trailing_gap"), g("trailing_vel_gain"), g("trailing_p_gain"),
                                      g("trailing_i_gain"), g("trailing_d_gain"), g("blind_trailing_speed"))
        overtake = OvertakeControlParameters(mode, g("t_clip_min_overtake"), g("overtake_lookahead_scale"))
        self.map_controller = MAPController(
            g("t_clip_min"), g("t_clip_max"), g("m_l1"), g("q_l1"), g("speed_lookahead"), g("lat_err_coeff"),
            g("acc_scaler_for_steer"), g("dec_scaler_for_steer"), g("start_scale_speed"), g("end_scale_speed"),
            g("downscale_factor"), g("speed_lookahead_for_steer"), g("diff_threshold"), g("deacc_gain"),
            float(RATE_HZ), trailing, g("curvature_factor"), g("future_constant"), g("wheelbase"),
            g("lambda_weight"), g("gamma_weight"), overtake, self.lut)
        self.trailing_target_timeout_s = g("trailing_target_timeout_s")
        self.imu_yaw_rate_sign = g("imu_yaw_rate_sign")
        self.imu_prediction_timeout_s = g("imu_prediction_timeout_s")
        self.wheelbase = g("wheelbase")
        de = DisparityParameters(g("ftg_max_lidar_dist"), g("ftg_max_speed"), g("ftg_track_width"),
                                 g("ftg_front_fov_deg"), g("ftg_smooth_deg"), g("ftg_disp_thresh"), g("ftg_bubble_m"),
                                 g("ftg_gap_depth_weight"), g("ftg_steer_ema"), g("ftg_max_steer"),
                                 g("ftg_controller_wheelbase"), g("ftg_compatibility_control_distance"))
        err = self._reactive_parameter_error(de, g("scan_timeout_s"),
                                             g("disparity_steering_consistency_tolerance_rad"),
                                             g("minimum_disparity_control_point_distance_m"))
        if err:
            raise ValueError("Invalid reactive parameter: " + err)
        self.reactive_parameters = de
        self.scan_timeout_s = g("scan_timeout_s")
        self.disparity_steering_consistency_tolerance_rad = g("disparity_steering_consistency_tolerance_rad")
        self.minimum_disparity_control_point_distance_m = g("minimum_disparity_control_point_distance_m")
        self.reset()

    def reset(self) -> None:
        """the node's state right after construction (keeps parameters and the table)"""
        m = self.map_controller
        m.speed_command = None
        m.idx_nearest_waypoint = None
        m.curvature_waypoints = 0.0
        m.trailing_integral_gap_error = 0.0
        m.future_pose = (0.0, 0.0, 0.0)
        m.curr_steering_angle = 0.0
        m.first_steering_calculation = True
        self.speed_now: Optional[float] = None
        self.pose: Optional[Pose2D] = None
        self.position_in_map: Optional[Tuple[float, float, float]] = None
        self.frenet: Optional[Tuple[float, float, float, float]] = None
        self.waypoints: Optional[_Waypoints] = None
        self.acc_now = np.zeros(10)                  # init_map_controller: Eigen::VectorXd::Zero(10)
        self.state = ""
        self.trailing_target: Optional[TrailingTarget] = None
        self.trailing_target_source_stamp = 0.0
        self.trailing_target_received_at: Optional[float] = None
        self.track_length_m: Optional[float] = None
        self.raw_yaw_rate: Optional[float] = None
        self.yaw_rate_received_at: Optional[float] = None
        self.latest_scan: Optional[Scan] = None
        self.scan_received_at: Optional[float] = None
        self.previous_reactive_steering: Optional[float] = None
        self.waypoint_safety_counter = 0
        self.shutdown_requested = False
        self._last_position = (0.0, 0.0, 0.0)        # map_cycle statics (logging only)
        self._same_position_count = 0
        self.diag = ControllerDiag()

    @staticmethod
    def _reactive_parameter_error(p: DisparityParameters, scan_timeout_s, tol, min_dist) -> str:
        f = math.isfinite
        checks = [
            (f(scan_timeout_s) and scan_timeout_s > 0.0, "scan_timeout_s must be finite and positive"),
            (f(tol) and tol >= 0.0, "disparity_steering_consistency_tolerance_rad must be finite and non-negative"),
            (f(min_dist) and min_dist >= 0.0, "minimum_disparity_control_point_distance_m must be finite and non-negative"),
            (f(p.max_lidar_distance_m) and p.max_lidar_distance_m > 0.0, "ftg_max_lidar_dist must be finite and positive"),
            (f(p.max_speed_mps) and p.max_speed_mps >= 0.0, "ftg_max_speed must be finite and non-negative"),
            (f(p.track_width_m) and p.track_width_m >= 0.0, "ftg_track_width must be finite and non-negative"),
            (f(p.front_fov_deg) and p.front_fov_deg > 0.0, "ftg_front_fov_deg must be finite and positive"),
            (f(p.smooth_deg) and p.smooth_deg >= 0.0, "ftg_smooth_deg must be finite and non-negative"),
            (f(p.disparity_threshold_m) and p.disparity_threshold_m >= 0.0, "ftg_disp_thresh must be finite and non-negative"),
            (f(p.bubble_radius_m) and p.bubble_radius_m >= 0.0, "ftg_bubble_m must be finite and non-negative"),
            (f(p.gap_depth_weight) and 0.0 <= p.gap_depth_weight <= 1.0, "ftg_gap_depth_weight must be within [0, 1]"),
            (f(p.steering_ema) and 0.0 <= p.steering_ema <= 1.0, "ftg_steer_ema must be within [0, 1]"),
            (f(p.max_steering_rad) and p.max_steering_rad >= 0.0, "ftg_max_steer must be finite and non-negative"),
            (f(p.controller_wheelbase_m) and p.controller_wheelbase_m > 0.0, "ftg_controller_wheelbase must be finite and positive"),
            (f(p.compatibility_control_distance_m) and p.compatibility_control_distance_m > 0.05,
             "ftg_compatibility_control_distance must be finite and greater than 0.05"),
        ]
        for ok, msg in checks:
            if not ok:
                return msg
        return ""

    # ---------------------------------------------------------------- subscriptions
    def set_pose(self, pose: Optional[Pose2D]) -> None:
        """TF map->base_link (latest available). None: no transform (the lookup throws, nothing is published)."""
        self.pose = pose

    def on_odom(self, msg: Odom) -> None:
        self.speed_now = float(msg.vx)

    def on_frenet(self, msg: FrenetOdom) -> None:
        self.frenet = (float(msg.s), float(msg.d), float(msg.vs), float(msg.vd))

    def on_local_waypoints(self, msg: Wpnts) -> None:
        if len(msg) <= 0:
            return
        self.waypoints = _Waypoints.from_wpnts(msg)
        self.waypoint_safety_counter = 0

    def on_imu(self, msg: Imu, t: Optional[float] = None) -> None:
        """quirk 1 of the module notes: `head(7) = tail(7)` on a 10-slot buffer, slot 7 = ax, slots 8, 9 untouched"""
        acc = self.acc_now
        acc[0:7] = acc[3:10].copy()
        acc[7] = float(msg.ax)
        wz = float(msg.wz)
        if math.isfinite(wz):
            self.raw_yaw_rate = wz
            self.yaw_rate_received_at = float(msg.stamp if t is None else t)
        else:
            self.raw_yaw_rate = None
            self.yaw_rate_received_at = None

    def on_state(self, state: str) -> None:
        self.state = str(state)

    def on_trailing_target(self, msg: ObstacleArray, t: Optional[float] = None) -> None:
        self.trailing_target = extract_trailing_target(msg)
        if self.trailing_target is None:
            self.trailing_target_received_at = None
            self.trailing_target_source_stamp = 0.0
            return
        self.trailing_target_source_stamp = float(msg.stamp)
        self.trailing_target_received_at = float(msg.stamp if t is None else t)

    def on_scan(self, msg: Scan, t: Optional[float] = None) -> None:
        self.latest_scan = msg
        self.scan_received_at = float(msg.stamp if t is None else t)

    def on_global_waypoints_scaled(self, msg: Wpnts) -> None:
        self.track_length_m = calculate_closed_track_length(msg)

    # ---------------------------------------------------------------- state helpers
    def _is_trailing(self) -> bool:
        return self.state in ("TRAILING", "StateType.TRAILING")

    def _is_static_avoidance(self) -> bool:
        return self.state in ("STATIC_AVOIDANCE", "StateType.STATIC_AVOIDANCE")

    def _is_recovery(self) -> bool:
        return self.state in ("REACTIVE_RECOVERY", "StateType.REACTIVE_RECOVERY")

    def fresh_yaw_rate(self, t: float) -> Optional[float]:
        if self.raw_yaw_rate is None or self.yaw_rate_received_at is None or not math.isfinite(self.raw_yaw_rate) or \
                not math.isfinite(self.imu_yaw_rate_sign) or not math.isfinite(self.imu_prediction_timeout_s) or \
                self.imu_prediction_timeout_s <= 0.0:
            return None
        age = t - self.yaw_rate_received_at
        if not math.isfinite(age) or age < 0.0 or age > self.imu_prediction_timeout_s:
            return None
        return self.imu_yaw_rate_sign * self.raw_yaw_rate

    def trailing_target_is_fresh(self, t: float) -> bool:
        if self.trailing_target is None or self.trailing_target_received_at is None or \
                not math.isfinite(self.trailing_target_timeout_s) or self.trailing_target_timeout_s <= 0.0:
            return False
        source_age = t - self.trailing_target_source_stamp
        receive_age = t - self.trailing_target_received_at
        to = self.trailing_target_timeout_s
        return math.isfinite(source_age) and 0.0 <= source_age <= to and math.isfinite(receive_age) and \
            0.0 <= receive_age <= to

    def scan_is_fresh(self, t: float) -> bool:
        if self.latest_scan is None or self.scan_received_at is None or self.latest_scan.ranges.shape[0] == 0:
            return False
        age = t - self.scan_received_at
        return math.isfinite(age) and 0.0 <= age <= self.scan_timeout_s

    @staticmethod
    def stop_command() -> Tuple[float, float, float]:
        """`publish_stop_command`: speed 0, steering 0, acceleration -5 (also sent 5x on SIGINT/SIGTERM)"""
        return STOP_COMMAND

    # ---------------------------------------------------------------- the 40 Hz timer
    _INPUTS = {"pose": "set_pose", "odom": "on_odom", "frenet": "on_frenet", "local_waypoints": "on_local_waypoints",
               "imu": "on_imu", "state": "on_state", "trailing_target": "on_trailing_target",
               "global_waypoints_scaled": "on_global_waypoints_scaled", "scan": "on_scan"}
    _TIMED = ("imu", "trailing_target", "scan")

    def step(self, t: float, **inputs) -> Optional[Tuple[float, float, float]]:
        """`control_loop` at sim time t. Keyword inputs (pose, odom, frenet, local_waypoints, imu, state,
        trailing_target, global_waypoints_scaled, scan) are delivered first, received at t; None = not delivered."""
        for k, v in inputs.items():
            if v is None:
                continue
            fn = getattr(self, self._INPUTS[k])
            if k in self._TIMED:
                fn(v, t)
            else:
                fn(v)
        d = self.diag = ControllerDiag(t=float(t), state=self.state,
                                       waypoint_safety_counter=self.waypoint_safety_counter,
                                       same_position_count=self._same_position_count)
        if self.shutdown_requested:
            return self._finish(d, STOP_COMMAND, "stop", "shutdown")
        if self._is_recovery():
            d.mode = "RECOVERY"
            cmd = self._reactive_recovery_cycle(t, d)
            if not cmd.valid:
                return self._finish(d, STOP_COMMAND, "stop", d.reason or "recovery scan or result invalid")
            return self._finish(d, (cmd.speed, cmd.steering, 0.0), "drive", "")
        if self.pose is None:
            return self._finish(d, None, "none", "no TF map->base_link")
        self.position_in_map = (float(self.pose.x), float(self.pose.y), float(self.pose.yaw))
        if self.speed_now is None or self.position_in_map is None or self.frenet is None or self.waypoints is None:
            return self._finish(d, None, "none", "waiting for /odom, frenet odom or /local_waypoints")
        res = self._map_cycle(t, d)
        if res is None:
            return self._finish(d, STOP_COMMAND, "stop", "invalid future pose or L1 geometry")
        speed, steer, timed_out = res
        return self._finish(d, (speed, steer, 0.0), "timeout_zero" if timed_out else "drive",
                            "no fresh local waypoints for 5 s" if timed_out else "")

    __call__ = step

    @staticmethod
    def _finish(d: ControllerDiag, cmd, published: str, reason: str):
        d.command, d.published, d.reason = cmd, published, reason
        return cmd

    def _map_cycle(self, t: float, d: ControllerDiag):
        cur = self.position_in_map
        lp = self._last_position
        if math.sqrt((cur[0] - lp[0]) ** 2 + (cur[1] - lp[1]) ** 2 + (cur[2] - lp[2]) ** 2) < 1e-6:
            self._same_position_count += 1
        else:
            self._same_position_count = 0
        self._last_position = cur
        d.same_position_count = self._same_position_count

        ts = TrailingControlState()
        avoidance_trailing = self._is_static_avoidance() and self.trailing_target is not None
        ts.active = self._is_trailing() or avoidance_trailing
        if ts.active and self.trailing_target_is_fresh(t) and self.track_length_m is not None:
            ts.target = self.trailing_target
            ts.track_length_m = self.track_length_m
            d.trailing_target_fresh = True
        overtake_active = is_overtake_state_string(self.state)
        yaw_rate = self.fresh_yaw_rate(t)
        d.imu_yaw_rate = yaw_rate
        d.acc_mean = float(self.acc_now.sum() / 10.0)
        d.mode = "TRAILING" if ts.active else "MAP"
        d.overtake_lookahead = overtake_active and self.map_controller.overtake_parameters.mode == "lookahead_only"

        res = self.map_controller.main_loop(self.position_in_map, self.waypoints, self.speed_now, self.frenet,
                                            self.acc_now, ts, yaw_rate, overtake_active)
        d.future_pose = res.future_pose
        d.L1_distance, d.L1_point = res.L1_distance, res.L1_point
        d.lat_acc, d.steering_lut, d.eta = res.lat_acc, res.steering_lut, res.eta
        d.idx_nearest, d.idx_lookahead_speed, d.idx_future_nearest = (res.idx_nearest_waypoint,
                                                                        res.idx_lookahead_speed, res.idx_future_nearest)
        d.profile_speed, d.curvature_waypoints, d.l1_curvature = (res.profile_speed, res.curvature_waypoints,
                                                                   res.l1_curvature)
        d.startup_blend, d.rate_limited, d.trailing = res.startup_blend, res.rate_limited, res.trailing
        if not res.geometry_valid:
            return None
        self.waypoint_safety_counter += 1
        d.waypoint_safety_counter = self.waypoint_safety_counter
        if self.waypoint_safety_counter >= RATE_HZ * 5:
            return (0.0, 0.0, True)
        return (res.speed, res.steering_angle, False)

    def _reactive_recovery_cycle(self, t: float, d: ControllerDiag) -> DisparityTargetCommand:
        if not self.scan_is_fresh(t):
            d.reason = "scan stale or missing"
            return DisparityTargetCommand()
        scan = self.latest_scan
        result = disparity_plan(scan.ranges, float(scan.angle_min), float(scan.angle_increment),
                                self.previous_reactive_steering, self.reactive_parameters)
        d.disparity = result
        if not result.valid:
            d.reason = "disparity extender input unavailable"
            return DisparityTargetCommand()
        if not math.isfinite(result.target_angle) or not math.isfinite(result.target_range) or \
                result.target_range <= 0.0:
            d.reason = "disparity extender internal error"
            return DisparityTargetCommand()
        cmd = compute_disparity_target_command(result.control_point[0], result.control_point[1], result.target_speed,
                                               result.target_steering, self.wheelbase,
                                               self.disparity_steering_consistency_tolerance_rad,
                                               self.minimum_disparity_control_point_distance_m)
        if not cmd.valid:
            d.reason = "disparity control point rejected"
            return cmd
        self.previous_reactive_steering = result.target_steering
        return cmd
