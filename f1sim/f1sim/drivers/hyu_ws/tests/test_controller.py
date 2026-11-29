"""Tests of the before_allright_controller port (`hyu_ws/controller.py`).

Ported from the package's gtests (same inputs, same expected values):
`test/test_before_allright_l1.cpp`, `test_map_trailing.cpp`, `test_trailing_control.cpp`,
`test_disparity_target.cpp`, `test_disparity_extender.cpp`; plus the steering table, the IMU buffer quirk,
the node-level paths (no TF, stop command, 5 s timeout, recovery, trailing freshness) and the raced configuration.
"""
import math
import time

import numpy as np
import pytest

from f1sim.drivers.hyu_ws.common import (FrenetOdom, Imu, Obstacle, ObstacleArray, Odom, Pose2D, Scan, Wpnts,
                                         read_wpnt_csv)
from f1sim.drivers.hyu_ws.controller import (
    SIM_LUT, STOP_COMMAND, Controller, DisparityParameters, MAPController, OvertakeControlParameters, SteeringLUT,
    TrailingControlInput, TrailingControlState, TrailingParameters, TrailingTarget, _Waypoints,
    calculate_closed_track_length, calculate_trailing_control, check_parameter_range, compute_disparity_target_command,
    curvature_reduced_l1, disparity_plan, extract_trailing_target, is_overtake_state_string, l1_eta_from_future_anchor,
    mean_abs_curvature_window, parse_overtake_control_mode, predict_future_pose)

PI = 3.14159265358979323846


# ---------------------------------------------------------------------------------------------------------- helpers
def straight(count, speed, spacing=0.1):
    x = spacing * np.arange(count, dtype=np.float64)
    return _Waypoints(x, np.zeros(count), np.full(count, float(speed)), np.zeros(count))


def make_controller(curvature_factor, future_constant, t_clip_min=1.0, t_clip_max=5.0, lambda_weight=1.0,
                    gamma_weight=1.0, overtake=None):
    """test_before_allright_l1.cpp make_controller (SIM_linear table, as TEST_LUT_PATH)"""
    return MAPController(t_clip_min, t_clip_max, 0.3, 0.5, 0.0, 1.0, 1.0, 1.0, 7.0, 8.0, 0.2, 0.0, 20.0, 0.33, 40.0,
                         TrailingParameters(), curvature_factor, future_constant, 0.33, lambda_weight, gamma_weight,
                         overtake if overtake is not None else OvertakeControlParameters(), SIM_LUT)


def run(controller, waypoints, speed, lateral_error=0.0, trailing=None, yaw_rate=None, overtake_active=False):
    return controller.main_loop((0.0, 0.0, 0.0), waypoints, speed, (0.0, lateral_error, speed, 0.0), np.zeros(10),
                                trailing, yaw_rate, overtake_active)


# ---------------------------------------------------------------------------------------------------------- prediction
def test_prediction_straight_with_zero_previous_steering():
    f = predict_future_pose((1.0, 2.0, 0.0), 4.0, 0.0, 0.05, 0.33)
    assert f[0] == pytest.approx(1.2, abs=1e-12) and f[1] == pytest.approx(2.0, abs=1e-12)
    assert f[2] == pytest.approx(0.0, abs=1e-12)


def test_prediction_uses_unicorn_bicycle_geometry():
    pose, v, st, h, wb = (1.0, -2.0, 0.25), 5.0, 0.2, 0.05, 0.328
    beta = math.atan(0.48 * math.tan(st))
    yaw = pose[2] + (v / wb) * math.sin(beta) * h
    f = predict_future_pose(pose, v, st, h, wb)
    assert f[0] == pytest.approx(pose[0] + v * math.cos(pose[2] + beta) * h, abs=1e-12)
    assert f[1] == pytest.approx(pose[1] + v * math.sin(pose[2] + beta) * h, abs=1e-12)
    assert f[2] == pytest.approx(math.atan2(math.sin(yaw), math.cos(yaw)), abs=1e-12)


def test_prediction_fuses_imu_slip_and_yaw_with_lambda_and_gamma():
    pose, v, st, h, wb, r, lam, gam = (1.0, -2.0, 0.25), 5.0, 0.2, 0.05, 0.328, 1.2, 0.25, 0.4
    beta = lam * math.atan(0.48 * math.tan(st)) + (1 - lam) * math.asin(wb * r / v)
    yaw = gam * (pose[2] + (v / wb) * math.sin(beta) * h) + (1 - gam) * (pose[2] + r * h)
    f = predict_future_pose(pose, v, st, h, wb, r, lam, gam)
    assert f[0] == pytest.approx(pose[0] + v * math.cos(pose[2] + beta) * h, abs=1e-12)
    assert f[1] == pytest.approx(pose[1] + v * math.sin(pose[2] + beta) * h, abs=1e-12)
    assert f[2] == pytest.approx(math.atan2(math.sin(yaw), math.cos(yaw)), abs=1e-12)


def test_prediction_low_speed_uses_model_beta_but_gamma_still_fuses_yaw():
    pose, v, st, h = (0.0, 0.0, 0.1), 2.0, 0.2, 0.05
    beta = math.atan(0.48 * math.tan(st))
    f = predict_future_pose(pose, v, st, h, 0.328, 1.0, 0.0, 0.0)
    assert f[0] == pytest.approx(v * math.cos(pose[2] + beta) * h, abs=1e-12)
    assert f[1] == pytest.approx(v * math.sin(pose[2] + beta) * h, abs=1e-12)
    assert f[2] == pytest.approx(pose[2] + 1.0 * h, abs=1e-12)


def test_prediction_missing_or_non_finite_imu_falls_back_to_model_only():
    pose = (1.0, 2.0, -0.2)
    model = predict_future_pose(pose, 5.0, 0.15, 0.05, 0.328, None, 1.0, 1.0)
    assert predict_future_pose(pose, 5.0, 0.15, 0.05, 0.328, None, 0.0, 0.0) == pytest.approx(model, abs=1e-12)
    assert predict_future_pose(pose, 5.0, 0.15, 0.05, 0.328, float("nan"), 0.0, 0.0) == pytest.approx(model, abs=1e-12)


def test_prediction_signed_yaw_rate_and_gamma():
    pos = predict_future_pose((0, 0, 0), 5.0, 0.0, 0.05, 0.328, 1.0, 0.0, 0.0)
    neg = predict_future_pose((0, 0, 0), 5.0, 0.0, 0.05, 0.328, -1.0, 0.0, 0.0)
    assert pos[1] > 0 > neg[1] and pos[0] == pytest.approx(neg[0], abs=1e-12)
    assert pos[1] == pytest.approx(-neg[1], abs=1e-12) and pos[2] == pytest.approx(-neg[2], abs=1e-12)
    a = predict_future_pose((0, 0, 0.2), 5.0, 0.1, 0.05, 0.328, 1.0, 0.3, 1.0)
    b = predict_future_pose((0, 0, 0.2), 5.0, 0.1, 0.05, 0.328, 1.0, 0.3, 0.0)
    assert a[0] == pytest.approx(b[0], abs=1e-12) and a[1] == pytest.approx(b[1], abs=1e-12) and a[2] != b[2]


def test_prediction_invalid_parameters_produce_invalid_pose():
    assert not all(map(math.isfinite, predict_future_pose((0, 0, 0), 5.0, 0.0, 0.05, 0.328, 1.0, 1.1, 1.0)))


def test_l1_eta_uses_future_anchor_and_current_yaw():
    target, anchor = (2.0, 1.0), (0.5, 0.2)
    vx, vy = target[0] - anchor[0], target[1] - anchor[1]
    eta = l1_eta_from_future_anchor(target, anchor, 0.0)
    assert eta == pytest.approx(math.asin(vy / math.hypot(vx, vy)), abs=1e-12)
    assert eta != math.asin(1.0 / math.hypot(2.0, 1.0))


# ---------------------------------------------------------------------------------------------------------- L1 distance
def test_curvature_window_uses_nearest_plus_ten_through_plus_nineteen():
    k = np.zeros(25)
    k[10:20] = [0.2 if i % 2 == 0 else -0.2 for i in range(10, 20)]
    k[9] = k[20] = 10.0
    assert mean_abs_curvature_window(k, 0) == pytest.approx(0.2, abs=1e-12)
    k = np.zeros(15)
    k[10:15] = -0.4
    assert mean_abs_curvature_window(k, 0) == pytest.approx(0.4, abs=1e-12)
    assert mean_abs_curvature_window(k, 5) == 0.0


def test_l1_formula():
    assert curvature_reduced_l1(0.5, 0.3, 4.0, 0.145, 0.2) == pytest.approx(1.236, abs=1e-12)
    assert curvature_reduced_l1(0.5, 0.3, 4.0, 0.145, 0.0) == pytest.approx(1.7, abs=1e-12)


def test_overtake_modes_and_states():
    assert parse_overtake_control_mode("baseline") == "baseline"
    assert parse_overtake_control_mode("lookahead_only") == "lookahead_only"
    for bad in ("steer_only", "combined", "invalid"):
        assert parse_overtake_control_mode(bad) is None
    for s in ("STATIC_AVOIDANCE", "StateType.STATIC_AVOIDANCE", "OVERTAKE", "StateType.OVERTAKE"):
        assert is_overtake_state_string(s)
    for s in ("GB_TRACK", "StateType.TRAILING", "StateType.REACTIVE_RECOVERY"):
        assert not is_overtake_state_string(s)


def test_overtake_lookahead_applies_only_when_mode_and_state_are_active():
    base = OvertakeControlParameters("baseline", 1.0, 0.7)
    look = OvertakeControlParameters("lookahead_only", 1.0, 0.7)
    wps = straight(100, 4.0)
    assert run(make_controller(0, 0, 1.3, 5.0, overtake=base), wps, 4.0, overtake_active=True).L1_distance == \
        pytest.approx(1.7, abs=1e-12)
    assert run(make_controller(0, 0, 1.3, 5.0, overtake=look), wps, 4.0).L1_distance == pytest.approx(1.7, abs=1e-12)
    assert run(make_controller(0, 0, 1.3, 5.0, overtake=look), wps, 4.0, overtake_active=True).L1_distance == \
        pytest.approx(1.19, abs=1e-12)


def test_overtake_scales_before_avoidance_lateral_and_upper_clamps():
    look = OvertakeControlParameters("lookahead_only", 1.0, 0.7)
    wps = straight(100, 4.0)
    wps.kappa[10:20] = 0.2
    assert run(make_controller(0.145, 0, 1.3, 5.0, overtake=look), wps, 4.0, overtake_active=True).L1_distance == \
        pytest.approx(1.0, abs=1e-12)
    assert run(make_controller(0, 0, 1.3, 5.0, overtake=look), straight(100, 4.0), 4.0, 1.2,
               overtake_active=True).L1_distance == pytest.approx(2.4, abs=1e-12)
    assert run(make_controller(0, 0, 1.3, 5.0, overtake=look), straight(400, 30.0), 30.0,
               overtake_active=True).L1_distance == pytest.approx(5.0, abs=1e-12)


def test_zero_horizon_uses_cumulative_target_selection():
    r = run(make_controller(0.0, 0.0), straight(100, 4.0), 4.0)
    assert r.L1_distance == pytest.approx(1.7, abs=1e-12)
    assert r.L1_point == pytest.approx((1.6, 0.0), abs=1e-12) and r.idx_nearest_waypoint == 0


def test_prediction_moves_only_the_l1_selection_anchor():
    r = run(make_controller(0.0, 0.05), straight(100, 4.0), 4.0)
    assert r.L1_distance == pytest.approx(1.7, abs=1e-12) and r.L1_point[0] == pytest.approx(1.8, abs=1e-12)
    assert r.idx_nearest_waypoint == 0 and math.isfinite(r.steering_angle) and abs(r.steering_angle) <= 0.45


def test_uses_actual_cumulative_waypoint_distance():
    x = np.array([0.0, 0.13, 0.41, 0.90, 1.20, 1.75, 2.40, 3.20])
    r = run(make_controller(0.0, 0.0), _Waypoints(x, np.zeros(8), np.full(8, 4.0), np.zeros(8)), 4.0)
    assert r.geometry_valid and r.L1_distance == pytest.approx(1.7, abs=1e-12)
    assert r.L1_point[0] == pytest.approx(1.2, abs=1e-12)


def test_clamps_cumulative_search_at_path_end():
    wps = straight(8, 20.0)
    r = run(make_controller(0.0, 0.0, 1.0, 5.0), wps, 20.0)
    assert r.geometry_valid and r.L1_distance == pytest.approx(5.0, abs=1e-12)
    assert r.L1_point[0] == pytest.approx(wps.x[-1], abs=1e-12)


def test_gamma_does_not_change_steering_when_lambda_is_unchanged():
    a = run(make_controller(0.0, 0.05, 1.0, 5.0, 0.3, 1.0), straight(100, 5.0), 5.0, yaw_rate=1.0)
    b = run(make_controller(0.0, 0.05, 1.0, 5.0, 0.3, 0.0), straight(100, 5.0), 5.0, yaw_rate=1.0)
    assert a.future_pose[:2] == pytest.approx(b.future_pose[:2], abs=1e-12) and a.future_pose[2] != b.future_pose[2]
    assert a.steering_angle == pytest.approx(b.steering_angle, abs=1e-12)


def test_invalid_future_prediction_returns_safe_invalid_result():
    r = run(make_controller(0.0, 0.05, 1.0, 5.0, 1.1, 1.0), straight(100, 5.0), 5.0)
    assert not r.geometry_valid and r.speed == 0.0 and r.steering_angle == 0.0


def test_l1_clip_bounds():
    """test_before_allright_l1 CurvatureReductionKeepsCrazyClamps + the raced bounds (1.3 / 4.3, sqrt2|d|, 2|d|)"""
    wps = straight(100, 4.0)
    wps.kappa[10:20] = 0.2
    assert run(make_controller(0.145, 0.0), wps, 4.0).L1_distance == pytest.approx(1.236, abs=1e-12)
    assert run(make_controller(0.0, 0.0), straight(100, 4.0), 4.0, 1.2).L1_distance == pytest.approx(2.4, abs=1e-12)
    assert run(make_controller(0.0, 0.0), straight(200, 20.0), 20.0).L1_distance == pytest.approx(5.0, abs=1e-12)
    # raced values: q 0.35, m 0.47, t_clip [1.3, 4.3], curvature_factor 0.145
    c = Controller().map_controller
    for v, d, k, expect in [(1.0, 0.0, 0.0, 1.3),                        # raw 0.82 -> t_clip_min
                            (5.0, 0.0, 0.0, 2.70),                       # raw 0.35 + 0.47 v, unclipped
                            (5.0, 0.0, 0.2, 1.975),                      # raw 2.70 - 0.145 x 0.2 x 25
                            (5.0, 0.0, 0.5, 1.3),                        # raw 0.8875 -> t_clip_min
                            (9.0, 0.0, 0.0, 4.3),                        # raw 4.58 -> t_clip_max
                            (3.0, 1.2, 0.0, 2.4),                        # |d| > 1: lower bound 2 |d|
                            (1.0, 0.95, 0.0, math.sqrt(2.0) * 0.95),     # |d| <= 1: lower bound sqrt2 |d| = 1.34
                            (2.0, 3.0, 0.0, 6.0)]:                       # lower bound 6 > t_clip_max: lower wins
        wps = straight(200, v)
        wps.kappa[:] = k
        c.first_steering_calculation, c.curr_steering_angle = True, 0.0
        r = c.main_loop((0.0, 0.0, 0.0), wps, v, (0.0, d, v, 0.0), np.zeros(10), None, None, False)
        assert r.L1_distance == pytest.approx(expect, abs=1e-12)


def test_speed_lookahead_index():
    """the speed is read at the waypoint nearest to position + v * speed_lookahead (0.28 s raced)"""
    c = Controller().map_controller
    n = 200
    wps = _Waypoints(0.1 * np.arange(n), np.zeros(n), 3.0 + 0.01 * np.arange(n), np.zeros(n))
    r = c.main_loop((0.0, 0.0, 0.0), wps, 5.0, (0.0, 0.0, 5.0, 0.0), np.zeros(10), None, None, False)
    assert r.idx_lookahead_speed == 14                       # 5 m/s x 0.28 s = 1.4 m
    assert r.speed == pytest.approx(3.14, abs=1e-12)         # no curvature -> no lateral-error correction
    assert not r.startup_blend                               # |3.00 - 5| < 4
    # startup blend: profile at the nearest waypoint 9 m/s, car at 2 m/s -> 0.3 (cmd + v)
    wps = _Waypoints(0.1 * np.arange(n), np.zeros(n), np.full(n, 9.0), np.zeros(n))
    r = c.main_loop((0.0, 0.0, 0.0), wps, 2.0, (0.0, 0.0, 2.0, 0.0), np.zeros(10), None, None, False)
    assert r.startup_blend and r.speed == pytest.approx(0.3 * (9.0 + 2.0), abs=1e-12)


def test_speed_lateral_error_correction_uses_previous_cycle_curvature():
    """calc_speed_command runs before calc_L1_point: the curvature average of the previous cycle"""
    c = Controller().map_controller
    n = 200
    wps = _Waypoints(0.1 * np.arange(n), np.zeros(n), np.full(n, 4.0), np.full(n, 1.2))
    r1 = c.main_loop((0.0, 0.0, 0.0), wps, 4.0, (0.0, 1.0, 4.0, 0.0), np.zeros(10), None, None, False)
    assert r1.speed == pytest.approx(4.0, abs=1e-12)        # first cycle: curvature_waypoints_ still 0
    r2 = c.main_loop((0.0, 0.0, 0.0), wps, 4.0, (0.0, 1.0, 4.0, 0.0), np.zeros(10), None, None, False)
    curv = min(max(2.0 * (1.2 / 0.8) - 2.0, 0.0), 1.0)      # = 1
    lat = 2.0 * 0.5 * (1.0 / 2.0)                            # lat_e_norm * 2
    assert r2.speed == pytest.approx(4.0 * (1.0 - 1.0 + 1.0 * math.exp(-lat * curv)), abs=1e-12)


# ---------------------------------------------------------------------------------------------------------- MAP + trailing
def map_trailing_controller():
    return MAPController(1.0, 5.0, 0.3, 0.15, 0.0, 1.0, 1.0, 1.0, 7.0, 8.0, 0.2, 0.0, 4.0, 0.33, 40.0,
                         TrailingParameters(1.5, 0.25, 0.0, 1.0, 0.0, 1.5), 0.145, 0.05, 0.328, 1.0, 1.0,
                         OvertakeControlParameters(), SIM_LUT)


def run_trailing(c, ts):
    wps = _Waypoints(0.2 * np.arange(40), np.zeros(40), np.full(40, 8.0), np.zeros(40))
    return c.main_loop((0.0, 0.0, 0.0), wps, 4.0, (10.0, 0.0, 3.0, 0.0), np.zeros(10), ts)


def valid_trailing():
    return TrailingControlState(True, TrailingTarget(10.0, 8.0, True), 100.0)


def test_map_trailing_missing_target_stops_and_bypasses_startup_blend():
    assert run_trailing(map_trailing_controller(), TrailingControlState(active=True)).speed == 0.0


def test_map_trailing_non_trailing_retains_startup_blend():
    assert run_trailing(map_trailing_controller(), TrailingControlState()).speed == pytest.approx(3.96, abs=1e-12)


def test_map_trailing_target_loss_and_state_exit_reset_integral():
    c = map_trailing_controller()
    first = run_trailing(c, valid_trailing())
    assert first.speed == pytest.approx(7.9375, abs=1e-12)
    for _ in range(20):
        run_trailing(c, valid_trailing())
    assert run_trailing(c, valid_trailing()).speed < first.speed - 1.0
    assert run_trailing(c, TrailingControlState(active=True)).speed == 0.0
    assert run_trailing(c, valid_trailing()).speed == pytest.approx(first.speed, abs=1e-12)
    for _ in range(20):
        run_trailing(c, valid_trailing())
    assert run_trailing(c, TrailingControlState()).speed == pytest.approx(3.96, abs=1e-12)
    assert run_trailing(c, valid_trailing()).speed == pytest.approx(first.speed, abs=1e-12)


def test_map_trailing_preserves_l1_geometry_and_steering():
    p = run_trailing(map_trailing_controller(), TrailingControlState())
    t = run_trailing(map_trailing_controller(), valid_trailing())
    assert t.L1_distance == pytest.approx(p.L1_distance, abs=1e-12)
    assert t.L1_point == pytest.approx(p.L1_point, abs=1e-12)
    assert t.steering_angle == pytest.approx(p.steering_angle, abs=1e-12)


# ---------------------------------------------------------------------------------------------------------- trailing law
def nominal_input():
    return TrailingControlInput(8.0, 4.0, 10.0, 3.0, 100.0, 40.0, 0.0, TrailingTarget(14.0, 5.0, True))


def test_trailing_target_requires_exactly_one_finite_obstacle():
    assert extract_trailing_target(ObstacleArray()) is None
    ob = Obstacle(s_center=12.0, vs=3.0, is_visible=True)
    t = extract_trailing_target(ObstacleArray(obstacles=[ob]))
    assert (t.s_center_m, t.speed_mps, t.is_visible) == (12.0, 3.0, True)
    assert extract_trailing_target(ObstacleArray(obstacles=[ob, ob])) is None
    assert extract_trailing_target(ObstacleArray(obstacles=[ob.copy(vs=float("nan"))])) is None


def test_track_length_duplicate_open_and_invalid():
    w = Wpnts.from_columns(s_m=[0.0, 5.0, 10.0], x_m=[0.0, 5.0, 0.005], y_m=[0.0, 0.0, 0.0])
    assert calculate_closed_track_length(w) == 10.0
    w = Wpnts.from_columns(s_m=[0.0, 5.0, 10.0], x_m=[0.0, 5.0, 3.0], y_m=[0.0, 0.0, 4.0])
    assert calculate_closed_track_length(w) == 15.0
    assert calculate_closed_track_length(Wpnts.from_columns(s_m=[0.0, -1.0], x_m=[0, 1.0], y_m=[0, 0.0])) is None
    assert calculate_closed_track_length(Wpnts.from_columns(s_m=[0.0, np.inf], x_m=[0, 1.0], y_m=[0, 0.0])) is None


def test_trailing_gap_law_at_forty_hertz():
    """desired gap 1.5 + 0.25 v; cmd = v_target - P e - I int - D (v_ego - v_target), clamped to [0, profile]"""
    r = calculate_trailing_control(nominal_input(), TrailingParameters())
    assert r.actual_gap_m == 4.0 and r.desired_gap_m == 2.5 and r.gap_error_m == -1.5
    assert r.relative_speed_mps == -2.0 and r.integral_gap_error == -1.5 / 40.0
    assert r.speed_command_mps == pytest.approx(6.9, abs=1e-12)


def test_trailing_lap_wrap_and_just_passed_target():
    i = nominal_input()
    i.ego_s_m, i.target.s_center_m = 98.0, 2.0
    assert calculate_trailing_control(i, TrailingParameters()).actual_gap_m == 4.0
    i = nominal_input()
    i.ego_s_m, i.target.s_center_m = 10.1, 10.0
    assert calculate_trailing_control(i, TrailingParameters()).actual_gap_m == 0.0


def test_trailing_clamps_integral_command_and_blind_floor():
    p = TrailingParameters(p_gain=0.0, i_gain=0.0, d_gain=0.0)
    i = nominal_input()
    i.integral_gap_error, i.target.s_center_m = 9.99, i.ego_s_m
    assert calculate_trailing_control(i, p).integral_gap_error == 10.0
    i.integral_gap_error, i.target.s_center_m = -9.99, i.ego_s_m + 40.0
    assert calculate_trailing_control(i, p).integral_gap_error == -10.0
    p = TrailingParameters(p_gain=10.0, d_gain=0.0)
    i = nominal_input()
    i.target.s_center_m = i.ego_s_m
    assert calculate_trailing_control(i, p).speed_command_mps == 0.0
    i.target.s_center_m = i.ego_s_m + 20.0
    assert calculate_trailing_control(i, p).speed_command_mps == i.global_profile_speed_mps
    i = nominal_input()
    i.global_profile_speed_mps, i.target = 1.0, TrailingTarget(i.ego_s_m + 20.0, 0.0, False)
    assert calculate_trailing_control(i, TrailingParameters()).speed_command_mps == 1.0


def test_trailing_rejects_invalid_inputs():
    for field_, val in (("track_length_m", 0.0), ("ego_frenet_speed_mps", float("nan"))):
        i = nominal_input()
        setattr(i, field_, val)
        assert calculate_trailing_control(i, TrailingParameters()) is None
    i = nominal_input()
    i.target.speed_mps = -1.0
    assert calculate_trailing_control(i, TrailingParameters()) is None
    assert calculate_trailing_control(nominal_input(), TrailingParameters(p_gain=-1.0)) is None


# ---------------------------------------------------------------------------------------------------------- DE target command
def test_disparity_target_command():
    wb, tol, md = 0.328, 0.01, 0.05
    st = math.atan(wb * 2.0 * 0.4 / (2.0 ** 2 + 0.4 ** 2))
    c = compute_disparity_target_command(2.0, 0.4, 3.5, st, wb, tol, md)
    assert c.valid and c.speed == 3.5 and c.steering == pytest.approx(st, abs=1e-12)
    assert not compute_disparity_target_command(2.0, 0.4, 3.5, st + 0.5, wb, tol, md).valid
    for args in ((-1.0, 0.0, 3.0, 0.0), (0.01, 0.0, 3.0, 0.0), (float("nan"), 0.0, 3.0, 0.0),
                 (2.0, 0.0, float("nan"), 0.0), (2.0, 0.0, -1.0, 0.0)):
        assert not compute_disparity_target_command(*args, wb, tol, md).valid


# ---------------------------------------------------------------------------------------------------------- disparity extender
def one_degree(r):
    return np.full(181, r), -PI / 2.0, PI / 180.0


def compat(res, wb=0.328):
    x, y = res.control_point
    den = x * x + y * y
    assert math.atan(wb * 2.0 * y / den) == pytest.approx(res.target_steering, abs=1e-12)
    assert x > 0.0 and math.sqrt(den) > 0.05


def test_de_open_scan_matches_python_reference():
    r = disparity_plan(*one_degree(4.0))
    assert r.valid and r.target_speed == 2.0 and r.target_steering == pytest.approx(0, abs=1e-12)
    assert r.target_angle == pytest.approx(0, abs=1e-12) and r.target_range == 4.0 and not r.used_farthest_fallback
    assert r.selected_gap[:2] == (50, 130)
    compat(r)


def test_de_all_blocked_uses_farthest_fallback():
    r = disparity_plan(*one_degree(0.5))
    assert r.valid and r.used_farthest_fallback and r.target_angle == pytest.approx(-40 * PI / 180, abs=1e-12)
    assert r.target_steering == -0.4 and r.target_speed == 0.9 and r.target_range == 0.5
    compat(r)


def test_de_nan_and_infinity_are_open_space():
    rng, a0, inc = one_degree(float("nan"))
    rng[90] = float("inf")
    r = disparity_plan(rng, a0, inc)
    assert r.valid and r.target_speed == 2.0 and r.target_steering == pytest.approx(0, abs=1e-12)
    assert r.target_range == 4.0


def test_de_equal_largest_gaps_choose_the_first():
    rng, a0, inc = one_degree(0.5)
    rng[50:60] = 2.0
    rng[70:80] = 2.0
    r = disparity_plan(rng, a0, inc, None, DisparityParameters(bubble_radius_m=0.0))
    assert r.valid and not r.used_farthest_fallback and r.selected_gap[:2] == (50, 59) and r.selected_index == 54
    assert r.target_angle == pytest.approx(-36 * PI / 180, abs=1e-12) and r.target_steering == -0.4


def test_de_depth_weight_can_prefer_a_shorter_deeper_gap():
    rng, a0, inc = one_degree(0.5)
    rng[50:62] = 1.0
    rng[90:100] = 4.0
    p = DisparityParameters(front_fov_deg=180.0, smooth_deg=0.0, disparity_threshold_m=100.0, gap_depth_weight=0.0)
    assert disparity_plan(rng, a0, inc, None, p).selected_gap[:2] == (50, 61)
    p.gap_depth_weight = 0.5
    r = disparity_plan(rng, a0, inc, None, p)
    assert r.selected_gap[:2] == (90, 99) and r.selected_index == 94


def test_de_rejects_gap_depth_weight_outside_unit_interval():
    for w in (-0.01, 1.01):
        assert not disparity_plan(*one_degree(4.0), None, DisparityParameters(gap_depth_weight=w)).valid


def test_de_smoothing_does_not_zero_pad_and_runs_before_cropping():
    p = DisparityParameters(max_lidar_distance_m=10.0, track_width_m=0.0, front_fov_deg=180.0, smooth_deg=2.0,
                            disparity_threshold_m=100.0)
    r = disparity_plan([1.0, 2.0, 3.0, 4.0, 4.0], -2 * PI / 180, PI / 180, None, p)
    assert r.processed_ranges == pytest.approx([1.0, 1.5, 2.5, 3.5, 4.0], abs=1e-12)
    p = DisparityParameters(max_lidar_distance_m=10.0, track_width_m=0.0, front_fov_deg=4.0, smooth_deg=4.0,
                            disparity_threshold_m=100.0, bubble_radius_m=0.0)
    r = disparity_plan(np.arange(1.0, 10.0), -4 * PI / 180, PI / 180, None, p)
    assert r.processed_ranges == pytest.approx([2.5, 3.5, 4.5, 5.5, 6.5], abs=1e-12)
    r = disparity_plan(np.full(9, 4.0), -4 * PI / 180, PI / 180, None,
                       DisparityParameters(front_fov_deg=4.0, smooth_deg=4.0))
    assert np.all(r.processed_ranges == 4.0) and np.all(r.free_mask == 1) and not r.used_farthest_fallback
    assert r.selected_gap[:2] == (2, 6)


def test_de_steering_speed_thresholds_are_strict():
    rng, a0, inc = one_degree(0.5)
    for ms, v in ((PI / 60, 2.0), (PI / 60 + 1e-6, 1.6), (PI / 18 + 1e-6, 0.9), (PI / 6 + 1e-6, 0.6)):
        assert disparity_plan(rng, a0, inc, None, DisparityParameters(max_steering_rad=ms)).target_speed == v


def test_de_steering_ema_uses_previous_output():
    r = disparity_plan(*one_degree(0.5), 0.2, DisparityParameters(steering_ema=0.5))
    assert r.valid and r.target_steering == pytest.approx(-0.1, abs=1e-12) and r.target_speed == 1.6
    compat(r)


def test_de_beam_resolution_matches_python_reference():
    for n, expected in ((1080, -0.0021836834941543204), (1081, 1.1102230246251565e-16),
                        (2160, -0.0010913360306585851), (2161, 1.1102230246251565e-16)):
        r = disparity_plan(np.full(n, 4.0), -0.75 * PI, 1.5 * PI / (n - 1))
        assert r.valid and r.target_steering == pytest.approx(expected, abs=1e-12) and r.target_speed == 2.0


def car_scan(stamp=0.0, wall=0.8, gap=(0.0, 40.0), gap_range=3.0):
    """the car's Hokuyo: 1081 beams over +-135 deg; walls at `wall` m, a gap [deg] at `gap_range`"""
    n, a0, inc = 1081, -2.35619449, 0.004363323
    ang = a0 + inc * np.arange(n)
    r = np.full(n, wall, np.float32)
    r[(ang >= math.radians(gap[0])) & (ang <= math.radians(gap[1]))] = gap_range
    return Scan(stamp=stamp, angle_min=a0, angle_increment=inc, ranges=r)


def test_de_steering_on_a_synthetic_gap_scan():
    """raced ftg_* values: the bubbles (atan(0.2/0.8) = 14 deg) close both gap edges; the target is the middle
    of what is left, ~20 deg, i.e. a left turn; |steer| in (pi/18, pi/6] -> 0.45 x 2.0 m/s"""
    ctl = Controller()
    p = ctl.reactive_parameters
    assert (p.front_fov_deg, p.bubble_radius_m, p.max_steering_rad, p.max_lidar_distance_m) == (85.0, 0.2, 0.4, 4.0)
    s = car_scan()
    r = disparity_plan(s.ranges, s.angle_min, s.angle_increment, None, p)
    assert r.valid and not r.used_farthest_fallback
    assert math.degrees(r.target_angle) == pytest.approx(20.0, abs=1.0)
    assert r.target_steering == pytest.approx(r.target_angle, abs=1e-12)       # < 0.4: not clamped
    assert r.target_speed == pytest.approx(0.9, abs=1e-12)
    begin_deg = math.degrees(r.selected_gap[2])
    assert begin_deg == pytest.approx(math.degrees(math.atan2(0.2, 0.8)), abs=1.5)   # first edge + bubble
    s2 = car_scan(gap=(-40.0, 0.0))                                            # mirrored: right turn
    r2 = disparity_plan(s2.ranges, s2.angle_min, s2.angle_increment, None, p)
    assert r2.target_steering < 0 and abs(r2.target_steering) == pytest.approx(r.target_steering, abs=0.01)
    # a 20 deg gap is closed completely by the two 14 deg bubbles -> farthest-beam fallback (first maximum)
    s3 = car_scan(gap=(-10.0, 10.0))
    r3 = disparity_plan(s3.ranges, s3.angle_min, s3.angle_increment, None, p)
    assert r3.used_farthest_fallback and r3.target_angle < 0.0 and r3.target_speed == pytest.approx(1.6)
    # gap partly outside the +-42.5 deg crop and closed by its bubble: fallback, steering clamped to 0.4
    s4 = car_scan(gap=(30.0, 70.0))
    r4 = disparity_plan(s4.ranges, s4.angle_min, s4.angle_increment, None, p)
    assert r4.used_farthest_fallback and math.degrees(r4.target_angle) > 30.0 and r4.target_steering == 0.4


# ---------------------------------------------------------------------------------------------------------- steering table
def test_lut_axes_and_round_trip():
    lut = SteeringLUT()
    assert lut.matrix.shape == (134, 86)
    assert lut.speeds[0] == 0.5 and lut.speeds[-1] == 9.0 and lut.steers[0] == 0.0
    assert lut.steers[1] == pytest.approx(0.002) and lut.steers[-1] == pytest.approx(0.53)
    assert np.all(np.isnan(lut.matrix[-1, 1:]))
    for j, i in ((0, 50), (20, 10), (40, 80), (60, 30), (84, 60)):           # a table cell -> its own steering
        a = lut.matrix[1 + i, 1 + j]
        assert lut.lookup(a, lut.speeds[j]) == pytest.approx(lut.steers[i], abs=1e-12)
        assert lut.lookup(-a, lut.speeds[j]) == pytest.approx(-lut.steers[i], abs=1e-12)
        mid = 0.5 * (lut.matrix[1 + i, 1 + j] + lut.matrix[2 + i, 1 + j])  # halfway: linear interpolation
        assert lut.lookup(mid, lut.speeds[j]) == pytest.approx(0.5 * (lut.steers[i] + lut.steers[i + 1]), abs=1e-9)
    # forward model at a steering between rows -> inverse gives it back (linear segments)
    for v_idx, steer in ((30, 0.0371), (70, 0.0913)):
        col = lut.columns[v_idx]
        a = float(np.interp(steer, lut.steers[:col.shape[0]], col))
        assert lut.lookup(a, lut.speeds[v_idx]) == pytest.approx(steer, abs=1e-9)


def test_lut_edges():
    lut = SteeringLUT()
    col = lut.columns[40]
    assert lut.lookup(0.49 * col[1], lut.speeds[40]) == 0.0                # nearer to row 0: steering 0
    assert lut.lookup(0.0, 5.0) == 0.0
    # speed: nearest column, edge columns outside 0.5..9.0
    assert lut.lookup(1.0, 0.1) == lut.lookup(1.0, 0.5) == lut.lookup(1.0, -3.0)
    assert lut.lookup(3.0, 12.0) == lut.lookup(3.0, 9.0)
    v = 0.5 * (lut.speeds[10] + lut.speeds[11])                                 # tie -> lower column
    assert lut.lookup(2.0, v) == lut.lookup(2.0, lut.speeds[10])
    # beyond the column's last valid a_lat: extrapolation through the last two rows
    c = lut.columns[84]
    n = c.shape[0]
    a = c[-1] + 1.0
    expect = lut.steers[n - 1] + (lut.steers[n - 2] - lut.steers[n - 1]) * (a - c[-1]) / (c[-2] - c[-1])
    assert lut.lookup(a, 9.0) == pytest.approx(expect, abs=1e-12) and lut.lookup(a, 9.0) > lut.steers[n - 1]


# ---------------------------------------------------------------------------------------------------------- the node
def test_parameters_as_raced_and_range_checks():
    c = Controller()
    p = c.params
    assert p["overtake_control_mode"] == "lookahead_only" and p["lookup_table_path"].startswith("SRX1-0427")
    assert (p["t_clip_min"], p["t_clip_max"], p["m_l1"], p["q_l1"], p["speed_lookahead"]) == (1.3, 4.3, 0.47, 0.35, 0.28)
    assert (p["future_constant"], p["lambda_weight"], p["gamma_weight"], p["curvature_factor"]) == (0.05, 0.6, 1.0, 0.145)
    with pytest.raises(ValueError):
        Controller(overrides={"t_clip_min": 2.0})                 # declare range [0, 1.5]
    with pytest.raises(ValueError):
        Controller(overrides={"m_l1": 0.4705})                    # off the 0.001 step
    with pytest.raises(ValueError):
        Controller(overrides={"overtake_control_mode": "combined"})
    with pytest.raises(ValueError):
        Controller(overrides={"ftg_compatibility_control_distance": 0.05})
    check_parameter_range("ftg_front_fov_deg", 85.0, (0.01, 360.0, 0.01))


def test_imu_acceleration_buffer_quirk():
    c = Controller()
    for k in range(1, 7):
        c.on_imu(Imu(stamp=0.0, ax=float(k)))
    assert list(c.acc_now) == [0, 4, 0, 0, 5, 0, 0, 6, 0, 0]       # slots 1, 4, 7: the last three samples
    assert c.acc_now.mean() == pytest.approx(1.5)
    c2 = Controller()
    c2.on_imu(Imu(ax=1.0))
    c2.on_imu(Imu(ax=2.0))
    assert list(c2.acc_now) == [0, 0, 0, 0, 1, 0, 0, 2, 0, 0]


def raceline_inputs(k=100, v=5.0, d=0.0, n=80):
    w = read_wpnt_csv("allright_global_trajectory.csv")
    loc = w.take(np.arange(k, k + n) % len(w))
    nx, ny = -math.sin(w.psi_rad[k]), math.cos(w.psi_rad[k])
    pose = Pose2D(0.0, w.x_m[k] + d * nx, w.y_m[k] + d * ny, w.psi_rad[k])
    return w, loc, pose, Odom(vx=v), FrenetOdom(s=w.s_m[k], d=d, vs=v)


def test_node_publishes_nothing_without_tf_or_inputs():
    w, loc, pose, odom, fr = raceline_inputs()
    c = Controller()
    assert c.step(0.0, odom=odom, frenet=fr, local_waypoints=loc) is None          # no TF yet
    assert c.diag.published == "none"
    c2 = Controller()
    assert c2.step(0.0, pose=pose, frenet=fr, local_waypoints=loc) is None          # no /odom
    cmd = c2.step(0.025, odom=odom)
    assert cmd is not None and cmd[2] == 0.0 and c2.diag.mode == "MAP"
    c2.set_pose(None)
    assert c2.step(0.05) is None


def test_node_on_raceline_drives_the_profile():
    w, loc, pose, odom, fr = raceline_inputs(k=100, v=5.0)
    c = Controller()
    cmd = c.step(0.0, pose=pose, odom=odom, frenet=fr, local_waypoints=loc, imu=Imu(stamp=0.0, wz=0.3),
                 global_waypoints_scaled=w)
    d = c.diag
    assert d.mode == "MAP" and d.published == "drive" and abs(cmd[1]) < 0.1
    assert d.L1_distance == pytest.approx(min(max(0.35 + 0.47 * 5.0 - 0.145 * d.l1_curvature * 25.0, 1.3), 4.3))
    la = d.idx_lookahead_speed
    assert la == int(np.argmin(np.hypot(loc.x_m - (pose.x + 1.4 * math.cos(pose.yaw)),
                                        loc.y_m - (pose.y + 1.4 * math.sin(pose.yaw)))))
    assert cmd[0] == pytest.approx(loc.vx_mps[la], abs=1e-12)                    # d = 0: no correction
    assert d.imu_yaw_rate == 0.3 and c.track_length_m == pytest.approx(w.s_m[-1] + 0.09986060819618364, abs=1e-9)
    # IMU older than 0.1 s -> model-only prediction
    c.step(0.2)
    assert c.diag.imu_yaw_rate is None


def test_node_stop_command_on_invalid_geometry_and_timeout_zero():
    w, loc, pose, odom, fr = raceline_inputs()
    c = Controller()
    c.step(0.0, pose=pose, odom=odom, frenet=fr, local_waypoints=loc)
    bad = Pose2D(0.0, float("nan"), 0.0, 0.0)                                      # future pose not finite
    assert c.step(0.025, pose=bad) == STOP_COMMAND and c.diag.published == "stop"
    c = Controller()
    c.step(0.0, pose=pose, odom=odom, frenet=fr, local_waypoints=loc)
    out = [c.step(0.025 * i) for i in range(1, 205)]
    assert out[197][2] == 0.0 and out[197][0] > 0.0                                # cycle 199
    assert out[198] == (0.0, 0.0, 0.0) and c.diag.published in ("timeout_zero",)  # cycle 200: zero, no brake
    c.step(5.2, local_waypoints=Wpnts.empty(0))                                     # empty array: ignored
    assert c.diag.published == "timeout_zero"
    assert c.step(5.225, local_waypoints=loc)[0] > 0.0                               # fresh array resets the counter


def test_node_trailing_target_freshness():
    w, loc, pose, odom, fr = raceline_inputs(k=100, v=5.0)
    c = Controller()
    target = ObstacleArray(stamp=0.0, obstacles=[Obstacle(s_center=fr.s + 3.0, vs=4.0, is_visible=True)])
    cmd = c.step(0.0, pose=pose, odom=odom, frenet=fr, local_waypoints=loc, global_waypoints_scaled=w,
                 state="StateType.TRAILING", trailing_target=target)
    assert c.diag.mode == "TRAILING" and c.diag.trailing_target_fresh
    tr = c.diag.trailing
    assert tr.actual_gap_m == pytest.approx(3.0) and tr.desired_gap_m == pytest.approx(1.5 + 0.25 * 5.0)
    assert cmd[0] == pytest.approx(min(max(4.0 - 1.0 * tr.gap_error_m - 0.2 * (5.0 - 4.0), 0.0),
                                       c.diag.profile_speed), abs=1e-12)
    assert c.step(0.6)[0] == 0.0 and not c.diag.trailing_target_fresh            # older than 0.5 s -> 0 m/s
    c.on_state("StateType.GB_TRACK")
    assert c.step(0.625)[0] > 0.0 and c.diag.mode == "MAP"


def test_node_reactive_recovery_on_a_gap_scan():
    c = Controller()
    c.on_state("StateType.REACTIVE_RECOVERY")
    assert c.step(0.0) == STOP_COMMAND                                              # no scan yet
    s = car_scan(stamp=0.0)
    cmd = c.step(0.0, scan=s)                                                       # no TF needed in recovery
    r = c.diag.disparity
    assert c.diag.mode == "RECOVERY" and cmd[2] == 0.0
    assert cmd[0] == pytest.approx(r.target_speed) and cmd[1] == pytest.approx(r.target_steering, abs=0.01)
    assert cmd[1] > 0.3
    assert c.step(0.3) == STOP_COMMAND                                              # scan older than 0.25 s


def test_first_steering_skips_rate_limit_then_limits():
    w, loc, pose, odom, fr = raceline_inputs(k=100, v=5.0)
    c = Controller()
    off = Pose2D(0.0, pose.x, pose.y, pose.yaw + 0.6)                               # heading 0.6 rad off
    c.step(0.0, pose=off, odom=odom, frenet=fr, local_waypoints=loc)
    first = c.diag.command[1]
    assert first == pytest.approx(-0.45) and not c.diag.rate_limited               # right turn; clamp only
    c.step(0.025, pose=Pose2D(0.0, pose.x, pose.y, pose.yaw - 0.6))                # now wants a full left turn
    assert c.diag.rate_limited and c.diag.command[1] == pytest.approx(first + 0.4, abs=1e-12)


def test_step_timing():
    w, loc, pose, odom, fr = raceline_inputs(k=200, v=6.0, d=0.1)
    c = Controller()
    c.step(0.0, pose=pose, odom=odom, frenet=fr, local_waypoints=loc, imu=Imu(wz=0.5), global_waypoints_scaled=w)
    ts = []
    for i in range(1, 801):
        t = 0.025 * i
        t0 = time.perf_counter()
        c.step(t, odom=odom, imu=Imu(stamp=t, wz=0.5, ax=0.05), local_waypoints=loc)
        ts.append(time.perf_counter() - t0)
    assert float(np.median(ts)) < 0.5e-3
