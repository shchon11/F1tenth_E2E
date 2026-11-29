"""Tests of the HYU_WS SQP planner port (f1sim.drivers.hyu_ws.sqp).

Ported from the original gtests (`planning/hyu_sqp_planner/test/test_track_model.cpp`, `test_sqp_planner_core.cpp`,
`test_committed_path_exit.cpp`, same fixtures and tolerances), plus race-geometry cases on the race raceline
(`allright_global_trajectory.csv`), node-level cases (commit until a new obstacle, exit debounce, stale inputs), and a
regression against outputs of the original C++ core (NLopt 2.7.1) recorded on that raceline.

Run (from the f1sim/ project folder):
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python -m pytest -q f1sim/drivers/hyu_ws/tests/test_sqp.py
"""
import math

import numpy as np
import pytest

from f1sim.drivers.hyu_ws import sqp
from f1sim.drivers.hyu_ws.common import FrenetOdom, Obstacle, ObstacleArray, read_wpnt_csv, state_topic_string
from f1sim.drivers.hyu_ws.sqp import SIDE_LEFT, SIDE_NONE, SIDE_RIGHT

PI = math.pi
CLEARANCE = 0.30           # kClearanceM: 0.15 half width + 0.15 obstacle margin in testConfig()
DESKTOP_COST = dict(sqp.DEFAULT_VIRTUAL_COST, cpu_factor=1.0)   # the C++ tests ran on a desktop: no car factor


# ============================================================================================ fixtures
def circle_points(count, radius, s_origin, terminal_duplicate):
    """test_track_model.cpp circle()"""
    circ = 2.0 * PI * radius
    a = np.arange(count) / count
    pts = dict(s=s_origin + circ * a, x=radius * np.cos(2 * PI * a), y=radius * np.sin(2 * PI * a), d_left=1.0 + a,
               d_right=2.0 + a, kappa=np.full(count, 1.0 / radius), vx=4.0 + a, ax=-0.5 + a)
    if terminal_duplicate:
        for k in pts:
            pts[k] = np.append(pts[k], pts[k][0])
        pts["s"][-1] = s_origin + circ
    return sqp.TrackPoints(**pts)


def scaled_from(raw):
    """test_track_model.cpp scaledFrom()"""
    n = len(raw)
    return sqp.TrackPoints(raw.s.copy(), raw.x.copy(), raw.y.copy(), raw.d_left.copy(), raw.d_right.copy(),
                           raw.kappa.copy(), 2.0 + 0.25 * np.arange(n), 0.1 * np.arange(n))


def circle_track(radius=10.0, bounds=lambda s: (2.0, 2.0), scaled_v=4.0, scaled_a=0.25):
    """test_sqp_planner_core.cpp circleTrack(): 256 unique points + terminal duplicate"""
    n = 256
    length = 2.0 * PI * radius
    frac = np.arange(n + 1) / n
    s = length * frac
    b = np.array([bounds(0.0 if i == n else float(s[i])) for i in range(n + 1)])
    raw = sqp.TrackPoints(s, radius * np.cos(2 * PI * frac), radius * np.sin(2 * PI * frac), b[:, 0].copy(),
                          b[:, 1].copy(), np.full(n + 1, 1.0 / radius), np.full(n + 1, 7.0), np.full(n + 1, -1.0))
    scaled = sqp.TrackPoints(raw.s.copy(), raw.x.copy(), raw.y.copy(), raw.d_left.copy(), raw.d_right.copy(),
                             raw.kappa.copy(), np.full(n + 1, scaled_v), np.full(n + 1, scaled_a))
    t = sqp.TrackModel()
    assert t.build(raw, scaled), t.error
    return t


def make_config(**kw):
    """test_sqp_planner_core.cpp testConfig()"""
    c = sqp.PlannerConfig(optimization_points=20, speed_scale_lower=1.0, speed_scale_upper=1.0,
                          vehicle_half_width_m=0.15, max_start_slope=0.25, min_turning_radius_m=0.55,
                          solver_time_limit_s=0.08, solver_max_evaluations=300)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def planner(cfg):
    return sqp.SqpPlannerCore(cfg, budget_mode="virtual", virtual_cost=DESKTOP_COST)


def obstacle(id_, start, end, right, left, dynamic=False):
    return sqp.CoreObstacle(id_, start, 0.5 * (start + end), end, right, 0.5 * (right + left), left, dynamic)


def ego(s=0.0, d=0.0, vs=3.0, vd=0.0):
    return sqp.EgoState(s, d, vs, vd)


def expect_continuous(res, resolution):
    assert res.success, res.message
    p = res.points
    assert len(p) > 2
    ds = np.diff(p.s)
    assert (ds > 0.0).all() and (ds <= resolution + 1e-8).all()
    assert (np.hypot(np.diff(p.x), np.diff(p.y)) < 2.0 * resolution).all()


def expect_clearance(res, ob, clearance=CLEARANCE):
    side = res.side
    if ob.id in res.obstacle_ids:
        side = res.obstacle_sides[res.obstacle_ids.index(ob.id)]
    p = res.points
    m = (p.s + 1e-9 >= ob.s_start_m) & (p.s - 1e-9 <= ob.s_end_m)
    assert m.any(), "no output sample inside the obstacle interval"
    if side == SIDE_LEFT:
        assert (p.d[m] >= ob.d_left_m + clearance - 2e-3).all()
    else:
        assert side == SIDE_RIGHT
        assert (p.d[m] <= ob.d_right_m - clearance + 2e-3).all()


def actual_curvature(p, i):
    a = math.hypot(p.x[i] - p.x[i - 1], p.y[i] - p.y[i - 1])
    b = math.hypot(p.x[i + 1] - p.x[i], p.y[i + 1] - p.y[i])
    c = math.hypot(p.x[i + 1] - p.x[i - 1], p.y[i + 1] - p.y[i - 1])
    cross = (p.x[i] - p.x[i - 1]) * (p.y[i + 1] - p.y[i]) - (p.y[i] - p.y[i - 1]) * (p.x[i + 1] - p.x[i])
    return 2.0 * cross / (a * b * c)


def switches(sides):
    return sum(1 for i in range(1, len(sides)) if sides[i] != sides[i - 1])


# ============================================================================================ track model
def test_track_terminal_duplicate_encodes_length_and_is_removed():
    raw = circle_points(12, 2.0, 7.5, True)
    m = sqp.TrackModel()
    assert m.build(raw, scaled_from(raw)), m.error
    assert m.ready() and m.terminal_duplicate and m.size() == 12
    assert m.s_origin == pytest.approx(7.5, abs=1e-12)
    assert m.track_length == pytest.approx(2.0 * PI * 2.0, abs=1e-12)
    assert m.normalize_s(7.5 + m.track_length) == pytest.approx(7.5, abs=1e-12)


def test_track_no_duplicate_adds_closing_segment():
    raw = circle_points(8, 2.0, 0.0, False)
    m = sqp.TrackModel()
    assert m.build(raw, scaled_from(raw))
    assert not m.terminal_duplicate
    span = raw.s[-1] - raw.s[0]
    closing = math.hypot(raw.x[-1] - raw.x[0], raw.y[-1] - raw.y[0])
    assert m.track_length == pytest.approx(span + closing, abs=1e-12)


def test_track_seam_sampling_and_forward_unwrap_are_continuous():
    raw = circle_points(24, 3.0, 5.0, True)
    m = sqp.TrackModel()
    assert m.build(raw, scaled_from(raw))
    eps = 1e-5
    b = m.sample(m.s_origin + m.track_length - eps)
    a = m.sample(m.s_origin + eps)
    assert b.ok[0] and a.ok[0]
    for k in ("x", "y", "tx", "ty"):
        assert getattr(b, k)[0] == pytest.approx(getattr(a, k)[0], abs=3e-5)
    e = m.s_origin + m.track_length - 0.2
    tgt = m.s_origin + 0.3
    assert m.forward_distance(e, tgt) == pytest.approx(0.5, abs=1e-12)
    assert m.unwrap_forward(e, tgt) == pytest.approx(e + 0.5, abs=1e-12)


def test_track_cartesian_uses_left_positive_normal_and_scaled_profile():
    raw = circle_points(16, 3.0, 0.0, True)
    scaled = scaled_from(raw)
    m = sqp.TrackModel()
    assert m.build(raw, scaled)
    r = m.sample(0.0)
    assert r.ok[0]
    assert (r.x[0], r.y[0]) == pytest.approx((3.0, 0.0), abs=1e-12)
    assert (r.tx[0], r.ty[0], r.nx[0], r.ny[0]) == pytest.approx((0.0, 1.0, -1.0, 0.0), abs=1e-12)
    assert r.vx[0] == scaled.vx[0] and r.ax[0] == scaled.ax[0]
    ok, x, y = m.frenet_to_cartesian(0.0, 0.4)
    assert ok[0] and x[0] == pytest.approx(2.6, abs=1e-12) and y[0] == pytest.approx(0.0, abs=1e-12)


def test_track_scalars_are_linearly_interpolated():
    raw = circle_points(8, 2.0, 0.0, True)
    scaled = scaled_from(raw)
    raw.d_left[0] = scaled.d_left[0] = 1.0
    raw.d_left[1] = scaled.d_left[1] = 3.0
    scaled.vx[0], scaled.vx[1] = 2.0, 6.0
    m = sqp.TrackModel()
    assert m.build(raw, scaled)
    r = m.sample(0.5 * (raw.s[0] + raw.s[1]))
    assert r.d_left[0] == pytest.approx(2.0, abs=1e-12) and r.vx[0] == pytest.approx(4.0, abs=1e-12)


def test_track_rejects_geometry_mismatch_but_accepts_scaled_velocity_change():
    raw = circle_points(12, 2.0, 0.0, True)
    scaled = scaled_from(raw)
    first = sqp.TrackModel()
    assert first.build(raw, scaled)
    repeat = sqp.TrackModel()
    assert repeat.build(raw, scaled)
    assert (repeat.raw_fingerprint, repeat.scaled_fingerprint, repeat.fingerprint, repeat.geometry_fingerprint) == \
        (first.raw_fingerprint, first.scaled_fingerprint, first.fingerprint, first.geometry_fingerprint)
    scaled.vx[3] += 0.25
    speed = sqp.TrackModel()
    assert speed.build(raw, scaled)
    assert speed.raw_fingerprint == first.raw_fingerprint and speed.scaled_fingerprint != first.scaled_fingerprint
    assert speed.fingerprint != first.fingerprint and speed.geometry_fingerprint == first.geometry_fingerprint
    raw2 = circle_points(12, 2.0, 0.0, True)
    raw2.vx[3] += 0.25
    m2 = sqp.TrackModel()
    assert m2.build(raw2, scaled_from(raw2)) and m2.geometry_fingerprint == first.geometry_fingerprint
    raw3 = circle_points(12, 2.0, 0.0, True)
    raw3.d_left[3] += 0.01
    m3 = sqp.TrackModel()
    assert m3.build(raw3, scaled_from(raw3)) and m3.geometry_fingerprint != first.geometry_fingerprint
    scaled.x[3] += 0.01
    bad = sqp.TrackModel()
    assert not bad.build(raw, scaled)
    assert "x_m" in bad.error and not bad.ready()


def test_track_failed_rebuild_clears_previous_state():
    raw = circle_points(8, 2.0, 0.0, True)
    scaled = scaled_from(raw)
    m = sqp.TrackModel()
    assert m.build(raw, scaled)
    short = sqp.TrackPoints(*[f[:-1].copy() for f in scaled.fields()])
    assert not m.build(raw, short)
    assert not m.ready() and m.fingerprint == 0 and m.geometry_fingerprint == 0


def test_track_on_race_raceline():
    w = read_wpnt_csv("allright_global_trajectory.csv")
    tp = sqp.TrackPoints.from_wpnts(w)
    m = sqp.TrackModel()
    assert m.build(tp, tp)
    assert not m.terminal_duplicate and m.size() == len(w)
    assert m.track_length == pytest.approx(w.s_m[-1] + math.hypot(w.x_m[-1] - w.x_m[0], w.y_m[-1] - w.y_m[0]))
    r = m.sample(w.s_m)                       # the Hermite loop passes through every waypoint
    assert r.ok.all()
    assert np.abs(r.x - w.x_m).max() < 1e-12 and np.abs(r.y - w.y_m).max() < 1e-12
    assert np.abs(r.vx - w.vx_mps).max() < 1e-12


# ============================================================================================ committed-path exit
class ExitReplay:
    """test_committed_path_exit.cpp ExitReplay"""

    def __init__(self):
        self.valid, self.observed, self.pending, self.elapsed, self.cleared = True, True, False, 0.0, False

    def step(self, in_sa, delay, dt=0.05):
        if self.pending:
            self.elapsed += dt
        a = sqp.decide_committed_path_exit(self.valid, self.observed, in_sa, self.pending, self.elapsed, delay)
        if a == sqp.EXIT_MARK:
            self.observed, self.pending, self.elapsed = True, False, 0.0
        elif a == sqp.EXIT_START:
            self.pending, self.elapsed = True, 0.0
        elif a == sqp.EXIT_CLEAR:
            self.cleared, self.valid, self.observed, self.pending, self.elapsed = True, False, False, False, 0.0


def test_exit_single_cycle_keeps_path():
    r = ExitReplay()
    for f in (True, False, True):
        r.step(f, 0.20)
    assert not r.cleared and r.valid and not r.pending


def test_exit_three_cycles_keep_path():
    r = ExitReplay()
    r.step(True, 0.20)
    for _ in range(3):
        r.step(False, 0.20)
        assert not r.cleared
    r.step(True, 0.20)
    assert not r.cleared and r.valid


def test_exit_sustained_clears_path():
    r = ExitReplay()
    r.step(True, 0.20)
    for _ in range(5):
        if r.cleared:
            break
        r.step(False, 0.20)
    assert r.cleared and not r.valid


def test_exit_reentry_restarts_delay():
    r = ExitReplay()
    for f in (True, False, False):
        r.step(f, 0.20)
    assert not r.cleared
    r.step(True, 0.20)
    assert not r.pending
    for _ in range(3):
        r.step(False, 0.20)
    assert not r.cleared and r.valid


def test_exit_zero_delay_clears_first_cycle():
    r = ExitReplay()
    r.step(True, 0.0)
    r.step(False, 0.0)
    assert r.cleared and not r.valid


def test_exit_misc_decisions():
    assert sqp.decide_committed_path_exit(False, True, False, False, 0.0, 0.2) == sqp.EXIT_NONE
    assert sqp.decide_committed_path_exit(True, False, False, False, 0.0, 0.2) == sqp.EXIT_NONE
    assert sqp.decide_committed_path_exit(True, True, True, True, 10.0, 0.2) == sqp.EXIT_MARK
    assert sqp.decide_committed_path_exit(True, True, False, True, math.nan, 0.2) == sqp.EXIT_WAIT


# ============================================================================================ core (C++ fixtures)
def test_core_common_side_around_multiple_obstacles():
    cfg = make_config()
    obs = [obstacle(11, 4.0, 4.7, -0.10, 0.20), obstacle(12, 7.0, 7.6, -0.05, 0.25, True)]
    r = planner(cfg).plan(circle_track(), ego(), obs)
    expect_continuous(r, cfg.output_resolution_m)
    expect_clearance(r, obs[0])
    expect_clearance(r, obs[1])
    assert r.failure_reason == sqp.F_NONE and r.failure_stage == "accepted"
    assert r.max_constraint_violation_m <= cfg.curvature_tolerance_radpm + 1e-6


def pinched(radius, spans):
    def b(s):
        for lo, hi, val in spans:
            if lo <= s <= hi:
                return val
        return (2.0, 2.0)
    return circle_track(radius, b)


def test_core_mixed_sides_ten_metres_apart():
    track = pinched(20.0, [(3.5, 5.2, (2.0, 0.45)), (13.5, 15.2, (0.45, 2.0))])
    cfg = make_config(lookahead_m=20.0, optimization_points=40, solver_time_limit_s=0.20)
    obs = [obstacle(101, 4.0, 4.7, -0.10, 0.10), obstacle(102, 14.0, 14.7, -0.10, 0.10)]
    r = planner(cfg).plan(track, ego(), obs)
    assert r.success, r.message
    assert r.obstacle_ids == [101, 102] and r.obstacle_sides == [SIDE_LEFT, SIDE_RIGHT]
    assert r.side == SIDE_LEFT and r.feasible_assignment_count >= 1 and r.solver_candidate_count >= 1
    assert r.velocity_scale == cfg.inside_line_velocity_scale
    for o in obs:
        expect_clearance(r, o)
    expect_continuous(r, cfg.output_resolution_m)


def test_core_three_obstacle_mixed_sequence():
    track = pinched(30.0, [(3.5, 5.2, (2.0, 0.45)), (23.5, 25.2, (2.0, 0.45)), (13.5, 15.2, (0.45, 2.0))])
    cfg = make_config(lookahead_m=30.0, optimization_points=50, solver_time_limit_s=0.30)
    obs = [obstacle(201, 4.0, 4.7, -0.1, 0.1), obstacle(202, 14.0, 14.7, -0.1, 0.1),
           obstacle(203, 24.0, 24.7, -0.1, 0.1)]
    r = planner(cfg).plan(track, ego(), obs)
    assert r.success, r.message
    assert r.obstacle_sides == [SIDE_LEFT, SIDE_RIGHT, SIDE_LEFT] and switches(r.obstacle_sides) == 2
    for o in obs:
        expect_clearance(r, o)


def test_core_reuses_previous_side_for_added_and_replacement_obstacles():
    track = pinched(20.0, [(3.5, 5.2, (2.0, 0.45))])
    p = planner(make_config(lookahead_m=20.0, optimization_points=40, solver_time_limit_s=0.30))
    first, added, repl = obstacle(211, 4.0, 4.7, -0.1, 0.1), obstacle(212, 14.0, 14.7, -0.1, 0.1), \
        obstacle(213, 14.0, 14.7, -0.1, 0.1)
    a = p.plan(track, ego(), [first])
    assert a.success and a.obstacle_sides == [SIDE_LEFT]
    b = p.plan(track, ego(), [added, first])
    assert b.success and b.obstacle_sides == [SIDE_LEFT, SIDE_LEFT] and b.used_warm_start
    assert b.solver_candidate_count == 1
    c = p.plan(track, ego(), [repl])
    assert c.success and c.obstacle_sides == [SIDE_LEFT] and c.used_warm_start and c.solver_candidate_count == 1


def test_core_ignores_warm_assignment_when_geometry_changes():
    mixed = pinched(20.0, [(3.5, 5.2, (2.0, 0.45)), (13.5, 15.2, (0.45, 2.0))])
    p = planner(make_config(lookahead_m=20.0, optimization_points=40, solver_time_limit_s=0.30))
    obs = [obstacle(211, 4.0, 4.7, -0.1, 0.1), obstacle(212, 14.0, 14.7, -0.1, 0.1)]
    a = p.plan(mixed, ego(), obs)
    assert a.success and switches(a.obstacle_sides) == 1
    b = p.plan(circle_track(20.0), ego(), obs)
    assert b.success and switches(b.obstacle_sides) == 0 and not b.used_warm_start


@pytest.mark.parametrize("jerk", [0.0, 200.0])
def test_core_objective_is_the_c_formula(jerk):
    target = obstacle(221, 4.0, 5.0, -0.1, 0.1)
    cfg = make_config(objective_jerk_weight=jerk, solver_time_limit_s=0.20)
    cfg.output_resolution_m = (target.s_end_m + cfg.return_distance_m) / (cfg.optimization_points - 1)
    r = planner(cfg).plan(circle_track(), ego(), [target])
    assert r.success, r.message
    d = r.points.d
    assert len(d) == cfg.optimization_points
    sec = d[2:] - 2 * d[1:-1] + d[:-2]
    third = d[3:] - 3 * d[2:-1] + 3 * d[1:-2] - d[:-3]
    expected = cfg.objective_offset_weight * (d * d).sum() + cfg.objective_smoothness_weight * (sec * sec).sum() + \
        jerk * (third * third).sum() + cfg.objective_start_slope_weight * (d[1] - d[0]) ** 2
    assert r.objective == pytest.approx(expected, abs=1e-6)
    if jerk > 0:
        assert (third * third).sum() > 0.0


def test_core_rejects_unsafe_short_mixed_side_transition():
    track = pinched(12.0, [(3.4, 5.05, (2.0, 0.45)), (5.15, 6.8, (0.45, 2.0))])
    cfg = make_config(min_turning_radius_m=0.8, optimization_points=40, solver_time_limit_s=0.20)
    r = planner(cfg).plan(track, ego(), [obstacle(301, 4.0, 4.8, -0.1, 0.1), obstacle(302, 5.3, 6.1, -0.1, 0.1)])
    assert not r.success and len(r.points) == 0
    assert r.failure_reason in (sqp.F_SOLVER, sqp.F_POST_VALIDATION, sqp.F_NO_FEASIBLE_SIDE)


def test_core_preserves_existing_direction_when_opposite_obstacle_appears():
    track = pinched(20.0, [(3.5, 5.2, (2.0, 0.45)), (13.5, 15.2, (0.45, 2.0))])
    p = planner(make_config(lookahead_m=20.0, optimization_points=40, solver_time_limit_s=0.20))
    first, second = obstacle(401, 4.0, 4.7, -0.1, 0.1), obstacle(402, 14.0, 14.7, -0.1, 0.1)
    a = p.plan(track, ego(), [first])
    assert a.success and a.obstacle_sides == [SIDE_LEFT]
    b = p.plan(track, ego(), [second, first])
    assert b.success and b.obstacle_sides == [SIDE_LEFT, SIDE_RIGHT] and not b.used_warm_start
    assert b.solver_candidate_count == 1
    c = p.plan(track, ego(), [first, second])
    assert c.success and c.used_warm_start and c.obstacle_sides == b.obstacle_sides


def test_core_handles_four_obstacles_and_rejects_five():
    p = planner(make_config(lookahead_m=30.0, optimization_points=45, solver_time_limit_s=0.30))
    four = [obstacle(501 + k, 4.0 + 5 * k, 4.5 + 5 * k, -0.1, 0.1) for k in range(4)]
    r = p.plan(circle_track(30.0), ego(), four)
    assert r.success, r.message
    assert len(r.obstacle_sides) == 4
    five = p.plan(circle_track(30.0), ego(), four + [obstacle(505, 24.0, 24.5, -0.1, 0.1)])
    assert not five.success and five.failure_reason == sqp.F_INVALID_INPUT and five.failure_stage == "obstacle_count"


def test_core_scales_return_distance_like_legacy_spliner():
    cfg = make_config(return_distance_m=3.0, speed_scale_lower=1.0, speed_scale_upper=2.0)
    target = obstacle(13, 4.0, 5.0, -0.1, 0.1)
    stopped = planner(cfg).plan(circle_track(), ego(vs=0.0), [target])
    fast = planner(cfg).plan(circle_track(), ego(vs=7.0), [target])
    assert stopped.success and fast.success
    assert stopped.points.s[-1] == pytest.approx(8.0, abs=1e-9) and fast.points.s[-1] == pytest.approx(11.0, abs=1e-9)
    assert abs(stopped.points.d[-1]) <= cfg.equality_tolerance_m and abs(fast.points.d[-1]) <= cfg.equality_tolerance_m


def test_core_tight_circular_launch_fixture():
    cfg = make_config(return_distance_m=4.0, min_turning_radius_m=0.8, solver_time_limit_s=0.1)
    obs = [obstacle(10, 4.25, 4.75, -0.18, 0.18), obstacle(11, 6.75, 7.25, -0.13, 0.23)]
    r = planner(cfg).plan(circle_track(24.0 / (2 * PI)), ego(1.0, 0.0, 2.0), obs)
    expect_continuous(r, cfg.output_resolution_m)
    for o in obs:
        expect_clearance(r, o)


def test_core_reports_infeasible_when_neither_side_has_room():
    r = planner(make_config()).plan(circle_track(10.0, lambda s: (0.55, 0.55)), ego(vs=2.0),
                                    [obstacle(21, 4.0, 5.0, -0.1, 0.1)])
    assert not r.success and len(r.points) == 0
    assert r.failure_reason == sqp.F_NO_FEASIBLE_SIDE and r.failure_stage == "side_corridor"
    assert r.required_lateral_shift_m > 0.0 and r.curvature_limit_radpm > 0.0


def test_core_retries_opposite_side_when_preferred_is_locally_blocked():
    track = circle_track(10.0, lambda s: (0.45 if 3.2 <= s <= 4.4 else 2.0, 1.5))
    target = obstacle(31, 4.0, 6.0, -0.1, 0.1)
    r = planner(make_config()).plan(track, ego(), [target])
    assert r.success, r.message
    assert r.side == SIDE_RIGHT and r.opposite_side_retry
    expect_clearance(r, target)


def test_core_constrains_an_obstacle_between_coarse_knots():
    cfg = make_config(optimization_points=10, output_resolution_m=0.05)
    target = obstacle(41, 4.31, 4.39, -0.08, 0.08)
    dsk = (target.s_end_m + cfg.return_distance_m) / (cfg.optimization_points - 1)
    assert not any(target.s_start_m <= dsk * i <= target.s_end_m for i in range(cfg.optimization_points))
    r = planner(cfg).plan(circle_track(), ego(vs=2.5), [target])
    assert r.success, r.message
    expect_clearance(r, target)


def test_core_fixed_start_knot_is_not_constrained_by_a_future_obstacle():
    cfg = make_config(optimization_points=15, output_resolution_m=0.05)
    target = obstacle(42, 0.50, 0.70, -0.40, -0.29)
    r = planner(cfg).plan(circle_track(10.0, lambda s: (2.0, 0.25)), ego(vs=2.5), [target])
    assert r.success, r.message
    assert abs(r.points.d[0]) <= cfg.equality_tolerance_m
    expect_clearance(r, target)


def test_core_unwrapped_monotonic_output_across_the_seam():
    track = circle_track()
    L = track.track_length
    target = obstacle(51, L - 0.8, L + 0.2, -0.1, 0.1)
    cfg = make_config()
    r = planner(cfg).plan(track, ego(s=L - 5.0), [target])
    expect_continuous(r, cfg.output_resolution_m)
    assert r.points.s[0] == pytest.approx(L - 5.0, abs=1e-9) and r.points.s[-1] > L
    expect_clearance(r, target)


def test_core_outside_and_inside_velocities_from_the_scaled_profile():
    track = circle_track(10.0, lambda s: (2.0, 2.0), 5.0, -0.4)
    cfg = make_config()
    out = planner(cfg).plan(track, ego(), [obstacle(61, 4.0, 5.0, 0.20, 0.40)])
    assert out.success and out.outside_side == SIDE_RIGHT and out.side == SIDE_RIGHT
    assert np.allclose(out.points.vx, 5.0, atol=1e-9) and np.allclose(out.points.ax, -0.4, atol=1e-9)
    ins = planner(cfg).plan(track, ego(), [obstacle(62, 4.0, 5.0, -0.40, -0.20)])
    assert ins.success and ins.outside_side == SIDE_RIGHT and ins.side == SIDE_LEFT
    assert np.allclose(ins.points.vx, 5.0 * cfg.inside_line_velocity_scale, atol=1e-9)


def test_core_final_cartesian_path_respects_turning_radius():
    cfg = make_config()
    r = planner(cfg).plan(circle_track(), ego(), [obstacle(71, 4.0, 5.0, -0.1, 0.1)])
    assert r.success
    lim = 1.0 / cfg.min_turning_radius_m + cfg.curvature_tolerance_radpm + 1e-9
    for i in range(1, len(r.points) - 1):
        k = actual_curvature(r.points, i)
        assert math.isfinite(k) and abs(k) <= lim and abs(r.points.kappa[i]) <= lim
        assert r.points.kappa[i] == pytest.approx(k, abs=1e-9)


def test_core_moving_start_tracks_frenet_slope_and_stopped_start_is_not_flat():
    cfg = make_config(output_resolution_m=0.01)
    r = planner(cfg).plan(circle_track(), ego(vs=2.0, vd=0.4), [obstacle(722, 4.0, 4.6, -0.05, 0.05)])
    assert r.success
    assert (r.points.d[1] - r.points.d[0]) / (r.points.s[1] - r.points.s[0]) == pytest.approx(0.2, abs=0.05)
    cfg2 = make_config(output_resolution_m=0.02)
    r2 = planner(cfg2).plan(circle_track(), ego(vs=0.0), [obstacle(721, 3.0, 3.6, -0.05, 0.05)])
    assert r2.success and abs(r2.points.d[0]) <= cfg2.equality_tolerance_m
    assert abs(r2.points.d[1] - r2.points.d[0]) > 1e-8


def test_core_rejects_too_late_avoidance_and_reports_fixed_start_conflict():
    cfg = make_config(min_turning_radius_m=0.8)
    late = planner(cfg).plan(circle_track(), ego(vs=2.0), [obstacle(73, 0.2, 0.6, -0.05, 0.05)])
    assert not late.success and len(late.points) == 0 and late.failure_reason != sqp.F_NONE
    assert late.failure_stage != "uninitialized" and late.obstacle_lead_m > 0 and late.required_lateral_shift_m > 0
    assert late.curvature_limit_radpm == pytest.approx(1.25, abs=1e-9)
    at = planner(cfg).plan(circle_track(), ego(vs=2.0), [obstacle(74, 0.0, 0.5, -0.05, 0.05)])
    assert not at.success and at.failure_reason == sqp.F_NO_FEASIBLE_SIDE
    assert at.failure_stage == "fixed_start_obstacle_conflict" and at.obstacle_lead_m == 0.0
    assert at.max_constraint_violation_m > 0.0


def test_core_fixed_start_point_may_be_outside_the_corridor():
    cfg = make_config(output_resolution_m=0.05, min_turning_radius_m=0.2)
    r = planner(cfg).plan(circle_track(), ego(d=1.81, vs=2.0, vd=-0.5), [obstacle(75, 4.0, 5.0, -0.1, 0.1)])
    assert r.success, r.message
    assert r.points.d[0] == pytest.approx(1.81, abs=cfg.equality_tolerance_m)


def test_core_warm_start_reuse_and_survival_of_a_failure():
    p = planner(make_config())
    obs = [obstacle(81, 4.0, 5.0, -0.1, 0.1)]
    a = p.plan(circle_track(), ego(), obs)
    assert a.success and not a.used_warm_start
    b = p.plan(circle_track(), ego(), obs)
    assert b.success and b.used_warm_start and b.side == a.side
    fail = p.plan(circle_track(), ego(), [obstacle(83, 0.2, 0.6, -0.05, 0.05)])
    assert not fail.success
    c = p.plan(circle_track(), ego(), obs)
    assert c.success and c.used_warm_start and c.side == a.side


def test_core_no_relevant_obstacle_and_enclosing_obstacle():
    r = planner(make_config()).plan(circle_track(), ego(), [])
    assert not r.success and r.failure_reason == sqp.F_NO_RELEVANT and r.failure_stage == "obstacle_filter"
    enc = obstacle(91, 4.8, 5.2, -1.0, -0.8)
    r2 = planner(make_config()).plan(circle_track(10.0, lambda s: (3.0, 3.0)), ego(s=5.0, vs=2.0), [enc])
    assert r2.success, r2.message
    expect_clearance(r2, enc)


def test_core_rejoin_only():
    cfg = make_config(optimization_points=9)
    r = planner(cfg).plan(circle_track(), ego(s=5.0, d=0.8, vs=0.0), [])
    assert r.success and r.rejoin_only and r.side == SIDE_NONE and r.obstacle_ids == []
    assert r.points.d[0] == pytest.approx(0.8, abs=1e-3) and r.points.d[-1] == pytest.approx(0.0, abs=1e-3)
    assert r.points.s[-1] - r.points.s[0] == pytest.approx(3.0, abs=0.05)
    near = planner(cfg).plan(circle_track(), ego(s=5.0, d=0.2, vs=0.0), [])
    assert not near.success and not near.rejoin_only and near.failure_reason == sqp.F_NO_RELEVANT
    cfg_n = make_config(optimization_points=9, vehicle_half_width_m=0.15, track_safety_margin_m=0.05)
    narrow = planner(cfg_n).plan(circle_track(10.0, lambda s: (0.35, 0.35)), ego(s=5.0, d=1.2, vs=0.0), [])
    assert not narrow.success and len(narrow.points) == 0


def test_core_rejoin_does_not_clobber_the_avoidance_warm_start():
    p = planner(make_config(optimization_points=9))
    blocker = obstacle(3, 8.0, 8.6, -0.3, 0.3)
    a = p.plan(circle_track(), ego(s=5.0, vs=0.0), [blocker])
    assert a.success
    rj = p.plan(circle_track(), ego(s=5.0, d=0.9, vs=0.0), [])
    assert rj.success and rj.rejoin_only
    again = p.plan(circle_track(), ego(s=5.0, vs=0.0), [blocker])
    assert again.success and again.used_warm_start and again.obstacle_sides == a.obstacle_sides


# ============================================================================================ race geometry
@pytest.fixture(scope="module")
def race():
    w = read_wpnt_csv("allright_global_trajectory.csv")
    tp = sqp.TrackPoints.from_wpnts(w)
    t = sqp.TrackModel()
    assert t.build(tp, tp)
    return w, t


def box(id_, s, d, half=0.1):
    return sqp.CoreObstacle(id_, s - half, s, s + half, d - half, d, d + half, False)


def race_core(**kw):
    node = sqp.SqpAvoidance(overrides=kw or None)
    return node, node.core, node.config


def check_race_path(res, track, cfg, ego_state, boxes):
    """the original's contract on a published path: start = ego d, end = 0, corridor, clearance, curvature"""
    p = res.points
    assert p.d[0] == pytest.approx(ego_state.d_m, abs=cfg.equality_tolerance_m)
    assert abs(p.d[-1]) <= cfg.equality_tolerance_m
    assert p.s[0] == pytest.approx(ego_state.s_m, abs=1e-9)
    r = track.sample(p.s)
    tm = cfg.vehicle_half_width_m + cfg.track_safety_margin_m
    inner = slice(1, None)                    # the fixed start is exempt from the corridor (C++ contract)
    assert (p.d[inner] >= -r.d_right[inner] + tm - cfg.post_validation_bound_tolerance_m).all()
    assert (p.d[inner] <= r.d_left[inner] - tm + cfg.post_validation_bound_tolerance_m).all()
    lim = 1.0 / cfg.min_turning_radius_m + cfg.curvature_tolerance_radpm + 1e-9
    assert np.isfinite(p.kappa).all() and (np.abs(p.kappa) <= lim).all()
    for b in boxes:
        expect_clearance(res, b, cfg.vehicle_half_width_m + cfg.obstacle_safety_margin_m)


def test_race_config_is_the_yaml_with_launch_overrides():
    node, core, cfg = race_core()
    assert cfg.optimization_points == 15 and cfg.lookahead_m == 9.0 and cfg.return_distance_m == 4.0
    assert (cfg.objective_offset_weight, cfg.objective_smoothness_weight, cfg.objective_jerk_weight,
            cfg.objective_start_slope_weight) == (7.0, 400.0, 200.0, 1800.0)
    assert cfg.vehicle_half_width_m == 0.15 and cfg.track_safety_margin_m == 0.08
    assert cfg.obstacle_safety_margin_m == 0.15 and cfg.min_turning_radius_m == 0.2
    assert (cfg.solver_ftol_abs, cfg.solver_xtol_abs, cfg.solver_max_evaluations, cfg.solver_time_limit_s) == \
        (0.3, 0.002, 200, 0.06)
    assert node.rate_hz == 20.0 and node.commit_static and node.enable_static and not node.enable_dynamic
    assert node.clear_delay == 0.5 and node.assoc_distance == 0.8


@pytest.mark.parametrize("d_box, side", [(0.25, SIDE_RIGHT), (-0.25, SIDE_LEFT)])
def test_race_pass_left_or_right_of_a_box(race, d_box, side):
    w, track = race
    node, core, cfg = race_core()
    e = sqp.EgoState(20.0, 0.0, 5.0, 0.0)
    b = box(7, 23.5, d_box)
    r = core.plan(track, e, [b])
    assert r.success, r.message
    assert r.obstacle_sides == [side] and r.side == side
    check_race_path(r, track, cfg, e, [b])
    assert r.points.s[-1] == pytest.approx(e.s_m + (b.s_end_m - e.s_m) + cfg.return_distance_m * min(
        cfg.speed_scale_upper, 1.0 + e.vs_mps / track.max_raw_speed), abs=1e-9)


def test_race_too_sharp_avoidance_is_rejected_like_the_original(race):
    """s 5 -> box at 8.5 m, d +0.25: the original's only feasible candidate (right) ends on ftol after 9 evaluations
    with a PCHIP path that bends at 6.9 1/m between the dense constraint points; post-validation (0.05 m) rejects it"""
    w, track = race
    node, core, cfg = race_core()
    r = core.plan(track, sqp.EgoState(5.0, 0.0, 5.0, 0.0), [box(7, 8.5, 0.25)])
    assert not r.success and r.failure_stage == "post_validation" and r.obstacle_sides == [SIDE_RIGHT]
    assert r.solver_candidate_count == 1 and r.nlopt_evaluations == 9 and r.nlopt_result == sqp.NLOPT_FTOL_REACHED
    assert r.max_abs_curvature_radpm > 1.0 / cfg.min_turning_radius_m
    assert len(r.points) == 0


def test_race_two_and_four_boxes_satisfy_every_constraint(race):
    w, track = race
    for boxes in ([box(1, 23.0, -0.05), box(2, 24.6, 0.12)],
                  [box(1, 13.6, 0.15), box(2, 15.0, 0.10), box(3, 16.3, 0.20), box(4, 17.7, 0.05)]):
        node, core, cfg = race_core(solver_time_limit_s=10.0)
        e = sqp.EgoState(boxes[0].s_center_m - 3.0, 0.02, 4.0, 0.0)
        r = core.plan(track, e, boxes)
        assert r.success, r.message
        check_race_path(r, track, cfg, e, boxes)


def test_race_seed_is_feasible_for_the_solver(race):
    """the projected seed handed to SLSQP satisfies the equality and obstacle constraints (C++: project_obstacles)"""
    w, track = race
    node, core, cfg = race_core()
    seen = {}
    orig = sqp.nlopt_slsqp

    def spy(problem, x0, lb, ub, *a):
        seen["x0"], seen["p"], seen["lb"], seen["ub"] = x0.copy(), problem, lb.copy(), ub.copy()
        return orig(problem, x0, lb, ub, *a)

    sqp.nlopt_slsqp = spy
    try:
        r = core.plan(track, sqp.EgoState(5.0, 0.0, 5.0, 0.0), [box(7, 8.5, 0.0)])
    finally:
        sqp.nlopt_slsqp = orig
    assert r.success
    f, g, c, A = seen["p"].evaluate(seen["x0"], True)
    assert np.abs(c[:3]).max() <= cfg.equality_tolerance_m
    assert c[3:3 + seen["p"].no].max() <= cfg.bound_tolerance_m
    assert ((seen["x0"] >= seen["lb"]) & (seen["x0"] <= seen["ub"])).all()


def test_race_jacobians_match_central_differences(race):
    """analytic objective/equality/obstacle gradients and the FD curvature/dense Jacobians against an independent
    central difference of the constraint values"""
    w, track = race
    node, core, cfg = race_core()
    seen = {}
    orig = sqp.nlopt_slsqp

    def spy(problem, x0, *a):
        seen.setdefault("p", (problem, x0.copy()))
        return orig(problem, x0, *a)

    sqp.nlopt_slsqp = spy
    try:
        core.plan(track, sqp.EgoState(5.0, 0.0, 5.0, 0.0), [box(7, 8.5, 0.0)])
    finally:
        sqp.nlopt_slsqp = orig
    p, x0 = seen["p"]
    rng = np.random.default_rng(1)
    x = x0 + rng.normal(0.0, 0.02, x0.shape)
    with np.errstate(all="ignore"):
        f, g, c, A = p.evaluate(x, True)
        h = 1e-6
        for j in range(x.shape[0]):
            e = np.zeros_like(x)
            e[j] = h
            fp, _, cp, _ = p.evaluate(x + e, False)
            fm, _, cm, _ = p.evaluate(x - e, False)
            assert g[j] == pytest.approx((fp - fm) / (2 * h), rel=1e-5, abs=1e-4)
            num = (cp - cm) / (2 * h)
            assert np.abs(num - A[:, j]).max() < 1e-3 * (1.0 + np.abs(num).max())


# regression: outputs of the ORIGINAL C++ core (sqp_planner_core.cpp + track_model.cpp, NLopt 2.7.1, g++ -O2 x86) on the
# raceline with the race parameters and an unlimited time budget. d10 = output d at every 10th output point. The port
# reproduces these (same outcome, side sequence, NLopt evaluation count and path); on other scenarios the two can drift
# apart at the 1e-6..1e-2 m level because Fortran and C SLSQP round differently - the same size of drift as compiling
# the original C++ with FMA contraction (as aarch64 GCC does on the car).
GOLDEN = [
    {'ego': (7.641, -0.007, 5.839), 'obs': [(10.382, 0.232)], 'success': True, 'stage': 'accepted', 'sides': [2], 'evals': 17, 'd10': [-0.007, -0.0487142, -0.1618584, -0.1617626, -0.1516621, -0.0454135, 0.0278836, -0.0134921, -0.0092073], 's_end': 16.482},  # noqa: E501
    {'ego': (38.65, 0.031, 3.064), 'obs': [(41.247, 0.336)], 'success': True, 'stage': 'accepted', 'sides': [2], 'evals': 10, 'd10': [0.031, 0.0011561, -0.0498397, -0.0699774, -0.0516733, -0.030563, -0.0199137, -0.0064947, 0.0], 's_end': 46.692663079},  # noqa: E501
    {'ego': (27.152, 0.003, 6.516), 'obs': [(30.804, -0.129), (32.537, -0.219)], 'success': True, 'stage': 'accepted', 'sides': [1, 1], 'evals': 21, 'd10': [0.003, 0.0468035, 0.1500042, 0.2518221, 0.2917911, 0.2845666, 0.2325128, 0.1854758, 0.1240795, 0.0666365, 0.0198822, 0.0], 's_end': 38.637},  # noqa: E501
    {'ego': (22.452, 0.033, 4.585), 'obs': [(24.478, -0.108), (26.112, 0.076)], 'success': True, 'stage': 'accepted', 'sides': [1, 1], 'evals': 34, 'd10': [0.033, 0.1166026, 0.3081747, 0.4471438, 0.4915925, 0.4483202, 0.3343263, 0.2026798, 0.0830748, 0.0014692], 's_end': 32.212},  # noqa: E501
    {'ego': (31.224, 0.024, 5.291), 'obs': [(33.968, -0.004), (35.932, 0.141), (38.154, -0.067)], 'success': True, 'stage': 'accepted', 'sides': [1, 1, 1], 'evals': 25, 'd10': [0.024, 0.0963355, 0.2747496, 0.4586685, 0.5425383, 0.545774, 0.4731592, 0.3628511, 0.2376042, 0.1422095, 0.0722374, 0.0264087, 0.0009398, 0.0], 's_end': 44.254},  # noqa: E501
    {'ego': (8.814, 0.054, 6.467), 'obs': [(12.354, -0.23), (14.829, 0.304), (15.648, 0.041), (17.5, -0.067)], 'success': False, 'stage': 'post_validation', 'sides': [1, 1, 1, 2], 'evals': 115, 'd10': [], 's_end': None},  # noqa: E501
    {'ego': (0.894, -0.046, 3.691), 'obs': [(4.732, -0.258)], 'success': True, 'stage': 'accepted', 'sides': [1], 'evals': 11, 'd10': [-0.046, -0.0206413, 0.0595872, 0.1261499, 0.1503466, 0.1336766, 0.0920541, 0.042493, 0.0064971, 0.0], 's_end': 10.453032123},  # noqa: E501
    {'ego': (18.257, 0.027, 4.958), 'obs': [(21.322, -0.151)], 'success': True, 'stage': 'accepted', 'sides': [1], 'evals': 14, 'd10': [0.027, 0.075216, 0.1874569, 0.2521185, 0.2319991, 0.1725472, 0.115794, 0.0579182, 0.0141382, 0.0], 's_end': 27.422},  # noqa: E501
    {'ego': (20.819, -0.041, 4.213), 'obs': [(24.177, -0.052), (26.509, 0.357)], 'success': True, 'stage': 'accepted', 'sides': [2, 2], 'evals': 61, 'd10': [-0.041, -0.0987401, -0.2643834, -0.430136, -0.4750698, -0.42288, -0.3161961, -0.207386, -0.1174003, -0.0530803, -0.0146009, 0.0], 's_end': 32.459286734},  # noqa: E501
    {'ego': (42.429, -0.072, 4.909), 'obs': [(44.479, -0.339), (46.02, -0.212)], 'success': True, 'stage': 'accepted', 'sides': [1, 1], 'evals': 22, 'd10': [-0.072, -0.0377196, 0.0666749, 0.1619797, 0.2061387, 0.1915898, 0.139692, 0.0823463, 0.0287257, 3.1e-06], 's_end': 52.12},  # noqa: E501
    {'ego': (42.138, -0.012, 5.035), 'obs': [(45.709, -0.24), (47.727, -0.387), (50.61, 0.034)], 'success': False, 'stage': 'post_validation', 'sides': [1, 1, 2], 'evals': 45, 'd10': [], 's_end': None},  # noqa: E501
    {'ego': (39.693, -0.054, 5.103), 'obs': [(41.96, 0.147), (43.365, -0.084), (45.729, 0.137), (46.862, 0.301)], 'success': True, 'stage': 'accepted', 'sides': [2, 2, 2, 2], 'evals': 46, 'd10': [-0.054, -0.1058523, -0.2595173, -0.4279231, -0.5159161, -0.5097222, -0.40113, -0.2588501, -0.1130704, -0.0097141, 0.0279693, 0.0246059, 0.0037442, 0.0], 's_end': 52.962},  # noqa: E501
    {'ego': (13.881, 0.066, 6.961), 'obs': [(17.651, 0.272)], 'success': True, 'stage': 'accepted', 'sides': [2], 'evals': 10, 'd10': [0.066, 0.0387101, -0.0367304, -0.1079167, -0.1291438, -0.1154856, -0.0818364, -0.0493406, -0.0238407, -0.0014333], 's_end': 23.751},  # noqa: E501
    {'ego': (9.843, -0.064, 4.397), 'obs': [(12.811, 0.365)], 'success': True, 'stage': 'accepted', 'sides': [1], 'evals': 37, 'd10': [-0.064, 0.1088916, 0.5207237, 0.8000066, 0.742281, 0.5232631, 0.2797969, 0.0941271, 0.0098253, 0.0], 's_end': 18.842096788},  # noqa: E501
]


@pytest.mark.parametrize("g", GOLDEN, ids=lambda g: "s%.1f_n%d" % (g["ego"][0], len(g["obs"])))
def test_race_matches_the_original_cpp_core(race, g):
    w, track = race
    node, core, cfg = race_core(solver_time_limit_s=10.0)
    es, ed, vs = g["ego"]
    obs = [sqp.CoreObstacle(10 + j, sc - 0.1, sc, sc + 0.1, dc - 0.1, dc, dc + 0.1, False)
           for j, (sc, dc) in enumerate(g["obs"])]
    r = core.plan(track, sqp.EgoState(es, ed, vs, 0.0), obs)
    assert (r.success, r.failure_stage, r.obstacle_sides) == (g["success"], g["stage"], g["sides"])
    assert r.nlopt_evaluations == g["evals"]
    if g["success"]:
        assert np.abs(r.points.d[::10] - np.array(g["d10"])).max() < 2e-6
        assert r.points.s[-1] == pytest.approx(g["s_end"], abs=1e-8)


def test_race_virtual_budget_is_deterministic_and_cuts_late_candidates(race):
    w, track = race
    boxes = [box(1, 13.6, 0.15), box(2, 15.0, 0.10), box(3, 16.3, 0.20), box(4, 17.7, 0.05)]
    e = sqp.EgoState(10.6, 0.02, 4.0, 0.0)
    runs = []
    for _ in range(2):
        node, core, cfg = race_core()
        r = core.plan(track, e, boxes)
        runs.append((r.success, r.failure_stage, r.nlopt_evaluations, r.budget_used_s,
                     None if not r.success else r.points.d.copy()))
    assert runs[0][:4] == runs[1][:4]
    if runs[0][0]:
        assert np.array_equal(runs[0][4], runs[1][4])
    # a tiny budget: the first candidate still runs (NLopt: maxtime), the next ones are refused
    node, core, cfg = race_core(solver_time_limit_s=1e-4)
    r = core.plan(track, e, boxes)
    assert r.solver_candidate_count <= 1
    assert r.success or r.failure_stage in ("solver_budget", "post_validation", "solver")


# ============================================================================================ node
@pytest.fixture()
def node_setup(race):
    w, track = race
    node = sqp.SqpAvoidance()
    node.set_global(w)
    node.set_scaled(w.copy())
    node.set_state(state_topic_string("GB_TRACK"))
    return w, node


def static_box(id_, s, d, half=0.1):
    return Obstacle(id=id_, s_start=s - half, s_center=s, s_end=s + half, d_right=d - half, d_center=d,
                    d_left=d + half, size=0.2, is_static=True, is_visible=True)


def arr(t, *obs):
    return ObstacleArray(stamp=t, obstacles=list(obs))


def test_node_waits_for_inputs_and_clears_when_global_path_is_free(node_setup):
    w, node = node_setup
    fresh = sqp.SqpAvoidance()
    out = fresh.update(0.0)
    assert out is not None and len(out.wpnts) == 0               # "Waiting for SQP planner inputs"
    out = node.update(0.0, arr(0.0), FrenetOdom(0.0, 5.0, 0.0, 5.0, 0.0))
    assert out is not None and len(out.wpnts) == 0 and node.last_cycle["message"] == "No relevant obstacles"
    out = node.update(0.05, arr(0.05, static_box(3, 8.5, 0.9)), FrenetOdom(0.05, 5.0, 0.0, 5.0, 0.0))
    assert out is not None and len(out.wpnts) == 0
    assert node.last_cycle["message"] == "Global path clears all relevant obstacles"


def test_node_commits_until_a_new_obstacle(node_setup):
    w, node = node_setup
    t = 0.0
    out = node.update(t, arr(t, static_box(7, 8.5, 0.0)), FrenetOdom(t, 5.0, 0.0, 5.0, 0.0))
    assert out is not None and len(out.wpnts) > 0 and node.last_cycle["path_mode"] == "new_solution"
    assert out.ot_side in ("left", "right") and out.side_switch and out.last_switch_time == t
    first_xy = (out.wpnts.x_m.copy(), out.wpnts.y_m.copy())
    assert out.wpnts.s_m[0] == pytest.approx(5.0) and out.wpnts.d_m[0] == pytest.approx(0.0, abs=1e-4)
    # the car moves on, the tracker jitters the box by 2 cm: the committed path is republished unchanged
    for k in range(1, 6):
        t = 0.05 * k
        out = node.update(t, arr(t, static_box(7, 8.5 + 0.02 * (-1) ** k, 0.01)),
                          FrenetOdom(t, 5.0 + 0.25 * k, 0.01 * k, 5.0, 0.0))
        assert node.last_cycle["path_mode"] == "committed"
        assert np.array_equal(out.wpnts.x_m, first_xy[0]) and np.array_equal(out.wpnts.y_m, first_xy[1])
        assert not out.side_switch and out.stamp == t
    # a second box on the committed route: replan
    side = out.ot_side
    blocker_d = float(np.interp(10.5, node.committed_path.points.s, node.committed_path.points.d))
    t = 0.30
    out = node.update(t, arr(t, static_box(7, 8.5, 0.01), static_box(8, 10.5, blocker_d)),
                      FrenetOdom(t, 6.5, 0.0, 5.0, 0.0))
    assert node.last_cycle["replan_reason"] == "safety_violation"
    assert node.last_cycle["path_mode"] in ("new_solution", "none", "committed_fallback")
    assert side in ("left", "right")


def test_node_obstacle_dropout_and_stale_inputs(node_setup):
    w, node = node_setup
    out = node.update(0.0, arr(0.0, static_box(7, 8.5, 0.0)), FrenetOdom(0.0, 5.0, 0.0, 5.0, 0.0))
    assert len(out.wpnts) > 0
    node.set_state(state_topic_string("STATIC_AVOIDANCE"))
    # the tracker loses the box: in STATIC_AVOIDANCE the committed path stays
    out = node.update(0.05, arr(0.05), FrenetOdom(0.05, 5.25, 0.0, 5.0, 0.0))
    assert len(out.wpnts) > 0 and node.last_cycle["path_mode"] == "committed"
    # Frenet odometry stops (> frenet_timeout_s 0.2 s): nothing is published while a path is committed
    out = node.update(0.40, arr(0.40, static_box(7, 8.5, 0.0)))
    assert out is None and node.last_cycle["replan_reason"] == "input_stale"
    # inputs resume
    out = node.update(0.45, arr(0.45, static_box(7, 8.5, 0.0)), FrenetOdom(0.45, 6.0, 0.0, 5.0, 0.0))
    assert out is not None and len(out.wpnts) > 0 and node.last_cycle["path_mode"] == "committed"


def test_node_exit_debounce_drops_the_commit_after_the_delay(node_setup):
    w, node = node_setup
    box_at = lambda t: arr(t, static_box(7, 8.5, 0.0))       # noqa: E731
    # a slow approach, so the replan after the commit is dropped stays feasible
    odo = lambda t: FrenetOdom(t, 5.0 + 0.1 * t, 0.0, 5.0, 0.0)   # noqa: E731
    node.update(0.0, box_at(0.0), odo(0.0))
    first = node.committed.message.wpnts.x_m.copy()
    node.set_state(state_topic_string("STATIC_AVOIDANCE"))
    node.update(0.05, box_at(0.05), odo(0.05))
    assert node.committed.observed_overtake
    node.set_state(state_topic_string("TRAILING"))           # a TRAILING blip shorter than the delay keeps the commit
    node.update(0.10, box_at(0.10), odo(0.10))
    node.set_state(state_topic_string("STATIC_AVOIDANCE"))
    node.update(0.15, box_at(0.15), odo(0.15))
    assert node.committed.valid and node._exit_since is None and node.last_cycle["path_mode"] == "committed"
    node.set_state(state_topic_string("TRAILING"))           # a sustained exit clears it after clear_delay_s
    t0 = 0.20
    for k in range(20):
        t = t0 + 0.05 * k
        out = node.update(t, box_at(t), odo(t))
        if node.last_cycle["path_mode"] != "committed":
            break
    assert node.clear_delay - 1e-9 <= t - t0 <= node.clear_delay + 0.05 + 1e-9
    assert node.last_cycle["path_mode"] == "new_solution" and node.last_cycle["replan_reason"] == "new_obstacle"
    assert len(out.wpnts) > 0 and not np.array_equal(out.wpnts.x_m, first)
    assert not node.committed.observed_overtake                  # the new commit has not been driven yet


def test_node_path_epoch_mismatch_keeps_the_last_matched_paths(node_setup):
    w, node = node_setup
    out = node.update(0.0, arr(0.0, static_box(7, 8.5, 0.0)), FrenetOdom(0.0, 5.0, 0.0, 5.0, 0.0))
    assert len(out.wpnts) > 0
    node.set_scaled(w.with_(stamp=1.0, vx_mps=w.vx_mps * 0.5))   # scaled stamp != global stamp: not matched
    out = node.update(0.05, arr(0.05, static_box(7, 8.5, 0.0)), FrenetOdom(0.05, 5.25, 0.0, 5.0, 0.0))
    # the Frenet sample of the matched set is the old one; within frenet_timeout it is still fresh
    assert out is not None and node.last_cycle["path_mode"] == "committed"
    assert np.allclose(out.wpnts.vx_mps, node.committed.message.wpnts.vx_mps)
    out = node.update(0.30, arr(0.30, static_box(7, 8.5, 0.0)), FrenetOdom(0.30, 6.0, 0.0, 5.0, 0.0))
    assert out is None                                           # matched Frenet sample is now 0.3 s old
