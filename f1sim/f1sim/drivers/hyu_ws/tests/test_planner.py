"""Tests of the planner_pkg port (`hyu_ws/planner.py`): `test/test_sector_scaling.cpp` ported case by case, the raced
sector files on the 428-point HEAD raceline (boundary blends, seam, lap stages, lap transition), the node's
waypoint-count handling, and lap counting (`lap_tracker.cpp`, `global_trajectory_publisher_node.cpp`)."""
import math

import numpy as np
import pytest

from f1sim.drivers.hyu_ws.common import Odom, load_ros_params, read_wpnt_csv
from f1sim.drivers.hyu_ws.planner import (
    Configuration, GlobalTrajectory, LapInfo, LapSchedule, LapTracker, Sector, SectorTuner,
    blend_lap_boundary_speeds, build_handover_path, configuration_for_lap_profile, effective_sector_scale, lap_profile_index,
    resolve_configuration_for_waypoints, scale_at_index, scales_for_configuration, validate_configuration,
    validate_configuration_for_waypoints, validate_lap_scalings, validate_lap_schedule, wrap_at_reference)

H2H = "sector_tuner_head_to_head.yaml"
TT = "sector_tuner_timetrials.yaml"


def three():
    return Configuration(0.7, [Sector(0, 29, 1.0), Sector(30, 59, 0.4), Sector(60, 89, 0.2)])


# ---------------------------------------------------------------------------------------------------------- test_sector_scaling.cpp
def test_validation_accepts_contiguous_configuration():
    assert validate_configuration_for_waypoints(three(), 90)[0]


def test_validation_rejects_empty_gap_overlap_and_short_sector():
    assert not validate_configuration(Configuration(0.7, []))[0]
    gap = three()
    gap.sectors[1].start = 31
    assert not validate_configuration(gap)[0]
    overlap = three()
    overlap.sectors[1].start = 29
    assert not validate_configuration(overlap)[0]
    assert not validate_configuration(Configuration(0.7, [Sector(0, 18, 1.0)]))[0]


def test_validation_rejects_invalid_limits_scales_and_waypoint_count():
    c = three()
    c.global_limit = 1.61
    assert not validate_configuration(c)[0]
    c = three()
    c.global_limit, c.sectors[0].scaling = 1.6, 1.6
    assert validate_configuration(c)[0]
    c = three()
    c.sectors[0].scaling = float("nan")
    assert not validate_configuration(c)[0]
    ok, why = validate_configuration_for_waypoints(three(), 91)
    assert not ok and "final waypoint index" in why


def test_applies_global_limit_to_single_sector():
    c = Configuration(0.7, [Sector(0, 19, 1.0)])
    assert validate_configuration_for_waypoints(c, 20)[0]
    assert effective_sector_scale(1.0, 0.7) == 0.7
    for i in (0, 10, 19):
        assert scale_at_index(i, 20, c) == 0.7


def test_interpolates_across_interior_boundaries():
    c = three()
    for i, s in ((20, 0.7), (30, 0.55), (40, 0.4), (45, 0.4), (50, 0.4), (60, 0.3), (70, 0.2)):
        assert scale_at_index(i, 90, c) == pytest.approx(s, abs=1e-12)


def test_interpolates_across_circular_boundary():
    c = three()
    for i, s in ((80, 0.2), (0, 0.45), (10, 0.7)):
        assert scale_at_index(i, 90, c) == pytest.approx(s, abs=1e-12)


def test_lap_schedule_selects_requested_absolute_lap_ranges():
    s = LapSchedule(5, [5, 9, 10, 11])
    assert validate_lap_schedule(s)[0]
    for lap, idx in ((0, 0), (1, 0), (4, 0), (5, 1), (8, 1), (9, 2), (10, 3), (11, 4), (100, 4)):
        assert lap_profile_index(lap, s) == idx


def test_lap_schedule_rejects_invalid_count_and_change_laps():
    for s in (LapSchedule(0, []), LapSchedule(3, [5]), LapSchedule(2, [1]), LapSchedule(3, [5, 5]),
              LapSchedule(3, [9, 5])):
        assert not validate_lap_schedule(s)[0]


def test_lap_schedule_holds_the_last_configured_sector_scale():
    s = LapSchedule(5, [5, 9, 10, 11])
    c = three()
    assert validate_lap_scalings(c, s)[0]
    assert configuration_for_lap_profile(c, 4).sectors[0].scaling == 1.0
    c.sectors[0].scalings = [0.5]
    c.sectors[1].scalings = [0.6, 0.7, 0.8]
    c.sectors[2].scalings = [0.7, 0.8, 0.9, 1.0, 1.6]
    assert validate_lap_scalings(c, s)[0]
    sel = configuration_for_lap_profile(c, 4)
    assert [x.scaling for x in sel.sectors] == [0.5, 0.8, 1.6]
    for bad in ([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [float("inf")], [-0.1], [1.61]):
        c.sectors[0].scalings = bad
        assert not validate_lap_scalings(c, s)[0]


def test_lap_transition_linearly_blends_the_whole_speed_profile():
    src, tgt = [2.0, 4.0, 6.0], [6.0, 2.0, 9.0]
    for a, e in ((0.0, [2, 4, 6]), (0.25, [3.0, 3.5, 6.75]), (0.5, [4.0, 3.0, 7.5]), (1.0, tgt)):
        ok, _, out = blend_lap_boundary_speeds(src, tgt, a)
        assert ok and list(out) == list(map(float, e))
    for args in (([1.0], [2.0, 3.0], 0.5), ([1.0], [2.0], -0.1), ([1.0], [2.0], 1.1), ([1.0], [float("inf")], 0.5)):
        ok, _, out = blend_lap_boundary_speeds(*args)
        assert not ok and out is None


# ---------------------------------------------------------------------------------------------------------- raced files
@pytest.fixture(scope="module")
def raceline():
    return read_wpnt_csv("allright_global_trajectory.csv")


def test_vectorised_scales_equal_scale_at_index(raceline):
    n = len(raceline)
    for fname in (H2H, TT):
        tuner = SectorTuner(load_ros_params(fname))
        for pid in ("Initial", "Switch"):
            for idx in range(tuner.lap_schedule.profile_count):
                cfg = resolve_configuration_for_waypoints(
                    configuration_for_lap_profile(tuner.profiles[pid].configuration, idx), n)
                vec = scales_for_configuration(n, cfg)
                ref = np.array([scale_at_index(i, n, cfg) for i in range(n)])
                assert np.array_equal(vec, ref)


def test_head_to_head_boundary_blend_and_seam(raceline):
    """profile 1 (laps 2-6): Sector0 0.946842, Sector1 0.920130, Sector20 0.804982; +-10 wp blends"""
    tuner = SectorTuner(load_ros_params(H2H))
    assert tuner.lap_schedule.change_laps == [2, 7] and tuner.lap_transition_length_m == 2.5
    n = len(raceline)
    assert n == 428
    cfg = resolve_configuration_for_waypoints(configuration_for_lap_profile(tuner.profiles["Initial"].configuration, 1), n)
    assert cfg.sectors[-1].start == 403 and cfg.sectors[-1].end == 427        # end -1 -> N-1
    s0, s1, s20 = 0.946842, 0.920130, 0.804982
    sc = scales_for_configuration(n, cfg)
    assert sc[20] == pytest.approx(0.5 * (s0 + s1), abs=1e-12)                  # boundary 19|20: halfway
    assert sc[15] == pytest.approx(s0 + 0.25 * (s1 - s0), abs=1e-12)           # delta -5 -> ratio 0.25
    assert sc[30] == pytest.approx(s1, abs=1e-12)                               # delta +10 -> sector 1
    assert sc[35] == pytest.approx(s1 + 0.25 * (0.898062 - s1), abs=1e-12)    # next boundary (40), delta -5
    assert sc[0] == pytest.approx(0.5 * (s20 + s0), abs=1e-12)                  # seam: index 0 halfway
    assert sc[10] == pytest.approx(s0, abs=1e-12)
    assert sc[427] == pytest.approx(s20 + 0.45 * (s0 - s20), abs=1e-12)        # index N-1: ratio 9/20
    assert sc[418] == pytest.approx(s20, abs=1e-12)                             # index N-10: ratio 0
    assert sc[415] == pytest.approx(s20, abs=1e-12)                             # outside every blend zone
    # global_limit 1.55 clamps nothing here; a 1.0 limit would clamp Sector8 (profile 2: 1.193041)
    cfg2 = resolve_configuration_for_waypoints(configuration_for_lap_profile(tuner.profiles["Initial"].configuration, 2), n)
    cfg2.global_limit = 1.0
    assert scales_for_configuration(n, cfg2)[171] == 1.0


def test_lap_stage_switch_at_speed_change_laps(raceline):
    s = LapSchedule(3, [2, 7])
    assert [lap_profile_index(l, s) for l in (0, 1, 2, 6, 7, 30)] == [0, 0, 1, 1, 2, 2]
    tuner = SectorTuner(load_ros_params(H2H))
    sc = {}
    for lap in (1, 2, 6, 7):
        tuner.reset()
        w = tuner.scaled(LapInfo(current_lap=lap, lap_tracking_valid=True, lap_progress_m=20.0, wpnts=raceline))
        sc[lap] = w.vx_mps[110] / raceline.vx_mps[110]                         # middle of Sector5 (100..119)
    assert sc[1] == pytest.approx(0.867518, abs=1e-12)                          # Sector5 profile 0
    assert sc[2] == pytest.approx(0.918549, abs=1e-12) and sc[6] == sc[2]       # profile 1
    assert sc[7] == pytest.approx(1.020610, abs=1e-12)                          # profile 2


def test_scaled_ax_recomputed(raceline):
    tuner = SectorTuner(load_ros_params(TT))
    w = tuner.scaled(LapInfo(current_lap=1, lap_tracking_valid=False, wpnts=raceline))
    i, j = 50, 51
    d = math.hypot(w.x_m[j] - w.x_m[i], w.y_m[j] - w.y_m[i])
    assert w.ax_mps2[i] == pytest.approx((w.vx_mps[j] ** 2 - w.vx_mps[i] ** 2) / (2 * d), abs=1e-12)
    d = math.hypot(w.x_m[0] - w.x_m[-1], w.y_m[0] - w.y_m[-1])                  # closing segment
    assert w.ax_mps2[-1] == pytest.approx((w.vx_mps[0] ** 2 - w.vx_mps[-1] ** 2) / (2 * d), abs=1e-12)
    assert np.array_equal(w.x_m, raceline.x_m) and not np.array_equal(w.vx_mps, raceline.vx_mps)


def test_lap_transition_blend(raceline):
    """2.5 m either side of the lap line, the whole array is blended between the two lap profiles"""
    tuner = SectorTuner(load_ros_params(H2H))
    base = {}
    for idx, lap in ((0, 1), (1, 2)):
        tuner.reset()
        base[idx] = tuner.scaled(LapInfo(current_lap=lap, lap_tracking_valid=True, lap_progress_m=20.0,
                                          wpnts=raceline)).vx_mps.copy()
    tuner.reset()
    L = build_handover_path(raceline)[0].length                                 # closed path length
    for lap, prog, alpha in ((1, L - 2.5, 0.0), (1, L - 1.0, 0.3), (2, 0.0, 0.5), (2, 1.25, 0.75), (2, 2.5, 1.0)):
        w = tuner.scaled(LapInfo(current_lap=lap, lap_tracking_valid=True, lap_progress_m=prog, wpnts=raceline))
        assert tuner.last_alpha == pytest.approx(alpha, abs=1e-9)
        assert w.vx_mps == pytest.approx(base[0] + alpha * (base[1] - base[0]), abs=1e-9)
    w = tuner.scaled(LapInfo(current_lap=2, lap_tracking_valid=True, lap_progress_m=2.6, wpnts=raceline))
    assert tuner.last_alpha is None and np.array_equal(w.vx_mps, base[1])
    # laps 3 -> 4 use the same profile: no blend at the line
    w = tuner.scaled(LapInfo(current_lap=3, lap_tracking_valid=True, lap_progress_m=0.5, wpnts=raceline))
    assert tuner.last_alpha is None and np.array_equal(w.vx_mps, base[1])


def test_publish_behaviour(raceline):
    tuner = SectorTuner(load_ros_params(H2H))
    assert tuner.timer() is None                                                # nothing before a message
    first = tuner.on_profiled(LapInfo(current_lap=1, wpnts=raceline))
    assert first is not None and len(first) == 428                              # first valid output: at once
    assert tuner.on_profiled(LapInfo(current_lap=1, wpnts=raceline)) is None    # same lap: only the timer
    assert tuner.timer() is first or np.array_equal(tuner.timer().vx_mps, first.vx_mps)
    assert tuner.on_profiled(LapInfo(current_lap=2, lap_tracking_valid=True, lap_progress_m=10.0,
                                     wpnts=raceline)) is not None               # lap change: at once
    # lap change with invalid tracking: hold the previous lap's profile
    held = tuner.topic.vx_mps.copy()
    assert tuner.on_profiled(LapInfo(current_lap=3, lap_tracking_valid=False, wpnts=raceline)) is None
    assert tuner.current_lap == 2 and np.array_equal(tuner.topic.vx_mps, held)


def test_waypoint_count_mismatch(raceline):
    """end -1 absorbs any count; a fixed final end that does not match publishes one empty array, then nothing"""
    p = load_ros_params(H2H)
    for n in (423, 426, 428):
        tuner = SectorTuner(p)
        w = tuner.scaled(LapInfo(current_lap=1, wpnts=raceline.take(np.arange(n))))
        assert len(w) == n and tuner.active_configuration.sectors[-1].end == n - 1
    import copy
    q = copy.deepcopy(p)
    q["Initial"]["Sector20"]["end"] = 425                                       # the commented 426-wp layout
    tuner = SectorTuner(q)                                                      # start-up validation passes
    out = tuner.on_profiled(LapInfo(current_lap=1, wpnts=raceline))
    assert out is not None and len(out) == 0 and "final waypoint index 427" in tuner.last_error
    assert tuner.on_profiled(LapInfo(current_lap=1, wpnts=raceline)) is None    # empty published only once
    assert tuner.timer() is None and len(tuner.scaled(LapInfo(current_lap=1, wpnts=raceline))) == 0
    w = tuner.scaled(LapInfo(current_lap=1, wpnts=raceline.take(np.arange(426))))
    assert len(w) == 426                                                        # a matching array recovers
    q["Initial"]["Sector20"]["end"] = 420                                       # sector shorter than 20 wp
    with pytest.raises(ValueError):
        SectorTuner(q)


def test_matches_race_day_scaled_profiles():
    """the 08-27 race-day 423-point CSV through the head_to_head file = the three lap-stage profiles recorded on the
    car (`raceday_scaled_20260827.npz`: stage 1/2/3 vx and ax of /global_waypoints_scaled)"""
    import os
    npz = os.path.join(os.path.dirname(__file__), "raceday_scaled_20260827.npz")
    csv = "allright_global_trajectory_20260827_423pt.csv"
    from f1sim.drivers.hyu_ws.common import lib_path
    if not (os.path.exists(npz) and os.path.exists(lib_path("trajectories", csv))):
        pytest.skip("race-day reference files not present")
    z = np.load(npz)
    w = read_wpnt_csv(csv)
    assert np.array_equal(w.vx_mps, z["raw_vx"])
    for stage, lap in ((1, 1), (2, 2), (3, 7)):
        s = SectorTuner(load_ros_params(H2H)).scaled(
            LapInfo(current_lap=lap, lap_tracking_valid=True, lap_progress_m=20.0, wpnts=w))
        assert np.abs(s.vx_mps - z[f"stage{stage}_vx"]).max() < 1e-12
        assert np.abs(s.ax_mps2 - z[f"stage{stage}_ax"]).max() < 1e-10
    # the timetrials file does not fit 423 points (last sector 404..422 = 19 < 20 wp): one empty array, nothing else
    tt = SectorTuner(load_ros_params(TT))
    assert len(tt.scaled(LapInfo(current_lap=1, wpnts=w))) == 0 and "at least 20" in tt.last_error


def test_disabled_features_raise(raceline):
    p = load_ros_params("global_planner.yaml")
    assert p["learned_path_enabled"] is False and p["switch_csv_path"] == ""
    GlobalTrajectory(raceline, p, race_mode="head_to_head")                     # race config: fine
    q = dict(p, learned_path_enabled=True)
    GlobalTrajectory(raceline, q, race_mode="timetrials")                       # needs head_to_head too
    with pytest.raises(NotImplementedError):
        GlobalTrajectory(raceline, q, race_mode="head_to_head")
    with pytest.raises(NotImplementedError):
        GlobalTrajectory(raceline, dict(p, switch_csv_path="other.csv"))
    with pytest.raises(NotImplementedError):
        SectorTuner(load_ros_params(H2H)).on_profiled(LapInfo(handover_active=True, wpnts=raceline))


# ---------------------------------------------------------------------------------------------------------- lap counting
def test_lap_tracker():
    lt = LapTracker()
    assert not lt.update(1.0, 10.0, 0.0) and lt.started() and lt.current_lap() == 1
    assert not lt.update(9.0, 10.0, 1.0)
    assert lt.update(0.5, 10.0, 2.0) and lt.completed_laps() == 1 and lt.last_lap_time() == 2.0
    assert not lt.update(9.5, 10.0, 3.0, completion_enabled=True) and not lt.update(0.1, 10.0, 4.0, False)
    assert lt.current_lap_time(4.5) == 2.5
    assert wrap_at_reference(1.0, 3.0, 10.0) == 8.0


def drive(gt, ring, laps, v, t0=0.0, start=0, step=1, d=0.0):
    """samples along the raceline every `step` waypoints at speed v; returns (t, infos)"""
    n = len(ring)
    seg = 0.1 * abs(step)
    t = t0
    out = []
    for k in range(int(laps * n / step) + 1):
        i = (start + k * step) % n
        nx, ny = -math.sin(ring.psi_rad[i]), math.cos(ring.psi_rad[i])
        out.append(gt.update(t, Odom(stamp=t, x=ring.x_m[i] + d * nx, y=ring.y_m[i] + d * ny, vx=v)))
        t += seg / v
    return t, out


def test_lap_counting_from_the_start_position(raceline):
    gt = GlobalTrajectory(raceline)
    assert gt.lap_min_speed_mps == 0.5 and gt.lap_arm_distance_m == 2.0 and gt.publish_rate_hz == 10.0
    t, infos = drive(gt, raceline, 2.02, 5.0, start=200, d=0.1)
    done = [k for k, i in enumerate(infos) if i.lap_completed]
    assert len(done) == 2 and infos[-1].current_lap == 3 and infos[-1].completed_laps == 2
    assert done[0] in range(427, 430)                                         # back at the start waypoint 200
    assert infos[-1].last_lap_time == pytest.approx(428 * 0.1 / 5.0, rel=0.01)
    ref = gt.lap_handover_reference_s
    assert ref == pytest.approx(gt.handover_path.cumulative_s[200], abs=0.02)  # the lap line = first odom
    i = infos[100]
    assert i.lap_tracking_valid and i.lap_progress_m == pytest.approx(10.0, abs=0.05)
    assert i.profile_id == "Initial" and i.wpnts is gt.wpnts and not i.handover_active


def test_lap_counting_gates(raceline):
    gt = GlobalTrajectory(raceline)
    _, infos = drive(gt, raceline, 1.2, 0.4)                                   # below lap_min_speed 0.5 m/s
    assert not any(i.lap_completed for i in infos) and infos[-1].current_lap == 1
    gt = GlobalTrajectory(raceline)                                            # rocking across the line < 2 m
    gt.update(0.0, Odom(x=raceline.x_m[0], y=raceline.y_m[0], vx=3.0))         # the lap line: waypoint 0
    t = 0.02
    for k in range(200):
        i = ((k % 30) - 15) % 428                                              # waypoints -15 .. +14
        gt.update(t, Odom(x=raceline.x_m[i], y=raceline.y_m[i], vx=3.0))
        t += 0.02
    assert gt.lap_tracker.completed_laps() == 0 and not gt.lap_detection_armed
    gt = GlobalTrajectory(raceline)                                            # backwards: never counts a lap
    _, infos = drive(gt, raceline, 1.1, 5.0, start=0, step=-1)
    assert not any(i.lap_completed for i in infos)


def test_full_chain_lap_profiles(raceline):
    """GlobalTrajectory -> 10 Hz profiled messages -> SectorTuner: lap 1 profile 0, laps 2-6 profile 1, lap 7 on 2"""
    gt = GlobalTrajectory(raceline)
    tuner = SectorTuner(load_ros_params(H2H))
    n = len(raceline)
    t, next_pub = 0.0, 0.0
    seen = {}
    v = 8.0
    for k in range(int(7.5 * n)):
        i = k % n
        info = gt.update(t, Odom(x=raceline.x_m[i], y=raceline.y_m[i], vx=v))
        if info.lap_completed:
            tuner.scaled(info)
        if t >= next_pub:
            w = tuner.scaled(gt.lap_info(t))
            next_pub += 0.1
            if info.lap_tracking_valid and 10.0 < info.lap_progress_m < 30.0:
                seen.setdefault(info.current_lap, w.vx_mps[171] / raceline.vx_mps[171])   # inside Sector8
        t += 0.1 / v
    assert sorted(seen) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert seen[1] == pytest.approx(0.914085, abs=1e-12)                        # Sector8, profile 0
    assert all(seen[l] == pytest.approx(1.073737, abs=1e-12) for l in (2, 3, 4, 5, 6))
    assert seen[7] == pytest.approx(1.193041, abs=1e-12) and seen[8] == seen[7]
