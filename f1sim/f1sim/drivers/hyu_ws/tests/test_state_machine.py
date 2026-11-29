"""Tests for the HYU_WS state-machine port (`f1sim/drivers/hyu_ws/state_machine.py`).

Ported from `planning/hyu_state_machine/test/` (commit 5398fba): test_state_machine_core.cpp,
test_condition_evaluator.cpp, test_path_selector.cpp, test_observability.cpp (diagnostic level / state colours),
test_overtake_context.cpp, test_stuck_detector.cpp, test_recovery_rejoin.cpp, test_input_readiness.cpp, and the
scenario of test_state_machine_node_launch.py / test_state_machine_timetrials_launch.py driven on sim time.
The last group runs the node with config/state_machine.yaml + the race launch overrides on the allright raceline.
"""
import copy
import math
import time

import numpy as np
import pytest

from f1sim.drivers.hyu_ws import state_machine as smm
from f1sim.drivers.hyu_ws.common import (GB_TRACK, REACTIVE_RECOVERY, STATIC_AVOIDANCE, TRAILING, WPNT_FIELDS,
                                         FrenetConverter, FrenetOdom, Obstacle, ObstacleArray, Odom, OTWpnts, Wpnts,
                                         read_wpnt_csv)
from f1sim.drivers.hyu_ws.state_machine import (Cause, ConditionInputs, ConditionParameters, Conditions,
                                                EgoRelativeEntryBlend, OvertakeEntryRequest, OvertakeFusionPolicy,
                                                OvertakeParameters, PathSelectorParameters, RecoveryRejoinParameters,
                                                StateMachine, StuckDetector, StuckInput, StuckParameters, transition)

H2H, TT = smm.HEAD_TO_HEAD, smm.TIMETRIALS
NAN, INF = float("nan"), float("inf")


# ---------------------------------------------------------------------------------------------------------- helpers
def W(points, stamp=0.0):
    """Wpnts from a list of dicts (missing fields 0, as a fresh f110_msgs/Wpnt)"""
    cols = {k: [float(p.get(k, 0.0)) for p in points] for k in WPNT_FIELDS}
    return Wpnts(**{k: np.array(v) for k, v in cols.items()}, stamp=stamp)


def at(w, i):
    return {k: getattr(w, k)[i] for k in WPNT_FIELDS}


def OT(points, **kw):
    return OTWpnts(wpnts=W(points), **kw)


def pwp(s, d=0.0, **kw):
    """test_path_selector.cpp makeWaypoint: x = s, y = 0"""
    p = dict(s_m=s, d_m=d, x_m=s, y_m=0.0)
    p.update(kw)
    return p


def cwp(s, d, x=0.0, y=0.0, **kw):
    """test_condition_evaluator.cpp makeWaypoint"""
    p = dict(s_m=s, d_m=d, x_m=x, y_m=y)
    p.update(kw)
    return p


def ob(s, d, **kw):
    return Obstacle(s_center=s, d_center=d, s_start=s, s_end=s, **kw)


def obi(s0, s1, d, **kw):
    return Obstacle(s_center=(s0 + s1) / 2.0, d_center=d, s_start=s0, s_end=s1, **kw)


def obs(*o):
    return ObstacleArray(obstacles=list(o))


# ======================================================================================== test_state_machine_core.cpp
def test_wire_strings_are_exactly_the_four_states():
    assert smm.to_wire_string(GB_TRACK) == "StateType.GB_TRACK"
    assert smm.to_wire_string(TRAILING) == "StateType.TRAILING"
    assert smm.to_wire_string(STATIC_AVOIDANCE) == "StateType.STATIC_AVOIDANCE"
    assert smm.to_wire_string(REACTIVE_RECOVERY) == "StateType.REACTIVE_RECOVERY"
    assert smm.parse_state("STATIC_AVOIDANCE") == STATIC_AVOIDANCE
    assert smm.parse_state("StateType.REACTIVE_RECOVERY") == REACTIVE_RECOVERY
    assert smm.parse_state("OVERTAKE") is None and smm.parse_state("STOP") is None


def test_opponent_has_priority_over_static_spline():
    c = Conditions(opponent_blocking=True, static_blocking=True, spline_usable=True)
    r = transition(GB_TRACK, H2H, c, True)
    assert r.next_state == TRAILING and r.cause == Cause.OPPONENT_BLOCKING


def test_static_spline_enters_avoidance_and_completed_maneuver_rejoins_global():
    c = Conditions(static_blocking=True, spline_usable=True, static_avoidance_entry_speed_ready=True)
    r = transition(GB_TRACK, H2H, c, True)
    assert r.next_state == TRAILING and r.trailing_reason == smm.TR_STATIC
    r = transition(TRAILING, H2H, c, True, smm.TR_STATIC)
    assert r.next_state == STATIC_AVOIDANCE
    c.static_blocking = c.global_path_blocked = False
    c.overtake_path_completed = c.close_to_global_for_overtake = True
    r = transition(STATIC_AVOIDANCE, H2H, c, True)
    assert r.next_state == GB_TRACK and r.cause == Cause.STATIC_AVOIDANCE_COMPLETED_GLOBAL_REJOIN


def test_static_invalid_without_stuck_trails_and_retries():
    r = transition(GB_TRACK, H2H, Conditions(static_blocking=True, spline_usable=False), True)
    assert (r.next_state, r.cause, r.trailing_reason) == (TRAILING, Cause.STATIC_TRAILING_SELECTED, smm.TR_STATIC)


def test_static_stuck_enters_reactive_recovery_and_disabled_spline_does_not_block_it():
    r = transition(TRAILING, H2H, Conditions(static_blocking=True, ego_stuck=True), True, smm.TR_STATIC)
    assert r.next_state == REACTIVE_RECOVERY and r.cause == Cause.STUCK_RECOVERY_SELECTED
    c = Conditions(static_blocking=True, spline_usable=True, ego_stuck=True)
    assert transition(TRAILING, H2H, c, False, smm.TR_STATIC).next_state == REACTIVE_RECOVERY


def test_stopped_opponent_remains_trailing_until_actual_stuck():
    c = Conditions(opponent_blocking=True)
    assert transition(TRAILING, H2H, c, True).next_state == TRAILING
    c.ego_stuck = True
    assert transition(TRAILING, H2H, c, True).next_state == REACTIVE_RECOVERY


def test_static_trailing_waits_for_entry_speed_even_with_usable_spline():
    c = Conditions(static_blocking=True, spline_usable=True)
    r = transition(TRAILING, H2H, c, True, smm.TR_STATIC)
    assert r.next_state == TRAILING and r.trailing_reason == smm.TR_STATIC
    c.static_avoidance_entry_speed_ready = True
    r = transition(TRAILING, H2H, c, True, smm.TR_STATIC)
    assert r.next_state == STATIC_AVOIDANCE and r.cause == Cause.STATIC_SPLINE_SELECTED


def test_ready_static_spline_outranks_opponent_while_trailing_but_not_stuck():
    c = Conditions(opponent_blocking=True, static_blocking=True, avoidance_opponent_blocking=True, spline_usable=True,
                   static_avoidance_entry_speed_ready=True)
    r = transition(TRAILING, H2H, c, True, smm.TR_OPPONENT)
    assert r.next_state == STATIC_AVOIDANCE and r.cause == Cause.STATIC_SPLINE_SELECTED
    c.ego_stuck = True
    assert transition(TRAILING, H2H, c, True, smm.TR_OPPONENT).next_state == REACTIVE_RECOVERY
    c = Conditions(opponent_blocking=True, static_blocking=True, avoidance_opponent_blocking=True,
                   spline_usable=False, static_avoidance_entry_speed_ready=True)
    r = transition(TRAILING, H2H, c, True, smm.TR_OPPONENT)
    assert r.next_state == TRAILING and r.trailing_reason == smm.TR_OPPONENT


def test_static_avoidance_exits():
    # lost spline -> static trailing
    r = transition(STATIC_AVOIDANCE, H2H, Conditions(spline_usable=False), True)
    assert (r.next_state, r.trailing_reason, r.cause) == (TRAILING, smm.TR_STATIC, Cause.STATIC_SPLINE_LOST_TRAILING)
    # obstacle overlap on the SQP path is diagnostic only (static and dynamic), across replans
    for blocked in (False, True, False):
        c = Conditions(avoidance_available=True, spline_usable=True, static_blocking=True, avoidance_blocked=blocked)
        r = transition(STATIC_AVOIDANCE, H2H, c, True)
        assert r.next_state == STATIC_AVOIDANCE and r.cause == Cause.STAY_STATIC_AVOIDANCE
    c = Conditions(avoidance_available=True, avoidance_blocked=True, avoidance_opponent_blocking=True,
                   spline_usable=True)
    assert transition(STATIC_AVOIDANCE, H2H, c, True).cause == Cause.STAY_STATIC_AVOIDANCE
    # stuck outranks the opponent on the path, completion outranks stuck
    c = Conditions(avoidance_opponent_blocking=True, spline_usable=True, ego_stuck=True)
    assert transition(STATIC_AVOIDANCE, H2H, c, True).next_state == REACTIVE_RECOVERY
    c = Conditions(overtake_path_completed=True, close_to_global_for_overtake=True, ego_stuck=True)
    assert transition(STATIC_AVOIDANCE, H2H, c, True).next_state == GB_TRACK
    c = Conditions(avoidance_available=True, avoidance_blocked=True, spline_usable=True, overtake_path_completed=True,
                   close_to_global_for_overtake=True, global_path_blocked=False)
    assert transition(STATIC_AVOIDANCE, H2H, c, True).cause == Cause.STATIC_AVOIDANCE_COMPLETED_GLOBAL_REJOIN
    # completed but still blocked / not strictly rejoined -> stays
    c = Conditions(spline_usable=True, overtake_path_completed=True, close_to_global_for_overtake=True,
                   global_path_blocked=True)
    assert transition(STATIC_AVOIDANCE, H2H, c, True).next_state == STATIC_AVOIDANCE
    c = Conditions(spline_usable=True, overtake_path_completed=True, close_to_global_for_overtake=False)
    assert transition(STATIC_AVOIDANCE, H2H, c, True).next_state == STATIC_AVOIDANCE
    c = Conditions(avoidance_available=False, spline_usable=False, static_blocking=True)
    r = transition(STATIC_AVOIDANCE, H2H, c, True)
    assert r.next_state == TRAILING and r.cause == Cause.STATIC_SPLINE_LOST_TRAILING
    c = Conditions(spline_usable=True, ego_stuck=True)
    assert transition(STATIC_AVOIDANCE, H2H, c, True).cause == Cause.STUCK_RECOVERY_SELECTED


def test_static_trailing_only_rejoins_when_global_path_is_clear_and_close():
    c = Conditions(global_path_blocked=False, close_to_global_line=False)
    assert transition(TRAILING, H2H, c, True, smm.TR_STATIC).next_state == TRAILING
    c.close_to_global_line = True
    r = transition(TRAILING, H2H, c, True, smm.TR_STATIC)
    assert r.next_state == GB_TRACK and r.cause == Cause.GLOBAL_REJOINED
    assert r.reason == "static_obstacle_cleared_return_global"
    r = transition(TRAILING, H2H, Conditions(), True, smm.TR_OPPONENT)
    assert r.reason == "opponent_cleared_return_global"


def test_reactive_recovery_exits():
    c = Conditions()
    assert transition(REACTIVE_RECOVERY, H2H, c, True).next_state == REACTIVE_RECOVERY
    c.global_rejoin_ready = True
    assert transition(REACTIVE_RECOVERY, H2H, c, True).next_state == GB_TRACK
    c = Conditions(reactive_avoidance_entry_ready=True, global_rejoin_ready=True)
    r = transition(REACTIVE_RECOVERY, H2H, c, True)
    assert (r.next_state, r.cause, r.reason) == (STATIC_AVOIDANCE, Cause.STATIC_SPLINE_SELECTED,
                                                 "recovery_sqp_aligned_static_avoidance")
    assert transition(REACTIVE_RECOVERY, H2H, c, False).next_state == GB_TRACK
    c.reactive_avoidance_entry_ready = False
    assert transition(REACTIVE_RECOVERY, H2H, c, True).next_state == GB_TRACK
    c.reactive_avoidance_entry_ready = True
    r = transition(REACTIVE_RECOVERY, TT, c, True)
    assert r.next_state == GB_TRACK and r.cause == Cause.TIMETRIALS_FORCES_GLOBAL
    # the latched rejoin sub-mode does not short-circuit the recovery gate
    c = Conditions(global_rejoin_needed=True, global_rejoin_heading_ok=True)
    assert transition(REACTIVE_RECOVERY, H2H, c, True).next_state == REACTIVE_RECOVERY


def test_timetrials_forces_every_state_to_global():
    for s in (GB_TRACK, TRAILING, STATIC_AVOIDANCE, REACTIVE_RECOVERY):
        c = Conditions(opponent_blocking=True, static_blocking=True, spline_usable=True, ego_stuck=True,
                       static_avoidance_entry_speed_ready=True, reactive_avoidance_entry_ready=True)
        r = transition(s, TT, c, True, smm.TR_STATIC)
        assert r.next_state == GB_TRACK
        assert r.cause == (Cause.STAY_GLOBAL if s == GB_TRACK else Cause.TIMETRIALS_FORCES_GLOBAL)


def stranded():
    return Conditions(static_blocking=False, opponent_blocking=False, global_path_blocked=False,
                      close_to_global_line=False, global_rejoin_needed=True, global_rejoin_heading_ok=True)


def test_global_rejoin_from_stranded_static_trailing():
    c = stranded()
    c.reactive_avoidance_entry_ready = True
    r = transition(TRAILING, H2H, c, True, smm.TR_STATIC)
    assert r.next_state == STATIC_AVOIDANCE and r.cause == Cause.GLOBAL_REJOIN_SPLINE_SELECTED
    c = stranded()
    c.avoidance_available = c.spline_usable = True
    r = transition(TRAILING, H2H, c, True, smm.TR_STATIC)
    assert r.next_state == GB_TRACK and r.cause == Cause.GLOBAL_REJOIN_DIRECT_GLOBAL
    r = transition(TRAILING, H2H, stranded(), True, smm.TR_STATIC)
    assert r.cause == Cause.GLOBAL_REJOIN_DIRECT_GLOBAL
    c = stranded()
    c.global_path_blocked = True
    r = transition(TRAILING, H2H, c, True, smm.TR_STATIC)
    assert (r.next_state, r.trailing_reason, r.cause) == (TRAILING, smm.TR_STATIC, Cause.STAY_TRAILING)
    c.reactive_avoidance_entry_ready = True
    assert transition(TRAILING, H2H, c, True, smm.TR_STATIC).next_state == TRAILING
    c = stranded()
    c.global_rejoin_heading_ok = False
    assert transition(TRAILING, H2H, c, True, smm.TR_STATIC).next_state == TRAILING
    c.reactive_avoidance_entry_ready = True
    assert transition(TRAILING, H2H, c, True, smm.TR_STATIC).next_state == STATIC_AVOIDANCE
    c = stranded()
    c.static_blocking = c.global_path_blocked = True
    r = transition(TRAILING, H2H, c, True, smm.TR_STATIC)
    assert r.next_state == TRAILING and r.cause == Cause.STATIC_WAITING_FOR_SPLINE
    r = transition(TRAILING, H2H, stranded(), True, smm.TR_OPPONENT)
    assert r.next_state == GB_TRACK and r.cause == Cause.GLOBAL_REJOINED
    c = stranded()
    c.reactive_avoidance_entry_ready = True
    assert transition(TRAILING, H2H, c, False, smm.TR_STATIC).next_state == GB_TRACK
    assert transition(GB_TRACK, H2H, c, False).next_state == GB_TRACK
    assert transition(TRAILING, TT, c, True, smm.TR_STATIC).next_state == GB_TRACK


def test_global_rejoin_from_gb_track():
    c = Conditions(global_rejoin_needed=True, global_rejoin_heading_ok=True, reactive_avoidance_entry_ready=True)
    r = transition(GB_TRACK, H2H, c, True)
    assert r.next_state == STATIC_AVOIDANCE and r.cause == Cause.GLOBAL_REJOIN_SPLINE_SELECTED
    c.reactive_avoidance_entry_ready = False
    r = transition(GB_TRACK, H2H, c, True)
    assert r.next_state == GB_TRACK and r.cause == Cause.STAY_GLOBAL
    c = Conditions(global_rejoin_needed=True, global_rejoin_heading_ok=True, reactive_avoidance_entry_ready=True,
                   static_blocking=True)
    r = transition(GB_TRACK, H2H, c, True)
    assert r.next_state == TRAILING and r.trailing_reason == smm.TR_STATIC


def test_rejoin_only_path_completion_contract():
    c = Conditions(spline_usable=True, following_rejoin_only_path=True, close_to_global_line=True,
                   global_rejoin_heading_ok=True, overtake_path_completed=False, close_to_global_for_overtake=False)
    r = transition(STATIC_AVOIDANCE, H2H, c, True)
    assert r.next_state == GB_TRACK and r.cause == Cause.GLOBAL_REJOIN_ONLY_PATH_COMPLETED
    c = Conditions(spline_usable=True, following_rejoin_only_path=True, close_to_global_line=False,
                   global_rejoin_heading_ok=True)
    assert transition(STATIC_AVOIDANCE, H2H, c, True).next_state == STATIC_AVOIDANCE
    c.close_to_global_line, c.global_rejoin_heading_ok = True, False
    assert transition(STATIC_AVOIDANCE, H2H, c, True).next_state == STATIC_AVOIDANCE
    # a real avoidance path keeps its obstacle completion contract
    c = Conditions(spline_usable=True, following_rejoin_only_path=False, close_to_global_line=True,
                   global_rejoin_heading_ok=True, overtake_path_completed=False, active_overtake_context_valid=True)
    r = transition(STATIC_AVOIDANCE, H2H, c, True)
    assert r.next_state == STATIC_AVOIDANCE and r.cause == Cause.STAY_STATIC_AVOIDANCE
    # rejoin-only still yields to a blocked global path and to opponents on the path
    c = Conditions(spline_usable=True, following_rejoin_only_path=True, close_to_global_line=True,
                   global_rejoin_heading_ok=True, global_path_blocked=True)
    assert transition(STATIC_AVOIDANCE, H2H, c, True).next_state == STATIC_AVOIDANCE
    c.global_path_blocked, c.close_to_global_line, c.avoidance_opponent_blocking = False, False, True
    r = transition(STATIC_AVOIDANCE, H2H, c, True)
    assert r.next_state == TRAILING and r.trailing_reason == smm.TR_OPPONENT


# ======================================================================================== test_condition_evaluator.cpp
def closed_track(L=100.0):
    return W([cwp(0.0, 0.0, 0.0, 0.0), cwp(L * 0.5, 0.0, 1.0, 0.0), cwp(L, 0.0, 0.0, 0.0)])


def test_track_length_and_prepared_path():
    assert smm.calculate_track_length(W([]), True) is None
    assert smm.calculate_track_length(closed_track(100.0), True) == 100.0
    w = W([cwp(0.0, 0.0, 0.0, 0.0), cwp(9.0, 0.0, 0.0, 1.0)])
    assert smm.calculate_track_length(w, True) == pytest.approx(10.0, abs=1e-12)
    assert smm.calculate_track_length(w, False) == 9.0
    w = closed_track()
    w.s_m[2] = 40.0
    assert smm.calculate_track_length(w, True) is None
    orig = closed_track(100.0)
    p = smm.prepare_global_path(orig, True, 0.01)
    assert p.removed_terminal_duplicate and len(p.path) == 2 and p.track_length_m == 100.0 and len(orig) == 3
    orig.x_m[-1] = orig.y_m[-1] = 0.006
    p = smm.prepare_global_path(orig, True, 0.01)
    assert p.removed_terminal_duplicate and p.track_length_m == 100.0
    orig = closed_track(100.0)
    orig.x_m[-1] = 0.02
    p = smm.prepare_global_path(orig, True, 0.01)
    assert not p.removed_terminal_duplicate and len(p.path) == 3 and p.track_length_m == pytest.approx(100.02)


def test_track_geometry():
    assert smm.normalize_s(7.0, 10.0) == 7.0
    assert smm.forward_distance(9.0, 1.0, 10.0, True) == 2.0
    assert smm.normalize_s(-1.0, 10.0) == 9.0
    assert smm.normalize_s(21.0, 10.0) == 1.0
    assert smm.forward_distance(5.0, 4.0, 10.0, True) == 9.0
    assert smm.forward_distance(5.0, 4.0, 10.0, False) is None
    assert smm.normalize_s(1.0, 0.0) is None
    assert smm.forward_distance(0.0, 1.0, -1.0, True) is None
    assert smm.circular_distance(0.0, 1.0, 0.0) is None


def test_global_path_blocked_corridor():
    P = ConditionParameters()           # gb_horizon 6.9, lateral 1.1, pass margin 0.30
    blocked = lambda ego, *o, L=100.0, p=P: smm.global_path_blocked(ego, obs(*o), L, p)  # noqa: E731
    assert not blocked(0.0)
    assert blocked(0.0, ob(5.0, 0.0))
    assert not blocked(0.0, ob(5.0, 1.1))          # lateral boundary excluded
    assert not blocked(0.0, ob(5.0, 1.2))
    assert blocked(0.0, ob(6.9, 0.0))              # horizon boundary included
    assert not blocked(0.0, ob(7.0, 0.0))
    assert not blocked(0.0, ob(99.0, 0.0))          # behind
    assert blocked(98.0, ob(2.0, 0.0))              # across start/finish
    bad = ob(5.0, 0.0)
    bad.s_start = bad.s_end = bad.s_center = NAN
    assert not blocked(0.0, bad)
    bad = ob(5.0, 0.0)
    bad.d_center = NAN
    assert not blocked(0.0, bad)
    # open loop: [s_start, s_end + 0.30] = [10, 11.3]
    po = ConditionParameters(closed_loop=False)
    o = obi(10.0, 11.0, 0.0)
    assert blocked(10.5, o, p=po) and blocked(11.30, o, p=po) and blocked(10.7, o, p=po)
    assert not blocked(math.nextafter(11.30, INF), o, p=po)
    # closed loop wrapping interval [9.7, 0.2] (+0.3 -> 0.5), horizon 1.5
    ps = ConditionParameters(gb_horizon_m=1.5)
    o = obi(9.7, 0.2, 0.0)
    assert not blocked(8.0, o, L=10.0, p=ps)
    assert blocked(0.1, o, L=10.0, p=ps)
    assert blocked(0.5, o, L=10.0, p=ps)
    assert not blocked(math.nextafter(0.5, INF), o, L=10.0, p=ps)


def test_nearest_blocking_obstacle_selection():
    P = ConditionParameters()
    far, near = obi(5.0, 5.5, 0.0, id=20), obi(3.0, 3.5, 0.0, id=30)
    s = smm.nearest_blocking_obstacle(0.0, obs(far, near), 100.0, P)
    assert s.obstacle.id == 30 and s.forward_gap_m == 3.0
    hi = obi(4.0, 4.5, 0.0, id=9)
    lo = copy.copy(hi)
    lo.id = 2
    s = smm.nearest_blocking_obstacle(0.0, obs(hi, lo), 100.0, P)
    assert s.obstacle.id == 2 and s.forward_gap_m == 4.0
    s = smm.nearest_blocking_obstacle(0.0, obs(ob(1.0, 1.2, id=1), ob(7.0, 0.0, id=2), ob(6.0, 0.0, id=3)), 100.0, P)
    assert s.obstacle.id == 3
    s = smm.nearest_blocking_obstacle(98.0, obs(obi(1.0, 1.5, 0.0, id=7)), 100.0, P)
    assert s.obstacle.id == 7 and s.forward_gap_m == pytest.approx(3.0)
    s = smm.nearest_blocking_obstacle(0.1, obs(obi(0.8, 1.0, 0.0, id=5), obi(9.7, 0.2, 0.0, id=4)), 10.0,
                                      ConditionParameters(gb_horizon_m=1.5))
    assert s.obstacle.id == 4 and s.forward_gap_m == 0.0
    s = smm.nearest_blocking_obstacle(0.0, obs(ob(99.0, 0.0, id=1), ob(2.0, 0.0, id=2)), 100.0, P)
    assert s.obstacle.id == 2


def test_close_to_global_and_overtake_zone():
    P = ConditionParameters()
    assert smm.close_to_global_line(0.0, P) and smm.close_to_global_line(0.39, P)
    assert not smm.close_to_global_line(0.4, P) and not smm.close_to_global_line(0.41, P)
    assert smm.close_to_global_line(-0.39, P)
    P2 = ConditionParameters(rejoin_width_m=0.4, overtake_rejoin_width_m=0.15)
    assert smm.close_to_global_line(0.3, P2) and not smm.close_to_global_for_overtake(0.3, P2)
    assert smm.close_to_global_for_overtake(0.15, P2) and smm.close_to_global_for_overtake(-0.15, P2)
    assert not smm.close_to_global_for_overtake(math.nextafter(0.15, 1.0), P2)
    Z = lambda st, en, **kw: ConditionParameters(overtake_allowed_everywhere=False, overtake_zone_starts_m=st,  # noqa
                                                 overtake_zone_ends_m=en, **kw)
    assert smm.in_overtake_zone(5.0, 10.0, ConditionParameters(overtake_zone_starts_m=[1.0]))
    assert smm.in_overtake_zone(3.0, 10.0, Z([2.0], [4.0])) and not smm.in_overtake_zone(5.0, 10.0, Z([2.0], [4.0]))
    assert smm.in_overtake_zone(2.0, 10.0, Z([2.0], [4.0])) and smm.in_overtake_zone(4.0, 10.0, Z([2.0], [4.0]))
    assert smm.in_overtake_zone(9.5, 10.0, Z([8.0], [2.0])) and smm.in_overtake_zone(1.0, 10.0, Z([8.0], [2.0]))
    assert not smm.in_overtake_zone(5.0, 10.0, Z([8.0], [2.0]))
    assert smm.in_overtake_zone(7.0, 10.0, Z([1.0, 6.0], [2.0, 8.0]))
    assert not smm.in_overtake_zone(5.0, 10.0, Z([], []))
    assert not smm.in_overtake_zone(5.0, 10.0, Z([1.0], []))
    assert smm.in_overtake_zone(3.0, 10.0, Z([12.0], [14.0]))
    assert not smm.in_overtake_zone(3.0, 10.0, Z([2.0], [14.0], closed_loop=False))


def valid_av(d=1.0):
    return OT([cwp(4.0, d), cwp(5.0, d), cwp(6.0, d)])


def test_avoidance_available():
    P = ConditionParameters()
    aa = lambda path, age, now, have=True: smm.avoidance_available(have, path, age, now, 100.0, P)  # noqa: E731
    assert not aa(valid_av(), 0.0, 10.0, have=False)
    assert not aa(OTWpnts(), 0.0, 10.0)
    assert aa(valid_av(), 0.1, 10.0)
    assert not aa(valid_av(), 0.51, 10.0)
    p = valid_av()
    p.wpnts.s_m[1] = NAN
    assert not aa(p, 0.1, 10.0)
    p = valid_av()
    p.wpnts.s_m[:] = 5.0
    assert not aa(p, 0.1, 10.0)
    assert aa(valid_av(), 0.1, 0.0)                          # zero last_switch_time
    p = valid_av()
    p.last_switch_time = 9.9
    assert not aa(p, 0.1, 10.0)                              # inside 0.2 s hysteresis
    p.last_switch_time = 9.7
    assert aa(p, 0.1, 10.0)
    p.last_switch_time = 10.1
    assert not aa(p, 0.1, 10.0)                              # future switch time


def test_avoidance_path_blocked():
    P = ConditionParameters()
    blk = lambda ego, o, path: smm.avoidance_path_blocked(ego, o, path, 100.0, P)  # noqa: E731
    assert blk(0.0, obs(ob(5.0, 1.0)), valid_av(1.0))
    assert not blk(0.0, obs(ob(5.0, 0.0)), valid_av(1.0))
    assert not blk(0.0, obs(ob(8.0, 1.0)), valid_av(1.0))
    assert not blk(0.0, obs(ob(99.0, 1.0)), valid_av(1.0))
    assert blk(98.0, obs(ob(2.0, 0.0)), OT([cwp(1.0, 0.0), cwp(2.0, 0.0), cwp(3.0, 0.0)]))
    assert not blk(0.0, obs(ob(5.0, 0.0)), OT([cwp(0.0, 1.0), cwp(1.0, 1.0)]))
    sup = OT([cwp(3.0, 1.0), cwp(5.0, 1.0), cwp(7.0, 1.0)])
    assert not blk(2.8, obs(ob(10.0, 1.0)), sup)
    s = smm.nearest_avoidance_blocking_obstacle(2.8, obs(ob(5.0, 1.0)), sup, 100.0, P)
    assert s is not None and s.forward_gap_m == pytest.approx(2.2)
    assert not blk(2.8, obs(ob(5.0, 0.0)), sup)
    assert blk(0.0, obs(ob(4.0, 0.0), ob(5.0, 1.0)), valid_av(1.0))
    assert not blk(0.0, obs(), valid_av(1.0))
    bad = ob(5.0, 1.0)
    bad.d_center = INF
    assert not blk(0.0, obs(bad), valid_av(1.0))
    st = ob(5.0, 1.0, is_static=True)
    assert smm.nearest_avoidance_blocking_obstacle(0.0, obs(st), valid_av(), 100.0, P, False) is not None
    assert smm.nearest_avoidance_blocking_obstacle(0.0, obs(st), valid_av(), 100.0, P, True) is None


def ev(obstacles=None, ego_d=0.0, av=None, age=0.1, now=10.0, ego_s=0.0):
    return smm.evaluate_conditions(ConditionInputs(closed_track(), ego_s, ego_d, obstacles, av is not None, av, age,
                                                   now), ConditionParameters())


def test_condition_evaluation():
    r = ev(obs(ob(5.0, 0.0, id=42)))
    assert r.valid and r.conditions.global_path_blocked and r.nearest_global_blocker.obstacle.id == 42
    assert r.nearest_global_blocker.forward_gap_m == 5.0
    r = ev(obs(ob(5.0, 0.0)), av=valid_av(1.0))
    c = r.conditions
    assert r.valid and c.global_path_blocked and c.opponent_blocking and not c.static_blocking
    assert c.close_to_global_line and c.in_overtake_zone and c.avoidance_available and not c.avoidance_blocked
    assert c.spline_usable
    r = ev(obs(ob(4.0, 0.0, id=22, is_static=True), ob(3.0, 0.0, id=11, is_static=False)))
    assert r.conditions.opponent_blocking and r.conditions.static_blocking
    assert r.nearest_opponent_blocker.obstacle.id == 11 and r.nearest_static_blocker.obstacle.id == 22
    r = ev(obs(ob(5.0, 1.5, id=33, is_static=True)), ego_d=1.0, av=valid_av(1.5))
    assert r.nearest_static_blocker is None and r.conditions.avoidance_blocked
    assert r.nearest_avoidance_blocker.obstacle.id == 33 and not r.conditions.avoidance_opponent_blocking
    assert r.conditions.spline_usable                      # overlap is diagnostic only
    r = ev(obs(ob(5.0, 1.5, id=44, is_static=False)), ego_d=1.0, av=valid_av(1.5))
    assert r.conditions.avoidance_opponent_blocking and r.nearest_avoidance_opponent_blocker.obstacle.id == 44
    assert r.conditions.spline_usable
    r = ev(None, ego_d=1.0, av=valid_av(1.5), age=5.0)
    assert r.valid and not r.conditions.avoidance_available and not r.conditions.spline_usable
    r = ev(None)
    assert r.valid and not r.conditions.avoidance_available and not r.conditions.avoidance_blocked


def test_condition_parameter_validation():
    ok = lambda **kw: smm.validate_condition_parameters(ConditionParameters(**kw))[0]  # noqa: E731
    assert not ok(gb_horizon_m=0.0)
    assert not ok(lateral_width_ot_m=-0.1)
    assert not ok(overtake_zone_starts_m=[1.0])
    assert not ok(overtake_zone_starts_m=[NAN], overtake_zone_ends_m=[1.0])
    v, why = smm.validate_condition_parameters(ConditionParameters(terminal_duplicate_tolerance_m=NAN))
    assert not v and "terminal_duplicate_tolerance_m" in why
    assert not ok(closed_loop=False, overtake_allowed_everywhere=False, overtake_zone_starts_m=[8.0],
                  overtake_zone_ends_m=[2.0])
    assert ok(rejoin_width_m=0.4, global_rejoin_trigger_width_m=0.6)
    assert ok(rejoin_width_m=0.4, global_rejoin_trigger_width_m=0.4)
    assert not ok(rejoin_width_m=0.4, global_rejoin_trigger_width_m=0.3)
    assert not ok(global_rejoin_heading_dot=1.5)
    assert not ok(global_rejoin_fallback_speed_mps=-1.0)


def heading_track(psi):
    return W([cwp(i * 10.0, 0.0, psi_rad=psi) for i in range(11)])


def test_global_heading_dot_rejoin_latch_and_speed_cap():
    assert smm.global_heading_dot(25.0, 0.4, heading_track(0.4), True, 100.0) == pytest.approx(1.0, abs=1e-9)
    assert smm.global_heading_dot(25.0, math.pi, heading_track(0.0), True, 100.0) == pytest.approx(-1.0, abs=1e-9)
    assert smm.global_heading_dot(25.0, math.radians(36.0), heading_track(0.0), True, 100.0) >= 0.8
    assert smm.global_heading_dot(25.0, math.radians(38.0), heading_track(0.0), True, 100.0) < 0.8
    assert smm.global_heading_dot(NAN, 0.0, heading_track(0.0), True, 100.0) is None
    assert smm.global_heading_dot(25.0, NAN, heading_track(0.0), True, 100.0) is None
    assert smm.global_heading_dot(25.0, 0.0, heading_track(0.0), True, 0.0) is None
    assert smm.global_heading_dot(25.0, 0.0, W([]), True, 100.0) is None
    P = ConditionParameters(rejoin_width_m=0.4, global_rejoin_trigger_width_m=0.6)
    up = smm.update_global_rejoin_active
    assert not up(False, 0.45, True, P) and not up(False, -0.45, True, P) and not up(False, 0.6, True, P)
    assert up(False, 0.7, True, P) and up(False, -0.7, True, P) and up(False, 1.67, False, P)
    assert up(True, 0.45, True, P) and up(True, 0.4, True, P)
    assert not up(True, 0.39, True, P) and up(True, 0.39, False, P) and up(True, 0.0, False, P)
    assert up(True, NAN, True, ConditionParameters()) and not up(False, NAN, True, ConditionParameters())
    path = W([cwp(0.0, 0.0, vx_mps=v, ax_mps2=2.0) for v in (0.4, 1.0, 5.0)])
    capped = smm.cap_path_speed(path, 1.0)
    assert list(capped.vx_mps) == [0.4, 1.0, 1.0] and capped.ax_mps2[0] == 2.0 and capped.ax_mps2[2] == 0.0
    path = W([cwp(0.0, 0.0, vx_mps=NAN)])
    assert smm.cap_path_speed(path, 1.0).vx_mps[0] == 1.0
    path.vx_mps[0] = 5.0
    assert smm.cap_path_speed(path, NAN).vx_mps[0] == 5.0


# ======================================================================================== test_path_selector.cpp
def path_params(**kw):
    p = PathSelectorParameters(max_ot_forward_gap_m=3.0, max_fused_segment_length_m=10.0,
                               max_fused_lateral_jump_m=10.0, min_ot_unique_mapping_ratio=0.5,
                               ot_entry_blend_length_m=0.0, ot_exit_blend_length_m=0.0, ot_min_unblended_span_m=0.0,
                               ot_max_endpoint_lateral_offset_m=1000.0)
    for k, v in kw.items():
        setattr(p, k, v)
    return p


def no_blend(**kw):
    p = PathSelectorParameters(ot_entry_blend_length_m=0.0, ot_exit_blend_length_m=0.0, ot_min_unblended_span_m=0.0,
                               ot_max_endpoint_lateral_offset_m=1000.0)
    for k, v in kw.items():
        setattr(p, k, v)
    return p


def closed_global():
    w = W([pwp(0.0), pwp(2.0), pwp(4.0), pwp(6.0), pwp(8.0)])
    w.x_m[0], w.x_m[-1] = 0.0, 2.0
    return w


def av_path():
    return OT([pwp(3.9, 1.0), pwp(6.1, 1.0)])


def dense_closed_global():
    pts = []
    for i in range(10):
        a = 2.0 * math.pi * i / 10
        pts.append(pwp(0.1 * i, x_m=math.cos(a), y_m=math.sin(a)))
    dup = dict(pts[0])
    dup["s_m"] = 1.0
    return W(pts + [dup])


def avp(g, i, s, d):
    p = at(g, i)
    p.update(s_m=s, d_m=d)
    return p


def mol(*a, **kw):
    return smm.make_overtake_local_path(*a, **kw)


def molr(*a, **kw):
    return smm.make_overtake_local_path_with_reason(*a, **kw)


def test_global_local_window():
    g = closed_global()
    loc = smm.make_global_local_path(g, 4.1, 3, True)
    assert list(loc.s_m) == [4.0, 6.0, 8.0]
    assert smm.make_global_local_path(g, 5.7, 2, True).s_m[0] == 6.0
    assert list(smm.make_global_local_path(g, 8.1, 3, True).s_m) == [8.0, 0.0, 2.0]
    loc = smm.make_global_local_path(g, 7.9, 3, False)
    assert list(loc.s_m) == [8.0]
    assert smm.make_global_local_path(g, -1.5, 1, True).s_m[0] == 8.0
    assert smm.make_global_local_path(g, 18.5, 1, True).s_m[0] == 8.0
    assert smm.make_global_local_path(W([]), 0.0, 3, True) is None
    assert smm.make_global_local_path(g, NAN, 3, True) is None
    assert smm.make_global_local_path(g, 0.0, 0, True) is None
    bad = closed_global()
    bad.s_m[2] = NAN
    assert smm.make_global_local_path(bad, 0.0, 3, True) is None
    g = W([pwp(0.0), pwp(1.0), pwp(2.0), pwp(3.0)], stamp=4.5)
    g.x_m[-1], g.y_m[-1] = g.x_m[0], g.y_m[0]
    loc = smm.make_global_local_path(g, 2.0, 3, True, 0.01)
    assert list(loc.s_m) == [2.0, 0.0, 1.0] and loc.x_m[0] != loc.x_m[1] and loc.stamp == 4.5 and len(g) == 4
    g = dense_closed_global()
    g.x_m[-1] += 0.005
    loc = smm.make_global_local_path(g, 0.9, 2, True, 0.01)
    assert loc.s_m[0] == 0.9 and loc.s_m[1] == 0.0
    g = dense_closed_global()
    g.x_m[-1] += 0.02
    assert smm.make_global_local_path(g, 1.0, 1, True, 0.01).s_m[0] == 1.0


def test_overtake_fusion_mechanics():
    loc = mol(closed_global(), av_path(), 3.9, 3, True, 10.0, path_params())
    assert loc.d_m[0] == 1.0 and loc.d_m[1] == 1.0
    loc = mol(closed_global(), OT([pwp(7.9, 2.0), pwp(10.3, 2.0)]), 8.1, 3, True, 10.0, path_params())
    assert list(loc.s_m) == [8.0, 0.0, 2.0] and list(loc.d_m) == [2.0, 2.0, 0.0]
    assert mol(closed_global(), OT([pwp(5.9, 3.0)]), 6.0, 1, True, 10.0, path_params()) is None
    g, a = closed_global(), av_path()
    s0, d0, as0 = g.s_m[2], g.d_m[2], a.wpnts.s_m[0]
    assert mol(g, a, 4.0, 2, True, 10.0, path_params()) is not None
    assert g.s_m[2] == s0 and g.d_m[2] == d0 and a.wpnts.s_m[0] == as0
    assert mol(closed_global(), OTWpnts(), 0.0, 2, True, 10.0, path_params()) is None
    a = av_path()
    a.wpnts.d_m[0] = INF
    assert mol(closed_global(), a, 0.0, 2, True, 10.0, path_params()) is None
    assert mol(closed_global(), OT([pwp(1.0, 1.0)]), 0.0, 2, True, 10.0, path_params()) is None
    loc = mol(closed_global(), OT([pwp(3.8, 1.0), pwp(4.2, 2.0)]), 4.0, 1, True, 10.0, path_params())
    assert loc.s_m[0] == 4.0 and loc.d_m[0] == pytest.approx(1.5, abs=1e-9)
    assert mol(closed_global(), OT([pwp(6.1, 6.0), pwp(3.9, 4.0)]), 4.0, 2, True, 10.0, path_params()) is None
    a = OT([pwp(13.9, 1.0, x_m=3.9), pwp(14.1, 1.4, x_m=4.1)])
    loc = mol(closed_global(), a, 4.0, 1, True, 10.0, path_params())
    assert loc.s_m[0] == 4.0 and loc.d_m[0] == pytest.approx(1.2, abs=1e-9)
    assert a.wpnts.s_m[0] == 13.9 and a.wpnts.s_m[1] == 14.1


def test_overtake_continuity():
    g = dense_closed_global()
    PS = PathSelectorParameters
    assert mol(g, OT([avp(g, 2, 0.2, 0.2), avp(g, 3, 0.3, 0.2), avp(g, 4, 0.4, 0.2)]), 0.2, 4, True, 1.0,
               no_blend()) is not None
    assert mol(g, OT([avp(g, 2, 0.2, 0.2), avp(g, 8, 0.8, 0.2)]), 0.2, 4, True, 1.0, PS()) is None
    assert mol(g, OT([avp(g, 2, 0.2, 0.2), avp(g, 3, 0.3, 1.0)]), 0.2, 4, True, 1.0, PS()) is None
    disp = avp(g, 3, 0.3, 0.2)
    disp["x_m"] += 2.0
    assert mol(g, OT([avp(g, 2, 0.2, 0.2), disp]), 0.2, 4, True, 1.0, PS()) is None
    assert mol(g, OT([avp(g, 4, 0.4, 0.2), avp(g, 3, 0.3, 0.2)]), 0.3, 4, True, 1.0, PS()) is None
    assert mol(g, OT([avp(g, 8, 0.8, 0.2), avp(g, 9, 0.9, 0.2), avp(g, 0, 1.0, 0.2)]), 0.8, 4, True, 1.0,
               no_blend()) is not None
    assert mol(g, OT([avp(g, 2, 0.19, 0.2), avp(g, 2, 0.21, 0.2), avp(g, 3, 0.3, 0.2), avp(g, 4, 0.4, 0.2),
                      avp(g, 5, 0.5, 0.2)]), 0.2, 4, True, 1.0, no_blend()) is not None
    assert mol(g, OT([avp(g, 2, 0.18, 0.2), avp(g, 2, 0.20, 0.2), avp(g, 2, 0.22, 0.2), avp(g, 3, 0.3, 0.2),
                      avp(g, 4, 0.4, 0.2)]), 0.2, 4, True, 1.0, no_blend()) is not None


def phase_offset_global():
    return W([pwp(4.9 + 0.1 * i, id=i) for i in range(46)])


def phase_offset_ot():
    pts, s, d = [], 5.0, 0.0
    for _ in range(21):
        pts.append(pwp(s, d))
        s, d = s + 0.1, d + 0.03
    pts.append(pwp(7.2, 0.63))
    s, d = 7.3, 0.60
    for _ in range(21):
        pts.append(pwp(s, d))
        s, d = s + 0.1, d - 0.03
    return OT(pts)


def test_interpolation_fixes_historical_hole_and_keeps_grid():
    g = phase_offset_global()
    P = PathSelectorParameters()
    loc = mol(g, phase_offset_ot(), 4.9, len(g), False, 4.5, P)
    assert loc is not None and len(loc) == len(g)
    assert np.array_equal(loc.s_m, g.s_m) and np.array_equal(loc.id, g.id)
    assert loc.s_m[22] == pytest.approx(7.1, abs=1e-9) and loc.d_m[22] > 0.3
    assert loc.d_m[0] == 0.0 and loc.d_m[-1] == 0.0
    assert (np.abs(np.diff(loc.d_m)) <= P.max_fused_lateral_jump_m).all() and (np.diff(loc.s_m) > 0).all()


def seam_global():
    pts = [pwp(s, x_m=(s - 10.0 if s > 5.0 else s)) for s in (0.0, 0.1, 0.2, 9.7, 9.8, 9.9)]
    dup = dict(pts[0])
    dup["s_m"] = 10.0
    return W(pts + [dup])


def test_closed_loop_wrap_and_candidate_at_ego():
    a = OT([pwp(s, d, x_m=(s - 10.0 if s > 5.0 else s)) for s, d in ((9.8, 0.20), (9.9, 0.22), (0.0, 0.24),
                                                                    (0.1, 0.26))])
    loc = mol(seam_global(), a, 0.0, 6, True, 10.0, no_blend())
    assert list(loc.s_m) == [0.0, 0.1, 0.2, 9.7, 9.8, 9.9]
    assert np.allclose(loc.d_m, [0.24, 0.26, 0.0, 0.0, 0.20, 0.22], atol=1e-9)
    assert (np.abs(np.roll(loc.d_m, -1) - loc.d_m) <= 0.5).all()
    a = OT([pwp(9.9, 0.2, psi_rad=3.1), pwp(0.1, 0.4, psi_rad=-3.1)])
    c = smm.evaluate_candidate_d_at_ego(seam_global(), a, 0.0, True, 10.0, no_blend())
    assert c.candidate_d == pytest.approx(0.3, abs=1e-9) and abs(c.candidate_psi) == pytest.approx(math.pi, abs=1e-9)
    c = smm.evaluate_candidate_d_at_ego(closed_global(), av_path(), 2.0, True, 10.0, no_blend())
    assert c.candidate_d is None and c.candidate_psi is None
    a = av_path()
    a.wpnts.psi_rad[0] = NAN
    c = smm.evaluate_candidate_d_at_ego(closed_global(), a, 5.0, True, 10.0, no_blend())
    assert c.candidate_d is None and c.candidate_psi is None


def test_resolution_mismatch_and_psi_from_final_geometry():
    g = W([pwp(0.0), pwp(0.5), pwp(1.0)])
    a = OT([pwp(0.1, 0.0), pwp(0.4, 0.2), pwp(0.7, 0.4), pwp(1.0, 0.6)])
    loc = mol(g, a, 0.0, 3, False, 1.0, no_blend())
    assert loc.d_m[0] == 0.0
    assert loc.d_m[1] == pytest.approx(0.2 + (0.5 - 0.4) / (0.7 - 0.4) * (0.4 - 0.2), abs=1e-9)
    assert loc.d_m[2] == pytest.approx(0.6, abs=1e-9)
    g = W([pwp(s, x_m=-s) for s in (0.0, 0.5, 1.0)])
    a = OT([pwp(0.4, 0.1, x_m=-0.4, psi_rad=3.10), pwp(0.6, 0.1, x_m=-0.6, psi_rad=-3.10)])
    loc = mol(g, a, 0.0, 3, False, 1.0, no_blend())
    assert loc.s_m[1] == 0.5 and abs(loc.psi_rad[1]) > 3.0


def blending_global():
    return W([pwp(-0.5 + 0.1 * i, 0.0, id=i) for i in range(71)])


def blending_ot(endpoint_d):
    pts, step = [], (0.9 - endpoint_d) / 30
    s, d = 0.0, endpoint_d
    for _ in range(31):
        pts.append(pwp(s, d))
        s, d = s + 0.1, d + step
    s, d = 3.1, 0.9 - step
    for _ in range(30):
        pts.append(pwp(s, d))
        s, d = s + 0.1, d - step
    return OT(pts)


def vel_global():
    g = blending_global()
    g.vx_mps[:] = 4.0
    g.ax_mps2[:] = 0.3
    return g


def vel_ot():
    pts = []
    for i in range(61):
        s = 0.1 * i
        d = 0.5 * (1.0 - math.cos(2.0 * math.pi * s / 6.0))
        pts.append(pwp(s, d, y_m=d, vx_mps=5.0, ax_mps2=1.0))
    return OT(pts)


def test_velocity_profile():
    g, a, P = vel_global(), vel_ot(), PathSelectorParameters()
    loc = mol(g, a, -0.5, len(g), False, 7.0, P)
    i = 35
    p0, p1, p2 = (loc.x_m[i - 1], loc.y_m[i - 1]), (loc.x_m[i], loc.y_m[i]), (loc.x_m[i + 1], loc.y_m[i + 1])
    ab, bc, ac = np.subtract(p1, p0), np.subtract(p2, p1), np.subtract(p2, p0)
    k = 2.0 * (ab[0] * bc[1] - ab[1] * bc[0]) / (np.hypot(*ab) * np.hypot(*bc) * np.hypot(*ac))
    assert loc.kappa_radpm[i] == pytest.approx(k, abs=1e-12)
    assert loc.vx_mps[i] ** 2 * abs(loc.kappa_radpm[i]) <= P.ot_lateral_accel_limit_mps2 + 1e-9
    assert loc.vx_mps[i] <= 4.0
    for j in (65, 66):
        assert loc.vx_mps[j] == g.vx_mps[j] and loc.ax_mps2[j] == g.ax_mps2[j]
    loc = mol(g, a, 0.0, 66, False, 7.0, P, EgoRelativeEntryBlend(), 0.2)
    d0 = math.hypot(loc.x_m[1] - loc.x_m[0], loc.y_m[1] - loc.y_m[0])
    assert loc.vx_mps[0] > 0.2
    assert loc.vx_mps[0] ** 2 - 0.2 ** 2 <= 2.0 * P.ot_max_acceleration_mps2 * d0 + 1e-9
    for j in range(1, 60):
        dist = math.hypot(loc.x_m[j] - loc.x_m[j - 1], loc.y_m[j] - loc.y_m[j - 1])
        assert loc.vx_mps[j] ** 2 - loc.vx_mps[j - 1] ** 2 <= 2.0 * P.ot_max_acceleration_mps2 * dist + 1e-9
    assert loc.vx_mps[60] == g.vx_mps[65] and loc.ax_mps2[60] == g.ax_mps2[65]
    loc = mol(vel_global(), vel_ot(), 0.0, 66, False, 7.0, P, EgoRelativeEntryBlend(), 0.0)
    d0 = math.hypot(loc.x_m[1] - loc.x_m[0], loc.y_m[1] - loc.y_m[0])
    assert 0.0 < loc.vx_mps[0] and loc.vx_mps[0] ** 2 <= 2.0 * P.ot_max_acceleration_mps2 * d0 + 1e-9
    gp, ap = [], []
    for i in range(7):
        q = pwp(float(i), vx_mps=4.0, ax_mps2=0.25)
        gp.append(q)
        if i <= 5:
            o = dict(q)
            if i >= 4:
                o.update(y_m=1.0, d_m=1.0)
            ap.append(o)
    g2 = W(gp)
    loc = mol(g2, OT(ap), 0.0, len(g2), False, 6.0, no_blend(max_ot_forward_gap_m=1.1, max_fused_segment_length_m=2.0,
                                                               max_fused_lateral_jump_m=2.0))
    assert loc.vx_mps[0] == 4.0 and loc.vx_mps[3] < 4.0
    assert loc.vx_mps[6] == g2.vx_mps[6] and loc.ax_mps2[6] == g2.ax_mps2[6]
    out = molr(vel_global(), vel_ot(), -0.5, 10, False, 7.0, P, EgoRelativeEntryBlend(), NAN)
    assert out.local_path is None and out.failure_reason == "OT_VELOCITY_INPUT_INVALID"


def by_s(loc, s, s0=-0.5):
    return int(round((s - s0) / 0.1))


def test_spatial_blending():
    g, P = blending_global(), PathSelectorParameters()
    loc = mol(g, blending_ot(0.0), -0.5, len(g), False, 7.0, P)
    assert len(loc) == len(g)
    assert loc.d_m[by_s(loc, 0.0)] == pytest.approx(0.0, abs=1e-9)
    assert loc.d_m[by_s(loc, 6.0)] == pytest.approx(0.0, abs=1e-9)
    assert loc.d_m[by_s(loc, 3.0)] == pytest.approx(0.9, abs=1e-9)
    assert loc.d_m[by_s(loc, -0.1)] == 0.0 and loc.d_m[by_s(loc, 6.1)] == 0.0
    assert (np.abs(np.diff(loc.d_m)) <= P.max_fused_lateral_jump_m).all()
    assert (np.hypot(np.diff(loc.x_m), np.diff(loc.y_m)) <= P.max_fused_segment_length_m).all()
    loc = mol(g, blending_ot(0.1), -0.5, len(g), False, 7.0, P)
    assert loc.d_m[by_s(loc, 0.0)] == pytest.approx(0.0, abs=1e-9)
    assert 0.2 < loc.d_m[by_s(loc, 0.7)] < 0.35 and loc.d_m[by_s(loc, 3.0)] == pytest.approx(0.9, abs=1e-9)
    g21 = W([pwp(-0.5 + 0.1 * i) for i in range(21)])
    out = molr(g21, OT([pwp(0.0), pwp(0.5, 0.3), pwp(1.0)]), -0.5, len(g21), False, 2.0, P)
    assert out.local_path is None and out.failure_reason == "OT_BLEND_SPACE_INSUFFICIENT"
    out = molr(g, blending_ot(0.3), -0.5, len(g), False, 7.0, P)
    assert out.local_path is None and out.failure_reason == "OT_ENDPOINT_OFFSET_TOO_LARGE"
    g51 = W([pwp(-0.5 + 0.1 * i) for i in range(51)])
    p = PathSelectorParameters(max_ot_forward_gap_m=4.0, ot_entry_blend_length_m=1.0, ot_exit_blend_length_m=1.0,
                               ot_min_unblended_span_m=0.5, ot_max_endpoint_lateral_offset_m=1000.0)
    loc = mol(g51, OT([pwp(0.0, 1.0), pwp(4.0, 1.0)]), -0.5, len(g51), False, 5.0, p)
    assert loc.d_m[by_s(loc, 0.1)] < 0.1 and loc.d_m[by_s(loc, 0.9)] > 0.9
    # an inactive ego-relative blend changes nothing
    a = mol(g, blending_ot(0.0), -0.5, len(g), False, 7.0, P)
    b = mol(g, blending_ot(0.0), -0.5, len(g), False, 7.0, P, EgoRelativeEntryBlend())
    assert np.array_equal(a.d_m, b.d_m)


def entry_only():
    return PathSelectorParameters(max_ot_forward_gap_m=20.0, max_fused_segment_length_m=100.0,
                                  max_fused_lateral_jump_m=2.0, ot_entry_blend_length_m=0.0,
                                  ot_exit_blend_length_m=0.0, ot_min_unblended_span_m=0.0,
                                  ot_max_endpoint_lateral_offset_m=2.0)


def entry_global(svals, L, closed):
    pts = [pwp(s) for s in svals]
    if closed:
        dup = dict(pts[0])
        dup["s_m"] = L
        pts.append(dup)
    return W(pts)


def d_at(loc, s):
    i = np.nonzero(np.abs(loc.s_m - s) < 1e-9)[0]
    assert i.shape[0], "missing waypoint at s=%r" % s
    return loc.d_m[i[0]]


EGO = OvertakeFusionPolicy(True)


def test_ego_relative_entry_blend():
    g = W([pwp(-1.0 + 0.1 * i, 0.0) for i in range(41)])
    p = PathSelectorParameters(max_ot_forward_gap_m=3.5, ot_entry_blend_length_m=0.0, ot_exit_blend_length_m=0.0,
                               ot_min_unblended_span_m=0.0, ot_max_endpoint_lateral_offset_m=1000.0,
                               max_fused_lateral_jump_m=2.0)
    loc = mol(g, OT([pwp(-0.5, 1.0), pwp(2.5, 1.0)]), -1.0, len(g), False, 4.0, p, EgoRelativeEntryBlend(True, 0.0, 1.0))
    assert d_at(loc, loc.s_m[by_s(loc, 0.0, -1.0)]) == pytest.approx(0.0, abs=1e-9)
    assert loc.d_m[by_s(loc, 0.5, -1.0)] == pytest.approx(0.5, abs=1e-9)
    assert loc.d_m[by_s(loc, 1.0, -1.0)] == pytest.approx(1.0, abs=1e-9)
    L = 38.0
    g = entry_global([0.0, 28.0, 28.954, 29.054, 29.499, 29.999, 30.5, 31.0, 37.9], L, True)
    loc = mol(g, OT([pwp(28.0, 1.0), pwp(31.0, 1.0)]), 28.954, len(g), True, L, entry_only(),
              EgoRelativeEntryBlend(True, 28.999, 1.0), None, EGO)
    assert d_at(loc, 28.954) == 0.0 and 0.0 < d_at(loc, 29.054) < 0.02
    assert d_at(loc, 29.499) == pytest.approx(0.5, abs=1e-9) and d_at(loc, 29.999) == 1.0
    g = entry_global([0.0, 0.05, 0.95, 1.5, 20.0, 37.5, 37.9, 37.95], L, True)
    loc = mol(g, OT([pwp(s, 1.0) for s in (37.5, 37.9, 0.05, 0.95, 1.5)]), 37.9, len(g), True, L, entry_only(),
              EgoRelativeEntryBlend(True, 37.95, 1.0), None, EGO)
    assert d_at(loc, 37.9) == 0.0 and d_at(loc, 0.05) == pytest.approx(0.028, abs=1e-9) and d_at(loc, 0.95) == 1.0
    loc = mol(g, OT([pwp(s, 1.0) for s in (37.5, 37.9, 37.95, 0.05, 0.95, 1.5)]), 37.9, len(g), True, L, entry_only(),
              EgoRelativeEntryBlend(True, 0.05, 1.0), None, EGO)
    assert d_at(loc, 37.95) == 0.0
    g = entry_global([0.0, 0.9, 1.1, 1.5, 2.0, 3.5, 4.0], 4.0, False)
    loc = mol(g, OT([pwp(0.0, 1.0), pwp(4.0, 1.0)]), 0.0, len(g), False, 4.0, entry_only(),
              EgoRelativeEntryBlend(True, 1.0, 1.0), None, EGO)
    assert d_at(loc, 0.9) == 0.0 and d_at(loc, 1.1) == pytest.approx(0.028, abs=1e-9) and d_at(loc, 2.0) == 1.0
    g = entry_global([0.0, 9.5, 9.9, 10.0, 10.5, 11.0, 12.0, 37.9], L, True)
    loc = mol(g, OT([pwp(9.5, 1.0), pwp(12.0, 1.0)]), 9.9, len(g), True, L, entry_only(),
              EgoRelativeEntryBlend(True, 10.0, 1.0), None, EGO)
    assert d_at(loc, 9.9) == 0.0 and d_at(loc, 10.0) == 0.0
    assert d_at(loc, 10.5) == pytest.approx(0.5, abs=1e-9) and d_at(loc, 11.0) == 1.0
    g = entry_global([0.0, 1.0, 2.0, 3.0], 3.0, False)
    out = molr(g, OT([pwp(0.0, 1.0), pwp(3.0, 1.0)]), 0.0, len(g), False, 3.0, entry_only(),
               EgoRelativeEntryBlend(True, NAN, 1.0), None, EGO)
    assert out.local_path is None and out.failure_reason == "OT_ENTRY_ANCHOR_PROJECTION_FAILED"


def sqp_d(u, d0):
    return d0 if u <= 4.0 else d0 * (6.0 - u) / 2.0


def sqp_path(d0, **kw):
    return OT([pwp(0.1 * i, sqp_d(0.1 * i, d0), y_m=sqp_d(0.1 * i, d0)) for i in range(61)], **kw)


def test_ego_anchored_sqp_fusion_contract():
    g, P = blending_global(), PathSelectorParameters()
    loc = mol(g, blending_ot(0.1), -0.5, len(g), False, 7.0, P, EgoRelativeEntryBlend(), None, OvertakeFusionPolicy())
    assert loc.d_m[by_s(loc, 0.0)] == pytest.approx(0.0, abs=1e-9) and loc.d_m[by_s(loc, 0.35)] > 0.0
    assert loc.d_m[by_s(loc, 3.0)] == pytest.approx(0.9, abs=1e-9)
    out = molr(g, sqp_path(-0.7), 0.0, len(g), False, 7.0, P)
    assert out.local_path is None and out.failure_reason == "OT_ENDPOINT_OFFSET_TOO_LARGE"
    dragged = mol(g, sqp_path(-0.7), 0.0, len(g), False, 7.0,
                  PathSelectorParameters(ot_max_endpoint_lateral_offset_m=1.0, max_fused_lateral_jump_m=2.0))
    assert dragged.s_m[0] == pytest.approx(0.0, abs=1e-9) and dragged.d_m[0] == pytest.approx(0.0, abs=1e-9)
    assert dragged.d_m[3] > -0.7
    out = molr(g, sqp_path(-0.7), 0.0, len(g), False, 7.0, P, EgoRelativeEntryBlend(), None, EGO)
    assert out.failure_reason == "none"
    loc = out.local_path
    assert loc.s_m[0] == pytest.approx(0.0, abs=1e-9) and loc.d_m[0] == pytest.approx(-0.7, abs=1e-9)
    for s, d in zip(loc.s_m, loc.d_m):
        if s > 5.25 - 1e-9:
            break
        assert d == pytest.approx(sqp_d(s, -0.7), abs=1e-9)
    i55, i60 = int(round(5.5 / 0.1)), int(round(6.0 / 0.1))
    assert sqp_d(5.5, -0.7) < loc.d_m[i55] < 0.0 and loc.d_m[i60] == pytest.approx(0.0, abs=1e-9)
    assert loc.d_m[i60 + 1] == 0.0 and loc.d_m[i60 + 4] == 0.0
    fused = out.fused_global_path
    assert abs(fused.d_m[5] - fused.d_m[4]) > P.max_fused_lateral_jump_m     # the seam behind the ego
    assert (np.abs(np.diff(loc.d_m)) <= P.max_fused_lateral_jump_m).all()
    out = molr(g, sqp_path(-0.2), 0.0, 1, False, 7.0, P, EgoRelativeEntryBlend(), None, EGO)
    assert out.failure_reason == "none" and len(out.local_path) == 1
    a = sqp_path(-0.7)
    a.wpnts.d_m[20:41] += 0.6
    a.wpnts.y_m[20:41] += 0.6
    out = molr(g, a, 0.0, len(g), False, 7.0, P, EgoRelativeEntryBlend(), None, EGO)
    assert out.local_path is None and out.failure_reason == "FUSED_LATERAL_JUMP"
    short = OT([pwp(0.1 * i, -0.7 * (1.5 - 0.1 * i) / 1.5, y_m=-0.7 * (1.5 - 0.1 * i) / 1.5) for i in range(16)])
    assert molr(g, short, 0.0, len(g), False, 7.0, P).failure_reason == "OT_BLEND_SPACE_INSUFFICIENT"
    out = molr(g, short, 0.0, len(g), False, 7.0, P, EgoRelativeEntryBlend(), None, EGO)
    assert out.failure_reason == "none" and out.local_path.d_m[0] == pytest.approx(-0.7, abs=1e-9)
    a = sqp_path(-0.7)
    a.wpnts.d_m[:] -= 0.3
    a.wpnts.y_m[:] -= 0.3
    out = molr(g, a, 0.0, len(g), False, 7.0, P, EgoRelativeEntryBlend(), None, EGO)
    assert out.local_path is None and out.failure_reason == "OT_ENDPOINT_OFFSET_TOO_LARGE"


def test_closed_loop_wrap_blends_entry_and_exit():
    R = 10.0 / (2.0 * math.pi)
    pts = [pwp(10.0 * i / 100, x_m=R * math.cos(2 * math.pi * i / 100), y_m=R * math.sin(2 * math.pi * i / 100),
               id=i, vx_mps=2.0 + 0.01 * i, ax_mps2=0.1 + 0.001 * i) for i in range(100)]
    dup = dict(pts[0])
    dup.update(s_m=10.0, vx_mps=2.0 + 0.01 * 100, ax_mps2=0.1 + 0.001 * 100)
    g = W(pts + [dup])
    step, ap, s, d = 0.9 / 12, [], 8.5, 0.0
    for _ in range(13):
        ap.append((s, d))
        s, d = s + 0.1, d + step
    s, d = 9.8, 0.9 - step
    for _ in range(12):
        ap.append((s - 10.0 if s >= 10.0 else s, d))
        s, d = s + 0.1, d - step
    a = OT([pwp(s, d, x_m=R * math.cos(2 * math.pi * s / 10), y_m=R * math.sin(2 * math.pi * s / 10), vx_mps=5.0)
            for s, d in ap])
    P = PathSelectorParameters()
    loc = mol(g, a, 0.0, 100, True, 10.0, P)
    assert len(loc) == 100
    assert loc.d_m[85] == pytest.approx(0.0, abs=1e-9) and loc.d_m[97] == pytest.approx(0.9, abs=1e-9)
    assert loc.d_m[9] == pytest.approx(0.0, abs=1e-9) and loc.d_m[84] == 0.0 and loc.d_m[10] == 0.0
    for j in (85, 9, 10):
        assert loc.vx_mps[j] == g.vx_mps[j] and loc.ax_mps2[j] == g.ax_mps2[j]
    assert (np.abs(np.roll(loc.d_m, -1) - loc.d_m) <= P.max_fused_lateral_jump_m).all()
    assert (np.hypot(np.roll(loc.x_m, -1) - loc.x_m, np.roll(loc.y_m, -1) - loc.y_m)
            <= P.max_fused_segment_length_m).all()


def valid_ot_conditions():
    return Conditions(global_path_blocked=True, close_to_global_line=False, in_overtake_zone=True,
                      avoidance_available=True, avoidance_blocked=False, spline_usable=True)


def test_path_decision():
    sel = smm.select_path_for_state
    PP = path_params()
    d = sel(GB_TRACK, GB_TRACK, "global_clear", Conditions(), closed_global(), None, 4.0, 2, True, 10.0, PP)
    assert d.publish and d.final_state == GB_TRACK and not d.uses_overtake_path
    d = sel(GB_TRACK, TRAILING, "global_blocked", Conditions(), closed_global(), None, 4.0, 2, True, 10.0, PP)
    assert d.publish and d.final_state == TRAILING and not d.uses_overtake_path
    d = sel(GB_TRACK, STATIC_AVOIDANCE, "static_avoidance", valid_ot_conditions(), closed_global(), av_path(), 4.0, 2,
            True, 10.0, PP)
    assert d.publish and d.final_state == STATIC_AVOIDANCE and d.uses_overtake_path
    bad = OT([pwp(1.0, 1.0)])
    c = valid_ot_conditions()
    c.close_to_global_line = True
    d = sel(TRAILING, STATIC_AVOIDANCE, "static_spline_entry", c, closed_global(), bad, 4.0, 2, True, 10.0, PP)
    assert d.publish and d.final_state == TRAILING and not d.uses_overtake_path
    assert "static_avoidance_path_fusion_failed" in d.reason
    d = sel(STATIC_AVOIDANCE, STATIC_AVOIDANCE, "stay_static", valid_ot_conditions(), closed_global(), bad, 4.0, 2,
            True, 10.0, PP)
    assert not d.publish and d.final_state == STATIC_AVOIDANCE and "static_avoidance_path_fusion_failed" in d.reason
    d = sel(STATIC_AVOIDANCE, STATIC_AVOIDANCE, "stay_static", c, closed_global(), bad, 4.0, 2, True, 10.0, PP)
    assert d.publish and d.final_state == STATIC_AVOIDANCE and not d.uses_overtake_path
    d = sel(TRAILING, GB_TRACK, "rejoin", Conditions(), W([]), None, 4.0, 2, True, 10.0, PP)
    assert not d.publish and d.local_path is None and d.final_state == TRAILING
    tr = transition(STATIC_AVOIDANCE, TT, valid_ot_conditions(), True)
    d = sel(STATIC_AVOIDANCE, tr.next_state, tr.reason, valid_ot_conditions(), closed_global(), av_path(), 4.0, 2,
            True, 10.0, PP)
    assert d.publish and d.final_state == GB_TRACK and not d.uses_overtake_path
    d = sel(GB_TRACK, REACTIVE_RECOVERY, "stuck_recovery", Conditions(), closed_global(), None, 4.0, 2, True, 10.0, PP)
    assert d.publish and d.final_state == REACTIVE_RECOVERY and d.local_path is not None and len(d.local_path) == 0
    d = sel(TRAILING, GB_TRACK, "force_state_GB_TRACK", Conditions(), W([]), None, 4.0, 2, True, 10.0, PP)
    assert not d.publish and d.final_state == TRAILING


def test_regression_static_avoidance_stays_until_completed():
    g, a, P = blending_global(), blending_ot(0.0), PathSelectorParameters()
    c = Conditions(static_blocking=True, global_path_blocked=True, avoidance_available=True, spline_usable=True,
                   static_avoidance_entry_speed_ready=True, close_to_global_line=False)
    r1 = transition(GB_TRACK, H2H, c, True)
    assert r1.next_state == TRAILING and r1.trailing_reason == smm.TR_STATIC
    r2 = transition(TRAILING, H2H, c, True, smm.TR_STATIC)
    assert r2.next_state == STATIC_AVOIDANCE
    d = smm.select_path_for_state(TRAILING, r2.next_state, r2.reason, c, g, a, 0.0, len(g), False, 7.0, P, r2.cause)
    assert d.publish and d.final_state == STATIC_AVOIDANCE and d.uses_overtake_path
    ctx = smm.begin_overtake_context(OvertakeEntryRequest(0.0, float(a.wpnts.s_m[-1]), False, 7.0, 0.30))
    assert ctx is not None and not ctx.completed
    ctx, _ = smm.advance_overtake_context(ctx, 2.0)
    assert not ctx.completed
    mc = copy.copy(c)
    mc.global_path_blocked, mc.close_to_global_line, mc.close_to_global_for_overtake = False, True, True
    mc.overtake_path_completed, mc.active_overtake_context_valid = ctx.completed, True
    r = transition(STATIC_AVOIDANCE, H2H, mc, True)
    assert r.next_state == STATIC_AVOIDANCE and r.reason == "stay_static_avoidance"
    d = smm.select_path_for_state(STATIC_AVOIDANCE, r.next_state, r.reason, mc, g, a, 2.0, len(g), False, 7.0, P,
                                  r.cause)
    assert d.publish and d.final_state == STATIC_AVOIDANCE and d.uses_overtake_path
    ctx, _ = smm.advance_overtake_context(ctx, 0.0 + ctx.required_progress_m)
    assert ctx.completed
    mc.overtake_path_completed = True
    r = transition(STATIC_AVOIDANCE, H2H, mc, True)
    assert r.next_state == GB_TRACK and r.cause == Cause.STATIC_AVOIDANCE_COMPLETED_GLOBAL_REJOIN
    d = smm.select_path_for_state(STATIC_AVOIDANCE, r.next_state, r.reason, mc, g, a, ctx.required_progress_m,
                                  len(g), False, 7.0, P, r.cause)
    assert d.publish and d.final_state == GB_TRACK and not d.uses_overtake_path


def test_path_parameter_validation_and_rejoin_only_fusion():
    ok = lambda **kw: smm.validate_path_selector_parameters(PathSelectorParameters(**kw))  # noqa: E731
    v, why = ok(max_ot_forward_gap_m=NAN)
    assert not v and "max_ot_forward_gap_m" in why
    assert not ok(min_ot_unique_mapping_ratio=0.0)[0] and not ok(ot_lateral_accel_limit_mps2=0.0)[0]
    assert not ok(ot_max_acceleration_mps2=INF)[0] and not ok(ot_curvature_epsilon_radpm=-0.01)[0]
    g = blending_global()
    P = PathSelectorParameters(ot_max_endpoint_lateral_offset_m=1.0, max_fused_lateral_jump_m=2.0)
    rj = sqp_path(1.2, ot_side="none", ot_line="rejoin")
    out = molr(g, rj, 0.0, len(g), False, 7.0, P, EgoRelativeEntryBlend(), None, EGO)
    assert out.failure_reason == "none" and out.local_path.d_m[0] == pytest.approx(1.2, abs=1e-9)
    out = molr(g, rj, 0.0, len(g), False, 7.0, P, EgoRelativeEntryBlend(), None, OvertakeFusionPolicy())
    assert out.local_path is None and out.failure_reason == "OT_ENDPOINT_OFFSET_TOO_LARGE"
    rj2 = sqp_path(1.2, ot_line="rejoin")
    rj2.wpnts.d_m[:] += 1.4
    rj2.wpnts.y_m[:] = rj2.wpnts.d_m
    out = molr(g, rj2, 0.0, len(g), False, 7.0, PathSelectorParameters(ot_max_endpoint_lateral_offset_m=1.0,
                                                                       max_fused_lateral_jump_m=5.0),
               EgoRelativeEntryBlend(), None, EGO)
    assert out.local_path is None and out.failure_reason == "OT_ENDPOINT_OFFSET_TOO_LARGE"
    c = smm.evaluate_candidate_d_at_ego(g, rj, 2.0, False, 7.0, path_params())
    assert c.candidate_d == pytest.approx(1.2, abs=1e-9) and abs(c.candidate_d - 0.05) > 1.0
    c = smm.evaluate_candidate_d_at_ego(g, rj, 6.4, False, 7.0, path_params())
    assert c.candidate_d is None and c.failure_reason == "OT_ENTRY_EGO_OUTSIDE_SUPPORT"


# ======================================================================================== observability / overtake context
def test_diagnostic_level_and_state_colours():
    lvl = smm.diagnostic_level
    assert lvl(False, False, False, TT, False, Conditions()) == smm.DIAG_ERROR
    assert lvl(True, True, False, H2H, True, Conditions(static_blocking=True)) == smm.DIAG_WARN
    assert lvl(True, True, False, H2H, True, Conditions(static_blocking=True, spline_usable=True)) == smm.DIAG_OK
    assert lvl(True, True, False, TT, False, Conditions()) == smm.DIAG_OK          # REACTIVE_RECOVERY is not degraded
    assert lvl(True, False, True, TT, False, Conditions()) == smm.DIAG_ERROR
    assert smm.STATE_COLORS[GB_TRACK] == (0.0, 1.0, 0.0) and smm.STATE_COLORS[TRAILING] == (0.0, 0.0, 1.0)
    assert smm.STATE_COLORS[STATIC_AVOIDANCE] == (1.0, 1.0, 0.0)
    assert smm.STATE_COLORS[REACTIVE_RECOVERY] == (1.0, 0.0, 1.0)


def test_overtake_context():
    assert smm.validate_overtake_parameters(OvertakeParameters())[0]
    assert not smm.validate_overtake_parameters(OvertakeParameters(overtake_completion_margin_m=NAN))[0]
    assert not smm.validate_overtake_parameters(OvertakeParameters(overtake_entry_transition_length_m=-0.1))[0]
    q = OvertakeEntryRequest(8.0, 10.0, False, 100.0, 0.30)
    c = smm.begin_overtake_context(q)
    assert c.required_progress_m == pytest.approx(2.30, abs=1e-9) and not c.completed
    u, _ = smm.advance_overtake_context(c, 8.0 + 2.29)
    assert u.accumulated_progress_m == pytest.approx(2.29, abs=1e-9) and not u.completed
    u, _ = smm.advance_overtake_context(c, 8.0 + 2.30)
    assert u.accumulated_progress_m == pytest.approx(2.30, abs=1e-9) and u.completed
    q = OvertakeEntryRequest(9.0, 0.5, True, 10.0, 0.30)
    c = smm.begin_overtake_context(q)
    assert c.required_progress_m == pytest.approx(1.8, abs=1e-9)
    c, _ = smm.advance_overtake_context(c, 9.9)
    assert c.accumulated_progress_m == pytest.approx(0.9, abs=1e-9)
    c, _ = smm.advance_overtake_context(c, 0.05)
    assert c.accumulated_progress_m == pytest.approx(1.05, abs=1e-9) and c.accumulated_progress_m < 10.0
    c = smm.begin_overtake_context(OvertakeEntryRequest(0.0, 8.0, True, 10.0, 0.0))
    c, _ = smm.advance_overtake_context(c, 5.0)
    before = c.accumulated_progress_m
    c, _ = smm.advance_overtake_context(c, 4.99)
    assert c.accumulated_progress_m == pytest.approx(before, abs=1e-9)
    c = smm.begin_overtake_context(OvertakeEntryRequest(0.0, 5.0, False, 100.0, 0.0))
    u, ignored = smm.advance_overtake_context(c, NAN)
    assert ignored and u.accumulated_progress_m == c.accumulated_progress_m
    assert smm.begin_overtake_context(OvertakeEntryRequest(5.0, 4.0, False, 100.0, 0.30)) is None
    c = smm.begin_overtake_context(OvertakeEntryRequest(2.0, 5.0, False, 100.0, 0.30, "", True, 2.0))
    for s in (2.3, 2.7, 3.5, 4.9):
        c, _ = smm.advance_overtake_context(c, s)
        assert c.entry_blend_active and c.entry_blend_anchor_s == 2.0
    d0 = smm.OvertakeContext()
    assert not d0.active and not d0.completed and not d0.entry_blend_active
    E = smm.evaluate_overtake_entry_transition
    d = E(0.05, 0.0, None, OvertakeParameters())
    assert not d.reject and not d.blend_active and d.entry_lateral_mismatch_m == pytest.approx(0.05, abs=1e-9)
    d = E(0.0501, 0.0, None, OvertakeParameters())
    assert not d.reject and d.blend_active
    d = E(NAN, 0.0, None, OvertakeParameters())
    assert d.reject and d.reason == "OT_ENTRY_INTERPOLATION_FAILED"
    d = E(0.5, 0.0, 1.30, OvertakeParameters())
    assert not d.reject and d.blend_active
    d = E(0.5, 0.0, math.nextafter(1.30, 0.0), OvertakeParameters())
    assert d.reject and d.reason == "OT_ENTRY_TRANSITION_SPACE_INSUFFICIENT"
    d = E(0.5, 0.0, None, OvertakeParameters())
    assert not d.reject and d.blend_active


# ======================================================================================== stuck / recovery / readiness
def sin_(t, speed, s, present=True, oid=7):
    return StuckInput(now_s=t, ego_speed_mps=speed, ego_s=s, track_length_m=10.0, closed_loop=True,
                      cause=smm.STUCK_OPPONENT, obstacle_present=present, obstacle_id=oid)


def test_stuck_detector():
    P = StuckParameters()
    det = StuckDetector()
    r = None
    for k in range(32):
        r = det.update(sin_(k / 10.0, 0.0, 1.05), P)
        if k == 20:
            assert not r.stuck
    assert r.stuck
    det = StuckDetector()
    for k in range(21):
        det.update(sin_(k / 10.0, 0.0, 1.0), P)
    assert not det.update(sin_(2.1, 1.0, 1.5), P).stuck
    for k in range(22, 51):
        r = det.update(sin_(k / 10.0, 0.0, 1.5), P)
    assert not r.stuck
    det = StuckDetector()
    for k in range(32):
        r = det.update(sin_(k / 10.0, 0.0, math.fmod(9.9 + 0.02 * k, 10.0)), P)
    assert r.progress_m > P.progress_epsilon_m and not r.stuck
    det = StuckDetector()
    for k in range(21):
        det.update(sin_(k / 10.0, 0.0, 1.0), P)
    drop = sin_(2.2, 0.0, 1.0, present=False)
    drop.cause = smm.STUCK_NONE
    assert det.update(drop, P).obstacle_persistent
    for k in range(23, 32):
        r = det.update(sin_(k / 10.0, 0.0, 1.0), P)
    assert r.stuck
    det = StuckDetector()
    for k in range(32):
        det.update(sin_(k / 10.0, 0.0, 1.0), P)
    assert not det.update(sin_(3.2, 0.0, 1.0, oid=8), P).stuck
    det = StuckDetector()
    for k in range(21):
        det.update(sin_(k / 10.0, 0.0, 1.0), P)
    r = det.update(sin_(2.4, 0.0, 1.0), P)
    assert not r.stuck and not r.progress_window_ready and r.low_motion_duration_s == 0.0


def test_recovery_rejoin():
    g = W([dict(s_m=float(i), psi_rad=0.0, x_m=float(i)) for i in range(11)])
    P = RecoveryRejoinParameters()
    f = smm.recovery_rejoin_frame_satisfied
    assert f(1.0, 0.05, 1.0, 0.0, 0.9, 10.0, True, True, g, True, P)
    assert not f(1.0, 0.05, 1.0, 3.14, 0.9, 10.0, True, True, g, True, P)
    assert not f(1.0, 0.05, 1.0, 0.0, 1.2, 10.0, True, True, g, True, P)
    assert not f(1.0, 0.05, 1.0, 0.0, 0.9, 10.0, True, False, g, True, P)
    assert not f(1.0, 0.05, 1.0, 0.0, 0.9, 10.0, False, True, g, True, P)
    assert not f(1.0, 0.9, 1.0, 0.0, 0.9, 10.0, True, True, g, True, P)
    n, ready = smm.update_rejoin_debounce(0, True, 3)
    assert not ready
    n, ready = smm.update_rejoin_debounce(n, True, 3)
    assert not ready
    n, ready = smm.update_rejoin_debounce(n, True, 3)
    assert ready and smm.update_rejoin_debounce(2, False, 3)[0] == 0
    assert smm.validate_recovery_rejoin_parameters(P)[0] and P.minimum_duration_s == 0.5
    assert not smm.validate_recovery_rejoin_parameters(RecoveryRejoinParameters(minimum_duration_s=-1.0))[0]
    assert not smm.validate_recovery_rejoin_parameters(RecoveryRejoinParameters(rejoin_debounce_frames=0))[0]


def test_input_readiness():
    to = smm.InputTimeouts()
    base = dict(have_global_waypoints=True, have_usable_global_waypoint=True, have_frenet_odom=True, ego_s=1.0,
                ego_d=0.0, global_age_s=0.1, frenet_age_s=0.05)
    R = lambda mode, **kw: smm.evaluate_readiness(mode, smm.InputStatus(**{**base, **kw}), to)  # noqa: E731
    assert R(TT) == (True, "inputs_ready")
    assert R(TT, have_obstacles=False)[0]
    assert R(H2H) == (False, "waiting_for_obstacles")
    assert R(H2H, have_obstacles=True, obstacle_age_s=0.1)[0]                  # an empty obstacle array is enough
    assert R(H2H, have_obstacles=True, obstacle_age_s=0.1, global_age_s=1.1) == (False, "stale_global_waypoints")
    assert R(H2H, have_obstacles=True, obstacle_age_s=0.1, frenet_age_s=0.21) == (False, "stale_frenet_odom")
    assert R(H2H, have_obstacles=True, obstacle_age_s=0.6) == (False, "stale_obstacles")
    assert R(TT, have_obstacles=True, obstacle_age_s=0.6)[0]
    assert R(H2H, have_obstacles=True, obstacle_age_s=0.1, have_avoidance_path_message=False)[0]
    assert R(TT, ego_s=NAN) == (False, "invalid_ego_frenet")
    assert R(TT, have_usable_global_waypoint=False) == (False, "invalid_or_empty_global_waypoints")
    assert smm.evaluate_readiness(TT, smm.InputStatus(), to) == (False, "waiting_for_global_waypoints")


# ======================================================================================== the node (launch tests)
LT_L, LT_SP = 10.0, 0.25
LT_R = LT_L / (2.0 * math.pi)
LAUNCH_PARAMS = {
    "mode": "head_to_head", "enable_static_avoidance": True, "publish_rate_hz": 40.0, "n_local_waypoints": 20,
    "closed_loop": True, "global_path_timeout_s": 1.0, "frenet_timeout_s": 0.5, "obstacle_timeout_s": 0.5,
    "static_avoidance_entry_speed_mps": 3.0, "avoidance_ttl_s": 0.5, "spline_switch_hysteresis_s": 0.0,
    "gb_horizon_m": 3.0, "lateral_width_gb_m": 0.5, "overtaking_horizon_m": 3.0, "max_fused_segment_length_m": 2.0,
    "max_fused_lateral_jump_m": 1.5, "ot_max_endpoint_lateral_offset_m": 0.2,
    "overtake_entry_lateral_tolerance_m": 0.10, "stuck_speed_threshold_mps": 0.1, "stuck_progress_window_s": 0.2,
    "stuck_progress_epsilon_m": 0.05, "stuck_duration_s": 0.35, "obstacle_dropout_grace_s": 0.1,
    "recovery_minimum_duration_s": 0.4, "recovery_rejoin_debounce_frames": 3,
    "recovery_rejoin_lateral_tolerance_m": 0.2, "recovery_rejoin_minimum_heading_dot": 0.90,
    "publish_debug_markers": False}


def lt_wp(s, d, i):
    a = 2.0 * math.pi * (s % LT_L) / LT_L
    r = LT_R + d
    return dict(id=i, s_m=s, d_m=d, x_m=r * math.cos(a), y_m=r * math.sin(a), psi_rad=a + math.pi / 2.0,
                kappa_radpm=1.0 / r, vx_mps=2.0, d_left=2.0, d_right=2.0)


def lt_global(stamp):
    pts = [lt_wp(i * LT_SP, 0.0, i) for i in range(40)]
    term = dict(pts[0])
    term.update(s_m=LT_L, id=40)
    return W(pts + [term], stamp=stamp)


def lt_avoid(valid):
    if not valid:
        return OTWpnts(ot_side="left", ot_line="static_test")
    return OT([lt_wp(1.0 + i * LT_SP, 0.8 * math.sin(math.pi * i / 8.0), 100 + i) for i in range(9)],
              ot_side="left", ot_line="static_test")


def lt_obs(kind=None, s=2.0, d=0.0):
    a = ObstacleArray()
    if kind is not None:
        a.obstacles.append(Obstacle(id=7 if kind == "opponent" else 9, s_center=s, s_start=s - 0.1, s_end=s + 0.1,
                                    d_center=d, d_right=d - 0.1, d_left=d + 0.1, size=0.2, vs=0.0,
                                    is_static=kind == "static", is_visible=True))
    return a


def lt_odom(s, d=0.0, speed=1.0, yaw_off=0.0):
    yaw = 2.0 * math.pi * (s % LT_L) / LT_L + math.pi / 2.0 + yaw_off
    return FrenetOdom(s=s, d=d, vs=speed), Odom(yaw=yaw)


class LaunchRig:
    """test_state_machine_node_launch.py on sim time: inputs re-published every 25 ms tick, then the timer"""

    def __init__(self, params=LAUNCH_PARAMS):
        self.sm = StateMachine(params=params, race_launch=False)
        self.t = 0.0
        self.states, self.locals, self.targets = [], [], []

    def tick(self, ego, obstacles, avoidance, map_ego=None, publish_avoidance=True):
        self.t += 0.025
        t = self.t
        fo, mo = ego
        if map_ego is not None:
            mo = map_ego[1]
        self.sm.on_global_waypoints(lt_global(t), t)
        self.sm.on_frenet_odom(replace_stamp(fo, t), t)
        self.sm.on_map_odom(replace_stamp(mo, t), t)
        self.sm.on_obstacles(replace_stamp(obstacles, t), t)
        if publish_avoidance:
            self.sm.on_avoidance(replace_stamp(avoidance, t), t)
        st, loc, tr = self.sm.step(t)
        if loc is not None:
            self.states.append(st)
            self.locals.append(loc)
            self.targets.append(tr)
        return st

    def pump(self, duration, *a, **kw):
        for _ in range(int(round(duration / 0.025))):
            self.tick(*a, **kw)

    def wait_for_state(self, expected, *a, timeout=2.0, **kw):
        for _ in range(int(round(timeout / 0.025))):
            if self.tick(*a, **kw) == expected and self.sm.diag.published:
                return
        pytest.fail("expected %s, last states=%s, diag=%s" % (expected, self.states[-10:], self.sm.diag))


def replace_stamp(m, t):
    m = copy.copy(m)
    m.stamp = t
    return m


def test_launch_required_transition_scenarios():
    rig = LaunchRig()
    empty, invalid, valid = lt_obs(), lt_avoid(False), lt_avoid(True)
    rig.wait_for_state(GB_TRACK, lt_odom(1.0), empty, invalid)

    static = lt_obs("static", 2.0)
    rig.wait_for_state(TRAILING, lt_odom(1.0, speed=6.0), static, invalid)
    rig.pump(0.1, lt_odom(1.0, speed=6.0), static, invalid)
    tgt = [t.obstacles[0] for t in rig.targets[-10:] if t.obstacles]
    assert tgt and tgt[-1].id == 9 and tgt[-1].is_static
    assert (tgt[-1].s_start, tgt[-1].s_center, tgt[-1].s_end, tgt[-1].vs) == pytest.approx((1.9, 2.0, 2.1, 0.0))

    rig.pump(0.2, lt_odom(1.0, speed=4.0), static, valid)                    # usable spline, too fast
    assert rig.states[-1] == TRAILING
    rig.wait_for_state(STATIC_AVOIDANCE, lt_odom(1.0, speed=2.9), static, valid)
    assert any(len(p) for p in rig.locals[-5:])

    rig.wait_for_state(GB_TRACK, lt_odom(3.5), empty, valid)                 # completion + rejoin + clear

    both = lt_obs("static", 2.0)
    both.obstacles.append(lt_obs("opponent", 1.25, d=0.3).obstacles[0])
    start = len(rig.targets)
    rig.wait_for_state(TRAILING, lt_odom(1.0, speed=4.0), both, valid)
    rig.wait_for_state(STATIC_AVOIDANCE, lt_odom(1.0, speed=2.9), both, valid)
    rig.pump(0.1, lt_odom(1.0, speed=2.9), both, valid)
    d = rig.sm.diag
    assert d.conditions.opponent_blocking and d.conditions.static_blocking
    assert d.conditions.avoidance_opponent_blocking and d.conditions.spline_usable
    assert d.last_transition_reason == "static_spline_usable_at_entry_speed"
    assert d.selected_path_source == "STATIC_AVOIDANCE_FUSED"
    assert any(len(p) for p in rig.locals[-5:])
    av_tgt = [t.obstacles[0] for t in rig.targets[start:] if len(t.obstacles) == 1]
    assert av_tgt and av_tgt[-1].id == 7 and not av_tgt[-1].is_static

    outside = lt_obs("static", 2.0)
    outside.obstacles.append(lt_obs("opponent", 1.25, d=1.0).obstacles[0])
    rig.pump(0.2, lt_odom(1.0, speed=2.9), outside, valid)
    assert not rig.targets[-1].obstacles
    assert rig.sm.diag.current_state == STATIC_AVOIDANCE and not rig.sm.diag.conditions.avoidance_opponent_blocking
    assert rig.sm.diag.selected_path_source == "STATIC_AVOIDANCE_FUSED"
    rig.wait_for_state(GB_TRACK, lt_odom(3.5), empty, valid)

    opp = lt_obs("opponent", 4.5)
    stopped = lt_odom(3.5, speed=0.0)
    rig.wait_for_state(TRAILING, stopped, opp, invalid)
    rig.pump(0.2, stopped, opp, invalid)
    assert rig.states[-1] == TRAILING
    tgt = [t.obstacles[0] for t in rig.targets[-10:] if t.obstacles]
    assert tgt and tgt[-1].id == 7 and not tgt[-1].is_static

    rig.wait_for_state(REACTIVE_RECOVERY, stopped, opp, invalid, timeout=2.0)
    rig.pump(0.1, stopped, opp, invalid)
    assert any(len(p) == 0 for p in rig.locals[-5:])
    ready = lt_odom(3.5, speed=0.5)
    rig.pump(0.2, ready, empty, invalid)
    assert rig.states[-1] == REACTIVE_RECOVERY                               # minimum dwell
    rig.wait_for_state(GB_TRACK, ready, empty, invalid)

    static = lt_obs("static", 2.0)
    rig.wait_for_state(STATIC_AVOIDANCE, lt_odom(1.0), static, valid)
    stopped = lt_odom(1.0, speed=0.0)
    rig.wait_for_state(REACTIVE_RECOVERY, stopped, static, invalid, timeout=3.0)

    rig.pump(0.6, lt_odom(1.0), static, valid, publish_avoidance=False)
    assert rig.states[-1] == REACTIVE_RECOVERY
    impossible = lt_avoid(True)
    impossible.wpnts.x_m[4] += 100.0
    rig.pump(0.15, lt_odom(1.0), static, impossible)
    assert rig.states[-1] == REACTIVE_RECOVERY
    rig.pump(0.15, lt_odom(1.0, d=-0.101), static, valid)
    assert rig.states[-1] == REACTIVE_RECOVERY
    rig.pump(0.15, lt_odom(1.0, d=-0.1), static, valid, map_ego=lt_odom(1.0, d=-0.1, yaw_off=math.acos(0.89)))
    assert rig.states[-1] == REACTIVE_RECOVERY
    rig.pump(0.15, lt_odom(1.0, d=-0.1, speed=-0.051), static, valid)
    assert rig.states[-1] == REACTIVE_RECOVERY
    rig.wait_for_state(STATIC_AVOIDANCE, lt_odom(1.0, d=-0.1, speed=-0.05), static, valid, timeout=0.5,
                       map_ego=lt_odom(1.0, d=-0.1, speed=-0.05, yaw_off=math.acos(0.90)))
    rig.pump(0.55, lt_odom(1.0, d=-0.1, speed=1.0), static, valid,
             map_ego=lt_odom(1.0, d=-0.1, speed=1.0, yaw_off=math.acos(0.90)))
    assert any(len(p) for p in rig.locals[-10:])
    assert rig.sm.diag.last_transition_reason == "recovery_sqp_aligned_static_avoidance"
    assert rig.sm.diag.entry_lateral_mismatch_m <= 0.10
    rig.wait_for_state(GB_TRACK, lt_odom(1.0, speed=0.5), empty, invalid)


def test_launch_timetrials_ignores_obstacles_and_ot():
    p = dict(mode="timetrials", enable_static_avoidance=True, publish_rate_hz=40.0, n_local_waypoints=20,
             closed_loop=True, global_path_timeout_s=2.0, frenet_timeout_s=1.0, obstacle_timeout_s=1.0,
             avoidance_ttl_s=1.0, max_fused_segment_length_m=1.5, max_fused_lateral_jump_m=1.2,
             ot_global_match_tolerance_m=0.13, publish_debug_markers=False)
    sm = StateMachine(params=p, race_launch=False)
    many = ObstacleArray(obstacles=[Obstacle(id=i, s_center=2.0 + 0.01 * i, s_start=2.0, s_end=2.2, d_center=0.0,
                                             is_static=bool(i % 2)) for i in range(200)])
    n = 0
    for k in range(60):
        t = 0.025 * (k + 1)
        sm.update(t, global_waypoints=lt_global(t), frenet_odom=FrenetOdom(t, 2.0, 0.0, 2.0, 0.0),
                  obstacles=many if k % 2 else None, avoidance=lt_avoid(True))
        st, loc, tr = sm.step(t)
        assert st == GB_TRACK and loc is not None and not tr.obstacles and (np.abs(loc.d_m) < 1e-6).all()
        assert (np.hypot(np.diff(loc.x_m), np.diff(loc.y_m)) > 1e-6).all()     # terminal duplicate not emitted
        n += 1
    assert n == 60
    # timetrials does not need obstacles at all
    sm = StateMachine(params=p, race_launch=False)
    sm.update(0.1, global_waypoints=lt_global(0.1), frenet_odom=FrenetOdom(0.1, 2.0, 0.0, 2.0, 0.0))
    assert sm.step(0.1)[1] is not None


# ======================================================================================== the node on allright + race YAML
@pytest.fixture(scope="module")
def track():
    g = read_wpnt_csv("allright_global_trajectory.csv")
    g.stamp = 5.0                                    # the path epoch
    return g, FrenetConverter(g)


class Race:
    """StateMachine with config/state_machine.yaml + sqp_planning.launch.py overrides, fed at 40 Hz"""

    def __init__(self, track, **overrides):
        self.g, self.fc = track
        self.sm = StateMachine(overrides=overrides or None)
        self.L = smm.calculate_track_length(self.g, True)
        self.k = 0

    def psi_at(self, s):
        i = int(np.argmin(np.abs(self.g.s_m - s)))
        return float(self.g.psi_rad[i])

    def tick(self, s, d=0.0, v=2.0, obstacles=(), avoidance=None, yaw_off=0.0, feed=True, frenet_stamp=None, t=None):
        self.k += 1
        t = self.k * 0.025 if t is None else t
        if feed:
            s = s % self.L
            self.sm.update(t, global_waypoints=self.g,
                           frenet_odom=FrenetOdom(self.g.stamp if frenet_stamp is None else frenet_stamp, s, d, v, 0.0),
                           map_odom=Odom(t, 0.0, 0.0, self.psi_at(s) + yaw_off),
                           obstacles=ObstacleArray(t, list(obstacles)), avoidance=avoidance)
        return self.sm.step(t)

    def box(self, s, d=0.0, oid=3, static=True):
        s = s % self.L
        return Obstacle(id=oid, s_center=s, s_start=(s - 0.1) % self.L, s_end=(s + 0.1) % self.L, d_center=d,
                        d_left=d + 0.1, d_right=d - 0.1, size=0.2, is_static=static, is_visible=True)

    def sqp(self, s0, length=6.0, amp=0.5, d0=0.0, stamp=None):
        """an ego-anchored SQP-like path: from d0 at s0, a smooth bump of `amp`, back to d=0 at s0+length"""
        u = np.round(np.arange(0.0, length + 1e-9, 0.1), 10)
        d = d0 * (1.0 - u / length) + amp * np.sin(np.pi * u / length) ** 2
        s = s0 + u
        x, y = self.fc.cartesian(s, d)
        psi = np.array([self.psi_at(si % self.L) for si in s])
        vx = np.interp(s % self.L, self.g.s_m, self.g.vx_mps) * 0.9
        w = Wpnts.from_columns(s_m=s % self.L, d_m=d, x_m=x, y_m=y, psi_rad=psi, vx_mps=vx,
                               d_left=np.full(u.shape, 0.5), d_right=np.full(u.shape, 0.5))
        return OTWpnts(stamp=0.0, ot_side="left", ot_line="sqp", wpnts=w), u, d


def test_race_params_and_gb_track_window(track):
    r = Race(track)
    P = r.sm.params
    assert P["mode"] == "head_to_head" and P["avoidance_entry_is_ego_anchored"] is True
    assert P["global_waypoints_topic"] == "/global_waypoints_scaled"
    assert P["frenet_odom_topic"] == "/car_state/frenet/odom_path_synchronized"
    assert P["require_path_epoch_sync"] is True and P["n_local_waypoints"] == 80
    assert r.sm.cp.gb_horizon_m == 9.0 and r.sm.cp.lateral_width_gb_m == 0.40 and r.sm.cp.obstacle_pass_margin_m == 0.30
    assert r.sm.cp.rejoin_width_m == 0.4 and r.sm.static_avoidance_entry_speed_mps == 10.0
    assert r.sm.pp.ot_lateral_accel_limit_mps2 == 9.0 and r.sm.pp.ot_max_acceleration_mps2 == 5.5
    assert r.sm.pp.ot_exit_blend_length_m == 0.75 and r.sm.rp.rejoin_debounce_frames == 12
    g = r.g
    for s in (3.0, 20.0, 42.7):
        st, loc, tr = r.tick(s)
        assert st == GB_TRACK and len(loc) == 80 and not tr.obstacles
        i0 = int(np.argmin(np.minimum(np.abs(g.s_m - s), r.L - np.abs(g.s_m - s))))
        idx = (i0 + np.arange(80)) % len(g)
        for k in WPNT_FIELDS:
            assert np.array_equal(getattr(loc, k), getattr(g, k)[idx])
        assert loc.stamp == pytest.approx(r.k * 0.025)
        assert r.sm.diag.selected_path_source == "GLOBAL" and r.sm.diag.blocker_kind == "NONE"


def test_race_epoch_sync_and_stale_inputs(track):
    r = Race(track)
    st, loc, tr = r.tick(3.0, frenet_stamp=6.0)          # odom not of this path epoch: the pair stays pending
    assert loc is None and r.sm.diag.readiness_reason == "waiting_for_global_waypoints"
    assert r.sm._global is None and r.sm._pending_global is r.g
    assert r.tick(3.0)[1] is not None                     # synchronized odom activates the pair
    # an odom of another epoch is held back; the accepted one ages out (frenet_timeout_s 0.2)
    for _ in range(9):
        st, loc, tr = r.tick(3.0, frenet_stamp=6.0)
    assert loc is None and r.sm.diag.failure_reason == "stale_frenet_odom"
    assert r.tick(3.0)[1] is not None
    # frenet goes stale (age > 0.2 s; exactly 0.2 s is still fresh) -> nothing published, state kept
    for _ in range(8):
        st, loc, tr = r.tick(3.0, feed=False)
    assert loc is not None
    st, loc, tr = r.tick(3.0, feed=False)
    assert loc is None and tr is None and st == GB_TRACK and r.sm.diag.failure_reason == "stale_frenet_odom"
    assert r.tick(3.0)[1] is not None
    # obstacles go stale (0.5 s) in head_to_head
    r.sm.on_global_waypoints(r.g, (r.k + 1) * 0.025)
    for j in range(25):
        t = (r.k + 1) * 0.025
        r.sm.on_frenet_odom(FrenetOdom(r.g.stamp, 3.0, 0.0, 2.0, 0.0), t)
        r.sm.on_global_waypoints(r.g, t)
        st, loc, tr = r.tick(3.0, feed=False, t=t)
    assert loc is None and r.sm.diag.failure_reason == "stale_obstacles"
    # a new path epoch is activated only together with an odom of that epoch
    g2 = copy.copy(r.g)
    g2.stamp = 7.0
    t = (r.k + 1) * 0.025
    r.sm.on_global_waypoints(g2, t)
    assert r.sm._global is r.g and r.sm._pending_global is g2
    r.sm.on_frenet_odom(FrenetOdom(7.0, 3.0, 0.0, 2.0, 0.0), t)
    assert r.sm._global is g2 and r.sm._frenet.stamp == 7.0


def test_race_timetrials_always_global(track):
    r = Race(track, mode="timetrials")
    ot, _, _ = r.sqp(2.8)
    for k in range(40):
        st, loc, tr = r.tick(3.0 + 0.05 * k, v=0.0, obstacles=[r.box(6.0)], avoidance=ot)
        assert st == GB_TRACK and loc is not None and not tr.obstacles and (loc.d_m == 0.0).all()


def test_race_blocking_corridor_and_trailing_target(track):
    r = Race(track)
    ego = 10.0
    cases = [(ego + 5.0, 0.30, True), (ego + 5.0, -0.39, True), (ego + 5.0, 0.40, False), (ego + 5.0, 0.45, False),
             (ego + 9.0 + 0.1, 0.0, True),         # s_start = ego + 9.0 -> inside the 9 m horizon (inclusive)
             (ego + 9.2, 0.0, False), (ego - 0.3, 0.0, True), (ego - 0.45, 0.0, False)]
    for s, d, blocking in cases:
        r.sm.reset()
        st, loc, tr = r.tick(ego, obstacles=[r.box(s, d)])
        assert (st == TRAILING) == blocking, (s - ego, d)
        assert r.sm.diag.conditions.static_blocking == blocking
        if blocking:
            assert r.sm.diag.blocker_kind == "STATIC" and len(tr.obstacles) == 1 and tr.obstacles[0].id == 3
            assert r.sm.diag.trailing_reason == smm.TR_STATIC and r.sm.diag.trailing_target_kind == "STATIC"
            assert np.array_equal(loc.d_m, np.zeros(80))           # TRAILING follows the global window
    # opponent: trailing while it blocks, back to global when it is gone
    r.sm.reset()
    st, _, tr = r.tick(ego, v=4.0, obstacles=[r.box(ego + 3.0, 0.1, oid=8, static=False)])
    assert st == TRAILING and r.sm.trailing_reason == smm.TR_OPPONENT and tr.obstacles[0].id == 8
    assert r.sm.diag.blocker_kind == "OPPONENT"
    st, _, _ = r.tick(ego + 0.1, v=4.0, obstacles=[r.box(ego + 3.1, 0.1, oid=8, static=False)])
    assert st == TRAILING
    # a perception dropout shorter than obstacle_dropout_grace_s (0.3 s) does not end TRAILING (stuck detector
    # keeps the cause), the target is not re-published meanwhile; after the grace it returns to global
    st, _, tr = r.tick(ego + 0.2, v=4.0)
    assert st == TRAILING and r.sm.diag.conditions.opponent_blocking and not tr.obstacles
    n = 1
    while st == TRAILING and n < 20:
        st, _, tr = r.tick(ego + 0.2, v=4.0)
        n += 1
    assert st == GB_TRACK and n in (12, 13) and not tr.obstacles
    assert r.sm.diag.last_transition_reason == "opponent_cleared_return_global"


def test_race_static_avoidance_fusion_and_completion(track):
    r = Race(track)
    ego, box_s = 12.0, 15.0
    ot, u, d = r.sqp(ego - 0.2)                           # support [11.8, 17.8], bump 0.5 m over the box at d=0
    box = r.box(box_s, 0.0)
    st, _, _ = r.tick(ego, v=6.0, obstacles=[box], avoidance=ot)
    assert st == TRAILING and r.sm.trailing_reason == smm.TR_STATIC   # GB_TRACK -> TRAILING(STATIC) first
    st, loc, tr = r.tick(ego, v=6.0, obstacles=[box], avoidance=ot)
    assert st == STATIC_AVOIDANCE and r.sm.diag.selected_path_source == "STATIC_AVOIDANCE_FUSED"
    assert r.sm.diag.last_transition_reason == "static_spline_usable_at_entry_speed"
    assert len(loc) == 80 and not tr.obstacles                        # a static box is not a trailing target
    g = r.g
    i0 = int(np.argmin(np.abs(g.s_m - ego)))
    idx = (i0 + np.arange(80)) % len(g)
    assert np.array_equal(loc.s_m, g.s_m[idx]) and np.array_equal(loc.id, g.id[idx])
    ss, se = ego - 0.2, ego - 0.2 + 6.0
    ot_d = np.interp(loc.s_m, ss + u, d)
    inside = (loc.s_m >= ss) & (loc.s_m <= se)
    full = inside & (se - loc.s_m >= 0.75)                            # no entry blend (ego-anchored), exit 0.75 m
    exitb = inside & (se - loc.s_m < 0.75)
    assert full.sum() > 40 and exitb.sum() >= 7
    assert np.allclose(loc.d_m[full], ot_d[full], atol=1e-3)
    tt = np.clip((se - loc.s_m[exitb]) / 0.75, 0.0, 1.0)
    assert np.allclose(loc.d_m[exitb], ot_d[exitb] * tt * tt * (3 - 2 * tt), atol=1e-3)
    assert (loc.d_m[~inside] == 0.0).all() and np.array_equal(loc.vx_mps[~inside], g.vx_mps[idx][~inside])
    # speed re-limit: <= global, sqrt(9/|kappa|) where w = 1, 5.5 m/s^2 forward from the current speed
    assert (loc.vx_mps[inside] <= g.vx_mps[idx][inside] + 1e-12).all()
    k = np.maximum(np.abs(loc.kappa_radpm[full]), 0.01)
    assert (loc.vx_mps[full] <= np.sqrt(9.0 / k) + 1e-9).all()
    dist = np.hypot(np.diff(loc.x_m), np.diff(loc.y_m))
    act = inside[1:]
    assert (loc.vx_mps[1:][act] ** 2 - loc.vx_mps[:-1][act] ** 2 <= 2 * 5.5 * dist[act] + 1e-9).all()
    assert loc.vx_mps[0] ** 2 - 6.0 ** 2 <= 2 * 5.5 * dist[0] + 1e-9
    assert (np.abs(np.diff(loc.d_m)) <= r.sm.pp.max_fused_lateral_jump_m).all()
    # drive on at 6 m/s (0.15 m per tick); holds while not past OT end + 0.5 m, even with the box behind and the
    # line clear (the box stays a 'persistent' blocker for obstacle_dropout_grace_s after it is passed)
    s = 12.15
    while s < se + 0.3 - 1e-9:
        st, loc, _ = r.tick(s, d=float(np.interp(s, ss + u, d)), v=6.0, obstacles=[box], avoidance=ot)
        assert st == STATIC_AVOIDANCE
        s += 0.15
    st, _, _ = r.tick(se + 0.3, d=0.0, v=6.0, obstacles=[box], avoidance=ot)
    assert st == STATIC_AVOIDANCE                                     # progress 6.1 < (17.8 - 12.0) + 0.5
    assert r.sm.diag.overtake_required_progress_m == pytest.approx(6.3)
    st, _, _ = r.tick(se + 0.55, d=0.2, v=6.0, obstacles=[box], avoidance=ot)
    assert st == STATIC_AVOIDANCE and r.sm.diag.overtake_path_completed   # |d| > overtake_rejoin_width_m 0.1
    st, loc, _ = r.tick(se + 0.6, d=0.05, v=6.0, obstacles=[box], avoidance=ot)
    assert st == GB_TRACK and r.sm.diag.last_transition_reason == "static_avoidance_completed_global_rejoin"
    assert r.sm.diag.selected_path_source == "GLOBAL"


def test_race_static_avoidance_spline_lost_and_entry_gate(track):
    r = Race(track)
    ego = 12.0
    ot, _, _ = r.sqp(ego - 0.2)
    box = r.box(15.0)
    # too fast for the entry speed (10 m/s): stays TRAILING with a usable spline (WARN level is not shown then)
    for _ in range(3):
        st, _, _ = r.tick(ego, v=10.5, obstacles=[box], avoidance=ot)
    assert st == TRAILING and r.sm.diag.conditions.spline_usable
    # an SQP path 0.39 m off the ego at ego_s (> overtake_entry_lateral_tolerance_m 0.10) with a box 1.1 m ahead
    # (< transition 1.0 + clearance 0.3): entry rejected, waiting for a usable spline (diagnostic WARN)
    ot_off, _, _ = r.sqp(ego - 0.2, d0=0.4)
    near = r.box(ego + 1.2)
    st, _, _ = r.tick(ego, v=5.0, obstacles=[near], avoidance=ot_off)
    assert st == TRAILING and not r.sm.diag.conditions.spline_usable and r.sm.diag.level == smm.DIAG_WARN
    # with room ahead the same mismatch is entered with the ego-relative blend anchored at the entry ego_s
    st, loc, _ = r.tick(ego, v=5.0, obstacles=[box], avoidance=ot_off)
    assert st == STATIC_AVOIDANCE and r.sm.diag.entry_transition_active
    assert r.sm.diag.entry_transition_anchor_s == ego and r.sm.diag.entry_lateral_mismatch_m == pytest.approx(0.392,
                                                                                                             abs=1e-3)
    assert abs(loc.d_m[0]) < 1e-9 and 0.0 < loc.d_m[3] < loc.d_m[8] < 0.45      # 0 at the anchor, smoothstep up
    st, loc2, _ = r.tick(ego, v=5.0, obstacles=[box], avoidance=ot_off)
    assert st == STATIC_AVOIDANCE and np.array_equal(loc2.d_m, loc.d_m)      # the anchor stays latched
    r.sm.reset()
    for _ in range(2):
        st, _, _ = r.tick(ego, v=5.0, obstacles=[box], avoidance=ot)
    assert st == STATIC_AVOIDANCE and not r.sm.diag.entry_transition_active
    # SQP stops publishing: after avoidance_ttl_s (0.5 s) the spline is lost -> TRAILING(STATIC)
    states = []
    for _ in range(25):
        st, _, _ = r.tick(ego, v=5.0, obstacles=[box])
        states.append(st)
    assert states[0] == STATIC_AVOIDANCE and states[-1] == TRAILING and r.sm.trailing_reason == smm.TR_STATIC
    assert r.sm.diag.last_transition_reason == "static_avoidance_spline_unusable_controlled_deceleration"


def test_race_stuck_timing_and_recovery_exit(track):
    r = Race(track)
    ego, box = 20.0, r.box(21.0)
    states = []
    for k in range(45):
        st, loc, _ = r.tick(ego, v=0.0, obstacles=[box], t=k * 0.025)
        states.append(st)
    # blocker persistent from k=0, |v| <= 0.5, progress <= 0.5 m over a ready 1.0 s window, >= 0.8 s -> k=40
    assert states[0] == TRAILING and states[39] == TRAILING and states[40] == REACTIVE_RECOVERY
    assert r.sm.diag.selected_path_source == "REACTIVE_RECOVERY_NO_PATH" and len(loc) == 0
    # the dwell starts on the first cycle spent in REACTIVE_RECOVERY (k=41); box cleared from k=45, car on the
    # line and aligned: frames count once 0.5 s have passed, GB_TRACK on the 12th consecutive frame
    k_dwell = 41
    k_first = next(k for k in range(k_dwell, k_dwell + 100) if k * 0.025 - k_dwell * 0.025 >= 0.5)
    seen, s = None, ego
    for k in range(45, 45 + 80):
        s += 0.0125                                              # forward, 0.5 m/s
        st, _, _ = r.tick(s, d=0.3, v=0.5, t=k * 0.025)
        if st == GB_TRACK:
            seen = k
            break
    assert seen == k_first + 11
    assert r.sm.diag.last_transition_reason == "recovery_global_rejoin_ready"
    # a broken frame resets the debounce: 11 good frames, 1 bad, then 12 more needed
    r = Race(track)
    for k in range(41):
        r.tick(ego, v=0.0, obstacles=[box], t=k * 0.025)
    assert r.sm.current_state == REACTIVE_RECOVERY
    for k in range(41, k_first):
        assert r.tick(ego, v=0.5, t=k * 0.025)[0] == REACTIVE_RECOVERY    # dwell (also on the line)
    for k in range(k_first, k_first + 11):
        assert r.tick(ego, v=0.5, t=k * 0.025)[0] == REACTIVE_RECOVERY
    assert r.sm.diag.recovery_rejoin_frames == 11
    assert r.tick(ego, d=2.1, v=0.5, t=(k_first + 11) * 0.025)[0] == REACTIVE_RECOVERY   # |d| > 2.0
    assert r.sm.diag.recovery_rejoin_frames == 0
    for k in range(k_first + 12, k_first + 23):
        assert r.tick(ego, v=0.5, t=k * 0.025)[0] == REACTIVE_RECOVERY
    assert r.tick(ego, v=0.5, t=(k_first + 23) * 0.025)[0] == GB_TRACK


def test_race_opponent_stuck_recovery_and_reverse_blocks_rejoin(track):
    r = Race(track)
    ego = 30.0
    opp = r.box(31.0, oid=5, static=False)
    sts = [r.tick(ego, v=0.0, obstacles=[opp], t=k * 0.025)[0] for k in range(41)]
    assert sts[0] == TRAILING and sts[40] == REACTIVE_RECOVERY
    for k in range(41, 120):
        st = r.tick(ego, v=-0.2, t=k * 0.025)[0]                # reversing: frames never count
    assert st == REACTIVE_RECOVERY and r.sm.diag.recovery_rejoin_frames == 0


def test_race_global_rejoin_speed_cap(track):
    r = Race(track)
    st, loc, _ = r.tick(25.0, d=0.5)
    assert st == GB_TRACK and not r.sm.diag.global_rejoin_speed_capped        # inside the 0.4..0.6 band
    st, loc, _ = r.tick(25.0, d=0.8)
    assert st == GB_TRACK and r.sm.diag.global_rejoin_speed_capped and r.sm.diag.conditions.global_rejoin_needed
    assert (loc.vx_mps <= 1.5).all() and (loc.ax_mps2[loc.vx_mps == 1.5] <= 0.0).all()
    st, loc, _ = r.tick(25.0, d=0.5)
    assert r.sm.diag.global_rejoin_speed_capped                               # hysteresis: still latched
    st, loc, _ = r.tick(25.0, d=0.3, yaw_off=math.radians(85.0))
    assert r.sm.diag.global_rejoin_speed_capped                               # heading dot 0.087 < 0.2
    st, loc, _ = r.tick(25.0, d=0.3)
    assert not r.sm.diag.global_rejoin_speed_capped and loc.vx_mps.max() > 1.5


def test_race_step_timing(track):
    r = Race(track)
    ts = []
    for k in range(400):
        t0 = time.perf_counter()
        r.tick(5.0 + 0.1 * k, v=5.0)
        ts.append(time.perf_counter() - t0)
    gb = float(np.median(ts))
    r = Race(track)
    ot, _, _ = r.sqp(11.8)
    box = r.box(15.0)
    r.tick(12.0, v=5.0, obstacles=[box], avoidance=ot)
    ts = []
    for k in range(200):
        t0 = time.perf_counter()
        st, _, _ = r.tick(12.0 + 0.01 * k, v=5.0, obstacles=[box], avoidance=ot)
        ts.append(time.perf_counter() - t0)
    assert st == STATIC_AVOIDANCE
    sa = float(np.median(ts))
    print("STATE_MACHINE_STEP_MEDIAN gb_track=%.3f ms static_avoidance=%.3f ms" % (gb * 1e3, sa * 1e3))
    assert gb < 1e-3
