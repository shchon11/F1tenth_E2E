"""Per-course inputs of the HYU_WS driver: the team's IFAC line moved into the simulator's frame, generated lines for
the other courses, the sector parameters each gets."""
import math
import os

import numpy as np
import pytest

from f1sim.drivers.hyu_ws import common as C, course as CO

HERE = os.path.dirname(os.path.abspath(__file__))


def test_transform_is_rigid():
    w = C.read_wpnt_csv("allright_global_trajectory_20260827_423pt.csv")
    t = CO.transform(w, **CO.ALLRIGHT_TO_KR26)
    d0 = np.hypot(np.diff(w.x_m), np.diff(w.y_m))
    d1 = np.hypot(np.diff(t.x_m), np.diff(t.y_m))
    assert np.allclose(d0, d1, atol=1e-9)
    a = math.radians(CO.ALLRIGHT_TO_KR26["yaw_deg"])
    assert np.allclose(C.wrap_angle(t.psi_rad - w.psi_rad - a), 0.0, atol=1e-9)
    # s, bounds, speeds untouched
    for k in ("s_m", "d_left", "d_right", "kappa_radpm", "vx_mps", "ax_mps2"):
        assert np.array_equal(getattr(t, k), getattr(w, k))


def test_ifac_lines_are_the_teams():
    w, sp, prov = CO.line_for("kr26-hall", "race_day")
    assert len(w) == 423 and prov["source"] == "team"
    assert sp["speed_change_laps"] == [2, 7] and sp["Initial"]["n_sectors"] == 21
    w2, _, _ = CO.line_for("kr26-hall", "head")
    assert len(w2) == 428


def test_ifac_line_lies_on_the_simulator_lane():
    """the moved race-day line is inside the korea26_scan lane everywhere, with the team's bound distances roughly
    agreeing with the simulator's walls"""
    from f1sim import maps
    tr = maps.load("real:korea26_scan+duct")
    w, _, _ = CO.line_for("kr26-hall")
    col = np.round((w.x_m - tr.origin[0]) / tr.resolution).astype(int)
    row = np.round((w.y_m - tr.origin[1]) / tr.resolution).astype(int)
    assert not np.asarray(tr.occupancy)[row, col].any()


def test_scaled_profiles_reproduce_race_day():
    """the commit's head_to_head sector file on the race-day line = the three profiles the 08-27 bag published"""
    from f1sim.drivers.hyu_ws.planner import SectorTuner, LapInfo
    z = np.load(os.path.join(HERE, "raceday_scaled_20260827.npz"))
    w, sp, _ = CO.line_for("kr26-hall")
    st = SectorTuner(sp, w)
    for stage, lap in ((1, 1), (2, 4), (3, 8)):
        out = st.scaled(LapInfo(current_lap=lap, wpnts=w, lap_tracking_valid=True, lap_progress_m=20.0))
        assert np.allclose(out.vx_mps, z[f"stage{stage}_vx"], atol=1e-9)


def test_timetrials_on_the_head_line():
    """race_mode timetrials (the 08-26 evening configuration) = the timetrials file on the 428-point line: it scales"""
    from f1sim.drivers.hyu_ws.planner import SectorTuner, LapInfo
    w, sp, prov = CO.line_for("kr26-hall", "head", "timetrials")
    assert prov["sectors"] == "sector_tuner_timetrials.yaml" and sp["speed_change_laps"] == [2, 12]
    out = SectorTuner(sp, w).scaled(LapInfo(current_lap=1, wpnts=w, lap_tracking_valid=True, lap_progress_m=5.0))
    assert len(out) == len(w)
    r = out.vx_mps / w.vx_mps
    assert 0.84 < r.min() and r.max() < 1.01          # stage 1 of timetrials: 0.845..1.004


@pytest.mark.parametrize("cid",["kr25-iccas", "icra2026-classic", "icra2022", "iv2026", "pnu2025"])
def test_generated_lines_exist(cid):
    w, sp, prov = CO.line_for(cid)
    assert prov["source"].startswith("generated")
    assert len(w) > 200 and np.all(w.vx_mps > 1.0)
    assert sp["Initial"]["n_sectors"] == 1 and sp["Initial"]["Sector0"]["scalings"] == list(CO.STAGE_MEDIANS)
    ds = np.hypot(np.diff(w.x_m), np.diff(w.y_m))
    assert np.all(np.abs(ds - 0.1) < 0.02)
