"""box_difficulty (f1sim/tools/box_difficulty.py) against hand calculations on two drawn tracks: a stadium (a long straight:
top speed, first-sight distance at the LiDAR's range, the shift's demand by the half-cosine formula) and a ring (one constant
corner: the friction-circle speed on the widest circle, every needed shift is blind)."""
import math

import numpy as np
import pytest

from f1sim.track import Track
from f1sim.tools import box_difficulty as BD

G = 9.81


def _stadium():
    """60 m x 12 m stadium (straights ~40 m), lane 2 m"""
    pts = []
    for x in np.linspace(-20, 20, 41):
        pts.append((x, -6.0))
    for a in np.linspace(-np.pi / 2, np.pi / 2, 19)[1:-1]:
        pts.append((20 + 6 * np.cos(a), 6 * np.sin(a)))
    for x in np.linspace(20, -20, 41):
        pts.append((x, 6.0))
    for a in np.linspace(np.pi / 2, 3 * np.pi / 2, 19)[1:-1]:
        pts.append((-20 + 6 * np.cos(a), 6 * np.sin(a)))
    return Track.from_waypoints(np.array(pts), width=2.0, resolution=0.05, n_clutter=0, smooth=2)


def _ring(R=5.0):
    th = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    return Track.from_waypoints(np.stack([R * np.cos(th), R * np.sin(th)], 1), width=2.0, resolution=0.05, n_clutter=0, smooth=0)


def _cell_at(R, xy):
    H, W = (int(x) for x in R["shape"]); c = float(R["cell"]); o = R["origin"]
    cols = R["cells"] % W; rows = R["cells"] // W
    X = np.stack([o[0] + (cols + 0.5) * c, o[1] + (rows + 0.5) * c], 1)
    return int(np.argmin(np.linalg.norm(X - np.asarray(xy)[None], axis=1)))


@pytest.fixture(scope="module")
def stadium():
    P = BD.Params(mus=(1.05,), sizes=(0.3,))
    return P, BD.analyse(_stadium(), P, log=lambda m: None)


def test_straight_top_speed_and_sight(stadium):
    P, R = stadium
    pref = R["axis_c"]
    j = int(np.argmin(np.linalg.norm(pref - np.array([0.0, -6.0]), axis=1)))       # the middle of the lower straight
    assert abs(R["v_ref_mu1.05"][j] - P.v_top) < 1e-6                             # 3 -> 10 m/s needs ~9 m of a 40 m straight
    i = _cell_at(R, pref[j])
    # range-limited: the box's near face at the LiDAR's 10 m, the sensor mount_x ahead of the centre, viewpoints 0.25 m apart
    want = P.lidar_range + 0.5 * 0.3 + P.mount_x
    assert want - 0.35 <= R["dvis_ref_a0.3"][i] <= want + 0.06


def test_straight_shift_demand_by_hand(stadium):
    P, R = stadium
    pref = R["axis_c"]
    j = int(np.argmin(np.linalg.norm(pref - np.array([0.0, -6.0]), axis=1)))
    i = _cell_at(R, pref[j])                                                       # a box on the line: a shift is needed
    key = "a0.3_mu1.05"
    de, dv = R[f"de_{key}"][i], R["dvis_ref_a0.3"][i]
    assert de > 0.3
    v = P.v_top                                                                    # the whole sight window is at top speed
    lav = dv - 0.15 - 0.5 * P.car_l - v * P.t_react
    # the line is straight to within its own small curvature over the sight window (added as the corner share)
    jw = (j - np.arange(int(round(dv / P.ds)) + 1)) % len(R["kappa_ref"])
    k_line = float(np.abs(R["kappa_ref"][jw]).max())
    assert k_line < 0.02
    D_hand = (v ** 2 * k_line + (math.pi ** 2 / 2) * de * v ** 2 / lav ** 2) / (1.05 * G)
    assert abs(R[f"D_ref_{key}"][i] - D_hand) / D_hand < 0.03
    assert bool(R[f"blind_{key}"][i]) == (D_hand > 1.0)


def test_ring_friction_circle_speed_and_blind():
    Rr = 5.0
    P = BD.Params(mus=(1.05,), sizes=(0.3,))
    R = BD.analyse(_ring(Rr), P, log=lambda m: None)
    r_line = np.linalg.norm(R["axis_c"], axis=1)
    # the minimum-curvature line on a ring is the widest circle the margins allow
    assert abs(np.median(r_line) - (Rr + 1.0 - P.c_m)) < 0.1
    v_hand = math.sqrt(1.05 * G * np.median(r_line))
    assert abs(np.median(R["v_ref_mu1.05"]) - v_hand) / v_hand < 0.03
    # at the limit all round: any box that needs a shift is blind (D > 1), one that does not is not
    key = "a0.3_mu1.05"
    ok = R[f"cat_{key}"] >= BD.CAT_ONE
    need = ok & (R[f"de_{key}"] > 0.02)
    assert need.sum() > 50
    assert R[f"blind_{key}"][need].mean() > 0.95
    assert not R[f"blind_{key}"][ok & (R[f"de_{key}"] <= 0)].any()
