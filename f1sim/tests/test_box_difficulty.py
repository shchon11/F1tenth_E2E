"""box_difficulty (f1sim/tools/box_difficulty.py, "whatever line you come by") against hand calculations on a drawn square loop
(2 m lane, sharp inner corners, driven counter-clockwise):
- a box in the middle of a straight: first sight at the LiDAR's range; the centre lane's shift (box half + car half + margin) and
  the speed it allows from that distance,
- a box just after a right-angle corner, on its inner side: first sight where the line of sight clears the corner's inner vertex;
  the innermost lane's shift and speed from there."""
import math

import numpy as np
import pytest

from f1sim.track import Track
from f1sim.tools import box_difficulty as BD

G = 9.81
H = 8.5                     # the square's path corners at +-H; the lane runs from H - 1 to H + 1 off the middle (15 m straights)


def _square():
    pts = []
    for a, b in (((-H, -H), (H, -H)), ((H, -H), (H, H)), ((H, H), (-H, H)), ((-H, H), (-H, -H))):
        for t in np.linspace(0, 1, 35)[:-1]:
            pts.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return Track.from_waypoints(np.array(pts), width=2.0, resolution=0.025, n_clutter=0, smooth=0)


def _cell(R, xy):
    return int(np.argmin(np.linalg.norm(R["xy"] - np.asarray(xy)[None], axis=1)))


def _lanes(P, lo, hi):
    """lane centres across a 2 m band [lo, hi] (the tool's definition): the band shrunk by c_m, divided evenly"""
    f = (np.arange(P.n_lanes) + 0.5) / P.n_lanes
    return (lo + P.c_m) + f * ((hi - lo) - 2 * P.c_m)


def _v_hand(D, de, mu, P):
    """the largest entry speed that passes (constant lateral acceleration within mu g and the steering limit) or stops, straight
    road; D = first sight - box half - car half"""
    g = mu * G
    v_pass = P.v_top
    if de > 0:
        c = math.sqrt(g / (2 * de))
        v_fric = c * D / (1 + c * P.t_react)                      # 2 de v^2 / (D - v t)^2 = mu g
        v_steer = (D - math.sqrt(2 * de / P.k_max)) / P.t_react   # 2 de / l^2 = k_max
        v_pass = max(0.0, min(v_fric, v_steer, P.v_top))
    ab = min(P.a_dec, g)
    v_stop = min(P.v_top, ab * (-P.t_react + math.sqrt(P.t_react ** 2 + 2 * D / ab)))
    return max(v_pass, v_stop)


@pytest.fixture(scope="module")
def square_short():
    P = BD.Params(mus=(1.05,), sizes=(0.3,), lidar_range=4.0)     # a short range keeps the speeds under the 10 m/s top
    return P, BD.analyse(_square(), P, log=lambda m: None)


@pytest.fixture(scope="module")
def square_fast():
    P = BD.Params(mus=(1.05,), sizes=(0.3,), v_top=30.0)          # the top speed out of the way: the corner's sight decides
    return P, BD.analyse(_square(), P, log=lambda m: None)


def test_straight_box(square_short):
    """bottom leg (y = -H, driven +x), box centred in the lane 3 m before the corner: seen first from the LiDAR's range (4 m) +
    mount + a/2 back"""
    P, R = square_short
    a, mu = 0.3, 1.05
    i = _cell(R, (H - 4.0, -H))
    bx, by = R["xy"][i]                                                # the cell's centre (within 2.5 cm of the lane's middle)
    key = f"a{a:g}_mu{mu:g}"
    assert int(R[f"cat_a{a:g}"][i]) == BD.CAT_BOTH
    want = P.lidar_range + P.mount_x + 0.5 * a                       # 4.276 m
    D_vis = float(R[f"dvis_max_a{a:g}"][i])
    assert want - 0.35 <= D_vis <= want + 0.1                         # poses every 0.25 m: sight comes at or after the range
    # each lane's shift to the nearer clear side: box half + car half + margin (0.355 m) minus its offset from the box
    v = []
    for y in _lanes(P, -H - 1.0, -H + 1.0):
        de_l = max(0.0, by + 0.5 * a + P.c_m - y); de_r = max(0.0, y - (by - 0.5 * a - P.c_m))
        D = want - 0.5 * a - 0.5 * P.car_l
        v.append(max(_v_hand(D, de_l, mu, P), _v_hand(D, de_r, mu, P)))
    assert abs(0.5 * a + P.c_m - 0.355) < 1e-9
    assert abs(R[f"v_worst_{key}"][i] - min(v)) / min(v) < 0.04        # the centre lane (hand: 0.33-0.36 m shift, ~9.5 m/s)
    assert R[f"v_best_{key}"][i] > min(v)                             # an outer lane passes without a shift
    assert R[f"stop_only_{key}"][i] == 0.0


def test_box_after_right_angle_corner(square_fast):
    """right leg (x = H, driven +y), box at (H - 0.65, -H + 5.5): 0.2 m off the inner wall, only the outer side open. The
    innermost lane on the bottom leg sees it first when the line from its scanner to the box's near corner passes the inner
    vertex (H - 1, -(H - 1)); it then has (to the vertex) + (up the right leg) to go, and must shift right to clear it"""
    P, R = square_fast
    a, mu = 0.3, 1.05
    bx, by = H - 0.65, -H + 5.5
    vx, vy = H - 1.0, -(H - 1.0)                                      # the inner vertex
    i = _cell(R, (bx, by))
    key = f"a{a:g}_mu{mu:g}"
    assert int(R[f"cat_a{a:g}"][i]) == BD.CAT_ONE
    xb, yb = bx - 0.5 * a, by - 0.5 * a                               # the box corner the bottom leg sees first
    ys = _lanes(P, -H - 1.0, -H + 1.0)[-1]                            # innermost lane on the bottom leg
    xs = vx + (ys - vy) * (xb - vx) / (yb - vy)                        # its scanner where the sight line clears the vertex
    x_car = xs - P.mount_x
    x_lane = vx + (vy - ys)                                            # the same lane in the right leg (same offset from the wall)
    d_vis = (x_lane - x_car) + (by - ys)                               # along the lane: to the corner, then up to the box
    v_in = _v_hand(d_vis - 0.5 * a - 0.5 * P.car_l, (bx + 0.5 * a + P.c_m) - x_lane, mu, P)
    assert 4.7 < d_vis < 5.7 and 9.0 < v_in < 13.0                     # (hand: 5.2 m, 11.0 m/s)
    # the tool: the slowest approach is that lane; its path rounds the vertex (<= 0.15 m shorter) and poses sit 0.25 m apart
    assert abs(R[f"v_worst_{key}"][i] - v_in) / v_in < 0.10
    # the outer lanes need no shift: only the road's own (straight) bend limits them, far above the inner lane
    assert R[f"v_best_{key}"][i] > 2 * v_in
