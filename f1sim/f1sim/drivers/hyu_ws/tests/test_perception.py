"""Tests of `perception.py` (port of HYU_WS obstacle/perception): the essential cases of `test/test_frenet_utils.cpp`,
`test/test_detection_core.cpp`, `test/test_tracking_core.cpp` (same fixtures and expected values), literal-loop
reference implementations that check the vectorised hot paths, and end-to-end ray-cast scenarios through
Detector + Tracker.

Run: cd f1sim && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python -m pytest -q \
         f1sim/drivers/hyu_ws/tests/test_perception.py
"""
import math

import numpy as np
import pytest

from f1sim.drivers.hyu_ws import perception as P
from f1sim.drivers.hyu_ws.common import (GEOMETRY_LINE_PAIR, GEOMETRY_PROVISIONAL, GEOMETRY_UNCONFIRMED, FrenetOdom,
                                         Obstacle, Odom, Pose2D, Scan, Wpnts, read_wpnt_csv)

PI = P.K_PI


# ============================================================================================ reference loops
def ref_get_frenet(conv, x, y):
    """frenet_utils.cpp getFrenet, loop for loop"""
    best_d, best_i, best_c, bcx, bcy = math.inf, 0, 0.0, conv.px[0], conv.py[0]
    for i in range(conv.nseg):
        rx, ry = x - conv.px[i], y - conv.py[i]
        pr = rx * conv.dir_x[i] + ry * conv.dir_y[i]
        cl = min(max(pr, 0.0), conv.seg_len[i])
        cx, cy = conv.px[i] + conv.dir_x[i] * cl, conv.py[i] + conv.dir_y[i] * cl
        dist = math.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        if dist < best_d:
            best_d, best_i, best_c, bcx, bcy = dist, i, cl, cx, cy
    tx, ty = conv.dir_x[best_i], conv.dir_y[best_i]
    d = (x - bcx) * (-ty) + (y - bcy) * tx
    return P.python_modulo(conv.s_prefix[best_i] + best_c, conv.track_length), d


def ref_fit_line(pts, b, e):
    cnt = float(e - b)
    cx = sum(p[0] for p in pts[b:e]) / cnt
    cy = sum(p[1] for p in pts[b:e]) / cnt
    xx = xy = yy = 0.0
    for p in pts[b:e]:
        xx += (p[0] - cx) ** 2
        xy += (p[0] - cx) * (p[1] - cy)
        yy += (p[1] - cy) ** 2
    a = 0.5 * math.atan2(2 * xy, xx - yy)
    dx, dy = math.cos(a), math.sin(a)
    mn, mx, sq, mr = math.inf, -math.inf, 0.0, 0.0
    for p in pts[b:e]:
        pr = (p[0] - cx) * dx + (p[1] - cy) * dy
        r = abs((p[0] - cx) * (-dy) + (p[1] - cy) * dx)
        mn, mx, sq, mr = min(mn, pr), max(mx, pr), sq + r * r, max(mr, r)
    return dict(cx=cx, cy=cy, dx=dx, dy=dy, a=a, span=mx - mn, rms=math.sqrt(sq / cnt), mr=mr, mn=mn, mx=mx)


def ref_line_pair_theta(pts):
    n = len(pts)
    if n < 8:
        return None
    best, best_pair = math.inf, None
    for split in range(4, n - 4 + 1):
        f, s = ref_fit_line(pts, 0, split), ref_fit_line(pts, split, n)
        if f["span"] < 0.07 or s["span"] < 0.07:
            continue
        ok = lambda L: L["rms"] <= max(0.012, 0.06 * L["span"]) and L["mr"] <= max(0.025, 0.12 * L["span"])  # noqa
        if not ok(f) or not ok(s):
            continue
        cr = f["dx"] * s["dy"] - f["dy"] * s["dx"]
        orth = abs(0.5 * PI - math.atan2(abs(cr), abs(f["dx"] * s["dx"] + f["dy"] * s["dy"])))
        if orth > 15 * PI / 180 or abs(cr) < 1e-6:
            continue
        fp = ((s["cx"] - f["cx"]) * s["dy"] - (s["cy"] - f["cy"]) * s["dx"]) / cr
        ix, iy = f["cx"] + fp * f["dx"], f["cy"] + fp * f["dy"]

        def outside(L):
            ip = (ix - L["cx"]) * L["dx"] + (iy - L["cy"]) * L["dy"]
            return L["mn"] - ip if ip < L["mn"] else (ip - L["mx"] if ip > L["mx"] else 0.0)
        fo, so = outside(f), outside(s)
        tol = max(0.04, 0.2 * min(f["span"], s["span"]))
        bd = max(math.dist((ix, iy), pts[split - 1]), math.dist((ix, iy), pts[split]))
        if fo > tol or so > tol or bd > 2 * tol:
            continue
        cost = f["rms"] / f["span"] + s["rms"] / s["span"] + orth / (0.5 * PI) + (fo + so) / tol
        if cost < best:
            best, best_pair = cost, (f["a"], s["a"])
    if best_pair is None:
        return None
    x = math.cos(4 * best_pair[0]) + math.cos(4 * best_pair[1])
    y = math.sin(4 * best_pair[0]) + math.sin(4 * best_pair[1])
    if math.hypot(x, y) < 1e-6:
        return None
    return float(P.normalize_quarter_turn(0.25 * math.atan2(y, x)))


def ref_visible_boundary(E, A, lp, prior, sign):
    best_q, coord, support, span = -math.inf, 0.0, 0, 0.0
    for c in E:
        if sign * (lp - c) < -0.03:
            continue
        sup = [E[i] for i in range(len(E)) if not abs(E[i] - c) > 0.018]
        al = [A[i] for i in range(len(E)) if not abs(E[i] - c) > 0.018]
        sp = max(al) - min(al)
        q = 10.0 * len(sup) + min(sp, 0.20) - 0.05 * abs(c - (prior + sign * 0.10))
        if q > best_q:
            best_q = q
            v = sorted(sup)
            m = len(v) // 2
            coord = 0.5 * (v[m - 1] + v[m]) if len(v) % 2 == 0 else v[m]
            support = sum(1 for e in E if abs(e - coord) <= 0.018)
            span = sp
    return coord, support, span, support >= 2 and span >= 0.018


def ref_eval_square(pts, lidar, oc, theta):
    th = P.normalize_quarter_turn(theta)
    a1 = (math.cos(th), math.sin(th))
    a2 = (-a1[1], a1[0])
    p1 = [p[0] * a1[0] + p[1] * a1[1] for p in pts]
    p2 = [p[0] * a2[0] + p[1] * a2[1] for p in pts]
    pr1, pr2 = oc[0] * a1[0] + oc[1] * a1[1], oc[0] * a2[0] + oc[1] * a2[1]
    l1, l2 = lidar[0] * a1[0] + lidar[1] * a1[1], lidar[0] * a2[0] + lidar[1] * a2[1]
    s1 = -1.0 if pr1 >= l1 else 1.0
    s2 = -1.0 if pr2 >= l2 else 1.0
    b1 = ref_visible_boundary(p1, p2, l1, pr1, s1)
    b2 = ref_visible_boundary(p2, p1, l2, pr2, s2)
    c1 = b1[0] - s1 * 0.1 if b1[3] else pr1
    c2 = b2[0] - s2 * 0.1 if b2[3] else pr2
    e1, e2 = c1 + s1 * 0.1, c2 + s2 * 0.1
    cost = insq = 0.0
    nin = nout = sup1 = sup2 = 0
    m1, M1, m2, M2 = math.inf, -math.inf, math.inf, -math.inf
    for i in range(len(pts)):
        d1 = math.hypot(abs(p1[i] - e1), max(0.0, abs(p2[i] - c2) - 0.1))
        d2 = math.hypot(abs(p2[i] - e2), max(0.0, abs(p1[i] - c1) - 0.1))
        r = min(d1, d2)
        h = 0.5 * r * r if r <= 0.015 else 0.015 * (r - 0.0075)
        cost += min(h, 0.015 * (0.06 - 0.0075))
        if r <= 0.025:
            nin += 1
            insq += r * r
        if abs(p1[i] - c1) > 0.135 or abs(p2[i] - c2) > 0.135:
            nout += 1
        if d1 <= d2 and d1 <= 0.025:
            sup1 += 1
            m1, M1 = min(m1, p2[i]), max(M1, p2[i])
        elif d2 < d1 and d2 <= 0.025:
            sup2 += 1
            m2, M2 = min(m2, p1[i]), max(M2, p1[i])
    sp1 = M1 - m1 if sup1 > 1 else 0.0
    sp2 = M2 - m2 if sup2 > 1 else 0.0
    n = float(len(pts))
    rms = math.sqrt(insq / nin) if nin else math.inf
    mn, mx = min(sp1, sp2), max(sp1, sp2)
    score = cost / n + 0.0004 * ((2 - sup1 if sup1 < 2 else 0) + (2 - sup2 if sup2 < 2 else 0)) + \
        0.02 * max(0.0, 0.025 - mn) + 0.01 * max(0.0, 0.06 - mx) + 0.001 * nout / n
    conf = nin / n * min(1, mn / 0.05) * min(1, mx / 0.1) * math.exp(-rms / 0.025) * max(0, 1 - nout / n)
    valid = b1[3] and b2[3] and sup1 >= 2 and sup2 >= 2 and mn >= 0.018 and mx >= 0.055 and \
        nin >= max(4, math.ceil(0.6 * n)) and rms <= 0.022 and nout / n <= 0.35 and conf >= 0.08
    return score, th, (a1[0] * c1 + a2[0] * c2, a1[1] * c1 + a2[1] * c2), conf, valid


def ref_fixed_square(pts, lidar, oc, seed=None):
    best = (math.inf, 0.0, (0.0, 0.0), 0.0, False)
    deg = PI / 180.0

    def consider(th):
        nonlocal best
        c = ref_eval_square(pts, lidar, oc, th)
        if c[0] < best[0]:
            best = c
    if seed is not None:
        o = -3.0
        while o <= 3.0 + 1e-9:
            consider(seed + o * deg)
            o += 0.25
    else:
        for d in range(0, 90, 2):
            consider(d * deg)
        ct, o = best[1], -2.0
        while o <= 2.0 + 1e-9:
            consider(ct + o * deg)
            o += 0.25
    return best


def square_angle_error(a, b):
    return abs(math.remainder(a - b, 0.5 * PI))


def visible_square_edges(center, theta, lidar, first_count=9, second_count=9, second_half_span=0.10):
    a1 = np.array([math.cos(theta), math.sin(theta)])
    a2 = np.array([-a1[1], a1[0]])
    c, li = np.asarray(center, float), np.asarray(lidar, float)
    s1 = -1.0 if (c - li) @ a1 >= 0 else 1.0
    s2 = -1.0 if (c - li) @ a2 >= 0 else 1.0
    pts = []
    for i in range(first_count):
        r = 0.0 if first_count == 1 else i / (first_count - 1)
        pts.append(c + s1 * 0.10 * a1 + (-0.10 + 0.20 * r) * a2)
    for i in range(second_count):
        r = 0.0 if second_count == 1 else i / (second_count - 1)
        pts.append(c + s2 * 0.10 * a2 + (-second_half_span + 2 * second_half_span * r) * a1)
    return np.array(pts)


def test_sequential_column_sums():
    """`_seq_sum0` must equal a strictly sequential sum (the C++ order); guards the NumPy reduction-order property"""
    rng = np.random.default_rng(2)
    for _ in range(400):
        n, k = int(rng.integers(1, 250)), int(rng.integers(1, 200))
        a = rng.normal(size=(n, k)) * 10 ** rng.uniform(-4, 4, size=(n, k))
        ref = np.zeros(k)
        for i in range(n):
            ref = ref + a[i]
        assert np.array_equal(P._seq_sum0(a), ref)
        assert np.array_equal(P._seq_sum0(np.where(a > 0, a, 0.0)), np.add.accumulate(np.where(a > 0, a, 0.0), 0)[-1])


# ============================================================================================ frenet_utils
def test_frenet_matches_python_golden_fixture():
    conv = P.SimpleFrenetConverter([0.0, 10.0, 10.0, 0.0, 0.0], [0.0, 0.0, 10.0, 10.0, 0.0])
    assert conv.track_length == 40.0
    s, d = conv.get_frenet_many(np.array([2.0, 10.5, -0.5]), np.array([1.0, 3.0, 8.0]))
    assert list(s) == [2.0, 13.0, 32.0]
    assert list(d) == [1.0, -0.5, -0.5]
    assert np.allclose(conv.get_cartesian(-1.0, 0.5), (0.5, 1.0), atol=1e-12)
    assert np.allclose(conv.get_cartesian(12.0, -0.25), (10.25, 2.0), atol=1e-12)
    assert np.allclose(conv.get_cartesian(41.0, 1.0), (1.0, 1.0), atol=1e-12)


def test_frenet_modulo_and_tie_rules():
    assert P.python_modulo(-1.0, 40.0) == 39.0
    assert P.normalize_s(21.0, 40.0) == -19.0
    assert P.normalize_s(20.0, 40.0) == 20.0
    conv = P.SimpleFrenetConverter([0.0, 1.0, 1.0], [0.0, 0.0, 1.0])
    assert conv.get_frenet(0.5, 0.5) == (0.5, 0.5)
    assert conv.matches_geometry([0.0, 1.0, 1.0], [0.0, 0.0, 1.0])
    assert not conv.matches_geometry([0.0, 1.0], [0.0, 0.0])


def test_obb_frenet_bounds():
    conv = P.SimpleFrenetConverter([0.0, 20.0], [0.0, 0.0])
    b = P.project_obb_to_frenet_bounds(conv, 10.0, 0.2, 0.0, 0.6, 0.2, 20.0)
    assert np.allclose([b.s_start, b.s_end, b.d_right, b.d_left], [9.7, 10.3, 0.1, 0.3], atol=1e-12)
    b = P.project_obb_to_frenet_bounds(conv, 10.0, 0.2, PI / 2.0, 0.6, 0.2, 20.0)
    assert np.allclose([b.s_start, b.s_end, b.d_right, b.d_left], [9.9, 10.1, -0.1, 0.5], atol=1e-12)
    ang = 2 * PI * np.arange(101) / 100
    circ = P.SimpleFrenetConverter(np.cos(ang), np.sin(ang))
    L = circ.track_length
    b = P.project_obb_to_frenet_bounds(circ, L - 0.05, 0.0, PI / 2.0, 0.20, 0.05, L)
    assert b.s_start < L - 0.05 < L < b.s_end and b.s_end - b.s_start < 0.30


def test_grid_frenet_equals_full_search_on_raceline():
    w = read_wpnt_csv("allright_global_trajectory.csv")
    conv = P.SimpleFrenetConverter(w.x_m, w.y_m)
    rng = np.random.default_rng(3)
    base = rng.integers(0, len(w), 3000)
    qx = w.x_m[base] + rng.normal(0, 1.2, base.size)
    qy = w.y_m[base] + rng.normal(0, 1.2, base.size)
    # far points (outside the grid) and exact vertices / bisectors (tie cases)
    qx = np.concatenate([qx, [40.0, -30.0], w.x_m[:50] + 0.3 * -np.sin(w.psi_rad[:50])])
    qy = np.concatenate([qy, [5.0, -20.0], w.y_m[:50] + 0.3 * np.cos(w.psi_rad[:50])])
    s, d = conv.get_frenet_many(qx, qy)
    for k in range(0, qx.size, 7):
        rs, rd = ref_get_frenet(conv, qx[k], qy[k])
        assert s[k] == pytest.approx(rs, abs=1e-12) and d[k] == pytest.approx(rd, abs=1e-12), k


# ============================================================================================ detection_core
def test_rotated_fit_python_golden_fixture():
    pts = np.array([[1.0, 2.0], [1.2, 2.1], [1.4, 2.2], [1.6, 2.3], [1.8, 2.4]])
    ob = P.fit_rotated_obstacle(pts[:, 0], pts[:, 1], 0.05)
    assert ob.center_x == pytest.approx(1.4, abs=1e-12) and ob.center_y == pytest.approx(2.2, abs=1e-12)
    assert ob.size == pytest.approx(0.8935310233444009, abs=1e-12)
    assert ob.theta == pytest.approx(0.41887902047863906, abs=1e-15)
    assert not ob.used_line_pair_theta and ob.geometry_type == GEOMETRY_PROVISIONAL
    assert min(ob.extent_1, ob.extent_2) < ob.size


def test_rotated_fit_uses_two_orthogonal_segments():
    th = 17.0 * PI / 180.0
    a1, a2 = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
    corner = np.array([2.0, -1.0])
    pts = [corner + a1 * 0.05 * i for i in range(6, 0, -1)] + [corner + a2 * 0.05 * i for i in range(7)]
    pts = np.array(pts)
    ob = P.fit_rotated_obstacle(pts[:, 0], pts[:, 1], 0.05)
    assert ob.used_line_pair_theta and ob.geometry_type == GEOMETRY_LINE_PAIR
    assert ob.theta == pytest.approx(th, abs=1e-12)
    c = corner + 0.15 * a1 + 0.15 * a2
    assert ob.center_x == pytest.approx(c[0], abs=1e-12) and ob.center_y == pytest.approx(c[1], abs=1e-12)
    assert ob.extent_1 == pytest.approx(0.30, abs=1e-12) and ob.extent_2 == pytest.approx(0.30, abs=1e-12)


def test_line_like_and_square_geometry_classes():
    sq = np.array([[1.0, 1.0], [1.4, 1.0], [1.4, 1.4], [1.0, 1.4]])
    ob = P.fit_rotated_obstacle(sq[:, 0], sq[:, 1], 0.05, 0.6)
    assert ob.geometry_type == GEOMETRY_UNCONFIRMED and not ob.used_line_pair_theta
    assert (ob.center_x, ob.center_y) == pytest.approx((1.2, 1.2), abs=1e-12)
    assert P.fit_rotated_obstacle(sq[:, 0], sq[:, 1], 0.05, 1.0).geometry_type == GEOMETRY_UNCONFIRMED
    thin = np.array([[1.00, -0.015], [1.02, -0.005], [1.04, 0.005], [1.06, 0.015], [1.08, -0.015], [1.10, -0.005],
                     [1.12, 0.005], [1.14, 0.015], [1.16, -0.005], [1.18, 0.005]])
    ob = P.fit_rotated_obstacle(thin[:, 0], thin[:, 1], 0.05)
    assert ob.geometry_type == GEOMETRY_PROVISIONAL
    assert max(ob.extent_1, ob.extent_2) > 0.17 and min(ob.extent_1, ob.extent_2) < 0.04
    hr = np.array([[0, 0], [0.1, 0], [0.2, 0], [0.2, 0.08], [0.2, 0.16], [0.1, 0.16], [0, 0.16]], float)
    ob = P.fit_rotated_obstacle(hr[:, 0], hr[:, 1], 0.05)
    assert ob.geometry_type == GEOMETRY_UNCONFIRMED
    assert min(ob.extent_1, ob.extent_2) / max(ob.extent_1, ob.extent_2) == pytest.approx(0.8, abs=1e-12)
    bent = np.array([[0, 0], [0.03, 0], [0.06, 0], [0.09, 0], [0.12, 0.02], [0.15, 0.04], [0.18, 0.06]])
    assert P.fit_rotated_obstacle(bent[:, 0], bent[:, 1], 0.05, 0.4, 0.001, 0.001, 0.002, 0.002).geometry_type == \
        GEOMETRY_UNCONFIRMED
    nonorth = np.array([[0.3, 0], [0.2, 0], [0.1, 0], [0, 0], [0, 0], [0.05, 0.087], [0.1, 0.173], [0.15, 0.26]])
    assert not P.fit_rotated_obstacle(nonorth[:, 0], nonorth[:, 1], 0.05).used_line_pair_theta
    notstraight = np.array([[0.3, 0], [0.24, 0.06], [0.18, -0.05], [0.12, 0.05], [0.06, -0.04], [0, 0], [0, 0.06],
                            [0, 0.12], [0, 0.18], [0, 0.24]])
    assert not P.fit_rotated_obstacle(notstraight[:, 0], notstraight[:, 1], 0.05).used_line_pair_theta


def test_line_pair_vectorised_equals_reference_loop():
    rng = np.random.default_rng(11)
    for _ in range(40):
        th = rng.uniform(0, PI)
        n1, n2 = rng.integers(3, 25), rng.integers(3, 25)
        a1, a2 = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
        c = rng.uniform(-3, 3, 2)
        pts = [c + a1 * t for t in np.linspace(0.3, 0.0, n1)] + [c + a2 * t for t in np.linspace(0.0, 0.3, n2)]
        pts = np.array(pts) + rng.normal(0, rng.choice([0.0, 0.002, 0.01]), (n1 + n2, 2))
        got = P.line_pair_theta(pts[:, 0], pts[:, 1])
        ref = ref_line_pair_theta([tuple(p) for p in pts])
        assert (got is None) == (ref is None)
        if got is not None:
            assert got == pytest.approx(ref, abs=1e-12)


@pytest.mark.parametrize("center,theta,lidar", [((1.20, -0.40), 17.0, (-0.8, -1.6)),
                                                ((-0.30, 2.10), 43.0, (-1.5, 0.2)),
                                                ((3.00, 0.70), 78.0, (4.2, -1.0))])
def test_fixed_square_recovers_two_visible_edges(center, theta, lidar):
    th = theta * PI / 180.0
    pts = visible_square_edges(center, th, lidar)
    fit = P.fit_fixed_square_to_visible_edges(pts[:, 0], pts[:, 1], lidar, (center[0] + 0.03, center[1] - 0.02))
    assert fit.valid
    assert math.hypot(fit.center_x - center[0], fit.center_y - center[1]) < 0.015
    assert square_angle_error(fit.theta, th) < 0.6 * PI / 180.0


def test_fixed_square_noise_dropout_outliers_and_support():
    th = 34.0 * PI / 180.0
    c, lidar = np.array([2.2, -0.8]), (0.0, -2.0)
    pts = list(visible_square_edges(c, th, lidar, 8, 5, 0.07))
    del pts[2]
    pts = np.array([p + np.array([0.0025 * math.sin(i * 1.7), 0.0020 * math.cos(i * 1.3)]) for i, p in enumerate(pts)])
    fit = P.fit_fixed_square_to_visible_edges(pts[:, 0], pts[:, 1], lidar, c + np.array([0.04, -0.03]))
    assert fit.valid and math.hypot(fit.center_x - c[0], fit.center_y - c[1]) < 0.025
    assert square_angle_error(fit.theta, th) < 1.5 * PI / 180.0
    th = 12.0 * PI / 180.0
    c, lidar = np.array([1.0, 2.0]), (-1.0, 0.5)
    pts = np.vstack([visible_square_edges(c, th, lidar, 10, 8), c + [0.35, -0.28], c + [-0.25, 0.31]])
    fit = P.fit_fixed_square_to_visible_edges(pts[:, 0], pts[:, 1], lidar, c + np.array([0.03, -0.02]))
    assert fit.valid and math.hypot(fit.center_x - c[0], fit.center_y - c[1]) < 0.025
    assert square_angle_error(fit.theta, th) < 1.0 * PI / 180.0
    assert not P.fit_fixed_square_to_visible_edges([1.0, 1.1, 1.2], [0.0, 0.0, 0.0], (0, 0), (1.1, 0.1)).valid
    # line-pair seed and the unseeded search agree (test_detection_core LinePairSeed...)
    th = 21.0 * PI / 180.0
    c, lidar = np.array([0.8, 1.3]), (-1.0, 0.0)
    pts = visible_square_edges(c, th, lidar, 9, 5, 0.06)
    drop = np.delete(pts, [2, len(pts) - 2], axis=0)
    a = P.fit_fixed_square_to_visible_edges(pts[:, 0], pts[:, 1], lidar, c + 0.02, th)
    b = P.fit_fixed_square_to_visible_edges(drop[:, 0], drop[:, 1], lidar, c + 0.02)
    assert a.valid and b.valid
    assert math.hypot(a.center_x - b.center_x, a.center_y - b.center_y) < 0.01
    assert square_angle_error(a.theta, b.theta) < 0.6 * PI / 180.0


def test_fixed_square_vectorised_equals_reference_loop():
    rng = np.random.default_rng(5)
    for k in range(25):
        th = rng.uniform(0, PI / 2)
        c = rng.uniform(-2, 2, 2)
        lidar = tuple(c + rng.uniform(1, 3) * np.array([math.cos(rng.uniform(0, 2 * PI)),
                                                        math.sin(rng.uniform(0, 2 * PI))]))
        pts = visible_square_edges(c, th, lidar, int(rng.integers(3, 20)), int(rng.integers(1, 15)),
                                   rng.uniform(0.03, 0.12))
        pts = pts + rng.normal(0, rng.choice([0.0, 0.002, 0.006]), pts.shape)
        oc = tuple(c + rng.normal(0, 0.03, 2))
        seed = th + rng.normal(0, 0.02) if k % 3 == 0 else None
        got = P.fit_fixed_square_to_visible_edges(pts[:, 0], pts[:, 1], lidar, oc, seed)
        ref = ref_fixed_square([tuple(p) for p in pts], lidar, oc, seed)
        assert got.theta == pytest.approx(ref[1], abs=1e-12)
        assert (got.center_x, got.center_y) == pytest.approx(ref[2], abs=1e-12)
        assert got.confidence == pytest.approx(ref[3], abs=1e-12) and got.valid == ref[4]


def test_wall_residual_geometry_and_footprint():
    ob = P.DetectedObstacle(theta=10.0 * PI / 180, extent_1=0.50, extent_2=0.12)
    assert P.wall_residual_geometry_matches(ob, 18.0 * PI / 180, 10.0 * PI / 180, 0.30)
    assert not P.wall_residual_geometry_matches(ob, 30.1 * PI / 180, 10.0 * PI / 180, 0.30)
    ob = P.DetectedObstacle(theta=-80.0 * PI / 180, extent_1=0.20, extent_2=0.50)
    assert P.wall_residual_geometry_matches(ob, 10.0 * PI / 180, 1e-12, 0.40)
    ob.extent_1, ob.extent_2 = 0.50, 0.25
    assert not P.wall_residual_geometry_matches(ob, ob.theta, 1e-12, 0.40)
    assert P.wall_residual_footprint_overlaps(0.10, -0.60, 29.75, -0.57, 0.40, 30.0, 0.20, 0.10)
    assert not P.wall_residual_footprint_overlaps(10.20, -0.60, 9.20, -0.60, 1.00, 30.0, 0.20, 0.10)
    assert not P.wall_residual_footprint_overlaps(10.20, -0.60, 10.20, -0.40, 2.00, 30.0, 0.20, 0.10)


def test_breakpoints_size_filter_bankers_rounding_valid_beams():
    pts = np.array([[0.0, 0], [0.01, 0], [0.02, 0], [1.0, 0], [1.01, 0]])
    cl = P.adaptive_breakpoint_clusters(pts[:, 0], pts[:, 1], [2.0] * 5, 0.01, 10.0 * PI / 180, 0.0)
    assert [c.size for c in cl] == [3, 2]
    kept = P.adaptive_size_filter(cl, [[2.0] * 3, [2.0] * 2], 3, 2, 2.0)
    assert len(kept) == 1 and len(kept[0]) == 3
    assert len(P.adaptive_size_filter([[0, 1]], [[4.0, 4.0]], 5, 1, 2.0)) == 1     # round(2.5) = 2
    merged, mr = P.merge_adjacent_clusters([pts[:3], [[0.025, 0.0], [0.03, 0.0]]], [[2.0] * 3, [2.0] * 2], 0.01)
    assert len(merged) == 1 and len(merged[0]) == 5 and len(mr[0]) == 5
    r, idx = P.select_valid_scan_beams(np.array([1.0, np.nan, 2.0, np.inf, 3.0], np.float32), 0.05, 4.0)
    assert list(idx) == [0, 2, 4] and list(r) == [1.0, 2.0, 3.0]


def _dual(xs, idx, labels_size, wall=None, outside=None, ainc=0.01):
    lab = np.full(labels_size, P.LABEL_INVALID, np.int8)
    lab[idx] = P.LABEL_CANDIDATE
    if wall is not None:
        lab[wall] = P.LABEL_WALL
    if outside is not None:
        lab[outside] = P.LABEL_OUTSIDE
    xs = np.asarray(xs, float)
    return P.dual_stage_clusters(xs, np.zeros_like(xs), np.full(xs.size, 2.0), idx, lab, ainc, 10.0 * PI / 180,
                                 0.0, 1, 0.1, 8)


def test_dual_stage_clustering_rules():
    assert [r.size for r in P.build_candidate_runs([10, 11, 12, 20, 21], 1)] == [3, 2]
    r = _dual([0.0, 0.01, 0.02], [10, 11, 12], 20)
    assert len(r.clusters) == 1 and r.clusters[0].size == 3 and len(r.stage1_clusters) == 1 and \
        r.stage2_remerge_count == 0
    r = _dual([0.0, 0.01, 0.02, 0.03, 0.04], [10, 11, 12, 14, 15], 20)        # across an invalid beam
    assert len(r.clusters) == 1 and r.clusters[0].size == 5 and r.stage2_remerge_count == 1
    r = _dual([0.0, 0.08, 0.081, 0.082, 0.16], [10, 11, 12, 13, 14], 20, ainc=0.001)   # singleton extrema
    assert len(r.stage1_clusters) == 3 and [c.size for c in r.clusters] == [1, 3, 1] and r.stage2_remerge_count == 0
    assert len(_dual([0.0, 0.01, 0.02, 0.03], [10, 11, 12, 14], 20, wall=13).clusters) == 2
    assert len(_dual([0.0, 0.01, 0.02, 0.03], [10, 11, 12, 14], 20, outside=13).clusters) == 2
    assert len(_dual([0.0, 0.01, 0.02], [10, 11, 20], 24).clusters) == 2     # index gap
    r = _dual([0.0, 0.01, 0.50, 0.51], [10, 11, 13, 14], 20)                   # merge distance
    assert len(r.stage1_clusters) == 2 and len(r.clusters) == 2
    sel = P.nearest_dual_stage_cluster(12, 0.06, 0.0, [(10, 0.0, 0.0), (11, 0.08, 0.0)],
                                       np.zeros(20, np.int8), 0.1, 8)
    assert sel == 1
    assert _dual([], [], 0).clusters == []
    assert [c.size for c in _dual([0.0], [3], 4).clusters] == [1]


def test_boundary_interpolation_and_inside_ratio():
    s = np.array([0.0, 10.0, 20.0, 30.0])
    args = (s, np.array([1.0, 2, 3, 4]), np.array([2.0, 4, 6, 8]), np.array([0.9, 1.9, 2.9, 3.9]),
            np.array([1.9, 3.9, 5.9, 7.9]))
    b = P.boundary_at_s(5.0, 40.0, *args, True)
    assert (b.raw_left, b.raw_right, b.inflated_left, b.inflated_right) == pytest.approx((1.5, 3.0, 1.4, 2.9))
    b = P.boundary_at_s(35.0, 40.0, *args, True)
    assert (b.raw_left, b.raw_right) == pytest.approx((2.5, 5.0))
    b = P.boundary_at_s(10.0, 40.0, *args, False)
    assert (b.raw_left, b.raw_right) == (1.0, 2.0)
    assert P.passes_inside_ratio(3, 10, 0.7) and not P.passes_inside_ratio(4, 10, 0.7)
    assert P.passes_inside_ratio(0, 1, 1.0) and not P.passes_inside_ratio(0, 0, 0.0)


def test_wall_reference_keeps_first_geometry():
    xs, ones = [0.0, 2, 4, 6, 8, 10], [1.0] * 6
    wall = P.WallReference(xs, [0.0] * 6, xs, ones, ones, 0.1)
    cur = P.SimpleFrenetConverter(xs, [0.5] * 6)
    assert wall.track_length() == 10.0
    assert wall.conv.get_frenet(5.0, 0.9) == pytest.approx((5.0, 0.9)) and cur.get_frenet(5.0, 0.9) == \
        pytest.approx((5.0, 0.4))
    b = wall.boundary_at(5.0, True)
    assert b.inflated_left == pytest.approx(0.9)
    wall.set_inflation(0.3)
    assert wall.inflated_left[0] == pytest.approx(0.7) and list(wall.raw_left) == ones
    with pytest.raises(ValueError):
        P.WallReference(xs, [0.0] * 6, [0.0, 2.0], ones, ones, 0.1)
    with pytest.raises(ValueError):
        P.WallReference([0.0], [0.0], [0.0], [1.0], [1.0], 0.1)


# ============================================================================================ tracking_core
def obstacle(s=5.0, d=0.1, size=0.3, theta=0.0, e1=0.0, e2=0.0, gtype=GEOMETRY_UNCONFIRMED):
    return Obstacle(s_center=s, d_center=d, size=size, theta=theta, extent_1=e1, extent_2=e2, geometry_type=gtype)


def obstacle_with_odom(s, d, ox, oy, valid=True):
    m = obstacle(s, d)
    m.odom_x, m.odom_y, m.odom_position_valid = ox, oy, valid
    return m


def odom_sample(x, y, valid=True, tangent=(1.0, 0.0), tangent_valid=True):
    return P.OdomMotionSample(x, y, valid, tangent, tangent_valid)


def H(*a):
    return P.TrackHistoryEntry(*a)


def static_track(tid):
    tr = P.KalmanTrack(tid, obstacle(), 0.0, 0, 0.06, 2.0)
    tr.history = [H(0.0, 5.00, 0.10, 0.30), H(0.1, 5.01, 0.10, 0.30), H(0.2, 4.99, 0.11, 0.31),
                  H(0.3, 5.00, 0.09, 0.29), H(0.4, 5.01, 0.10, 0.30), H(0.5, 4.99, 0.10, 0.30),
                  H(0.6, 5.00, 0.10, 0.30)]
    tr.update_mean(30.0)
    tr.motion_state, tr.static_flag, tr.classification_reason = P.MOTION_STATIC, True, "STD_STATIC"
    tr.static_anchor_valid = True
    tr.static_anchor_s, tr.static_anchor_d, tr.static_anchor_size = 5.0, 0.1, 0.3
    tr.static_anchor_geometry_s, tr.static_anchor_geometry_d = 5.0, 0.1
    tr.theta, tr.extent_1, tr.extent_2 = 0.8, 0.42, 0.18
    tr.static_anchor_theta, tr.static_anchor_extent_1, tr.static_anchor_extent_2 = 0.4, 0.55, 0.25
    return tr


def set_speed(tr, vs):
    tr.x[1] = vs
    tr.motion_vs_odom = vs
    tr.motion_speed_valid = True


def classify_cfg(tr):
    tr.classify(30.0, 5, 8, 0.5, 0.25, 0.30, 1.0, 8, 0.05)


def update_with_odom(tr, s, d, t, smp, dt=0.025):
    tr.predict(dt, 1.5)
    tr.update(obstacle_with_odom(s, d, smp.x, smp.y, smp.position_valid), t, 30.0, 0.06, 3.0, 5, 8, 0.5, 0.25, 0.30,
              1.0, 8, 0.05, smp)


def run_to_dynamic_candidate(tr):
    st = dict(time=0.0, odom_x=2.0)
    for step in range(1, 61):
        st["time"] = 0.025 * step
        st["odom_x"] = 2.0 + 1.5 * st["time"]
        update_with_odom(tr, 5.0 + 1.5 * st["time"], 0.1, st["time"], odom_sample(st["odom_x"], 0.0))
        if tr.effective_motion_state() == P.MOTION_DYNAMIC_CANDIDATE:
            break
    return st


def advance_ttl(tr, dt, visible=False):
    return P.advance_unmatched_track_lifetime(tr, dt, visible, 0.5, 0.3, 0.5, 4.0, 15.0)


def test_kalman_update_python_golden_fixture_across_lap():
    first = Obstacle(s_center=9.8, d_center=0.2, size=0.4, theta=0.2, extent_1=0.4, extent_2=0.2)
    tr = P.KalmanTrack(1, first, 1.0, 0, 0.06, 2.0)
    tr.predict(0.1, 3.0)
    second = Obstacle(s_center=0.1, d_center=0.25, size=0.45, theta=0.7, extent_1=0.52, extent_2=0.24)
    tr.update(second, 1.1, 10.0, 0.06, 3.0, 5, 1, 0.5, 0.16, 0.2, 0.6, 4, 0.05)
    exp = [0.0772272008434367, 2.5587770163415824, 0.24620453347390617, 0.42646283605693186]
    assert np.allclose(tr.x, exp, atol=1e-12, rtol=0)
    assert tr.covariance[0, 0] == pytest.approx(0.00332672641012125, abs=1e-14)
    assert tr.covariance[0, 1] == pytest.approx(0.03070532419609911, abs=1e-14)
    assert tr.covariance[1, 1] == pytest.approx(0.6399156562994204, abs=1e-13)
    assert tr.mean[0] == pytest.approx(9.95, abs=1e-12) and tr.mean[1] == pytest.approx(0.225, abs=1e-15)
    assert tr.current_lap == 1 and tr.hits == 2 and len(tr.history) == 2
    assert (tr.theta, tr.extent_1, tr.extent_2) == (0.7, 0.52, 0.24)


def test_ttl_rules():
    tr = P.KalmanTrack(301, obstacle(), 0.0, 0, 0.06, 2.0)
    tr.motion_state = P.MOTION_STATIC_CANDIDATE
    assert advance_ttl(tr, 0.5) == P.EXP_NONE and tr.time_since_match == 0.5
    assert advance_ttl(tr, 0.01) == P.EXP_UNCLASSIFIED
    tr = static_track(303)                                  # hidden static: only the hidden TTL runs
    assert advance_ttl(tr, 0.51) == P.EXP_NONE and tr.time_since_match == 0.0
    assert advance_ttl(tr, 14.49) == P.EXP_NONE
    assert advance_ttl(tr, 0.01) == P.EXP_HIDDEN
    tr = static_track(433)                                  # visible static: static TTL
    assert advance_ttl(tr, 0.29, True) == P.EXP_NONE
    assert advance_ttl(tr, 0.02, True) == P.EXP_STATIC
    assert P.unmatched_track_expiration_parameter_name(P.EXP_STATIC) == "tracking.ttl_static_sec"
    tr = P.KalmanTrack(430, obstacle(), 0.0, 0, 0.06, 2.0)
    tr.motion_state, tr.static_flag = P.MOTION_DYNAMIC_CANDIDATE, False
    assert advance_ttl(tr, 0.5) == P.EXP_NONE and advance_ttl(tr, 0.01) == P.EXP_DYNAMIC_CANDIDATE
    tr = P.KalmanTrack(432, obstacle(), 0.0, 0, 0.06, 2.0)
    tr.static_flag, tr.dynamic_latched = False, True
    assert advance_ttl(tr, 4.0) == P.EXP_NONE and advance_ttl(tr, 0.01) == P.EXP_CONFIRMED_OPPONENT


def test_static_and_dynamic_classification_original_rules():
    m = Obstacle(s_center=2.0, d_center=0.1, size=0.4)
    st = P.KalmanTrack(2, m, 0.0, 0, 0.06, 2.0)
    st.history += [H(i * 0.1, 2.0, 0.1) for i in range(1, 7)]
    st.update_mean(10.0)
    set_speed(st, 0.4)
    st.x[3] = 0.3
    st.covariance[1, 1] = st.covariance[3, 3] = 5.0
    st.motion_state = P.MOTION_STATIC_CANDIDATE
    st.classify(10.0, 5, 1, 0.5, 0.16, 0.2, 0.6, 4, 0.05)
    assert st.static_flag is True and st.classification_reason == "STABLE_FOR_CONFIRMATION"
    assert st.x[1] == 0.0 and st.x[3] == 0.0 and st.covariance[1, 1] == pytest.approx(0.05 ** 2)
    dy = P.KalmanTrack(3, m, 0.0, 0, 0.06, 2.0)
    dy.history += [H(i * 0.1, 2.0 + i * 0.1, 0.1) for i in range(1, 7)]
    dy.update_mean(10.0)
    set_speed(dy, 1.0)
    for _ in range(5):
        dy.classify(10.0, 5, 1, 0.5, 0.16, 0.2, 0.6, 4, 0.05)
    assert dy.static_flag is False and dy.classification_reason == "SPEED"
    assert dy.effective_motion_state() == P.MOTION_DYNAMIC_CANDIDATE and not dy.is_confirmed_opponent()


def test_static_confirmation_after_hits_and_time():
    """track becomes STATIC_CANDIDATE at hits == min_hits (8) and STATIC once 0.5 s of stable history exist"""
    tr = P.KalmanTrack(9, obstacle_with_odom(5.0, 0.1, 2.0, 0.0), 0.0, 0, 0.06, 2.0)
    tr.update_odom_motion(odom_sample(2.0, 0.0), 0.0)
    states = []
    for step in range(1, 40):
        update_with_odom(tr, 5.0 + 0.005 * (-1) ** step, 0.1, 0.025 * step, odom_sample(2.0, 0.0))
        states.append((tr.hits, round(tr.history[-1].time - tr.history[0].time, 6), tr.effective_motion_state()))
    first_cand = next(s for s in states if s[2] == P.MOTION_STATIC_CANDIDATE)
    first_static = next(s for s in states if s[2] == P.MOTION_STATIC)
    assert first_cand[0] == 8
    assert first_static[1] >= 0.5 and first_static[0] == 21          # hit 21 = 0.5 s after the first
    assert tr.static_anchor_valid and tr.static_anchor_s == pytest.approx(5.0, abs=0.006)
    ps = tr.publish_state(0.0, 30.0)
    assert ps.is_static and ps.size == 0.20 and ps.vs == 0.0


def test_dynamic_candidate_then_confirmed_opponent_by_odom_displacement():
    tr = P.KalmanTrack(301, obstacle_with_odom(5.0, 0.1, 2.0, 0.0), 0.0, 0, 0.06, 2.0)
    for step in range(1, 17):
        t = 0.025 * step
        update_with_odom(tr, 5.0 + 2.0 * t, 0.1, t, odom_sample(2.0 + 2.0 * t, 0.0))
    assert tr.motion_vs_odom == pytest.approx(2.0, abs=1e-9)
    assert tr.effective_motion_state() == P.MOTION_DYNAMIC_CANDIDATE and tr.classification_reason == "SPEED"
    assert not tr.publish_state(0.0, 30.0).is_static and not tr.is_confirmed_opponent()
    for step in range(17, 61):
        t = 0.025 * step
        update_with_odom(tr, 5.0 + 2.0 * t, 0.1, t, odom_sample(2.0 + 2.0 * t, 0.0))
    assert tr.is_confirmed_opponent() and tr.classification_reason == "ODOM_DISPLACEMENT"


def test_localization_drift_is_not_motion():
    tr = P.KalmanTrack(300, obstacle_with_odom(5.0, 0.1, 2.0, 0.0), 0.0, 0, 0.06, 2.0)
    for step in range(1, 21):
        update_with_odom(tr, 5.0 + 0.05 * step, 0.1, 0.025 * step, odom_sample(2.0, 0.0))
    assert abs(tr.x[1]) > 1.0 and tr.motion_speed_valid and tr.motion_vs_odom == pytest.approx(0.0, abs=1e-9)
    assert tr.dynamic_speed_exceed_count == 0 and tr.effective_motion_state() != P.MOTION_DYNAMIC_CANDIDATE


def test_early_motion_at_hit_eight():
    tr = P.KalmanTrack(220, obstacle_with_odom(5.0, 0.1, 2.0, 0.0), 0.0, 0, 0.06, 2.0)
    tr.update_odom_motion(odom_sample(2.0, 0.0), 0.0)
    t, ox, oy, s = 0.0, 2.0, 0.0, 5.0
    for k in range(7):
        ang = k * 10.0 * PI / 180.0
        tan = (math.cos(ang), math.sin(ang))
        step = 3.0 * 0.025
        t += 0.025
        ox, oy, s = ox + tan[0] * step, oy + tan[1] * step, s + step
        update_with_odom(tr, s, 0.1, t, odom_sample(ox, oy, True, tan))
    assert tr.hits == 8 and len(tr.warmup_forward_speeds) == 7
    assert tr.warmup_clean_forward_displacement == pytest.approx(0.525, abs=1e-9)
    assert tr.effective_motion_state() == P.MOTION_DYNAMIC_CANDIDATE and tr.classification_reason == "EARLY_MOTION"


def test_false_dynamic_recovers_to_static_path():
    tr = P.KalmanTrack(412, obstacle_with_odom(5.0, 0.1, 2.0, 0.0), 0.0, 0, 0.06, 2.0)
    st = run_to_dynamic_candidate(tr)
    assert tr.effective_motion_state() == P.MOTION_DYNAMIC_CANDIDATE
    frozen = 5.0 + 1.5 * st["time"]
    start = st["time"]
    rec = False
    for _ in range(20):
        st["time"] += 0.025
        update_with_odom(tr, frozen, 0.1, st["time"], odom_sample(st["odom_x"], 0.0))
        rec = tr.effective_motion_state() != P.MOTION_DYNAMIC_CANDIDATE
        if rec:
            break
    assert rec and tr.effective_motion_state() == P.MOTION_STATIC_CANDIDATE
    assert tr.classification_reason == "FALSE_DYNAMIC_RECOVERED" and not tr.recovery_window
    assert tr.history[0].time >= start and 0.15 <= tr.history[-1].time - tr.history[0].time < 0.5
    became = False
    for _ in range(14):
        st["time"] += 0.025
        update_with_odom(tr, frozen, 0.1, st["time"], odom_sample(st["odom_x"], 0.0))
        became = tr.effective_motion_state() == P.MOTION_STATIC
        if became:
            break
    assert became and tr.static_anchor_s == pytest.approx(frozen, abs=1e-6)


def test_released_static_rolls_back_onto_anchor():
    tr = static_track(413)
    tr.hits = 8
    tr.history[-1] = H(0.7, 5.0, 0.45, 0.3)
    tr.update_mean(30.0)
    for _ in range(8):
        set_speed(tr, 1.2)
        classify_cfg(tr)
    assert tr.effective_motion_state() == P.MOTION_DYNAMIC_CANDIDATE and tr.rollback_static_anchor is not None
    for step in range(1, 21):
        t = 0.8 + 0.025 * step
        tr.update_odom_motion(odom_sample(3.0, 0.0), t)
        tr.history.append(H(t, 5.0, 0.45, 0.3))
        tr.update_mean(30.0)
        classify_cfg(tr)
        if tr.effective_motion_state() != P.MOTION_DYNAMIC_CANDIDATE:
            break
    assert tr.effective_motion_state() == P.MOTION_STATIC and tr.static_anchor_s == 5.0 and tr.static_anchor_d == 0.1
    assert tr.rollback_static_anchor is None and tr.x[1] == 0.0


def test_static_anchor_median_and_nominal_geometry():
    tr = static_track(5)
    tr.static_flag, tr.motion_state, tr.static_anchor_valid = None, P.MOTION_STATIC_CANDIDATE, False
    tr.history = [H(0.0, 4.98, 0.09, 0.29, 0.02, 0.50, 0.22), H(0.1, 5.00, 0.10, 0.30, 0.02 + PI * 0.5, 0.21, 0.49),
                  H(0.2, 5.01, 0.11, 0.31, PI - 0.01, 0.51, 0.20), H(0.3, 5.00, 4.00, 8.00, 0.80, 0.80, 0.001),
                  H(0.4, 4.99, 0.10, 0.30), H(0.5, 5.02, 0.12, 0.32, 0.03, 0.52, 0.23),
                  H(0.6, 5.00, 0.10, 0.30, 0.01, 0.48, 0.19)]
    tr.theta, tr.extent_1, tr.extent_2 = 0.80, 0.80, 0.001
    tr.update_mean(30.0)
    tr.classify(30.0, 5, 1, 0.5, 10.0, 20.0, 0.6, 4, 0.05)
    assert tr.static_flag is True and tr.static_anchor_valid
    assert (tr.static_anchor_s, tr.static_anchor_d, tr.static_anchor_size) == pytest.approx((5.0, 0.1, 0.2), abs=1e-12)
    assert tr.static_anchor_theta == pytest.approx(0.02, abs=1e-12)
    assert (tr.static_anchor_observed_extent_1, tr.static_anchor_observed_extent_2) == pytest.approx((0.5, 0.21))
    assert tr.static_anchor_geometry_type == GEOMETRY_UNCONFIRMED and not tr.static_anchor_geometry_degenerate
    n = P.nominal_static_planning_obb(1.0, 0.0, 0.0, 0.18, 0.03, GEOMETRY_PROVISIONAL, 1.0, -1.0, True)
    assert (n.x, n.y, n.theta) == pytest.approx((1.0, 0.085, 0.0), abs=1e-12)
    n = P.nominal_static_planning_obb(1.0, 0.0, 0.0, 0.20, 0.16, GEOMETRY_UNCONFIRMED, 0.0, -1.0, True)
    assert (n.x, n.y) == pytest.approx((1.0, 0.02), abs=1e-12)
    n = P.nominal_static_planning_obb(1.0, 0.0, 0.0, 0.16, 0.12, GEOMETRY_UNCONFIRMED, 0.0, -1.0, True)
    assert (n.x, n.y) == pytest.approx((1.02, 0.04), abs=1e-12)
    e = P.provisional_planning_obb(1.0, 0.0, 1.0, 0.0, 0.0, 0.18, 0.40, 0.0, 0.0, True)
    assert (e.x, e.y, e.extent_1, e.extent_2) == pytest.approx((1.11, 0.0, 0.40, 0.40), abs=1e-12)
    tr = static_track(74)
    tr.history = []
    for i, (x, y, t_) in enumerate(zip([1.00, 1.02, 0.99, 1.01, 1.30], [2.00, 1.99, 2.01, 2.00, 1.70],
                                       [0.20, 0.21, 0.19, 0.20, 1.77])):
        tr.history.append(P.TrackHistoryEntry(0.1 * i, 5.0, 0.1, 0.24, 0.2, 0.20, 0.16, GEOMETRY_UNCONFIRMED,
                                              nominal_center_x=x, nominal_center_y=y, nominal_theta=t_,
                                              nominal_fit_confidence=0.7, nominal_fit_valid=True))
    tr.static_anchor_valid = False
    tr.initialize_static_anchor(30.0)
    assert tr.static_anchor_nominal_fit_valid
    assert (tr.static_anchor_nominal_center_x, tr.static_anchor_nominal_center_y, tr.static_anchor_nominal_theta) == \
        pytest.approx((1.01, 2.00, 0.20), abs=1e-12)


def test_publish_state_and_association_reference():
    tr = static_track(6)
    tr.static_anchor_geometry_s, tr.static_anchor_geometry_d = 5.2, 0.15
    tr.x[:] = [8.0, 1.5, -0.4, 0.2]
    tr.size = 0.8
    a = tr.publish_state(0.5, 30.0)
    assert (a.s, a.d, a.size, a.vs, a.vd, a.is_static, a.theta) == (5.2, 0.15, 0.20, 0.0, 0.0, True, 0.4)
    tr.static_flag = False
    d = tr.publish_state(0.5, 30.0)
    assert (d.s, d.d, d.size, d.vs, d.is_static, d.theta) == pytest.approx((8.75, -0.3, 0.8, 1.5, False, 0.8))
    tr.static_flag, tr.motion_state = None, P.MOTION_STATIC_CANDIDATE
    assert tr.publish_state(0.5, 30.0).is_static
    tr = static_track(8)
    tr.x[0], tr.x[2] = 5.4, 0.1
    m = tr.association_metrics(obstacle(5.05, 0.1), 30.0)
    assert m.selected_reference == P.REF_STATIC_ANCHOR and m.selected_distance == pytest.approx(0.05)
    tr.static_flag = False
    assert tr.association_metrics(obstacle(5.05, 0.1), 30.0).selected_reference == P.REF_KF


def test_merge_rules():
    def cand(tid, hits):
        t = P.KalmanTrack(tid, obstacle_with_odom(5.0, 0.1, 2.0, 0.0), 0.0, 0, 0.06, 2.0)
        t.hits, t.motion_state, t.static_flag = hits, P.MOTION_DYNAMIC_CANDIDATE, False
        t.classification_reason = "SPEED"
        t.dynamic_speed_exceed_count, t.candidate_forward_displacement = 5, 0.18
        return t
    s, a = cand(420, 12), cand(421, 4)
    r = P.merge_track_pair(s, a, 30.0, 0.5, 0.05)
    assert r.survivor is s and s.dynamic_speed_exceed_count == 0 and s.candidate_forward_displacement == 0.0
    assert s.effective_motion_state() == P.MOTION_DYNAMIC_CANDIDATE and s.hits == 16 and s.id == 420
    s, a = cand(422, 12), cand(423, 4)
    a.dynamic_latched, a.classification_reason = True, "ODOM_DISPLACEMENT"
    P.merge_track_pair(s, a, 30.0, 0.5, 0.05)
    assert s.is_confirmed_opponent() and s.classification_reason == "ODOM_DISPLACEMENT"
    surv = P.KalmanTrack(1, obstacle(), 0.0, 0, 0.06, 2.0)
    surv.hits = 30
    absorbed = static_track(2)
    r = P.merge_track_pair(surv, absorbed, 30.0, 0.5, 0.05)
    assert r.anchor_transferred and surv.static_flag is True and surv.static_anchor_s == 5.0


def test_reprojection_keeps_map_position():
    def line(off, length=30.0):
        xs = np.arange(0.0, length + 1e-9, 0.5)
        return P.SimpleFrenetConverter(xs, np.full(xs.size, off))
    tr = static_track(77)
    frm, to = line(0.0), line(0.4)
    before = frm.get_cartesian(tr.x[0], tr.x[2])
    r = P.reproject_track_to_frenet_frame(tr, frm, to, to.track_length, 0.10)
    assert r.succeeded and tr.effective_motion_state() == P.MOTION_STATIC
    assert to.get_cartesian(tr.x[0], tr.x[2]) == pytest.approx(before, abs=1e-9)
    assert tr.x[2] == pytest.approx(0.1 - 0.4, abs=1e-9) and tr.static_anchor_d == pytest.approx(-0.3, abs=1e-9)
    tr = static_track(80)
    s0 = tr.x[0]
    assert not P.reproject_track_to_frenet_frame(tr, frm, line(0.0, 1.0), 1.0, 0.10).succeeded and tr.x[0] == s0


# ============================================================================================ end to end
def corridor_wpnts(length=30.0, half_width=1.0):
    xs = np.arange(0.0, length + 1e-9, 0.1)
    n = xs.size
    return Wpnts.from_columns(s_m=xs.copy(), x_m=xs, y_m=np.zeros(n), d_left=np.full(n, half_width),
                              d_right=np.full(n, half_width), psi_rad=np.zeros(n))


def box_segments(cx, cy, size, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    h = size / 2.0
    corners = [(cx + c * a - s * b, cy + s * a + c * b) for a, b in ((-h, -h), (h, -h), (h, h), (-h, h))]
    return [(corners[i], corners[(i + 1) % 4]) for i in range(4)]


def raycast(pose: Pose2D, segments, n=1081, angle_min=-2.35619449, inc=0.004363323, rmax=30.0, noise=0.0, rng=None):
    ang = pose.yaw + angle_min + inc * np.arange(n)
    dx, dy = np.cos(ang), np.sin(ang)
    best = np.full(n, np.inf)
    for (ax, ay), (bx, by) in segments:
        ex, ey = bx - ax, by - ay
        den = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((ax - pose.x) * ey - (ay - pose.y) * ex) / den
            u = ((ax - pose.x) * dy - (ay - pose.y) * dx) / den
        hit = (np.abs(den) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
        best = np.where(hit & (t < best), t, best)
    if noise and rng is not None:
        best = best + rng.normal(0, noise, n)
    best[best > rmax] = np.inf
    return Scan(ranges=best.astype(np.float32), range_max=rmax, angle_min=angle_min, angle_increment=inc,
                angle_max=angle_min + inc * (n - 1))


WALLS = [((-5.0, 1.0), (40.0, 1.0)), ((-5.0, -1.0), (40.0, -1.0))]


def run_scene(boxes_at, duration, car_v=0.0, noise=0.005, seed=0, latency=0.004):
    """car on the corridor centre line from x=0; boxes_at(t) -> list of (cx, cy, size); returns per-cycle outputs"""
    w = corridor_wpnts()
    det, trk = P.Detector(), P.Tracker()
    det.set_path(w)
    trk.set_path(w)
    rng = np.random.default_rng(seed)
    outs = []
    dt = 0.025
    for k in range(int(round(duration / dt))):
        t = k * dt
        base0 = Pose2D(t, car_v * t, 0.0, 0.0)
        base1 = Pose2D(t + dt, car_v * (t + dt * 1080 / 1081), 0.0, 0.0)
        lp0, lp1 = P.laser_pose_from_base(base0), P.laser_pose_from_base(base1)
        segs = list(WALLS)
        for bx, by, size in boxes_at(t):
            segs += box_segments(bx, by, size)
        scan = raycast(lp0, segs, noise=noise, rng=rng)
        scan.stamp = t
        car_map = Odom(t, base0.x, base0.y, 0.0, car_v, frame="map")
        car_odom = Odom(t, base0.x, base0.y, 0.0, car_v, frame="odom")
        raw = det.update(t, scan, lp0, lp1, lp0, lp1)
        pub = trk.update(t + latency, raw, FrenetOdom(t, base0.x + 0.0, 0.0, car_v, 0.0), car_map, car_odom, scan, lp0)
        outs.append((t, raw, pub, [tr.effective_motion_state() for tr in trk.tracks]))
    return outs, det, trk


@pytest.mark.parametrize("size", [0.30, 0.20])
def test_end_to_end_static_box_in_corridor(size):
    """Box straight ahead: only its front face is visible (LINE_LIKE), so the published STATIC obstacle is HYU's
    nominal 0.20 m square rebuilt behind that face: s = front face + 0.10 (= true centre for a 0.20 m box,
    0.05 m short of it for a 0.30 m box), d = true d."""
    bx, by = 4.0, 0.25
    outs, det, trk = run_scene(lambda t: [(bx, by, size)], 1.5)
    raws = [o[1] for o in outs if o[1] is not None]
    assert len(raws) == len(outs)                                    # 40 Hz scans all pass the token bucket
    assert all(len(r.obstacles) == 1 for r in raws)
    first_pub = next(t for t, _, pub, _ in outs if pub is not None and pub[0].obstacles)
    first_static = next(t for t, _, _, st in outs if st == [P.MOTION_STATIC])
    assert first_pub == pytest.approx(7 * 0.025)                       # published from hit 8 (min_hits) on
    assert first_static == pytest.approx(20 * 0.025)                   # 0.5 s of stable history after the first hit
    obs, raw = outs[-1][2]
    assert len(obs.obstacles) == 1 and len(raw.obstacles) == 0
    o = obs.obstacles[0]
    assert o.is_static and o.size == 0.20 and o.vs == 0.0
    assert o.s_center == pytest.approx(bx - size / 2.0 + 0.10, abs=0.015), o.s_center
    assert o.d_center == pytest.approx(by, abs=0.01), o.d_center
    assert o.s_end - o.s_start == pytest.approx(0.20, abs=1e-6)


def test_end_to_end_moving_box_becomes_opponent_and_static_box_ttl():
    # an opponent 2 m/s ahead in the same lane
    outs, det, trk = run_scene(lambda t: [(3.0 + 2.0 * t, -0.3, 0.30)], 2.0)
    states = [trk.tracks[0].effective_motion_state()] if trk.tracks else []
    assert states == [P.MOTION_CONFIRMED_OPPONENT]
    obs, raw = outs[-1][2]
    assert len(raw.obstacles) == 1 and not raw.obstacles[0].is_static
    assert raw.obstacles[0].vs == pytest.approx(2.0, abs=0.3)
    # a static box that disappears at t = 1.0 s: deleted by the static TTL (0.3 s) because the scan sees past it
    outs, det, trk = run_scene(lambda t: [(4.0, 0.25, 0.20)] if t < 1.0 else [], 1.6)
    present = [(t, len(pub[0].obstacles)) for t, _, pub, _ in outs if pub is not None]
    last_seen = max(t for t, n in present if n > 0)
    # time_since_match grows 0.025 per unmatched visible frame; 12 * 0.025 = 0.30000000000000004 > 0.3 expires it on
    # the 12th unmatched frame (t = 1.275), so the last publication with the box is t = 1.25
    assert last_seen == pytest.approx(1.25, abs=1e-9)
    assert not trk.tracks


def test_token_bucket_and_missing_pose():
    w = corridor_wpnts()
    det = P.Detector()
    det.set_path(w)
    scan = raycast(P.laser_pose_from_base(Pose2D()), WALLS)
    assert det.update(0.0, scan, None) is None                     # map pose unavailable: scan dropped
    det = P.Detector()
    det.set_path(w)
    got = [det.update(1.0 + k * 0.005, scan, P.laser_pose_from_base(Pose2D())) is not None for k in range(12)]
    # 200 Hz callbacks against a 40 Hz bucket with 2 scans of burst
    assert got[:2] == [True, True] and sum(got) < 6


def test_params_effective_and_alternative_pipelines():
    det = P.Detector()
    # YAML values override the C++ declare defaults; keys the YAML lacks keep the defaults
    assert det.params["detect.max_obs_size"] == 0.6 and det.params["detect.boundaries_inflation"] == 0.08
    assert det.params["detect.pitch_guard"] is False and det.params["odom_frame"] == "odom"
    trk = P.Tracker()
    assert trk.params["tracking.min_hits"] == 8 and trk.params["tracking.ttl_hidden_sec"] == 30.0
    assert trk.params["tracking.sigma_accel"] == 1.5
    trk.set_lap(10)
    assert trk.ttl_hidden_sec == 30.0
    trk.set_lap(11)
    assert trk.ttl_hidden_sec == 1.0
    w = corridor_wpnts()
    pose = P.laser_pose_from_base(Pose2D())
    scan = raycast(pose, WALLS + box_segments(3.0, 0.3, 0.2))
    for flags in ({"detect": {"use_dual_stage": False}},
                  {"detect": {"use_dual_stage": False, "use_point_filter": False}}):
        d = P.Detector(flags)
        d.set_path(w)
        out = d.update(0.0, scan, pose, pose)
        assert out is not None
        boxes = [o for o in out.obstacles if abs(o.s_center - 3.0) < 0.2]
        assert len(boxes) == 1 and abs(boxes[0].d_center - 0.3) < 0.1, flags
