"""HYU_WS static-obstacle SQP avoidance planner (`planning/hyu_sqp_planner`), ported to Python.

Ported files (commit 5398fba): `src/sqp_avoidance_node.cpp` (node shell), `src/sqp_planner_core.cpp` (the optimisation),
`src/track_model.cpp` (closed-loop reference model), `include/hyu_sqp_planner/committed_path_exit.hpp` (exit debounce).
Parameters: `config/sqp_planner.yaml` (copied verbatim to `library/drivers/hyu_ws/params/sqp_planner.yaml`), the
race launch overrides of `launch/sqp_planning.launch.py` (enable_static_avoidance=true, enable_dynamic_avoidance=false,
commit_static_path_until_new_obstacle=true), and the node's `declare_parameter` defaults for anything the YAML lacks.
`mod=real` / `state_machine_mode=head_to_head` of the race launch are arguments of other nodes, not of this one.

API
---
    sqp = SqpAvoidance(params=None, overrides=None, start_time=0.0)
    sqp.set_global(wpnts, t=None)      # /global_waypoints        (Wpnts; geometry)
    sqp.set_scaled(wpnts, t=None)      # /global_waypoints_scaled (Wpnts; sector-scaled vx)
    sqp.set_state(text)                # /state, "StateType.X"
    out = sqp.update(t, obstacles=None, frenet=None)   # one timer cycle -> OTWpnts | None

`update` is the node's wall timer: call it at `planning_rate_hz` = 20 Hz (YAML) with the simulator time `t` [s].
`obstacles` is the latest `/perception/obstacles` ObstacleArray received since the previous cycle (None: nothing new;
the previous one ages), `frenet` the latest `/car_state/frenet/odom` FrenetOdom (None: nothing new). Both count as
received at `t` (the node measures freshness by receipt time, not header stamps). `set_global`/`set_scaled` with
`t=None` mean "republished every cycle" (their publishers run a 10 Hz timer forever), so they never go stale; pass `t`
to emulate a real receipt time / a dropout. The return is what the node publishes on `/planner/avoidance/otwpnts`
that cycle: an OTWpnts with a path, an OTWpnts with empty `wpnts` (the node's "fresh empty path"), or None when the
node publishes nothing (stale/missing inputs while a committed path is retained: the original then only publishes
diagnostics, and the state machine keeps using its last message until its own TTL expires).

Path-epoch matching: the node pairs `/global_waypoints`, `/global_waypoints_scaled` and
`/car_state/frenet/odom_path_synchronized` only when all three header stamps are equal (the sector tuner copies the
global header; the Frenet converter stamps the synchronized odom with the last global stamp it received). Here the
global and scaled `Wpnts.stamp` must be equal, and the Frenet sample is taken as synchronized with the current global
(`update(..., frenet_path_stamp=...)` overrides that). An unmatched set keeps the last matched set, as the original.

Rate: 20 Hz (`planning_rate_hz`). Obstacles must be valid f110 obstacles: finite, `size > 0`, d_right <= d_center
<= d_left, not `is_actually_a_gap` (the tracker publishes static boxes as 0.2 m squares with size 0.2, is_static=True);
anything else is dropped like the original drops it.

Solver
------
The original runs NLopt LD_SLSQP (NLopt 2.7.1 on Ubuntu 22.04). Here the SLSQP core is SciPy's Fortran SLSQP
(`scipy.optimize._slsqp.slsqp`, D. Kraft's code - the same code NLopt's slsqp.c is an f2c translation of), driven by
a line-by-line port of NLopt's own driver loop (`nlopt_slsqp` in nlopt/src/algs/slsqp/slsqp.c, v2.7.1): Kraft's
internal accuracy test is disabled (acc = 0), and the run stops only on NLopt's rules - ftol_abs / xtol_abs between
consecutive accepted iterates, maxeval counted per objective evaluation (line search included), the plan-wide time
budget, the relaxed mode-8 test - and returns NLopt's best feasible point, with NLopt's per-constraint tolerances.
Negative NLopt results throw in the original's C++ API (roundoff-limited, failure, invalid args); they reject the
candidate here as there. Objective, equality and obstacle Jacobians are analytic (as in the C++); the curvature and
dense-PCHIP Jacobians are the original's central finite differences (step `curvature_fd_step` 1e-5), evaluated in
one vectorised batch with the C++ operation order: at a given point every objective value, gradient, constraint value
and Jacobian entry is bit-identical to the original's (checked against the original compiled here).
Requires SciPy's Fortran SLSQP with its reverse-communication interface (`scipy.optimize._slsqp.slsqp`, SciPy <= 1.15;
SciPy 1.16 replaced it) - the import fails with a clear message otherwise.

Fidelity, measured against the original core (sqp_planner_core.cpp + track_model.cpp compiled on this machine with
NLopt 2.7.1, instrumented only to count evaluations) on 800 random raceline plans (1-4 boxes, race parameters,
unlimited budget): same success / failure stage / side sequence in 799, same NLopt evaluation count in 762, output
path difference p50 7e-8 m, p90 4e-5 m, p99 1.1-1.6 cm, max 5-80 cm (a run that ftol stops one iteration apart).
That residual is rounding: SciPy's Fortran (Lawson's dnrm2, LINPACK drotg) and NLopt's C round differently in the
last bit and the LSQ subproblem amplifies it (first QP step ~1e-7 m apart). Compiling the original C++ itself with FMA
contraction, as aarch64 GCC does on the car, moves it by the same kind of amount: 800/800 same outcome, p99 0.6-0.9 cm,
max 22-29 cm.

Plan-wide budget (`solver_time_limit_s` 0.06 s, one budget for the whole plan() call): `port_budget_mode`
  - "virtual" (default, deterministic): every NLopt evaluation charges a modelled on-car cost and the budget runs out
    on that virtual clock. Cost model fitted to the original C++ core (g++ -O2, NLopt 2.7.1) on a Ryzen 7 260 and
    scaled by `port_virtual_cpu_factor` = 4.0 for the car's Jetson Orin Nano (Cortex-A78AE 1.7 GHz; single-thread
    ~4x slower, an estimate - no on-car SQP timing was logged). Gradient evaluation (7.47e-6 + 1.81e-6 D) s,
    value-only evaluation 2.56e-5 s, candidate setup (2.77e-5 + 8.02e-6 * 2^N) s, D = dense constraint rows (100..214
    on the raceline). With these, ~50 gradient evaluations fit in 0.06 s: typical solves (10-30) finish on ftol as on
    the car, and the budget cuts only multi-candidate plans (the 08-27 race log shows "plan-wide solver time budget
    exhausted" as rare). Note the stack's documented build (`colcon build` without CMAKE_BUILD_TYPE) compiles the
    callbacks at -O0, which measured 5-7x slower here (gradient eval (3.13e-4 + 9.81e-6 D) s, setup
    (9.56e-5 + 5.95e-5 * 2^N) s); set `port_virtual_cost_*` to those to emulate such a build.
  - "wall": time.perf_counter, exactly as the original measures it (but on this Python, which is slower than the
    car's C++ - results then depend on the host machine and load).

Differences from the original
-----------------------------
Solver (NLopt SLSQP vs SciPy SLSQP, and how the port bridges them):
  1. Stopping rules. SciPy's `minimize(method="SLSQP")` stops on Kraft's acc test (|f-f0| < ftol or |s| < ftol, plus
     constraint violation < ftol, plus a multiplier test) and counts `maxiter` major iterations; NLopt sets acc = 0
     (all Kraft tests off) and stops on |f_k - f_{k-1}| < ftol_abs or all |x_k - x_{k-1}| < xtol_abs between accepted
     iterates (checked only on line-search completion, feasible or not), maxeval (each f call), maxtime. PORTED (the
     driver is NLopt's; SciPy's own `minimize` wrapper is not used).
  2. Returned point. NLopt returns the best point seen: the lowest f among points feasible within the per-constraint
     tolerances, or the least infeasible point while none is feasible; SciPy returns the last iterate. PORTED.
  3. Constraint tolerances. NLopt's tol vectors (here 1e-4 m eq/obstacle/dense bounds, 1e-3 1/m curvature) only decide
     "feasible" for that best-point bookkeeping; SciPy has none. PORTED.
  4. Bounds. NLopt rejects x0 outside the bounds (INVALID_ARGS); SciPy clips x0. NLopt clamps every line-search trial
     point into the bounds (slsqp.c "SGJ 2010"); SciPy's Fortran does not (its Python layer only clips the copy handed
     to the user function, gh-11403). Both clamp the QP step in lsq. PORTED (x0 check; trial point clamped in place).
  5. Infeasible start. Both accept an infeasible x0; NLopt's best-point rule then tracks the least infeasible point
     until a feasible one appears (PORTED). The core never starts outside the bounds (seed is clamped).
  6. Line-search evaluations. NLopt evaluates f and all gradients at the first trial step (mode -2) and skips the
     following gradient call when that step is accepted; SciPy evaluates f and the gradient in two calls. Same
     iterates, different counts; maxeval and the budget use NLopt's count. PORTED.
  7. Positive directional derivative (mode 8). Same BFGS-reset logic (5 resets); NLopt then returns FTOL_REACHED for
     a point feasible within tolerance (10x ftol_abs test vs the iteration start) and ROUNDOFF_LIMITED otherwise (a C++
     exception: candidate rejected); SciPy reports status 8 with the last x. PORTED.
  8. SciPy's Fortran resets the BFGS matrix on a singular update (s'u = 0 or s'Bs = 0); NLopt's C does not (it would
     divide by zero). NOT ported (inside the Fortran); only reachable with a zero step.
  9. SciPy's `badlin` flag (inconsistent linearisation blocks convergence) and the relaxed-convergence constraint sum
     at label 255 differ from NLopt's C; both only matter with acc > 0, so they are inert under acc = 0.
 10. Iteration cap: SciPy's Fortran always enforces itermx; NLopt passes 0 (ignored). The port passes 2^30.
 11. LSEI zeroes mg (NLopt) vs mg - mc (SciPy) multiplier slots; differs only when all variables are equality-fixed
     (never here: 3 equalities, 15 variables).
 12. Floating point: the Fortran helpers (Lawson's dnrm2, LINPACK drot/drotg) vs NLopt's C ones (scaled dnrm2, own
     Givens) differ in the last bit; the ill-conditioned LSQ subproblem turns that into ~1e-7 m on the first step and
     occasionally into a run that stops one iteration earlier or later (see Fidelity above).
 13. maxtime: NLopt's wall clock vs the port's virtual clock (default) or perf_counter ("wall"). The virtual clock
     charges the candidate setup once and every NLopt evaluation; it does not charge the post-validation of a rejected
     candidate (sub-millisecond in the C++).
Node / core:
 14. Time is the simulator time `t` passed in (the node uses the ROS clock for stamps and the steady clock for
     freshness and the exit debounce; in the simulator both are `t`). `last_switch_time` starts at `start_time`.
 15. Track fingerprints are 64-bit BLAKE2b hashes of the same fields (C++: FNV-1a); only equality is ever used.
 16. Markers, `/diagnostics`, `/planner/sqp/latency` and log throttling are dropped; `last_cycle` keeps the mode,
     replan reason and the last PlanResult for inspection. The ROS threading (reentrant subscriptions, mutexes) is
     replaced by the sequential set_* / update calls.
 17. The track model is rebuilt only when the waypoint content changes (the C++ rebuilds it every cycle from the
     same messages - identical result).
 18. outsideSide() of each obstacle is computed once per plan (the C++ recomputes the identical value per mask), and
     track samples that do not depend on the side assignment are shared across masks.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field, replace
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:   # D. Kraft's Fortran SLSQP with its reverse-communication state (SciPy <= 1.15)
    from scipy.optimize._slsqp import slsqp as _kraft_slsqp
except ImportError as _e:  # pragma: no cover
    raise ImportError("sqp.py drives SciPy's Fortran SLSQP (scipy.optimize._slsqp.slsqp, SciPy <= 1.15); this SciPy "
                      "does not provide it") from _e

from .common import FrenetOdom, ObstacleArray, OTWpnts, Wpnts, load_ros_params, parse_state

# ====================================================================================================== enums
SIDE_NONE, SIDE_LEFT, SIDE_RIGHT = 0, 1, 2
SIDE_NAMES = {SIDE_NONE: "none", SIDE_LEFT: "left", SIDE_RIGHT: "right"}

F_NONE = "none"
F_INVALID_TRACK = "invalid_track"
F_INVALID_INPUT = "invalid_input"
F_NO_RELEVANT = "no_relevant_obstacles"
F_INSUFFICIENT_SUPPORT = "insufficient_support"
F_NO_FEASIBLE_SIDE = "no_feasible_side"
F_SOLVER = "solver_failure"
F_POST_VALIDATION = "post_validation_failure"

# NLopt result codes (nlopt.h)
NLOPT_FAILURE, NLOPT_INVALID_ARGS, NLOPT_ROUNDOFF_LIMITED = -1, -2, -4
NLOPT_SUCCESS, NLOPT_MINF_MAX_REACHED, NLOPT_FTOL_REACHED, NLOPT_XTOL_REACHED = 1, 2, 3, 4
NLOPT_MAXEVAL_REACHED, NLOPT_MAXTIME_REACHED = 5, 6
_NLOPT_EXCEPTION_TEXT = {NLOPT_FAILURE: "bug: more than iter SQP iterations",
                         NLOPT_INVALID_ARGS: "nlopt invalid argument",
                         NLOPT_ROUNDOFF_LIMITED: "nlopt roundoff-limited"}

_EPS_TRACK = 1.0e-12


def side_name(side: int) -> str:
    return SIDE_NAMES.get(side, "none")


def _c_round(x: float) -> float:
    """std::round (half away from zero)"""
    return math.copysign(math.floor(abs(x) + 0.5), x)


def _clamp(v, lo, hi):
    return max(lo, min(v, hi))


def _unique_sorted(vals: np.ndarray, tol: float = 1.0e-9) -> np.ndarray:
    """std::sort + std::unique with |a-b| < tol (compared against the last kept element, as std::unique does)"""
    v = np.sort(np.asarray(vals, np.float64))
    if v.size < 2 or np.all(np.diff(v) >= tol):
        return v
    out = [float(v[0])]
    for x in v[1:].tolist():
        if not abs(out[-1] - x) < tol:
            out.append(x)
    return np.asarray(out)


def _uniform_positions(start: float, end: float, resolution: float) -> np.ndarray:
    span = end - start
    count = int(max(1.0, math.ceil(span / resolution - 1.0e-12)))
    return start + span * np.arange(count + 1, dtype=np.float64) / float(count)


def _seq_sum(a: np.ndarray) -> float:
    """left-to-right sum (std::inner_product / a += loop order); ufunc.accumulate is sequential"""
    return float(np.add.accumulate(a)[-1]) if a.shape[0] else 0.0


# ====================================================================================================== track model
@dataclass
class TrackPoints:
    """rows of /global_waypoints (geometry) or /global_waypoints_scaled (velocity), as track_model.hpp TrackPoint"""
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    d_left: np.ndarray
    d_right: np.ndarray
    kappa: np.ndarray
    vx: np.ndarray
    ax: np.ndarray

    @classmethod
    def from_wpnts(cls, w: Wpnts) -> "TrackPoints":
        f = lambda a: np.asarray(a, np.float64).copy()  # noqa: E731
        return cls(f(w.s_m), f(w.x_m), f(w.y_m), f(w.d_left), f(w.d_right), f(w.kappa_radpm), f(w.vx_mps), f(w.ax_mps2))

    def fields(self):
        return (self.s, self.x, self.y, self.d_left, self.d_right, self.kappa, self.vx, self.ax)

    def __len__(self):
        return int(self.s.shape[0])


def _fingerprint(arrays: Sequence[np.ndarray], extra: Sequence[float] = ()) -> int:
    h = hashlib.blake2b(digest_size=8)
    h.update(np.int64(len(arrays[0]) if arrays else 0).tobytes())
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a, np.float64) + 0.0).tobytes())   # +0.0: -0.0 -> 0.0
    for e in extra:
        h.update(np.float64(e + 0.0).tobytes())
    return int.from_bytes(h.digest(), "little") or 1


class RefSamples:
    """`ReferenceSample` for an array of s (vectorised `TrackModel::sample`); `ok` marks the samples that succeeded"""
    __slots__ = ("ok", "s", "x", "y", "tx", "ty", "nx", "ny", "d_left", "d_right", "kappa", "vx", "ax")

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def _take(r: RefSamples, sl) -> RefSamples:
    return RefSamples(**{k: getattr(r, k)[sl] for k in RefSamples.__slots__})


class TrackModel:
    """`track_model.cpp`: closed-loop C1 cubic-Hermite reference. Geometry from the raw path, vx/ax from the scaled
    path; s of the raw path with its own origin; Frenet d positive to the left."""

    def __init__(self):
        self.clear()

    def clear(self):
        self._rel = np.zeros(0)
        self._seg = np.zeros(0)
        self._x = self._y = self._dx = self._dy = np.zeros(0)
        self._dl = self._dr = self._kappa = self._vx = self._ax = np.zeros(0)
        self._G = np.zeros((4, 0))
        self._S = np.zeros((5, 0))
        self.track_length = 0.0
        self.max_raw_speed = 0.0
        self.s_origin = 0.0
        self.terminal_duplicate = False
        self.fingerprint = 0
        self.geometry_fingerprint = 0
        self.raw_fingerprint = 0
        self.scaled_fingerprint = 0
        self.error = ""

    # ------------------------------------------------------------------ build
    def build(self, raw: TrackPoints, scaled: TrackPoints, terminal_duplicate_tolerance_m: float = 0.01,
              geometry_tolerance: float = 1.0e-9) -> bool:
        self.clear()
        if not math.isfinite(terminal_duplicate_tolerance_m) or terminal_duplicate_tolerance_m < 0.0:
            self.error = "terminal duplicate tolerance must be finite and non-negative"
            return False
        if not math.isfinite(geometry_tolerance) or geometry_tolerance < 0.0:
            self.error = "geometry tolerance must be finite and non-negative"
            return False
        if len(raw) != len(scaled):
            self.error = "raw and scaled waypoint counts differ"
            return False
        n = len(raw)
        if n < 3:
            self.error = "closed track needs at least three waypoint rows"
            return False
        rf, sf = raw.fields(), scaled.fields()
        checks = []   # (bad mask over indices, message) in the C++ per-index order
        nonfinite = np.zeros(n, bool)
        for a in rf + sf:
            nonfinite |= ~np.isfinite(a)
        checks.append((nonfinite, lambda i: f"waypoint {i} contains a non-finite field"))
        negb = (raw.d_left < 0.0) | (raw.d_right < 0.0) | (scaled.d_left < 0.0) | (scaled.d_right < 0.0)
        checks.append((negb, lambda i: f"waypoint {i} contains a negative track bound"))
        checks.append((scaled.vx < 0.0, lambda i: f"scaled waypoint {i} has negative vx_mps"))
        rinc = np.zeros(n, bool)
        rinc[1:] = (raw.s[1:] - raw.s[:-1]) <= _EPS_TRACK
        checks.append((rinc, lambda i: "raw waypoint s_m must be strictly increasing"))
        sinc = np.zeros(n, bool)
        sinc[1:] = (scaled.s[1:] - scaled.s[:-1]) <= _EPS_TRACK
        checks.append((sinc, lambda i: "scaled waypoint s_m must be strictly increasing"))
        geo_names = ("s_m", "x_m", "y_m", "d_left_m", "d_right_m", "kappa_radpm")
        geo_bad = [~(np.abs(a - b) <= geometry_tolerance) for a, b in zip(rf[:6], sf[:6])]
        any_geo = np.zeros(n, bool)
        for g in geo_bad:
            any_geo |= g
        checks.append((any_geo, None))
        first = n
        for bad, _ in checks:
            idx = np.flatnonzero(bad)
            if idx.size:
                first = min(first, int(idx[0]))
        if first < n:
            for bad, msg in checks:
                if bad[first]:
                    if msg is None:
                        name = next(nm for nm, g in zip(geo_names, geo_bad) if g[first])
                        self.error = f"raw/scaled geometry mismatch at waypoint {first} field {name}"
                    else:
                        self.error = msg(first)
                    return False

        s_origin = float(raw.s[0])
        s_span = float(raw.s[-1]) - s_origin
        endpoint = math.hypot(float(raw.x[-1] - raw.x[0]), float(raw.y[-1] - raw.y[0]))
        dup = endpoint <= terminal_duplicate_tolerance_m
        unique = n - (1 if dup else 0)
        if unique < 3:
            self.error = "closed track needs at least three unique waypoints"
            self.clear()
            self.error = "closed track needs at least three unique waypoints"
            return False
        length = s_span + (0.0 if dup else endpoint)
        if not math.isfinite(length) or length <= _EPS_TRACK:
            self.clear()
            self.error = "track length is zero or invalid"
            return False
        u = slice(0, unique)
        rel = raw.s[u] - s_origin
        seg = np.empty(unique)
        seg[:-1] = rel[1:] - rel[:-1]
        seg[-1] = length - rel[-1]
        if not np.all(np.isfinite(seg)) or np.any(seg <= _EPS_TRACK):
            self.clear()
            self.error = "closed track contains a zero-length s segment"
            return False
        x, y = raw.x[u].copy(), raw.y[u].copy()
        prev = (np.arange(unique) + unique - 1) % unique
        nxt = (np.arange(unique) + 1) % unique
        hp, hn = seg[prev], seg
        den = hp + hn
        pxs, pys = (x - x[prev]) / hp, (y - y[prev]) / hp
        nxs, nys = (x[nxt] - x) / hn, (y[nxt] - y) / hn
        self._dx = (hn * pxs + hp * nxs) / den
        self._dy = (hn * pys + hp * nys) / den
        self._rel, self._seg, self._x, self._y = rel, seg, x, y
        self._dl, self._dr, self._kappa = raw.d_left[u].copy(), raw.d_right[u].copy(), raw.kappa[u].copy()
        self._vx, self._ax = scaled.vx[u].copy(), scaled.ax[u].copy()
        self._G = np.stack([self._x, self._y, self._dx, self._dy])
        self._S = np.stack([self._dl, self._dr, self._kappa, self._vx, self._ax])
        self.max_raw_speed = max(0.0, float(np.max(raw.vx[u])))
        self.track_length, self.s_origin, self.terminal_duplicate = length, s_origin, dup
        self.raw_fingerprint = _fingerprint(rf)
        self.scaled_fingerprint = _fingerprint(sf)
        self.geometry_fingerprint = _fingerprint(rf[:6])
        h = hashlib.blake2b(digest_size=8)
        for v in (self.raw_fingerprint, self.scaled_fingerprint):
            h.update(int(v).to_bytes(8, "little"))
        h.update(np.array([terminal_duplicate_tolerance_m, geometry_tolerance], np.float64).tobytes())
        self.fingerprint = int.from_bytes(h.digest(), "little") or 1
        return True

    # ------------------------------------------------------------------ queries
    def ready(self) -> bool:
        return self._rel.shape[0] >= 3 and math.isfinite(self.track_length) and self.track_length > 0.0

    def size(self) -> int:
        return int(self._rel.shape[0])

    def relative_s(self, s: float) -> float:
        if not self.ready() or not math.isfinite(s):
            return math.nan
        r = math.fmod(s - self.s_origin, self.track_length)
        if r < 0.0:
            r += self.track_length
        return 0.0 if r >= self.track_length else r

    def normalize_s(self, s: float) -> float:
        r = self.relative_s(s)
        return self.s_origin + r if math.isfinite(r) else math.nan

    def forward_distance(self, from_s: float, to_s: float) -> float:
        a, b = self.relative_s(from_s), self.relative_s(to_s)
        if not (math.isfinite(a) and math.isfinite(b)):
            return math.nan
        d = b - a
        return d + self.track_length if d < 0.0 else d

    def unwrap_forward(self, ego_s: float, wrapped_s: float) -> float:
        d = self.forward_distance(ego_s, wrapped_s)
        return ego_s + d if math.isfinite(d) and math.isfinite(ego_s) else math.nan

    def _relative_many(self, s: np.ndarray) -> np.ndarray:
        if np.isfinite(s).all():
            r = np.fmod(s - self.s_origin, self.track_length)
        else:
            with np.errstate(invalid="ignore"):
                r = np.fmod(s - self.s_origin, self.track_length)
        neg = r < 0.0
        if neg.any():
            r[neg] += self.track_length
        r[r >= self.track_length] = 0.0
        return r

    def sample(self, s) -> RefSamples:
        s = np.atleast_1d(np.asarray(s, np.float64))
        if not self.ready():
            z = np.zeros_like(s)
            return RefSamples(ok=np.zeros(s.shape, bool), s=z, x=z, y=z, tx=z, ty=z, nx=z, ny=z, d_left=z, d_right=z,
                              kappa=z, vx=z, ax=z)
        rel = self._relative_many(s)
        fin = np.isfinite(rel)
        relc = rel if fin.all() else np.where(fin, rel, 0.0)
        k = self._rel.shape[0]
        i = np.searchsorted(self._rel, relc, side="right") - 1
        np.clip(i, 0, k - 1, out=i)
        j = i + 1
        j[j == k] = 0
        h = self._seg[i]
        a = (relc - self._rel[i]) / h
        np.clip(a, 0.0, 1.0, out=a)
        a2 = a * a
        a3 = a2 * a
        h00 = 2.0 * a3 - 3.0 * a2 + 1.0
        h10h = (a3 - 2.0 * a2 + a) * h
        h01 = -2.0 * a3 + 3.0 * a2
        h11h = (a3 - a2) * h
        gi, gj = self._G[:, i], self._G[:, j]           # rows x, y, dx/ds, dy/ds
        X0, Y0, DX0, DY0 = gi
        X1, Y1, DX1, DY1 = gj
        x = h00 * X0 + h10h * DX0 + h01 * X1 + h11h * DX1
        y = h00 * Y0 + h10h * DY0 + h01 * Y1 + h11h * DY1
        c1 = (6.0 * a2 - 6.0 * a) / h
        c2 = 3.0 * a2 - 4.0 * a + 1.0
        c3 = (-6.0 * a2 + 6.0 * a) / h
        c4 = 3.0 * a2 - 2.0 * a
        dx = c1 * X0 + c2 * DX0 + c3 * X1 + c4 * DX1
        dy = c1 * Y0 + c2 * DY0 + c3 * Y1 + c4 * DY1
        nrm = np.hypot(dx, dy)
        bad = ~(nrm > _EPS_TRACK) | ~np.isfinite(nrm)
        if bad.any():
            dx = np.where(bad, X1 - X0, dx)
            dy = np.where(bad, Y1 - Y0, dy)
            nrm = np.hypot(dx, dy)
            nok = np.isfinite(nrm) & (nrm > _EPS_TRACK)
            with np.errstate(invalid="ignore", divide="ignore"):
                tx, ty = dx / nrm, dy / nrm
        else:
            nok = True
            tx, ty = dx / nrm, dy / nrm
        si, sj = self._S[:, i], self._S[:, j]             # rows d_left, d_right, kappa, vx, ax
        lv = si + a * (sj - si)
        ok = fin & nok & np.isfinite(x) & np.isfinite(y) & np.isfinite(lv).all(0)
        return RefSamples(ok=ok, s=self.s_origin + relc, x=x, y=y, tx=tx, ty=ty, nx=-ty, ny=tx, d_left=lv[0],
                          d_right=lv[1], kappa=lv[2], vx=lv[3], ax=lv[4])

    def frenet_to_cartesian(self, s, d):
        r = self.sample(s)
        d = np.broadcast_to(np.asarray(d, np.float64), r.x.shape)
        x = r.x + d * r.nx
        y = r.y + d * r.ny
        ok = r.ok & np.isfinite(d) & np.isfinite(x) & np.isfinite(y)
        return ok, x, y


# ====================================================================================================== core types
@dataclass
class EgoState:
    s_m: float = 0.0
    d_m: float = 0.0
    vs_mps: float = 0.0
    vd_mps: float = 0.0


@dataclass
class CoreObstacle:
    """sqp_planner_core.hpp Obstacle: s unwrapped forward from the ego s"""
    id: int = 0
    s_start_m: float = 0.0
    s_center_m: float = 0.0
    s_end_m: float = 0.0
    d_right_m: float = 0.0
    d_center_m: float = 0.0
    d_left_m: float = 0.0
    is_dynamic: bool = False


@dataclass
class PlannerConfig:
    """sqp_planner_core.hpp PlannerConfig (struct defaults)"""
    optimization_points: int = 40
    lookahead_m: float = 10.0
    return_distance_m: float = 3.0
    speed_scale_lower: float = 1.0
    speed_scale_upper: float = 2.0
    max_horizon_fraction: float = 0.5
    output_resolution_m: float = 0.1
    validation_resolution_m: float = 0.05
    min_support_m: float = 2.0
    rejoin_distance_m: float = 3.0
    rejoin_trigger_lateral_offset_m: float = 0.6
    rejoin_max_lateral_offset_m: float = 1.5
    vehicle_half_width_m: float = 0.1435
    track_safety_margin_m: float = 0.05
    obstacle_safety_margin_m: float = 0.15
    min_slope_speed_mps: float = 0.3
    max_start_slope: float = 0.5
    min_turning_radius_m: float = 0.8
    curvature_fd_step: float = 1.0e-5
    inside_line_velocity_scale: float = 0.9
    warm_start_max_violation_m: float = 0.05
    objective_offset_weight: float = 3.0
    objective_smoothness_weight: float = 500.0
    objective_jerk_weight: float = 200.0
    objective_start_slope_weight: float = 1000.0
    solver_ftol_abs: float = 0.1
    solver_xtol_abs: float = 1.0e-4
    solver_max_evaluations: int = 200
    solver_time_limit_s: float = 0.04
    equality_tolerance_m: float = 1.0e-4
    bound_tolerance_m: float = 1.0e-4
    post_validation_bound_tolerance_m: float = 0.002
    curvature_tolerance_radpm: float = 1.0e-3


@dataclass
class PlanPoints:
    """OutputPoint rows as arrays; s is unwrapped (the node normalises it when publishing)"""
    s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    d: np.ndarray = field(default_factory=lambda: np.zeros(0))
    x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    y: np.ndarray = field(default_factory=lambda: np.zeros(0))
    psi: np.ndarray = field(default_factory=lambda: np.zeros(0))
    kappa: np.ndarray = field(default_factory=lambda: np.zeros(0))
    vx: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ax: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def __len__(self):
        return int(self.s.shape[0])

    def copy(self) -> "PlanPoints":
        return PlanPoints(*(getattr(self, k).copy() for k in ("s", "d", "x", "y", "psi", "kappa", "vx", "ax")))


@dataclass
class PlanResult:
    success: bool = False
    failure_reason: str = F_NONE
    side: int = SIDE_NONE
    outside_side: int = SIDE_NONE
    obstacle_ids: List[int] = field(default_factory=list)
    obstacle_sides: List[int] = field(default_factory=list)
    points: PlanPoints = field(default_factory=PlanPoints)
    used_warm_start: bool = False
    rejoin_only: bool = False
    opposite_side_retry: bool = False
    feasible_assignment_count: int = 0
    solver_candidate_count: int = 0
    velocity_scale: float = 1.0
    nlopt_result: int = 0
    objective: float = 0.0
    solve_time_s: float = 0.0
    max_constraint_violation_m: float = 0.0
    max_bound_violation_m: float = 0.0
    max_abs_curvature_radpm: float = 0.0
    curvature_limit_radpm: float = 0.0
    obstacle_lead_m: float = 0.0
    required_lateral_shift_m: float = 0.0
    failure_stage: str = "uninitialized"
    message: str = ""
    # port-only bookkeeping (not in the C++ struct)
    nlopt_evaluations: int = 0
    budget_used_s: float = 0.0

    def copy(self) -> "PlanResult":
        return replace(self, obstacle_ids=list(self.obstacle_ids), obstacle_sides=list(self.obstacle_sides),
                       points=self.points.copy())


# ====================================================================================================== budget
class _Budget:
    """the plan-wide `solver_time_limit_s` clock: perf_counter ("wall") or the modelled on-car cost ("virtual")"""

    def __init__(self, limit_s: float, mode: str, cost: dict):
        self.limit = float(limit_s)
        self.virtual = mode != "wall"
        self.t0 = time.perf_counter()
        self.v = 0.0
        f = float(cost["cpu_factor"])
        self.k_grad = (f * cost["grad"][0], f * cost["grad"][1])
        self.k_val = f * cost["value"]
        self.k_setup = (f * cost["setup"][0], f * cost["setup"][1])

    def elapsed(self) -> float:
        return self.v if self.virtual else time.perf_counter() - self.t0

    def charge_setup(self, masks: int):
        if self.virtual:
            self.v += self.k_setup[0] + self.k_setup[1] * masks

    def charge_eval(self, grad: bool, dense_rows: int):
        if self.virtual:
            self.v += (self.k_grad[0] + self.k_grad[1] * dense_rows) if grad else self.k_val


# ====================================================================================================== problem
def _discrete_curvature(fx, fy, mx, my, lx, ly):
    """discreteCurvature() on arrays (inf where the denominator is not finite, 0 where it is <= 1e-12)"""
    ux, uy = mx - fx, my - fy
    vx, vy = lx - mx, ly - my
    den = np.hypot(ux, uy) * np.hypot(vx, vy) * np.hypot(lx - fx, ly - fy)
    cross = ux * vy - uy * vx
    good = den > 1.0e-12
    if good.all() and np.isfinite(den).all():
        return 2.0 * cross / den
    with np.errstate(invalid="ignore", divide="ignore"):
        k = 2.0 * cross / den
    k = np.where(den <= 1.0e-12, 0.0, k)
    return np.where(np.isfinite(den), k, np.inf)


def _pchip_query(grid: np.ndarray, q: np.ndarray):
    """the d-independent part of pchip(grid, d, slopes, q): interval and Hermite basis per query"""
    n = grid.shape[0]
    left = q <= grid[0]
    right = q >= grid[-1]
    i = np.clip(np.searchsorted(grid, q, side="right") - 1, 0, n - 2)
    h = grid[i + 1] - grid[i]
    t = (q - grid[i]) / h
    t2 = t * t
    t3 = t2 * t
    return dict(i2=np.concatenate([i, i + 1]), nq=q.shape[0], c00=2.0 * t3 - 3.0 * t2 + 1.0,
                c10h=(t3 - 2.0 * t2 + t) * h, c01=-2.0 * t3 + 3.0 * t2, c11h=(t3 - t2) * h, left=left, right=right,
                edge=bool((left | right).any()))


def _pchip_eval(Q, D: np.ndarray, M: np.ndarray) -> np.ndarray:
    """pchip() for a batch: D, M (V, n) knot values / slopes -> (V, nq)"""
    q = Q["nq"]
    Dg, Mg = D[:, Q["i2"]], M[:, Q["i2"]]
    v = Q["c00"] * Dg[:, :q] + Q["c10h"] * Mg[:, :q] + Q["c01"] * Dg[:, q:] + Q["c11h"] * Mg[:, q:]
    if Q["edge"]:
        v[:, Q["left"]] = D[:, :1]
        v[:, Q["right"]] = D[:, -1:]
    return v


def _slope_consts(h: np.ndarray):
    """the d-independent terms of pchipSlopes() (the same intermediate values the C++ forms first)"""
    w1 = 2.0 * h[1:] + h[:-1]
    w2 = h[1:] + 2.0 * h[:-1]
    hl, hl2 = h[-1], h[-2]
    return h, w1, w2, w1 + w2, 2.0 * hl + hl2, hl, hl + hl2


def _pchip_slopes(K, D: np.ndarray, start_slope: float) -> np.ndarray:
    """pchipSlopes() for a batch of knot-value rows D (V, n); K = _slope_consts(diff(grid)). Callers run under
    np.errstate (division by a zero secant gives inf/nan exactly as in the C++, and is masked the same way)."""
    h, w1, w2, w12, ea, eb, ec = K
    n = D.shape[1]
    delta = (D[:, 1:] - D[:, :-1]) / h
    if n == 2:
        return np.concatenate([delta[:, :1], delta[:, :1]], 1)
    S = np.empty_like(D)
    dl, dr = delta[:, :-1], delta[:, 1:]
    S[:, 1:-1] = np.where(dl * dr <= 0.0, 0.0, w12 / (w1 / dl + w2 / dr))
    S[:, 0] = start_slope
    dlast, dprev = delta[:, -1], delta[:, -2]
    e = (ea * dlast - eb * dprev) / ec
    e = np.where(e * dlast <= 0.0, 0.0, np.where((dlast * dprev < 0.0) & (np.abs(e) > 3.0 * np.abs(dlast)),
                                                 3.0 * dlast, e))
    S[:, -1] = e
    return S


def _objective(c: PlannerConfig, slope: float, ds: float, d: np.ndarray, want_grad: bool):
    """objective(): w_off*sum d^2 + w_s*sum (D2 d)^2 + w_j*sum (D3 d)^2 + w_ss*((d1-d0) - slope*ds)^2 and its gradient,
    summed in the C++ order"""
    sec = d[2:] - 2.0 * d[1:-1] + d[:-2]
    fe = (d[1] - d[0]) - slope * ds
    third = None
    parts = [np.array([c.objective_offset_weight * _seq_sum(d * d)]), (c.objective_smoothness_weight * sec) * sec]
    if c.objective_jerk_weight != 0.0:
        third = d[3:] - 3.0 * d[2:-1] + 3.0 * d[1:-2] - d[:-3]
        parts.append((c.objective_jerk_weight * third) * third)
    parts.append(np.array([c.objective_start_slope_weight * fe * fe]))
    value = _seq_sum(np.concatenate(parts))       # value += term, term by term, as the C++ loops add them
    if not want_grad:
        return value, None
    g = 2.0 * c.objective_offset_weight * d
    sc = 2.0 * c.objective_smoothness_weight * sec
    g[2:] += sc            # per element this is the C++ accumulation order: i = k-2, k-1, k
    g[1:-1] -= 2.0 * sc
    g[:-2] += sc
    if third is not None:
        sj = 2.0 * c.objective_jerk_weight * third
        g[3:] += sj
        g[2:-1] -= 3.0 * sj
        g[1:-2] += 3.0 * sj
        g[:-3] -= sj
    s0 = 2.0 * c.objective_start_slope_weight * ((d[1] - d[0]) - slope * ds)
    g[0] -= s0
    g[1] += s0
    return value, g


class _Problem:
    """one SLSQP problem (one side assignment): objective(), equalities(), obstacleConstraints(),
    curvatureConstraints(), densePchipConstraints() of sqp_planner_core.cpp. Values in NLopt's sign (c <= 0)."""

    def __init__(self, cfg: PlannerConfig, grid, start_d, start_slope, ds, obstacle_constraints, dense_bounds,
                 knot_ref, dense_ref, q_dense):
        self.cfg = cfg
        self.n = n = grid.shape[0]
        self.grid = grid
        self.h = np.diff(grid)
        self.K = _slope_consts(self.h)
        self.start_d, self.slope, self.ds = float(start_d), float(start_slope), float(ds)
        oc = obstacle_constraints
        self.no = len(oc)
        self.o_lo = np.array([c.lower_index for c in oc], np.int64)
        self.o_hi = np.array([c.upper_index for c in oc], np.int64)
        self.o_w = np.array([c.upper_weight for c in oc], np.float64)
        self.o_req = np.array([c.required_d_m for c in oc], np.float64)
        self.o_sign = np.array([-1.0 if c.side == SIDE_LEFT else 1.0 for c in oc], np.float64)
        self.b_lo, self.b_hi = dense_bounds
        self.nb = self.b_lo.shape[0]
        self.kX, self.kY, self.kNX, self.kNY = knot_ref
        self.cX, self.cY, self.cNX, self.cNY = dense_ref
        self.nc = self.cX.shape[0]
        self.q_dense = q_dense                        # pchip queries: the nb bound s, then the nc curvature s
        self.limit = 1.0 / cfg.min_turning_radius_m
        self.step = cfg.curvature_fd_step
        self.meq = 3
        self.nk = 2 * (n - 2)
        self.nd = 2 * self.nb + 2 * (self.nc - 2)
        self.m = self.meq + self.no + self.nk + self.nd
        self.dense_rows = self.nb + self.nc          # the cost-model size D
        tol = np.empty(self.m)
        tol[:3] = cfg.equality_tolerance_m
        tol[3:3 + self.no] = cfg.bound_tolerance_m
        tol[3 + self.no:3 + self.no + self.nk] = cfg.curvature_tolerance_radpm
        o = 3 + self.no + self.nk
        tol[o:o + 2 * self.nb] = cfg.bound_tolerance_m
        tol[o + 2 * self.nb:] = cfg.curvature_tolerance_radpm
        self.tol = tol
        # FD batch: row 0 = base, rows 1+2c / 2+2c = column c +/- step
        self.cols = np.arange(n)
        # knot-curvature FD: variant v (0 = base, then point k-1, k, k+1 perturbed by +step / -step) takes each of
        # its three points from version 0 (d), 1 (d+step) or 2 (d-step)
        vers = np.zeros((7, 3), np.int64)
        for which in range(3):
            vers[1 + 2 * which, which] = 1
            vers[2 + 2 * which, which] = 2
        kn = np.arange(n - 2)
        self._kv_idx = [(vers[:, j][:, None], (kn + j)[None, :]) for j in range(3)]
        self._k_sign = np.tile(np.array([1.0, -1.0]), n - 2)
        self._k_rows = np.arange(self.nk)
        self._k_idx = self._k_rows // 2 + 1
        self._o_rows = np.arange(3, 3 + self.no)

    def objective(self, d: np.ndarray, want_grad: bool):
        return _objective(self.cfg, self.slope, self.ds, d, want_grad)

    # ------------------------------------------------------------------ constraints
    def _knot_curvature(self, d: np.ndarray, want_grad: bool):
        """curvatureConstraints(): rows (k - limit, -k - limit) per interior knot, central-FD Jacobian"""
        if not want_grad:
            X = self.kX + d * self.kNX
            Y = self.kY + d * self.kNY
            k = _discrete_curvature(X[:-2], Y[:-2], X[1:-1], Y[1:-1], X[2:], Y[2:])
            return np.repeat(k, 2) * self._k_sign - self.limit, None
        st = self.step
        dv = np.stack([d, d + st, d - st])                         # versions of every knot value
        PX = self.kX + dv * self.kNX
        PY = self.kY + dv * self.kNY
        (v0, i0), (v1, i1), (v2, i2) = self._kv_idx
        kk = _discrete_curvature(PX[v0, i0], PY[v0, i0], PX[v1, i1], PY[v1, i1], PX[v2, i2], PY[v2, i2])   # (7, n-2)
        KK = np.repeat(kk, 2, axis=1) * self._k_sign - self.limit
        J = np.zeros((self.nk, self.n))
        for which in range(3):
            J[self._k_rows, self._k_idx - 1 + which] = (KK[1 + 2 * which] - KK[2 + 2 * which]) / (2.0 * st)
        return KK[0], J

    def _dense_values(self, D: np.ndarray):
        """densePchipConstraintValues() for a batch D (V, n) -> (valid (V,), values (V, nd))"""
        S = _pchip_slopes(self.K, D, self.slope)
        va = _pchip_eval(self.q_dense, D, S)
        vb, vc = va[:, :self.nb], va[:, self.nb:]                  # (V, nb), (V, nc)
        V = D.shape[0]
        out = np.empty((V, self.nd))
        bounds = out[:, :2 * self.nb].reshape(V, self.nb, 2)
        bounds[:, :, 0] = self.b_lo - vb
        bounds[:, :, 1] = vb - self.b_hi
        x = self.cX + vc * self.cNX
        y = self.cY + vc * self.cNY
        valid = np.all(np.isfinite(x), 1) & np.all(np.isfinite(y), 1)
        k = _discrete_curvature(x[:, :-2], y[:, :-2], x[:, 1:-1], y[:, 1:-1], x[:, 2:], y[:, 2:])
        valid &= np.all(np.isfinite(k), 1)
        curv = out[:, 2 * self.nb:].reshape(V, self.nc - 2, 2)
        curv[:, :, 0] = k - self.limit
        curv[:, :, 1] = -k - self.limit
        return valid, out

    def _dense(self, d: np.ndarray, want_grad: bool):
        if not want_grad:
            valid, vals = self._dense_values(d[None, :])
            if not valid[0]:
                return np.full(self.nd, 1.0e6), None
            return vals[0], None
        return self._dense_full(d)

    def _dense_full(self, d: np.ndarray):
        n, st = self.n, self.step
        D = np.repeat(d[None, :], 1 + 2 * n, 0)
        D[1 + 2 * self.cols, self.cols] = d + st
        D[2 + 2 * self.cols, self.cols] = d - st
        valid, vals = self._dense_values(D)
        if not valid[0]:
            return np.full(self.nd, 1.0e6), np.zeros((self.nd, n))
        up, lo = vals[1::2], vals[2::2]                            # (n, nd)
        J = ((up - lo) / (2.0 * st)).T
        ok = valid[1::2] & valid[2::2]
        if not ok.all():
            J[:, ~ok] = 0.0
        return vals[0], J

    def init_driver_arrays(self, a: np.ndarray):
        """the constant Jacobian rows (equalities, linear obstacle rows) in SciPy's sign, written once per solve"""
        n = self.n
        a[:3 + self.no, :n] = 0.0
        a[0, 0] = 1.0
        a[1, n - 2] = 1.0
        a[2, n - 1] = 1.0
        if self.no:
            r = self._o_rows                       # lower then upper weight, added as in the C++, then negated
            a[r, self.o_lo] = -(self.o_sign * (1.0 - self.o_w))
            a[r, self.o_hi] += -(self.o_sign * self.o_w)

    def constraints_into(self, d: np.ndarray, want_grad: bool, c: np.ndarray, a: np.ndarray):
        """every constraint at d, in SciPy's sign (equalities as NLopt has them, inequalities negated: NLopt's c <= 0
        becomes -c >= 0, exactly what nlopt_slsqp hands slsqp) into c[:m] and, with the gradient, the non-constant
        Jacobian rows into a[:m, :n]"""
        n, no, nk = self.n, self.no, self.nk
        c[0] = d[0] - self.start_d
        c[1] = d[n - 2]
        c[2] = d[n - 1]
        if no:
            interp = (1.0 - self.o_w) * d[self.o_lo] + self.o_w * d[self.o_hi]
            c[3:3 + no] = -(self.o_sign * (interp - self.o_req))
        kv, kJ = self._knot_curvature(d, want_grad)
        o2 = 3 + no
        c[o2:o2 + nk] = -kv
        dv, dJ = self._dense(d, want_grad)
        c[o2 + nk:self.m] = -dv
        if want_grad:
            a[o2:o2 + nk, :n] = -kJ
            a[o2 + nk:self.m, :n] = -dJ

    def evaluate(self, d: np.ndarray, want_grad: bool):
        """-> f, grad, c (m,), A (m, n) in NLopt's sign (c <= 0 feasible): equalities, obstacle rows, knot
        curvature rows, dense PCHIP rows - the order NLopt stacks them in"""
        c = np.empty(max(self.m, 1))
        a = np.zeros((max(self.m, 1), self.n + 1), order="F")
        self.init_driver_arrays(a)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            f, g = self.objective(d, want_grad)
            self.constraints_into(d, want_grad, c, a)
        c = c[:self.m].copy()
        c[3:] = -c[3:]
        if not want_grad:
            return f, None, c, None
        A = np.array(a[:self.m, :self.n])
        A[3:] = -A[3:]
        return f, g, c, A


# ====================================================================================================== NLopt driver
def nlopt_slsqp(problem: _Problem, x0: np.ndarray, lb: np.ndarray, ub: np.ndarray, ftol_abs: float, xtol_abs: float,
                maxeval: int, budget: _Budget, maxtime: float) -> Tuple[int, np.ndarray, float, int]:
    """`nlopt_slsqp()` (NLopt 2.7.1 slsqp.c) around SciPy's Fortran SLSQP. Returns (nlopt result, best x, best f,
    evaluations). Stopping: ftol_abs, xtol_abs, maxeval, maxtime on `budget` (from this call's start)."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):    # IEEE inf/nan as in the C++
        return _nlopt_slsqp(problem, x0, lb, ub, ftol_abs, xtol_abs, maxeval, budget, maxtime)


def _nlopt_slsqp(problem, x0, lb, ub, ftol_abs, xtol_abs, maxeval, budget, maxtime):
    n = x0.shape[0]
    x0 = np.asarray(x0, np.float64)
    if np.any(lb > ub) or np.any(x0 < lb) or np.any(x0 > ub):
        return NLOPT_INVALID_ARGS, x0.copy(), math.inf, 0
    m, meq = problem.m, problem.meq
    la = max(m, 1)
    n1 = n + 1
    mineq = m - meq + n1 + n1
    len_w = (3 * n1 + m) * (n1 + 1) + (n1 - meq + 1) * (mineq + 2) + 2 * mineq + (n1 + mineq) * (n1 - meq) \
        + 2 * meq + n1 + ((n + 1) * n) // 2 + 2 * m + 3 * n + 3 * n1 + 1
    w = np.zeros(len_w)
    jw = np.zeros(mineq, np.int32)
    acc = np.array(0.0)
    it = np.array(2 ** 30, np.int32)      # NLopt passes iter = 0 ("ignore"); SciPy's Fortran always checks it
    mode = np.array(0, np.int32)
    st = {k: np.array(0.0) for k in ("alpha", "f0", "gs", "h1", "h2", "h3", "h4", "t", "t0", "tol")}
    si = {k: np.array(0, np.int32) for k in ("iexact", "incons", "ireset", "itermx", "line", "n1", "n2", "n3")}
    xl = np.ascontiguousarray(lb, np.float64)
    xu = np.ascontiguousarray(ub, np.float64)
    xcur = x0.copy()
    xbest = x0.copy()
    xprev = x0.copy()
    c = np.zeros(la)
    g = np.zeros(n + 1)
    a = np.zeros((la, n + 1), order="F")
    problem.init_driver_arrays(a)
    tol_eq = problem.tol[:meq]
    ntol_in = -problem.tol[meq:]          # NLopt's c_i <= tol_i is -c_i >= -tol_i in slsqp's sign
    fcur = fprev = minf = math.inf
    feasible = feasible_cur = False
    infeas = infeas_cur = math.inf
    want_grad = True
    nevals = 0
    ret = NLOPT_SUCCESS
    t_start = budget.elapsed()
    prev_mode = 0
    D = problem.dense_rows

    def evaluate():
        """one NLopt evaluation: f (and its gradient), then - only for a finite f - every constraint"""
        nonlocal fcur, want_grad, feasible_cur, infeas_cur, nevals
        grad = want_grad
        feasible_cur, infeas_cur = True, 0.0
        f, gr = problem.objective(xcur, grad)
        nevals += 1
        budget.charge_eval(grad, D)
        fcur = f
        if grad:
            g[:n] = gr
        if math.isfinite(f):
            want_grad = False
            problem.constraints_into(xcur, grad, c, a)
            eqv, inv = c[:meq], c[meq:m]
            aeq = np.abs(eqv)
            infeas_cur = max(0.0, float(aeq.max()), -float(inv.min()) if inv.size else 0.0)
            feasible_cur = bool((aeq <= tol_eq).all() and (inv >= ntol_in).all())

    # initial point (goto eval_f_and_grad)
    nmode = 0
    evaluate()
    while True:
        # bookkeeping after the switch (prev_mode, best point, convergence, termination)
        prev_mode = nmode
        if math.isfinite(fcur) and ((fcur < minf and (feasible_cur or not feasible))
                                    or (not feasible and infeas_cur < infeas)):
            minf, feasible, infeas = fcur, feasible_cur, infeas_cur
            xbest[:] = xcur
        if nmode == -1:
            if not math.isinf(fprev):
                if abs(fcur - fprev) < ftol_abs:
                    ret = NLOPT_FTOL_REACHED
                elif np.all(np.abs(xcur - xprev) < xtol_abs):
                    ret = NLOPT_XTOL_REACHED
            fprev = fcur
            xprev[:] = xcur
        if maxeval > 0 and nevals >= maxeval:
            ret = NLOPT_MAXEVAL_REACHED
        elif maxtime > 0.0 and budget.elapsed() - t_start >= maxtime:
            ret = NLOPT_MAXTIME_REACHED
        if ret != NLOPT_SUCCESS:
            break
        # slsqp
        _kraft_slsqp(m, meq, xcur, xl, xu, fcur, c, g, a, acc, it, mode, w, jw,
                     st["alpha"], st["f0"], st["gs"], st["h1"], st["h2"], st["h3"], st["h4"], st["t"], st["t0"],
                     st["tol"], si["iexact"], si["incons"], si["ireset"], si["itermx"], si["line"],
                     si["n1"], si["n2"], si["n3"])
        smode = int(mode)
        if smode == 1:
            np.clip(xcur, xl, xu, out=xcur)               # slsqp.c: "ensure roundoff doesn't push us past bounds"
            nmode = -2 if int(si["line"]) == 1 else 1      # NLopt's first line-search trial is mode -2
        else:
            nmode = smode
        if nmode == -1:
            if not (prev_mode == -2 and not want_grad):
                want_grad = True
                evaluate()
        elif nmode == -2:
            want_grad = True
            evaluate()
        elif nmode == 1:
            evaluate()
        elif nmode == 0:
            break
        elif nmode == 8:
            ret = NLOPT_ROUNDOFF_LIMITED
            if feasible_cur:
                if abs(fcur - float(st["f0"])) < 10.0 * ftol_abs:
                    ret = NLOPT_FTOL_REACHED
                # (the xtol branch compares with the iteration start x0, which equals x here; ftol always fires)
            break
        elif nmode in (5, 6, 7):
            ret = NLOPT_ROUNDOFF_LIMITED
            break
        elif nmode in (3, 4, 9):
            ret = NLOPT_FAILURE
            break
        else:
            ret = NLOPT_INVALID_ARGS
            break
    if math.isinf(minf):
        if math.isinf(fcur):
            minf = fprev
            xbest[:] = xprev
        else:
            minf = fcur
            xbest[:] = xcur
    return ret, xbest, minf, nevals


# ====================================================================================================== core
@dataclass
class _ObstacleConstraint:
    lower_index: int = 0
    upper_index: int = 0
    upper_weight: float = 0.0
    required_d_m: float = 0.0
    side: int = SIDE_NONE


def _make_obstacle_constraint(grid: np.ndarray, s: float, required: float, side: int) -> _ObstacleConstraint:
    c = _ObstacleConstraint(required_d_m=required, side=side)
    if s <= grid[0]:
        return c
    n = grid.shape[0]
    if s >= grid[-1]:
        c.lower_index = c.upper_index = n - 1
        return c
    up = int(np.searchsorted(grid, s, side="right"))
    c.lower_index = up - 1
    c.upper_index = up
    c.upper_weight = (s - grid[c.lower_index]) / (grid[c.upper_index] - grid[c.lower_index])
    return c


def _interp_decision(c: _ObstacleConstraint, d) -> float:
    return (1.0 - c.upper_weight) * d[c.lower_index] + c.upper_weight * d[c.upper_index]


def _linear_interpolate(x: np.ndarray, y: np.ndarray, q: float) -> float:
    if q <= x[0]:
        return float(y[0])
    if q >= x[-1]:
        return float(y[-1])
    i = int(np.searchsorted(x, q, side="right")) - 1
    r = (q - x[i]) / (x[i + 1] - x[i])
    return float(y[i] + r * (y[i + 1] - y[i]))


@dataclass
class _Candidate:
    mask: int
    sides: List[int]
    targets: List[float]
    initial: np.ndarray = None
    obstacle_constraints: List[_ObstacleConstraint] = field(default_factory=list)
    dense_lo: np.ndarray = None
    dense_hi: np.ndarray = None
    side_switch_count: int = 0
    warm_mismatches: int = 0
    inside_count: int = 0
    seed_cost: float = 0.0
    required_lateral_shift_m: float = 0.0
    used_warm_start: bool = False


@dataclass
class _WarmStart:
    valid: bool = False
    track_fingerprint: int = 0
    obstacle_ids: List[int] = field(default_factory=list)
    obstacle_sides: List[int] = field(default_factory=list)
    s_m: np.ndarray = field(default_factory=lambda: np.zeros(0))
    d_m: np.ndarray = field(default_factory=lambda: np.zeros(0))


DEFAULT_VIRTUAL_COST = dict(cpu_factor=4.0, grad=(7.47e-6, 1.81e-6), value=2.56e-5, setup=(2.77e-5, 8.02e-6))


class SqpPlannerCore:
    """`SqpPlannerCore` (sqp_planner_core.cpp): plan(track, ego, obstacles) -> PlanResult, keeps the warm start"""

    def __init__(self, config: Optional[PlannerConfig] = None, budget_mode: str = "virtual",
                 virtual_cost: Optional[dict] = None):
        self.config = config if config is not None else PlannerConfig()
        self.budget_mode = budget_mode
        self.virtual_cost = dict(DEFAULT_VIRTUAL_COST if virtual_cost is None else virtual_cost)
        self.warm = _WarmStart()

    def set_config(self, config: PlannerConfig):
        self.config = config
        self.reset_warm_start()

    def reset_warm_start(self):
        self.warm = _WarmStart()

    # ------------------------------------------------------------------ helpers
    def _valid_config(self) -> bool:
        c = self.config
        names = ("lookahead_m", "return_distance_m", "speed_scale_lower", "speed_scale_upper", "max_horizon_fraction",
                 "output_resolution_m", "validation_resolution_m", "min_support_m", "rejoin_distance_m",
                 "rejoin_trigger_lateral_offset_m", "rejoin_max_lateral_offset_m", "vehicle_half_width_m",
                 "track_safety_margin_m", "obstacle_safety_margin_m", "min_slope_speed_mps", "max_start_slope",
                 "min_turning_radius_m", "curvature_fd_step", "inside_line_velocity_scale",
                 "warm_start_max_violation_m", "objective_offset_weight", "objective_smoothness_weight",
                 "objective_jerk_weight", "objective_start_slope_weight", "solver_ftol_abs", "solver_xtol_abs",
                 "solver_time_limit_s", "equality_tolerance_m", "bound_tolerance_m",
                 "post_validation_bound_tolerance_m", "curvature_tolerance_radpm")
        if not all(math.isfinite(float(getattr(c, k))) for k in names):
            return False
        return (c.optimization_points >= 4 and c.lookahead_m > 0.0 and c.return_distance_m >= 0.0
                and c.speed_scale_lower > 0.0 and c.speed_scale_upper >= c.speed_scale_lower
                and 0.0 < c.max_horizon_fraction <= 1.0 and c.output_resolution_m > 0.0
                and c.validation_resolution_m > 0.0 and c.min_support_m > 0.0 and c.rejoin_distance_m > 0.0
                and c.rejoin_trigger_lateral_offset_m >= 0.0
                and c.rejoin_max_lateral_offset_m >= c.rejoin_trigger_lateral_offset_m
                and c.vehicle_half_width_m > 0.0 and c.track_safety_margin_m >= 0.0
                and c.obstacle_safety_margin_m >= 0.0 and c.min_slope_speed_mps > 0.0 and c.max_start_slope >= 0.0
                and c.min_turning_radius_m > 0.0 and c.curvature_fd_step > 0.0
                and 0.0 <= c.inside_line_velocity_scale <= 1.0 and c.warm_start_max_violation_m >= 0.0
                and c.objective_offset_weight > 0.0 and c.objective_smoothness_weight > 0.0
                and c.objective_jerk_weight >= 0.0 and c.objective_start_slope_weight > 0.0
                and c.solver_ftol_abs > 0.0 and c.solver_xtol_abs > 0.0 and c.solver_max_evaluations > 0
                and c.solver_time_limit_s > 0.0 and c.equality_tolerance_m >= 0.0 and c.bound_tolerance_m >= 0.0
                and c.post_validation_bound_tolerance_m >= 0.0 and c.curvature_tolerance_radpm >= 0.0)

    @staticmethod
    def _outside_side(track: TrackModel, obstacle_s: float) -> int:
        r = track.sample(obstacle_s + 0.1 * np.arange(20, dtype=np.float64))
        ksum = 0.0
        for ok, k in zip(r.ok.tolist(), r.kappa.tolist()):
            if ok:
                ksum += k
        return SIDE_LEFT if ksum < 0.0 else SIDE_RIGHT

    # ------------------------------------------------------------------ plan
    def plan(self, track: TrackModel, ego: EgoState, obstacles: Sequence[CoreObstacle]) -> PlanResult:
        wall0 = time.perf_counter()
        cfg = self.config
        budget = _Budget(cfg.solver_time_limit_s, self.budget_mode, self.virtual_cost)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):   # IEEE results as in the C++
            res = self._plan(track, ego, obstacles, budget)
        res.solve_time_s = time.perf_counter() - wall0
        res.budget_used_s = budget.elapsed()
        return res

    def _plan(self, track: TrackModel, ego: EgoState, obstacles: Sequence[CoreObstacle], budget: _Budget) -> PlanResult:
        cfg = self.config
        final = PlanResult()
        if not track.ready():
            final.failure_reason, final.failure_stage, final.message = F_INVALID_TRACK, "input_track", \
                "track model is not ready"
            return final
        if not self._valid_config() or not all(math.isfinite(v) for v in (ego.s_m, ego.d_m, ego.vs_mps, ego.vd_mps)):
            final.failure_reason, final.failure_stage, final.message = F_INVALID_INPUT, "input", \
                "invalid ego state or planner configuration"
            return final

        relevant: List[CoreObstacle] = []
        for o in obstacles:
            vals = (o.s_start_m, o.s_end_m, o.s_center_m, o.d_center_m, o.d_left_m, o.d_right_m)
            if (not all(math.isfinite(v) for v in vals) or o.s_start_m > o.s_center_m or o.s_center_m > o.s_end_m
                    or o.d_right_m > o.d_center_m or o.d_center_m > o.d_left_m):
                final.failure_reason, final.failure_stage, final.message = F_INVALID_INPUT, "obstacle_filter", \
                    "invalid obstacle extent"
                return final
            if o.s_start_m - ego.s_m <= cfg.lookahead_m and o.s_end_m >= ego.s_m:
                relevant.append(o)
        abs_d = abs(ego.d_m)
        rejoin = (not relevant and cfg.rejoin_trigger_lateral_offset_m <= abs_d <= cfg.rejoin_max_lateral_offset_m)
        final.rejoin_only = rejoin
        if not relevant and not rejoin:
            final.failure_reason, final.failure_stage = F_NO_RELEVANT, "obstacle_filter"
            final.message = ("no obstacle in the planning lookahead and ego is beyond the rejoin lateral limit"
                             if abs_d > cfg.rejoin_max_lateral_offset_m else "no obstacle in the planning lookahead")
            return final
        relevant.sort(key=lambda o: (o.s_start_m, o.s_center_m, o.id))
        if len(relevant) > 4:
            final.failure_reason, final.failure_stage, final.message = F_INVALID_INPUT, "obstacle_count", \
                "more than four relevant obstacles are not supported"
            return final
        final.obstacle_lead_m = 0.0 if rejoin else max(0.0, relevant[0].s_start_m - ego.s_m)
        final.curvature_limit_radpm = 1.0 / cfg.min_turning_radius_m
        far_end = ego.s_m if rejoin else max(o.s_end_m for o in relevant)
        max_horizon = cfg.max_horizon_fraction * track.track_length
        if far_end > ego.s_m + max_horizon:
            final.failure_reason, final.failure_stage, final.message = F_INSUFFICIENT_SUPPORT, "support", \
                "farthest obstacle lies beyond the maximum SQP horizon"
            return final
        speed_scale = cfg.speed_scale_lower
        if track.max_raw_speed > 1.0e-9:
            speed_scale = _clamp(1.0 + ego.vs_mps / track.max_raw_speed, cfg.speed_scale_lower, cfg.speed_scale_upper)
        horizon = min(cfg.rejoin_distance_m * speed_scale if rejoin else
                      far_end - ego.s_m + cfg.return_distance_m * speed_scale, max_horizon)
        if not math.isfinite(horizon) or horizon < cfg.min_support_m:
            final.failure_reason, final.failure_stage, final.message = F_INSUFFICIENT_SUPPORT, "support", \
                "avoidance output support is shorter than min_support_m"
            return final
        n = int(cfg.optimization_points)
        ds = horizon / float(n - 1)
        tm = cfg.vehicle_half_width_m + cfg.track_safety_margin_m
        grid = ego.s_m + ds * np.arange(n, dtype=np.float64)
        gref = track.sample(grid)
        lower = -gref.d_right + tm
        upper = gref.d_left - tm
        bad_sample = ~gref.ok
        bad_corr = lower > upper
        bad_corr[0] = False
        first_bad = np.flatnonzero(bad_sample | bad_corr)
        if first_bad.size:
            i = int(first_bad[0])
            if bad_sample[i]:
                final.failure_reason, final.failure_stage, final.message = F_INVALID_TRACK, "track_sampling", \
                    "track sampling failed"
            else:
                final.failure_reason, final.failure_stage, final.message = F_NO_FEASIBLE_SIDE, "track_corridor", \
                    "vehicle-inflated track corridor is empty"
            return final
        lower[0] = min(lower[0], ego.d_m)
        upper[0] = max(upper[0], ego.d_m)
        slope = (_clamp(ego.vd_mps / ego.vs_mps, -cfg.max_start_slope, cfg.max_start_slope)
                 if abs(ego.vs_mps) > cfg.min_slope_speed_mps else 0.0)
        if 0.0 > upper[n - 2] or 0.0 > upper[n - 1] or lower[n - 2] > 0.0 or lower[n - 1] > 0.0:
            final.failure_reason, final.failure_stage, final.message = F_NO_FEASIBLE_SIDE, "fixed_endpoint", \
                "fixed end equality lies outside track bounds"
            return final

        outside = SIDE_NONE if rejoin else self._outside_side(track, 0.5 * (relevant[0].s_start_m + far_end))
        final.outside_side = outside
        ids = [o.id for o in relevant]
        g0, gN = float(grid[0]), float(grid[-1])
        vs_list = [_uniform_positions(g0, gN, cfg.validation_resolution_m)]
        for o in relevant:
            if g0 <= o.s_start_m <= gN:
                vs_list.append(np.array([o.s_start_m]))
            if g0 <= o.s_end_m <= gN:
                vs_list.append(np.array([o.s_end_m]))
        validation_s = _unique_sorted(np.concatenate(vs_list))
        cres = max(cfg.output_resolution_m, min(ds / 3.0, 3.0 * cfg.validation_resolution_m))
        curv_s = _uniform_positions(g0, gN, cres)
        bl = [curv_s]
        for o in relevant:
            bl.append(np.array([_clamp(o.s_start_m, g0, gN), _clamp(o.s_end_m, g0, gN)]))
        bound_s = _unique_sorted(np.concatenate(bl))
        cref = track.sample(curv_s)
        if not cref.ok.all():
            final.failure_reason, final.failure_stage, final.message = F_INVALID_TRACK, "track_sampling", \
                "dense reference sampling failed"
            return final

        best_failure = PlanResult(rejoin_only=rejoin, failure_reason=F_NO_FEASIBLE_SIDE, outside_side=outside,
                                  obstacle_lead_m=final.obstacle_lead_m,
                                  curvature_limit_radpm=final.curvature_limit_radpm, failure_stage="side_corridor")
        clearance = cfg.vehicle_half_width_m + cfg.obstacle_safety_margin_m
        warm = self.warm
        reusable = (warm.valid and warm.track_fingerprint == track.geometry_fingerprint and len(warm.obstacle_sides) > 0
                    and len(warm.obstacle_ids) == len(warm.obstacle_sides) and warm.s_m.shape == warm.d_m.shape
                    and warm.s_m.shape[0] >= 2)
        preferred: List[int] = []
        if reusable:
            preferred = [warm.obstacle_sides[0]] * len(relevant)
            for k, o in enumerate(relevant):
                if o.id in warm.obstacle_ids:
                    preferred[k] = warm.obstacle_sides[warm.obstacle_ids.index(o.id)]
        nearest_preferred = outside
        if preferred:
            nearest_preferred = preferred[0]
        elif relevant:
            r0 = track.sample(relevant[0].s_center_m)
            if r0.ok[0]:
                left_room = float(r0.d_left[0]) - tm - (relevant[0].d_left_m + clearance)
                right_room = relevant[0].d_right_m - clearance - (-float(r0.d_right[0]) + tm)
                nearest_preferred = SIDE_LEFT if left_room >= right_room else SIDE_RIGHT

        # ---- side-independent samples shared by every mask
        ob_pos = []
        for o in relevant:
            st_ = _clamp(o.s_start_m, g0, gN)
            en_ = _clamp(o.s_end_m, g0, gN)
            pos = [st_, _clamp(o.s_center_m, st_, en_), en_] + [float(s) for s in grid if st_ < s < en_]
            ob_pos.append(_unique_sorted(np.array(pos)))
        all_pos = np.concatenate(ob_pos) if ob_pos else np.zeros(0)
        gm2 = float(grid[n - 2])
        anchors = [g0]
        for o in relevant:
            anchors += [_clamp(o.s_start_m, g0, gm2), _clamp(o.s_center_m, g0, gm2), _clamp(o.s_end_m, g0, gm2)]
        anchors += [gm2, gN]
        a_s = _unique_sorted(np.array(anchors))
        # one track sample for every side-independent position: obstacle constraint positions, dense bound s,
        # start/end knots, seed anchors, and the 20-sample outsideSide() windows of each obstacle
        se_s = np.array([g0, gm2])
        win = 0.1 * np.arange(20, dtype=np.float64)
        out_s_all = np.concatenate([o.s_center_m + win for o in relevant]) if relevant else np.zeros(0)
        parts = [all_pos, bound_s, se_s, a_s, out_s_all]
        big = track.sample(np.concatenate(parts))
        cuts = np.cumsum([0] + [p.shape[0] for p in parts])
        refs = [_take(big, slice(cuts[k], cuts[k + 1])) for k in range(len(parts))]
        pos_ref, bnd_ref, se_ref, a_ref, win_ref = refs
        outside_per = []
        for k in range(len(relevant)):
            ksum = 0.0
            for ok_, kap_ in zip(win_ref.ok[20 * k:20 * k + 20].tolist(), win_ref.kappa[20 * k:20 * k + 20].tolist()):
                if ok_:
                    ksum += kap_
            outside_per.append(SIDE_LEFT if ksum < 0.0 else SIDE_RIGHT)
        ostart = [o.s_start_m for o in relevant]
        oend = [o.s_end_m for o in relevant]
        oleft = [max(0.0, o.d_left_m + clearance) for o in relevant]
        oright = [min(0.0, o.d_right_m - clearance) for o in relevant]
        tol_b = cfg.bound_tolerance_m

        def side_free(s: np.ndarray, ref: RefSamples):
            """the side-independent part of assigned_corridor at s: track corridor, ego-start widening, overlaps"""
            lo = -ref.d_right + tm
            hi = ref.d_left - tm
            at0 = s <= g0 + 1.0e-9
            if at0.any():
                lo = np.where(at0, np.minimum(lo, ego.d_m), lo)
                hi = np.where(at0, np.maximum(hi, ego.d_m), hi)
            ov = [(s >= ostart[k]) & (s <= oend[k]) for k in range(len(relevant))]
            return (ref.ok, lo, hi, [(k, m) for k, m in enumerate(ov) if m.any()])

        def corridor(sf, sides: List[int]):
            """assigned_corridor on arrays -> ok, lo, hi (lo/hi as the C++ leaves them: 0 where sampling failed)"""
            ok, lo, hi, ovs = sf
            for k, m in ovs:
                if sides[k] == SIDE_LEFT:
                    lo = np.where(m, np.maximum(lo, oleft[k]), lo)
                else:
                    hi = np.where(m, np.minimum(hi, oright[k]), hi)
            if not ok.all():
                lo = np.where(ok, lo, 0.0)
                hi = np.where(ok, hi, 0.0)
            return ok & (lo <= hi + tol_b), lo, hi

        sf_pos = side_free(all_pos, pos_ref)
        sf_bnd = side_free(bound_s, bnd_ref)
        sf_se = side_free(se_s, se_ref)
        sf_anchor = side_free(a_s, a_ref)

        def fixed_index(i):
            return i == 0 or i >= n - 2

        def apply_eq(v):
            v[0] = ego.d_m
            v[n - 2] = 0.0
            v[n - 1] = 0.0

        def max_violation(oc: List[_ObstacleConstraint], d: np.ndarray) -> float:
            viol = max(0.0, float(np.max(lower - d)), float(np.max(d - upper)))
            for c in oc:
                v = _interp_decision(c, d)
                viol = max(viol, c.required_d_m - v if c.side == SIDE_LEFT else v - c.required_d_m)
            viol = max(viol, abs(d[0] - ego.d_m), abs(d[n - 2]), abs(d[-1]))
            return max(0.0, viol)

        def project(oc: List[_ObstacleConstraint], v: np.ndarray) -> bool:
            for _ in range(4 * (len(oc) + 1)):
                satisfied = True
                for c in oc:
                    val = _interp_decision(c, v)
                    viol = c.required_d_m - val if c.side == SIDE_LEFT else val - c.required_d_m
                    if viol <= tol_b:
                        continue
                    satisfied = False
                    lw, uw = 1.0 - c.upper_weight, c.upper_weight
                    sq = 0.0
                    if not fixed_index(c.lower_index):
                        sq += lw * lw
                    if not fixed_index(c.upper_index):
                        sq += uw * uw
                    if sq <= 1.0e-12:
                        return False
                    direction = 1.0 if c.side == SIDE_LEFT else -1.0
                    corr = viol / sq
                    if not fixed_index(c.lower_index):
                        i = c.lower_index
                        v[i] = _clamp(v[i] + direction * corr * lw, lower[i], upper[i])
                    if not fixed_index(c.upper_index):
                        i = c.upper_index
                        v[i] = _clamp(v[i] + direction * corr * uw, lower[i], upper[i])
                apply_eq(v)
                if satisfied:
                    return True
            for c in oc:
                val = _interp_decision(c, v)
                if (c.side == SIDE_LEFT and c.required_d_m - val > tol_b) or \
                        (c.side == SIDE_RIGHT and val - c.required_d_m > tol_b):
                    return False
            return True

        candidates: List[_Candidate] = []
        count = 1 << len(relevant)
        feasible_masks = [False] * count
        for mask in range(count):
            cand = _Candidate(mask=mask, sides=[SIDE_NONE] * len(relevant), targets=[0.0] * len(relevant))
            for k, o in enumerate(relevant):
                side = SIDE_LEFT if mask & (1 << k) else SIDE_RIGHT
                cand.sides[k] = side
                if k > 0 and side != cand.sides[k - 1]:
                    cand.side_switch_count += 1
                cand.targets[k] = max(0.0, o.d_left_m + clearance) if side == SIDE_LEFT else \
                    min(0.0, o.d_right_m - clearance)
                cand.required_lateral_shift_m = max(cand.required_lateral_shift_m, abs(cand.targets[k] - ego.d_m))
                if side != outside_per[k]:
                    cand.inside_count += 1
                if reusable and o.id in warm.obstacle_ids:
                    if warm.obstacle_sides[warm.obstacle_ids.index(o.id)] != side:
                        cand.warm_mismatches += 1
            possible = True
            if relevant:
                ok, _, _ = corridor(sf_pos, cand.sides)
                possible = bool(ok.all())
                if possible:
                    for k in range(len(relevant)):
                        for s in ob_pos[k].tolist():
                            cand.obstacle_constraints.append(
                                _make_obstacle_constraint(grid, s, cand.targets[k], cand.sides[k]))
            if possible:
                ok, lo_b, hi_b = corridor(sf_bnd, cand.sides)
                possible = bool(ok.all())
                cand.dense_lo, cand.dense_hi = lo_b, hi_b
            s_lo = s_hi = e_lo = e_hi = 0.0
            failed = not possible
            if not failed:        # (the C++ short-circuits: the end corridor only after a valid start corridor)
                okse, lose, hise = corridor(sf_se, cand.sides)
                okS, s_lo, s_hi = bool(okse[0]), float(lose[0]), float(hise[0])
                if not okS:
                    failed = True
                else:
                    okE, e_lo, e_hi = bool(okse[1]), float(lose[1]), float(hise[1])
                    failed = (not okE or ego.d_m < s_lo - tol_b or ego.d_m > s_hi + tol_b
                              or 0.0 < e_lo - tol_b or 0.0 > e_hi + tol_b)
            if failed:
                best_failure.side = cand.sides[0] if cand.sides else SIDE_NONE
                best_failure.obstacle_ids = list(ids)
                best_failure.obstacle_sides = list(cand.sides)
                best_failure.required_lateral_shift_m = cand.required_lateral_shift_m
                sv = max(0.0, s_lo - ego.d_m, ego.d_m - s_hi)
                if sv > tol_b:
                    best_failure.failure_stage = "fixed_start_obstacle_conflict"
                    best_failure.max_constraint_violation_m = sv
                    best_failure.max_bound_violation_m = sv
                    best_failure.message = "obstacle appears too close for the fixed ego start to reach clearance"
                else:
                    best_failure.failure_stage = "side_corridor"
                    best_failure.message = "assigned obstacle corridor is empty"
                continue

            reachable, unreach, fixed_conflict = True, 0.0, False
            for c in cand.obstacle_constraints:
                def extreme(i, c=c):
                    if i == 0:
                        return ego.d_m
                    if i >= n - 2:
                        return 0.0
                    return float(upper[i] if c.side == SIDE_LEFT else lower[i])
                ext = (1.0 - c.upper_weight) * extreme(c.lower_index) + c.upper_weight * extreme(c.upper_index)
                viol = c.required_d_m - ext if c.side == SIDE_LEFT else ext - c.required_d_m
                if viol > tol_b:
                    reachable = False
                    unreach = max(unreach, viol)
                    fixed_conflict = fixed_conflict or c.lower_index == 0 or c.upper_index == 0
            if not reachable:
                best_failure.side = cand.sides[0] if cand.sides else SIDE_NONE
                best_failure.obstacle_ids = list(ids)
                best_failure.obstacle_sides = list(cand.sides)
                best_failure.required_lateral_shift_m = cand.required_lateral_shift_m
                best_failure.max_constraint_violation_m = unreach
                best_failure.max_bound_violation_m = unreach
                best_failure.failure_stage = "fixed_start_obstacle_conflict" if fixed_conflict else "decision_corridor"
                best_failure.message = ("obstacle appears too close for the fixed ego start to reach clearance"
                                        if fixed_conflict else
                                        "decision-point bounds cannot reach the required obstacle clearance")
                continue
            feasible_masks[mask] = True

            init = np.zeros(n)
            exact_warm = reusable and warm.obstacle_ids == ids and warm.obstacle_sides == cand.sides
            pref_assign = bool(preferred) and cand.sides == preferred
            cand.used_warm_start = exact_warm or pref_assign
            if cand.used_warm_start:
                for i in range(n):
                    init[i] = _clamp(_linear_interpolate(warm.s_m, warm.d_m, float(grid[i])), lower[i], upper[i])
                apply_eq(init)
                if exact_warm:
                    valid_seed = max_violation(cand.obstacle_constraints, init) <= cfg.warm_start_max_violation_m and \
                        project(cand.obstacle_constraints, init)
                else:
                    valid_seed = project(cand.obstacle_constraints, init) and \
                        max_violation(cand.obstacle_constraints, init) <= cfg.warm_start_max_violation_m
                if not valid_seed:
                    cand.used_warm_start = False
            if not cand.used_warm_start:
                a_d = []
                a_ok, a_lo, a_hi = corridor(sf_anchor, cand.sides)
                for ia, s in enumerate(a_s.tolist()):
                    if s <= g0 + 1.0e-9:
                        a_d.append(ego.d_m)
                    elif s >= gm2 - 1.0e-9:
                        a_d.append(0.0)
                    else:
                        if not a_ok[ia]:
                            possible = False
                            break
                        a_d.append(_clamp(0.0, float(a_lo[ia]), float(a_hi[ia])))
                if possible:
                    for i in range(n):
                        gi = float(grid[i])
                        up = int(np.searchsorted(a_s, gi, side="right"))
                        if up == 0:
                            init[i] = a_d[0]
                        elif up == len(a_s):
                            init[i] = a_d[-1]
                        else:
                            lo_i = up - 1
                            r = (gi - a_s[lo_i]) / (a_s[up] - a_s[lo_i])
                            u = _clamp(r, 0.0, 1.0)
                            init[i] = a_d[lo_i] + u * u * u * (10.0 + u * (-15.0 + 6.0 * u)) * (a_d[up] - a_d[lo_i])
                        init[i] = _clamp(init[i], lower[i], upper[i])
                apply_eq(init)
                if not possible or not project(cand.obstacle_constraints, init):
                    best_failure.side = cand.sides[0] if cand.sides else SIDE_NONE
                    best_failure.obstacle_ids = list(ids)
                    best_failure.obstacle_sides = list(cand.sides)
                    best_failure.failure_stage = "initial_seed"
                    best_failure.message = "failed to construct a feasible obstacle-clearance seed"
                    best_failure.max_constraint_violation_m = max_violation(cand.obstacle_constraints, init)
                    best_failure.max_bound_violation_m = best_failure.max_constraint_violation_m
                    continue
            cand.initial = init
            cand.seed_cost = _objective(cfg, slope, ds, init, False)[0]
            candidates.append(cand)

        feasible_count = sum(feasible_masks)
        first_fallback = 0
        if preferred:
            for k, cnd in enumerate(candidates):
                if cnd.sides == preferred:
                    candidates[0], candidates[k] = candidates[k], candidates[0]
                    first_fallback = 1
                    break
        candidates[first_fallback:] = sorted(
            candidates[first_fallback:],
            key=lambda c: (c.warm_mismatches, c.side_switch_count, c.seed_cost, c.inside_count, c.mask))
        best_failure.feasible_assignment_count = feasible_count
        if not candidates:
            if not best_failure.message:
                best_failure.message = "no obstacle-side assignment has a feasible corridor and seed"
            return best_failure
        budget.charge_setup(count)

        # ---- shared solver data
        kref = (gref.x, gref.y, gref.nx, gref.ny)
        dref = (cref.x, cref.y, cref.nx, cref.ny)
        q_dense = _pchip_query(grid, np.concatenate([bound_s, curv_s]))
        curvature_s = _uniform_positions(g0, gN, cfg.validation_resolution_m)
        out_s = _uniform_positions(g0, gN, cfg.output_resolution_m)
        val_ref = track.sample(validation_s)
        sf_val = side_free(validation_s, val_ref)
        cv_ref = track.sample(curvature_s)
        q_val = _pchip_query(grid, validation_s)
        q_cv = _pchip_query(grid, curvature_s)
        q_out = _pchip_query(grid, out_s)
        K_grid = _slope_consts(np.diff(grid))
        kappa_limit = 1.0 / cfg.min_turning_radius_m
        total_evals = 0
        solver_count = 0
        for attempt, sel in enumerate(candidates):
            cr = PlanResult(side=sel.sides[0] if sel.sides else SIDE_NONE, rejoin_only=rejoin, outside_side=outside,
                            obstacle_ids=list(ids), obstacle_sides=list(sel.sides), used_warm_start=sel.used_warm_start,
                            feasible_assignment_count=feasible_count, obstacle_lead_m=final.obstacle_lead_m,
                            required_lateral_shift_m=sel.required_lateral_shift_m,
                            curvature_limit_radpm=final.curvature_limit_radpm,
                            failure_reason=F_SOLVER, failure_stage="solver")
            cr.opposite_side_retry = attempt != 0 or (sel.sides[0] if sel.sides else SIDE_NONE) != nearest_preferred
            cr.velocity_scale = 1.0 if sel.inside_count == 0 else cfg.inside_line_velocity_scale
            remaining = cfg.solver_time_limit_s - budget.elapsed()
            if remaining <= 0.0:
                cr.failure_stage = "solver_budget"
                cr.message = "plan-wide solver time budget exhausted"
                best_failure = cr
                break
            solver_count += 1
            cr.solver_candidate_count = solver_count
            prob = _Problem(cfg, grid, ego.d_m, slope, ds, sel.obstacle_constraints, (sel.dense_lo, sel.dense_hi),
                            kref, dref, q_dense)
            code, x, fbest, nev = nlopt_slsqp(prob, sel.initial, lower, upper, cfg.solver_ftol_abs,
                                              cfg.solver_xtol_abs, int(cfg.solver_max_evaluations), budget, remaining)
            total_evals += nev
            cr.nlopt_evaluations = total_evals
            if code < 0:
                cr.failure_reason = F_SOLVER
                cr.message = _NLOPT_EXCEPTION_TEXT.get(code, "nlopt failure")
                best_failure = cr
                continue
            cr.nlopt_result, cr.objective = code, fbest
            cr.max_constraint_violation_m = max_violation(sel.obstacle_constraints, x)
            cr.max_bound_violation_m = cr.max_constraint_violation_m
            if cr.max_constraint_violation_m > tol_b:
                cr.failure_reason = F_SOLVER
                cr.message = "NLopt failed or returned an infeasible coarse solution"
                best_failure = cr
                continue

            # ---- dense PCHIP post-validation
            M = _pchip_slopes(K_grid, x[None, :], slope)
            valid, why = True, ""
            dv = _pchip_eval(q_val, x[None, :], M)[0]
            okc, lo_v, hi_v = corridor(sf_val, sel.sides)
            bad = ~val_ref.ok | ~okc
            dense_viol, dense_viol_s = 0.0, g0
            nvalid = validation_s.shape[0]
            if bad.any():
                j = int(np.flatnonzero(bad)[0])
                valid = False
                why = "reference sample" if not val_ref.ok[j] else "obstacle corridor"
                nvalid = j
            if nvalid > 0:
                v2 = np.stack([lo_v[:nvalid] - dv[:nvalid], dv[:nvalid] - hi_v[:nvalid]], 1).reshape(-1)
                j = int(np.argmax(v2))
                if v2[j] > dense_viol:
                    dense_viol, dense_viol_s = float(v2[j]), float(validation_s[j // 2])
            max_k, max_k_s, curv_viol = 0.0, g0, 0.0
            # the Cartesian conversion runs whatever the bound pass found; the curvature pass only while valid
            dc = _pchip_eval(q_cv, x[None, :], M)[0]
            cx = cv_ref.x + dc * cv_ref.nx
            cy = cv_ref.y + dc * cv_ref.ny
            okxy = cv_ref.ok & np.isfinite(cx) & np.isfinite(cy)
            if not okxy.all():
                valid, why = False, "Cartesian conversion"
            if valid:
                kk = _discrete_curvature(cx[:-2], cy[:-2], cx[1:-1], cy[1:-1], cx[2:], cy[2:])
                fin = np.isfinite(kk)
                upto = kk.shape[0] if fin.all() else int(np.flatnonzero(~fin)[0])
                if upto < kk.shape[0]:
                    valid, why = False, "discrete curvature"
                if upto > 0:
                    ak = np.abs(kk[:upto])
                    j = int(np.argmax(ak))
                    if ak[j] > 0.0:
                        max_k, max_k_s = float(ak[j]), float(curvature_s[j + 1])
                    curv_viol = max(0.0, float(np.max(ak - kappa_limit)))
            cr.max_bound_violation_m = max(cr.max_bound_violation_m, max(0.0, dense_viol))
            cr.max_constraint_violation_m = cr.max_bound_violation_m
            cr.max_abs_curvature_radpm = max_k
            cr.curvature_limit_radpm = kappa_limit
            if (not valid or dense_viol > cfg.post_validation_bound_tolerance_m
                    or curv_viol > cfg.curvature_tolerance_radpm):
                cr.failure_reason, cr.failure_stage = F_POST_VALIDATION, "post_validation"
                cr.message = ("dense PCHIP path validation failed: valid=%s bounds_violation=%.6f at_s=%.6f "
                              "max_abs_curvature=%.6f curvature_limit=%.6f at_s=%.6f failure=%s"
                              % ("true" if valid else "false", dense_viol, dense_viol_s, max_k, kappa_limit, max_k_s,
                                 why))
                best_failure = cr
                continue

            # ---- output
            od = _pchip_eval(q_out, x[None, :], M)[0]
            oref = track.sample(out_s)
            ox = oref.x + od * oref.nx
            oy = oref.y + od * oref.ny
            if not (oref.ok & np.isfinite(ox) & np.isfinite(oy)).all():
                cr.points = PlanPoints()
                cr.failure_reason, cr.failure_stage, cr.message = F_POST_VALIDATION, "output_conversion", \
                    "output conversion failed"
                best_failure = cr
                continue
            npnt = out_s.shape[0]
            prv = np.maximum(np.arange(npnt) - 1, 0)
            nxt = np.minimum(np.arange(npnt) + 1, npnt - 1)
            psi = np.arctan2(oy[nxt] - oy[prv], ox[nxt] - ox[prv])
            kap = np.zeros(npnt)
            if npnt > 2:
                ax_, ay_, bx_, by_, cx_, cy_ = ox[:-2], oy[:-2], ox[1:-1], oy[1:-1], ox[2:], oy[2:]
                ab = np.hypot(bx_ - ax_, by_ - ay_)
                bc = np.hypot(cx_ - bx_, cy_ - by_)
                ac = np.hypot(cx_ - ax_, cy_ - ay_)
                cross = (bx_ - ax_) * (cy_ - ay_) - (by_ - ay_) * (cx_ - ax_)
                den = ab * bc * ac
                kin = np.where(den > 1.0e-12, 2.0 * cross / den, 0.0)
                kap[1:-1] = kin
                # std::max(a, b) keeps a when b is NaN
                cr.max_abs_curvature_radpm = float(np.fmax.reduce(np.abs(kin), initial=cr.max_abs_curvature_radpm))
                if (~np.isfinite(kin)).any() or (np.abs(kin) > kappa_limit + cfg.curvature_tolerance_radpm).any():
                    cr.points = PlanPoints()
                    cr.failure_reason, cr.failure_stage, cr.message = F_POST_VALIDATION, "post_validation", \
                        "final Cartesian output curvature validation failed"
                    best_failure = cr
                    continue
                kap[0] = kap[1]
                kap[-1] = kap[-2]
            cr.points = PlanPoints(out_s, od, ox, oy, psi, kap, oref.vx * cr.velocity_scale, oref.ax.copy())
            cr.success = True
            cr.failure_reason = F_NONE
            cr.failure_stage = "accepted_rejoin_only" if rejoin else "accepted"
            cr.message = "rejoin-only path to the global line" if rejoin else "success"
            if not rejoin:
                self.warm = _WarmStart(True, track.geometry_fingerprint, list(ids), list(sel.sides), grid.copy(),
                                       x.copy())
            return cr
        best_failure.feasible_assignment_count = feasible_count
        best_failure.solver_candidate_count = solver_count
        best_failure.nlopt_evaluations = total_evals
        if not best_failure.message:
            best_failure.message = "no obstacle-side assignment produced a valid path"
        return best_failure


# ====================================================================================================== exit debounce
EXIT_NONE, EXIT_MARK, EXIT_START, EXIT_WAIT, EXIT_CLEAR = "none", "mark_in_static_avoidance", "start_exit_timer", \
    "wait_exit_delay", "clear_committed"


def decide_committed_path_exit(committed_valid: bool, observed_overtake: bool, in_static_avoidance: bool,
                               exit_timer_pending: bool, exit_duration_s: float, clear_delay_s: float) -> str:
    """committed_path_exit.hpp decideCommittedPathExit()"""
    if not committed_valid:
        return EXIT_NONE
    if in_static_avoidance:
        return EXIT_MARK
    if not observed_overtake:
        return EXIT_NONE
    elapsed = exit_duration_s if exit_timer_pending else 0.0
    if math.isfinite(elapsed) and math.isfinite(clear_delay_s) and elapsed >= clear_delay_s:
        return EXIT_CLEAR
    return EXIT_WAIT if exit_timer_pending else EXIT_START


# ====================================================================================================== node
#: `declare_parameter` defaults of sqp_avoidance_node.cpp (used where the YAML has no value)
NODE_DEFAULTS = dict(
    enabled=True, enable_static_avoidance=True, enable_dynamic_avoidance=False,
    commit_static_path_until_new_obstacle=True, planning_rate_hz=40.0, dynamic_prediction_horizon_s=0.15,
    frenet_timeout_s=0.2, obstacle_timeout_s=0.5, committed_path_clearance_hysteresis_m=0.03,
    committed_path_clear_delay_s=0.20, static_obstacle_association_distance_m=0.30, global_timeout_s=1.0,
    publish_debug_markers=True, measure=False, marker_topic="/planner/avoidance/otwpnts/markers", state_topic="/state",
    optimization_points=40, lookahead_m=10.0, return_distance_m=3.0, speed_scale_lower=1.0, speed_scale_upper=2.0,
    max_horizon_fraction=0.5, output_resolution_m=0.1, validation_resolution_m=0.05,
    post_validation_bound_tolerance_m=0.002, min_support_m=2.0, global_rejoin_sqp_distance_m=3.0,
    global_rejoin_trigger_width_m=0.6, global_rejoin_sqp_max_lateral_offset_m=1.5, vehicle_width_m=0.287,
    track_safety_margin_m=0.05, obstacle_safety_margin_m=0.15, min_slope_speed_mps=0.3, max_start_slope=0.5,
    min_turning_radius_m=0.8, inside_line_velocity_scale=0.9, warm_start_max_violation_m=0.05,
    objective_offset_weight=3.0, objective_smoothness_weight=500.0, objective_jerk_weight=200.0,
    objective_start_slope_weight=1000.0, solver_ftol_abs=0.1, solver_xtol_abs=1.0e-4, solver_max_evaluations=200,
    solver_time_limit_s=0.04,
)
#: race launch (`sqp_planning.launch.py`, avoidance_planner:=sqp): parameters it passes after the YAML
LAUNCH_OVERRIDES = dict(enable_static_avoidance=True, enable_dynamic_avoidance=False,
                        commit_static_path_until_new_obstacle=True, use_sim_time=False)
#: port-only settings (not parameters of the original)
PORT_DEFAULTS = dict(port_budget_mode="virtual", port_virtual_cpu_factor=DEFAULT_VIRTUAL_COST["cpu_factor"],
                     port_virtual_cost_grad_s=list(DEFAULT_VIRTUAL_COST["grad"]),
                     port_virtual_cost_value_s=DEFAULT_VIRTUAL_COST["value"],
                     port_virtual_cost_setup_s=list(DEFAULT_VIRTUAL_COST["setup"]))


def planner_config_from_params(p: dict) -> PlannerConfig:
    """declareConfig() of the node: parameter names -> PlannerConfig (struct defaults for the undeclared fields)"""
    pts = int(p["optimization_points"])
    if pts < 6:
        raise ValueError("optimization_points must be at least 6")
    me = int(p["solver_max_evaluations"])
    if me <= 0 or me > 2 ** 31 - 1:
        raise ValueError("solver_max_evaluations is outside the supported int range")
    return PlannerConfig(
        optimization_points=pts, lookahead_m=float(p["lookahead_m"]), return_distance_m=float(p["return_distance_m"]),
        speed_scale_lower=float(p["speed_scale_lower"]), speed_scale_upper=float(p["speed_scale_upper"]),
        max_horizon_fraction=float(p["max_horizon_fraction"]), output_resolution_m=float(p["output_resolution_m"]),
        validation_resolution_m=float(p["validation_resolution_m"]),
        post_validation_bound_tolerance_m=float(p["post_validation_bound_tolerance_m"]),
        min_support_m=float(p["min_support_m"]), rejoin_distance_m=float(p["global_rejoin_sqp_distance_m"]),
        rejoin_trigger_lateral_offset_m=float(p["global_rejoin_trigger_width_m"]),
        rejoin_max_lateral_offset_m=float(p["global_rejoin_sqp_max_lateral_offset_m"]),
        vehicle_half_width_m=0.5 * float(p["vehicle_width_m"]), track_safety_margin_m=float(p["track_safety_margin_m"]),
        obstacle_safety_margin_m=float(p["obstacle_safety_margin_m"]),
        min_slope_speed_mps=float(p["min_slope_speed_mps"]), max_start_slope=float(p["max_start_slope"]),
        min_turning_radius_m=float(p["min_turning_radius_m"]),
        inside_line_velocity_scale=float(p["inside_line_velocity_scale"]),
        warm_start_max_violation_m=float(p["warm_start_max_violation_m"]),
        objective_offset_weight=float(p["objective_offset_weight"]),
        objective_smoothness_weight=float(p["objective_smoothness_weight"]),
        objective_jerk_weight=float(p["objective_jerk_weight"]),
        objective_start_slope_weight=float(p["objective_start_slope_weight"]),
        solver_ftol_abs=float(p["solver_ftol_abs"]), solver_xtol_abs=float(p["solver_xtol_abs"]),
        solver_max_evaluations=me, solver_time_limit_s=float(p["solver_time_limit_s"]))


@dataclass
class _Committed:
    result: PlanResult = field(default_factory=PlanResult)
    message: OTWpnts = field(default_factory=OTWpnts)
    track_geometry_fingerprint: int = 0
    obstacle_ids: List[int] = field(default_factory=list)
    obstacles: List[CoreObstacle] = field(default_factory=list)
    last_obstacle_seen_at: float = -math.inf
    valid: bool = False
    observed_overtake: bool = False


class SqpAvoidance:
    """`sqp_avoidance_node.cpp` SqpAvoidanceNode. Call `update(t, obstacles, frenet)` at `planning_rate_hz` (20 Hz);
    see the module notes for the input/return contract."""

    def __init__(self, params: Optional[dict] = None, overrides: Optional[dict] = None, start_time: float = 0.0):
        p = dict(NODE_DEFAULTS)
        p.update(PORT_DEFAULTS)
        p.update(load_ros_params("sqp_planner.yaml") if params is None else params)
        p.update(LAUNCH_OVERRIDES)
        if overrides:
            p.update(overrides)
        self.params = p
        self.config = planner_config_from_params(p)
        cost = dict(cpu_factor=float(p["port_virtual_cpu_factor"]), grad=tuple(p["port_virtual_cost_grad_s"]),
                    value=float(p["port_virtual_cost_value_s"]), setup=tuple(p["port_virtual_cost_setup_s"]))
        if p["port_budget_mode"] not in ("virtual", "wall"):
            raise ValueError("port_budget_mode must be 'virtual' or 'wall'")
        self.core = SqpPlannerCore(self.config, p["port_budget_mode"], cost)
        self.enabled = bool(p["enabled"])
        self.enable_static = bool(p["enable_static_avoidance"])
        self.enable_dynamic = bool(p["enable_dynamic_avoidance"])
        self.commit_static = bool(p["commit_static_path_until_new_obstacle"])
        self.rate_hz = float(p["planning_rate_hz"])
        self.dynamic_horizon = float(p["dynamic_prediction_horizon_s"])
        self.frenet_timeout = float(p["frenet_timeout_s"])
        self.obstacle_timeout = float(p["obstacle_timeout_s"])
        self.hysteresis = float(p["committed_path_clearance_hysteresis_m"])
        self.clear_delay = float(p["committed_path_clear_delay_s"])
        self.assoc_distance = float(p["static_obstacle_association_distance_m"])
        self.global_timeout = float(p["global_timeout_s"])
        self._validate()
        # inputs
        self._obstacles: Optional[ObstacleArray] = None
        self._obstacles_at = -math.inf
        self._frenet: Optional[FrenetOdom] = None
        self._frenet_at = -math.inf
        self._frenet_path_stamp: Optional[float] = None
        self._global: Optional[Wpnts] = None
        self._global_at: Optional[float] = None
        self._scaled: Optional[Wpnts] = None
        self._scaled_at: Optional[float] = None
        self._state = ""
        # node state
        self._matched = None          # (global, scaled, global_at, scaled_at, frenet, frenet_at)
        self.committed = _Committed()
        self._exit_since: Optional[float] = None
        self._last_ot_side = ""
        self._last_switch_time = float(start_time)
        self.deadline_miss_count = 0
        self.last_cycle: dict = {}
        self._track = TrackModel()
        self._track_key = None

    def _validate(self):
        c, p = self.config, self.params
        positive = dict(planning_rate_hz=self.rate_hz, dynamic_prediction_horizon_s=self.dynamic_horizon,
                        frenet_timeout_s=self.frenet_timeout, obstacle_timeout_s=self.obstacle_timeout,
                        global_timeout_s=self.global_timeout, lookahead_m=c.lookahead_m,
                        return_distance_m=c.return_distance_m, speed_scale_lower=c.speed_scale_lower,
                        speed_scale_upper=c.speed_scale_upper, max_horizon_fraction=c.max_horizon_fraction,
                        output_resolution_m=c.output_resolution_m, validation_resolution_m=c.validation_resolution_m,
                        min_support_m=c.min_support_m, vehicle_half_width_m=c.vehicle_half_width_m,
                        track_safety_margin_m=c.track_safety_margin_m,
                        obstacle_safety_margin_m=c.obstacle_safety_margin_m, min_slope_speed_mps=c.min_slope_speed_mps,
                        min_turning_radius_m=c.min_turning_radius_m,
                        warm_start_max_violation_m=c.warm_start_max_violation_m,
                        objective_offset_weight=c.objective_offset_weight,
                        objective_smoothness_weight=c.objective_smoothness_weight,
                        objective_start_slope_weight=c.objective_start_slope_weight, solver_ftol_abs=c.solver_ftol_abs,
                        solver_xtol_abs=c.solver_xtol_abs, solver_time_limit_s=c.solver_time_limit_s)
        for k, v in positive.items():
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"{k} must be finite and positive")
        h, dly = self.hysteresis, self.clear_delay
        if (not math.isfinite(c.objective_jerk_weight) or c.objective_jerk_weight < 0.0
                or not math.isfinite(c.max_start_slope) or c.max_start_slope < 0.0
                or not math.isfinite(h) or h < 0.0 or h >= c.obstacle_safety_margin_m
                or not math.isfinite(dly) or dly < 0.0
                or not math.isfinite(self.assoc_distance) or self.assoc_distance <= 0.0
                or not 0.0 <= c.inside_line_velocity_scale <= 1.0
                or not math.isfinite(c.post_validation_bound_tolerance_m) or c.post_validation_bound_tolerance_m < 0.0
                or c.speed_scale_upper < c.speed_scale_lower or c.max_horizon_fraction > 1.0
                or c.solver_max_evaluations <= 0):
            raise ValueError("invalid SQP dimensionless or solver parameter")
        if not p.get("state_topic") or not p.get("marker_topic"):
            raise ValueError("state_topic and marker_topic must not be empty")

    # ------------------------------------------------------------------ inputs
    def set_global(self, wpnts: Wpnts, t: Optional[float] = None):
        self._global, self._global_at = wpnts, t

    def set_scaled(self, wpnts: Wpnts, t: Optional[float] = None):
        self._scaled, self._scaled_at = wpnts, t

    def set_state(self, text: str):
        self._state = text

    # ------------------------------------------------------------------ helpers
    def _track_for(self, glob: Wpnts, scaled: Wpnts) -> Tuple[bool, str]:
        raw, sc = TrackPoints.from_wpnts(glob), TrackPoints.from_wpnts(scaled)
        key = (_fingerprint(raw.fields()), _fingerprint(sc.fields()))
        if key != self._track_key or not self._track.ready():
            self._track = TrackModel()
            ok = self._track.build(raw, sc)
            self._track_key = key if ok else None
            return ok, self._track.error
        return True, ""

    def _prepare_obstacles(self, arr: ObstacleArray, track: TrackModel, ego_s: float):
        out: List[CoreObstacle] = []
        n_static = n_dynamic = 0
        L = track.track_length
        eps = 1.0e-9
        for o in arr.obstacles:
            vals = (o.s_start, o.s_center, o.s_end, o.d_right, o.d_center, o.d_left, o.size, o.vs, o.vd)
            if (not all(math.isfinite(v) for v in vals) or not o.size > 0.0 or o.d_right > o.d_center
                    or o.d_center > o.d_left or o.is_actually_a_gap):
                continue
            if (o.is_static and not self.enable_static) or (not o.is_static and not self.enable_dynamic):
                continue
            ps = 0.0 if o.is_static else o.vs * self.dynamic_horizon
            pd = 0.0 if o.is_static else o.vd * self.dynamic_horizon
            end = track.unwrap_forward(ego_s, o.s_end + ps)
            center = track.unwrap_forward(ego_s, o.s_center + ps)
            while center > end + eps:
                center -= L
            start = track.unwrap_forward(ego_s, o.s_start + ps)
            while start > center + eps:
                start -= L
            if (not (math.isfinite(start) and math.isfinite(center) and math.isfinite(end)) or start > center + eps
                    or center > end + eps or end - start > 0.5 * L or end < ego_s - eps
                    or start > ego_s + self.config.lookahead_m):
                continue
            out.append(CoreObstacle(int(o.id), start, center, end, o.d_right + pd, o.d_center + pd, o.d_left + pd,
                                    not o.is_static))
            if o.is_static:
                n_static += 1
            else:
                n_dynamic += 1
        out.sort(key=lambda c: (c.s_start_m, c.id))
        return out, n_static, n_dynamic

    def _associate_has_match(self, current: List[CoreObstacle], track: TrackModel) -> bool:
        if not self.committed.valid:
            return False
        cands = []
        for ci, cur in enumerate(current):
            if cur.is_dynamic:
                continue
            for pi, prev in enumerate(self.committed.obstacles):
                if prev.is_dynamic:
                    continue
                ds = math.remainder(cur.s_center_m - prev.s_center_m, track.track_length)
                dist = math.hypot(ds, cur.d_center_m - prev.d_center_m)
                same = cur.id == prev.id
                if same or dist <= self.assoc_distance:
                    cands.append((not same, dist, ci, pi))
        cands.sort()
        used_c, used_p = set(), set()
        has = False
        for _, _, ci, pi in cands:
            if ci in used_c or pi in used_p:
                continue
            used_c.add(ci)
            used_p.add(pi)
            has = True
        return has

    def _route_clears(self, obstacles: List[CoreObstacle], track: TrackModel, pts: Optional[PlanPoints],
                      ego_s: float, hysteresis: float) -> bool:
        cfg = self.config
        eps = 1.0e-9
        clearance = cfg.vehicle_half_width_m + cfg.obstacle_safety_margin_m - hysteresis
        has = pts is not None
        s0 = float(pts.s[0]) if has else 0.0
        s1 = float(pts.s[-1]) if has else 0.0
        lap = _c_round((track.unwrap_forward(s0, ego_s) - ego_s) / track.track_length) * track.track_length if has \
            else 0.0

        def d_at(q: float):
            if not has or q < s0 or q > s1:
                return 0.0
            if q <= s0:
                return float(pts.d[0])
            if q >= s1:
                return float(pts.d[-1])
            up = int(np.searchsorted(pts.s, q, side="right"))
            if up == 0 or up == len(pts):
                return None
            a, b = up - 1, up
            span = pts.s[b] - pts.s[a]
            if not span > 0.0:
                return None
            r = (q - pts.s[a]) / span
            return float(pts.d[a] + r * (pts.d[b] - pts.d[a]))

        for ob in obstacles:
            s_start, s_center, s_end = ob.s_start_m, ob.s_center_m, ob.s_end_m
            if has:
                s_start += lap
                s_center += lap
                s_end += lap
                if s_end < s0 - eps:
                    continue
            checks = [max(s_start, s0) if has else s_start, s_end]
            if not has or s_center > s0:
                checks.append(s_center)
            if has:
                inside = pts.s[(pts.s > s_start) & (pts.s < s_end)]
                checks.extend(inside.tolist())
            cl = cr = True
            for q in checks:
                dq = d_at(q)
                if dq is None:
                    return False
                cl = cl and dq + eps >= ob.d_left_m + clearance
                cr = cr and dq - eps <= ob.d_right_m - clearance
            if not cl and not cr:
                return False
        return True

    def _committed_clears(self, obstacles, track, ego_s) -> bool:
        c = self.committed
        if not c.valid or len(c.result.points) < 2 or c.track_geometry_fingerprint != track.geometry_fingerprint:
            return False
        return self._route_clears(obstacles, track, c.result.points, ego_s, self.hysteresis)

    def _clear_committed(self, reset_warm: bool):
        c = self.committed
        c.valid = False
        c.observed_overtake = False
        c.track_geometry_fingerprint = 0
        c.obstacle_ids = []
        c.obstacles = []
        c.result.points = PlanPoints()
        c.message = replace(c.message, wpnts=Wpnts.empty())
        self._exit_since = None
        if reset_warm:
            self.core.reset_warm_start()

    def _exit_duration(self, now: float) -> float:
        return 0.0 if self._exit_since is None else max(0.0, now - self._exit_since)

    def _committed_message(self, t: float) -> OTWpnts:
        m = self.committed.message
        return OTWpnts(stamp=t, last_switch_time=m.last_switch_time, side_switch=False, ot_side=m.ot_side,
                       ot_line=m.ot_line, wpnts=m.wpnts.with_(stamp=t))

    def _refresh_committed_velocities(self, track: TrackModel) -> bool:
        c = self.committed
        if not c.valid or len(c.result.points) != len(c.message.wpnts):
            return False
        pts = c.result.points
        if len(pts) == 0:
            return True
        r = track.sample(pts.s)
        if not r.ok.all():
            return False
        vx = r.vx * c.result.velocity_scale
        if not (np.isfinite(vx).all() and (vx >= 0.0).all() and np.isfinite(r.ax).all()):
            return False
        pts.vx = vx
        pts.ax = r.ax.copy()
        c.message = replace(c.message, wpnts=c.message.wpnts.with_(vx_mps=vx, ax_mps2=r.ax))
        return True

    def _make_empty(self, t: float) -> OTWpnts:
        return OTWpnts(stamp=t, last_switch_time=self._last_switch_time, wpnts=Wpnts.empty(stamp=t))

    def _make_path(self, res: PlanResult, track: TrackModel, t: float) -> OTWpnts:
        out = self._make_empty(t)
        side = side_name(res.side)
        p = res.points
        if len(p):
            r = track.sample(p.s)
            s_norm = track.s_origin + track._relative_many(p.s)
            dl = r.d_left - p.d
            dr = r.d_right + p.d
            cols = (s_norm, p.d, p.x, p.y, dl, dr, p.psi, p.kappa, p.vx, p.ax)
            ok = r.ok.all() and all(np.isfinite(cv).all() for cv in cols) and (dl >= 0.0).all() and \
                (dr >= 0.0).all() and (p.vx >= 0.0).all()
            if not ok:
                return out
            out.wpnts = Wpnts(np.arange(len(p)), s_norm, p.d.copy(), p.x.copy(), p.y.copy(), dr, dl, p.psi.copy(),
                              p.kappa.copy(), p.vx.copy(), p.ax.copy(), stamp=t)
        out.ot_side = side
        out.ot_line = "rejoin" if res.rejoin_only else side_name(res.outside_side)
        out.side_switch = side != self._last_ot_side
        if out.side_switch:
            self._last_switch_time = t
            out.last_switch_time = t
            self._last_ot_side = side
        return out

    def _publish(self, msg: OTWpnts, mode: str, reason: str, message: str, result: Optional[PlanResult],
                 n_static: int = 0, n_dynamic: int = 0) -> OTWpnts:
        self.last_cycle = dict(published=True, path_mode=mode, replan_reason=reason, message=message, result=result,
                               static_count=n_static, dynamic_count=n_dynamic, n_wpnts=len(msg.wpnts))
        return msg

    def _diag_only(self, message: str, reason: str) -> None:
        self.last_cycle = dict(published=False, path_mode="committed" if self.committed.valid else "none",
                               replan_reason=reason, message=message,
                               result=self.committed.result if self.committed.valid else None)
        return None

    # ------------------------------------------------------------------ cycle
    def update(self, t: float, obstacles: Optional[ObstacleArray] = None, frenet: Optional[FrenetOdom] = None,
               frenet_path_stamp: Optional[float] = None) -> Optional[OTWpnts]:
        """one `planningCycle()` at time t. Returns the published OTWpnts, or None when the node publishes nothing."""
        t = float(t)
        if obstacles is not None:
            self._obstacles, self._obstacles_at = obstacles, t
        if frenet is not None:
            self._frenet, self._frenet_at = frenet, t
            self._frenet_path_stamp = frenet_path_stamp
        c = self.committed

        if not self.commit_static and c.valid:
            self._clear_committed(False)
        in_sa = self._state in ("STATIC_AVOIDANCE", "StateType.STATIC_AVOIDANCE")
        action = decide_committed_path_exit(c.valid, c.observed_overtake, in_sa, self._exit_since is not None,
                                            self._exit_duration(t), self.clear_delay)
        if action == EXIT_MARK:
            c.observed_overtake = True
            self._exit_since = None
        elif action == EXIT_START:
            self._exit_since = t
        elif action == EXIT_CLEAR:
            self._clear_committed(True)

        def fail(reason_msg: str):
            return self._publish(self._make_empty(t), "none", "none", reason_msg, None)

        if not self.enabled:
            self._clear_committed(True)
            return fail("SQP avoidance is disabled")
        have_g = self._global is not None
        have_s = self._scaled is not None
        if self._obstacles is None or self._frenet is None or not have_g or not have_s:
            if c.valid:
                return self._diag_only("Waiting for SQP planner inputs; retaining committed path", "input_unavailable")
            self.core.reset_warm_start()
            return fail("Waiting for SQP planner inputs")
        fstamp = self._global.stamp if self._frenet_path_stamp is None else self._frenet_path_stamp
        if self._global.stamp == self._scaled.stamp and self._global.stamp == fstamp:
            self._matched = (self._global, self._scaled, self._global_at, self._scaled_at, self._frenet,
                             self._frenet_at)
        if self._matched is not None:
            mg, ms, mga, msa, mf, mfa = self._matched
            mga = t if mga is None else mga
            msa = t if msa is None else msa
        if (self._matched is None or t - mfa > self.frenet_timeout or t - self._obstacles_at > self.obstacle_timeout
                or t - mga > self.global_timeout or t - msa > self.global_timeout):
            if c.valid:
                return self._diag_only("One or more SQP inputs are stale; retaining committed path", "input_stale")
            self.core.reset_warm_start()
            return fail("One or more SQP inputs are stale")
        ok, err = self._track_for(mg, ms)
        track = self._track
        if not ok:
            self._clear_committed(True)
            return fail("Invalid global model: " + err)
        track_changed = False
        if c.valid and c.track_geometry_fingerprint != track.geometry_fingerprint:
            self._clear_committed(True)
            track_changed = True
        ego = EgoState(track.normalize_s(mf.s), mf.d, mf.vs, mf.vd)
        if not all(math.isfinite(v) for v in (ego.s_m, ego.d_m, ego.vs_mps, ego.vd_mps)):
            self._clear_committed(True)
            return fail("Frenet odometry contains a non-finite value")

        obs, n_st, n_dyn = self._prepare_obstacles(self._obstacles, track, ego.s_m)
        if not obs:
            if c.valid:
                missing = t - c.last_obstacle_seen_at
                if in_sa or missing <= self.obstacle_timeout:
                    if not self._refresh_committed_velocities(track):
                        self._clear_committed(False)
                        return fail("Failed to refresh committed path velocities from scaled global path")
                    return self._publish(self._committed_message(t), "committed", "none",
                                         "Committed avoidance path retained during obstacle dropout", c.result,
                                         n_st, n_dyn)
                self._clear_committed(True)
            else:
                self.core.reset_warm_start()
            rejoin = self._plan_rejoin(track, ego)
            if rejoin.success:
                out = self._make_path(rejoin, track, t)
                if len(out.wpnts):
                    self._clear_committed(False)
                    return self._publish(out, "rejoin_only", "global_rejoin", "Rejoin-only path to the global line",
                                         rejoin, n_st, n_dyn)
            return self._publish(self._make_empty(t), "none", "none",
                                 rejoin.message if rejoin.rejoin_only else "No relevant obstacles",
                                 rejoin if rejoin.rejoin_only else None, n_st, n_dyn)
        current_ids = sorted(set(o.id for o in obs))
        if c.valid and self._associate_has_match(obs, track):
            c.last_obstacle_seen_at = t

        replan = "track_changed" if track_changed else "new_obstacle"
        if c.valid:
            if self._committed_clears(obs, track, ego.s_m):
                if not self._refresh_committed_velocities(track):
                    self._clear_committed(False)
                    return fail("Failed to refresh committed path velocities from scaled global path")
                return self._publish(self._committed_message(t), "committed", "none",
                                     "Committed static avoidance path reused", c.result, n_st, n_dyn)
            replan = "dynamic" if n_dyn > 0 else "safety_violation"
        elif abs(ego.d_m) < self.config.rejoin_trigger_lateral_offset_m and \
                self._route_clears(obs, track, None, 0.0, 0.0):
            return self._publish(self._make_empty(t), "none", "none", "Global path clears all relevant obstacles",
                                 None, n_st, n_dyn)
        elif n_dyn > 0:
            replan = "dynamic"

        try:
            result = self.core.plan(track, ego, obs)
        except Exception as e:  # noqa: BLE001 - the node catches std::exception the same way
            result = PlanResult(failure_reason=F_SOLVER, failure_stage="solver_exception",
                                message=f"SQP exception: {e}")
        if not result.success:
            if c.valid and self._committed_clears(obs, track, ego.s_m):
                if not self._refresh_committed_velocities(track):
                    self._clear_committed(False)
                    return fail("Failed to refresh committed path velocities from scaled global path")
                return self._publish(self._committed_message(t), "committed_fallback", replan,
                                     result.message + "; using committed safe path", result, n_st, n_dyn)
            return self._publish(self._make_empty(t), "none", replan, result.message, result, n_st, n_dyn)
        out = self._make_path(result, track, t)
        if not len(out.wpnts):
            result.success = False
            result.failure_reason, result.failure_stage = F_POST_VALIDATION, "output_conversion"
            result.message = "Failed to convert accepted SQP result"
            if c.valid and self._committed_clears(obs, track, ego.s_m):
                if not self._refresh_committed_velocities(track):
                    self._clear_committed(False)
                    return fail("Failed to refresh committed path velocities from scaled global path")
                return self._publish(self._committed_message(t), "committed_fallback", replan,
                                     "Accepted SQP conversion failed; using committed safe path", result, n_st, n_dyn)
            return self._publish(self._make_empty(t), "none", replan, "Failed to convert accepted SQP result", result,
                                 n_st, n_dyn)
        if self.commit_static and n_dyn == 0:
            self.committed = _Committed(result=result.copy(), message=out,
                                        track_geometry_fingerprint=track.geometry_fingerprint,
                                        obstacle_ids=current_ids, obstacles=list(obs), last_obstacle_seen_at=t,
                                        valid=True, observed_overtake=in_sa)
            self._exit_since = None
        else:
            self._clear_committed(False)
        return self._publish(out, "new_solution", replan, "SQP avoidance path valid", result, n_st, n_dyn)

    def _plan_rejoin(self, track: TrackModel, ego: EgoState) -> PlanResult:
        try:
            return self.core.plan(track, ego, [])
        except Exception as e:  # noqa: BLE001
            return PlanResult(failure_reason=F_SOLVER, failure_stage="solver_exception",
                              message=f"SQP rejoin exception: {e}")

    # ------------------------------------------------------------------ conveniences
    @property
    def committed_path(self) -> Optional[PlanResult]:
        return self.committed.result if self.committed.valid else None

    @property
    def state(self) -> str:
        return parse_state(self._state)


__all__ = ["SqpAvoidance", "SqpPlannerCore", "TrackModel", "TrackPoints", "PlannerConfig", "PlanResult", "PlanPoints",
           "EgoState", "CoreObstacle", "nlopt_slsqp", "decide_committed_path_exit", "planner_config_from_params",
           "SIDE_NONE", "SIDE_LEFT", "SIDE_RIGHT", "side_name", "NODE_DEFAULTS", "LAUNCH_OVERRIDES", "PORT_DEFAULTS"]
