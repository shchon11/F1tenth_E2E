"""The raceline HYU_WS drives on a course it has no CSV for, made the way the team made theirs.

The team's procedure (survey 2.2): `stack_master/scripts/global_path` -> ForzaETH `global_planner` -> TUM
`global_racetrajectory_optimization.trajectory_optimizer(curv_opt_type="mincurv_iqp", safety_width=0.9)` with
`stack_master/config/global_planner/racecar_f110.ini` (stepsizes 0.05 / 0.2 / 0.1, spline regression k 3 s 1,
curvlim 1.0, iqp_iters_min 5, iqp_curverror_allowed 0.1, v_max 15, mass 3.518, drag 0.0136) and `veh_dyn_info/`
(ggv ax = ay = 7.0 m/s^2, machine limits 5.78 drive / 4.67 brake) -> `global_waypoints.json` -> CSV
(`gbwpnts_to_csv.py`); d_right / d_left = distances from each waypoint to the track bounds along its normal.

Here the same optimizer code runs (the copy inside the HYU_WS workspace, `planning/global_planner/global_planner/
global_racetrajectory_optimization`, unmodified; it writes into its own folder, so it runs from a temporary copy) with
the same .ini and ggv files (`library/drivers/hyu_ws/global_planner/`) and TUM's `trajectory_planning_helpers` 0.79
(its requirements.txt still pins 0.76, but its `iqp_handler` call passes spline_len / psi / kappa / dkappa, which only
0.78+ take; give the package's location with HYU_TPH_PATH if it is not installed). Two shims, both outside the team's
code: the minimum-time sub-package (CasADi, scikit-learn; never called by mincurv_iqp) is emptied in the temporary
copy, and tph's `spline_approximation.dist_to_p` is given 1-D vectors (SciPy >= 1.8 refuses the (2, 1) array it
passes to `euclidean`; the distance is the same).

What is not the team's procedure:
  * the centre line and the widths: ForzaETH's planner skeletonises the occupancy grid and measures widths on a distance
    transform; here they are the course's own centre line (`Track.centerline`, the race direction) resampled at 0.1 m
    and the widths along its normal on the simulator's walls (`raceline.track_widths`);
  * nobody tuned the speeds afterwards. The team hand-tuned the IFAC CSV (its ax +5.7 / -4.8 exceed the ggv machine
    limits) and then tuned sector multipliers per waypoint index; a generated line has neither (see `course.py` for the
    stage multipliers it gets instead).
Usage: python -m f1sim.drivers.hyu_ws.global_line <course id> [...]   (writes library/drivers/hyu_ws/trajectories/)
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from typing import Optional

import numpy as np

from . import common as C

TUM_SRC = "/data/tenth/external/hyu_ws/src/planning/global_planner/global_planner/global_racetrajectory_optimization"
SAFETY_WIDTH = 0.9           # stack_master/config/global_planner/global_planner_params.yaml


def _import_tum(workdir: str):
    tph = os.environ.get("HYU_TPH_PATH")
    if tph and tph not in sys.path:
        sys.path.insert(0, tph)
    import trajectory_planning_helpers  # noqa: F401  (fails loudly if missing)
    from trajectory_planning_helpers import spline_approximation as _sa
    from scipy import interpolate as _ip

    def dist_to_p(t_glob, path, p):
        # tph 0.76 hands scipy.spatial.distance.euclidean a (2, 1) array, which SciPy >= 1.8 refuses; same distance
        s = np.asarray(_ip.splev(t_glob, path), dtype=np.float64).reshape(-1)
        return float(np.hypot(*(np.asarray(p, np.float64).reshape(-1) - s)))
    _sa.dist_to_p = dist_to_p
    dst = os.path.join(workdir, "global_racetrajectory_optimization")
    shutil.copytree(TUM_SRC, dst)
    sys.path.insert(0, dst)
    # the package imports its minimum-time optimiser (CasADi, scikit-learn) at import time; mincurv_iqp never calls it,
    # so in the temporary copy that sub-package is an empty one
    mt = os.path.join(dst, "global_racetrajectory_optimization", "opt_mintime_traj")
    shutil.rmtree(mt)
    os.makedirs(mt)
    open(os.path.join(mt, "__init__.py"), "w").close()
    from global_racetrajectory_optimization.trajectory_optimizer import trajectory_optimizer
    return trajectory_optimizer


def _path_headings(xy: np.ndarray) -> np.ndarray:
    """ForzaETH `path_headings`: central differences on the closed path"""
    d = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
    return np.arctan2(d[:, 1], d[:, 0])


def _ray_widths(track, xy: np.ndarray, psi: np.ndarray, max_w: float = 6.0, step: float = 0.01):
    """distance along the left / right normal to the first wall cell of the simulator's track"""
    from ...raceline import track_widths
    wl, wr = track_widths(track, xy, max_w=max_w)
    return np.asarray(wr, np.float64), np.asarray(wl, np.float64)


def build(course_id: str, out_csv: Optional[str] = None, library=None) -> C.Wpnts:
    from ...server.library import Library
    from ... import maps
    lib = library or Library()
    course = lib.get("course", course_id)
    track = maps.load(maps.smooth_name(course["track"]))
    cl = np.asarray(track.centerline, np.float64)
    seg = np.linalg.norm(np.roll(cl, -1, 0) - cl, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = cum[-1]
    s = np.arange(0.0, L, 0.1)
    x = np.interp(s, cum, np.concatenate([cl[:, 0], cl[:1, 0]]))
    y = np.interp(s, cum, np.concatenate([cl[:, 1], cl[:1, 1]]))
    xy = np.stack([x, y], 1)
    psi = _path_headings(xy)
    w_r, w_l = _ray_widths(track, xy, psi)
    work = tempfile.mkdtemp(prefix="hyu_gl_")
    try:
        opt = _import_tum(work)
        inp = os.path.join(work, "inputs")
        os.makedirs(inp)
        shutil.copy(C.lib_path("global_planner", "racecar_f110.ini"), inp)
        shutil.copytree(C.lib_path("global_planner", "veh_dyn_info"), os.path.join(inp, "veh_dyn_info"))
        name = os.path.join(work, "centerline")
        with open(name + ".csv", "w") as f:
            f.write("# x_m,y_m,w_tr_right_m,w_tr_left_m\n")
            for i in range(len(x)):
                f.write(f"{x[i]:.6f},{y[i]:.6f},{w_r[i]:.6f},{w_l[i]:.6f}\n")
        # the team's 0.9 m first; where the optimizer finds no solution (a lane narrower than that somewhere) the next
        # smaller width a team would try, 0.1 m at a time (recorded next to the CSV)
        tried = []
        for sw in (SAFETY_WIDTH, 0.8, 0.7, 0.6):
            try:
                traj, bound_r, bound_l, est_t = opt(input_path=inp, track_name=name, curv_opt_type="mincurv_iqp",
                                                   safety_width=sw, plot=False)
                break
            except (ValueError, RuntimeError) as exc:
                tried.append((sw, f"{type(exc).__name__}: {exc}"))
        else:
            raise RuntimeError(f"no mincurv_iqp solution for safety widths {[t[0] for t in tried]}: {tried[-1][1]}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if len(traj) > 2 and np.linalg.norm(traj[0, 1:3] - traj[-1, 1:3]) < 1e-9:
        traj = traj[:-1]                        # ForzaETH `_remove_duplicate_trajectory_endpoint`
    txy = traj[:, 1:3]
    head = _path_headings(txy)
    d_r, d_l = _ray_widths(track, txy, head)
    w = C.Wpnts(np.arange(len(traj)), traj[:, 0], np.zeros(len(traj)), traj[:, 1], traj[:, 2], d_r, d_l, head,
                traj[:, 4], traj[:, 5], traj[:, 6])
    if out_csv is None:
        out_csv = C.lib_path("trajectories", f"{course_id}_mincurv_iqp.csv")
    C.write_wpnt_csv(out_csv, w)
    import json
    meta = {"course": course_id, "track": course["track"], "safety_width_m": sw, "team_safety_width_m": SAFETY_WIDTH,
            "failed_widths": [{"safety_width_m": a, "error": b} for a, b in tried], "optimizer": "TUM mincurv_iqp",
            "waypoints": len(w), "length_m": float(w.s_m[-1]), "estimated_lap_s": float(est_t),
            "vx_min": float(w.vx_mps.min()), "vx_max": float(w.vx_mps.max()),
            "kappa_abs_max": float(np.abs(w.kappa_radpm).max()), "min_bound_m": float(min(d_r.min(), d_l.min()))}
    json.dump(meta, open(out_csv[:-4] + ".json", "w"), indent=1)
    print(f"{course_id}: {len(w)} waypoints, {w.s_m[-1]:.2f} m, vx {w.vx_mps.min():.2f}-{w.vx_mps.max():.2f} m/s, "
          f"estimated lap {est_t:.2f} s, safety width {sw} m -> {out_csv}", flush=True)
    return w


if __name__ == "__main__":
    bad = []
    for cid in sys.argv[1:]:
        try:
            build(cid)
        except Exception as exc:            # one course failing does not stop the others
            print(f"{cid}: FAILED {type(exc).__name__}: {exc}", flush=True)
            bad.append(cid)
    sys.exit(1 if bad else 0)
