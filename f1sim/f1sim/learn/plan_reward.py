"""The redesigned reward (11-07, agreed with the user step by step): lap time, with dense help that cannot change it.

* Lap bonus: +1 each time the car crosses the finish line forwards (-1 backwards). Discounted by the trainer's gamma, an
  earlier lap is worth more: the return is the lap time objective.
* Shaping, exact (Ng et al. 1999): gamma Phi(s') - Phi(s), Phi = -(the shortest distance left to the finish line) / (its
  value one lap out). Over a lap it sums to the bonus it lends, so it cannot change the best driving -- "lend the points
  on the way, pay them back at the line" (the user: "그건 괜찮네"). The distance is through the free space between the
  walls (`GoalField`), not along any line (the user: "레이싱라인을 정의할 수가 없잖아"): the centreline's projection
  jumped near the island tips (out/goal_distance_iccas25.png).
* Contacts: the simulator's own response (the speed into the obstacle is lost, `Sim.ideal_rows` keeps it lost until the
  next plan) and a time penalty on every contact, (CONTACT_S + CONTACT_S_PER_MPS x the impact's normal speed) seconds,
  in laps of T_REF seconds. Every contact is bad, a graze only less bad (the user, 11-07). A car contact is charged only
  if a LiDAR beam hit a car within SEEN_S before it (the user: "시야에서 아예 안보이는 상태였으면 그건 주면 안되는겨").
  (11-24, the race phase, `car_fault_only`) ... and only when this car is the one responsible by the env's rule
  (`GymEnv.car_contact_charge`: the car behind, or alongside within a car length): being hit from behind costs nothing.
* The whole plan counts (the user agreed 11-07: the car drives only a plan's first 0.1 s, so without these the other
  nine points would touch nothing and come out anyhow again):
  - Phi is read at the PLAN's points: the mean distance left over its 10 points. The plan is part of the state (the
    policy sees it), so this is still exact shaping: every point is pushed to be as far along as the car can reach,
    and the lap objective is unchanged.
  - A plan that runs into a wall or a box within its second (any footprint corner of its poses inside one) costs
    PLAN_HIT_SHARE of the contact it would be, at the plan's speed there: drawn every 0.1 s, a second of such plans
    costs about one contact.
  - (12-01, plan_rl --plan-hit-lap, `LapKnown`) ... only for the boxes this car knows by a lap of its own driving: none in
    a session's first lap, from the second on every box the course had all along -- in view now or hidden; never walls
    (11-22: every wall-plan charge was the plan tail's prediction error), never the other cars.
* (11-25, plan_rl --wrong-way-cost; the user: "후진은 상관없는데 뒤돌아서 가는경우가 있어서") facing backwards and driving --
  the heading more than 90 deg from the distance field's downhill direction and the body-frame forward speed above WW_V --
  pays K per metre the distance to go grows and, past WW_HEAD_DEG, K x WW_HEAD_M a decision (`wrong_way_cost`). Reversing
  with the nose along the track is recovery and free; a push from a car this one is not responsible for is waived.
* No stall price, no other shaping: standing still earns no laps. (11-13, the user: "저번에 분명히 서 있는거에 보상 매겨서
  후진하도록 유도했는데" -- the 11-06 stall price had gone with this redesign; policies stood nose-on at a box for 20 s, even
  after it was taken away: `stall_s` puts it back, off by default.)"""
import hashlib
import math
import os
from typing import Dict, Optional

import numpy as np
import torch

from ..dynamics import IYAW, IVX

T_REF = 7.5               # [s] a lap, to put seconds in laps
CONTACT_S = 0.5           # [s] every contact
CONTACT_S_PER_MPS = 1.0   # [s per m/s of impact normal speed]
SEEN_S = 1.0              # [s] a car contact counts if a beam hit a car this recently
PLAN_HIT_SHARE = 0.1      # a plan that hits something: this share of the contact it plans
LAP_BIN_S, LAP_HIST_S = 0.05, 30.0   # (11-30) the clean laps' time histogram for the log: 0.05 s bins up to 30 s
CACHE = os.path.expanduser("~/.cache/f1sim/goal_field")
CLEAR = 0.5               # [m] the distance field's route keeps this far from the walls (`_field_one`)
# (11-25, plan_rl --wrong-way-cost K [laps/m]) facing backwards and driving: the heading more than 90 deg from the distance
# field's downhill direction (`GoalField.downhill`: the way to the finish through the free space -- no centreline, no racing
# line) and the body-frame forward speed above WW_V. In that state a decision pays K x the metres the distance to go grew over
# it (a line crossing unwrapped, a restart not counted) and, with the heading past WW_HEAD_DEG, K x WW_HEAD_M on top. Reversing
# with the nose along the track (forward speed < 0) is recovery: never charged (the user: "후진은 상관없는데 뒤돌아서 가는경우가
# 있어서"). Waived for WW_WAIVE_S after a car contact this car is not responsible for (`at_fault`: pushed, spun).
# Why the heading term starts at 120 deg, not 90: the field's downhill direction is the SHORTEST way on, which hugs the inside
# of a hairpin, and a wide racing line there points up to ~110-136 deg away from it while driving on normally (exam4 race33b
# u975: 47 decisions past 90 deg in 183 min of sessions that never turned round, 4 past 110, 1 past 120; the six sessions that
# did turn round: 222 decisions past 90, 202 past 120, median 164 deg). Past 90 at 0.1 laps a decision that was a cliff at
# the hairpin's entry worth ~0.5 % of the lap reward; the metres term is proportional and costs those lines ~0 (0.49 m in 183
# min against 43.4 m in the six wrong-way sessions)
WW_V = 0.2                # [m/s] driving: the body-frame forward speed above this
WW_HEAD_M = 0.5           # [m] the heading term per decision, in metres (x K)
WW_HEAD_DEG = 120.0       # [deg] ... charged past this angle from the downhill direction
WW_WAIVE_S = 1.0          # [s] no wrong-way cost this long after a car contact that was not ours
WW_H = 0.2                # [m] the downhill direction: central differences over 2 WW_H


def _grid_graph(node: np.ndarray, res: float):
    """8 + 8 (knight) neighbour graph over the `node` cells: (csr matrix, (H, W) node index, -1 off the graph)"""
    from scipy import sparse
    H, W = node.shape
    idx = -np.ones((H, W), np.int64); idx[node] = np.arange(int(node.sum()))
    rows, cols, wts = [], [], []
    ia0, ja0 = np.nonzero(node)
    for di, dj in [(0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (2, -1), (1, -2)]:
        ib, jb = ia0 + di, ja0 + dj
        ok = (ib >= 0) & (ib < H) & (jb >= 0) & (jb < W)
        ia, ja, ib, jb = ia0[ok], ja0[ok], ib[ok], jb[ok]
        ok = node[ib, jb]
        if abs(di) + abs(dj) == 3:                            # a knight's move: the two cells it passes free too
            si, sj = int(np.sign(di)), int(np.sign(dj))
            ok &= node[np.clip(ia + si, 0, H - 1), np.clip(ja + sj, 0, W - 1)]
            ok &= node[np.clip(ia + (di if abs(di) == 1 else si), 0, H - 1), np.clip(ja + (dj if abs(dj) == 1 else sj), 0, W - 1)]
        elif abs(di) + abs(dj) == 2:
            ok &= node[ia + di, ja] & node[ia, ja + dj]
        ia, ja, ib, jb = ia[ok], ja[ok], ib[ok], jb[ok]
        w = res * math.hypot(di, dj)
        rows += [idx[ia, ja], idx[ib, jb]]; cols += [idx[ib, jb], idx[ia, ja]]; wts += [np.full(ia.size, w)] * 2
    n = int(node.sum())
    return sparse.csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)), idx


#: (2026-11-29, P1) a field whose lap (its largest distance) is shorter than LAP_SHORT x the course's own length is rebuilt
#: (`_field_repaired`); every other field and its cache key stay exactly as before. Measured on the 13 competition scans
#: (docs/pm/redesign-2026-11-29/scripts/p1_goal_diag.py): healthy fields read 0.87-0.95 of the course length, the broken
#: ones 0.17 (German Open 2022: the lane narrows to 0.83 m, so the route's 0.5 m clearance cut the lap in two), 0.45 (ICRA
#: 2023 long layout: a drivable passage off the race loop shortens the lap) and 0.61 (ICRA 2026 Classic: the finish line
#: ended at a cone and the route passed the line beside the cone line)
LAP_SHORT = 0.80
LAP_REPAIRED = 0.85       # a rebuilt field is used when its lap reads at least this share of the course length
#: wall pieces smaller than this [m^2] (cones, a single box: 0.06-0.16 m^2 on the scans) do not end the finish line in a repair
SMALL_OBST_M2 = 0.3
#: (line through small pieces, route clearance [m]) tried in this order: the least change first
REPAIR_STEPS = ((True, CLEAR), (False, 0.45), (True, 0.45), (False, 0.40), (True, 0.40), (False, 0.35), (True, 0.35))


#: (11-29) the finish line's cross-section is "too long" when its free run through the start exceeds this many lane widths
#: (2 x the start's wall distance): the line then runs ALONG the lane, not across it (`_line_runs_along`)
LINE_ALONG_FACTOR = 3.0
CHORD_SWEEP_DEG = 60.0    # [deg] `_chord_normal` looks this far either side of the start heading


def _line_band(free: np.ndarray, X: np.ndarray, Y: np.ndarray, start_xy, t: np.ndarray, res: float, i0: int, j0: int):
    """(the finish line's cells: the free band |A| < res through the start, its 8-connected part holding the start; A)"""
    from scipy import ndimage
    A = (X - start_xy[0]) * t[0] + (Y - start_xy[1]) * t[1]
    band = free & (np.abs(A) < res)
    bl, _ = ndimage.label(band, structure=np.ones((3, 3)))
    return bl == bl[i0, j0], A


def _line_runs_along(edt: np.ndarray, res: float, origin, start_xy, start_yaw) -> bool:
    """True when the line square to `start_yaw` through the start runs along the lane instead of across it: its free part
    holding the start reaches further than LINE_ALONG_FACTOR lane widths. (11-29, `real:map12x16+smooth~rev`: the reversed
    centre line starts on a 0.23 rad kink at the loop's seam, the square line lies along the long straight next to the
    start hairpin and cuts the lane lengthwise -> a 1.01 m 'lap' and NaN at 70 % of the decisions.) False on every map
    the field was built for before (the line crosses the lane there), whose fields are therefore unchanged."""
    H, W = edt.shape
    i0 = int(round((start_xy[1] - origin[1]) / res)); j0 = int(round((start_xy[0] - origin[0]) / res))
    if not (0 <= i0 < H and 0 <= j0 < W) or not edt[i0, j0] > res:
        return False                                          # `_field_one` raises its own error
    lim = LINE_ALONG_FACTOR * 2.0 * float(edt[i0, j0])
    # a window round the start, larger than the limit: a part of the line inside it already tells (and it stays cheap
    # on the 4x-finer smoothed grids)
    h = int(math.ceil((lim + 1.0) / res))
    ia, ib, ja, jb = max(0, i0 - h), min(H, i0 + h + 1), max(0, j0 - h), min(W, j0 + h + 1)
    free = edt[ia:ib, ja:jb] > res
    ii, jj = np.mgrid[ia:ib, ja:jb]
    X = origin[0] + jj * res; Y = origin[1] + ii * res
    t = np.array([math.cos(start_yaw), math.sin(start_yaw)])
    barrier, _ = _line_band(free, X, Y, start_xy, t, res, i0 - ia, j0 - ja)
    n = np.array([-t[1], t[0]])
    B = (X[barrier] - start_xy[0]) * n[0] + (Y[barrier] - start_xy[1]) * n[1]
    return float(B.max() - B.min()) > lim


def _chord_normal(free: np.ndarray, res: float, origin, start_xy, start_yaw) -> float:
    """[rad] the heading (within CHORD_SWEEP_DEG of `start_yaw`) whose square line through the start has the shortest free
    run: the lane's cross-section at the start"""
    H, W = free.shape
    best, best_len = float(start_yaw), float("inf")
    r = np.arange(1, int(20.0 / res)) * res                   # up to 20 m each way
    for dd in np.radians(np.arange(-CHORD_SWEEP_DEG, CHORD_SWEEP_DEG + 0.5, 1.0)):
        phi = float(start_yaw) + float(dd)
        n = np.array([-math.sin(phi), math.cos(phi)])
        tot = 0.0
        for sgn in (1.0, -1.0):
            px = start_xy[0] + sgn * r * n[0]; py = start_xy[1] + sgn * r * n[1]
            j = np.round((px - origin[0]) / res).astype(int); i = np.round((py - origin[1]) / res).astype(int)
            ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
            f = np.zeros(r.shape, bool)
            f[ok] = free[i[ok], j[ok]]
            stop = np.flatnonzero(~f)
            tot += float(r[stop[0]]) if stop.size else float(r[-1])
        if tot < best_len - 1e-9:
            best, best_len = phi, tot
    return best


def _field_one(edt: np.ndarray, res: float, origin, start_xy, start_yaw, clear: float = CLEAR,
               chord: bool = False, line_through_small: bool = False) -> np.ndarray:
    """(H, W) shortest distance [m] to the finish line, not crossing the line backwards; NaN in the walls. The line:
    across the track through `start_xy`, square to `start_yaw`.
    The route keeps `clear` from every wall, so it follows the course: one cell of clearance let it cut through the
    gaps between an island and a partition wall (0.2 m on the original track, up to 0.7 m on its variants, 11-11), and
    the distance left then GREW along 5-40 % of a lap driven forwards. A free cell nearer a wall than `clear` reads the
    nearest (through the free space) cell that is not."""
    from scipy import ndimage
    from scipy.sparse.csgraph import dijkstra
    H, W = edt.shape
    free = edt > res                                          # a cell clear of the wall
    ii, jj = np.mgrid[0:H, 0:W]
    X = origin[0] + jj * res; Y = origin[1] + ii * res        # cell centres as `Track.sample_edt` rounds them
    i0 = int(round((start_xy[1] - origin[1]) / res)); j0 = int(round((start_xy[0] - origin[0]) / res))
    lab, _ = ndimage.label(free)
    if lab[i0, j0] == 0:
        raise ValueError("the start point is not in the free space")
    free &= lab == lab[i0, j0]
    wide = free & (edt > max(clear, res))
    lab, _ = ndimage.label(wide)
    if lab[i0, j0] == 0:
        raise ValueError(f"the start point is nearer a wall than {clear} m")
    wide &= lab == lab[i0, j0]
    if chord:
        # (11-29) the square line ran along the lane (`_line_runs_along`): the line across the lane at the start instead,
        # behind / ahead still by the start heading (the sweep stays within 60 deg of it)
        start_yaw = _chord_normal(free, res, origin, start_xy, start_yaw)
    t = np.array([math.cos(start_yaw), math.sin(start_yaw)])
    A = (X - start_xy[0]) * t[0] + (Y - start_xy[1]) * t[1]
    band = free & (np.abs(A) < res)
    if line_through_small:
        # (2026-11-29, a repair only) the line goes on through small wall pieces (cones, a box) to the next large wall, as
        # a timing line spans the whole track: ICRA 2026 Classic's line stopped at a cone and the route passed it beside
        occ = ~(edt > res)
        lo, _ = ndimage.label(occ, structure=np.ones((3, 3)))
        small = (np.bincount(lo.reshape(-1)) * res * res < SMALL_OBST_M2)[lo] & occ
        band = (free | small) & (np.abs(A) < res)
    bl, _ = ndimage.label(band, structure=np.ones((3, 3)))
    barrier = (bl == bl[i0, j0]) & free
    src = wide & ~barrier & ndimage.binary_dilation(barrier, iterations=2) & (A < 0)
    node = wide & ~barrier
    G, idx = _grid_graph(node, res)
    d = dijkstra(G, directed=False, indices=idx[src], min_only=True)
    D = np.full((H, W), np.nan, np.float32); D[node] = d
    D[~np.isfinite(D)] = np.nan
    # the free cells near the walls: the value of the nearest cell that has one, through the free space (not over the line)
    node2 = free & ~barrier
    known = node2 & np.isfinite(D)
    if bool((node2 & ~known).any()):
        G2, idx2 = _grid_graph(node2, res)
        edge = known & ndimage.binary_dilation(node2 & ~known, structure=np.ones((5, 5)))
        _, _, near = dijkstra(G2, directed=False, indices=idx2[edge], min_only=True, return_predecessors=True)
        flat_i = np.flatnonzero(node2.reshape(-1))            # graph node -> cell
        fill = node2 & ~known
        got = near[idx2[fill]]
        vals = np.full(got.shape, np.nan, np.float32)
        ok = got >= 0
        vals[ok] = D.reshape(-1)[flat_i[got[ok]]]
        D[fill] = vals
    D[barrier] = 0.0                                          # on the line: just crossed / about to
    return D


def _field_repaired(g: np.ndarray, res: float, origin, start_xy, start_yaw, chord: bool, course_m: float, key: str,
                    name: str = ""):
    """(2026-11-29) a field whose lap read short (< LAP_SHORT x the course length): REPAIR_STEPS in order, the first whose lap
    reads >= LAP_REPAIRED x the course length is used. Cached under its own key (the original key + 'repair1') with a note
    of what was changed; a map no step repairs is noted too (so it is not tried again) and keeps its field, with a warning.
    Only the reward's field changes: the walls the LiDAR sees and the collisions are the map's as before.
    Returns (D or None, note dict)."""
    import json
    rkey = hashlib.sha1((key + "repair1").encode()).hexdigest()[:20]
    fn, fj = os.path.join(CACHE, rkey + ".npy"), os.path.join(CACHE, rkey + ".json")
    if os.path.exists(fj):
        note = json.load(open(fj))
        return (np.load(fn) if note.get("ok") else None), note
    tried = []
    for through, clear in REPAIR_STEPS:
        try:
            D = _field_one(g, res, origin, start_xy, start_yaw, clear=clear, chord=chord, line_through_small=through)
        except ValueError as e:                               # the start nearer a wall than this clearance etc.
            tried.append(dict(line_through_small=through, clear=clear, error=str(e)))
            continue
        r = float(np.nanmax(D)) / max(course_m, 1e-6)
        tried.append(dict(line_through_small=through, clear=clear, lap_ratio=round(r, 4)))
        if r >= LAP_REPAIRED:
            np.save(fn, D)
            note = dict(ok=True, track=name, line_through_small=through, clear=clear, lap_ratio=r, tried=tried)
            json.dump(note, open(fj, "w"), indent=1)
            return D, note
    note = dict(ok=False, track=name, tried=tried)
    json.dump(note, open(fj, "w"), indent=1)
    return None, note


class GoalField:
    """Every track's shortest distance to its finish line, laid out like `Track.edt` so `sample_edt` reads it."""

    def __init__(self, track, device):
        self.track = track
        T = int(track.t_res.numel())
        res = track.t_res.cpu().numpy(); org = track.t_origin.cpu().numpy()
        Hs = track.t_H.cpu().numpy().astype(int); Ws = track.t_W.cpu().numpy().astype(int); off = track.t_off.cpu().numpy()
        edt = track.edt.float().cpu().numpy()
        xy0, yaw0 = track.pose_at_s(torch.zeros(T, device=track.t_res.device), torch.arange(T, device=track.t_res.device))
        xy0 = xy0.cpu().numpy(); yaw0 = yaw0.cpu().numpy()
        flat = np.full(edt.shape, np.nan, np.float32)
        lap = np.zeros(T, np.float32)
        os.makedirs(CACHE, exist_ok=True)
        for k in range(T):
            g = edt[off[k]: off[k] + Hs[k] * Ws[k]].reshape(Hs[k], Ws[k])
            # (11-29) a start whose square line runs along the lane gets the line across it (`_line_runs_along`, a key of its
            # own: the broken field cached under the old key is never read again); every other field and key as before
            chord = _line_runs_along(g, float(res[k]), org[k], xy0[k], float(yaw0[k]))
            key = hashlib.sha1(g.tobytes() + np.array([res[k], *org[k], *xy0[k], yaw0[k], CLEAR], np.float64).tobytes()
                               + (b"chord" if chord else b"")).hexdigest()[:20]
            fn = os.path.join(CACHE, key + ".npy")
            if os.path.exists(fn):
                D = np.load(fn)
            else:
                D = _field_one(g, float(res[k]), org[k], xy0[k], float(yaw0[k]), chord=chord)
                np.save(fn, D)
            course_m = float(track.length[k])
            if float(np.nanmax(D)) < LAP_SHORT * course_m:
                # (2026-11-29) the lap reads short: the repaired field (`_field_repaired`), or this one with a warning
                nm = track.tracks[k].name if hasattr(track, "tracks") else str(k)
                D2, note = _field_repaired(g, float(res[k]), org[k], xy0[k], float(yaw0[k]), chord, course_m, key, nm)
                if D2 is not None:
                    D = D2
                    print(f"[goal_field] {nm}: lap read {float(np.nanmax(np.load(fn))):.1f} of {course_m:.1f} m -> repaired "
                          f"(line through small pieces {note['line_through_small']}, clearance {note['clear']} m): "
                          f"{float(np.nanmax(D)):.1f} m", flush=True)
                else:
                    print(f"[goal_field] WARNING {nm}: the lap reads {float(np.nanmax(D)):.1f} of {course_m:.1f} m and no "
                          f"repair step fixes it ({note['tried']}): this map's reward field is not usable", flush=True)
            flat[off[k]: off[k] + Hs[k] * Ws[k]] = D.reshape(-1)
            lap[k] = float(np.nanmax(D))
        self.field = torch.from_numpy(flat).to(device)
        self.lap = torch.from_numpy(lap).to(device)            # (T,) [m] the distance one lap out

    def remaining(self, xy: torch.Tensor, tid: torch.Tensor) -> torch.Tensor:
        """(...,) [m] the distance left to the finish line; NaN in a wall / off the grid"""
        d, inside = self.track.sample_edt(xy, tid, field=self.field, with_inside=True)
        return torch.where(inside, d, torch.full_like(d, float("nan")))

    def downhill(self, xy: torch.Tensor, tid: torch.Tensor, h: float = WW_H):
        """(11-25) (..., 2) the unit vector down the distance left (the way on to the finish through the free space) and
        (...,) bool where it is defined. Central differences over 2h, one-sided where a sample is in a wall, each difference
        unwrapped across the finish line (the field jumps by a lap there); |grad| < 0.3 (a field of distances has ~1) or no
        two samples = not defined"""
        tid = torch.broadcast_to(tid, xy.shape[:-1])
        L = self.lap[tid.long()]
        wrap = lambda d: torch.remainder(d + 0.5 * L, L) - 0.5 * L
        c = self.remaining(xy, tid)
        g = []
        for ax in (0, 1):
            off = torch.zeros_like(xy)
            off[..., ax] = h
            p, m = self.remaining(xy + off, tid), self.remaining(xy - off, tid)
            fp, fm, fc = torch.isfinite(p), torch.isfinite(m), torch.isfinite(c)
            nan = torch.full_like(c, float("nan"))
            g.append(torch.where(fp & fm, wrap(p - m) / (2 * h),
                                 torch.where(fp & fc, wrap(p - c) / h, torch.where(fm & fc, wrap(c - m) / h, nan))))
        g = torch.stack(g, -1)
        n = g.norm(dim=-1)
        known = torch.isfinite(n) & (n > 0.3)
        d = torch.where(known[..., None], -g / n.clamp_min(1e-9)[..., None], torch.zeros_like(g))
        return d, known


def hard_end_shaping(phi_end: torch.Tensor, end: torch.Tensor, gamma: float, w: float,
                     phi_zero: bool = False) -> torch.Tensor:
    """(11-30) what is taken off the shaping of a decision whose hard contact ends the return (plan_rl --hard-contact-ends;
    the return's next value is 0 there). `phi_end` (B_l,) the potential the decision ended at (`PlanReward.phi` after its
    `decision`), `end` (B_l,) bool those rows, `w` the shaping's weight.
    Default (from 11-30): nothing -- the decision keeps gamma Phi(s_T) - Phi(s_T-1), the potential of where the car really is,
    so a segment's shaping is gamma^T Phi(s_T) - Phi(s_0): the progress it really made, and a crash earns no distance.
    `phi_zero` (before 11-30, plan_rl's hidden --hard-end-phi-zero): gamma w Phi(s_T), i.e. Phi(s_T) = 0 -- the crash was
    paid the whole distance left to the finish line (-Phi = d / lap) as if it had reached it, and since the car drives on
    and the next segment starts from the same Phi, again at every crash (p1m1 u50: 0.85 laps a crash, 18 a minute, its
    advantage -0.02 against p1n1's -1.05 -- docs/pm/memory-design-2026-11-30/reward_hole)."""
    if not phi_zero:
        return torch.zeros_like(phi_end)
    return float(w) * float(gamma) * phi_end * end.float()


def wrong_way_cost(back: torch.Tensor, cos_h: torch.Tensor, known: torch.Tensor, vx: torch.Tensor, k: float,
                   ok: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    """(11-25, plan_rl --wrong-way-cost) a decision's wrong-way cost [laps] (see WW_*). `back` (B,) [m] how much the distance
    left grew over the decision (a line crossing unwrapped, 0 across a restart), `cos_h` (B,) the cosine of the angle between
    the car's heading and the field's downhill direction at the decision's end, `known` (B,) where that direction is defined
    (elsewhere -- a wall within WW_H -- the motion decides: facing backwards = the distance left grew), `vx` (B,) the
    body-frame forward speed [m/s], `ok` (B,) bool: not waived, not restarted. -> cost, in the state, the metres charged,
    the heading term on"""
    facing = torch.where(known, cos_h < 0.0, back > 0.0)
    state = facing & (vx > WW_V)
    if ok is not None:
        state = state & ok
    head = state & known & (cos_h < math.cos(math.radians(WW_HEAD_DEG)))
    metres = torch.where(state, back.clamp_min(0.0), torch.zeros_like(back))
    return {"cost": float(k) * (metres + WW_HEAD_M * head.float()), "state": state, "metres": metres, "head": head}


def ww_totals(cost: float, charged: float, metres: float, decisions: float, minutes: float, dist=None,
              device="cpu") -> Dict[str, float]:
    """(11-25) an update's wrong-way numbers over every process: one all_reduce, which every process makes every update the
    cost is on (--dist-world: a collective only some processes reach leaves the others waiting) -> cost [laps/min], the
    share of decisions charged, the metres charged a minute"""
    t = torch.tensor([cost, charged, metres, decisions, minutes], dtype=torch.float64, device=device)
    if dist is not None:
        dist.all_reduce(t)
    c, n, m, d, mi = (float(x) for x in t)
    return {"wrong_way_cost_per_min": c / max(mi, 1e-9), "wrong_way_share": n / max(d, 1.0),
            "wrong_way_m_per_min": m / max(mi, 1e-9)}


def _outline(corners: torch.Tensor, step: float) -> torch.Tensor:
    """(k, 2) points round a rectangle given by its four corners (any order, symmetric about the origin), at most `step`
    apart, corners included"""
    hl, hw = float(corners[:, 0].abs().max()), float(corners[:, 1].abs().max())
    ring = [(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw), (hl, hw)]
    pts = []
    for (a0, b0), (a1, b1) in zip(ring[:-1], ring[1:]):
        m = max(1, int(np.ceil(np.hypot(a1 - a0, b1 - b0) / step)))
        pts += [(a0 + (a1 - a0) * i / m, b0 + (b1 - b0) * i / m) for i in range(m)]
    return torch.tensor(pts, dtype=torch.float32, device=corners.device)


class PlanReward:
    """Per learner row: `begin(rows)` after resets, `control_step()` after every control step, and once a decision's
    control steps are done `decision(pts)` with the plan just driven (its 10 points in the world); `plan_cost(...)` prices
    a plan when it is drawn. `decision` returns the reward (B_l,) and its parts."""

    #: (11-30) class defaults of the lap reward's switches (`set_lap_reward`): +1 a crossing of the map's finish line
    lap_mode = "count"
    own_line = False
    #: (12-01) ... and of the box contacts' price (a PlanReward made without __init__, as tests do, prices as every run before)
    box_mode = "impact"

    def __init__(self, env, gamma: float, device):
        self.env, self.gamma = env, float(gamma)
        self.lid = env.learner_ids
        self.goal = GoalField(env.sim.track, device)
        Bl = int(self.lid.numel())
        self.phi = torch.zeros(Bl, device=device)              # Phi of the state at the last decision
        self.d_prev = torch.zeros(Bl, device=device)           # the CAR's distance left there (laps are the car's)
        self.cost = torch.zeros(Bl, device=device)             # [laps] contacts since the last decision
        # (11-24) the same cost by kind -- wall, box, car, stall -- for the live view's reward parts (sums to `cost`)
        self.cost_kind = torch.zeros(Bl, 4, device=device)
        self.seen_t = torch.full((Bl,), 1e9, device=device)    # [s] since a beam last hit a car
        self.n_contacts = torch.zeros(Bl, 3, device=device)
        self.corners = env.sim.corners.float()                 # (4, 2) footprint about the CoG
        # (11-18) the footprint's outline, a point every <= 7.5 cm, for boxes: the four corners alone let a box narrower than
        # the car (0.27-0.42 m boxes, a 0.31 m car) pass between them dead centre -- 12 of 680 on-path passes on qual26b
        # u300. A box is at least 0.27 m deep and the poses are 0.025 s apart (<= 0.2 m at 8 m/s), so the front edge
        # cannot step over one
        self.outline = _outline(self.corners, 0.075)
        # the plan-hit cost's share of a contact and how far into the plan it looks (poses on the control grid; None = all)
        self.plan_hit_share, self.plan_hit_n = PLAN_HIT_SHARE, None
        # (11-18) walls looked at only this far (poses; None = as far as boxes): a plan's far end is ~0.19 m off the path
        # the car then drives (tail error, qual26b u344), so on an empty track 7 % of plans graze a wall 0.5-1.0 s ahead that
        # the car never touches -- priced like boxes that is half the lap reward, for prediction error, not driving
        self.plan_hit_wall_n = None
        #: (11-21, plan_rl --plan-hit-known; the user "좋다이거") (B_l, slots) bool or None: when set, a plan is priced only for
        #: crossing the boxes this car has already passed -- what its memory knows (97 % of them 4-8 m ahead in the exam) --
        #: not walls, not boxes it has never seen
        self.plan_known = None
        #: (11-21, --plan-hit-seen) with `plan_known` set: price the walls too (within `plan_hit_wall_n`)
        self.plan_known_walls = False
        # (11-13) a factor on every contact's time penalty (and so on the plan-hit cost, a share of it); 1 = the 11-07 prices
        self.contact_scale = 1.0
        #: (11-26, plan_rl --contact-cond) (B_l,) a factor per row on every contact cost (the contacts, the plan-hit price) --
        #: the episode's c; None = 1 everywhere
        self.cond = None
        #: (11-21, plan_rl --shaping-fade) the weight of the distance shaping: 1 = as agreed 11-07, 0 = the lap bonus alone
        #: (the user: "왜 그따구로 설계한거지? 랩타임 보상으로 갈아끼우기로 하지않았나" -- the shaping fixed the line on the shortest
        #: path while the car was slow, and PPO never left it)
        self.shaping_w = 1.0
        # (11-22) the plan point Phi reads (None = the mean of the ten): --plan-roll the last, the one a rolling decision draws;
        # --roll-grow the step a decision commits. Over the mean, nine of them committed earlier, a rolling decision moved Phi
        # by a tenth of its own point's progress. (That was not why roll29c stood still: roll29d with the last point did too,
        # gradient noise scale 52-69k against 38-49k.) Still exact shaping
        self.phi_k = None
        #: (11-25, plan_rl --commit-plan) Phi read at the CAR (its distance left after the decision), not at the plan's points:
        #: the shaping pays progress the car made, never progress a plan only promised -- a promise is priced by the commitment
        #: cost. Still exact shaping (Phi of the state)
        self.phi_car = False
        # (11-13) the stall price of 11-06 ("--stall-mode progress"): each second the car's progress over the last
        # `stall_window_s` falls short of `stall_vmin` [m/s] costs `stall_s` seconds x the shortfall's share; 0 = off.
        # Progress = the drop of the walls-only distance left, so standing, rocking and going the wrong way all pay, and a
        # quick back-out pays only while it lasts. The window starts again at every restart.
        self.stall_s, self.stall_vmin, self.stall_window_s = 0.0, 1.0, 2.0
        self._st_buf = None
        self.stall_time = torch.zeros(Bl, device=device)        # [s] the shortfall's share, summed (for the log)
        #: (11-24, plan_rl --car-fault; the race phase agreed with the user) a car contact is charged only if this car is
        #: responsible by the env's rule (`GymEnv.car_contact_charge`: the car behind, or alongside within a car length,
        #: decided at the contact's first step); the 'not seen within SEEN_S -> no charge' rule stays. Off: every seen
        #: car contact is charged, whoever ran into whom (as before)
        self.car_fault_only = False
        #: (B_l,) car contacts charged since the last decision (the trainer's scene / level bookkeeping reads it)
        self.car_charged = torch.zeros(Bl, device=device)
        #: (11-25, plan_rl --wrong-way-cost) `ww_on`: the state is measured (and `out` carries ww_hit / ww_m); `ww_k` K [laps per
        #: metre] this update (--wrong-way-ramp: 0 early on, the state still measured). `ww_since` [s] since a car contact this
        #: car was not responsible for (the waiver)
        self.ww_on = False
        self.ww_k = 0.0
        self.ww_since = torch.full((Bl,), 1e9, device=device)
        #: (11-30, recipe reward.lap_value / reward.line; `set_lap_reward`) the lap's worth when the car crosses its line:
        #: "count" = +1 (every run before), "laptime" = (t_ref / T)^p capped at `lap_cap`, 0 for a lap with a box contact (the
        #: competition: a lap touching a box does not count; the ranking is the fastest lap). `own_line`: the lap is counted from
        #: where the car began (`begin`), not the map's finish line -- the same walls-only distance field, each car's start value
        #: its line, so the reward does not always fall at the same place on the track
        self.lap_mode = "count"
        self.own_line = False
        self.lap_p, self.lap_cap = 4.0, 2.0
        self.lap_tref = None                                   # (tracks,) [s] the reference lap of each track
        self.line_d0 = torch.zeros(Bl, device=device)          # [m] the walls-only distance left where the car began
        self.lap_t = torch.zeros(Bl, device=device)            # [s] driven in this lap
        self.dec_t = torch.zeros(Bl, device=device)            # [s] driven since the last decision
        self.lap_dirty = torch.zeros(Bl, dtype=torch.bool, device=device)   # a box contact this lap
        self.lap_first = torch.ones(Bl, dtype=torch.bool, device=device)    # the first (partial) lap of a fixed line
        self.first_frac = torch.ones(Bl, device=device)        # ... its share of a lap
        # the last lap credited (a backward crossing takes it back: worth, time, box contact, first) and the crossings owed
        self.prev_val = torch.zeros(Bl, device=device)
        self.prev_t = torch.zeros(Bl, device=device)
        self.prev_dirty = torch.zeros(Bl, dtype=torch.bool, device=device)
        self.prev_first = torch.zeros(Bl, dtype=torch.bool, device=device)
        self.prev_ok = torch.zeros(Bl, dtype=torch.bool, device=device)
        self.debt = torch.zeros(Bl, device=device)
        #: completed laps since `lap_stats_reset`: [laps, clean laps, worth summed], and the clean whole laps' times
        self.lap_n = torch.zeros(3, device=device)
        self.clean_hist = torch.zeros(int(LAP_HIST_S / LAP_BIN_S), device=device)
        #: (2026-12-01, recipe p3_a "contact") how a box contact is priced here: "impact" = every onset (CONTACT_S +
        #: CONTACT_S_PER_MPS x impact) as every other contact (every run before); "lap" = only a hard one's impact term
        #: (impact >= contact_severity.HARD_MPS) -- the lap a box contact voids is charged by the trainer per box and pass
        #: (`BoxLapPrice`). `box_on` / `box_hard`: box contact onsets / hard ones since the last decision (B_l,)
        self.box_mode = "impact"
        self.box_on = torch.zeros(Bl, device=device)
        self.box_hard = torch.zeros(Bl, device=device)
        self.begin(torch.arange(Bl, device=device))

    def set_lap_reward(self, mode: str, own_line: bool = False, t_ref_s: float = 7.5, ref_m: Optional[float] = None,
                       p: float = 4.0, cap: float = 2.0) -> None:
        """(11-30) the lap's worth (see `lap_mode`): t_ref_s [s] the reference lap of a track `ref_m` long (each track's is
        t_ref_s x its length / ref_m; None = every track t_ref_s)"""
        if mode not in ("count", "laptime"):
            raise ValueError(f"lap reward mode 'count' or 'laptime', not {mode!r}")
        if not (p > 0 and cap > 0 and t_ref_s > 0):
            raise ValueError("lap reward: p, cap and t_ref_s > 0")
        self.lap_mode, self.own_line = mode, bool(own_line)
        self.lap_p, self.lap_cap = float(p), float(cap)
        L = self.goal.lap.float()
        self.lap_tref = float(t_ref_s) * (L / float(ref_m) if ref_m else torch.ones_like(L))
        self.begin(torch.arange(int(self.lid.numel()), device=self.phi.device))

    def lap_stats_reset(self) -> Dict[str, float]:
        """the completed laps since the last call: the share without a box contact, the clean laps' median time, the mean
        worth of a completed lap"""
        n, c, w = (float(x) for x in self.lap_n)
        h = self.clean_hist.cpu()
        med = float("nan")
        if float(h.sum()) > 0:
            k = int(torch.searchsorted(torch.cumsum(h, 0), 0.5 * float(h.sum())))
            med = (k + 0.5) * LAP_BIN_S
        out = {"lap_clean_share": c / n if n > 0 else float("nan"), "lap_clean_time_med": med,
               "lap_value_mean": w / n if n > 0 else float("nan"), "laps_completed": n}
        self.lap_n.zero_(); self.clean_hist.zero_()
        return out

    def _line(self, d: torch.Tensor, L: torch.Tensor, d0: Optional[torch.Tensor] = None) -> torch.Tensor:
        """the distance left to the line the laps are counted from: the map's finish line, or (`own_line`) the place the car
        began -- the same field shifted by its start value, in (0, L]; a non-finite reading stays non-finite"""
        if not self.own_line:
            return d
        d0 = self.line_d0 if d0 is None else d0
        if d.dim() == 2:
            d0, L = d0[:, None], L[:, None]
        r = torch.remainder(d - d0, L)
        r = torch.where(r <= 0.0, L.expand_as(r) if torch.is_tensor(L) else torch.full_like(r, float(L)), r)
        return torch.where(torch.isfinite(d), r, d)

    def _d_car(self) -> torch.Tensor:
        st = self.env.sim.state[self.lid]
        return self.goal.remaining(st[:, :2], self.env.sim.tid[self.lid])

    def _phi_pts(self, pts: torch.Tensor, d_car: torch.Tensor) -> torch.Tensor:
        """-(mean distance left over the plan's points) / lap. A point in a wall reads the one before it (the car's for
        the first), so the potential stays a function of the plan. A point past the line reads a lap more than the
        car's side: the potential jumps once per point per lap, and the sum over a lap still telescopes."""
        tid = self.env.sim.tid[self.lid]
        L = self.goal.lap[tid]
        if self.phi_car:                                       # --commit-plan: the car's own progress
            return -d_car / L
        d = self._line(self.goal.remaining(pts, tid[:, None].expand(-1, pts.shape[1])), L)
        prev = d_car
        cols = []
        for k in range(d.shape[1]):
            cur = torch.where(torch.isfinite(d[:, k]), d[:, k], prev)
            cols.append(cur); prev = cur
        if self.phi_k is not None:                             # --plan-roll / --roll-grow: the point the decision commits
            return -cols[self.phi_k] / L
        return -torch.stack(cols, 1).mean(1) / L

    def begin(self, rows: torch.Tensor) -> None:
        """rows (indices into the learner rows) just (re)started: no plan yet, Phi from where the car stands"""
        if rows.numel() == 0:
            return
        d = self._d_car()[rows]
        L = self.goal.lap[self.env.sim.tid[self.lid][rows]]
        d = torch.where(torch.isfinite(d), d, L)
        if self.own_line:                                      # (11-30) this car's line is where it begins: a lap ahead
            self.line_d0[rows] = d
            d = L.clone()
        self.d_prev[rows] = d
        self.phi[rows] = -d / L
        self.lap_t[rows] = 0.0; self.dec_t[rows] = 0.0; self.debt[rows] = 0.0
        self.lap_dirty[rows] = False; self.prev_ok[rows] = False
        self.lap_first[rows] = not self.own_line
        self.first_frac[rows] = d / L
        self.cost[rows] = 0.0
        self.cost_kind[rows] = 0.0
        self.seen_t[rows] = 1e9
        self.ww_since[rows] = 1e9
        if self._st_buf is not None:
            self._st_buf[:, rows] = 0.0; self._st_sum[rows] = 0.0; self._st_n[rows] = 0
            self._st_d[rows] = d

    def control_step(self, seen_car: Optional[torch.Tensor] = None, restarted: Optional[torch.Tensor] = None) -> None:
        """after an `env.step`: charge the contacts it began; `seen_car` (B_l,) bool = a beam hit a car this step;
        `restarted` (B_l,) bool = the row reset in this step (the stall window starts again)"""
        env = self.env
        dt = float(env.sim.control_dt)
        if self.stall_s > 0:
            self._stall(dt, restarted)
        self.seen_t = self.seen_t + dt
        self.ww_since = self.ww_since + dt
        if self.lap_mode == "laptime":
            self.lap_t = self.lap_t + dt; self.dec_t = self.dec_t + dt
        if seen_car is not None:
            self.seen_t = torch.where(seen_car, torch.zeros_like(self.seen_t), self.seen_t)
        r = env.last_result
        if r is None or r.contact_onsets is None:
            return
        on = r.contact_onsets[self.lid].float()                # (B_l, 3) wall, prop, car
        if self.lap_mode == "laptime":                         # any box contact, light or hard, voids this lap
            self.lap_dirty = self.lap_dirty | (on[:, 1] > 0)
        imp = r.contact_impacts[self.lid].float().clamp_min(0.0)
        charge = on.clone()
        charge[:, 2] = charge[:, 2] * (self.seen_t <= SEEN_S).float()
        if (self.car_fault_only or self.ww_on) and bool(on[:, 2].any()):
            fault = self.at_fault()
            if self.car_fault_only:
                charge[:, 2] = charge[:, 2] * fault.float()
            if self.ww_on:                                     # pushed by a car: no wrong-way cost for WW_WAIVE_S
                self.ww_since = torch.where((on[:, 2] > 0) & ~fault, torch.zeros_like(self.ww_since), self.ww_since)
        if self.box_mode == "lap":
            # (2026-12-01) a box contact's lap is the trainer's (`BoxLapPrice`); here only a hard one's impact term
            from ..contact_severity import HARD_MPS
            hard_b = on[:, 1] * (imp[:, 1] >= HARD_MPS).float()
            self.box_on = self.box_on + on[:, 1]
            self.box_hard = self.box_hard + hard_b
            charge[:, 1] = hard_b
        ck = self.contact_scale * ((CONTACT_S + CONTACT_S_PER_MPS * imp) * charge) / T_REF
        if self.cond is not None:                              # (11-26) --contact-cond: the episode's c
            ck = ck * self.cond[:, None]
        self.cost = self.cost + ck.sum(1)
        self.cost_kind[:, :3] += ck
        self.car_charged = self.car_charged + charge[:, 2]
        self.n_contacts = self.n_contacts + on

    def at_fault(self) -> torch.Tensor:
        """(B_l,) bool: this car would be responsible for a car contact now, by the env's rule (`car_contact_charge`: the
        nearest other car along the lane is ahead, or less than a car length behind)"""
        env = self.env
        if env.sim.other_idx is None:
            return torch.zeros(self.lid.shape[0], dtype=torch.bool, device=self.phi.device)
        s = getattr(env.last_result, "s", None)
        s = env.sim.s if s is None else s
        one = torch.ones(env.B, device=self.phi.device)
        return env.car_contact_charge(s, env.sim.tid, one)[self.lid] > 0

    def _stall(self, dt: float, restarted: Optional[torch.Tensor]) -> None:
        """the stall price of one control step (see `__init__`)"""
        d = self._d_car()
        L = self.goal.lap[self.env.sim.tid[self.lid]]
        if self._st_buf is None:
            W = max(1, int(round(self.stall_window_s / dt)))
            self._st_buf = torch.zeros(W, d.shape[0], device=d.device)
            self._st_sum = torch.zeros(d.shape[0], device=d.device)
            self._st_n = torch.zeros(d.shape[0], dtype=torch.long, device=d.device)
            self._st_ptr = 0
            self._st_d = torch.where(torch.isfinite(d), d, L)
        d = torch.where(torch.isfinite(d), d, self._st_d)          # inside a wall for a moment: hold the last reading
        step = self._st_d - d                                       # [m] forward this control step
        step = step + L * ((step < -0.5 * L).float() - (step > 0.5 * L).float())   # across the finish line
        fresh = step.abs() > 1.0                                    # a reset: no car covers 1 m in a control step
        if restarted is not None:
            fresh = fresh | restarted
        step = torch.where(fresh, torch.zeros_like(step), step)
        W = self._st_buf.shape[0]
        self._st_sum = self._st_sum + step - self._st_buf[self._st_ptr]
        self._st_buf[self._st_ptr] = step
        self._st_ptr = (self._st_ptr + 1) % W
        self._st_n = (self._st_n + 1).clamp(max=W)
        if bool(fresh.any()):
            self._st_buf[:, fresh] = 0.0
            self._st_sum = torch.where(fresh, torch.zeros_like(self._st_sum), self._st_sum)
            self._st_n = torch.where(fresh, torch.zeros_like(self._st_n), self._st_n)
        rate = self._st_sum / (self._st_n.clamp(min=1).float() * dt)
        short = ((self.stall_vmin - rate) / max(self.stall_vmin, 1e-6)).clamp(0.0, 1.0) * (self._st_n > 0).float()
        self.cost = self.cost + self.stall_s * dt * short / T_REF
        self.cost_kind[:, 3] += self.stall_s * dt * short / T_REF
        self.stall_time = self.stall_time + dt * short
        self._st_d = d

    def plan_cost(self, x: torch.Tensor, y: torch.Tensor, psi: torch.Tensor, v: torch.Tensor) -> Dict[str, torch.Tensor]:
        """A plan just drawn, its poses in the world (B_l, n) each and speeds (B_l, n): the first pose whose footprint
        is in a wall or a box, and its price [laps] (0 for a clear plan). The pose now (index 0) is the car, not the plan."""
        tid = self.env.sim.tid[self.lid]
        c, s = torch.cos(psi)[..., None], torch.sin(psi)[..., None]
        place = lambda P: torch.stack([x[..., None] + P[:, 0] * c - P[:, 1] * s, y[..., None] + P[:, 0] * s + P[:, 1] * c], -1)
        if self.plan_hit_wall_n == 0 or (self.plan_known is not None and not self.plan_known_walls):   # walls not looked at
            hit = torch.zeros(x.shape, dtype=torch.bool, device=x.device)
        else:
            pts = place(self.corners)                                                 # (B_l, n, 4, 2)
            tt = tid[:, None, None].expand(pts.shape[:-1])
            hit = (self.env.sim.track.sample_edt(pts, tt) <= 0.0).any(-1)              # (B_l, n)
            if self.plan_hit_wall_n is not None:                                      # walls: only the plan's first poses
                hit[:, self.plan_hit_wall_n + 1:] = False
        proc = getattr(self.env, "procedural", None)
        if proc is not None:
            ol = place(self.outline)                                                  # (B_l, n, k, 2): the whole outline
            eid = self.env.sim.eid[self.lid][:, None, None].expand(ol.shape[:-1]).reshape(-1)
            km = (self.plan_known[:, None, None, :].expand(*ol.shape[:-1], self.plan_known.shape[1]).reshape(-1, self.plan_known.shape[1])
                  if self.plan_known is not None else None)
            cl = proc.clearance(ol.reshape(-1, 2), eid, slot_mask=km).reshape(ol.shape[:-1])
            hit = hit | (cl <= 0.0).any(-1)
        hit[:, 0] = False
        if self.plan_hit_n is not None:                                               # only the plan's first poses
            hit[:, self.plan_hit_n + 1:] = False
        any_ = hit.any(1)
        first = torch.where(any_, hit.float().argmax(1), torch.zeros_like(any_, dtype=torch.long))
        v_hit = v.gather(1, first[:, None])[:, 0].abs()
        price = torch.where(any_, self.contact_scale * self.plan_hit_share * (CONTACT_S + CONTACT_S_PER_MPS * v_hit) / T_REF,
                            torch.zeros_like(v_hit))
        if self.cond is not None:                              # (11-26) --contact-cond: the episode's c
            price = price * self.cond
        return {"hit": any_, "first": first, "price": price}

    def _lap_value(self, lap: torch.Tensor, d: torch.Tensor, adv: torch.Tensor, L: torch.Tensor,
                   tid: torch.Tensor) -> torch.Tensor:
        """(11-30, `lap_mode` "laptime") the worth of this decision's line crossings, and the lap bookkeeping. `lap` (B_l,)
        +1 / -1 / 0 the crossing, `d` the distance left to the line now, `adv` [m] along the track this decision.
        - forwards, completing a lap: (t_ref / T)^p capped at `lap_cap`, T = the lap's time with the part of this decision
          already past the line taken off (its overshoot at this decision's mean speed); 0 if the lap touched a box. The
          first lap of a fixed line (from where the car began): its share of a lap x 1, 0 with a box contact.
        - backwards: the last lap credited is taken back (minus its worth; its time and box contact go on into the lap
          being driven, so crossing forwards again pays that whole lap once); with nothing to take back the crossing is
          owed, and the next forward crossing pays nothing and does not end the lap.
        Rows reset this decision come with `lap` 0 (`begin` starts them again)."""
        fwd, back = lap > 0, lap < 0
        # (no host syncs here: every row computed, the masks applied with where)
        over = (L - d).clamp_min(0.0)                          # [m] past the line at the decision's end
        spd = (adv / self.dec_t.clamp_min(1e-6)).clamp_min(1e-3)
        t_past = torch.where(fwd, torch.minimum(over / spd, self.dec_t), torch.zeros_like(self.lap_t))
        T = (self.lap_t - t_past).clamp_min(1e-3)
        f = ((self.lap_tref[tid] / T) ** self.lap_p).clamp(max=self.lap_cap)
        f = torch.where(self.lap_first, self.first_frac, f)
        f = torch.where(self.lap_dirty, torch.zeros_like(f), f)
        owed = self.debt > 0
        new = fwd & ~owed
        undo = back & self.prev_ok
        val = torch.where(new, f, torch.where(undo, -self.prev_val, torch.zeros_like(f)))
        # the log: completed laps, clean ones, the worth, and the clean whole laps' times (a 0.05 s histogram)
        newf = new.float()
        self.lap_n += torch.stack([newf.sum(), (newf * (~self.lap_dirty).float()).sum(), (newf * f).sum()])
        ok_t = (new & ~self.lap_dirty & ~self.lap_first).float()
        self.clean_hist.index_add_(0, (T / LAP_BIN_S).long().clamp(0, self.clean_hist.numel() - 1), ok_t)
        # bookkeeping: a completed lap is remembered (to be taken back) and the next starts with the overshoot's time
        self.prev_val = torch.where(new, f, self.prev_val)
        self.prev_t = torch.where(new, T, self.prev_t)
        self.prev_dirty = torch.where(new, self.lap_dirty, self.prev_dirty)
        self.prev_first = torch.where(new, self.lap_first, self.prev_first)
        lap_t = torch.where(new, t_past, self.lap_t)
        dirty = torch.where(new, torch.zeros_like(self.lap_dirty), self.lap_dirty)
        first = torch.where(new, torch.zeros_like(self.lap_first), self.lap_first)
        # a lap taken back: its time and contact go on into this one
        lap_t = torch.where(undo, self.prev_t + lap_t, lap_t)
        dirty = torch.where(undo, self.prev_dirty | dirty, dirty)
        first = torch.where(undo, self.prev_first, first)
        self.lap_t, self.lap_dirty, self.lap_first = lap_t, dirty, first
        self.prev_ok = torch.where(new, torch.ones_like(self.prev_ok), torch.where(undo, torch.zeros_like(self.prev_ok), self.prev_ok))
        self.debt = self.debt + (back & ~undo).float() - (fwd & owed).float()
        return val

    def decision(self, pts: torch.Tensor, plan_price: Optional[torch.Tensor] = None,
                 restarted: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """The reward of the decision just driven. `pts` (B_l, 10, 2): the plan driven, its points in the world (it is
        the state's plan now). `plan_price` (B_l,) [laps] from `plan_cost` when it was drawn. `restarted` (B_l,) bool:
        rows reset during it -- no shaping across an episode boundary (their Phi starts again from where they stand),
        their costs still charged."""
        tid = self.env.sim.tid[self.lid]
        L = self.goal.lap[tid]
        d = self._line(self._d_car(), L)                       # (11-30) to this car's own line with `own_line`
        d = torch.where(torch.isfinite(d), d, self.d_prev)      # inside a wall for a moment: hold the last reading
        jump = d - self.d_prev
        lap = (jump > 0.5 * L).float() - (jump < -0.5 * L).float()   # the car crossed the line forwards / backwards
        phi = self._phi_pts(pts, d)
        shaping = self.shaping_w * (self.gamma * phi - self.phi)
        if restarted is not None:
            shaping = torch.where(restarted, torch.zeros_like(shaping), shaping)
            lap = torch.where(restarted, torch.zeros_like(lap), lap)
        pp = plan_price if plan_price is not None else torch.zeros_like(lap)
        # (11-18) [m] along the track this decision (the walls-only distance left, its drop; a line crossing adds a lap):
        # the trainer's stuck rule reads it
        adv = self.d_prev - d + lap * L
        if restarted is not None:
            adv = torch.where(restarted, torch.zeros_like(adv), adv)
        ww = None
        if self.ww_on:                                         # (11-25) --wrong-way-cost: facing backwards and driving
            st = self.env.sim.state[self.lid]
            dirn, known = self.goal.downhill(st[:, :2].float(), tid)
            yaw = st[:, IYAW].float()
            cos_h = torch.cos(yaw) * dirn[:, 0] + torch.sin(yaw) * dirn[:, 1]
            ok = self.ww_since >= WW_WAIVE_S
            if restarted is not None:
                ok = ok & ~restarted
            ww = wrong_way_cost(-adv, cos_h, known, st[:, IVX].float(), self.ww_k, ok)
        wc = ww["cost"] if ww is not None else torch.zeros_like(adv)
        val = lap
        if self.lap_mode == "laptime":
            val = self._lap_value(lap, d, adv, L, tid)
            # (11-30, p1r1 stood still) the potential jumps by -1 / +1 where the line is crossed forwards / backwards; the +1 a
            # lap used to cancel it (exactly, at shaping weight 1). With the lap's worth by its time that cancellation is gone --
            # a slow lap's worth ~0 made every forward crossing cost ~-1 and backing over the line pay ~+1 (each car begins on
            # its own line) -- so the shaping carries its own: the crossing x its weight, part of the shaping (0 once faded)
            shaping = shaping + self.shaping_w * lap
        out = {"lap": lap, "lap_value": val, "shaping": shaping, "contact": -self.cost, "plan_hit": -pp,
               "reward": val + shaping - self.cost - pp - wc, "progress": adv, "wrong_way": -wc}
        if ww is not None:                                     # charged at full K (whatever K is this update)
            out["ww_hit"] = ((ww["metres"] > 0) | ww["head"]).float()
            out["ww_m"] = ww["metres"]
        self.phi, self.d_prev = phi, d
        if self.lap_mode == "laptime":
            self.dec_t = torch.zeros_like(self.dec_t)
        self.cost = torch.zeros_like(self.cost)
        out["contact_kind"] = -self.cost_kind                  # (B_l, 4) wall, box, car, stall [laps]; sums to "contact"
        self.cost_kind = torch.zeros_like(self.cost_kind)
        out["car_charged"] = self.car_charged
        self.car_charged = torch.zeros_like(self.car_charged)
        if self.box_mode == "lap":                             # (2026-12-01) the box contacts the trainer prices per pass
            out["box_on"], out["box_hard"] = self.box_on, self.box_hard
            self.box_on, self.box_hard = torch.zeros_like(self.box_on), torch.zeros_like(self.box_hard)
        if restarted is not None and bool(restarted.any()):
            self.begin(torch.nonzero(restarted)[:, 0])
        return out


class LapKnown:
    """(12-01, plan_rl --plan-hit-lap; set by the person in charge) the boxes each learner row knows by a lap of its own
    driving -- no input, no side task, no label: a box is known once this car has driven forward along the track at least
    the course's lap (`GoalField.lap`, the field the reward's progress is measured on) since the box was placed, or since
    the episode began for a box there from its start. Backward driving is taken off: the count is the running maximum of the
    signed progress (`PlanReward.decision`'s "progress") since the placement, so driving back and forth over a stretch counts
    it once, and backing up never makes a known box unknown. A restart -- a new episode, one begun from a stored scene
    included (the memory starts again there too) -- begins every count at 0. Only a slot holding a box now can be known (a
    removed box is a dead slot, `p_sid` -1); walls and the other cars never are.
    With `PlanReward.plan_known` set to `known_now`'s mask (walls off) the plan-hit price charges a plan drawn through a known
    box at the decision that drew it, whether that box is in view or not: nothing in a session's first lap, from the second
    on the course's boxes are knowable -- the memory can hold them -- and a plan still drawn through one pays.
    Use: `known_now(sid, lap)` before a decision's plan is drawn, `driven(progress, restarted)` after the decision."""

    def __init__(self, Bl: int, C: int, device):
        self.cum = torch.zeros(Bl, device=device)                 # [m] signed progress since the row's episode began
        self.p0 = torch.zeros(Bl, C, device=device)               # ... where each slot's box was placed
        self.hi = torch.zeros(Bl, C, device=device)               # ... its running maximum since then
        self.sid = torch.full((Bl, C), -1, dtype=torch.long, device=device)   # each slot's box at the last look (-1: none)
        self.known = torch.zeros(Bl, C, dtype=torch.bool, device=device)

    def known_now(self, sid: torch.Tensor, lap: torch.Tensor) -> torch.Tensor:
        """(B_l, C) bool: the slots whose box each row knows now. `sid` (B_l, C) the layout's slot ids (`p_sid`, -1 = no box),
        `lap` (B_l,) [m] each row's lap. A slot holding a box it did not hold at the last look (one placed, or another
        one) starts its count where the car is"""
        live = sid >= 0
        new = live & (sid != self.sid)
        c = self.cum[:, None].expand_as(self.p0)
        self.p0 = torch.where(new, c, self.p0)
        self.hi = torch.where(new, c, self.hi)
        self.sid = torch.where(live, sid, torch.full_like(sid, -1))
        self.known = live & (self.hi - self.p0 >= lap[:, None])
        return self.known

    def driven(self, progress: torch.Tensor, restarted: torch.Tensor) -> None:
        """after a decision: `progress` (B_l,) [m] along the track (`PlanReward.decision`'s: 0 for a row restarted in it),
        `restarted` (B_l,) bool: rows that began a new episode in it -- every count of theirs starts again"""
        self.cum = torch.where(restarted, torch.zeros_like(self.cum), self.cum + progress)
        self.hi = torch.maximum(self.hi, self.cum[:, None])
        r = restarted[:, None]
        self.sid = torch.where(r, torch.full_like(self.sid, -1), self.sid)
        self.p0 = torch.where(r, torch.zeros_like(self.p0), self.p0)
        self.hi = torch.where(r, torch.zeros_like(self.hi), self.hi)
        self.known = self.known & ~r


class BoxLapPrice:
    """(2026-12-01, recipe p3_a "contact"; IFAC 2026 rules: any box contact, however light, voids the lap) each box contact
    costs a lap of the car's own course in the reward's units (`lap` (B_l,) = L / ref_m, the trainer's `Driver.lap_scale`):
    at most once per box and pass -- a pass = the encounter `BoxHistory` uses (the car's centre within `near_m` of the box's
    centre); repeated onsets with the same box inside one pass are not charged again, the next lap's pass is. A hard contact
    (an onset at >= contact_severity.HARD_MPS, `PlanReward.box_hard`) adds one more lap, again once per box and pass (its
    impact term is `PlanReward`'s, per onset). A contact goes to the nearest live box within `near_m` at the decision's end
    (as `BoxHistory`); one with no box there (rare: a box taken away in that decision) is charged as a pass of its own.
    A box slot whose along-track reading is not finite for a moment (the car or the box inside the field's wall margin:
    `live` False while the box is `present`) keeps the slot's last finite reading (12-01 review: one such decision ended
    every pass and the next contact was charged again). Left as they are (12-01 review, noted in recipe p3_a): a second box
    touched in the same pass while the car's centre is still nearest the first is not charged; two different boxes in one
    lap are two laps (the rules void that lap once).
    Use: `step(...)` once per decision, after it is driven."""

    def __init__(self, Bl: int, C: int, device, near_m: float = 2.0):
        self.near = float(near_m)
        self.in_pass = torch.zeros(Bl, C, dtype=torch.bool, device=device)
        self.on_done = torch.zeros(Bl, C, dtype=torch.bool, device=device)      # this pass's contact lap charged
        self.hard_done = torch.zeros(Bl, C, dtype=torch.bool, device=device)    # ... its hard lap
        self.n_free = torch.zeros((), device=device)                            # contacts with no box within reach (log)
        self.live_prev = torch.zeros(Bl, C, dtype=torch.bool, device=device)    # each slot's last finite reading (12-01 review)

    @torch.no_grad()
    def step(self, car_xy: torch.Tensor, pos: torch.Tensor, live: torch.Tensor, n_on: torch.Tensor, n_hard: torch.Tensor,
             restarted: torch.Tensor, present: Optional[torch.Tensor] = None):
        """`car_xy` (B_l, 2), `pos` (B_l, C, 2) the box centres, `live` (B_l, C), `n_on` / `n_hard` (B_l,) box contact onsets /
        hard ones in this decision, `restarted` (B_l,) a new episode began in it, `present` (B_l, C) the slots holding a box
        (`live` = present and the along-track reading finite; None = `live`) -> (contact laps (B_l,) 0/1, hard laps (B_l,) 0/1)
        to charge, each x the row's lap"""
        if present is None:
            present = live
        live = live | (present & ~live & self.live_prev)                        # not finite now: the last finite reading
        self.live_prev = live & ~restarted[:, None]
        d = (pos - car_xy[:, None, :]).norm(dim=-1)
        near = live & (d < self.near)
        ended = self.in_pass & ~near
        self.on_done &= ~ended
        self.hard_done &= ~ended
        dn = torch.where(near, d, torch.full_like(d, float("inf")))
        nb = dn.argmin(1)
        has = torch.isfinite(dn.min(1).values)
        on, hard = n_on > 0, n_hard > 0
        done_on = self.on_done.gather(1, nb[:, None])[:, 0]
        done_hard = self.hard_done.gather(1, nb[:, None])[:, 0]
        lap_on = on & (~has | ~done_on)
        lap_hard = hard & (~has | ~done_hard)
        hit = torch.zeros_like(self.on_done).scatter_(1, nb[:, None], has[:, None])
        self.on_done |= hit & on[:, None]
        self.hard_done |= hit & hard[:, None]
        self.n_free += (on & ~has).float().sum()
        self.in_pass = near
        gone = ~present                                                         # a box taken away: its slot forgets
        r = restarted[:, None] | gone                                           # a new episode: the row forgets
        self.in_pass &= ~r
        self.on_done &= ~r
        self.hard_done &= ~r
        return lap_on.float(), lap_hard.float()


class StopLap:
    """(2026-12-01, recipe p3_a "contact"; IFAC 2026 rules: a contact that stops the car voids the lap) a stop after a contact
    costs a lap of the car's own course (the trainer multiplies by L / ref_m), once per stop. A stop = the re-encounter
    recipe's wedged state: |v| < `v_max` for `still_s` with a contact (wall, box or car) begun within `contact_within_s`
    before the stop began -- charged at the decision the standing reaches `still_s`. Use: `step(...)` once per decision,
    after it is driven."""

    def __init__(self, Bl: int, device, v_max: float = 0.3, still_s: float = 1.0, contact_within_s: float = 3.0,
                 dt: float = 0.1):
        self.v_max = float(v_max)
        self.st_n = int(round(float(still_s) / dt))
        self.cn_n = int(round(float(contact_within_s) / dt))
        self.still = torch.zeros(Bl, dtype=torch.long, device=device)
        self.since_con = torch.full((Bl,), 10 ** 6, dtype=torch.long, device=device)

    @torch.no_grad()
    def step(self, speed: torch.Tensor, contact: torch.Tensor, restarted: torch.Tensor) -> torch.Tensor:
        """`speed` (B_l,) |v| at the decision's end, `contact` (B_l,) bool a contact began in it, `restarted` (B_l,) -> (B_l,)
        0/1 the stop laps to charge now (the same rule and order as the trainer's wedged-scene test)"""
        self.since_con = torch.where(contact, torch.zeros_like(self.since_con), self.since_con + 1)
        self.still = torch.where(speed < self.v_max, self.still + 1, torch.zeros_like(self.still))
        out = (self.still == self.st_n) & (self.since_con <= self.cn_n + self.st_n) & ~restarted
        self.still = torch.where(restarted, torch.zeros_like(self.still), self.still)
        self.since_con = torch.where(restarted, torch.full_like(self.since_con, 10 ** 6), self.since_con)
        return out.float()
