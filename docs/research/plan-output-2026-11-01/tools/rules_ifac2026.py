"""IFAC 2026 RoboRacer Grand Prix qualifying, refereed decision by decision (official rules page, 2026-08-20 version).
Shared by the exam (exam_record.py, count "rules_ifac2026": it drives the stages and puts the boxes down / picks them up) and
the scorer (docs/pm/rules-exam-2026-11-30/rules_score.py: it replays a record through the same referee -- the same numbers,
and for a rules record the same stage changes as the exam made, checked).

The rule text (what it says):
  Q1  empty track, 3 laps without a collision, within 4 min. A team that fails is ranked by its collision-free laps.
  Q2  the referee puts down 2 boxes (places not announced), 3 laps without a collision, within 4 min. "Even the lightest
      touch of a box sends the lap count back to the start." Boxes smaller than 0.5 m x 0.5 m, at least 1 m apart, a
      passage of at least 0.5 m left after they are down.
  Q3  empty track, 1 min of free driving, the fastest lap of it.
  Between stages one buffer lap (the boxes are put down / picked up), not skippable.
  Walls: a car that touches a wall and drives on by itself = a light contact, the lap stands; a car stopped at a wall = that
      lap does not count. Stopped for more than 5 s = the full-autonomy condition failed (a human touching the car too).
  Ranking: (1) full autonomy met, (2) stages passed, (3) the record of the last stage passed (after Q3: the fastest lap).
What the text leaves open, decided here (해석, named in every table):
  - the 3 laps are CONSECUTIVE valid laps (a box contact sends the count back to 0; a lap that does not count -- stopped at a
    wall, a restart -- also breaks the run)
  - "stopped" = the car stays within STOP_R of where the stretch began; "more than 5 s" = for LONG_STOP_S + one decision
  - "stopped at a wall" = stopped for WALL_STOP_S or more while in wall contact, or with a wall contact begun within
    WALL_RECENT_S before the stop began (a bounce that drives on is not a stop)
  - a stage's clock starts when the car crosses the start line; a lap counts when it ends by the time limit
  - Q3 counts the laps that start and end inside its minute; Q3 passed = at least one counted lap
  - a box contact anywhere in a lap (or the decision the lap ends in) voids that lap (contacts are known per 0.1 s decision)
  - "1 m apart" = between the boxes' footprints (edge to edge); "passage" = the widest free stretch beside a box across
    the track, at its narrowest along the box (both checked when the layouts are drawn, exam_record.py)
Event times are a decision's end (0.1 s); lap ends are interpolated inside the decision from the along-track progress
(audit C's comp_metrics.laps_from_progress, the same definition as the 120 s exam's laps)."""
import math

import numpy as np

RULES = "IFAC 2026 RoboRacer Grand Prix qualifying, rules page 2026-08-20"
N_LAPS = 3
STAGE_S = 240.0          # [s] Q1 / Q2 time limit
Q3_S = 60.0              # [s] Q3's free driving
STOP_R = 0.30            # [m] (해석) stopped = stays within this of where the stretch began
LONG_STOP_S = 5.0        # [s] stopped for MORE than this = the full-autonomy condition failed
WALL_STOP_S = 1.0        # [s] (해석) stopped at least this long ...
WALL_RECENT_S = 1.0      # [s] (해석) ... with a wall contact begun this long before the stop began, or touching a wall
PLACE_BEHIND_M = 1.0     # [m] a buffer lap's box goes down / comes up once the car has passed its spot by this ...
PLACE_CLEAR_M = 1.0      # [m] ... and the car's centre is this far from the box's centre
BOX_MAX_SIDE = 0.5       # [m] the rule's box size (smaller than)
BOX_GAP_MIN = 1.0        # [m] between boxes
PASSAGE_MIN = 0.5        # [m] left beside a box
HELD_WALL = 1            # sim.CONTACT_KINDS: the held contact's kind code of a wall

PRE, Q1, BUF1, Q2, BUF2, Q3, DONE = range(7)
STAGE_NAMES = ("pre", "Q1", "buffer1", "Q2", "buffer2", "Q3", "done")


class Referee:
    """B sessions, one decision of dt s at a time (`step`). schedule
      "rules": pre (spawn -> the first start-line crossing) -> Q1 -> buffer -> Q2 -> buffer -> Q3 -> done; a failed Q1 / Q2
               ends the session (no stage can be skipped). `box_s` (B, C) [m] each Q2 box's place along the lap from the
               start line (the walls-only field: L - distance left; NaN = no box), `box_xy` (B, C, 2) its centre.
      "fixed": the 120 s exam (boxes from the start, all picked up at `rm_t`): the laps ending by rm_t are refereed as Q2
               (counting from the first line crossing), the laps starting at rm_t or later as Q3 (until the record ends).
    `L` the lap [m] (the walls-only field's, the record's lapL), `xy0` / `rem0` (B, 2) / (B,) the first snap."""

    def __init__(self, B, L, dt, xy0, rem0, schedule="rules", rm_t=60.0, box_s=None, box_xy=None,
                 stage_s=STAGE_S, q3_s=Q3_S):
        assert schedule in ("rules", "fixed"), schedule
        self.B, self.L, self.dt, self.schedule = int(B), float(L), float(dt), schedule
        self.rm_t, self.stage_s, self.q3_s = float(rm_t), float(stage_s), float(q3_s)
        B = self.B
        if schedule == "rules":
            self.box_s = np.asarray(box_s, np.float64)
            self.box_xy = np.asarray(box_xy, np.float64)
            assert self.box_s.shape[0] == B and self.box_xy.shape[:2] == self.box_s.shape
            self.has_box = np.isfinite(self.box_s)
            self.placed = np.zeros_like(self.has_box)
            self.removed = np.zeros_like(self.has_box)
            self.P_buf = np.full((B, 2), np.nan)              # the progress at each buffer lap's start line
        self.k = 0
        self.r_last = np.asarray(rem0, np.float32).astype(np.float64).copy()
        self.P = np.zeros(B)                                  # along-track progress since the first snap [m]
        self.P0 = np.full(B, np.nan)                          # the progress at the first start-line crossing
        self.n_mark = np.zeros(B, int)                        # laps completed since then
        self.t_mark = [[] for _ in range(B)]                  # [s] each lap mark's time
        self.cnt_prev = np.zeros((B, 6), np.float64)
        self.rs_prev = np.zeros(B, bool)
        self.W_long = int(round(LONG_STOP_S / dt)) + 1        # decisions: > 5 s at 0.1 s
        self.W_wall = int(round(WALL_STOP_S / dt))
        self.K_recent = int(round((WALL_STOP_S + WALL_RECENT_S) / dt))
        self.hist = [np.asarray(xy0, np.float32).astype(np.float64).copy()]   # the last W_long + 1 snaps
        self.last_wall_on = np.full(B, -10 ** 9)              # decision of the last wall contact onset
        self.last_wall_bad = np.full(B, -10 ** 9)             # decision of the last lap-voiding event (wall stop, restart)
        self.last_box_bad = np.full(B, -10 ** 9)              # decision of the last box contact onset
        self.ws_on = np.zeros(B, bool); self.ls_on = np.zeros(B, bool)
        self.ls_until = np.full(B, -1e9)                      # [s] the last decision end a long stop held
        self.stage = np.full(B, PRE, np.int8)
        self.t0 = np.zeros(B)                                 # [s] the current stage's start
        self.streak = np.zeros(B, int)
        self.q3_end = np.full(B, np.inf)
        # results
        self.long_stops = [[] for _ in range(B)]              # [s] each stop's start (> 5 s)
        self.wall_stops = [[] for _ in range(B)]              # [s] each detection (the stop began WALL_STOP_S before)
        self.restarts = np.zeros(B, int)
        self.auto_fail_t = np.full(B, np.nan)
        self.laps = [[] for _ in range(B)]                    # (stage, start, end, valid, box_void, wall_void)
        self.pass_t = np.full((B, 6), np.nan)                 # [s] since the stage's start, per stage index (Q1, Q2)
        self.pass_abs = np.full((B, 6), np.nan)               # [s] since the session's start
        self.stage_start = np.full((B, 7), np.nan)            # [s] each stage's start
        self.valid_laps = np.zeros((B, 6), int)
        self.best_streak = np.zeros((B, 6), int)
        self.resets_box = np.zeros((B, 6), int)               # a run of >= 1 valid lap broken by a box contact
        self.cnt_stage = np.zeros((B, 7, 6))                  # new contacts per stage: onsets wall/box/car, hard wall/box/car
        self.failed = np.zeros(B, int)                        # the stage index a session failed in (0 = none)

    # ------------------------------------------------------------------ one decision
    def step(self, xy, rem, lap, cnt, held_kind, rs):
        """Decision `self.k` is done. xy (B, 2) / rem (B,) the snap after it (a record's st[k + 1, :, :2], rem[k + 1]); lap
        (B,) its lap signal, cnt (B, 6) the cumulative contact counts after it, held_kind (B,) the held contact's kind after
        it, rs (B,) restarted in it (a record's lap[k], cnt[k], held[k, :, 0], rs[k]). Returns (place, remove) (B, C) bool:
        the boxes to put down / pick up before the next decision ("rules"; None, None otherwise)."""
        k, dt, L, B = self.k, self.dt, self.L, self.B
        xy = np.asarray(xy, np.float32).astype(np.float64)
        rem = np.asarray(rem, np.float32).astype(np.float64)
        lap = np.asarray(lap, np.float32).astype(np.float64)
        cnt = np.asarray(cnt, np.float32).astype(np.float64)
        held_kind = np.asarray(held_kind, np.float32)
        rs = np.asarray(rs, bool)
        t_end = (k + 1) * dt
        live = self.stage != DONE
        # --- progress (comp_metrics.progress: a NaN distance left holds the last one; differences wrapped to half a lap)
        ok = np.isfinite(rem)
        r_new = np.where(ok, rem, self.r_last)
        d = self.r_last - r_new
        d = np.where(np.isfinite(d), np.mod(d + 0.5 * L, L) - 0.5 * L, 0.0)
        P_prev = self.P.copy()
        self.P = self.P + d
        self.r_last = np.where(np.isfinite(r_new), r_new, self.r_last)
        # --- new contacts (comp_metrics.new_counts: a restarted row counts from 0 again, nothing in the restart decision)
        prev = np.where(self.rs_prev[:, None], 0.0, self.cnt_prev)
        dn = np.clip(cnt - prev, 0.0, None) * (~rs)[:, None]
        self.cnt_prev, self.rs_prev = cnt, rs
        st_now = self.stage.copy()
        if self.schedule == "fixed":
            st_now = np.where(t_end <= self.rm_t + 1e-9, np.where(self.stage == PRE, PRE, Q2), Q3).astype(np.int8)
        self.cnt_stage[np.arange(B), st_now] += dn
        self.last_wall_on = np.where(dn[:, 0] > 0, k, self.last_wall_on)
        self.last_box_bad = np.where(dn[:, 1] > 0, k, self.last_box_bad)
        # --- stops: within STOP_R of the stretch's first snap
        self.hist.append(xy)
        if len(self.hist) > self.W_long + 1:
            self.hist.pop(0)
        H = np.stack(self.hist)                               # (n, B, 2), the newest last
        def stopped(W):
            if H.shape[0] < W + 1:
                return np.zeros(B, bool)
            w = H[-(W + 1):]
            return (np.linalg.norm(w - w[0][None], axis=-1) < STOP_R).all(0)
        s_wall, s_long = stopped(self.W_wall), stopped(self.W_long)
        wall_now = (held_kind == HELD_WALL) | (k - self.last_wall_on <= self.K_recent)
        ws = s_wall & wall_now
        ev_ws = ws & ~self.ws_on
        self.ws_on = np.where(s_wall, self.ws_on | ws, False)
        # a long stop's start: the window's first snap; a window that starts inside the last stop is the same stop (a car
        # rocking in place flickers in and out of the window test)
        ev_ls = s_long & ~self.ls_on & (t_end - self.W_long * dt > self.ls_until + 1e-9)
        self.ls_on = s_long
        self.ls_until = np.where(s_long, t_end, self.ls_until)
        for b in np.nonzero(ev_ws & live)[0]:
            self.wall_stops[b].append(t_end)
        for b in np.nonzero(ev_ls & live)[0]:
            self.long_stops[b].append(t_end - self.W_long * dt)
        self.last_wall_bad = np.where(ev_ws | rs, k, self.last_wall_bad)
        self.restarts += (rs & live)
        fail_now = (ev_ls | rs) & live & np.isnan(self.auto_fail_t)
        self.auto_fail_t = np.where(fail_now, np.where(rs, t_end, t_end - self.W_long * dt), self.auto_fail_t)
        # --- lap marks (comp_metrics.laps_from_progress: P0 = the progress after the first decision with a lap signal)
        for b in range(B):
            if np.isnan(self.P0[b]):
                if lap[b] > 0:
                    self.P0[b] = self.P[b]
                    self.t_mark[b].append(t_end)
                    self._enter(b, Q1 if self.schedule == "rules" else Q2, t_end)
                continue
            while True:
                m = self.P0[b] + (self.n_mark[b] + 1) * L
                if not (self.P[b] >= m and P_prev[b] < m):
                    break
                f = (m - P_prev[b]) / max(self.P[b] - P_prev[b], 1e-9)
                te = (k + f) * dt
                self.n_mark[b] += 1
                ts = self.t_mark[b][-1]
                self.t_mark[b].append(te)
                self._lap_done(b, ts, te, m)
        # --- time limits
        if self.schedule == "rules":
            for b in range(B):
                s = self.stage[b]
                if s in (PRE, Q1, Q2) and t_end - self.t0[b] > self.stage_s:
                    self.failed[b] = Q1 if s in (PRE, Q1) else Q2
                    self._enter(b, DONE, t_end)
                elif s == Q3 and t_end >= self.q3_end[b]:
                    self._enter(b, DONE, t_end)
        self.k += 1
        if self.schedule != "rules":
            return None, None
        # --- the buffer laps' boxes: down / up once the car has passed the spot (and is clear of it)
        far = np.linalg.norm(self.box_xy - xy[:, None, :], axis=-1) >= PLACE_CLEAR_M
        past1 = (self.P - self.P_buf[:, 0])[:, None] >= self.box_s + PLACE_BEHIND_M
        past2 = (self.P - self.P_buf[:, 1])[:, None] >= self.box_s + PLACE_BEHIND_M
        place = self.has_box & ~self.placed & np.isfinite(self.P_buf[:, :1]) & past1 & far
        remove = self.has_box & self.placed & ~self.removed & np.isfinite(self.P_buf[:, 1:2]) & past2 & far
        self.placed |= place
        self.removed |= remove
        return place, remove

    def _enter(self, b, s, t):
        self.stage[b] = s
        self.t0[b] = t
        self.stage_start[b, s] = t
        self.streak[b] = 0
        if s == Q3:
            self.q3_end[b] = t + self.q3_s

    def _lap_done(self, b, ts, te, mark_level):
        """lap [ts, te] of session b ended in this decision"""
        dt = self.dt
        k_first = int(math.floor(ts / dt + 1e-9))             # the first decision the lap overlaps
        wall_void = self.last_wall_bad[b] >= k_first
        box_void = self.last_box_bad[b] >= k_first
        s = self.stage[b]
        if self.schedule == "fixed":
            if te <= self.rm_t + 1e-9:
                s = Q2
            elif ts >= self.rm_t - 1e-9:
                s = Q3
            else:
                s = BUF2                                      # the lap the boxes went in: neither
        boxes = s == Q2
        valid = not (wall_void or (boxes and box_void))
        self.laps[b].append((int(s), ts, te, bool(valid), bool(box_void), bool(wall_void)))
        if s in (Q1, Q2):
            if valid:
                self.streak[b] += 1
                self.valid_laps[b, s] += 1
            else:
                if boxes and box_void and self.streak[b] > 0:
                    self.resets_box[b, s] += 1
                self.streak[b] = 0
            self.best_streak[b, s] = max(self.best_streak[b, s], self.streak[b])
            if self.streak[b] >= N_LAPS and np.isnan(self.pass_t[b, s]):
                if self.schedule == "rules" and te - self.t0[b] <= self.stage_s:
                    self.pass_t[b, s] = te - self.t0[b]; self.pass_abs[b, s] = te
                    self.P_buf[b, 0 if s == Q1 else 1] = mark_level
                    self._enter(b, BUF1 if s == Q1 else BUF2, te)
                elif self.schedule == "fixed":
                    self.pass_t[b, s] = te - self.t_mark[b][0]; self.pass_abs[b, s] = te
        elif s == BUF1 and self.schedule == "rules":
            self._enter(b, Q2, te)
        elif s == BUF2 and self.schedule == "rules":
            self._enter(b, Q3, te)
        elif s == Q3 and valid and te <= self.q3_end[b] + 1e-9:
            self.valid_laps[b, Q3] += 1

    # ------------------------------------------------------------------ results
    def q3_laps(self, b, valid_only=True):
        return [te - ts for (s, ts, te, v, _, _) in self.laps[b] if s == Q3 and (v or not valid_only)
                and te <= self.q3_end[b] + 1e-9]

    def sessions(self):
        """one dict per session"""
        out = []
        for b in range(self.B):
            q3 = self.q3_laps(b)
            auto = bool(np.isnan(self.auto_fail_t[b]))
            r = dict(auto_ok=auto, auto_fail_t=float(self.auto_fail_t[b]), long_stops=len(self.long_stops[b]),
                     long_stop_t=list(self.long_stops[b]), wall_stops=len(self.wall_stops[b]), restarts=int(self.restarts[b]),
                     first_cross_t=float(self.t_mark[b][0]) if self.t_mark[b] else float("nan"),
                     q3_best=min(q3) if q3 else float("nan"), q3_laps=len(q3), q3_laps_all=len(self.q3_laps(b, False)),
                     laps=[list(x) for x in self.laps[b]])
            for s, nm in ((Q1, "q1"), (Q2, "q2"), (Q3, "q3")):
                c = self.cnt_stage[b, s]
                r.update({f"{nm}_wall_any": float(c[0]), f"{nm}_box_any": float(c[1]), f"{nm}_wall_hard": float(c[3]),
                          f"{nm}_box_hard": float(c[4])})
                if s != Q3:
                    r.update({f"{nm}_pass": bool(np.isfinite(self.pass_t[b, s])), f"{nm}_t": float(self.pass_t[b, s]),
                              f"{nm}_t_abs": float(self.pass_abs[b, s]), f"{nm}_valid_laps": int(self.valid_laps[b, s]),
                              f"{nm}_best_streak": int(self.best_streak[b, s]), f"{nm}_box_resets": int(self.resets_box[b, s])})
            pre = self.cnt_stage[b, PRE]
            r.update(pre_box_any=float(pre[1]), pre_wall_any=float(pre[0]))
            if self.schedule == "rules":
                n = 0
                if r["q1_pass"]:
                    n = 1
                    if r["q2_pass"]:
                        n = 2
                        if q3:
                            n = 3
                r["stages_passed"] = n
                # the rule's last key: the record of the last stage passed (lower is better, except Q1 laps for 0)
                r["record"] = (float(min(q3)) if n == 3 else r["q2_t"] if n == 2 else r["q1_t"] if n == 1
                               else float(r["q1_valid_laps"]))
                r["record_kind"] = ("Q3 fastest lap [s]" if n == 3 else "Q2 time [s]" if n == 2 else "Q1 time [s]" if n == 1
                                    else "Q1 valid laps")
                r["failed_in"] = STAGE_NAMES[self.failed[b]] if self.failed[b] else ""
                r["stage_start"] = [float(x) for x in self.stage_start[b]]
                r["unfinished"] = bool(self.stage[b] != DONE)
            out.append(r)
        return out


def rank_key(r):
    """the rule's order as a sort key (smaller = better): full autonomy, stages passed, the last stage's record"""
    n = r["stages_passed"]
    rec = r["record"] if np.isfinite(r["record"]) else float("inf")
    return (0 if r["auto_ok"] else 1, -n, -rec if n == 0 else rec)


def replay(z, schedule=None):
    """a record (np.load of exam_record's npz) through the referee: (Referee, stage per decision (T, B) int8)"""
    rules = "rules_box_s" in z.files
    schedule = schedule or ("rules" if rules else "fixed")
    T, B = z["rs"].shape
    L = float(z["lapL"][int(z["tid"][0, 0])])
    kw = dict(box_s=z["rules_box_s"], box_xy=z["rules_box_xy"]) if schedule == "rules" else {}
    if schedule == "rules" and "rules_stage_s" in z.files:
        kw.update(stage_s=float(z["rules_stage_s"]), q3_s=float(z["rules_q3_s"]))
    ref = Referee(B, L, float(z["dt"]), z["st"][0, :, :2], z["rem"][0], schedule=schedule,
                  rm_t=float(z["rm_t"]) if "rm_t" in z.files else 60.0, **kw)
    st = z["st"]; rem = z["rem"]; lap = z["lap"]; cnt = z["cnt"]; held = z["held"]; rs = z["rs"].astype(bool)
    stages = np.zeros((T, B), np.int8)
    for k in range(T):
        ref.step(st[k + 1, :, :2], rem[k + 1], lap[k], cnt[k], held[k, :, 0], rs[k])
        stages[k] = ref.stage
    return ref, stages


# ---------------------------------------------------------------------- the rule's box constraints (geometry, numpy)
def poly_gap(A, B_):
    """[m] the smallest distance between two convex polygons (0 when they overlap): vertex to edge both ways"""
    def inside(p, P):
        e = np.roll(P, -1, 0) - P
        c = e[:, 0] * (p[1] - P[:, 1]) - e[:, 1] * (p[0] - P[:, 0])
        return (c >= 0).all() or (c <= 0).all()
    if any(inside(p, B_) for p in A) or any(inside(p, A) for p in B_):
        return 0.0
    def pe(p, a, b):
        ab = b - a; t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
        return float(np.linalg.norm(p - (a + t * ab)))
    d = float("inf")
    for P, Q in ((A, B_), (B_, A)):
        for p in P:
            for a, b in zip(Q, np.roll(Q, -1, 0)):
                d = min(d, pe(p, a, b))
    return d


def footprint_world(fp, pose):
    """(n, 2) a footprint (box frame) placed at pose (x, y, yaw)"""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    fp = np.asarray(fp, np.float64)
    return np.stack([pose[0] + c * fp[:, 0] - s * fp[:, 1], pose[1] + s * fp[:, 0] + c * fp[:, 1]], 1)


def in_poly(pts, P):
    """(n,) bool: points inside the convex polygon P (either winding)"""
    e = np.roll(P, -1, 0) - P                                      # (m, 2)
    c = e[None, :, 0] * (pts[:, None, 1] - P[None, :, 1]) - e[None, :, 1] * (pts[:, None, 0] - P[None, :, 0])
    return (c >= 0).all(1) | (c <= 0).all(1)


def passage(poly, others, tangent, free_fn, reach=4.0, step=0.01, n_slice=5):
    """[m] the passage beside box `poly` (world (n, 2)): across the track (the normal of `tangent`, a unit (2,)), on lines
    through the box at n_slice places along it, the free stretch from the box's edge outward on each side until a wall
    (free_fn(points (m, 2)) -> bool free) or another box (`others`, a list of polygons); the wider side; the narrowest slice"""
    t = np.asarray(tangent, np.float64); t = t / max(np.linalg.norm(t), 1e-12)
    n = np.array([-t[1], t[0]])
    c = poly.mean(0)
    u = (poly - c) @ t; v = (poly - c) @ n
    s = np.arange(-reach, reach + 1e-9, step)
    out = float("inf")
    for a in np.linspace(u.min() + 0.01, u.max() - 0.01, n_slice):
        pts = c[None] + a * t[None] + s[:, None] * n[None]
        mine = in_poly(pts, poly)
        if not mine.any():
            continue
        blocked = ~free_fn(pts)
        for o in others:
            blocked |= in_poly(pts, o)
        i_lo, i_hi = np.nonzero(mine)[0][[0, -1]]
        def run(idx):
            m_ = 0
            for i in idx:
                if blocked[i] or mine[i]:
                    break
                m_ += 1
            return m_ * step
        out = min(out, max(run(range(i_hi + 1, len(s))), run(range(i_lo - 1, -1, -1))))
    return out


def check_layout(polys, tangents, free_fn):
    """the rule's constraints for one layout: polys a list of world footprints, tangents their along-track unit vectors ->
    dict(sides [m] each box's longest side, gap [m] the smallest footprint gap, passage [m] the smallest passage, ok)"""
    sides = []
    for P in polys:
        e = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
        sides.append(float(e.max()))
    gap = min((poly_gap(polys[i], polys[j]) for i in range(len(polys)) for j in range(i + 1, len(polys))), default=float("inf"))
    pas = min(passage(P, [Q for j, Q in enumerate(polys) if j != i], tangents[i], free_fn) for i, P in enumerate(polys))
    ok = max(sides) < BOX_MAX_SIDE and gap >= BOX_GAP_MIN and pas >= PASSAGE_MIN
    return dict(sides=sides, gap=gap, passage=pas, ok=bool(ok))
