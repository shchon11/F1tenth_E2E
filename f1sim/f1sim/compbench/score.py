"""Competition scoring of session records (exam_record.py's format, or engine_v2's subset of it).

Per qualifier session (one car, boxes until `rm_t`, then removed):
  laps         flying laps from the first start-line crossing, each timed by interpolating the along-track progress
               (the walls-only distance-to-go field, no centerline) inside a 0.1 s decision
  best / median lap [s], best lap after the removal
  streak_hard  the longest run of consecutive complete laps with no HARD wall / box contact (the qualifier's score)
  streak_any   the same with no contact at all
  clean        no hard contact in the whole session
  dnf          restarted by the env, or < 1 m along the track over 10 s at a stretch, or >= 5 m driven backwards
  contacts     wall / box onsets, all and hard (>= the env's contact_severity_min), and by severity bucket (the
               decision's held contact severity [m/s]: < 0.5, 0.5-1.5, 1.5-3, >= 3)
Per race (1 v 1): winner = first to M laps (own laps from own start when half a lap apart, else the leading car's line
  and the car behind has to cover the gap too) within the session, else further along (ties within 0.5 m = 0.5);
  passes (the lap-wrapped gap crossing -1 -> +1 m), stuck behind (0.5-4 m behind, moving), car contacts and who was
  behind at the onset (ego behind by > 0.3 m = ego at fault), the env rule's charge (cfault) where recorded.
Intervals: cluster bootstrap over box layouts (session index mod the bank's layout count, within a map), 2000 draws,
  fixed generator seed -> the same records always give the same numbers."""
import os
import json

import numpy as np

SEV_EDGES = (0.5, 1.5, 3.0)
SEV_NAMES = ("lt0.5", "0.5-1.5", "1.5-3", "ge3")


def fill_nan(rem):
    r = np.asarray(rem, float).copy()
    for t in range(1, r.shape[0]):
        bad = ~np.isfinite(r[t])
        r[t, bad] = r[t - 1, bad]
    r[~np.isfinite(r)] = 0.0
    return r


def progress(rem, L):
    """(T+1, B) [m] along-track progress from the start; L scalar or (B,)"""
    r = fill_nan(rem)
    L = np.broadcast_to(np.asarray(L, float), (r.shape[1],))
    d = r[:-1] - r[1:]
    d = np.mod(d + 0.5 * L, L) - 0.5 * L
    return np.concatenate([np.zeros((1, r.shape[1])), np.cumsum(d, 0)], 0)


def first_crossing(rem_b, L):
    """index k0 of the first snapshot after the car first crossed the start line forwards (rem jumps up by > L/2), or None"""
    r = fill_nan(rem_b[:, None])[:, 0]
    j = np.nonzero((r[1:] - r[:-1]) > 0.5 * L)[0]
    return int(j[0]) + 1 if len(j) else None


def laps_from_progress(k0, Pb, L, dt):
    """flying laps from snapshot k0: (decision ranges [s, e) covering each lap, lap times [s])"""
    if k0 is None or k0 >= len(Pb):
        return [], []
    P0 = Pb[k0]
    kk = 1
    marks = [k0 * dt]
    for t in range(k0 + 1, len(Pb)):
        while Pb[t] >= P0 + kk * L and Pb[t - 1] < P0 + kk * L:
            f = (P0 + kk * L - Pb[t - 1]) / max(Pb[t] - Pb[t - 1], 1e-9)
            marks.append((t - 1 + f) * dt)
            kk += 1
    laps, lt = [], []
    for a, b in zip(marks[:-1], marks[1:]):
        laps.append((int(np.floor(a / dt)), int(np.ceil(b / dt))))
        lt.append(b - a)
    return laps, lt


def new_counts(cnt, rs):
    """per-decision NEW onsets from the cumulative per-episode counters (reset at a restart)"""
    prev = np.concatenate([np.zeros((1,) + cnt.shape[1:], np.float32), cnt[:-1]], 0)
    prev[1:][rs[:-1]] = 0.0
    return np.clip(cnt - prev, 0, None) * (~rs)[..., None]


def stuck_mask(P, n_win=20, m=1.0):
    T = P.shape[0] - 1
    adv = np.full((T, P.shape[1]), np.inf)
    adv[:T - n_win] = P[n_win:T] - P[:T - n_win]
    s = adv < m
    s[:10] = False
    out = s.copy()
    for k in range(1, n_win):
        out[k:] |= s[:-k]
    return out


def longest_run(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def streak(bad):
    best = cur = 0
    for x in bad:
        cur = 0 if x > 0 else cur + 1
        best = max(best, cur)
    return best


def backwards_m(vx, rem, rs, L):
    T = rs.shape[0]
    r = fill_nan(rem[:T + 1])
    L = np.broadcast_to(np.asarray(L, float), (r.shape[1],))
    dr = r[1:] - r[:-1]
    dr = np.mod(dr + 0.5 * L, L) - 0.5 * L
    dr[rs[:T].astype(bool)] = 0
    return np.where((vx[:T] > 0.2) & (dr > 0), dr, 0.0).sum(0)


def n_layouts(bank_dir):
    """the bank's layout count: session b drove layout b % n (exam_record's LINE3 order) -> the bootstrap's cluster"""
    import torch
    f = sorted(x for x in os.listdir(bank_dir) if x.endswith(".pt"))[0]
    per = torch.load(os.path.join(bank_dir, f), map_location="cpu", weights_only=False)["per_track"]
    e = next(iter(per.values()))
    if not bool((e["sid"] >= 0).any()):
        return 10 ** 9                       # a box-free bank: every session is its own cluster
    return int(e["sid"].shape[0])


#: (11-29, compbench2) the walls-only distance field is the progress measure where its lap is at least this share of the
#: course's centre line; below it the field does not follow the course (measured: ICRA 2026 Classic 0.61, ICRA 2023 long
#: 0.45, German Open 2022 0.17 -- a lane narrower than the field's 1.0 m route or gaps between the course's cones; every
#: other map 0.82-0.95 with the distance left falling all the way round) and the course's own centre line is used instead
FIELD_MIN_RATIO = 0.8
_CL_CACHE = {}


def course_line(track: str, step: float = 0.05):
    """(points (N, 2), arc length at each (N,), lap length) of `track`'s centre line in the race direction, resampled every
    `step` m (the loader's line: a registered course's own centre line csv, else the traced one)"""
    if track in _CL_CACHE:
        return _CL_CACHE[track]
    from f1sim import maps
    cl = np.asarray(maps.load(track).centerline, float)
    seg = np.linalg.norm(np.diff(np.vstack([cl, cl[:1]]), axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    Lc = float(s[-1])
    q = np.arange(0.0, Lc, step)
    xy = np.stack([np.interp(q, s, np.concatenate([cl[:, 0], cl[:1, 0]])), np.interp(q, s, np.concatenate([cl[:, 1], cl[:1, 1]]))], 1)
    _CL_CACHE[track] = (xy, q, Lc)
    return _CL_CACHE[track]


def centerline_rem(xy, rs, line, win=3.0, jump=1.5):
    """(T+1, B) [m] the distance left to the centre line's start along it, the field's stand-in: each snapshot's nearest
    centre-line point within `win` m (along the line) of the last one -- the whole line again after a restart or when
    nothing within `win` is closer than `jump` m"""
    cl, s_cl, Lc = line
    xy = np.asarray(xy, float)
    T1, B = xy.shape[:2]
    rem = np.full((T1, B), np.nan)
    prev = None
    ar = np.arange(B)
    for t in range(T1):
        p = xy[t]
        d2 = ((p[:, None, :] - cl[None]) ** 2).sum(-1)
        jg = d2.argmin(1)
        if prev is None:
            j = jg
        else:
            ds = np.abs(np.mod(s_cl[None] - prev[:, None] + 0.5 * Lc, Lc) - 0.5 * Lc)
            dw = np.where(ds <= win, d2, np.inf)
            jw = dw.argmin(1)
            bad = dw[ar, jw] > jump ** 2
            if 0 < t <= rs.shape[0]:
                bad |= rs[t - 1]
            j = np.where(bad, jg, jw)
        prev = s_cl[j]
        rem[t] = np.mod(Lc - prev, Lc)
    return rem


SPIN_BETA_DEG, SPIN_MIN_SPEED, SPIN_GAP_S = 45.0, 1.0, 1.0


def spins(vx, vy, dt):
    """(11-29, the new simulator server's rule `server.quali.QualiSession._spin_check`) spin events of one session: body slip
    angle atan2(vy, max(|vx|, 0.3)) beyond 45 deg at more than 1 m/s; a new event once the condition was off for >= 1 s"""
    beta = np.degrees(np.arctan2(vy, np.maximum(np.abs(vx), 0.3)))
    on = (np.abs(beta) > SPIN_BETA_DEG) & (np.hypot(vx, vy) > SPIN_MIN_SPEED)
    n, last = 0, -1e9
    for k in np.nonzero(on)[0]:
        if k * dt - last >= SPIN_GAP_S:
            n += 1
        last = k * dt
    return n


# ------------------------------------------------------------------------------------------- re-contact (11-29, PM)
#: (docs/pm/memory-use-2026-11-29, its "목표 지표") an ENCOUNTER = a run of decisions with the car's centre within 2.0 m of a
#: box's centre (the box where it stood at the session start), before the removal; a box contact onset (weak or hard) belongs to
#: the box whose outline is nearest the car body after that decision, and to that box's encounter containing it (else the
#: nearest in time) -- ideal-collisions-2026-11-28/scripts/events.py (encounters, attach_contacts), ported here unchanged.
#: Per session, over consecutive encounters of the same box: pairs after a touched encounter (re_nc) and how many were touched
#: again (re_cc); pairs after a clean one (re_nn, second encounter on) and how many were touched (re_cn); hard contacts with a
#: box already touched this session (rehard).
ENC_NEAR = 2.0


def _body(x, y, yaw, hl, hw):
    c, s_ = np.cos(yaw), np.sin(yaw)
    q = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    return np.stack([x + q[:, 0] * c - q[:, 1] * s_, y + q[:, 0] * s_ + q[:, 1] * c], -1)


def _pt_seg(p, a, b):
    ab = b - a
    t = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def _signed_clear(A, Bp):
    """A (4, 2) a car body, Bp (M, 2) a convex box outline -> signed clearance [m] (apart: distance; overlapping: -SAT depth)"""
    ea = np.roll(A, -1, 0) - A
    eb = np.roll(Bp, -1, 0) - Bp
    na = np.stack([-ea[:, 1], ea[:, 0]], -1); na /= np.linalg.norm(na, axis=-1, keepdims=True) + 1e-12
    nb = np.stack([-eb[:, 1], eb[:, 0]], -1); nb /= np.linalg.norm(nb, axis=-1, keepdims=True) + 1e-12
    axes = np.concatenate([na, nb], 0)
    pa, pb = A @ axes.T, Bp @ axes.T
    sat = np.maximum(pb.min(0) - pa.max(0), pa.min(0) - pb.max(0)).max()
    if sat <= 0:
        return float(sat)
    d1 = _pt_seg(A[:, None, :], Bp[None, :, :], np.roll(Bp, -1, 0)[None, :, :]).min()
    d2 = _pt_seg(Bp[:, None, :], A[None, :, :], np.roll(A, -1, 0)[None, :, :]).min()
    return float(min(d1, d2))


def _boxes(z, fp, t, b):
    """z: a dict of the record's sid, pose, fp_<k> arrays and its file list"""
    out = []
    for j, k in enumerate(z["sid"][t, b]):
        if k < 0 or f"fp_{int(k)}" not in z["files"]:
            continue
        if int(k) not in fp:
            fp[int(k)] = z[f"fp_{int(k)}"].astype(float)
        q, p = fp[int(k)], z["pose"][t, b, j]
        c, s_ = np.cos(p[2]), np.sin(p[2])
        out.append(np.stack([p[0] + q[:, 0] * c - q[:, 1] * s_, p[1] + q[:, 0] * s_ + q[:, 1] * c], 1))
    return out


def recontact(z, st, d, b, rm_k, hl, hw, fp):
    """(per-session counts dict, encounters) of session b (see ENC_NEAR's note)"""
    T = min(d.shape[0], rm_k)
    enc = []
    for j, P in enumerate(_boxes(z, fp, 0, b)):
        c = P.mean(0)
        near = np.linalg.norm(st[:T, b, :2] - c[None], axis=1) < ENC_NEAR
        if not near.any():
            continue
        idx = np.nonzero(near)[0]
        for r in np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1):
            enc.append(dict(j=j, t0=max(0, int(r[0]) - 1), t1=min(T - 1, int(r[-1]) + 1), any=0, hard=0))
    for col, key in ((1, "any"), (4, "hard")):
        for t in np.nonzero(d[:T, b, col] > 0)[0]:
            polys = _boxes(z, fp, t, b)
            if not polys:
                continue
            body = _body(*st[min(t + 1, st.shape[0] - 1), b, :3], hl, hw)
            j = int(np.argmin([_signed_clear(body, P) for P in polys]))
            cand = [e for e in enc if e["j"] == j]
            if not cand:
                continue
            e = min(cand, key=lambda e: 0 if e["t0"] <= t <= e["t1"] else min(abs(t - e["t0"]), abs(t - e["t1"])))
            e[key] += 1
    out = dict(enc_n=len(enc), re_nc=0, re_cc=0, re_nn=0, re_cn=0, rehard=0)
    by = {}
    for e in enc:
        by.setdefault(e["j"], []).append(e)
    for L in by.values():
        L.sort(key=lambda e: e["t0"])
        ever = False
        for i, e in enumerate(L):
            c = (e["any"] > 0) or (e["hard"] > 0)
            if i > 0:
                pc = (L[i - 1]["any"] > 0) or (L[i - 1]["hard"] > 0)
                if pc:
                    out["re_nc"] += 1; out["re_cc"] += int(c)
                else:
                    out["re_nn"] += 1; out["re_cn"] += int(c)
            if ever and e["hard"] > 0:
                out["rehard"] += 1
            ever = ever or c
    return out, enc


def recontact_stats(rows):
    """(re-contact rate %, re-contact ratio, re-hard per boxed session, pairs after a touch) over session rows"""
    rows = [r for r in rows if "re_nc" in r and r.get("box")]
    nc = sum(r["re_nc"] for r in rows); cc = sum(r["re_cc"] for r in rows)
    nn = sum(r["re_nn"] for r in rows); cn = sum(r["re_cn"] for r in rows)
    m1 = cc / nc if nc else np.nan
    m2 = m1 / (cn / nn) if (nn and cn) else np.nan
    m3 = float(np.mean([r["rehard"] for r in rows])) if rows else np.nan
    return np.array([100 * m1, m2, m3, nc], float)


def recontact_boot(rows, n=2000, seed=0):
    """session bootstrap of `recontact_stats` -> (estimate, lo, hi) per statistic (the pair count: the estimate only)"""
    rows = [r for r in rows if "re_nc" in r and r.get("box")]
    est = recontact_stats(rows)
    if not rows:
        return est, np.full(4, np.nan), np.full(4, np.nan)
    rng = np.random.default_rng(seed)
    bs = np.array([recontact_stats([rows[i] for i in rng.integers(0, len(rows), len(rows))]) for _ in range(n)])
    return est, np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)


def score_record(fn, M=10):
    z = np.load(fn, allow_pickle=False)
    dt = float(z["dt"])
    rs = z["rs"].astype(bool)
    T, B = rs.shape
    rm_t = float(z["rm_t"])
    k_rm = int(round(rm_t / dt))
    tid = z["tid"][0].astype(int)
    L = z["lapL"][tid].astype(float)                         # (B,) each session's lap
    st = z["st"].astype(float)
    sid = z["sid"]
    box = (sid[0] >= 0).any(-1)
    on = z["on"][:T]
    opp = on.any(0)
    d = new_counts(z["cnt"].astype(np.float32), rs)          # (T, B, 6) onsets w/p/c, hard w/p/c
    job = {}
    jf = fn[:-4] + ".job.json"
    if os.path.exists(jf):
        job = json.load(open(jf))
    rem, orem, prog = z["rem"], (z["orem"] if "orem" in z.files else None), "field"
    if job.get("track") and not os.environ.get("COMPBENCH_FIELD_ONLY"):
        line = course_line(job["track"])
        if float(np.median(L)) < FIELD_MIN_RATIO * line[2]:
            rem = centerline_rem(st[:, :, :2], rs, line)
            if orem is not None and opp.any():
                orem = centerline_rem(z["op"].astype(float)[:, :, :2], rs, line)
            L = np.full(B, line[2])
            prog = "centerline"
    P = progress(rem, L)
    stuck = stuck_mask(P)
    bw = backwards_m(st[:, :, 3], rem, rs, L)
    held = z["held"] if "held" in z.files else None
    bank = job.get("bank")
    if bank and not os.path.isdir(bank):                     # a record made on another machine: this machine's copy
        from . import DATA
        bank = os.path.join(DATA, "banks", os.path.basename(bank.rstrip("/")))
    n_lay = n_layouts(bank) if bank else int(os.environ.get("COMPBENCH_LAYOUTS", "64"))
    S = []
    hl, hw = (0.5 * float(z["car"][0]), 0.5 * float(z["car"][1])) if "car" in z.files else (0.29, 0.155)
    fp = {}
    # the arrays the re-contact count reads, out of the npz once (every z[...] decompresses the whole array again)
    zb = {"sid": sid, "pose": z["pose"], "files": z.files, **{k: z[k] for k in z.files if k.startswith("fp_")}} \
        if "pose" in z.files else None
    for b in range(B):
        rc = recontact(zb, st, d, b, k_rm, hl, hw, fp)[0] if (box[b] and zb is not None) else {}
        k0 = first_crossing(rem[:, b], L[b])
        laps, lt = laps_from_progress(k0, P[:, b], L[b], dt)
        hard_l = [float(d[s:e, b, 3:5].sum()) for s, e in laps]
        any_l = [float(d[s:e, b, 0:2].sum()) for s, e in laps]
        car_l = [float(d[s:e, b, 5].sum()) for s, e in laps]
        before = [i for i, (s, e) in enumerate(laps) if e <= k_rm]
        after = [i for i, (s, e) in enumerate(laps) if s >= k_rm]
        stuck_run = longest_run(stuck[:, b]) * dt
        dnf_why = "restart" if rs[:, b].any() else ("stuck10s" if stuck_run >= 10.0 else ("backwards" if bw[b] >= 5.0 else ""))
        sev = {n: 0.0 for n in SEV_NAMES}
        if held is not None:
            ons = d[:, b, 0:2].sum(1)
            hs = held[:T, b, 3].astype(float)
            for t in np.nonzero(ons > 0)[0]:
                sev[SEV_NAMES[int(np.searchsorted(SEV_EDGES, hs[t], side="right"))]] += float(ons[t])
        row = dict(b=b, layout=int(b % n_lay), box=bool(box[b]), opp=bool(opp[b]), L=float(L[b]),
                   n_laps=len(laps), best=min(lt) if lt else np.nan, median=float(np.median(lt)) if lt else np.nan,
                   best_after=min([lt[i] for i in after]) if after else np.nan,
                   best_before=min([lt[i] for i in before]) if before else np.nan,
                   streak_hard=streak(hard_l), streak_any=streak(any_l),
                   streak_hard_car=streak([h + c for h, c in zip(hard_l, car_l)]),
                   dist=float(P[-1, b]),
                   wall_any=float(d[:, b, 0].sum()), box_any=float(d[:, b, 1].sum()), car_any=float(d[:, b, 2].sum()),
                   wall_hard=float(d[:, b, 3].sum()), box_hard=float(d[:, b, 4].sum()), car_hard=float(d[:, b, 5].sum()),
                   box_hard_before=float(d[:k_rm, b, 4].sum()), wall_hard_after=float(d[k_rm:, b, 3].sum()),
                   clean=float(d[:, b, 3:5].sum() == 0), stuck_s=float(stuck[:, b].sum() * dt),
                   dnf=float(dnf_why != ""), dnf_why=dnf_why, backwards_m=float(bw[b]), restarts=int(rs[:, b].sum()),
                   laps_before=len(before), laps_after=len(after),
                   spins=float(spins(st[:T, b, 3], z["vy"][:T, b].astype(float), dt)) if "vy" in z.files else np.nan, **rc,
                   **{f"sev_{k}": v for k, v in sev.items()})
        S.append(row)
    R = dict(file=os.path.abspath(fn), name=str(z["name"]), mode=str(z["mode"]), secs=T * dt, rm_t=rm_t, B=B,
             map_id=job.get("map_id", str(z["map"]) if "map" in z.files else "?"), seed=int(z["seed"]) if "seed" in z.files else None,
             suite=job.get("suite"), suite_sha256=job.get("suite_sha256"), condition=job.get("condition"),
             driver=(job.get("driver") or {}).get("id"), profile=(job.get("profile") or {}).get("name"), progress=prog,
             sessions=S)
    if opp.any():
        R["race"] = race(z, dt, T, B, L, P, d, rs, M, n_lay, rem=rem, orem=orem)
        R["M"] = M
    return R


def race(z, dt, T, B, L, P, d, rs, M, n_lay, rem=None, orem=None):
    rem = z["rem"] if rem is None else rem
    orem = z["orem"] if orem is None else orem
    Po = progress(orem, L)
    st, op = z["st"].astype(float), z["op"].astype(float)
    r0, ro0 = fill_nan(rem)[0], fill_nan(orem)[0]
    off = np.mod((ro0 - r0) + 0.5 * L, L) - 0.5 * L                    # ego ahead of opp by off [m]
    half = np.abs(np.abs(off) - 0.5 * L) < 1.5
    off = np.where(half, -np.abs(off), off)
    gap = (P + off[None]) - Po
    has_c = "c_start" in z.files
    rows = []
    for b in range(B):
        goal = M * L[b]
        ge = goal + (0.0 if half[b] else max(0.0, -off[b]))
        go = goal + (0.0 if half[b] else max(0.0, off[b]))
        te = np.nonzero(P[:, b] >= ge)[0]
        to = np.nonzero(Po[:, b] >= go)[0]
        te = te[0] * dt if len(te) else np.inf
        to = to[0] * dt if len(to) else np.inf
        if np.isfinite(te) or np.isfinite(to):
            win = 1.0 if te < to else (0.0 if to < te else 0.5)
            how = "M laps"
        else:
            de, do = P[-1, b] - (ge - goal), Po[-1, b] - (go - goal)
            win = 1.0 if de > do + 0.5 else (0.0 if do > de + 0.5 else 0.5)
            how = "time"
        g = np.mod(gap[:, b] + 0.5 * L[b], L[b]) - 0.5 * L[b]
        state = np.sign(g[0]) if 1 < abs(g[0]) < 0.5 * L[b] - 2 else 0
        made = lost = 0
        for t in range(1, len(g)):
            if abs(g[t]) > 0.5 * L[b] - 2:
                state = 0
                continue
            if g[t] > 1 and state < 0:
                made += 1
                state = 1
            elif g[t] < -1 and state > 0:
                lost += 1
                state = -1
            elif state == 0 and abs(g[t]) > 1:
                state = np.sign(g[t])
        vego = np.abs(st[:T, b, 3])
        behind = (g[:T] < -0.5) & (g[:T] > -4.0) & (vego > 0.5)
        onset = d[:, b, 2] > 0
        gt = g[:T]
        hard_c = d[:, b, 5] > 0
        # catch-up (the opposite-side start's key question): the first time the ego is within 3 m behind the other car;
        # afterwards its contacts, its passes, the time it lost against its own pace before the catch (from 5 s on)
        cu = np.nonzero((g[:T] <= -0.5) & (g[:T] >= -3.0))[0]
        k_cu = int(cu[0]) if len(cu) else None
        cu_row = dict(caught=float(k_cu is not None), t_catch=(k_cu * dt) if k_cu is not None else np.nan,
                      car_after=np.nan, car_hard_after=np.nan, fault_after=np.nan, passes_after=np.nan, lost_after_s=np.nan,
                      behind_after_s=np.nan, wallbox_hard_after=np.nan)
        if k_cu is not None:
            k5 = int(round(5.0 / dt))
            # time lost to following: while stuck 0.5-4 m behind after the catch, the share of the ego's free speed (its
            # median speed whenever it is not behind, from 5 s on) it did not drive
            free = ~behind.copy()
            free[:k5] = False
            v_f = float(np.median(vego[free])) if free.any() else np.nan
            bh = behind.copy()
            bh[:k_cu] = False
            lost_s = float(((1.0 - np.clip(vego[bh] / v_f, 0.0, 1.0)) * dt).sum()) if np.isfinite(v_f) and v_f > 0.5 else np.nan
            made_after = 0
            st_ = -1
            for t in range(k_cu + 1, len(g)):
                if abs(g[t]) > 0.5 * L[b] - 2:
                    st_ = 0
                    continue
                if g[t] > 1 and st_ < 0:
                    made_after += 1
                    st_ = 1
                elif g[t] < -1 and st_ > 0:
                    st_ = -1
                elif st_ == 0 and abs(g[t]) > 1:
                    st_ = np.sign(g[t])
            cu_row.update(car_after=float(onset[k_cu:].sum()), car_hard_after=float(hard_c[k_cu:].sum()),
                          fault_after=float((onset[k_cu:] & (gt[k_cu:] < -0.3)).sum()), passes_after=float(made_after),
                          lost_after_s=float(lost_s), behind_after_s=float(behind[k_cu:].sum() * dt),
                          wallbox_hard_after=float(d[k_cu:, b, 3:5].sum()))
        r = dict(b=b, layout=int(b % n_lay), win=win, how=how, te=te, to=to, passes=made, passed_by=lost,
                 behind_s=float(behind.sum() * dt), car_onsets=float(onset.sum()), car_hard=float(hard_c.sum()),
                 ego_fault=float((onset & (gt < -0.3)).sum()), rear_ended=float((onset & (gt > 0.3)).sum()),
                 side=float((onset & (np.abs(gt) <= 0.3)).sum()), ego_fault_hard=float((hard_c & (gt < -0.3)).sum()),
                 lap_lead=float(((P[-1, b] - (ge - goal)) - (Po[-1, b] - (go - goal))) / L[b]),
                 won_M=float(how == "M laps" and win == 1.0), half=bool(half[b]), **cu_row)
        if has_c:
            r.update(c_start=int(z["c_start"][b]), c_pace=float(z["c_pace"][b]), c_box=bool(z["c_box"][b]),
                     cfault=float(z["cfault"][:, b].sum()) if "cfault" in z.files else np.nan)
        rows.append(r)
    return rows


def score_files(files, M=10):
    out = []
    for f in files:
        R = score_record(f, M=M)
        json.dump(R, open(f[:-4] + ".score.json", "w"), default=float)
        out.append(R)
    return out


# ----------------------------------------------------------------------------------------------------- statistics
def _clusters(keys):
    keys = [tuple(k) if isinstance(k, (list, tuple)) else (k,) for k in keys]
    u = sorted(set(keys))
    idx = {k: [] for k in u}
    for i, k in enumerate(keys):
        idx[k].append(i)
    return [np.asarray(idx[k]) for k in u]


def boot(values, clusters, stat="mean", n=2000, seed=0, ci=0.95):
    """(estimate, lo, hi): cluster bootstrap of `stat` ('mean', 'median', or a callable on an index array)"""
    v = np.asarray(values, float)
    groups = _clusters(clusters)
    f = {"mean": np.nanmean, "median": np.nanmedian}.get(stat, stat)
    if not np.isfinite(v).any():
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    est = float(f(v))
    bs = np.empty(n)
    G = len(groups)
    for i in range(n):
        pick = rng.integers(0, G, G)
        s = np.concatenate([groups[j] for j in pick])
        bs[i] = f(v[s])
    a = (1.0 - ci) / 2.0
    return est, float(np.nanpercentile(bs, 100 * a)), float(np.nanpercentile(bs, 100 * (1 - a)))


def boot_ratio(num, den, clusters, n=2000, seed=0, ci=0.95):
    num, den = np.asarray(num, float), np.asarray(den, float)
    groups = _clusters(clusters)
    rng = np.random.default_rng(seed)
    est = float(num.sum() / max(den.sum(), 1e-9))
    bs = np.empty(n)
    G = len(groups)
    for i in range(n):
        s = np.concatenate([groups[j] for j in rng.integers(0, G, G)])
        bs[i] = num[s].sum() / max(den[s].sum(), 1e-9)
    a = (1.0 - ci) / 2.0
    return est, float(np.percentile(bs, 100 * a)), float(np.percentile(bs, 100 * (1 - a)))


def paired(a_rows, b_rows, key, stat="mean", n=2000, seed=0):
    """B - A on the same sessions (matched by (map, seed, b)); intervals by cluster bootstrap over (map, layout).
    Returns dict(est, lo, hi, n, same) where same = the interval contains 0."""
    ia = {(r["map_id"], r["seed"], r["b"]): r for r in a_rows}
    pairs = [(ia[(r["map_id"], r["seed"], r["b"])], r) for r in b_rows if (r["map_id"], r["seed"], r["b"]) in ia]
    va = np.array([p[0][key] for p in pairs], float)
    vb = np.array([p[1][key] for p in pairs], float)
    cl = [(p[1]["map_id"], p[1]["layout"]) for p in pairs]
    if stat == "median":
        # difference of medians, both bootstrapped on the same resampled sessions
        def f(idx):
            return np.nanmedian(vb[idx]) - np.nanmedian(va[idx])
        groups = _clusters(cl)
        rng = np.random.default_rng(seed)
        bs = [f(np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])) for _ in range(n)]
        est, lo, hi = float(f(np.arange(len(va)))), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))
    else:
        est, lo, hi = boot(vb - va, cl, "mean", n, seed)
    return dict(est=est, lo=lo, hi=hi, n=len(pairs), same=bool(lo <= 0.0 <= hi))


def mde(sd_diff, n, z_a=1.96, z_b=0.84):
    """the smallest true mean difference a paired comparison of n sessions detects with 80 % power at 5 %"""
    return (z_a + z_b) * sd_diff / np.sqrt(max(n, 1))


def determinism(a, b):
    za, zb = np.load(a, allow_pickle=False), np.load(b, allow_pickle=False)
    out = {}
    for k in ("st", "op", "cnt", "rem", "rs", "sid", "pose", "held"):
        if k in za.files and k in zb.files:
            x, y = za[k], zb[k]
            if x.shape != y.shape:
                out[k] = f"shape {x.shape} vs {y.shape}"
                continue
            if x.dtype.kind == "f":
                both = np.isfinite(x) & np.isfinite(y)
                out[k] = dict(equal=bool(np.array_equal(x[both], y[both]) and np.array_equal(np.isfinite(x), np.isfinite(y))),
                              max_abs=float(np.abs(x[both] - y[both]).max()) if both.any() else 0.0)
            else:
                out[k] = dict(equal=bool(np.array_equal(x, y)))
    out["all_equal"] = all(isinstance(v, dict) and v["equal"] for v in out.values())
    return out
