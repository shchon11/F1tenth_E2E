"""Three numbers from one rules_ifac2026 exam record (the rules scorer's <run>.rules_<tag>/<update>.npz, exam_record.py):
  1. boxes ever hit in Q2 / boxes met (2 per session: 256 for 128 sessions)
  2. first-pass hit probability: the box's first Q2 pass had a contact
  3. re-hit probability on the lap after a hit: P(contact on the box's next Q2 pass | contact on this pass)
A contact = a box contact onset (light or hard) in a Q2 decision -- what the scorer's q2_box_contacts counts -- given to
the nearer of the session's two Q2 boxes. A pass = one lap's occurrence of a box: the car's along-track progress (the
referee's, on the walls-only distance field) crossing the box's place, Q2 laps only; a pass with a contact counts as hit
even if the car never got past the box before Q2 ended.
(2026-12-01) copied into the repository from NEO /data1/shchon11_f1sim/pm/diag_p2box/tools/box_rehit.py (the numbers unchanged);
--tsv prints the three as the rules scorer's last columns (server/remote/rules_scorer.sh): boxes_hit_met ("hit/met"),
first_pass_hit_pct, next_lap_rehit_pct ("-" when nothing to count).
usage: python -I box_rehit.py [--tsv] <record.npz> [<record.npz> ...]"""
import math
import sys

import numpy as np

Q2 = 3


def rehit(fn):
    z = np.load(fn, allow_pickle=False)
    stage = z["rules_stage"]; T, B = stage.shape
    st, rem, lap, cnt, rs = z["st"], z["rem"], z["lap"], z["cnt"], z["rs"].astype(bool)
    L = float(z["lapL"][int(z["tid"][0, 0])])
    box_s, box_xy = z["rules_box_s"], z["rules_box_xy"]                  # (B, 2) [m] from the line, (B, 2, 2)
    q2 = np.concatenate([np.zeros((1, B), np.int8), stage], 0)[:T] == Q2  # decision k is a Q2 decision
    # contact onsets per decision (cnt is cumulative; a restarted row counts from 0 again)
    prev = np.concatenate([np.zeros((1, B), np.float32), cnt[:-1, :, 1]], 0)
    prev = np.where(np.concatenate([np.zeros((1, B), bool), rs[:-1]], 0), 0.0, prev)
    on = np.clip(cnt[:, :, 1] - prev, 0, None) * (~rs) * q2
    # along-track progress (the referee's: wrapped drops of the distance left, a NaN holds the last one)
    P = np.zeros((T + 1, B)); r_last = rem[0].astype(np.float64)
    for j in range(1, T + 1):
        r = np.where(np.isfinite(rem[j]), rem[j], r_last); d = r_last - r
        P[j] = P[j - 1] + np.where(np.isfinite(d), np.mod(d + 0.5 * L, L) - 0.5 * L, 0.0); r_last = r
    P0 = P[np.argmax(lap > 0, axis=0) + 1, np.arange(B)]                  # at the first line crossing
    met = hit_ever = first_n = first_hit = after_n = after_hit = 0
    for b in range(B):
        ks = np.nonzero(q2[:, b])[0]
        if len(ks) == 0:
            continue
        j0, j1 = int(ks[0]), int(ks[-1]) + 1
        kh = np.nonzero(on[:, b] > 0)[0]
        # the nearer Q2 box at the snap after each onset
        dist = np.linalg.norm(st[kh + 1, b, None, :2] - box_xy[b][None], axis=-1) if len(kh) else np.zeros((0, 2))
        for c in range(2):
            rel = (P[:, b] - P0[b] - box_s[b, c]) / L                    # occurrence n of the box is at rel = n
            hits = {int(np.rint(rel[k + 1])) for k, dd in zip(kh, dist) if int(np.argmin(dd)) == c}
            n_first = int(math.floor(rel[j0])) + 1
            occ = sorted(set(range(n_first, int(math.floor(rel[j1])) + 1)) | hits)
            if not occ:
                continue
            seq = [n in hits for n in occ]
            met += 1; hit_ever += any(seq)
            first_n += 1; first_hit += seq[0]
            for a_, b_ in zip(seq[:-1], seq[1:]):
                if a_:
                    after_n += 1; after_hit += b_
    return dict(name=str(z["name"]), met=met, hit_ever=hit_ever, first_n=first_n, first_hit=first_hit,
                after_n=after_n, after_hit=after_hit)


def tsv_fields(r):
    """the rules table's three columns: boxes hit / met, first-pass hit %, re-hit % on the lap after a hit"""
    p = lambda k, n: f"{100.0 * k / n:.1f}" if n else "-"
    return [f"{r['hit_ever']}/{r['met']}", p(r["first_hit"], r["first_n"]), p(r["after_hit"], r["after_n"])]


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--tsv"]
    if not args:
        sys.exit(__doc__)
    if "--tsv" in sys.argv[1:]:
        for fn in args:
            print("\t".join(tsv_fields(rehit(fn))), flush=True)
        sys.exit(0)
    for fn in args:
        r = rehit(fn)
        p = lambda k, n: f"{100.0 * k / n:.1f} % ({k}/{n})" if n else "- (0/0)"
        print(f"{r['name']}  |  boxes ever hit {r['hit_ever']}/{r['met']}  |  first-pass hit {p(r['first_hit'], r['first_n'])}  |  "
              f"re-hit on the lap after a hit {p(r['after_hit'], r['after_n'])}  |  {fn}", flush=True)
