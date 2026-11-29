"""Which boxes a compbench record's hard box contacts were on: per onset the nearest box of that session (its size and
yaw against the line), and the hit rate per box footprint (how wide the box is across the line, which the stack's
tracker models as a fixed 0.20 m square).
  python box_hits.py REC.npz [STATES.npy]"""
import sys
import math

import numpy as np

from f1sim.drivers.hyu_ws import course as CO, common as C


def main():
    z = np.load(sys.argv[1], allow_pickle=True)
    S = np.load(sys.argv[2]) if len(sys.argv) > 2 else None
    st, cnt = z["st"], z["cnt"]
    T, B = cnt.shape[:2]
    new = np.diff(np.concatenate([np.zeros_like(cnt[:1]), cnt], 0), axis=0).clip(0)
    rm_t = float(z["rm_t"])
    w, _, _ = CO.line_for("kr26-hall")
    fc = C.FrenetConverter(w)
    if S is not None:
        S = S[-T * 4:][3::4][:T]
    boxes = []                                   # (session, j, half extent across the line, size label, s, d)
    for b in range(B):
        for j in range(z["sid"].shape[2]):
            sid = int(z["sid"][0, b, j])
            if sid < 0:
                continue
            fp = np.asarray(z[f"fp_{sid}"])
            px, py, pyaw = z["pose"][0, b, j]
            r = fc.frenet(float(px), float(py))
            i = int(np.argmin(np.abs(w.s_m - r.s)))
            rel = pyaw - w.psi_rad[i]
            nrm = np.array([-math.sin(rel), math.cos(rel)])       # the line's normal in the box frame
            half = float(np.max(np.abs(fp @ nrm)))
            ext = fp.max(0) - fp.min(0)
            boxes.append((b, j, half, f"{ext[0]:.2f}x{ext[1]:.2f}", r.s, r.d, float(px), float(py)))
    hits = {}
    states = {}
    tbox = int(round(rm_t / float(z["dt"])))
    for k, b in zip(*np.nonzero(new[:, :, 4] > 0)):
        if k >= tbox + 5:
            continue
        x, y = st[k + 1, b, 0], st[k + 1, b, 1]
        cand = [bx for bx in boxes if bx[0] == b]
        bx = min(cand, key=lambda q: (q[6] - x) ** 2 + (q[7] - y) ** 2)
        hits[(b, bx[1])] = hits.get((b, bx[1]), 0) + 1
        if S is not None:
            states[int(S[k, b])] = states.get(int(S[k, b]), 0) + 1
    half = np.array([bx[2] for bx in boxes])
    hit = np.array([hits.get((bx[0], bx[1]), 0) for bx in boxes])
    print(f"boxes {len(boxes)}, hard box onsets while boxes stood {hit.sum()}")
    for lo, hi in ((0.0, 0.10), (0.10, 0.12), (0.12, 0.14), (0.14, 0.16), (0.16, 0.30)):
        m = (half >= lo) & (half < hi)
        if m.any():
            print(f"  half extent across the line {lo:.2f}-{hi:.2f} m: {m.sum():3d} boxes, hard onsets/box {hit[m].mean():.2f}, "
                  f"boxes hit at least once {100 * (hit[m] > 0).mean():.0f} %")
    for lab in sorted(set(bx[3] for bx in boxes)):
        m = np.array([bx[3] == lab for bx in boxes])
        print(f"  size {lab}: {m.sum():3d} boxes, hard onsets/box {hit[m].mean():.2f}")
    if states:
        names = {0: "GB_TRACK", 1: "TRAILING", 2: "STATIC_AVOIDANCE", 3: "REACTIVE_RECOVERY"}
        print("  state at the hard box onsets:", {names.get(k, k): v for k, v in sorted(states.items())})


if __name__ == "__main__":
    main()
