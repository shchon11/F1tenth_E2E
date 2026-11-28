"""The self-copy's real pace in the 1v1 records: exam_record drives the copy on IDEAL execution, our car through MAP. In the
races started half a lap apart without boxes, the distance each car covers in the first 20 s (no contact with the other yet:
23 m apart) -> copy / ours per nominal pace. Usage: python race_pace.py record.npz [...]"""
import sys
import numpy as np
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
from f1sim.compbench.score import progress  # noqa: E402

for fn in sys.argv[1:]:
    z = np.load(fn, allow_pickle=False)
    L = z["lapL"][z["tid"][0].astype(int)].astype(float)
    P, Po = progress(z["rem"], L), progress(z["orem"], L)
    k = int(round(20.0 / float(z["dt"])))
    sel0 = (z["c_start"] == 0) & (~z["c_box"].astype(bool))
    print(fn.split("/")[-2])
    for p in sorted(set(z["c_pace"].tolist())):
        s = sel0 & (z["c_pace"] == p)
        r = Po[k, s] / np.maximum(P[k, s], 1e-6)
        print(f"  pace {p:.2f}: races {int(s.sum())}, copy / ours over 20 s = {np.median(r):.3f} (IQR {np.percentile(r, 25):.3f}-{np.percentile(r, 75):.3f}), "
              f"ours {np.median(P[k, s]):.1f} m, copy {np.median(Po[k, s]):.1f} m")
