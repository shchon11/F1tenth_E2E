"""Event times of one session of a compbench record: hard wall / box contact onsets, spins (server rule), restarts, the
longest stall (< 1 m along the track over 10 s). Usage: python events.py record.npz session"""
import sys
import json

import numpy as np

sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
from f1sim.compbench import score as S  # noqa: E402

fn, b = sys.argv[1], int(sys.argv[2])
z = np.load(fn, allow_pickle=False)
dt = float(z["dt"])
rs = z["rs"].astype(bool)
T = rs.shape[0]
d = S.new_counts(z["cnt"].astype(np.float32), rs)[:, b]
st = z["st"][:, b].astype(float)
ev = {"hard_wall": [round(k * dt, 1) for k in np.nonzero(d[:, 3] > 0)[0]],
      "hard_box": [round(k * dt, 1) for k in np.nonzero(d[:, 4] > 0)[0]],
      "restart": [round(k * dt, 1) for k in np.nonzero(rs[:, b])[0]]}
if "vy" in z.files:
    vy = z["vy"][:, b].astype(float)
    beta = np.degrees(np.arctan2(vy, np.maximum(np.abs(st[:T, 3]), 0.3)))
    on = (np.abs(beta) > 45) & (np.hypot(st[:T, 3], vy[:T]) > 1.0)
    ev["spin_steps"] = [round(k * dt, 1) for k in np.nonzero(on)[0]][:40]
print(json.dumps(ev))
