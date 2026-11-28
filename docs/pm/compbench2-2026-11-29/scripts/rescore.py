"""Re-score every finished record under DATA with this checkout's scorer (spins; the centre-line progress where the walls-only
field does not follow the course). Run with COMPBENCH_DATA=DATA so the banks are found. Usage: python rescore.py DATA"""
import os, sys, glob, json
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
from f1sim.compbench.score import score_record  # noqa: E402
D = sys.argv[1]
n = 0
for f in sorted(glob.glob(os.path.join(D, "raw", "realmaps-2.0.0", "*", "*", "*", "*.npz"))):
    sj = f[:-4] + ".score.json"
    if not os.path.exists(sj):
        print("skip (unfinished)", f)
        continue
    R = score_record(f)
    R["rescored"] = "local compbench2 scorer (spins, centre-line progress)"
    json.dump(R, open(sj, "w"), default=float)
    n += 1
print("rescored", n)
