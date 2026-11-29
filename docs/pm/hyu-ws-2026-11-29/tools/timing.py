"""The stack's computation time per 40 Hz cycle of one car (run_scene.py records): percentiles, share over 25 ms.
  python timing.py SCENE.npz ..."""
import json
import sys

import numpy as np

for p in sys.argv[1:]:
    z = np.load(p)
    c = np.asarray(z["cycle_ms"])
    print(f"{p.split('/')[-1]}: cycles {len(c)}, mean {c.mean():.2f} ms, p50 {np.percentile(c, 50):.2f}, "
          f"p90 {np.percentile(c, 90):.2f}, p99 {np.percentile(c, 99):.2f}, max {c.max():.2f}, "
          f"> 25 ms {100 * (c > 25).mean():.2f} %; nodes {json.loads(str(z['timing']))}")
