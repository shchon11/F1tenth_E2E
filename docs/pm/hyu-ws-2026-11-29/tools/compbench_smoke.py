"""A small compbench job for HYU_WS (dev suite, real condition, k26scan, few sessions, short) through the same
engine_exam path a full run takes -- checks the wiring before the 128-session run.
  python compbench_smoke.py OUT_DIR [n_env] [secs]"""
import json
import os
import subprocess
import sys

from f1sim.compbench import runner as RN, drivers as D
from f1sim.compbench.suite import load_suite


def main():
    od = sys.argv[1]
    n_env = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    secs = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
    os.makedirs(od, exist_ok=True)
    s = load_suite("dev")
    m = next(x for x in s["maps"] if x["id"] == "k26scan")
    drv = D.resolve("hyu_ws")
    job = RN.base_job(s, "real", m, drv, s["seed"], secs, secs / 2, n_env)
    job.update(out=os.path.join(od, "smoke.npz"), ego=drv["ego"])
    jp = os.path.join(od, "smoke.job.json")
    json.dump(job, open(jp, "w"), indent=1)
    env = dict(os.environ, PYTHONPATH=RN.F1SIM_SRC, WANDB_MODE="disabled", PYTHONHASHSEED="0",
               HYU_WS_STATE_LOG=os.path.join(od, "smoke_states.npy"))
    rc = subprocess.call([RN.PY, "-u", "-W", "ignore", "-m", "f1sim.compbench.engine_exam", jp], env=env, cwd=RN.REPO)
    print("rc", rc)


if __name__ == "__main__":
    main()
