"""One HYU_WS session in the app's session engine (`server.engine.Engine`, the same path the app's qualifier uses),
recording everything a figure and the real-car comparison need.

  python run_scene.py OUT.npz --course kr26-hall --secs 160 --boxes raceday|none|exam3:<k> [--remove-lap 7 | --remove-s 60]
         [--profile comp_car_map08x23 | <path>] [--loc model|true] [--line race_day|head] [--mode head_to_head|timetrials]
         [--exec real] [--seed 0]

Run from the worktree's f1sim folder with PYTHONPATH=. (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 for the 4070).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

#: the three boxes of the 08-27 11:57 race bag (static tracks of its /perception/obstacles, median s / d on the race-day
#: line; on track from t 4.5-11 s to 105-111 s, i.e. laps 1-6), in the allright_map frame
RACEDAY_BOXES_SD = [(19.76, -0.38), (22.86, -0.02), (5.30, -0.16)]
#: box footprint: the bag's raw detections of these boxes fit 0.20-0.21 m (p90 0.23-0.26) x 0.15 (p90 0.17-0.19) m
#: with one face seen; size assumed 0.25 x 0.20 m, height 0.20 m
BOX_W, BOX_D, BOX_H = 0.25, 0.20, 0.20


def raceday_boxes():
    from f1sim.drivers.hyu_ws import common as C, course as CO
    w = C.read_wpnt_csv("allright_global_trajectory_20260827_423pt.csv")
    fc = C.FrenetConverter(w)
    a = math.radians(CO.ALLRIGHT_TO_KR26["yaw_deg"])
    out = []
    for s, d in RACEDAY_BOXES_SD:
        x, y = fc.cartesian(s, d)
        i = int(np.argmin(np.abs(w.s_m - s)))
        X = math.cos(a) * float(x) - math.sin(a) * float(y) + CO.ALLRIGHT_TO_KR26["tx"]
        Y = math.sin(a) * float(x) + math.cos(a) * float(y) + CO.ALLRIGHT_TO_KR26["ty"]
        out.append({"x": X, "y": Y, "yaw": float(w.psi_rad[i]) + a, "w": BOX_W, "d": BOX_D, "h": BOX_H})
    return out


def bag_boxes(spec: str):
    """the static boxes of a race bag (`validate.bag_boxes`) in the korea26_scan frame, each with the time it was last
    seen relative to the bag's first start-line crossing (`off_s`): the session removes it that long after its own
    first crossing"""
    from f1sim.drivers.hyu_ws import common as C, course as CO, validate as V, bag as HB
    name, _, rest = spec.partition("@")          # NAME[@t_max[@min_visible]]
    t_max, _, mv = rest.partition("@")
    path = os.path.join(HB.BAGS, name) if not os.path.isabs(name) else name
    w = C.read_wpnt_csv("allright_global_trajectory_20260827_423pt.csv")
    fc = C.FrenetConverter(w)
    a = math.radians(CO.ALLRIGHT_TO_KR26["yaw_deg"])
    t_c = V.first_crossing(path)
    out = []
    for b in V.bag_boxes(path, min_obs=int(mv or 100), t_max=float(t_max or "inf")):
        x, y = fc.cartesian(b["s"], b["d"])
        i = int(np.argmin(np.abs(w.s_m - b["s"])))
        X = math.cos(a) * float(x) - math.sin(a) * float(y) + CO.ALLRIGHT_TO_KR26["tx"]
        Y = math.sin(a) * float(x) + math.cos(a) * float(y) + CO.ALLRIGHT_TO_KR26["ty"]
        out.append({"x": X, "y": Y, "yaw": float(w.psi_rad[i]) + a, "w": BOX_W, "d": BOX_D, "h": BOX_H,
                    "s": b["s"], "d_line": b["d"], "n": b["n"], "off_s": b["t_last"] - t_c, "on_s": b["t_first"] - t_c})
    return out


def exam3_boxes(k: int):
    """layout k of the exam3 bank (the compbench dev suite's k26scan layouts)"""
    import torch
    from f1sim.server import layouts as LY
    return LY.bank_layout("/data/compbench/banks/exam3_k26scan", k) if hasattr(LY, "bank_layout") else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--course", default="kr26-hall")
    ap.add_argument("--secs", type=float, default=160.0)
    ap.add_argument("--boxes", default="none")
    ap.add_argument("--remove-lap", type=int, default=0)
    ap.add_argument("--remove-s", type=float, default=0.0)
    ap.add_argument("--profile", default="comp_car_map08x23")
    ap.add_argument("--loc", default="model")
    ap.add_argument("--line", default="race_day")
    ap.add_argument("--mode", default="head_to_head")
    ap.add_argument("--exec", default="real")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-boxes", action="store_true", help="bag boxes stay for the whole session")
    ap.add_argument("--host", default="~/f1sim_runs/pick_scan31b_u475/state_latest.pt")
    a = ap.parse_args()
    import torch
    from f1sim.server.library import Library
    from f1sim.server.courses import Courses
    from f1sim.server.engine import Engine
    lib = Library()
    course = lib.get("course", a.course)
    cs = Courses(lib)
    start = cs.start(course, 1.0)
    boxes = []
    if a.boxes == "raceday":
        boxes = raceday_boxes()
    elif a.boxes.startswith("json:"):
        boxes = json.load(open(a.boxes[5:]))
    elif a.boxes.startswith("bag:"):
        boxes = bag_boxes(a.boxes[4:])
        print("[scene] bag boxes: " + "; ".join(f"s {b['s']:.2f} d {b['d_line']:+.2f} off {b['off_s']:.1f} s"
                                               for b in boxes), flush=True)
    elif a.boxes.startswith("exam3:"):
        from f1sim.server import layouts as LY
        boxes = LY.describe(LY.bank_layout("/data/compbench/banks/exam3_k26scan", int(a.boxes[6:])))
    prof = a.profile if a.profile != "none" else None
    ego = {"kind": "hyu_ws", "options": {"race_mode": a.mode, "line": a.line, "localization": a.loc, "seed": a.seed,
                                         "record": True}}
    t0 = time.time()
    eng = Engine(ckpt=os.path.expanduser(a.host), track=course["track"], device="cuda", exec_mode=a.exec, ego=ego,
                 profile=prof, boxes=boxes, initial_alive=[True] * len(boxes), start_behind_m=1.0,
                 start_xy=(start["x"], start["y"]))
    drv = eng.env.external_drivers[0]
    print(f"[scene] built in {time.time() - t0:.1f} s; {json.dumps(eng.facts()['info'])[:200]}", flush=True)
    rec = []
    removed_t = None
    n = int(round(a.secs / 0.025))
    wall = []
    alive = [True] * len(boxes)
    t_cross, s_prev = None, None
    for k in range(n):
        w0 = time.perf_counter()
        st = eng.step()
        wall.append(time.perf_counter() - w0)
        car = drv.cars[0]
        lap = car.last.get("lap") or 0
        fr = car.last.get("frenet")
        if fr is not None:
            if t_cross is None and s_prev is not None and fr.s < s_prev - 10.0:
                t_cross = st["t"]
                print(f"[scene] first start-line crossing at t {t_cross:.2f} s", flush=True)
            s_prev = fr.s
        if boxes and removed_t is None and ((a.remove_lap and lap >= a.remove_lap) or (a.remove_s and st["t"] >= a.remove_s)):
            eng.remove_boxes()
            alive = [False] * len(boxes)
            removed_t = st["t"]
            print(f"[scene] boxes removed at t {st['t']:.1f} s (stack lap {lap})", flush=True)
        if boxes and "off_s" in boxes[0] and not a.keep_boxes and t_cross is not None and any(alive):
            want = [al and st["t"] < t_cross + b["off_s"] for al, b in zip(alive, boxes)]
            if want != alive:
                eng.set_alive(want)
                for j, (p, q) in enumerate(zip(alive, want)):
                    if p and not q:
                        print(f"[scene] box {j} (s {boxes[j]['s']:.2f}) removed at t {st['t']:.1f} s", flush=True)
                alive = want
                if not any(alive):
                    removed_t = st["t"]
        rec.append([st["t"], st["x"], st["y"], st["yaw"], st["v"], st["steer"], st["cmd_steer"], st["cmd_v"],
                    st["c_kind"], st["c_x"], st["c_y"], st["c_sev"], *st["new"],
                    ["GB_TRACK", "TRAILING", "STATIC_AVOIDANCE", "REACTIVE_RECOVERY"].index(car.last["state"])
                    if car.last.get("state") in ("GB_TRACK", "TRAILING", "STATIC_AVOIDANCE", "REACTIVE_RECOVERY") else -1,
                    lap, fr.s if fr else np.nan, fr.d if fr else np.nan, *car.mcl.error(),
                    sum(1 for o in car.last["obstacles"].obstacles if o.is_static) if car.last.get("obstacles") else 0,
                    car.local_deviation() if car.last.get("state") == "STATIC_AVOIDANCE" else 0.0,
                    st["v"] if "omega_r" not in st else st["omega_r"] * eng.r_w,
                    1.0 if car.last.get("lap_completed") else 0.0])
        if k % 400 == 0:
            print(f"[scene] t {st['t']:6.1f} lap {lap} state {car.last.get('state')} v {st['v']:.2f} "
                  f"step {1e3 * np.mean(wall[-400:]):.1f} ms (stack {car.timing_ms()['total']:.2f} ms)", flush=True)
    cols = ["t", "x", "y", "yaw", "v", "steer", "cmd_steer", "cmd_v", "c_kind", "c_x", "c_y", "c_sev",
            "on_wall", "on_prop", "on_car", "hard_wall", "hard_prop", "hard_car", "state", "lap", "s", "d",
            "mcl_along", "mcl_lat", "mcl_yaw", "n_static", "local_dev", "v_wheel", "lap_done"]
    np.savez(a.out, rec=np.asarray(rec, np.float64), cols=np.array(cols), boxes=json.dumps(boxes),
             removed_t=-1.0 if removed_t is None else removed_t, args=json.dumps(vars(a)),
             timing=json.dumps(drv.cars[0].timing_ms()), wall_ms=np.asarray(wall) * 1e3, cycle_ms=np.asarray(drv.cars[0].cycle_ms),
             trace=json.dumps([{k: (v if not isinstance(v, float) or math.isfinite(v) else None) for k, v in r.items()}
                               for r in drv.trace], default=float),
             start=json.dumps(start), facts=json.dumps(eng.facts(), default=str))
    print(f"[scene] wrote {a.out}; stack timing {drv.cars[0].timing_ms()}", flush=True)
    eng.close()


if __name__ == "__main__":
    main()
