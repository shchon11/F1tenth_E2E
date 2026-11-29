"""HYU_WS as a simulator driver: the race configuration of 2026-08-25..27 (`scripts/race_bringup.launch.py`,
race_mode head_to_head) for one car, and the adapter that drives the ego rows of an `F1VecEnv` with it.

One 40 Hz control cycle of one car, in the order the data flows on the car (each node of the original is one object):
  1. where am I: `localization.MclStandIn` (the true base_link pose + the MCL error model; the MCL is not ported)
     -> `/car_state/odom` (pose, EMA twist) -> `common.FrenetConverter` -> `/car_state/frenet/odom`
     (+ the path-synchronized copy the state machine reads, stamped with the global path's epoch)
  2. `/odom` = the simulator's VESC odometry (wheel speed, gyro yaw rate, dead-reckoned pose in the odom frame)
  3. `planner.GlobalTrajectory` (lap counting, every /car_state/odom) and, at its 10 Hz publish and on each completed
     lap, `planner.SectorTuner` -> `/global_waypoints_scaled`
  4. `perception.Detector` on this cycle's scan (laser pose at the first / last beam in the map frame = the true laser
     pose with the current MCL error, as the TF map<-laser the car looks up; and in the odom frame from the VESC
     odometry) -> `perception.Tracker` (3 ms after the scan) -> `/perception/obstacles`
  5. every 2nd cycle (20 Hz): `sqp.SqpAvoidance` -> `/planner/avoidance/otwpnts`
  6. `state_machine.StateMachine` -> `/state`, `/local_waypoints`, `/trailing/target`
  7. `controller.Controller` (before_allright_controller, MAP mode) -> `/drive` (speed, steering angle)
All nodes of one cycle see each other's newest output of that cycle (no queueing between nodes beyond the cycle; on
the car each hop adds up to one timer period). The simulator adds its own command delay, servo and motor. A cycle in
which the controller publishes nothing keeps the previous command (the car's mux would hold it for 0.2 s).

The scan is the simulator's 2D LiDAR as the car's urg_node publishes it: 1081 beams, -135..+135 deg, first beam
18.75 ms before the last (time_increment 1.736e-5 s), no-return as 65.533 m (the UST's no-echo value, seen in the
bags), range_max 30 m. The IMU is the simulator's in the car's units (rad/s, g).
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional

import numpy as np

from . import common as C

NO_ECHO_M = 65.533
LASER_X = 0.297                     # HYU static TF base_link -> laser (0.297, 0, 0.11)
SCAN_DT = 1.7361115e-05             # urg_node time_increment (bag)
PATH_EPOCH = 1.0                    # header stamp of /global_waypoints (one CSV for the whole session)
STATE_CODES = {C.GB_TRACK: 0, C.TRAILING: 1, C.STATIC_AVOIDANCE: 2, C.REACTIVE_RECOVERY: 3}


def _laser(p):
    return (p[0] + LASER_X * math.cos(p[2]), p[1] + LASER_X * math.sin(p[2]), p[2])


def _lerp_pose(a, b, f):
    return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * float(C.wrap_angle(b[2] - a[2])))


class HyuWsCar:
    """The whole stack for one car (numpy, CPU)."""

    def __init__(self, line: C.Wpnts, sector_params: dict, race_mode: str = "head_to_head",
                 localization: str = "model", seed: int = 0, provenance: Optional[dict] = None,
                 overrides: Optional[Dict[str, dict]] = None):
        from .localization import MclStandIn
        from .perception import Detector, Tracker
        from .planner import GlobalTrajectory, SectorTuner
        from .sqp import SqpAvoidance
        from .state_machine import StateMachine
        from .controller import Controller
        ov = dict(overrides or {})
        self.args = (line, sector_params, race_mode, localization, seed, provenance, overrides)
        self.race_mode = race_mode
        self.provenance = dict(provenance or {})
        self.mcl = MclStandIn(localization, seed=seed)
        self.gtp = GlobalTrajectory(line.with_(stamp=PATH_EPOCH), race_mode=race_mode)
        self.line = self.gtp.wpnts
        self.frenet = C.FrenetConverter.from_params(self.line)
        self.sector = SectorTuner(sector_params, self.line)
        self.det = Detector(ov.get("detect"))
        self.trk = Tracker(ov.get("tracking"))
        # race_bringup.launch.py fixes state_machine_mode=head_to_head whatever race_mode is (race_mode only picks the
        # sector file): avoidance and trailing run in timetrials too (survey 1.2; the 08-26 evening bags show it)
        sm_ov = {"mode": "head_to_head"}
        sm_ov.update(ov.get("state_machine", {}))
        self.sm = StateMachine(overrides=sm_ov)
        self.sqp = SqpAvoidance(overrides=ov.get("sqp"))
        self.ctl = Controller(overrides=ov.get("controller"))
        self.det.set_path(self.line)
        self.trk.set_path(self.line)
        self.sqp.set_global(self.line)
        self.k = 0
        self.scaled = None
        self.obs = None                 # newest /perception/obstacles
        self.obs_for_sqp = None         # received since the SQP planner's last cycle
        self.ot = None
        self.last: dict = {}
        self.timing = np.zeros(7)
        self.timing_n = 0
        self.cycle_ms: List[float] = []          # the whole stack, one 40 Hz cycle [ms]
        self.lap = 1
        self.last_cmd = (0.0, 0.0)

    def fresh(self, seed: int) -> "HyuWsCar":
        a = list(self.args)
        a[4] = seed
        return HyuWsCar(*a)

    # ------------------------------------------------------------------ one cycle
    def step(self, t: float, rear: tuple, rear_prev: tuple, vesc_odom: tuple, vesc_prev: tuple, imu: Optional[C.Imu],
             scan: C.Scan, frac_first_beam: float) -> tuple:
        """rear / rear_prev: TRUE base_link pose (x, y, yaw) now and one cycle ago; vesc_odom / vesc_prev: the VESC
        odometry (x, y, yaw, v, yaw_rate) now and one cycle ago (odom frame); frac_first_beam: where in the cycle the
        first beam of this scan was taken (0 = a cycle ago, 1 = now). -> (steer, speed)"""
        from .state_machine import synchronized_frenet
        tm = time.perf_counter
        T = [tm()]
        # 1-2 localization, odometry
        mx, my, myaw = self.mcl.pose(t, *rear)
        car_odom = self.mcl.car_state_odom(t, mx, my, myaw)
        fr = self.frenet.frenet_odom(car_odom)
        odom = C.Odom(t, vesc_odom[0], vesc_odom[1], vesc_odom[2], vesc_odom[3], 0.0, vesc_odom[4], "odom")
        pose = C.Pose2D(t, mx, my, myaw)
        T.append(tm())
        # 3 lap counting + sector scaling
        info = self.gtp.update(t, car_odom)
        new_scaled = None
        if self.scaled is None or info.lap_completed or self.k % 4 == 0:
            new_scaled = self.sector.scaled(info)
            if len(new_scaled):
                self.scaled = new_scaled
                self.sqp.set_scaled(new_scaled)
                self.sm.on_global_waypoints(new_scaled, t)
            else:
                new_scaled = None
        self.lap = int(info.current_lap)
        self.trk.set_lap(self.lap)
        T.append(tm())
        # 4 perception
        ls = self.mcl.apply(*_laser(_lerp_pose(rear_prev, rear, frac_first_beam)))
        le = self.mcl.apply(*_laser(rear))
        ols = _laser(_lerp_pose(vesc_prev[:3], vesc_odom[:3], frac_first_beam))
        ole = _laser(vesc_odom[:3])
        se = scan.stamp + SCAN_DT * (len(scan.ranges) - 1)
        raw = self.det.update(t, scan, C.Pose2D(scan.stamp, *ls), C.Pose2D(se, *le), C.Pose2D(scan.stamp, *ols),
                              C.Pose2D(se, *ole), car_frenet=fr)
        T.append(tm())
        res = self.trk.update(t + 0.003, raw, fr, car_odom, odom, scan, C.Pose2D(se, *le))
        new_obs = None
        if res is not None:
            new_obs = res[0]
            self.obs = new_obs
            self.obs_for_sqp = new_obs
        T.append(tm())
        # 5 static avoidance planner, 20 Hz
        ot = None
        if self.k % 2 == 0:
            self.sqp.set_state(C.state_topic_string(self.sm.current_state))
            ot = self.sqp.update(t, obstacles=self.obs_for_sqp, frenet=fr)
            self.obs_for_sqp = None
            if ot is not None:
                self.ot = ot
        T.append(tm())
        # 6 state machine
        self.sm.update(t, frenet_odom=synchronized_frenet(fr, self.line.stamp) if fr is not None else None,
                       map_odom=car_odom, obstacles=new_obs, avoidance=ot)
        state, local, trailing = self.sm.step(t)
        T.append(tm())
        # 7 controller
        cmd = self.ctl.step(t, pose=pose, odom=odom, frenet=fr, local_waypoints=local, imu=imu,
                            state=C.state_topic_string(state), trailing_target=trailing,
                            global_waypoints_scaled=new_scaled, scan=scan)
        T.append(tm())
        self.timing += np.diff(T)
        self.timing_n += 1
        self.cycle_ms.append(1e3 * (T[-1] - T[0]))
        self.k += 1
        if cmd is not None:
            self.last_cmd = (float(cmd[1]), float(cmd[0]))          # (steer, speed)
        self.last = {"t": t, "state": state, "mcl": (mx, my, myaw), "frenet": fr, "obstacles": self.obs,
                     "local": local, "cmd": cmd, "lap": self.lap, "lap_completed": bool(info.lap_completed),
                     "last_lap_time": info.last_lap_time}
        return self.last_cmd

    def local_deviation(self) -> float:
        """how far the published local path strays from the global line (the bag analysis' 'avoidance width')"""
        loc = self.last.get("local")
        if loc is None or len(loc) == 0:
            return float("nan")
        return float(np.max(np.abs([self.frenet.frenet(x, y).d for x, y in zip(loc.x_m[::4], loc.y_m[::4])])))

    def timing_ms(self) -> dict:
        n = max(self.timing_n, 1)
        names = ("localization", "planner_pkg", "detect", "tracking", "sqp", "state_machine", "controller")
        out = {k: round(1e3 * float(v) / n, 3) for k, v in zip(names, self.timing)}
        out["total"] = round(1e3 * float(self.timing.sum()) / n, 3)
        return out


def scan_message(ranges: np.ndarray, stamp_end: float) -> C.Scan:
    """the simulator's scan row as the car's urg_node publishes it (module notes)"""
    r = np.asarray(ranges, np.float32).copy()
    r[~np.isfinite(r)] = NO_ECHO_M
    n = r.shape[0]
    inc = 4.71238898 / (n - 1)
    return C.Scan(stamp=stamp_end - (n - 1) * SCAN_DT, angle_min=-0.5 * 4.71238898, angle_max=0.5 * 4.71238898,
                  angle_increment=inc, time_increment=SCAN_DT, scan_time=0.025, range_min=0.02, range_max=30.0,
                  ranges=r)


def _imu_msg(t, g):
    return C.Imu(t, g[0], g[1], g[2], g[3] / 9.81, g[4] / 9.81, g[5] / 9.81)


def _step_cars(cars, t, rear, pr, vesc, po, imu, scan, frac, out, codes):
    for i, car in enumerate(cars):
        out[i] = car.step(t, tuple(rear[i]), tuple(pr[i]), tuple(vesc[i]), tuple(po[i]),
                          None if imu is None else _imu_msg(t, imu[i]), scan_message(scan[i], t), frac)
        codes[i] = STATE_CODES.get(car.last.get("state"), 255)


def _worker(conn, args, seeds):
    """a worker process owning some rows' cars (spawned: numpy / scipy only, no CUDA)"""
    cars = [HyuWsCar(*args[:4], seed=s, provenance=args[4]) for s in seeds]
    resets = 0
    while True:
        msg = conn.recv()
        if msg[0] == "step":
            _, t, rear, pr, vesc, po, imu, scan, frac = msg
            out = np.zeros((len(cars), 2))
            codes = np.zeros(len(cars), np.uint8)
            _step_cars(cars, t, rear, pr, vesc, po, imu, scan, frac, out, codes)
            conn.send((out, codes))
        elif msg[0] == "reset":
            for i in np.nonzero(msg[1])[0]:
                resets += 1
                cars[i] = cars[i].fresh(seeds[i] + 7919 * resets)
            conn.send(True)
        elif msg[0] == "timing":
            conn.send([c.timing_ms() for c in cars])
        else:
            conn.close()
            return


class HyuWsEgoDriver:
    """`F1VecEnv.set_ego_driver` adapter: one `HyuWsCar` per ego row, asked through `command_env(env, rows)` every
    step. Reads only what the car has: its scan, VESC odometry, IMU, and its pose through the MCL stand-in (the
    simulator's true pose enters there and nowhere else). Never reads boxes or other cars from the simulator.
    `workers` > 0: the rows' cars live in that many worker processes (a benchmark of many sessions on few cores);
    every row still gets exactly one full stack per cycle, the same as in-process. `state_log`: per step the rows'
    state codes (0 GB_TRACK, 1 TRAILING, 2 STATIC_AVOIDANCE, 3 REACTIVE_RECOVERY), written to HYU_WS_STATE_LOG (.npy)
    at exit when that variable is set, with the stack's timing next to it."""

    needs_speed = False
    stateless = False
    kind = "hyu_ws"

    def __init__(self, env, track_name: str, course_id: Optional[str] = None, race_mode: str = "head_to_head",
                 line: str = "race_day", localization: str = "model", seed: int = 0, record: bool = False,
                 workers: int = 0):
        import os
        from .course import course_of_track, line_for
        self.course_id = course_id or course_of_track(track_name)
        if self.course_id is None:
            raise ValueError(f"HYU_WS: no course for map {track_name!r}")
        self.wpnts, self.sector_params, self.prov = line_for(self.course_id, line, race_mode)
        self.race_mode, self.line_version, self.localization = race_mode, line, localization
        self.seed = int(seed)
        self.rows = None
        self.cars: List[HyuWsCar] = []
        self.workers = int(workers)
        self.record = bool(record) and not self.workers
        self.procs = []
        self.trace: List[dict] = []
        self.state_log: List[np.ndarray] = []
        sim = env.sim
        nom = getattr(getattr(sim, "params", None), "nominal", None) or {}
        self.lr = float(nom.get("lr", 0.17145))
        self.step_ms: List[float] = []
        self.prev_rear = self.prev_odom = None
        self.resets = 0
        self.n = 0
        if os.environ.get("HYU_WS_STATE_LOG"):
            import atexit
            atexit.register(self._dump_states, os.environ["HYU_WS_STATE_LOG"])

    def _dump_states(self, path):
        if not self.state_log:
            return
        np.save(path, np.stack(self.state_log))
        try:
            import json
            json.dump({"timing_ms_per_car": self.timing(), "step_ms_mean": float(np.mean(self.step_ms)),
                       "step_ms_p99": float(np.percentile(self.step_ms, 99)), "rows": self.n, "workers": self.workers},
                      open(path[:-4] + ".timing.json", "w"), indent=1)
        except Exception as exc:
            print(f"[hyu_ws] timing dump failed: {exc}", flush=True)

    def _ensure(self, rows):
        n = int(rows.numel())
        if self.n == n:
            return
        self.n = n
        self.prev_rear = self.prev_odom = None
        args = (self.wpnts, self.sector_params, self.race_mode, self.localization, self.prov)
        if not self.workers:
            self.cars = [HyuWsCar(*args[:4], seed=self.seed + i, provenance=args[4]) for i in range(n)]
            return
        import multiprocessing as mp
        import sys
        import types
        ctx = mp.get_context("spawn")
        self.slices = np.array_split(np.arange(n), self.workers)
        # a spawned child re-runs the parent's __main__ file before unpickling its target; under compbench that file
        # is exam_record.py (runpy), which must not run again. The workers need nothing from __main__: hide it while
        # they start.
        main = sys.modules.get("__main__")
        sys.modules["__main__"] = types.ModuleType("__main__")
        # the child must import this f1sim (a checkout may sit next to an installed one): its folder first on the
        # child's path, both as the interpreter's PYTHONPATH and in the path the parent hands over
        import os
        import f1sim as _pkg
        root = os.path.dirname(os.path.dirname(os.path.abspath(_pkg.__file__)))
        old_pp = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = root + (os.pathsep + old_pp if old_pp else "")
        if not sys.path or sys.path[0] != root:
            sys.path.insert(0, root)
        try:
            for sl in self.slices:
                a, b = ctx.Pipe()
                p = ctx.Process(target=_worker, args=(b, args, [self.seed + int(i) for i in sl]), daemon=True)
                p.start()
                self.procs.append((p, a))
        finally:
            if main is not None:
                sys.modules["__main__"] = main
            if old_pp is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = old_pp

    def reset(self, mask=None) -> None:
        if not self.n:
            return
        m = np.ones(self.n, bool) if mask is None else np.asarray(mask, bool)
        if self.workers:
            for (p, conn), sl in zip(self.procs, self.slices):
                conn.send(("reset", m[sl]))
            for p, conn in self.procs:
                conn.recv()
        else:
            for i in np.nonzero(m)[0]:
                self.resets += 1
                self.cars[i] = self.cars[i].fresh(self.seed + int(i) + 7919 * self.resets)
        if self.prev_rear is not None:
            self.prev_rear[m] = np.nan
            self.prev_odom[m] = np.nan

    def timing(self) -> List[dict]:
        if not self.workers:
            return [c.timing_ms() for c in self.cars]
        out = []
        for p, conn in self.procs:
            conn.send(("timing",))
        for p, conn in self.procs:
            out += conn.recv()
        return out

    def command_env(self, env, rows):
        import torch
        self._ensure(rows)
        lr_ = env.last_result
        t0 = time.perf_counter()
        st = lr_.state[rows, :6].double()
        od = lr_.odom[rows, :5].double()
        have_imu = lr_.imu is not None and lr_.imu.shape[1] > 0
        parts = [st, od] + ([lr_.imu[rows, -1, :].double()] if have_imu else [])
        host = torch.cat(parts, 1).cpu().numpy()
        scan = lr_.scan[rows].float().cpu().numpy()
        t = float(lr_.t)
        R = int(rows.numel())
        rear = np.stack([host[:, 0] - self.lr * np.cos(host[:, 2]), host[:, 1] - self.lr * np.sin(host[:, 2]),
                         host[:, 2]], 1)
        vesc = host[:, 6:11]
        imu = host[:, 11:17] if have_imu else None
        if self.prev_rear is None:
            self.prev_rear, self.prev_odom = rear.copy(), vesc.copy()
        pr = np.where(np.isnan(self.prev_rear), rear, self.prev_rear)
        po = np.where(np.isnan(self.prev_odom), vesc, self.prev_odom)
        dt = float(getattr(env.sim, "dt", 0.025)) or 0.025
        frac = max(0.0, 1.0 - SCAN_DT * (scan.shape[1] - 1) / dt)
        out = np.zeros((R, 2))
        codes = np.zeros(R, np.uint8)
        if self.workers:
            for (p, conn), sl in zip(self.procs, self.slices):
                conn.send(("step", t, rear[sl], pr[sl], vesc[sl], po[sl], None if imu is None else imu[sl], scan[sl],
                           frac))
            for (p, conn), sl in zip(self.procs, self.slices):
                o, cd = conn.recv()
                out[sl], codes[sl] = o, cd
        else:
            _step_cars(self.cars, t, rear, pr, vesc, po, imu, scan, frac, out, codes)
        self.state_log.append(codes)
        if self.record:
            for i, car in enumerate(self.cars):
                L = car.last
                fr = L.get("frenet")
                obs = L.get("obstacles")
                self.trace.append({"t": t, "row": i, "x": host[i, 0], "y": host[i, 1], "yaw": host[i, 2],
                                   "v": host[i, 9], "v_body": host[i, 3], "state": L.get("state"),
                                   "steer": out[i, 0], "speed": out[i, 1],
                                   "s": fr.s if fr is not None else float("nan"),
                                   "d": fr.d if fr is not None else float("nan"), "lap": L.get("lap"),
                                   "lap_completed": L.get("lap_completed"), "last_lap_time": L.get("last_lap_time"),
                                   "mcl_err": tuple(float(e) for e in car.mcl.error()),
                                   "n_static": sum(1 for o in obs.obstacles if o.is_static) if obs is not None else 0,
                                   "n_dynamic": sum(1 for o in obs.obstacles if not o.is_static) if obs is not None else 0,
                                   "local_dev": car.local_deviation() if L.get("state") == C.STATIC_AVOIDANCE else 0.0,
                                   "obs_sd": [(round(o.s_center, 2), round(o.d_center, 2), int(o.is_static))
                                              for o in obs.obstacles] if obs is not None else [],
                                   "sm_diag": getattr(car.sm.diag, "transition_cause", None)})
        self.prev_rear, self.prev_odom = rear, vesc
        self.step_ms.append(1e3 * (time.perf_counter() - t0))
        return torch.as_tensor(out, dtype=torch.float32, device=rows.device)

    def describe(self) -> dict:
        return {"kind": "hyu_ws", "driver": f"HYU_WS {C.COMMIT}", "course": self.course_id, "line": self.prov,
                "race_mode": self.race_mode,
                "localization": ("MCL stand-in: true pose + error model from the race bags" if self.localization == "model"
                                 else "TRUE pose (no localization error)"),
                "perception": "the stack's own detect + tracking on the simulated scan (no simulator obstacle truth)"}


def build_ego(env, spec: dict, track_name: str) -> HyuWsEgoDriver:
    """what compbench / the app call for `{"kind": "hyu_ws", ...}`"""
    o = dict(spec.get("options") or {})
    return HyuWsEgoDriver(env, track_name, course_id=o.get("course"), race_mode=o.get("race_mode", "head_to_head"),
                          line=o.get("line", "race_day"), localization=o.get("localization", "model"),
                          seed=int(o.get("seed", 0)), record=bool(o.get("record", False)),
                          workers=int(o.get("workers", 0)))
