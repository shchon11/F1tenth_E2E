"""Following a `plan_steps` plan in time (11-08, the user: "제어기를 예측가능하게끔"). A choice of the simulator app's
real-car mode and of the rules exam (12-01); MAP is their default.

What a plan is: every 0.1 s the policy outputs a 1 s plan of 10 time-stamped points and their speeds; RL optimises only its
first 0.1 s, the rest is the policy's forecast. Training runs the plan's command schedule through the car's measured
response with no tracking controller (`exec_response`, config `learn/configs/exec_response_la6_curr.json`), and the plan's
clock starts at its observation (the scan the policy saw). So what a plan MEANS to the policy is the path that executor
drives for it -- which lags the plan's own points.

Model-reference tracking (12-01 night, `command_dr`; the coordinator's redesign after the lead law below hit walls):
  reference    at each plan's arrival, the path training's executor would drive for it (`exec_reference.ExecReference`:
               la6 at its nominal car, the plan's command schedule from its observation with the previous plan's commands
               before it and inside its observation delay, as training's env sends them): pose, speed, yaw rate on the
               control grid
  feedforward  that same command schedule, at the same times training sends it: the plan's steering command of the
               control step (`plan_steps.roll`'s cmd_d) and the speed read `speed_lead` (0.24 s) ahead on its speed schedule
               (a lead past a stop commands the stop) -- no extra lead, no lag inversion: the car's own delays play the
               modelled ones. Plus the understeer allowance: MAP's steering table for this car minus the kinematic steering
               (what the kinematic training car lacks), through a first-order lag `slow_tau`
  feedback     lateral and heading error to the REFERENCE at this control step (not to the plan's points), the speed error
               to the reference speed, the gyro's yaw rate against the reference's -- `k_lat`, `k_head`, `k_v`, `k_yaw`
  time origin  `set_plan(k0=n)`: a plan that reaches the follower n control steps after its scan starts its clock at n
               (`server/obs_delay.FollowerDelay`); its reference includes those n steps of the previous plan
  car state    what a real car has (`observe` every control step): the pose since the plan's observation, dead-reckoned
               by the follower from the measured wheel speed and the gyro's mean yaw rate over each step, compared at the
               rear axle (the wheel speed moves the rear axle along the heading, as the kinematic reference's does)
  calibration  `to_car`: the servo's trim and gain and the VESC's speed gain, as MAP's commands go
Gains `K_*` / `SLOW_TAU`: tuned on closed-loop replanned sequences on the competition car's physics
(`docs/research/plan-output-2026-11-01/tools/follow_room.py`), see `TUNING`. Held-out sequences, the true CoG against the
reference of the plan in effect, lateral RMS / p95 [cm], this law vs MAP: sustained curves 2.43 / 4.83 vs 2.67 / 5.80, dodges
0.67 / 1.66 vs 0.96 / 2.47, S-bends 1.50 / 3.09 vs 1.88 / 3.99; yaw wobble 26.5 deg/s vs 34.5 (training's executor 27.4).
Its rules-exam check (comp_car_map08x23, 32 sessions x 90 s) did NOT pass -- wall contacts scan31b u475 292 (160 hard, the
outside of turns) against MAP's 54, p1a3cr u400 16 (slow inside scrapes) against 2. Not the default. Note scan31b was trained
with the plan executed exactly, not through la6's response: for it this reference is not what its plans meant.

The lead law (5b7fd37d, `command` / legacy): the plan's steering read at now + `delay` + h/2 plus `servo_tau` x its rate,
error to the plan's own points. Its rules-exam check (comp_car_map08x23, 32 sessions x 90 s): scan31b u475 wall contacts
161-278 against MAP's 54 (outside of turns), p1a3cr u400 20 against 2 -- pulling onto the plan's lag-free points moves the
car away from the path the policy learned, and with that pull tuned to 0 it drifted out in every sustained corner.
`plan_mpc.PlanMPC` falls back on the 11-10 form of that law with its own constants."""
import json
import math
import os

import torch

from . import plan_steps as PS

#: [s] the steering's measured pure delay (exec_response_la6_curr steer.cmd_delay nominal 0.027) + half the servo PWM
#: period (0.020 s / 2 = the mean wait for the next pulse; the executor models the wait separately, 0-20 ms)
STEER_DELAY = 0.027 + 0.5 * 0.020
#: [s] the servo's first-order lag (exec_response_la6_curr steer.servo_tau nominal; servo_span lambda nominal 0)
SERVO_TAU = 0.03
#: [s] the speed command's read-ahead on the plan (exec_response_la6_curr speed.lookahead: delay 0.05 + 2 x 0.097 loop lag)
SPEED_LEAD = 0.24
#: the model-reference law's feedback gains and the understeer allowance's lag (`TUNING`)
K_LAT = 0.855
K_HEAD = 0.283
K_V = 0.709
K_YAW = 1.06
SLOW_TAU = 0.319
#: where the gains come from
TUNING = ("12-01 night, follow_room.py: Nelder-Mead (120 evaluations, from 1 / 0.5 / 0.5 / 0 / 0.2) on half of 124 closed-loop "
          "4 s replanned sequences (sustained curves 60-90 % of the limit, dodges, S-bends, speed ramps at 3-6 m/s; groups "
          "alternate, mirrors together) on comp_car_map08x23, objective = per-class (RMS + p95) lateral + 0.5 x longitudinal "
          "deviation of the true CoG from the plan in effect's reference, + 0.2 cm per deg/s of yaw wobble over training's "
          "executor")
#: the reference's horizon after a plan's observation [control steps] and its warm-up before it
REF_T = 44
REF_WARM = 4
#: the response config the constants come from (the one training uses)
RESPONSE_CONFIG = os.path.join(os.path.dirname(__file__), "learn", "configs", "exec_response_la6_curr.json")


def response_constants(path: str = RESPONSE_CONFIG) -> dict:
    """{delay, servo_tau, speed_lead} of an exec_response config's nominal car -- what this module's constants are"""
    with open(path) as f:
        c = json.load(f)
    st = c["steer"]
    tau = float(st["servo_tau"]["nominal"])
    if "servo_span" in st:                                   # the servo's lag between two ends at the nominal lambda
        sp = st["servo_span"]
        lam = float(sp["lambda"]["nominal"])
        a, b = (float(x) for x in sp["servo_tau"])
        tau = a + (b - a) * lam
    return {"delay": float(st["cmd_delay"]["nominal"]) + 0.5 * float(st["pwm_period"]), "servo_tau": tau,
            "speed_lead": float(c["speed"].get("lookahead", 0.0))}


class PlanFollower:
    """(steering, speed) commands for `n` rows from their current plans. Every control step: `observe(v, r)` (the car's
    measurements), at a plan's arrival `set_plan(rows, x, y, psi, v, delta, k0, origin=pose() at its observation)` (the
    dense poses of `plan_steps.roll` and its `v` / `delta`, (n_r, N SUB + 1)), then `command_dr()` returns (n, 2), stepping
    each row's clock. The old form: `set_plan` with world poses and `command(state)`."""

    def __init__(self, n: int, device, motor_tau: float = 0.20, servo_tau: float = SERVO_TAU, delay: float = STEER_DELAY,
                 k_v: float = K_V, k_lat: float = K_LAT, k_head: float = K_HEAD, s_max: float = 0.4189,
                 lut=None, grip: int = 0, wheelbase: float = 0.3302, ff_window: float = 0.0, slow_tau: float = SLOW_TAU,
                 k_yaw: float = K_YAW, speed_lead: float = SPEED_LEAD, lr: float = 0.17145):
        self.n, self.device = n, device
        self.h = PS.DT / PS.SUB
        self.motor_tau, self.servo_tau, self.delay = motor_tau, servo_tau, delay
        self.k_v, self.k_lat, self.k_head, self.s_max = k_v, k_lat, k_head, s_max
        # MAP's steering table (11-09): the plan's steering is the kinematic bicycle's; the car understeers (at 7 m/s it
        # turns 30 % of that), so the feedforward is the table's steering for the plan's curvature, as MAP's is
        self.lut, self.grip, self.L = lut, grip, wheelbase
        self.lr = float(lr)
        # 11-10 (the user: the car wobbles more and more, "제어기좀 똑바로 만들어라"): the table is steep near the tyres' limit, so
        # its input taken from the plan's instant (each new plan's small jitter) came out several times larger -- 4.3 deg per
        # 0.1 s of steering against 0.84 for the plan driven exactly, 1.1 with the table off (u300). ff_window > 0: the
        # table reads the plan's MEAN lateral-acceleration demand over [effect time, + ff_window] (the smooth part), no lead
        # term on its output (the window already looks ahead); the feedback takes up the rest
        self.ff_window = float(ff_window)
        # slow_tau > 0 (11-10, the averaged table input cost 6x the hard wall hits -- the mean of a steep table's input
        # under-steers the apex): the table is the STEADY-STATE steering for a turn; the tyres do not follow a fast
        # change with that gain. So the command = the plan's own (kinematic) steering, fast changes and all, + the table's
        # extra over it (the understeer allowance) followed through a first-order lag of slow_tau -- turn-in starts at once,
        # the allowance builds as the tyre force does, and a held turn gets the table's full value. Servo lead on the fast
        # part only (the plan's own rate)
        self.slow_tau = float(slow_tau)
        # k_yaw > 0 (11-10: the console wobble is a yaw oscillation -- 60 deg/s against 19 for the plan driven exactly, and
        # filtering the table's input either way only traded it for wall hits): damping on the yaw rate the gyro measures,
        # steer += k_yaw x (L / v) x (the plan's yaw rate now - the car's) -- the kinematic steering per unit yaw rate, so
        # k_yaw = 1 takes a whole overshoot back in one step's worth of steering
        self.k_yaw = float(k_yaw)
        # (12-01) the speed read this far ahead on the plan's command schedule, as training's executor reads it; 0 = the old
        # law (the plan's speed + motor_tau x its acceleration at the command's landing)
        self.speed_lead = float(speed_lead)
        self.extra_lp = torch.zeros(n, device=device)
        m = PS.N_STEP * PS.SUB + 1
        z = lambda: torch.zeros(n, m, device=device)
        self.X, self.Y, self.PSI, self.V, self.D = z(), z(), z(), z(), z()
        self.k = torch.zeros(n, dtype=torch.long, device=device)      # control steps since each row's plan's observation
        # a plan that knows the control delay (`plan_steps3`) carries its own commands: sent as they are, the feedback on top
        self.CD = torch.zeros(n, m - 1, device=device); self.CV = torch.zeros(n, m - 1, device=device)
        self.has_cmd = False
        # (12-01) the plan's speed schedule (`plan_steps.roll`'s cmd_v: the mean speed over each control step) and each row's
        # plan origin in the odometry frame (x, y, yaw at the plan's observation; `command_odom`)
        self.SV = torch.zeros(n, m - 1, device=device)
        self.O = torch.zeros(n, 3, device=device)
        # (12-01) the follower's own dead reckoning (x, y, yaw of the rear axle's motion) from what the car measures
        # (`observe`): the wheel speed and the gyro's yaw rate
        self.dr = torch.zeros(n, 3, device=device)
        self.v_meas = torch.zeros(n, device=device)
        self.r_meas = torch.zeros(n, device=device)
        self._v_prev = None
        # (12-01 night) the model-reference law: each row's plan steering schedule (cmd_d), whether it has had a plan, and the
        # reference -- the path training's executor drives for its plan in effect (x, y, psi, speed, yaw rate; index = control
        # steps since the plan's observation)
        self.CS = torch.zeros(n, m - 1, device=device)
        self.has_plan = torch.zeros(n, dtype=torch.bool, device=device)
        zr = lambda: torch.zeros(n, REF_T + 1, device=device)
        self.RX, self.RY, self.RPSI, self.RV, self.RR = zr(), zr(), zr(), zr(), zr()
        self._xref = None

    def set_plan(self, rows, x, y, psi, v, delta, cmd_d=None, cmd_v=None, k0=0, origin=None) -> None:
        """`k0` (scalar or (n_r,)): control steps between the plan's observation (its t = 0) and now -- the observation
        delay it spent before reaching the follower. `origin` (n_r, 3): the follower's dead-reckoned pose (`pose()`) at the
        observation, for `command_dr`; x / y / psi are then in the plan's own frame (`plan_steps.roll`). Without it they are
        in the frame of the state `command` is given (the world)."""
        v = v.float().to(self.V.device)
        delta = delta.float().to(self.V.device)
        if origin is not None:
            self._reference(rows, v, delta, k0)                  # before the previous plan's schedule is overwritten
        self.X[rows], self.Y[rows], self.PSI[rows] = x.float(), y.float(), psi.float()
        self.V[rows], self.D[rows] = v, delta
        self.SV[rows] = 0.5 * (v[:, :-1] + v[:, 1:])
        self.CS[rows] = 0.5 * (delta[:, :-1] + delta[:, 1:])
        self.has_plan[rows] = True
        if cmd_d is not None:
            self.CD[rows], self.CV[rows] = cmd_d.float(), cmd_v.float()
            self.has_cmd = True
        if origin is not None:
            self.O[rows] = origin.float().to(self.O.device)
        self.k[rows] = k0 if not torch.is_tensor(k0) else k0.to(self.k.device).long()

    def _stream(self, CS, SV, idx):
        """the commands training's env sends at schedule indices idx (n, S): the steering command and the speed read
        `speed_lead` ahead (`exec_response.CarResponse.on_step`, the stop rule)"""
        from .exec_response import _read_ahead
        C = CS.shape[1]
        ic = idx.clamp(0, C - 1)
        d = CS.gather(1, ic)
        n, S = idx.shape
        kr = (idx.float() + self.speed_lead / self.h).reshape(-1)
        rep_ = lambda A: A[:, None, :].expand(n, S, C).reshape(n * S, C)
        v_la = _read_ahead(rep_(SV), kr).reshape(n, S)
        v_now = SV.gather(1, ic)
        v_la = torch.where(torch.sign(v_la) * torch.sign(v_now) < 0, torch.zeros_like(v_la), v_la)
        return d, v_la

    def _reference(self, rows, v, delta, k0) -> None:
        """the path training's executor drives for the new plans of `rows` (`exec_reference`), from their observation: the
        previous plan's commands before it (warm-up) and for its k0 delayed steps, then the plan's own from index k0"""
        from .exec_reference import ExecReference
        if self._xref is None:
            self._xref = ExecReference(warm=REF_WARM, T=REF_T)
        dev = self.V.device
        ri = torch.arange(self.n, device=dev)[rows]
        n = int(ri.numel())
        if n == 0:
            return
        k0t = (k0.to(dev).long() if torch.is_tensor(k0) else torch.full((n,), int(k0), dtype=torch.long, device=dev)).reshape(n)
        CSn = 0.5 * (delta[:, :-1] + delta[:, 1:]); SVn = 0.5 * (v[:, :-1] + v[:, 1:])
        first = ~self.has_plan[ri]
        CSp = torch.where(first[:, None], CSn, self.CS[ri]); SVp = torch.where(first[:, None], SVn, self.SV[ri])
        k_obs = torch.where(first, torch.zeros_like(k0t), self.k[ri] - k0t)          # the previous plan's clock at the observation
        s = torch.arange(-REF_WARM, REF_T, device=dev)[None, :]
        prev = s < k0t[:, None]
        dp, vp = self._stream(CSp, SVp, k_obs[:, None] + s)
        dn, vn = self._stream(CSn, SVn, s.clamp(min=0).expand(n, -1))
        d_st = torch.where(prev, dp, dn); v_st = torch.where(prev, vp, vn)
        # a row's first plan: before it the car stands steady at the plan's start (its start steering and speed)
        pre = first[:, None] & (s < 0)
        d_st = torch.where(pre, delta[:, :1].expand_as(d_st), d_st); v_st = torch.where(pre, v[:, :1].expand_as(v_st), v_st)
        out = self._xref(d_st.double().cpu().numpy(), v_st.double().cpu().numpy(), v[:, 0].double().cpu().numpy())
        t_ = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
        self.RX[ri], self.RY[ri], self.RPSI[ri] = t_(out["x"]), t_(out["y"]), t_(out["psi"])
        self.RV[ri], self.RR[ri] = t_(out["v"]), t_(out["r"])

    def reset_rows(self, rows) -> None:
        """a restarted episode: the understeer allowance's lag starts from nothing, the speed's trapezoid from now"""
        self.extra_lp[rows] = 0.0
        self.has_plan[rows] = False                               # the next plan starts its reference from a standing start
        if self._v_prev is not None:
            self._v_prev[rows] = self.v_meas[rows]

    def observe(self, v: torch.Tensor, r: torch.Tensor) -> None:
        """once per control step, before `set_plan` / `command_dr`: the step that just ended as the car measured it -- v (n,)
        the wheel speed now (the VESC's), r (n,) the gyro's mean yaw rate over the step. Moves the follower's own dead
        reckoning on: the yaw by r h, the position by the step's mean wheel speed along the mean heading (the rear axle: the
        wheel speed is the driven axle's, along the heading)"""
        v = v.to(self.dr.device).float(); r = r.to(self.dr.device).float()
        vp = v if self._v_prev is None else self._v_prev
        yaw0 = self.dr[:, 2]
        ym = yaw0 + 0.5 * r * self.h
        vm = 0.5 * (vp + v)
        self.dr = torch.stack([self.dr[:, 0] + vm * torch.cos(ym) * self.h, self.dr[:, 1] + vm * torch.sin(ym) * self.h,
                               torch.remainder(yaw0 + r * self.h + math.pi, 2 * math.pi) - math.pi], 1)
        self._v_prev = v.clone()
        self.v_meas, self.r_meas = v, r

    def pose(self) -> torch.Tensor:
        """(n, 3) the dead-reckoned pose now: a plan observed now takes it as its `origin`"""
        return self.dr.clone()

    def _at(self, A: torch.Tensor, f: torch.Tensor):
        """the value and the slope of each row's dense profile A at fractional grid index f (clamped to the plan)"""
        last = A.shape[1] - 1
        f = f.clamp(0.0, float(last))
        i0 = f.floor().long().clamp(max=last - 1)
        w = (f - i0.float())[:, None]
        a0 = A.gather(1, i0[:, None]); a1 = A.gather(1, (i0 + 1)[:, None])
        val = (a0 * (1 - w) + a1 * w)[:, 0]
        slope = ((a1 - a0)[:, 0] / self.h)
        past = f >= float(last)                                        # beyond the plan's end: hold, no rate
        return val, torch.where(past, torch.zeros_like(slope), slope)

    def _mean_on(self, A: torch.Tensor, f0: torch.Tensor, n_w: int) -> torch.Tensor:
        """each row's mean of the dense profile A over grid indices f0 .. f0 + n_w (clamped to the plan)"""
        last = A.shape[1] - 1
        idx = (f0.round().long()[:, None] + torch.arange(n_w + 1, device=A.device)[None, :]).clamp(0, last)
        return A.gather(1, idx).mean(1)

    def _table_steer(self, d_kin: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """the steering the car needs for the curvature the kinematic steering d_kin means, at speed v (MAP's table;
        below 0.5 m/s, the table's first column, the kinematic one)"""
        acc = v * v * torch.tan(d_kin) / self.L
        g = torch.full_like(v, self.grip, dtype=torch.long)
        d = self.lut.lookup(acc, v.abs().clamp_min(0.5), g, interp="linear")
        slow = v.abs() < 0.5
        return torch.where(slow, d_kin, torch.nan_to_num(d, nan=0.0)).clamp(-self.s_max, self.s_max)

    def lead_speed(self, kf: torch.Tensor) -> torch.Tensor:
        """(12-01) the plan's speed command read `speed_lead` ahead on its schedule at control step kf (since the plan's
        observation), as `exec_response.CarResponse.on_step` reads it: linear between control steps, the last command past
        the plan's end, a lead that crosses a stop (0) into the other direction commands the stop"""
        from .exec_response import _read_ahead
        v_la = _read_ahead(self.SV, kf + self.speed_lead / self.h)
        kc = kf.long().clamp(0, self.SV.shape[1] - 1)[:, None]
        v_now = self.SV.gather(1, kc)[:, 0]
        return torch.where(torch.sign(v_la) * torch.sign(v_now) < 0, torch.zeros_like(v_la), v_la)

    def command(self, st: torch.Tensor) -> torch.Tensor:
        """st (n, >= 4): x, y, yaw, vx[, vy, yaw rate] in the frame of the plan's poses. (n, 2) steering [rad], speed [m/s]."""
        return self._command(st[:, 0], st[:, 1], st[:, 2], st[:, 3], st[:, 5] if st.shape[1] > 5 else None, rear=False)

    def rel_pose(self) -> torch.Tensor:
        """(n, 3) the rear axle's pose in each row's plan frame: its start there (-lr, 0) + the dead-reckoned motion since
        the plan's observation (`origin`)"""
        c, s = torch.cos(self.O[:, 2]), torch.sin(self.O[:, 2])
        dx, dy = self.dr[:, 0] - self.O[:, 0], self.dr[:, 1] - self.O[:, 1]
        return torch.stack([c * dx + s * dy - self.lr, -s * dx + c * dy, self.dr[:, 2] - self.O[:, 2]], 1)

    def ref_now(self) -> torch.Tensor:
        """(n, 5) the reference at each row's clock now: x, y, psi (CoG, the plan's frame), speed, yaw rate"""
        kr = self.k.clamp(0, REF_T)[:, None]
        g = lambda A: A.gather(1, kr)[:, 0]
        return torch.stack([g(self.RX), g(self.RY), g(self.RPSI), g(self.RV), g(self.RR)], 1)

    def command_dr(self) -> torch.Tensor:
        """(n, 2) steering [rad], speed [m/s], the model-reference law: the plan's command schedule as training sends it +
        the understeer allowance + feedback to the reference (the path training's executor drives for the plan) from the
        car's own measurements (`observe`), at the rear axle"""
        p = self.rel_pose()
        ref = self.ref_now()
        kc = self.k.clamp(0, self.CS.shape[1] - 1)[:, None]
        c_d = self.CS.gather(1, kc)[:, 0]
        v_r = ref[:, 3]
        if self.lut is not None:
            extra = self._table_steer(c_d, v_r) - c_d
            a = 1.0 if self.slow_tau <= 0 else min(1.0, self.h / self.slow_tau)
            self.extra_lp += a * (extra - self.extra_lp)
        x_r = ref[:, 0] - self.lr * torch.cos(ref[:, 2])            # the reference's rear axle
        y_r = ref[:, 1] - self.lr * torch.sin(ref[:, 2])
        ex, ey = p[:, 0] - x_r, p[:, 1] - y_r
        e_lat = -torch.sin(ref[:, 2]) * ex + torch.cos(ref[:, 2]) * ey       # + = the car is left of the reference
        e_head = torch.remainder(p[:, 2] - ref[:, 2] + math.pi, 2 * math.pi) - math.pi
        sgn = torch.where(v_r < 0, -torch.ones_like(v_r), torch.ones_like(v_r))
        steer = c_d + self.extra_lp - sgn * (self.k_lat * e_lat + self.k_head * e_head)
        if self.k_yaw > 0:
            steer = steer + sgn * self.k_yaw * self.L / self.v_meas.abs().clamp_min(1.0) * (ref[:, 4] - self.r_meas)
        speed = self.lead_speed(self.k.float()) + self.k_v * (v_r - self.v_meas)
        self.k += 1
        return torch.stack([steer.clamp(-self.s_max, self.s_max), speed], 1)

    def _command(self, x, y, yaw, v, r, rear: bool) -> torch.Tensor:
        kf = self.k.float()
        f_lead = kf + (self.delay + 0.5 * self.h) / self.h
        v_ff, a_ff = self._at(self.V, f_lead)
        d_ff, w_ff = self._at(self.D, f_lead)
        if self.lut is not None and self.slow_tau > 0:
            extra = self._table_steer(d_ff, v_ff) - d_ff
            self.extra_lp += min(1.0, self.h / self.slow_tau) * (extra - self.extra_lp)
            d_ff = (d_ff + self.extra_lp).clamp(-self.s_max, self.s_max)
        elif self.lut is not None and self.ff_window > 0:
            n_w = max(1, int(round(self.ff_window / self.h)))
            acc_m = self._mean_on(self.V * self.V * torch.tan(self.D) / self.L, f_lead, n_w)
            v_m = self._mean_on(self.V, f_lead, n_w)
            g = torch.full_like(v_m, self.grip, dtype=torch.long)
            d_t = self.lut.lookup(acc_m, v_m.abs().clamp_min(0.5), g, interp="linear")
            d_ff = torch.where(v_m.abs() < 0.5, d_ff, torch.nan_to_num(d_t, nan=0.0)).clamp(-self.s_max, self.s_max)
            w_ff = torch.zeros_like(d_ff)
        elif self.lut is not None:
            d_ff, w_ff = self._table_steer(d_ff, v_ff), (self._table_steer(d_ff + w_ff * self.h, v_ff + a_ff * self.h)
                                                       - self._table_steer(d_ff, v_ff)) / self.h
        # the error to where the plan is now, in the plan's frame
        x_p, _ = self._at(self.X, kf); y_p, _ = self._at(self.Y, kf); psi_p, r_p = self._at(self.PSI, kf)
        v_p, _ = self._at(self.V, kf)
        if rear:                                                       # the plan's rear axle (odometry's point)
            x_p = x_p - self.lr * torch.cos(psi_p)
            y_p = y_p - self.lr * torch.sin(psi_p)
        ex, ey = x - x_p, y - y_p
        e_lat = -torch.sin(psi_p) * ex + torch.cos(psi_p) * ey          # + = the car is left of the plan
        e_head = torch.remainder(yaw - psi_p + math.pi, 2 * math.pi) - math.pi
        sgn = torch.where(v_p < 0, -torch.ones_like(v_p), torch.ones_like(v_p))   # backwards, steering turns the other way
        if self.k_yaw > 0 and r is not None:
            yaw_damp = self.k_yaw * self.L / v.abs().clamp_min(1.0) * (r_p - r)
        else:
            yaw_damp = torch.zeros_like(e_lat)
        if self.has_cmd:
            kc = self.k.clamp(max=self.CD.shape[1] - 1)[:, None]
            speed = self.CV.gather(1, kc)[:, 0] + self.k_v * (v_p - v)
            steer = self.CD.gather(1, kc)[:, 0] - sgn * (self.k_lat * e_lat + self.k_head * e_head)
        else:
            if self.speed_lead > 0:
                speed = self.lead_speed(kf) + self.k_v * (v_p - v)
            else:
                speed = v_ff + self.motor_tau * a_ff + self.k_v * (v_p - v)
            steer = d_ff + self.servo_tau * w_ff - sgn * (self.k_lat * e_lat + self.k_head * e_head) + sgn * yaw_damp
        self.k += 1
        return torch.stack([steer.clamp(-self.s_max, self.s_max), speed], 1)


def to_car(env, rows: torch.Tensor, cmd: torch.Tensor) -> torch.Tensor:
    """(steering, speed) commands meant for the car -> what goes to its servo / VESC, through the car's calibration as MAP's
    commands go (`GymEnv.tracker_cal`: the servo's trim and gain, the VESC's speed gain, measured once). 11-09: sent raw,
    the simulator's trim error (+-0.03 rad) bent every plan 40-70 cm off in 1 s at 4 m/s."""
    cal = getattr(env, "tracker_cal", None)
    if cal is None:
        return cmd
    c = cal[rows]
    return torch.stack([((cmd[:, 0] - c[:, 0]) / c[:, 1]).clamp(-float(env.s_max), float(env.s_max)), cmd[:, 1] / c[:, 2]], 1)
