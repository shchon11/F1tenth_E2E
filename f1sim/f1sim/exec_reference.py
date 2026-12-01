"""(12-01) The path training's executor would drive for a plan -- the reference of the model-reference plan follower
(`plan_follow.PlanFollower.command_dr`).

Training runs a plan's command schedule through the car's measured response (`exec_response.CarResponse`, config
`learn/configs/exec_response_la6_curr.json`) onto the kinematic bicycle (`Sim._roll_physics`'s ideal rows). This module is
that executor at its nominal car, as a plain numpy integrator for the rows that get a new plan (once per plan, <= 44
control steps), on the CPU:

  steering  pure delay `steer.cmd_delay` -> the servo PWM's 50 Hz sample-hold (nominal phase) -> first-order servo
            (`servo_tau`) inside its rate (`servo_rate`) -> the linkage's play (`backlash`) -> the tyre / yaw lag on the
            effective steering's tan (`yaw_tau`)      [servo_span at its nominal lambda]
  speed     the plan's speed read `speed.lookahead` ahead on its schedule (a lead past a stop commands the stop) -> pure
            delay -> the set-point ramps -> two first-order loop lags (the loop fills the rolling / drag resistance) ->
            the motor / brake limits of the trained car -> the VESC's release under `speed.zero_release`
  then      the kinematic bicycle about the CoG (params.py's car: lf, lr)

The command stream is what training's env sends: before the plan's observation the previous plan's commands (a warm-up of
`warm` control steps from a steady state at its first command, filling the delays and lags), during its observation delay the
previous plan's next commands, then the plan's own from its index n on (`CarResponse.new_plan` / `on_step`). At the
observation the pose is (0, 0, 0) -- the plan's own frame -- and the speed the plan's start speed (the speed loop's states
moved by the same amount). The same arithmetic as `CarResponse.substep` (`test_exec_reference` checks it against that class at 1 ms).
"""
from __future__ import annotations

import math
import os
from typing import Dict

import numpy as np

CONFIG = os.path.join(os.path.dirname(__file__), "learn", "configs", "exec_response_la6_curr.json")
CDT = 0.025
#: up to this many rows a plan's reference is integrated in plain floats (the app's one or two cars), else numpy
SCALAR_ROWS = 4


def _nominal(cfg: Dict, path: str) -> float:
    o = cfg
    for k in path.split("."):
        o = o[k]
    return float(o["nominal"])


class ExecReference:
    """`__call__(d_stream, v_stream, v0)` -> the executor's path. Streams (n, warm + T): the steering command and the speed
    command (already read ahead) of every control step, the first `warm` before the observation."""

    def __init__(self, config: str = CONFIG, dt: float = 0.0025, warm: int = 4, T: int = 44):
        from .exec_response import load_config
        from .params import Config
        from .randomization import ParamSet
        import torch
        c = load_config(config)
        st, sp = c["steer"], c["speed"]
        self.d_s = _nominal(c, "steer.cmd_delay")
        self.per = float(st["pwm_period"])
        tau_s, rate, tau_y = _nominal(c, "steer.servo_tau"), _nominal(c, "steer.servo_rate"), _nominal(c, "steer.yaw_tau")
        if "servo_span" in st:                                 # the servo / yaw split at the nominal lambda
            lam = float(st["servo_span"]["lambda"]["nominal"])
            f = lambda k: float(st["servo_span"][k][0]) + (float(st["servo_span"][k][1]) - float(st["servo_span"][k][0])) * lam
            tau_s, rate, tau_y = f("servo_tau"), f("servo_rate"), f("yaw_tau")
        self.tau_s, self.rate, self.tau_y = tau_s, rate, tau_y
        self.bl = _nominal(c, "steer.backlash") if "backlash" in st else 0.0
        self.gain, self.trim = _nominal(c, "steer.gain"), _nominal(c, "steer.trim")
        self.d_v, self.r_up, self.r_dn = _nominal(c, "speed.cmd_delay"), _nominal(c, "speed.ramp_up"), _nominal(c, "speed.ramp_down")
        self.tau_v = _nominal(c, "speed.loop_tau")
        self.v_la = float(sp.get("lookahead", 0.0))
        self.v_la_stop = bool(sp.get("lookahead_stop_ok", False))
        self.v_rel = float(sp.get("zero_release", 0.0))
        nom = ParamSet(Config(), 1, "cpu", torch.Generator()).nominal       # the trained car (params.py)
        self.a_max, self.v_switch, self.a_brake = nom["a_max"], nom["v_switch"], nom["a_brake"]
        self.c_roll, self.c_drag, self.s_max = nom["c_roll"], nom["c_drag"], nom["s_max"]
        self.lf, self.lr = nom["lf"], nom["lr"]
        self.L = self.lf + self.lr
        self.dt, self.warm, self.T = float(dt), int(warm), int(T)
        self.sub = int(round(CDT / self.dt))
        assert abs(self.sub * self.dt - CDT) < 1e-9, "dt must divide the control step"
        self.H = int(math.ceil(max(self.d_s, self.d_v) / CDT)) + 2

    def __call__(self, d_stream: np.ndarray, v_stream: np.ndarray, v0: np.ndarray) -> Dict[str, np.ndarray]:
        """-> {x, y, psi, v, r}: (n, T + 1) at the control step boundaries after the observation (index 0 = the observation)"""
        d_stream = np.asarray(d_stream, np.float64); v_stream = np.asarray(v_stream, np.float64)
        n, S = d_stream.shape
        assert S == self.warm + self.T, (S, self.warm, self.T)
        if n <= SCALAR_ROWS:                                   # a car or two (the app): plain floats, ~10x faster than numpy
            rows = [self._scalar(d_stream[i], v_stream[i], float(np.asarray(v0, np.float64).reshape(-1)[i])) for i in range(n)]
            return {k: np.stack([r_[k] for r_ in rows]) for k in ("x", "y", "psi", "v", "r")}
        dt, H = self.dt, self.H
        # steady at the first command and the plan's start speed
        hist = np.zeros((n, H, 2))
        hist[:, :, 0] = d_stream[:, :1]
        hist[:, :, 1] = v_stream[:, :1]
        d0 = d_stream[:, 0] * self.gain + self.trim
        sp = d0.copy(); wh = d0.copy(); hold = d0.copy(); teff = np.tan(d0)
        v = np.asarray(v0, np.float64).copy(); vr = v.copy(); vf = v.copy()
        pwm_t = np.full(n, 0.5 * self.per)
        x = np.zeros(n); y = np.zeros(n); psi = np.zeros(n); r = np.zeros(n)
        out = {k: np.zeros((n, self.T + 1)) for k in ("x", "y", "psi", "v", "r")}
        a_s = min(1.0, dt / max(self.tau_s, 1e-9)); a_y = min(1.0, dt / max(self.tau_y, 1e-9))
        a_v = min(1.0, dt / max(self.tau_v, 1e-9)); lim = self.rate * dt; half = 0.5 * self.bl
        for s in range(S):
            if s == self.warm:                                 # the observation: the plan's frame, the plan's start speed
                x[:] = 0.0; y[:] = 0.0; psi[:] = 0.0
                dv = np.asarray(v0, np.float64) - v             # the speed loop's states moved with it (what is in flight stays)
                v = v + dv; vr = vr + dv; vf = vf + dv
                out["v"][:, 0] = v; out["r"][:, 0] = r
            hist = np.concatenate([np.stack([d_stream[:, s], v_stream[:, s]], 1)[:, None, :], hist[:, :-1]], 1)
            r_sum = np.zeros(n)
            for k in range(self.sub):
                t_sub = (k + 1) * dt
                idx = int(np.clip(math.ceil((self.d_s - t_sub) / CDT - 1e-12), 0, H - 1))
                c_s = hist[:, idx, 0] * self.gain + self.trim
                pwm_t = pwm_t + dt
                edge = pwm_t >= self.per - 1e-9
                pwm_t = np.where(edge, pwm_t - self.per, pwm_t)
                hold = np.where(edge, c_s, hold)
                s0 = sp
                sp = s0 + np.clip((hold - s0) * a_s, -lim, lim)
                sp = np.clip(sp, -self.s_max, self.s_max)
                wh = np.minimum(np.maximum(wh, sp - half), sp + half)
                d_i = np.clip(wh, -self.s_max, self.s_max)
                teff = teff + (np.tan(d_i) - teff) * a_y
                idx_v = int(np.clip(math.ceil((self.d_v - t_sub) / CDT - 1e-12), 0, H - 1))
                c_v = hist[:, idx_v, 1]
                dirn = np.where(np.abs(vr) > 1e-6, np.sign(vr), np.sign(c_v))
                grow = (c_v - vr) * dirn > 0
                rt = np.where(grow, self.r_up, self.r_dn) * dt
                vr = vr + np.clip(c_v - vr, -rt, rt)
                vf = vf + (vr - vf) * a_v
                v_0 = v
                res = self.c_roll * np.tanh(v_0 / 0.05) + self.c_drag * v_0 * np.abs(v_0)
                a_cmd = (vf - v_0) / max(self.tau_v, dt) + res
                a_lim = self.a_max * np.minimum(self.v_switch / np.maximum(np.abs(v_0), 1e-3), 1.0)
                a = np.maximum(np.minimum(a_cmd, a_lim), -self.a_brake)
                res = np.sign(v_0) * np.minimum(np.abs(res), np.abs(v_0) / dt)
                if self.v_rel > 0:
                    rel = np.abs(c_v) < self.v_rel
                    a = np.where(rel, 0.0, a)
                    vr = np.where(rel, v_0, vr); vf = np.where(rel, v_0, vf)
                v = v_0 + (a - res) * dt
                b = np.arctan(self.lr / self.L * teff)
                r = v * np.cos(b) * teff / self.L
                vy = v * np.tan(b)
                pm = psi + 0.5 * r * dt
                x = x + (v * np.cos(pm) - vy * np.sin(pm)) * dt
                y = y + (v * np.sin(pm) + vy * np.cos(pm)) * dt
                psi = psi + r * dt
                r_sum = r_sum + r
            j = s - self.warm + 1
            if j >= 1:
                out["x"][:, j] = x; out["y"][:, j] = y; out["psi"][:, j] = psi; out["v"][:, j] = v
                out["r"][:, j] = r_sum / self.sub
        return out


    def _scalar(self, d_stream, v_stream, v0: float) -> Dict[str, np.ndarray]:
        """`__call__` for one row in plain Python floats: the same arithmetic, the same order"""
        dt, H, S = self.dt, self.H, d_stream.shape[0]
        hist_d = [float(d_stream[0])] * H; hist_v = [float(v_stream[0])] * H
        d0 = float(d_stream[0]) * self.gain + self.trim
        sp = wh = hold = d0; teff = math.tan(d0)
        v = vr = vf = float(v0)
        pwm_t = 0.5 * self.per
        x = y = psi = r = 0.0
        T = self.T
        ox, oy, op, ov, orr = [0.0] * (T + 1), [0.0] * (T + 1), [0.0] * (T + 1), [0.0] * (T + 1), [0.0] * (T + 1)
        a_s = min(1.0, dt / max(self.tau_s, 1e-9)); a_y = min(1.0, dt / max(self.tau_y, 1e-9))
        a_v = min(1.0, dt / max(self.tau_v, 1e-9)); lim = self.rate * dt; half = 0.5 * self.bl
        idx_s = [int(min(max(math.ceil((self.d_s - (k + 1) * dt) / CDT - 1e-12), 0), H - 1)) for k in range(self.sub)]
        idx_v = [int(min(max(math.ceil((self.d_v - (k + 1) * dt) / CDT - 1e-12), 0), H - 1)) for k in range(self.sub)]
        smax, L, lr = self.s_max, self.L, self.lr
        sgn = lambda q: (q > 0) - (q < 0)
        for s in range(S):
            if s == self.warm:
                x = y = psi = 0.0
                dv = float(v0) - v
                v += dv; vr += dv; vf += dv
                ov[0] = v; orr[0] = r
            hist_d = [float(d_stream[s])] + hist_d[:-1]; hist_v = [float(v_stream[s])] + hist_v[:-1]
            r_sum = 0.0
            for k in range(self.sub):
                c_s = hist_d[idx_s[k]] * self.gain + self.trim
                pwm_t += dt
                if pwm_t >= self.per - 1e-9:
                    pwm_t -= self.per
                    hold = c_s
                s0 = sp
                sp = s0 + min(max((hold - s0) * a_s, -lim), lim)
                sp = min(max(sp, -smax), smax)
                wh = min(max(wh, sp - half), sp + half)
                d_i = min(max(wh, -smax), smax)
                teff = teff + (math.tan(d_i) - teff) * a_y
                c_v = hist_v[idx_v[k]]
                dirn = sgn(vr) if abs(vr) > 1e-6 else sgn(c_v)
                rt = (self.r_up if (c_v - vr) * dirn > 0 else self.r_dn) * dt
                vr = vr + min(max(c_v - vr, -rt), rt)
                vf = vf + (vr - vf) * a_v
                v_0 = v
                res = self.c_roll * math.tanh(v_0 / 0.05) + self.c_drag * v_0 * abs(v_0)
                a_cmd = (vf - v_0) / max(self.tau_v, dt) + res
                a_lim = self.a_max * min(self.v_switch / max(abs(v_0), 1e-3), 1.0)
                a = max(min(a_cmd, a_lim), -self.a_brake)
                res = sgn(v_0) * min(abs(res), abs(v_0) / dt)
                if self.v_rel > 0 and abs(c_v) < self.v_rel:
                    a = 0.0; vr = v_0; vf = v_0
                v = v_0 + (a - res) * dt
                b = math.atan(lr / L * teff)
                r = v * math.cos(b) * teff / L
                vy = v * math.tan(b)
                pm = psi + 0.5 * r * dt
                x += (v * math.cos(pm) - vy * math.sin(pm)) * dt
                y += (v * math.sin(pm) + vy * math.cos(pm)) * dt
                psi += r * dt
                r_sum += r
            j = s - self.warm + 1
            if j >= 1:
                ox[j] = x; oy[j] = y; op[j] = psi; ov[j] = v; orr[j] = r_sum / self.sub
        return {"x": np.array(ox), "y": np.array(oy), "psi": np.array(op), "v": np.array(ov), "r": np.array(orr)}


def read_ahead(sched: np.ndarray, k: np.ndarray) -> np.ndarray:
    """`exec_response._read_ahead` in numpy: (n,) the schedule (n, C) at fractional index k, linear, clamped to its ends"""
    C = sched.shape[1]
    k = np.clip(k, 0.0, C - 1.0)
    i0 = np.minimum(np.floor(k).astype(np.int64), C - 1)
    i1 = np.minimum(i0 + 1, C - 1)
    w = k - i0
    rows = np.arange(sched.shape[0])
    return sched[rows, i0] * (1 - w) + sched[rows, i1] * w
