"""Where the HYU_WS car thinks it is. The stack localises with its own MCL (`perception/monte_carlo_localization`,
beam model, 3000 particles, ray LUT); that MCL is NOT ported. In its place:

  mode "model" (default): the simulator's true pose of base_link (the rear axle) plus an error process estimated from
      the team's race bags (`library/drivers/hyu_ws/mcl_error_model.yaml`: how the bag's /pf/pose/odom differed from a
      scan-to-map match, per axis of the car frame, as a first-order Gauss-Markov process with a bias, plus occasional
      re-localisation kicks, through the MCL's per-frame output limiter).
  mode "true": the simulator's true pose, nothing added (label it as such).

`/car_state/odom` (what car_state relays from /pf/pose/odom) carries this pose and a twist made like the MCL's: the
pose difference smoothed by an EMA (alpha 0.3) -- the noisy speed the bags show (car_state vx minus wheel speed: std
0.43-0.58 m/s, 08-26/27).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from . import common as C


def load_model(path: Optional[str] = None) -> dict:
    import yaml
    with open(path or C.lib_path("mcl_error_model.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


class MclStandIn:
    """One car. `pose(t, x, y, yaw)` with the TRUE base_link pose -> the pose the stack gets (map frame)."""

    def __init__(self, mode: str = "model", seed: int = 0, model: Optional[dict] = None):
        if mode not in ("model", "true"):
            raise ValueError(f"localization mode {mode!r}")
        self.mode = mode
        self.m = model or load_model()
        g = self.m["gauss_markov"]
        self.sig = np.array([g["along"]["sigma_m"], g["lateral"]["sigma_m"], g["yaw"]["sigma_rad"]])
        self.tau = np.array([g["along"]["tau_s"], g["lateral"]["tau_s"], g["yaw"]["tau_s"]])
        self.bias = np.array([g["along"]["bias_m"], g["lateral"]["bias_m"], g["yaw"]["bias_rad"]])
        j = self.m["jumps"]
        self.j_rate, self.j_sig = float(j["rate_per_s"]), np.array([j["sigma_m"], j["sigma_m"], j["sigma_rad"]])
        lim = self.m["limiter"]
        self.lim = np.array([lim["max_step_m"], lim["max_step_m"], lim["max_step_rad"]])
        self.alpha = float(self.m.get("car_state_twist_ema_alpha", 0.3))
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        self.e = self.rng.normal(0.0, 1.0, 3) * self.sig if self.mode == "model" else np.zeros(3)
        self.e_out = self.e.copy()
        self.t = None
        self.prev = None           # last published (t, x, y, yaw)
        self.v = np.zeros(3)       # EMA twist (vx, vy body, wz)

    def error(self) -> np.ndarray:
        """the error now (along, lateral, yaw) incl. bias -- for figures"""
        return self.e_out + (self.bias if self.mode == "model" else 0.0)

    def _advance(self, t: float) -> None:
        if self.mode != "model":
            return
        if self.t is None:
            self.t = t
            return
        dt = max(t - self.t, 0.0)
        self.t = t
        if dt <= 0:
            return
        a = np.exp(-dt / self.tau)
        self.e = self.e * a + self.sig * np.sqrt(1.0 - a * a) * self.rng.normal(0.0, 1.0, 3)
        if self.rng.random() < 1.0 - math.exp(-self.j_rate * dt):
            self.e = self.e + self.rng.normal(0.0, 1.0, 3) * self.j_sig
        # the MCL's output limiter: the published estimate moves at most this much per frame beyond the odometry
        frames = max(dt * float(self.m.get("publish_rate_hz", 50.0)), 1.0)
        self.e_out = self.e_out + np.clip(self.e - self.e_out, -self.lim * frames, self.lim * frames)

    def pose(self, t: float, x: float, y: float, yaw: float) -> Tuple[float, float, float]:
        self._advance(t)
        if self.mode != "model":
            return x, y, yaw
        ea, el, ey = self.error()
        c, s = math.cos(yaw), math.sin(yaw)
        return x + c * ea - s * el, y + s * ea + c * el, float(C.wrap_angle(yaw + ey))

    def apply(self, x: float, y: float, yaw: float) -> Tuple[float, float, float]:
        """the CURRENT error applied to another true pose (the laser at scan start, a TF lookup in the past)"""
        if self.mode != "model":
            return x, y, yaw
        ea, el, ey = self.error()
        c, s = math.cos(yaw), math.sin(yaw)
        return x + c * ea - s * el, y + s * ea + c * el, float(C.wrap_angle(yaw + ey))

    def car_state_odom(self, t: float, x: float, y: float, yaw: float) -> C.Odom:
        """`/car_state/odom` from a published pose: twist = EMA of the pose difference in the body frame"""
        if self.prev is not None and t > self.prev[0]:
            dt = t - self.prev[0]
            dx, dy = (x - self.prev[1]) / dt, (y - self.prev[2]) / dt
            dyaw = float(C.wrap_angle(yaw - self.prev[3])) / dt
            c, s = math.cos(yaw), math.sin(yaw)
            raw = np.array([c * dx + s * dy, -s * dx + c * dy, dyaw])
            self.v = self.alpha * raw + (1.0 - self.alpha) * self.v
        self.prev = (t, x, y, yaw)
        return C.Odom(t, x, y, yaw, float(self.v[0]), float(self.v[1]), float(self.v[2]), "map")
