"""직진 부근: 추종기가 바라는 횡가속 -> 바퀴 각(조향표 -> env 보정 -> 서보), 고치기 전(조향표에 서보 이득·트림) / 고친 뒤(이득 1·트림 0)."""
import os, sys, types
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from f1sim import map_controller as M
from f1sim.profiles.loader import config_from_profile
from f1sim.server.engine import _neutral_lut
nominal, wheel, dt = M.config_nominal(config_from_profile("default_comp_car_pre_place"))
sim = types.SimpleNamespace(params=types.SimpleNamespace(nominal=nominal), wheel_model=wheel, dt=dt, state=torch.zeros(1, 8))
g, b = nominal["steer_gain"], nominal["steer_bias"]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, v in zip(axs, (3.0, 6.0)):
    a = torch.linspace(-1.5, 1.5, 601)
    for lut, name, ls in ((M.nominal_lut(sim, device="cpu"), "before: table with servo gain/trim (double)", "-"),
                          (_neutral_lut(sim, device="cpu"), "after: table with gain 1, trim 0", "-")):
        raw = lut.lookup(a, torch.full_like(a, v), torch.full_like(a, M.GRIP_LEVELS.index(1.0), dtype=torch.long))
        w = g * ((raw - b) / g) + b
        ax.plot(a.numpy(), np.degrees(w.numpy()), ls, label=name)
    ax.axhline(0, color="0.7", lw=0.5); ax.axvline(0, color="0.7", lw=0.5)
    ax.set_title(f"{v:.0f} m/s"); ax.set_xlabel("requested lateral accel [m/s^2]"); ax.set_ylabel("wheel angle [deg]")
axs[0].legend(fontsize=8)
fig.tight_layout()
out = "/home/shchon11/F1tenth_E2E/docs/pm/sim-m3-2026-11-29/lutfix/steer_step.png"
fig.savefig(out, dpi=110); print(out)
