"""MAP 조향표 조회: 요구 횡가속 -> 바퀴 각(env 가 서보 보정을 되돌린 뒤 = MAP 출력 그대로), 5 m/s. 옛 차 / 새 프로필 / 새 프로필을
서보 보정 없이 만든 표. -> figs/map_lut_relay.png"""
import sys
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from f1sim import map_controller as M
from f1sim.params import Config
from f1sim.profiles.loader import config_from_profile, load_profile

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
a = torch.linspace(-3, 3, 601)
fig, ax = plt.subplots(figsize=(7, 4.5))
new = config_from_profile(load_profile("default_comp_car_pre_place"))
for lab, cfg, calib in (("옛 차(params.py)", Config(), False), ("새 기본 프로필(앱)", new, False), ("새 프로필, 표만 서보 보정 없이", new, True)):
    nom, wheel, dt = M.config_nominal(cfg)
    if calib:
        nom = dict(nom, steer_bias=0.0, steer_gain=1.0)
    P_row = {k: torch.tensor([float(v)]) for k, v in nom.items()}
    lut = M.lut_for(P_row, [float(nom["mu"]) * g for g in M.GRIP_LEVELS], wheel=wheel, dt=dt, s_max=float(nom["s_max"]), device="cpu")
    st = lut.lookup(a, torch.full_like(a, 5.0), torch.full((a.numel(),), M.GRIP_LEVELS.index(1.0)), "linear")
    ax.plot(a.numpy(), np.degrees(st.numpy()), label=lab)
ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
ax.set_xlabel("MAP이 요구한 횡가속 [m/s²] (5 m/s)"); ax.set_ylabel("바퀴 각 [deg] (env 서보 보정 뒤)")
ax.set_title("새 프로필의 MAP 조향표: 0 근처에서 ±1.3° 계단(서보 보정이 표와 env에서 두 번 들어감)", fontsize=9)
ax.legend(fontsize=8); ax.grid(alpha=0.3)
out = "/home/shchon11/F1tenth_E2E/docs/pm/app-drive-diag-2026-11-29/figs/map_lut_relay.png"
fig.tight_layout(); fig.savefig(out, dpi=110); print(out)
