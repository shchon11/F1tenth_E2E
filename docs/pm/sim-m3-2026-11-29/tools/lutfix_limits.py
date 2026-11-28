"""계획 한계 비교: 차(기본 프로필, 고친 조향표) 대 학습한 차(params.py 기본): 조향표 최대 횡가속·계획 최대 곡률·가감속 한계."""
import json, sys, types
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
import torch
from f1sim import map_controller as M, plan_steps as PS
from f1sim.params import Config
from f1sim.profiles.loader import config_from_profile
from f1sim.server.engine import _neutral_lut
out = {}
for name, cfg in (("trained_car", Config()), ("profile_car", config_from_profile("default_comp_car_pre_place"))):
    nominal, wheel, dt = M.config_nominal(cfg)
    sim = types.SimpleNamespace(params=types.SimpleNamespace(nominal=nominal), wheel_model=wheel, dt=dt, state=torch.zeros(1, 8))
    lut = _neutral_lut(sim, device="cpu")
    lim = PS.Limits.from_nominal(nominal, lut, M.GRIP_LEVELS.index(1.0), "cpu", margin=0.95)
    amax = torch.nan_to_num(lut.table[M.GRIP_LEVELS.index(1.0)], nan=-1).amax(0)
    row = {}
    for v in (2.0, 4.0, 6.0, 8.0):
        j = int((lut.vels - v).abs().argmin())
        row[str(v)] = {"a_lat_max": round(float(amax[j]), 2), "kappa_max": round(float(lim.kappa_at(torch.tensor(v))), 3)}
    out[name] = {"a_max": round(nominal["a_max"], 3), "a_brake": round(nominal["a_brake"], 3), "rows": row}
print(json.dumps(out, indent=1))
json.dump(out, open("/home/shchon11/F1tenth_E2E/docs/pm/sim-m3-2026-11-29/lutfix/plan_limits.json", "w"), indent=1)
