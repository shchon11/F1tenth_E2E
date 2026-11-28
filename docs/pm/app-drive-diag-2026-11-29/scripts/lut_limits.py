"""물리 프로필별 MAP 조향표(LUT)와 계획 한계(Limits) 비교: 정책의 행동 [-1,1]이 어떤 물리 계획으로 풀리는지가 프로필마다 다른가.
python lut_limits.py  -> 표 출력 + /data/pm-app-drive-diag-2026-11-29/lut_limits.json"""
import json, sys
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
import torch
from f1sim import map_controller as M
from f1sim import plan_steps as PS
from f1sim.params import Config
from f1sim.profiles.loader import config_from_profile, load_profile

out = {}
cfgs = {"old_params": Config(), "new_default": config_from_profile(load_profile("default_comp_car_pre_place")),
        "venue_map08x23": config_from_profile(load_profile("comp_car_map08x23"))}
for name, cfg in cfgs.items():
    lut, nom = M.config_lut(cfg, device="cpu")
    lim = PS.Limits.from_nominal(nom, lut, M.GRIP_LEVELS.index(1.0), "cpu", margin=0.95)
    tab = lut.table[M.GRIP_LEVELS.index(1.0)]
    amax = torch.nan_to_num(tab, nan=-1).amax(0)
    row = {}
    for v in (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0):
        j = int((lut.vels - v).abs().argmin())
        k = float(lim.kappa_at(torch.tensor(v)))
        # steering the table gives for 6 m/s^2 lateral at this speed
        st6 = float(lut.lookup(torch.tensor([6.0]), torch.tensor([v]), torch.tensor([M.GRIP_LEVELS.index(1.0)]), "code")[0])
        row[str(v)] = {"a_lat_max": round(float(amax[j]), 2), "plan_kappa_max": round(k, 3),
                       "plan_radius_min": round(1 / max(k, 1e-6), 2), "steer_for_6": round(st6, 3)}
    out[name] = {"a_max": nom["a_max"], "a_brake": nom["a_brake"], "mu": nom["mu"], "mu_f_scale": nom["mu_f_scale"],
                 "mu_r_scale": nom.get("mu_r_scale"), "steer_gain": nom["steer_gain"], "steer_bias": nom["steer_bias"],
                 "s_max": nom["s_max"], "sv_max": nom["sv_max"], "rows": row}
    print(f"== {name}: a_max {nom['a_max']:.2f} a_brake {nom['a_brake']:.2f} mu {nom['mu']:.3f} mu_f {nom['mu_f_scale']:.2f} mu_r {nom.get('mu_r_scale')} "
          f"steer_gain {nom['steer_gain']:.3f} bias {nom['steer_bias']:.4f} wheel {cfg.vehicle.wheel_model} drive_split_r {nom.get('drive_split_r')}")
    for v, r in row.items():
        print(f"   v={v}: a_lat_max {r['a_lat_max']:5.2f}  plan κmax {r['plan_kappa_max']:.3f} (R {r['plan_radius_min']:.2f} m)  steer@6m/s² {r['steer_for_6']:.3f}")
json.dump(out, open("/data/pm-app-drive-diag-2026-11-29/lut_limits.json", "w"), indent=1)
