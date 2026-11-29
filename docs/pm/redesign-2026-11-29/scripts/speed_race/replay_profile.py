"""실차 방식 시험의 물리가 대회 bag의 명령에 내는 속도 (11-30): fit_race_speed.py가 저장한 깨끗한 구간(race_segs.npz)의 명령
(조향 /ackermann_cmd, 속도 /commands/motor/speed / 4204)을 40 Hz로 시뮬(동역학 차, 무작위화 끔)에 그대로 넣고, 나온 속도를 실제와 비교.
프로필: comp_car_map08x23(지금 compbench 실차 방식), comp_car_map08x23_resp1129(HYU_WS 이식 보고의 대조판), 기본 차(프로필 없음).
넓은 원형 트랙(반지름 60 m, 폭 40 m) 위라 벽에 닿지 않음. 출력: json(+ 같은 지표: RMSE, 감속 편향, 감속 '명령 - 실제'). 인자: 출력폴더"""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_race_speed import phases  # noqa: E402
from f1sim.track import Track  # noqa: E402
from f1sim.sim import Simulator  # noqa: E402
from f1sim.params import Config  # noqa: E402
from f1sim.profiles.loader import config_from_profile, load_profile, unapplied  # noqa: E402

torch.set_grad_enabled(False)
OUT = sys.argv[1]
Z = np.load(os.path.join(OUT, "race_segs.npz"))
NS = len({k.split("_")[0] for k in Z.files})
PROFS = {"default car": None, "comp_car_map08x23": "comp_car_map08x23",
         "comp_car_map08x23_resp1129": "/home/shchon11/F1tenth_E2E/docs/pm/hyu-ws-2026-11-29/physics/comp_car_map08x23_resp1129.yaml"}
th = np.linspace(0, 2 * np.pi, 256, endpoint=False)
tr = Track.from_waypoints(np.stack([60 * np.cos(th), 60 * np.sin(th)], 1), width=40.0, resolution=0.2, n_clutter=0)
res = {}
for name, pr in PROFS.items():
    cfg = Config() if pr is None else config_from_profile(load_profile(pr))
    cfg.rand.enabled = False; cfg.sim.device = "cpu"; cfg.sim.compile = False; cfg.lidar.n_beams = 8; cfg.imu.enabled = False
    E, D, CDs, CDa, A = [], [], [], [], []
    for i in range(NS):
        t, cmd, v, steer = Z[f"{i}_t"], Z[f"{i}_cmd"], Z[f"{i}_v"], Z[f"{i}_steer"]
        sim = Simulator(tr, cfg, num_envs=1, device="cpu")
        sim.reset(torch.arange(1), poses=torch.tensor([[60.0, 0.0, np.pi / 2]]), speed=torch.tensor([float(v[0])]))
        dtc = float(sim.control_dt); step = int(round(dtc / 0.005))
        idx = np.arange(0, len(t), step)
        vs = []
        for k in idx:
            sim.step(torch.tensor([[float(steer[k]), float(cmd[k])]], dtype=torch.float32))
            vs.append(float(sim.state[0, 3]))
        vs = np.array(vs)
        # the speed after step k is the speed at t[k] + dtc: compare against the bag there
        tt = t[idx] + dtc
        va = np.interp(tt, t, v); cm = np.interp(tt, t, cmd)
        acc, dec = phases(cmd)
        acc_i, dec_i = acc[idx], dec[idx]
        e = vs - va
        E.append(e); D.append(e[dec_i]); A.append(e[acc_i]); CDs.append((cm - vs)[dec_i]); CDa.append((cm - va)[dec_i])
    cat = np.concatenate
    e, d, a = cat(E), cat(D), cat(A)
    res[name] = dict(rmse_all=float(np.sqrt(np.mean(e ** 2))), rmse_acc=float(np.sqrt(np.mean(a ** 2))), rmse_dec=float(np.sqrt(np.mean(d ** 2))),
                     bias_dec_sim_minus_actual=float(d.mean()), bias_acc=float(a.mean()),
                     dec_cmd_minus_sim=float(cat(CDs).mean()), dec_cmd_minus_actual=float(cat(CDa).mean()),
                     speed_mean_sim=float(np.mean(np.concatenate([np.array([0.0])]))) if False else None,
                     unapplied=(unapplied(load_profile(pr)) if pr else []))
    r = res[name]
    print(f"{name:30s} RMSE all {r['rmse_all']:.3f} acc {r['rmse_acc']:.3f} dec {r['rmse_dec']:.3f} | dec bias {r['bias_dec_sim_minus_actual']:+.3f} "
          f"acc bias {r['bias_acc']:+.3f} | dec cmd-sim {r['dec_cmd_minus_sim']:+.3f} (bag {r['dec_cmd_minus_actual']:+.3f})", flush=True)
json.dump(res, open(os.path.join(OUT, "replay_profiles.json"), "w"), indent=1, ensure_ascii=False)
