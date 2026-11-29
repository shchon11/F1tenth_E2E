"""시뮬 IMU 진동(동역학 차, 반지름 60 m 원 위 일정 속도 20 s, 차 8대): 5 Hz 고역통과 뒤 64 표본(1.28 s) 창 표준편차의 중앙
-- 실차 race_bags/imu_noise.json 의 win_median_hp5_std 와 같은 정의(가속도는 g). 설정 덮어쓰기는 json 문자열(인자 2)로.
인자: 출력 json [ImuParams 덮어쓰기 json] [속도들 쉼표]"""
import json, sys
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
from f1sim.params import Config
from f1sim.sim import Simulator
from f1sim.track import Track

torch.set_grad_enabled(False)
over = json.loads(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else {}
speeds = [float(x) for x in (sys.argv[3].split(",") if len(sys.argv) > 3 else "0,0.5,1.5,3,5,7".split(","))]
res = {}
for v in speeds:
    cfg = Config(); cfg.rand.enabled = False; cfg.sim.device = "cpu"; cfg.sim.compile = False; cfg.lidar.n_beams = 8
    for k, x in over.items():
        setattr(cfg.imu, k, x)
    th = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    tr = Track.from_waypoints(np.stack([60 * np.cos(th), 60 * np.sin(th)], 1), width=8.0, resolution=0.1, n_clutter=0)
    n = 8
    sim = Simulator(tr, cfg, num_envs=n, device="cpu")
    poses = torch.zeros(n, 3); poses[:, 0] = 60.0; poses[:, 2] = np.pi / 2
    sim.reset(torch.arange(n), poses=poses, speed=torch.full((n,), float(v)))
    cmd = torch.zeros(n, 2); cmd[:, 0] = float(np.arctan(0.33 / 60.0)); cmd[:, 1] = v
    rows = []
    for k in range(int(20.0 / sim.control_dt)):
        r = sim.step(cmd)
        if r.imu is not None and r.imu.numel():
            rows.append(r.imu.reshape(n, -1, 6).numpy())
    X = np.concatenate(rows, 1)
    fs = X.shape[1] / 20.0
    Y = sosfiltfilt(butter(4, 5.0, "highpass", fs=fs, output="sos"), X[:, int(fs * 2):], axis=1)
    W = 64
    nw = Y.shape[1] // W
    S = Y[:, :nw * W].reshape(n, nw, W, 6).std(2)                  # (n, windows, 6)
    med = np.median(S.reshape(-1, 6), 0)
    res[f"{v:g}"] = dict(gyro_rad_s=[round(float(x), 4) for x in med[:3]], accel_g=[round(float(x) / 9.80665, 4) for x in med[3:]])
    print(v, res[f"{v:g}"], flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
