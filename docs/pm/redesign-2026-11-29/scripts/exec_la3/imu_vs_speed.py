"""시뮬 IMU(기본 설정, 동역학 차)의 잡음을 속도별로: 반지름 60 m 원 위에서 일정 속도 20 s, 5 Hz 고역통과 뒤 표준편차 -- 실차 지상 표
(docs/pm/realcar-2026-11-29/REPORT.md '지상 주행 중 IMU 잡음')와 같은 정의. 가속도는 g로 바꿔 적음. 인자: 출력 json"""
import json, sys
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
from f1sim.params import Config
from f1sim.sim import Simulator
from f1sim.track import Track

torch.set_grad_enabled(False)
res = {}
for v in (0.0, 0.5, 3.0, 5.0, 7.0):
    cfg = Config(); cfg.rand.enabled = False; cfg.sim.device = "cpu"; cfg.sim.compile = False; cfg.lidar.n_beams = 8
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
        im = getattr(r, "imu", None)
        if im is not None and im.numel():
            rows.append(im.reshape(n, -1, 6).numpy())
    X = np.concatenate(rows, 1)                       # (n, T, 6) gyro xyz, accel xyz at the IMU rate
    fs = X.shape[1] / 20.0
    sos = butter(4, 5.0, "highpass", fs=fs, output="sos")
    Y = sosfiltfilt(sos, X[:, int(fs * 2):], axis=1)
    sd = Y.std(1).mean(0)
    res[f"{v:g}"] = dict(fs_hz=round(fs, 1), gyro_rad_s=[round(float(x), 4) for x in sd[:3]],
                         accel_g=[round(float(x) / 9.80665, 4) for x in sd[3:]])
    print(v, res[f"{v:g}"], flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
