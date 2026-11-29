"""회귀용 지문: 차의 응답 설정 하나로 차 64대(값 무작위 뽑기)를 400 제어 주기(10 s) 굴린 상태 전체의 sha1.
결정마다 무작위 계획(조향·속도 40개) -> new_plan, 제어 주기마다 on_step -> Simulator.step. 인자: 설정 json ... (PYTHONPATH로 코드 고름)"""
import hashlib, sys
import numpy as np
import torch
from f1sim.exec_response import CarResponse, load_config
from f1sim.params import Config
from f1sim.sim import Simulator
from f1sim.track import Track

torch.set_grad_enabled(False)


def run(cfg_path):
    cfg = Config(); cfg.rand.enabled = False; cfg.sim.device = "cpu"; cfg.sim.compile = False
    cfg.lidar.n_beams = 16; cfg.imu.enabled = False
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    tr = Track.from_waypoints(np.stack([60 * np.cos(th), 60 * np.sin(th)], 1), width=8.0, resolution=0.1, n_clutter=0)
    n = 64
    sim = Simulator(tr, cfg, num_envs=n, device="cpu")
    sim.ideal_rows = torch.ones(n, dtype=torch.bool)
    r = CarResponse(load_config(cfg_path), n, "cpu", sim.dt, sim.control_dt, seed=3)
    sim.set_ideal_response(r)
    poses = torch.zeros(n, 3); poses[:, 0] = 60.0; poses[:, 2] = np.pi / 2
    sim.reset(torch.arange(n), poses=poses, speed=torch.full((n,), 2.0))
    g = torch.Generator().manual_seed(7)
    h = hashlib.sha1()
    mask = torch.ones(n, dtype=torch.bool)
    for k in range(400):
        if k % 4 == 0:
            d = 0.25 * torch.sin(torch.linspace(0, 3, 40)[None] + torch.rand(n, 1, generator=g) * 6)
            v = 2.0 + 2.5 * torch.rand(n, 1, generator=g) * torch.linspace(-1, 1, 40)[None]
            r.new_plan(torch.arange(n), d, v)
        c = torch.stack([r.cur_d[:, k % 4], r.cur_v[:, k % 4]], 1)
        c = r.on_step(c, mask)
        sim.step(c)
        h.update(sim.state.numpy().tobytes())
    return h.hexdigest()


for p in sys.argv[1:]:
    print(p.split("/")[-1], run(p))
