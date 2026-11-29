"""M6-S 설계용 비용 재기: 지금의 광선 추적(Lidar.trace: 바닥·호스·벽, 상자 합치기)을 빔 무늬만 바꿔 돌려 한 장(프레임)당 시간을 잰다.
무늬 = (방위 개수 x 고도 채널) 또는 비반복(고도·방위를 고르게 흩뿌림), 차 B대. 결과는 표 한 줄씩(jsonl).
지금 코어는 빔마다 기울기 k와 출발 높이를 이미 받으므로(2D 스캔이 자세·장착 기울기로 바닥·호스에 닿는 모형) 고도 채널은 k만 다른 빔.
  CUDA_VISIBLE_DEVICES=1 python lidar3d_cost.py --out cost.jsonl      (1 = 5060, CUDA 기본 순서; 4070 금지)
"""
import argparse, json, math, os, sys, time

sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
import torch  # noqa: E402

from f1sim import Config, Simulator  # noqa: E402
from f1sim.learn import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--track", default="real:korea26_scan+duct+smooth")
ap.add_argument("--batches", default="1,64,1536")
ap.add_argument("--reps", type=int, default=20)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
trs, _ = common.load_tracks([a.track])
cfg = Config()
cfg.rand.enabled = False
cfg.sim.compile = False
# (이름, 방위 수, 고도 목록[deg] 또는 None = 비반복, 비반복 점 수, 고도 범위)
PATTERNS = [
    ("2D UST-10LX 1081x1 (지금)", 1081, [0.0], 0, None),
    ("16ch x 360 (학습 축약안)", 360, [-15 + 2 * i for i in range(16)], 0, None),
    ("16ch x 1024 (OS/JT16급 한 장)", 1024, [-15 + 2 * i for i in range(16)], 0, None),
    ("32ch x 1024 (OS1-32급 한 장)", 1024, [-22.5 + 45 * i / 31 for i in range(32)], 0, None),
    ("비반복 20k (Mid-360급 0.1 s)", 0, None, 20000, (-7.0, 52.0)),
]
rows = []
for bs in [int(x) for x in a.batches.split(",")]:
    sim = Simulator(trs[0], cfg, num_envs=bs, device=dev)
    sim.reset()
    P = sim.P
    pose = sim.state[:, :3]
    tid = torch.zeros(bs, dtype=torch.long, device=sim.device)
    for name, naz, elev, nfree, er in PATTERNS:
        if nfree:
            g = torch.Generator(device="cpu").manual_seed(0)
            az = (torch.rand(nfree, generator=g) * 2 - 1) * math.pi
            el = torch.deg2rad(er[0] + (er[1] - er[0]) * torch.rand(nfree, generator=g))
        else:
            az0 = torch.linspace(-math.pi * (0.75 if naz == 1081 else 1.0), math.pi * (0.75 if naz == 1081 else 1.0), naz)
            el0 = torch.deg2rad(torch.tensor(elev))
            az = az0.repeat(len(elev))
            el = el0.repeat_interleave(naz)
        az, el = az.to(sim.device), el.to(sim.device)
        N = az.numel()
        yaw = pose[:, 2:3] + az[None]
        dh = torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)
        k = torch.tan(el)[None].expand(bs, N).contiguous()
        org = torch.stack([pose[:, 0:1].expand(bs, N), pose[:, 1:2].expand(bs, N), torch.full((bs, N), 0.11, device=sim.device)], -1)
        rmax = torch.full((bs,), 10.0, device=sim.device)
        for _ in range(3):
            sim.lidar.trace(org, dh, k, rmax, tid)
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(a.reps):
            r, typ = sim.lidar.trace(org, dh, k, rmax, tid)
        if dev == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / a.reps * 1000
        hit = {int(t): int((typ == t).sum()) for t in range(5)}
        row = {"pattern": name, "B": bs, "rays_per_car": N, "ms_per_frame": round(ms, 3),
               "ns_per_ray": round(ms * 1e6 / (bs * N), 2), "types": hit, "device": dev}
        print(json.dumps(row, ensure_ascii=False), flush=True)
        rows.append(row)
    del sim
    if dev == "cuda":
        torch.cuda.empty_cache()
with open(a.out, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
