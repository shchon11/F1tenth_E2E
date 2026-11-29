"""M6-S 회귀: 기본 구성(UST-10LX 1081빔 270°, 고도 0, 40 Hz)의 스캔·상태가 코어를 고치기 전과 비트까지 같은가.
고정 시드, 실제 지도(호스 있음), 두 대 경주(다른 차가 스캔에 들어감), 무작위화 켬(잡음·누락·장착 기울기), 움직임 왜곡 켬.
스텝마다 (잡음 스캔, 참 스캔, 맞은 종류, 차 상태, IMU, 자세) 바이트의 sha256을 남겨 처음 달라지는 스텝을 찾게 함.
  python scan_regress.py --out before_cpu.json [--device cpu|cuda] [--steps 240]
  python scan_regress.py --compare before_cpu.json after_cpu.json
"""
import argparse, hashlib, json, math, os, sys

sys.path.insert(0, os.environ.get("F1SIM_ROOT", "/home/shchon11/F1tenth_E2E/f1sim"))   # 고친 사본을 시험할 때 바꿈

ap = argparse.ArgumentParser()
ap.add_argument("--out"); ap.add_argument("--device", default="cpu"); ap.add_argument("--steps", type=int, default=240)
ap.add_argument("--envs", type=int, default=4); ap.add_argument("--track", default="real:korea26_scan+duct+smooth")
ap.add_argument("--compare", nargs=2)
a = ap.parse_args()
if a.compare:
    x, y = (json.load(open(p)) for p in a.compare)
    first = next((i for i, (p, q) in enumerate(zip(x["steps"], y["steps"])) if p != q), None)
    same = x["total"] == y["total"] and len(x["steps"]) == len(y["steps"])
    print(json.dumps({"same": same, "steps": len(x["steps"]), "first_diff_step": first, "a": x["total"][:16], "b": y["total"][:16]}))
    sys.exit(0 if same else 1)

import torch  # noqa: E402
from f1sim import Config, Simulator  # noqa: E402
from f1sim.learn import common  # noqa: E402

trs, _ = common.load_tracks([a.track])
cfg = Config()
cfg.sim.compile = False; cfg.sim.compile_leaves = bool(int(os.environ.get("REG_LEAVES", "0")))
cfg.sim.seed = 1234
sim = Simulator(trs[0], cfg, num_envs=a.envs, device=a.device, race_size=2)
sim.reset()
H, tot = [], hashlib.sha256()
for t in range(a.steps):
    act = torch.stack([0.25 * torch.sin(torch.full((a.envs,), 0.07 * t) + torch.arange(a.envs)),
                       torch.full((a.envs,), 2.5 + 1.5 * math.sin(0.03 * t))], 1)
    r = sim.step(act)
    h = hashlib.sha256()
    for v in (r.scan, r.scan_true, r.scan_type, r.state, r.imu, r.attitude, r.odom, r.imu_att):
        if v is not None:
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    H.append(h.hexdigest()[:16])
    tot.update(h.digest())
    if t == 120:
        sim.reset(env_ids=torch.tensor([1], device=sim.device))     # 부분 다시 시작도 한 번
out = {"device": a.device, "envs": a.envs, "steps": H, "total": tot.hexdigest(), "n_beams": int(sim.cfg.lidar.n_beams),
       "typ_counts": {int(k): int((r.scan_type == k).sum()) for k in range(5)}}
json.dump(out, open(a.out, "w"))
print(json.dumps({k: out[k] for k in ("device", "total", "n_beams", "typ_counts")}))
