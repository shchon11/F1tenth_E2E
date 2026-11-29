"""M6-S 3D LiDAR 비용 재기(2단계): 코어의 3D 센서 모형(`lidar.beam_table_3d` -> `Lidar.scan_beams`: 빔마다 자세, 광선 추적
(바닥·호스·벽, Triton), 다른 차 메시, 잡음·누락·사각)을 무늬마다 B대에서 한 프레임 돌려 시간·GPU 메모리를 잰다.
실제 지도(korea26_scan+duct+smooth), 두 대 경주(다른 차가 빔에 들어감), 무작위화 켬, 상자 없음.
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python lidar3d_cost.py --out cost.jsonl --md cost_table.md   (1 = 4070)
학습 행은 B=1536부터 메모리(--cap-gb, 기본 8 GB)에 들 때까지 B를 반으로 줄여 재고, 잰 B에서 1536대로 비례해 적는다(*).
열: 한 프레임 [ms], 시뮬 1초 [ms] = 한 프레임 x 센서 주기(학습 1536대가 시뮬 1초를 지나는 동안 LiDAR에 드는 시간),
GPU = 그 프레임 동안 더 잡힌 최고 메모리(시뮬레이터 자체 제외)."""
import argparse, json, math, os, sys, time

sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
import torch  # noqa: E402

from f1sim import Config, Simulator  # noqa: E402
from f1sim.learn import common  # noqa: E402
from f1sim.lidar import Lidar, beam_table_3d  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--md", default="")
ap.add_argument("--track", default="real:korea26_scan+duct+smooth")
ap.add_argument("--B", type=int, default=1536)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--cap-gb", type=float, default=8.0)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cuda":
    tot = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.cap_gb * 2 ** 30 / tot))
    GPU = torch.cuda.get_device_name(0)
else:
    GPU = "cpu"
trs, _ = common.load_tracks([a.track])
D = math.radians


def lp_of(cfg, **kw):
    L = cfg.lidar
    for k, v in kw.items():
        setattr(L, k, v)
    return L


# (이름, 센서 주기 Hz, LidarParams 덮어쓰기, 학습 행?)
ROWS = [
    ("2D UST-10LX 1081 @40 Hz (지금)", 40.0, dict(), True),
    ("16채널 x 360 @10 Hz (학습 축약)", 10.0, dict(kind="3d", pattern="rotating", channels=16, n_beams=16 * 360, fov=2 * math.pi,
                                               fov_v_min=D(-15), fov_v_max=D(15)), True),
    ("16채널 x 1024 @10 Hz", 10.0, dict(kind="3d", pattern="rotating", channels=16, n_beams=16 * 1024, fov=2 * math.pi,
                                       fov_v_min=D(-15), fov_v_max=D(15)), True),
    ("32채널 x 1024 @10 Hz (OS1-32급)", 10.0, dict(kind="3d", pattern="rotating", channels=32, n_beams=32 * 1024, fov=2 * math.pi,
                                                fov_v_min=D(-21.2), fov_v_max=D(21.2)), True),
    ("Mid-360급 비반복 20k @10 Hz", 10.0, dict(kind="3d", pattern="livox", channels=4, n_beams=20000, fov=2 * math.pi,
                                           fov_v_min=D(-7), fov_v_max=D(52), min_mode="blind", range_min=0.1), True),
    ("앱 1대: Mid-360 전체 200k점/s (20k @10 Hz)", 10.0, dict(kind="3d", pattern="livox", channels=4, n_beams=20000,
                                                      fov=2 * math.pi, fov_v_min=D(-7), fov_v_max=D(52), min_mode="blind",
                                                      range_min=0.1, range_max=40.0), False),
    ("앱 1대: OS1-32 전체 32 x 2048 @10 Hz", 10.0, dict(kind="3d", pattern="rotating", channels=32, n_beams=32 * 2048,
                                                  fov=2 * math.pi, fov_v_min=D(-21.2), fov_v_max=D(21.2), range_max=90.0), False),
]


def measure(B, over):
    cfg = Config()
    cfg.sim.compile = False
    lp = lp_of(cfg, **over)
    sim = Simulator(trs[0], cfg, num_envs=B, device=dev, race_size=2 if B % 2 == 0 else 1)   # 앱 1대: 혼자
    sim.reset()
    t3 = beam_table_3d(lp) if lp.kind == "3d" else None
    lid = Lidar(sim.track, lp.n_beams, lp.fov, sim.device, compile=False, table3d=t3)
    lid.blind = lp.min_mode == "blind"
    P = sim.P
    pose = sim.state[:, :3]
    N = lid.n
    cars = sim._car_boxes(sim.state) if sim.M > 1 else None
    ab = torch.zeros(B, N, 2, device=sim.device)
    for _ in range(2):
        pb = pose[:, None, :].expand(B, N, 3)
        out = lid.scan_beams(pb, ab, P, noisy=True, tid=sim.tid, cars=cars, eid=sim.eid)
        del out
    if dev == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated() if dev == "cuda" else 0      # 데운 뒤: 시뮬레이터·빔 표·입력만
    t0 = time.perf_counter()
    for _ in range(a.reps):
        lid.advance_frame()
        pb = pose[:, None, :].expand(B, N, 3)
        out = lid.scan_beams(pb, ab, P, noisy=True, tid=sim.tid, cars=cars, eid=sim.eid)
        del out
    if dev == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / a.reps * 1000
    peak = max(0.0, (torch.cuda.max_memory_allocated() - base) / 2 ** 30) if dev == "cuda" else float("nan")
    del sim, lid, cars, ab
    if dev == "cuda":
        torch.cuda.empty_cache()
    return ms, peak, N


rows = []
for name, hz, over, train in ROWS:
    B = a.B if train else 1
    while True:
        try:
            ms, gb, N = measure(B, over)
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if B <= 1:
                raise
            B //= 2
    s = (a.B / B) if train else 1.0
    row = {"pattern": name, "rate_hz": hz, "beams_per_frame": N, "B_measured": B, "B_reported": a.B if train else 1,
           "ms_frame": round(ms * s, 2), "ms_per_sim_s": round(ms * s * hz, 1), "gpu_gb": round(gb * s, 2),
           "scaled": s != 1.0, "device": GPU}
    print(json.dumps(row, ensure_ascii=False), flush=True)
    rows.append(row)
with open(a.out, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
if a.md:
    L = ["| 무늬 | 빔/프레임 | 차 | 한 프레임 ms | 시뮬 1초 ms | GPU GB |", "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        star = f" (*{r['B_measured']}대에서 잼)" if r["scaled"] else ""
        L.append(f"| {r['pattern']} | {r['beams_per_frame']} | {r['B_reported']}{star} | {r['ms_frame']} | {r['ms_per_sim_s']} | "
                 f"{r['gpu_gb']} |")
    L.append("")
    L.append(f"잰 법: {GPU}, `tools/lidar3d_cost.py` -- 코어 3D 모형의 `Lidar.scan_beams` 한 프레임(빔마다 자세, Triton 추적, 다른 차 "
             f"메시, 잡음·사각) {a.reps}번 평균, 실제 지도 korea26_scan+duct+smooth·학습 행은 두 대 경주(앱 행은 1대 혼자)·상자 없음. 시뮬 1초 = 한 프레임 x 센서 주기. "
             f"GPU = 프레임 동안 더 잡힌 최고 메모리(시뮬레이터 제외). (*) = 메모리 상한 {a.cap_gb:g} GB에 들게 줄인 대수에서 재어 1536대로 비례.")
    with open(a.md, "w") as f:
        f.write("\n".join(L) + "\n")
