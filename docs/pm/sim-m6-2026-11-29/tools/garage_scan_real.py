"""(M6-S 3단계) 차고 3D 시야 그림을 실제 시뮬레이터 스캔으로: 기종(부품)을 단 차를 둥근 방(센서 둘레 반지름 2.5 m 벽 + 바닥)에
세워 1초 동안 시뮬레이터를 돌리고(센서 시계·잡음·사각·몸체 가림 그대로), 프레임마다 점 구름(`Lidar.last_points`)을 모은다.
- 내보내는 것: garage_fig_real.gd가 읽는 JSON(기종마다 차고 장면 값 + scan_fast(한 프레임) + scan_slow(1초 전부, 비반복형만)).
- 함께 확인: 같은 빔 표로 서버가 차고에 보내는 점(server/lidar_preview.py, 해석식)과 빔마다 비교(반환 여부 일치율, 거리 차).

실행(CPU, 저장소 library/는 읽기만): .venv/bin/python docs/pm/sim-m6-2026-11-29/tools/garage_scan_real.py <out.json>
그림: garage_fig_real.gd 머리 주석 참고.
"""
import json
import math
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "f1sim"))

import numpy as np
import torch

from f1sim import Config, Simulator, Track
from f1sim.server import cars as C
from f1sim.server import lidar_preview as LP

MODELS = ("Ouster OS1-32", "Livox Mid-360")


def car_for(model: str) -> dict:
    """기본 차에 기종만 바꾼 문서(저장하지 않음: 서버의 car_check와 같은 길)"""
    base = C.default()
    doc, _ = C.apply_edits(base, {"lidar.model": model}, base["name"])
    return doc


def room_track(mx: float, r: float = LP.ROOM_R, res: float = 0.02) -> Track:
    """센서 자리(mx, 0) 둘레 반지름 r의 벽(높이 무한) + 바닥"""
    half = r + 0.6
    xs = np.arange(-half, half + 1e-9, res)
    gx, gy = np.meshgrid(xs + mx, xs)
    tall = np.abs(np.hypot(gx - mx, gy) - r - res) <= res        # 벽 안쪽 면이 r 근처
    return Track.from_occupancy(tall, res, (xs[0] + mx, xs[0]), duct=np.zeros_like(tall), tall=tall, duct_height=0.2)


def run(model: str) -> dict:
    doc = car_for(model)
    ov, _ = C.compose(doc)
    cfg = C.apply_config(Config(), ov)
    cfg.rand.enabled = False
    lp = cfg.lidar
    sim = Simulator(room_track(float(lp.mount_x)), cfg, num_envs=1, device="cpu")
    sim.lidar.keep_points = True
    sim.reset(poses=torch.zeros(1, 3))
    dv = float(sim.P["dropout_value"][0])
    frames, checks = [], []
    seen = sim.lidar.frame_count
    n_steps = int(round(1.0 / float(sim.control_dt)))
    for _ in range(n_steps + 2):
        r = sim.step(torch.zeros(1, 2))
        if sim.lidar.frame_count == seen:
            continue
        seen = sim.lidar.frame_count
        rng = r.scan[0].numpy()
        val = sim.lidar.last_valid[0].numpy() & (np.abs(rng - dv) > 1e-3)
        pts = sim.lidar.last_points[0].numpy()
        frames.append(pts[val].astype(np.float32))
        # 같은 프레임의 빔 표로 해석식(서버 차고 점)과 빔마다 비교
        az, el = (x.numpy() for x in sim.lidar.frame_table())
        o, d = LP.beam_dirs(az, el, lp)
        hn = np.hypot(d[:, 0], d[:, 1])
        t = np.minimum(np.where(hn > 1e-9, LP.ROOM_R / np.maximum(hn, 1e-9), np.inf),
                       np.where(d[:, 2] < -1e-9, o[2] / np.maximum(-d[:, 2], 1e-9), np.inf))
        ana_ok = (t <= lp.range_max) & ((t >= lp.range_min) if lp.min_mode == "blind" else True)
        a_ = np.remainder(az + math.pi, 2 * math.pi) - math.pi
        for lo, hi in (lp.occlusion or ()):
            ana_ok &= ~((a_ >= lo) & (a_ <= hi))
        both = ana_ok & val
        dist = np.linalg.norm(pts[both] - (o[None] + d * t[:, None])[both], axis=1)
        checks.append({"agree": float(np.mean(ana_ok == val)), "dist_med_mm": float(np.median(dist) * 1e3),
                       "dist_p99_mm": float(np.percentile(dist, 99) * 1e3), "n": int(val.sum())})
        if len(frames) >= max(1, int(round(lp.rate))):
            break
    per_frame = sim.lidar.per_frame
    fast = LP._thin(frames[0], LP.FAST_MAX)
    # 1초 누적은 그림에서 솎지 않음(솎으면 덮여 가는 모양이 고른 잡음처럼 보임). 차고(서버)는 SLOW_MAX로 솎아 옅게 겹쳐 그림
    slow = np.concatenate(frames, 0) if per_frame else np.zeros((0, 3), np.float32)
    scene = {"mount_x": float(lp.mount_x), "mount_z": float(lp.mount_z), "pitch": float(lp.mount_pitch),
             "yaw": float(lp.mount_yaw), "fov": float(lp.fov), "range_max": float(lp.range_max),
             "occlusion": [list(map(float, o_)) for o_ in (lp.occlusion or ())], "type": "3d",
             "vfov_min": float(lp.fov_v_min), "vfov_max": float(lp.fov_v_max), "channels": float(lp.channels),
             "pattern": str(lp.pattern)}
    return {"name": model, "lidar": scene, "scan_fast": fast.reshape(-1).round(4).tolist(),
            "scan_slow": slow.reshape(-1).round(4).tolist(), "frames": len(frames),
            "points_per_frame": [int(f.shape[0]) for f in frames], "check_vs_server_preview": checks,
            "range_min": float(lp.range_min), "min_mode": str(lp.min_mode)}


if __name__ == "__main__":
    out = sys.argv[1]
    cases = [run(m) for m in MODELS]
    with open(out, "w") as f:
        json.dump({"cases": cases}, f)
    for c in cases:
        ch = c["check_vs_server_preview"]
        print(json.dumps({"model": c["name"], "frames": c["frames"], "pts/frame": c["points_per_frame"][:3],
                          "fast": len(c["scan_fast"]) // 3, "slow": len(c["scan_slow"]) // 3,
                          "agree_min": round(min(x["agree"] for x in ch), 5),
                          "dist_med_mm": round(float(np.median([x["dist_med_mm"] for x in ch])), 2),
                          "dist_p99_mm_max": round(max(x["dist_p99_mm"] for x in ch), 2)}, ensure_ascii=False))
