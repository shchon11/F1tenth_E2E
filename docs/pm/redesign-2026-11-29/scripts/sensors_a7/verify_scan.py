"""p1_a7 정책 입력 스캔의 통계를 실차 정지 측정(standtest A)과 같은 방식으로: 실제 지도(k26scan) 위 서 있는 차 1대, 스캔 400장
-> 빔마다 표준편차(무효 제외), 평균 거리 구간·입사각 구간별 중앙, 늘 무효인 빔 수, 나머지 누락률. 시뮬 LiDAR 설정은 레시피의
lidar 덮어쓰기(자체 잡음 0, 누락 0.5 %), 그 위에 ScanModel. 비교: 지금 기본(자체 잡음 7.4 mm + 0.1 % r). 인자: 출력 json"""
import json, math, sys
import numpy as np
import torch
from f1sim import Config, Simulator
from f1sim.learn import common
from f1sim.scan_model import ScanModel
from f1sim.scan_fill import invalid_mask

torch.set_grad_enabled(False)
rec = json.load(open("/home/shchon11/F1tenth_E2E/f1sim/f1sim/learn/configs/recipes.json"))["p1_a7"]["sensors"]
trs, _ = common.load_tracks(["real:korea26_scan+duct+smooth"])
REAL = json.load(open("/data/tenth/external/jetson_2026-11-29/standtest/A_results.json"))["scan"]
out = {"real": {"by_range": {k: v["median_std_mm"] for k, v in REAL["std_by_range"].items()},
                "by_incidence_1_4m": {k: v["median_std_mm"] for k, v in REAL["std_by_incidence"].items()},
                "dropout_all": REAL["dropout_frac_all"], "always_invalid": 58}}
for tag in ("before", "p1_a7"):
    cfg = Config(); cfg.sim.compile = False; cfg.sim.seed = 7; cfg.rand.enabled = False; cfg.imu.enabled = False
    if tag == "p1_a7":
        for k, v in rec["lidar"].items():
            setattr(cfg.lidar, k, v)
    sim = Simulator(trs[0], cfg, num_envs=1, device="cpu")
    sim.reset()
    sm = ScanModel(rec["scan"], 1081, float(cfg.lidar.fov), float(cfg.lidar.range_max), 1, "cpu", seed=3) if tag == "p1_a7" else None
    S = []
    c = torch.zeros(1, 2)
    for t in range(400):
        r = sim.step(c)
        sc = r.scan.float()
        if sm is not None:
            raw_inv = invalid_mask(sc)
            sc = sm.apply(sc)
            sc = torch.where(raw_inv | sm.occl, torch.full_like(sc, float("nan")), sc)   # what the stand test calls invalid
        else:
            sc = torch.where(invalid_mask(sc), torch.full_like(sc, float("nan")), sc)
        S.append(sc[0].numpy())
    S = np.array(S)                                        # (400, 1081)
    valid = np.isfinite(S)
    pdrop = 1 - valid.mean(0)
    mr = np.nanmean(S, 0); sd = np.nanstd(S, 0)
    dphi = float(cfg.lidar.fov) / 1080
    dr = (np.roll(mr, -1) - np.roll(mr, 1)) / (2 * dphi)
    inc = np.degrees(np.arctan(np.abs(dr) / np.maximum(mr, 1e-3)))
    good = (pdrop < 0.05) & np.isfinite(sd) & (mr < 9.9)
    byr = {}
    for lo, hi in ((0, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 8)):
        m = good & (mr >= lo) & (mr < hi)
        byr[f"{lo:g}-{hi:g}"] = float(1e3 * np.median(sd[m])) if m.sum() >= 5 else None
    byi = {}
    for lo, hi in ((30, 50), (50, 65), (65, 80), (80, 90)):
        m = good & (mr >= 1) & (mr < 4) & (inc >= lo) & (inc < hi)
        byi[f"{lo:g}-{hi:g}"] = float(1e3 * np.median(sd[m])) if m.sum() >= 5 else None
    out[tag] = dict(by_range=byr, by_incidence_1_4m=byi, dropout_all=float(1 - valid.mean()), always_invalid=int((pdrop > 0.99).sum()),
                    other_dropout=float(pdrop[pdrop <= 0.99].mean()))
    print(tag, json.dumps(out[tag]), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
