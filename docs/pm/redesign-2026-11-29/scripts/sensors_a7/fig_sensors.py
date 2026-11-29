"""p1_a7 센서 검증 그림: (1) 거리 잡음 대 거리 (2) 대 입사각(1~4 m) -- 실측(standtest A), 지금 기본, p1_a7 (scan_verify.json)
(3) IMU 가속도 (4) 자이로: 축마다 속도별 5 Hz 고역통과 창 표준편차 중앙 -- 실측(race_bags), 지금 기본(imu_base), p1_a7(imu_new). 인자: 출력 png"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
for _f in ("NanumGothic", "Noto Sans CJK KR"):
    if any(_f == x.name for x in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = _f; break
D = os.path.dirname(os.path.abspath(__file__))
SV = json.load(open(os.path.join(D, "scan_verify.json")))
B = json.load(open(os.path.join(D, "imu_base.json"))); N = json.load(open(os.path.join(D, "imu_new.json")))
R = json.load(open("/data/tenth/external/jetson_2026-11-29/race_bags/imu_noise.json"))["per_speed_bin"]
fig, axs = plt.subplots(2, 2, figsize=(13, 9))
for ax, key, xl in ((axs[0, 0], "by_range", "평균 거리 구간 [m]"), (axs[0, 1], "by_incidence_1_4m", "입사각 구간 [°] (1~4 m)")):
    labs = list(SV["real"][key].keys())
    x = np.arange(len(labs))
    for i, (tag, col, name) in enumerate((("real", "k", "실측(정지)"), ("before", "#e8590c", "지금 기본"), ("p1_a7", "#1971c2", "p1_a7"))):
        y = [SV[tag][key].get(l) if SV[tag][key].get(l) is not None else np.nan for l in labs]
        ax.bar(x + (i - 1) * 0.27, y, 0.27, color=col, label=name)
    ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_xlabel(xl); ax.set_ylabel("빔 거리 표준편차 중앙 [mm]"); ax.grid(alpha=0.3, axis="y")
axs[0, 0].legend(fontsize=8)
axs[0, 0].set_title("거리 잡음 대 거리 (시뮬: 실제 지도 위 서 있는 차, 스캔 400장)", fontsize=10)
axs[0, 1].set_title(f"거리 잡음 대 입사각 · 늘 무효 빔: 실측 58, 지금 {SV['before']['always_invalid']}(범위 밖), "
                    f"p1_a7 {SV['p1_a7']['always_invalid']}(범위 밖 포함)", fontsize=9)
SP = ["0.5", "1.5", "3", "5", "7"]; BIN = ["0-1", "1-2", "2-4", "4-6", ">6"]; v = [0.5, 1.5, 3, 5, 7]
for ax, key, axes, unit in ((axs[1, 0], "accel_g", ["acc_x", "acc_y", "acc_z"], "g"), (axs[1, 1], "gyro_rad_s", ["gyr_x", "gyr_y", "gyr_z"], "rad/s")):
    for j, (axn, col) in enumerate(zip(axes, ("#e03131", "#2f9e44", "#1971c2"))):
        ax.plot(v, [R[b][axn]["win_median_hp5_std"] for b in BIN], "o-", color=col, lw=2, label=f"{axn[-1]} 실측")
        ax.plot(v, [B[s][key][j] for s in SP], "x:", color=col, label=f"{axn[-1]} 지금")
        ax.plot(v, [N[s][key][j] for s in SP], "s--", color=col, ms=4, label=f"{axn[-1]} p1_a7")
    ax.set_yscale("log"); ax.set_xlabel("속도 [m/s]"); ax.set_ylabel(f"5 Hz 고역통과 창 표준편차 중앙 [{unit}]"); ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=3)
axs[1, 0].set_title("IMU 가속도 (x·y 낮은 속도의 차이는 큰 충격 모형 shock_* 몫)", fontsize=10)
axs[1, 1].set_title("IMU 자이로", fontsize=10)
fig.savefig(sys.argv[1], dpi=105, bbox_inches="tight")
print(sys.argv[1])
