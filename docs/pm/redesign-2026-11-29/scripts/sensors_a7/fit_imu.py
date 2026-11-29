"""IMU 진동을 지상 실측(race_bags/imu_noise.json win_median_hp5_std, 5 Hz 고역통과 1.28 s 창 표준편차의 중앙)에 다시 맞춤.
시뮬 측정(imu_measure.py) 두 벌 -- 바닥만(기울기 0) F, 기울기만(바닥 0) S -- 에서 축마다 분산이 더해진다고 보고
std_axis(v)^2 = k_axis^2 (f^2 F_axis(v)^2 + s^2 S_axis(v)^2) 를 로그 오차로 맞춤(가속도·자이로 따로; x 축 배수 1로 고정).
속도 0.5/1.5/3/5/7 = 실측 구간 0-1/1-2/2-4/4-6/>6. 출력: ImuParams 덮어쓰기 값 json"""
import json, os, sys
import numpy as np
from scipy.optimize import least_squares

D = os.path.dirname(os.path.abspath(__file__))
F = json.load(open(os.path.join(D, "imu_floor.json"))); S = json.load(open(os.path.join(D, "imu_slope.json")))
R = json.load(open("/data/tenth/external/jetson_2026-11-29/race_bags/imu_noise.json"))["per_speed_bin"]
SP = ["0.5", "1.5", "3", "5", "7"]; BINS = ["0-1", "1-2", "2-4", "4-6", ">6"]
out = {}
base = dict(vib_accel_floor=5.84, vib_accel=1.223, vib_gyro_floor=0.608, vib_gyro=0.165)
for grp, key, axes, fk, sk in (("accel", "accel_g", ["acc_x", "acc_y", "acc_z"], "vib_accel_floor", "vib_accel"),
                               ("gyro", "gyro_rad_s", ["gyr_x", "gyr_y", "gyr_z"], "vib_gyro_floor", "vib_gyro")):
    Fm = np.array([F[v][key] for v in SP]); Sm = np.array([S[v][key] for v in SP])       # (5, 3)
    T = np.array([[R[b][ax]["win_median_hp5_std"] for ax in axes] for b in BINS])         # (5, 3)

    def model(p):
        f, s, ky, kz = np.exp(p)
        k = np.array([1.0, ky, kz])
        return np.sqrt(k[None] ** 2 * (f ** 2 * Fm ** 2 + s ** 2 * Sm ** 2))

    r = least_squares(lambda p: (np.log(model(p)) - np.log(T)).ravel(), np.zeros(4))
    f, s, ky, kz = np.exp(r.x)
    pred = model(r.x)
    out[grp] = dict(floor_scale=f, slope_scale=s, k=[1.0, ky, kz], rms_log_err=float(np.sqrt(np.mean(r.fun ** 2))),
                    target=T.round(4).tolist(), fitted=pred.round(4).tolist(), before=np.sqrt(Fm ** 2 + Sm ** 2).round(4).tolist())
    out.setdefault("imu_overrides", {})
    out["imu_overrides"][fk] = round(base[fk] * f, 4); out["imu_overrides"][sk] = round(base[sk] * s, 4)
    pre = "vib_ax_" if grp == "accel" else "vib_gy_"
    out["imu_overrides"].update({pre + "x": 1.0, pre + "y": round(ky, 3), pre + "z": round(kz, 3)})
    print(grp, "floor x%.3f slope x%.3f k" % (f, s), [1.0, round(ky, 3), round(kz, 3)], "rms log err %.2f" % out[grp]["rms_log_err"])
    print("  target", T.round(3).tolist()); print("  fitted", pred.round(3).tolist())
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out["imu_overrides"]))
