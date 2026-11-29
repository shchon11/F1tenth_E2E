"""IMU 진동 다시 맞춤 2판: 충격(shock_*, 큰 충격의 초과 빈도에 따로 맞춘 값)은 그대로 두고 배경으로 더함.
std_axis(v)^2 = k_axis^2 (f^2 F_axis(v)^2 + s^2 S_axis(v)^2) + Sh_axis(v)^2  (F, S = 충격 뺀 바닥만 / 기울기만, Sh = 충격만; 시뮬 측정)
실측 = race_bags/imu_noise.json win_median_hp5_std (5 Hz 고역통과, 1.28 s 창 표준편차의 중앙). 로그 오차 최소제곱, x 축 배수 1.
출력: ImuParams 덮어쓰기 + 맞춘 값 표"""
import json, os, sys
import numpy as np
from scipy.optimize import least_squares

D = os.path.dirname(os.path.abspath(__file__))
F = json.load(open(os.path.join(D, "imu_floorns.json"))); S = json.load(open(os.path.join(D, "imu_slopens.json")))
H = json.load(open(os.path.join(D, "imu_shock.json")))
R = json.load(open("/data/tenth/external/jetson_2026-11-29/race_bags/imu_noise.json"))["per_speed_bin"]
SP = ["0.5", "1.5", "3", "5", "7"]; BINS = ["0-1", "1-2", "2-4", "4-6", ">6"]
base = dict(vib_accel_floor=5.84, vib_accel=1.223, vib_gyro_floor=0.608, vib_gyro=0.165)
out = {"imu_overrides": {}}
for grp, key, axes, fk, sk, pre in (("accel", "accel_g", ["acc_x", "acc_y", "acc_z"], "vib_accel_floor", "vib_accel", "vib_ax_"),
                                    ("gyro", "gyro_rad_s", ["gyr_x", "gyr_y", "gyr_z"], "vib_gyro_floor", "vib_gyro", "vib_gy_")):
    Fm, Sm, Hm = (np.array([X[v][key] for v in SP]) for X in (F, S, H))
    T = np.array([[R[b][ax]["win_median_hp5_std"] for ax in axes] for b in BINS])

    def model(p):
        f, s, ky, kz = np.exp(p)
        k = np.array([1.0, ky, kz])
        return np.sqrt(k[None] ** 2 * (f ** 2 * Fm ** 2 + s ** 2 * Sm ** 2) + Hm ** 2)

    r = least_squares(lambda p: (np.log(model(p)) - np.log(T)).ravel(), np.zeros(4), bounds=([-12] * 4, [3] * 4))
    f, s, ky, kz = np.exp(r.x)
    out[grp] = dict(floor_scale=float(f), slope_scale=float(s), k=[1.0, float(ky), float(kz)], rms_log_err=float(np.sqrt(np.mean(r.fun ** 2))),
                    target=T.round(4).tolist(), fitted=model(r.x).round(4).tolist(), shocks_alone=Hm.round(4).tolist())
    out["imu_overrides"].update({fk: round(base[fk] * f, 4), sk: round(base[sk] * s, 4), pre + "x": 1.0, pre + "y": round(float(ky), 3),
                                 pre + "z": round(float(kz), 3)})
    print(grp, "floor x%.3f slope x%.3f k" % (f, s), [1.0, round(ky, 3), round(kz, 3)], "rms log err %.2f" % out[grp]["rms_log_err"])
    print("  target", T.round(3).tolist()); print("  fitted", model(r.x).round(3).tolist()); print("  shocks", Hm.round(3).tolist())
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out["imu_overrides"]))
