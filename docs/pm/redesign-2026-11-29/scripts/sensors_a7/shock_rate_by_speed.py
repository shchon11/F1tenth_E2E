"""대회 bag(race_bags/cache)의 IMU 가속도 x에서 큰 충격(5 Hz 고역통과 뒤 |a| > 문턱)의 초당 횟수를 속도 구간별로 -- 시뮬 충격 모형
(shock_rate 2.4 /s 움직임, 크기 >= 10.3 m/s^2 Pareto 1.6, 0.3 m/s부터 다 켜짐)이 속도와 무관한지 보려고. 사건 = 문턱 넘는 표본, 0.1 s
안의 것은 하나로. 접촉으로 보이는 |a_xy| >= 2.5 g 앞뒤 0.5 s는 imu_noise.json과 같이 뺌. 인자: 출력 json"""
import glob, json, sys
import numpy as np
from scipy.signal import butter, sosfiltfilt

TH = [0.5, 1.0]      # [g]
BINS = [(0.05, 1), (1, 2), (2, 4), (4, 6), (6, 20)]
cnt = {f"{a}-{b}": {str(t): 0 for t in TH} for a, b in BINS}; secs = {f"{a}-{b}": 0.0 for a, b in BINS}
for fn in sorted(glob.glob("/data/tenth/external/jetson_2026-11-29/race_bags/cache/*.npz")):
    z = np.load(fn, allow_pickle=True)
    imu, core = z["imu"], z["core"]
    if len(imu) < 500 or len(core) < 10:
        continue
    t = imu[:, 0]; ax = imu[:, 2]; ay = imu[:, 3]
    v = np.interp(t, core[:, 0], np.abs(core[:, 2]) / 4204.0)
    gaps = np.flatnonzero(np.diff(t) > 0.035)
    segs = np.split(np.arange(len(t)), gaps + 1)
    for sg in segs:
        if len(sg) < 100:
            continue
        hp = sosfiltfilt(butter(4, 5.0, "highpass", fs=50.0, output="sos"), ax[sg])
        big = np.hypot(ax[sg], ay[sg]) >= 2.5
        bad = np.zeros(len(sg), bool)
        for k in np.flatnonzero(big):
            bad[max(0, k - 25): k + 26] = True
        for a, b in BINS:
            m = (v[sg] >= a) & (v[sg] < b) & ~bad
            key = f"{a}-{b}"
            secs[key] += m.sum() / 50.0
            for th in TH:
                ev = np.flatnonzero(m & (np.abs(hp) > th))
                if len(ev):
                    cnt[key][str(th)] += int(1 + (np.diff(ev) > 5).sum())
out = {k: dict(seconds=round(secs[k], 1), **{f"rate_per_s_over_{th}g": round(cnt[k][str(th)] / max(secs[k], 1e-9), 3) for th in TH}) for k in secs}
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[1], "w"), indent=1)
