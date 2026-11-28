"""접촉 응답 점검: 벽에 1 m/s 이상으로 닿은 사건마다 닿기 직전 속력 대비 0.1 s 뒤 속력(유지 비율), 0.3 s 안에 멈춤(< 0.3 m/s) 여부.
실차 bag 대조값(params.py 주석, f1sim/calib/impacts.py: 대회 bag의 1 m/s 넘는 덕트 충돌 56건): 유지 비율 p10 0.00 / 중앙 0.52 / p90 0.77,
완전히 멈춤 14/56 (25 %).  또 화면 속도(vx)가 0.5 아래로 떨어진 '멈춤'이 접촉 때문인지 스핀 때문인지.
python contact_check.py 이름 ..."""
import sys

import numpy as np

R = "/data/pm-app-drive-diag-2026-11-29/runs/"
for nm in sys.argv[1:]:
    D = dict(np.load(R + nm + ".npz"))
    keep, stop, ang = [], [], []
    for i in range(D["t"].shape[0]):
        sp = np.hypot(D["vx"][i], D["vy"][i])
        on = np.where((D["on_wall"][i] > 0) & (D["c_sev"][i] >= 1.0))[0]
        for k in on:
            if k < 3 or k + 12 >= len(sp):
                continue
            v0 = sp[k - 2]
            if v0 < 1.0:
                continue
            keep.append(sp[k + 4] / v0)
            stop.append(bool((sp[k:k + 12] < 0.3).any()))
            ang.append(float(D["c_sev"][i][k] / v0))       # share of the speed that went into the wall (sin of the angle)
    keep, stop, ang = np.array(keep), np.array(stop), np.array(ang)
    if len(keep) == 0:
        print(f"{nm}: 세게 닿음 없음"); continue
    print(f"{nm:28s} n={len(keep):4d}  유지 비율 p10 {np.percentile(keep, 10):.2f} 중앙 {np.median(keep):.2f} p90 {np.percentile(keep, 90):.2f}"
          f" | 0.3 s 안에 멈춤 {100 * stop.mean():.0f} % | 벽 쪽 성분 비율 중앙 {np.median(ang):.2f}")
