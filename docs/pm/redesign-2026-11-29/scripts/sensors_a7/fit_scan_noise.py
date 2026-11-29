"""실차 LiDAR(UST-10LX) 정지 측정(2618 스캔, standtest A_scan_mean_std.npy: 빔마다 평균 거리, 표준편차, 누락률, 입사각)에서
거리 잡음 모형을 맞춤: log sd = a(거리 구간) + b(입사각 구간) (최소제곱, 입사각 30~50° 구간을 0), 빔마다의 나머지 퍼짐 = 로그정규 sigma.
누락률 5 % 넘는 빔은 뺌. 출력 json(모형 값 + 실측 표 재현)."""
import json, sys
import numpy as np

a = np.load("/data/tenth/external/jetson_2026-11-29/standtest/A_scan_mean_std.npy")
r, sd, pd, inc = a[0], a[1], a[2], a[3]
ok = np.isfinite(r) & np.isfinite(sd) & (sd > 0) & (pd < 0.05)
R_EDGES = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
I_EDGES = [0.0, 50.0, 65.0, 80.0, 90.01]           # first bin 0-50 (the table's 30-50 plus the few below)
ri = np.digitize(r, R_EDGES) - 1; ii = np.digitize(inc, I_EDGES) - 1
use = ok & (ri >= 0) & (ri < 5) & np.isfinite(inc) & (ii >= 0) & (ii < 4)
X = np.zeros((use.sum(), 5 + 3))
X[np.arange(use.sum()), ri[use]] = 1.0
for k in (1, 2, 3):
    X[ii[use] == k, 5 + k - 1] = 1.0
y = np.log(sd[use])
coef, *_ = np.linalg.lstsq(X, y, rcond=None)
res = y - X @ coef
sigma = float(np.std(res))
out = dict(range_edges_m=R_EDGES, range_sd_mm=[float(1e3 * np.exp(c)) for c in coef[:5]],
           incidence_edges_deg=I_EDGES, incidence_factor=[1.0] + [float(np.exp(c)) for c in coef[5:]],
           beam_lognormal_sigma=sigma, n_beams=int(use.sum()),
           random_dropout=float(pd[pd <= 0.99].mean()), n_always_invalid=int((pd > 0.99).sum()))
# reproduce the tables (median of the model sd over the same beams, without the per-beam spread)
pred = np.exp(X @ coef)
out["check_by_range_median_mm"] = {f"{R_EDGES[k]}-{R_EDGES[k+1]}": [float(1e3 * np.median(sd[use][ri[use] == k])), float(1e3 * np.median(pred[ri[use] == k]))] for k in range(5) if (ri[use] == k).any()}
out["check_by_incidence_median_mm"] = {f"{I_EDGES[k]}-{I_EDGES[k+1]}": [float(1e3 * np.median(sd[use][ii[use] == k])), float(1e3 * np.median(pred[ii[use] == k]))] for k in range(4) if (ii[use] == k).any()}
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[1], "w"), indent=1)
