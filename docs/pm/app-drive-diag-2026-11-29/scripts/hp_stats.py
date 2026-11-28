"""영상의 헤어핀(왼쪽 아래, 중심 (-4.6, -5.4))을 지날 때마다: 진입 1.2 s 동안의 속도 초과(화면 속도 - 요구), 요구 속도의 가장 가파른
감속(0.3 s), 실제 최소 종가속, 조향 명령이 한계(24°)에 닿은 비율, 최대 |β|, 스핀(|β| > 45°) 여부, 벽 세게 닿음 여부.
python hp_stats.py 이름 ..."""
import sys

import numpy as np

R = "/data/pm-app-drive-diag-2026-11-29/runs/"
HP = np.array([-4.6, -5.4])
for nm in sys.argv[1:]:
    D = dict(np.load(R + nm + ".npz"))
    rows = []
    for i in range(D["t"].shape[0]):
        t, x, y = D["t"][i], D["x"][i], D["y"][i]
        vx, vy = D["vx"][i], D["vy"][i]
        sp = np.hypot(vx, vy)
        beta = np.degrees(np.arctan2(vy, np.maximum(np.abs(vx), 0.3)))
        d = np.hypot(x - HP[0], y - HP[1])
        inside = d < 1.0
        k = 1
        while k < len(t):
            if inside[k] and not inside[k - 1] and t[k] > 5:
                a, b = max(0, k - 48), min(len(t), k + 40)        # 1.2 s before entering the 1 m circle .. 1.0 s after
                w = slice(a, k)
                cv = D["cmd_v"][i]
                drop = max(((cv[j] - cv[j + 12]) / 0.3) for j in range(a, k - 12)) if k - a > 13 else np.nan
                rows.append({"over": float((vx[w] - cv[w]).max()), "cmd_dec": float(drop), "ax_min": float(D["ax"][i][a:b].min()),
                             "lock": float((np.abs(D["cmd_steer"][i][a:b]) > 0.41).mean()), "beta": float(np.abs(beta[a:b]).max()),
                             "spin": bool((np.abs(beta[a:b]) > 45).any()),
                             "hard": bool(((D["on_wall"][i][a:b] > 0) & (D["c_sev"][i][a:b] >= 1.0)).any()),
                             "v_in": float(sp[k - 24])})
                k += 60
            k += 1
    if not rows:
        print(nm, "no passes"); continue
    f = lambda key: np.array([r[key] for r in rows], float)
    print(f"{nm:24s} n{len(rows):3d} v{np.median(f('v_in')):.2f} | 속도 초과(화면-요구) 중앙 {np.median(f('over')):.2f} p90 {np.percentile(f('over'), 90):.2f} m/s"
          f" | 요구 감속 최대 중앙 {np.nanmedian(f('cmd_dec')):.1f} m/s² | 최소 ax 중앙 {np.median(f('ax_min')):.1f} | 조향 한계 시간 {100 * f('lock').mean():.0f} %"
          f" | 최대|β| 중앙 {np.median(f('beta')):.0f}° | 스핀 {100 * f('spin').mean():.0f} % | 세게 닿음 {100 * f('hard').mean():.0f} %")
