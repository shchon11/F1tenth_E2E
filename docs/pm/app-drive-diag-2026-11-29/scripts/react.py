"""상자 반응 시간(개입의 부작용): 같은 시드·같은 차 수로 상자 있는 세션과 없는 세션을 짝지어 돌리면, 상자가 LiDAR에 처음 잡히기
전까지 두 궤적은 비트까지 같다(같은 GPU, 결정적). 차마다
  t_seen = 두 세션의 스캔 합이 처음 달라진 시각(상자가 처음 보인 때)
  t_div  = 그 뒤 조향 명령이 0.5° 넘게 / 위치가 5 cm 넘게 처음 갈라진 시각
반응 시간 = t_div - t_seen (첫 상자만). 상자 세션의 상자 접촉(세게 ≥ 1 m/s 포함)도 센다.
python react.py 무상자이름:상자이름 ..."""
import sys

import numpy as np

R = "/data/pm-app-drive-diag-2026-11-29/runs/"
for pair in sys.argv[1:]:
    a, b = pair.split(":")
    A, Bx = dict(np.load(R + a + ".npz")), dict(np.load(R + b + ".npz"))
    n = min(A["t"].shape[0], Bx["t"].shape[0])
    r_cmd, r_pos, pre_same, seen_t = [], [], [], []
    for i in range(n):
        ds = np.abs(A["scan_sum"][i] - Bx["scan_sum"][i])
        k0 = np.where(ds > 1e-6)[0]
        if len(k0) == 0:
            continue
        k0 = int(k0[0])
        dpos = np.hypot(A["x"][i] - Bx["x"][i], A["y"][i] - Bx["y"][i])
        dcmd = np.degrees(np.abs(A["cmd_steer"][i] - Bx["cmd_steer"][i]))
        pre_same.append(float(dpos[:k0].max() if k0 > 0 else 0.0))
        seen_t.append(float(A["t"][i][k0]))
        kc = np.where(dcmd[k0:] > 0.5)[0]
        kp = np.where(dpos[k0:] > 0.05)[0]
        if len(kc):
            r_cmd.append(float(kc[0] * 0.025))
        if len(kp):
            r_pos.append(float(kp[0] * 0.025))
    onp = Bx.get("on_prop")
    sev = Bx["c_sev"]
    n_prop = float(onp.sum() / Bx["t"].shape[0]) if onp is not None else float("nan")
    hard_prop = float(((onp > 0) & (sev >= 1.0)).sum() / Bx["t"].shape[0]) if onp is not None else float("nan")
    q = lambda v: f"중앙 {np.median(v):.2f} p90 {np.percentile(v, 90):.2f} s (n {len(v)})" if v else "-"
    print(f"{b:28s} 처음 보인 시각 중앙 {np.median(seen_t) if seen_t else float('nan'):.1f} s | 보이기 전 최대 위치 차 {max(pre_same) if pre_same else float('nan'):.1e} m"
          f" | 반응(명령 0.5°) {q(r_cmd)} | 반응(위치 5 cm) {q(r_pos)} | 상자 접촉/세션 {n_prop:.2f} (세게 {hard_prop:.2f})")
