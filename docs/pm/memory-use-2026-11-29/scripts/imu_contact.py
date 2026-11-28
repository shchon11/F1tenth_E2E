"""접촉 신호가 이미 입력(IMU)에 들어가는가: 상자에 새로 닿은 결정 다음 결정의 입력(IMU 6개, 정규화됨)과 다른 결정을 가르는 정도.
대조: 같은 속도대의 보통 결정, 그리고 세게 감속한 보통 결정(속도 감소 상위 1 %). 인자: rec.npz [rec2.npz ...]"""
import sys
import numpy as np
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/docs/research/plan-output-2026-11-01/tools")
from rec_lib import Rec, auc  # noqa: E402
for fn in sys.argv[1:]:
    R = Rec(fn); m = np.load(fn[:-4] + "_mem.npz"); F = m["feat"].astype(np.float32)
    T = F.shape[0]
    imu = F[:, :, 256:262]                     # normalised gyro xyz, accel xyz (the decision's mean)
    v = np.abs(R.st[:T, :, 3].astype(float))
    on_box = R.d[:T, :, 1] > 0; on_hard = R.d[:T, :, 4] > 0; on_any = R.d[:T, :, :3].sum(-1) > 0
    # the IMU read at decision t+1 covers the control steps of decision t
    pos = np.zeros((T, F.shape[1]), bool); pos[1:] = on_box[:-1]
    posh = np.zeros_like(pos); posh[1:] = on_hard[:-1]
    neg = np.zeros_like(pos); neg[1:] = ~(on_any[:-1]); neg[:2] = False
    dv = np.zeros_like(v); dv[1:] = v[1:] - v[:-1]
    brake = neg & (dv < np.percentile(dv[neg], 1))
    acc_norm = np.linalg.norm(imu[..., 3:], axis=-1); gyr = np.abs(imu[..., 2])
    for nm, P in (("상자 접촉 시작(전부)", pos), ("상자 세게", posh)):
        if P.sum() < 3:
            continue
        x1, x0 = acc_norm[P], acc_norm[neg]
        xb = acc_norm[brake]
        print(f"{fn.split('/')[-1]} {nm} n {P.sum()}: 정규화 가속도 크기 중앙 {np.median(x1):.2f} (보통 결정 {np.median(x0):.2f}, 세게 감속 1 % {np.median(xb):.2f}); "
              f"AUC 접촉 vs 보통 {auc(np.concatenate([x1, x0]), np.concatenate([np.ones(len(x1)), np.zeros(len(x0))])):.3f}, "
              f"접촉 vs 세게 감속 {auc(np.concatenate([x1, xb]), np.concatenate([np.ones(len(x1)), np.zeros(len(xb))])):.3f}; "
              f"회전 속도 |z| AUC 접촉 vs 보통 {auc(np.concatenate([gyr[P], gyr[neg]]), np.concatenate([np.ones(P.sum()), np.zeros(neg.sum())])):.3f}")
