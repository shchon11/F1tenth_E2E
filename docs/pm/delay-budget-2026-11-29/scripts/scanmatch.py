"""4단계 준비: IMU 와 독립인 회전 측정. 연속 LiDAR 스캔 (k, k+1) 의 점-선 ICP 로 요 증분을 구한다.

- 초기값: 회전 0, 전진 = 바퀴 속도 x 스캔 간격 (요 정보는 넣지 않음 -> IMU 와 독립).
- 대응점: 기준 스캔의 최근접 점, 법선은 인접 빔 4개로 추정 (빔 간격 > 0.15 m 인 모서리는 제외).
- 반복 12회, 거리 문턱 0.30 -> 0.08 m 로 줄임, 잔차 상위 20 % 제외.
출력: WORK/scanmatch/<bag>.npz (k, stamp_k, stamp_k1, theta, tx, ty, n_in, rms)
"""
import os
import sys
import time
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from common import Bag, WORK, all_moving

OUT = os.path.join(WORK, 'scanmatch')


def to_points(rng, ang, rmax=12.0):
    ok = np.isfinite(rng) & (rng > 0.08) & (rng < rmax)
    x = rng * np.cos(ang)
    y = rng * np.sin(ang)
    return np.c_[x, y], ok


def normals(P, ok):
    n = len(P)
    N = np.full((n, 2), np.nan)
    good = np.zeros(n, bool)
    for s in (2,):
        i = np.arange(s, n - s)
        a, b = P[i - s], P[i + s]
        okk = ok[i - s] & ok[i + s] & ok[i]
        d = b - a
        ln = np.hypot(d[:, 0], d[:, 1])
        okk &= (ln > 1e-4) & (ln < 0.15 * 2 * s / 2 + 0.05)
        # 이웃이 한 직선 위에 있는지 (가운데 점의 직선 거리)
        nn = np.c_[-d[:, 1], d[:, 0]] / np.maximum(ln, 1e-9)[:, None]
        dev = np.abs(np.sum((P[i] - a) * nn, 1))
        okk &= dev < 0.02
        N[i[okk]] = nn[okk]
        good[i[okk]] = True
    return N, good


def icp(P, okP, Q, okQ, init, iters=12):
    N, gN = normals(P, okP)
    idx = np.where(gN)[0]
    if len(idx) < 100:
        return None
    tree = cKDTree(P[idx])
    Qv = Q[okQ]
    th, tx, ty = init
    thr = np.linspace(0.30, 0.08, iters)
    for it in range(iters):
        c, s = np.cos(th), np.sin(th)
        Qt = np.c_[c * Qv[:, 0] - s * Qv[:, 1] + tx, s * Qv[:, 0] + c * Qv[:, 1] + ty]
        dist, j = tree.query(Qt, distance_upper_bound=thr[it])
        m = np.isfinite(dist)
        if m.sum() < 80:
            return None
        pj = P[idx[j[m]]]
        nj = N[idx[j[m]]]
        qt = Qt[m]
        r = np.sum((qt - pj) * nj, 1)
        # 상위 20 % 잔차 제외
        cut = np.percentile(np.abs(r), 80)
        w = np.abs(r) <= cut
        qt, nj, r = qt[w], nj[w], r[w]
        # d(Rq+t)/dth = [-(qt_y - ty), qt_x - tx]
        J = np.c_[nj[:, 0] * -(qt[:, 1] - ty) + nj[:, 1] * (qt[:, 0] - tx), nj[:, 0], nj[:, 1]]
        H = J.T @ J
        g = J.T @ r
        try:
            dx = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None
        th += dx[0]; tx += dx[1]; ty += dx[2]
        if np.max(np.abs(dx)) < 1e-6:
            break
    return th, tx, ty, int(len(r)), float(np.sqrt(np.mean(r ** 2)))


def run(prefix):
    b = Bag(prefix)
    S = b.scans()
    if S is None:
        return
    meta = S['meta']
    R = S['ranges']
    n, nb = R.shape
    ang = meta[0] + meta[2] * np.arange(nb)
    st = S['stamp']
    tv, v = b.speed() if b.has('sensors__core') else (None, None)
    out = []
    t0 = time.time()
    prev = to_points(R[0], ang)
    for k in range(n - 1):
        cur = to_points(R[k + 1], ang)
        dt = st[k + 1] - st[k]
        vk = float(np.interp(st[k], tv, v)) if tv is not None else 0.0
        res = icp(prev[0], prev[1], cur[0], cur[1], (0.0, vk * 0.025 * max(1, round(dt / 0.025)), 0.0))
        if res is not None:
            out.append((k, st[k], st[k + 1]) + res)
        prev = cur
    a = np.asarray(out, float)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, b.name + '.npz'), sm=a, meta=meta)
    print(b.name, n, len(a), '%.1fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    pre = sys.argv[1:] or (all_moving('comp') + all_moving('pre'))
    for p in pre:
        name = [x for x in os.listdir(OUT) if x.startswith(p)] if os.path.isdir(OUT) else []
        if name:
            print('skip', p)
            continue
        run(p)
