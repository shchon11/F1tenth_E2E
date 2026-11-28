"""4단계: 측정 경로 지연 분리. LiDAR 스캔 정합 회전(IMU 와 독립)을 기준으로 각 요레이트 신호의 시각 어긋남 c 를 잰다.

모형: theta_k = g * integral_{A_k - c}^{B_k - c} w(t) dt
  theta_k = 연속 스캔 k, k+1 의 ICP 요 증분, A_k, B_k = 두 스캔의 정규화 시각(등간격 시계의 아래 껍질; common.regularize)
  w(t) = 비교할 요레이트 신호 (자기 시각 기준).
  부호 주의: 적분 구간을 A - c 로 두었으므로 c = (LiDAR 시각의 늦음) - (신호 시각의 늦음).
  즉 c < 0 이면 그 신호가 LiDAR 정규화 시각보다 |c| 만큼 늦게 찍힘. 보고서의 '신호 늦음' = -c.
  (검산: /odom 각속도는 IMU 를 22 ms 늦게 옮긴 신호인데 c 가 IMU 보다 22 ms 더 음수로 나옴.)
  c 를 -80..+150 ms (0.5 ms 간격)에서 훑어 RMS 최소 + 포물선 보간. g 는 최소제곱.
신호: imu (헤더 stamp), imu_reg (IMU stamp 를 50 Hz 등간격 시계 아래 껍질로), imu_rec (bag 기록 시각),
      filt (/imu/filtered_angular_velocity, 기록 시각), odom (/odom twist.angular.z, stamp),
      carstate (/car_state/odom 각속도, stamp), pf_yaw (/pf/pose/odom 요각의 미분, stamp)
사용 표본: v >= 1 m/s, ICP 대응점 >= 300, 잔차 <= 2 cm, 연속 번호 스캔.
불확실도: 10 s 블록 부트스트랩 (200회).
출력: WORK/sensors.json
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import Bag, WORK, all_moving, regularize, q, lidar_yawrate

CS = np.arange(-0.080, 0.1505, 0.0005)


def cumint(t, w):
    c = np.concatenate([[0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(t))])
    return c


def signals(b):
    out = {}
    t, g = b.gyro_z('stamp')
    out['imu'] = (t, g)
    out['imu_reg'] = (regularize(t, 0.02)[0], g)
    out['imu_rec'] = (b.gyro_z('rec')[0], g)
    if b.has('imu__filtered_angular_velocity'):
        a = b['imu__filtered_angular_velocity']
        gg = a[:, 1] if not b.name.startswith(('20260714', '20260725')) else np.deg2rad(a[:, 1])
        out['filt'] = (a[:, 0], gg)
    if b.has('odom'):
        a = b['odom']
        out['odom'] = (a[:, 1], a[:, 7])
    if b.has('car_state__odom'):
        a = b['car_state__odom']
        out['carstate'] = (a[:, 1], a[:, 7])
    if b.has('pf__pose__odom'):
        a = b['pf__pose__odom']
        yaw = np.unwrap(a[:, 4])
        tt = a[:, 1]
        ok = np.concatenate([[True], np.diff(tt) > 1e-4])
        tt, yaw = tt[ok], yaw[ok]
        w = np.gradient(yaw, tt)
        out['pf_yaw'] = (tt, w)
    return out


def align(A, B, th, sig):
    t, w = sig
    o = np.argsort(t)
    t, w = t[o], w[o]
    ci = cumint(t, w)
    best = []
    for c in CS:
        ia = np.interp(A - c, t, ci)
        ib = np.interp(B - c, t, ci)
        x = ib - ia
        g = np.dot(x, th) / max(np.dot(x, x), 1e-12)
        best.append(np.mean((th - g * x) ** 2))
    best = np.array(best)
    i = int(np.argmin(best))
    if 0 < i < len(CS) - 1:
        y0, y1, y2 = best[i - 1], best[i], best[i + 1]
        den = y0 - 2 * y1 + y2
        dd = 0.5 * (y0 - y2) / den if den > 0 else 0.0
    else:
        dd = 0.0
    c = CS[i] + dd * (CS[1] - CS[0])
    ia = np.interp(A - c, t, ci)
    ib = np.interp(B - c, t, ci)
    x = ib - ia
    g = float(np.dot(x, th) / np.dot(x, x))
    return float(c), g, float(np.sqrt(best[i])), best


def main():
    res = {}
    for car in ('comp', 'pre'):
        for p in all_moving(car):
            b = Bag(p)
            p_sm = os.path.join(WORK, 'scanmatch', b.name + '.npz')
            if not os.path.exists(p_sm):
                continue
            sm = np.load(p_sm)['sm']
            S = b.scans()
            reg, rres, n, P = regularize(S['stamp'], 0.02505)
            k = sm[:, 0].astype(int)
            A, B = reg[k], reg[k + 1]
            dn = n[k + 1] - n[k]
            tv, v = b.speed()
            vv = np.interp(A, tv, v)
            ok = (sm[:, 6] >= 300) & (sm[:, 7] <= 0.02) & (dn == 1) & (vv >= 1.0)
            A, B, th = A[ok], B[ok], sm[ok, 3]
            if len(th) < 200:
                continue
            sigs = signals(b)
            r = {'n': int(len(th))}
            blocks = np.floor((A - A[0]) / 10.0).astype(int)
            for name, sig in sigs.items():
                c, g, rms, curve = align(A, B, th, sig)
                # 블록 부트스트랩
                rng = np.random.default_rng(0)
                ub = np.unique(blocks)
                cs = []
                for _ in range(200 if name in ('imu', 'imu_reg') else 60):
                    pick = rng.choice(ub, len(ub))
                    idx = np.concatenate([np.where(blocks == u)[0] for u in pick])
                    cs.append(align(A[idx], B[idx], th[idx], sig)[0])
                r[name] = dict(c_ms=round(1e3 * c, 2), ci_ms=[round(1e3 * np.percentile(cs, 2.5), 2), round(1e3 * np.percentile(cs, 97.5), 2)],
                               gain=round(g, 4), rms_mrad=round(1e3 * rms, 3))
            res[b.name] = dict(car=car, **r)
            print(b.name[:45], r['n'], ' '.join('%s c=%.1f[%.1f,%.1f] g=%.3f' % (k2, v2['c_ms'], v2['ci_ms'][0], v2['ci_ms'][1], v2['gain'])
                                               for k2, v2 in r.items() if isinstance(v2, dict)), flush=True)
    # 차별 합산: bag 값의 중앙값과 bag 단위 부트스트랩
    summ = {}
    for car in ('comp', 'pre'):
        for name in ('imu', 'imu_reg', 'imu_rec', 'filt', 'odom', 'carstate', 'pf_yaw'):
            x = np.array([r[name]['c_ms'] for r in res.values() if r['car'] == car and name in r])
            gn = np.array([r[name]['gain'] for r in res.values() if r['car'] == car and name in r])
            if len(x):
                rng = np.random.default_rng(0)
                bs = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(2000)]
                summ['%s_%s' % (car, name)] = dict(n_bags=int(len(x)), median=round(float(np.median(x)), 2),
                                                   bag_range=[round(float(x.min()), 2), round(float(x.max()), 2)],
                                                   ci=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
                                                   gain_med=round(float(np.median(gn)), 4))
    json.dump(dict(per_bag=res, summary=summ), open(os.path.join(WORK, 'sensors.json'), 'w'), indent=1)
    for k, v in summ.items():
        print(k, v)


if __name__ == '__main__':
    main()
