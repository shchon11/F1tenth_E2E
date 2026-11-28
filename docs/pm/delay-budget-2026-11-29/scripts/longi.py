"""5단계: 종방향. 속도 명령(/commands/motor/speed, ERPM) 계단 -> 모터 전류·회전수(/sensors/core) 반응.

사건 기준 (응답을 보기 전에 고정):
 - 명령 속도 c(t) = ERPM 명령 / 이득, 0차 유지 5 ms 격자. 조용한 앞 구간 0.15 s 동안 c 의 최대-최소 <= 0.1 m/s.
 - t0 = 처음 바뀐 명령의 기록 시각, t0 부터 0.10 s 안에 |c - c(t0-)| >= 0.5 m/s.
 - 가속 사건: 명령이 올라가고 v(t0) >= 0.3 m/s 또는 정지 출발 포함 (따로 표시).
   제동 사건: 명령이 내려가고 새 명령이 실제 속도보다 0.5 m/s 이상 낮음.
 - 사건 사이 간격 >= 0.5 s.
측정 (/sensors/core 의 stamp = 드라이버가 VESC 패킷을 받은 시각):
 - 전류 시작: 앞 0.15 s 평균 대비 사건 방향으로 max(3 s, 2 A) 를 처음 넘고 다음 표본도 넘는 때 (선형 보간).
 - 속도 시작: 앞 0.15 s 직선 외삽 대비 사건 방향으로 max(3 s, 0.05 m/s) 를 처음 넘는 때.
 - 속도 오름: 명령 변화량의 10 / 50 / 90 % 에 처음 닿는 때 (1.5 s 안에 닿을 때만).
 - IMU 종가속도 시작 (같은 VESC 패킷 묶음이지만 다른 센서): 앞 평균 대비 max(3 s, 0.5 m/s^2).
출력: WORK/longi.json
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import Bag, WORK, all_moving, zoh, q, boot_ci

DT = 0.005
Q = 0.15


def onset(t, x, t0, sgn, floor, trend=False):
    m = (t >= t0 - Q) & (t <= t0)
    if m.sum() < 4:
        return None, None
    if trend:
        A = np.c_[np.ones(m.sum()), t[m] - t0]
        c, *_ = np.linalg.lstsq(A, x[m], rcond=None)
        base = lambda tt: c[0] + c[1] * (tt - t0)
        s = np.std(x[m] - A @ c)
    else:
        mu = np.mean(x[m])
        base = lambda tt: mu
        s = np.std(x[m])
    thr = max(3 * s, floor)
    mm = (t > t0) & (t <= t0 + 0.6)
    tt = t[mm]
    dev = sgn * (x[mm] - base(tt))
    ab = dev > thr
    idx = np.where(ab[:-1] & ab[1:])[0]
    if not len(idx):
        return None, s
    k = idx[0]
    if k == 0:
        return float(tt[0] - t0), s
    return float(tt[k - 1] + (thr - dev[k - 1]) / (dev[k] - dev[k - 1]) * (tt[k] - tt[k - 1]) - t0), s


def main():
    rows = []
    for car in ('comp', 'pre'):
        for p in all_moving(car):
            b = Bag(p)
            if not b.has('sensors__core'):
                continue
            mc = b['commands__motor__speed']
            tc, c = mc[:, 0], mc[:, 1] / b.C['erpm']
            core = b['sensors__core']
            tk, vk, ik = core[:, 1], core[:, 2] / b.C['erpm'], core[:, 3]
            ta, acc = b.accel()
            ax = acc[:, 0]
            tg = np.arange(max(tc[0], tk[0]) + 0.5, min(tc[-1], tk[-1]) - 1.6, DT)
            cg = zoh(tc, c, tg)
            vg = np.interp(tg, tk, vk)
            nq = int(Q / DT)
            i = nq
            last = -1e9
            while i < len(tg) - int(1.6 / DT):
                if abs(cg[i] - cg[i - 1]) < 1e-6 or tg[i] - last < 0.5 or np.ptp(cg[i - nq:i]) > 0.1:
                    i += 1
                    continue
                c0 = cg[i - 1]
                w = cg[i:i + 21] - c0
                k = int(np.argmax(np.abs(w)))
                if abs(w[k]) < 0.5:
                    i += 1
                    continue
                sgn = np.sign(w[k])
                newc = c0 + w[k]
                kind = None
                if sgn > 0:
                    kind = 'accel_from_rest' if vg[i] < 0.3 else 'accel'
                elif newc < vg[i] - 0.5:
                    kind = 'brake'
                if kind is None:
                    i += 1
                    continue
                j = np.searchsorted(tc, tg[i] - DT + 1e-9)
                t0 = tc[j] if j < len(tc) and tc[j] <= tg[i] + 1e-9 else tg[i]
                e = dict(bag=p, car=car, kind=kind, t0=float(t0), c0=float(c0), dc=float(w[k]), v0=float(vg[i]))
                e['on_cur'], e['cur_noise'] = onset(tk, ik, t0, sgn, 2.0)
                e['on_spd'], _ = onset(tk, vk, t0, sgn, 0.05, trend=True)
                e['on_acc'], _ = onset(ta, ax, t0, sgn, 0.5)
                # 속도 오름 (명령 변화량 기준)
                mm = (tk > t0) & (tk <= t0 + 1.5)
                dv = sgn * (vk[mm] - vg[i])
                tt = tk[mm]
                for pct in (0.1, 0.5, 0.9):
                    kk = np.where(dv >= pct * abs(w[k]))[0]
                    if len(kk):
                        kk = kk[0]
                        e['t%d' % int(pct * 100)] = float((tt[kk] if kk == 0 else tt[kk - 1] + (pct * abs(w[k]) - dv[kk - 1]) / (dv[kk] - dv[kk - 1]) * (tt[kk] - tt[kk - 1])) - t0)
                rows.append(e)
                last = tg[i]
                i += int(0.5 / DT)
    json.dump(rows, open(os.path.join(WORK, 'longi.json'), 'w'), indent=0)
    summ = {}
    for car in ('comp', 'pre'):
        for kind in ('accel', 'accel_from_rest', 'brake'):
            R = [r for r in rows if r['car'] == car and r['kind'] == kind]
            sm = {'n': len(R)}
            for f in ('on_cur', 'on_spd', 'on_acc', 't10', 't50', 't90'):
                x = np.array([r[f] for r in R if r.get(f) is not None])
                if len(x):
                    sm[f] = dict(n=int(len(x)), q=q(x * 1e3), med_ci=[round(1e3 * v, 1) for v in boot_ci(x)])
            summ['%s_%s' % (car, kind)] = sm
    json.dump(summ, open(os.path.join(WORK, 'longi_summary.json'), 'w'), indent=1)
    for k, v in summ.items():
        print(k, json.dumps(v))


if __name__ == '__main__':
    main()
