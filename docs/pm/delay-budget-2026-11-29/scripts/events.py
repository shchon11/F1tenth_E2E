"""3단계 (사건별): 조향이 급하게 바뀐 사건에서 요레이트 반응의 시작(순수 지연)과 오름 시간.

사건 선택 기준 (요레이트를 보기 전에 고정, 조향·속도만으로 정함):
 공통: 적용 조향 d(t) (= /sensors/servo_position_command 를 차별 변환식으로 역변환, 0차 유지, 5 ms 격자).
   - 조용한 앞 구간: t0 이전 Q = 0.15 s 동안 d 의 최대-최소 <= 0.02 rad.
   - 변화: t0 부터 0.10 s 안에 |d - d(t0-)| >= 0.06 rad (평균 0.6 rad/s 이상). t0 = 처음 바뀐 명령의 시각.
   - 속도: 바퀴 속도 v(t0) >= 1.0 m/s, [t0-0.15, t0+0.35] 동안 v 변화 <= 25 %.
   - 클램프: [t0-0.15, t0+0.35] 동안 서보 명령이 창 끝(잘림)에 닿지 않을 것.
   - 사건 사이 간격 >= 0.5 s.
 종류 S (계단): 위에 더해 변화가 50 ms 안에 끝나고 (|d(t0+0.05) - d(t0-)| >= 0.9 x 최종 변화), 이후 0.25 s 동안
   d 가 새 값에서 0.03 rad 안에 유지. -> 오름 시간(10-90 %)과 겉보기 지연(50 %)을 이 종류에서만 낸다.
 종류 K (꺾임): 공통 기준만. -> 반응 시작(순수 지연)만.
측정:
 - 기준선: [t0-0.15, t0] 의 IMU gz 에 직선 맞춤, 잡음 s = 잔차 표준편차 (하한 0.02 rad/s).
 - 시작 t_on(문턱): 기준선 외삽 대비 변화가 조향 방향으로 max(3s, 0.05 rad/s) 를 처음 넘고 다음 표본도 넘는 때,
   두 표본 사이 선형 보간.
 - 시작 t_on(꺾은선): [t0-0.15, t50] 의 gz 에 r0 + s0 (t-t0) + c max(0, t-t_on) 를 맞춤 (t_on 1 ms 격자).
 - S 사건: 최종값 = [t0+0.20, t0+0.30] gz 평균, t10/t50/t90 = 기준선 대비 변화의 10/50/90 % 를 처음 넘는 시각.
 - 시각: 명령 = bag 기록 시각 (드라이버 발행 + 약 0.3 ms, 2단계에서 잼), IMU = 헤더 stamp (VESC 패킷 수신 시각).
출력: WORK/events.json
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import Bag, WORK, SPLIT, all_moving, zoh, q, boot_ci

DT = 0.005
Q = 0.15


def baseline(tg, g, t0):
    m = (tg >= t0 - Q) & (tg <= t0)
    if m.sum() < 5:
        return None
    A = np.c_[np.ones(m.sum()), tg[m] - t0]
    c, *_ = np.linalg.lstsq(A, g[m], rcond=None)
    s = max(float(np.std(g[m] - A @ c)), 0.02)
    return c, s


def find_events(b):
    ts, dl, sv = b.steer_applied()
    tr, dr, sr = b.steer_requested()
    tv, v = b.speed()
    tg = np.arange(max(ts[0], tv[0]) + 0.5, min(ts[-1], tv[-1]) - 0.5, DT)
    d = zoh(ts, dl, tg)
    vv = np.interp(tg, tv, v)
    clipped = zoh(tr, ((sr < b.C['lo'] - 1e-6) | (sr > b.C['hi'] + 1e-6)).astype(float), tg)
    nq = int(Q / DT)
    ev = []
    last = -1e9
    i = nq
    N = len(tg)
    while i < N - int(0.40 / DT):
        if not (abs(d[i] - d[i - 1]) > 1e-6):
            i += 1
            continue
        t0 = tg[i]
        dpre = d[i - 1]
        pre = d[i - nq:i]
        if np.ptp(pre) > 0.02 or t0 - last < 0.5:
            i += 1
            continue
        w = d[i:i + int(0.10 / DT) + 1] - dpre
        k = np.argmax(np.abs(w))
        if abs(w[k]) < 0.06:
            i += 1
            continue
        sgn = np.sign(w[k])
        win = slice(i - nq, i + int(0.35 / DT))
        if vv[i] < 1.0 or np.ptp(vv[win]) > 0.25 * vv[i] or np.nanmax(clipped[win]) > 0:
            i += 1
            continue
        # 시각 t0 는 격자가 아니라 실제 명령 기록 시각으로
        j = np.searchsorted(ts, t0 - DT + 1e-9)
        t0x = ts[j] if j < len(ts) and ts[j] <= t0 + 1e-9 else t0
        final = d[i + int(0.05 / DT)] - dpre
        post = d[i + int(0.05 / DT):i + int(0.30 / DT)]
        step = (abs(final) >= 0.9 * abs(w[k])) and np.all(np.abs(post - post[0]) <= 0.03)
        # 명령이 50 % 에 닿은 시각
        jm = np.argmax(np.abs(d[i:i + 21] - dpre) >= 0.5 * abs(final if step else w[k]))
        ev.append(dict(t0=float(t0x), tmid=float(tg[i + jm]), dd=float(final if step else w[k]), sgn=float(sgn),
                       v=float(vv[i]), d0=float(dpre), kind='S' if step else 'K'))
        last = t0
        i += int(0.5 / DT)
    return ev


def measure(b, e):
    tgz, gz = b.gyro_z('stamp')
    t0 = e['t0']
    bl = baseline(tgz, gz, t0)
    if bl is None:
        return None
    c, s = bl
    m = (tgz > t0) & (tgz <= t0 + 0.35)
    tt = tgz[m]
    dev = e['sgn'] * (gz[m] - (c[0] + c[1] * (tt - t0)))
    thr = max(3 * s, 0.05)
    out = dict(noise=s)
    above = dev > thr
    idx = np.where(above[:-1] & above[1:])[0]
    if len(idx):
        k = idx[0]
        if k > 0:
            t_on = tt[k - 1] + (thr - dev[k - 1]) / (dev[k] - dev[k - 1]) * (tt[k] - tt[k - 1])
        else:
            t_on = tt[k]
        out['on_thr'] = float(t_on - t0)
    # 최종값과 10/50/90 %
    if e['kind'] == 'S':
        mf = (tgz >= t0 + 0.20) & (tgz <= t0 + 0.30)
        if mf.sum() >= 3:
            fin = e['sgn'] * (np.mean(gz[mf]) - (c[0] + c[1] * 0.25 * 0))   # 기준선은 상수로 (기울기 외삽 안 함)
            fin = e['sgn'] * (np.mean(gz[mf]) - c[0])
            out['final'] = float(fin)
            if fin > max(4 * s, 0.15):
                devc = e['sgn'] * (gz[m] - c[0])
                for p in (0.1, 0.5, 0.9):
                    kk = np.where(devc >= p * fin)[0]
                    if len(kk):
                        k = kk[0]
                        tp = tt[k] if k == 0 else tt[k - 1] + (p * fin - devc[k - 1]) / (devc[k] - devc[k - 1]) * (tt[k] - tt[k - 1])
                        out['t%d' % int(p * 100)] = float(tp - t0)
    # 꺾은선 맞춤 (t50 까지 또는 0.12 s 까지)
    tend = t0 + (out.get('t50', 0.12) + 0.0)
    mm = (tgz >= t0 - Q) & (tgz <= tend)
    if mm.sum() >= 8:
        tx = tgz[mm] - t0
        y = gz[mm]
        best = (np.inf, None)
        for ton in np.arange(-0.02, min(0.20, tend - t0 - 0.005), 0.001):
            A = np.c_[np.ones_like(tx), tx, np.maximum(0, tx - ton)]
            cc, *_ = np.linalg.lstsq(A, y, rcond=None)
            if e['sgn'] * cc[2] <= 0:
                continue
            sse = float(np.sum((y - A @ cc) ** 2))
            if sse < best[0]:
                best = (sse, ton)
        if best[1] is not None:
            out['on_hinge'] = float(best[1])
    return out


def main():
    rows = []
    for car in ('comp', 'pre'):
        for p in all_moving(car):
            b = Bag(p)
            for e in find_events(b):
                mres = measure(b, e)
                if mres is None:
                    continue
                e.update(mres)
                e['bag'] = p
                e['car'] = car
                e['set'] = 'fit' if p in SPLIT[car]['fit'] else ('spin' if p in SPLIT[car].get('spin', []) else 'check')
                rows.append(e)
    json.dump(rows, open(os.path.join(WORK, 'events.json'), 'w'), indent=0)
    # 요약
    summ = {}
    for car in ('comp', 'pre'):
        for kind in ('all', 'S'):
            R = [r for r in rows if r['car'] == car and (kind == 'all' or r['kind'] == 'S')]
            key = '%s_%s' % (car, kind)
            sm = {'n_events': len(R)}
            for f in ('on_thr', 'on_hinge', 't10', 't50', 't90'):
                x = np.array([r[f] for r in R if f in r])
                if len(x):
                    sm[f] = dict(n=int(len(x)), q=q(x * 1e3), med_ci=[round(1e3 * v, 1) for v in boot_ci(x)],
                                 mean=round(float(np.mean(x)) * 1e3, 1), mean_ci=[round(1e3 * v, 1) for v in boot_ci(x, np.mean)])
            x = np.array([r['t90'] - r['t10'] for r in R if 't90' in r and 't10' in r])
            if len(x):
                sm['rise_10_90'] = dict(n=int(len(x)), q=q(x * 1e3), med_ci=[round(1e3 * v, 1) for v in boot_ci(x)])
            summ[key] = sm
    # 속도 구간, 좌우 (comp, 문턱 시작)
    for car in ('comp', 'pre'):
        for lo, hi in ((1, 3), (3, 5), (5, 7), (7, 12)):
            x = np.array([r['on_thr'] for r in rows if r['car'] == car and 'on_thr' in r and lo <= r['v'] < hi])
            y = np.array([r['t50'] for r in rows if r['car'] == car and 't50' in r and lo <= r['v'] < hi])
            summ['%s_v%d-%d' % (car, lo, hi)] = dict(on_n=int(len(x)), on_q=q(x * 1e3), t50_n=int(len(y)), t50_q=q(y * 1e3))
        for sgn, lab in ((1, 'left'), (-1, 'right')):
            x = np.array([r['on_thr'] for r in rows if r['car'] == car and 'on_thr' in r and r['sgn'] == sgn])
            y = np.array([r['t50'] for r in rows if r['car'] == car and 't50' in r and r['sgn'] == sgn])
            summ['%s_%s' % (car, lab)] = dict(on_n=int(len(x)), on_q=q(x * 1e3), t50_n=int(len(y)), t50_q=q(y * 1e3))
        for st in ('fit', 'check'):
            x = np.array([r['on_thr'] for r in rows if r['car'] == car and 'on_thr' in r and r['set'] == st])
            summ['%s_%s_on_thr' % (car, st)] = dict(n=int(len(x)), q=q(x * 1e3))
    json.dump(summ, open(os.path.join(WORK, 'events_summary.json'), 'w'), indent=1)
    for k, v in summ.items():
        print(k, v)


if __name__ == '__main__':
    main()
