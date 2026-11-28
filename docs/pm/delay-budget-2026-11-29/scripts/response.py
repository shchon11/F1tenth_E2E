"""3단계 (전 구간): 조향 명령 -> 요레이트의 겉보기 지연을 두 방법으로.

 (A) 교차상관: 입력 u = v tan(d_app)/L (명령의 운동학 요레이트, 2.5 ms 격자, 0차 유지), 출력 = 요레이트(채널별) 를 같은
     격자로 선형 보간. 2 s 창 (1 s 간격), 창마다 평균 제거, 지연 0..300 ms 에서 정규 교차상관 최대 + 포물선 보간.
     창 기준(미리 고정): 창 전체 v >= 1.0 m/s, std(d_app) >= 0.03 rad, 서보 명령 잘림 없음, 채널 표본 결측 < 10 %.
 (B) FIR 충격응답: 출력 표본 시각 t_i 마다 y(t_i) = c_창 + sum_k h_k u(t_i - k*5ms), k = 0..80 (400 ms),
     2차 차분 벌점(능선). 계단응답 s(m) = sum_{k<=m} h_k / sum h. 정적이득 정규화 후 5/10/50/90 % 시각.
     벌점 세기는 맞춤 bag 으로 맞추고 확인 bag 예측 RMS 로 고름.
 채널: imu (헤더 stamp), imu_reg (등간격 시계 아래 껍질), lidar (스캔 정합, 정규화 시각), lidar_stamp.
 속도 구간: 1-3, 3-5, 5-7, 7-10 m/s.  bag 분할: common.SPLIT (fit / check).
출력: WORK/response_<channel>.json
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import Bag, WORK, SPLIT, all_moving, zoh, q, boot_ci, regularize, lidar_yawrate, L

DG = 0.0025
BINS = ((1, 3), (3, 5), (5, 7), (7, 10))
KMAX = 80
DK = 0.005


def channel(b, ch):
    if ch in ('imu', 'imu_reg'):
        t, g = b.gyro_z('stamp')
        if ch == 'imu_reg':
            t, _, _, _ = regularize(t, 0.02)
        return t, g
    if ch in ('lidar', 'lidar_stamp'):
        r = lidar_yawrate(b, use='reg' if ch == 'lidar' else 'stamp')
        if r is None:
            return None
        return r['t'], r['r']
    raise ValueError(ch)


def windows(b, ch):
    ts, dl, _ = b.steer_applied()
    tr, dr, sr = b.steer_requested()
    tv, v = b.speed()
    cy = channel(b, ch)
    if cy is None:
        return []
    ty, y = cy
    t0, t1 = max(ts[0], tv[0], ty[0]) + 0.5, min(ts[-1], tv[-1], ty[-1]) - 0.5
    tg = np.arange(t0, t1, DG)
    d = zoh(ts, dl, tg)
    vv = np.interp(tg, tv, v)
    u = vv * np.tan(d) / L
    clipped = zoh(tr, ((sr < b.C['lo'] - 1e-6) | (sr > b.C['hi'] + 1e-6)).astype(float), tg)
    yg = np.interp(tg, ty, y)
    # 채널 결측: 2.5 ms 격자 점에서 가장 가까운 표본까지 > 1.5 주기면 결측
    per = np.median(np.diff(ty))
    j = np.clip(np.searchsorted(ty, tg), 1, len(ty) - 1)
    gap = np.minimum(np.abs(tg - ty[j - 1]), np.abs(ty[j] - tg)) > 1.5 * per
    out = []
    W = int(2.0 / DG)
    for s in range(0, len(tg) - W, int(1.0 / DG)):
        sl = slice(s, s + W)
        if vv[sl].min() < 1.0 or np.std(d[sl]) < 0.03 or np.nanmax(clipped[sl]) > 0 or np.mean(gap[sl]) > 0.1:
            continue
        out.append(dict(t0=tg[s], v=float(np.mean(vv[sl])), u=u[sl], y=yg[sl], tg=tg[sl]))
    return out, (ts, dl, tv, v, ty, y, tr, sr)


def xcorr_lag(u, y, maxlag=0.30):
    u = u - u.mean()
    y = y - y.mean()
    K = int(maxlag / DG)
    c = np.array([np.dot(u[:len(u) - k], y[k:]) / (len(u) - k) for k in range(K + 1)])
    c /= (np.std(u) * np.std(y) + 1e-12)
    i = int(np.argmax(c))
    if 0 < i < K:
        y0, y1, y2 = c[i - 1], c[i], c[i + 1]
        den = y0 - 2 * y1 + y2
        dd = 0.5 * (y0 - y2) / den if den != 0 else 0
    else:
        dd = 0
    return (i + dd) * DG, float(c[i])


def fir_design(b, ch, lo, hi, cache):
    """속도 구간 [lo,hi) 에 드는 출력 표본마다 회귀 행 (u(t_i - k*DK)), 창 번호."""
    ws, raw = cache
    ts, dl, tv, v, ty, y, tr, sr = raw
    X, Y, G = [], [], []
    for wi, w in enumerate(ws):
        if not (lo <= w['v'] < hi):
            continue
        m = (ty >= w['tg'][0] + KMAX * DK) & (ty <= w['tg'][-1])
        tt = ty[m]
        lagt = tt[:, None] - DK * np.arange(KMAX + 1)[None, :]
        d = zoh(ts, dl, lagt.ravel()).reshape(lagt.shape)
        vv = np.interp(lagt.ravel(), tv, v).reshape(lagt.shape)
        U = vv * np.tan(d) / L
        Yw = y[m]
        # 창마다 평균 제거 (자이로 바이어스·트림 흡수)
        X.append(U - U.mean(0, keepdims=True))
        Y.append(Yw - Yw.mean())
        G.append(np.full(len(Yw), wi))
    if not X:
        return None
    return np.vstack(X), np.concatenate(Y), np.concatenate(G)


def fir_solve(X, Y, lam):
    n = X.shape[1]
    D = np.diff(np.eye(n), 2, axis=0)
    A = X.T @ X + lam * (D.T @ D) * len(Y)
    return np.linalg.solve(A, X.T @ Y)


def step_stats(h):
    s = np.cumsum(h)
    s = s / s[-1] if s[-1] != 0 else s
    out = {}
    for p in (0.05, 0.1, 0.5, 0.9):
        k = np.where(s >= p)[0]
        if len(k):
            k = k[0]
            if k > 0:
                f = (p - s[k - 1]) / (s[k] - s[k - 1])
                out['t%02d' % int(p * 100)] = (k - 1 + f) * DK
            else:
                out['t%02d' % int(p * 100)] = 0.0
    return out, s


def main(ch):
    car_res = {}
    for car in ('comp', 'pre'):
        cache = {}
        for p in all_moving(car):
            if p in SPLIT[car].get('spin', []):
                continue
            b = Bag(p)
            r = windows(b, ch)
            if not r or not r[0]:
                continue
            cache[p] = r
        # (A) 교차상관
        A = {}
        for st in ('fit', 'check', 'all'):
            for lo, hi in BINS + ((1, 10),):
                lags, rs = [], []
                for p, (ws, raw) in cache.items():
                    if st != 'all' and p not in SPLIT[car][st]:
                        continue
                    for w in ws:
                        if lo <= w['v'] < hi:
                            lg, rr = xcorr_lag(w['u'], w['y'])
                            if rr > 0.5 and lg < 0.295:
                                lags.append(lg)
                                rs.append(rr)
                lags = np.array(lags)
                A['%s_v%d-%d' % (st, lo, hi)] = dict(n=int(len(lags)), q=q(lags * 1e3),
                                                     med_ci=[round(1e3 * x, 1) for x in boot_ci(lags)],
                                                     r_med=round(float(np.median(rs)), 3) if rs else None)
        # (B) FIR
        B = {}
        for lo, hi in BINS + ((1, 10),):
            Xf, Yf, Gf, Xc, Yc = [], [], [], [], []
            for p, c in cache.items():
                b = Bag(p)
                dsg = fir_design(b, ch, lo, hi, c)
                if dsg is None:
                    continue
                if p in SPLIT[car]['fit']:
                    Xf.append(dsg[0]); Yf.append(dsg[1]); Gf.append(dsg[2] + 1000 * len(Gf))
                else:
                    Xc.append(dsg[0]); Yc.append(dsg[1])
            if not Xf or not Xc:
                continue
            Xf, Yf, Gf = np.vstack(Xf), np.concatenate(Yf), np.concatenate(Gf)
            Xc, Yc = np.vstack(Xc), np.concatenate(Yc)
            best = None
            for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
                h = fir_solve(Xf, Yf, lam)
                rms = float(np.sqrt(np.mean((Yc - Xc @ h) ** 2)))
                if best is None or rms < best[0]:
                    best = (rms, lam, h)
            rms, lam, h = best
            stt, s = step_stats(h)
            # 창 단위 부트스트랩 (맞춤 bag)
            rng = np.random.default_rng(1)
            ug = np.unique(Gf)
            bs = []
            for _ in range(200):
                pick = rng.choice(ug, len(ug))
                idx = np.concatenate([np.where(Gf == g)[0] for g in pick])
                hb = fir_solve(Xf[idx], Yf[idx], lam)
                bs.append(step_stats(hb)[0])
            ci = {k: [round(1e3 * float(np.percentile([x[k] for x in bs if k in x], 2.5)), 1),
                      round(1e3 * float(np.percentile([x[k] for x in bs if k in x], 97.5)), 1)] for k in stt}
            # 확인 bag 로 따로 맞춘 값 (재현성)
            hc = fir_solve(Xc, Yc, lam)
            stc, _ = step_stats(hc)
            B['v%d-%d' % (lo, hi)] = dict(lam=lam, rms_check=round(rms, 4), n_fit=int(len(Yf)), n_check=int(len(Yc)),
                                          step_fit={k: round(1e3 * v, 1) for k, v in stt.items()}, ci_fit=ci,
                                          step_check={k: round(1e3 * v, 1) for k, v in stc.items()},
                                          h=[round(float(x), 5) for x in h], s=[round(float(x), 4) for x in s],
                                          gain=round(float(np.sum(h)), 4))
        car_res[car] = dict(xcorr=A, fir=B)
        print('==', ch, car)
        for k, v in A.items():
            print('  xcorr %-14s n=%-4d q2.5/25/50/75/97.5 %s medCI %s r %s' % (k, v['n'], v['q'], v['med_ci'], v['r_med']))
        for k, v in B.items():
            print('  FIR %-6s lam %g rms %.3f gain %.3f fit %s CI %s | check %s' % (k, v['lam'], v['rms_check'], v['gain'], v['step_fit'], v['ci_fit'], v['step_check']))
    json.dump(car_res, open(os.path.join(WORK, 'response_%s.json' % ch), 'w'))


if __name__ == '__main__':
    for ch in sys.argv[1:] or ['imu']:
        main(ch)
