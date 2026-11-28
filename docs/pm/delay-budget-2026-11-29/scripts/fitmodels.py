"""3단계 (모델 맞춤 + profile likelihood): 순수 지연 tau 가 구조마다 식별되는가.

입력: 적용 조향 d_c(t) (0차 유지), 바퀴 속도 v(t). 출력: 요레이트 (imu: 헤더 stamp 의 gz / lidar: 스캔 정합).
창: 1 s 채점 + 앞 0.4 s 예열 (예열 시작에서 정상상태로 초기화), 0.5 s 간격.
창 기준: 창 전체 v >= 1.5 m/s, 채점 구간 std(d_c) >= 0.03 rad, 잘림 없음, |v r| <= 7 m/s^2 (선형 타이어 영역에 가깝게).
 (처음 정한 2 s/0.5 s/6 m/s^2 기준은 맞춤 창이 23개뿐이어서, 결과를 보기 전에 창 수만 보고 이 값으로 바꿈.)
구조 (모두 바퀴각 d_w = k * (서보 출력) + d0, 자이로 바이어스 b 를 함께 맞춤):
  M0 순수 지연만:        r = v tan(d_w) / (L (1 + Ku v^2)),   d_w = k d_c(t - tau)
  M1 + 1차 서보 Ts:      d_w' = (k d_c(t - tau) - d_w)/Ts
  M2 + 속도 제한 R:      d_w' = clip((k d_c(t - tau) - d_w)/Ts, -R, R)
  M3 + 요 동역학:        M2 의 서보(Ts, R) + 선형 단일궤적 (m = 3.518, Iz = 0.04712, lf/lr 고정), 앞뒤 코너링 강성 Cf, Cr 맞춤
                         (Ku 대신. Iz 는 고정이라 Cf, Cr 은 Iz 와의 비로만 의미)
  M4 + 타이어 이완:      F' = (v / sigma)(C a - F), 앞뒤 같은 sigma
  적분: 5 ms 오일러, 한 걸음의 입력은 칸 가운데 시각의 명령 (반 칸 치우침 제거), 출력은 걸음 시작 상태.
자이로 바이어스 b 는 정지 구간 실측(|b| < 0.002 rad/s)에 맞춰 +-0.005 로 묶음, 트림 d0 는 +-0.05 rad.
 (처음 실행은 b 를 +-0.3 으로 풀어 b 와 d0 가 서로 맞바뀌며 b = -0.3 같은 비물리 값이 나와 중단.)
profile: tau 를 0..150 ms (10 ms 간격) 에 고정하고 나머지를 맞춤 (scipy least_squares, 여러 시작점).
맞춤 = SPLIT fit bag, 확인 = check bag (맞춘 값 그대로 예측).
출력: WORK/profile_<channel>.json
"""
import json
import os
import sys
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(__file__))
from common import Bag, WORK, SPLIT, all_moving, zoh, regularize, lidar_yawrate, L

DT = 0.005
WARM = 0.4
SPAN = 1.0
M, IZ, LF, LR = 3.518, 0.04712, 0.15875, 0.17145
TAUS = np.arange(0.0, 0.151, 0.010)


def build(car, which, ch):
    """창 목록: 시각 격자 tg (예열 포함), 속도 v, 입력 함수 정보, 출력 표본."""
    W = []
    for p in all_moving(car):
        if p not in SPLIT[car][which]:
            continue
        b = Bag(p)
        ts, dl, _ = b.steer_applied()
        tr, dr, sr = b.steer_requested()
        tv, v = b.speed()
        if ch == 'imu':
            ty, y = b.gyro_z('stamp')
        else:
            r = lidar_yawrate(b)
            if r is None:
                continue
            ty, y = r['t'], r['r']
        t0, t1 = max(ts[0], tv[0], ty[0]) + 1.0, min(ts[-1], tv[-1], ty[-1]) - 0.5
        tg_all = np.arange(t0, t1, DT)
        d = zoh(ts, dl, tg_all)
        vv = np.interp(tg_all, tv, v)
        cl = zoh(tr, ((sr < b.C['lo'] - 1e-6) | (sr > b.C['hi'] + 1e-6)).astype(float), tg_all)
        yy = np.interp(tg_all, ty, y)
        nW = int((WARM + SPAN) / DT)
        for s in range(0, len(tg_all) - nW, int(0.5 / DT)):
            sl = slice(s, s + nW)
            sc = slice(s + int(WARM / DT), s + nW)
            if vv[sl].min() < 1.5 or np.std(d[sc]) < 0.03 or np.nanmax(cl[sl]) > 0 or np.max(np.abs(vv[sl] * yy[sl])) > 7:
                continue
            tw = tg_all[sl]
            m = (ty >= tw[int(WARM / DT)]) & (ty <= tw[-1])
            if m.sum() < 0.8 * SPAN * (1 / np.median(np.diff(ty))):
                continue
            W.append(dict(tg=tw, v=vv[sl], ts=ts, dl=dl, yt=ty[m], y=y[m], bag=p))
    return W


class Problem:
    def __init__(self, W, tau):
        self.W = W
        n = len(W[0]['tg'])
        self.n = n
        self.V = np.stack([w['v'] for w in W])
        # 동역학 모델: Euler 한 걸음 [t_i, t_i+DT] 의 입력 = 칸 가운데 값 (0차 유지의 칸 평균에 가까움, 반 칸 치우침 없음)
        self.Um = np.stack([zoh(w['ts'], w['dl'], w['tg'] + DT / 2 - tau) for w in W])
        # 정적 모델(M0): t_i 에서의 값
        self.U0 = np.stack([zoh(w['ts'], w['dl'], w['tg'] - tau) for w in W])
        self.idx = [(w['yt'] - w['tg'][0]) / DT for w in W]
        self.Y = [w['y'] for w in W]

    def simulate(self, model, p):
        V = self.V
        k, d0, b = p[0], p[1], p[2]
        if model == 'M0':
            Ku = p[3]
            return V * np.tan(k * self.U0 + d0) / (L * (1 + Ku * V ** 2)) + b
        tgt = k * self.Um + d0
        nw, n = tgt.shape
        R = np.zeros((nw, n))
        Ts = p[3]
        if model == 'M1':
            Rl, Ku = np.inf, p[4]
        elif model == 'M2':
            Rl, Ku = p[4], p[5]
        else:
            Rl, Cf, Cr = p[4], p[5], p[6]
            sig = p[7] if model == 'M4' else None
        dw = tgt[:, 0].copy()
        if model in ('M1', 'M2'):
            for i in range(n):
                R[:, i] = V[:, i] * np.tan(dw) / (L * (1 + Ku * V[:, i] ** 2))
                dw = dw + DT * np.clip((tgt[:, i] - dw) / Ts, -Rl, Rl)
            return R + b
        # M3 / M4: 선형 단일궤적, 예열 시작에서 정상상태로 초기화
        v0 = V[:, 0]
        a11 = -(Cf + Cr) / (M * v0); a12 = -(LF * Cf - LR * Cr) / (M * v0) - v0
        a21 = -(LF * Cf - LR * Cr) / (IZ * v0); a22 = -(LF ** 2 * Cf + LR ** 2 * Cr) / (IZ * v0)
        b1 = Cf / M; b2 = LF * Cf / IZ
        det = a11 * a22 - a12 * a21
        vy = -(a22 * b1 - a12 * b2) / det * dw
        r = -(-a21 * b1 + a11 * b2) / det * dw
        Ff = Cf * (dw - (vy + LF * r) / v0)
        Fr = Cr * (-(vy - LR * r) / v0)
        for i in range(n):
            R[:, i] = r
            vi = V[:, i]
            af = dw - (vy + LF * r) / vi
            ar = -(vy - LR * r) / vi
            if model == 'M4':
                Ff = Ff + DT * (vi / sig) * (Cf * af - Ff)
                Fr = Fr + DT * (vi / sig) * (Cr * ar - Fr)
            else:
                Ff = Cf * af
                Fr = Cr * ar
            vy = vy + DT * ((Ff + Fr) / M - vi * r)
            r = r + DT * (LF * Ff - LR * Fr) / IZ
            dw = dw + DT * np.clip((tgt[:, i] - dw) / Ts, -Rl, Rl)
        return R + b

    def resid(self, model, p):
        R = self.simulate(model, p)
        out = []
        ar = np.arange(self.n)
        for w in range(len(self.idx)):
            out.append(np.interp(self.idx[w], ar, R[w]) - self.Y[w])
        return np.concatenate(out)


SPEC = {
    # 이름: (초기값 목록, 하한, 상한)  순서 k, d0, b, ...
    'M0': ([0.65, 0.0, 0.0, 0.0], [0.2, -0.05, -0.005, -0.05], [1.5, 0.05, 0.005, 0.2]),
    'M1': ([0.65, 0.0, 0.0, 0.04, 0.0], [0.2, -0.05, -0.005, 0.002, -0.05], [1.5, 0.05, 0.005, 0.3, 0.2]),
    'M2': ([0.65, 0.0, 0.0, 0.04, 4.0, 0.0], [0.2, -0.05, -0.005, 0.002, 0.3, -0.05], [1.5, 0.05, 0.005, 0.3, 50.0, 0.2]),
    'M3': ([0.65, 0.0, 0.0, 0.04, 6.0, 60.0, 80.0], [0.2, -0.05, -0.005, 0.002, 0.3, 5.0, 5.0], [1.5, 0.05, 0.005, 0.3, 50.0, 2000.0, 2000.0]),
    'M4': ([0.65, 0.0, 0.0, 0.04, 6.0, 60.0, 80.0, 0.05], [0.2, -0.05, -0.005, 0.002, 0.3, 5.0, 5.0, 0.002], [1.5, 0.05, 0.005, 0.3, 50.0, 2000.0, 2000.0, 1.0]),
}
NAMES = {'M0': ['k', 'd0', 'b', 'Ku'], 'M1': ['k', 'd0', 'b', 'Ts', 'Ku'], 'M2': ['k', 'd0', 'b', 'Ts', 'R', 'Ku'],
         'M3': ['k', 'd0', 'b', 'Ts', 'R', 'Cf', 'Cr'], 'M4': ['k', 'd0', 'b', 'Ts', 'R', 'Cf', 'Cr', 'sigma']}


def fit(prob, model, starts):
    x0s, lo, hi = SPEC[model]
    best = None
    for x0 in starts:
        x0 = np.clip(x0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        try:
            r = least_squares(lambda p: prob.resid(model, p), x0, bounds=(lo, hi), x_scale='jac', max_nfev=200,
                              diff_step=1e-3)
        except Exception as e:
            continue
        if best is None or r.cost < best.cost:
            best = r
    return best


def main(ch, car='comp', models=('M0', 'M1', 'M2', 'M3', 'M4')):
    Wf = build(car, 'fit', ch)
    Wc = build(car, 'check', ch)
    print(ch, car, 'windows fit', len(Wf), 'check', len(Wc), flush=True)
    out = {'n_fit': len(Wf), 'n_check': len(Wc), 'taus': list(TAUS), 'models': {}}
    for model in models:
        rows = []
        prev = None
        for tau in TAUS:
            pf = Problem(Wf, tau)
            pc = Problem(Wc, tau)
            x0 = SPEC[model][0]
            starts = [x0] + ([prev] if prev is not None else [])
            if model in ('M1', 'M2', 'M3', 'M4'):
                alt = list(x0); alt[3] = 0.10
                starts.append(alt)
            r = fit(pf, model, starts)
            prev = list(r.x)
            rf = float(np.sqrt(np.mean(r.fun ** 2)))
            rc = float(np.sqrt(np.mean(pc.resid(model, r.x) ** 2)))
            rows.append(dict(tau=float(tau), rms_fit=rf, rms_check=rc, p=dict(zip(NAMES[model], [float(x) for x in r.x])),
                             n_res=int(len(r.fun))))
            print('  %s tau %3.0f ms  rms fit %.4f check %.4f  %s' % (model, tau * 1e3, rf, rc,
                  ' '.join('%s=%.4g' % (k, v) for k, v in zip(NAMES[model], r.x))), flush=True)
        out['models'][model] = rows
        json.dump(out, open(os.path.join(WORK, 'profile_%s_%s.json' % (ch, car)), 'w'), indent=1)


if __name__ == '__main__':
    ch = sys.argv[1] if len(sys.argv) > 1 else 'imu'
    car = sys.argv[2] if len(sys.argv) > 2 else 'comp'
    models = sys.argv[3].split(',') if len(sys.argv) > 3 else ('M0', 'M1', 'M2', 'M3', 'M4')
    main(ch, car, models)
