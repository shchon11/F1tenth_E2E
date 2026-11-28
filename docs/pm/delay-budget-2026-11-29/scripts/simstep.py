"""9단계 판정 재료: 시뮬레이터 자신의 조향 계단응답 시각 (같은 정의: 명령 시각 기준 요레이트 5/10/50/90 %).

f1sim.bag_profile.models.sim_rollout (시뮬의 액추에이터 + 동역학, 1 ms 부분걸음, 벽·IMU 없음) 에 합성 창을 넣는다:
일정 속도 v0, 조향 0 -> t=0 에서 계단 dd. 출력 요레이트(100 Hz 기록)를 보간해 t05/t10/t50/t90 (최종값 = 1.0-1.5 s 평균).
설정: (a) 시뮬 명목 Config (b) 대회 차 프로필 comp_car_map08x23 (c) 명목에서 cmd_delay 0.02/0.05, servo_tau 0.025/0.07
(DR 범위 끝) (d) 지연 0 (학습에 쓰인 이상 실행과 비교용).
출력: WORK/simstep.json
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, '/home/shchon11/F1tenth_E2E/f1sim')
from common import WORK
from f1sim.bag_profile import models as M
from f1sim.profiles import loader

HZ = 100
WARM, HOR = 50, 200


def windows(v0s, dds):
    rows = [(v, d) for v in v0s for d in dds]
    N = len(rows)
    n = WARM + HOR + 1
    W = {k: np.zeros((N, n)) for k in ('steer', 'speed_cmd', 'r', 'v', 'ax', 'px', 'py', 'pyaw')}
    for i, (v, d) in enumerate(rows):
        W['speed_cmd'][i] = v
        W['v'][i] = v
        W['steer'][i, WARM:] = d       # 격자 WARM 부터 새 값 (명령 시각 = WARM / HZ)
    return W, rows


def stats(r, dd):
    t = np.arange(r.shape[0]) / HZ         # 기록 0 = WARM 시점 = 명령 시각
    fin = np.mean(r[(t >= 1.0) & (t <= 1.5)])
    s = r / fin
    out = {'final': float(fin)}
    for p in (0.05, 0.1, 0.5, 0.9):
        k = np.where(s >= p)[0]
        if len(k) and k[0] > 0:
            k = k[0]
            out['t%02d' % int(p * 100)] = float(t[k - 1] + (p - s[k - 1]) / (s[k] - s[k - 1]) * (t[k] - t[k - 1]))
    return out


def run(label, over=None, cfg=None):
    W, rows = windows((2.0, 4.0, 6.0, 8.0), (0.05, 0.15))
    o = M.sim_rollout(W, over=over, cfg=cfg, hor=HOR, warm=WARM, threads=2)
    res = []
    for i, (v, d) in enumerate(rows):
        st = stats(o['r'][i], d)
        st.update(v=v, dd=d)
        res.append(st)
        print('%-26s v=%.0f dd=%.2f  t05 %5.1f t10 %5.1f t50 %5.1f t90 %5.1f ms' % (
            label, v, d, 1e3 * st.get('t05', np.nan), 1e3 * st.get('t10', np.nan), 1e3 * st.get('t50', np.nan),
            1e3 * st.get('t90', np.nan)), flush=True)
    return res


def main():
    P0, wheel, dt = M.sim_nominal()
    print('nominal cmd_delay', P0.get('cmd_delay'), 'servo_tau', P0.get('servo_tau'), 'sv_max', P0.get('sv_max'), 'dt', dt)
    out = {'nominal_params': {k: float(P0[k]) for k in ('cmd_delay', 'servo_tau', 'sv_max') if k in P0}}
    out['nominal'] = run('nominal')
    out['zero_delay'] = run('cmd_delay=0, servo_tau=0.001', over=dict(cmd_delay=0.0, servo_tau=0.001))
    for cd in (0.02, 0.05):
        for stau in (0.025, 0.07):
            out['dr_cd%.3f_st%.3f' % (cd, stau)] = run('cd %.3f st %.3f' % (cd, stau), over=dict(cmd_delay=cd, servo_tau=stau))
    prof = loader.load_profile('comp_car_map08x23')
    cfg = loader.config_from_profile(prof)
    # 프로필의 트림(steer_bias -0.024)은 정상상태 요레이트를 0 이 아니게 만들어 계단 정규화를 흐리므로 0 으로 둔다
    out['profile_comp'] = run('profile comp (trim 0)', over=dict(steer_bias=0.0), cfg=cfg)
    json.dump(out, open(os.path.join(WORK, 'simstep.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
