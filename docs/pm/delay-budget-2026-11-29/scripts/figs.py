"""보고서 그림. 입력은 WORK 의 json, 출력은 figs/*.png."""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, '/home/shchon11/F1tenth_E2E/f1sim')
from common import WORK, FIGS, Bag, all_moving, regularize

C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'], 'axes.unicode_minus': False,
                     'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF, 'lines.linewidth': 2.0, 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False})
os.makedirs(FIGS, exist_ok=True)
J = lambda n: json.load(open(os.path.join(WORK, n)))


def f1_jitter():
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    for car, ls in (('comp', '-'),):
        R, I, D = [], [], []
        for p in all_moving(car):
            b = Bag(p)
            R.append(regularize(b.scans()['stamp'], 0.02505)[1])
            I.append(regularize(b['sensors__imu__raw'][:, 1], 0.02)[1])
            D.append(regularize(b['drive'][:, 1], 0.025)[1])
        for a, x, lab, col in ((ax[0], np.concatenate(R), '/scan stamp (25 ms 주기)', C[0]),
                               (ax[1], np.concatenate(I), '/sensors/imu/raw stamp (20 ms)', C[1]),
                               (ax[2], np.concatenate(D), '/drive stamp (25 ms)', C[2])):
            a.hist(x * 1e3, bins=np.arange(-1, 26, 0.5), color=col, edgecolor=SURF, linewidth=0.5)
            a.set_title(lab, color=INK, fontsize=10)
            a.set_xlabel('등간격 시계의 아래 껍질 대비 늦음 [ms]')
            a.text(0.97, 0.9, '중앙 %.1f / 95%% %.1f ms' % (np.median(x) * 1e3, np.percentile(x, 95) * 1e3),
                   transform=a.transAxes, ha='right', color=INK2, fontsize=9)
    ax[0].set_ylabel('메시지 수')
    fig.suptitle('그림 1. 헤더 stamp 의 수신 지터 (대회 bag 12개). stamp 는 센서 시각이 아니라 호스트가 받은 시각',
                 color=INK, fontsize=11, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'F1_stamp_jitter.png'), dpi=130)


def f2_step():
    import f1sim.bag_profile.models as M
    from simstep import windows
    from f1sim.profiles import loader
    ri, rl = J('response_imu.json'), J('response_lidar.json')
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.0))
    lag = np.arange(81) * 5
    a = ax[0]
    for (res, lab, col) in ((ri, 'IMU gz (stamp)', C[0]), (rl, 'LiDAR 스캔 정합 (정규화 시각)', C[1])):
        s = np.array(res['comp']['fir']['v3-5']['s'])
        a.plot(lag, s, color=col, label=lab + ', 맞춤 bag')
    a.axhline(0.5, color=INK2, lw=0.8, ls=':')
    a.set_xlim(0, 300); a.set_ylim(-0.1, 1.15)
    a.set_xlabel('조향 명령(드라이버 발행) 이후 [ms]'); a.set_ylabel('정규화 계단응답')
    a.set_title('센서 기준 (측정 경로 지연 포함), 대회 차 3-5 m/s', color=INK, fontsize=10)
    a.legend(loc='lower right')
    # 물리 기준 비교: 센서 늦음 빼기 (IMU 10 ms, LiDAR 13.5 ms) vs 시뮬
    a = ax[1]
    for (res, sh, lab, col) in ((ri, 10.0, '실차 (IMU - 10 ms)', C[0]), (rl, 13.5, '실차 (LiDAR - 13.5 ms)', C[1])):
        s = np.array(res['comp']['fir']['v3-5']['s'])
        a.plot(lag - sh, s, color=col, label=lab)
    W, rows = windows((4.0,), (0.05,))
    t = np.arange(201) * 10
    for over, cfg, lab, col, ls in ((None, None, '시뮬 명목 (명령 0.03 + 서보 0.04)', C[2], '-'),
                                    (dict(cmd_delay=0.0, servo_tau=0.001), None, '시뮬 지연 0 (지금까지의 학습)', C[3], '-'),
                                    (dict(steer_bias=0.0), loader.config_from_profile(loader.load_profile('comp_car_map08x23')),
                                     '시뮬 대회 차 프로필 (0.043 + 0.030)', C[4], '--')):
        o = M.sim_rollout(W, over=over, cfg=cfg, threads=2)
        r = o['r'][0]
        a.plot(t, r / np.mean(r[100:151]), color=col, ls=ls, label=lab)
    a.axhline(0.5, color=INK2, lw=0.8, ls=':')
    a.set_xlim(0, 300); a.set_ylim(-0.1, 1.15)
    a.set_xlabel('조향 명령 이후 [ms]'); a.set_title('물리 기준 (센서 늦음을 뺌) 과 시뮬 (4 m/s, 0.05 rad 계단)', color=INK, fontsize=10)
    a.legend(loc='lower right', fontsize=8.5)
    fig.suptitle('그림 2. 조향 명령 -> 요레이트 계단응답 (FIR 충격응답의 누적, 벌점은 확인 bag 예측으로 선택)', color=INK,
                 fontsize=11, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'F2_step_response.png'), dpi=130)


def f3_profile():
    files = [('profile_imu_comp.json', 'IMU, 대회 차'), ('profile_lidar_comp.json', 'LiDAR, 대회 차'),
             ('profile_imu_pre.json', 'IMU, 사전 차')]
    files = [(f, l) for f, l in files if os.path.exists(os.path.join(WORK, f))]
    fig, ax = plt.subplots(1, len(files), figsize=(4.3 * len(files), 3.8), squeeze=False)
    names = {'M0': '순수 지연만', 'M1': '+1차 서보', 'M2': '+속도 제한', 'M3': '+요 동역학', 'M4': '+타이어 이완'}
    for a, (f, lab) in zip(ax[0], files):
        P = J(f)
        for m, rows in P['models'].items():
            i = int(m[1])
            # M4 는 sigma 가 작고 속도가 높으면 5 ms 오일러가 발산 (v*DT/sigma > 2): 그 점은 그리지 않음
            rows = [r for r in rows if r['rms_check'] < 1.0 and r['rms_fit'] < 1.0]
            tau = [r['tau'] * 1e3 for r in rows]
            a.plot(tau, [r['rms_fit'] for r in rows], color=C[i], label=names[m])
            a.plot(tau, [r['rms_check'] for r in rows], color=C[i], ls='--', lw=1.2)
        a.set_xlabel('고정한 순수 지연 tau [ms]'); a.set_title('%s (맞춤 %d창 / 확인 %d창)' % (lab, P['n_fit'], P['n_check']),
                                                          color=INK, fontsize=10)
        a.set_ylim(0.09, 0.32)
    ax[0][0].set_ylabel('요레이트 RMS [rad/s]  (실선 맞춤, 점선 확인)')
    ax[0][0].legend(fontsize=8.5)
    fig.suptitle('그림 3. 순수 지연 profile: 다른 값은 자유롭게 두고 tau 만 고정해 맞춘 오차', color=INK, fontsize=11,
                 x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'F3_profile_likelihood.png'), dpi=130)


def f4_sensors():
    S = J('sensors.json')['summary']
    items = [('imu_reg', 'IMU gz, 등간격 껍질'), ('imu', 'IMU gz, 헤더 stamp'), ('filt', '/imu/filtered_angular_velocity'),
             ('pf_yaw', '/pf/pose/odom 요각 미분'), ('odom', '/odom 각속도'), ('carstate', '/car_state/odom 각속도')]
    fig, a = plt.subplots(figsize=(9, 3.4))
    y = np.arange(len(items))[::-1]
    for yi, (k, lab) in zip(y, items):
        e = S.get('comp_' + k)
        if not e:
            continue
        m = -e['median']; lo, hi = -e['ci'][1], -e['ci'][0]
        a.plot([lo, hi], [yi, yi], color=C[0], lw=2)
        a.plot([m], [yi], 'o', color=C[0], ms=8, mec=SURF, mew=2)
        a.text(max(hi, m) + 2, yi, '%.1f ms' % m, va='center', color=INK, fontsize=9)
    a.set_yticks(y); a.set_yticklabels([l for _, l in items])
    a.axvline(0, color=INK2, lw=0.8)
    a.set_xlabel('LiDAR 스캔 정합 회전(정규화 시각) 대비 늦음 [ms]  (bag 11개 중앙값, 95% 부트스트랩)')
    a.set_title('그림 4. 요레이트 신호의 시각 어긋남 (대회 차, LiDAR 회전 기준)', color=INK, fontsize=10, loc='left')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'F4_sensor_lags.png'), dpi=130)


def f5_speed():
    ri, rl = J('response_imu.json'), J('response_lidar.json')
    sim = J('simstep.json')
    bins = ['v1-3', 'v3-5', 'v5-7', 'v7-10']
    xc = np.array([2, 4, 6, 8.5])
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for a, key, lab in zip(ax, ('t10', 't50', 't90'), ('10 % (반응 시작)', '50 %', '90 %')):
        for res, sh, nm, col, off in ((ri, 10.0, '실차 IMU - 10 ms', C[0], -0.12), (rl, 13.5, '실차 LiDAR - 13.5 ms', C[1], 0.12)):
            for st, mk in (('step_fit', 'o'), ('step_check', 's')):
                ys = [res['comp']['fir'][b][st].get(key, np.nan) - sh if b in res['comp']['fir'] else np.nan for b in bins]
                # 센서 기준 15 ms 미만의 10 % 시각은 벌점이 작은 FIR 의 비인과 꼬리(식별 실패) -> 그리지 않음
                ys = [np.nan if (key == 't10' and y + sh < 15) else y for y in ys]
                a.plot(xc + off, ys, mk, color=col, ms=7, mec=SURF, mew=1.5,
                       label=('%s (%s)' % (nm, '맞춤' if st == 'step_fit' else '확인')) if a is ax[0] else None)
        for nm, k, col in (('시뮬 명목', 'nominal', C[2]), ('시뮬 대회 프로필', 'profile_comp', C[4])):
            r = [x for x in sim[k] if x['dd'] == 0.05]
            a.plot([x['v'] for x in r], [1e3 * x.get(key, np.nan) for x in r], '-', color=col, label=nm if a is ax[0] else None)
        a.set_title(lab, color=INK, fontsize=10); a.set_xlabel('속도 [m/s]')
    ax[0].set_ylabel('명령 이후 [ms] (물리 기준)')
    ax[0].legend(fontsize=8, loc='upper left')
    fig.suptitle('그림 5. 계단응답 시각의 속도 의존성 (점: 실차 FIR, 선: 시뮬). 7-10 m/s 는 창이 적어 불확실, 1-3·7-10 m/s 의 10 % 일부는 식별 실패로 뺌', color=INK,
                 fontsize=11, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'F5_speed_dependence.png'), dpi=130)


if __name__ == '__main__':
    which = sys.argv[1:] or ['f1', 'f2', 'f3', 'f4', 'f5']
    for w in which:
        globals()[{'f1': 'f1_jitter', 'f2': 'f2_step', 'f3': 'f3_profile', 'f4': 'f4_sensors', 'f5': 'f5_speed'}[w]]()
        print('done', w, flush=True)
