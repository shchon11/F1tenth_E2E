"""1단계: 시각의 출처. 토픽별 발행 주기·지터, 헤더 stamp 대 bag 기록 시각, 토픽 사이 stamp 관계.

출력: /data/pm-delay-budget-2026-11-29/timing.json 과 화면 표.
"""
import glob
import json
import os
import numpy as np

RAW = '/data/pm-delay-budget-2026-11-29/raw'
TOP = ['drive', 'ackermann_cmd', 'teleop', 'commands__servo__position', 'commands__motor__speed',
       'sensors__servo_position_command', 'sensors__core', 'sensors__imu__raw', 'odom', 'car_state__odom',
       'pf__pose__odom', 'imu__filtered_angular_velocity', 'lookahead_point', 'local_waypoints', 'tf__map__odom',
       'tf__odom__base_link', 'car_state__frenet__odom', 'joy']


def q(a, ps=(1, 5, 50, 95, 99)):
    a = np.asarray(a)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    return [float(np.percentile(a, p)) for p in ps]


def nearest(src_t, dst_t):
    """dst 각 원소에 대해 src 의 가장 가까운 원소 인덱스."""
    i = np.searchsorted(src_t, dst_t)
    i = np.clip(i, 1, len(src_t) - 1)
    l, r = src_t[i - 1], src_t[i]
    return np.where(np.abs(dst_t - l) <= np.abs(dst_t - r), i - 1, i)


def main():
    res = {}
    for f in sorted(glob.glob(RAW + '/*.npz')):
        if f.endswith('_scan.npz'):
            continue
        name = os.path.basename(f)[:-4]
        d = np.load(f)
        r = {}
        for k in TOP:
            if k not in d.files:
                continue
            a = d[k]
            rec = a[:, 0]
            e = {'n': int(len(a)), 'rec_period_ms': q(np.diff(rec) * 1e3)}
            if a.shape[1] > 2 and k not in ('commands__servo__position', 'commands__motor__speed',
                                            'sensors__servo_position_command', 'imu__filtered_angular_velocity'):
                st = a[:, 1]
                e['stamp_period_ms'] = q(np.diff(st) * 1e3)
                e['rec_minus_stamp_ms'] = q((rec - st) * 1e3)
                e['stamp_nonmonotonic'] = int(np.sum(np.diff(st) < 0))
                e['stamp_dup'] = int(np.sum(np.diff(st) == 0))
            r[k] = e
        sp = os.path.join(RAW, name + '_scan.npz')
        if os.path.exists(sp):
            s = np.load(sp)
            r['scan'] = {'n': int(len(s['t'])), 'rec_period_ms': q(np.diff(s['t']) * 1e3),
                         'stamp_period_ms': q(np.diff(s['stamp']) * 1e3),
                         'rec_minus_stamp_ms': q((s['t'] - s['stamp']) * 1e3),
                         'meta': [float(x) for x in s['meta']], 'beams': int(s['ranges'].shape[1])}
        # 같은 타이머 틱에서 요청된 IMU 와 core 의 stamp 차
        if 'sensors__imu__raw' in d.files and 'sensors__core' in d.files:
            ti = d['sensors__imu__raw'][:, 1]
            tc = d['sensors__core'][:, 1]
            j = nearest(tc, ti)
            r['imu_minus_core_stamp_ms'] = q((ti - tc[j]) * 1e3)
        # /odom stamp 는 /sensors/core stamp 를 그대로 쓰는가
        if 'odom' in d.files and 'sensors__core' in d.files:
            to = d['odom'][:, 1]
            tc = d['sensors__core'][:, 1]
            j = nearest(tc, to)
            r['odom_minus_core_stamp_ms'] = q((to - tc[j]) * 1e3)
            r['odom_rec_minus_core_rec_ms'] = q((d['odom'][:, 0] - d['sensors__core'][nearest(d['sensors__core'][:, 0], d['odom'][:, 0]), 0]) * 1e3)
        # /ackermann_cmd 는 /drive 의 stamp 를 그대로 옮기는가 (mux 는 메시지를 그대로 재발행)
        if 'ackermann_cmd' in d.files and 'drive' in d.files:
            ta = d['ackermann_cmd'][:, 1]
            td = d['drive'][:, 1]
            j = nearest(td, ta)
            r['ack_minus_drive_stamp_ms'] = q((ta - td[j]) * 1e3)
            r['ack_stamp_equal_drive_frac'] = float(np.mean(np.abs(ta - td[j]) < 1e-6))
        # pf 출력 stamp 와 스캔 stamp 의 관계
        if os.path.exists(sp) and 'pf__pose__odom' in d.files:
            s = np.load(sp)
            tp = d['pf__pose__odom'][:, 1]
            j = nearest(s['stamp'], tp)
            r['pf_stamp_minus_nearest_scan_stamp_ms'] = q((tp - s['stamp'][j]) * 1e3)
            r['pf_stamp_equal_scan_frac'] = float(np.mean(np.abs(tp - s['stamp'][j]) < 1e-6))
            if 'odom' in d.files:
                to = d['odom'][:, 1]
                j2 = nearest(to, tp)
                r['pf_stamp_minus_nearest_odom_stamp_ms'] = q((tp - to[j2]) * 1e3)
                r['pf_stamp_equal_odom_frac'] = float(np.mean(np.abs(tp - to[j2]) < 1e-6))
        if 'car_state__odom' in d.files and 'odom' in d.files:
            tcs = d['car_state__odom'][:, 1]
            to = d['odom'][:, 1]
            j = nearest(to, tcs)
            r['carstate_minus_odom_stamp_ms'] = q((tcs - to[j]) * 1e3)
            r['carstate_stamp_equal_odom_frac'] = float(np.mean(np.abs(tcs - to[j]) < 1e-6))
            tp = d['pf__pose__odom'][:, 1] if 'pf__pose__odom' in d.files else None
            if tp is not None:
                j = nearest(tp, tcs)
                r['carstate_minus_pf_stamp_ms'] = q((tcs - tp[j]) * 1e3)
                r['carstate_stamp_equal_pf_frac'] = float(np.mean(np.abs(tcs - tp[j]) < 1e-6))
        res[name] = r
    json.dump(res, open('/data/pm-delay-budget-2026-11-29/timing.json', 'w'), indent=1)
    # 화면 요약
    def fmt(x):
        return '-' if x is None else '[' + ' '.join('%.1f' % v for v in x) + ']'
    for name, r in res.items():
        print('==', name)
        for k, e in r.items():
            if isinstance(e, dict):
                print('  %-34s n=%-5s recP %s | stP %s | rec-st %s %s' % (
                    k, e.get('n'), fmt(e.get('rec_period_ms')), fmt(e.get('stamp_period_ms')),
                    fmt(e.get('rec_minus_stamp_ms')), ('meta ' + str([round(v, 5) for v in e['meta']])) if 'meta' in e else ''))
            elif isinstance(e, list):
                print('  %-34s %s' % (k, fmt(e)))
            else:
                print('  %-34s %s' % (k, e))


if __name__ == '__main__':
    main()
