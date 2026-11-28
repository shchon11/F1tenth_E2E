"""2단계: 소프트웨어 구간. /drive -> /ackermann_cmd -> /commands/servo/position -> /sensors/servo_position_command,
그리고 /commands/motor/speed. 모두 bag 기록 시각(같은 recorder, 같은 시계)의 차이로 잰다.

짝짓기:
 - drive <-> ackermann_cmd: 헤더 stamp 가 정확히 같은 것 (mux 는 메시지를 그대로 넘김).
 - ackermann_cmd <-> commands/servo/position: 값 일치 (servo = g*steer + o, bag 마다 g,o 를 최소제곱으로 맞춘 뒤
   |잔차| < 1e-4) 이면서 ackermann 기록 시각 이후 가장 가까운 것.
 - commands/servo/position <-> sensors/servo_position_command: 값 일치(클립 반영: clip(cmd, lo, hi) 와 1e-9 이내) 이면서
   이후 가장 가까운 것.
 - ackermann_cmd <-> commands/motor/speed: erpm = G*speed + 0.
출력: chain.json
"""
import glob
import json
import os
import numpy as np

RAW = '/data/pm-delay-budget-2026-11-29/raw'


def q(a, ps=(1, 5, 25, 50, 75, 95, 99)):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    return [round(float(np.percentile(a, p)), 3) for p in ps]


def match_after(t_src, v_src, t_dst, v_dst, tol, win=0.05):
    """각 src 에 대해 t_dst >= t_src - 0.002 이고 win 안에서 값이 tol 안으로 같은 첫 dst. 반환 지연[ms] 배열."""
    out = np.full(len(t_src), np.nan)
    j0 = 0
    for i in range(len(t_src)):
        j = np.searchsorted(t_dst, t_src[i] - 0.002, side='left')
        k = j
        while k < len(t_dst) and t_dst[k] <= t_src[i] + win:
            if abs(v_dst[k] - v_src[i]) < tol:
                out[i] = (t_dst[k] - t_src[i]) * 1e3
                break
            k += 1
    return out


def main():
    res = {}
    allv = {'comp': {}, 'pre': {}}
    for f in sorted(glob.glob(RAW + '/*.npz')):
        if f.endswith('_scan.npz'):
            continue
        name = os.path.basename(f)[:-4]
        grp = 'comp' if '_map08x23_' in name else 'pre'
        d = np.load(f)
        if not all(k in d.files for k in ('ackermann_cmd', 'commands__servo__position', 'sensors__servo_position_command')):
            continue
        ack = d['ackermann_cmd']
        drv = d['drive']
        srv = d['commands__servo__position']
        sen = d['sensors__servo_position_command']
        mot = d['commands__motor__speed']
        r = {}
        # drive -> ackermann: 같은 stamp
        st_d = drv[:, 1]
        idx = {round(s, 6): i for i, s in enumerate(st_d)}
        dl = []
        for row in ack:
            i = idx.get(round(row[1], 6))
            if i is not None:
                dl.append((row[0] - drv[i, 0]) * 1e3)
        r['drive_to_ack_ms'] = q(dl)
        r['drive_to_ack_n'] = len(dl)
        # ackermann -> servo 명령: 변환식 맞춤 (시각상 가장 가까운 쌍으로 먼저 g, o 추정)
        j = np.clip(np.searchsorted(srv[:, 0], ack[:, 0]), 0, len(srv) - 1)
        ok = np.abs(srv[j, 0] - ack[:, 0]) < 0.003
        A = np.c_[ack[ok, 2], np.ones(ok.sum())]
        g, o = np.linalg.lstsq(A, srv[j[ok], 1], rcond=None)[0]
        r['servo_map'] = [round(float(g), 5), round(float(o), 5)]
        pred = g * ack[:, 2] + o
        lat = match_after(ack[:, 0], pred, srv[:, 0], srv[:, 1], 2e-4)
        r['ack_to_servocmd_ms'] = q(lat)
        r['ack_to_servocmd_matched'] = float(np.mean(np.isfinite(lat)))
        # servo 명령 -> sensors/servo_position_command (클립)
        lo, hi = float(np.min(sen[:, 1])), float(np.max(sen[:, 1]))
        clipv = np.clip(srv[:, 1], lo, hi)
        lat2 = match_after(srv[:, 0], clipv, sen[:, 0], sen[:, 1], 1e-7)
        r['servocmd_to_sensor_ms'] = q(lat2)
        r['servocmd_to_sensor_matched'] = float(np.mean(np.isfinite(lat2)))
        r['servo_window'] = [lo, hi]
        r['clip_frac'] = float(np.mean((srv[:, 1] < lo - 1e-9) | (srv[:, 1] > hi + 1e-9)))
        # motor speed
        j = np.clip(np.searchsorted(mot[:, 0], ack[:, 0]), 0, len(mot) - 1)
        ok = (np.abs(mot[j, 0] - ack[:, 0]) < 0.003) & (np.abs(ack[:, 3]) > 0.3)
        G = float(np.sum(mot[j[ok], 1] * ack[ok, 3]) / np.sum(ack[ok, 3] ** 2)) if ok.sum() > 10 else np.nan
        r['erpm_gain'] = round(G, 2)
        lat3 = match_after(ack[:, 0], G * ack[:, 3], mot[:, 0], mot[:, 1], 0.5)
        r['ack_to_motorcmd_ms'] = q(lat3)
        # 총: drive -> sensor (drive 기록 시각에서 그 명령이 sensors 에 기록될 때까지)
        dl_tot = []
        st2 = {round(s, 6): row for s, row in zip(st_d, drv)}
        for i, row in enumerate(ack):
            dr = st2.get(round(row[1], 6))
            if dr is None or not np.isfinite(lat[i]):
                continue
            k = np.searchsorted(srv[:, 0], row[0] + lat[i] * 1e-3 - 1e-7)
            if k >= len(lat2) or not np.isfinite(lat2[k]):
                continue
            dl_tot.append((row[0] - dr[0]) * 1e3 + lat[i] + lat2[k])
        r['drive_to_sensor_total_ms'] = q(dl_tot)
        # 명령 주기 (자율 구간: drive 의 stamp 가 ackermann 에 그대로 실린 메시지 사이)
        auto = np.isin(np.round(ack[:, 1], 6), np.round(st_d, 6))
        dt = np.diff(ack[:, 0])[auto[1:] & auto[:-1]] * 1e3
        r['auto_cmd_period_ms'] = q(dt)
        r['auto_gap_gt40ms_frac'] = float(np.mean(dt > 40))
        # drive stamp -> drive 기록 (제어기 발행 직전 stamp 를 찍는지)
        r['drive_rec_minus_stamp_ms'] = q((drv[:, 0] - drv[:, 1]) * 1e3)
        res[name] = r
        for k in ('drive_to_ack_ms', 'ack_to_servocmd_ms', 'servocmd_to_sensor_ms', 'drive_to_sensor_total_ms',
                  'ack_to_motorcmd_ms'):
            pass
        # 원자료 모으기
        for k, arr in (('drive_to_ack', dl), ('ack_to_servocmd', lat), ('servocmd_to_sensor', lat2),
                       ('drive_to_sensor_total', dl_tot), ('auto_period', dt)):
            allv[grp].setdefault(k, []).extend(list(np.asarray(arr)[np.isfinite(arr)]))
    out = {'per_bag': res, 'pooled': {g: {k: {'n': len(v), 'q': q(v)} for k, v in dd.items()} for g, dd in allv.items()}}
    json.dump(out, open('/data/pm-delay-budget-2026-11-29/chain.json', 'w'), indent=1)
    for nm, r in res.items():
        print(nm[:45], 'map', r['servo_map'], 'win', [round(x, 4) for x in r['servo_window']], 'clip %.3f' % r['clip_frac'],
              'G', r['erpm_gain'], 'm1 %.3f m2 %.3f' % (r['ack_to_servocmd_matched'], r['servocmd_to_sensor_matched']),
              'gap>40 %.3f' % r['auto_gap_gt40ms_frac'])
    for g, dd in out['pooled'].items():
        print('##', g)
        for k, v in dd.items():
            print('   %-24s n=%-6d p1/5/25/50/75/95/99 %s' % (k, v['n'], v['q']))


if __name__ == '__main__':
    main()
