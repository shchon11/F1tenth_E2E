"""실차 bag -> 지연 분석용 npz (필요한 토픽만 스트리밍).

각 배열의 열 0 = bag 기록 시각(rosbag2 recorder 가 받은 시각, bag 시작 기준 초).
헤더가 있는 토픽은 열 1 = 헤더 stamp (같은 원점으로 옮긴 초: stamp_abs - t0).
출력: /data/pm-delay-budget-2026-11-29/raw/<bag>.npz, 스캔은 <bag>_scan.npz
"""
import os
import sys
import glob
import struct
import numpy as np

sys.path.insert(0, '/home/shchon11/F1tenth_E2E/f1sim')
from f1sim.bag_profile.bagio import (open_bag, CDR, dec_ackermann, dec_vesc_state, dec_imu, dec_odom,
                                     dec_float64, dec_scan, dec_tf, dec_pose_stamped, yaw_of)

OUT = '/data/pm-delay-budget-2026-11-29/raw'


def dec_header_only(b):
    st, _ = CDR(b).header()
    return (st,)


def dec_joy(b):
    r = CDR(b)
    st, _ = r.header()
    ax = r.f32seq()
    n = r.u32()
    bt = struct.unpack_from('<%di' % n, r.b, r.o + ((-(r.o - 4)) % 4)) if n else ()
    out = [st] + [float(x) for x in ax[:8]] + [0.0] * (8 - min(8, len(ax))) + [float(x) for x in bt[:12]] + [0.0] * (12 - min(12, len(bt)))
    return tuple(out)


FIXED = {
    '/drive': dec_ackermann, '/ackermann_cmd': dec_ackermann, '/teleop': dec_ackermann,
    '/commands/servo/position': dec_float64, '/commands/motor/speed': dec_float64,
    '/sensors/servo_position_command': dec_float64,
    '/sensors/core': dec_vesc_state, '/sensors/imu/raw': dec_imu,
    '/odom': dec_odom, '/car_state/odom': dec_odom, '/pf/pose/odom': dec_odom,
    '/car_state/pose': dec_pose_stamped, '/pf/viz/inferred_pose': dec_pose_stamped,
    '/imu/filtered_angular_velocity': dec_float64,
    '/lookahead_point': dec_header_only, '/before_allright_controller/future_position': dec_header_only,
    '/local_waypoints': dec_header_only, '/joy': dec_joy,
    '/perception/obstacles': dec_header_only, '/car_state/frenet/odom': dec_odom,
}
KEY = {k: k.strip('/').replace('/', '__') for k in FIXED}


def stamp_cols(name):
    return name not in ('/commands/servo/position', '/commands/motor/speed', '/sensors/servo_position_command',
                        '/imu/filtered_angular_velocity')


def run(bag_dir):
    bag = open_bag(bag_dir)
    t0 = bag.t0_ns * 1e-9
    names = [n for n in FIXED if bag.has(n)]
    acc = {n: [] for n in names}
    tf_rows = {('odom', 'base_link'): [], ('map', 'odom'): []}
    for n, t, b in bag.iter_raw(names + ['/tf']):
        try:
            if n == '/tf':
                for e in dec_tf_stamped(b):
                    k = (e[0], e[1])
                    if k in tf_rows:
                        tf_rows[k].append((t, e[2] - t0, e[3], e[4], yaw_of(*e[5:9])))
                continue
            row = FIXED[n](b)
        except (struct.error, ValueError, IndexError):
            continue
        row = list(row)
        if stamp_cols(n):
            row[0] = row[0] - t0
        acc[n].append([t] + row)
    out = {'t0': np.array(t0), 'duration': np.array(bag.duration)}
    for n, rows in acc.items():
        if rows:
            a = np.asarray(rows, dtype=np.float64)
            out[KEY[n]] = a[np.argsort(a[:, 0], kind='stable')]
    for k, rows in tf_rows.items():
        if rows:
            a = np.asarray(rows, dtype=np.float64)
            out['tf__%s__%s' % k] = a[np.argsort(a[:, 0], kind='stable')]
    # tf_static laser mount
    r = bag.read_one('/tf_static', dec_tf)
    if r is not None:
        for e in r[1]:
            if e[1] in ('laser', 'lidar', 'laser_frame'):
                out['laser_mount'] = np.array([e[2], e[3], e[4], yaw_of(*e[5:9])])
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, bag.name + '.npz'), **out)
    # scans
    sc = bag.read_scans('/scan')
    if sc is not None:
        ts, ss, meta, R = sc
        np.savez_compressed(os.path.join(OUT, bag.name + '_scan.npz'), t=ts, stamp=ss - t0, meta=meta,
                            ranges=R.astype(np.float32))
    print(bag.name, {k: v.shape for k, v in out.items() if hasattr(v, 'shape') and v.ndim > 0}, flush=True)


def dec_tf_stamped(b):
    r = CDR(b)
    n = r.u32()
    out = []
    for _ in range(n):
        st, fid = r.header()
        child = r.string()
        t = r.f64(3)
        q = r.f64(4)
        out.append((fid, child, st, t[0], t[1], q[0], q[1], q[2], q[3]))
    return out


if __name__ == '__main__':
    dirs = sys.argv[1:] or sorted(glob.glob('/home/shchon11/F1tenth_E2E/real_data/*/*/'))
    for d in dirs:
        name = os.path.basename(d.rstrip('/'))
        if os.path.exists(os.path.join(OUT, name + '.npz')):
            print('skip', name)
            continue
        run(d)
