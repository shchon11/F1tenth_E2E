"""6단계: 녹화 당시 주행 스택(ForzaETH 계열)의 처리 시간. /rosout 의 mcl 진단(20 스캔마다 평균 cycle, 최악 worst)을 모은다.
그리고 스캔 -> 명령 고리를 구성 요소 분포의 합(몬테카를로)으로 추정한다 (스택 내부 계측이 bag 에 없으므로 간접 추정).
출력: WORK/stacklog.json"""
import glob, json, os, re, sys
import numpy as np
sys.path.insert(0, '/home/shchon11/F1tenth_E2E/f1sim')
sys.path.insert(0, os.path.dirname(__file__))
from f1sim.bag_profile.bagio import open_bag, CDR
from common import WORK, Bag, all_moving, regularize


def dec_log(b):
    r = CDR(b); sec = r.i32(); ns = r.u32(); lvl = r.b[r.o]; r.o += 1
    name = r.string(); msg = r.string()
    return name, msg


cyc, worst, sensor = [], [], []
for d in sorted(glob.glob('/home/shchon11/F1tenth_E2E/real_data/01_competition*/*/')):
    bag = open_bag(d)
    for n, t, b in bag.iter_raw(['/rosout']):
        name, msg = dec_log(b)
        if name != 'mcl':
            continue
        m = re.search(r'cycle:\s*([\d.]+)ms', msg)
        w = re.search(r'worst:\s*([\d.]+)ms', msg)
        s = re.search(r'sensor\s*([\d.]+)', msg)
        if m: cyc.append(float(m.group(1)))
        if w: worst.append(float(w.group(1)))
        if s: sensor.append(float(s.group(1)))
cyc, worst = np.array(cyc), np.array(worst)
out = {'mcl_cycle_ms_mean20': dict(n=len(cyc), q=np.percentile(cyc, [5, 50, 95]).round(2).tolist()),
       'mcl_worst_ms_per20': dict(n=len(worst), q=np.percentile(worst, [5, 50, 95, 99]).round(2).tolist())}
# 구성 요소 분포 (대회 bag 합침)
scan_res, cs_lag, drv_lag = [], [], []
for p in all_moving('comp'):
    b = Bag(p)
    S = b.scans(); reg, res, n, P = regularize(S['stamp'], 0.02505); scan_res.append(res)
    cs = b['car_state__odom']; cs_lag.append(cs[:, 0] - cs[:, 1])
    dv = b['drive']; drv_lag.append(dv[:, 0] - dv[:, 1])
scan_res = np.concatenate(scan_res); cs_lag = np.concatenate(cs_lag); drv_lag = np.concatenate(drv_lag)
rng = np.random.default_rng(0)
N = 200000
L_MIN = 0.001     # 스캔 끝 -> 호스트 수신 최소 (100BASE-TX 3 kB 전송 + 센서 처리; 0-2 ms 가정)
mid_to_receipt = 0.009375 + L_MIN + rng.choice(scan_res, N)          # 가운데 빔 -> 호스트가 받음
mcl = rng.choice(cyc, N) / 1e3                                        # 스캔 처리 (20 개 평균값의 분포; 꼬리는 과소)
wait_odom = rng.uniform(0, 0.020, N)                                  # 다음 odom 틱 (PF 는 odom 시각으로 외삽해 냄)
pub_cs = rng.choice(cs_lag, N)                                        # car_state 발행 (기록 - stamp)
wait_ctrl = rng.uniform(0, 0.025, N)                                  # 40 Hz 제어 타이머까지
ctrl = rng.choice(drv_lag, N)                                         # 제어기 stamp -> 발행
to_vesc = 0.001                                                       # drive -> 드라이버 (2단계 실측 중앙 1 ms)
tot = mid_to_receipt + mcl + wait_odom + pub_cs + wait_ctrl + ctrl + to_vesc
out['recorded_stack_scanmid_to_servo_cmd_ms'] = np.percentile(tot * 1e3, [5, 25, 50, 75, 95]).round(1).tolist()
out['components_mean_ms'] = dict(mid_to_receipt=round(1e3 * mid_to_receipt.mean(), 1), mcl=round(1e3 * mcl.mean(), 1),
                                 wait_odom=10.0, carstate_publish=round(1e3 * pub_cs.mean(), 1), wait_ctrl=12.5,
                                 ctrl_publish=round(1e3 * ctrl.mean(), 2), to_vesc=1.0)
# 우리 정책(스캔이 오면 바로 추론)의 경우: 가운데 빔 -> 수신 + DDS + 추론 + 추종기/발행 + 드라이버
for inf in (0.003, 0.008, 0.017):
    ours = mid_to_receipt + 0.0007 + inf + 0.001 + 0.001
    out['ours_scanmid_to_servo_cmd_ms_inf%dms' % int(inf * 1e3)] = np.percentile(ours * 1e3, [5, 50, 95]).round(1).tolist()
json.dump(out, open(os.path.join(WORK, 'stacklog.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
