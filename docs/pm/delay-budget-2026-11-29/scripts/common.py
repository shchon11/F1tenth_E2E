"""공통: bag npz 읽기, 차 설정별 변환, 시간 격자, 분할.

함정 처리 (README):
 - 조향: /sensors/servo_position_command (드라이버가 servo_min/max 로 자른 값) 를 차 설정별 변환식으로 역변환.
   대회 차 servo = 0.630*d + 0.3953, 창 [0.235, 0.655] -> 오른쪽 -0.254 rad 에서 잘림.
   사전 차 servo = -0.530*d + 0.6054, 창 [0.400, 0.770] -> 오른쪽 -0.310 rad.
   자른 값을 쓰므로 클램프는 자동 반영되고, 사건 선택에서는 클램프에 닿은 구간을 따로 뺀다.
 - 자이로: 대회 bag 과 0727 bag 은 rad/s, 0714/0725 bag 은 deg/s (VESC 원래 단위). 0725-152213 은 IMU 가 사실상 정지.
 - 가속도: g 단위 (x 9.81).
 - 속도: /sensors/core ERPM / 이득 (대회 4204, 사전 4514).
"""
import glob
import os
import numpy as np

RAW = '/data/pm-delay-budget-2026-11-29/raw'
WORK = '/data/pm-delay-budget-2026-11-29'
FIGS = '/home/shchon11/F1tenth_E2E/docs/pm/delay-budget-2026-11-29/figs'
L = 0.3302

CAR = {
    'comp': dict(g=0.630, o=0.3953, lo=0.235, hi=0.655, erpm=4204.0),
    'pre': dict(g=-0.530, o=0.6054, lo=0.400, hi=0.770, erpm=4514.0),
}

# 맞춤/확인 분할: 11-28 재식별의 사전 고정 분할을 그대로 쓴다 (train = 맞춤, val+final = 확인).
SPLIT = {
    'comp': {
        'fit': ['20260826-025918', '20260826-174255', '20260826-193250', '20260826-193737', '20260826-194519',
                '20260827-111616'],
        'check': ['20260826-173704', '20260826-193532', '20260826-194702', '20260826-192819', '20260826-194050',
                  '20260827-115713'],
    },
    'pre': {
        'fit': ['20260725-014941', '20260725-020831', '20260714-223333'],
        'check': ['20260725-020031', '20260714-223707', '20260725-015428', '20260725-021025'],
        'spin': ['20260727-204907'],
    },
}
GYRO_DEG = ('20260714', '20260725')
# deg/s 로 환산하면 7월 bag 의 자이로는 운동학 요레이트와 상관 0.76-0.98 로 정상 (README 의 GYRO-BAD 는 단위 오진).
# 0725-021025 만 상관이 음(-0.46)이고 |gz| > 8 rad/s 가 섞여 있어 자이로를 쓰는 분석에서 뺀다.
BAD_GYRO = ('20260725-021025',)


def bag_path(prefix):
    fs = [f for f in glob.glob(RAW + '/%s*.npz' % prefix) if not f.endswith('_scan.npz')]
    assert len(fs) == 1, (prefix, fs)
    return fs[0]


def car_of(name):
    return 'comp' if '_map08x23_' in name or name.startswith('202608') else 'pre'


class Bag:
    def __init__(self, prefix):
        self.path = bag_path(prefix)
        self.name = os.path.basename(self.path)[:-4]
        self.prefix = prefix
        self.car = car_of(self.name)
        self.C = CAR[self.car]
        self.d = np.load(self.path)

    def has(self, k):
        return k in self.d.files

    def __getitem__(self, k):
        return self.d[k]

    # 적용 조향 (드라이버가 VESC 로 보낸, 잘린 서보 값) -> rad. 시각 = bag 기록 시각 (드라이버 발행 + 약 0.3 ms)
    def steer_applied(self):
        s = self.d['sensors__servo_position_command']
        delta = (s[:, 1] - self.C['o']) / self.C['g']
        return s[:, 0], delta, s[:, 1]

    def steer_requested(self):
        s = self.d['commands__servo__position']
        return s[:, 0], (s[:, 1] - self.C['o']) / self.C['g'], s[:, 1]

    def speed(self):
        c = self.d['sensors__core']
        return c[:, 1], c[:, 2] / self.C['erpm']        # stamp, m/s

    def current(self):
        c = self.d['sensors__core']
        return c[:, 1], c[:, 3]

    def gyro_z(self, use='stamp'):
        a = self.d['sensors__imu__raw']
        g = a[:, 4].copy()
        if self.name.startswith(GYRO_DEG):
            g = np.deg2rad(g)
        return (a[:, 1] if use == 'stamp' else a[:, 0]), g

    def accel(self):
        a = self.d['sensors__imu__raw']
        return a[:, 1], a[:, 5:8] * 9.81

    def scans(self):
        p = self.path[:-4] + '_scan.npz'
        return np.load(p) if os.path.exists(p) else None


def regularize(st, P_nom, win=400, env_pct=2.0):
    """주기 신호의 수신 stamp -> 등간격 시계. 번호는 연속 차를 주기로 반올림해 누적 (지터 < P/2 가정).
    win 개씩 구간마다 (번호, stamp) 에 직선을 맞추고, 잔차의 env_pct 백분위(아래 껍질)만큼 내린 직선을 '가장 빨리
    받은 경우의 시각'으로 둔다. 반환: (규칙 시각, 잔차 = stamp - 규칙 시각 >= 0 대부분, 번호, 국소 주기)."""
    st = np.asarray(st, float)
    n = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(np.diff(st) / P_nom)))]).astype(float)
    reg = np.full(len(st), np.nan)
    Ploc = np.full(len(st), np.nan)
    half = win // 2
    for c in range(0, len(st), half):
        a, b = max(0, c - half), min(len(st), c + win)
        A = np.c_[np.ones(b - a), n[a:b]]
        co, *_ = np.linalg.lstsq(A, st[a:b], rcond=None)
        r = st[a:b] - A @ co
        co[0] += np.percentile(r, env_pct)
        lo, hi = c, min(len(st), c + half)
        reg[lo:hi] = co[0] + co[1] * n[lo:hi]
        Ploc[lo:hi] = co[1]
    return reg, st - reg, n, Ploc


def lidar_yawrate(b, min_in=300, max_rms=0.02, use='reg'):
    """연속 스캔 ICP 의 요 증분 -> 요레이트. 시각 = 두 스캔 시각의 가운데.
    use='reg': 스캔 stamp 를 등간격 시계의 아래 껍질(가장 빨리 받은 경우)로 정규화한 시각, 'stamp': 원래 stamp."""
    p = os.path.join(WORK, 'scanmatch', b.name + '.npz')
    if not os.path.exists(p):
        return None
    sm = np.load(p)['sm']
    S = b.scans()
    st = S['stamp']
    reg, res, n, P = regularize(st, 0.02505)
    k = sm[:, 0].astype(int)
    tt = reg if use == 'reg' else st
    ta, tb = tt[k], tt[k + 1]
    dn = n[k + 1] - n[k]
    dt = dn * np.nanmedian(P)
    ok = (sm[:, 6] >= min_in) & (sm[:, 7] <= max_rms) & (dn == 1)
    return dict(t=((ta + tb) / 2)[ok], r=(sm[:, 3] / dt)[ok], vx=(sm[:, 4] / dt)[ok], n_in=sm[ok, 6], rms=sm[ok, 7],
                frac_ok=float(np.mean(ok)))


def zoh(t_ev, v_ev, t_grid):
    """이벤트(시각, 값)를 격자에 0차 유지."""
    i = np.searchsorted(t_ev, t_grid, side='right') - 1
    out = v_ev[np.clip(i, 0, len(v_ev) - 1)].astype(float)
    out[i < 0] = np.nan
    return out


def q(a, ps=(2.5, 25, 50, 75, 97.5)):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    return [round(float(np.percentile(a, p)), 4) for p in ps]


def boot_ci(x, stat=np.median, n=2000, seed=0, alpha=0.05):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    b = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return [float(np.percentile(b, 100 * alpha / 2)), float(np.percentile(b, 100 * (1 - alpha / 2)))]


def all_moving(car):
    """car 의 모든 주행 bag prefix (정지 전용, IMU 정지 bag 제외)."""
    out = []
    for f in sorted(glob.glob(RAW + '/*.npz')):
        if f.endswith('_scan.npz'):
            continue
        n = os.path.basename(f)[:-4]
        if car_of(n) != car or 'STATIONARY' in n or 'no-vesc-core' in n or n.startswith(BAD_GYRO):
            continue
        out.append(n[:15])
    return out
