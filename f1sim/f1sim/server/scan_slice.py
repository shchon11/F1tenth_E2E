"""(M6-S 3단계) 3D LiDAR의 수평 단면 -> 2D 부채꼴: 스캔을 방위로 읽는 기준선(Follow-the-Gap)이 3D 차를 몰게 하는 드라이버 감싸기 층.

규칙 (ROS `pointcloud_to_laserscan`과 같은 꼴: 높이 띠 min_height/max_height, 방위 칸마다 가장 가까운 거리)
- 빔 i (방위 a, 고도 e, 거리 r; 센서 틀) -> 수평 거리 d = r cos e, 센서 수평면(고도 0 면) 위 높이 z = r sin e.
- |z| <= BAND_M 인 빔만 남김(센서 높이의 수평면 둘레 띠). 바닥(센서 높이 아래)·벽 위쪽은 빠짐.
- 칸 = 드라이버가 튜닝된 스캐너의 부채꼴 그대로(1081빔·270°, 빔 k의 방위 = −135° + k·0.25°): 칸마다 띠 안 점의 최소 d.
  드라이버의 방위 변환(`baselines.common.map_scan`)이 아무것도 바꾸지 않는다(같은 빔 수·시야).
- 반환 없는 빔은 거리 한계 값으로 오므로 같은 식: 끝점이 띠 안이면 '거리 한계까지 빔'(2D 스캐너의 반환 없음과 같음).
- 띠 안 점이 없는 칸(비반복 주사의 성긴 칸, 회전형 열 사이 칸, 최소 거리 사각 안)은 양옆의 점이 있는 칸에서 방위로 선형
  보간한다(`map_scan`이 성긴 스캐너를 촘촘한 부채꼴로 옮길 때와 같은 규칙). 비운 채(= 거리 한계) 두면 벽 앞에 가짜 빈 틈이
  생긴다. 점이 있는 칸이 하나도 없으면 거리 한계.
- 차의 자세(롤·피치)는 쓰지 않음: 실차의 pointcloud_to_laserscan도 센서(또는 차) 틀에서 자른다. 장착 기울기는 센서 틀에
  들어 있어 2D 스캐너를 기울여 단 것과 같다.

코어(lidar.py, sim.py, gym_env)는 고치지 않는다: 세션의 `env.external_drivers[0]`만 감싼 것으로 바꿔 끼운다. 빔 표는
`Lidar.frame_table()`(지금 스캔의 표; 비반복 무늬는 프레임마다 바뀜)을 그대로 읽는다.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

#: 센서 수평면 둘레 높이 띠의 반폭 [m]. 장착 높이 0.11 m에서 바닥(−0.11 m)은 반쯤 떨어져 빠지고(차가 1° 숙여도 3 m 안
#: 바닥은 띠 밖), 덕트(지름 0.30 m)·상자·벽은 센서 높이를 지나므로 걸린다. 넓히면 먼 점이 늘고 바닥이 끼어들 여지가 커진다.
BAND_M = 0.05

#: 단면으로 몰 수 있는 기준선(`baseline.kind`): 2D 스캔 부채꼴을 방위로 읽는 반응형 방법. 학습된 망(TinyLidarNet 등)은 빼고
#: 기준선만(학습된 드라이버는 학습 때 받은 스캔이 아니면 '고를 수 없음' 그대로).
SLICE_KINDS = ("ftg", "disparity")


def slice_reason(band_m: float = BAND_M) -> str:
    """호환 검사(cars.check_driver)가 보이는 짧은 값(차고의 '달릴 수 있는 드라이버' 칸에 들어가게): 센서 높이의 수평 단면 띠.
    부채꼴은 드라이버가 튜닝된 스캐너 그대로(1081빔·270°)라 따로 적지 않는다."""
    return f"수평 단면 ±{band_m * 100:.0f} cm"


def can_slice(driver: dict) -> bool:
    """드라이버 문서(library/drivers/*.driver.yaml)가 3D 단면으로 달릴 수 있는가: 기준선 + 방위로 읽음 + 단면 가능한 방법"""
    if str(driver.get("kind", "")) != "baseline":
        return False
    lid = (driver.get("requires") or {}).get("lidar") or {}
    return str(lid.get("adapt", "none")) == "angles" and str((driver.get("baseline") or {}).get("kind", "")) in SLICE_KINDS


def fan_from_3d(ranges: np.ndarray, az: np.ndarray, el: np.ndarray, *, n: int, fov: float, range_max: float,
                band_m: float = BAND_M) -> np.ndarray:
    """(B, N) 3D 거리 [m](빔 표 순서) + 빔 표 (N,) 방위·고도 [rad] -> (B, n) 2D 부채꼴 거리 [m] (방위 −fov/2 .. +fov/2, n칸)"""
    r = np.asarray(ranges, np.float64)
    if r.ndim == 1:
        r = r[None]
    B, N = r.shape
    a = np.remainder(np.asarray(az, np.float64) + math.pi, 2 * math.pi) - math.pi
    e = np.asarray(el, np.float64)
    step = float(fov) / (int(n) - 1)
    j = np.rint((a + 0.5 * float(fov)) / step).astype(np.int64)          # (N,) 칸 번호(칸 가운데 = 부채꼴 빔 방위)
    in_fov = (j >= 0) & (j < n)
    ce, se = np.cos(e), np.sin(e)
    d = r * ce[None]
    keep = (np.abs(r * se[None]) <= band_m) & in_fov[None] & np.isfinite(d)
    out = np.full((B, n), np.inf)
    rows, cols = np.nonzero(keep)
    if rows.size:
        np.minimum.at(out.reshape(-1), rows * n + j[cols], d[rows, cols])
    k = np.arange(n)
    for b in range(B):
        f = np.isfinite(out[b])
        if not f.any():
            out[b] = range_max
        elif not f.all():
            out[b, ~f] = np.interp(k[~f], k[f], out[b, f])
    return np.minimum(out, range_max).astype(np.float32)


class SliceDriver:
    """기준선 드라이버 감싸개: `adapt(3D 거리)` = 단면 부채꼴 -> 원래 드라이버의 `adapt`. 나머지 속성(command, explain,
    needs_speed, stateless, KIND, reset ...)은 원래 드라이버 그대로(env·DriverViz가 같은 이름으로 부름)."""

    def __init__(self, inner, lidar, range_max: float, band_m: float = BAND_M):
        object.__setattr__(self, "inner", inner)
        self.lidar = lidar
        self.range_max = float(range_max)
        self.band_m = float(band_m)
        sc = inner.scan
        self.n, self.fov = int(sc.n_beams), float(sc.fov)
        # 드라이버가 받는 것 = 튜닝된 스캐너와 같은 부채꼴(빔 수·시야) -> map_scan은 거리 한계 자르기만
        inner.bind_scanner(n_beams=self.n, fov=self.fov, range_max=float(sc.range_max))
        self._key = None
        self._az = self._el = None

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "inner"), k)

    def _table(self):
        lid = self.lidar
        key = int(getattr(lid, "frame_k", 0)) if getattr(lid, "per_frame", False) else 0
        if key != self._key or self._az is None:
            az, el = lid.frame_table()
            self._az = az.detach().float().cpu().numpy()
            self._el = el.detach().float().cpu().numpy()
            self._key = key
        return self._az, self._el

    def fan(self, ranges_m) -> np.ndarray:
        az, el = self._table()
        return fan_from_3d(ranges_m, az, el, n=self.n, fov=self.fov, range_max=self.range_max, band_m=self.band_m)

    def adapt(self, ranges_m) -> np.ndarray:
        return self.inner.adapt(self.fan(ranges_m))

    def describe(self) -> dict:
        d = dict(self.inner.describe())
        d["scan_adapter"] = {"kind": "slice3d", "band_m": self.band_m, "n": self.n, "fov": self.fov}
        return d


def install(env) -> Optional[SliceDriver]:
    """3D LiDAR 차를 스캔 기준선(SLICE_KINDS)이 모는 세션이면 그 드라이버를 단면 감싸개로 바꿔 끼운다. 아니면 None(그대로)."""
    lid = env.sim.lidar
    if getattr(lid, "elevations", None) is None:
        return None
    drivers = getattr(env, "external_drivers", None) or {}
    drv = drivers.get(0)
    if drv is None or hasattr(drv, "command_env") or isinstance(drv, SliceDriver):
        return None
    if str(getattr(drv, "KIND", "")) not in SLICE_KINDS:
        return None
    s = SliceDriver(drv, lid, float(env.cfg.lidar.range_max))
    env.external_drivers[0] = s
    return s
