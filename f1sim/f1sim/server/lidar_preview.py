"""(M6-S 3단계) 차고의 3D LiDAR 그림을 그 기종의 실제 빔 표로.

2단계의 차고 그림(game/scripts/race/garage_view.gd)은 3D 기종의 주사 무늬를 그림용 주파수로 지어 그렸다(채널 고리는 세로 시야를
고르게 나눈 고도, 비반복 무늬는 임의 주파수의 로제트). 여기서는 시뮬레이터가 쓰는 빔 표(`lidar.beam_table_3d`, 비반복형은
프레임마다 `PathPattern.table(k)`)를 그대로 써서 '둥근 방'을 추적한 점을 보낸다:
- 방 = 센서 둘레 반지름 ROOM_R의 세로 벽(높이 무한) + 바닥(z = 0). garage_view가 무늬를 그리던 껍질 반지름(PAT_R)과 같음.
- 빔 방향·출발점은 `Lidar.rays()`와 같은 식(장착 롤 -> 피치, 방위 + 장착 방향, 차는 원점·정지·자세 0).
- 거리 한계 밖, 최소 거리 사각(min_mode "blind"), 몸체 가림(occlusion, 센서 틀 방위)은 점이 없음 -- 시뮬과 같은 규칙.
- fast = 한 프레임(1/rate s), slow = 1초 동안의 프레임 전부(비반복형만: 회전형은 프레임마다 같은 표라 fast와 같아 보내지 않음).
잡음은 넣지 않음(그림). 같은 방을 시뮬레이터로 추적한 점과 맞는지는 tests/test_m6s3.py가 본다.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

ROOM_R = 2.5                 # [m] garage_view.PAT_R
FAST_MAX = 20000             # 보내는 점 수 상한(넘으면 고르게 솎음). 한 프레임은 솎지 않는 쪽(솎으면 채널 고리·주사선이 흩어져 보임;
SLOW_MAX = 12000             # 점 구름 pts3와 같은 상한). 1초 누적은 덮임만 보이면 되어 더 적게
_CACHE: Dict[tuple, dict] = {}


def beam_dirs(az, el, lp) -> Tuple[np.ndarray, np.ndarray]:
    """빔 표 (az, el)(센서 틀) -> (출발점 (3,), 단위 방향 (N, 3)) 차 틀(차 원점, x 앞, z 위). `Lidar.rays()`와 같은 식."""
    a = np.asarray(az, np.float64) + float(lp.mount_yaw)
    e = np.asarray(el, np.float64)
    ph, th = float(lp.mount_roll), float(lp.mount_pitch)
    ca, sa, ce, se = np.cos(a), np.sin(a), np.cos(e), np.sin(e)
    cph, sph, cth, sth = math.cos(ph), math.sin(ph), math.cos(th), math.sin(th)
    x0, y0 = ce * ca, ce * sa
    y1 = y0 * cph - se * sph
    z1 = y0 * sph + se * cph
    d = np.stack([x0 * cth + z1 * sth, y1, -x0 * sth + z1 * cth], 1)
    mx, my, mz = float(lp.mount_x), float(lp.mount_y), float(lp.mount_z)
    t = my * sph + mz * cph
    o = np.array([mx * cth + t * sth, my * cph - mz * sph, -mx * sth + t * cth])
    return o, d


def room_points(az, el, lp, room_r: float = ROOM_R) -> np.ndarray:
    """빔 표 한 프레임이 둥근 방(센서 둘레 반지름 room_r 벽 + 바닥)에서 낸 점 (n, 3), 차 틀 [m]. 반환 없는 빔은 뺌."""
    o, d = beam_dirs(az, el, lp)
    hn = np.hypot(d[:, 0], d[:, 1])
    t_wall = np.where(hn > 1e-9, room_r / np.maximum(hn, 1e-9), np.inf)
    t_floor = np.where(d[:, 2] < -1e-9, o[2] / np.maximum(-d[:, 2], 1e-9), np.inf)
    t = np.minimum(t_wall, t_floor)
    ok = t <= float(lp.range_max)
    if str(getattr(lp, "min_mode", "clamp")) == "blind":
        ok &= t >= float(lp.range_min)
    occ = tuple(getattr(lp, "occlusion", ()) or ())
    if occ:
        a_ = np.remainder(np.asarray(az, np.float64) + math.pi, 2 * math.pi) - math.pi
        for lo, hi in occ:
            ok &= ~((a_ >= float(lo)) & (a_ <= float(hi)))
    p = o[None] + d * t[:, None]
    return p[ok].astype(np.float32)


def _thin(p: np.ndarray, n_max: int) -> np.ndarray:
    if p.shape[0] <= n_max:
        return p
    return p[np.linspace(0, p.shape[0] - 1, n_max).round().astype(np.int64)]


def preview_lp(lp, model: str = "") -> Optional[dict]:
    """LidarParams -> {model, fast (n, 3) f4, slow (m, 3) f4, room_r, frames} (3D만, 아니면 None)"""
    if str(getattr(lp, "kind", "2d")) != "3d":
        return None
    from ..lidar import beam_table_3d
    key = (model, int(lp.n_beams), float(lp.fov), float(lp.fov_v_min), float(lp.fov_v_max), str(lp.pattern),
           int(lp.channels), tuple(lp.elevations or ()), float(lp.scan_lines or 0.0), float(lp.rate),
           float(lp.range_max), float(lp.range_min), str(lp.min_mode), tuple(tuple(o) for o in (lp.occlusion or ())),
           float(lp.mount_x), float(lp.mount_y), float(lp.mount_z), float(lp.mount_roll), float(lp.mount_pitch),
           float(lp.mount_yaw))
    if key in _CACHE:
        return _CACHE[key]
    bt = beam_table_3d(lp)
    frames = max(1, int(round(float(lp.rate) * 1.0)))
    fast = room_points(bt.az.numpy(), bt.el.numpy(), lp)
    if bt.pattern is not None:
        slow = np.concatenate([room_points(*[x.numpy() for x in bt.pattern.table(k)[:2]], lp) for k in range(frames)], 0)
    else:
        slow = np.zeros((0, 3), np.float32)
    out = {"model": model, "fast": _thin(fast, FAST_MAX), "slow": _thin(slow, SLOW_MAX), "room_r": ROOM_R,
           "frames": frames if bt.pattern is not None else 1}
    if len(_CACHE) > 32:
        _CACHE.clear()
    _CACHE[key] = out
    return out


def preview(doc: dict) -> Optional[dict]:
    """차 문서(차고) -> 3D LiDAR면 둥근 방 점, 아니면 None"""
    from . import cars as C
    from ..params import Config
    ov, _ = C.compose(doc)
    if str((ov.get("lidar") or {}).get("kind", "2d")) != "3d":
        return None
    cfg = C.apply_config(Config(), ov)
    model = str((C._get(doc, "lidar.model") or {}).get("v") or "")
    return preview_lp(cfg.lidar, model)
