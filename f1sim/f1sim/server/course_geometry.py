"""코스를 화면에 그릴 기하(M1): 덕트 호스 = 둥근 관의 중심선, 호스가 아닌 벽, 달릴 수 있는 바닥, 미니맵 윤곽, 구간 경계.

물리·LiDAR와 같은 기하를 쓴다(PM 결정 8). 세션이 쓰는 지도는 `+duct`(호스를 제자리에 다시 깖) + `+smooth`(5 cm 격자
계단 대신 매끄러운 곡선을 1.25 cm 격자로 다시 그림, `Track.with_smooth_walls`)이고, 차가 닿고 LiDAR가 맞는 면은 **차로의
경계**다. 여기서는 그 경계를 따라 바깥(막힌 쪽)으로 반지름만큼 물러난 곳을 관의 중심으로 둔다. 그러면 관의 차로 쪽 면이 곧
물리의 벽이다(그린 것 = 닿는 것).

- 관 지름: 코스 파일의 `duct_diameter`(기본 0.30 m). 경계 뒤의 막힌 두께가 지름보다 얇으면(두 차로 사이 칸막이 호스)
  그 두께를 지름으로 쓴다.
- 경계 뒤가 호스 칸(`track.duct`)이 아니고 벽 칸(`track.tall`)이면 관 대신 얇은 벽판으로 보낸다.
- 지도 밖 경계(차로가 아닌 빈 칸 주머니)는 그리지 않는다.
- (12-01) 블록: 차로에 닿는 막힌 칸 덩어리(8방향 연결) 가운데 작은 것(방향 맞춘 가장 작은 직사각형의 긴 변 <= BLOCK_MAX_M)은
  대회장에 하나씩 놓인 블록이다(ICRA 2026 Classic의 점선 경계). 그 둘레는 관으로 그리지 않고 덩어리 크기·방향의 상자
  {x, y, w, d, yaw}로 보낸다(`blocks`). 그리는 것만 다르다: 물리·LiDAR·장애물 검사는 같은 막힌 칸 그대로.
"""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np


#: 블록으로 볼 덩어리의 긴 변 상한 [m]. 잰 값(12-01, `+smooth` 1.25 cm 판): Classic 점선의 블록 24개 0.30-0.45 m, 다른 코스의
#: 가장 작은 진짜 벽 조각 2.19 m(ICCAS 2024 칸막이), Classic 안쪽 섬 3.40 m -> 그 사이
BLOCK_MAX_M = 0.6


def _min_rect(pts: np.ndarray, res: float):
    """칸 중심점들을 덮는 가장 작은 직사각형(2도 간격): (중심 xy, 긴 변, 짧은 변, 긴 변 방향 yaw). 칸 한 개 폭을 더함."""
    best = None
    for a in np.deg2rad(np.arange(0.0, 90.0, 2.0)):
        c, s = math.cos(a), math.sin(a)
        u = pts @ np.array([c, s])
        v = pts @ np.array([-s, c])
        du, dv = float(u.max() - u.min()), float(v.max() - v.min())
        if best is None or du * dv < best[0]:
            mu, mv = 0.5 * (u.max() + u.min()), 0.5 * (v.max() + v.min())
            best = (du * dv, np.array([mu * c - mv * s, mu * s + mv * c]), du + res, dv + res, a)
    _, ctr, du, dv, a = best
    if dv > du:                                  # 긴 변을 x 쪽으로
        du, dv, a = dv, du, a + 0.5 * math.pi
    return ctr, du, dv, (a + 0.5 * math.pi) % math.pi - 0.5 * math.pi      # 상자는 180도 대칭: -90..90도


def blocks(track, lane: np.ndarray):
    """(덩어리 번호 판, 블록 번호들, [{x, y, w, d, yaw}]): 차로에 닿는 막힌 덩어리 가운데 긴 변 <= BLOCK_MAX_M."""
    from scipy import ndimage
    occ = np.asarray(track.occupancy, bool)
    res = float(track.resolution)
    lab, n = ndimage.label(occ, structure=np.ones((3, 3), bool))
    ids, out = set(), []
    if n == 0:
        return lab, ids, out
    near = ndimage.binary_dilation(lane, iterations=2)
    touch = np.unique(lab[near & occ])
    sl = ndimage.find_objects(lab)
    for k in touch[touch > 0]:
        s = sl[int(k) - 1]
        if max(s[0].stop - s[0].start, s[1].stop - s[1].start) * res > 1.5 * BLOCK_MAX_M:
            continue                               # 축 맞춘 상자가 이보다 크면 긴 변도 상한보다 큼(<= √2배)
        ii, jj = np.nonzero(lab[s] == k)
        pts = np.stack([track.origin[0] + (jj + s[1].start + 0.5) * res, track.origin[1] + (ii + s[0].start + 0.5) * res], 1)
        ctr, w, d, yaw = _min_rect(pts, res)
        if w > BLOCK_MAX_M:
            continue
        ids.add(int(k))
        out.append({"x": float(ctr[0]), "y": float(ctr[1]), "w": float(w), "d": float(d), "yaw": float(yaw)})
    return lab, ids, out


def _lane_mask(track) -> np.ndarray:
    """차가 달릴 수 있는 칸: 중심선이 지나는 빈 칸 연결 영역."""
    from scipy import ndimage
    occ = np.asarray(track.occupancy, bool)
    res = float(track.resolution)
    lab, _ = ndimage.label(~occ)
    cl = np.asarray(track.centerline, float)
    j = np.clip(((cl[:, 0] - track.origin[0]) / res).astype(int), 0, occ.shape[1] - 1)
    i = np.clip(((cl[:, 1] - track.origin[1]) / res).astype(int), 0, occ.shape[0] - 1)
    ids = np.unique(lab[i, j])
    ids = ids[ids > 0]
    return np.isin(lab, ids)


def _resample(xy: np.ndarray, step: float, closed: bool) -> np.ndarray:
    pts = np.vstack([xy, xy[:1]]) if closed else xy
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = s[-1]
    n = max(4, int(round(L / step)))
    q = np.linspace(0.0, L, n, endpoint=not closed)
    return np.stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], 1)


def _smooth(xy: np.ndarray, w: int, closed: bool) -> np.ndarray:
    if w <= 1:
        return xy
    k = np.ones(w) / w
    if closed:
        pad = np.vstack([xy[-w:], xy, xy[:w]])
        out = np.stack([np.convolve(pad[:, c], k, mode="same") for c in range(2)], 1)
        return out[w:-w]
    return xy


def _gauss(xy: np.ndarray, sigma_pts: float, closed: bool) -> np.ndarray:
    """닫힌 고리를 가우스로 매끄럽게(1.25 cm 격자 윤곽의 계단 잔물결을 없앤다). 반지름 0.3 m 곡선에서 1 mm 안쪽으로만 움직인다."""
    if sigma_pts <= 0 or not closed:
        return xy
    from scipy.ndimage import gaussian_filter1d
    return np.stack([gaussian_filter1d(xy[:, c], sigma_pts, mode="wrap") for c in range(2)], 1)


def _normals(xy: np.ndarray, closed: bool, k: int = 3) -> np.ndarray:
    nxt = np.roll(xy, -k, 0) if closed else np.vstack([xy[k:], np.repeat(xy[-1:], k, 0)])
    prv = np.roll(xy, k, 0) if closed else np.vstack([np.repeat(xy[:1], k, 0), xy[:-k]])
    t = nxt - prv
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return np.stack([-t[:, 1], t[:, 0]], 1)


def _sample(mask: np.ndarray, track, xy: np.ndarray) -> np.ndarray:
    res = float(track.resolution)
    j = np.floor((xy[:, 0] - track.origin[0]) / res).astype(int)
    i = np.floor((xy[:, 1] - track.origin[1]) / res).astype(int)
    ok = (i >= 0) & (i < mask.shape[0]) & (j >= 0) & (j < mask.shape[1])
    out = np.zeros(len(xy), bool)
    out[ok] = mask[i[ok], j[ok]]
    return out


def _runs(flag: np.ndarray, closed: bool) -> List[tuple]:
    """flag가 참인 연속 구간 [(a, b)] (b 포함 안 함). 닫힌 고리 전체면 [(0, n, True)]."""
    n = len(flag)
    if flag.all():
        return [(0, n, True)]
    if not flag.any():
        return []
    out = []
    start = None
    if closed:
        k0 = int(np.argmin(flag))          # 거짓 위치에서 시작해 한 바퀴
        order = [(k0 + i) % n for i in range(n)]
    else:
        order = list(range(n))
    for idx in order + [None]:
        on = idx is not None and flag[idx]
        if on and start is None:
            start = idx
            prev = idx
        elif on:
            prev = idx
        elif start is not None:
            out.append((start, prev, False))
            start = None
    return out


def _take(arr: np.ndarray, a: int, b: int, n: int) -> np.ndarray:
    if b >= a:
        return arr[a:b + 1]
    return np.concatenate([arr[a:], arr[:b + 1]], 0)


def build(track, duct_diameter: float = 0.30, step: float = 0.03, n_sectors: int = 3) -> Dict[str, object]:
    from skimage.measure import find_contours
    res = float(track.resolution)
    lane = _lane_mask(track)
    occ = np.asarray(track.occupancy, bool)
    duct = np.asarray(track.duct, bool) if track.duct is not None else occ
    free = ~occ
    hoses, walls, outline = [], [], []
    blab, bids, blks = blocks(track, lane)
    bid_arr = np.array(sorted(bids), dtype=blab.dtype) if bids else None
    R0 = 0.5 * float(duct_diameter)
    max_probe = int(math.ceil((2 * R0 + 0.05) / 0.01))
    for c in find_contours(np.pad(lane.astype(np.float32), 1), 0.5):
        xy = np.stack([track.origin[0] + (c[:, 1] - 0.5) * res, track.origin[1] + (c[:, 0] - 0.5) * res], 1)
        closed = bool(np.linalg.norm(xy[0] - xy[-1]) < 2 * res)
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
        if seg < 1.0:
            continue
        xy = _gauss(_resample(xy[:-1] if closed else xy, step, closed), 0.05 / step, closed)
        nrm = _normals(xy, closed)
        # 법선을 막힌 쪽으로: 2 cm 앞이 차로면 뒤집는다
        probe = xy + 0.02 * nrm
        flip = _sample(lane, track, probe)
        nrm[flip] *= -1.0
        if closed and bid_arr is not None:
            # 블록 둘레(막힌 쪽이 블록 덩어리): 관 대신 상자(blocks)로 그린다. 미니맵 윤곽은 그대로
            q = xy + 0.03 * nrm
            res_ = float(track.resolution)
            jq = np.clip(np.floor((q[:, 0] - track.origin[0]) / res_).astype(int), 0, blab.shape[1] - 1)
            iq = np.clip(np.floor((q[:, 1] - track.origin[1]) / res_).astype(int), 0, blab.shape[0] - 1)
            lq = blab[iq, jq]
            lq = lq[lq > 0]
            if len(lq) and float(np.isin(lq, bid_arr).mean()) > 0.6:
                outline.append({"xy": xy[::3].astype(np.float32), "closed": closed})
                continue
        # 경계 뒤 막힌 두께(다른 빈 칸을 만날 때까지, 최대 지름 + 5 cm)
        thick = np.full(len(xy), 2 * R0 + 0.05)
        alive = np.ones(len(xy), bool)
        for k in range(2, max_probe + 1):
            q = xy + (0.01 * k) * nrm
            hit = _sample(free, track, q) & alive
            thick[hit] = 0.01 * k
            alive &= ~hit
            if not alive.any():
                break
        is_hose = _sample(duct, track, xy + 0.02 * nrm) | ~_sample(occ, track, xy + 0.02 * nrm)
        r = np.where(thick < 2 * R0, 0.5 * thick, R0)
        r = np.clip(r, 0.04, R0)
        r = _gauss(np.stack([r, r], 1), 0.15 / step, closed)[:, 0] if closed else r   # 반지름도 천천히 바뀌게
        centre = xy + nrm * r[:, None]
        # 관 중심선을 한 번 더 매끄럽게(칸막이 끝처럼 반지름보다 좁게 꺾이는 곳에서 관이 접히지 않게) 하고, 반지름은
        # 중심에서 가장 가까운 경계까지의 거리로 다시 잰다: 관의 차로 쪽 면이 경계(물리의 벽)에 닿고 넘지 않는다
        if closed:
            from scipy.spatial import cKDTree
            centre = _gauss(centre, 0.10 / step, closed)
            d, _ = cKDTree(xy).query(centre)
            r = np.clip(np.minimum(r, d), 0.04, R0)
        outline.append({"xy": xy[::3].astype(np.float32), "closed": closed})
        for a, b, whole in _runs(is_hose, closed):
            if whole:
                hoses.append({"xy": centre.astype(np.float32), "r": r.astype(np.float32), "closed": True})
            else:
                seg_c = _take(centre, a, b, len(xy))
                if len(seg_c) >= 3:
                    hoses.append({"xy": seg_c.astype(np.float32), "r": _take(r, a, b, len(xy)).astype(np.float32),
                                  "closed": False})
        for a, b, whole in _runs(~is_hose, closed):
            pts = xy if whole else _take(xy, a, b, len(xy))
            if len(pts) >= 3:
                walls.append({"xy": pts[::2].astype(np.float32), "closed": bool(whole)})
    # 바닥 마스크(5 cm 칸, u1: 1 = 달릴 수 있는 면) -- 바닥 셰이더와 미니맵이 쓴다
    f = max(1, int(round(0.05 / res)))
    H, W = lane.shape
    Hc, Wc = H // f, W // f
    lane_c = lane[:Hc * f, :Wc * f].reshape(Hc, f, Wc, f).mean((1, 3)) > 0.5
    cl = np.asarray(track.centerline, float)
    seg = np.linalg.norm(np.diff(np.vstack([cl, cl[:1]]), axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(s[-1])
    sectors = []
    for k in range(1, int(n_sectors)):
        sk = L * k / n_sectors
        j = int(np.searchsorted(s, sk, side="right") - 1) % len(cl)
        a_, b_ = cl[j], cl[(j + 1) % len(cl)]
        t = (b_ - a_) / max(np.linalg.norm(b_ - a_), 1e-9)
        p = a_ + (sk - s[j]) * t
        sectors.append({"k": k, "s": sk, "x": float(p[0]), "y": float(p[1]), "yaw": float(math.atan2(t[1], t[0]))})
    xs = np.concatenate([o["xy"][:, 0] for o in outline]) if outline else cl[:, 0]
    ys = np.concatenate([o["xy"][:, 1] for o in outline]) if outline else cl[:, 1]
    return {
        "hoses": hoses, "walls": walls, "outline": outline, "blocks": blks,
        "lane": {"data": lane_c.astype(np.uint8), "origin": [float(track.origin[0]), float(track.origin[1])],
                 "cell": float(res * f), "shape": [int(Hc), int(Wc)]},
        "sectors": sectors, "length_m": L,
        "content_bounds": [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())],
        "duct_diameter": float(duct_diameter),
    }
