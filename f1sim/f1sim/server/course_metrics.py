"""코스 모양 재기(M4 생성기의 합격 기준): 대회 코스 13개와 생성 코스를 같은 식으로 잰다.

입력은 달리는 바닥 마스크(5 cm)와 중심선. 재는 값
- length_m        중심선 길이
- min_width_m     폭(중심선 법선 양쪽으로 바닥이 끝나는 곳까지)의 0.45 m 이동 중앙값의 최솟값 (`courses.stats`와 같은 걸름)
- med_width_m     폭의 중앙값
- width_cv        폭의 변동 계수(표준편차 / 평균): 균일한 폭인지
- curv_p95        |곡률|의 95 백분위 [1/m] (0.1 m 재표본, 0.3 m 가우시안 평활: 감사 E §5와 같은 식)
- straight_frac   |곡률| < 0.2 1/m(반지름 5 m 넘음)인 길이 비율
- sharp_turns     |곡률| > 0.5 1/m 구간 수
- hairpins        3.5 m 안에서 150° 넘게 도는 곳의 수
- fold_frac       한 칸막이(벽 사이 0.35 m 안)를 두고 바퀴의 다른 부분과 나란히 달리는 길이 비율 (접힘 구간)
- islands         바퀴 안쪽의 막힌 덩어리 수(1 m² 넘는 구멍)
- size_m          바닥의 가로·세로(달리는 바닥 경계 상자)
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

from . import hoses as HS


def lane_to_res(lane: np.ndarray, origin, res: float, target: float = 0.05):
    """고운 격자(1.25 cm)를 5 cm로(칸 평균 > 0.5). 같은 해상도로 재야 둘을 견줄 수 있다."""
    f = int(round(target / res))
    if f <= 1:
        return lane, origin, res
    H, W = lane.shape
    Hc, Wc = H // f, W // f
    out = lane[:Hc * f, :Wc * f].reshape(Hc, f, Wc, f).mean((1, 3)) > 0.5
    return out, origin, res * f


def measure(lane: np.ndarray, origin, res: float, cl: np.ndarray) -> Dict[str, float]:
    from scipy import ndimage
    from scipy.ndimage import gaussian_filter1d, median_filter
    lane, origin, res = lane_to_res(lane, origin, res)
    cl = HS.resample(np.asarray(cl, float), True, 0.10)
    L = HS._length(cl)
    w, _ = HS.widths(lane, origin, res, cl)
    wm = median_filter(w, size=5, mode="wrap")
    sm = np.stack([gaussian_filter1d(cl[:, i], 3.0, mode="wrap") for i in range(2)], 1)
    d1 = (np.roll(sm, -1, 0) - np.roll(sm, 1, 0)) / 0.2
    d2 = (np.roll(sm, -1, 0) - 2 * sm + np.roll(sm, 1, 0)) / 0.01
    k = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-9)
    ak = np.abs(k)
    sharp = ak > 0.5
    n_sharp = int(np.sum(sharp & ~np.roll(sharp, 1))) if not sharp.all() else 1
    # 헤어핀: 3.5 m 창에서 방향이 150° 넘게 바뀐 곳(이어진 구간 하나 = 하나)
    hd = np.arctan2(d1[:, 1], d1[:, 0])
    dh = np.angle(np.exp(1j * (np.roll(hd, -1) - hd)))
    win = 35
    cs = np.concatenate([[0.0], np.cumsum(np.concatenate([dh, dh[:win]]))])
    turn = np.abs(cs[win:win + len(dh)] - cs[:len(dh)])
    hp = turn > math.radians(150)
    if hp.all():
        n_hp = 1
    else:
        n_hp = int(np.sum(hp & ~np.roll(hp, 1)))
    # 접힘: 4 m 넘게 떨어진(바퀴를 따라) 다른 중심선 점까지의 거리가 (반폭 합 + 0.35) 안
    from scipy.spatial import cKDTree
    tree = cKDTree(cl)
    n = len(cl)
    fold = np.zeros(n, bool)
    pairs = tree.query_pairs(r=float(np.max(wm)) + 0.4, output_type="ndarray")
    if len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        ds = np.abs(i - j) * 0.10
        ds = np.minimum(ds, L - ds)
        d = np.linalg.norm(cl[i] - cl[j], axis=1)
        ok = (ds > 4.0) & (d < 0.5 * (wm[i] + wm[j]) + 0.35)
        fold[i[ok]] = True
        fold[j[ok]] = True
    # 섬: 바닥 마스크 안쪽 구멍(1 m² 넘음)
    filled = ndimage.binary_fill_holes(lane)
    holes, nh = ndimage.label(filled & ~lane)
    areas = np.bincount(holes.ravel())[1:] * res * res
    ii, jj = np.nonzero(lane)
    size = [round((jj.max() - jj.min() + 1) * res, 1), round((ii.max() - ii.min() + 1) * res, 1)]
    return {"length_m": round(L, 1), "min_width_m": round(float(wm.min()), 2), "med_width_m": round(float(np.median(w)), 2),
            "width_cv": round(float(np.std(w) / max(np.mean(w), 1e-6)), 3),
            "curv_p95": round(float(np.percentile(ak, 95)), 3), "straight_frac": round(float(np.mean(ak < 0.2)), 3),
            "sharp_turns": n_sharp, "hairpins": n_hp, "fold_frac": round(float(fold.mean()), 3),
            "islands": int(np.sum(areas > 1.0)), "size_m": size}


KEYS = ["length_m", "min_width_m", "med_width_m", "width_cv", "curv_p95", "straight_frac", "sharp_turns", "hairpins",
        "fold_frac", "islands"]
