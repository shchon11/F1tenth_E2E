"""대회 지도 정리 도구(2026-11-29). 원본은 읽기만 하고, 정리본을 0.05 m 격자의 ROS 지도(pgm + yaml)와 중심선 csv로 쓴다.

실행: .venv/bin/python -I clean_map.py configs.py <key ...|all> [--fig DIR]
  (내려받은 지도는 데이터로만 다룬다: 이 스크립트는 후보 폴더 밖에 있고, 경로는 설정 파일로 받는다)

처리 순서(지도마다 같은 규칙, 설정으로 정도만 바꾼다)
 1. 원본 읽기: yaml의 해상도·원점·문턱값으로 칸을 막힘 / 빈칸 / 모름으로 나눈다(축척 보정 `scale`은 해상도와 원점에 곱함).
 2. 벽 다듬기(선택): 점선 벽 틈 메우기(`close_m`, 벽 닫힘 연산), 1픽셀 선 벽 두껍게(`thicken_px`), 손으로 막을 곳(`wall_polys`).
 3. 차로 고르기: 빈칸을 `open_m`로 열림 연산해 바깥으로 새는 가는 광선을 끊고, 씨앗 점(`seed`)이 있는 영역(없으면 지도 가장자리에
    닿지 않는 가장 큰 영역)만 차로로 남긴다. 열림으로 깎인 가장자리는 원래 빈칸 안에서만 되살린다.
 4. 잔상 지우기: 차로 안에 떠 있는 작은 막힘 덩어리(`speck_m2` 미만, 사람·먼지·스캔 잡음)를 빈칸으로.
 5. 0.05 m 격자로 다시 그리기: 차로 표시를 가우스(`sigma_m`)로 흐리게 해 0.05 m 칸 중심에서 읽고 0.5로 자른다(SLAM 잔물결과 원본
    격자 계단을 없앰). 얇은 벽이 흐려져 사라지지 않게 원본 벽의 뼈대를 새 격자에 찍어 둔다(얇은 벽은 최소 약 0.15 m).
 6. 지도 쓰기: 차로 = 254, 차로 뒤 `band_m`(0.10 m) 띠 = 0(호스), 나머지 = 205(모름: 로더가 2 m 밖을 높은 벽으로 본다).
 7. 고리 확인 + 중심선: 차로에서 가장 큰 구멍(안쪽 섬)만 남기고 작은 구멍을 메운 뒤 뼈대를 만들고, 그 뼈대가 둘러싼 영역의 윤곽을
    따라 한 바퀴를 얻는다(가지는 열림 연산으로 떨어진다). 0.25 m 가우스로 매끄럽게, 0.10 m 간격, 방향은 설정(`direction`)대로.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import runpy
import shutil
import sys

# -I(격리 모드)는 사용자 site를 빼므로, 이 PC의 scipy·skimage가 있는 사용자 site를 명시해 넣는다(내려받은 폴더는 경로에 없음)
_US = os.path.expanduser("~/.local/lib/python3.10/site-packages")
if os.path.isdir(_US) and _US not in sys.path:
    _i = next((k for k, p in enumerate(sys.path) if p.endswith("site-packages")), len(sys.path))
    sys.path.insert(_i, _US)

import numpy as np
import yaml
from PIL import Image, ImageDraw
from scipy import ndimage

OUT_RES = 0.05


def _disk(r_px: float) -> np.ndarray:
    r = max(1, int(math.ceil(r_px)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r_px * r_px + 1e-9


def _image_path(yaml_path: str, meta: dict) -> str:
    img = meta["image"]
    p = img if os.path.isabs(img) else os.path.join(os.path.dirname(yaml_path), img)
    if os.path.exists(p):
        return p
    for b in (os.path.splitext(p)[0], os.path.splitext(yaml_path)[0]):
        for e in (".pgm", ".png", ".tiff", ".tif"):
            if os.path.exists(b + e):
                return b + e
    raise FileNotFoundError(p)


def load_source(cfg: dict):
    """(occ, free, unknown, res, origin) -- 배열 0행 = 아래쪽(y = origin y)."""
    meta = yaml.safe_load(open(cfg["src"]))
    p = _image_path(cfg["src"], meta)
    img = np.flipud(np.array(Image.open(p).convert("L"), dtype=np.float32))
    neg = int(meta.get("negate", 0))
    prob = img / 255.0 if neg else (255.0 - img) / 255.0
    occ_th = float(cfg.get("occ_th", meta.get("occupied_thresh", 0.65)))
    free_th = float(cfg.get("free_th", meta.get("free_thresh", 0.196)))
    occ = prob > occ_th
    free = prob < free_th
    # 모름 칸: map_saver의 205는 문턱값과 상관없이 모름(nav2 기본 free_thresh 0.25로는 205가 빈칸으로 읽힌다),
    # 그 밖에 한 회색 값이 그림의 20 % 넘게 덮으면 그것도 모름(로더 `Track.from_ros_map`과 같은 규칙)
    u8 = img.astype(np.uint8)
    gray = (u8 == 205)
    vals, cnt = np.unique(u8, return_counts=True)
    for v_, c_ in zip(vals, cnt):
        if 120 <= v_ <= 235 and c_ > 0.2 * u8.size:
            gray |= (u8 == v_)
    free &= ~gray
    occ &= ~gray
    unknown = ~occ & ~free
    sc = float(cfg.get("scale", 1.0))
    res = float(meta["resolution"]) * sc
    org = [float(v) * sc for v in (meta.get("origin") or [0, 0, 0])[:2]]
    return occ, free, unknown, res, org, p, meta


def _poly_mask(shape, polys, res, org):
    m = Image.new("1", (shape[1], shape[0]), 0)
    d = ImageDraw.Draw(m)
    for poly in polys or []:
        pts = [((x - org[0]) / res, (y - org[1]) / res) for x, y in poly]
        d.polygon(pts, fill=1)
    return np.array(m, bool)


def _label_at(lab, res, org, xy):
    j = int((xy[0] - org[0]) / res)
    i = int((xy[1] - org[1]) / res)
    if 0 <= i < lab.shape[0] and 0 <= j < lab.shape[1] and lab[i, j] > 0:
        return int(lab[i, j])
    pts = np.argwhere(lab > 0)
    k = int(np.argmin(np.hypot(pts[:, 0] - i, pts[:, 1] - j)))
    return int(lab[pts[k, 0], pts[k, 1]])


def _pick_component(mask, res, org, seed):
    lab, n = ndimage.label(mask)
    if n == 0:
        raise ValueError("빈칸 영역이 없습니다")
    if seed is not None:
        return lab == _label_at(lab, res, org, seed)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    for b in border:
        sizes[b] = 0
    if sizes.max() == 0:
        raise ValueError("지도 가장자리에 닿지 않는 빈칸 영역이 없습니다(seed 필요)")
    return lab == int(np.argmax(sizes))


def lane_at_source(cfg, occ, free, unknown, res, org):
    walls = occ.copy()
    if cfg.get("unknown_is_wall", False):
        walls |= unknown
    if cfg.get("close_m", 0) > 0:
        k = _disk(cfg["close_m"] / res)
        pad = k.shape[0]
        w = np.pad(walls, pad)
        w = ndimage.binary_closing(w, structure=k)
        walls = w[pad:-pad, pad:-pad] | walls
    if cfg.get("link_m", 0) > 0:
        walls = _link_dashes(walls, res, float(cfg["link_m"]), float(cfg.get("link_area_m2", 0.3)),
                             float(cfg.get("link_width_m", 0.15)))
    if cfg.get("block_with"):
        # 같은 좌표계의 다른 판(팀이 대회 당일 쓴 코스 지도)에서 빈칸이 아닌 곳은 코스 밖: 벽으로
        o2, f2, u2, r2, g2, _, _ = load_source(dict(src=cfg["block_with"]))
        if o2.shape != walls.shape or abs(r2 - res) > 1e-9 or abs(g2[0] - org[0]) > 1e-6 or abs(g2[1] - org[1]) > 1e-6:
            raise ValueError("block_with 지도의 격자가 원본과 다릅니다")
        walls |= ~f2
    if cfg.get("thicken_px", 0) > 0:
        walls = ndimage.binary_dilation(walls, structure=np.ones((3, 3), bool), iterations=int(cfg["thicken_px"]))
    walls |= _poly_mask(occ.shape, cfg.get("wall_polys"), res, org)
    if cfg.get("gap_walls"):
        walls |= _gap_walls(occ, res, org, cfg["gap_walls"], float(cfg.get("gap_wall_m", 0.10)))
    F = free & ~walls
    F |= _poly_mask(occ.shape, cfg.get("free_polys"), res, org) & ~walls
    r_open = cfg.get("open_m", 0.15) / res
    if r_open >= 1.0:
        k = _disk(r_open)
        Fo = ndimage.binary_opening(F, structure=k)
        comp = _pick_component(Fo, res, org, cfg.get("seed"))
        lane = ndimage.binary_dilation(comp, structure=_disk(r_open + 1.0)) & F
        lane = _pick_component(lane, res, org, cfg.get("seed") or _centroid_xy(comp, res, org))
    else:
        lane = _pick_component(F, res, org, cfg.get("seed"))
    # 차로 안 작은 막힘 덩어리 = 잔상
    holes = ndimage.binary_fill_holes(lane) & ~lane
    lab, n = ndimage.label(holes)
    if n:
        area = np.bincount(lab.ravel()) * res * res
        small = area < float(cfg.get("speck_m2", 0.06))
        small[0] = False
        lane |= small[lab]
    return lane, walls


def _gap_walls(occ, res, org, segs, width_m, snap_m=0.4):
    """틈 막기: 두 점을 각자 가장 가까운 원본 막힌 칸(snap_m 안)에 붙인 뒤 그 사이에 width_m 두께 선(호스 한 가닥)을 긋는다.
    팀 자료(코스 경계 파일·다른 팀 정리 지도)가 코스 밖이라고 한 통로의 입구에만 쓴다."""
    from skimage.draw import line as draw_line
    _, (ri, rj) = ndimage.distance_transform_edt(~occ, return_indices=True)
    out = np.zeros_like(occ)
    for (x1, y1), (x2, y2) in segs:
        pts = []
        for x, y in ((x1, y1), (x2, y2)):
            i = int(np.clip((y - org[1]) / res, 0, occ.shape[0] - 1)); j = int(np.clip((x - org[0]) / res, 0, occ.shape[1] - 1))
            ti, tj = ri[i, j], rj[i, j]
            if np.hypot(ti - i, tj - j) * res > snap_m:
                raise ValueError(f"gap_walls 점 ({x}, {y})에서 {snap_m} m 안에 막힌 칸이 없습니다")
            pts.append((int(ti), int(tj)))
        rr, cc = draw_line(pts[0][0], pts[0][1], pts[1][0], pts[1][1])
        m = np.zeros_like(occ); m[rr, cc] = True
        k = max(1, int(round(width_m / res)))          # 0.10 m = 2칸 두께
        out |= ndimage.binary_dilation(m, structure=np.ones((k, k), bool)) if k > 1 else m
    return out


def _link_dashes(walls, res, link_m, area_m2, width_m):
    """점선 경계(작은 블록 줄)를 막힌 벽으로: 작은 벽 덩어리마다 가장 가까운 다른 벽 둘(서로 반대쪽, link_m 안)까지 선을 긋는다."""
    from skimage.draw import line as draw_line
    lab, n = ndimage.label(walls, structure=np.ones((3, 3), bool))
    if n == 0:
        return walls
    area = np.bincount(lab.ravel()) * res * res
    out = walls.copy()
    lim = int(np.ceil(link_m / res)) + 2
    for k in range(1, n + 1):
        if area[k] >= area_m2:
            continue
        ii, jj = np.nonzero(lab == k)
        i0, i1 = max(ii.min() - lim, 0), min(ii.max() + lim + 1, walls.shape[0])
        j0, j1 = max(jj.min() - lim, 0), min(jj.max() + lim + 1, walls.shape[1])
        sub = lab[i0:i1, j0:j1]
        other = (sub > 0) & (sub != k)
        if not other.any():
            continue
        d, (ri, rj) = ndimage.distance_transform_edt(~other, return_indices=True)
        me = sub == k
        mi, mj = np.nonzero(me)
        dd = d[mi, mj]
        cy, cx = mi.mean(), mj.mean()
        picks = []
        for _ in range(2):
            order = np.argsort(dd)
            done = False
            for q in order:
                if dd[q] * res > link_m:
                    break
                ti, tj = ri[mi[q], mj[q]], rj[mi[q], mj[q]]
                vec = np.array([ti - cy, tj - cx], float)
                if picks and np.dot(vec, picks[0][2]) > 0:       # 두 번째는 첫 번째와 반대쪽만
                    continue
                if picks and sub[ti, tj] == picks[0][3]:
                    continue
                picks.append((mi[q], mj[q], vec, sub[ti, tj], ti, tj))
                done = True
                break
            if not done:
                break
        for a_i, a_j, _, _, b_i, b_j in picks:
            rr, cc = draw_line(int(a_i), int(a_j), int(b_i), int(b_j))
            m = np.zeros(sub.shape, bool)
            m[rr, cc] = True
            m = ndimage.binary_dilation(m, iterations=max(1, int(round(0.5 * width_m / res))))
            out[i0:i1, j0:j1] |= m
    return out


def _centroid_xy(mask, res, org):
    ii, jj = np.nonzero(mask)
    k = len(ii) // 2
    return (org[0] + (jj[k] + 0.5) * res, org[1] + (ii[k] + 0.5) * res)


def resample(cfg, lane, walls, res, org, margin=2.6):
    """차로를 0.05 m 격자로. (lane_out, origin_out)"""
    ii, jj = np.nonzero(lane)
    x0 = org[0] + jj.min() * res - margin
    x1 = org[0] + (jj.max() + 1) * res + margin
    y0 = org[1] + ii.min() * res - margin
    y1 = org[1] + (ii.max() + 1) * res + margin
    ox = math.floor(x0 / OUT_RES) * OUT_RES
    oy = math.floor(y0 / OUT_RES) * OUT_RES
    W = int(math.ceil((x1 - ox) / OUT_RES))
    H = int(math.ceil((y1 - oy) / OUT_RES))
    sig_m = max(float(cfg.get("sigma_m", 0.05)), 0.5 * OUT_RES if res < OUT_RES else 0.0)
    f = ndimage.gaussian_filter(lane.astype(np.float32), sig_m / res) if sig_m > 0 else lane.astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    X = ox + (xx + 0.5) * OUT_RES
    Y = oy + (yy + 0.5) * OUT_RES
    ci = (Y - org[1]) / res - 0.5
    cj = (X - org[0]) / res - 0.5
    v = ndimage.map_coordinates(f, [ci.ravel(), cj.ravel()], order=1, mode="constant", cval=0.0).reshape(H, W)
    out = v > 0.5
    # 얇은 벽 지키기: 차로 근처(1 m) 원본 벽의 뼈대를 새 칸에 찍고 3x3로 넓힌다
    from skimage.morphology import skeletonize
    near = ndimage.binary_dilation(lane, structure=np.ones((3, 3), bool), iterations=max(1, int(1.0 / res)))
    sk = skeletonize(~lane & near)
    si, sj = np.nonzero(sk)
    sx = org[0] + (sj + 0.5) * res
    sy = org[1] + (si + 0.5) * res
    oi = np.floor((sy - oy) / OUT_RES).astype(int)
    oj = np.floor((sx - ox) / OUT_RES).astype(int)
    ok = (oi >= 0) & (oi < H) & (oj >= 0) & (oj < W)
    prot = np.zeros((H, W), bool)
    prot[oi[ok], oj[ok]] = True
    prot = ndimage.binary_dilation(prot, structure=np.ones((3, 3), bool))
    out &= ~prot
    seed = cfg.get("seed") or _centroid_xy(lane, res, org)
    out = _pick_component(out, OUT_RES, (ox, oy), seed)
    holes = ndimage.binary_fill_holes(out) & ~out
    lab, n = ndimage.label(holes)
    if n:
        area = np.bincount(lab.ravel()) * OUT_RES * OUT_RES
        small = area < float(cfg.get("speck_m2", 0.06))
        small[0] = False
        out |= small[lab]
    return out, (ox, oy)


def holes_report(lane, res):
    holes = ndimage.binary_fill_holes(lane) & ~lane
    lab, n = ndimage.label(holes)
    area = (np.bincount(lab.ravel()) * res * res)[1:] if n else np.zeros(0)
    return lab, sorted([round(float(a), 2) for a in area], reverse=True)


def centerline(lane, org, cfg, res=OUT_RES):
    """가장 큰 구멍(안쪽 섬)을 도는 차로 뼈대 한 바퀴 -> (N, 2) 세계 좌표, 0.10 m 간격."""
    from skimage.measure import find_contours
    from skimage.morphology import skeletonize
    ann = lane & ~_poly_mask(lane.shape, cfg.get("cl_block_polys"), res, org)   # 경로를 하나로 정할 때만 막는 곳
    ann = _pick_component(ann, res, org, None) if cfg.get("cl_block_polys") else ann
    lab, areas = holes_report(ann, res)
    if not areas:
        raise ValueError("차로에 안쪽 섬이 없습니다: 닫힌 고리가 아님")
    # 0.5 m2 미만 구멍(잔상·기둥)은 메운다. 큰 섬이 여럿이면 뼈대의 가장 바깥 고리(모든 섬을 감싸는 길)를 쓴다
    small = np.bincount(lab.ravel()) * res * res < 0.5
    small[0] = False
    ann = ann | small[lab]
    if cfg.get("guide"):
        return _centerline_from_guide(lane, org, cfg, res)
    sk = skeletonize(ann)
    R = ndimage.binary_fill_holes(sk)
    R = ndimage.binary_opening(R, structure=np.ones((3, 3), bool))
    R = _pick_component(R, res, org, None) if R.any() else R
    cs = find_contours(np.pad(R.astype(np.float32), 1), 0.5)
    c = max(cs, key=len)
    xy = np.stack([org[0] + (c[:, 1] - 0.5) * res, org[1] + (c[:, 0] - 0.5) * res], 1)
    xy = _resample_closed(xy, 0.05)
    from scipy.ndimage import gaussian_filter1d
    sig = float(cfg.get("cl_sigma_m", 0.25)) / 0.05
    xy = np.stack([gaussian_filter1d(xy[:, k], sig, mode="wrap") for k in range(2)], 1)
    xy = _resample_closed(xy, 0.10)
    # 벽에서 너무 가까운 점은 거리장 기울기 쪽으로 민다(반폭이 그보다 작으면 가운데에 머문다)
    edt = ndimage.distance_transform_edt(lane) * res
    gy, gx = np.gradient(ndimage.gaussian_filter(edt, 1.0))
    want = float(cfg.get("cl_clear_m", 0.30))
    for it in range(60):
        ci = (xy[:, 1] - org[1]) / res - 0.5
        cj = (xy[:, 0] - org[0]) / res - 0.5
        d = ndimage.map_coordinates(edt, [ci, cj], order=1)
        bad = d < want
        if not bad.any():
            break
        g = np.stack([ndimage.map_coordinates(gx, [ci, cj], order=1), ndimage.map_coordinates(gy, [ci, cj], order=1)], 1)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
        xy[bad] += g[bad] * 0.02
        if it % 5 == 4:
            xy = 0.5 * xy + 0.25 * (np.roll(xy, 1, 0) + np.roll(xy, -1, 0))
    area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    want_dir = cfg.get("direction") or "ccw"
    if (want_dir == "ccw") != (area > 0):
        xy = xy[::-1]
    return xy


def load_guide_xy(p):
    """경로 파일의 x, y(머리줄에 x_m·y_m이 있으면 그 열, 없으면 앞 두 열; ; 또는 , 구분, # 주석)."""
    rows, cx, cy = [], 0, 1
    for line in open(p, errors="ignore"):
        s = line.strip().replace(";", ",").replace("\t", ",")
        if not s:
            continue
        names = [q.strip().lstrip("#").strip() for q in s.split(",")]
        if "x_m" in names and "y_m" in names:
            cx, cy = names.index("x_m"), names.index("y_m")
            continue
        if s.startswith("#"):
            continue
        parts = [q.strip() for q in s.split(",") if q.strip() != ""]
        try:
            rows.append([float(parts[cx]), float(parts[cy])])
        except (ValueError, IndexError):
            continue
    return np.asarray(rows, float)


def _march(lane, org, res, p, n, max_m=4.0, step=0.01):
    """p에서 n 방향으로 차로를 벗어날 때까지 거리 [m]."""
    q = p[None, :] + np.arange(step, max_m, step)[:, None] * n[None, :]
    ii = np.floor((q[:, 1] - org[1]) / res).astype(int)
    jj = np.floor((q[:, 0] - org[0]) / res).astype(int)
    ok = (ii >= 0) & (ii < lane.shape[0]) & (jj >= 0) & (jj < lane.shape[1])
    v = np.zeros(len(q), bool)
    v[ok] = lane[ii[ok], jj[ok]]
    k = int(np.argmin(v)) if not v.all() else len(v)
    return k * step


def _centerline_from_guide(lane, org, cfg, res):
    """팀이 실제로 쓴 경로를 중심선으로. 점 순서 = 주행 방향을 그대로 둔다.
    - 팀의 중심선 파일(`guide_recenter: False`): 차로 밖으로 나간 점만 차로로 들이고 0.3 m로 매끄럽게.
    - 레이스라인·웨이포인트(기본): 그 자리의 차로 가운데로 조금씩(한 번에 0.15 m까지, 8번) 옮긴다. 법선은 벽에서 멈추므로 섬 옆을
      지날 때 경로가 있는 쪽 통로에 머문다. 법선이 양쪽 다 2 m 넘게 열린 넓은 곳은 옮기지 않는다."""
    from scipy.ndimage import gaussian_filter1d
    xy = load_guide_xy(cfg["guide"]) * float(cfg.get("scale", 1.0))
    if len(xy) > 2 and np.linalg.norm(xy[0] - xy[-1]) < 1e-6:
        xy = xy[:-1]
    xy = _resample_closed(xy, 0.10)
    _, (ri, rj) = ndimage.distance_transform_edt(~lane, return_indices=True)

    def snap(xy):
        ii = np.clip(np.floor((xy[:, 1] - org[1]) / res).astype(int), 0, lane.shape[0] - 1)
        jj = np.clip(np.floor((xy[:, 0] - org[0]) / res).astype(int), 0, lane.shape[1] - 1)
        out = ~lane[ii, jj]
        if out.any():
            xy[out, 0] = org[0] + (rj[ii[out], jj[out]] + 0.5) * res
            xy[out, 1] = org[1] + (ri[ii[out], jj[out]] + 0.5) * res
        return xy
    sig = float(cfg.get("cl_sigma_m", 0.3)) / 0.10
    recenter = cfg.get("guide_recenter", True)
    for it in range(8 if recenter else 1):
        xy = snap(xy)
        if recenter:
            t = np.roll(xy, -3, 0) - np.roll(xy, 3, 0)
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
            nrm = np.stack([-t[:, 1], t[:, 0]], 1)
            sh = np.zeros(len(xy))
            for k in range(len(xy)):
                wl = _march(lane, org, res, xy[k], nrm[k], max_m=2.0)
                wr = _march(lane, org, res, xy[k], -nrm[k], max_m=2.0)
                if wl < 1.99 or wr < 1.99:
                    sh[k] = np.clip(0.5 * (wl - wr), -0.15, 0.15)
            xy = xy + nrm * gaussian_filter1d(sh, 3.0, mode="wrap")[:, None]
        xy = np.stack([gaussian_filter1d(xy[:, c], sig, mode="wrap") for c in range(2)], 1)
        xy = _resample_closed(xy, 0.10)
    return snap(xy)


def _resample_closed(xy, step):
    pts = np.vstack([xy, xy[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(16, int(round(s[-1] / step)))
    q = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], 1)


def write_map(out_dir, name, lane, org, band_m):
    os.makedirs(out_dir, exist_ok=True)
    d = ndimage.distance_transform_edt(~lane) * OUT_RES
    img = np.full(lane.shape, 205, np.uint8)
    img[(~lane) & (d <= band_m + 1e-6)] = 0
    img[lane] = 254
    Image.fromarray(np.flipud(img)).save(os.path.join(out_dir, name + ".pgm"))
    with open(os.path.join(out_dir, name + ".yaml"), "w") as f:
        f.write(f"image: {name}.pgm\nresolution: {OUT_RES}\norigin: [{org[0]:.4f}, {org[1]:.4f}, 0.0]\n"
                "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    return img


def write_map_minimal(out_dir, name, lane, occ, org, res, margin=2.6):
    """원본 격자 그대로(0.05 m, 다시 그리거나 흐리지 않음): 차로 254, 원본의 막힌 칸 0(벽 두께·굴곡 그대로), 나머지 205.
    차로가 막힌 칸 없이 모름·잘라 낸 광선과 맞닿는 곳에만 1칸 벽을 둔다(그 칸 수를 돌려줌)."""
    os.makedirs(out_dir, exist_ok=True)
    ii, jj = np.nonzero(lane)
    m = int(np.ceil(margin / res))
    i0, i1 = max(ii.min() - m, 0), min(ii.max() + m + 1, lane.shape[0])
    j0, j1 = max(jj.min() - m, 0), min(jj.max() + m + 1, lane.shape[1])
    L = lane[i0:i1, j0:j1]
    O = occ[i0:i1, j0:j1] & ~L
    rim = ndimage.binary_dilation(L, structure=np.ones((3, 3), bool)) & ~L & ~O
    img = np.full(L.shape, 205, np.uint8)
    img[O] = 0
    img[rim] = 0
    img[L] = 254
    o2 = (org[0] + j0 * res, org[1] + i0 * res)
    Image.fromarray(np.flipud(img)).save(os.path.join(out_dir, name + ".pgm"))
    with open(os.path.join(out_dir, name + ".yaml"), "w") as f:
        f.write(f"image: {name}.pgm\nresolution: {res}\norigin: [{o2[0]:.4f}, {o2[1]:.4f}, 0.0]\n"
                "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    return L, o2, int(rim.sum())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def copy_original(cfg, out_dir, img_path):
    """원본 지도 그대로(바이트 동일). 1 MB 넘는 그림은 gzip으로(풀면 원본과 같은 바이트, sha256 기록)."""
    od = os.path.join(out_dir, "original", cfg["name"])          # 지도마다 따로(AuRoRus 지도는 파일 이름이 모두 map.*)
    os.makedirs(od, exist_ok=True)
    rec = []
    files = [cfg["src"], img_path] + list(cfg.get("extra_originals", [])) + ([cfg["guide"]] if cfg.get("guide") else [])
    for p in dict.fromkeys(files):
        size = os.path.getsize(p)
        base = os.path.basename(p)
        if size > 1_000_000:
            dst = os.path.join(od, base + ".gz")
            with open(p, "rb") as fi, gzip.open(dst, "wb", compresslevel=9) as fo:
                shutil.copyfileobj(fi, fo)
            rec.append({"file": f"original/{cfg['name']}/{base}.gz", "gzip_of": base, "bytes": size, "sha256": sha256(p),
                        "from": p})
        else:
            dst = os.path.join(od, base)
            shutil.copyfile(p, dst)
            rec.append({"file": f"original/{cfg['name']}/{base}", "bytes": size, "sha256": sha256(p), "from": p})
    return rec


def widths(lane, cl, org, res=OUT_RES):
    """중심선 점마다 법선 방향 차로 폭(양쪽 벽까지) [m]."""
    t = np.roll(cl, -3, 0) - np.roll(cl, 3, 0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    out = []
    steps = np.arange(0.0, 4.0, 0.01)
    for p, n in zip(cl, nrm):
        w = 0.0
        for sgn in (1, -1):
            q = p[None, :] + sgn * steps[:, None] * n[None, :]
            ii = np.floor((q[:, 1] - org[1]) / res).astype(int)
            jj = np.floor((q[:, 0] - org[0]) / res).astype(int)
            ok = (ii >= 0) & (ii < lane.shape[0]) & (jj >= 0) & (jj < lane.shape[1])
            v = np.zeros(len(q), bool)
            v[ok] = lane[ii[ok], jj[ok]]
            k = int(np.argmin(v)) if not v.all() else len(v)
            w += steps[k - 1] if k > 0 else 0.0
        out.append(w)
    w = np.asarray(out)
    k = 5
    pad = np.concatenate([w[-k:], w, w[:k]])
    med = np.array([np.median(pad[i:i + 2 * k + 1]) for i in range(len(w))])
    return w, med


def figure(path, cfg, occ, free, res, org, lane_out, org_out, cl, title, wall_out=None):
    """정리 전(원본 칸 분류) | 정리 후(차로·벽·중심선) 같은 축척으로 나란히."""
    s = 20  # px per m
    x0, y0 = org_out
    W, H = lane_out.shape[1] * OUT_RES, lane_out.shape[0] * OUT_RES

    def raster(occ_, free_, r, o):
        wpx, hpx = int(W * s), int(H * s)
        yy, xx = np.mgrid[0:hpx, 0:wpx]
        X = x0 + (xx + 0.5) / s
        Y = y0 + (H - (yy + 0.5) / s)
        ii = np.floor((Y - o[1]) / r).astype(int)
        jj = np.floor((X - o[0]) / r).astype(int)
        ok = (ii >= 0) & (ii < occ_.shape[0]) & (jj >= 0) & (jj < occ_.shape[1])
        im = np.full((hpx, wpx, 3), 170, np.uint8)
        f_ = np.zeros_like(ok); o_ = np.zeros_like(ok)
        f_[ok] = free_[ii[ok], jj[ok]]; o_[ok] = occ_[ii[ok], jj[ok]]
        im[f_] = (255, 255, 255)
        im[o_] = (0, 0, 0)
        return im
    a = raster(occ, free, res, org)
    d = ndimage.distance_transform_edt(~lane_out) * OUT_RES
    band = wall_out if wall_out is not None else (~lane_out) & (d <= float(cfg.get("band_m", 0.10)) + 1e-6)
    b = raster(band, lane_out, OUT_RES, org_out)
    gap = np.full((a.shape[0], 16, 3), 255, np.uint8)
    im = Image.fromarray(np.concatenate([a, gap, b], 1))
    dr = ImageDraw.Draw(im)
    off = a.shape[1] + 16
    pts = [(off + (x - x0) * s, (H - (y - y0)) * s) for x, y in cl]
    dr.line(pts + pts[:1], fill=(220, 40, 40), width=2)
    for k in (0, 5, 10):
        x, y = cl[k]
        dr.ellipse([off + (x - x0) * s - 4, (H - (y - y0)) * s - 4, off + (x - x0) * s + 4, (H - (y - y0)) * s + 4],
                   fill=(40, 90, 220))
    canvas = Image.new("RGB", (im.width, im.height + 40), (255, 255, 255))
    canvas.paste(im, (0, 40))
    ImageDraw.Draw(canvas).text((6, 4), title, fill=(0, 0, 0))
    ImageDraw.Draw(canvas).text((6, 20), "left: original (black occupied, white free, gray unknown) | right: cleaned lane, "
                                "hose band, centerline (red), first points (blue = direction)", fill=(60, 60, 60))
    canvas.save(path)


def run(key, cfg, root, figdir):
    occ, free, unknown, res, org, img_path, meta = load_source(cfg)
    lane, walls = lane_at_source(cfg, occ, free, unknown, res, org)
    out_dir = os.path.join(root, cfg["out_dir"])
    rim = None
    if cfg.get("minimal", True) and abs(res - OUT_RES) < 1e-6:
        # 11-29 PM: 정리는 잔상·광선 제거까지만. 원본 격자와 벽(막힌 칸)을 그대로 두고, 계단은 서버의 +smooth가 없앤다
        lane_out, org_out, rim = write_map_minimal(out_dir, cfg["name"], lane, occ | walls, org, res)
    else:
        lane_out, org_out = resample(cfg, lane, walls, res, org)
        write_map(out_dir, cfg["name"], lane_out, org_out, float(cfg.get("band_m", 0.10)))
    _, areas = holes_report(lane_out, OUT_RES)
    cl = centerline(lane_out, org_out, cfg)
    np.savetxt(os.path.join(out_dir, cfg["name"] + "_centerline.csv"), cl, delimiter=",", fmt="%.4f")
    rec = copy_original(cfg, out_dir, img_path)
    L = float(np.linalg.norm(np.diff(np.vstack([cl, cl[:1]]), axis=0), axis=1).sum())
    w, med = widths(lane_out, cl, org_out)
    ii, jj = np.nonzero(lane_out)
    size = [round((jj.max() - jj.min() + 1) * OUT_RES, 2), round((ii.max() - ii.min() + 1) * OUT_RES, 2)]
    info = {"key": key, "name": cfg["name"], "src_res": res / float(cfg.get("scale", 1.0)), "scale": float(cfg.get("scale", 1.0)),
            "length_m": round(L, 1), "width_min_m": round(float(med.min()), 2), "width_median_m": round(float(np.median(w)), 2),
            "lane_area_m2": round(float(lane_out.sum()) * OUT_RES ** 2, 1), "size_m": size,
            "holes_m2": areas[:8], "n_cl": len(cl), "originals": rec,
            "mode": "minimal (원본 격자·벽 그대로)" if rim is not None else "resampled", "rim_cells_added": rim}
    with open(os.path.join(out_dir, cfg["name"] + "_clean_info.json"), "w") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)
    if figdir:
        os.makedirs(figdir, exist_ok=True)
        wall_out = None
        if rim is not None:
            wall_out = np.flipud(np.array(Image.open(os.path.join(out_dir, cfg["name"] + ".pgm")))) == 0
        figure(os.path.join(figdir, f"{key}.png"), cfg, occ, free, res, org, lane_out, org_out, cl,
               f"{cfg.get('event', key)}  L={L:.1f} m  min width={med.min():.2f} m  size={size[0]}x{size[1]} m  holes={areas[:4]}",
               wall_out=wall_out)
    print(json.dumps({k: v for k, v in info.items() if k != "originals"}, ensure_ascii=False), flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs")
    ap.add_argument("keys", nargs="+")
    ap.add_argument("--root", default="/home/shchon11/F1tenth_E2E/library/course_maps")
    ap.add_argument("--fig", default="")
    a = ap.parse_args()
    maps = runpy.run_path(a.configs)["MAPS"]
    keys = list(maps) if a.keys == ["all"] else a.keys
    for k in keys:
        try:
            run(k, maps[k], a.root, a.fig)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(json.dumps({"key": k, "error": str(exc)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
