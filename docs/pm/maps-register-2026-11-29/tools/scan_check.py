"""원본 지도가 현장 스캔(SLAM)인지 도면·그림인지 가르는 수치(읽기만).

  - 회색 단계 수·중간값 비율: SLAM 도구는 확률 격자를 저장해 0/205/254 밖의 중간 회색이 섞이는 경우가 많다. 그림·변환은 2~3값.
  - 모름(회색) 비율: SLAM은 센서가 못 본 곳이 모름으로 남는다. 도면·그림은 모름이 없거나(흑백) 바깥을 한 값으로 칠한다.
  - 광선 면적: 큰 빈칸 덩어리(차로) 밖으로 흩어진 빈칸(창·틈으로 새어 나간 레이저 자국). 그림에는 없다.
  - 벽 거칠기: 차로 경계 윤곽과 그것을 0.25 m로 매끄럽게 한 곡선의 차이(RMS, cm). 자로 그은 선·도면 곡선은 격자 계단 수준(~1 cm),
    스캔은 벽 떨림·호스 굴곡으로 더 크다.
  - 칸막이 두께 변이: 양쪽이 차로인 얇은 벽의 두께(뼈대에서 잰 값)의 변동계수. 그린 선은 거의 일정하다.
실행: .venv/bin/python -I scan_check.py <yaml ...>  (표 한 줄씩) [--zoom out.png]
"""
import argparse
import os
import sys

_US = os.path.expanduser("~/.local/lib/python3.10/site-packages")
if os.path.isdir(_US) and _US not in sys.path:
    sys.path.insert(next((k for k, p in enumerate(sys.path) if p.endswith("site-packages")), len(sys.path)), _US)

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage


def load(path):
    m = yaml.safe_load(open(path))
    img = m["image"]
    p = img if os.path.isabs(img) else os.path.join(os.path.dirname(path), img)
    if not os.path.exists(p):
        for b in (os.path.splitext(p)[0], os.path.splitext(path)[0]):
            for e in (".pgm", ".png", ".tiff"):
                if os.path.exists(b + e):
                    p = b + e
    a = np.flipud(np.array(Image.open(p).convert("L")))
    return a, float(m["resolution"]), m


def classify(a, m):
    u8 = a.astype(np.uint8)
    gray = u8 == 205
    v, c = np.unique(u8, return_counts=True)
    for vv, cc in zip(v, c):
        if 120 <= vv <= 235 and cc > 0.2 * u8.size:
            gray |= u8 == vv
    prob = (255.0 - a) / 255.0
    occ = (prob > float(m.get("occupied_thresh", 0.65))) & ~gray
    free = (prob < float(m.get("free_thresh", 0.196))) & ~gray
    return occ, free, gray


def metrics(path):
    from skimage.measure import find_contours
    from skimage.morphology import skeletonize
    from scipy.ndimage import gaussian_filter1d
    a, res, m = load(path)
    occ, free, gray = classify(a, m)
    u8 = a.astype(np.uint8)
    v, c = np.unique(u8, return_counts=True)
    top = set(v[np.argsort(c)[::-1][:3]].tolist())
    mid = float(c[[x not in top for x in v]].sum()) / u8.size
    # 차로 = 가장자리에 닿지 않는 가장 큰 빈칸 덩어리(없으면 가장 큰 것)
    lab, n = ndimage.label(free)
    sz = np.bincount(lab.ravel()); sz[0] = 0
    allsz = sz.copy()
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    for b in border:
        sz[b] = 0
    k = int(np.argmax(sz)) if sz.max() > 0.3 * allsz.max() else int(np.argmax(allsz))
    lane = lab == k
    hull = ndimage.binary_fill_holes(lane)
    near = ndimage.binary_dilation(hull, iterations=int(3.0 / res))
    rays = free & ~hull & near
    # 벽 거칠기
    devs = []
    for cnt in find_contours(np.pad(lane.astype(np.float32), 1), 0.5):
        if len(cnt) < 200:
            continue
        xy = cnt * res
        sig = 0.25 / res
        sm = np.stack([gaussian_filter1d(xy[:, i], sig, mode="wrap") for i in range(2)], 1)
        devs.append(np.linalg.norm(xy - sm, axis=1))
    rough = float(np.sqrt(np.mean(np.concatenate(devs) ** 2))) * 100 if devs else float("nan")
    # 칸막이 두께: 양쪽 3칸 안에 차로가 있는 막힌 칸의 뼈대에서 2×거리
    sep = occ & ndimage.binary_dilation(lane, iterations=3)
    d = ndimage.distance_transform_edt(occ) * res
    sk = skeletonize(sep) & sep
    th = 2 * d[sk]
    th = th[(th > 0) & (th < 0.6)]
    th_cv = float(np.std(th) / np.mean(th)) if len(th) > 50 else float("nan")
    H, W = a.shape
    return dict(file=os.path.basename(path), res=res, canvas=f"{W * res:.1f}x{H * res:.1f}", levels=int(len(v)),
                mid_frac=round(mid, 4), unknown=round(float(gray.mean()), 3), rays_m2=round(float(rays.sum()) * res * res, 2),
                rough_cm=round(rough, 2), wall_th_med_cm=round(float(np.median(th)) * 100, 1) if len(th) else None,
                wall_th_cv=round(th_cv, 2))


def zoom(path, out, size_m=7.0, k=4):
    """차로 경계가 가장 많은 7 m 칸을 4배로(눈으로 벽 질감 보기)."""
    a, res, m = load(path)
    occ, free, gray = classify(a, m)
    n = int(size_m / res)
    edge = free & ndimage.binary_dilation(occ)
    s = ndimage.uniform_filter(edge.astype(np.float32), n)
    i, j = np.unravel_index(int(np.argmax(s)), s.shape)
    raw = np.flipud(a)                       # 위가 0행인 원래 그림
    H, W = raw.shape
    r = H - 1 - i
    r0 = int(np.clip(r - n // 2, 0, max(H - n, 0)))
    j0 = int(np.clip(j - n // 2, 0, max(W - n, 0)))
    crop = raw[r0:r0 + n, j0:j0 + n]
    Image.fromarray(crop.astype(np.uint8)).resize((crop.shape[1] * k, crop.shape[0] * k), Image.NEAREST).save(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("yamls", nargs="+")
    ap.add_argument("--zoomdir", default="")
    x = ap.parse_args()
    import json
    for y in x.yamls:
        r = metrics(y)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        if x.zoomdir:
            os.makedirs(x.zoomdir, exist_ok=True)
            zoom(y, os.path.join(x.zoomdir, os.path.splitext(os.path.basename(os.path.dirname(y)))[0] + "__"
                                 + os.path.splitext(os.path.basename(y))[0] + ".png"))
