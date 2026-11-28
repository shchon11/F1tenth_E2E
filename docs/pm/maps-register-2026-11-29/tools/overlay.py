"""두 지도의 차로(빈칸)를 같은 0.05 m 격자로 옮겨 회전·축척·이동을 찾아 겹친다(축척 판정용, 읽기만).

실행: .venv/bin/python -I overlay.py A.yaml B.yaml out.png [--scales 0.9:1.1:0.01] [--title ...]
A가 기준. B를 축척 s, 회전 θ로 바꿔 A와 차로 IoU가 가장 큰 값을 찾는다(이동은 FFT 상관). 그림: 파랑 A, 주황 B, 보라 겹침.
"""
import argparse
import os
import sys

_US = os.path.expanduser("~/.local/lib/python3.10/site-packages")
if os.path.isdir(_US) and _US not in sys.path:
    _i = next((k for k, p in enumerate(sys.path) if p.endswith("site-packages")), len(sys.path))
    sys.path.insert(_i, _US)

import numpy as np
import yaml
from PIL import Image, ImageDraw
from scipy import ndimage

R = 0.05


def lane_mask(path):
    """빈칸 중 지도 가장자리에 닿지 않는 가장 큰 영역(차로) -> 0.05 m 격자 bool, 해상도."""
    m = yaml.safe_load(open(path))
    img = m["image"]
    p = img if os.path.isabs(img) else os.path.join(os.path.dirname(path), img)
    if not os.path.exists(p):
        for b in (os.path.splitext(p)[0], os.path.splitext(path)[0]):
            for e in (".pgm", ".png", ".tiff"):
                if os.path.exists(b + e):
                    p = b + e
    a = np.flipud(np.array(Image.open(p).convert("L")))
    u8 = a.astype(np.uint8)
    gray = u8 == 205
    v, c = np.unique(u8, return_counts=True)
    for vv, cc in zip(v, c):
        if 120 <= vv <= 235 and cc > 0.2 * u8.size:
            gray |= u8 == vv
    prob = (255.0 - a) / 255.0
    free = (prob < float(m.get("free_thresh", 0.196))) & ~gray
    lab, n = ndimage.label(ndimage.binary_opening(free, iterations=2))
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    sz = np.bincount(lab.ravel()); sz[0] = 0
    sz_all = sz.copy()
    for b in border:
        sz[b] = 0
    # 지도 가장자리까지 꽉 차게 잘린 지도(차로가 가장자리에 닿음)는 가장 큰 영역을 쓴다
    k = int(np.argmax(sz)) if sz.max() > 0.3 * sz_all.max() else int(np.argmax(sz_all))
    lane = lab == k
    res = float(m["resolution"])
    return lane, res


def to_grid(lane, res, s=1.0, ang=0.0):
    """차로를 축척 s(해상도에 곱함)·회전 ang(도)으로 0.05 m 격자에."""
    z = res * s / R
    a = ndimage.zoom(lane.astype(np.float32), z, order=1) > 0.5
    if ang:
        a = ndimage.rotate(a.astype(np.float32), ang, reshape=True, order=1) > 0.5
    ii, jj = np.nonzero(a)
    return a[ii.min():ii.max() + 1, jj.min():jj.max() + 1]


def best_shift(A, B):
    H = A.shape[0] + B.shape[0]; W = A.shape[1] + B.shape[1]
    fa = np.fft.rfft2(A.astype(np.float32), (H, W)); fb = np.fft.rfft2(B[::-1, ::-1].astype(np.float32), (H, W))
    cc = np.fft.irfft2(fa * fb, (H, W))
    k = np.unravel_index(int(np.argmax(cc)), cc.shape)
    dy, dx = k[0] - (B.shape[0] - 1), k[1] - (B.shape[1] - 1)
    inter = cc[k]
    return dy, dx, float(inter)


def place(A, B, dy, dx):
    H = max(A.shape[0], dy + B.shape[0]) - min(0, dy); W = max(A.shape[1], dx + B.shape[1]) - min(0, dx)
    oy, ox = -min(0, dy), -min(0, dx)
    PA = np.zeros((H, W), bool); PB = np.zeros((H, W), bool)
    PA[oy:oy + A.shape[0], ox:ox + A.shape[1]] = A
    PB[oy + dy:oy + dy + B.shape[0], ox + dx:ox + dx + B.shape[1]] = B
    return PA, PB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("out")
    ap.add_argument("--scales", default="0.9:1.1:0.01")
    ap.add_argument("--angles", default="")
    ap.add_argument("--title", default="")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--fill", action="store_true", help="차로 대신 차로의 바깥 윤곽(구멍 메움)을 비교: 같은 홀의 다른 배치끼리")
    x = ap.parse_args()
    la, ra = lane_mask(x.a)
    lb, rb = lane_mask(x.b)
    if x.mirror:
        lb = lb[:, ::-1]
    if x.fill:
        la = ndimage.binary_fill_holes(la); lb = ndimage.binary_fill_holes(lb)
    A = to_grid(la, ra)
    s0, s1, ds = [float(v) for v in x.scales.split(":")]
    sm = 0.5 * (s0 + s1)                 # 거친 각도 탐색은 축척 범위 가운데에서
    best = None
    angs = [float(v) for v in x.angles.split(",")] if x.angles else list(range(0, 360, 3))
    # 거친 탐색(축척 1.0에서 각도) -> 고운 탐색(각도 ±3도 0.5도, 축척 범위)
    for ang in angs:
        B = to_grid(lb, rb, sm, ang)
        dy, dx, inter = best_shift(A, B)
        iou = inter / (A.sum() + B.sum() - inter)
        if best is None or iou > best[0]:
            best = (iou, sm, ang, dy, dx)
    a0 = best[2]
    for ang in np.arange(a0 - 3, a0 + 3.01, 0.5):
        for s in np.arange(s0, s1 + 1e-9, ds):
            B = to_grid(lb, rb, s, ang)
            dy, dx, inter = best_shift(A, B)
            iou = inter / (A.sum() + B.sum() - inter)
            if iou > best[0]:
                best = (iou, s, ang, dy, dx)
    iou, s, ang, dy, dx = best
    B = to_grid(lb, rb, s, ang)
    PA, PB = place(A, B, dy, dx)
    rgb = np.full(PA.shape + (3,), 255, np.uint8)
    rgb[PA & ~PB] = (70, 120, 220); rgb[PB & ~PA] = (240, 150, 50); rgb[PA & PB] = (150, 90, 190)
    im = Image.fromarray(np.flipud(rgb)).resize((PA.shape[1] * 3, PA.shape[0] * 3), Image.NEAREST)
    c = Image.new("RGB", (im.width, im.height + 36), (255, 255, 255)); c.paste(im, (0, 36))
    d = ImageDraw.Draw(c)
    d.text((4, 2), (x.title or "") + f"  IoU {iou:.3f}  B scale x{s:.3f}  rot {ang:.1f} deg", fill=(0, 0, 0))
    d.text((4, 18), f"blue A = {os.path.basename(x.a)} ({la.sum() * ra * ra:.1f} m2), orange B = {os.path.basename(x.b)} "
                    f"({lb.sum() * rb * rb:.1f} m2), purple both", fill=(60, 60, 60))
    c.save(x.out)
    print(f"IoU {iou:.3f} scale {s:.3f} rot {ang:.1f} areaA {la.sum() * ra * ra:.1f} areaB {lb.sum() * rb * rb:.1f}")


if __name__ == "__main__":
    main()
