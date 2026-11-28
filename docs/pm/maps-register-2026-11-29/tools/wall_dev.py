"""정리본(시뮬이 실제로 쓰는 +smooth 1.25 cm 판)의 차로 경계가 원본 스캔의 벽에서 얼마나 떨어졌는지(cm).

정리본 차로 경계의 점마다 원본 빈칸 경계(차로 근처)까지 가장 가까운 거리 -> 중앙값·95 %·최대, 10 cm 넘게 옮겨진 경계 길이 비율.
겹친 그림: 원본 빈칸(회색), 원본 벽(검정), 정리본 경계(빨강).
실행(3 GB scope): PYTHONPATH=f1sim .venv/bin/python wall_dev.py <원본 yaml> <정리본 yaml> <이름> [--png out.png] [--jsonl out]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "f1sim"))


def contour_pts(mask, res, origin):
    from skimage.measure import find_contours
    pts = []
    for c in find_contours(np.pad(mask.astype(np.float32), 1), 0.5):
        if len(c) < 10:
            continue
        pts.append(np.stack([origin[0] + (c[:, 1] - 1 + 0.5) * res, origin[1] + (c[:, 0] - 1 + 0.5) * res], 1))
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orig"); ap.add_argument("clean"); ap.add_argument("name")
    ap.add_argument("--png", default=""); ap.add_argument("--jsonl", default="")
    a = ap.parse_args()
    import runpy
    from scipy import ndimage
    from scipy.spatial import cKDTree
    SC = runpy.run_path(os.path.join(HERE, "scan_check.py"))
    from f1sim.track import Track
    raw, r0, m0 = SC["load"](a.orig)
    occ_o, free_o, gray_o = SC["classify"](raw, m0)
    o0 = [float(v) for v in (m0.get("origin") or [0, 0])[:2]]
    t = Track.from_ros_map(a.clean, despeckle_m2=0.0).with_smooth_walls()
    res = float(t.resolution)
    lane = ~np.asarray(t.occupancy, bool)
    lab, _ = ndimage.label(lane)
    cl = np.asarray(t.centerline, float)
    ci = np.clip(((cl[:, 1] - t.origin[1]) / res).astype(int), 0, lane.shape[0] - 1)
    cj = np.clip(((cl[:, 0] - t.origin[0]) / res).astype(int), 0, lane.shape[1] - 1)
    ids = np.unique(lab[ci, cj]); ids = ids[ids > 0]
    lane = np.isin(lab, ids)
    Bn = contour_pts(lane, res, t.origin)
    # 원본 빈칸 경계 중 정리본 차로 근처(0.6 m 안)의 것
    Bo_all = contour_pts(free_o, r0, o0)
    tree_n = cKDTree(Bn)
    dn, _ = tree_n.query(Bo_all, distance_upper_bound=0.6)
    Bo = Bo_all[np.isfinite(dn)]
    d, _ = cKDTree(Bo).query(Bn)
    seg = 1.0
    rec = {"name": a.name, "clean": os.path.relpath(a.clean, REPO), "n": int(len(Bn)),
           "median_cm": round(float(np.median(d)) * 100, 2), "p95_cm": round(float(np.percentile(d, 95)) * 100, 2),
           "max_cm": round(float(d.max()) * 100, 1), "over10cm_frac": round(float((d > 0.10).mean()), 4)}
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    if a.jsonl:
        with open(a.jsonl, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if a.png:
        from PIL import Image, ImageDraw
        k = 30  # px/m
        x0, y0 = Bn.min(0) - 0.8
        x1, y1 = Bn.max(0) + 0.8
        W, H = int((x1 - x0) * k), int((y1 - y0) * k)
        yy, xx = np.mgrid[0:H, 0:W]
        X = x0 + (xx + 0.5) / k; Y = y1 - (yy + 0.5) / k
        ii = np.floor((Y - o0[1]) / r0).astype(int); jj = np.floor((X - o0[0]) / r0).astype(int)
        ok = (ii >= 0) & (ii < raw.shape[0]) & (jj >= 0) & (jj < raw.shape[1])
        img = np.full((H, W, 3), 200, np.uint8)
        f_ = np.zeros((H, W), bool); o_ = np.zeros((H, W), bool)
        f_[ok] = free_o[ii[ok], jj[ok]]; o_[ok] = occ_o[ii[ok], jj[ok]]
        img[f_] = (255, 255, 255); img[o_] = (0, 0, 0)
        im = Image.fromarray(img); dr = ImageDraw.Draw(im)
        px = ((Bn[:, 0] - x0) * k).astype(int); py = ((y1 - Bn[:, 1]) * k).astype(int)
        far = d > 0.10
        for X_, Y_, fr in zip(px[::2], py[::2], far[::2]):
            dr.point((X_, Y_), fill=(0, 140, 255) if fr else (230, 30, 30))
        canvas = Image.new("RGB", (max(W, 700), H + 26), (255, 255, 255)); canvas.paste(im, (0, 26))
        ImageDraw.Draw(canvas).text((4, 6), f"{a.name}: cleaned (+smooth) lane edge vs original scan walls  median {rec['median_cm']} cm, "
                                            f"p95 {rec['p95_cm']} cm, max {rec['max_cm']} cm (red <=10 cm, blue >10 cm)", fill=(0, 0, 0))
        canvas.save(a.png)


if __name__ == "__main__":
    main()
