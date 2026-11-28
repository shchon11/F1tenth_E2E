"""등록된 코스 전부를 같은 축척으로 한 장에(연도 내림차순). 서버가 앱에 보내는 코스 기하(5 cm 차로 마스크·중심선·출발선)를
그대로 그린다. 각 칸: 대회 이름, 길이, 최소 폭, 크기, FTG 완주(ftg/<id>.json이 있으면).

실행(3 GB scope): PYTHONPATH=f1sim .venv/bin/python gallery.py out.png [--ppm 9]
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "f1sim"))
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_R = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def year_of(name):
    m = re.search(r"(19|20)\d\d", name)
    return int(m.group(0)) if m else 0


def tile(v, name, ftg, ppm, font_b, font_r):
    from PIL import Image, ImageDraw
    from scipy import ndimage
    lane = np.asarray(v["lane"]["data"], bool)
    cell = float(v["lane"]["cell"])
    ox, oy = v["lane"]["origin"]
    ii, jj = np.nonzero(lane)
    pad = 6
    i0, i1 = max(ii.min() - pad, 0), min(ii.max() + pad + 1, lane.shape[0])
    j0, j1 = max(jj.min() - pad, 0), min(jj.max() + pad + 1, lane.shape[1])
    sub = lane[i0:i1, j0:j1]
    k = ppm * cell                                     # px per cell
    W, H = int(math.ceil(sub.shape[1] * k)), int(math.ceil(sub.shape[0] * k))
    edge = sub & ~ndimage.binary_erosion(sub)
    rgb = np.full(sub.shape + (3,), (38, 38, 42), np.uint8)
    rgb[sub] = (236, 236, 232)
    rgb[ndimage.binary_dilation(edge)] = (20, 20, 20)
    im = Image.fromarray(np.flipud(rgb)).resize((W, H), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    X0, Y0 = ox + j0 * cell, oy + i0 * cell

    def px(x, y):
        return ((x - X0) * ppm, H - (y - Y0) * ppm)
    cl = np.asarray(v["centerline"], float)
    d.line([px(*p) for p in cl] + [px(*cl[0])], fill=(150, 150, 150), width=1)
    st = v["start"]
    c = np.array([st["x"], st["y"]])
    n = np.array([-math.sin(st["yaw"]), math.cos(st["yaw"])])
    t = np.array([math.cos(st["yaw"]), math.sin(st["yaw"])])
    d.line([px(*(c + n * st["wl"])), px(*(c - n * st["wr"]))], fill=(220, 30, 30), width=3)
    tip = c + t * 1.6
    d.line([px(*c), px(*tip)], fill=(220, 30, 30), width=3)
    for sgn in (1, -1):
        b = tip - t * 0.5 + sgn * n * 0.35
        d.line([px(*tip), px(*b)], fill=(220, 30, 30), width=3)
    s = v["stats"]
    lines = [name, f"{s['length_m']:.1f} m · 최소 폭 {s['min_width_m']:.2f} m · {s['size_m'][0]:.1f}×{s['size_m'][1]:.1f} m"]
    if ftg:
        lines.append(f"FTG 실차 방식 {ftg['n_laps']}바퀴 · 접촉 {ftg['contacts']}(세게 {ftg['contacts_hard']})")
    return im, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--ppm", type=float, default=9.0, help="px per m (모든 칸 같은 축척)")
    ap.add_argument("--cols", type=int, default=5)
    a = ap.parse_args()
    from PIL import Image, ImageDraw, ImageFont
    from f1sim.server.library import Library
    from f1sim.server.courses import Courses
    lib = Library()
    cs = Courses(lib)
    fb = ImageFont.truetype(FONT, 22)
    fr = ImageFont.truetype(FONT_R, 16)
    items = []
    courses = sorted(lib.courses, key=lambda c: (-year_of(c["name"]), c["name"]))
    for c in courses:
        v = cs.view(c)
        fj = os.path.join(HERE, "..", "ftg", f"{c['id']}.json")
        ftg = json.load(open(fj)) if os.path.isfile(fj) else None
        im, lines = tile(v, c["name"], ftg, a.ppm, fb, fr)
        items.append((im, lines))
        cs.release()
    cols = a.cols
    cw = max(im.width for im, _ in items) + 30
    rows = [items[i:i + cols] for i in range(0, len(items), cols)]
    text_h = 86
    heights = [max(im.height for im, _ in r) + text_h + 20 for r in rows]
    W = cw * cols + 20
    H = sum(heights) + 90
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    d.text((20, 16), f"등록된 대회 코스 {len(items)}개 (연도 내림차순, 같은 축척: 10 m 막대)  ·  빨간 선 = 출발선, 화살표 = 주행 방향", font=fb,
           fill=(0, 0, 0))
    bar = 10 * a.ppm
    d.line([(W - 40 - bar, 40), (W - 40, 40)], fill=(220, 30, 30), width=6)
    d.text((W - 40 - bar, 48), "10 m", font=fr, fill=(0, 0, 0))
    y = 80
    for r, h in zip(rows, heights):
        x = 20
        for im, lines in r:
            ty = y
            d.text((x, ty), lines[0], font=fb, fill=(0, 0, 0))
            for k, ln in enumerate(lines[1:]):
                d.text((x, ty + 30 + 22 * k), ln, font=fr, fill=(60, 60, 60))
            canvas.paste(im, (x, y + text_h))
            x += cw
        y += h
    canvas.save(a.out)
    print(a.out, canvas.size, len(items))


if __name__ == "__main__":
    main()
