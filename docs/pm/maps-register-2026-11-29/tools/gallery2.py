"""거르기 뒤 갤러리 두 장(같은 축척 20 px/m = 0.05 m 한 칸이 1 px, 원본 해상도 그대로).

 (a) gallery_raw.png   : 코스마다 원본 지도 그림을 손대지 않고(회색값 그대로) 차로 둘레만 잘라 나란히.
 (b) gallery_clean.png : 시뮬이 실제로 쓰는 판(코스 track + 서버의 +smooth, 1.25 cm)을 같은 창으로: 차로 흰색, 호스·벽(덕트 칸) 검정,
                         그 밖의 막힌 칸 회색, 중심선 회색 선, 출발선 빨강·화살표 = 주행 방향.
실행(3 GB scope): PYTHONPATH=f1sim .venv/bin/python gallery2.py <out_dir>
"""
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "f1sim"))
FONT_B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_R = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
PPM = 20.0
MARGIN = 1.2
ORIG_OF = {  # 기존 코스: 원본 = 로더가 읽는 파일 그대로
    "real:korea26_scan": os.path.join(REPO, "library/course_maps/ifac2026_scan/korea26_scan.yaml"),
    "real:korea_2025_iccas": os.path.join(REPO, "library/course_maps/iccas2025/real.yaml"),
    "real:icra2022": os.path.join(REPO, "library/course_maps/icra2022/icra_2.yaml"),
}


def year_of(n):
    m = re.search(r"(19|20)\d\d", n)
    return int(m.group(0)) if m else 0


def raw_tile(yaml_path, win):
    import yaml
    from PIL import Image
    m = yaml.safe_load(open(yaml_path))
    img = m["image"]
    p = img if os.path.isabs(img) else os.path.join(os.path.dirname(yaml_path), img)
    if not os.path.exists(p):
        for b in (os.path.splitext(p)[0], os.path.splitext(yaml_path)[0]):
            for e in (".pgm", ".png"):
                if os.path.exists(b + e):
                    p = b + e
    a = np.array(Image.open(p).convert("L"))
    res = float(m["resolution"]); ox, oy = [float(v) for v in m["origin"][:2]]
    H = a.shape[0]
    x0, y0, x1, y1 = win
    W_, H_ = int(round((x1 - x0) * PPM)), int(round((y1 - y0) * PPM))
    yy, xx = np.mgrid[0:H_, 0:W_]
    X = x0 + (xx + 0.5) / PPM; Y = y1 - (yy + 0.5) / PPM
    jj = np.floor((X - ox) / res).astype(int); ii = H - 1 - np.floor((Y - oy) / res).astype(int)
    ok = (ii >= 0) & (ii < H) & (jj >= 0) & (jj < a.shape[1])
    out = np.full((H_, W_), 235, np.uint8)
    out[ok] = a[ii[ok], jj[ok]]
    return Image.fromarray(out).convert("RGB")


def clean_tile(track, view, win):
    from PIL import Image, ImageDraw
    occ = np.asarray(track.occupancy, bool); duct = np.asarray(track.duct, bool)
    res = float(track.resolution); ox, oy = track.origin
    x0, y0, x1, y1 = win
    W_, H_ = int(round((x1 - x0) * PPM)), int(round((y1 - y0) * PPM))
    yy, xx = np.mgrid[0:H_, 0:W_]
    X = x0 + (xx + 0.5) / PPM; Y = y1 - (yy + 0.5) / PPM
    ii = np.floor((Y - oy) / res).astype(int); jj = np.floor((X - ox) / res).astype(int)
    ok = (ii >= 0) & (ii < occ.shape[0]) & (jj >= 0) & (jj < occ.shape[1])
    img = np.full((H_, W_, 3), 150, np.uint8)
    o = np.ones((H_, W_), bool); d = np.zeros((H_, W_), bool)
    o[ok] = occ[ii[ok], jj[ok]]; d[ok] = duct[ii[ok], jj[ok]]
    img[~o] = (250, 250, 248)
    img[d] = (15, 15, 15)
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)

    def px(x, y):
        return ((x - x0) * PPM, (y1 - y) * PPM)
    cl = np.asarray(track.centerline, float)
    dr.line([px(*p) for p in cl] + [px(*cl[0])], fill=(120, 120, 120), width=1)
    st = view["start"]
    c = np.array([st["x"], st["y"]]); n = np.array([-math.sin(st["yaw"]), math.cos(st["yaw"])])
    t = np.array([math.cos(st["yaw"]), math.sin(st["yaw"])])
    dr.line([px(*(c + n * st["wl"])), px(*(c - n * st["wr"]))], fill=(220, 30, 30), width=3)
    tip = c + t * 1.4
    dr.line([px(*c), px(*tip)], fill=(220, 30, 30), width=3)
    for sg in (1, -1):
        dr.line([px(*tip), px(*(tip - t * 0.45 + sg * n * 0.3))], fill=(220, 30, 30), width=3)
    return im


def sheet(items, title, out):
    from PIL import Image, ImageDraw, ImageFont
    fb = ImageFont.truetype(FONT_B, 22); fr = ImageFont.truetype(FONT_R, 15)
    cols = 4
    cw = max(im.width for im, _ in items) + 24
    rows = [items[i:i + cols] for i in range(0, len(items), cols)]
    th = 62
    hs = [max(im.height for im, _ in r) + th + 18 for r in rows]
    W = cw * cols + 20; H = sum(hs) + 80
    canvas = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(canvas)
    d.text((20, 14), title, font=fb, fill=(0, 0, 0))
    d.line([(W - 40 - 10 * PPM, 30), (W - 40, 30)], fill=(220, 30, 30), width=6)
    d.text((W - 40 - 10 * PPM, 40), "10 m", font=fr, fill=(0, 0, 0))
    y = 70
    for r, h in zip(rows, hs):
        x = 20
        for im, lines in r:
            d.text((x, y), lines[0], font=fb, fill=(0, 0, 0))
            d.text((x, y + 30), lines[1], font=fr, fill=(70, 70, 70))
            canvas.paste(im, (x, y + th))
            x += cw
        y += h
    canvas.save(out)
    print(out, canvas.size)


def main():
    out_dir = sys.argv[1]
    from f1sim import maps
    from f1sim.server.library import Library
    from f1sim.server.courses import Courses
    lib = Library(); cs = Courses(lib)
    raws, cleans = [], []
    courses = sorted(lib.courses, key=lambda c: (-year_of(c["name"]), c["name"]))
    for c in courses:
        base = c["track"].split("+")[0]
        mid = base.split(":", 1)[1]
        if base in ORIG_OF:
            orig = ORIG_OF[base]; src_note = os.path.relpath(orig, REPO)
        else:
            info = json.load(open(os.path.join(os.path.dirname(maps.REAL[mid][0]), mid + "_clean_info.json")))
            orig = info["originals"][0]["from"]
            src_note = orig.replace("/data/tenth/map_candidates/", "").replace("/data/tenth/map_paths/", "")
        tr = cs.track(c)
        v = cs.view(c)
        b = v["bounds"]
        win = (b[0] - MARGIN, b[1] - MARGIN, b[2] + MARGIN, b[3] + MARGIN)
        s = v["stats"]
        raws.append((raw_tile(orig, win), [c["name"], f"원본 그대로: {src_note[-70:]}"]))
        cleans.append((clean_tile(tr, v, win), [c["name"], f"{s['length_m']:.1f} m · 최소 폭 {s['min_width_m']:.2f} m · "
                                                          f"{s['size_m'][0]:.1f}×{s['size_m'][1]:.1f} m"]))
        cs.release()
    sheet(raws, f"(a) 남긴 대회 코스 {len(raws)}개의 원본 지도 그대로(정리 전, 회색값 그대로) · 같은 축척 20 px/m(한 칸 0.05 m = 1 px)",
          os.path.join(out_dir, "gallery_raw.png"))
    sheet(cleans, f"(b) 같은 코스의 정리본: 시뮬이 쓰는 판(+smooth 1.25 cm) · 검정 = 벽·호스(원본 두께), 회색 = 막힌 바깥, "
                  f"빨강 = 출발선과 주행 방향", os.path.join(out_dir, "gallery_clean.png"))


if __name__ == "__main__":
    main()
