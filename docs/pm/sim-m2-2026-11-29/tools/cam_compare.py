"""전후 비교 한 장: 줄마다 한 시점의 연속 캡처에서 같은 간격의 장면 N장 + 줄 머리에 측정값.

  python3 cam_compare.py --out compare.png --row "옛 추격:<burst 폴더>" --row "따라가기:<burst 폴더>" [--start 40 --step 3 --n 6]
"""
import argparse
import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "game", "assets", "fonts", "PretendardVariable.ttf")


def yaw_stats(folder):
    L = json.load(open(os.path.join(folder, "burst.json")))
    d = []
    for a, b in zip(L[:-1], L[1:]):
        if "cam" in a and "cam" in b:
            x = (b["cam"][4] - a["cam"][4] + math.pi) % (2 * math.pi) - math.pi
            d.append(abs(math.degrees(x)))
    return (float(np.mean(d)), float(np.max(d)), float(np.sum(d))) if d else (0.0, 0.0, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--row", action="append", required=True)
    ap.add_argument("--start", type=int, default=40)
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--w", type=int, default=420)
    a = ap.parse_args()
    font = ImageFont.truetype(FONT, 22)
    small = ImageFont.truetype(FONT, 18)
    head_w = 260
    rows = []
    for spec in a.row:
        label, folder = spec.split(":", 1)
        tiles = []
        for k in range(a.n):
            i = a.start + k * a.step
            im = Image.open(os.path.join(folder, f"b_{i:03d}.png")).convert("RGB")
            h = int(im.height * a.w / im.width)
            tiles.append(im.resize((a.w, h)))
        h = tiles[0].height
        row = Image.new("RGB", (head_w + a.w * a.n, h), (14, 15, 17))
        for k, t in enumerate(tiles):
            row.paste(t, (head_w + k * a.w, 0))
        d = ImageDraw.Draw(row)
        m, mx, tot = yaw_stats(folder)
        d.text((16, 16), label, font=font, fill=(244, 244, 241))
        d.text((16, 56), f"카메라 요 변화 / 0.1 s", font=small, fill=(180, 180, 176))
        d.text((16, 82), f"평균 {m:.1f}°  최대 {mx:.1f}°", font=small, fill=(244, 244, 241))
        d.text((16, 112), f"10 s 합계 {tot:.0f}°", font=small, fill=(244, 244, 241))
        rows.append(row)
    W = max(r.width for r in rows)
    out = Image.new("RGB", (W, sum(r.height for r in rows) + 40), (14, 15, 17))
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height
    d = ImageDraw.Draw(out)
    d.text((16, y + 8), f"장면 간격 {a.step * 0.1:.1f} s (연속 캡처 {a.start * 0.1:.1f} s부터)", font=small, fill=(180, 180, 176))
    out.save(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
