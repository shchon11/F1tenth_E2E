"""전후(또는 목업·캡처) 나란히 한 장: 왼쪽·오른쪽 그림을 같은 높이로 줄여 붙이고 위에 이름표.

  python3 side_by_side.py --out a.png --left "전:path.png" --right "후:path.png" [--h 600]
"""
import argparse
import os

from PIL import Image, ImageDraw, ImageFont

FONT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "game", "assets", "fonts", "PretendardVariable.ttf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--left", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--h", type=int, default=600)
    a = ap.parse_args()
    font = ImageFont.truetype(FONT, 26)
    tiles = []
    for spec in (a.left, a.right):
        label, path = spec.split(":", 1)
        im = Image.open(path).convert("RGB")
        w = int(im.width * a.h / im.height)
        tiles.append((label, im.resize((w, a.h))))
    W = sum(t[1].width for t in tiles) + 20
    out = Image.new("RGB", (W, a.h + 48), (14, 15, 17))
    x = 0
    d = ImageDraw.Draw(out)
    for label, im in tiles:
        out.paste(im, (x, 48))
        d.text((x + 12, 10), label, font=font, fill=(244, 244, 241))
        x += im.width + 20
    out.save(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
