"""연속 캡처(burst 폴더)에서 바퀴 둘레를 잘라 한 장으로: 칸마다 프레임 번호, 시뮬 시각, 바퀴 각(뒤), 바퀴 둘레 속도(뒤).
python3 -I wheel_sheet.py <burst 폴더> <출력 png> [x0 y0 x1 y1] [프레임 수]"""
import json, os, sys
from PIL import Image, ImageDraw, ImageFont
d, out = sys.argv[1], sys.argv[2]
box = tuple(int(v) for v in sys.argv[3:7]) if len(sys.argv) >= 7 else (120, 240, 700, 410)
n = int(sys.argv[7]) if len(sys.argv) >= 8 else 12
log = json.load(open(os.path.join(d, "burst.json")))
files = sorted(f for f in os.listdir(d) if f.endswith(".png"))[:n]
tiles = []
for i, f in enumerate(files):
    im = Image.open(os.path.join(d, f)).convert("RGB").crop(box)
    w = log[i].get("wheel", {}) if i < len(log) else {}
    dr = ImageDraw.Draw(im)
    txt = f"#{i} t={log[i].get('sim_t', 0):.3f} spin_r={w.get('spin_r', 0):.2f} wr={w.get('wr', 0):.2f} steer={w.get('steer', 0):.3f}"
    dr.rectangle([0, 0, im.width, 18], fill=(0, 0, 0))
    dr.text((4, 3), txt, fill=(255, 255, 255))
    tiles.append(im)
cols = 3
rows = (len(tiles) + cols - 1) // cols
W, H = tiles[0].size
sheet = Image.new("RGB", (cols * W + (cols - 1) * 4, rows * H + (rows - 1) * 4), (40, 40, 40))
for i, t in enumerate(tiles):
    sheet.paste(t, ((i % cols) * (W + 4), (i // cols) * (H + 4)))
sheet.save(out)
print(out, sheet.size)
