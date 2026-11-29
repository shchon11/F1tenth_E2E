"""생성기 합격 표: 실제 13개(real_stats.json)와 생성 시드(gen_stats_<tag>.json)의 분포(최소 / 중앙 / 최대) + 생성이 실제 범위 안에
든 비율, 그리고 두 갤러리를 나란히 놓은 그림(compare_<tag>.png: 왼쪽 생성, 오른쪽 실제, 같은 축척).

  python docs/pm/sim-m4-2026-11-29/tools/gen_table.py t19
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "gen")
KEYS = [("length_m", "길이 m"), ("min_width_m", "최소 폭 m"), ("med_width_m", "중앙 폭 m"), ("width_cv", "폭 변동"),
        ("curv_p95", "곡률 p95 1/m"), ("straight_frac", "직선 비율"), ("sharp_turns", "급커브 수"), ("hairpins", "헤어핀"),
        ("fold_frac", "접힘 비율"), ("islands", "섬 수")]


def main():
    tag = sys.argv[1]
    real = list(json.load(open(os.path.join(OUT, "real_stats.json"))).values())
    gen = json.load(open(os.path.join(OUT, f"gen_stats_{tag}.json")))
    lines = ["| 값 | 실제 13 (최소 / 중앙 / 최대) | 생성 %d (최소 / 중앙 / 최대) | 생성이 실제 범위 안 |" % len(gen), "|---|---|---|---|"]
    fmt = lambda v: f"{v:.2f}" if isinstance(v, float) and abs(v) < 10 else (f"{v:.1f}" if isinstance(v, float) else str(v))
    inside_all = np.ones(len(gen), bool)
    for k, name in KEYS:
        r = np.array([x[k] for x in real], float)
        g = np.array([x[k] for x in gen], float)
        ok = (g >= r.min()) & (g <= r.max())
        if k in ("length_m", "min_width_m", "med_width_m", "curv_p95", "straight_frac", "width_cv"):
            inside_all &= ok
        lines.append(f"| {name} | {fmt(float(r.min()))} / {fmt(float(np.median(r)))} / {fmt(float(r.max()))} | "
                     f"{fmt(float(g.min()))} / {fmt(float(np.median(g)))} / {fmt(float(g.max()))} | {int(ok.sum())}/{len(g)} |")
    lines.append("")
    lines.append(f"길이·폭·곡률·직선 비율·폭 변동 여섯 값이 모두 실제 범위 안: {int(inside_all.sum())}/{len(gen)}")
    lines.append(f"생성 시간(시드 하나): 중앙 {np.median([x['seconds'] for x in gen]):.1f} s, 최대 {max(x['seconds'] for x in gen):.1f} s")
    open(os.path.join(OUT, f"table_{tag}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    from PIL import Image, ImageDraw
    a = Image.open(os.path.join(OUT, f"gallery_gen_{tag}.png"))
    b = Image.open(os.path.join(OUT, "gallery_real_v2.png" if os.path.exists(os.path.join(OUT, "gallery_real_v2.png")) else "gallery_real_plain.png"))
    W = a.width + b.width + 60
    H = max(a.height, b.height) + 60
    im = Image.new("L", (W, H), 255)
    im.paste(a, (0, 50))
    im.paste(b, (a.width + 60, 50))
    d = ImageDraw.Draw(im)
    try:
        from PIL import ImageFont
        f = ImageFont.truetype(os.path.join(HERE, "..", "..", "..", "..", "f1sim", "f1sim", "assets", "fonts", "Pretendard-Medium.otf"), 36)
    except Exception:
        f = None
    d.text((20, 6), f"생성 {len(gen)} (시드 1~{max(x['seed'] for x in gen)})", fill=0, font=f)
    d.text((a.width + 80, 6), "실제 대회 코스 13 (현장 스캔)", fill=0, font=f)
    d.line([(a.width + 30, 0), (a.width + 30, H)], fill=0, width=3)
    im.save(os.path.join(OUT, f"compare_{tag}.png"))


if __name__ == "__main__":
    main()
