"""생성기 갤러리(시드 24개) + 실제 코스 갤러리(13개)를 같은 그림 방식·같은 축척으로 그리고, 나란히 놓은 그림과 분포 비교 표를 만든다.

  python docs/pm/sim-m4-2026-11-29/tools/gen_gallery.py [--seeds 24] [--params '{"width_m":16,...}'] [--tag v1]

그림 방식은 지도 등록 갤러리(`maps-register-2026-11-29/gallery_clean.png`)와 같다: 흰 = 달리는 바닥, 검정 = 호스·벽, 회색 = 막힌 바깥.
이름·숫자 없이 모양만(눈으로 구별되는지 보는 그림이라 실제 코스에도 이름을 붙이지 않은 판을 따로 만든다).
출력: docs/pm/sim-m4-2026-11-29/gen/
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "f1sim"))
OUT = os.path.join(os.path.dirname(HERE), "gen")


def img_of(lane, occ=None):
    """흰 = 달리는 바닥, 검정 = 그 둘레 0.10 m 띠(호스), 회색 = 나머지. 실제·생성 둘 다 차로 모양만으로 그린다(스캔 벽의 두께·잡음이
    아니라 코스 모양을 견주려고)."""
    from scipy import ndimage
    d = ndimage.distance_transform_edt(~lane) * 0.05
    out = np.full(lane.shape, 0.58)
    out[(~lane) & (d <= 0.10)] = 0.0
    out[lane] = 0.97
    return out


def trim(a, pad=8):
    m = a != 0.58
    ii, jj = np.nonzero(m)
    return a[max(0, ii.min() - pad): ii.max() + pad, max(0, jj.min() - pad): jj.max() + pad]


def gallery(tiles, path, cols=6, scale_px_per_m=14.0, title=None):
    """tiles: [(이름 or None, 그림)] -> 같은 축척으로 격자에 놓음."""
    from PIL import Image, ImageDraw
    px = scale_px_per_m * 0.05
    ims = []
    for name, a in tiles:
        a = np.flipud(trim(a))
        im = Image.fromarray((a * 255).astype(np.uint8))
        im = im.resize((max(1, int(im.width * px)), max(1, int(im.height * px))), Image.LANCZOS)
        ims.append((name, im))
    cw = max(im.width for _, im in ims) + 24
    ch = max(im.height for _, im in ims) + 24
    rows = (len(ims) + cols - 1) // cols
    top = 50 if title else 10
    sheet = Image.new("L", (cols * cw + 20, rows * ch + top + 10), 255)
    dr = ImageDraw.Draw(sheet)
    if title:
        dr.text((14, 14), title, fill=0)
    for k, (name, im) in enumerate(ims):
        r, c = divmod(k, cols)
        x = 10 + c * cw + (cw - im.width) // 2
        y = top + r * ch + (ch - im.height) // 2
        sheet.paste(im, (x, y))
    sheet.save(path)
    return path


def real_tiles():
    z = np.load(os.path.join(OUT, "real_lanes.npz"))
    ids = sorted({k.split("__")[0] for k in z.files})
    out = []
    for cid in ids:
        out.append((cid, img_of(z[f"{cid}__lane"], z[f"{cid}__occ"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--params", default="")
    ap.add_argument("--vary", action="store_true", help="시드마다 바닥 크기·길이·폭·헤어핀을 실제 코스 범위에서 뽑음")
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    from f1sim.server import course_gen as CG, hoses as HS, course_metrics as CM
    os.makedirs(OUT, exist_ok=True)
    base = json.loads(a.params) if a.params else {}
    rows, tiles = [], []
    t_all = time.time()
    for seed in range(1, a.seeds + 1):
        p = dict(base)
        if a.vary:
            r = np.random.default_rng(1000 + seed)
            W = float(r.choice([8, 10, 12, 14, 16, 18, 20, 22, 24]))
            Hh = float(np.clip(W * r.uniform(0.35, 1.0), 6, 20))
            if r.random() < 0.5:
                W, Hh = Hh, W
            wmin = float(r.uniform(1.1, 1.8))
            p.update(width_m=W, height_m=Hh, w_min=wmin, w_max=wmin + float(r.uniform(0.4, 1.0)),
                     hairpins=int(r.integers(1, 8)), length_m=float(np.clip(2.2 * (W + Hh) * r.uniform(0.9, 1.5), 30, 100)))
        t0 = time.time()
        try:
            g = CG.generate(p, seed)
        except Exception as exc:
            print("seed", seed, "실패", exc, flush=True)
            continue
        dt = time.time() - t0
        b = HS.build(g["doc"], hint=g["centerline"])
        st = CM.measure(b["lane"], b["origin"], b["res"], b["centerline"])
        st.update(seed=seed, seconds=round(dt, 2), tries=g["tries"], params=g["params"])
        rows.append(st)
        tiles.append((None, img_of(b["lane"], ~b["lane"])))
        print(seed, json.dumps({k: st[k] for k in CM.KEYS + ["seconds", "tries"]}, ensure_ascii=False), flush=True)
    json.dump(rows, open(os.path.join(OUT, f"gen_stats_{a.tag}.json"), "w"), ensure_ascii=False, indent=1)
    gallery(tiles, os.path.join(OUT, f"gallery_gen_{a.tag}.png"))
    rt = real_tiles()
    gallery([(None, t) for _, t in rt], os.path.join(OUT, "gallery_real_plain.png"))
    # 섞은 판(눈 시험): 실제 13 + 생성 13을 무작위 순서로, 답은 따로
    rng = np.random.default_rng(7)
    mix = [("real:" + n, t) for n, t in rt] + [(f"gen:{rows[k]['seed']}", tiles[k][1]) for k in range(min(13, len(tiles)))]
    order = rng.permutation(len(mix))
    gallery([(None, mix[k][1]) for k in order], os.path.join(OUT, f"blind_mix_{a.tag}.png"), cols=7)
    json.dump([mix[k][0] for k in order], open(os.path.join(OUT, f"blind_mix_{a.tag}_answer.json"), "w"), indent=0)
    print("끝", round(time.time() - t_all, 1), "s")


if __name__ == "__main__":
    main()
