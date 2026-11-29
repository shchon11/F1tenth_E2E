"""생성기 2차 판정 자료: 실제 코스 13개와 크기·길이를 맞춘 생성 코스를 만들고(실제 코스 k번의 바닥·길이·폭·헤어핀을 조금
흔들어 같은 조건으로), 같은 그림 방식·같은 축척 막대로 그린 섞은 판(실제 13 + 생성 13, 순서 셋)을 만든다. 답은 판 밖에 따로.

  python docs/pm/sim-m4-2026-11-29/tools/gen_blind.py --tag r1 [--n 24] [--answers <폴더>]

출력: docs/pm/sim-m4-2026-11-29/gen/
  gallery_gen_<tag>.png       생성 n개(같은 축척)
  blind_<tag>_<k>.png         섞은 판 k = 1, 2, 3 (번호 1~26, 5 m 막대)
  gen_stats_<tag>.json        생성 코스마다 잰 값(+ 바닥·길이 조건, 틀)
  docs_<tag>/<seed>.json      생성 호스 문서(주행 시험용)
답: --answers 폴더(기본: 판정하는 에이전트가 못 보게 저장소 밖)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "f1sim"))
sys.path.insert(0, HERE)
OUT = os.path.join(os.path.dirname(HERE), "gen")
FONT = os.path.join(REPO, "f1sim", "f1sim", "assets", "fonts", "Pretendard-Medium.otf")
PX_PER_M = 14.0


def tidy(lane):
    """실제·생성 똑같이: 0.02 m² 미만의 잔점(막힌 점·빈 점)을 지우고 둘레를 6 cm로 고름(스캔의 칸 거칠기를 지우려고).
    생성 지도는 이미 매끈해 거의 그대로다."""
    from scipy import ndimage
    a = ndimage.gaussian_filter(lane.astype(np.float32), 1.2) > 0.5
    for val in (True, False):
        m = a == val
        lab, n = ndimage.label(m)
        if n:
            sz = np.bincount(lab.ravel())
            small = (sz * 0.0025 < 0.02)
            small[0] = False
            a[small[lab]] = not val
    return a


SCAN_WALL = 0.15


def scan_look(lane):
    """생성 지도만: 호스를 스캔 지도의 벽 두께로(차로를 0.15 m 깎음). 실제 지도의 가는 벽은 스캔이 부풀려 0.4 m 안팎
    (중앙값 0.41 m, 13개 섬의 골격에서 잰 두께)인데 생성 호스는 0.10 m라, 그대로 그리면 두께만으로 갈린다."""
    from scipy import ndimage
    return ndimage.binary_erosion(lane, iterations=int(round(SCAN_WALL / 0.05)))


def img_of(lane):
    from scipy import ndimage
    d = ndimage.distance_transform_edt(~lane) * 0.05
    out = np.full(lane.shape, 0.58)
    out[(~lane) & (d <= 0.10)] = 0.0
    out[lane] = 0.97
    return out


def sheet(tiles, path, cols=7, numbered=True):
    """tiles: [그림] -> 같은 축척(14 px/m)으로 격자에, 번호와 5 m 막대."""
    from PIL import Image, ImageDraw, ImageFont
    from gen_gallery import canon, trim
    px = PX_PER_M * 0.05
    ims = []
    for a in tiles:
        a = np.flipud(trim(canon(np.pad(a, 10, constant_values=0.58))))
        im = Image.fromarray((a * 255).astype(np.uint8))
        im = im.resize((max(1, int(im.width * px)), max(1, int(im.height * px))), Image.LANCZOS)
        ims.append(im)
    cw = max(im.width for im in ims) + 30
    ch = max(im.height for im in ims) + 40
    rows = (len(ims) + cols - 1) // cols
    top = 60
    S = Image.new("L", (cols * cw + 20, rows * ch + top + 10), 255)
    dr = ImageDraw.Draw(S)
    try:
        f = ImageFont.truetype(FONT, 22)
        fs = ImageFont.truetype(FONT, 18)
    except Exception:
        f = fs = ImageFont.load_default()
    bar = int(5 * PX_PER_M)
    dr.rectangle([20, 24, 20 + bar, 30], fill=0)
    dr.text((28 + bar, 14), "5 m", fill=0, font=fs)
    for k, im in enumerate(ims):
        r, c = divmod(k, cols)
        x = 10 + c * cw + (cw - im.width) // 2
        y = top + r * ch + 28 + (ch - 28 - im.height) // 2
        S.paste(im, (x, y))
        if numbered:
            dr.text((10 + c * cw + 6, top + r * ch + 2), str(k + 1), fill=0, font=f)
    S.save(path)
    return path


def real_set():
    z = np.load(os.path.join(OUT, "real_lanes.npz"))
    stats = json.load(open(os.path.join(OUT, "real_stats.json")))
    ids = sorted({k.split("__")[0] for k in z.files})
    return [(cid, z[f"{cid}__lane"].astype(bool), stats[cid]) for cid in ids]


def params_like(rs, k, rng):
    """실제 코스 rs의 조건을 조금 흔든 생성 조건(같은 크기·길이 분포)."""
    W, H = rs["size_m"]
    j = lambda v, a=0.1: float(v * rng.uniform(1 - a, 1 + a))
    wmin = float(np.clip(j(rs["min_width_m"], 0.12), 1.0, 1.8))
    wmax = float(np.clip(wmin + rng.uniform(0.5, 1.0), wmin + 0.3, 3.2))
    return {"width_m": round(j(W) + 0.6, 1), "height_m": round(j(H) + 0.6, 1), "length_m": round(j(rs["length_m"])),
            "w_min": round(wmin, 2), "w_max": round(wmax, 2), "hairpins": int(rs["hairpins"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--answers", default=os.environ.get("TENTH_BLIND_ANSWERS", "/data/tenth/blind_answers"))
    ap.add_argument("--seed0", type=int, default=1)
    a = ap.parse_args()
    from f1sim.server import course_gen as CG, hoses as HS, course_metrics as CM
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(a.answers, exist_ok=True)
    docs_dir = os.path.join(OUT, f"docs_{a.tag}")
    os.makedirs(docs_dir, exist_ok=True)
    real = real_set()
    rows, tiles = [], []
    t_all = time.time()
    seed = a.seed0
    k = 0
    while len(rows) < a.n and seed < a.seed0 + 4 * a.n:
        rid, _, rs = real[k % len(real)]
        rng = np.random.default_rng(5000 + seed)
        p = params_like(rs, k, rng)
        t0 = time.time()
        try:
            g = CG.generate(p, seed)
        except Exception as exc:
            print("seed", seed, "실패", exc, flush=True)
            seed += 1
            continue
        b = HS.build(g["doc"], hint=g["centerline"])
        lane, org, res = CM.lane_to_res(b["lane"], b["origin"], b["res"])
        st = CM.measure(b["lane"], b["origin"], b["res"], b["centerline"])
        st.update(seed=seed, like=rid, seconds=round(time.time() - t0, 2), tries=g["tries"], params=g["params"],
                  kind=g.get("kind"))
        rows.append(st)
        tiles.append(img_of(tidy(scan_look(lane))))
        json.dump({"doc": g["doc"], "seed": seed, "params": g["params"]}, open(os.path.join(docs_dir, f"{seed}.json"), "w"))
        print(seed, rid, g.get("kind"), json.dumps({kk: st[kk] for kk in CM.KEYS + ["seconds", "tries"]},
                                                   ensure_ascii=False), flush=True)
        seed += 1
        k += 1
    json.dump(rows, open(os.path.join(OUT, f"gen_stats_{a.tag}.json"), "w"), ensure_ascii=False, indent=1)
    sheet(tiles, os.path.join(OUT, f"gallery_gen_{a.tag}.png"), cols=6, numbered=False)
    rt = [img_of(tidy(l)) for _, l, _ in real]
    sheet(rt, os.path.join(OUT, "gallery_real_v2.png"), cols=6, numbered=False)
    # 섞은 판 셋: 실제 13 + 생성 13(실제 k번과 같은 조건의 첫 13개)
    mix = [("real:" + rid, t) for (rid, _, _), t in zip(real, rt)] + \
          [(f"gen:{rows[i]['seed']}", tiles[i]) for i in range(min(13, len(tiles)))]
    for rep in (1, 2, 3):
        order = np.random.default_rng(100 * rep + len(a.tag)).permutation(len(mix))
        sheet([mix[i][1] for i in order], os.path.join(OUT, f"blind_{a.tag}_{rep}.png"), cols=7)
        json.dump([mix[i][0] for i in order], open(os.path.join(a.answers, f"blind_{a.tag}_{rep}.json"), "w"), indent=0)
    print("끝", round(time.time() - t_all, 1), "s")


if __name__ == "__main__":
    main()
