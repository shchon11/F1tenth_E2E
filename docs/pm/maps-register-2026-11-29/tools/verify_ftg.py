"""코스 하나를 새 시뮬 서버 코드(QualiSession)로: 기하가 만들어지는지, Follow-the-Gap이 실차 방식(exec real, 기본 물리)으로
상자 없이 몇 바퀴를 완주하는지 잰다. 달린 선을 지도 위에 그려 남긴다(눈으로 확인).

실행(3 GB 상한 scope 안에서, 한 번에 하나): PYTHONPATH=f1sim .venv/bin/python verify_ftg.py <course id> [--laps 3.6]
결과: ../ftg/<course>.json, ../ftg/<course>.png
"""
import argparse
import json
import math
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "f1sim"))
OUT = os.path.join(HERE, "..", "ftg")


def draw(path, track, res, q, title):
    from PIL import Image, ImageDraw
    occ = np.asarray(track.occupancy, bool)
    f = max(1, int(round(0.05 / float(track.resolution))))
    H, W = occ.shape[0] // f, occ.shape[1] // f
    lane = occ[:H * f, :W * f].reshape(H, f, W, f).mean((1, 3)) < 0.5
    s = 2  # px per 5 cm cell
    img = np.where(lane, 255, 60).astype(np.uint8)
    im = Image.fromarray(np.flipud(img)).convert("RGB").resize((W * s, H * s), Image.NEAREST)
    d = ImageDraw.Draw(im)
    ox, oy = track.origin
    cell = 0.05

    def px(x, y):
        return ((x - ox) / cell * s, (H - (y - oy) / cell) * s)
    cl = np.asarray(track.centerline)
    d.line([px(*p) for p in cl] + [px(*cl[0])], fill=(200, 200, 200), width=1)
    xy = res["track_xy"]
    cols = [(120, 120, 120), (220, 40, 40), (40, 150, 40), (40, 80, 220), (200, 130, 0), (150, 0, 180), (0, 160, 160)]
    pts = list(zip(xy["x"], xy["y"], xy["lap"]))
    for a, b in zip(pts[:-1], pts[1:]):
        d.line([px(a[0], a[1]), px(b[0], b[1])], fill=cols[min(a[2], len(cols) - 1)], width=2)
    for g in q.gates:
        c, n = g.c, g.n
        d.line([px(*(c + n * g.wl)), px(*(c - n * g.wr))], fill=(0, 0, 0), width=3)
    for c in res.get("contacts", []):
        x, y = px(c.get("x", 0), c.get("y", 0))
        d.ellipse([x - 4, y - 4, x + 4, y + 4], outline=(255, 0, 255), width=2)
    from PIL import ImageFont
    try:
        font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 15)
    except OSError:
        font = None
    canvas = Image.new("RGB", (max(im.width, 900), im.height + 30), (255, 255, 255))
    canvas.paste(im, (0, 30))
    ImageDraw.Draw(canvas).text((4, 6), title, fill=(0, 0, 0), font=font)
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("course")
    ap.add_argument("--laps", type=float, default=3.6, help="세션 길이 = 이 바퀴 수 x 길이 / 2.0 m/s + 15 s")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--opts", default="", help="진단용: FTG 설정 일부를 바꿔서(JSON), 예 '{\"max_speed\": 3.0}'. 결과 이름에 --tag")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.opts:
        from f1sim.learn import baseline_settings as BS
        _orig = BS.lookup
        extra = json.loads(a.opts)

        def lookup(*args, **kw):
            f = _orig(*args, **kw) or {"options": {}}
            f = dict(f)
            f["options"] = dict(f.get("options") or {}, **extra)
            return f
        BS.lookup = lookup
    os.makedirs(OUT, exist_ok=True)
    from f1sim.server.library import Library
    from f1sim.server.quali import QualiSession
    from f1sim.server import quali as Q
    lib = Library()
    course = lib.get("course", a.course)
    L = float((course.get("measured") or {}).get("length_m") or 60.0)
    dur = a.duration or float(np.clip(a.laps * L / 2.0 + 15.0, 60.0, 480.0))
    t0 = time.time()
    stages = []
    q = QualiSession(lib, {"course": a.course, "driver": "ftg", "exec": "real", "duration_s": dur,
                           "boxes": {"source": "none", "count": 0}}, device=a.device,
                     stage=lambda s, n: stages.append((round(time.time() - t0, 1), s)))
    build_s = time.time() - t0
    tm = q.track_message()
    t1 = time.time()
    n_ev = 0
    while not q.done:
        n_ev += len(q.step())
    run_s = time.time() - t1
    res = q.result()
    laps = res.get("laps", [])
    facts = q.engine.facts()
    out = {"course": a.course, "name": course["name"], "track": course["track"], "duration_s": dur,
           "build_s": round(build_s, 1), "run_wall_s": round(run_s, 1), "rt_factor": round(dur / max(run_s, 1e-6), 2),
           "walls": facts["walls"], "resolution_m": facts["resolution_m"], "device": facts["device"],
           "n_hoses": len(tm["hoses"]), "n_walls_poly": len(tm["walls_poly"]), "length_m": round(float(q.L), 1),
           "n_laps": res["n_laps"], "lap_times": [round(r["time"], 2) for r in laps],
           "laps_clean": res["n_clean"], "contacts": res["contacts_counted"], "contacts_hard": res["contacts_hard"],
           "best_lap": res["score"]["best_lap"], "timing_started": q.scorer.t_lap0 is not None,
           "sector_s": [round(float(s), 1) for s in q.sector_s], "start": tm["start"],
           "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
           "stages": stages, "physics_check_same": q.check.get("same"), "physics_checked": q.check.get("checked")}
    v = np.asarray(q.log["v"], float)
    out["v_mean"] = round(float(v.mean()), 2) if len(v) else None
    xy = res["track_xy"]
    # 끝 위치에서 계시 시작 후 달린 거리(완주 못 했을 때 어디서 막혔는지)
    out["end_xy"] = [xy["x"][-1], xy["y"][-1]] if xy["x"] else None
    title = (f"{course['name']}  FTG real  laps {res['n_laps']}  times {out['lap_times']}  contacts {out['contacts']} "
             f"(hard {out['contacts_hard']})  v_mean {out['v_mean']}  L {out['length_m']} m")
    out["ftg_opts_override"] = json.loads(a.opts) if a.opts else {}
    tag = f"_{a.tag}" if a.tag else ""
    if a.opts:
        title = f"[FTG {a.opts}] " + title
    draw(os.path.join(OUT, f"{a.course}{tag}.png"), q.engine.track, res, q, title)
    with open(os.path.join(OUT, f"{a.course}{tag}.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: out[k] for k in ("course", "n_laps", "lap_times", "contacts", "contacts_hard", "build_s",
                                          "run_wall_s", "rt_factor", "max_rss_mb", "v_mean")}, ensure_ascii=False), flush=True)
    q.close()


if __name__ == "__main__":
    main()
