"""FTG가 생성 코스에서 어디서 막히는지 그림으로: 코스(차로 흰색, 호스 검정) 위에 주행 궤적(파랑)과 접촉 자리(빨강).

  python docs/pm/sim-m4-2026-11-29/tools/gen_ftg_scene.py --tag r3 --seeds 4,5,6 --seconds 30
출력: gen/ftg_scene_<tag>_<seed>.png
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "f1sim"))
OUT = os.path.join(os.path.dirname(HERE), "gen")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--seconds", type=float, default=30.0)
    a = ap.parse_args()
    from f1sim.server import library as LIB
    root = tempfile.mkdtemp(prefix="genftgscene-")
    LIB.USER_ROOT = root
    from f1sim.server import course_gen as CG, course_store as CS, quali as Q, hoses as HS
    from f1sim.server.courses import Courses
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Q.RESULTS = os.path.join(root, "results")
    stats = {x["seed"]: x for x in json.load(open(os.path.join(OUT, f"gen_stats_{a.tag}.json")))}
    for seed in [int(s) for s in a.seeds.split(",")]:
        g = CG.generate(stats[seed]["params"], seed)
        lib = LIB.Library()
        saved = CS.save_hoses(lib, g["doc"], f"생성 {seed}", hint=g["centerline"], how="generated")
        lib = LIB.Library()
        q = Q.QualiSession(lib, {"course": saved["id"], "driver": "ftg", "duration_s": a.seconds, "remove_at_s": None,
                                 "exec": "real", "boxes": {"source": "none"}}, device="cpu", courses=Courses(lib))
        xy, hits = [], []
        while not q.done:
            for ev in q.step():
                if ev["type"] == "contact":
                    hits.append((q.engine.last["x"], q.engine.last["y"], bool(ev.get("hard"))))
            xy.append((q.engine.last["x"], q.engine.last["y"]))
        q.close()
        b = HS.build(g["doc"], hint=g["centerline"])
        lane = b["lane"]
        ox, oy = b["origin"]
        ext = [ox, ox + lane.shape[1] * b["res"], oy, oy + lane.shape[0] * b["res"]]
        img = np.where(lane, 0.97, 0.6)
        img[b["hose_mask"]] = 0.0
        fig, ax = plt.subplots(figsize=(10, 10 * lane.shape[0] / max(lane.shape[1], 1) + 0.5))
        ax.imshow(img, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1)
        P = np.asarray(xy)
        ax.plot(P[:, 0], P[:, 1], "-", color="#1f5fbf", lw=1.0)
        cl = g["centerline"]
        ax.plot(cl[:, 0], cl[:, 1], ":", color="#888888", lw=0.8)
        for x, y, hard in hits:
            ax.plot(x, y, "o", color="#d62728" if hard else "#ff9f40", ms=6)
        ax.plot(P[0, 0], P[0, 1], "s", color="#2ca02c", ms=7)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        path = os.path.join(OUT, f"ftg_scene_{a.tag}_{seed}.png")
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(seed, path, "contacts", len(hits), flush=True)


if __name__ == "__main__":
    main()
