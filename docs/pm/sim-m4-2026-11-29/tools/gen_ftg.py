"""생성기 합격 기준 (iv): 생성 코스에서 기준 드라이버(Follow-the-Gap, 실차 방식, 상자 없음)가 완주하는지. 갤러리와 같은 시드·값.
코스는 임시 사용자 폴더에 저장(저장소 library/는 건드리지 않음). CPU 한 프로세스.

  python docs/pm/sim-m4-2026-11-29/tools/gen_ftg.py --tag t19 --seeds 1,2,3 --seconds 40
"""
import argparse
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "f1sim"))
OUT = os.path.join(os.path.dirname(HERE), "gen")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", default="")
    ap.add_argument("--seconds", type=float, default=40.0)
    a = ap.parse_args()
    from f1sim.server import library as LIB
    root = tempfile.mkdtemp(prefix="genftg-")
    LIB.USER_ROOT = root
    from f1sim.server import course_gen as CG, course_store as CS, quali as Q
    from f1sim.server.courses import Courses
    Q.RESULTS = os.path.join(root, "results")
    stats = {x["seed"]: x for x in json.load(open(os.path.join(OUT, f"gen_stats_{a.tag}.json")))}
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else sorted(stats)
    rows = []
    for seed in seeds:
        p = stats[seed]["params"]
        g = CG.generate(p, seed)
        lib = LIB.Library()
        saved = CS.save_hoses(lib, g["doc"], f"생성 {seed}", hint=g["centerline"], how="generated")
        lib = LIB.Library()
        cs = Courses(lib)
        q = Q.QualiSession(lib, {"course": saved["id"], "driver": "ftg", "duration_s": a.seconds, "remove_at_s": None,
                                 "exec": "real", "boxes": {"source": "none"}}, device="cpu", courses=cs)
        laps = contacts = hard = 0
        t0 = time.time()
        while not q.done:
            for ev in q.step():
                if ev["type"] == "lap":
                    laps += 1
                elif ev["type"] == "contact":
                    contacts += 1
                    hard += int(bool(ev.get("hard")))
        res = q.result()
        q.close()
        row = {"seed": seed, "length_m": saved["check"]["length_m"], "laps": laps, "contacts": contacts, "hard": hard,
               "best_lap_s": res.get("score", {}).get("best_lap"), "radius_m": saved["check"]["radius_m"],
               "wall_s": round(time.time() - t0, 1)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        json.dump(rows, open(os.path.join(OUT, f"ftg_{a.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
