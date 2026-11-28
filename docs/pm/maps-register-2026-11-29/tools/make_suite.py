"""대회 형식 시험의 새 묶음 정의(f1sim/f1sim/compbench/suites/realmaps.json)를 쓴다. 실행하지 않는다.

학습 지도(IFAC 2026 = k26scan, exam3 배치) + '처음 보는 지도' = 이번에 등록한 대회 지도 전부와 기존 대회 지도(ICCAS 2025, ICRA 2022).
상자: 코스 자료의 판정(layouts.random 있음 = 최소 폭 1.2 m 이상 + 중앙 폭 1.6 m 이상)대로 상자 있음/없음.
은행은 아직 없다: bank_sha256 null -> compbench가 은행을 만들고 고정하기 전에는 돌지 않는다(suite.check_bank). 만드는 명령은 build.
"""
import copy
import json
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
DEV = os.path.join(REPO, "f1sim", "f1sim", "compbench", "suites", "dev.json")
OUT = os.path.join(REPO, "f1sim", "f1sim", "compbench", "suites", "realmaps.json")
COURSES = os.path.join(REPO, "library", "courses")
SEED = 20261129


def main():
    dev = json.load(open(DEV))
    s = {k: copy.deepcopy(v) for k, v in dev.items() if k not in ("maps",)}
    s["name"] = "realmaps"
    s["version"] = "1.0.0"
    s["purpose"] = (
        "competition-map suite (2026-11-29, docs/pm/maps-register-2026-11-29): the training venue (IFAC 2026, k26scan with the "
        "exam3 layouts, as in dev) plus every competition track now in the catalogue as the unseen floors -- replacing dev's "
        "lab12x16 / lab16x07, which were pre-competition test floors, not competition tracks. Boxed where the lane allows it "
        "(min width >= 1.2 m and median width >= 1.6 m, the course file's rule), box-free otherwise. All floors with smoothed "
        "walls ('+smooth'); the registered maps carry their own centre line (the loop the race ran) and race direction. "
        "NOT RUNNABLE YET: every new bank is still to be built and frozen (bank_sha256 null, 'build' gives the commands); "
        "compbench refuses an unfrozen bank.")
    s["seed"] = SEED
    s["noise_seeds"] = [SEED + 1, SEED + 2]
    maps = [copy.deepcopy(next(m for m in dev["maps"] if m["id"] == "k26scan"))]
    maps[0]["role"] = "TRAINING venue (IFAC 2026, bag-scan map): " + maps[0]["role"]
    rows = []
    for fn in sorted(os.listdir(COURSES)):
        if not fn.endswith(".course.yaml"):
            continue
        c = yaml.safe_load(open(os.path.join(COURSES, fn)))
        if c["id"] == "kr26-hall":
            continue
        rows.append(c)
    rows.sort(key=lambda c: (c.get("order", 99), c["id"]))
    for c in rows:
        track = c["track"]
        legacy = track.split(":", 1)[1]
        base = legacy.replace("+duct", "")
        tname = track + "+smooth"
        boxed = bool((c.get("layouts") or {}).get("random"))
        meas = c.get("measured") or {}
        mid = c["id"].replace("-", "_")
        if boxed:
            bank = f"banks/realmaps_{base}"
            build = (f"python -m f1sim.compbench.layouts refline '{tname}' /data/compbench/banks/realmaps_{base}_refline.npz && "
                     f"python -m f1sim.compbench.layouts bounded {s['world']} /data/compbench/banks/realmaps_{base}_refline.npz "
                     f"/data/compbench/banks/realmaps_{base} 64 {SEED} '{tname}' && "
                     f"python -m f1sim.compbench.layouts sha /data/compbench/banks/realmaps_{base}  # -> bank_sha256")
        else:
            bank = f"banks/empty_{base}"
            build = (f"python -m f1sim.compbench.layouts empty '{tname}' /data/compbench/banks/empty_{base} && "
                     f"python -m f1sim.compbench.layouts sha /data/compbench/banks/empty_{base}  # -> bank_sha256")
        width = (f"lap {meas.get('length_m', '?')} m, min width {meas.get('min_width_m', '?')} m, median width "
                 f"{meas.get('median_width_m', '?')} m") if meas else "lap / width: see the course file"
        maps.append({
            "id": mid, "track": tname, "bank": bank, "bank_sha256": None, "sessions": 64, "boxes": boxed,
            "role": (f"UNSEEN competition floor: {c['name']} (course {c['id']}, {c.get('map_files', track)}); {width}; "
                     + ("64 layouts x 3 boxes on the course centre line, judged passable (min-time line, 0.10 m clearance), "
                        "one session each" if boxed else
                        "NO BOXES: the lane is narrower than the box rule (min 1.2 m, median 1.6 m)")),
            "build": build,
        })
    s["maps"] = maps
    s["map_rule"] = ("unseen floors = every competition course in library/courses except the training venue; boxed iff the "
                     "course file opens random layouts (min width >= 1.2 m and median >= 1.6 m)")
    with open(OUT, "w") as f:
        json.dump(s, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(OUT, len(maps), "maps;", sum(1 for m in maps[1:] if m["boxes"]), "boxed,", sum(1 for m in maps[1:] if not m["boxes"]),
          "box-free")


if __name__ == "__main__":
    main()
