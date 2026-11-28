"""REPORT.md의 코스 표(마크다운)를 만든다: 코스 자료(library/courses) + 출처 판정(provenance.py) + FTG 결과(../ftg/*.json)."""
import json
import os
import re
import runpy

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
PROV = runpy.run_path(os.path.join(HERE, "provenance.py"))["PROV"]
FTG = os.path.join(HERE, "..", "ftg")
EXIST = {"kr26-hall": ("IFAC 2026", "A", "1.00 (실측, 팀 판 8개 1.00~1.015)", "우리 bag 스캔(korea26_scan)", "ccw(bag 주행)"),
         "kr25-iccas": ("ICCAS 2025", "A", "1.00 (DCAM1 IoU 0.978 x0.99, AndrewSNU 0.985)", "KORA_K3 real", "as_mapped"),
         "icra2022": ("ICRA 2022", "A", "1.00 (ladavis4 IoU 0.939 x1.00)", "zzjun725 icra_2", "as_mapped")}


def year_of(n):
    m = re.search(r"(19|20)\d\d", n)
    return int(m.group(0)) if m else 0


def main():
    rows = []
    for fn in sorted(os.listdir(os.path.join(REPO, "library", "courses"))):
        c = yaml.safe_load(open(os.path.join(REPO, "library", "courses", fn)))
        mid = c["track"].split(":", 1)[1].split("+")[0]
        f = os.path.join(FTG, c["id"] + ".json")
        ftg = json.load(open(f)) if os.path.isfile(f) else None
        meas = c.get("measured") or {}
        if c["id"] in EXIST:
            name, grade, scale, src, direction = EXIST[c["id"]]
            boxes = "있음" if (c.get("layouts") or {}).get("random") or (c.get("layouts") or {}).get("saved") else "없음"
        else:
            pv = PROV[mid]
            name, grade, scale = c["name"], pv["grade"], pv["scale"]["verdict"]
            s = pv["source"]
            src = s.get("repo", "").split(" ")[0] + " `" + s.get("path", "").split(" ")[0] + "`"
            direction = c.get("direction", "?")
            boxes = "있음" if (c.get("layouts") or {}).get("random") else "없음"
        L = meas.get("length_m", ftg["length_m"] if ftg else "")
        mw = meas.get("min_width_m", "")
        med = meas.get("median_width_m", "")
        size = meas.get("size_m")
        size_s = f"{size[0]}×{size[1]}" if size else ""
        if ftg:
            ok = "완주" if ftg["n_laps"] >= 3 else "못 함"
            f_s = f"{ok} {ftg['n_laps']}바퀴, 접촉 {ftg['contacts']}(세게 {ftg['contacts_hard']})"
        else:
            f_s = "-"
        rows.append((year_of(name), name, c["id"], size_s, L, mw, med, boxes, grade, scale, src, direction, f_s))
    rows.sort(key=lambda r: (-r[0], r[1]))
    print("| 대회(코스 이름) | 코스 id | 크기 m | 길이 m | 최소 폭 m | 중앙 폭 m | 상자 | 근거 | 축척 판정 | 출처(정본) | 방향 | FTG 실차 방식 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(str(x) for x in r[1:]) + " |")


if __name__ == "__main__":
    main()
