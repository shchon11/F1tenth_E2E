"""library/course_maps/<대회>/source.yaml 쓰기: 출처(저장소·경로·커밋·라이선스), 근거 등급, 축척 판정, 정리 방법, 주행 방향.
수색 때의 기록(후보 폴더의 source.yaml)은 그대로 `search_record`에 넣는다.

실행: .venv/bin/python -I write_sources.py   (configs.py, directions.json, ../overlay/overlays.txt를 읽음)
"""
import json
import os
import runpy
import sys

_US = os.path.expanduser("~/.local/lib/python3.10/site-packages")
if os.path.isdir(_US) and _US not in sys.path:
    sys.path.insert(next((k for k, p in enumerate(sys.path) if p.endswith("site-packages")), len(sys.path)), _US)
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/home/shchon11/F1tenth_E2E/library/course_maps"
CFG = runpy.run_path(os.path.join(HERE, "configs.py"))["MAPS"]
PROV = runpy.run_path(os.path.join(HERE, "provenance.py"))["PROV"]
DIRS = json.load(open(os.path.join(HERE, "directions.json"))) if os.path.isfile(os.path.join(HERE, "directions.json")) else {}


def search_record(src_yaml):
    p = os.path.join(os.path.dirname(src_yaml), "source.yaml")
    try:
        return yaml.safe_load(open(p))
    except Exception:
        return {"error": f"{p} 읽기 실패"}


def main():
    by_folder = {}
    for key, cfg in CFG.items():
        by_folder.setdefault(cfg["out_dir"], []).append(key)
    for folder, keys in by_folder.items():
        doc = {"written": "2026-11-29", "tool": "docs/pm/maps-register-2026-11-29/tools (clean_map.py, configs.py)",
               "maps": []}
        for key in keys:
            cfg = CFG[key]
            pv = PROV[cfg["name"]]
            info_p = os.path.join(ROOT, folder, cfg["name"] + "_clean_info.json")
            info = json.load(open(info_p)) if os.path.isfile(info_p) else {}
            d = DIRS.get(cfg["name"]) or {}
            entry = {
                "id": cfg["name"], "event": pv["event"], "course_name": pv["course_name"], "grade": pv["grade"],
                "grade_reason": pv["grade_reason"],
                "source": pv["source"],
                "files": {"original": info.get("originals", []),
                          "cleaned": [cfg["name"] + ".yaml", cfg["name"] + ".pgm", cfg["name"] + "_centerline.csv",
                                      cfg["name"] + "_clean_info.json"]},
                "scale": pv["scale"],
                "cleaning": {k: v for k, v in cfg.items() if k not in ("event", "src", "out_dir", "name", "extra_originals")},
                "cleaning_note": pv.get("cleaning_note", ""),
                "direction": {"value": d.get("direction", "unknown"), "evidence": d.get("note", "원 저장소 경로 파일 없음")},
                "measured_cleaned": {k: info.get(k) for k in ("length_m", "width_min_m", "width_median_m", "lane_area_m2",
                                                               "size_m", "holes_m2")},
                "search_record": search_record(cfg["src"]),
            }
            if pv.get("notes"):
                entry["notes"] = pv["notes"]
            doc["maps"].append(entry)
        with open(os.path.join(ROOT, folder, "source.yaml"), "w", encoding="utf-8") as f:
            f.write("# 대회 지도 출처·판정 기록(2026-11-29). 원본은 original/에 그대로(1 MB 넘는 그림은 gzip, sha256은 원본 기준).\n")
            yaml.safe_dump(doc, f, allow_unicode=True, sort_keys=False, width=140)
        print(folder, keys)


if __name__ == "__main__":
    main()
