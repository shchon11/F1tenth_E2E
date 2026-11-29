"""코스 지도는 저장소(또는 설치본)의 library에서 먼저 찾는다(새로 받은 저장소에서도 달리게, 4차 정리 '새 저장소').

- 지도 등록부(`f1sim.map_registry`, 기본 ~/.f1sim/maps): library/course_maps 안에 등록부 꼴로 둔 지도(폴더 안에 map.json과
  <id>.yaml, 예: ifac2026_scan/korea26_scan.yaml = IFAC 2026)를 먼저, 그다음 사용자 등록부의 나머지. `<DATA>/cache/maps/<id>`에
  링크를 모아 이 서버 프로세스의 F1SIM_MAPS로 준다(사용자 폴더는 건드리지 않음).
- 하위 모듈(external/)에서 읽던 대회 지도 둘(ICRA 2022, ICCAS 2025): library/course_maps의 같은 파일 사본(출처·라이선스는 그
  폴더의 source.yaml)을 `maps.REAL`의 경로로. 이름(real:icra2022 ...)과 주행선·중심선 캐시 열쇠는 그대로다.
같은 바이트의 사본이라 이 PC의 결과는 바뀌지 않는다. 서버 main이 다른 무엇보다 먼저 부른다.
"""
from __future__ import annotations

import glob
import os
import sys
from typing import Dict

from .library import DATA_ROOT, LIBRARY

COURSE_MAPS = os.path.join(LIBRARY, "course_maps")
#: maps.REAL 이름 -> library/course_maps 안의 사본(하위 모듈 external/의 원래 자리 대신)
SUBMODULE_COPIES = {"icra2022": "icra2022/icra_2.yaml", "korea_2025_iccas": "iccas2025/real.yaml"}


def library_registry() -> Dict[str, str]:
    """library/course_maps 안의 등록부 꼴 지도: {id: 폴더}(폴더에 map.json과 <id>.yaml)."""
    out = {}
    for meta in sorted(glob.glob(os.path.join(COURSE_MAPS, "*", "map.json"))):
        d = os.path.dirname(meta)
        for y in sorted(glob.glob(os.path.join(d, "*.yaml"))):
            out.setdefault(os.path.splitext(os.path.basename(y))[0], d)
    return out


def maps_overlay(cache: str = os.path.join(DATA_ROOT, "cache", "maps")) -> str:
    """library 먼저 + 사용자 등록부의 나머지를 링크로 모은 폴더(없으면 만듦). 이 프로세스의 F1SIM_MAPS로 쓴다."""
    lib = library_registry()
    user_dir = os.path.abspath(os.path.expanduser(os.environ.get("F1SIM_MAPS") or os.path.join("~", ".f1sim", "maps")))
    if os.path.realpath(user_dir) == os.path.realpath(cache):
        return cache                                    # 이미 이 폴더(같은 프로세스에서 다시 부름)
    want = dict(lib)
    if os.path.isdir(user_dir):
        for d in sorted(os.listdir(user_dir)):
            p = os.path.join(user_dir, d)
            if os.path.isdir(p) and d not in want:
                want[d] = p
    os.makedirs(cache, exist_ok=True)
    for name in os.listdir(cache):                      # 지난번 링크 중 이제 없는 것
        p = os.path.join(cache, name)
        if os.path.islink(p) and (name not in want or os.path.realpath(p) != os.path.realpath(want[name])):
            os.remove(p)
    for name, src in want.items():
        p = os.path.join(cache, name)
        if not os.path.lexists(p):
            os.symlink(src, p)
    return cache


def setup() -> None:
    os.environ["F1SIM_MAPS"] = maps_overlay()
    from .. import maps as M
    if "f1sim.maps" in sys.modules:
        M.refresh_registered()                          # 이미 읽은 등록부를 새 폴더로 다시
    for mid, rel in SUBMODULE_COPIES.items():
        p = os.path.join(COURSE_MAPS, rel)
        if mid in M.REAL and os.path.isfile(p):
            M.REAL[mid] = (p,) + tuple(M.REAL[mid][1:])
