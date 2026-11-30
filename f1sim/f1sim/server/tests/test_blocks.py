"""코스의 블록(12-01): 대회장에 하나씩 놓인 블록(ICRA 2026 Classic의 점선 경계)은 관 대신 상자로 그린다.
기준(course_geometry.BLOCK_MAX_M)은 잰 값: Classic 블록 0.30-0.45 m, 다른 코스의 가장 작은 벽 조각 2.19 m.
그리는 것만 바뀐다: 막힌 칸(물리·LiDAR·장애물 검사)은 그대로."""
import glob
import os

import numpy as np
import pytest
import yaml

from f1sim import maps
from f1sim.server import course_geometry as CG
from f1sim.server.library import REPO

COURSES = sorted(glob.glob(os.path.join(REPO, "library", "courses", "*.course.yaml")))


def _geom(cid):
    c = yaml.safe_load(open(os.path.join(REPO, "library", "courses", f"{cid}.course.yaml"), encoding="utf-8"))
    tr = maps.load(maps.smooth_name(c["track"]))
    return tr, CG.build(tr, duct_diameter=float((c.get("duct_diameter") or {}).get("v", 0.30)), step=0.04)


def test_classic_dashed_border_is_blocks():
    tr, g = _geom("icra2026-classic")
    b = g["blocks"]
    assert len(b) == 24
    assert all(0.25 <= x["d"] <= x["w"] <= CG.BLOCK_MAX_M for x in b) and all(abs(x["yaw"]) <= np.pi / 2 for x in b)
    # 블록 둘레는 관이 아님: 관 중심선이 블록 상자 안(반 변 + 관 반지름)에 들어가지 않는다
    for h in g["hoses"]:
        xy = np.asarray(h["xy"], float)
        for x in b:
            near = np.hypot(xy[:, 0] - x["x"], xy[:, 1] - x["y"]) < 0.5 * x["d"]
            assert not near.any()
    # 물리는 그대로: 블록 중심은 막힌 칸
    occ = np.asarray(tr.occupancy, bool)
    for x in b:
        j = int((x["x"] - tr.origin[0]) / tr.resolution)
        i = int((x["y"] - tr.origin[1]) / tr.resolution)
        assert occ[i, j]


@pytest.mark.parametrize("path", [p for p in COURSES if "icra2026-classic" not in p])
def test_other_courses_keep_walls_as_ducts(path):
    cid = os.path.basename(path)[:-len(".course.yaml")]
    _, g = _geom(cid)
    assert g["blocks"] == [] and g["hoses"]
