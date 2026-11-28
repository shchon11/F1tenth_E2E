"""M4 서버 시험: 호스 선(곡선·굽힘 한계·뽑기·다시 만들기), 사용자 코스 저장·목록, 호스 편집 -> 기하 -> LiDAR가 그 벽을 보는지,
새 트랙 생성기의 합격 기준(닫힘·자기 교차 없음·실제 코스 범위), bag에서 가져오기 결과가 bag_profile 직접 실행과 같은지.
실행: python3 game/tools/tenth.py test
"""
import json
import math
import os

import numpy as np
import pytest

from f1sim.server import course_store as CS
from f1sim.server import hoses as HS
from f1sim.server import library as LIB


@pytest.fixture()
def user_root(tmp_path, monkeypatch):
    monkeypatch.setattr(LIB, "USER_ROOT", str(tmp_path))
    return tmp_path


def _rect(x0, y0, x1, y1, n=3):
    """둥근 모서리 사각 고리의 조절점(변마다 n개)."""
    pts = []
    for (ax, ay), (bx, by) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        for k in range(n):
            t = (k + 0.5) / n
            pts.append([ax + (bx - ax) * t, ay + (by - ay) * t])
    return pts


def _oval_doc():
    """바닥 12 × 8 m, 바깥 고리 + 가운데 섬: 차로 폭 약 2 m."""
    return {"floor": [0, 0, 12, 8], "direction": "ccw",
            "hoses": [{"pts": _rect(1.0, 1.0, 11.0, 7.0), "closed": True, "d": 0.10},
                      {"pts": _rect(3.1, 3.1, 8.9, 4.9, 2), "closed": True, "d": 0.10}]}


# ------------------------------------------------------------------ 곡선
def test_curve_passes_points_and_keeps_bend_radius():
    pts = [[0, 0], [2, 0], [2.0, 2.0], [4.0, 2.0]]            # 직각 두 번: 점 하나로 꺾으면 0.3 m보다 세게 굽음
    raw = HS.catmull_rom(pts, False)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(raw).query(np.asarray(pts, float))
    assert d.max() < 0.03                                     # 굽힘 한계 전: 누른 점을 지난다
    c = HS.curve({"pts": pts, "closed": False})
    k = HS.curvature(c, False)
    assert k.max() <= 1.0 / HS.MIN_BEND_R * 1.08              # 굽힘 반지름 0.3 m를 지킨다
    assert np.allclose(c[0], pts[0]) and np.allclose(c[-1], pts[-1])   # 열린 호스의 끝은 그대로
    # 0.1 m 폭으로 되돌아가는 U자는 펴서 닿을 수 없다: 그 자리를 알린다
    u = HS.curve({"pts": [[0, 0], [2, 0], [2.1, 0.05], [2, 0.1], [0, 0.1]], "closed": False})
    assert len(HS.tight_spots(u, False)) >= 1


def test_check_closed_open_and_narrow():
    doc = _oval_doc()
    ck = HS.check(doc)
    assert ck["closed"] and 19 < ck["length_m"] < 25 and 1.6 < ck["min_width_m"] < 2.2 and ck["narrow"] == []
    # 섬을 바깥 호스 쪽으로 밀어 좁은 곳(차 폭 + 양쪽 0.25 m 아래)을 만든다
    pinch = json.loads(json.dumps(doc))
    pinch["hoses"][1]["pts"] = [[x, y + (1.45 if y > 4 else 0)] for x, y in pinch["hoses"][1]["pts"]]
    ck2 = HS.check(pinch)
    assert ck2["closed"] and len(ck2["narrow"]) >= 1 and ck2["min_width_m"] < ck2["limit_m"]
    # 바깥 호스를 끊으면(열린 호스) 닫히지 않음
    gap = json.loads(json.dumps(doc))
    gap["hoses"][0]["closed"] = False
    gap["hoses"][0]["pts"] = gap["hoses"][0]["pts"][:-2]
    ck3 = HS.check(gap)
    assert not ck3["closed"] and ck3["reason"]


def test_min_radius_flags_hairpin_tighter_than_car():
    doc = _oval_doc()
    ck = HS.check(doc, full=True)
    assert ck["radius_ok"] and ck["radius_m"] >= ck["radius_need_m"]
    # 아주 좁은 고리(바깥 3 × 1.4 m, 가운데 칸막이 한 가닥): 차가 돌 수 없는 반지름
    tight = {"floor": [0, 0, 6, 4], "direction": "ccw",
             "hoses": [{"pts": _rect(1.0, 1.0, 4.4, 2.8, 3), "closed": True, "d": 0.10},
                       {"pts": [[1.9, 1.9], [3.5, 1.9]], "closed": False, "d": 0.10}]}
    ck2 = HS.check(tight, full=True)
    assert ck2["closed"] and not ck2["radius_ok"]


# ------------------------------------------------------------------ 스캔 코스에서 뽑기
@pytest.fixture(scope="module")
def ifac():
    from f1sim.server.courses import Courses
    lib = LIB.Library()
    cs = Courses(lib)
    c = lib.get("course", "kr26-hall")
    tr = cs.track(c)
    return lib, cs, c, tr


def test_extract_ifac_hoses_rebuild_same_lane(ifac):
    from f1sim.server.course_geometry import _lane_mask
    lib, cs, c, tr = ifac
    doc = HS.extract_from_track(tr)
    assert len(doc["hoses"]) == 2 and all(h["closed"] for h in doc["hoses"])     # 바깥 호스 + 섬
    b = HS.build(doc, hint=np.asarray(tr.centerline))
    assert b["closed"]
    lane0 = _lane_mask(tr)
    H, W = b["shape"]
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    x = b["origin"][0] + (jj + 0.5) * b["res"]
    y = b["origin"][1] + (ii + 0.5) * b["res"]
    J = np.floor((x - tr.origin[0]) / tr.resolution).astype(int)
    I = np.floor((y - tr.origin[1]) / tr.resolution).astype(int)
    ok = (I >= 0) & (I < lane0.shape[0]) & (J >= 0) & (J < lane0.shape[1])
    orig = np.zeros((H, W), bool)
    orig[ok] = lane0[I[ok], J[ok]]
    iou = (orig & b["lane"]).sum() / (orig | b["lane"]).sum()
    assert iou > 0.97, iou
    L = HS._length(b["centerline"])
    assert abs(L - 46.4) < 1.5, L


# ------------------------------------------------------------------ 저장·목록
def test_user_course_saved_listed_apart(user_root):
    lib = LIB.Library()
    n_event = len([c for c in lib.courses if not c.get("user")])
    saved = CS.save_hoses(lib, _oval_doc(), "시험 타원", how="drawn")
    assert saved["id"].startswith("u-") and saved["check"]["closed"] and saved["check"]["radius_ok"]
    assert os.path.isfile(os.path.join(str(user_root), saved["track"]))
    lib2 = LIB.Library()
    users = [c for c in lib2.courses if c.get("user")]
    assert [c["name"] for c in users] == ["시험 타원"]
    assert len([c for c in lib2.courses if not c.get("user")]) == n_event            # 대회 코스는 그대로
    assert os.path.isabs(users[0]["track"]) and users[0]["track"].endswith(".yaml")
    cat = lib2.catalog()
    entry = next(c for c in cat["courses"] if c["id"] == saved["id"])
    assert entry["user"] and entry["hoses"]
    with pytest.raises(LIB.LibraryError):
        CS.save_hoses(lib2, _oval_doc(), "시험 타원")                                 # 같은 이름은 거부
    # 같은 코스를 고쳐 다시 저장하면 지도 파일 이름이 바뀌고 옛 판은 지워진다
    doc2 = _oval_doc()
    doc2["hoses"][1]["pts"] = [[x + 0.2, y] for x, y in doc2["hoses"][1]["pts"]]
    again = CS.save_hoses(lib2, doc2, "시험 타원", ident=saved["id"])
    assert again["id"] == saved["id"] and again["track"] != saved["track"]
    assert not os.path.exists(os.path.join(str(user_root), saved["track"]))


def test_open_course_is_not_saved(user_root):
    lib = LIB.Library()
    gap = _oval_doc()
    gap["hoses"][0]["closed"] = False
    gap["hoses"][0]["pts"] = gap["hoses"][0]["pts"][:-3]
    with pytest.raises(LIB.LibraryError):
        CS.save_hoses(lib, gap, "열린 코스")


def test_edited_hoses_enter_physics_and_lidar(user_root, tmp_path, monkeypatch):
    """호스 선 -> 지도 파일 -> 세션(물리·LiDAR가 읽는 +smooth 판): LiDAR 점이 그린 호스의 겉면(중심선에서 d/2)에 놓인다."""
    if not os.path.isfile(os.path.expanduser("~/f1sim_runs/pick_scan31b_u475/state_latest.pt")):
        pytest.skip("드라이버 저장 파일이 없음")
    from f1sim.server import quali as Q
    from f1sim.server.courses import Courses
    monkeypatch.setattr(Q, "RESULTS", str(tmp_path / "results"))
    lib = LIB.Library()
    doc = _oval_doc()
    doc["hoses"][0]["d"] = 0.16                         # 굵기 값이 그대로 들어가는지도 본다
    saved = CS.save_hoses(lib, doc, "라이다 시험")
    lib = LIB.Library()
    cs = Courses(lib)
    q = Q.QualiSession(lib, {"course": saved["id"], "driver": "ftg", "duration_s": 2.0, "remove_at_s": None,
                             "boxes": {"source": "none"}}, device="cpu", courses=cs)
    try:
        q.step()
        snap = q.engine.snapshot()
        P_ = snap.get("P") or {}
        x, y, yaw = q.engine.last["x"], q.engine.last["y"], q.engine.last["yaw"]
        mx = float(np.asarray(P_.get("mount_x", 0.0)).reshape(-1)[0])
        sx, sy = x + mx * math.cos(yaw), y + mx * math.sin(yaw)
        r = np.asarray(snap["scan"], float).reshape(-1)
        fov = float(q.engine.sim.cfg.lidar.fov)
        ang = yaw + np.linspace(-fov / 2, fov / 2, len(r))
        ok = np.isfinite(r) & (r > 0.1) & (r < 4.0)
        pts = np.stack([sx + r * np.cos(ang), sy + r * np.sin(ang)], 1)[ok]
        from scipy.spatial import cKDTree
        dev = []
        for h in HS.clean_doc(doc)["hoses"]:
            c = HS.resample(HS.curve(h), h["closed"], 0.01)
            d, _ = cKDTree(c).query(pts)
            dev.append(d - h["d"] / 2)
        dev = np.min(np.abs(np.stack(dev)), axis=0)
        assert len(pts) > 200
        assert np.median(dev) < 0.02 and np.percentile(dev, 90) < 0.04, (np.median(dev), np.percentile(dev, 90))
    finally:
        q.close()


# ------------------------------------------------------------------ 생성기
@pytest.mark.parametrize("seed", [3, 11])
def test_generator_closed_realistic(seed):
    from f1sim.server import course_gen as CG
    from f1sim.server import course_metrics as CM
    g = CG.generate({"width_m": 16, "height_m": 12, "length_m": 55, "w_min": 1.4, "w_max": 2.2, "hairpins": 2}, seed)
    b = HS.build(g["doc"], hint=g["centerline"])
    assert b["closed"] and b["centerline"] is not None
    st = CM.measure(b["lane"], b["origin"], b["res"], b["centerline"])
    real = json.load(open(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "docs", "pm", "sim-m4-2026-11-29",
                                       "gen", "real_stats.json")))
    for k in ("min_width_m", "med_width_m", "curv_p95"):
        lo = min(r[k] for r in real.values())
        hi = max(r[k] for r in real.values())
        assert lo * 0.8 <= st[k] <= hi * 1.25, (k, st[k], lo, hi)
    assert 30 <= st["length_m"] <= 110
    # 중심선이 스스로 엇갈리지 않음
    from shapely.geometry import LineString
    assert LineString(np.vstack([b["centerline"], b["centerline"][:1]])).is_simple
    # 같은 시드 -> 같은 코스
    g2 = CG.generate({"width_m": 16, "height_m": 12, "length_m": 55, "w_min": 1.4, "w_max": 2.2, "hairpins": 2}, seed)
    assert HS.doc_hash(g["doc"]) == HS.doc_hash(g2["doc"])


# ------------------------------------------------------------------ bag에서 가져오기
SPIN_BAG = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "real_data", "02_pre-competition",
                        "20260727-204907_map16x07_v6.3_18s_SPIN-AT-LIMIT+5s-standstill")


def test_bag_import_matches_direct_bag_profile(tmp_path, monkeypatch):
    """가져오기 작업(서버 뒤 프로세스 + 결과 읽기)의 값 = bag_profile 직접 실행의 값. 지도는 정리되어 닫힌 고리가 된다."""
    import subprocess
    import sys
    import time
    import yaml
    from f1sim.server import bag_import as BI
    bag = os.path.normpath(SPIN_BAG)
    if not BI.is_bag(bag):
        pytest.skip("실차 bag이 이 PC에 없음")
    monkeypatch.setattr(BI, "JOBS", str(tmp_path / "jobs"))
    job = BI.BagJob(bag)
    job.start()
    t_end = time.time() + 900
    while job.state == "running" and time.time() < t_end:
        job.poll()
        time.sleep(0.5)
    assert job.state == "done", (job.state, job.error, job.lines[-5:])
    direct = tmp_path / "direct"
    r = subprocess.run([sys.executable, "-m", "f1sim.bag_profile", bag, "--out", str(direct)], env=BI.ros_env(),
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    a = yaml.safe_load(open(os.path.join(job.out, "car_calibration.yaml")))
    b = yaml.safe_load(open(direct / "car_calibration.yaml"))
    for grp in ("car", "vehicle", "actuator", "lidar"):
        for k, e in (b.get(grp) or {}).items():
            assert (a[grp][k] or {}).get("value") == e.get("value"), (grp, k)
    pub = job.result["public"]
    shown = {r_["key"]: r_ for r_ in pub["rows_car"]}
    want = b["vehicle"]["a_brake"]["value"] if b["vehicle"]["a_brake"].get("value") is not None else None
    if want is not None:
        assert shown["brake_max"]["v"] == want
    assert shown["erpm_gain"]["v"] == b["car"]["erpm_gain"]["value"]
    assert shown["servo_window"]["v"] == b["car"]["steer_window"]["value"]
    # 이 bag(18 s)은 30 m를 못 달려 지도를 만들 수 없다: 지도 줄은 비고(—) 차·장소 값만 나온다
    mp = job.result["map"]
    assert not mp["ok"] and pub["rows_map"][0]["text"] == "—"
    up = BI.car_updates(job.result["car"], job.name)
    assert "steering.servo_window" in up and up["steering.servo_window"]["src"] == "measured"
    assert pub["missing"]["not_from_driving"]                # 못 잰 것(주행으로는 안 나오는 것)이 있다
    # 조향 응답: 겉보기 '지연' 줄은 없고, τd·τs가 따로 식별 안 된 bag이면 10 / 50 / 90 %는 못 잰 것으로
    assert "delay" not in shown and all(r_["label"] != "지연" for r_ in pub["rows_car"])
    sr = json.load(open(os.path.join(job.out, "bag_profile.json")))["steer_response"]
    if sr.get("status") != "separated":
        assert "steer_response" not in shown
        assert pub["missing"]["fixable"][0]["item"] == "조향 응답 10 / 50 / 90 %"


def test_steer_response_levels():
    """τd·τs가 따로 식별되면 계단 응답 10 / 50 / 90 % 도달 = τd − τs·ln(1 − p). 합만 나오면 못 잰 것."""
    import math
    from f1sim.server import bag_import as BI
    sr = {"status": "separated", "tau_d": 0.050, "tau_s": 0.030, "tau_d_ci": [0.045, 0.055], "tau_s_ci": [0.025, 0.035]}
    row, miss = BI.steer_response_row(sr)
    assert miss is None and row["label"] == "조향 응답"
    for p, v in zip((0.1, 0.5, 0.9), row["v"]):
        assert abs(v - (0.050 - 0.030 * math.log(1 - p))) < 1e-9
    assert row["text"] == "50 % 71 ms" and [d[0] for d in row["detail"][:3]] == ["10 %", "50 %", "90 %"]
    assert row["err"][0] < row["v"][1] < row["err"][1]
    row, miss = BI.steer_response_row({"status": "sum_only", "tau_d": 0.077, "tau_s": 0.027,
                                       "lacking": ["입력 조향 성분이 1.95 Hz 까지만 있음 (필요 2.0 Hz)"]})
    assert row is None and miss["item"] == "조향 응답 10 / 50 / 90 %" and "1.95 Hz" in miss["why"]
    row, miss = BI.steer_response_row({"status": "not_identified",
                                       "how": "식별 안 됨: 조향 변화가 있는 직진 구간 합계 6.0 s (필요 10.0 s, 자동 인식)"})
    assert row is None and miss["why"].startswith("조향 변화가 있는 직진 구간")
