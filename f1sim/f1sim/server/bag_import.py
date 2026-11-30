"""bag에서 가져오기(M4, 목업 15): bag 폴더 하나 -> 지도(새 코스) + 차 값(새 차 또는 고른 차) + 장소 값(코스에 딸림).

서버 쪽 뒤 작업: `python -m f1sim.bag_profile <bag> --out <작업 폴더>`를 따로 띄운 프로세스로 돌린다(1~2분, 메모리 약 0.4 GB).
서버 주기(`tick`)가 그 출력 줄을 읽어 진행 단계를 앱에 보낸다(화면이 멈추지 않음). 지도 단계(bag_map)는 rosbag2를 쓰므로
ROS 라이브러리 경로만 넣은 환경으로 띄운다(셸 스크립트 setup.bash를 읽지 않음).

끝나면 bag_profile의 출력 파일(car_calibration.yaml, place_profile.yaml, bag_profile.json, map/)을 그대로 읽어 화면 줄을 만든다:
값·오차·식별 상태(측정됨 / 하한만 / 식별 안 됨)와 근거. 숫자를 다시 계산하지 않는다(직접 실행과 같은 값). 하나 예외:
조향 응답 10 / 50 / 90 % 도달 시간은 bag_profile이 낸 τd·τs(따로 식별됐을 때만)로 셈(`steer_response_row`).

지도 정리: 지도 등록(11-29)의 "원본 벽 유지, 광선·잔점만 제거"와 같은 규칙 — 빈칸을 0.15 m 열림으로 끊어 차로 밖 광선을 떼고,
차가 달린 자리(bag_map의 차선 위 점)가 있는 영역만 차로로 남기고, 차로 안 0.06 m² 미만 막힘 덩어리(잔점)를 지운다. 원본 격자와
벽(막힌 칸)은 그대로 둔다(계단은 서버의 +smooth가 없앰). 중심선은 그 차로의 골격 고리 중 차가 달린 길에 가장 가까운 것, 방향은
달린 방향.

앱 -> 서버  req {op: bag_list}                     -> bag_list {items: [{path, name, group}]}: 이 PC의 실차 bag(real_data)
            req {op: bag_start, path}              -> bag_status {state: running, stage, ...} 이후 주기마다 bag_status
            req {op: bag_status}                   -> bag_status (지금 작업)
            req {op: bag_cancel}                   -> bag_status {state: idle}
            req {op: bag_diff, car}                -> bag_diff {car, rows: [{label, old, new}]}: 고른 차에 덮어쓰면 바뀌는 값
            req {op: bag_save, course_name?, car?: {mode: new|overwrite, id, name}, place: bool}
                                                    -> bag_saved {course, car} + catalog + cars
"""
from __future__ import annotations

import copy
import datetime as _dt
import glob
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from . import hoses as HS
from . import protocol as P
from .library import DATA_ROOT, REPO, LibraryError

JOBS = os.path.join(DATA_ROOT, "bag_import")
BAG_ROOTS = [os.path.join(REPO, "real_data")]

# bag_profile 로그 머리말 -> 화면 단계(차례)
STAGES = [("[bag]", "읽기"), ("[구간]", "차 값"), ("[식별]", "차 값"), ("[측정]", "차 값"), ("[재생]", "차 값"),
          ("[타이어]", "타이어"), ("[LiDAR]", "LiDAR"), ("[지도]", "지도"), ("[setup.yaml]", "정리"), ("[쓰기]", "정리"),
          ("[끝]", "끝")]
STAGE_ORDER = ["읽기", "차 값", "타이어", "LiDAR", "지도", "정리", "끝"]
STATUS = {"measured": "측정됨", "lower_bound": "하한만", "not_identified": "식별 안 됨", "not_applied": "시뮬에 없음"}


# ------------------------------------------------------------------ 환경·목록
def ros_env(base: Optional[dict] = None) -> dict:
    """bag_map(rosbag2_py)이 돌 환경: /opt/ros/<배포판>의 파이썬·라이브러리 경로만 넣는다."""
    env = dict(base or os.environ)
    distro = env.get("ROS_DISTRO") or ""
    cands = [f"/opt/ros/{distro}"] if distro else []
    cands += sorted(glob.glob("/opt/ros/*"))
    root = next((c for c in cands if os.path.isdir(os.path.join(c, "lib"))), None)
    f1 = os.path.join(REPO, "f1sim")
    pp = [f1]
    if root:
        py = f"python{sys.version_info.major}.{sys.version_info.minor}"
        pp += [os.path.join(root, "lib", py, "site-packages"), os.path.join(root, "local", "lib", py, "dist-packages")]
        ld = [os.path.join(root, "opt", "rviz_ogre_vendor", "lib"), os.path.join(root, "lib", "x86_64-linux-gnu"),
              os.path.join(root, "lib")]
        env["LD_LIBRARY_PATH"] = ":".join(ld + [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p])
        env["AMENT_PREFIX_PATH"] = root
        env["ROS_DISTRO"] = os.path.basename(root)
        env["ROS_VERSION"] = "2"
        env["ROS_PYTHON_VERSION"] = "3"
    env["PYTHONPATH"] = ":".join(pp)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    return env


def is_bag(path: str) -> bool:
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, "metadata.yaml"))


def list_bags() -> List[dict]:
    out = []
    for root in BAG_ROOTS:
        for meta in sorted(glob.glob(os.path.join(root, "**", "metadata.yaml"), recursive=True)):
            d = os.path.dirname(meta)
            out.append({"path": d, "name": os.path.basename(d), "group": os.path.basename(os.path.dirname(d))})
    return out


# ------------------------------------------------------------------ 작업
class BagJob:
    def __init__(self, bag: str):
        if not is_bag(bag):
            raise LibraryError(f"bag 폴더가 아닙니다(metadata.yaml 없음): {bag}")
        self.bag = os.path.abspath(bag)
        self.name = os.path.basename(self.bag.rstrip("/"))
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.out = os.path.join(JOBS, f"{stamp}-{self.name[:15]}")
        os.makedirs(self.out, exist_ok=True)
        self.log_path = os.path.join(self.out, "bag_profile.log")
        self.state = "idle"
        self.stage = ""
        self.lines: List[str] = []
        self.t0 = time.time()
        self.t_end = None
        self.p = None
        self.result = None
        self.error = ""

    def start(self) -> None:
        cmd = [sys.executable, "-m", "f1sim.bag_profile", self.bag, "--out", self.out]
        self.logf = open(self.log_path, "w")
        self.p = subprocess.Popen(cmd, stdout=self.logf, stderr=subprocess.STDOUT, env=ros_env(), cwd=REPO,
                                  start_new_session=True)
        self.state = "running"
        self.stage = "읽기"
        print("TENTH_BAG_START " + json.dumps({"bag": self.bag, "out": self.out, "pid": self.p.pid}, ensure_ascii=False),
              flush=True)

    def cancel(self) -> None:
        if self.p is not None and self.p.poll() is None:
            try:
                os.killpg(self.p.pid, signal.SIGTERM)          # 따로 띄운 프로세스 무리만(PID로)
            except ProcessLookupError:
                pass
        self.state = "idle"

    def poll(self) -> bool:
        """새 단계가 있거나 끝났으면 True."""
        if self.state != "running":
            return False
        changed = False
        try:
            with open(self.log_path, encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
        except OSError:
            lines = []
        for ln in lines[len(self.lines):]:
            for head, st in STAGES:
                if ln.startswith(head) and STAGE_ORDER.index(st) > STAGE_ORDER.index(self.stage or "읽기"):
                    self.stage = st
                    changed = True
        self.lines = lines
        rc = self.p.poll()
        if rc is not None:
            self.logf.close()
            self.t_end = time.time()
            if rc == 0 and os.path.isfile(os.path.join(self.out, "bag_profile.json")):
                try:
                    self.result = parse(self.out, self.name)
                    self.state = "done"
                except Exception as exc:          # 출력을 못 읽음: 사실 한 줄
                    import traceback
                    traceback.print_exc()
                    self.state = "failed"
                    self.error = f"결과를 읽지 못했습니다: {exc}"
            else:
                self.state = "failed"
                tail = [l for l in lines if l.strip()][-1:] or [""]
                self.error = tail[0][:200]
            changed = True
            print("TENTH_BAG_DONE " + json.dumps({"state": self.state, "seconds": round(self.t_end - self.t0, 1),
                                                   "error": self.error}, ensure_ascii=False), flush=True)
        return changed

    def status(self) -> dict:
        frac = (STAGE_ORDER.index(self.stage) / (len(STAGE_ORDER) - 1)) if self.stage in STAGE_ORDER else 0.0
        out = {"state": self.state, "bag": self.bag, "name": self.name, "stage": self.stage,
               "seconds": round((self.t_end or time.time()) - self.t0, 1), "frac": round(frac, 2), "error": self.error}
        if self.state == "done" and self.result is not None:
            out["result"] = self.result["public"]
        return out


# ------------------------------------------------------------------ 결과 읽기
def _num(v, dec):
    s = f"{float(v):.{dec}f}"
    return "−" + s[1:] if s.startswith("-") else s


def _qrow(key: str, label: str, e: Optional[dict], unit: str, dec: int, scale: float = 1.0, basis: str = "") -> dict:
    """bag_profile의 값 하나(사전) -> 화면 줄. 값이 없으면 '—'와 식별 안 됨."""
    if not e:
        return {"key": key, "label": label, "text": "—", "status": "not_identified", "detail": [["상태", STATUS["not_identified"]]]}
    v = e.get("value")
    st = e.get("status") or ("measured" if v is not None else "not_identified")
    u = (" " + unit) if unit and unit != "°" else unit
    if isinstance(v, list):
        text = " / ".join(("+" if float(x) > 0 else "") + _num(float(x) * scale, dec) for x in v) + u
    elif v is None:
        text = "—"
    else:
        text = _num(float(v) * scale, dec) + u
    detail = []
    err = e.get("err")
    if isinstance(err, list) and len(err) == 2 and all(isinstance(x, (int, float)) for x in err):
        detail.append(["범위", f"{_num(err[0] * scale, dec)} – {_num(err[1] * scale, dec)}{u}"])
    elif isinstance(err, (int, float)) and not isinstance(err, bool):
        detail.append(["오차", f"± {_num(err * scale, dec)}{u}"])
    detail.append(["상태", STATUS.get(st, st)])
    if e.get("source") == "estimated" and st == "measured":
        detail.append(["출처", "추정"])
    if basis:
        detail.append(["근거", basis])
    return {"key": key, "label": label, "text": text, "status": st, "detail": detail,
            "v": v, "err": err, "src": e.get("source"), "how": e.get("how", ""), "note": e.get("note", "")}


#: 조향 응답(PM 11-29, 지연 예산 보고서의 정의): 명령 -> 요레이트 계단 응답이 10 / 50 / 90 %에 닿는 시간.
#: bag_profile의 조향 응답 맞춤(순수 지연 τd + 1차 τs, 운동학 요레이트 -> IMU 요레이트)에서 t_p = τd − τs·ln(1 − p).
#: τd와 τs가 따로 식별됐을 때만 낸다(bag_profile 'separated'). 합만 나오거나 식별 안 되면 '못 잰 것'으로.
#: IMU 시각 늦음(보고서 약 11 ms)은 bag_profile이 따로 재지 않으므로 IMU 기준 값이다.
STEER_LEVELS = (0.10, 0.50, 0.90)


def _ms(v) -> str:
    return f"{1000.0 * float(v):.0f} ms"


def steer_response_row(sr: Optional[dict]) -> Tuple[Optional[dict], Optional[dict]]:
    """bag_profile의 steer_response -> (화면 줄, None) 또는 (None, 못 잰 것 항목)."""
    sr = sr or {}
    item = "조향 응답 10 / 50 / 90 %"
    if sr.get("status") != "separated" or sr.get("tau_d") is None or sr.get("tau_s") is None:
        why = "; ".join(str(x) for x in (sr.get("lacking") or []))
        if not why:
            why = str(sr.get("how") or "조향 응답 맞춤 없음").split(". 실차 미검증")[0]
            for pre in ("식별 안 됨: ", "분리 식별 안 됨, 합만 냄: "):
                why = why.replace(pre, "")
        return None, {"item": item, "why": why.strip().rstrip(".")}
    td, ts = float(sr["tau_d"]), float(sr["tau_s"])
    td_ci = sr.get("tau_d_ci") or [td, td]
    ts_ci = sr.get("tau_s_ci") or [ts, ts]
    times = []
    for p in STEER_LEVELS:
        k = -math.log(1.0 - p)
        times.append((td + k * ts, float(td_ci[0]) + k * float(ts_ci[0]), float(td_ci[1]) + k * float(ts_ci[1])))
    detail = [[f"{int(round(100 * p))} %", f"{_ms(t)} ({_ms(lo)[:-3]}–{_ms(hi)})"] for p, (t, lo, hi) in zip(STEER_LEVELS, times)]
    detail += [["상태", STATUS["measured"]], ["출처", "추정"], ["기준", "명령 → IMU 요레이트"]]
    t50 = times[1]
    return {"key": "steer_response", "label": "조향 응답", "text": "50 % " + _ms(t50[0]), "status": "measured",
            "detail": detail, "v": [t[0] for t in times], "err": [t50[1], t50[2]], "src": "estimated",
            "how": sr.get("how", ""), "levels": list(STEER_LEVELS)}, None


def parse(out: str, bag_name: str) -> dict:
    with open(os.path.join(out, "bag_profile.json")) as f:
        R = json.load(f)
    with open(os.path.join(out, "car_calibration.yaml")) as f:
        car = yaml.safe_load(f)
    with open(os.path.join(out, "place_profile.yaml")) as f:
        place = yaml.safe_load(f)
    C = car.get("car") or {}
    V = car.get("vehicle") or {}
    A = car.get("actuator") or {}
    Ld = car.get("lidar") or {}
    PL = place.get("place") or {}
    calib = R.get("calib") or {}
    n_cmd = int(calib.get("servo_fit_n") or 0)
    clamp = calib.get("clamp_frac")
    rows_car = [
        _qrow("servo_window", "서보 범위", C.get("steer_window"), "rad", 3,
              basis=(f"명령 {100 * float(clamp):.1f} % 잘림" if clamp is not None else "")),
        _qrow("brake_max", "제동 한계", V.get("a_brake"), "m/s²", 2, basis="회생 전류 한계 구간"),
        _qrow("accel_max", "가속 한계", V.get("a_max"), "m/s²", 2, basis="전류 한계 구간"),
        _qrow("erpm_gain", "ERPM 이득", C.get("erpm_gain"), "", 0, basis="모터 명령 / 속도"),
        _qrow("trim", "트림", A.get("steer_bias"), "rad", 3, basis="곧게 갈 때"),
        _qrow("lidar_noise", "LiDAR 잡음", Ld.get("noise_std"), "mm", 1, 1000.0, basis="서 있을 때"),
    ]
    steer_row, steer_missing = steer_response_row(R.get("steer_response"))
    if steer_row is not None:
        rows_car.insert(1, steer_row)
    far = None
    for b in ((PL.get("lidar_dropout_by_range") or {}).get("value") or []):
        if b.get("r") and float(b["r"][0]) >= 8.0 and float(b["r"][0]) < 10.0:
            far = b
    rows_place = [
        _qrow("grip_lower", "그립 하한", PL.get("mu_lower_from_ay"), "", 2, basis="버틴 횡가속 / g"),
        _qrow("ay_held", "버틴 횡가속", PL.get("ay_max_held"), "m/s²", 2, basis="0.3 s 넘게"),
    ]
    if far is not None:
        rows_place.append({"key": "dropout_far", "label": "LiDAR 누락 8–10 m", "text": f"{100 * far['miss_frac']:.2f} %",
                           "status": "measured", "detail": [["상태", STATUS["measured"]], ["근거", f"빔 {far['n']}개"]],
                           "v": far["miss_frac"]})
    # 지도
    bm = R.get("bag_map") or {}
    mp = {"ok": False}
    rows_map = []
    if not bm.get("skipped") and bm.get("yaml") and os.path.isfile(bm["yaml"]):
        bj = json.load(open(bm["json"])) if bm.get("json") and os.path.isfile(bm["json"]) else {}
        mp = clean_map(bm["yaml"], bj.get("seed_xy"), bj.get("path_csv"), bj.get("direction", "ccw"),
                       os.path.join(out, "clean"), "map")
        sc, iqr = bm.get("scale"), bm.get("scale_iqr")
        size = (bj.get("bagmap") or {}).get("size_m") or (R.get("place") or {}).get("size_m") or [0, 0]
        ok_scale = sc is not None and abs(float(sc) - 1.0) <= 0.03
        rows_map.append({"key": "map", "label": "지도", "text": f"{float(size[0]):.2f} × {float(size[1]):.2f} m",
                         "status": "measured",
                         "detail": [["축척", (f"{float(sc):.3f} (± {float(iqr) / 2:.3f})" if sc is not None else "—")],
                                    ["판정", "맞음" if ok_scale else "어긋남"], ["길이", f"{mp.get('length_m', 0):.1f} m"]],
                         "scale": sc, "scale_ok": ok_scale})
        mp["scale"] = sc
        mp["scale_ok"] = ok_scale
        mp["size_m"] = size
    else:
        rows_map.append({"key": "map", "label": "지도", "text": "—", "status": "not_identified",
                         "detail": [["상태", "지도 없음"]]})
    nm = R.get("not_measured") or {}
    tidy = lambda t: str(t or "").replace("->", "→").replace(" 의 ", "의 ").replace(" 와 ", "와 ").replace(" 을 ", "을 ").strip()
    fixable = [{"item": tidy(x.get("item")), "why": tidy(x.get("why"))} for x in nm.get("fixable", [])
               if not (steer_missing and x.get("test") == "steer_chirp")]      # 같은 원인(τd·τs 분리)은 조향 응답 한 줄로
    if steer_missing:
        fixable.insert(0, {"item": steer_missing["item"], "why": tidy(steer_missing["why"])})
    missing = {"fixable": fixable,
               "not_from_driving": [{"item": tidy(x.get("item")), "how": tidy(x.get("how")), "why": tidy(x.get("why"))}
                                    for x in nm.get("not_from_driving", [])]}
    code = (R.get("place") or {}).get("code") or ""
    public = {"bag": bag_name, "rows_map": rows_map, "rows_car": rows_car, "rows_place": rows_place, "missing": missing,
              "place_code": code, "map": {k: v for k, v in mp.items() if k in ("ok", "length_m", "size_m", "scale", "scale_ok",
                                                                                     "bounds")},
              "lane": mp.get("lane_msg"), "walls": mp.get("walls", []), "start": mp.get("start_pose", {}),
              "path": mp.get("path_xy"),
              "duration_s": R.get("duration_s")}
    return {"public": public, "car": car, "place": place, "R": R, "map": mp, "out": out}


# ------------------------------------------------------------------ 지도 정리(원본 벽 유지)
def clean_map(yaml_path: str, seed_xy, path_csv: Optional[str], direction: str, out_dir: str, name: str,
              open_m: float = 0.15, speck_m2: float = 0.06) -> dict:
    from PIL import Image
    from scipy import ndimage
    meta = yaml.safe_load(open(yaml_path))
    img_p = meta["image"] if os.path.isabs(meta["image"]) else os.path.join(os.path.dirname(yaml_path), meta["image"])
    img = np.flipud(np.array(Image.open(img_p).convert("L"), dtype=np.float32))
    res = float(meta["resolution"])
    org = [float(meta["origin"][0]), float(meta["origin"][1])]
    neg = int(meta.get("negate", 0))
    prob = img / 255.0 if neg else (255.0 - img) / 255.0
    occ = prob > float(meta.get("occupied_thresh", 0.65))
    free = prob < float(meta.get("free_thresh", 0.196))
    free &= ~occ
    k = max(1, int(round(open_m / res)))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    disk = xx * xx + yy * yy <= k * k
    Fo = ndimage.binary_opening(free, structure=disk)
    lab, n = ndimage.label(Fo)
    if n == 0:
        raise ValueError("지도에 빈칸이 없습니다")
    if seed_xy is not None:
        j = int((seed_xy[0] - org[0]) / res)
        i = int((seed_xy[1] - org[1]) / res)
        if not (0 <= i < lab.shape[0] and 0 <= j < lab.shape[1] and lab[i, j] > 0):
            pts = np.argwhere(lab > 0)
            q = int(np.argmin(np.hypot(pts[:, 0] - i, pts[:, 1] - j)))
            i, j = pts[q]
        comp = lab == lab[i, j]
    else:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        comp = lab == int(np.argmax(sizes))
    lane = ndimage.binary_dilation(comp, structure=np.ones((3, 3), bool), iterations=k + 1) & free
    lab2, _ = ndimage.label(lane)
    lane = lab2 == lab2[np.unravel_index(np.argmax(comp), comp.shape)] if comp.any() else lane
    holes = ndimage.binary_fill_holes(lane) & ~lane
    hl, nh = ndimage.label(holes)
    if nh:
        area = np.bincount(hl.ravel()) * res * res
        small = area < speck_m2
        small[0] = False
        lane |= small[hl]
    # 원본 격자 그대로 쓰기(차로 254, 원본 막힌 칸 0, 차로가 막힌 칸 없이 모름과 맞닿는 곳만 1칸 벽, 나머지 205)
    os.makedirs(out_dir, exist_ok=True)
    ii, jj = np.nonzero(lane)
    m = int(np.ceil(2.6 / res))
    i0, i1 = max(ii.min() - m, 0), min(ii.max() + m + 1, lane.shape[0])
    j0, j1 = max(jj.min() - m, 0), min(jj.max() + m + 1, lane.shape[1])
    L = lane[i0:i1, j0:j1]
    O = occ[i0:i1, j0:j1] & ~L
    rim = ndimage.binary_dilation(L, structure=np.ones((3, 3), bool)) & ~L & ~O
    out_img = np.full(L.shape, 205, np.uint8)
    out_img[O] = 0
    out_img[rim] = 0
    out_img[L] = 254
    o2 = (org[0] + j0 * res, org[1] + i0 * res)
    Image.fromarray(np.flipud(out_img)).save(os.path.join(out_dir, name + ".pgm"))
    with open(os.path.join(out_dir, name + ".yaml"), "w") as f:
        f.write(f"image: {name}.pgm\nresolution: {res}\norigin: [{o2[0]:.4f}, {o2[1]:.4f}, 0.0]\n"
                "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    hint = None
    path_xy = None
    if path_csv and os.path.isfile(path_csv):
        path_xy = np.loadtxt(path_csv, delimiter=",", comments="#")
        if path_xy.ndim == 2 and len(path_xy) > 10:
            hint = path_xy[:: max(1, len(path_xy) // 2000)]
    cl = HS.centerline(L, o2, res, hint=hint, direction=direction, fill_m2=1.0)
    if cl is None:
        raise ValueError("지도에서 도는 길을 찾지 못했습니다")
    np.savetxt(os.path.join(out_dir, name + "_centerline.csv"), HS.resample(cl, True, HS._length(cl) / 800),
               delimiter=",", header="x_m,y_m", comments="# ", fmt="%.4f")
    # 화면용: 차로 마스크(5 cm로), 윤곽
    f = max(1, int(round(0.05 / res)))
    Hc, Wc = L.shape[0] // f, L.shape[1] // f
    lane_c = L[:Hc * f, :Wc * f].reshape(Hc, f, Wc, f).mean((1, 3)) > 0.5
    occ_c = O[:Hc * f, :Wc * f].reshape(Hc, f, Wc, f).max((1, 3))
    # 화면용 벽: 차로에서 0.4 m 안의 막힌 칸 윤곽(스캔 벽 모양 그대로, 낮은 판으로 그림)
    from skimage.measure import find_contours
    near = ndimage.binary_dilation(L, iterations=max(1, int(round(0.4 / res)))) & (O | rim)
    walls = []
    for c_ in find_contours(np.pad(near.astype(np.float32), 1), 0.5):
        if len(c_) < 6:
            continue
        xy = np.stack([o2[0] + (c_[:, 1] - 0.5) * res, o2[1] + (c_[:, 0] - 0.5) * res], 1)
        walls.append({"xy": xy[::2].astype(np.float32), "closed": bool(np.linalg.norm(xy[0] - xy[-1]) < 2 * res)})
    t0 = cl[1] - cl[0]
    yaw = float(math.atan2(t0[1], t0[0]))
    start = {"x": float(cl[0, 0]), "y": float(cl[0, 1]), "yaw": yaw, "wl": 1.0, "wr": 1.0,
             "spawn_x": float(cl[0, 0]), "spawn_y": float(cl[0, 1]), "spawn_yaw": yaw}
    return {"ok": True, "yaml": os.path.join(out_dir, name + ".yaml"), "centerline": cl, "direction": direction,
            "walls": walls, "start_pose": start,
            "length_m": round(HS._length(cl), 1), "origin": o2, "res": res,
            "bounds": [float(o2[0]), float(o2[1]), float(o2[0] + L.shape[1] * res), float(o2[1] + L.shape[0] * res)],
            "lane_msg": {"data": lane_c.astype(np.uint8), "wall": occ_c.astype(np.uint8), "origin": [float(o2[0]), float(o2[1])],
                         "cell": float(res * f), "shape": [int(Hc), int(Wc)]},
            "path_xy": (path_xy[:: max(1, len(path_xy) // 800)].astype(np.float32) if path_xy is not None else None),
            "start": [float(cl[0, 0]), float(cl[0, 1])]}


# ------------------------------------------------------------------ 저장: 차 값
CAR_MAP = [  # (차 파일 키, bag 결과 경로, 단위, 설명)
    ("steering.servo_window", ("car", "steer_window"), "rad"),
    ("steering.trim", ("actuator", "steer_bias"), "rad"),
    ("drive.brake_max", ("vehicle", "a_brake"), "m/s^2"),
    ("drive.accel_max", ("vehicle", "a_max"), "m/s^2"),
    ("drive.power_speed", ("vehicle", "v_switch"), "m/s"),
    ("drive.erpm_gain", ("car", "erpm_gain"), "ERPM/(m/s)"),
    ("lidar.noise", ("lidar", "noise_std"), "m"),
]


def car_updates(car_cal: dict, bag_name: str) -> Dict[str, dict]:
    """bag 차 값 -> 차 파일 양 사전 {키: {v, u, src, status, lo/hi|err, ref, date}}. 값이 없거나 식별 안 된 것은 빼고,
    시뮬이 쓰지 않는 값(서보 창·ERPM)은 읽기 전용 줄 그대로 상태 not_applied를 지킨다."""
    out = {}
    today = _dt.date.today().isoformat()
    for key, (grp, k), unit in CAR_MAP:
        e = (car_cal.get(grp) or {}).get(k)
        if not e or e.get("value") is None or e.get("status") == "not_identified":
            continue
        v = e["value"]
        q = {"v": [float(x) for x in v] if isinstance(v, list) else float(v), "u": unit,
             "src": e.get("source", "measured") if e.get("source") in ("measured", "estimated", "spec", "assumed") else "measured",
             "status": e.get("status", "measured"), "ref": f"bag:{bag_name} ({e.get('how', '')})".strip(), "date": today}
        err = e.get("err")
        if isinstance(err, list) and len(err) == 2 and all(isinstance(x, (int, float)) for x in err):
            q["lo"], q["hi"] = float(err[0]), float(err[1])
        elif isinstance(err, (int, float)) and not isinstance(err, bool):
            q["err"] = float(err)
        elif q["src"] == "estimated":
            q["no_interval"] = True
        if key in ("steering.servo_window", "drive.erpm_gain"):
            q["status"] = "not_applied"
        out[key] = q
    return out


def diff_rows(base: dict, updates: Dict[str, dict]) -> List[dict]:
    from . import cars as CARS
    rows = []
    for key, q in updates.items():
        f = CARS.FIELDS[key]
        old = CARS._get(base, key) or {}
        ot = CARS.value_text(f, old) if old else "—"
        nt = CARS.value_text(f, q)
        if ot != nt:
            rows.append({"key": key, "label": f["label"], "old": ot, "new": nt})
    return rows


def save_car(base: dict, updates: Dict[str, dict], name: str, as_new: bool, bag_name: str) -> dict:
    """새 차(as_new) 또는 고른 차 덮어쓰기. 값의 출처는 bag의 것 그대로(손으로 고친 것이 아님)."""
    from . import cars as CARS
    existing = CARS.load_all()
    name = str(name or "").strip()
    if not name:
        raise LibraryError("차 이름이 비었습니다")
    if base.get("builtin") and not as_new:
        raise LibraryError("기본 차는 덮어쓸 수 없습니다. 새 차로 저장하십시오")
    doc = copy.deepcopy({k: v for k, v in base.items() if not k.startswith("_")})
    for key, q in updates.items():
        CARS._set(doc, key, dict(q))
    doc["name"] = name
    ident = "" if as_new else str(base.get("id") or "")
    for e in existing:
        if e["name"] == name and e["id"] != ident:
            raise LibraryError(f"같은 이름의 차가 있습니다: {name}")
    if not ident:
        b = CARS._slug(name)
        ident, k = b, 2
        ids = {e["id"] for e in existing}
        while ident in ids:
            ident = f"{b}-{k}"
            k += 1
        doc["created"] = round(time.time(), 1)
        doc["based_on"] = base.get("id")
        doc.pop("builtin", None)
        doc.pop("order", None)
    doc["id"] = ident
    doc["updated"] = round(time.time(), 1)
    doc["from_bag"] = bag_name
    CARS.validate(doc, ident)
    d = CARS.cars_dir()
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{ident}.car.yaml")
    CARS._write(path, doc)
    doc["_file"] = path
    return doc


def place_values(place_prof: dict, bag_name: str) -> dict:
    """장소 값 -> 코스에 딸릴 양 사전들(그립 하한 등). 시뮬 적용은 코어 제안(보고서)."""
    PL = place_prof.get("place") or {}
    out = {"from_bag": bag_name, "code": ((place_prof.get("_meta") or {}).get("place") or {}).get("code", "")}
    for k, label in (("mu_lower_from_ay", "grip_lower"), ("ay_max_held", "ay_max_held"), ("stiffness_sf", "front_stiffness"),
                     ("stiffness_sr", "rear_stiffness")):
        e = PL.get(k)
        if not e or e.get("value") is None:
            continue
        q = {"v": float(e["value"]), "u": e.get("unit", ""), "src": e.get("source", "measured"),
             "status": e.get("status", "measured"), "ref": f"bag:{bag_name} ({e.get('how', '')})"}
        err = e.get("err")
        if isinstance(err, list) and len(err) == 2 and all(isinstance(x, (int, float)) for x in err):
            q["lo"], q["hi"] = float(err[0]), float(err[1])
        out[label] = q
    return out


# ------------------------------------------------------------------ 서버 처리
class BagJobs:
    def __init__(self, srv):
        self.srv = srv
        self.job: Optional[BagJob] = None
        self.cid = None
        self._last_sent = 0.0

    def _status_msg(self) -> dict:
        if self.job is None:
            return P.msg("bag_status", state="idle")
        return P.msg("bag_status", **self.job.status())

    def handle(self, cid, m: dict) -> bool:
        op = m["op"]
        srv = self.srv
        if op == "bag_list":
            srv.send(P.msg("bag_list", items=list_bags()), cid)
        elif op == "bag_start":
            if self.job is not None and self.job.state == "running":
                raise LibraryError("이미 가져오는 중입니다")
            path = os.path.expanduser(str(m.get("path") or "").strip())
            self.job = BagJob(path)
            self.job.start()
            self.cid = cid
            srv.send(self._status_msg(), cid)
        elif op == "bag_status":
            srv.send(self._status_msg(), cid)
        elif op == "bag_cancel":
            if self.job is not None:
                self.job.cancel()
            self.job = None
            srv.send(self._status_msg(), cid)
        elif op == "bag_diff":
            from . import cars as CARS
            res = self._result()
            base = CARS.get(str(m.get("car") or ""))
            srv.send(P.msg("bag_diff", car=base["id"], name=base["name"], builtin=bool(base.get("builtin")),
                           rows=diff_rows(base, car_updates(res["car"], self.job.name))), cid)
        elif op == "bag_save":
            self._save(cid, m)
        else:
            return False
        return True

    def _result(self) -> dict:
        if self.job is None or self.job.state != "done" or self.job.result is None:
            raise LibraryError("가져온 bag이 없습니다")
        return self.job.result

    def _save(self, cid, m: dict) -> None:
        from . import cars as CARS
        from . import course_store as CST
        srv = self.srv
        res = self._result()
        bag = self.job.name
        out = {"course": None, "car": None}
        place = place_values(res["place"], bag) if m.get("place", True) else None
        cname = str(m.get("course_name") or "").strip()
        if cname:
            mp = res["map"]
            if not mp.get("ok"):
                raise LibraryError("이 bag에는 지도가 없습니다")
            saved = CST.save_scan(srv.lib, mp["yaml"], mp["centerline"], cname, mp["direction"], mp["start"],
                                  source={"bag": self.job.bag, "scale": mp.get("scale"), "scale_ok": mp.get("scale_ok"),
                                          "cleaning": "원본 벽 유지, 광선·잔점만 제거(open 0.15 m, 잔점 0.06 m²)"},
                                  place=place)
            out["course"] = {"id": saved["id"], "name": saved["name"]}
        cm = m.get("car") or {}
        if cm.get("mode") in ("new", "overwrite"):
            base = CARS.get(str(cm.get("id") or CARS.default()["id"]))
            doc = save_car(base, car_updates(res["car"], bag), str(cm.get("name") or base["name"]), cm["mode"] == "new", bag)
            out["car"] = {"id": doc["id"], "name": doc["name"]}
        print("TENTH_BAG_SAVED " + json.dumps(out, ensure_ascii=False), flush=True)
        srv.m4.reload()
        srv.send(P.msg(P.K_CATALOG, **srv.catalog, device=srv.device), cid)
        srv.send(srv.cars_message(), cid)
        srv.send(P.msg("bag_saved", **out), cid)

    def poll(self) -> None:
        j = self.job
        if j is None or j.state != "running":
            return
        changed = j.poll()
        now = time.time()
        if changed or now - self._last_sent > 1.0:
            self._last_sent = now
            self.srv.send(self._status_msg(), self.cid)
