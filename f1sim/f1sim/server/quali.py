"""예선 세션(M1): 엔진(감싼 실행기) + 규칙 채점 + 세션 시계(남은 시간, 상자 치우는 시각) + 기록 + 결과.

세션 구성(spec, 앱이 `session.start`로 보냄)
  course   코스 id                 driver  드라이버 id           exec  real | ideal | response
  physics  물리 프로필 id          rules   규칙 id               duration_s, remove_at_s
  boxes    {source: layout, id}(사람이 놓은 배치) | {source: random, seed, count}("무작위 #seed") | {source: none}
           M1의 {source: saved, index}는 무작위 #(index + 1)로 읽는다(시험 세트 은행의 배치 = 무작위로 뽑아 통과 판정된 것)

결과(`result`): 대회 채점 + 바퀴 표 + 접촉 목록 + 표기(실행 방식·물리 프로필·규칙) + 측정(배속·장치).
`/data/tenth/results/<id>.json`(결과)과 `<id>.steps.npz`(제어 주기마다의 기록: 독립 검산용, `verify.py`)를 쓴다.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from . import layouts as LY
from .library import DATA_ROOT, EXEC_NAMES, LIBRARY as LIBRARY_DIR, Library, LibraryError, exec_label_of
from .rules import QualiScorer, describe_rules

RESULTS = os.path.join(DATA_ROOT, "results")
#: (11-30) 세션 씨앗을 정하는 환경 변수(캡처·시험 도구가 서버에 줌: `tenth.py flow --seed`, `tenth.py test`)
SEED_ENV = "TENTH_SEED"


def _baseline_settings_path():
    """(새 저장소) 기준선의 코스별 튜닝 설정: library/baselines/baseline_settings.json을 먼저(없으면 학습 쪽 기본 자리)."""
    p = os.path.join(LIBRARY_DIR, "baselines", "baseline_settings.json")
    return p if os.path.isfile(p) else None


class SpecError(ValueError):
    pass


def session_seed(name: str, given: Any = None) -> int:
    """(11-30) 세션 씨앗(31비트): 구성의 seed(재현할 때) > 환경 변수 TENTH_SEED > 세션 이름과 시각(ns)에서 유도(sha256).
    한 세션의 무작위(시뮬 난수 = LiDAR 누락·IMU·오도메트리 잡음, 스캔 모형, 관측 지연, HYU_WS 위치 추정 오차)가 모두 이 값에서
    나온다 -- 결과 파일에 남기고, 같은 씨앗이면 같은 결과. 전에는 세션 이름이 정해지기 전에 뽑아 늘 0이었다.
    시뮬 난수 생성기는 실행기가 env를 만들 때 0으로 심으므로(`learn.common.make_env`), 세션을 만든 뒤 첫 판 전에 다시 심는다
    (`QualiSession.reseed`, '처음부터'마다)."""
    if given not in (None, ""):
        return int(given) & 0x7FFFFFFF
    env = os.environ.get(SEED_ENV, "").strip()
    if env:
        return int(env) & 0x7FFFFFFF
    h = hashlib.sha256(f"{name}|{time.time_ns()}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


class Progress:
    """코스 중심선 위 위치 s [m]를 연속으로 잰다. 시뮬레이터의 `s`는 한 주기에 1~2 m씩 튀는 곳이 있어(11-28 측정: 60 s에
    0.4 m 넘는 점프 65번) 랩 계시에 쓰지 않는다. 중심선을 5 cm로 다시 나누고, 직전 위치 앞뒤 3 m 안에서 선분에 투영한다."""

    def __init__(self, centerline, step: float = 0.05):
        cl = np.asarray(centerline, float)
        pts = np.vstack([cl, cl[:1]])
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        self.L = float(s[-1])
        n = max(16, int(round(self.L / step)))
        q = np.linspace(0.0, self.L, n, endpoint=False)
        self.xy = np.stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], 1)
        self.s = q
        self.n = n
        self.idx: Optional[int] = None
        self.win = int(math.ceil(3.0 / (self.L / n)))

    def locate(self, x: float, y: float) -> float:
        p = np.array([x, y])
        if self.idx is None:
            cand = np.arange(self.n)
        else:
            cand = (self.idx + np.arange(-self.win, self.win + 1)) % self.n
        a = self.xy[cand]
        b = self.xy[(cand + 1) % self.n]
        ab = b - a
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0.0, 1.0)
        proj = a + ab * t[:, None]
        d = np.linalg.norm(proj - p, axis=1)
        j = int(np.argmin(d))
        self.idx = int(cand[j])
        return float((self.s[self.idx] + t[j] * np.linalg.norm(ab[j])) % self.L)


def resolve_spec(lib: Library, spec: dict, formats: tuple = ("qualifier",)) -> dict:
    """앱이 보낸 구성을 자료와 맞춰 완성한다(없는 값은 기본값). 틀리면 한국어 문장으로 SpecError.
    formats: 이 세션이 달릴 수 있는 규칙 형식(예선 세션 = qualifier, 본선 세션(race.py) = head_to_head)."""
    try:
        course = lib.get("course", spec.get("course") or lib.courses[0]["id"])
        driver = lib.get("driver", spec.get("driver") or lib.drivers[0]["id"])
        rules = lib.get("rules", spec.get("rules") or lib.default("rules")["id"])
        physics = lib.get("physics", spec.get("physics") or lib.default("physics")["id"])
        # 차(M3): 차고의 차 자료. 구성에 car가 있거나 physics가 없으면 차를 쓴다(physics만 있으면 M1의 물리 프로필 길: 진단용)
        from . import cars as CARS
        use_car = bool(spec.get("car")) or not spec.get("physics")
        car = (CARS.get(str(spec["car"])) if spec.get("car") else CARS.default()) if use_car else None
    except LibraryError as exc:
        raise SpecError(str(exc)) from exc
    if car is not None:
        from . import cars as CARS
        chk = CARS.check_driver(car, driver)
        if chk["level"] == "no":
            raise SpecError(f"{driver['name']}는 {car['name']}로 달릴 수 없습니다: " + "; ".join(chk["reasons"]))
    if rules.get("format") not in formats:
        raise SpecError(f"'{rules['name']}'는 이 세션 형식으로 달릴 수 없습니다(형식 {rules.get('format')!r})")
    exec_mode = spec.get("exec", "real")
    if exec_mode not in ("real", "ideal", "response"):
        raise SpecError(f"실행 방식 {exec_mode!r}를 모릅니다(real, ideal, response)")
    # (12-01) 실차 방식의 추종기: track = 계획 추종(기본), map = MAP. 이상 실행·차의 응답에는 추종기가 없음
    from .engine import DEFAULT_FOLLOWER, FOLLOWERS
    follower = str(spec.get("follower") or DEFAULT_FOLLOWER)
    if follower not in FOLLOWERS:
        raise SpecError(f"추종기 {follower!r}를 모릅니다({', '.join(FOLLOWERS)})")
    dur = float(spec.get("duration_s") or rules["duration_s"]["v"])
    bx = dict(rules.get("boxes") or {})
    b = dict(spec.get("boxes") or {})
    lay = course.get("layouts") or {}
    can_random = bool(lay.get("saved") or lay.get("random"))
    source = b.get("source") or ("random" if can_random and int(bx.get("count", 0)) > 0 else "none")
    seed = int(b.get("seed", 1))
    if source == "saved":                                      # M1 구성: 은행 번호 -> 무작위 #(번호 + 1)
        source, seed = "random", int(b.get("index", 0)) + 1
    count = int(b.get("count", bx.get("count", 3)))
    if source == "random" and (not can_random or count <= 0):
        source = "none"
    blist = None
    if source == "list":                                       # (12-01) 주행 준비에서 직접 놓은 상자(저장 전)
        from .boxes import clean_box
        try:
            blist = [clean_box(x) for x in (b.get("list") or [])]
        except LibraryError as exc:
            raise SpecError(str(exc)) from exc
        if len(blist) > 18:
            raise SpecError("장애물은 18개까지 놓을 수 있습니다")
        count = len(blist)
        if not blist:
            source = "none"
    if source not in ("layout", "random", "none", "list"):
        raise SpecError(f"상자 배치 방식 {source!r}를 모릅니다")
    if source == "layout" and not b.get("id"):
        raise SpecError("고른 배치가 없습니다")
    rm = spec.get("remove_at_s", bx.get("remove_at_s"))
    rm = float(rm) if rm not in (None, "") else None
    # 추종기 설정(11-29 PM 진단): steer_table neutral(기본) = 조향표를 서보 이득 1·트림 0으로(이중 보정 없음) | car = 고치기 전
    # (진단·비교용). plan_limits trained(학습된 드라이버의 기본) = 드라이버가 학습한 차의 한계로 계획을 풂 | car = 이 차의 조향표·가감속 한계로
    steer_table = str(spec.get("steer_table") or "neutral")
    # 11-29 PM: 학습된 드라이버는 학습한 차의 한계로 계획을 푼다(정책 출력의 뜻은 학습 때의 한계에 묶여 있음). 기준선은 해당 없음
    plan_limits = str(spec.get("plan_limits") or ("trained" if driver.get("kind") == "learned" else "car"))
    if steer_table not in ("neutral", "car"):
        raise SpecError(f"조향표 {steer_table!r}를 모릅니다(neutral 또는 car)")
    if plan_limits not in ("car", "trained"):
        raise SpecError(f"계획 한계 {plan_limits!r}를 모릅니다(car 또는 trained)")
    return {"course": course, "driver": driver, "rules": rules, "physics": physics, "car": car, "exec": exec_mode,
            "follower": follower, "duration_s": dur, "boxes": dict({"source": source, "count": count, "seed": seed, "id": str(b.get("id") or "")},
                                             **({"list": blist, "name": str(b.get("name") or "")} if source == "list" else {})),
            "remove_at_s": rm if (rm is not None and source != "none" and rm < dur) else None,
            "steer_table": steer_table, "plan_limits": plan_limits,
            "seed": (int(spec["seed"]) if spec.get("seed") not in (None, "") else None)}


def resolve_boxes(lib: Library, course: dict, choice: dict, track) -> dict:
    """{boxes: [{x, y, yaw, w, d, h, on, off}], name, source}: 사람이 놓은 배치 또는 무작위 #번호.
    (11-30) 세션 준비 중이면 단계 "장애물 배치"와 그 줄의 값(상자 수)을 알린다(`stages.py`; 미리 보기에서는 아무것도 안 함)."""
    from . import stages as ST
    ST.step("boxes")
    out = _resolve_boxes(lib, course, choice, track)
    ST.value(ST.ROWS["boxes"], f"{len(out['boxes'])}개" if out["boxes"] else "없음")
    return out


def _resolve_boxes(lib: Library, course: dict, choice: dict, track) -> dict:
    from . import boxes as BX
    src = choice.get("source", "none")
    if src == "list":
        return {"boxes": [BX.clean_box(x) for x in (choice.get("list") or [])], "name": str(choice.get("name") or "직접 놓음"),
                "source": "list"}
    if src == "layout":
        doc = BX.load_layout(course["id"], choice["id"])
        return {"boxes": doc["boxes"], "name": doc["name"], "source": "layout", "id": doc["id"]}
    if src == "random":
        lay = course.get("layouts") or {}
        seed = max(1, int(choice.get("seed", 1)))
        n = int(choice.get("count", 3))
        if lay.get("saved") and LY.bank_count(lay["saved"]["bank"]) > 0:
            pieces = LY.bank_layout(lay["saved"]["bank"], seed - 1, n)
        elif lay.get("random"):
            pieces = LY.random_layout(track, lay["random"].get("refline", "centerline"), n, seed)
        else:
            pieces = []
        cat = LY.catalogue()
        out = []
        for p in pieces:
            dims = cat[int(p["sid"])]["dims"]
            out.append({"x": p["x"], "y": p["y"], "yaw": p["yaw"], "w": float(dims.get("width", cat[int(p["sid"])]["w"])),
                        "d": float(dims.get("depth", cat[int(p["sid"])]["d"])),
                        "h": float(dims.get("height", cat[int(p["sid"])]["h"])), "on": 0.0, "off": "rule"})
        return {"boxes": out, "name": f"무작위 #{seed}", "source": "random", "seed": seed}
    return {"boxes": [], "name": "없음", "source": "none"}


class Gate:
    """계시선: 코스를 가로지르는 선분(차로 양쪽 벽까지). 실제 대회의 계시 고리처럼 차의 위치가 선분을 지나는 순간을 잰다.
    중심선 투영(진행 거리)은 굽은 곳에서 튀므로(차가 중심선에서 멀면 투영이 한 주기에 1.5 m 넘게 뛴다) 쓰지 않는다."""

    def __init__(self, x: float, y: float, yaw: float, wl: float, wr: float):
        self.c = np.array([x, y], float)
        self.t = np.array([math.cos(yaw), math.sin(yaw)])
        self.n = np.array([-self.t[1], self.t[0]])
        self.wl, self.wr = float(wl), float(wr)

    def cross(self, p0, p1) -> Optional[tuple]:
        """(+1 앞으로 | -1 뒤로, 주기 안 비율 f) 또는 None."""
        d0 = float(np.dot(np.asarray(p0) - self.c, self.t))
        d1 = float(np.dot(np.asarray(p1) - self.c, self.t))
        if (d0 < 0.0) == (d1 < 0.0):
            return None
        f = -d0 / (d1 - d0)
        q = np.asarray(p0) + f * (np.asarray(p1) - np.asarray(p0))
        lat = float(np.dot(q - self.c, self.n))
        if not (-self.wr - 0.15 <= lat <= self.wl + 0.15):
            return None
        return (1 if d1 >= 0.0 else -1), f

    def as_dict(self, k: int, s_rel: float) -> dict:
        yaw = math.atan2(self.t[1], self.t[0])
        return {"k": k, "s": float(s_rel), "x": float(self.c[0]), "y": float(self.c[1]), "yaw": yaw,
                "wl": self.wl, "wr": self.wr}


def lane_half_widths(track, x: float, y: float, yaw: float, step: float = 0.01, max_w: float = 4.0):
    """(왼쪽, 오른쪽) 벽까지 거리 [m]: 그 점에서 진행 방향의 법선을 따라 막힌 칸을 만날 때까지."""
    occ = np.asarray(track.occupancy, bool)
    res = float(track.resolution)
    n = np.array([-math.sin(yaw), math.cos(yaw)])
    out = []
    for sign in (1.0, -1.0):
        w = 0.0
        while w < max_w:
            q = np.array([x, y]) + sign * (w + step) * n
            j = int(math.floor((q[0] - track.origin[0]) / res)); i = int(math.floor((q[1] - track.origin[1]) / res))
            if not (0 <= i < occ.shape[0] and 0 <= j < occ.shape[1]) or occ[i, j]:
                break
            w += step
        out.append(w)
    return out[0], out[1]


def gate_ok(track, x: float, y: float, yaw: float, max_half: float = 3.0) -> Optional[tuple]:
    """그 자리에 계시선을 놓을 수 있으면 (왼쪽, 오른쪽 폭): 선분 양끝이 모두 벽에 닿아야 한다(굽은 곳의 넓은 구석은 안 됨)."""
    wl, wr = lane_half_widths(track, x, y, yaw, max_w=max_half + 0.05)
    if wl >= max_half or wr >= max_half or wl + wr > 3.6:
        return None
    return wl, wr


def place_gate_s(track, target_s: float, box_s: List[float], behind: float, ahead: float, max_shift: float) -> Optional[float]:
    """target_s에서 가장 가까운, (1) 곧은 곳(앞뒤 1.5 m 방향 차이 < 15°) (2) 선분이 차로를 막는 곳
    (3) 상자가 [-behind, +ahead] m 안에 없는 곳의 중심선 s. 없으면 None."""
    cl = np.asarray(track.centerline, float)
    pts = np.vstack([cl, cl[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    sc = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(sc[-1])
    bs = np.asarray(box_s, float)

    def pose(sv):
        sv = sv % L
        j = int(np.searchsorted(sc, sv, side="right") - 1) % len(cl)
        a, b = pts[j], pts[j + 1]
        f = (sv - sc[j]) / max(seg[j], 1e-9)
        return a + f * (b - a), math.atan2(b[1] - a[1], b[0] - a[0])
    for k in range(int(max_shift / 0.25) + 1):
        for sv in ((target_s + k * 0.25), (target_s - k * 0.25)):
            if len(bs):
                d = (bs - sv + L / 2) % L - L / 2
                if ((d > -behind) & (d < ahead)).any():
                    continue
            (x, y), yaw = pose(sv)
            _, y1 = pose(sv - 1.5)
            _, y2 = pose(sv + 1.5)
            if abs((y2 - y1 + math.pi) % (2 * math.pi) - math.pi) > math.radians(15):
                continue
            if gate_ok(track, x, y, yaw) is None:
                continue
            return float(sv % L)
    return None


class QualiSession:
    def __init__(self, lib: Library, spec: dict, device: str, stage: Optional[Callable[[str, str], None]] = None,
                 courses=None):
        from .courses import Courses
        from . import boxes as BX
        self.lib = lib
        self.courses = courses or Courses(lib)
        self.spec_in = dict(spec)
        self.r = resolve_spec(lib, spec)
        self.stage = stage or (lambda a, b: None)
        r = self.r
        course, driver = r["course"], r["driver"]
        self.stage("layout", "상자 배치")
        track_for_layout = self.courses.track(course)
        lay = resolve_boxes(lib, course, r["boxes"], track_for_layout)
        self.layout = lay
        # 출발선(= 계시선): 코스의 고정 출발선(`courses.start_pose`). 배치가 출발 자리와 겹치면 검사가 막힘으로 알린다
        self.track0 = track_for_layout
        behind_m = float((r["rules"].get("start") or {}).get("behind_m", 1.0))
        self.start = self.courses.start(course, behind_m)
        self.start_s = float(self.start["s"])
        self.box_times = BX.resolve_times(lay["boxes"], r["remove_at_s"], r["duration_s"])
        self.alive = [BX.alive_at(b, 0.0) for b in self.box_times]
        try:
            self.box_check = self.courses.checker(course, behind_m).check(lay["boxes"]) if lay["boxes"] else \
                {"status": "ok", "problems": []}
        except Exception as exc:          # 검사는 표기용: 세션은 그대로 만든다
            self.box_check = {"status": "unknown", "problems": [], "error": str(exc)}
        # (11-30) 세션 이름과 씨앗은 세션을 만들기 전에(씨앗이 엔진·드라이버·감싸기 층에 들어감)
        self.id = time.strftime("%Y%m%d-%H%M%S") + f"-{driver['id']}"
        self.seed = session_seed(self.id, r["seed"])
        if driver["kind"] == "learned":
            ckpt = os.path.expanduser(driver["checkpoint"]["path"])
            ego = None
        else:
            # (새 저장소) 기준선의 바탕 저장 파일: 있으면 그것, 없으면 계약으로 만든 파일(`host.py`, 정책은 돌리지 않음)
            from . import host as HOST
            ckpt = HOST.resolve(driver.get("host_checkpoint"))
            bl = driver.get("baseline") or {}
            st = bl.get("setting") or {}
            opts = dict(bl.get("options") or {})          # 드라이버 파일에 적힌 설정(예: HYU_WS의 레이스 모드)
            if st.get("from") == "baseline_settings":
                from ..learn import baseline_settings as BS
                found = BS.lookup(st.get("track", ""), bl.get("kind", "ftg"), solo=bool(st.get("solo", True)),
                                  path=_baseline_settings_path())
                opts = dict((found or {}).get("options") or {})
            if bl.get("kind") == "hyu_ws":
                opts.setdefault("seed", self.seed)           # 위치 추정 오차 모형의 씨앗(본선 `race.baseline_ego`와 같음)
            ego = {"kind": bl.get("kind", "ftg"), "options": opts, "tuned": False}
        from . import stages as ST
        if not os.path.isfile(ckpt):
            ST.step("driver_file")           # (4차 설계) 실패를 드라이버 줄에: 준비 화면이 '드라이버 · 불러오지 못함 · 파일'
            raise SpecError(f"{driver['name']}: 저장 파일이 이 PC에 없습니다: {ckpt}")
        from .engine import Engine
        from . import cars as CARS
        ST.step("car")                                         # (11-30) 단계 알림: 차 자료 -> 시뮬 설정 값
        self.car_cfg, self.car_rt = None, {"obs_delay": {}}
        if r["car"] is not None:
            self.car_cfg, self.car_rt = CARS.compose(r["car"])
            self.car_fingerprint = CARS.fingerprint(self.car_cfg, self.car_rt)
        else:                                                  # 물리 프로필 길(진단용): 프로필이 넣는 값의 지문
            from ..profiles.loader import load_profile, overrides
            self.car_fingerprint = CARS.fingerprint(overrides(load_profile(r["physics"]["profile"]))[0], {}) \
                if r["physics"].get("profile") else CARS.fingerprint({}, {})
        self.stage("engine", "세션 만들기")
        from . import car_runtime as CRT
        with CRT.response_patch(self.car_rt):           # (M7-C) 차의 응답 방식: 속도 응답은 차 자료 값
            self.engine = Engine(ckpt=ckpt, track=course["track"], device=device, exec_mode=r["exec"], ego=ego,
                                 profile=None if r["car"] is not None else r["physics"].get("profile"),
                                 car_overrides=self.car_cfg, boxes=lay["boxes"],
                                 initial_alive=self.alive, start_behind_m=behind_m, start_xy=(self.start["x"], self.start["y"]),
                                 stage=self.stage, lut_neutral=r["steer_table"] == "neutral", plan_limits=r["plan_limits"],
                                 follower=r["follower"])
        self.start_s = float(self.engine.start_s)              # 시뮬 중심선의 s(계시선·구간선이 이것으로 놓인다)
        # (M6-S 3단계) 궤적을 내지 않는 드라이버(출력 = 조향·속도 직접: FTG 같은 기준선)는 '드라이버 궤적'을 보내지 않는다.
        # 전에는 명령(조향·속도)을 운동학 자전거로 1초 굴린 호(`driver_viz.command_arc`)가 궤적 자리에 그려져 벽을 뚫고
        # 지나갔다(flow_s2/07): 드라이버가 계획하지 않은 길. 실행기의 궤적 겹그림도 끈다(매 상태 프레임 FTG 설명을 다시 계산하지 않게).
        self.sends_plan = str((driver.get("output") or {}).get("kind", "plan")) != "direct"
        if not self.sends_plan:
            self.engine.worker._overlay["plan"] = False
        self.car_check, self.delay, self.car_runtime = None, None, None
        if r["car"] is not None:
            ST.step("car_apply")
            self._apply_car_after_build()
        self.stage("geometry", "코스 그리기")
        from . import course_geometry as CG
        dd = float((course.get("duct_diameter") or {}).get("v", 0.30))
        self.geom = CG.build(self.engine.track, duct_diameter=dd, n_sectors=int(course.get("sectors", 3)))
        self.L = Progress(self.engine.track.centerline).L
        # 구간 경계: 출발선부터 바퀴를 3등분(코스 기하의 구간 표시도 출발선 기준으로 다시 놓는다)
        nsec = int(course.get("sectors", 3))
        self.sector_s = []
        for k in range(1, nsec):
            want = (self.start_s + self.L * k / nsec) % self.L
            got = place_gate_s(self.track0, want, [], 0.0, 0.0, 5.0)
            self.sector_s.append(((got if got is not None else want) - self.start_s) % self.L)
        self.gates = self._gates()
        self.geom["sectors"] = [g.as_dict(k, ([0.0] + self.sector_s)[k]) for k, g in enumerate(self.gates)]
        self.boxes = [{"i": b["i"], "x": float(b["x"]), "y": float(b["y"]), "yaw": float(b["yaw"]), "w": float(b["w"]),
                       "d": float(b["d"]), "h": float(b["h"]), "cx": 0.0, "cy": 0.0, "on": float(b["on"]),
                       "off": b["off_t"], "style": "cardboard_box"} for b in self.box_times]
        self.check = self.engine.applied_check()
        # (M6-S 2단계) 3D LiDAR: 시뮬이 프레임마다 점 구름(세계 좌표)을 남기게 함 -> 상태 프레임 scans[0].pts3 (DESIGN_sensors.md)
        self.lidar3d = getattr(self.engine.sim.lidar, "elevations", None) is not None
        self._pts3_sent = -1
        if self.lidar3d:
            self.engine.sim.lidar.keep_points = True
        ST.step("restart")
        self.restart()

    def _apply_car_after_build(self) -> None:
        """차 값 중 세션을 만든 뒤에 덮이는 것을 되돌리고(학습된 드라이버의 실행기가 LiDAR 장착 위치를 학습 때 자리로 옮김),
        시뮬레이터가 실제로 가진 값을 다시 읽어 확인하고, 관측 쪽 지연(추론 + 스캔 수신)을 드라이버 감싸기 층에 넣는다.
        (M7-C) 스캔 모형(LiDAR 실측 잡음)과 실차 방식의 VESC 설정값 기울기도 여기서(`car_runtime.install`)."""
        from . import car_runtime as CRT
        from . import cars as CARS
        from . import obs_delay as OD
        eng = self.engine
        mx = (self.car_cfg.get("lidar") or {}).get("mount_x")
        if mx is not None and abs(float(eng.sim.P["mount_x"][0]) - float(mx)) > 1e-9:
            eng.env.cfg.lidar.mount_x = float(mx)
            eng.sim.params.set_all("mount_x", float(mx))
        self.car_check = CARS.applied_check(eng.sim, self.car_cfg)
        self.car_runtime = CRT.install(eng, self.car_rt, seed=self.seed)
        self.delay = OD.install(eng, (self.car_rt or {}).get("obs_delay") or {}, seed=self.seed)

    def _gates(self) -> List[Gate]:
        """계시선 0(출발·결승) + 구간 경계선들. 중심선 위 점에서 진행 방향에 수직, 양쪽 벽까지."""
        import torch
        tr = self.engine.sim.track
        out = []
        for srel in [0.0] + self.sector_s:
            xy, yaw = tr.pose_at_s(torch.tensor([(self.start_s + srel) % self.L], device=self.engine.sim.device),
                                   torch.zeros(1, dtype=torch.long, device=self.engine.sim.device))
            x, y, a = float(xy[0, 0]), float(xy[0, 1]), float(yaw[0])
            wl, wr = lane_half_widths(self.engine.track, x, y, a)
            out.append(Gate(x, y, a, wl, wr))
        return out

    # ------------------------------------------------------------------ 세션 시계
    def reseed(self) -> None:
        """(11-30) 세션의 난수를 모두 세션 씨앗의 처음으로: 시뮬 난수, 스캔 모형, 관측 지연. 세션을 만든 뒤 첫 판 전과 '처음부터'마다.
        (처음부터는 난수만 처음으로: 드라이버·지연 대기열의 상태는 이어지므로 첫 판과 비트까지 같지는 않다 -- 같은 결과는 같은
        씨앗으로 세션을 새로 만들 때)"""
        import torch
        sim = self.engine.sim
        sim.gen.manual_seed(int(self.seed))
        torch.manual_seed(int(self.seed))
        from . import car_runtime as CRT
        CRT.reseed(self.engine, self.seed)
        if self.delay is not None:
            self.delay.s.rng = np.random.default_rng(int(self.seed))

    def restart(self) -> None:
        from . import boxes as BX
        self.reseed()
        self.alive = [BX.alive_at(b, 0.0) for b in self.box_times]
        self.engine.initial_alive = list(self.alive)
        self.engine.reset()
        self.prog = Progress(self.engine.track.centerline)
        self.engine.last["s"] = self.prog.locate(self.engine.last["x"], self.engine.last["y"])
        self.scorer = QualiScorer(self.r["rules"], self.L, self.sector_s)
        self.events: List[dict] = []
        self.done = False
        self.removed_at: Optional[float] = None
        self.prev = self.engine.last
        self.log: Dict[str, list] = {k: [] for k in ("t", "x", "y", "yaw", "v", "steer", "cmd_steer", "cmd_v", "s",
                                                     "lap_sim", "counts", "c_kind", "c_sev", "boxes_on")}
        self._log(self.prev)
        self.wall_steps: List[float] = []
        self.sectors_passed = 0          # 이번 바퀴에 지난 구간 경계선 수(바퀴는 모든 경계를 지나야 인정)
        self.spins: List[dict] = []      # 스핀(접촉과 따로): 미끄럼각 |atan2(vy, |vx|)| > 45°이고 속력 > 1 m/s
        self._spin_last_t = -1e9         # 마지막으로 스핀 조건이 참이던 시각(1 s 넘게 끊겨야 새 스핀)

    def _log(self, st: dict) -> None:
        for k in self.log:
            if k == "boxes_on":
                self.log[k].append(bool(self.engine.boxes_on))
            elif k == "counts":
                self.log[k].append(np.asarray(st["counts"], np.float32))
            else:
                self.log[k].append(st[k])

    @property
    def t(self) -> float:
        return float(self.engine.last["t"])

    def t_left(self) -> float:
        return max(0.0, self.r["duration_s"] - self.t)

    def step(self) -> List[dict]:
        """한 제어 주기. 새 사건 목록(랩·구간·접촉·상자 치움·끝)을 돌려준다."""
        if self.done:
            return []
        evs: List[dict] = []
        if self.box_times:
            from . import boxes as BX
            want = [BX.alive_at(b, self.t) for b in self.box_times]
            # 놓일 자리에 차가 있으면 차가 비킬 때까지 기다린다(차 안에 상자가 생기지 않게)
            x, y = self.engine.last["x"], self.engine.last["y"]
            for j, b in enumerate(self.box_times):
                if want[j] and not self.alive[j] and math.hypot(b["x"] - x, b["y"] - y) < 0.6:
                    want[j] = False
            if want != self.alive:
                went_off = [j for j in range(len(want)) if self.alive[j] and not want[j]]
                came_on = [j for j in range(len(want)) if want[j] and not self.alive[j]]
                self.engine.set_alive(want)
                self.alive = want
                for j in came_on:
                    evs.append({"type": "box_on", "t": self.t, "i": j})
                for j in went_off:
                    evs.append({"type": "box_off", "t": self.t, "i": j})
                if went_off:
                    self.removed_at = self.t
                    evs.append({"type": "boxes_removed", "t": self.t, "n": len(went_off), "left": sum(want)})
        a = time.perf_counter()
        prev = self.engine.last
        st = self.engine.step()
        st["s"] = self.prog.locate(st["x"], st["y"])
        self.wall_steps.append(time.perf_counter() - a)
        dt = st["t"] - prev["t"]
        # 계시선 통과: 차 위치(무게중심)가 이번 주기에 지난 선. 통과 시각 = 주기 안에서 선형 보간
        p0, p1 = (prev["x"], prev["y"]), (st["x"], st["y"])
        hits = []
        for k, g in enumerate(self.gates):
            c = g.cross(p0, p1)
            if c is not None and c[0] > 0:
                hits.append((c[1], k))
        for f, k in sorted(hits):
            tc = prev["t"] + f * dt
            if k == 0:
                if self.scorer.t_lap0 is None:
                    self.scorer.on_cross(tc, self.engine.boxes_on)
                    self.sectors_passed = 0
                    evs.append({"type": "timing_start", "t": tc})
                elif self.sectors_passed >= len(self.sector_s):
                    done = self.scorer.on_cross(tc, self.engine.boxes_on)
                    self.sectors_passed = 0
                    lv = self.scorer.live()
                    evs.append({"type": "lap", "t": tc, "lap": done.n, "time": done.time, "clean": done.clean(self.scorer.breaks_on),
                                "contacts": done.contacts, "hard": done.hard, "sectors": done.sectors,
                                "is_best": abs(done.time - (self.scorer.best_lap or -1)) < 1e-9,
                                "clean_streak": lv["clean_streak"], "best_streak": lv["best_streak"]})
            elif self.scorer.t_lap0 is not None and k == self.sectors_passed + 1:
                v = self.scorer.on_sector(tc)
                self.sectors_passed = k
                if v is not None:
                    best = self.scorer.best_sectors[k - 1] if k - 1 < len(self.scorer.best_sectors) else None
                    evs.append({"type": "sector", "t": tc, "sector": k, "time": v, "best": best})
        # 접촉: 이번 주기에 새로 시작된 것(종류별 세기: 이번 주기의 가장 센 접촉)
        new = st["new"]
        for j, kind in enumerate((1, 2, 3)):
            for _ in range(int(round(new[j]))):
                ev = self.scorer.on_contact(st["t"], kind, float(st["c_sev"]), float(st["c_x"]) or st["x"],
                                            float(st["c_y"]) or st["y"], float(self.sector_s[self.sectors_passed - 1]) if self.sectors_passed else 0.0)
                evs.append(dict(ev, type="contact"))
        ev_spin = self._spin_check(st)
        if ev_spin is not None:
            evs.append(ev_spin)
        self._log(st)
        if self.t >= self.r["duration_s"] - 1e-9:
            self.done = True
            evs.append({"type": "session_end", "t": self.t})
        self.events += evs
        return evs

    SPIN_BETA_DEG = 45.0
    SPIN_MIN_SPEED = 1.0
    SPIN_GAP_S = 1.0

    @staticmethod
    def slip_deg(vx: float, vy: float) -> float:
        """차체 미끄럼각 [°]: 진행 방향과 차체 앞방향 사이(저속에서 튀지 않게 |vx|는 0.3 m/s 아래로 내리지 않음)"""
        return math.degrees(math.atan2(vy, max(abs(vx), 0.3)))

    def _spin_check(self, st: dict) -> Optional[dict]:
        """스핀 사건(11-29 PM 진단과 같은 기준): 미끄럼각 > 45°이고 속력 > 1 m/s. 조건이 1 s 넘게 끊긴 뒤 다시 참이면 새 스핀."""
        beta = self.slip_deg(float(st["v"]), float(st["vy"]))
        sp = math.hypot(float(st["v"]), float(st["vy"]))
        if abs(beta) <= self.SPIN_BETA_DEG or sp <= self.SPIN_MIN_SPEED:
            return None
        new = st["t"] - self._spin_last_t >= self.SPIN_GAP_S
        self._spin_last_t = st["t"]
        if not new:
            return None
        lap = len(self.scorer.laps) + 1 if self.scorer.t_lap0 is not None else 0
        sp_ = {"t": float(st["t"]), "x": float(st["x"]), "y": float(st["y"]), "beta_deg": round(beta, 1),
               "speed": round(sp, 2), "lap": lap}
        self.spins.append(sp_)
        return dict(sp_, type="spin", n=len(self.spins))

    # ------------------------------------------------------------------ 앱에 보낼 것
    def labels(self) -> dict:
        r = self.r
        drv = r["driver"]
        exec_label = exec_label_of(r["exec"], r["follower"]) if drv["kind"] == "learned" else "직접 명령"
        return {"course": r["course"]["name"], "driver": drv["name"], "driver_kind": drv["kind"],
                "driver_summary": drv.get("summary", ""), "exec": r["exec"], "exec_label": exec_label,
                "follower": r["follower"] if (r["exec"] == "real" and drv["kind"] == "learned") else "",
                "physics": r["physics"]["name"] if r["car"] is None else "",
                "car": r["car"]["name"] if r["car"] is not None else r["physics"].get("car_label", r["physics"]["name"]),
                "car_id": r["car"]["id"] if r["car"] is not None else "",
                "plan_limits": {"trained": "학습한 차", "car": "이 차"}[r["plan_limits"]] if drv["kind"] == "learned" else "",
                "steer_table": "서보 보정 없음" if r["steer_table"] == "neutral" else "서보 보정 두 번(고치기 전)",
                "rules": r["rules"]["name"], "rules_short": r["rules"].get("short", ""),
                "rules_line": describe_rules(r["rules"], r["duration_s"], len(self.boxes), r["remove_at_s"]),
                "layout": self.layout.get("name", ""), "layout_status": self.box_check.get("status", "ok"),
                "walls": "매끄러운 판" if self.engine.facts()["walls"] == "smooth" else "격자"}

    def session_message(self) -> dict:
        r = self.r
        ticks = sorted({round(float(b["off"]), 3) for b in self.boxes if b.get("off") is not None})
        return {"id": self.id, "labels": self.labels(), "duration_s": r["duration_s"], "remove_at_s": r["remove_at_s"],
                "remove_ticks": ticks, "box_check": self.box_check, "boxes": self.boxes, "scoring": r["rules"].get("scoring", []), "clean_lap": r["rules"].get("clean_lap", {}),
                "facts": dict(self.engine.facts(), car_check=self.car_check, obs_delay=self.delay_info(),
                              car_runtime=self.car_runtime_info()),
                "physics_check": self.check,
                "detail": {"driver": {"run": (r["driver"].get("checkpoint") or {}).get("run", ""),
                                      "update": (r["driver"].get("checkpoint") or {}).get("update"),
                                      "path": os.path.expanduser((r["driver"].get("checkpoint") or {}).get("path", "")
                                                                 or r["driver"].get("host_checkpoint", ""))},
                           "course_track": r["course"]["track"], "profile": r["physics"].get("profile"),
                           "rules_file": r["rules"].get("_file")},
                "spec": {"course": r["course"]["id"], "driver": r["driver"]["id"], "rules": r["rules"]["id"],
                         "physics": r["physics"]["id"], "car": r["car"]["id"] if r["car"] is not None else None,
                         "exec": r["exec"], "follower": r["follower"], "duration_s": r["duration_s"],
                         "remove_at_s": r["remove_at_s"], "boxes": r["boxes"], "steer_table": r["steer_table"],
                         "plan_limits": r["plan_limits"], "seed": int(self.seed)},
                "car_fingerprint": self.car_fingerprint}

    def car_runtime_info(self) -> Optional[dict]:
        """(M7-C) 세션에 넣은 차 자료의 실행 쪽 값: 스캔 모형을 붙인 곳, VESC 설정값 기울기(실차 방식)"""
        from . import car_runtime as CRT
        return CRT.describe(getattr(self, "car_runtime", None))

    def delay_info(self) -> dict:
        """관측 쪽 지연: 차 자료의 값(ms)과 실제로 넣은 것(드라이버 감싸기 층의 기록)"""
        rt = {k: [round(1000 * v[0], 2), round(1000 * v[1], 2)] for k, v in ((self.car_rt or {}).get("obs_delay") or {}).items()}
        return {"car_ms": rt, "installed": self.delay.stats() if self.delay is not None else None}

    def start_message(self) -> dict:
        g = self.gates[0]
        return {"x": float(g.c[0]), "y": float(g.c[1]), "yaw": float(math.atan2(g.t[1], g.t[0])), "wl": g.wl, "wr": g.wr}

    def track_message(self) -> dict:
        g = self.geom
        tr = self.engine.track
        cl = np.asarray(tr.centerline, np.float32)
        lp = self.engine.sim.cfg.lidar
        vp = self.engine.sim.cfg.vehicle
        a, b = cl[0], cl[1]
        return {"name": self.r["course"]["name"], "course": self.r["course"]["id"], "length_m": float(self.L),
                "hoses": g["hoses"], "walls_poly": g["walls"], "outline": g["outline"], "lane": g["lane"],
                "blocks": g.get("blocks", []),
                "sectors": g["sectors"], "duct_diameter": g["duct_diameter"], "duct_height": float(tr.duct_height),
                "centerline": cl, "bounds": g["content_bounds"],
                "start": self.start_message(),
                "lidar": self.lidar_meta(),
                "car": {"length": float(vp.length), "width": float(vp.width), "wheelbase": float(vp.lf + vp.lr),
                        "lr": float(vp.lr)},
                "boxes": self.boxes, "control_rate": float(1.0 / self.engine.sim.control_dt)}

    def car_state(self, snap: Optional[dict] = None) -> dict:
        st = self.engine.last
        lv = self.scorer.live()
        lap_t = (st["t"] - self.scorer.t_lap0) if self.scorer.t_lap0 is not None else None
        sec_t = (st["t"] - self.scorer.t_sector0) if self.scorer.t_sector0 is not None else None
        c = {"id": 0, "x": st["x"], "y": st["y"], "yaw": st["yaw"], "v": st["v"], "vy": st["vy"], "wz": st["wz"],
             "steer": st["steer"], "cmd_steer": st["cmd_steer"], "cmd_v": st["cmd_v"], "ax": st["ax"], "ay": st["ay"],
             "s": st["s"], "lap": lv["laps"], "lap_t": lap_t, "sector_t": sec_t, "sector": len(lv["cur_sectors"]) + 1,
             "last_lap": lv["last_lap"], "best_lap": lv["best_lap"], "clean_streak": lv["clean_streak"],
             "best_streak": lv["best_streak"], "cur_clean": lv["cur_clean"], "contacts": lv["contacts_total"],
             "contact": int(st["c_kind"]) > 0, "cur_sectors": lv["cur_sectors"], "best_sectors": lv["best_sectors"],
             "driver": self.r["driver"]["id"],
             # 실제 속력(차체 앞방향 성분 v가 아님: 옆으로 미끄러지는 차는 v가 0 근처) · 미끄럼각 · 스핀 수
             "speed": math.hypot(float(st["v"]), float(st["vy"])), "slip_deg": self.slip_deg(float(st["v"]), float(st["vy"])),
             "spins": len(self.spins)}
        # 바퀴 둘레 속도 [m/s](앱이 바퀴를 굴린다): 앞 = 굴러가는 바퀴, 뒤 = 시뮬의 뒤축 회전체(헛돎·잠김 포함)
        c["wf"], c["wr"] = self.engine.wheel_speeds(st)
        if snap is not None:
            # 차체 자세 [rad](시뮬의 스프링 위 질량: 선회 바깥으로 롤, 가속 때 뒤로 앉음, 제동 때 앞으로 숙임)
            c["roll"] = float(np.asarray(snap.get("roll", [0.0]))[0])
            c["pitch"] = float(np.asarray(snap.get("pitch", [0.0]))[0])
        return c

    def lidar_meta(self) -> dict:
        """앱이 빔 방향을 만드는 머리(M6-S): 각도는 시뮬이 실제로 쏘는 것(`Simulator.scan_meta`) -- 360° 기종은 −π에서 2π/n
        간격(마지막 빔이 첫 빔의 한 칸 앞), 부채꼴 기종은 −fov/2 ~ +fov/2를 n−1 칸. 앱이 fov/(n−1)로 다시 셈하지 않게."""
        sim = self.engine.sim
        lp = sim.cfg.lidar
        meta = sim.scan_meta()
        occ = getattr(lp, "occlusion", ()) or ()
        return {"n": int(lp.n_beams), "fov": float(lp.fov), "angle_min": float(meta["angle_min"]),
                "angle_increment": float(meta["angle_increment"]), "range_max": float(lp.range_max),
                "mount": [float(sim.P["mount_x"][0]), float(lp.mount_y), float(sim.P["mount_z"][0])],
                "rate": float(lp.rate), "scan_time": float(meta["scan_time"]),
                "occlusion": [[float(a), float(b)] for a, b in occ],
                # (M6-S 2단계) 2d | 3d. 3d면 세로 시야 [rad]·주사 방식·채널(레이저) 수: 점은 상태 프레임의 pts3로 옴
                "kind": str(getattr(lp, "kind", "2d")),
                "fov_v": [float(getattr(lp, "fov_v_min", 0.0)), float(getattr(lp, "fov_v_max", 0.0))],
                "pattern": str(getattr(lp, "pattern", "rotating")), "channels": int(getattr(lp, "channels", 1))}

    def _frame_poses(self, P_: dict):
        """(M6-S) 센서 시계(`LidarParams.sensor_clock`, 주기 < 제어 주기): 스캔은 프레임이 끝날 때만 새로 생기고 그 사이는
        유지된다. 유지된 거리를 지금 차 자세에서 그리면 점이 차를 따라 미끄러지다 프레임마다 되돌아간다. 그래서 그 프레임의
        자세를 보낸다: 마지막 빔 때(나이 `scan_age` 전)와 첫 빔 때(그보다 time_frac[0] × 주기 전)의 차 자세를 시뮬의 자세 기록
        (`pose_hist`, [0] = 지금)에서 보간. 앱은 빔 i를 두 자세 사이 i/(n−1)에서 그린다(빔이 쏜 자리). 시계가 없으면 None."""
        sim = self.engine.sim
        if not getattr(sim, "scan_clock", False):
            return None
        import torch
        v = torch.cat([sim.pose_hist[0].reshape(-1), sim.scan_age[:1].to(sim.pose_hist.dtype)]).cpu().numpy()
        ph, age = v[:-1].reshape(-1, 3), float(v[-1])
        dt = float(sim.control_dt)
        tf0 = getattr(self, "_scan_tf0", None)
        if tf0 is None:                                  # 첫 빔의 발사 시각 비율(고정값): 한 번만 읽음
            tf0 = self._scan_tf0 = float(sim.lidar.time_frac[0]) if sim.cfg.lidar.motion_distortion else 0.0

        def at(a: float):
            j = max(a, 0.0) / dt
            j0 = int(min(max(math.floor(j), 0), ph.shape[0] - 2))
            f = min(max(j - j0, 0.0), 1.0)
            p0, p1 = ph[j0], ph[j0 + 1]
            dyaw = (float(p1[2]) - float(p0[2]) + math.pi) % (2 * math.pi) - math.pi
            return float(p0[0]) + f * (float(p1[0]) - float(p0[0])), float(p0[1]) + f * (float(p1[1]) - float(p0[1])), \
                float(p0[2]) + f * dyaw

        mx, my, myaw = float(P_.get("mount_x", 0.0)), float(P_.get("mount_y", 0.0)), float(P_.get("mount_yaw", 0.0))

        def sensor(p):
            x, y, yaw = p
            return [x + mx * math.cos(yaw) - my * math.sin(yaw), y + mx * math.sin(yaw) + my * math.cos(yaw), yaw + myaw]

        return sensor(at(age)), sensor(at(age + tf0 * float(sim.scan_T))), age

    def scan_message(self, snap: dict) -> dict:
        P_ = snap.get("P") or {}
        x, y, yaw = self.engine.last["x"], self.engine.last["y"], self.engine.last["yaw"]
        mx, my = float(P_.get("mount_x", 0.0)), float(P_.get("mount_y", 0.0))
        sx = x + mx * math.cos(yaw) - my * math.sin(yaw)
        sy = y + mx * math.sin(yaw) + my * math.cos(yaw)
        rng = np.asarray(snap["scan"], np.float32)
        rng = np.where(np.isfinite(rng), rng, 0.0).astype(np.float32)
        msg = {"car": 0, "pose": [sx, sy, yaw + float(P_.get("mount_yaw", 0.0))], "ranges": rng,
               "hit": np.asarray(snap["scan_type"]).astype(np.uint8)}
        fp = self._frame_poses(P_)
        if fp is not None:
            # 프레임 자세(끝 = 마지막 빔, pose0 = 첫 빔)와 프레임이 끝난 시뮬 시각(앱은 이것이 바뀔 때만 점을 다시 만든다)
            msg["pose"], msg["pose0"] = fp[0], fp[1]
            msg["t_frame"] = round(self.t - fp[2], 6)
        if getattr(self, "lidar3d", False):   # (M6-S 2단계) 3D: ranges/hit는 빔 표 순서(2D 부채꼴 아님) -> 앱은 pts3를 그림
            msg["kind"] = "3d"
            msg.update(self.points3(rng))
        return msg

    PTS3_MAX = 20000

    def points3(self, rng: Optional[np.ndarray] = None) -> dict:
        """(M6-S 2단계) 3D LiDAR의 가장 새 프레임 점 구름. pts3 = float32 (n, 3) 세계 좌표 [m] x, y, z(바닥 0), 반환 없는 빔은 뺌,
        n <= PTS3_MAX(넘으면 고르게 솎음). pts3_new = 지난 상태 프레임 뒤 새 센서 프레임이 들어왔는가(10 Hz 센서면 대략 4번에 한 번).
        rng = 이 프레임의 거리(빔 표 순서, 상태 프레임의 scan): 반환 없음 값(`dropout_value` 65.533 m)이 거리 한계 안인 기종
        (OS1-32 90 m 등)에서는 `Lidar.last_valid`가 사각·빠짐 빔을 걸러내지 못해 65.5 m 밖(바닥 아래) 점으로 남았다 -> 그 값의
        빔을 뺀다(3단계 흐름에서 OS1-32 프레임마다 24576점 중 절반 넘게 솎이던 원인)."""
        lid = self.engine.sim.lidar
        pts, val = lid.last_points, lid.last_valid
        if pts is None:
            arr = np.zeros((0, 3), np.float32)
        else:
            m = val[0]
            dv = getattr(self, "_dropout_v", None)
            if dv is None:
                P_ = self.engine.sim.P
                dv = self._dropout_v = float(P_["dropout_value"][0]) if "dropout_value" in P_ else float("nan")
            if rng is not None and math.isfinite(dv) and dv < float(self.engine.sim.cfg.lidar.range_max) \
                    and np.asarray(rng).shape[0] == int(m.shape[0]):
                import torch
                m = m & torch.as_tensor(np.abs(np.asarray(rng, np.float32) - np.float32(dv)) > 1e-3, device=m.device)
            p = pts[0][m]
            n = int(p.shape[0])
            if n > self.PTS3_MAX:
                p = p[::-(-n // self.PTS3_MAX)]
            arr = p.float().cpu().numpy().astype(np.float32).reshape(-1, 3)
        new = lid.frame_count != self._pts3_sent
        self._pts3_sent = lid.frame_count
        return {"pts3": arr, "pts3_new": bool(new)}

    def plan_message(self, snap: dict) -> Optional[np.ndarray]:
        p = snap.get("plan")
        if p is None or not getattr(self, "sends_plan", True):
            return None
        return np.asarray(p, np.float32)

    # ------------------------------------------------------------------ 결과
    def result(self, measured: Optional[dict] = None) -> dict:
        res = self.scorer.result()
        r = self.r
        out = {"schema": "tenth.result/1", "id": self.id, "format": "qualifier", "time_base": "sim",
               "finished": bool(self.done), "t_end": self.t, "labels": self.labels(), "spec": self.session_message()["spec"],
               "detail": self.session_message()["detail"], "boxes": self.boxes, "remove_at_s": r["remove_at_s"],
               "removed_at": self.removed_at, "duration_s": r["duration_s"], "physics_check": self.check,
               "remove_ticks": self.session_message()["remove_ticks"], "box_check": self.box_check,
               "track_xy": self._track_xy(),
               "facts": self.engine.facts(), "scoring": r["rules"].get("scoring", []), "measured": measured or {},
               "seed": int(self.seed), "car_fingerprint": self.car_fingerprint}
        out.update(res)
        # 스핀(접촉과 따로 셈): 세션 전체와 바퀴마다
        out["spins"] = len(self.spins)
        out["spin_list"] = list(self.spins)
        for lp in out.get("laps") or []:
            lp["spins"] = sum(1 for x in self.spins if x["lap"] == lp["n"])
        return out

    def _track_xy(self) -> dict:
        """달린 선(바퀴 기록 화면): 0.1 s마다 x, y와 그때의 바퀴 번호(계시 전 0)."""
        t = np.asarray(self.log["t"], float)
        if len(t) == 0:
            return {"t": [], "x": [], "y": [], "lap": []}
        k = max(1, int(round(0.1 / max(float(self.engine.sim.control_dt), 1e-3))))
        idx = np.arange(0, len(t), k)
        laps = np.zeros(len(t), np.int32)
        for lp in self.scorer.laps:
            laps[(t >= lp.t_start) & (t < lp.t_end)] = lp.n
        if self.scorer.t_lap0 is not None:
            laps[t >= self.scorer.t_lap0] = np.where(laps[t >= self.scorer.t_lap0] == 0, len(self.scorer.laps) + 1,
                                                     laps[t >= self.scorer.t_lap0])
        return {"t": np.round(t[idx], 2).tolist(), "x": np.round(np.asarray(self.log["x"])[idx], 3).tolist(),
                "y": np.round(np.asarray(self.log["y"])[idx], 3).tolist(), "lap": laps[idx].tolist()}

    def save(self, result: dict) -> Dict[str, str]:
        os.makedirs(RESULTS, exist_ok=True)
        base = os.path.join(RESULTS, self.id)
        with open(base + ".json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1, default=_json_default)
        np.savez_compressed(base + ".steps.npz", dt=np.array(float(self.engine.sim.control_dt)), L=np.array(self.L),
                            **{k: np.asarray(v) for k, v in self.log.items()},
                            sector_s=np.asarray(self.sector_s, float), start_s=np.array(self.start_s),
                            gate0=np.array([*self.gates[0].c, math.atan2(self.gates[0].t[1], self.gates[0].t[0]), self.gates[0].wl, self.gates[0].wr]),
                            track=np.array(self.r["course"]["track"]))
        return {"json": base + ".json", "steps": base + ".steps.npz"}

    def close(self) -> None:
        self.engine.close()


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)
