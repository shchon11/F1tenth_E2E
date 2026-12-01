"""본선(두 대)의 행마다 드라이버(M7-X, 11-30): 학습된 드라이버마다 자기 정책 실행기(자기 관측 계약·기억·계획 형식)를 공유 시뮬의
자기 행에 하나씩, 차마다 자기 조향표(MAP)와 계획 한계.

왜 이 층인가: 실행기(`viewer.sim_worker.build_session`)는 저장 파일 하나로 env 하나를 짓고, 그 정책 실행기
(`learn.plan_policy.PlanRunner`)가 env의 모든 학습 행(`env.learner_ids`)을 한 번에 몬다. 본선의 두 행은 모두 학습 행(상대 슬롯
`self`, engine.py 5.)이라 저장 파일이 다른 두 드라이버(scan31b u475 대 hs43b u900, 같은 실행의 새 저장 대 옛 저장)는 한 실행기로
몰 수 없었고 race.py가 거절했다. 여기서는:

- `RowView`: env를 감싸 `learner_ids`만 그 행으로 보이게 한다(나머지 읽기·쓰기는 env 그대로). 실행기는 이것으로 자기 행만의
  관측을 짓는다(`PlanObs`/`PlanObs2`/`PlanObs3`: 그 행의 스캔·IMU·자기 직전 계획·자기 기억, 저장 파일의 센서 모형까지) --
  코어(learn/)는 그대로 쓴다. 상대 차의 참 위치는 어느 실행기에도 가지 않는다(자기 스캔으로만 본다).
- `PolicyRows`: 행마다 실행기를 차례로 부르는 실행기 자리(세션의 act_fn). 두 실행기의 계획 표(`kk`, `vv` = env.ext_plan_kv)는
  한 벌을 나눠 쓴다(각자 자기 행만 쓴다 -- 따로 두면 나중 실행기가 env.ext_plan_kv를 자기 표로 바꿔 앞 행의 계획이 0이 된다).
- `RowLUT`: MAP 조향표를 행마다(차 B의 행은 차 B의 명목값으로 만든 표를, 차 B의 명목 마찰 기준 그립 단계로 읽는다).
- `TrackerView`: 실행기가 계획 한계(`plan_steps.Limits.from_nominal`)를 만들 때 읽는 명목값·조향표를 그 차의 것으로.

같은 env에 두 저장 파일이 들어가려면 env 쪽 계약이 같아야 한다(관측은 행마다 따로 짓지만, 계획을 따르는 길 -- 계획 형식 tw,
결정 주기, MAP 추종기 설정, 빔 수 -- 은 env 하나가 정한다). `pair_problems`가 그것을 견주고, 다르면 이유를 문장으로.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

#: 조향표에 들어가는 값의 무리(`randomization.ParamSet.group_of`): 차체·타이어·구동·조향·속도 보정. LiDAR·IMU 값만 다르면 표는 같다
LUT_GROUPS = ("vehicle", "actuator", "odom")

_CK_CACHE: Dict[Tuple[str, float, int], dict] = {}


# ------------------------------------------------------------------ 저장 파일 읽기(구성 검사용)
def ck_info(path: str) -> dict:
    """저장 파일의 종류와 env 쪽 계약(가중치는 읽지 않음, 파일 크기·시각으로 캐시).
    {kind, format, env: env_overrides, contract: {beams, ...}, memory, error}"""
    p = os.path.expanduser(path or "")
    try:
        st = os.stat(p)
    except OSError:
        return {"kind": "", "error": "저장 파일이 이 PC에 없습니다"}
    key = (p, st.st_mtime, st.st_size)
    if key in _CK_CACHE:
        return _CK_CACHE[key]
    from ..viewer import state_policy as SP
    import torch
    out: dict = {"kind": "", "error": ""}
    try:
        ck = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
    except Exception as exc:                                   # 읽지 못하는 파일: 문장으로
        out["error"] = f"저장 파일을 읽지 못했습니다({type(exc).__name__})"
        _CK_CACHE[key] = out
        return out
    kind = SP.state_kind(p) if isinstance(ck, dict) else ""
    out["kind"] = kind
    if kind == "plan":
        out["format"] = str(ck.get("format", ""))
        out["env"] = SP.env_overrides(ck, kind)
        out["contract"] = SP.contract(ck, kind)
        out["memory"] = int((ck.get("args") or {}).get("memory") or 0)
    del ck
    if len(_CK_CACHE) > 32:
        _CK_CACHE.clear()
    _CK_CACHE[key] = out
    return out


def _same(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)))
    return a == b


def env_diff(a: dict, b: dict) -> List[str]:
    """두 env 계약 사전에서 다른 열쇠(중첩은 점으로)."""
    out = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k), b.get(k)
        if isinstance(va, dict) and isinstance(vb, dict):
            out += [f"{k}.{x}" for x in env_diff(va, vb)]
        elif not _same(va, vb):
            out.append(k)
    return out


def pair_problems(host: dict, guest: dict, exec_mode: str = "real") -> List[str]:
    """학습된 드라이버 둘(host = 시뮬을 짓는 쪽, guest)이 한 시뮬에서 달릴 수 있나: 못 달리면 이유 문장들(빈 목록 = 됨).
    같은 저장 파일이면 늘 됨."""
    pa = os.path.expanduser((host.get("checkpoint") or {}).get("path", ""))
    pb = os.path.expanduser((guest.get("checkpoint") or {}).get("path", ""))
    if pa == pb:
        return []
    out = []
    ia, ib = ck_info(pa), ck_info(pb)
    for d, i in ((host, ia), (guest, ib)):
        if i.get("error"):
            out.append(f"{d['name']}: {i['error']}")
        elif i.get("kind") != "plan":
            out.append(f"{d['name']}: 궤적을 내는 드라이버(plan_rl 저장 파일)만 다른 학습된 드라이버와 함께 달릴 수 있습니다")
    if out:
        return out
    diff = env_diff(ia["env"], ib["env"])
    if diff:
        out.append(f"{guest['name']}와 {host['name']}의 계획 추종 설정이 다릅니다(" + ", ".join(diff[:4])
                   + (" ..." if len(diff) > 4 else "") + ")")
    if int(ia["contract"]["beams"]) != int(ib["contract"]["beams"]):
        out.append(f"빔 수가 다릅니다({host['name']} {int(ia['contract']['beams'])}, {guest['name']} {int(ib['contract']['beams'])})")
    if exec_mode == "response":
        from .engine import response_config
        if not _same(response_config(pa)["config"], response_config(pb)["config"]):
            out.append("'차 반응 포함'은 두 드라이버의 반응 설정이 같아야 함")
    return out


def describe_ck(path: str) -> dict:
    """세션 정보용: 저장 파일의 형식·기억 크기"""
    i = ck_info(path)
    return {"format": i.get("format", ""), "memory": i.get("memory", 0), "path": os.path.expanduser(path)}


# ------------------------------------------------------------------ 행 하나만 보이는 env
class RowView:
    """`env`를 그대로 감싸되 `learner_ids` = rows, `tracker` = 그 차의 명목값·조향표(주면). 속성 쓰기는 env로 간다
    (실행기가 쓰는 env.ext_plan_kv·ext_ref·ideal_cmd는 행 전체 표라 각자 자기 행만 고친다)."""

    def __init__(self, env, rows, tracker=None):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "learner_ids", rows)
        object.__setattr__(self, "_tracker", tracker)

    def __getattr__(self, name):
        if name == "tracker":
            t = object.__getattribute__(self, "_tracker")
            return t if t is not None else object.__getattribute__(self, "_env").tracker
        return getattr(object.__getattribute__(self, "_env"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_env"), name, value)


class _MapView:
    def __init__(self, map_, lut):
        object.__setattr__(self, "_map", map_)
        object.__setattr__(self, "lut", lut)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_map"), name)


class TrackerView:
    """추종기를 그대로 감싸되 명목값(`nominal`)과 조향표(`map.lut`)는 그 차의 것: 실행기가 계획 한계를 만들 때 읽는다."""

    def __init__(self, tracker, nominal: dict, lut):
        object.__setattr__(self, "_tracker", tracker)
        object.__setattr__(self, "nominal", nominal)
        object.__setattr__(self, "map", _MapView(tracker.map, lut))

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_tracker"), name)


# ------------------------------------------------------------------ 조향표를 행마다
def lut_overrides(row_params: Dict[str, float], group_of: Dict[str, str]) -> Dict[str, float]:
    """차 B의 행 값 중 조향표에 들어가는 것(차체·타이어·구동·조향·속도 보정). 없으면 두 차의 표가 같다."""
    return {k: float(v) for k, v in row_params.items() if group_of.get(k) in LUT_GROUPS}


def car_nominal(sim, overrides: Dict[str, float]) -> dict:
    nom = dict(sim.params.nominal)
    nom.update({k: float(v) for k, v in overrides.items()})
    return nom


def car_lut(sim, nominal: dict, device=None):
    """이 명목값의 차가 MAP에 쓰는 조향표(`map_controller.nominal_lut`과 같은 길·같은 디스크 캐시; 서보 이득 1·트림 0)."""
    import torch
    from .. import map_controller as M
    P_row = {k: torch.tensor([float(v)]) for k, v in nominal.items()}
    mu_nom = float(nominal["mu"])
    return M.lut_for(P_row, [mu_nom * g for g in M.GRIP_LEVELS], wheel=bool(sim.wheel_model), dt=float(sim.dt),
                     s_max=float(nominal["s_max"]), device=device if device is not None else sim.state.device)


class RowLUT:
    """MAP 조향표를 행마다(`map_controller.SteerLUT` 자리): 기본 표(차 A)에, 행 r은 자기 차의 표에서 자기 차의 명목 마찰 기준
    그립 단계로(`grip_index(P, 그 차 명목값)`) 읽는다. 표 자체(steers·vels·table)를 직접 읽는 곳(`_tw_kcap`, tw5g 형식만)은
    기본 표를 본다."""

    def __init__(self, base, per_row: Dict[int, Tuple[object, dict]], P_fn, B: int, device):
        import torch
        self.base = base
        self.P_fn = P_fn
        self.B = int(B)
        self.parts = []
        for r, (lut, nom) in per_row.items():
            m = torch.zeros(self.B, dtype=torch.bool, device=device)
            m[int(r)] = True
            self.parts.append((m, lut, dict(nom), int(r)))
        self.steers, self.vels, self.table, self.valid = base.steers, base.vels, base.table, base.valid

    def to(self, device) -> "RowLUT":
        return self

    def lookup(self, accel, vel, g, interp: str = "code"):
        import torch
        from ..map_controller import grip_index
        out = self.base.lookup(accel, vel, g, interp)
        if accel.shape[0] != self.B:
            return out
        P = self.P_fn()
        for m, lut, nom, _r in self.parts:
            out = torch.where(m, lut.lookup(accel, vel, grip_index(P, nom), interp), out)
        return out


# ------------------------------------------------------------------ 실행기
def build_runner(engine, ck_path: str, rows: List[int], tracker=None):
    """저장 파일 하나의 정책 실행기를 rows 행에만(그 행의 관측·기억·계획). 실행 방식·계획 한계는 엔진과 같게."""
    import torch
    from ..viewer import state_policy as SP
    from ..learn.plan_policy import PlanRunner
    path = os.path.expanduser(ck_path)
    kind = SP.state_kind(path)
    if kind != "plan":
        raise ValueError(f"{os.path.basename(path)}: 궤적 드라이버(plan_rl) 저장 파일이 아닙니다")
    env = engine.env
    lid = torch.tensor(sorted(int(r) for r in rows), dtype=env.learner_ids.dtype, device=env.learner_ids.device)
    view = RowView(env, lid, tracker)
    # 실차 방식의 추종기(12-01): 계획 추종(track, 기본) 또는 MAP -- 세션의 것
    mode = "ideal" if engine.exec_mode in ("ideal", "response") else (getattr(engine, "follower", None) or "map")
    ck = SP.load(path)
    with engine.runner_patches():
        return PlanRunner(view, SP._to(ck, engine.device), engine.device, mode=mode)


class PolicyRows:
    """세션의 정책 실행기 자리: 행마다 자기 실행기를 차례로 부른다(각자 자기 행의 결정 박자·관측·기억). 계획 표 한 벌을 나눠 씀."""

    kind = "plan"

    def __init__(self, env, runners: Dict[int, object]):
        self.env = env
        self.runners = dict(sorted(runners.items()))
        first = next(iter(self.runners.values()))
        for r in self.runners.values():
            r.kk, r.vv = first.kk, first.vv
        self.session = None
        self.pred_w = None                       # 상대 예측 겹그림: 행마다 실행기가 따로라 그리지 않음
        self.dec_out = None

    def __call__(self, scan=None, ego=None):
        import torch
        for r in self.runners.values():
            r(scan, ego)
        return torch.zeros(self.env.B, self.env.act_dim, device=self.env.device)

    def pred_row(self, env_row: int) -> int:
        return -1

    def runner_of(self, row: int):
        return self.runners.get(int(row))


def install(engine, row_ckpts: Dict[int, str], row_trackers: Optional[Dict[int, object]] = None) -> PolicyRows:
    """정책이 모는 행마다 자기 저장 파일의 실행기를 만들어 세션의 실행기 자리에 넣는다. 반환: PolicyRows."""
    runners = {}
    for r, path in sorted(row_ckpts.items()):
        runners[int(r)] = build_runner(engine, path, [int(r)], (row_trackers or {}).get(int(r)))
    pr = PolicyRows(engine.env, runners)
    s = engine.session
    pr.session = s
    for r in runners.values():
        r.session = s
    s["act_fn"] = pr
    return pr
