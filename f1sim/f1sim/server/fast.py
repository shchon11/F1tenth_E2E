"""서버 세션의 빠른 길(11-30, "시뮬레이션 simtime 배율이 왜 이리 느려?"): 결과를 비트 단위로 바꾸지 않고 한 제어 주기의
파이썬 실행 시간과 GPU 동기화를 줄인다. 세션을 지은 뒤 이 세션의 객체만 바꿔 끼운다(코어·학습 코드의 기본 동작은 그대로).

잰 것(4070, IFAC 2026, scan31b-u475, 실차 방식, 예선; 구간 앞뒤 동기화): 한 주기 34 ms 중 추종기 12 ms -- 그 안에 버려지는
iLQR 4 ms, 계획이 바뀔 때마다 계획 그림(`plan_tw.dense`, 작은 연산 1300개) 12 ms, 계획 길(`run_path`) 2 ms, MAP 2 ms --
정책 5 ms(계획 펼치기 `plan_steps.roll` 13 ms가 0.1 s마다), 물리 그래프 8 ms(GPU), LiDAR 2 ms. 커널 하나하나는 1 us인데
파이썬이 그것을 내는 데 5~10 us가 걸려, 실시간 1.04배에 묶여 있었다.

GPU를 다른 일과 나눠 쓰면(앱의 화면, 다른 학습·평가) GPU에 묻는 동기화 하나가 그쪽 차례가 끝날 때까지(수 ms) 기다린다:
한 주기 6.5번이던 동기화가 부하에 약한 둘째 이유였다.

바꿔 끼우는 것(각각 같은 연산을 같은 순서로: 결과 비트 동일, `speedcheck.py compare`로 확인)
0. 상자 자리 = 이 세션의 상자 수(`box_slots`, 세션을 짓는 동안): 물리 그래프가 빈 자리 15개의 접촉 검사를 돌지 않게.
1. 추종기 안쪽(iLQR, `mpc.PlanTracker`): 이 세션의 모든 행이 MAP·이상 실행·외부 드라이버 행이면 그 답은 아무도 읽지 않는다
   (`MAPPlanTracker`가 MAP 행의 답·그림을 덮고, 이상 실행 행은 계획 명령, 외부 행은 그 드라이버의 명령). 첫 호출(그림 상태를
   만듦) 뒤로는 풀지 않는다. 조건(아래 `_inner_unused`)이 하나라도 아니면 그대로 둔다.
2. CUDA 그래프: 모양이 정해진 순수 함수 -- `plan_tw.dense`, `plan_tw.run_path`, MAP 제어기 한 번, `plan_steps.roll`,
   시뮬 주기 끝 처리(`Simulator._post_roll`), LiDAR 후처리(`Lidar._post`, 난수 포함) -- 를 입력 모양마다 한 번 캡처해
   재생한다(같은 커널, 같은 순서, 같은 난수 생성기 위치). 세션 진행 중(`stepping()`)에만 쓰고, 그 밖의 호출은 원래 함수.
3. 동기화: MAP 추종기의 `no_sync`(행 역할이 바뀌지 않는 세션), 계획 한계표의 끝 값(`SyncFreeLimits`), 주기 끝 읽기를 env의
   주기 끝 동기화 앞에서 미리 복사(`_install_prefetch`), 정책 실행기의 "결정할 행?"을 그 읽기의 주기 수로
   (`PlanRunner.host_counts`), 관측 지연 층의 결정 판단(`obs_delay`). 예선 한 주기의 동기화 6.5 -> 1(env 자신의 것).
   본선은 정책 행마다 자기 실행기(`race_drivers`, 세션을 지은 뒤에 들어옴)라 그 실행기들에도 같은 것을 넣는다(`install_rows`).

끄기: 환경변수 TENTH_FAST=0(같은 코드로 전후 비교; 0번 상자 자리도 원래대로).
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import os
import threading
from typing import Any, Callable, Dict, Optional

import torch

_ON = [0]


def enabled() -> bool:
    return os.environ.get("TENTH_FAST", "1") != "0"


def active() -> bool:
    return _ON[0] > 0


@contextlib.contextmanager
def stepping():
    """세션의 한 주기(엔진 step·reset) 동안만 그래프 길을 켠다."""
    _ON[0] += 1
    try:
        yield
    finally:
        _ON[0] -= 1


# ------------------------------------------------------------------ 0. 상자 자리 = 이 세션의 상자 수
@contextlib.contextmanager
def box_slots(n: int):
    """세션을 짓는 동안: 학습 생성기(`ProceduralObstacles`)의 상자 자리를 이 세션의 상자 수로. 실행기는 콘솔의 장애물 편집
    여유로 18자리를 만들고(`sim_worker.CONSOLE_PROP_SLOTS`), 물리의 상자 접촉(SAT)은 5 ms마다 자리를 하나씩 도는 파이썬
    반복이라 자리마다 GPU 커널 ~30개가 물리 그래프에 들어 있었다(빈 자리도: 그래프 안에서는 건너뛸 수 없음). 서버는 상자를
    `boxes.SlotWriter`로 자리 0..n-1에 쓰고 빈 자리는 아무것도 하지 않으므로(접촉·빔·거리 모두 빈 자리를 무시) 답은 같다.
    생성기의 배치 은행이 n개보다 많은 조각을 요구하면(다른 코스) 원래 자리 수로."""
    if not enabled() or int(n) <= 0:
        yield
        return
    from .. import procedural_obstacles as PO
    orig = PO.ProceduralObstacles.__init__

    def init(self, *a, **k):
        try:
            orig(self, *a, **dict(k, max_props=int(n)))
        except ValueError:
            orig(self, *a, **k)
    PO.ProceduralObstacles.__init__ = init
    try:
        yield
    finally:
        PO.ProceduralObstacles.__init__ = orig


# ------------------------------------------------------------------ 모양마다 한 번 캡처하는 순수 함수
class GraphFn:
    """`fn(*args)` -> 텐서(또는 텐서 tuple). 인자 모양·dtype·stride·장치와 텐서가 아닌 인자의 값(객체는 identity)마다 그래프 하나.
    CUDA 텐서가 아닌 입력, 기울기가 필요한 입력, 그래프 수 한도를 넘는 새 모양은 원래 함수로."""

    def __init__(self, fn: Callable, name: str, limit: int = 8):
        self.fn, self.name, self.limit = fn, name, int(limit)
        self.graphs: Dict[tuple, Any] = {}
        self._pin: Dict[tuple, list] = {}        # 키가 id로 가리키는 객체를 붙잡아 둠(id가 다른 객체에 재사용되지 않게)
        self.replays = 0
        self.eager = 0

    @staticmethod
    def key(args, extra=()) -> Optional[tuple]:
        k = []
        for a in args:
            if torch.is_tensor(a):
                if a.device.type != "cuda" or a.requires_grad:
                    return None
                k.append(("t", tuple(a.shape), tuple(a.stride()), a.dtype, a.device.index))
            elif a is None or isinstance(a, (bool, int, float, str)):
                k.append(("v", type(a).__name__, a))
            elif isinstance(a, dict):
                # 매개변수 사전(`sim.P`): 그래프는 값 텐서를 제 주소에서 읽는다(복사하지 않음) -> 사전과 값 텐서의 주소가 키
                k.append(("d", id(a), tuple((n, v.data_ptr(), v.dtype) if torch.is_tensor(v) else (n, repr(v))
                                            for n, v in a.items())))
            else:
                k.append(("o", id(a)))
        return tuple(k) + tuple(extra)

    def __call__(self, *args, extra=(), pin=()):
        key = self.key(args, extra) if active() else None
        if key is None:
            self.eager += 1
            return self.fn(*args)
        g = self.graphs.get(key)
        if g is None:
            if len(self.graphs) >= self.limit:
                self.eager += 1
                return self.fn(*args)
            from ..viewer.graph_fastpath import GraphedCallable, NotCapturable
            objs = [a for a in args if not torch.is_tensor(a) and a is not None and not isinstance(a, (bool, int, float, str))]
            try:
                g = GraphedCallable(self.fn, args, name=self.name)
            except NotCapturable:            # 캡처 전에 거절(값으로 굳힐 수 없는 인자): 이 모양은 원래 함수로
                g = False
            self.graphs[key] = g
            self._pin[key] = objs + list(pin)
        if g is False:
            self.eager += 1
            return self.fn(*args)
        self.replays += 1
        return _replay(g, args)


def _replay(g, args):
    """`GraphedCallable.__call__`의 복사 -> 재생 -> 복제만. 그쪽의 점검(인자 모양, 사전·스칼라 값, 지킴이)은 키가 이미 했다:
    같은 키 = 같은 모양·stride·dtype의 텐서, 같은 스칼라, 같은 객체, 같은 사전과 같은 주소의 값 텐서. 매 호출 사전 150개
    텐서를 다시 얼리는 비용(물리 그래프에서 0.3 ms)을 내지 않으려고."""
    if threading.get_ident() != g._owner:
        return g(*args)                          # 다른 스레드: 원래 점검 길(소유권 오류를 그대로 냄)
    for i in g._tensor_at:
        g._static[i].copy_(args[i])
    g.graph.replay()
    return _clone(g._out)


def _clone(x):
    if torch.is_tensor(x):
        return x.clone()
    if isinstance(x, (tuple, list)):
        return type(x)(_clone(v) for v in x)
    return x


# ------------------------------------------------------------------ 1. 추종기 안쪽(iLQR)을 풀지 않는 자리
class SkippedInner:
    """`MAPPlanTracker._inner` 자리: 첫 호출만 실제로 풀고(그림 상태 `last_ref`/`last_pred`를 만듦), 그 뒤로는 0 명령을 돌려준다.
    속성 읽기·쓰기(그림 상태, reset, spec ...)는 그대로 안쪽 추종기로."""

    def __init__(self, inner):
        object.__setattr__(self, "_i", inner)
        object.__setattr__(self, "_zero", None)
        object.__setattr__(self, "skipped", 0)

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "_i"), k)

    def __setattr__(self, k, v):
        setattr(object.__getattribute__(self, "_i"), k, v)

    def __call__(self, action, v_meas, speed_cap, yaw_rate=None, delay=None):
        z = object.__getattribute__(self, "_zero")
        if z is None or not active():
            out = object.__getattribute__(self, "_i")(action, v_meas, speed_cap, yaw_rate, delay)
            object.__setattr__(self, "_zero", torch.zeros_like(out))
            return out
        object.__setattr__(self, "skipped", object.__getattribute__(self, "skipped") + 1)
        return z


TW_PLANS = ("tw", "tw5", "tw5c", "tw5g")


def _inner_unused(env, map_tracker) -> Optional[str]:
    """iLQR의 답을 이 세션에서 아무도 읽지 않는가: None = 안 읽음, 아니면 읽는 이유(그대로 둠)."""
    e = env.ecfg
    if e.plan_follower != "map" or e.learner_plan not in TW_PLANS:
        return "시간 경유점 계획 + MAP이 아님"
    if e.tracker_speed_ff or e.speed_command == "profile":
        return "속도 명령이 iLQR 예측을 읽음"
    if float(e.reward_plan_clearance) > 0 or getattr(env, "opp_token", "off") != "off":
        return "보상·상대 토큰이 iLQR 그림을 읽음"
    if e.opponent_speed_limit or e.obstacle_speed_limit or env.cmd_shaper is not None:
        return "명령 뒤 층이 있음"
    if float(e.plan_reverse_ext) > 0:
        # 아니면 tw 계획에서 env가 매 주기 auto_backout = False로 둔다(MAP의 갇힘 후진은 iLQR의 시계를 읽는 길)
        return "후진 연장"
    for hook in ("_command_hook", "_input_hook", "_plan_hook"):
        if getattr(map_tracker._inner, hook, None) is not None:
            return f"iLQR 고리 {hook}"
    ext = env.external_driven if getattr(env, "external_driven", None) is not None else torch.zeros_like(env.learner)
    if not bool((env.learner | ext).all()):
        return "env 자신의 상대(교통) 행이 iLQR로 달림"
    return None


# ------------------------------------------------------------------ 2. MAP 제어기 한 번을 그래프로
_FIELDS: Dict[type, tuple] = {}


def _field_names(dc) -> tuple:
    t = type(dc)
    if t not in _FIELDS:
        _FIELDS[t] = tuple(f.name for f in dataclasses.fields(dc))
    return _FIELDS[t]


class GraphedMAP:
    """`MAPPlanTracker.map` 자리: 호출만 그래프(상태 curr_steer·i_gap·curv_wp·acc_now는 입력, 새 값은 출력), 나머지는 그대로."""

    def __init__(self, ctrl):
        object.__setattr__(self, "_c", ctrl)
        object.__setattr__(self, "_g", GraphFn(self._pure, "MAPController"))

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "_c"), k)

    def __setattr__(self, k, v):
        setattr(object.__getattribute__(self, "_c"), k, v)

    def _pure(self, curr_steer, i_gap, curv_wp, acc_now, pos, yaw, v_now, path_xy, path_v, path_kappa, spacing, d_global,
              grip, yaw_rate, delay, beta):
        from ..map_controller import MAPController
        c = copy.copy(object.__getattribute__(self, "_c"))
        c.curr_steer, c.i_gap, c.curv_wp, c.acc_now = curr_steer, i_gap, curv_wp, acc_now
        steer, speed = MAPController.__call__(c, pos, yaw, v_now, path_xy, path_v, path_kappa, spacing, d_global, grip,
                                              yaw_rate=yaw_rate, delay=delay, beta=beta)
        L = c.last
        return steer, speed, c.curr_steer, c.i_gap, c.curv_wp, L["l1_point"], L["l1"], L["idx_near"], L["lat_acc"]

    def __call__(self, pos, yaw, v_now, path_xy, path_v, path_kappa, spacing, d_global, grip, trailing=None,
                 opp_gap=None, opp_vs=None, opp_visible=None, ego_vs=None, yaw_rate=None, delay=None, beta=None):
        c = object.__getattribute__(self, "_c")
        if not active() or any(x is not None for x in (trailing, opp_gap, opp_vs, opp_visible, ego_vs)):
            return c(pos, yaw, v_now, path_xy, path_v, path_kappa, spacing, d_global, grip, trailing=trailing,
                     opp_gap=opp_gap, opp_vs=opp_vs, opp_visible=opp_visible, ego_vs=ego_vs, yaw_rate=yaw_rate,
                     delay=delay, beta=beta)
        # 그래프가 값으로 굳힌 것: 조향표(주소), 매개변수(값), 조향 한계
        p = c.p
        extra = (id(c.lut), id(p), tuple(getattr(p, f) for f in _field_names(p)), float(c.s_max))
        out = object.__getattribute__(self, "_g")(c.curr_steer, c.i_gap, c.curv_wp, c.acc_now, pos, yaw, v_now, path_xy,
                                                  path_v, path_kappa, spacing, d_global, grip, yaw_rate, delay, beta,
                                                  extra=extra, pin=(c.lut,))
        steer, speed, c.curr_steer, c.i_gap, c.curv_wp, l1p, l1, idx, la = out
        c.last = {"l1_point": l1p, "l1": l1, "idx_near": idx, "lat_acc": la, "path_xy": path_xy, "path_v": path_v}
        return steer, speed


# ------------------------------------------------------------------ 3. 동기화 없는 계획 한계표
def _limits_cls():
    from .. import plan_steps as PS

    class SyncFreeLimits(PS.Limits):
        """`plan_steps.Limits`와 같되 `kappa_at`이 표의 끝 값 두 개를 지을 때 한 번만 읽는다(매 호출 GPU에서 읽던 것: 결정마다
        20번의 동기화, 그리고 그래프로 캡처할 수 없던 이유). 연산은 원래 것과 같은 순서·같은 값."""

        def kappa_at(self, v: torch.Tensor) -> torch.Tensor:
            s = v.abs().clamp(max=self._v_top)
            g = (s / self._v_step)
            i0 = g.floor().long().clamp(max=self.v_grid.numel() - 2)
            w = g - i0.to(g.dtype)
            return self.k_tyre[i0] * (1 - w) + self.k_tyre[i0 + 1] * w
    return SyncFreeLimits


_SFL = None


def sync_free_limits(lim):
    global _SFL
    if _SFL is None:
        _SFL = _limits_cls()
    if isinstance(lim, _SFL):
        return lim
    out = _SFL(**{f.name: getattr(lim, f.name) for f in dataclasses.fields(lim)})
    out._v_top = float(lim.v_grid[-1])
    out._v_step = float(lim.v_grid[1] - lim.v_grid[0])
    return out


# ------------------------------------------------------------------ 모듈 함수 바꿔 끼우기(이 프로세스, 진행 중에만 그래프)
_PATCHED = {}

ROLL_KEYS = ("x", "y", "psi", "v", "delta", "forced", "cmd_d", "cmd_v", "t", "pts", "pv")


def _install_module_graphs() -> None:
    if _PATCHED:
        return
    from .. import plan_tw, plan_steps
    d_eager, r_eager, roll_eager = plan_tw.dense, plan_tw.run_path, plan_steps.roll
    g_dense = GraphFn(d_eager, "plan_tw.dense")
    g_run = GraphFn(r_eager, "plan_tw.run_path")

    def dense(kappa, v, n_per: int = 12):
        return g_dense(kappa, v, n_per)

    def run_path(kappa, v, spacing, n):
        return g_run(kappa, v, spacing, n)

    def _roll_tuple(action, v0, d0, lim, cap):
        p = roll_eager(action, v0, d0, lim, cap)
        assert tuple(p) == ROLL_KEYS, tuple(p)
        return tuple(p[k] for k in ROLL_KEYS)
    g_roll = GraphFn(_roll_tuple, "plan_steps.roll")

    def roll(action, v0, d0, lim, cap=None):
        if not active() or _SFL is None or not isinstance(lim, _SFL):
            return roll_eager(action, v0, d0, lim, cap)
        out = g_roll(action, v0, d0, lim, cap)
        if isinstance(out, dict):                    # 그래프 길이 아니었음(원래 함수가 dict를 돌려줌)
            return out
        return dict(zip(ROLL_KEYS, out))

    for f, e in ((dense, d_eager), (run_path, r_eager), (roll, roll_eager)):
        f.__doc__, f.eager = e.__doc__, e
    _PATCHED.update(dense=(plan_tw, "dense", d_eager, g_dense), run_path=(plan_tw, "run_path", r_eager, g_run),
                    roll=(plan_steps, "roll", roll_eager, g_roll))
    plan_tw.dense, plan_tw.run_path, plan_steps.roll = dense, run_path, roll


def _unwrap_tracker(t):
    from ..map_controller import MAPPlanTracker
    for _ in range(4):
        if isinstance(t, MAPPlanTracker):
            return t
        for a in ("_tr", "_i"):
            try:
                t = object.__getattribute__(t, a)
                break
            except AttributeError:
                continue
        else:
            return None
    return t if isinstance(t, MAPPlanTracker) else None


def install(engine) -> dict:
    """세션 엔진에 빠른 길을 넣는다. 무엇을 넣었는지(또는 왜 안 넣었는지)를 돌려준다(세션 사실 `facts.fast`)."""
    out: Dict[str, Any] = {"on": False}
    if not enabled():
        out["why"] = "TENTH_FAST=0"
        return out
    env, sim = engine.env, engine.sim
    if sim.device.type != "cuda":
        out["why"] = "CPU 세션"
        return out
    out["on"] = True
    if getattr(env, "procedural", None) is not None:
        out["box_slots"] = int(env.procedural.C)
    _install_module_graphs()
    out["graphs"] = ["plan_tw.dense", "plan_tw.run_path", "plan_steps.roll"]
    mt = _unwrap_tracker(getattr(env, "tracker", None))
    if mt is not None:
        why = _inner_unused(env, mt)
        if why is None:
            mt._inner = SkippedInner(mt._inner)
            out["ilqr"] = "풀지 않음(답을 읽는 행 없음)"
        else:
            out["ilqr"] = "그대로: " + why
        mt.map = GraphedMAP(mt.map)
        mt.no_sync = True
        out["graphs"].append("MAPController")
    # 시뮬의 주기 끝 처리(바퀴 거리·오도메트리·진행 거리)와 LiDAR 후처리(잡음·튐·빠짐): 순수 함수 + 난수 -> 그래프.
    # 난수는 그래프가 같은 생성기에서 같은 순서로 뽑는다(그래프 안의 philox 오프셋 = 즉시 실행과 같음; speedcheck로 확인)
    wrapped = []
    if getattr(sim, "_post", None) == sim._post_roll:
        g_post = GraphFn(sim._post_roll, "sim._post_roll")

        def post(state, odom_state, cmd, s_prev, lap_prev, tid, P, cl_idx, _g=g_post, _s=sim):
            return _g(state, odom_state, cmd, s_prev, lap_prev, tid, P, cl_idx,
                      extra=(id(_s.track), _s.tid.data_ptr(), id(_s.corners), bool(_s.wheel_model), float(_s.control_dt)))
        sim._post = post
        engine.fast_post = g_post
        wrapped.append("sim._post_roll")
    lid = getattr(sim, "lidar", None)
    if lid is not None and "_post" not in lid.__dict__ and getattr(lid, "_post_fast", None) == lid._post:
        g_lpost = GraphFn(lid._post, "lidar._post")

        def lpost(r_true, typ, origin, dh, k, tid, P, car_poro=None, _g=g_lpost, _l=lid):
            return _g(r_true, typ, origin, dh, k, tid, P, car_poro,
                      extra=(id(_l.track), bool(_l.noise_quad), bool(_l.blind)))
        lid._post = lid._post_fast = lpost
        engine.fast_lpost = g_lpost
        wrapped.append("lidar._post")
    out["graphs"] += wrapped
    runner = engine.session.get("act_fn")
    lim_owner = getattr(runner, "runner", runner)            # 관측 지연 층(PlanDelay)이 감싼 실행기
    if getattr(lim_owner, "lim", None) is not None and hasattr(lim_owner.lim, "kappa_at"):
        lim_owner.lim = sync_free_limits(lim_owner.lim)
        if getattr(getattr(lim_owner, "obs", None), "lim", None) is not None:
            lim_owner.obs.lim = lim_owner.lim
        out["limits"] = "동기화 없음"
    # 4. 주기 끝 읽기를 env 안에서 미리(`_obs` 직후, env의 주기 끝 동기화 앞): 서버의 읽기 복사가 따로 GPU를 기다리지 않게
    if _install_prefetch(engine):
        out["read"] = "env 안에서 미리 복사"
    # 5. 정책 실행기의 "다시 시작한 행?"·"결정할 행?"을 서버가 읽어 둔 주기 수로(`PlanRunner.host_counts`)
    if lim_owner is not None and hasattr(lim_owner, "last_ep") and getattr(env, "learner_ids", None) is not None:
        lid_h = [int(i) for i in env.learner_ids.tolist()]

        def host_counts(_e=engine, _l=lid_h):
            hc = getattr(_e, "host_counts_now", None)
            if hc is None:
                return None
            return hc[0][_l], hc[1][_l]
        lim_owner.host_counts = host_counts
        out["runner"] = "주기 수를 서버 읽기에서"
    engine.fast_mt = mt
    return out


def install_rows(engine, runners: Dict[int, Any]) -> None:
    """본선의 행마다 실행기(`race_drivers.install`, 세션을 지은 뒤 `install`보다 늦게 들어옴)에도 4·5번과 같은 것: 계획 한계표의
    동기화 없는 끝 값, "다시 시작한 행?"·"결정할 행?"을 서버가 읽어 둔 주기 수로(그 실행기의 행만). 같은 판단·같은 값."""
    info = getattr(engine, "fast_info", None)
    if not enabled() or not (info or {}).get("on"):
        return
    for r in runners.values():
        if getattr(r, "lim", None) is not None and hasattr(r.lim, "kappa_at"):
            r.lim = sync_free_limits(r.lim)
            if getattr(getattr(r, "obs", None), "lim", None) is not None:
                r.obs.lim = r.lim
        if hasattr(r, "last_ep") and getattr(r, "lid", None) is not None:
            lid_h = [int(i) for i in r.lid.tolist()]

            def host_counts(_e=engine, _l=lid_h):
                hc = getattr(_e, "host_counts_now", None)
                if hc is None:
                    return None
                return hc[0][_l], hc[1][_l]
            r.host_counts = host_counts
    info["runner"] = f"행마다 실행기 {len(runners)}개: 주기 수를 서버 읽기에서"
    info["limits"] = "동기화 없음"


def _install_prefetch(engine) -> bool:
    env = engine.env
    if "_obs" in env.__dict__ or not hasattr(engine, "_pack_one"):
        return False
    orig = env._obs
    build = engine._pack_rows if engine.cars > 1 else engine._pack_one
    bufs: Dict[tuple, torch.Tensor] = {}

    def obs(r, *a, **k):
        out = orig(r, *a, **k)
        if active():
            p = build(r)
            buf = bufs.get(tuple(p.shape))
            if buf is None:
                buf = bufs[tuple(p.shape)] = torch.empty(p.shape, dtype=p.dtype, pin_memory=True)
            buf.copy_(p, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            engine._prefetched = (r, buf, ev)
        return out
    env._obs = obs
    return True


def stats(engine) -> dict:
    """그래프 재생·원래 함수 호출 수(진단)."""
    out = {k: {"replays": g.replays, "eager": g.eager, "graphs": len(g.graphs)} for k, (_, _, _, g) in _PATCHED.items()}
    mt = getattr(engine, "fast_mt", None)
    if mt is not None and isinstance(mt.__dict__.get("map"), GraphedMAP):
        g = object.__getattribute__(mt.__dict__["map"], "_g")
        out["MAPController"] = {"replays": g.replays, "eager": g.eager, "graphs": len(g.graphs)}
    for name in ("fast_post", "fast_lpost"):
        g = getattr(engine, name, None)
        if g is not None:
            out[g.name] = {"replays": g.replays, "eager": g.eager, "graphs": len(g.graphs)}
    if mt is not None and isinstance(mt.__dict__.get("_inner"), SkippedInner):
        out["ilqr_skipped"] = object.__getattribute__(mt.__dict__["_inner"], "skipped")
    return out
