"""The simulation worker: one process, all of the torch, none of the UI.

Why a separate process at all
-----------------------------
The old interactive path ran the simulation and the renderer in one process and, on its default
settings (`compile=True` -> `viewer_threaded()` False), in one *loop*: `NativeViewer.run` stepped
the simulator and then drew, so a slow step was a late frame by construction. Around that, loading
a checkpoint, capturing CUDA graphs (15-20 s) and every `.item()` device sync all happened where
the window lived.

Splitting on a process boundary is not a claim that a thread could never work. It is a claim that
this way "the UI keeps answering" is structural rather than something to be re-measured after every
change: nothing here can hold the Qt event loop, and if this process dies or wedges, the console
survives to say so and offer a retry.

Threads inside this process
---------------------------
Three, and which one owns what is the whole design:

* **control** (the thread that runs `serve`) reads the control pipe. It answers the cheap questions
  itself and builds sessions. It never touches a session that a simulation thread is stepping.
* **sim** owns the live session exclusively. Commands that touch it -- pause, reset, focus, overlay
  -- are queued by the control thread and applied *here*, between steps, and the ack is sent from
  here once the change has actually happened. That is what makes the ack true: a `pause` ack means
  the simulation has stopped, not that the message arrived. Applying `env.reset()` from the control
  thread while this one is inside `env.step()` is a data race against CUDA graph state, and it was
  in the first draft of this file.
* **sender** drains a bounded drop-oldest slot onto the frame pipe. If the console stops reading,
  the pipe fills and *this* thread blocks while the simulation carries on and the slot discards the
  frames nobody was going to see.

Everything simulation-facing is reused as-is from `f1sim.learn.watch` -- checkpoint loading, the
speed-cap rule, the env construction, the compiled actor. Physics, policy, reward and env code are
not touched.

Honesty rules this file is responsible for
------------------------------------------
* Frame payloads are complete snapshots: nothing in one aliases a live tensor. On a CPU device
  `t.float().cpu().numpy()` returns a *view of the tensor's own storage*, so the next step rewrites
  a frame that has already been queued. Every array that leaves here is copied.
* `sim_rate`, `t`, `seq`, the checkpoint identity and its saved metrics are measured or read, never
  estimated. There is no fps number in here at all: the worker cannot see the display.
* A checkpoint whose observation layout does not match the environment this worker built is
  refused, not driven. `load_checkpoint` leaves shape-mismatched tensors at their fresh random
  initialisation and only records them in `extra["skipped"]`, so "it ran" is not evidence that the
  policy on screen is the policy in the file.
"""
from __future__ import annotations

import os as _os_pm
_PLAN_MODE0 = _os_pm.environ.get("F1SIM_PLAN_MODE")   # (11-27) the worker's own F1SIM_PLAN_MODE, for the console's "auto"
import faulthandler
import functools
import math
import os
import sys
import threading
import time
import traceback
from collections import OrderedDict, deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .console import protocol as P
from .console.protocol import LatestSlot

#: Frames the worker will let pile up before dropping the oldest. Two is enough to cover a hiccup
#: in the console without storing latency: what the viewer wants is the newest state, not a queue.
OUTBOUND_CAPACITY = 2

#: Cap on frames per second sent to the console. The simulation runs at 40 Hz control rate; there
#: is nothing to gain from sending faster than the display can show, and the pipe is shared with
#: control messages. Checked *before* the snapshot is built -- a snapshot costs a device->host
#: transfer, and paying for one to throw it away is the expensive kind of throttling.
MAX_FRAME_HZ = 60.0

#: Wall-clock window the reported `sim_rate` averages over. Long enough that a single slow step
#: does not dominate it, short enough to follow a session that changes pace.
RATE_WINDOW_S = 0.5

#: Track objects are expensive to build (~0.5 s each) and cheap to keep. Switching back to a map
#: you were just on should not go to disk again.
TRACK_CACHE_SIZE = 8

#: How long a swap waits for the outgoing simulation thread. It only has to finish the step it is
#: in; anything longer means torch is wedged, and then the right answer is to leak the session
#: rather than free an environment a live thread is still stepping.
SIM_JOIN_TIMEOUT = 10.0
# How long a build waits for the outgoing session to actually stop stepping before it gives up on
# capturing CUDA graphs. Generous on purpose: an eager step with four cars is ~90 ms, and the answer
# only has to be trustworthy, not fast.
HOLD_PARK_TIMEOUT_S = 5.0

#: Vehicle constants the console needs for car placement. They live in the renderer in the old
#: viewer (`NativeViewer`) and are not simulator parameters; passed through unchanged.
COG_Z, WHEEL_R = 0.06, 0.056

#: `gym_env._obs` divides the VESC roll/pitch estimate by this literal (`gym_env.py:335`). Unlike
#: the other observation normalizers it is not a config field, so a checkpoint trained with a
#: different one cannot be reproduced here -- only refused.
ATT_SCALE_FIXED = 0.35

#: Saved `extra["spec"]` scalar -> where the same number lives when building an environment.
#: These do not change any tensor's shape, which is exactly why they need their own check: a
#: checkpoint trained with `v_max` 8 driven in a `v_max` 10 environment sees every speed and every
#: action scaled differently while every dimension still matches.
NORMALIZER_FIELDS = ("v_max", "range_max", "gyro_scale", "accel_scale", "att_scale")

# `GEOMETRY_VERSION`, `SMOOTH_SIGMA`, `_bbox`, `prop_batches` and the body of `build_geometry` live
# in `viewer/geometry.py` now (torch-free, shared with the environment editor); re-exported here so
# every existing import keeps working.
from .geometry import GEOMETRY_VERSION, SMOOTH_SIGMA, PropBuildError, _bbox, build_track_geometry   # noqa: E402,F401
#: The line every teacher-driven car (and a planner ego) drives in the console: the training and
#: evaluation teacher's -- minimum-time at a_lat 7 / a_acc 6.5 / a_brake 4 (2026-10-17). Before, the
#: console built the default line (6 / 6 / 3), so its opponents drove slower than the ones a policy
#: was trained and scored against.
TRAIN_LIMITS = {"a_lat": 7.0, "a_acc": 6.5, "a_brake": 4.0}
TRAIN_LINE = dict(TRAIN_LIMITS, objective="min_time")


def ego_description(kind: str, weights: str = "", options=None, limits=None) -> str:
    """One short line naming who drives the ego car, for the log and the header."""
    from .. import opponent_slots as osl
    try:
        label = osl.kind_of(kind).label
    except ValueError:
        label = kind
    parts = [label]
    if weights:
        parts.append(os.path.basename(str(weights)))
    if options:
        parts.append(",".join(f"{k}={v}" for k, v in sorted(dict(options).items())))
    if limits:
        parts.append("라인 " + "/".join(f"{float(limits[k]):g}" for k in ("a_lat", "a_acc", "a_brake") if k in limits))
    return " · ".join(parts)

from .driver_viz import DriverViz                                                                   # noqa: E402
from .geometry import prop_batches as _prop_batches_impl                                            # noqa: E402
from .geometry import shape_meshes                                                                  # noqa: E402


def _now() -> float:
    return time.monotonic()


def _bbox(point_sets):
    """Axis-aligned bounds of the drawn content, or None when nothing was drawn."""
    pts = [np.asarray(p, np.float64).reshape(-1, 2) for p in point_sets if p is not None and len(p)]
    if not pts:
        return None
    a = np.vstack(pts)
    return (float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max()))


class WorkerExit(Exception):
    """Raised to unwind out of the serve loop on `shutdown`."""


class Cancelled(Exception):
    """A start was abandoned (the user changed their mind while it was preparing)."""


class MuPin:
    """Hold every car's true friction at one value across resets.

    `sim.P["mu"]` is a view into the parameter bank, and `ParamSet.resample` rewrites it on every
    reset, so a one-off write would last exactly one episode. This wraps `env._reset_envs` the way
    the grip runtime's command spy does and re-applies the value to the ids that were just reset.
    Only mu is pinned; the other randomised parameters keep doing what the session asked.
    """

    def __init__(self, env, mu: float):
        self.env, self.mu, self._orig = env, float(mu), None

    def install(self) -> "MuPin":
        if self._orig is not None:
            raise RuntimeError("already installed")
        self._orig = self.env._reset_envs

        def wrapped(ids):
            out = self._orig(ids)
            if ids.numel():
                self.env.sim.P["mu"][ids] = self.mu
            return out

        self.env._reset_envs = wrapped
        return self

    def set(self, mu: float) -> None:
        """Change the pinned value and apply it to every car now, mid-episode."""
        self.mu = float(mu)
        self.env.sim.P["mu"].fill_(self.mu)

    def release(self) -> None:
        if self._orig is not None:
            self.env._reset_envs = self._orig
            self._orig = None


class StartConfigError(ValueError):
    """A start request that cannot be satisfied, with a message meant for a person."""


@functools.lru_cache(maxsize=1)
def viewer_arms() -> tuple:
    """The plan-controller arms a viewer session can install.

    Derived from the runtime's own list rather than restated, so a name this worker accepts is
    always one `ControllerRuntime` will build. The `+tcs` arms are left out: the traction guard is
    host Python over `env.cmd_shaper`, a device round trip per car per step, which is a different
    thing to validate inside a real-time loop and is not what the viewer is for. `+clearance` is in
    -- it is tensor work on the session's own device, and it is the layer a person watching the car
    most wants to see switched on and off.

    Imported lazily: everything above this point is torch-free so the console-side tests can reach
    it without loading torch, and `grip_runtime` is not.
    """
    from ..learn.grip_runtime import ARMS, split_arm
    return tuple(a for a in ARMS if not split_arm(a).tcs)


# ==================================================================== pure helpers
# Module level and torch-free on purpose: the console-side tests and the worker lifecycle tests can
# exercise them without importing torch or starting a process.

def tracks_display(spec: str) -> str:
    """A scenario in Korean (`Blackbox 2022 #1 · 역방향 · 주행선 위 (시드 44)`), or the raw name
    when it is not a catalogue scenario at all."""
    from .. import tracks as T
    try:
        return T.display(spec)
    except Exception:
        return str(spec)


def validate_start_config(cfg: P.SessionConfig) -> None:
    """Reject a start we cannot honour, before anything expensive happens.

    `races` x `cars_per_race` is a product, so unlike the old `--cars` / `--race-size` pair there
    is no combination to reconcile -- only ranges to check.
    """
    if int(cfg.races) < 1:
        raise StartConfigError(f"레이스 수는 1 이상이어야 합니다 (받은 값 {cfg.races}).")
    if int(cfg.cars_per_race) < 1:
        raise StartConfigError(f"레이스당 차량 수는 1 이상이어야 합니다 (받은 값 {cfg.cars_per_race}).")
    if not str(cfg.map_name).strip():
        raise StartConfigError("맵을 선택해 주세요.")
    # A malformed scenario is the user's typing, not a bug, and saying so here costs nothing --
    # the alternative is a traceback from the loader after the checkpoint has already been read.
    from .. import tracks as _tracks
    if _tracks.is_spec(str(cfg.map_name)):
        try:
            _tracks.parse(str(cfg.map_name))
        except _tracks.TrackError as exc:
            raise StartConfigError(str(exc)) from exc
    if cfg.speed_cap is not None and not (0.0 < float(cfg.speed_cap) <= 30.0):
        raise StartConfigError(f"속도 상한 {cfg.speed_cap} m/s 는 범위를 벗어났습니다 (0 초과 30 이하).")
    if int(cfg.max_render_cars) < 1:
        raise StartConfigError(f"화면 표시 차량 수는 1 이상이어야 합니다 (받은 값 {cfg.max_render_cars}).")
    # The slot table, before the checkpoint is read: a table with the wrong number of rows, or a
    # kind this tree does not have, is the user's typing and is said here rather than after a
    # minute of loading.
    if cfg.opponent_slots and int(cfg.cars_per_race) > 1:
        from ..opponent_slots import validate_slots
        try:
            validate_slots(cfg.slots(), int(cfg.cars_per_race))
        except ValueError as exc:
            raise StartConfigError(f"상대차 표: {exc}") from exc
    if str(cfg.device) not in ("auto", "cpu", "cuda") and not str(cfg.device).startswith("cuda:"):
        raise StartConfigError(f"장치 이름을 알 수 없습니다: {cfg.device!r} (auto / cpu / cuda).")
    ros2 = str(getattr(cfg, "ros2", "off") or "off")
    if ros2 not in ("off", "publish", "drive"):
        raise StartConfigError(f"ROS2 연동 모드를 알 수 없습니다: {ros2!r} (off / publish / drive).")
    if ros2 != "off":
        from .ros_link import ros2_available
        why = ros2_available()
        if why is not None:
            raise StartConfigError(
                "ROS2 연동에는 rclpy 와 메시지 패키지가 필요합니다. ROS 워크스페이스를 소싱한 셸"
                "(예: source activate.sh)에서 콘솔을 열어 주세요. 가져오기 실패: " + why)


#: 장애물 "학습과 같음" when the run did not record its own settings: the recipe every run since
#: s911 trained on (density 1.5 per 10 m, obstacles allowed on the racing line, a 3 m spawn runway,
#: movable props), with the 18 slots s914 moved to so a draw keeps all of its patterns.
#: `procedural_line_share` (11-03, user: "장애물 배치들이 왜이리 벽쪽으로 편향되게 뽑히는 것 같지? 너무 쉬운 상황들 위주로밖에
#: 안나오는데?"): the six patterns all stand in a band measured from one wall with 55-75 % of the lane left open, so on
#: Korea 2025 only 12 % of the pieces block the racing line (8 % on Korea 2026) and none in its wide stretches. A share of
#: the pattern slots becomes one piece on the racing line (`ProceduralObstacles.line_share`, the training world's
#: `--prop-line 0.3`), placed from this session's cached raceline.
#: `procedural_place` / `procedural_bank` (11-03 night, user: "고르게 뽑히라고 uniform하게. 다만 지나갈 차 폭 고려해서 아예
#: 못지나가게만 배치하지 말고" + "그 주행가능한지는 path generator 로직 사용해서 판단하는거지?"): even with the line share,
#: 42 % (Korea 2025) and 71 % (Korea 2026) of the pieces stood within 0.3 m of a wall. The bank holds layouts drawn uniformly over
#: the free area and judged drivable by the per-layout line generator (`tools/layout_bank.py`); a map without one draws uniform.
#: `movable_obstacles` False (11-05, the user: "장애물이 거의 밀리지 않은 상자로" + "콘솔도 바꿔놔"): props as fixed as walls, as the
#: training now has them (`state_rl --prop-movable 0`) -- a shove made progress, so the policies pushed crates aside instead of
#: driving round them.
PROCEDURAL_DEFAULTS = {"procedural_obstacles": 1.0, "procedural_density": 1.5, "procedural_max_props": 18,
                       "procedural_raceline_corridor": "off", "procedural_raceline_margin": 0.25,
                       "spawn_runway": 3.0, "movable_obstacles": False, "procedural_line_share": 0.3,
                       "procedural_place": "uniform",
                       # box-sized pieces only since 11-06 (the user: "장애물 크기 좀 박스크기로"); F1SIM_PROP_BANK picks another
                       # bank dir, e.g. /home/shchon11/f1sim_runs/prop_banks (every catalogue piece, before 11-06; prop_banks_box is the same, re-judged)
                       "procedural_bank": os.environ.get("F1SIM_PROP_BANK", "/home/shchon11/f1sim_runs/prop_banks_box2")}

#: The training worlds (`plan_world_<map>.json`, written by tools/map_setup.sh and tools/new_map.sh): each names the box
#: bank built for its map. The default above is Korea 2025's, which holds no layouts for any other map, so a session on
#: another map drew uniform instead (11-15).
WORLD_CONFIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "learn", "configs")


def world_prop_bank(base_legacy: str) -> Optional[str]:
    """The box bank of the training world whose first track is this base map (`real:korea_2026_competition`), when that
    world exists and its bank is on disk; None otherwise. `F1SIM_PROP_BANK` is the caller's to honour first."""
    import glob
    import json
    if not base_legacy:
        return None
    for path in sorted(glob.glob(os.path.join(WORLD_CONFIGS, "plan_world_*.json"))):
        try:
            w = json.load(open(path))
        except Exception:
            continue
        first = str(w.get("tracks") or "").split(",")[0].strip()
        bank = os.path.expanduser(str(w.get("prop_bank") or ""))
        if first == base_legacy and bank and (os.path.isfile(bank) or glob.glob(os.path.join(bank, "*.pt"))):
            return bank
    return None

#: 장애물 "학습과 같음" with more than one car: the other cars of the race, as the runs since s911
#: drove them (`--opp-slots`). Not a preference -- with the corridor off there are crates on the
#: racing line, and the raceline teacher cannot see a prop (they are not in the occupancy grid),
#: so `F1VecEnv` refuses the combination outright. Before this, raising 차 대수 above 1 on this
#: obstacle choice failed the session with the env's English sentence and no way forward from the
#: console, which is how it shipped: the option was only ever driven solo.
PROCEDURAL_OPPONENT = {"kind_mix": ["forzaeth", "forzaeth_pred", "lane_switch", "interactive"],
                       "speed_scale": [0.7, 1.0]}

#: Prop slots a console session with a hand-made layout gets (2026-11-03): its pieces plus `CONSOLE_PROP_SPARE`, and
#: never fewer than `CONSOLE_PROP_SLOTS` or the run's own -- room to add pieces in 장애물 편집 without rebuilding the
#: session. A seed's session keeps the run's own count: measured on the 5060, 32 slots against 18 cost the state
#: teacher (pick_srp26h2) 10 % of its step (50 -> 55 ms) and the students nothing; a layout that outgrows the slots
#: is started again with room for it (`window._on_edit_run`).
CONSOLE_PROP_SLOTS = 18
CONSOLE_PROP_SPARE = 12


def contact_frame_dict(blk: np.ndarray) -> dict:
    """A frame's per-car contact record (`Simulator.contact_frame`, rows = the drawn cars) as named arrays:

    * ``kind`` (n,) int8 -- this step's hardest contact: 0 none, 1 wall, 2 prop, 3 car (``kinds``);
      ``point`` (n, 2) where it touched, world [m]; ``severity`` (n,) [m/s] the speed into each other there;
    * ``held`` (n,) bool and ``held_s`` (n,) [s] left -- a contact stays on this flag for ``hold_s`` after the
      car stops touching, so a hit is visible longer than one 25 ms frame; ``held_kind``, ``held_point``,
      ``held_severity`` the hardest contact of the hold;
    * ``onsets`` / ``hard`` (n, 3) int32 -- the episode's contacts per kind (wall, prop, car), all of them and
      those at or above ``hard_mps``.
    """
    from ..sim import CONTACT_FRAME_COLUMNS, CONTACT_HOLD_S, CONTACT_KINDS
    from ..contact_severity import HARD_MPS
    col = {name: j for j, name in enumerate(CONTACT_FRAME_COLUMNS)}
    b = np.asarray(blk, dtype=np.float32)
    c = lambda name: b[:, col[name]].copy()
    return {
        "kind": c("kind").round().astype(np.int8),
        "point": b[:, [col["x"], col["y"]]].copy(),
        "severity": c("severity"),
        "held": c("held_s") > 0.0, "held_s": c("held_s"),
        "held_kind": c("held_kind").round().astype(np.int8),
        "held_point": b[:, [col["held_x"], col["held_y"]]].copy(),
        "held_severity": c("held_severity"),
        "onsets": b[:, [col["onsets_wall"], col["onsets_prop"], col["onsets_car"]]].round().astype(np.int32),
        "hard": b[:, [col["hard_wall"], col["hard_prop"], col["hard_car"]]].round().astype(np.int32),
        "kinds": CONTACT_KINDS, "hold_s": CONTACT_HOLD_S, "hard_mps": HARD_MPS,
    }


def procedural_opponents(slots, n_rows: int):
    """(table, how it was changed) for 학습과 같음 on a grid of more than one car.

    `slots` is what the console asked for, or None. Any row that could be drawn as a driver which
    is a teacher but cannot see a prop -- the criterion is `F1VecEnv`'s own, read from
    `opponent_slots.KIND_BY_NAME` rather than copied -- becomes the training mix. Rows that can see
    one (interactive, the ForzaETH planners, the lane switcher, a policy, a `self` car) are left
    exactly as the user set them: this is the smallest change that starts, not a preset.
    """
    from ..opponent_slots import KIND_BY_NAME, OpponentSlot

    def blind(sl) -> bool:
        return any(KIND_BY_NAME[name].teacher and not KIND_BY_NAME[name].prop_aware
                   for name in (sl.kind_mix or (sl.kind,)))

    def want():                                # one row each, as `opponent_slots._repeat` builds them
        return OpponentSlot.from_dict(dict(PROCEDURAL_OPPONENT))

    if slots is None:
        return tuple(want() for _ in range(n_rows)), "built"
    out = tuple(want() if blind(sl) else sl for sl in slots)
    return out, ("swapped" if any(a is not b for a, b in zip(out, slots)) else "kept")


def procedural_settings(ckpt_path: str, collision_mode: str) -> Tuple[dict, str]:
    """(EnvConfig keywords, where they came from) for the training obstacle generator.

    The checkpoint does not carry its run's command line. `<run>/args.json` does, for runs started
    since it was written (`ppo.main`); a run with W&B online has the same in its `config.yaml`;
    anything else gets `PROCEDURAL_DEFAULTS`, and the facts strip says so. A run that trained with
    no procedural obstacles at all also gets the defaults -- there is nothing of its own to copy.
    """
    import glob
    import json
    run_dir = os.path.dirname(ckpt_path)
    args, src = {}, ""
    path = os.path.join(run_dir, "args.json")
    if os.path.isfile(path):
        try:
            args, src = dict(json.load(open(path))), "런의 args.json"
        except Exception:
            args = {}
    if not args:
        for cfg_path in sorted(glob.glob(os.path.join(run_dir, "wandb", "*", "files", "config.yaml")), reverse=True):
            try:
                import yaml
                raw = yaml.safe_load(open(cfg_path)) or {}
                args = {k: (v.get("value") if isinstance(v, dict) else v) for k, v in raw.items()}
                src = "런의 W&B 설정"
                break
            except Exception:
                args = {}
    if not args or float(args.get("procedural_obstacles") or 0.0) <= 0.0:
        args, src = {}, ("기본값 (이 런은 절차적 장애물 없이 학습)" if args else "기본값 (런 설정 기록 없음)")
    kw = {}
    for key, default in PROCEDURAL_DEFAULTS.items():
        value = args.get(key)
        kw[key] = default if value is None or value == "" else type(default)(value)
    if str(collision_mode) != "soft":
        kw["movable_obstacles"] = False          # a shove is resolved only by soft contact
    kw["procedural_shared"] = True
    return kw, src


def _procedural_facts(session: dict) -> dict:
    """What 장애물 "학습과 같음" built, for the facts strip; nothing when it is off."""
    proc = getattr(session["env"], "procedural", None)       # a stand-in env without the generator: off
    if proc is None:
        return {}
    e = session["env"].ecfg
    # The share of resets that draw a layout: below 1 some resets put nothing on the track at all,
    # and a user who sees an empty lap on this choice should be able to read why. Shown only when
    # it is not 1, because every run since s911 trained at 1 and the strip is already long.
    share = "" if e.procedural_obstacles >= 1.0 else f" · 리셋의 {e.procedural_obstacles:.0%}만"
    hold = session.get("layout_hold")
    if hold is None:
        return {"obstacle_choice": "train",
                "obstacle_text": (f"학습과 같음 · {e.procedural_density:g}개/10 m · 슬롯 {proc.C} · "
                                  f"주행선 {'비움' if e.procedural_raceline_corridor == 'on' else '위에도'}"
                                  f"{' · 밀림' if e.movable_obstacles else ''}{share}"
                                  f" ({session.get('procedural_src') or '?'})"),
                "procedural": True}
    # The console's held layout (`prop_layout.LayoutHold`): where it came from, the pieces, and the shapes the
    # 장애물 편집 panel offers -- the same catalogue the session draws from.
    st = hold.state()
    origin = (f"시드 {st['layout_seed']}" if st["layout_seed"] is not None else "직접 편집")
    return {"obstacle_choice": "train",
            "obstacle_text": (f"{origin} · {len(st['layout'])}개 · 리셋해도 그대로"
                              f"{' · 밀림' if e.movable_obstacles else ''}"
                              f" ({session.get('procedural_src') or '?'})"),
            "procedural": True, "prop_catalogue": session.get("prop_catalogue") or [], **st}


def _obstacle_facts(spec: str, track) -> dict:
    """`obstacle_choice` / `obstacle_text` / `authored_props` for the facts strip."""
    from .. import tracks as T
    try:
        sc = T.parse(str(spec))
        choice = sc.choice
        text = T.choice_label(choice)
    except Exception:
        choice, text = "", T.OBSTACLE_LABEL[""]
    return {"obstacle_choice": choice, "obstacle_text": text,
            "authored_props": int(len(getattr(track, "props", ()) or ()))}


def _slot_dicts(env) -> Optional[list]:
    """The env's slot table as JSON objects, or None when it is not running one."""
    slots = getattr(env, "slots", None)
    return None if slots is None else [s.to_dict() for s in slots]


def _slot_lines(env) -> Optional[list]:
    """One readable line per slot, for the facts panel."""
    slots = getattr(env, "slots", None)
    return None if slots is None else [f"차량 {i}: {s.describe()}"
                                       for i, s in enumerate(slots, start=1)]


def _opponent_mix(env) -> str:
    """The short "who are the other cars" line the session header shows."""
    if env.M < 2:
        return ""
    slots = getattr(env, "slots", None)
    if slots is None:
        return str(env.ecfg.opponent)
    from ..opponent_slots import mix_summary
    return mix_summary(slots)
#: A card with less than this free cannot hold a viewer session, so it is not a candidate however
#: idle it looks. A session is a track, a policy and the frame buffers; 1.5 GiB is the smallest one
#: measured here with room to spare.
VIEWER_MIN_FREE_BYTES = 1.5 * 2 ** 30


def auto_device() -> str:
    """The card the viewer should run on: the CUDA device with the most memory free, else the CPU.

    `torch.device("cuda")` is device 0, and device 0 is where training runs -- so "auto" put the
    viewer on the busy card every time and both crawled. `$F1SIM_VIEWER_DEVICE` overrides outright.

    The measure is the FRACTION of each card that is free, not the number of bytes. Bytes picked
    the training card on this machine: a 12 GB card busy with a run still had 6.48 GB free against
    an idle 8 GB card's 6.46, so the bigger card won by 0.02 GB while one of them was working and
    the other was not -- 56 % free against 86 %. A fraction says "not in use", which is the thing
    actually being asked. Cards with too little free memory to hold a session are dropped first,
    so an almost-empty tiny card cannot win on percentage alone.

    11-02: the BIGGEST card with room wins instead (on this machine the 4070, the fast one). The user's rule is that
    the console owns the 4070 while it is open: a training run there is paused for as long as the console uses the card
    (docs/research/plan-output-2026-11-01/tools/gpu_guard3.sh). By free fraction the viewer had landed on the 5060 next
    to a run that left it 2.3 GB, and drove at 0.76x real time.
    """
    import torch
    forced = os.environ.get("F1SIM_VIEWER_DEVICE")
    if forced:
        return forced
    if not torch.cuda.is_available():
        return "cpu"
    n = torch.cuda.device_count()
    if n <= 1:
        return "cuda"
    try:
        info = [torch.cuda.mem_get_info(i) for i in range(n)]
        usable = [i for i, (free, _tot) in enumerate(info) if free >= VIEWER_MIN_FREE_BYTES]
        if not usable:
            usable = list(range(n))
        return f"cuda:{max(usable, key=lambda i: (info[i][1], info[i][0]))}"
    except Exception:
        return "cuda"


def resolve_checkpoint(run: str, runs_dir: str, latest: str = "") -> str:
    """`run` (a run name, an absolute path, a .pt file, or "latest") -> a checkpoint path.

    Every failure here is something the user can act on, so each one says which path was tried.
    """
    run = (run or "latest").strip()
    if run == "latest":
        if not latest:
            raise FileNotFoundError(f"{runs_dir} 아래에 체크포인트가 있는 런이 없습니다.")
        path = latest
    elif os.path.isabs(run):
        path = run
    else:
        path = os.path.join(runs_dir, run)
    if path.endswith(".pt"):
        if not os.path.exists(path):
            raise FileNotFoundError(f"체크포인트 파일이 없습니다: {path}")
        return path
    if not os.path.isdir(path):
        raise FileNotFoundError(f"런 디렉터리가 없습니다: {path}")
    for name in ("ppo_latest.pt", "student_latest.pt", "state_latest.pt"):
        candidate = os.path.join(path, name)
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"{path} 에 ppo_latest.pt / student_latest.pt / state_latest.pt 가 없습니다.")


#: A v2 checkpoint (`learn.model_v2`, `meta["arch"] == "v2"`) reads observation contract v2: the
#: session's env is built to emit it (`EnvConfig.obs_version` 2, the frames and history the contract
#: names), the actor runs through `learn.watch.MemoryActorRunner` (its GRU state kept between steps
#: and cleared at every episode boundary) with the grip dial as its input column, and its WP4 plans
#: are tracked by the legacy controller it was trained with.
V2_ARMS = ("legacy",)


def _v2_spec_problems(meta: Dict[str, Any], spec, skipped: List[str], env_act_dim: int) -> List[str]:
    """`obs_spec_problems` for a v2 checkpoint in a v2 session: the contract field by field."""
    from ..learn.obs import ObsSpecV2
    want = ObsSpecV2.from_dict(meta.get("obs") or {})
    labels = (("n_beams", "LiDAR 빔 수"), ("n_frames", "스캔 프레임 수"), ("frame_stride", "프레임 간격"),
              ("hist_len", "이력 행 수"), ("hist_stride", "이력 간격"), ("act_dim", "행동 차원"),
              ("speed_mode", "plan 형식"), ("ego_actions", "ego 의 지난 행동 열"))
    out = [f"{label}: 체크포인트 {getattr(want, key)} vs 이 세션 {getattr(spec, key)}"
           for key, label in labels if getattr(want, key) != getattr(spec, key)]
    if int(meta.get("act_dim", want.act_dim)) != int(env_act_dim):
        out.append(f"행동 차원: 체크포인트 {int(meta.get('act_dim'))} vs 이 세션 {int(env_act_dim)}")
    return out


def obs_spec_problems(meta: Dict[str, Any], spec, skipped: List[str], env_act_dim: int) -> List[str]:
    """Everything about this checkpoint that does not match the environment we just built.

    Why this exists: `learn.model.load_checkpoint` builds the network from the checkpoint's own
    `meta`, then copies only the tensors whose shapes still match and records the rest in
    `extra["skipped"]`. A checkpoint that disagrees with its environment therefore does not fail --
    it drives, with part of the actor at its random initialisation. The picture looks like a policy
    and is not one, which is the worst possible failure for a tool whose job is to be believed.

    The observation contract first (v1 `ObsSpec` / v2 `ObsSpecV2`): a checkpoint of one contract in a
    session built for the other is one sentence, not a list of mismatched fields -- that is the hot
    reload of a run that switched networks.

    Returns a list of sentences; empty means the model and the environment agree.
    """
    ck_v2 = (meta or {}).get("arch") == "v2"
    env_v2 = int(getattr(spec, "version", 1)) == 2
    if ck_v2 != env_v2:
        return [f"관측 계약: 체크포인트 v{2 if ck_v2 else 1} vs 이 세션 v{2 if env_v2 else 1}"]
    out: List[str] = []
    if ck_v2:
        out = _v2_spec_problems(meta, spec, skipped, env_act_dim)
        actor_skipped = sorted(k for k in (skipped or []) if k.startswith("actor."))
        if actor_skipped:
            shown = ", ".join(actor_skipped[:4]) + (" 외" if len(actor_skipped) > 4 else "")
            out.append(f"actor 가중치 {len(actor_skipped)}개가 파일에서 읽히지 않고 초기값으로 남았습니다 ({shown})")
        return out
    pairs = (
        ("n_beams", "n_beams", int(getattr(spec, "n_beams", -1)), "LiDAR 빔 수"),
        ("n_stack", "scan_stack", int(getattr(spec, "scan_stack", -1)), "스캔 스택"),
        ("proprio_dim", None, int(getattr(spec, "proprio_dim", -1)), "proprio 차원"),
    )
    for meta_key, _spec_key, env_value, label in pairs:
        want = meta.get(meta_key)
        if want is None:
            continue
        if int(want) != env_value:
            out.append(f"{label}: 체크포인트 {int(want)} vs 이 세션 {env_value}")
    want_act = meta.get("act_dim")
    if want_act is not None and int(want_act) != int(env_act_dim):
        out.append(f"행동 차원: 체크포인트 {int(want_act)} vs 이 세션 {int(env_act_dim)}")
    actor_skipped = sorted(k for k in (skipped or []) if k.startswith("actor."))
    if actor_skipped:
        shown = ", ".join(actor_skipped[:4]) + (" 외" if len(actor_skipped) > 4 else "")
        out.append(f"actor 가중치 {len(actor_skipped)}개가 파일에서 읽히지 않고 초기값으로 남았습니다 ({shown})")
    return out


def normalizer_problems(saved_spec: Dict[str, Any], env_spec, tol: float = 1e-6) -> List[str]:
    """Scalar observation contract: what the checkpoint was normalised with vs what this env uses.

    Separate from `obs_spec_problems` because these mismatches are invisible to a shape check. Every
    one of them leaves `proprio_dim`, `n_beams` and `act_dim` identical while changing what the
    numbers *mean*: `speed / v_max`, `range / range_max`, `gyro / gyro_scale`. The policy would run
    and the picture would look plausible, while the car drove on observations it never saw in
    training.

    The worker sets the ones an `EnvConfig` / `Config` can carry, so anything still different here
    is something that could not be applied -- and is a refusal, not a warning.
    """
    out: List[str] = []
    labels = {"v_max": "속도 정규화 v_max", "range_max": "LiDAR range_max",
              "gyro_scale": "자이로 정규화", "accel_scale": "가속도 정규화",
              "att_scale": "roll/pitch 정규화"}
    for key in NORMALIZER_FIELDS:
        want = saved_spec.get(key)
        if want is None:
            continue
        have = getattr(env_spec, key, None)
        if have is None:
            continue
        if abs(float(want) - float(have)) > tol:
            out.append(f"{labels[key]}: 체크포인트 {float(want):g} vs 이 세션 {float(have):g}")
    return out


def where_of(exc: BaseException) -> str:
    """Which stage of the console's mental model an exception belongs to."""
    name = type(exc).__name__
    if isinstance(exc, StartConfigError):
        return "설정"
    if isinstance(exc, FileNotFoundError):
        return "체크포인트"
    if "CUDA" in str(exc) or "cuda" in name.lower() or "OutOfMemory" in name:
        return "GPU"
    if isinstance(exc, ValueError):
        return "설정"
    return "세션 준비"


def _copy(a) -> np.ndarray:
    """A numpy array that owns its memory.

    `tensor.float().cpu().numpy()` is a *view* of the tensor's storage whenever `float()` and
    `cpu()` are both no-ops, which they are for a float32 tensor already on the CPU. Sending that
    across the pipe is fine only because pickling copies; keeping it in a cache, or handing it to
    the bounded slot, is not -- the next step rewrites the frame that is already queued.
    """
    return np.array(a, copy=True)




def prop_batches(track) -> list:
    """`geometry.prop_batches`, with its failure reported as this module's `StartConfigError`.

    The obstacle stays in the simulation whether or not it can be drawn, so a prop that will not
    build refuses the session rather than vanishing from the screen -- see `geometry.prop_batches`.
    """
    try:
        return _prop_batches_impl(track)
    except PropBuildError as exc:
        raise StartConfigError(str(exc)) from exc


def _physics_fell_back(session) -> Optional[bool]:
    """Has `Simulator._guarded` swapped either compiled physics callable for its eager original?

    None when there is nothing to fall back from -- CPU, or compiling switched off -- because
    "False" there would read as "the compiled path is holding", which is a different claim.
    """
    try:
        sim = session["env"].sim
        if sim.device.type != "cuda" or not sim.cfg.sim.compile:
            return None
        # Only the callables that were actually wrapped can have fallen back. `Simulator.__init__`
        # sets `_roll = _roll_physics; _post = _post_roll` first and then replaces them, but it
        # replaces `_post` only in "reduce-overhead" mode -- so in the default mode `_post` is the
        # bare method by construction, and reading that as a fallback reports one that never
        # happened. (It did: the first run of this check said the physics had fallen back on both
        # maps while the RTF sat at 1.00, which is what gave it away.)
        wrapped = ["_roll"] + (["_post"] if sim.cfg.sim.compile_mode == "reduce-overhead" else [])
        eager_names = {"_roll": "_roll_physics", "_post": "_post_roll"}
        return any(getattr(getattr(sim, attr, None), "__qualname__", "").endswith(eager_names[attr])
                   for attr in wrapped)
    except Exception:
        return None


class SimWorker:
    """Owns the torch side. One instance per console process."""

    def __init__(self, control, frames):
        self.control = control            # duplex Connection to the console
        self.frames = frames              # one-way Connection, worker -> console
        self.gen = -1                     # generation currently being simulated
        self.prepare_gen: Optional[int] = None   # generation being built right now
        self.cancel_gen: Optional[int] = None
        self.seq = 0                      # frames produced in this generation
        self.running = False
        self.paused = False
        self.alive = True
        self.cfg: Optional[P.SessionConfig] = None
        self.session: Optional[Dict[str, Any]] = None
        self._track_cache: "OrderedDict[str, Any]" = OrderedDict()
        self._slot = LatestSlot(OUTBOUND_CAPACITY)
        self._sender = threading.Thread(target=self._send_loop, name="frame-sender", daemon=True)
        self._sender.start()
        self._sim_thread: Optional[threading.Thread] = None
        self._sim_rate = 0.0
        self._last_send = 0.0
        self._min_send_dt = 1.0 / MAX_FRAME_HZ
        # (11-26, the user: "콘솔에서 같이 보여주게") a checkpoint's state decoder is drawn by default; 표시 > 디코더 turns it off
        self._overlay = {"saliency": False, "internals": False, "plan": True, "decoder": True}
        self._sal_cache: Optional[np.ndarray] = None
        #: (car, steer, speed, received) from the console's keyboard driving (`CMD_MANUAL`), None when off
        self._manual: Optional[Tuple[int, float, float, float]] = None
        self._sal_time = 0.0
        self._focus = 0
        self._say_lock = threading.Lock()
        self._pending: "deque[dict]" = deque()      # commands for the sim thread
        self._pending_lock = threading.Lock()
        self._queued_start: Optional[dict] = None
        self._shutdown_requested = False
        self._heartbeat_raised = False
        #: Set while a new session is being built. The outgoing session stays *alive* -- so a
        #: cancel is free and its map stays on screen -- but stops stepping. See `_build_hold`.
        self._hold = False
        self._hold_parked = threading.Event()
        self._hold_parked_ok = False      # did the outgoing session confirm it stopped stepping?
        #: sessions whose simulation thread would not stop. Held so their tensors stay alive under
        #: the thread that is still using them; never freed, never stepped again.
        self._stuck: List[Dict[str, Any]] = []
        #: CUDA memory sampled at each session boundary, so repeated map switching can be shown to
        #: settle rather than assumed to. Bounded: only the last few boundaries are kept.
        self._mem_trace: "deque[dict]" = deque(maxlen=64)

    # ================================================================ plumbing
    def cuda_mem(self) -> Optional[Dict[str, Any]]:
        """Live vs cached vs driver-visible CUDA bytes, in MB.

        `nvidia-smi` alone cannot answer "did this leak": the caching allocator never returns freed
        blocks to the driver, so a flat process footprint and a growing one look the same from
        outside. `allocated` is live tensors, `reserved` is what the allocator holds either way, and
        `driver` is what the process is actually charged -- which also covers what the allocator
        does not account for at all (CUDA graph pools, cuBLAS/cuDNN workspaces, the context).
        """
        try:
            import torch
            if not torch.cuda.is_available():
                return None
            MB = 1024.0 * 1024.0
            free_b, total_b = torch.cuda.mem_get_info()
            return {
                "allocated_mb": round(torch.cuda.memory_allocated() / MB, 1),
                "reserved_mb": round(torch.cuda.memory_reserved() / MB, 1),
                "max_reserved_mb": round(torch.cuda.max_memory_reserved() / MB, 1),
                # device-wide, so it moves with other processes too; kept for continuity with the
                # nvidia-smi series and labelled as such
                "device_used_mb": round((total_b - free_b) / MB, 1),
            }
        except Exception:
            return None

    def _mark_mem(self, where: str, **extra) -> None:
        m = self.cuda_mem()
        if m is not None:
            self._mem_trace.append(dict(where=where, gen=self.gen, **extra, **m))

    def say(self, kind: str, **fields) -> None:
        """Status back to the console, on the control channel so it stays ordered with acks.

        Locked because the simulation thread sends its own acks: `Connection.send` is not
        documented to be thread safe, and two interleaved pickles on one pipe is a corrupt stream.
        """
        with self._say_lock:
            try:
                self.control.send(P.message(kind, **fields))
            except (BrokenPipeError, OSError, EOFError):
                self.alive = False          # the console is gone; stop talking, keep tidying up

    def _send_loop(self) -> None:
        """Drains the bounded slot onto the pipe.

        Its own thread on purpose: if the console stops reading, the pipe fills and *this* thread
        blocks, while the simulation carries on and the slot quietly drops the frames nobody is
        going to see. The alternative -- sending from the simulation thread -- makes the physics
        run at the speed of the slowest consumer.
        """
        while True:
            item = self._slot.get(timeout=0.25)
            if item is None:
                if self._slot.closed:
                    return
                continue
            try:
                self.frames.send(item)
            except (BrokenPipeError, OSError, EOFError, ValueError):
                return                      # renderer gone: stop sending, never stop simulating

    def _drain_slot(self) -> None:
        """Throw away frames still waiting to be sent. Used at a generation swap so the console is
        not handed the previous map's cars after the new map's geometry."""
        while len(self._slot):
            if self._slot.get(timeout=0.0) is None:
                break

    def emit_frame(self, payload: dict, gen: int) -> None:
        if gen != self.gen:
            return
        payload["created_monotonic"] = _now()
        payload["worker_dropped"] = self._slot.dropped
        self._slot.put(payload)

    def stage(self, gen: int, name: str, note: str = "") -> None:
        self.say(P.MSG_STAGE, gen=gen, stage=name, note=note)
        self._check_cancel(gen)

    def _check_cancel(self, gen: int) -> None:
        """Drain pending control messages during a long build so cancel actually cancels.

        Preparing a session is the one place where the worker is busy for many seconds without
        looping. Polling here is what makes 취소 responsive rather than decorative.
        """
        while self.alive and self.control.poll():
            try:
                msg = self.control.recv()
            except (EOFError, OSError):
                self.alive = False
                break
            self.handle(msg, preparing=gen)
        if not self.alive or self._shutdown_requested:
            raise Cancelled()
        if self.cancel_gen is not None and self.cancel_gen == gen:
            raise Cancelled()

    # ================================================================ catalogue
    def map_catalog(self) -> Dict[str, object]:
        """The base tracks the console lists, in the project's three groups.

        Three, not five, and base tracks rather than loader names: `real/korea26` is one row, and
        the direction, obstacle family and seed that used to be baked into its name
        (`real:korea_2026_competition+rlobs213~mir~rev`) are the picker's three controls. The
        grouping is `f1sim.tracks`' own -- the same `SplitRule`s that generate `TRAIN_TRACKS` --
        so the list and the training split cannot disagree about what "학습" means.

        `entries` carries every track in the catalogue, not only the grouped ones, so the console's
        search box reaches `rt/silverstone` and `gym/levine` without a group for them. What the
        worker adds over the registry is its own filesystem: which racetrack directories and gym
        maps are actually present here, and which scenes the user has saved.
        """
        from .. import maps
        from .. import tracks as T

        scene_ids = [f"scene/{n}" for n in maps.scene_names()]
        groups = T.groups(scene_ids=scene_ids)
        entries = {e.id: {"id": e.id, "family": e.family, "family_label": e.family_label,
                          "display": e.display, "legacy": e.legacy, "note": e.note,
                          "obstacles": list(e.obstacle_options()),
                          # How many obstacles the map's author placed. Only an editor scene can
                          # have any; it is what the 장애물 labels count, so the console knows it
                          # without opening a map.
                          "props": T.scene_props(e.id) or 0}
                   for e in T.catalog(extra=[t for ids in groups.values() for t in ids])}
        summaries = {g: T.split_summary(T.GROUP_SPLIT[g]) for g in groups if g in T.GROUP_SPLIT}
        # only the maps the work is about (tracks.CONSOLE_TRACKS); the rest stays loadable by name. Each keeps the group
        # the split gives it; one the split never placed (Korea 2026, the venue every current run trains on) is 학습.
        keep = [t for t in T.CONSOLE_TRACKS if t in entries]
        if keep:
            keep += [t for t in entries if t.startswith("scene/")]      # what the user builds in the 환경 page stays listed
            placed = {t for ids in groups.values() for t in ids}
            groups = {g: [t for t in ids if t in keep] for g, ids in groups.items()}
            groups[T.GROUP_TRAIN] = groups.get(T.GROUP_TRAIN, []) + [t for t in keep if t not in placed and not t.startswith("scene/")]
            groups = {g: ids for g, ids in groups.items() if ids}
            entries = {t: entries[t] for t in keep}
        return {"groups": groups, "entries": entries, "splits": summaries}

    def describe_checkpoint(self, run: str) -> dict:
        """Read a checkpoint's metadata without building anything."""
        import torch
        from ..learn import common
        from ..learn.model import controller_arm_of
        from ..learn.watch import checkpoint_speed_cap, describe_checkpoint_line, latest_run
        ckpt = resolve_checkpoint(run, common.RUNS_DIR, latest_run())
        from . import state_policy
        skind = state_policy.state_kind(ckpt)
        if skind:
            # a state teacher / grid student (`state_policy`): its own description, no v1 / v2 metadata to read
            ck = state_policy.load(ckpt)
            return {"run": run, "path": ckpt, "file": os.path.basename(os.path.realpath(ckpt)),
                    "age_s": max(0.0, time.time() - os.path.getmtime(ckpt)),
                    "progress": state_policy.describe(ck, skind, ckpt),
                    "metrics": "직접 행동 20 Hz · 속도 상한 10 m/s" + (" · 참 상태(오라클, 실차 불가)" if skind == "teacher" else ""),
                    "speed_cap": 10.0, "cond_source": "", "controller_arm": "legacy"}
        extra = (torch.load(ckpt, map_location="cpu", weights_only=True) or {}).get("extra", {})
        blob = torch.load(ckpt, map_location="cpu", weights_only=False) or {}
        extra = blob.get("extra", {})
        cond = ((blob.get("meta") or {}).get("cond") or {})
        metrics = extra.get("metrics") or {}
        bits = []
        if "collision_rate" in metrics:
            bits.append(f"충돌률 {metrics['collision_rate']:.2f}")
        if "progress_rate_mps" in metrics:
            bits.append(f"{metrics['progress_rate_mps']:.1f} m/s")
        lap = metrics.get("lap_time_s")
        if lap and lap == lap:
            bits.append(f"랩 {lap:.1f} s")
        return {
            "run": run,
            "path": ckpt,
            "file": os.path.basename(ckpt),
            "age_s": max(0.0, time.time() - os.path.getmtime(ckpt)),
            "progress": describe_checkpoint_line(extra, ckpt),
            "metrics": ("저장 시점: " + " · ".join(bits)) if bits else "체크포인트에 지표 기록 없음",
            "speed_cap": checkpoint_speed_cap(extra, ckpt, fallback=None),
            # What kind of policy this is, so the form can follow the checkpoint rather than make the
            # person remember: a dial policy already slows itself for the floor it is told about, and
            # a tracker clamp on top of that was measured worse on every friction (research note §7).
            "cond_source": str(cond.get("source") or ""),
            "controller_arm": controller_arm_of(blob),
        }

    # ================================================================ session build
    def load_track(self, name: str):
        from ..learn import common
        if name.startswith(("scene:", "scene/")):
            # An editor scene is edited and driven again inside one worker lifetime; a cached
            # track would be the scene as it was the first time. `maps.load` keys its own cache
            # on the files' mtimes, so a reload here is cheap when nothing changed.
            self._track_cache.pop(name, None)
        if name in self._track_cache:
            self._track_cache.move_to_end(name)
            return self._track_cache[name]
        try:
            tracks, _ = common.load_tracks([name], racelines=False, drop_infeasible=False)
        except Exception as exc:
            raise StartConfigError(f"맵 '{name}' 을 읽지 못했습니다: {exc}") from exc
        if not tracks:
            raise StartConfigError(f"맵 '{name}' 을 찾지 못했습니다. 목록에서 다시 골라 주세요.")
        track = tracks[0]
        self._track_cache[name] = track
        while len(self._track_cache) > TRACK_CACHE_SIZE:
            self._track_cache.popitem(last=False)
        return track

    def build_session(self, cfg: P.SessionConfig, gen: int) -> dict:
        """Everything from a config to a stepping simulator. Raises Cancelled if abandoned.

        Runs on the control thread, and deliberately: `torch.compile`'s CUDA graph trees keep
        per-thread state, so a graph captured on the simulation thread would not be reused and the
        session would silently fall back to eager. The warmup steps below are the capture.
        """
        import torch
        from ..gym_env import EnvConfig
        from ..learn import common
        from ..learn.model import load_checkpoint
        from ..learn.watch import (Introspector, actor_runner, checkpoint_speed_cap, dial_for,
                                   describe_checkpoint_line, latest_compatible_run, latest_run,
                                   viewer_config)

        self.stage(gen, "checkpoint")
        if (cfg.run or "latest").strip() == "latest":
            # For an unattended "latest", resolve to the newest run this worker can actually open:
            # it loads with no opt-in flag, so a non-legacy controller arm or a conditional
            # checkpoint is refused by `load_checkpoint` and the session would fail on the run the
            # user is least surprised by. `latest_run()` keeps meaning "newest" for `describe` and
            # for the training side. Every skipped run is reported, so this is a visible choice
            # rather than a silent substitution.
            chosen, skipped = latest_compatible_run(allowed_controller=cfg.controller)
            for name, why in skipped:
                self.say(P.MSG_LOG, gen=gen,
                         text=f"'{name}' 건너뜀: {why} — 이 뷰어는 기본 컨트롤러로 실행합니다")
            if not chosen and skipped:
                raise StartConfigError(
                    "기본 컨트롤러로 열 수 있는 런이 없습니다: "
                    + ", ".join(f"{n}({w})" for n, w in skipped)
                    + ". 런을 직접 고르거나, 해당 런타임을 설치하는 호출자로 실행해 주세요.")
            ckpt_path = resolve_checkpoint(chosen or "latest", common.RUNS_DIR, latest_run())
            self.say(P.MSG_LOG, gen=gen,
                     text=f"체크포인트: {os.path.basename(os.path.dirname(ckpt_path))}"
                          f"/{os.path.basename(ckpt_path)}")
            # The MSG_LOG above is transient -- the console overwrites it on READY. The facts are
            # what the header keeps, so the substitution stays visible after the session starts.
            autoselect = {"requested": "latest", "skipped": [list(t) for t in skipped]}
        else:
            autoselect = None
            ckpt_path = resolve_checkpoint(cfg.run, common.RUNS_DIR, latest_run())

        device = torch.device(auto_device() if cfg.device == "auto" else cfg.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise StartConfigError("CUDA 를 쓸 수 없습니다 (torch.cuda.is_available() = False). 장치를 cpu 로 바꿔 주세요.")
        if device.type == "cuda":
            torch.cuda.set_device(device.index if device.index is not None else 0)
        # Nothing to compile on the CPU: inductor leaves this graph of hundreds of tiny ops alone.
        compile_enabled = bool(cfg.compile) and device.type == "cuda"

        # The plan-controller arm this session installs. A checkpoint trained under a non-legacy
        # arm may only run under that same arm; legacy-trained weights may run under any arm (the
        # benchmark's declared cross-runtime case, and the configuration that scored best).
        arm = str(getattr(cfg, "controller", "legacy") or "legacy")
        if arm not in viewer_arms():
            raise StartConfigError(f"plan 제어기 '{arm}' 은 이 뷰어가 지원하지 않습니다 "
                                   f"({' / '.join(viewer_arms())}).")
        if arm not in ("legacy", "auto") and int(cfg.cars_per_race) > 1:
            raise StartConfigError(f"plan 제어기 '{arm}' 은 레이스당 차량 수 1에서만 지원합니다 "
                                   f"(학습·벤치마크와 같은 조건). 레이스당 차량 수를 1로 두거나 legacy 를 고르세요.")
        estimator_path = ""
        # A state_rl teacher or a LiDAR grid student (`state_policy`, 11-01) is not the v1 / v2 format: its own
        # contract (a direct command at its teacher's rate, the v1 observation or the privileged state) and runner.
        from . import state_policy
        skind = state_policy.state_kind(ckpt_path)
        state_ck = None
        if skind:
            state_ck = state_policy.load(ckpt_path)
            model, extra, is_v2 = None, {}, False
            # a trajectory checkpoint is a plan session (the console draws the plan MAP follows); else direct
            mode = "plan" if state_policy.is_plan(state_ck) else "direct"
            recorded, policy_checkpoint, controller_record, embedded = "legacy", None, None, None
            if arm != "legacy":
                self.say(P.MSG_LOG, gen=gen, text=f"plan 제어기 '{arm}' 은 직접 행동 체크포인트에 적용되지 않아 legacy 로 실행합니다")
            arm, estimator_path = "legacy", ""
            if bool(getattr(cfg, "opponent_speed_limit", False)) or bool(getattr(cfg, "obstacle_speed_limit", False)):
                self.say(P.MSG_LOG, gen=gen, text="앞차·장애물 감속은 v2 정책의 출력을 쓰므로 이 체크포인트에는 적용하지 않습니다")
            speed_cap = float(cfg.speed_cap or 10.0)
        else:
            # Peek the arm the checkpoint was trained under before loading, so a mismatch is a start
            # message that names the setting to change rather than the loader's refusal.
            from ..learn.model import controller_arm_of
            from ..learn.grip_runtime import automatic_selection_refusal, validate_runtime_checkpoint
            policy_checkpoint = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=True)
            recorded = controller_arm_of(policy_checkpoint)
            if recorded != "legacy" and recorded != arm:
                raise StartConfigError(f"{os.path.basename(ckpt_path)}: '{recorded}' 제어기로 학습된 체크포인트입니다. "
                                       "자동 주행에는 기본 정책 또는 자동 제어로 학습된 체크포인트를 선택하세요.")
            is_v2 = (policy_checkpoint.get("meta") or {}).get("arch") == "v2"
            if is_v2 and arm not in V2_ARMS:
                # A v2 policy plans in WP4 (four waypoints x curvature, speed), trained and evaluated under
                # the legacy tracker only (`ppo_v2` refuses a controller arm); the grip / clearance arms
                # read a plan's speed columns as linear's two speeds -- the car's controller node refuses
                # the same combination. "자동" asks the worker to choose, so it chooses legacy and says so.
                if arm == "auto":
                    self.say(P.MSG_LOG, gen=gen, text="v2 정책(WP4 plan)은 legacy 제어기로 학습된 정책이라 "
                                                      "자동 제어기 대신 legacy 로 주행합니다")
                    arm = "legacy"
                else:
                    raise StartConfigError(
                        f"{os.path.basename(ckpt_path)}: v2 정책(WP4 plan)은 legacy 제어기로만 주행합니다. "
                        f"'{arm}' 은 plan 의 속도 열을 linear 형식의 두 속도로 읽는 제어기라 WP4 계획을 해석하지 "
                        f"못합니다. 제어기를 legacy 로 두세요.")
            controller_record = validate_runtime_checkpoint(policy_checkpoint, arm)
            if autoselect:
                refusal = automatic_selection_refusal(controller_record)
                if refusal is not None:
                    raise StartConfigError(refusal)
            model, extra = load_checkpoint(ckpt_path, device, allow_controller=(arm != "legacy"))
            if recorded == "auto":
                from ..learn.policy_adaptation import require_exact_actor
                require_exact_actor(model, policy_checkpoint)
            model.eval()
            act_dim = model.meta.get("act_dim", 2)
            from ..mpc import ACT_DIM as PLAN_DIM
            if act_dim not in (2, PLAN_DIM):
                raise StartConfigError(
                    f"{os.path.basename(ckpt_path)}: 행동 차원 {act_dim} 은 예전 plan 표현입니다 "
                    f"(현재는 {PLAN_DIM}). 더 최신 런을 고르세요.")
            mode = "plan" if act_dim == PLAN_DIM else "direct"
            if bool(getattr(cfg, "opponent_speed_limit", False)) and (
                    mode != "plan" or getattr(getattr(model, "actor", None), "near_car", None) is None):
                raise StartConfigError(
                    f"{os.path.basename(ckpt_path)}: 앞차 충돌 방지 감속은 정책 신경망의 '가장 가까운 차' 추정 출력을 씁니다 — "
                    f"이 체크포인트에는 그 출력이 없습니다(v2 체크포인트만 있습니다). 앞차 감속을 끄거나 v2 체크포인트를 고르세요.")
            if bool(getattr(cfg, "obstacle_speed_limit", False)) and (
                    mode != "plan" or getattr(getattr(model, "actor", None), "near_car", None) is None):
                raise StartConfigError(
                    f"{os.path.basename(ckpt_path)}: 장애물 충돌 방지 감속은 앞차를 멈춰 선 장애물로 보지 않도록 정책 신경망의 "
                    f"'가장 가까운 차' 추정 출력을 씁니다 — 이 체크포인트에는 그 출력이 없습니다(v2 체크포인트만 있습니다). "
                    f"장애물 감속을 끄거나 v2 체크포인트를 고르세요.")
            if mode == "direct" and arm != "legacy":
                # The grip arms bound the *plan tracker*; a direct-action checkpoint has none. Refusing
                # the session for a setting that cannot apply (the deployment default is fixed_low)
                # made every direct checkpoint unopenable; say what happened and run it as it is.
                self.say(P.MSG_LOG, gen=gen,
                         text=f"plan 제어기 '{arm}' 은 직접 행동(direct) 체크포인트에 적용되지 않아 legacy 로 실행합니다")
                arm = "legacy"
                estimator_path = ""
            embedded = controller_record if recorded == "auto" else None
            if (arm == "auto" or arm.startswith("estimated")) and embedded is None:
                from .console.protocol import SessionConfig as _SC
                estimator_path = (getattr(cfg, "estimator", "") or "").strip() or _SC.default_estimator()
                if not estimator_path or not os.path.isfile(estimator_path):
                    if arm == "auto":
                        self.say(P.MSG_LOG, gen=gen,
                                 text="자동 노면 추정 모델이 없어 기본 제어기(legacy)로 주행합니다. "
                                      "추정기를 쓰려면 F1SIM_GRIP_ESTIMATOR 를 지정하세요.")
                        arm, estimator_path = "legacy", ""
                    else:
                        raise StartConfigError(
                            f"제어기 '{arm}' 는 노면 추정 모델이 필요합니다. F1SIM_GRIP_ESTIMATOR 를 "
                            f"지정하거나, 제어기를 'legacy' 로 두세요 (기본값).")
            speed_cap = float(cfg.speed_cap or checkpoint_speed_cap(extra, ckpt_path))
        self._check_cancel(gen)

        # The scenario, resolved once. `cfg.map_name` may be the short grammar with an open seed
        # (`real/bb22-1@rev#line:*`); `scenario()` draws that seed from `cfg.seed`, and everything
        # downstream -- the loader, the geometry stage, the facts strip -- uses the concrete one.
        try:
            scenario = cfg.scenario()
        except Exception as exc:
            raise StartConfigError(f"맵 '{cfg.map_name}': {exc}") from exc
        map_legacy = scenario.legacy()
        session_scenario = scenario.short()
        self.stage(gen, "map", session_scenario)
        # walls as smooth curves, not 5 cm grid stairs (11-17, `Track.with_smooth_walls`): what the console draws is what
        # the car hits and the LiDAR sees. Policies trained on the stairs drive it too (walls within ~4 cm).
        from .. import maps as _maps
        track = self.load_track(_maps.smooth_name(map_legacy))
        self._check_cancel(gen)

        races = max(1, int(cfg.races))
        grid = max(1, int(cfg.cars_per_race))
        n_cars = races * grid                      # a product: nothing to truncate
        try:
            slots = cfg.slots()
            if slots is not None:
                from ..opponent_slots import validate_slots
                validate_slots(slots, grid)
        except ValueError as exc:
            raise StartConfigError(f"상대차 표: {exc}") from exc
        if slots is not None and grid < 2:
            slots = None                       # a solo session has no other car to configure
        # A layout made by hand turns the training generator on whatever the obstacle choice: its pieces live in
        # the generator's slots (`prop_layout`).
        custom = getattr(cfg, "prop_layout", None)
        proc_on = bool(getattr(cfg, "procedural", False)) or custom is not None
        if proc_on and grid > 1:
            slots, how = procedural_opponents(slots, grid - 1)
            try:
                from ..opponent_slots import validate_slots
                validate_slots(slots, grid)    # again: this table is not the one validated above
            except ValueError as exc:
                raise StartConfigError(
                    f"장애물 '학습과 같음' 의 상대차를 만들지 못했습니다: {exc}") from exc
            if how != "kept":
                from ..opponent_slots import mix_summary
                self.say(P.MSG_LOG, gen=gen,
                         text=(f"장애물 '학습과 같음': 주행선 위에 장애물이 있어 raceline 티처는 "
                               f"쓸 수 없습니다(격자에 없는 물체라 보지 못합니다). 다른 차를 학습 때와 "
                               f"같은 상대로 {'맞췄' if how == 'built' else '바꿨'}습니다 — "
                               f"{mix_summary(slots)}."))
        need_rl = grid > 1 and (any(sl.teacher_driven for sl in slots) if slots is not None
                                else cfg.opponent == "teacher")
        ego_kind = str(getattr(cfg, "ego_kind", "policy") or "policy")
        if ego_kind in common.EGO_PLANNER_KINDS:
            need_rl = True                         # the ego itself drives the line
        if ego_kind == "aurorus" or any(sl.driver.external == "aurorus" for sl in (slots or [])):
            need_rl = True                         # an AuRoRus car follows the line too
        if skind == "teacher":
            need_rl = True                         # the teacher's space-time car channel reads the line's speed profile

        self.stage(gen, "raceline")
        rls = None
        try:
            from .. import raceline as _rl_mod
            from ..raceline import Raceline
            # A cold cache here is twenty to seventy minutes in the minimum-time solver, and until
            # this line existed the console showed "레이싱 라인 준비 중" for the whole of it with
            # nothing else -- which is what a hang looks like, and is what it was reported as. The
            # sink is removed again in `finally` because it captures `gen`: left installed, a later
            # build would report progress against a session that had already been cancelled.
            prev = _rl_mod.progress_to(lambda text: self.say(P.MSG_STAGE, gen=gen,
                                                             stage="raceline", note=text))
            try:
                if need_rl:
                    # Something will drive on it -- a teacher opponent -- so it has to exist, and a
                    # cold cache is worth the wait, which the progress sink above makes visible.
                    rls = [Raceline.build_cached(track, **TRAIN_LINE)]
                else:
                    # Nothing drives on it. A policy steers from its own LiDAR and never reads a
                    # raceline, so here the line is only something to *draw*, and a drawing is not
                    # worth twenty minutes to an hour of minimum-time optimisation. The user, on
                    # exactly this: "다른 레이싱라인을 쓰는 정책을 쓸 때만 해야지 내 학습 정책과 일반
                    # ros 키는데에도 왜자꾸 쳐 하는건데". Cached, it is drawn; not cached, it is not.
                    try:
                        rls = [Raceline.build_cached(track, cache_only=True, **TRAIN_LINE)]
                    except _rl_mod.RacelineCacheMiss:
                        rls = None
                        self.say(P.MSG_LOG, gen=gen,
                                 text="레이싱 라인이 캐시에 없어 그리지 않습니다 — 주행에는 필요 "
                                      "없으므로 최적화하지 않습니다 (teacher 상대차를 넣으면 그때 만듭니다).")
            finally:
                _rl_mod.progress_to(prev)
        except Exception as exc:
            # The line is only drawn unless teacher opponents actually drive it.
            if need_rl:
                raise StartConfigError(
                    f"이 맵의 레이싱 라인을 만들지 못해 teacher 상대차를 넣을 수 없습니다: {exc}") from exc
            self.say(P.MSG_LOG, gen=gen, text=f"레이싱 라인 생략(그리기용): {exc}")
        self._check_cancel(gen)

        self.stage(gen, "env")
        # The observation the checkpoint was trained on, as its run recorded it -- for a v2 network
        # its own contract when the run wrote none (`meta["obs"]` is what the network was built for).
        spec = extra.get("spec") or ((model.meta.get("obs") or {}) if is_v2 else {})
        if is_v2:
            # contract v2: the env emits {"scan": the newest n_frames, "ego": the 42-wide vector (210
            # with the issued actions)}
            # (`F1VecEnv._obs_v2`, the same assembly as the car's `ObsBuilderV2`), with the frames and
            # history the contract names; v1's action history, attitude and accelerometer are not in it
            from ..learn.obs import ObsSpecV2
            obs_kw = dict(obs_version=2, scan_stack=int(spec["n_frames"]), scan_stride=int(spec["frame_stride"]),
                          hist_len=int(spec["hist_len"]), hist_stride=int(spec["hist_stride"]),
                          # with or without the issued actions (`ObsSpecV2.ego_actions`; a spec older
                          # than the field had them)
                          ego_actions=bool(ObsSpecV2.from_dict(spec).ego_actions))
        else:
            obs_kw = dict(scan_stack=spec.get("scan_stack", 3), scan_stride=spec.get("scan_stride", 1),
                          hist_len=spec.get("hist_len", 0), hist_stride=spec.get("hist_stride", 2))
        if skind:
            # the v1 observation with this checkpoint's scan frames / stride (a teacher reads one scan of its own)
            _sc = state_policy.contract(state_ck, skind)
            obs_kw = dict(obs_version=1, scan_stack=_sc["frames"], scan_stride=_sc["stride"], hist_len=0, hist_stride=2)
        exp_meta = extra.get("experiment") or {}
        from ..learn.common import plan_output_of
        _plan_out = plan_output_of(extra)
        _pf = str(getattr(cfg, "plan_follower", "auto") or "auto")
        if skind == "plan" and _pf in ("map", "mpc", "ideal", "track"):
            # (11-27) a plan_rl checkpoint: the console's follower choice (map / mpc / ideal) -- read below by the ideal switch,
            # `state_policy.StatePolicyRunner` (PlanRunner's mode) and `state_policy.describe`; "auto" keeps F1SIM_PLAN_MODE.
            # (12-01) "track" = the time follower (`plan_follow.PlanFollower`), the simulator app's real-car default: the env is
            # built as the checkpoint's own (its MAP stays for any traffic), the runner drives its rows on external commands
            os.environ["F1SIM_PLAN_MODE"] = _pf
        elif skind == "plan":                  # "auto": what the worker was started with (an earlier session's choice undone)
            if _PLAN_MODE0 is None:
                os.environ.pop("F1SIM_PLAN_MODE", None)
            else:
                os.environ["F1SIM_PLAN_MODE"] = _PLAN_MODE0
        if _pf in ("mpc", "map") and mode == "plan":
            # the console's choice over the checkpoint's own (`SessionConfig.plan_follower`)
            _plan_out = dict(_plan_out, plan_follower=_pf)
            if _pf == "mpc":
                _plan_out.pop("plan_follower_map", None)
                _plan_out.pop("decision_every", None)        # a held plan is MAP's waypoints; the iLQR re-plans

        proc_kw, proc_src = {}, ""
        layout_seed = getattr(cfg, "layout_seed", None)
        hold_layout = proc_on and (custom is not None or layout_seed is not None)
        run_max_props = 0
        if proc_on:
            if scenario.choice:
                raise StartConfigError(
                    f"장애물 '학습과 같음' 은 맵에 굽는 장애물('{scenario.choice}')과 함께 쓸 수 없습니다 — "
                    f"맵은 장애물 없이 고르세요.")
            proc_kw, proc_src = procedural_settings(ckpt_path, getattr(cfg, "collision_mode", "soft"))
            if not os.environ.get("F1SIM_PROP_BANK"):
                # the box bank follows the chosen map: its training world's, when one was built (11-15)
                try:
                    _wb = world_prop_bank(scenario.entry.legacy if scenario.track else "")
                except Exception:
                    _wb = None
                if _wb and _wb != proc_kw.get("procedural_bank"):
                    proc_kw["procedural_bank"] = _wb
                    proc_src = f"{proc_src} · 상자 배치는 이 지도의 학습 세계 것"
            run_max_props = int(proc_kw.get("procedural_max_props") or 0)
            if custom is None:
                # How many of each drawn layout's pieces the session lays (11-06): default "uniform" = 1 .. all, as the training
                # world draws them (the user: "최대한 다양한 상황", and the console laid all 14-18 while training drew 1 .. all);
                # F1SIM_PROP_COUNT=all for every piece, =N for at most N (`ProceduralObstacles` count "max<N>")
                n_ = os.environ.get("F1SIM_PROP_COUNT", "uniform")
                proc_kw["procedural_count"] = ("uniform" if n_ == "uniform" else "fixed" if n_ in ("all", "fixed")
                                               else f"max{int(n_)}")
            if custom is not None:
                # Room for 장애물 편집 (`CONSOLE_PROP_SLOTS`); a seed's session keeps the run's own count, which is
                # also what its draw keeps.
                proc_kw["procedural_max_props"] = max(CONSOLE_PROP_SLOTS, run_max_props, len(custom) + CONSOLE_PROP_SPARE)
                proc_kw["procedural_obstacles"] = 1.0
        env_cfg = EnvConfig(
            speed_cap=speed_cap, action_mode=mode, race_size=grid,
            opponent=("slots" if slots is not None else cfg.opponent),
            opponent_slots=slots,
            # A v2 (WP4) policy races scripted cars that plan LINEAR, the race its boot camp trains in
            # and the measured choice of the wp4 label gates (RESULTS 7); a league checkpoint in the
            # table plans in its own format and is shown its own observation (`learn.seat_obs`). A v1
            # session is the one it always was.
            opponent_speed_mode=("linear" if is_v2 and mode == "plan" and grid > 1
                                 and (slots is not None or cfg.opponent != "policy") else None),
            max_steps=int(cfg.episode_s * 40),
            # opponents at the policy's own cap and the teacher at full raceline pace. With a slot
            # table each car carries its own scale and its own cap instead, and `selfplay_front_cap`
            # off is what keeps a `self` slot racing the learner as an equal: what is being watched
            # here is the policy against itself, and a silently slowed opponent reads as a bug.
            selfplay_front_cap=False, opp_speed_range=(1.0, 1.0),
            **obs_kw,
            compile_tracker=compile_enabled,
            # a switch moves every car itself; re-drawing tracks on reset would scatter them
            resample_track_on_reset=False,
            # Under "soft" a touch is resolved and the car carries on -- the duct gives, a crate is
            # shoved, the IMU and the suspension feel it -- instead of the session resetting it.
            collision_mode=str(getattr(cfg, "collision_mode", "terminate") or "terminate"),
            # What this checkpoint's curvature knots mean, from the run that trained it: under
            # "feasible" a knot is a share of the arc the tyres hold at the plan's speed, and driving
            # such a policy under the fixed +-1.6 1/m of "absolute" multiplies every plan it emits
            # by five at racing speed.
            plan_kappa_mode=str(exp_meta.get("plan_kappa_mode", "absolute")),
            plan_kappa_a_lat=float(exp_meta.get("plan_kappa_a_lat", 8.0)),
            # ... and what its speed dimensions mean and who turns them into the VESC command
            # (learn.common.plan_output_of): a profile-mode policy read as "linear" would have its
            # grip belief taken for a speed.
            **({k: v for k, v in _plan_out.items()} if mode == "plan" else {}),
            **({"plan_speed_scale": float(getattr(cfg, "plan_speed_scale", 1.0) or 1.0)} if mode == "plan" else {}),
            # the speed limit for a car ahead (opponent_speed_limit.py): the env holds the commands, `_step_once`
            # feeds it the policy's own nearest-car output
            **({"opponent_speed_limit": True} if mode == "plan" and bool(getattr(cfg, "opponent_speed_limit", False))
               else {}),
            # the speed limit for an obstacle on the plan's path (obstacle_speed_limit.py): the env holds the commands
            **({"obstacle_speed_limit": True} if mode == "plan" and bool(getattr(cfg, "obstacle_speed_limit", False))
               else {}),
            **proc_kw)
        if "action_history" in spec:
            # `watch.main` does not pass this through, so a checkpoint trained with a different
            # action history fails there with a shape error deep in the actor. Taking it from the
            # checkpoint's own spec is what makes the compatibility check below meaningful.
            env_cfg.action_history = int(spec["action_history"])
        # The scalar normalizers, which change no shape and so are invisible to a dimension check.
        # Reproduce the ones an EnvConfig / Config can carry; anything left over is caught below.
        if "v_max" in spec:
            env_cfg.v_max_policy = float(spec["v_max"])
        if "gyro_scale" in spec:
            env_cfg.imu_gyro_scale = float(spec["gyro_scale"])
        if "accel_scale" in spec:
            env_cfg.imu_accel_scale = float(spec["accel_scale"])
        if float(spec.get("att_scale", ATT_SCALE_FIXED)) != ATT_SCALE_FIXED:
            raise StartConfigError(
                f"{os.path.basename(ckpt_path)}: roll/pitch 정규화가 {float(spec['att_scale']):g} 로 "
                f"학습됐는데 시뮬레이터는 {ATT_SCALE_FIXED:g} 로 고정돼 있습니다 "
                f"(gym_env._obs). 이 체크포인트는 이 뷰어로 관측을 재현할 수 없습니다.")
        if skind:
            for _k, _v in state_policy.env_overrides(state_ck, skind).items():
                setattr(env_cfg, _k, _v)
            # the v2 limits read a v2 network's nearest-car head, which these checkpoints do not have
            env_cfg.opponent_speed_limit = False; env_cfg.obstacle_speed_limit = False
        sim_cfg = viewer_config(compile_enabled, randomize=cfg.randomize)
        if skind:
            sim_cfg.lidar.n_beams = int(state_policy.contract(state_ck, skind)["beams"])
            # the training world's draw (`state_rl.build_env`): friction is NOT drawn there (mu x1.0, front x0.92); the rest of the
            # randomisation (motor / servo lag, speed calibration, sensors) is. 11-16: the console drew mu 0.7-1.1 on top and a
            # plan at 95 % of the nominal tyre limit slid on a low draw -- "학습과 동일" it was not. F1SIM_CONSOLE_MU_RANDOM=1 = the old draw
            if os.environ.get("F1SIM_CONSOLE_MU_RANDOM") != "1":
                sim_cfg.rand.ranges["vehicle.mu"] = (1.0, 1.0)
                sim_cfg.rand.ranges["vehicle.mu_f_scale"] = (0.92, 0.92)
        if "range_max" in spec:
            sim_cfg.lidar.range_max = float(spec["range_max"])
        try:
            # With the training generator the session's seed seeds the draw: 다시 뽑기 is a new
            # sequence of layouts. Without it nothing here draws a layout, and the seed stays 0.
            env = common.make_env([track], n_cars, device, env_cfg, cfg=sim_cfg,
                                  seed=int(cfg.seed) if proc_kw else 0,
                                  rls=rls if need_rl else None, teacher_limits=TRAIN_LIMITS)
        except (ValueError, RuntimeError) as exc:
            if "does not fit this env" in str(exc):
                # 11-03: a policy opponent (the condition bar's 정책: ...) reads the same observation as the ego car;
                # say so in Korean rather than in the pool's English
                raise StartConfigError(
                    "상대 정책이 고른 정책(내 차)과 관측 형식이 달라 같은 경주에 넣을 수 없습니다 — 같은 계열의 정책"
                    f"(예: 둘 다 v2)을 상대로 고르거나 다른 종류의 상대차를 고르세요. (자세히: {exc})") from exc
            if proc_kw and isinstance(exc, ValueError):
                raise StartConfigError(f"학습과 같은 장애물: {exc}") from exc
            # A slot's checkpoint is loaded here (`learn.opponent_pool`), which is where an oracle
            # checkpoint, a mismatched observation and a wrong controller arm are all refused. Those
            # are configuration mistakes, not crashes: the console shows them on the settings panel.
            if slots is None:
                raise
            raise StartConfigError(f"상대차 표: {exc}") from exc
        env.sim.tid.fill_(0)                       # every car on the map that was asked for
        # The console's layout (`prop_layout.LayoutHold`): a seed's draw or a hand-made layout, written now and put
        # back at every reset -- before the reset below, so the spawn is tested against the crates it will meet.
        hold, prop_cat = None, None
        if hold_layout and env.procedural is not None:
            from . import prop_layout as PL
            prop_cat = PL.catalogue(env.procedural)
            hold = PL.LayoutHold(env.procedural, PL.run_slots(env.procedural, run_max_props), env.sim.tid[:1])
            try:
                if custom is not None:
                    hold.set_pieces(PL.LF.from_portable(custom, prop_cat))
                else:
                    hold.set_seed(int(layout_seed))
            except ValueError as exc:
                raise StartConfigError(f"장애물 배치: {exc}") from exc
            hold.install()
        ego_note = ""
        if ego_kind != "policy":
            # Another driver for the ego car: the checkpoint keeps the observation contract, and this
            # driver's (steer, speed) replaces its command (`set_ego_driver`). What is drawn for it is
            # its own method's picture (`driver_viz`), not the policy's plan.
            ego_rls, ego_lim = rls, dict(TRAIN_LIMITS)
            lim = getattr(cfg, "ego_limits", None)
            ego_opts = dict(getattr(cfg, "ego_options", None) or {})
            ego_w = str(getattr(cfg, "ego_weights", "") or "")
            stack_params, tuned = None, None
            if bool(getattr(cfg, "ego_tuned", True)):
                # The setting the comparison reports for this method on this map, racing or alone
                # (`learn.baseline_settings`): the console shows the tuned baseline, not its defaults.
                from ..learn import baseline_settings
                tuned = baseline_settings.lookup(track.name, ego_kind, solo=int(cfg.cars_per_race) <= 1)
                if tuned:
                    if ego_kind in common.EGO_PLANNER_KINDS:
                        stack_params = tuned.get("stack_params")
                        lim = tuned.get("limits") or lim
                    else:
                        ego_opts = dict(tuned.get("options") or {})
                        ego_w = str(tuned.get("weights") or ego_w)
            if ego_kind in ("tinylidarnet", "end2race") and not ego_w:
                raise StartConfigError(f"내 차 '{ego_kind}': 가중치 파일을 고르세요 (이 맵에는 튜닝된 설정이 없습니다).")
            try:
                if ego_kind in common.EGO_PLANNER_KINDS and lim:
                    ego_lim = common.teacher_limits(*[float(x) for x in lim])
                    ego_rls = [Raceline.build_cached(track, objective="min_time", **ego_lim)]
                _sc = float(getattr(cfg, "plan_speed_scale", 1.0) or 1.0)
                if ego_kind in common.EGO_PLANNER_KINDS and _sc != 1.0:
                    stack_params = dict(stack_params or {}, speed_scale=_sc)      # the same knob as our policy's
                if ego_kind == "aurorus" and _sc != 1.0:
                    from ..learn.aurorus_opponent import SOLO_SCALE
                    ego_opts = dict(ego_opts, scale=float(ego_opts.get("scale", SOLO_SCALE)) * _sc)
                drv = common.build_ego_driver(env, ego_kind, ego_w, ego_opts, rls=ego_rls, limits=ego_lim,
                                              stack_params=stack_params)
            except Exception as exc:
                raise StartConfigError(f"내 차 주행기 '{ego_kind}': {exc}") from exc
            env.set_ego_driver(drv)
            ego_note = ego_description(ego_kind, ego_w, ego_opts if not tuned else None,
                                       ego_lim if ego_kind in common.EGO_PLANNER_KINDS else None)
            if tuned:
                ego_note += f" · 맵별 튜닝 설정 ({tuned.get('source', '')})"
            elif bool(getattr(cfg, "ego_tuned", True)):
                ego_note += " · 이 맵에는 튜닝된 설정이 없어 공개 기본값"
        # Does any car still drive on the policy's action? A learner row that no external driver
        # overrides. When none does, the policy is not run at all (`_step_once`): its output would be
        # discarded every step. The user: "내 정책 말고 다른 방법들 선택할 때 우리정책 planner 추론은
        # 도대체 왜하는데?" -- the same waste the ROS /drive mode already skips.
        policy_idle = not bool((env.learner & ~env.external_driven).any())
        if ego_kind != "policy":
            self.say(P.MSG_LOG, gen=gen, text=(
                f"내 차: {ego_note} — " + ("우리 정책은 돌리지 않습니다 (고른 런은 센서·관측 구성에만 씁니다)"
                                          if policy_idle else "우리 정책은 다른 차만 몹니다")))
        driver_viz = DriverViz(env) if bool(env.external_drivers) else None
        mu_pin = None
        if str(getattr(cfg, "mu_mode", "random")) == "fixed":
            mu_pin = MuPin(env, float(getattr(cfg, "mu", 1.0489))).install()   # before the first reset

        env_spec = common.obs_spec(env)
        if skind:
            env._track_names = [track.name]
            env._rls = rls                         # `state_rl._line_speed`: the line this session built
            from ..learn import state_rl as _srl
            _srl.apply_plan_spec(env, state_ck.get("args") or {})      # a trajectory checkpoint's plan length
        problems = [] if skind else (obs_spec_problems(model.meta, env_spec, extra.get("skipped") or [], env.act_dim)
                                     + normalizer_problems(spec, env_spec))
        if problems:
            raise StartConfigError(
                f"{os.path.basename(ckpt_path)} 의 관측 구성이 이 세션과 다릅니다 — "
                + "; ".join(problems)
                + ". 이대로 돌리면 파일에 없는 가중치가 초기값으로 남은 채 주행하게 되므로 "
                  "화면의 주행을 그 체크포인트의 정책으로 볼 수 없습니다. 다른 런을 고르세요.")

        if getattr(env, "procedural", None) is not None and env.procedural.line_share > 0:
            # the line pieces stand on the racing line: its offset at every centerline point of this track
            if rls:
                from ..learn import state_rl as _srl
                env._track_names = [track.name]
                env._rls = rls
                tr_ = env.sim.track
                tid_ = torch.arange(int(tr_.cl_s.shape[0]), device=tr_.cl_s.device)[:, None].expand_as(tr_.cl_s)
                env.procedural.set_line(_srl._line_planner(env).rl_offset(tr_.cl_s, tid_))
            else:
                env.procedural.line_share = 0.0
                self.say(P.MSG_LOG, gen=gen, text="레이싱 라인이 캐시에 없어 학습 장애물에 라인 위 상자를 넣지 않습니다 "
                                                  "(벽 쪽 패턴만 나옵니다).")
        obs, _info = env.reset()
        self._check_cancel(gen)

        # F1SIM_PLAN_MODE=ideal (11-08, a diagnosis tool): a plan checkpoint drives the training's way -- the car drives
        # the plan exactly, contacts the simulator's -- to tell a policy fault from a MAP-following one on the same layout.
        # Before the warmup: the compiled roll reads the flag when it is captured.
        if skind == "plan" and os.environ.get("F1SIM_PLAN_MODE", "map") == "ideal":
            if (state_ck or {}).get("format") == "plan_steps3":
                # a plan that knows the control delay: the training's execution through the same delay, lags and table
                from .. import plan_steps3 as _P3
                from .. import map_controller as _M
                _L = float(env.tracker.nominal["lf"]) + float(env.tracker.nominal["lr"])
                env.enable_ideal(lag=True, turn=_P3.Turning(env.tracker.map.lut, _M.GRIP_LEVELS.index(1.0), _L, device))
            else:
                env.enable_ideal()
        self.stage(gen, "warmup")
        env.sim.warmup()
        self._check_cancel(gen)

        # A `dial` checkpoint drives on a number somebody chooses: it is an input, not a reading.
        # Defaulted to the session's fixed friction when one is pinned (the honest setting for a
        # floor you have measured), else to the bottom of the training range, which is the safe end.
        dial = None if skind else dial_for(model, device, float(cfg.mu) if str(getattr(cfg, "mu_mode", "random")) == "fixed" else None)
        if dial is not None:
            self.say(P.MSG_LOG, gen=gen,
                     text=f"그립 다이얼 정책입니다 · 다이얼 μ={dial.mu:.3f} 로 시작합니다 "
                          f"(구성 > 그립 다이얼에서 주행 중에 바꿀 수 있습니다)")
        if bool(getattr(getattr(env, "ecfg", None), "opponent_speed_limit", False)):
            self.say(P.MSG_LOG, gen=gen, text="앞차 충돌 방지 감속 켜짐 · 정책의 '가장 가까운 차' 추정으로, 앞차에 맞춰 멈출 수 "
                                              "있는 속도로 속도 명령을 제한합니다")
        if bool(getattr(getattr(env, "ecfg", None), "obstacle_speed_limit", False)):
            self.say(P.MSG_LOG, gen=gen, text="장애물 충돌 방지 감속 켜짐 · 계획 경로 위에 스캔의 작고 떨어진 덩어리가 있으면 그 앞에서 "
                                              "멈출 수 있는 속도로 속도 명령을 제한합니다 (지도 없음)")
        session = {
            "mu_pin": mu_pin,
            "env": env, "model": model, "extra": extra, "device": device,
            # after the dial: the saliency forward needs the same `c` the driving forward gets
            "intro": None if skind else Introspector(model, dial=dial),       # a state session's is set below
            "state_kind": skind,
            "mode": mode, "ckpt_path": ckpt_path, "mtime": os.path.getmtime(ckpt_path),
            "autoselect": autoselect,
            "obs": obs, "speed_cap": speed_cap, "compile": compile_enabled,
            "dial": dial,
            "act_fn": (state_policy.StatePolicyRunner(env, state_ck, skind, device) if skind
                       else actor_runner(model, device, compile_enabled, dial=dial)),
            "opp_limit_steps": 0, "opp_limit_held": 0,
            "info_line": (f"내 차: {ego_note} · 우리 정책 꺼짐" if policy_idle and ego_note else
                          (f"내 차: {ego_note} · " if ego_note else "")
                          + (state_policy.describe(state_ck, skind, ckpt_path) if skind else describe_checkpoint_line(extra, ckpt_path))),
            "ego_kind": ego_kind,
            "policy_idle": policy_idle,
            "viz": driver_viz,
            "viz_failed": False,
            "track": track, "cfg": cfg, "focus": 0, "k": 0,
            "scenario": session_scenario, "map_legacy": map_legacy,
            "gg": deque(maxlen=90),
            "last_reload": time.time(),
            "raceline": rls[0] if rls else None,
            "procedural_src": proc_src,
            "layout_hold": hold, "prop_catalogue": prop_cat,
        }
        if skind == "plan":
            self._attach_decoder(session, state_ck, ckpt_path, gen)
        if skind:
            session["act_fn"].session = session        # a student reads the session's observation dict
            session["intro"] = session["act_fn"].intro = state_policy.StateIntro(session["act_fn"])
            if session["viz"] is None and mode != "plan":
                # what this driver reads, drawn the way the console draws any driver (`state_policy.StateViz`); a
                # trajectory checkpoint's own plan is drawn instead, as for every plan policy
                session["viz"] = state_policy.StateViz(session["act_fn"])
        if compile_enabled:
            for i in range(8):
                self.stage(gen, "compile", f"{i + 1}/8")
                self._step_once(session)
        self._check_cancel(gen)

        self.stage(gen, "geometry", session_scenario)
        session["geometry"] = self.build_geometry(track, session["raceline"])
        if env.procedural is not None:
            # The layout changes at every 리셋 and a shoved crate moves, so these are not placed:
            # one mesh per catalogue shape, in its own frame, drawn per frame at the poses the
            # frame carries (`props_dyn`). Built here for the same reason the placed ones are.
            session["geometry"]["dyn_props"] = self.build_dyn_props(env.procedural)
            session["geometry"]["dyn_prop_slots"] = int(env.procedural.C)
        # Last, so that nothing which can raise runs between installing the fast path's hooks and
        # handing the session over. A session abandoned after `install()` would keep the env alive
        # through the `sim -> _roll -> fastpath -> sim` cycle.
        if not compile_enabled:
            self._prepare_fastpath(session, gen)
        if arm != "legacy" and policy_idle:
            # The controller shapes how the policy's plan is tracked; nothing tracks one here.
            self.say(P.MSG_LOG, gen=gen, text=f"plan 제어기 {arm} 은(는) 설치하지 않습니다: 정책이 모는 차가 없습니다")
        elif arm != "legacy":
            # After the graphs: `install` hooks `tracker._solver`, and the fast path's captured MPC
            # arguments let the grip solver capture its own graph instead of running eager.
            from ..learn.grip_runtime import ControllerRuntime
            self.say(P.MSG_LOG, gen=gen, text=f"plan 제어기 설치: {arm}"
                     + (f" | 추정기 {os.path.basename(estimator_path)}" if estimator_path else ""))
            self.stage(gen, "controller", "자동 제어 준비")
            rt = ControllerRuntime(env, arm, estimator_path or None, device=device,
                                   checkpoint_meta=embedded)
            try:
                rt.install(graph_rt=session.get("fastpath"), adopt=False)   # adopted on the sim thread
                validate_runtime_checkpoint(policy_checkpoint, rt)
                rt.begin(session["obs"])
            except BaseException:
                rt.release()
                raise
            session["controller"] = rt
            session["controller_arm"] = arm
            session["estimator_path"] = estimator_path
        if session.get("fastpath") is not None:
            # After the controller: the teacher's collision preview reads whether the tracker has
            # hooks installed, and a graph captured before them would bake in the other branch.
            self._prepare_teacher_graph(session, gen)
        ros2 = str(getattr(cfg, "ros2", "off") or "off")
        if ros2 != "off":
            # After everything that can refuse the session: a node that came up for a session
            # which then failed would leave topics on the graph with nobody behind them.
            self.stage(gen, "ros2", ros2)
            from .ros_link import RosLink
            link = RosLink(env.sim, track, session["raceline"], mode=ros2, car=0)
            session["ros"] = link
            self.say(P.MSG_LOG, gen=gen,
                     text=f"ROS2 연동 ({ros2}): 노드 {link.node.get_name()}, 차량 0 의 센서를 발행"
                          + (f", {link.drive_topic} 로 제어" if ros2 == "drive" else ""))
        return session

    # ------------------------------------------------------------- graph capture
    def _prepare_fastpath(self, session: dict, gen: int) -> None:
        """Capture this session's CUDA graphs: one per IMU phase, plus the plan solver.

        Viewer only, and only with `torch.compile` off -- the two are alternatives, not layers.
        Eligibility is decided first, so an ineligible session says why and runs eager; a capture
        that is attempted and *fails* is fatal, because it leaves the CUDA generator in a state
        where `torch.randn(device="cuda")` raises while ordinary arithmetic still works.
        """
        from .graph_fastpath import NotCapturable, SimGraphFastPath, roll_eligible
        env = session["env"]
        sim = env.sim
        ok, why = roll_eligible(sim)
        if not ok:
            self.say(P.MSG_LOG, gen=gen, text=f"CUDA 그래프 없이 실행합니다: {why}")
            return
        if not self._hold_parked_ok:
            # `_build_hold` could not confirm the outgoing session had stopped stepping. Capture
            # while another thread draws from the default CUDA generator is the failure this whole
            # module has to avoid, and it is not worth risking for a speed-up.
            self.say(P.MSG_LOG, gen=gen,
                     text="이전 세션이 멈춘 것을 확인하지 못해 CUDA 그래프 캡처를 건너뜁니다.")
            return

        # The exact arguments the real step passes, recorded from real steps rather than
        # reconstructed -- `delay_s` is a tensor or a float depending on the jitter setting, and
        # guessing that wrong would capture against the wrong signature. These steps double as the
        # warm-up the compiled path does eight of.
        self.stage(gen, "graph", "인자 기록")
        tracker = getattr(env, "tracker", None)
        lidar = getattr(sim, "lidar", None)
        rec: dict = {}
        eager_roll = sim._roll
        prev_solver = getattr(tracker, "_solver", None) if tracker is not None else None

        def roll_spy(*a):
            rec["roll"] = a
            return eager_roll(*a)

        sim._roll = roll_spy
        # The two prop leaves, recorded from the same steps. They are plain methods on their class,
        # so the spy is an instance attribute that has to be *deleted* afterwards rather than
        # assigned back -- putting the bound method in the instance dict would leave a permanent
        # reference to the object it is bound to.
        eager_contact = sim._prop_contact
        eager_merge = getattr(lidar, "_merge_props", None)

        def contact_spy(*a, **kw):
            # Only the plain `sim.step` call is what the leaf graph is captured for; anything called
            # with keywords is another site and is passed through untouched, not recorded.
            if not kw:
                rec["contact"] = a
            return eager_contact(*a, **kw)

        def merge_spy(*a):
            rec["merge"] = a
            return eager_merge(*a)

        sim._prop_contact = contact_spy
        if eager_merge is not None:
            lidar._merge_props = merge_spy
        if tracker is not None:
            from .. import mpc as _mpc
            base = prev_solver or (_mpc.solve_fast if tracker.compile_solver else _mpc.solve)

            def solve_spy(*a):
                rec["mpc"] = a
                return base(*a)

            tracker._solver = solve_spy
        try:
            for _ in range(2):
                self._step_once(session)
        finally:
            sim._roll = eager_roll
            sim.__dict__.pop("_prop_contact", None)
            if eager_merge is not None:
                lidar.__dict__.pop("_merge_props", None)
            if tracker is not None:
                tracker._solver = prev_solver
        if "roll" not in rec:
            self.say(P.MSG_LOG, gen=gen,
                     text="물리 호출을 관측하지 못해 CUDA 그래프 캡처를 건너뜁니다.")
            return

        t0 = time.perf_counter()
        fp = SimGraphFastPath(sim, log=lambda t: self.stage(gen, "graph", t))
        try:
            self.stage(gen, "graph", "물리")
            fp.capture_roll(rec["roll"])
            if tracker is not None and "mpc" in rec:
                self.stage(gen, "graph", "plan 솔버")
                try:
                    fp.capture_mpc(tracker, rec["mpc"])
                except NotCapturable as exc:
                    # The physics graphs are the larger win; the solver staying eager is a partial
                    # result, not a failure.
                    self.say(P.MSG_LOG, gen=gen, text=f"plan 솔버는 eager 로 둡니다: {exc}")
            # The prop leaves. A map without props skips them by eligibility, not by omission, and
            # either one staying eager is a smaller win rather than a failed session.
            if "contact" in rec:
                self.stage(gen, "graph", "프롭 접촉")
                try:
                    fp.capture_prop_contact(rec["contact"])
                except NotCapturable as exc:
                    self.say(P.MSG_LOG, gen=gen, text=f"프롭 접촉은 eager 로 둡니다: {exc}")
            if lidar is not None and "merge" in rec:
                self.stage(gen, "graph", "프롭 LiDAR 병합")
                try:
                    fp.capture_merge_props(lidar, rec["merge"])
                except NotCapturable as exc:
                    self.say(P.MSG_LOG, gen=gen, text=f"프롭 LiDAR 병합은 eager 로 둡니다: {exc}")
            fp.install(tracker)
        except NotCapturable as exc:
            fp.release()
            self.say(P.MSG_LOG, gen=gen, text=f"CUDA 그래프 없이 실행합니다: {exc}")
            return
        except BaseException:
            fp.release()
            raise
        session["fastpath"] = fp
        session["fastpath_ms"] = round((time.perf_counter() - t0) * 1e3, 1)

    def _prepare_teacher_graph(self, session: dict, gen: int) -> None:
        """Capture the teacher-driven opponents' call as one CUDA graph (`TeacherGraph`).

        Same rules as `_prepare_fastpath`: control thread, during the build, eligibility first. Not
        eligible or not capturable leaves the teacher eager and says why; with three cars it is
        most of the step, so a silent eager teacher would read as "the viewer is slow again".
        """
        from .graph_fastpath import NotCapturable, TeacherGraph, teacher_eligible
        env = session["env"]
        if int(getattr(env, "M", 1)) <= 1:
            return
        ok, why = teacher_eligible(env)
        if not ok:
            self.say(P.MSG_LOG, gen=gen, text=f"상대차 teacher 는 eager 로 둡니다: {why}")
            return
        # The call's own arguments, from a real step -- the follow mask and cap are tensors or not
        # depending on the race, and guessing would capture against the wrong signature.
        rec: dict = {}                      # teacher object -> its call's arguments
        eager = env._teacher_normalized

        def spy(teacher, *a):
            rec[teacher] = a
            return eager(teacher, *a)

        env._teacher_normalized = spy
        try:
            self._step_once(session)
        finally:
            env.__dict__.pop("_teacher_normalized", None)
        if not rec:
            self.say(P.MSG_LOG, gen=gen, text="상대차 teacher 호출을 관측하지 못해 eager 로 둡니다.")
            return
        self.stage(gen, "graph", "상대차 teacher")
        t0 = time.perf_counter()
        try:
            tg = TeacherGraph(env, rec, log=lambda t: self.say(P.MSG_LOG, gen=gen, text=t))
        except NotCapturable as exc:
            self.say(P.MSG_LOG, gen=gen, text=f"상대차 teacher 는 eager 로 둡니다: {exc}")
            return
        tg.install()
        session["teacher_graph"] = tg
        session["teacher_graph_ms"] = round((time.perf_counter() - t0) * 1e3, 1)

    # ---------------------------------------------------------------- geometry
    def build_geometry(self, track, raceline=None) -> dict:
        """Static map meshes as plain arrays, ready for the console to upload.

        The body is `geometry.build_track_geometry` (torch-free, shared with the environment
        editor); this keeps the worker's error type for a prop that cannot be built.
        """
        try:
            return build_track_geometry(track, raceline)
        except PropBuildError as exc:
            raise StartConfigError(str(exc)) from exc

    def build_dyn_props(self, proc) -> list:
        """`geometry.shape_meshes` for the procedural catalogue, with the worker's error type."""
        try:
            return shape_meshes(proc.shapes)
        except PropBuildError as exc:
            raise StartConfigError(str(exc)) from exc

    def session_facts(self, session: dict, gen: int) -> dict:
        """What was actually built. The console shows this, never what the user asked for."""
        env = session["env"]
        cfg: P.SessionConfig = session["cfg"]
        total = int(env.sim.B)
        shown = min(total, int(cfg.max_render_cars))
        return {
            "gen": gen,
            "run": os.path.basename(os.path.dirname(session["ckpt_path"])) or session["ckpt_path"],
            "checkpoint": os.path.basename(session["ckpt_path"]),
            # present only when "latest" resolved to something other than the newest run, so the
            # header can say which run was opened and what it passed over
            "checkpoint_autoselect": session.get("autoselect"),
            # The catalogue key, because that is what the console's map list is keyed by and what
            # the user picked. `Track.name` is the loader's own name for the same thing
            # ("gen:competition:2" -> "competition_2"), so showing it would leave the header naming
            # a map that is not selected in the list.
            "map": str(cfg.map_name),
            # The scenario as actually built, in the short grammar, with the obstacle seed drawn:
            # `real/bb22-1@rev#line:4417`. This is what the facts strip shows. `map` above is what
            # was *asked for* and may still read `#line:*`; the two differ exactly when a random
            # seed was drawn, which is the moment a user most needs to be told the number.
            "scenario": str(session.get("scenario") or cfg.map_name),
            "scenario_display": tracks_display(session.get("scenario") or cfg.map_name),
            # Which 장애물 choice was actually built, and how many obstacles the map's author had
            # placed. `기본` and `없음` differ only by that number, and the id alone does not carry
            # it -- `scene/hall` is the map as authored whether that is three boxes or none.
            **_obstacle_facts(session.get("scenario") or cfg.map_name, session["track"]),
            **_procedural_facts(session),
            # The loader's own name for the same thing, kept because a manifest, a benchmark file
            # and a bug report are all written in that grammar.
            "map_legacy": str(session.get("map_legacy") or cfg.map_name),
            "map_track_name": str(session["track"].name),
            "races": int(cfg.races), "cars_per_race": int(cfg.cars_per_race),
            "total_cars": total, "max_render_cars": shown,
            "car_ids": list(range(shown)),
            "device": str(session["device"]),
            "compile": bool(session["compile"]),
            # What the actor callable actually is, not what was asked for: `actor_runner` returns
            # the eager forward unchanged when compiling is off or the device is not CUDA. This is
            # the *actor* only -- the physics is compiled separately and reported below, and one
            # must not be read as evidence for the other.
            "actor_compiled": bool(getattr(session.get("act_fn"), "compiled", False)),
            "controller": str(session.get("controller_arm") or "legacy"),
            # What the policy's curvature knots mean here, as the checkpoint recorded it.
            "plan_kappa_mode": str(getattr(session["env"].ecfg, "plan_kappa_mode", "absolute")),
            # Who the other cars are. `opponent_mix` is the short form the header line shows
            # ("2x raceline, 1x policy"); `opponent_slots` is the table itself, so a session can be
            # reproduced -- and pasted into `--opp-slots` -- from what was actually built.
            "opponent": str(env.ecfg.opponent),
            "opponent_mix": _opponent_mix(env),
            "opponent_slots": _slot_dicts(env),
            "opponent_slot_lines": _slot_lines(env),
            "estimator": os.path.basename(session.get("estimator_path") or ""),
            "physics_compile_requested": bool(env.sim.cfg.sim.compile),
            "physics_compile_mode": str(env.sim.cfg.sim.compile_mode),
            # The explicit CUDA-graph fast path, reported separately from `compile` because they are
            # alternatives: this is what runs when `compile` is off. `graph_phases` is how many IMU
            # phases were captured -- fewer than `imu_period` would be a bug, not a partial win --
            # and `graph_mpc` says whether the plan solver got one too.
            "graph_fastpath": session.get("fastpath") is not None,
            "graph_phases": len(getattr(session.get("fastpath"), "_by_phase", ()) or ()),
            "graph_mpc": getattr(session.get("fastpath"), "mpc", None) is not None,
            "graph_prop_contact": getattr(session.get("fastpath"), "_leaf_contact", None) is not None,
            "graph_merge_props": getattr(session.get("fastpath"), "_leaf_merge", None) is not None,
            "graph_capture_ms": session.get("fastpath_ms"),
            # Sampling, from the simulator's own configuration. Not inferred from the frame: roll
            # and pitch are present in a frame whether or not the IMU is sampling.
            "imu_enabled": bool(env.sim.cfg.imu.enabled),
            "imu_rate_hz": float(env.sim.cfg.imu.imu_rate),
            "speed_cap": float(session["speed_cap"]),
            "v_max_policy": float(env.ecfg.v_max_policy),
            "action_mode": session["mode"],
            # the observation contract this session's env emits: 2 for a `learn.model_v2` policy
            "obs_version": int(getattr(env, "obs_version", 1)),
            "info_line": session["info_line"],
            "ros2": session["ros"].facts() if session.get("ros") is not None else None,
            "randomize": bool(cfg.randomize),
            "mu_mode": str(getattr(cfg, "mu_mode", "random")),
            "dial": (None if session.get("dial") is None else round(float(session["dial"].mu), 4)),
            "mu": float(getattr(cfg, "mu", 1.0489)),
            "lidar": {"fov": float(env.cfg.lidar.fov), "range_max": float(env.range_max),
                      "n_beams": int(env.n_beams)},
            "vehicle": {"lr": float(env.cfg.vehicle.lr), "cog_z": COG_Z, "wheel_r": WHEEL_R},
            # CUDA bytes as this session came up, plus the boundaries crossed to get here. Repeated
            # map switching is the case that has to be shown to settle, and this is the series that
            # shows it.
            "cuda_mem": self.cuda_mem(),
            "cuda_mem_trace": list(self._mem_trace),
        }

    # ================================================================ stepping
    def _step_once(self, session) -> None:
        """One control step. No `.item()`, no host sync: everything the console needs is gathered
        once per *sent* frame in `_snapshot`."""
        import torch
        from ..learn.obs import flatten_obs
        env = session["env"]
        model = session["model"]
        rt = session.get("controller")
        link = session.get("ros")
        if link is not None and link.take_reset():
            # `/f1sim/reset` from the ROS side: the same reset as the console's button, on the
            # thread that owns the session. No ack: nothing on the console asked for it.
            session["obs"], _ = env.reset()
            if rt is not None:
                rt.begin(session["obs"])
            session["gg"].clear()
            self._sal_cache = None
            self.say(P.MSG_LOG, gen=self.gen, text="ROS2 /f1sim/reset: 전 차량을 리셋했습니다")
        # `/drive` driving the only car there is: nothing reads a policy action, so none is made.
        # The old comment kept the forward "so its observation history stays real", but the scan
        # stack and the action history belong to the env and are kept by `env.step` whatever drove
        # the car -- the forward was a network evaluation per control step whose output was
        # discarded, in the one mode whose whole point is that something else is driving. The user:
        # "ros 브릿징에서 센서 발행하고 /drive로 제어하는 그 모드에서는 정책 입출력이 딱히 필요가
        # 없는 상황인데 추론은 왜돌리는거야". With more cars than that the policy still drives them,
        # and runs.
        drive_only = link is not None and link.mode == "drive" and env.B == 1
        if drive_only or session.get("policy_idle"):
            # Nothing reads a policy action: every car is driven by something else (`/drive`, or a
            # baseline in the ego seat and no car on the policy -- `policy_idle`).
            act = torch.zeros(env.B, env.act_dim, device=env.device)
        else:
            if rt is not None:
                rt.pre_action(session["obs"])      # history, friction estimate, MPC limits: before the action
            scan, pro = flatten_obs(session["obs"])
            reading = getattr(env, "opponent_reading", None)
            actor_ = getattr(session["act_fn"], "actor", None)
            if reading is not None and actor_ is not None:
                actor_.keep_reading = True                 # set every step: a reloaded checkpoint brings a new actor
            with torch.no_grad():
                mu = session["act_fn"](scan, pro).clone()
                if reading is not None and getattr(actor_, "last_reading", None) is not None:
                    r_ = actor_.last_reading               # this step's nearest-car output -> the speed limit in env.step
                    if r_.shape[0] == reading.shape[0]:
                        reading.copy_(r_)
                    else:
                        reading[env.learner] = r_.to(reading.dtype)
                if session["cfg"].stochastic and model is not None:
                    act = (mu + model.actor.log_std.exp() * torch.randn_like(mu)).clamp(-1, 1)
                else:
                    act = mu
        if link is not None and link.mode == "drive":
            # Car `link.car` drives what `/drive` said; silence past the timeout is speed 0.
            steer, speed, _fresh = link.command()
            env.set_external_command(link.car, steer, speed)
        self._manual_step(session, env)
        session["obs"], _rew, _term, _trunc, _info = env.step(act)
        if bool(getattr(getattr(env, "ecfg", None), "opponent_speed_limit", False)):
            # how often the speed limit for a car ahead held the command, said every ~20 s of simulation
            session["opp_limit_steps"] = session.get("opp_limit_steps", 0) + int(env.learner.sum())
            session["opp_limit_held"] = session.get("opp_limit_held", 0) + int(env.opponent_limited.sum())
            if session["k"] % 800 == 799 and session["opp_limit_steps"]:
                self.say(P.MSG_LOG, gen=self.gen,
                         text=f"앞차 충돌 방지 감속: 최근 구간 주행 시간의 "
                              f"{100.0 * session['opp_limit_held'] / session['opp_limit_steps']:.1f} % 에서 속도 제한")
                session["opp_limit_steps"] = session["opp_limit_held"] = 0
        if bool(getattr(getattr(env, "ecfg", None), "obstacle_speed_limit", False)):
            # how often the obstacle limit held the command, said every ~20 s of simulation
            session["obs_limit_steps"] = session.get("obs_limit_steps", 0) + int(env.learner.sum())
            session["obs_limit_held"] = session.get("obs_limit_held", 0) + int(env.obstacle_limited.sum())
            if session["k"] % 800 == 799 and session["obs_limit_steps"]:
                self.say(P.MSG_LOG, gen=self.gen,
                         text=f"장애물 충돌 방지 감속: 최근 구간 주행 시간의 "
                              f"{100.0 * session['obs_limit_held'] / session['obs_limit_steps']:.1f} % 에서 속도 제한")
                session["obs_limit_steps"] = session["obs_limit_held"] = 0
        if rt is not None:
            rt.post_step(_term, _trunc)             # issued command + episode boundaries
        session["k"] += 1
        if link is not None:
            plan_ref = None
            if session["mode"] == "plan" and env.tracker is not None and env.tracker.last_ref is not None \
                    and link.mode != "drive":
                plan_ref = env.tracker.last_ref[link.car]
            try:
                link.publish(env.last_result, env, plan_ref)
            except Exception as exc:
                # A ROS-side failure must not stop the simulation on screen; say it once.
                if not session.get("ros_failed"):
                    session["ros_failed"] = True
                    self.say(P.MSG_LOG, gen=self.gen, text=f"ROS2 발행 실패(이후 반복 생략): {exc}")

    def _manual_step(self, session, env) -> None:
        """The console's keyboard driving (`CMD_MANUAL`): the car takes the keys' (steer, speed) in place of its driver's
        command, the way `/drive` does; silence for 0.5 s is speed 0; switched off, the car goes back to its driver."""
        man, held = self._manual, session.get("manual_car")
        if man is not None:
            car, steer, speed, t_ = man
            if not 0 <= car < env.B:
                return
            if time.monotonic() - t_ > 0.5:
                speed = 0.0
            if held is not None and held != car:
                self._manual_release(session, env)
            if session.get("manual_car") is None:
                session["manual_car"] = car
                session["manual_was_ext"] = int(car) in getattr(env, "_ext_ids", set())
            env.set_external_command(car, steer, speed)
        elif held is not None:
            self._manual_release(session, env)

    @staticmethod
    def _manual_release(session, env) -> None:
        car = session.pop("manual_car", None)
        if car is not None and not session.pop("manual_was_ext", False):
            env.ext_mask[car] = False
            env._ext_ids.discard(int(car))

    def _reload_if_changed(self, session) -> None:
        """Pick up a newer checkpoint of the same run without restarting the session.

        A newer file can have a different observation layout, so the same compatibility check the
        session was built with runs again; failing it keeps the model that is already loaded.
        """
        if session.get("policy_idle") or session.get("state_kind"):
            return                      # the checkpoint drives nothing (or is not the v1 / v2 format this reload reads)
        if time.time() - session["last_reload"] < 5.0:
            return
        session["last_reload"] = time.time()
        try:
            mt = os.path.getmtime(session["ckpt_path"])
        except OSError:
            return
        if mt == session["mtime"]:
            return
        try:
            import torch
            from ..learn import common
            from ..learn.model import load_checkpoint
            from ..learn.watch import Introspector, actor_runner, describe_checkpoint_line
            model, extra = load_checkpoint(session["ckpt_path"], session["device"],
                                           allow_controller=session.get("controller") is not None)
            from ..learn.grip_runtime import automatic_selection_refusal, validate_runtime_checkpoint
            reload_checkpoint = torch.load(session["ckpt_path"], map_location="cpu", weights_only=True)
            reload_record = validate_runtime_checkpoint(reload_checkpoint, session.get("controller") or "legacy")
            if session.get("autoselect"):
                refusal = automatic_selection_refusal(reload_record)
                if refusal is not None:
                    raise ValueError(refusal)
            if reload_record.get("arm") == "auto":
                from ..learn.policy_adaptation import require_exact_actor
                require_exact_actor(model, reload_checkpoint)
            model.eval()
            env_spec = common.obs_spec(session["env"])
            # The environment is already built, so a newer checkpoint with different normalizers
            # cannot be accommodated without a rebuild -- and a rebuild is the console's decision,
            # not a thing to do underneath a running session.
            problems = (obs_spec_problems(model.meta, env_spec, extra.get("skipped") or [],
                                          session["env"].act_dim)
                        + normalizer_problems(extra.get("spec") or {}, env_spec))
            if problems:
                self.say(P.MSG_LOG, gen=self.gen,
                         text=("새 체크포인트의 관측 구성이 이 세션과 달라 반영하지 않았습니다 ("
                               + "; ".join(problems) + "). 이전 체크포인트로 계속합니다."))
                session["mtime"] = mt          # do not re-read the same incompatible file
                return
            session.update(model=model, extra=extra, mtime=mt,
                           intro=Introspector(model, dial=session.get("dial")),
                           info_line=describe_checkpoint_line(extra, session["ckpt_path"]),
                           act_fn=actor_runner(model, session["device"], session["compile"],
                                               dial=session.get("dial")))
            self._sal_cache = None
            self.say(P.MSG_LOG, gen=self.gen, text=f"체크포인트 갱신을 반영했습니다: {session['info_line']}")
        except Exception as exc:
            self.say(P.MSG_LOG, gen=self.gen, text=f"체크포인트 재로드 실패(이전 것을 계속 씁니다): {exc}")

    def _snapshot(self, session) -> dict:
        """One device->host gather for everything the console needs to draw a frame.

        Deliberately one transfer. Reading scalars one at a time with `.item()` drains the whole
        device queue each time, which next to a training job is the difference between 20 ms and
        125 ms a step -- and that cost is a wait, not work.

        Everything returned owns its memory (`_copy`), so a frame sitting in the outbound slot is a
        snapshot of the moment it was taken and not a window onto the simulator's live tensors.
        """
        import torch
        env = session["env"]
        sim = env.sim
        cfg: P.SessionConfig = session["cfg"]
        r = env.last_result
        n = int(min(sim.B, int(cfg.max_render_cars)))
        sel = torch.arange(n, device=sim.device)
        focus = int(session["focus"])
        focus = focus if 0 <= focus < n else 0        # the focus car is always one that is drawn

        Pk = ("mount_x", "mount_y", "mount_z", "mount_yaw", "mount_roll", "mount_pitch")
        # `r.state` gained an eighth column (omega_r) on 2026-09-13. The console's frame layout
        # below indexes this pack by position, so take the seven the console draws with and leave
        # the layout where it was; nothing in the console reads the rear-axle speed.
        # 11-02: column 18, the time on the current lap -- steps since the car last crossed the line (the env's own
        # lap clock). The console's lap times are `t - lap_t` at the frame after a crossing, exact to a control step
        # whatever the frame rate (timed from frames alone they were off by up to a frame interval: 6.30 s for 6.50)
        lap_t = ((env.ep_step[sel] - env.lap_start_step[sel]).float() * float(sim.control_dt)
                 if hasattr(env, "lap_start_step") and hasattr(env, "ep_step") else torch.zeros_like(r.s[sel]))
        pack = torch.cat([r.state[sel, :7], r.attitude[sel], r.lap[sel, None].float(),
                          r.collision[sel, None].float(), r.s[sel, None], r.wall_dist[sel, None],
                          sim.car_rear[sel], sim.car_dims[sel, 0:1], lap_t[:, None].to(r.s.dtype)], 1)
        nb = int(r.scan.shape[1])
        # columns 3 and 6 as a strided view (11-30): a Python list index is a host->device copy, which waited for the GPU
        # once per frame
        dash = torch.cat([sim.state[focus, 3:7:3], env.last_cmd[focus],
                          env.speed_cap[focus:focus + 1], sim.ay[focus:focus + 1],
                          sim.ax[focus:focus + 1], sim.P["mu"][focus:focus + 1] * 9.81])
        # (11-17) where the scan's sweep began: the pose and roll/pitch at the start of the step (`Simulator.pose_prev` /
        # `att_prev`, what `Lidar.scan` spreads the beams over) -- the console draws each beam from where it was emitted
        sweep0 = torch.cat([sim.pose_prev[focus], sim.att_prev[focus]]).to(pack.dtype)
        pieces = [pack.reshape(-1), r.scan[focus], r.scan_type[focus].float(),
                  torch.stack([sim.P[k][focus] for k in Pk]), sweep0, dash]

        # The IMU produces a whole number of samples per control step only by coincidence: the
        # sampler is driven by imu_rate against the substep clock, so K varies step to step and is
        # 0 on a step that straddles no sample instant. Read the width now, average the samples
        # that exist, and send nothing at all when there are none -- never index a fixed K.
        k_imu = int(r.imu.shape[1]) if getattr(r, "imu", None) is not None else 0
        if k_imu > 0:
            pieces.append(r.imu[focus].mean(0))

        plan = pose = plan_pred = None
        viz = session.get("viz")
        ext_focus = viz is not None and viz.driver(focus) is not None
        viz_t = []
        if ext_focus and self._overlay.get("plan", True) and not session.get("viz_failed"):
            # A car an external driver steers: the tracker's plan for it is nobody's path. Its own
            # method's picture instead (`driver_viz`), in the same single copy.
            try:
                viz_t = viz.tensors(focus)
            except Exception as exc:
                self._viz_failure(session, exc)
                viz_t = []
            pieces += viz_t
        elif not ext_focus and session["mode"] == "plan" and self._overlay.get("plan", True) \
                and env.tracker is not None and env.tracker.last_ref is not None:
            plan = env.tracker.last_ref[focus]
            pose = sim.state[focus, :3]
            pieces += [plan.reshape(-1), pose]
            if env.tracker.last_pred is not None:
                plan_pred = env.tracker.last_pred[focus]
                pieces.append(plan_pred.reshape(-1))
        # (11-24) a policy that predicts the other car (`Actor2.pred_opp`): its predicted next second, in the same single copy
        opp_pred = None
        _runner = session.get("act_fn")
        if session["mode"] == "plan" and self._overlay.get("plan", True) and getattr(_runner, "pred_w", None) is not None:
            _k = _runner.pred_row(focus)
            if _k >= 0:
                opp_pred = _runner.pred_w[_k]
                pieces.append(opp_pred.reshape(-1).to(pack.dtype))
        # (11-26) the state decoder's answer for the focus car (`_decoder_overlay`), in the same single copy
        dec_t = None if ext_focus else self._decoder_overlay(session, focus)
        if dec_t is not None:
            pieces += [t_.reshape(-1).to(pack.dtype) for t_ in dec_t]
        proc = env.procedural
        if proc is not None:
            # The layout the focus car is driving through -- its race's set: the cars of a race share
            # one (`SimParams.props_per_race`), and every row holds that race's copy. One row per slot,
            # [shape id, x, y, yaw]; a dead slot's shape id is -1. Every frame rather than once per
            # layout, because a shoved crate moves.
            pieces.append(torch.cat([proc.p_sid[focus].float()[:, None], proc.p_poses[focus]], 1).reshape(-1))
        # Each drawn car's contacts (`Simulator.contact_frame`): this step's hardest, the one held for the eye,
        # the episode's onsets per kind. In the same single copy as everything else.
        cframe = sim.contact_frame(sel) if hasattr(sim, "contact_frame") else None
        if cframe is not None:
            pieces.append(cframe.reshape(-1))
        estimate = getattr(session.get("controller"), "last_estimate", None)
        estimate_keys = ("used_mu", "q10", "q50", "q90", "warm", "finite")
        if estimate:
            estimate_keys += tuple(key for key in ("confidence", "has_evidence", "informative", "fault")
                                   if key in estimate)
            pieces.append(torch.stack([estimate[key].reshape(-1)[focus].float()
                                       for key in estimate_keys]))
        flat = torch.cat(pieces).cpu().numpy()

        i = 0
        take = int(np.prod(pack.shape))
        p = flat[i:i + take].reshape(pack.shape); i += take
        scan = flat[i:i + nb]; i += nb
        styp = flat[i:i + nb]; i += nb
        pv = flat[i:i + len(Pk)]; i += len(Pk)
        sw0 = flat[i:i + 5]; i += 5
        dash_v = flat[i:i + 8]; i += 8
        imu_mean = None
        if k_imu > 0:
            imu_mean = _copy(flat[i:i + 6]); i += 6
        plan_w = plan_pred_w = None
        if plan is not None:
            k_, c_ = plan.shape
            ref = flat[i:i + k_ * c_].reshape(k_, c_); i += k_ * c_
            ps = flat[i:i + 3]; i += 3
            cs, sn = np.cos(ps[2]), np.sin(ps[2])
            plan_w = np.stack([ps[0] + ref[:, 0] * cs - ref[:, 1] * sn,
                               ps[1] + ref[:, 0] * sn + ref[:, 1] * cs, ref[:, 3]], 1).astype(np.float32)
            if plan_pred is not None:
                k2, c2 = plan_pred.shape
                rp = flat[i:i + k2 * c2].reshape(k2, c2); i += k2 * c2
                plan_pred_w = np.stack([ps[0] + rp[:, 0] * cs - rp[:, 1] * sn,
                                        ps[1] + rp[:, 0] * sn + rp[:, 1] * cs, rp[:, 3]], 1).astype(np.float32)
        drv_fr = None
        if viz_t:
            nv = int(sum(int(t.numel()) for t in viz_t))
            vflat = flat[i:i + nv]; i += nv
            try:
                plan_w, drv_fr = viz.decode(focus, vflat, pose=(p[focus, 0], p[focus, 1], p[focus, 2]),
                                            mount=(pv[0], pv[1], pv[3]), scan_m=scan, cmd=(dash_v[2], dash_v[3]))
            except Exception as exc:
                self._viz_failure(session, exc)
                plan_w = drv_fr = None
        if opp_pred is not None:
            nq = int(opp_pred.numel())
            q_ = flat[i:i + nq]; i += nq
            if float(q_[-1]) >= 0.5:
                # drawn while the prediction says the car is there: magenta, apart from the plan's speed colours
                pred_line = {"xy": _copy(q_[:-1]).reshape(-1, 2).astype(np.float32), "rgba": (1.0, 0.2, 0.85, 0.95), "w": 3.0}
                pred_pts = {"xy": _copy(q_[:-1]).reshape(-1, 2).astype(np.float32), "rgba": (1.0, 0.2, 0.85, 1.0), "px": 5.0}
                drv_fr = dict(drv_fr or {})
                drv_fr["lines"] = list(drv_fr.get("lines") or []) + [pred_line]
                drv_fr["points"] = list(drv_fr.get("points") or []) + [pred_pts]
        dec_num = None
        if dec_t is not None:
            vals = []
            for t_ in dec_t:
                nq = int(t_.numel()); vals.append(_copy(flat[i:i + nq])); i += nq
            try:
                dfr = self._decoder_frame(session, vals)
                drv_fr = dict(drv_fr or {})
                drv_fr["lines"] = list(drv_fr.get("lines") or []) + dfr["lines"]
                drv_fr.setdefault("title", "상태 디코더")
                dec_num = dfr["num"]
            except Exception as exc:                # a drawing aid never stops the simulation it draws
                self._overlay["decoder"] = False
                self.say(P.MSG_LOG, gen=self.gen, text=f"디코더 표시를 끕니다 (오류: {type(exc).__name__}: {exc})")
        props_dyn = None
        if proc is not None:
            blk = flat[i:i + 4 * int(proc.C)].reshape(-1, 4); i += 4 * int(proc.C)
            props_dyn = _copy(blk[blk[:, 0] >= 0]).astype(np.float32)
        contact = None
        if cframe is not None:
            k_ = int(cframe.shape[1])
            contact = contact_frame_dict(flat[i:i + n * k_].reshape(n, k_)); i += n * k_

        session["gg"].append((float(dash_v[5]), float(dash_v[6])))
        ids = np.arange(n, dtype=np.int32)
        fr = {
            "gen": self.gen, "seq": self.seq, "t": float(r.t), "n": n,
            "x": _copy(p[:, 0]), "y": _copy(p[:, 1]), "yaw": _copy(p[:, 2]), "vx": _copy(p[:, 3]),
            "steer": _copy(p[:, 6]), "roll": _copy(p[:, 7]), "pitch": _copy(p[:, 8]),
            "lap": _copy(p[:, 9]), "coll": _copy(p[:, 10]), "s": _copy(p[:, 11]),
            "wall": _copy(p[:, 12]), "rear": _copy(p[:, 13:17]), "len": _copy(p[:, 17]), "lap_t": _copy(p[:, 18]),
            "scan": _copy(scan).astype(np.float32), "scan_type": _copy(styp).astype(np.int32),
            "focus": focus, "focus_env": focus, "ids": ids,
            "P": {k: float(pv[j]) for j, k in enumerate(Pk)},
            "scan_from": tuple(float(v) for v in sw0),     # focus car's x, y, yaw, roll, pitch when the sweep began
            "control_dt": float(sim.control_dt),
            "sim_rate": float(self._sim_rate),
            # `actor_runner` swaps to eager on a RuntimeError and carries on. Carrying on is right;
            # letting the console keep calling it a compiled run is not.
            "actor_fell_back": bool(getattr(session.get("act_fn"), "fell_back_to_eager", False)),
            # The physics has its own guard (`Simulator._guarded`), which replaces the instance
            # attribute with the eager function for good. That substitution is what is checked
            # here -- the compiled path is a closure, the fallback is the bound method itself.
            "physics_fell_back": _physics_fell_back(session),
            "mu": float(dash_v[7]) / 9.81,
            # [v, v_cmd, v_cap, steer, steer_cmd, v_max, mu_g] -- the console unpacks this order and
            # takes `gg` from its own key (DashPanel's argument list interleaves them).
            "dash": [float(dash_v[0]), float(dash_v[3]), float(dash_v[4]), float(dash_v[1]),
                     float(dash_v[2]), float(env.ecfg.v_max_policy), float(dash_v[7])],
            "gg": list(session["gg"]),
            # The g-g trace is the simulator's body-frame acceleration, not the modelled
            # accelerometer: `sim.ax/ay` exist every step, where the IMU yields a varying number of
            # samples and sometimes none. `imu` below is the sensor, when it fired.
            "gg_source": "sim",
            "plan": plan_w, "plan_pred": plan_pred_w,
            "info_line": session["info_line"],
            "ckpt_age_s": max(0.0, time.time() - session["mtime"]),
        }
        if drv_fr is not None:
            fr["drv"] = drv_fr
        if dec_num is not None:
            # (11-26) the decoder's speed and yaw rate for the HUD, beside the focus car's true ones (`r`, from the pack)
            fr["dec"] = dec_num
            fr["r"] = float(p[focus, 5])
        if props_dyn is not None:
            fr["props_dyn"] = props_dyn
        if contact is not None:
            fr["contact"] = contact
        if imu_mean is not None:
            fr["imu"] = imu_mean.astype(np.float32)     # (6,) gyro xyz, accel xyz, mean of k_imu
            fr["imu_samples"] = k_imu
        if estimate:
            fr["grip_estimate"] = {key: float(value)
                                   for key, value in zip(estimate_keys, flat[-len(estimate_keys):])}
        if sim.other_idx is not None:
            rivals = set(sim.other_idx[focus].tolist())
            fr["opponent"] = np.array([int(e) in rivals for e in ids], bool)
        # Our policy's attention and activations describe our policy driving; a car something else
        # drives has neither.
        if self._overlay.get("saliency") and not ext_focus:
            sal, age = self._saliency(session)
            if sal is not None:
                fr["saliency"], fr["saliency_age"] = sal, age
        if self._overlay.get("internals") and (not ext_focus or session.get("state_kind")):
            hidden, stem = self._internals(session)
            if hidden is not None:
                fr["hidden"], fr["stem"] = hidden, stem
        self.seq += 1
        return fr

    def _attach_decoder(self, session, ck, ckpt_path, gen) -> None:
        """(11-26, the user: "그 정보들이 네트워크에 있는지 디버깅용 디코더 ... 사이트나 콘솔에서도") a plan checkpoint's state decoder,
        when one was trained for it (tools/lab_decoder_watch.sh puts `plan_uN_dec.npz` beside `plan_uN.pt`): the file beside
        the checkpoint (or beside what a `watch_<run>/state_latest.pt` link points at), else the run's `plan_u<update>_dec.npz`.
        Read-only: it decodes the policy's features and memory at each decision; drawn by default, 표시 > '디코더' turns it off."""
        runner = session.get("act_fn")
        if not hasattr(runner, "attach_decoder"):
            return
        from ..learn import common
        from ..learn.state_decoder import decoder_path_of
        cands = [decoder_path_of(os.path.realpath(ckpt_path)), decoder_path_of(ckpt_path)]
        upd = (ck or {}).get("update") if isinstance(ck, dict) else None
        if upd is not None:
            for d in (os.path.dirname(os.path.realpath(ckpt_path)), os.path.dirname(ckpt_path)):
                r = os.path.basename(d)
                r = r[len("watch_"):] if r.startswith("watch_") else r
                cands.append(os.path.join(common.RUNS_DIR, r, f"plan_u{int(upd)}_dec.npz"))
        for c in dict.fromkeys(cands):
            if not os.path.isfile(c):
                continue
            try:
                name = runner.attach_decoder(c, os.environ.get("F1SIM_DECODER_SET", "feat+mem"))
            except Exception as exc:
                self.say(P.MSG_LOG, gen=gen, text=f"상태 디코더를 못 씀 ({os.path.basename(c)}: {exc})")
                return
            session["decoder"] = c
            runner.dec_on = bool(self._overlay.get("decoder", True))
            self.say(P.MSG_LOG, gen=gen, text=f"상태 디코더 있음: {name} 시험 기록으로 학습 ({runner.dec_set}) · 표시 > 디코더로 끕니다")
            return

    def _decoder_overlay(self, session, focus: int):
        """the decoder's answer for the focus car, as tensors to ride in the frame's single copy (None: nothing to draw)"""
        import torch
        runner = session.get("act_fn")
        if not self._overlay.get("decoder", True) or getattr(runner, "dec_out", None) is None:
            return None
        k = runner.pred_row(focus)
        if k < 0:
            return None
        o = runner.dec_out
        return [torch.sigmoid(o["wall"][k].float()), torch.sigmoid(o["box"][k].float()), o["pose"][k].float(),
                o["ego"][k].float(), o["opp"][k].float(), runner.dec_pose[k].float()]

    #: (11-26) the decoder's colours in the 3D view, the console's own for each thing: our car's cyan ring, the rival's orange
    #: tint, the prop-contact yellow; the decoded walls a light grey (the 3D walls' tone, brighter)
    DEC_WALL, DEC_BOX, DEC_EGO, DEC_OPP = (0.86, 0.88, 0.93), (1.0, 0.83, 0.15), (0.35, 0.9, 1.0), (0.95, 0.62, 0.25)

    def _decoder_frame(self, session, vals) -> dict:
        """(11-26, the user: "ROI는 왜 걸어놓은 거야? 존나 거슬리게", "콘솔에서 같이 보여주게") the decoder's answer as lines in the
        3D view (and the 2D panel), all in the frame of the car at the decision, no grid frame or fill: the decoded walls and
        boxes as their dashed edges (`learn.dec_shapes`: where the probability crosses one half, as strong as the decoder is
        sure, fading out over the grid's last metre -- the site's /live draws the same dashes), where it puts our car and the
        other car as dashed outlines, the other car's 0.5 / 1.0 s as rings; drawn over the scene (a wall's face or a car's
        body would hide them). `num`: the decoded speed and yaw rate for the HUD."""
        from ..learn import dec_shapes as DS
        dec = session["act_fn"].dec
        wall, box, pr, eg, q, dp = vals
        pose = (float(dp[0]), float(dp[1]), float(dp[2]))
        key = (wall.tobytes(), box.tobytes(), pose)
        cache = session.get("_dec_draw")
        if cache is not None and cache[0] == key:               # the same decision as the last frame: the same lines
            return cache[1]
        grid = [float(v) for v in getattr(dec, "grid", (-3.0, 9.0, -6.0, 6.0, 0.25))]
        nx, ny = int(round((grid[1] - grid[0]) / grid[4])), int(round((grid[3] - grid[2]) / grid[4]))
        lines = []

        def dashed(segs, w, rgb, width):
            if not len(segs):
                return
            rgba = np.repeat(np.concatenate([np.tile(np.asarray(rgb, np.float32), (len(w), 1)), w[:, None]], 1), 2, 0)
            lines.append({"xy": segs.reshape(-1, 2), "rgba": rgba.astype(np.float32), "w": width, "segments": True, "over": True})
        dashed(*DS.dashed_edges(np.asarray(wall, np.float32).reshape(nx, ny), grid, pose), self.DEC_WALL, 2.0)
        dashed(*DS.dashed_edges(np.asarray(box, np.float32).reshape(nx, ny), grid, pose, on=0.09, off=0.06), self.DEC_BOX, 3.0)

        def outline(x, y, yaw, rgb, alpha):
            d, _ = DS.dashes(DS.outline(x, y, yaw), None, on=0.07, off=0.05)
            lines.append({"xy": d.reshape(-1, 2), "rgba": tuple(rgb) + (alpha,), "w": 2.5, "segments": True, "over": True})
        x0, x1, y0, y1 = dec.pose_ext
        if self._dec_same_map(session, dec):
            outline(x0 + float(pr[0]) * (x1 - x0), y0 + float(pr[1]) * (y1 - y0), math.atan2(float(pr[3]), float(pr[2])),
                    self.DEC_EGO, 1.0)
        p_opp = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(q[0])))))
        if getattr(dec, "has_opp", True) and p_opp > 0.5:
            S = float(getattr(dec, "opp_scale", 5.0))
            loc = DS.to_world(np.array([[q[1] * S, q[2] * S], [q[6] * S, q[7] * S], [q[8] * S, q[9] * S]], np.float64), pose)
            a = min(1.0, 0.4 + p_opp)
            outline(float(loc[0, 0]), float(loc[0, 1]), pose[2] + math.atan2(float(q[4]), float(q[3])), self.DEC_OPP, a)
            rings = [DS.ring(float(x), float(y), 0.12) for x, y in loc[1:]]
            segs = np.concatenate([np.stack([r_[:-1], r_[1:]], 1) for r_ in rings], 0)
            lines.append({"xy": segs.reshape(-1, 2), "rgba": self.DEC_OPP + (a,), "w": 2.5, "segments": True, "over": True})
        num = {"v": float(eg[0]) * float(dec.ego_scale[0]), "r": float(eg[2]) * float(dec.ego_scale[2])}
        out = {"lines": lines, "num": num}
        session["_dec_draw"] = (key, out)
        return out

    @staticmethod
    def _dec_same_map(session, dec) -> bool:
        """whether the focus car's track is the map the decoder was trained on (its pose is in that map's frame; on another
        map the decoded pose means nothing and is not drawn): the two maps' extents within 1.5 m of each other on every side
        (korea26scan's hose variants are the bag map grown 1 m on every side)"""
        env = session["env"]
        tr = env.sim.track
        try:
            k = int(env.sim.tid[int(session["focus"])])
        except Exception:
            k = 0
        memo = session.setdefault("_dec_map", {})
        if k not in memo:
            try:
                res = float(tr.t_res.reshape(-1)[k if tr.t_res.numel() > k else 0])
                org = tr.t_origin.reshape(-1, 2)[k if tr.t_origin.reshape(-1, 2).shape[0] > k else 0]
                ox, oy = float(org[0]), float(org[1])
                ex = (ox, ox + int(tr.t_W[k]) * res, oy, oy + int(tr.t_H[k]) * res)
                x0, x1, y0, y1 = (float(v) for v in dec.pose_ext)
                memo[k] = max(abs(a - b) for a, b in zip((x0, x1, y0, y1), ex)) <= 1.5
            except Exception:
                memo[k] = False
        return memo[k]

    def _viz_failure(self, session, exc) -> None:
        """A driver overlay that fails is switched off for the session and said once: a drawing aid
        must never stop the simulation it is drawing."""
        session["viz_failed"] = True
        self.say(P.MSG_LOG, gen=self.gen, text=f"주행기 시각화를 끕니다 (오류: {type(exc).__name__}: {exc})")

    def _saliency(self, session) -> Tuple[Optional[np.ndarray], Optional[float]]:
        """|d action / d beam| for the focus car, throttled.

        An autograd backward pass per frame is not free, so it runs at about 2 Hz and the frames in
        between reuse the last map -- and the console is told how old it is rather than being left
        to assume it is current.
        """
        from ..learn.obs import flatten_obs
        now = _now()
        if session.get("intro") is None or session.get("state_kind"):
            return None, None                   # a state teacher / grid student: its heat map is in the overlay
        if self._sal_cache is not None and now - self._sal_time < 0.5:
            return self._sal_cache, now - self._sal_time
        scan, pro = flatten_obs(session["obs"])
        f = int(session["focus"])
        try:
            sal, _mu = session["intro"].saliency(scan, pro, f if f < scan.shape[0] else 0)
        except Exception:
            if self._sal_cache is None:
                return None, None
            return self._sal_cache, now - self._sal_time
        self._sal_cache = _copy(sal).astype(np.float32)
        self._sal_time = now
        return self._sal_cache, 0.0

    def _internals(self, session) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if session.get("intro") is None:
            return None, None
        h = session["intro"].h
        if "hidden" not in h or "stem" not in h:
            return None, None
        return (_copy(h["hidden"][0].detach().float().cpu().numpy()),
                _copy(h["stem"][0].detach().float().cpu().numpy()))

    # ---------------------------------------------------------------- sim-thread commands
    def _enqueue(self, msg: dict) -> None:
        with self._pending_lock:
            self._pending.append(msg)

    def _take_pending(self, only_pause: bool = False) -> List[dict]:
        with self._pending_lock:
            if only_pause:
                out = [m for m in self._pending if m.get("kind") == P.CMD_PAUSE]
                if out:
                    kept = [m for m in self._pending if m.get("kind") != P.CMD_PAUSE]
                    self._pending.clear()
                    self._pending.extend(kept)
                return out
            out = list(self._pending)
            self._pending.clear()
        return out

    def _apply_on_sim_thread(self, session, msg: dict) -> bool:
        """Apply one queued command to the live session and ack it. Returns True if the pacing
        anchor should be reset (the simulation's relationship to wall time changed)."""
        kind = msg.get("kind")
        seq = msg.get("seq")
        reanchor = False
        if kind == P.CMD_PAUSE:
            self.paused = bool(msg.get("paused"))
            reanchor = True
            self.say(P.MSG_ACK, seq=seq, command="pause", gen=self.gen,
                     state={"paused": self.paused, "last_seq": self.seq - 1,
                            "t": float(session["env"].sim.t)})
        elif kind == P.CMD_SET_MU:
            mode = str(msg.get("mode", "fixed"))
            mu = float(msg.get("mu", 1.0489))
            pin = session.get("mu_pin")
            if mode == "fixed":
                if pin is None:
                    pin = MuPin(session["env"], mu).install()
                    session["mu_pin"] = pin
                pin.set(mu)                       # every car, now; and every reset from here on
            elif pin is not None:
                pin.release()                     # cars keep their value until their next reset
                session["mu_pin"] = None
            self.say(P.MSG_ACK, seq=seq, command="set_mu", gen=self.gen,
                     state={"mu_mode": mode, "mu": mu, "last_seq": self.seq - 1,
                            "t": float(session["env"].sim.t)})
        elif kind == P.CMD_SET_SPEED_SCALE:
            # the plan speed knob, live (11-16, the user: "콘솔에서도 속도배율좀 조절할 수 있게"): our policy's plans
            # (`EnvConfig.plan_speed_scale`, read every step) and a planner driving the ego car (`PlannerEgoDriver.speed_scale`)
            sc = min(1.5, max(0.3, float(msg.get("scale", 1.0))))
            env_ = session["env"]
            env_.ecfg.plan_speed_scale = sc
            for drv_ in (getattr(env_, "external_drivers", {}) or {}).values():
                if hasattr(drv_, "speed_scale"):
                    drv_.speed_scale = sc
            self.say(P.MSG_ACK, seq=seq, command="set_speed_scale", gen=self.gen,
                     state={"plan_speed_scale": sc, "last_seq": self.seq - 1, "t": float(env_.sim.t)})
        elif kind == P.CMD_SET_DIAL:
            dial = session.get("dial")
            if dial is None:
                self.say(P.MSG_LOG, gen=self.gen, text="이 체크포인트는 그립 다이얼을 받지 않습니다 (조건 입력 없음)")
            else:
                dial.set(float(msg.get("mu", dial.mu)))
            self.say(P.MSG_ACK, seq=seq, command="set_dial", gen=self.gen,
                     state={"dial": (None if dial is None else round(float(dial.mu), 4)),
                            "last_seq": self.seq - 1, "t": float(session["env"].sim.t)})
        elif kind == P.CMD_RESET:
            self._reset_episode(session)
            reanchor = True
            self.say(P.MSG_ACK, seq=seq, command="reset", gen=self.gen,
                     state={"last_seq": self.seq - 1, "t": float(session["env"].sim.t)})
        elif kind == P.CMD_SET_LAYOUT:
            state = self._set_layout(session, msg)
            if state.get("reset"):
                reanchor = True
            self.say(P.MSG_ACK, seq=seq, command="set_layout", gen=self.gen,
                     state=dict(state, last_seq=self.seq - 1, t=float(session["env"].sim.t)))
        elif kind == P.CMD_FOCUS:
            shown = min(int(session["env"].sim.B), int(session["cfg"].max_render_cars))
            session["focus"] = max(0, min(shown - 1, int(msg.get("env", 0))))
            session["gg"].clear()
            self._sal_cache = None
            self.say(P.MSG_ACK, seq=seq, command="focus", gen=self.gen,
                     state={"env": session["focus"]})
        elif kind == P.CMD_OVERLAY:
            self._overlay.update({k: bool(v) for k, v in (msg.get("overlay") or {}).items()})
            if not self._overlay.get("saliency"):
                self._sal_cache = None
            _rn = session.get("act_fn") if session else None
            if _rn is not None and hasattr(_rn, "dec_on"):            # off: the decoder is not run at all
                _rn.dec_on = bool(self._overlay.get("decoder", True))
            self.say(P.MSG_ACK, seq=seq, command="overlay", gen=self.gen, state=dict(self._overlay))
        return reanchor

    def _reset_episode(self, session) -> None:
        """What 리셋 does: a full env reset (the held layout goes back where it was put), the controller restarted."""
        session["obs"], _ = session["env"].reset()
        if session.get("controller") is not None:
            session["controller"].begin(session["obs"])
        session["gg"].clear()
        self._sal_cache = None

    def _set_layout(self, session, msg: dict) -> dict:
        """CMD_SET_LAYOUT on the sim thread: hold a new seed's draw or the pieces sent, then (by default) start the
        episode again on it. Returns the ack state -- the layout as held, or `error` and the layout unchanged."""
        from . import prop_layout as PL
        env = session["env"]
        proc = getattr(env, "procedural", None)
        if proc is None:
            return {"error": "이 세션에는 장애물 생성기가 없습니다 — 장애물이 있는 조건으로 다시 시작해야 합니다"}
        hold = session.get("layout_hold")
        if hold is None:
            # A session started without a held layout (a script's config): hold from now on, keeping its slots.
            hold = PL.LayoutHold(proc, int(proc.C), env.sim.tid[:1]).install()
            session["layout_hold"] = hold
        if session.get("prop_catalogue") is None:
            session["prop_catalogue"] = PL.catalogue(proc)
        try:
            if msg.get("pieces") is not None:
                hold.set_pieces(PL.LF.from_portable(msg["pieces"], session["prop_catalogue"]))
            else:
                hold.set_seed(int(msg.get("seed", 0)))
        except (ValueError, TypeError) as exc:
            return dict(hold.state(), error=str(exc))
        reset = bool(msg.get("reset", True))
        if reset:
            self._reset_episode(session)
        elif msg.get("pieces") is None:
            # a seed's draw is only held until the next redraw: without a reset, into the slots now (장애물 다시 놓기,
            # 11-09); a hand-made layout is written by `set_pieces` already
            PL.write(proc, hold.pieces)
        return dict(hold.state(), reset=reset)

    # ---------------------------------------------------------------- training courtesy flag
    def _heartbeat(self) -> None:
        """"A viewer is on screen, leave me a slice of the GPU" -- the existing contract training
        jobs already honour (`common.viewer_active`)."""
        from ..learn import common
        common.viewer_heartbeat()
        self._heartbeat_raised = True

    def _heartbeat_clear(self) -> None:
        """Lower the flag, but only if this worker is the one that raised it.

        The flag is a single global file, so a worker that clears it unconditionally can hand a
        training job back the GPU while a *different* viewer is still watching.
        """
        if not self._heartbeat_raised:
            return
        self._heartbeat_raised = False
        try:
            from ..learn import common
            common.viewer_gone()
        except Exception:
            pass

    # ---------------------------------------------------------------- the loop
    def _sim_loop(self, session, gen: int) -> None:
        """Real-time paced stepping. The only thread that touches this session."""
        t0 = _now()
        sim_t0 = session["env"].sim.t
        rate_t, rate_s = t0, sim_t0
        n = 0
        hb = 0.0
        try:
            import torch
            dev = session.get("device")
            if dev is not None and getattr(dev, "type", "") == "cuda":
                # A fresh thread starts on device 0 regardless of the process's current device, and
                # the graphs below were captured on the session's. Match it before adopting them.
                torch.cuda.set_device(dev.index if dev.index is not None else 0)
            fastpath = session.get("fastpath")
            if fastpath is not None:
                # The graphs were captured on the control thread inside `build_session`; this is the
                # thread that will replay them, and the only one. Transfer before the first step,
                # with the device synchronise that makes the handover real.
                fastpath.adopt()
            ctrl = session.get("controller")
            if ctrl is not None:
                ctrl.adopt()                       # the grip solver graph, same rule as above
            tgraph = session.get("teacher_graph")
            if tgraph is not None:
                tgraph.adopt()                     # the opponent teacher's graph, same rule
            while self.alive and self.gen == gen and self.running:
                # While a new session is being built, only `pause` is applied here: it is the one
                # command that touches no tensor. Everything else waits, because the control
                # thread is inside torch (see `_build_hold`).
                for msg in self._take_pending(only_pause=self._hold):
                    if self._apply_on_sim_thread(session, msg):
                        t0, sim_t0 = _now(), session["env"].sim.t
                if not (self.alive and self.gen == gen and self.running):
                    break
                if self.paused or self._hold:
                    # Nothing steps, so sim time cannot move -- which is what the pause ack claimed.
                    if self._hold:
                        self._hold_parked.set()
                    time.sleep(0.01)
                    t0, sim_t0 = _now(), session["env"].sim.t
                    continue
                self._hold_parked.clear()
                self._step_once(session)
                self._reload_if_changed(session)
                n += 1
                now = _now()
                # A fixed *wall-time* window, not a fixed step count. Averaging over N steps gives
                # every window the same weight regardless of how long it took, so a slow window
                # counts for as little as a fast one and the reported rate sits above the rate the
                # session is actually achieving. Measured on an RTX 4060 Ti with four cars: 0.34
                # reported against 0.26 observed over the same span. Time-weighting removes it.
                if now - rate_t >= RATE_WINDOW_S:
                    self._sim_rate = (session["env"].sim.t - rate_s) / (now - rate_t)
                    rate_t, rate_s = now, session["env"].sim.t
                if now - self._last_send >= self._min_send_dt:
                    self._last_send = now
                    self.emit_frame(self._snapshot(session), gen)
                if now - hb > 1.0:              # tell a training job a viewer is on screen
                    hb = now
                    self._heartbeat()
                lead = (session["env"].sim.t - sim_t0) - (_now() - t0)
                if lead > 0:
                    time.sleep(min(lead, 0.05))
                elif lead < -0.5:
                    t0, sim_t0 = _now(), session["env"].sim.t     # cannot keep up: re-anchor
        except Exception as exc:
            if self.gen != gen:
                return                       # this generation was already being replaced
            self.running = False
            if self.prepare_gen is not None:
                # A generation the console has already moved on from. Reporting it as a failure
                # would put an error card on screen for a session that is being replaced anyway.
                self.say(P.MSG_LOG, gen=gen,
                         text=f"교체 중이던 세션 #{gen} 이 중단됐습니다(무시): {exc}")
                return
            self.say(P.MSG_ERROR, gen=gen, where="시뮬레이션",
                     message=f"시뮬레이션이 중단됐습니다: {exc}",
                     detail=traceback.format_exc(), retryable=True)
            self.say(P.MSG_STATE, gen=gen, state=P.STATE_FAILED)

    # ================================================================ commands
    def handle(self, msg: dict, preparing: Optional[int] = None) -> None:
        """Dispatch one control message.

        `preparing` is the generation currently being built; in that mode the only thing that may
        start a new build is the queue, and a `start` implicitly cancels the build in flight
        because the console has already moved on.
        """
        kind = msg.get("kind")
        seq = msg.get("seq")

        if kind == P.CMD_HELLO:
            import torch
            from ..learn import common
            self.say(P.MSG_HELLO, seq=seq, pid=os.getpid(), monotonic=_now(),
                     torch=torch.__version__, cuda=bool(torch.cuda.is_available()),
                     device_name=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
                     runs_dir=common.RUNS_DIR, protocol=P.PROTOCOL_VERSION)

        elif kind == P.CMD_LIST_MAPS:
            try:
                self.say(P.MSG_MAPS, seq=seq, **self.map_catalog())
            except Exception as exc:
                self.say(P.MSG_MAPS, seq=seq, groups={},
                         error=f"맵 목록을 읽지 못했습니다: {type(exc).__name__}: {exc}")

        elif kind == P.CMD_DESCRIBE:
            run = msg.get("run", "latest")
            try:
                self.say(P.MSG_DESCRIBED, seq=seq, ok=True, run=run,
                         info=self.describe_checkpoint(run))
            except Exception as exc:
                self.say(P.MSG_DESCRIBED, seq=seq, ok=False, run=run, error=str(exc) or type(exc).__name__)

        elif kind == P.CMD_MANUAL:
            # no ack (50 a second); the sim thread reads the newest in `_manual_step`
            self._manual = ((int(msg.get("car", 0)), float(msg.get("steer", 0.0)), float(msg.get("speed", 0.0)),
                             time.monotonic()) if msg.get("on") else None)

        elif kind == P.CMD_CANCEL:
            gen = int(msg.get("gen", -1))
            self.cancel_gen = gen
            self.say(P.MSG_ACK, seq=seq, command="cancel", gen=gen,
                     state={"preparing": self.prepare_gen})

        elif kind in (P.CMD_PAUSE, P.CMD_RESET, P.CMD_FOCUS, P.CMD_OVERLAY, P.CMD_SET_MU, P.CMD_SET_DIAL,
                      P.CMD_SET_LAYOUT, P.CMD_SET_SPEED_SCALE):
            # These act on a live session. If one is running, its own thread applies them and acks
            # from there, so the ack means "done" rather than "heard".
            if self._sim_thread is not None and self._sim_thread.is_alive():
                self._enqueue(msg)
            else:
                self._ack_without_session(msg)

        elif kind == P.CMD_STOP:
            if preparing is not None:
                self.cancel_gen = preparing
            gen = self.gen
            self.teardown()
            self.say(P.MSG_ACK, seq=seq, command="stop", gen=gen, state={"state": P.STATE_IDLE})
            self.say(P.MSG_STOPPED, gen=gen)
            self.gen = -1

        elif kind == P.CMD_SHUTDOWN:
            self._shutdown_requested = True
            if preparing is not None:
                self.cancel_gen = preparing
                return                       # unwound by _check_cancel, finished by serve()
            raise WorkerExit()

        elif kind == P.CMD_START:
            if preparing is not None:
                self._queued_start = msg     # the outer loop runs it
                self.cancel_gen = preparing  # the console has moved on; stop building the old one
                return
            self.start(msg)

        else:
            self.say(P.MSG_LOG, gen=self.gen, text=f"알 수 없는 명령을 무시했습니다: {kind!r}")

    def _ack_without_session(self, msg: dict) -> None:
        """Ack a live command that arrived with nothing running.

        The state reported is what is actually true now -- not what the command asked for. A focus
        or overlay choice is remembered so the next session starts with it.
        """
        kind, seq = msg.get("kind"), msg.get("seq")
        if kind == P.CMD_PAUSE:
            self.paused = bool(msg.get("paused"))
            state = {"paused": self.paused, "last_seq": self.seq - 1, "session": False}
        elif kind == P.CMD_FOCUS:
            self._focus = max(0, int(msg.get("env", 0)))
            state = {"env": self._focus, "session": False}
        elif kind == P.CMD_OVERLAY:
            self._overlay.update({k: bool(v) for k, v in (msg.get("overlay") or {}).items()})
            state = dict(self._overlay, session=False)
        elif kind == P.CMD_SET_LAYOUT:
            state = {"session": False, "error": "주행 중인 세션이 없습니다"}
        else:                                     # reset
            state = {"session": False}
        self.say(P.MSG_ACK, seq=seq, command=str(kind), gen=self.gen, state=state)

    # ---------------------------------------------------------------- start / swap
    def start(self, msg: dict) -> None:
        """Build a new generation, then swap it in.

        Build-then-swap, not stop-then-build: the session already on screen keeps running while the
        next one is prepared, so cancelling costs nothing and a failed start leaves the user
        looking at the map they had rather than at an empty viewport.
        """
        try:
            gen = int(msg["gen"])
            cfg = P.SessionConfig.from_dict(msg.get("config") or {})
            validate_start_config(cfg)
        except Exception as exc:
            gen = int(msg.get("gen", -1))
            self.say(P.MSG_ERROR, gen=gen, where="설정", message=str(exc) or type(exc).__name__,
                     detail=traceback.format_exc(), retryable=True)
            return
        if gen <= self.gen:
            self.say(P.MSG_ERROR, gen=gen, where="설정",
                     message=f"세션 번호가 되돌아갔습니다 (받은 {gen}, 현재 {self.gen}). "
                             f"세션 번호는 콘솔이 발급하며 재사용되지 않아야 합니다.",
                     detail="", retryable=False)
            return

        # Imported here, not at module scope: the console process imports this module to find the
        # worker entry point, and `graph_fastpath` imports torch. By the time a build runs, torch is
        # loaded in this process anyway. It has to be in scope for the `except` clause below --
        # naming it there without importing it turned a capture failure into a bare NameError that
        # hid the real one.
        from .graph_fastpath import CaptureFailed
        self.prepare_gen = gen
        self.cancel_gen = None
        session = None
        self._build_hold(True)
        try:
            session = self._build_with_oom_retry(cfg, gen)
        except Cancelled:
            self.prepare_gen = None
            self._abandon_build()
            self.say(P.MSG_STOPPED, gen=gen, cancelled=True)
            return
        except CaptureFailed as exc:
            # Fatal to the process, not just to this build. A failed CUDA-graph capture leaves the
            # context in a state where `torch.randn(device="cuda")` raises while ordinary arithmetic
            # still works, so *any* later session in this process would run its physics and throw on
            # its sensor noise. Reporting an error and staying alive would hand the next retry that
            # context; the console spawns a fresh worker when it finds this one gone, so stopping
            # here is what makes the retry clean.
            self.prepare_gen = None
            # Order matters: stop first, tidy second. `_abandon_build` lifts the build hold, and a
            # hold that lifts while the loop is still alive lets the outgoing session take one more
            # step -- a step that draws sensor noise from the generator this capture just poisoned.
            self.alive = False          # `serve` breaks, tears down and says goodbye
            self.running = False
            try:
                self._abandon_build()
            except Exception:
                pass                    # the context is already suspect; exiting still has to work
            self.say(P.MSG_ERROR, gen=gen, where="CUDA 그래프",
                     message=f"CUDA 그래프 캡처에 실패해 이 worker 를 종료합니다. 다시 시도하면 "
                             f"새 worker 로 시작합니다 — {exc}",
                     detail=traceback.format_exc(), retryable=True)
            return
        except Exception as exc:
            self.prepare_gen = None
            self._abandon_build()
            self.say(P.MSG_ERROR, gen=gen, where=where_of(exc),
                     message=str(exc) or type(exc).__name__,
                     detail=traceback.format_exc(), retryable=True)
            return
        self.prepare_gen = None
        try:
            self._swap_in(session, cfg, gen)
        except Exception:
            # `_swap_in` failed, so this session was never handed over and nothing else will free
            # it. Its fast path still holds `sim._roll`, which is the reference cycle that would
            # keep the whole env resident.
            ctrl = session.pop("controller", None)
            if ctrl is not None:
                try:
                    ctrl.release()
                except Exception:
                    pass
            fp = session.pop("fastpath", None)
            if fp is not None:
                try:
                    fp.release()
                except Exception:
                    pass
            raise
        finally:
            self._build_hold(False)

    def _abandon_build(self) -> None:
        """A replacement that was cancelled or failed. Stop the session it was replacing.

        The held session is still loaded and would resume the moment the hold lifts, but the
        console has already left it: `start_session` adopts the new generation and clears the old
        geometry, and `stopped` / `error` put the window in IDLE or FAILED. Resuming it would leave
        a simulation stepping on the GPU that nothing on screen represents and nothing can stop --
        the console would have to be told to stop a session it believes is not running.

        Rolling the console back to the old view would be the other coherent answer, but it is not
        what this version does, so the honest thing is to make IDLE / FAILED true.
        """
        self._build_hold(False)
        if self.session is not None:
            self.say(P.MSG_LOG, gen=self.gen,
                     text="교체가 취소·실패해 이전 세션도 함께 정리합니다 "
                          "(화면이 이미 그 세션을 떠났기 때문입니다).")
        self.teardown()
        self.gen = -1

    def _build_hold(self, on: bool) -> bool:
        """Stop / restart the outgoing session's stepping for the duration of a build.

        Not an optimisation -- a correctness requirement. `torch.compile(mode="reduce-overhead")`
        captures CUDA graphs on this thread, and capture puts the default CUDA generator into a
        mode where any *other* thread drawing from it raises
        `Offset increment outside graph capture encountered unexpectedly`. That is exactly what a
        still-running simulation does on every step: `lidar.scan` calls `torch.randn_like` for the
        range noise. Observed on an RTX 4060 Ti, torch 2.10, on the second map switch of a session.

        The old session is only *held*, never torn down, so the map stays on screen, cancelling
        costs nothing, and resuming it is a flag flip. Held both on CUDA and CPU: two environments
        stepping in one process while a third thing builds is not a state worth having two variants
        of.

        Returns whether the outgoing session is known to have stopped. Capture is only safe on a
        `True`; a timeout is not "probably fine", it is "another thread may still be inside a step",
        which is the one condition this hold exists to rule out.
        """
        if not on:
            self._hold = False
            self._hold_parked_ok = False
            return False
        self._hold_parked.clear()
        self._hold = True
        thread = self._sim_thread
        if thread is None or not thread.is_alive():
            self._hold_parked_ok = True          # nothing is stepping: parked by construction
            return True
        # Wait for it to actually park, so the graph capture that follows does not overlap the step
        # it is already inside. A step is ~25 ms compiled and ~90 ms eager; the timeout is a
        # backstop, and reaching it means the answer is "no", not "carry on".
        self._hold_parked_ok = bool(self._hold_parked.wait(timeout=HOLD_PARK_TIMEOUT_S))
        return self._hold_parked_ok

    def _build_with_oom_retry(self, cfg: P.SessionConfig, gen: int) -> dict:
        """Build, and if the device runs out of memory because the previous session is still
        resident, free that one and try once more. Keeping the old session alive is worth a retry,
        not worth failing the start the user asked for."""
        from .graph_fastpath import CaptureFailed
        try:
            return self.build_session(cfg, gen)
        except CaptureFailed:
            # Never retried, even when the message says "out of memory". A capture that ran out of
            # memory still left the context poisoned: `torch.randn(device="cuda")` raises from it
            # while ordinary arithmetic keeps working. Building a second session on that context
            # would produce a simulator whose physics runs and whose sensor noise throws, which is
            # worse than failing. The worker restarts instead.
            raise
        except Exception as exc:
            if self.session is None or "out of memory" not in str(exc).lower():
                raise
            self.say(P.MSG_LOG, gen=gen,
                     text="메모리가 부족해 이전 세션을 먼저 정리하고 다시 시도합니다.")
            self.teardown()
            return self.build_session(cfg, gen)

    def _swap_in(self, session: dict, cfg: P.SessionConfig, gen: int) -> None:
        old = self.session
        self._stop_sim_thread()
        # The outgoing thread is gone and the build is finished, so nothing is left to protect.
        self._build_hold(False)
        self._drain_slot()          # nothing from the previous generation after the new geometry
        self.session = session
        self._release_session(old)
        self.gen = gen
        self.seq = 0                # the console resets its own accounting per generation
        self.paused = False
        self._sim_rate = 0.0
        self._sal_cache = None
        self._last_send = 0.0
        self.cfg = cfg
        self._overlay.update({"saliency": bool(cfg.saliency), "internals": bool(cfg.internals)})
        shown = min(int(session["env"].sim.B), int(cfg.max_render_cars))
        session["focus"] = max(0, min(shown - 1, int(self._focus)))
        # Commands aimed at the session that just went away. They still need an ack, or the console
        # leaves that button drawn as "적용 중" for the rest of the session.
        for msg in self._take_pending():
            self.say(P.MSG_ACK, seq=msg.get("seq"), command=str(msg.get("kind")), gen=gen,
                     state={"superseded": True, "paused": False, "env": session["focus"]})
        self.say(P.MSG_GEOMETRY, gen=gen, geometry=session["geometry"])
        self._mark_mem("ready")
        self.say(P.MSG_READY, gen=gen, facts=self.session_facts(session, gen))
        self.running = True
        self._sim_thread = threading.Thread(target=self._sim_loop, args=(session, gen),
                                            name=f"sim-gen{gen}", daemon=True)
        self._sim_thread.start()

    # ---------------------------------------------------------------- teardown
    def _stop_sim_thread(self) -> bool:
        """Ask the simulation thread to finish and wait for it. False means it did not."""
        self.running = False
        thread, self._sim_thread = self._sim_thread, None
        if thread is None or not thread.is_alive():
            return True
        thread.join(SIM_JOIN_TIMEOUT)
        if thread.is_alive():
            self.say(P.MSG_LOG, gen=self.gen,
                     text=f"시뮬레이션 스레드가 {SIM_JOIN_TIMEOUT:.0f}초 안에 멈추지 않아 "
                          f"그 세션의 자원은 회수하지 않고 남겨 둡니다 (안전을 위해).")
            return False
        return True

    def _release_session(self, session: Optional[dict], joined: bool = True) -> None:
        """Drop a session's tensors. Only ever called for a session whose thread has stopped --
        freeing an environment a live thread is stepping is how a worker turns into a segfault
        instead of an error message."""
        if session is None:
            return
        if not joined:
            self._stuck.append(session)      # keep it alive under the thread still using it
            return
        try:
            device = session.get("device")
            cuda = device is not None and getattr(device, "type", "") == "cuda"
            if cuda:
                # `self.gen` is still the outgoing generation here: `_swap_in` releases the old
                # session before advancing it, and `teardown` releases the current one.
                self._mark_mem("before_release")
            # First, because it is what puts `sim._roll` and `tracker._solver` back. Leaving the
            # dispatcher installed would fail one step *after* the teardown, reading as an
            # unrelated crash, and its `sim -> _roll -> fastpath -> sim` cycle is what would keep
            # this env alive past the `gc.collect()` below.
            # The controller first: it wraps the solver the fast path installed, and restoring
            # them in the wrong order would leave the grip solver hooked to a released graph.
            link = session.pop("ros", None)
            if link is not None:
                try:
                    link.close()               # stops publishing before the tensors it reads go away
                except Exception:
                    pass
            ctrl = session.pop("controller", None)
            if ctrl is not None:
                try:
                    ctrl.release()
                except Exception:
                    pass
                del ctrl
            pin = session.pop("mu_pin", None)
            if pin is not None:
                try:
                    pin.release()
                except Exception:
                    pass
            tgraph = session.pop("teacher_graph", None)
            if tgraph is not None:
                tgraph.release()
                del tgraph
            fastpath = session.pop("fastpath", None)
            if fastpath is not None:
                fastpath.release()
                del fastpath           # the local is a reference too, and gc.collect() is below
            for key in ("env", "model", "act_fn", "intro", "obs"):
                session.pop(key, None)
            session.clear()
            if cuda:
                import gc
                import torch
                t0 = time.perf_counter()
                torch.cuda.synchronize()
                # The dropped env is reachable from reference cycles (module <-> tensors), so the
                # refcount alone does not free it and `empty_cache` then has nothing to hand back.
                gc.collect()
                torch.cuda.empty_cache()
                # This runs on the control thread between two sessions -- the old one has stopped
                # and the new one has not been swapped in -- so it delays nothing that is running.
                # It is timed anyway: a collect over a large heap is not free, and a cost nobody
                # measures is a cost nobody notices growing.
                self._mark_mem("after_release", release_ms=round((time.perf_counter() - t0) * 1e3, 1))
        except Exception:
            pass

    def teardown(self) -> None:
        """Stop the session, keep the process. Touches nothing outside this process."""
        joined = self._stop_sim_thread()
        session, self.session = self.session, None
        self._release_session(session, joined=joined)
        self._drain_slot()
        with self._pending_lock:
            self._pending.clear()
        self.paused = False
        self._sim_rate = 0.0
        self._sal_cache = None
        self._heartbeat_clear()

    # ================================================================ main loop
    def serve(self) -> None:
        while self.alive:
            if self._shutdown_requested:
                break                       # asked to go while a build was in flight
            if self._queued_start is not None:
                msg, self._queued_start = self._queued_start, None
                self.start(msg)
                continue
            try:
                if not self.control.poll(0.1):
                    continue
                msg = self.control.recv()
            except (EOFError, OSError):
                break                       # console gone: tear down and exit, quietly
            try:
                self.handle(msg)
            except WorkerExit:
                break
            except Cancelled:
                continue
            except Exception as exc:
                self.say(P.MSG_ERROR, gen=self.gen, where="worker",
                         message=f"{type(exc).__name__}: {exc}",
                         detail=traceback.format_exc(), retryable=True)
        self.teardown()
        self._slot.close()
        self.say(P.MSG_BYE)
        self._sender.join(timeout=1.0)


def main(control, frames, log_path: Optional[str] = None) -> None:
    """Process entry point. Never returns except by shutting down.

    The endpoint check is not defensive noise: `Pipe(duplex=False)` returns `(readable, writable)`,
    so handing the worker the first of the pair is an easy mistake that would otherwise show up as
    a broken frame channel long after the session looked healthy.
    """
    if log_path:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
            sys.stderr = open(log_path, "a", buffering=1)
            faulthandler.enable(sys.stderr)
        except OSError:
            pass
    if not getattr(frames, "writable", True):
        try:
            control.send(P.message(
                P.MSG_ERROR, gen=-1, where="worker", retryable=False,
                message="프레임 파이프의 쓰기 쪽이 아니라 읽기 쪽이 worker 에 전달됐습니다. "
                        "Pipe(duplex=False) 는 (읽기, 쓰기) 순서이므로 worker 는 두 번째를 받아야 합니다.",
                detail="frames.writable is False"))
            control.send(P.message(P.MSG_BYE))
        except Exception:
            pass
        return
    worker = None
    try:
        worker = SimWorker(control, frames)
        worker.serve()
    except KeyboardInterrupt:
        pass
    except Exception:
        try:
            control.send(P.message(P.MSG_ERROR, gen=-1, where="worker",
                                   message="worker 프로세스가 예외로 종료됐습니다.",
                                   detail=traceback.format_exc(), retryable=True))
        except Exception:
            pass
    finally:
        if worker is not None:
            try:
                worker._slot.close()
            except Exception:
                pass
        for conn in (control, frames):
            try:
                conn.close()
            except Exception:
                pass
