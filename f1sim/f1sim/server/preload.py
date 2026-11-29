"""미리 준비(11-30, sim-stage): 서버가 준비됐다고 알린 직후 뒤 스레드에서, 첫 세션을 만들 때만 드는 일을 사람이 메뉴·준비 화면을
보는 동안 끝내 둔다. 결과에 닿는 것은 하나도 하지 않는다(세션의 시뮬은 세션이 새로 만든다).

재 보니(TIMING.md) 서버를 띄운 뒤 첫 세션은 같은 세션을 다시 만들 때보다 5~17 s 더 걸렸다. 더 드는 것:
1. 모듈 읽기: 학습·실행기·시뮬 모듈과 torch._dynamo / torch._inductor(처음 `torch.compile`을 부를 때 읽힘) 1.5~3 s
2. CUDA 문맥 만들기
3. 물리 커널 컴파일: 실행기 길(`viewer_config`, compile 끔)은 두 잎(`sim.compiled_leaves`: dynamics.step_dynamics,
   imu.substep)을 `torch.compile`로 돌린다. 컴파일된 것은 프로세스에 하나라 둘째 세션부터는 다시 쓰고, 첫 세션의 첫 리셋에서
   추적·컴파일(디스크 캐시가 있어도 추적은 함)이 2~10 s 걸렸다.
여기서는 1·2를 하고, 3은 작은 합성 트랙에 기본 차 설정의 시뮬을 한 대·두 대로 만들어 예열(`Simulator.warmup`: IMU 단계마다
0 명령 한 주기, 상태·난수 되돌림)을 돌려 두 잎을 그 모양으로 컴파일해 둔다. 세션의 시뮬은 `Simulator.__init__`에서 난수를 다시 심으므로(torch.manual_seed) 여기서 쓴 난수는 결과에
닿지 않는다. 컴파일된 코드는 같은 함수의 같은 그래프라 세션이 직접 컴파일한 것과 같다. 차 설정이 달라 모양이 맞지 않으면 세션이
그때 다시 컴파일한다(지금과 같음, 시간만 듦).

세션 만들기는 미리 준비가 끝날 때까지 기다린다(`wait`): 두 스레드가 같은 함수를 함께 컴파일하지 않게. 실패해도 서버는 그대로다
(로그 한 줄, 세션이 지금처럼 스스로 컴파일).
끄기: 환경 변수 TENTH_PRELOAD=0.
"""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
from typing import Dict, List, Optional

#: 세션을 만들 때 처음 읽히는 모듈(차례대로). 서버 요청이 쓰는 가벼운 모듈은 서버가 시작할 때 이미 읽음
MODULES = (
    "torch._dynamo", "torch._inductor.compile_fx",
    "f1sim.sim", "f1sim.gym_env", "f1sim.map_controller", "f1sim.plan_steps", "f1sim.procedural_obstacles",
    "f1sim.learn.common", "f1sim.learn.watch", "f1sim.learn.plan_policy",
    "f1sim.viewer.state_policy", "f1sim.viewer.graph_fastpath", "f1sim.viewer.sim_worker", "f1sim.viewer.console.protocol",
    "f1sim.server.engine", "f1sim.server.course_geometry", "f1sim.server.car_runtime", "f1sim.server.obs_delay",
    "f1sim.server.scan_slice", "f1sim.server.race_drivers",
)


def _ring(R: float = 4.0, n: int = 96):
    import numpy as np
    a = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    return np.stack([R * np.cos(a), R * np.sin(a)], 1)


class Preloader:
    def __init__(self, device: str, rows=(1, 2)):
        self.device = str(device)
        self.rows = tuple(int(r) for r in rows)
        self.t: Dict[str, float] = {}
        self.error = ""
        self._done = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -------------------------------------------------------------- 밖에서
    def start(self) -> "Preloader":
        if os.environ.get("TENTH_PRELOAD", "1") == "0":
            self.error = "꺼짐(TENTH_PRELOAD=0)"
            self._done.set()
            return self
        self._thread = threading.Thread(target=self._run, name="tenth-preload", daemon=True)
        self._thread.start()
        return self

    def done(self) -> bool:
        return self._done.is_set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._done.wait(timeout)

    # -------------------------------------------------------------- 뒤 스레드
    def _run(self) -> None:
        t_all = time.perf_counter()
        try:
            self._imports()
            if self.device.startswith("cuda"):
                self._cuda()
                self._leaves()
        except Exception as exc:                     # 미리 준비는 덤: 실패해도 세션이 지금처럼 스스로 한다
            self.error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        finally:
            self.t["total"] = round(time.perf_counter() - t_all, 3)
            print("TENTH_PRELOAD " + json.dumps({"device": self.device, "t": self.t, "error": self.error},
                                                ensure_ascii=False), flush=True)
            self._done.set()

    def _imports(self) -> None:
        import importlib
        t = time.perf_counter()
        for name in MODULES:
            try:
                importlib.import_module(name)
            except Exception as exc:                 # 없는 선택 모듈(설치본 등): 세션이 필요하면 그때 알린다
                print(f"TENTH_WARN 미리 준비: {name} 읽기 실패: {type(exc).__name__}: {exc}", flush=True)
        self.t["imports"] = round(time.perf_counter() - t, 3)

    def _cuda(self) -> None:
        import torch
        t = time.perf_counter()
        torch.zeros(1, device=self.device).add_(1)
        torch.cuda.synchronize()
        self.t["cuda"] = round(time.perf_counter() - t, 3)

    def _config(self):
        """세션과 같은 길의 시뮬 설정: 실행기의 viewer_config(compile 끔 -> 두 잎만 컴파일) + 기본 차의 시뮬 값."""
        from ..learn.watch import viewer_config
        cfg = viewer_config(False, randomize=False)
        try:
            from . import cars as CARS
            car_cfg, _rt = CARS.compose(CARS.default())
            CARS.apply_config(cfg, car_cfg)
        except Exception as exc:
            print(f"TENTH_WARN 미리 준비: 기본 차 설정을 읽지 못해 params.py 기본값으로: {type(exc).__name__}: {exc}",
                  flush=True)
        return cfg

    def _leaves(self) -> None:
        import torch
        from ..sim import Simulator
        from ..track import Track
        t = time.perf_counter()
        track = Track.from_waypoints(_ring(), width=1.6, resolution=0.05)
        self.t["track"] = round(time.perf_counter() - t, 3)
        for n in self.rows:
            t = time.perf_counter()
            sim = Simulator(track, self._config(), num_envs=n, device=self.device, race_size=n)
            sim.warmup()                     # IMU 단계마다 한 주기(단계마다 그래프가 다름) -- 세션의 예열과 같은 0 명령
            torch.cuda.synchronize()
            del sim
            self.t[f"leaves_{n}"] = round(time.perf_counter() - t, 3)
        del track
        torch.cuda.empty_cache()
