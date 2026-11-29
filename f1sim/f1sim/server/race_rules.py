"""본선(1대1, M7-A) 판정: 차끼리 접촉의 책임, 경주 거리, 승자. 토치 없음(시험이 바로 부름).

규칙(책임자 확인, `library/rules/kr-event-h2h.rules.yaml`)
  출발    두 차가 코스 반대편(반 바퀴 떨어진 두 출발선)에서 동시에, 각자 자기 출발선 1 m 뒤에 멈춘 채로.
  바퀴    각자 자기 출발선(계시선)으로 센다. 첫 통과 = 계시 시작, 그다음 통과부터 한 바퀴(예선과 같은 계시선 방식).
  양보    의무 없음.
  상자    정해진 자리에 놓았다가 정한 시각에 치운다(예선과 같은 길).
  승자    목표 M 바퀴를 먼저 채운 차. 제한 시간이 끝나면 바퀴를 더 많이 채운 차.

가정(규칙에 없는 것: 결과에 그대로 적는다, `ASSUMPTIONS`)
  - 둘 다 같은 제어 주기에 M 바퀴를 채우면 주기 안에서 보간한 통과 시각이 이른 차. 차이가 `TIE_T` 안이면 무승부.
  - 목표 바퀴를 먼저 채운 차가 나오면 그 순간 경주가 끝난다(남은 차의 바퀴는 거기까지).
  - 시간이 끝났을 때 바퀴 수가 같으면 지금 바퀴의 진행 거리(자기 출발선부터 코스 중심선을 따라 잰 경주 거리)가 큰 차.
    그 차이가 규칙 파일의 `win.tie_within_m`(0.5 m) 안이면 무승부. 진행 거리는 바퀴 계시와 별도로 센 중심선 거리라
    출발선 1 m 뒤에서 시작해 음수에서 출발한다.
  - 차끼리 접촉의 책임은 학습 환경의 규칙을 그대로 옮김(`f1sim/f1sim/gym_env.py` `F1VecEnv.car_contact_charge`, 읽기만):
    접촉이 시작된 주기에 두 차의 코스 위 호 간격(진행 방향 +, (−L/2, L/2]로 감음)을 재서, 상대가 차 길이(0.6 m)보다
    앞에 있으면 뒤차 책임, 차 길이 안이면 나란히 = 둘 다 책임. 판정은 접촉이 시작될 때 한 번(`car_charge_latch`와 같음).
    세기는 그 주기의 닫히는 속도(코어 `StepResult.contact_impacts`의 차 열) -- 세게 = 규칙의 `clean_lap.hard_mps` 이상.
  - 목표 바퀴 M의 기본값 = 규칙 파일 `win.first_to_laps`(10). 화면은 3·5·10·15·20 중에서 고른다.
  - 상자를 치우는 시각의 기본값 = 규칙 파일 `boxes.remove_at_s`(60 s). 치울 때 놓일 자리 0.6 m 안에 차가 있으면 비킬 때까지
    기다리는 것은 놓을 때만(예선과 같음). 치우는 것은 그 시각에 바로.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

#: [m] 나란히로 보는 호 간격(차 길이). `gym_env.F1VecEnv.car_contact_charge`의 `dn > -0.6`과 같은 값
ALONGSIDE_M = 0.6
#: [s] 같은 주기에 둘 다 목표를 채웠을 때 통과 시각이 이만큼 안이면 무승부
TIE_T = 1e-3
LAPS_CHOICES = (3, 5, 10, 15, 20)

ASSUMPTIONS = [
    "같은 제어 주기에 둘 다 목표 바퀴를 채우면 주기 안에서 보간한 통과 시각이 이른 차가 이김(차이 1 ms 안이면 무승부)",
    "목표 바퀴를 먼저 채운 차가 나오면 그 순간 경주 끝",
    "시간이 끝났을 때 바퀴 수가 같으면 지금 바퀴의 진행 거리(자기 출발선부터 중심선 거리)가 큰 차, 차이 0.5 m 안이면 무승부",
    "차끼리 접촉 책임: 접촉 시작 주기의 호 간격으로, 상대가 0.6 m보다 앞이면 뒤차, 0.6 m 안이면 둘 다(학습 환경 규칙)",
    "목표 바퀴 기본값 = 규칙 파일 10, 상자 치움 기본값 = 규칙 파일 60 s",
]


def wrap_gap(d: float, L: float) -> float:
    """호 간격을 (−L/2, L/2]로 감는다(`gym_env.signed_gaps`와 같은 식)."""
    return (float(d) + 0.5 * L) % L - 0.5 * L


def at_fault(gap_ab: float, alongside_m: float = ALONGSIDE_M) -> List[int]:
    """차끼리 접촉의 책임 차(0 = 내 차 A, 1 = 상대 B). gap_ab = A에서 본 B의 호 간격(+ = B가 앞).
    `gym_env.F1VecEnv.car_contact_charge`: 차마다 responsible = (가장 가까운 차까지의 호 간격) > −0.6 m.
    A의 간격 = gap_ab, B의 간격 = −gap_ab."""
    out = []
    if gap_ab > -alongside_m:
        out.append(0)
    if -gap_ab > -alongside_m:
        out.append(1)
    return out


def fault_label(cars: Sequence[int]) -> str:
    if len(cars) == 2:
        return "나란히"
    return "내 차" if list(cars) == [0] else "상대"


def decide(laps: Sequence[int], dist: Sequence[float], finish_t: Sequence[Optional[float]], laps_target: int,
           tie_m: float = 0.5, tie_t: float = TIE_T) -> dict:
    """승자 판정. laps = 채운 바퀴, dist = 경주 거리(자기 출발선부터, m), finish_t = 목표 바퀴를 채운 시각(없으면 None).
    {"winner": 0 | 1 | None(무승부), "reason": "laps" | "time" | "tie", "margin": 이긴 폭(초 또는 바퀴·m), "unit": ...}"""
    fin = [(i, float(t)) for i, t in enumerate(finish_t) if t is not None]
    if fin:
        fin.sort(key=lambda x: x[1])
        if len(fin) == 2 and abs(fin[0][1] - fin[1][1]) <= tie_t:
            return {"winner": None, "reason": "tie", "margin": 0.0, "unit": "s", "basis": "laps"}
        other = fin[1][1] if len(fin) == 2 else None
        return {"winner": fin[0][0], "reason": "laps", "margin": (other - fin[0][1]) if other is not None else None,
                "unit": "s", "basis": "laps"}
    if laps[0] != laps[1]:
        w = 0 if laps[0] > laps[1] else 1
        return {"winner": w, "reason": "time", "margin": float(abs(laps[0] - laps[1])), "unit": "laps", "basis": "laps"}
    dd = float(dist[0]) - float(dist[1])
    if abs(dd) < float(tie_m):
        return {"winner": None, "reason": "tie", "margin": abs(dd), "unit": "m", "basis": "distance"}
    return {"winner": 0 if dd > 0 else 1, "reason": "time", "margin": abs(dd), "unit": "m", "basis": "distance"}


def verdict_text(v: dict, names: Sequence[str]) -> str:
    """결과 화면의 한 줄(값만): 승자 이름 또는 무승부"""
    w = v.get("winner")
    return "무승부" if w is None else str(names[int(w)])


class RaceDistance:
    """한 차의 경주 거리 [m]: 자기 출발선부터 코스 중심선을 따라 잰 누적 진행(바퀴를 넘으면 계속 늘어남).
    매 주기 중심선 위 위치 s(연속, `quali.Progress`)의 변화를 (−L/2, L/2]로 감아 더한다."""

    def __init__(self, L: float, s_line: float, s0: float):
        self.L = float(L)
        self.s_line = float(s_line)
        self.prev = float(s0)
        self.d = wrap_gap(float(s0) - self.s_line, self.L)

    def update(self, s: float) -> float:
        self.d += wrap_gap(float(s) - self.prev, self.L)
        self.prev = float(s)
        return self.d


def margin_text(v: dict, dist: Sequence[float]) -> str:
    """결과 화면의 '차이' 값: 판정이 잰 폭(초·바퀴·m). 진 차가 목표를 못 채우고 끝났으면 끝 순간의 경주 거리 차."""
    w, m, u = v.get("winner"), v.get("margin"), v.get("unit")
    if w is None and v.get("reason") == "tie":
        return f"{float(m or 0.0):.3f} 초" if u == "s" else f"{float(m or 0.0):.1f} m"
    if m is None:
        if w is None or len(dist) < 2:
            return "—"
        return f"{abs(float(dist[int(w)]) - float(dist[1 - int(w)])):.1f} m"
    if u == "s":
        return f"{float(m):.3f} 초"
    if u == "laps":
        return f"{int(round(float(m)))}바퀴"
    return f"{float(m):.1f} m"


def gap_text(m: float) -> str:
    return ("+" if m >= 0 else "−") + f"{abs(m):.1f} m"


def lap_fraction(d: float, L: float) -> float:
    return d / L if L > 0 else math.nan
