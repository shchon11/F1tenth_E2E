"""다시 보기(M2): 리플레이 기록(`.tenthrec` = 서버가 보낸 메시지를 u32 길이 + MessagePack 틀 그대로 이어 쓴 것)을 읽어
화면이 재생할 자세 줄로 만든다. LiDAR 거리 배열은 빼고(크기의 대부분) 차 자세·속도·조향·계시와 상자 자세만 남긴다.
앱은 이 줄을 받아 시뮬 없이 재생·멈춤·앞뒤 이동·카메라 전환을 한다(설계서 §2.4)."""
from __future__ import annotations

import os
import struct
from typing import Any, Dict, List

import numpy as np

from . import wire

FIELDS = ("x", "y", "yaw", "v", "vy", "steer", "cmd_steer", "cmd_v", "lap", "lap_t", "best_lap", "clean_streak",
          "best_streak", "contact", "roll", "pitch", "wf", "wr")      # 뒤 넷(11-29 M3): 그 전 기록에는 없음 -> NaN


def read_messages(path: str):
    with open(path, "rb") as f:
        data = f.read()
    i = 0
    n = len(data)
    while i + 4 <= n:
        ln = struct.unpack_from("<I", data, i)[0]
        if i + 4 + ln > n:
            break
        yield wire.unpackb(data[i + 4:i + 4 + ln])
        i += 4 + ln


def load_replay(path: str) -> Dict[str, Any]:
    track = None
    session = None
    result = None
    rows: Dict[str, List[float]] = {k: [] for k in ("t",) + FIELDS}
    t_left: List[float] = []
    plans: List[np.ndarray] = []        # 드라이버 궤적(상태 프레임의 plan, k x 3: x, y, 속도). 없으면 빈 배열
    box_track: List[list] = []          # [t, [[i, x, y, yaw], ...]] 바뀔 때만
    events: List[dict] = []
    last_boxes = None
    gen = None
    for m in read_messages(path):
        k = m.get("k")
        if k == "track" and "hoses" in m:
            track = m
        elif k == "session":
            session = m
            gen = m.get("gen")
            rows = {kk: [] for kk in rows}
            t_left, box_track, events, last_boxes = [], [], [], None
            plans = []
        elif k == "state":
            if gen is not None and m.get("gen") != gen:
                continue
            cars = m.get("cars") or []
            if not cars or m.get("status") not in ("running", "finished"):
                continue
            c = cars[0]
            t = float(m.get("t", 0.0))
            if rows["t"] and t <= rows["t"][-1] + 1e-9:
                continue
            rows["t"].append(t)
            for f in FIELDS:
                v = c.get(f)
                rows[f].append(float(v) if isinstance(v, (int, float, bool)) and v is not None else float("nan"))
            t_left.append(float(m.get("t_left") or 0.0))
            pl = m.get("plan")
            if isinstance(pl, dict) and "$nd" in pl:
                pl = wire.from_nd(pl)
            plans.append(np.asarray(pl, np.float32).reshape(-1) if pl is not None else np.zeros(0, np.float32))
            bx = [list(p) for p in (m.get("boxes") or [])] if m.get("boxes_on") else []
            key = [(int(p[0]), round(p[1], 3), round(p[2], 3), round(p[3], 3)) for p in bx]
            if key != last_boxes:
                box_track.append([t, bx])
                last_boxes = key
        elif k == "event":
            e = {kk: vv for kk, vv in m.items() if kk not in ("k", "v", "ts", "gen")}
            events.append(e)
        elif k == "result":
            result = {kk: vv for kk, vv in m.items() if kk not in ("k", "v")}
    if track is None or not rows["t"]:
        raise ValueError("기록에 코스 또는 주행 상태가 없습니다")
    frames = {kk: np.asarray(vv, np.float32) for kk, vv in rows.items()}
    frames["t_left"] = np.asarray(t_left, np.float32)
    # 궤적: 프레임마다 길이가 같지 않을 수 있어 가장 긴 것에 맞춰 NaN으로 채운 n x W 를 한 줄로(앱이 W씩 잘라 읽음)
    W = max((len(p_) for p_ in plans), default=0)
    if W > 0:
        pm = np.full((len(plans), W), np.nan, np.float32)
        for i, p_ in enumerate(plans):
            pm[i, :len(p_)] = p_
        frames["plan"] = pm.reshape(-1)
    tr = {kk: vv for kk, vv in track.items() if kk not in ("k", "v")}
    return {"path": path, "name": os.path.basename(path), "track": tr, "session": session or {}, "frames": frames,
            "n": int(len(rows["t"])), "boxes_track": box_track, "events": events, "result": result, "plan_w": int(W)}
