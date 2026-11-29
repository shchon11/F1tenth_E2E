"""학습 중인 차 전부를 결정마다 내보내기(M5-D, 2026-11-29 책임자: "학습 중인 차들을 실시간으로 — 학습하는 대수 전부가 한 번에
겹쳐서"). 시뮬 앱의 훈련 화면이 읽는다(`server/training.py`).

보는 사람이 있을 때만 일한다: 서버가 `<run>/live_fleet.want`(JSON {"rep": 대표 차 번호})를 1 초마다 고쳐 쓰고, 이 쪽은 그
파일의 수정 시각을 1 초에 한 번 본다(5 초 넘게 안 고쳐졌으면 쉼). 쉬는 동안의 비용은 1 초에 os.stat 한 번이다.
일할 때는 결정마다 학습 차 전부의 (x, y, 방향, 속도, 바탕 지도 번호, 접촉 표시)를 장치에서 한 번 내려 `<run>/live_fleet.bin`에
덮어쓴다(임시 파일 + os.replace). 대표 차 한 대는 그 차의 지금 계획(10점)과 상자 배치를 더한다. 학습이 읽거나 쓰는 텐서는
하나도 바꾸지 않는다(읽기와 복사만): 학습 결과는 비트 단위로 같다(`tests/test_live_fleet.py`).

변형 지도(`+warp<k>`, `+hose<k>`: 같은 대회장을 다른 날 다시 깐 것, 크기 ±5 %·벽 손봄)의 차는 바탕 지도 위로 옮겨 적는다:
그 차의 중심선 진행 비율과 옆 거리를 바탕 지도 중심선의 같은 비율·같은 옆 거리로(방향은 중심선 방향과의 차이를 지킴). 한 판의
차가 모두 바탕 지도 하나 위에 겹친다. 대표 차는 바탕 지도를 달리는 차만 고른다(계획·상자 좌표가 그 지도의 것).

파일
  live_fleet.json  처음 한 번: {"version", "bases": [바탕 지도 이름], "n", "car": [길이, 폭], "shapes": [[가로, 세로, 높이]...],
                   "plan_points"}
  live_fleet.bin   결정마다: 머리 32 B = b"FLT1", u32 seq, u32 update, f64 wall time, u32 n, i32 rep, u32 n_box;
                   f32 x[n] y[n] yaw[n] v[n]; u8 base[n] flags[n](bit0 닿음, bit1 세게 닿음, bit2 바탕 지도 위);
                   f32 plan[10][2]; f32 box[n_box][4](모양 번호, x, y, 방향)
"""
from __future__ import annotations

import json
import os
import re
import struct
import time

import numpy as np
import torch

MAGIC = b"FLT1"
HEAD = struct.Struct("<4sIIdIiI")
WANT_FRESH_S = 5.0
CHECK_EVERY_S = 1.0
_VARIANT = re.compile(r"\+(warp|hose)\d+")


class LiveFleet:
    def __init__(self, env, run_dir: str, lid: torch.Tensor):
        self.env, self.dir = env, run_dir
        self.lid = lid
        self.want = os.path.join(run_dir, "live_fleet.want")
        self.bin = os.path.join(run_dir, "live_fleet.bin")
        self.on = False
        self.rep = -1
        self._next_check = 0.0
        self.seq = 0
        self._ready = False
        self.prev_counts = None

    def _setup(self) -> None:
        """처음 켜질 때 한 번: 지도 묶음, 바탕 지도 표, 상자 모양."""
        env, sim = self.env, self.env.sim
        tb = sim.track
        names = [str(getattr(t, "name", f"track{k}")) for k, t in enumerate(getattr(tb, "tracks", [tb]))]
        base_names = []
        base_of = []
        for nm in names:
            b = _VARIANT.sub("", nm)
            b = b if b in names else nm
            if b not in base_names:
                base_names.append(b)
            base_of.append(names.index(b))
        dev = sim.state.device
        self.base_tid = torch.tensor(base_of, dtype=torch.long, device=dev)            # (T,) 지도 -> 바탕 지도 번호
        self.base_num = torch.tensor([base_names.index(names[b]) for b in base_of], dtype=torch.long, device=dev)
        shapes = []
        po = getattr(env, "procedural", None)
        for sh in (getattr(po, "shapes", None) or []):
            # 모양의 바닥 윤곽(물체 좌표) 상자 크기 = 가로(x)·세로(y), 높이 = z1 - z0 (live_tap과 같은 윤곽)
            try:
                from .. import props as _props
                fp = np.asarray(_props.build(sh.style, seed=0, **dict(sh.dims)).envelope.footprint, np.float64)
                w_, d_ = float(np.ptp(fp[:, 0])), float(np.ptp(fp[:, 1]))
            except Exception:
                w_, d_ = float(getattr(sh, "along", 0.3)), float(getattr(sh, "across", 0.3))
            shapes.append([round(w_, 3), round(d_, 3), round(float(getattr(sh, "z1", 0.3)) - float(getattr(sh, "z0", 0.0)), 3)])
        head = {"version": 1, "bases": base_names, "n": int(self.lid.numel()),
                "car": [float(env.cfg.vehicle.length), float(env.cfg.vehicle.width)], "shapes": shapes, "plan_points": 10}
        tmp = os.path.join(self.dir, "live_fleet.json.tmp")
        with open(tmp, "w") as f:
            json.dump(head, f)
        os.replace(tmp, os.path.join(self.dir, "live_fleet.json"))
        self._ready = True

    def _check(self) -> None:
        now = time.monotonic()
        if now < self._next_check:
            return
        self._next_check = now + CHECK_EVERY_S
        try:
            st = os.stat(self.want)
        except OSError:
            self.on = False
            return
        self.on = (time.time() - st.st_mtime) < WANT_FRESH_S
        if self.on:
            try:
                self.rep = int(json.load(open(self.want)).get("rep", -1))
            except (OSError, ValueError, AttributeError):
                self.rep = -1

    @torch.no_grad()
    def record(self, upd: int, plan_x: torch.Tensor = None, plan_y: torch.Tensor = None) -> None:
        """결정 하나 뒤: 보는 사람이 있으면 학습 차 전부를 내보냄. `plan_x`·`plan_y` (B_l, 10) 이번 결정의 계획(세계 좌표)."""
        self._check()
        if not self.on:
            return
        if not self._ready:
            self._setup()
        env, sim, lid = self.env, self.env.sim, self.lid
        tb = sim.track
        st = sim.state[lid].float()
        x, y, yaw, v = st[:, 0], st[:, 1], st[:, 2], st[:, 3]
        tid = sim.tid[lid]
        btid = self.base_tid[tid]
        moved = tid != btid
        if bool(moved.any()) and getattr(tb, "cl", None) is not None:
            # 변형 지도의 차 -> 바탕 지도: 진행 비율과 옆 거리(왼쪽 +)를 지킴
            idx = sim.cl_idx[lid]
            p, t = tb.cl[tid, idx], tb.cl_tangent[tid, idx]
            dx, dy = x - p[:, 0], y - p[:, 1]
            lat = t[:, 0] * dy - t[:, 1] * dx
            rel = yaw - torch.atan2(t[:, 1], t[:, 0])
            frac = sim.s[lid] / tb.length[tid].clamp_min(1e-6)
            xy_b, yaw_b = tb.pose_at_s(frac * tb.length[btid], btid)
            nx, ny = -torch.sin(yaw_b), torch.cos(yaw_b)
            x = torch.where(moved, xy_b[:, 0] + lat * nx, x)
            y = torch.where(moved, xy_b[:, 1] + lat * ny, y)
            yaw = torch.where(moved, yaw_b + rel, yaw)
        cc = sim.contact_counts[lid]
        if self.prev_counts is None or self.prev_counts.shape != cc.shape:
            self.prev_counts = cc.clone()
        dc = (cc - self.prev_counts).clamp_min(0)
        self.prev_counts = cc.clone()
        flags = ((dc[:, 0:3].sum(1) > 0).to(torch.uint8) | ((dc[:, 3:6].sum(1) > 0).to(torch.uint8) << 1)
                 | ((~moved).to(torch.uint8) << 2))
        B = lid.numel()
        rep = self.rep if 0 <= self.rep < B else -1
        if rep >= 0 and plan_x is not None:
            plan = torch.stack([plan_x[rep], plan_y[rep]], -1).float().reshape(-1)
        else:
            plan = torch.zeros(20, device=st.device)
        po = getattr(env, "procedural", None)
        if rep >= 0 and po is not None:
            r = lid[rep]
            sid = po.p_sid[r]
            keep = sid >= 0
            box = torch.cat([sid[keep].float()[:, None], po.p_poses[r][keep].float()], 1).reshape(-1)
        else:
            box = torch.zeros(0, device=st.device)
        nb = int(box.numel() // 4)
        pack = torch.cat([x, y, yaw, v, plan, box]).cpu().numpy().astype("<f4")
        tail = torch.stack([self.base_num[tid].to(torch.uint8), flags]).cpu().numpy().astype(np.uint8)
        self.seq += 1
        body = HEAD.pack(MAGIC, self.seq, int(upd), time.time(), B, rep, nb)
        buf = body + pack[:4 * B].tobytes() + tail[0].tobytes() + tail[1].tobytes() + pack[4 * B:].tobytes()
        tmp = self.bin + ".tmp"
        with open(tmp, "wb") as f:
            f.write(buf)
        os.replace(tmp, self.bin)


def read(buf: bytes) -> dict:
    """live_fleet.bin -> {seq, update, t, n, rep, x, y, yaw, v, base, flags, plan (10, 2), boxes (n_box, 4)}"""
    magic, seq, upd, t, n, rep, nb = HEAD.unpack_from(buf, 0)
    if magic != MAGIC:
        raise ValueError("live_fleet.bin: 머리가 다름")
    o = HEAD.size
    f = np.frombuffer(buf, dtype="<f4", count=4 * n, offset=o)
    o += 16 * n
    base = np.frombuffer(buf, dtype=np.uint8, count=n, offset=o)
    flags = np.frombuffer(buf, dtype=np.uint8, count=n, offset=o + n)
    o += 2 * n
    rest = np.frombuffer(buf, dtype="<f4", count=20 + 4 * nb, offset=o)
    return {"seq": seq, "update": upd, "t": t, "n": n, "rep": rep, "x": f[:n], "y": f[n:2 * n], "yaw": f[2 * n:3 * n],
            "v": f[3 * n:], "base": base, "flags": flags, "plan": rest[:20].reshape(10, 2), "boxes": rest[20:].reshape(nb, 4)}
