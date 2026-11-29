"""정책 입력 스캔의 실차 성질 (2026-11-30, 레시피 "sensors"."scan") -- 시뮬 LiDAR가 낸 거리 위에, 정책이 읽기 직전에:

  1. 가린 빔(선택): `sectors_deg` 구간을 무효로. (11-30 정정: '실차에서 늘 가린 58빔'은 정지 측정 장소의 장면이었음 -- 주행 bag에서는
     그 구간도 0.6~3.8 %만 무효. 레시피 p1_a8부터 구간 없음.) 구간이 있으면 판마다 구간 경계를
     ±`jitter_beams`만큼 흔들고, `p_drop_sector` 확률로 구간 하나를 빼고, `p_add_sector` 확률로 폭 `add_width_beams`의 구간 하나를
     아무 데나 더함. 구간 바로 옆 빔은 스캔마다 `edge_dropout` 확률로 무효(실측: 경계 빔 8개가 5~99 % 누락).
  2. 거리 잡음: 실측(UST-10LX 정지 2618 스캔)에 맞춘 sd = 거리 구간 값 x 입사각 배수 x 빔마다의 로그정규 배수(판마다 뽑음).
     입사각은 깨끗한 스캔의 이웃 빔 기울기로 잼(tan = |dr/dphi| / r; 이웃이 무효이거나 0.3 m 넘게 튀면 입사각 0 구간).
     시뮬 LiDAR 자체 잡음은 레시피가 0으로 둠(겹치지 않게).
  3. 채우기: `scan_fill.fill_invalid` -- 탑재 노드와 같은 함수.
무작위 누락(0.5 %)은 시뮬 LiDAR의 `dropout_prob`가 함(응답 없음 값 65.533 -> 무효로 읽힘). 상태는 정책 행(B_l) 단위."""
from __future__ import annotations

import math
from typing import Dict

import torch

from .scan_fill import fill_invalid, invalid_mask


class ScanModel:
    def __init__(self, cfg: Dict, n_beams: int, fov: float, range_max: float, B: int, device, seed: int = 0):
        self.cfg = cfg
        self.n, self.B, self.device = int(n_beams), int(B), torch.device(device)
        self.range_max = float(range_max)
        self.dphi = float(fov) / (self.n - 1)
        self.ang_deg = torch.rad2deg(-0.5 * float(fov) + torch.arange(self.n, device=self.device) * self.dphi)
        self.gen = torch.Generator(device=self.device); self.gen.manual_seed(int(seed) + 7027)
        self.sectors = [(float(a), float(b)) for a, b in cfg.get("sectors_deg", [])]
        self.jit = int(cfg.get("jitter_beams", 0))
        self.p_drop = float(cfg.get("p_drop_sector", 0.0)); self.p_add = float(cfg.get("p_add_sector", 0.0))
        self.add_w = [int(x) for x in cfg.get("add_width_beams", [1, 20])]
        self.p_edge = float(cfg.get("edge_dropout", 0.0))
        nz = cfg.get("noise") or {}
        self.r_edges = torch.tensor(nz.get("range_edges_m", [0.0, 1e9]), device=self.device)
        self.r_sd = torch.tensor([x * 1e-3 for x in nz.get("range_sd_mm", [0.0])], device=self.device)
        self.i_edges = torch.tensor(nz.get("incidence_edges_deg", [0.0, 91.0]), device=self.device)
        self.i_fac = torch.tensor(nz.get("incidence_factor", [1.0]), device=self.device)
        self.sig = float(nz.get("beam_lognormal_sigma", 0.0))
        self.fill = str(cfg.get("fill", "max"))
        self.occl = torch.zeros(self.B, self.n, dtype=torch.bool, device=self.device)
        self.edge = torch.zeros(self.B, self.n, dtype=torch.bool, device=self.device)
        self.mult = torch.ones(self.B, self.n, device=self.device)
        self.reset(torch.arange(self.B, device=self.device))

    def _beam(self, deg: float) -> int:
        return int(round((math.radians(deg) + 0.5 * self.dphi * (self.n - 1)) / self.dphi))

    def reset(self, rows: torch.Tensor) -> None:
        """판이 새로 시작한 행들: 가림 구간·경계·빔 배수를 새로 뽑음"""
        rows = rows.to(self.device)
        if rows.dtype == torch.bool:
            rows = torch.nonzero(rows).flatten()
        k = int(rows.numel())
        if k == 0:
            return
        occl = torch.zeros(k, self.n, dtype=torch.bool, device=self.device)
        rnd = lambda *s: torch.rand(*s, device=self.device, generator=self.gen)
        ib = torch.arange(self.n, device=self.device)[None]
        for lo_d, hi_d in self.sectors:
            lo, hi = self._beam(lo_d), self._beam(hi_d)
            if self.jit:
                j = torch.randint(-self.jit, self.jit + 1, (k, 2), device=self.device, generator=self.gen)
            else:
                j = torch.zeros(k, 2, dtype=torch.long, device=self.device)
            a, b = (lo + j[:, :1]).clamp(0, self.n - 1), (hi + j[:, 1:]).clamp(0, self.n - 1)
            keep = rnd(k, 1) >= self.p_drop
            occl |= (ib >= torch.minimum(a, b)) & (ib <= torch.maximum(a, b)) & keep
        if self.p_add > 0:
            add = rnd(k, 1) < self.p_add
            c = (rnd(k, 1) * self.n).long()
            w = torch.randint(self.add_w[0], self.add_w[1] + 1, (k, 1), device=self.device, generator=self.gen)
            occl |= add & (ib >= c) & (ib < c + w)
        edge = torch.zeros_like(occl)
        edge[:, 1:] |= occl[:, :-1]; edge[:, :-1] |= occl[:, 1:]
        edge &= ~occl
        self.occl[rows] = occl; self.edge[rows] = edge
        if self.sig > 0:
            self.mult[rows] = torch.exp(self.sig * torch.randn(k, self.n, device=self.device, generator=self.gen))

    def noise_sd(self, r: torch.Tensor) -> torch.Tensor:
        """(B, n) 빔마다 거리 잡음 sd [m] (빔 배수 제외)"""
        ri = (torch.bucketize(r, self.r_edges, right=True) - 1).clamp(0, self.r_sd.numel() - 1)
        rp, rn = torch.roll(r, 1, -1), torch.roll(r, -1, -1)
        dr = (rn - rp) / (2.0 * self.dphi)
        inc = torch.rad2deg(torch.atan(dr.abs() / r.clamp_min(1e-3)))
        bad = (invalid_mask(rp) | invalid_mask(rn) | ((rn - rp).abs() > 0.3))
        bad[:, 0] = True; bad[:, -1] = True
        inc = torch.where(bad, torch.zeros_like(inc), inc)
        ii = (torch.bucketize(inc, self.i_edges, right=True) - 1).clamp(0, self.i_fac.numel() - 1)
        return self.r_sd[ri] * self.i_fac[ii]

    def apply(self, r: torch.Tensor) -> torch.Tensor:
        """(B_l, n) 시뮬 거리 -> 정책이 읽을 거리(잡음, 가림, 채움)"""
        r = r.float()
        inval = invalid_mask(r)
        rv = torch.where(inval, torch.full_like(r, self.range_max), r)
        far = rv >= self.range_max - 1e-3                          # no wall within range: the input reads the end of range anyway
        noisy = rv + torch.where(far, torch.zeros_like(rv), torch.randn(r.shape, device=r.device, generator=self.gen)
                                 * self.noise_sd(rv) * self.mult)
        inval = inval | self.occl
        if self.p_edge > 0:
            inval = inval | (self.edge & (torch.rand(r.shape, device=r.device, generator=self.gen) < self.p_edge))
        return fill_invalid(noisy, inval, self.range_max, self.fill)
