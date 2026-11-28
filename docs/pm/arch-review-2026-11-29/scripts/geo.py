"""기록 npz의 기하: 거리장(벽만) 조회, 광선 따라 벽까지, 상자 꼭짓점, 빔 끝점 (구조 심사 2026-11-29)"""
import numpy as np
import torch


class Field:
    """exam_record가 남긴 트랙 거리장(edt, 벽 기준 m, 벽 안 <= 0) -- 트랙 하나(tid 0)"""

    def __init__(self, z, device="cpu"):
        self.edt = torch.tensor(z["edt"], dtype=torch.float32, device=device)
        self.res = float(z["t_res"][0]); self.ox, self.oy = (float(v) for v in z["t_origin"][0])
        self.H, self.W = int(z["t_H"][0]), int(z["t_W"][0]); self.off = int(z["t_off"][0])
        self.dev = device

    def sample(self, xy):
        col = ((xy[..., 0] - self.ox) / self.res).round().long()
        row = ((xy[..., 1] - self.oy) / self.res).round().long()
        inside = (col >= 0) & (col < self.W) & (row >= 0) & (row < self.H)
        idx = self.off + row.clamp(0, self.H - 1) * self.W + col.clamp(0, self.W - 1)
        return torch.where(inside, self.edt[idx], torch.zeros_like(self.edt[idx]))

    def ray(self, p, u, smax=10.0, iters=60):
        """p (..., 2) 시작점, u (..., 2) 단위 방향 -> 벽(거리장 <= 0.02)까지 거리 [m], smax에서 자름 (구 추적)"""
        s = torch.zeros(p.shape[:-1], device=p.device)
        for _ in range(iters):
            d = self.sample(p + s[..., None] * u)
            s = torch.where(d > 0.02, s + d.clamp_min(self.res), s)
        return s.clamp(max=smax)


def to_frame(xy, pose):
    """world xy (..., 2) -> frame of pose (..., 3) (x ahead, y left)"""
    dx = xy[..., 0] - pose[..., 0]; dy = xy[..., 1] - pose[..., 1]
    c, s = torch.cos(pose[..., 2]), torch.sin(pose[..., 2])
    return torch.stack([dx * c + dy * s, -dx * s + dy * c], -1)


def box_corners(pose, fp):
    """pose (..., 3) box centre & yaw, fp (..., 4, 2) footprint in the box frame -> (..., 4, 2) world corners"""
    c, s = torch.cos(pose[..., 2])[..., None], torch.sin(pose[..., 2])[..., None]
    x = pose[..., 0:1] + fp[..., 0] * c - fp[..., 1] * s
    y = pose[..., 1:2] + fp[..., 0] * s + fp[..., 1] * c
    return torch.stack([x, y], -1)


def fp_table(z):
    """sid -> footprint (4, 2) as a dense (64, 4, 2) table (unused ids zero)"""
    T = np.zeros((64, 4, 2), np.float32)
    for k in z.files:
        if k.startswith("fp_"):
            T[int(k[3:])] = z[k]
    return torch.tensor(T)
