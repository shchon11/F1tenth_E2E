"""진단용 지도학습 모형 (구조 심사 2026-11-29). 정책 학습이 아님: 기록된 스캔에서 운전에 필요한 양을 얼마나 맞히나만 잼.
모두 (scans (B, N, beams) [0..1], state (B, 36) 정규화된 정책 상태 입력, extra (B, E) 선택) -> (B, out).
  ScanEncoderSame : 지금 정책 인코더와 같은 구조(Conv1d 4층 + FC 256)를 처음부터
  DeepCNN1D       : 해상도를 지키는 깊은 1D 합성곱(잔차, 처음 층 보폭 1, 64-256 채널)
  BeamTransformer : 빔 8개 묶음 = 토큰 136개, 4층 d128 트랜스포머
  BEVCNN          : 차 기준 격자(0.08 m, 128 x 128)에 빔 끝점을 찍은 2D 합성곱 (N장, 지난 장은 참 자세로 지금 틀에 옮김 = 상한)
  Frozen          : 고정된 특징(정책 인코더 출력 등) 위 MLP / 선형"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as Fn


def mlp(d_in, d_out, h=512, n=2):
    layers, d = [], d_in
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.SiLU()]; d = h
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class ScanEncoderSame(nn.Module):
    def __init__(self, n_scans, beams=1081, out=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_scans, 32, 7, stride=3, padding=3), nn.ReLU(),
            nn.Conv1d(32, 64, 5, stride=3, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, 5, stride=3, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, 3, stride=2, padding=1), nn.ReLU())
        with torch.no_grad():
            n = self.conv(torch.zeros(1, n_scans, beams)).numel()
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(n, out), nn.ReLU())
        self.out_dim = out

    def forward(self, x):
        return self.fc(self.conv(x))


class MidCNN1D(nn.Module):
    """중간 크기: 지금 인코더처럼 평범한 Conv1d 5층이지만 첫 층 보폭 1, 이후 보폭 2 (지금은 3,3,3,2 -> 해상도 54빔/위치),
    마지막 위치 68개(16빔 간격) x 64채널 -> FC 256. 약 30 MFLOP"""

    def __init__(self, n_scans, beams=1081, out=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_scans, 32, 5, stride=1, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(64, 64, 3, stride=2, padding=1), nn.ReLU())
        with torch.no_grad():
            n = self.conv(torch.zeros(1, n_scans, beams)).numel()
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(n, out), nn.ReLU())
        self.out_dim = out

    def forward(self, x):
        return self.fc(self.conv(x))


class ResBlock1D(nn.Module):
    def __init__(self, c, k=5):
        super().__init__()
        self.a = nn.Conv1d(c, c, k, padding=k // 2); self.b = nn.Conv1d(c, c, k, padding=k // 2)
        self.na = nn.GroupNorm(8, c); self.nb = nn.GroupNorm(8, c)

    def forward(self, x):
        return x + self.b(Fn.silu(self.nb(self.a(Fn.silu(self.na(x))))))


class DeepCNN1D(nn.Module):
    def __init__(self, n_scans, beams=1081, out=512, widths=(64, 128, 128, 256, 256), blocks=2):
        super().__init__()
        L = [nn.Conv1d(n_scans, widths[0], 7, padding=3)]
        for i, w in enumerate(widths):
            L += [ResBlock1D(w) for _ in range(blocks)]
            if i + 1 < len(widths):
                L += [nn.GroupNorm(8, w), nn.SiLU(), nn.Conv1d(w, widths[i + 1], 4, stride=2, padding=1)]
        L += [nn.GroupNorm(8, widths[-1]), nn.SiLU(), nn.Conv1d(widths[-1], 32, 1)]
        self.conv = nn.Sequential(*L)
        with torch.no_grad():
            n = self.conv(torch.zeros(1, n_scans, beams)).numel()
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(n, out), nn.SiLU())
        self.out_dim = out

    def forward(self, x):
        return self.fc(self.conv(x))


class BeamTransformer(nn.Module):
    def __init__(self, n_scans, beams=1081, patch=8, d=128, layers=4, heads=4, out=512):
        super().__init__()
        self.patch = patch
        self.n_tok = math.ceil(beams / patch)
        self.pad = self.n_tok * patch - beams
        self.emb = nn.Linear(n_scans * patch, d)
        self.pos = nn.Parameter(torch.randn(1, self.n_tok + 1, d) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        el = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(el, layers)
        self.norm = nn.LayerNorm(d)
        self.fc = nn.Sequential(nn.Linear(2 * d, out), nn.SiLU())
        self.out_dim = out

    def forward(self, x):
        B, N, L = x.shape
        x = Fn.pad(x, (0, self.pad), value=1.0)
        tok = x.view(B, N, self.n_tok, self.patch).permute(0, 2, 1, 3).reshape(B, self.n_tok, N * self.patch)
        h = torch.cat([self.cls.expand(B, -1, -1), self.emb(tok)], 1) + self.pos
        h = self.norm(self.tf(h))
        return self.fc(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))


class BEVCNN(nn.Module):
    """x: (B, N, 128, 128) 격자 (rasterise로 만듦)"""

    def __init__(self, n_scans, out=512):
        super().__init__()
        c = [32, 64, 64, 128, 128]
        self.conv = nn.Sequential(
            nn.Conv2d(n_scans, c[0], 5, stride=2, padding=2), nn.SiLU(),           # 64
            nn.Conv2d(c[0], c[1], 3, stride=2, padding=1), nn.GroupNorm(8, c[1]), nn.SiLU(),   # 32
            nn.Conv2d(c[1], c[2], 3, padding=1), nn.GroupNorm(8, c[2]), nn.SiLU(),
            nn.Conv2d(c[2], c[3], 3, stride=2, padding=1), nn.GroupNorm(8, c[3]), nn.SiLU(),   # 16
            nn.Conv2d(c[3], c[4], 3, padding=1), nn.GroupNorm(8, c[4]), nn.SiLU(),
            nn.Conv2d(c[4], 32, 1))
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(32 * 16 * 16, out), nn.SiLU())
        self.out_dim = out

    def forward(self, g):
        return self.fc(self.conv(g))


GRID = dict(x0=-1.28, y0=-5.12, res=0.08, n=128)


def rasterise(pts, valid):
    """pts (B, N, n_beams, 2) in the current car frame, valid (B, N, n_beams) bool -> (B, N, 128, 128) hit counts (clipped 3)"""
    B, N, L, _ = pts.shape
    n = GRID["n"]
    ix = ((pts[..., 0] - GRID["x0"]) / GRID["res"]).floor().long()
    iy = ((pts[..., 1] - GRID["y0"]) / GRID["res"]).floor().long()
    ok = valid & (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    flat = (torch.arange(B * N, device=pts.device).view(B, N, 1) * (n * n) + ix.clamp(0, n - 1) * n + iy.clamp(0, n - 1))
    g = torch.zeros(B * N * n * n, device=pts.device)
    g.index_put_((flat[ok],), torch.ones_like(flat[ok], dtype=torch.float32), accumulate=True)
    return g.view(B, N, n, n).clamp(max=3.0) / 3.0


class Probe(nn.Module):
    """encoder (or None = frozen features given as `extra`) + MLP head on [encoder out, state, extra]"""

    def __init__(self, enc, d_state, d_extra, d_out, head_h=512, head_n=2, linear=False):
        super().__init__()
        self.enc = enc
        d = (enc.out_dim if enc is not None else 0) + d_state + d_extra
        self.head = nn.Linear(d, d_out) if linear else mlp(d, d_out, head_h, head_n)

    def forward(self, x, state, extra=None):
        parts = []
        if self.enc is not None:
            parts.append(self.enc(x))
        parts.append(state)
        if extra is not None:
            parts.append(extra)
        return self.head(torch.cat(parts, 1))
