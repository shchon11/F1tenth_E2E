"""기억 구조 후보 (구조 심사 2026-11-29, 학습 없음 -- 초기 상태의 기울기 통로만 잼).
모든 셀은 같은 입력(정책 GRU가 읽는 292개: 스캔 인코더 256 + 정규화한 상태 36)을 결정마다 한 번 읽고, 128개 안팎의 '읽히는 상태'를
내놓음(트렁크가 읽는 것). step(x, s) -> (out, s'), init_state(B)."""
import math
import torch
import torch.nn as nn

DT = 0.1


def chrono_gru(cell: nn.GRUCell, t_lo: float, t_hi: float, log: bool = True) -> None:
    """갱신 게이트 bias로 각 값의 유지 시간을 t_lo..t_hi [s]에 펼침 (Tallec & Ollivier 2018; Actor2.keep_init과 같은 식).
    PyTorch GRUCell: z = sigmoid(W_iz x + b_iz + W_hz h + b_hz), h' = (1 - z) n + z h -> z ~ 1 - 1/T 이면 T 결정 유지"""
    n = cell.hidden_size
    lo, hi = max(t_lo / DT, 1.0 + 1e-3), t_hi / DT
    with torch.no_grad():
        t = torch.exp(torch.empty(n).uniform_(math.log(lo), math.log(hi))) if log else torch.empty(n).uniform_(lo, hi)
        t = t.clamp_min(1.0 + 1e-3)
        cell.bias_ih[n:2 * n] = torch.log(t - 1.0)
        cell.bias_hh[n:2 * n] = 0.0


class GRU1(nn.Module):
    """지금 구조: GRUCell 하나 (chrono=(lo, hi) 이면 긴 시간 척도 초기화)"""

    def __init__(self, d_in=292, h=128, chrono=None):
        super().__init__()
        self.cell = nn.GRUCell(d_in, h); self.h = h
        if chrono:
            chrono_gru(self.cell, *chrono)

    def init_state(self, B):
        return torch.zeros(B, self.h)

    def step(self, x, s):
        s = self.cell(x, s)
        return s, s


class GRU2(nn.Module):
    """두 층 GRU (위층은 아래층 출력을 읽음). 읽히는 상태 = 두 층을 나란히 (64 + 64)"""

    def __init__(self, d_in=292, h=64, chrono_top=None):
        super().__init__()
        self.c1 = nn.GRUCell(d_in, h); self.c2 = nn.GRUCell(h, h); self.h = h
        if chrono_top:
            chrono_gru(self.c2, *chrono_top)

    def init_state(self, B):
        return torch.zeros(B, 2 * self.h)

    def step(self, x, s):
        h1 = self.c1(x, s[:, :self.h]); h2 = self.c2(h1, s[:, self.h:])
        s = torch.cat([h1, h2], 1)
        return s, s


class FastSlow(nn.Module):
    """빠른·느린 두 경로: 같은 입력을 읽는 GRU 둘(빠른 것 기본 초기화, 느린 것 유지 시간 10-60 s)"""

    def __init__(self, d_in=292, h_fast=64, h_slow=64, slow=(10.0, 60.0)):
        super().__init__()
        self.f = nn.GRUCell(d_in, h_fast); self.s = nn.GRUCell(d_in, h_slow); self.hf = h_fast; self.hs = h_slow
        chrono_gru(self.s, *slow)

    def init_state(self, B):
        return torch.zeros(B, self.hf + self.hs)

    def step(self, x, s):
        a = self.f(x, s[:, :self.hf]); b = self.s(x, s[:, self.hf:])
        s = torch.cat([a, b], 1)
        return s, s


class LRU(nn.Module):
    """선형 순환 유닛 (Orvieto et al. 2023, 'Resurrecting recurrent neural networks for long sequences'): 대각 복소 순환,
    |lambda|를 [r_min, r_max] 고리에 고르게, 입력에 gamma = sqrt(1-|lambda|^2) 정규화, 출력 = Re(C h) + D x 뒤 GELU.
    결정 0.1 s 기준 r 0.9..0.999 = 반감기 0.66 s..69 s"""

    def __init__(self, d_in=292, n=64, d_out=128, r_min=0.9, r_max=0.999):
        super().__init__()
        u1, u2 = torch.rand(n), torch.rand(n)
        nu = torch.log(-0.5 * torch.log(u1 * (r_max ** 2 - r_min ** 2) + r_min ** 2))
        th = torch.log(u2 * math.pi * 2)
        self.nu, self.th = nn.Parameter(nu), nn.Parameter(th)
        lam_abs = torch.exp(-torch.exp(nu))
        self.gam = nn.Parameter(torch.log(torch.sqrt(1 - lam_abs ** 2)))
        self.Bre = nn.Parameter(torch.randn(n, d_in) / math.sqrt(2 * d_in)); self.Bim = nn.Parameter(torch.randn(n, d_in) / math.sqrt(2 * d_in))
        self.Cre = nn.Parameter(torch.randn(d_out, n) / math.sqrt(n)); self.Cim = nn.Parameter(torch.randn(d_out, n) / math.sqrt(n))
        self.D = nn.Linear(d_in, d_out)
        self.n = n

    def init_state(self, B):
        return torch.zeros(B, 2 * self.n)

    def step(self, x, s):
        lam_abs = torch.exp(-torch.exp(self.nu)); ph = torch.exp(self.th)
        lr, li = lam_abs * torch.cos(ph), lam_abs * torch.sin(ph)
        hr, hi = s[:, :self.n], s[:, self.n:]
        g = torch.exp(self.gam)
        bx_r = (x @ self.Bre.t()) * g; bx_i = (x @ self.Bim.t()) * g
        nr = lr * hr - li * hi + bx_r; ni = lr * hi + li * hr + bx_i
        y = nr @ self.Cre.t() - ni @ self.Cim.t() + self.D(x)
        return nn.functional.gelu(y), torch.cat([nr, ni], 1)


class MinGRU(nn.Module):
    """minGRU (Feng et al. 2024, 'Were RNNs all we needed?'): z = sigmoid(W_z x), h~ = W_h x, h' = (1-z) h + z h~ -- 게이트가
    상태를 읽지 않아 병렬 학습 가능. bias로 유지 시간 0.2..30 s 펼침(chrono와 같은 뜻)"""

    def __init__(self, d_in=292, h=128, keep=(0.2, 30.0)):
        super().__init__()
        self.z = nn.Linear(d_in, h); self.hh = nn.Linear(d_in, h); self.h = h
        lo, hi = max(keep[0] / DT, 1.0 + 1e-3), keep[1] / DT
        with torch.no_grad():
            t = torch.exp(torch.empty(h).uniform_(math.log(lo), math.log(hi))).clamp_min(1.0 + 1e-3)
            self.z.bias.copy_(-torch.log(t - 1.0))         # z ~ 1/T
        self.out = nn.Identity()

    def init_state(self, B):
        return torch.zeros(B, self.h)

    def step(self, x, s):
        z = torch.sigmoid(self.z(x))
        s = (1 - z) * s + z * self.hh(x)
        return s, s


class AttnMem(nn.Module):
    """저장소 + 주의(경계: 비슷함으로 과거를 꺼냄 = 같은 장소 찾기와 원리상 같음). 지난 M 결정의 입력 사영(키·값)을 FIFO로 두고,
    지금 입력의 질의로 읽음; 읽힌 값 + GRU 상태를 트렁크가 읽음(64 + 64)"""

    def __init__(self, d_in=292, M=150, d=64, h=64):
        super().__init__()
        self.M, self.d, self.h = M, d, h
        self.k = nn.Linear(d_in, d); self.v = nn.Linear(d_in, d); self.q = nn.Linear(d_in, d)
        self.gru = nn.GRUCell(d_in, h)
        self.buf = None

    def init_state(self, B):
        self.buf = []
        return torch.zeros(B, self.h)

    def step(self, x, s):
        self.buf.append((self.k(x), self.v(x)))
        if len(self.buf) > self.M:
            self.buf.pop(0)
        K = torch.stack([b[0] for b in self.buf], 1); V = torch.stack([b[1] for b in self.buf], 1)
        a = torch.softmax((K @ self.q(x)[:, :, None])[:, :, 0] / math.sqrt(self.d), 1)
        r = (a[:, :, None] * V).sum(1)
        s = self.gru(x, s)
        return torch.cat([r, s], 1), s


def candidates():
    """(이름, 만드는 함수, 설명)"""
    return [
        ("gru_default", lambda: GRU1(), "지금 구조: GRU 128, PyTorch 기본 초기화"),
        ("gru_chrono30", lambda: GRU1(chrono=(0.2, 30.0)), "GRU 128, 긴 시간 척도 초기화(유지 0.2-30 s 로그 균등)"),
        ("gru_chrono120", lambda: GRU1(chrono=(0.2, 120.0)), "GRU 128, 유지 0.2-120 s"),
        ("gru2_default", lambda: GRU2(), "두 층 GRU 64+64, 기본 초기화"),
        ("gru2_chrono", lambda: GRU2(chrono_top=(5.0, 60.0)), "두 층 GRU 64+64, 위층 유지 5-60 s"),
        ("fast_slow", lambda: FastSlow(), "빠른 GRU 64(기본) + 느린 GRU 64(유지 10-60 s)"),
        ("lru", lambda: LRU(), "선형 순환 유닛 64 복소(r 0.9-0.999) -> 128"),
        ("lru_slow", lambda: LRU(r_min=0.99, r_max=0.9995), "선형 순환 유닛, r 0.99-0.9995"),
        ("min_gru", lambda: MinGRU(), "minGRU 128, 유지 0.2-30 s"),
        ("attn_mem", lambda: AttnMem(), "저장소 150결정(15 s) + 주의 64 + GRU 64 [경계]"),
    ]
