"""분석 공통 함수 (boot, wilson, fmt, returns) — analyze_e12.py와 같은 정의."""
import numpy as np
RNG = np.random.default_rng(0)


def boot(x, f=np.nanmean, n=2000):
    x = np.asarray(x, float); x = x[np.isfinite(x)] if x.ndim == 1 else x
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    idx = RNG.integers(0, len(x), (n, len(x)))
    s = np.array([f(x[i]) for i in idx])
    return f(x), np.nanpercentile(s, 2.5), np.nanpercentile(s, 97.5)


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n; z = 1.96
    d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0, c - h), min(1, c + h)


def fmt(t, k=3, pct=False):
    m, lo, hi = t
    s = 100 if pct else 1
    return f"{m * s:.{k}f} [{lo * s:.{k}f}, {hi * s:.{k}f}]"


def returns(D):
    """(E, K, H+1) return-to-go G_k (training's, with the cut) and GAE advantages (E, K, H)"""
    r, V, hard = D["r"].astype(float), D["V"].astype(float), D["hard"].astype(float)
    g, lam, hce = float(D["gamma"]), float(D["lam"]), bool(D["hce"])
    E, K, H = r.shape
    term = (hard > 0) if hce else np.zeros_like(hard, bool)
    G = np.zeros((E, K, H + 1)); G[..., H] = V[..., H]
    A = np.zeros((E, K, H)); gae = np.zeros((E, K))
    for k in range(H - 1, -1, -1):
        vn = np.where(term[..., k], 0.0, V[..., k + 1])
        G[..., k] = r[..., k] + g * np.where(term[..., k], 0.0, G[..., k + 1])
        delta = r[..., k] + g * vn - V[..., k]
        gae = delta + g * lam * np.where(term[..., k], 0.0, gae)
        A[..., k] = gae
    return G, A


