"""읽어내기 도구(이 PC의 sklearn이 scipy와 맞지 않아 torch/numpy로 같은 인터페이스만 다시 씀). CPU.
- GroupKFold(k).split(X, y, g): 그룹을 k 묶음으로(그룹 번호를 고정 시드로 섞어 차례로 나눔).
- StandardScaler, LogisticRegression(C, class_weight='balanced'): L2 로지스틱(LBFGS), decision_function.
- Ridge(alpha), MLPClassifier / MLPRegressor(은닉 64, tanh, weight decay=alpha, Adam, 학습 접의 10 %로 이른 멈춤).
- roc_auc_score, r2_score."""
import numpy as np
import torch

torch.set_num_threads(4)


class GroupKFold:
    def __init__(self, k=4):
        self.k = k

    def split(self, X, y, g):
        g = np.asarray(g)
        ug = np.unique(g)
        perm = np.random.default_rng(123).permutation(len(ug))
        fold_of = {u: int(i % self.k) for i, u in zip(range(len(ug)), ug[perm])}
        f = np.array([fold_of[x] for x in g])
        for i in range(self.k):
            yield np.nonzero(f != i)[0], np.nonzero(f == i)[0]


class StandardScaler:
    def fit(self, X):
        self.mu = X.mean(0); self.sd = X.std(0) + 1e-4
        return self

    def transform(self, X):
        return ((X - self.mu) / self.sd).astype(np.float32)


class LogisticRegression:
    def __init__(self, C=1.0, class_weight=None, max_iter=500):
        self.C, self.cw, self.it = C, class_weight, max_iter

    def fit(self, X, y):
        X = torch.tensor(X, dtype=torch.float64); y = torch.tensor(y, dtype=torch.float64)
        n, d = X.shape
        w = torch.ones(n, dtype=torch.float64)
        if self.cw == "balanced":
            p = y.mean()
            w = torch.where(y > 0, 0.5 / p, 0.5 / (1 - p))
        W = torch.zeros(d, dtype=torch.float64, requires_grad=True); b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], max_iter=self.it, line_search_fn="strong_wolfe")
        lam = 1.0 / (self.C * n)

        def closure():
            opt.zero_grad()
            z = X @ W + b
            loss = (w * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")).sum() / w.sum() + 0.5 * lam * (W * W).sum()
            loss.backward()
            return loss
        opt.step(closure)
        self.W, self.b = W.detach().numpy(), float(b.detach())
        return self

    def decision_function(self, X):
        return X.astype(np.float64) @ self.W + self.b


class Ridge:
    def __init__(self, alpha=1.0):
        self.a = alpha

    def fit(self, X, y):
        X = X.astype(np.float64); self.ym = y.mean(); self.xm = X.mean(0)
        A = X - self.xm
        self.W = np.linalg.solve(A.T @ A + self.a * np.eye(A.shape[1]), A.T @ (y - self.ym))
        return self

    def predict(self, X):
        return (X.astype(np.float64) - self.xm) @ self.W + self.ym


class _MLP:
    def __init__(self, hidden_layer_sizes=(64,), alpha=1e-2, max_iter=300, early_stopping=True, random_state=0, clf=True):
        self.h, self.alpha, self.it, self.seed, self.clf = hidden_layer_sizes[0], alpha, max_iter, random_state, clf

    def fit(self, X, y):
        g = torch.Generator().manual_seed(self.seed)
        n = len(y)
        perm = torch.randperm(n, generator=g).numpy()
        nv = max(1, n // 10)
        va, tr = perm[:nv], perm[nv:]
        X = torch.tensor(X, dtype=torch.float32); y = torch.tensor(y, dtype=torch.float32)
        if not self.clf:
            self.ym, self.ys = float(y[tr].mean()), float(y[tr].std() + 1e-6)
            y = (y - self.ym) / self.ys
        torch.manual_seed(self.seed)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.h), torch.nn.Tanh(), torch.nn.Linear(self.h, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=self.alpha)
        lossf = (lambda z, t: torch.nn.functional.binary_cross_entropy_with_logits(z, t)) if self.clf else (lambda z, t: ((z - t) ** 2).mean())
        best, best_sd, bad = np.inf, None, 0
        bs = 256
        for ep in range(self.it):
            net.train()
            idx = tr[torch.randperm(len(tr), generator=g).numpy()]
            for i in range(0, len(idx), bs):
                j = idx[i:i + bs]
                opt.zero_grad(); l = lossf(net(X[j])[:, 0], y[j]); l.backward(); opt.step()
            with torch.no_grad():
                lv = float(lossf(net(X[va])[:, 0], y[va]))
            if lv < best - 1e-4:
                best, best_sd, bad = lv, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 10:
                    break
        net.load_state_dict(best_sd)
        self.net = net.eval()
        return self

    def _out(self, X):
        with torch.no_grad():
            return self.net(torch.tensor(X, dtype=torch.float32))[:, 0].numpy().astype(np.float64)


class MLPClassifier(_MLP):
    def __init__(self, **k):
        super().__init__(clf=True, **k)

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-self._out(X)))
        return np.stack([1 - p, p], 1)


class MLPRegressor(_MLP):
    def __init__(self, **k):
        super().__init__(clf=False, **k)

    def predict(self, X):
        return self._out(X) * self.ys + self.ym


def roc_auc_score(y, s):
    y = np.asarray(y).astype(bool); s = np.asarray(s, float)
    r = np.argsort(np.argsort(s, kind="mergesort"), kind="mergesort") + 1.0
    # average ranks for ties
    order = np.argsort(s, kind="mergesort"); ss = s[order]; rr = np.arange(1, len(s) + 1, dtype=float)
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        rr[i:j + 1] = (i + j + 2) / 2.0
        i = j + 1
    r = np.empty(len(s)); r[order] = rr
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def r2_score(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
