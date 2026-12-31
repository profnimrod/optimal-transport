"""Lesson 14. Numerical limits, speed of convergence, and the bias of the blurred cost."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from scipy.optimize import minimize_scalar
from otutil import Numbers, grouped, run_snippet, table

num = Numbers("l14")
print(run_snippet("sinkhorn_log"))
x = np.linspace(0, 1, 50)
a = np.full(50, 1 / 50); b = (1 + x) / np.sum(1 + x)
C = (x[:, None] - x)**2
# exact cost by merging the two sorted lists
i = j = 0; ra, rb, tot = a[0], b[0], 0.0
while i < 50 and j < 50:
    q = min(ra, rb); tot += q * C[i, j]; ra -= q; rb -= q
    if ra <= 1e-15: i += 1; ra = a[i] if i < 50 else 0
    if rb <= 1e-15: j += 1; rb = b[j] if j < 50 else 0
num.set("exact", tot, ".5f")
num.set("under", f"{100 * np.mean(np.exp(-C / 0.0005) == 0):.0f}")


def softmin(M, e, ax):
    m = M.min(axis=ax, keepdims=True)
    return m.squeeze(ax) - e * np.log(np.exp((m - M) / e).sum(axis=ax))


def solve(p, q, D, e, tol=1e-9, most=100000):
    """Prices for the cost <P, D> + e KL(P | p q); returns that cost."""
    f, g = np.zeros(len(p)), np.zeros(len(q)); lp, lq = np.log(p), np.log(q)
    for k in range(most):
        f0 = f
        f = softmin(D - g - e * lq, e, 1)
        g = softmin(D - f[:, None] - e * lp[:, None], e, 0)
        if np.abs(f - f0).max() < tol:
            break
    return f @ p + g @ q


# ---- how the blurred cost sees N(0, s^2) from N(0, 1), on a grid; squared distance
z = np.linspace(-6, 6, 121)
N = lambda s: (lambda w: w / w.sum())(np.exp(-z**2 / (2 * s * s)) + 1e-30)
D = (z[:, None] - z)**2
S = np.linspace(0.3, 1.7, 29)
E = 1.0
p = N(1.0); pp = solve(p, p, D, E)
raw = np.array([solve(p, N(s), D, E) for s in S])
own = np.array([solve(N(s), N(s), D, E) for s in S])
table("l14_bias", s=S, raw=raw, div=raw - 0.5 * own - 0.5 * pp, true=(S - 1)**2)
low = minimize_scalar(lambda s: solve(p, N(s), D, E), bounds=(0.5, 0.9), method="bounded")
print("lowest point of the blurred cost", low.x, "formula", np.sqrt(1 - E / 2))
num.set("bias.smin", low.x, ".2f"); num.set("bias.self", pp, ".2f"); num.set("bias.min", low.fun, ".2f")
num.set("bias.dmin", S[np.argmin(raw - 0.5 * own)], ".2f")

# ---- one small problem, all the way through: places 0 and 1, eps = 1
p, q = np.array([0.75, 0.25]), np.array([0.5, 0.5]); T = np.array([[0.0, 1.0], [1.0, 0.0]])


def costs(p, q, e=1.0):
    K = np.exp(-T / e); v = np.ones(2); res = []
    for _ in range(200):
        u = p / (K @ v); v = q / (K.T @ u); P = u[:, None] * K * v; res.append(np.abs(P.sum(1) - p).sum())
    travel = (P * T).sum()
    return P, res, travel, travel + e * (P * np.log(P / np.outer(p, q))).sum()


P, res, travel, ot = costs(p, q); _, _, travelq, otq = costs(q, q); otp = costs(p, p)[3]
print("rows after each round", np.round(res[:6], 5)); num.set("one.res2", res[1], ".4f"); num.set("one.res5", res[4], ".5f")
for i in (0, 1):
    for j in (0, 1): num.set(f"one.p{i + 1}{j + 1}", P[i, j], ".4f")
num.set("one.travel", travel, ".3f"); num.set("one.travelqq", travelq, ".3f"); num.set("one.ot", ot, ".3f"); num.set("one.otqq", otq, ".3f")
num.set("one.div", ot - otp / 2 - otq / 2, ".3f")
num.set("one.div005", costs(p, q, 0.05)[3] - costs(p, p, 0.05)[3] / 2 - costs(q, q, 0.05)[3] / 2, ".3f")

# ---- rounds needed, starting from nothing and starting from the prices of a larger eps
def rounds(e, f, g, tol=1e-4):
    for k in range(1, 400001):
        f = softmin(C - g, e, 1) + e * np.log(a)
        g = softmin(C - f[:, None], e, 0) + e * np.log(b)
        if np.abs(np.exp((f[:, None] + g - C) / e).sum(1) - a).sum() < tol:
            return k, f, g
f, g = np.zeros(50), np.zeros(50); total = 0
eps = [0.1, 0.03, 0.01, 0.003, 0.001]
for k, e in enumerate(eps, start=1):
    cold, _, _ = rounds(e, np.zeros(50), np.zeros(50))
    warm, f, g = rounds(e, f, g); total += warm
    num.set(f"cold{k}", grouped(cold)); num.set(f"warm{k}", grouped(warm))
num.set("warmtotal", grouped(total))
num.write()
