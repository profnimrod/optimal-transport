"""Lesson 15. Averages of shapes."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from scipy.optimize import brentq
from otutil import Numbers, heat, run_snippet

num = Numbers("l15")
print(run_snippet("average_shapes"))
n = 100
g = (np.arange(n) + 0.5) / n
X, Y = np.meshgrid(g, g)
r = np.hypot(X - 0.5, Y - 0.5); dx, dy = abs(X - 0.5), abs(Y - 0.5)
ring = (r > 0.25) & (r < 0.36)
cross = (np.minimum(dx, dy) < 0.065) & (np.maximum(dx, dy) < 0.38)
two = (np.hypot(X - 0.27, Y - 0.5) < 0.15) | (np.hypot(X - 0.73, Y - 0.5) < 0.15)
norm = lambda p: p / p.sum()
S = [norm(p * 1.0) for p in (ring, cross, two)]


def average(shapes, weights, eps, rounds=400):
    k = np.exp(-(g[:, None] - g)**2 / eps)
    blur = lambda P: k @ P @ k + 1e-300
    v = [np.ones((n, n)) for _ in shapes]
    for _ in range(rounds):
        back = [blur(p / blur(w)) for p, w in zip(shapes, v)]
        q = np.exp(sum(t * np.log(b) for t, b in zip(weights, back)))
        v = [q / b for b in back]
    return q


top = 1 / ring.sum() * 1.0
for k, t in enumerate((0, 0.25, 0.5, 0.75, 1)):
    q = S[0] if t == 0 else S[1] if t == 1 else average(S[:2], [1 - t, t], 0.0015)
    heat(f"l15_ot{k}", q, power=0.8, scale=3); heat(f"l15_px{k}", (1 - t) * S[0] + t * S[1], power=0.8, scale=3)
    print(t, q.sum())
third = average(S, [1 / 3] * 3, 0.0015)
heat("l15_three", third, power=0.8, scale=3)
for k, s in enumerate(S):
    heat(f"l15_s{k}", s, power=0.8, scale=3)
heat("l15_threepx", sum(S) / 3, power=0.8, scale=3)
# ---- a check with a known answer: two round bell curves, and the blur that eps adds
B = lambda c, s: norm(np.exp(-((X - c[0])**2 + (Y - c[1])**2) / (2 * s * s)))
P = [B((0.35, 0.4), 0.05), B((0.65, 0.6), 0.09)]
for k, e in enumerate((0.01, 0.003, 0.001), start=1):
    q = average(P, [0.5, 0.5], e, 1500)
    mx = (q * X).sum() / q.sum(); sx = np.sqrt((q * (X - mx)**2).sum() / q.sum())
    num.set(f"chk.m{k}", mx, ".3f"); num.set(f"chk.s{k}", sx, ".4f")
    v = brentq(lambda v: 4 * v - e - 0.5 * sum(np.sqrt(e * e + 16 * s * s * v) for s in (0.05, 0.09)), 1e-6, 1)
    num.set(f"chk.f{k}", np.sqrt(v), ".4f"); num.set(f"chk.r{k}", np.sqrt(0.07**2 + e / 2), ".4f"); print(e, sx, np.sqrt(v))
num.write()
