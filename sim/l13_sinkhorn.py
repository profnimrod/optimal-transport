"""Lesson 13. Blurred plans and the Sinkhorn method."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from otutil import Numbers, heat, run_snippet, table

num = Numbers("l13")
print(run_snippet("sinkhorn"))
# ---- the first few rounds by hand, eps = 1, on the bakeries
a, b = np.array([5., 3., 2.]), np.array([4., 3., 3.])
C = np.array([[1., 3., 4.], [2., 8., 6.], [7., 9., 5.]])
K = np.exp(-C); v = np.ones(3); err = []
for k in range(60):
    u = a / (K @ v); err.append(np.abs((u[:, None] * K * v).sum(0) - b).sum()); v = b / (K.T @ u)
table("l13_err", k=np.arange(1, 61), e=np.maximum(err, 1e-16))
print(np.array(err)[:10])
num.set("err1", err[0], ".2f"); num.set("err5", err[4], ".3f"); num.set("err10", err[9], ".4f")
for e in (5.0, 1.0, 0.25, 0.1):
    K = np.exp(-C / e); v = np.ones(3)
    for _ in range(20000):
        u = a / (K @ v); v = b / (K.T @ u)
    P = u[:, None] * K * v
    num.set(f"cost{str(e).replace('.', '')}", (P * C).sum(), ".2f")

# ---- the same problem in pence with the blur left at 1: two entries of K are rounded to zero
K = np.exp(-100 * C); v = np.ones(3); print("entries lost", (K == 0).sum())
for k in range(1, 1001):
    u = a / (K @ v); v = b / (K.T @ u)
    if k in (500, 1000):
        P = u[:, None] * K * v; e = np.abs(P.sum(1) - a).sum(); num.set(f"pence{k}", e, ".2f"); print(k, e, (P * C * 100).sum())

# ---- the pile and the hole of Lesson 1 on a grid of 200 points, squared distance
g = np.linspace(0, 10, 201)[:-1] + 0.025
p = np.where(np.abs(g - 2.4) < 1.9, np.cos((g - 2.4) * np.pi / 3.8)**2, 0) + 1e-12
q = 0.55 * np.exp(-(g - 6.4)**2 / (2 * 0.45**2)) + 0.75 * np.exp(-(g - 8.3)**2 / (2 * 0.5**2)) + 1e-12
p /= p.sum(); q /= q.sum()
D = (g[:, None] - g)**2
lse = lambda M, ax: (lambda m: m.squeeze(ax) + np.log(np.exp(M - m).sum(ax)))(M.max(ax, keepdims=True))
for tag, e in (("a", 5.0), ("b", 0.5), ("c", 0.05)):
    f = np.zeros(200); h = np.zeros(200)
    for _ in range(3000):
        f = -e * lse((h - D) / e + np.log(q), 1)
        h = -e * lse((f[:, None] - D) / e + np.log(p)[:, None], 0)
    P = np.exp((f[:, None] + h - D) / e) * p[:, None] * q
    cost = (P * D).sum(); num.set(f"sand.{tag}", cost, ".2f")
    ii = (g > 0.4) & (g < 4.4); jj = (g > 5) & (g < 10)
    heat(f"l13_plan_{tag}", P[np.ix_(ii, jj)].T[::-1], power=0.6)
F, G = np.cumsum(p), np.cumsum(q)
w = (np.arange(100000) + 0.5) / 100000
num.set("sand.exact", np.mean((np.interp(w, F, g) - np.interp(w, G, g))**2), ".2f")

# ---- two suppliers, two customers: a sharp plan jumps, a blurred one slides
d = np.linspace(-3, 3, 241)
table("l13_jump", d=d, sharp=np.where(d < 0, 0.5, 0.0), a=0.5 / (1 + np.exp(d / 2.0)), b=0.5 / (1 + np.exp(d / 0.5)))
num.write()
