"""Lesson 10. Bell curves in the plane, and where their formula misleads."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from otutil import Numbers, run_snippet, table

num = Numbers("l10")
print(run_snippet("bell_distance"))


def root(M):
    w, V = np.linalg.eigh(M)
    return (V * np.sqrt(np.maximum(w, 0))) @ V.T


# ---- a path from one long thin bell curve to another, and the average of the two covariances
R = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
S0 = R(np.radians(15)) @ np.diag([1.0, 0.03]) @ R(np.radians(15)).T
S1 = R(np.radians(75)) @ np.diag([1.0, 0.03]) @ R(np.radians(75)).T
r = root(S0); ri = np.linalg.inv(r); A = ri @ root(r @ S1 @ r) @ ri
th = np.linspace(0, 2 * np.pi, 121)
c = np.c_[np.cos(th), np.sin(th)]
cols, mix = {}, {}
for k, t in enumerate(np.linspace(0, 1, 5)):
    M = (1 - t) * np.eye(2) + t * A
    S = M @ S0 @ M
    e = c @ root(S)
    cols[f"x{k}"], cols[f"y{k}"] = e[:, 0], e[:, 1]
    if k == 2:
        w = np.sqrt(np.linalg.eigvalsh(S)); num.set("mid.long", w[1], ".2f"); num.set("mid.short", w[0], ".2f")
    S = (1 - t) * S0 + t * S1
    e = c @ root(S)
    mix[f"x{k}"], mix[f"y{k}"] = e[:, 0], e[:, 1]
    if k == 2:
        w = np.sqrt(np.linalg.eigvalsh(S)); num.set("mix.long", w[1], ".2f"); num.set("mix.short", w[0], ".2f")
table("l10_path", **cols); table("l10_mix", **mix)
num.set("path.w2", np.sqrt(np.trace(S0 + S1 - 2 * root(r @ S1 @ r))), ".2f")
num.set("ends.short", np.sqrt(0.03), ".2f")

# ---- the worked 2 x 2 example of the text
P, Q = np.array([[4., 0], [0, 1]]), np.array([[2., 1], [1, 2]])
val = np.trace(P) + np.trace(Q) - 2 * np.sqrt(np.trace(P @ Q) + 2 * np.sqrt(np.linalg.det(P) * np.linalg.det(Q)))
num.set("ex.shape", val, ".3f"); num.set("ex.total", val + 10, ".3f")

# ---- a ring with the same mean and covariance as the standard bell curve
rng = np.random.default_rng(1001)
n = 400
x = rng.standard_normal((n, 2))
a = 2 * np.pi * rng.random(n)
y = np.sqrt(2) * np.c_[np.cos(a), np.sin(a)]
table("l10_ring", x=x[:, 0], y=x[:, 1], u=y[:, 0], v=y[:, 1])
sx, sy = np.cov(x.T, bias=True), np.cov(y.T, bias=True); rx = root(sx)
num.set("ring.fit", ((x.mean(0) - y.mean(0))**2).sum() + np.trace(sx + sy - 2 * root(rx @ sy @ rx)), ".3f")
c = cdist(x, y, "sqeuclidean"); num.set("ring.emp", np.sqrt(c[linear_sum_assignment(c)].mean()), ".2f")
z = rng.standard_normal((1000000, 2))
num.set("ring.w2sq", ((np.hypot(z[:, 0], z[:, 1]) - np.sqrt(2))**2).mean(), ".3f")
num.set("ring.exact", 4 - 2 * np.sqrt(np.pi), ".3f"); num.set("ring.w2", np.sqrt(4 - 2 * np.sqrt(np.pi)), ".2f")
num.write()
