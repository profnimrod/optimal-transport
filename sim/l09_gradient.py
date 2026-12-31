"""Lesson 9. Best pairings in the plane, crossings, and the tilted-ellipse example."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from otutil import Numbers, table

num = Numbers("l09")
rng = np.random.default_rng(901)
n = 200
x = rng.standard_normal((n, 2)) * 0.55
th = 2 * np.pi * rng.random(n)
y = np.c_[np.cos(th), np.sin(th)] * (1.8 + 0.12 * rng.standard_normal(n))[:, None] + [3.6, 0.4]


def crossings(x, y):
    """Number of pairs of journeys whose straight segments cross."""
    d = y - x
    i, j = np.triu_indices(len(x), 1)
    side = lambda o, e, p: (e[:, 0] * (p - o)[:, 1] - e[:, 1] * (p - o)[:, 0])
    a = side(x[i], d[i], x[j]) * side(x[i], d[i], y[j])
    b = side(x[j], d[j], x[i]) * side(x[j], d[j], y[i])
    return int(((a < 0) & (b < 0)).sum())


D2 = cdist(x, y, "sqeuclidean")
s = linear_sum_assignment(D2)[1]
d = linear_sum_assignment(np.sqrt(D2))[1]
r = rng.permutation(n)
num.set("pairs", f"{n * (n - 1) // 2:,}".replace(",", "\\,"))
for tag, p in (("sq", s), ("dist", d), ("rand", r)):
    num.set(f"{tag}.cross", crossings(x, y[p]), "d")
    num.set(f"{tag}.msq", D2[np.arange(n), p].mean(), ".2f")
    num.set(f"{tag}.md", np.sqrt(D2[np.arange(n), p]).mean(), ".3f")
table("l09_match", x=x[:, 0], y=x[:, 1], u=y[s, 0], v=y[s, 1])
table("l09_random", x=x[:, 0], y=x[:, 1], u=y[r, 0], v=y[r, 1])
i, j = np.triu_indices(n, 1)
num.set("sq.mono", int((((x[i] - x[j]) * (y[s][i] - y[s][j])).sum(1) < -1e-12).sum()), "d")
num.set("rand.mono", f"{100 * np.mean(((x[i] - x[j]) * (y[r][i] - y[r][j])).sum(1) < 0):.0f}")

# ---- an ellipse turned through a right angle: turn it, or stretch it?
z = rng.standard_normal((400000, 2)) * [2, 1]
turn = np.c_[-z[:, 1], z[:, 0]]
stretch = z * [0.5, 2]
num.set("ell.turn", ((z - turn)**2).sum(1).mean(), ".2f"); num.set("ell.stretch", ((z - stretch)**2).sum(1).mean(), ".2f")
num.set("ell.v1", np.cov(stretch.T)[0, 0], ".2f"); num.set("ell.v2", np.cov(stretch.T)[1, 1], ".2f")
k = 260
table("l09_ellipse", x=z[:k, 0], y=z[:k, 1], tx=turn[:k, 0], ty=turn[:k, 1], sx=stretch[:k, 0], sy=stretch[:k, 1])
num.write()
