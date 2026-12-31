"""Title page. A heap of sand is carried to two moons along the cheapest straight paths."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from otnet import moons
from otutil import table

rng = np.random.default_rng(2400)
n = 1400
a = np.empty((0, 2))
while len(a) < n:                                       # points spread evenly under a rounded heap
    q = np.c_[rng.uniform(-2.2, 2.2, 4 * n), rng.uniform(0, 2.3, 4 * n)]
    a = np.vstack([a, q[q[:, 1] < 2.2 * np.exp(-(q[:, 0] / 1.05)**2)]])
a = a[:n] - [0, 1.0]
b = np.asarray(moons(n, rng), float)
i, j = linear_sum_assignment(cdist(a, b, "sqeuclidean"))
table("title_motif", x=a[i, 0], y=a[i, 1], u=b[j, 0], v=b[j, 1])
print("root-mean-square distance", np.sqrt(((a[i] - b[j])**2).sum(1).mean()))
