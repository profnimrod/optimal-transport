"""Lesson 12. Improving a plan by loops, and the auction."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from otutil import Numbers, grouped, run_snippet, table

num = Numbers("l12")
out = run_snippet("auction"); print(out)
num.set("auc.bound", out.split("eps = 0.004")[1].split("at least ")[1].split(",")[0])
C = np.array([[1, 3, 4], [2, 8, 6], [7, 9, 5]])
plans = [np.array([[4, 1, 0], [0, 2, 1], [0, 0, 2]]), np.array([[2, 3, 0], [2, 0, 1], [0, 0, 2]]), np.array([[1, 3, 1], [3, 0, 0], [0, 0, 2]])]
for k, P in enumerate(plans):
    f, g = [0, None, None], [None] * 3                   # prices from the journeys in use
    for _ in range(6):
        for i in range(3):
            for j in range(3):
                if P[i, j] > 0:
                    if f[i] is not None and g[j] is None: g[j] = C[i, j] - f[i]
                    if g[j] is not None and f[i] is None: f[i] = C[i, j] - g[j]
    f, g = np.array(f), np.array(g)
    print("cost", (P * C).sum(), "f", f, "g", g, "slack", (C - f[:, None] - g).tolist())
    num.set(f"cost{k}", int((P * C).sum()), "d")
for n in (1000, 10000, 100000):
    b = 8.0 * n * n
    num.set(f"mem{n}", f"{b / 1e6:.0f} MB" if b < 1e9 else f"{b / 1e9:.1f} GB" if b < 1e10 else f"{b / 1e9:.0f} GB")
num.write()
