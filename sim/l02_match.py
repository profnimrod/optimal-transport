"""Lesson 2. Assignments and transport tables."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import itertools
import math

import numpy as np
from scipy.optimize import linprog
from otutil import Numbers, run_snippet, sci

num = Numbers("l02")
print(run_snippet("assign"))
num.set("fact20", sci(float(math.factorial(20)))); num.set("fact50", sci(float(math.factorial(50))))
num.set("years20", f"{math.factorial(20) / 1e9 / 3.156e7:.0f}")

# ---- the bakeries: 5, 3, 2 trays to 4, 3, 3
a, b = np.array([5, 3, 2]), np.array([4, 3, 3])
C = np.array([[1, 3, 4], [2, 8, 6], [7, 9, 5]])


def best(a, b, C):
    m, n = C.shape
    A = np.zeros((m + n, m * n))
    for i in range(m):
        A[i, i * n:(i + 1) * n] = 1
    for j in range(n):
        A[m + j, j::n] = 1
    r = linprog(C.ravel(), A_eq=A, b_eq=np.r_[a, b], method="highs")
    return r.fun, r.x.reshape(m, n)


v, P = best(a, b, C)
print(v, P)
num.set("bak.best", v, ".0f")
num.set("bak.even", (np.outer(a, b) / 10 * C).sum(), ".1f")
# every whole-number plan: how many are there, and what do they cost?
costs = []
for p11, p12, p21, p22 in itertools.product(range(6), repeat=4):
    Q = np.array([[p11, p12, 5 - p11 - p12], [p21, p22, 3 - p21 - p22], [0, 0, 0]])
    Q[2] = b - Q[0] - Q[1]
    if (Q >= 0).all():
        costs.append((Q * C).sum())
costs = np.array(costs)
num.set("bak.count", len(costs), "d"); num.set("bak.max", int(costs.max()), "d")
num.set("bak.nbest", int((costs == costs.min()).sum()), "d")
assert costs.min() == round(v)
num.write()
