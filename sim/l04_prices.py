"""Lesson 4. Prices for the bakeries, and what they say about a change of supply."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from scipy.optimize import linprog
from otutil import Numbers, table

num = Numbers("l04")
C = np.array([[1, 3, 4], [2, 8, 6], [7, 9, 5]], float)


def best(a, b):
    A = np.zeros((6, 9))
    for i in range(3):
        A[i, 3 * i:3 * i + 3] = 1
        A[3 + i, i::3] = 1
    r = linprog(C.ravel(), A_eq=A, b_eq=np.r_[a, b], method="highs")
    return r.fun, r.x.reshape(3, 3)


f, g = np.array([0, 1, 1]), np.array([1, 3, 4])
a, b = np.array([5, 3, 2]), np.array([4, 3, 3])
assert ((f[:, None] + g) <= C).all() and f @ a + g @ b == 30 and round(best(a, b)[0]) == 30
s = np.linspace(-5, 3, 161)                        # trays of baking moved from B to A
v = np.array([best([5 + t, 3 - t, 2], b)[0] for t in s])
table("l04_shift", s=s, v=v)
slope = np.diff(v) / np.diff(s)
brk = s[1:-1][np.abs(np.diff(slope)) > 1e-6]
print("slopes", np.unique(np.round(slope, 6)), "breaks", np.round(brk, 3))
for t in (-2, -1, 0, 1, 2, 3):
    num.set(f"shift.{'m' if t < 0 else 'p'}{abs(t)}", best([5 + t, 3 - t, 2], b)[0], ".0f")
# a timid carrier: a second set of prices that is allowed but not best
f2, g2 = np.array([0, 1, 1]), np.array([1, 2, 3])
assert ((f2[:, None] + g2) <= C).all()
num.set("timid", int(f2 @ a + g2 @ b), "d")
num.write()
