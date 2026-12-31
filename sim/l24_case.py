"""Lesson 24. One case from beginning to end: is the pump behaving as usual?"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from scipy.signal import lfilter
from otutil import Numbers

num = Numbers("l24")
MINUTES, SHIFTS, FACTOR, REPS = 480, 21, 2.5, 400
CENTRE, BETWEEN, WITHIN, LINK = np.array([2.8, 61.0, 410.0]), np.array([0.05, 0.15, 1.0]), np.array([0.25, 0.60, 4.0]), 0.9


def shifts(rng, factor):
    """21 shifts of 480 rows.  Each shift has its own level, and each reading is much like the one before
    (correlation LINK from minute to minute).  In the last shift the vibration is rougher: its standard deviation is `factor` times as large."""
    e = rng.standard_normal((SHIFTS, MINUTES, 3)) * np.sqrt(1 - LINK**2)
    e[:, 0] /= np.sqrt(1 - LINK**2)
    e = lfilter([1.0], [1.0, -LINK], e, axis=1)
    e[-1, :, 0] += np.sqrt(factor**2 - 1) * rng.standard_normal(MINUTES)           # rougher from minute to minute
    return CENTRE + BETWEEN * rng.standard_normal((SHIFTS, 1, 3)) + WITHIN * e


def directions(rng, k):
    T = rng.standard_normal((k, 3)); return T / np.linalg.norm(T, axis=1, keepdims=True)


def from_the_rest(S, r):
    """Average cost between each shift and each of the others, for every column; S is shifts x minutes x columns."""
    S = np.sort(S, axis=1)
    if r == 1: return np.array([np.abs(S - S[i]).mean(1).sum(0) for i in range(SHIFTS)]) / (SHIFTS - 1)
    total, square = S.sum(0), (S**2).mean(1)                           # expand the squares: much faster than all pairs
    return (SHIFTS * square - 2 * (S * total).mean(1) + square.sum(0)) / (SHIFTS - 1)


def scaled(X):
    old = X[:-1].reshape(-1, 3); return (X - old.mean(0)) / old.std(0)


rank = lambda d: int(np.sum(d >= d[-1]))                              # 1 means the most unusual of the 21
T = directions(np.random.default_rng(2401), 100)
X = shifts(np.random.default_rng(2402), FACTOR)
d = 3 * from_the_rest(scaled(X) @ T.T, 2).mean(1)
print("squared sliced distances", d.round(3), "rank", rank(d))
num.set("case.new", d[-1], ".2f"); num.set("case.lo", d[:-1].min(), ".2f"); num.set("case.hi", d[:-1].max(), ".2f"); num.set("case.rank", rank(d), "d")
w = from_the_rest(X, 1)
for j, (c, f) in enumerate((("v", ".2f"), ("t", ".2f"), ("p", ".1f"))):
    num.set(f"case.{c}", w[-1, j], f); num.set(f"case.{c}lo", w[:-1, j].min(), f); num.set(f"case.{c}hi", w[:-1, j].max(), f); num.set(f"case.{c}rank", rank(w[:, j]), "d")
m = X[:, :, 0].mean(1); num.set("case.mean", m[-1], ".2f"); num.set("case.meanlo", m[:-1].min(), ".2f"); num.set("case.meanhi", m[:-1].max(), ".2f")
for k in (50, 200): print(k, "directions: rank", rank(3 * from_the_rest(scaled(X) @ directions(np.random.default_rng(2403 + k), k).T, 2).mean(1)))

# ---- how often does the new shift come out as the most unusual, when nothing has changed and when something has?
top = {1.0: 0, 2.0: 0, FACTOR: 0}
for f in top:
    rng = np.random.default_rng([2404, int(10 * f)])
    for _ in range(REPS):
        top[f] += rank(from_the_rest(scaled(shifts(rng, f)) @ T.T, 2).mean(1)) == 1
print("most unusual, out of", REPS, top)
num.set("case.reps", REPS, "d"); num.set("case.false", top[1.0], "d"); num.set("case.power2", top[2.0], "d"); num.set("case.power", top[FACTOR], "d")

# ---- the wrong test: two ordinary shifts, with the single minutes shuffled
rng = np.random.default_rng(2405); low = 0
gap = lambda a, b: np.mean((np.sort(a, axis=0) - np.sort(b, axis=0))**2)
for _ in range(200):
    Z = scaled(shifts(rng, 1.0)); S = np.vstack([Z[0], Z[1]]) @ T.T
    seen = gap(S[:MINUTES], S[MINUTES:])
    more = sum(gap(S[p[:MINUTES]], S[p[MINUTES:]]) >= seen for p in (rng.permutation(2 * MINUTES) for _ in range(99)))
    low += (1 + more) / 100 <= 0.05
print("ordinary pairs flagged when minutes are shuffled:", low, "of 200"); num.set("case.naive", 100 * low / 200, ".0f")
num.write()
