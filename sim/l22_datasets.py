"""Lesson 22. Comparing data sets: a test, and carrying labels from one to another."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import itertools

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from otutil import Numbers, hist, run_snippet, table

num = Numbers("l22")
print(run_snippet("two_samples"))

# ---- how often do four tests notice a change? ten coordinates, 60 records in each group
rng = np.random.default_rng(2201)
n, d, REPS, PERM = 60, 10, 400, 99
T = rng.standard_normal((100, d)); T /= np.linalg.norm(T, axis=1, keepdims=True)


def shape(rng, n):
    """Mean 0 and covariance I, but the first coordinate has two humps."""
    x = rng.standard_normal((n, d))
    x[:, 0] = np.where(rng.random(n) < 0.5, -1, 1) * 0.95 + np.sqrt(1 - 0.95**2) * x[:, 0]
    return x


def changed(kind, rng):
    x, y = rng.standard_normal((n, d)), rng.standard_normal((n, d))
    if kind == "shift": y[:, 0] += 0.9
    if kind == "spread": y *= 1.3
    if kind == "shape": y = shape(rng, n)
    return x, y


def values(pool, S, D, a, b):
    m = ((pool[a].mean(0) - pool[b].mean(0))**2).sum()
    s = np.mean((np.sort(S[a], axis=0) - np.sort(S[b], axis=0))**2)
    B = D[np.ix_(a, b)]; i, j = linear_sum_assignment(B)
    each = ((np.sort(pool[a], axis=0) - np.sort(pool[b], axis=0))**2).mean(0).max()     # the most changed reading
    return m, s, B[i, j].mean(), each


for kind, n in (("same", 60), ("shift", 60), ("spread", 60), ("shape", 60), ("shape", 300)):
    hits = np.zeros(4)
    for _ in range(REPS):
        x, y = changed(kind, rng)
        pool = np.vstack([x, y]); S = pool @ T.T; D = cdist(pool, pool, "sqeuclidean")
        seen = np.array(values(pool, S, D, np.arange(n), np.arange(n, 2 * n)))
        more = np.zeros(4)
        for _ in range(PERM):
            p = rng.permutation(2 * n)
            more += np.array(values(pool, S, D, p[:n], p[n:])) >= seen
        hits += (1 + more) / (PERM + 1) <= 0.05
    for t, h in zip(("mean", "sliced", "exact", "each"), hits):
        num.set(f"{kind if n == 60 else 'large'}.{t}", 100 * h / REPS, ".0f")
        if n == 300 and t == "each": num.set("large.eachn", int(h), "d")
    print(kind, n, "alarms out of", REPS, hits)
n = 60

# ---- seven patients, before and after: every labelling, paired and (wrongly) unpaired
before, after = np.array([51, 60, 44, 72, 55, 49, 64]), np.array([59, 63, 56, 71, 65, 56, 69])          # in tenths
change = after - before
paired = [abs(np.dot(s, change)) for s in itertools.product((1, -1), repeat=7)]
both = np.r_[before, after]; total = both.sum()
single = [abs(total - 2 * both[list(s)].sum()) for s in itertools.combinations(range(14), 7)]
print("paired", np.sum(np.array(paired) >= abs(change.sum())), "of", len(paired), " unpaired", np.sum(np.array(single) >= abs(change.sum())), "of", len(single))
num.set("seven.ind", 100 * np.mean(np.array(single) >= abs(change.sum())), ".0f")

# ---- one example of the test, for the figure
rng = np.random.default_rng(2202)
x, y = changed("spread", rng)
pool = np.vstack([x, y]); S = pool @ T.T
f = lambda a, b: d * np.mean((np.sort(S[a], axis=0) - np.sort(S[b], axis=0))**2)
seen = f(np.arange(n), np.arange(n, 2 * n))
c = np.array([f(*np.split(rng.permutation(2 * n), 2)) for _ in range(4999)])
hist("l22_null", c, 40, c.min(), max(c.max(), seen) * 1.02)
num.set("one.seen", seen, ".3f"); num.set("one.mean", c.mean(), ".3f"); num.set("one.p", (1 + (c >= seen).sum()) / 5000, ".3f")
print("null range", c.min(), c.max(), seen)


# ---- labels carried from an old instrument to a new one
def labelled(n, share, rng):
    lab = (rng.random(n) < share).astype(int)
    a = np.pi * rng.random(n)
    x = np.where(lab == 0, np.cos(a), 1 - np.cos(a)) - 0.5
    y = np.where(lab == 0, np.sin(a), 0.5 - np.sin(a)) - 0.25
    return np.c_[1.15 * x, 1.6 * y] + 0.12 * rng.standard_normal((n, 2)), lab


S = np.array([[0.9, 0.35], [0.35, 0.9]])
stretch = lambda x: x @ S + [0.8, -0.3] + 0.5 * np.c_[np.tanh(3 * x[:, 0]), 0 * x[:, 0]]     # slope of a convex function
turn = lambda x: np.c_[-x[:, 1], x[:, 0]] + [0.8, -0.3]                                      # a quarter turn


def root(S):
    w, V = np.linalg.eigh(S); return (V * np.sqrt(w)) @ V.T


def bell_map(x, y):
    r = root(np.cov(x.T)); ri = np.linalg.inv(r)
    A = ri @ root(r @ np.cov(y.T) @ r) @ ri
    return y.mean(0) + (x - x.mean(0)) @ A


def soft_map(x, y, eps, a=None):
    K = np.exp(-cdist(x, y, "sqeuclidean") / eps)
    a, b = np.full(len(x), 1 / len(x)) if a is None else a, np.full(len(y), 1 / len(y))
    v = np.ones(len(y))
    for _ in range(1500):
        u = a / (K @ v); v = b / (K.T @ u)
    P = u[:, None] * K * v
    return P @ y / P.sum(1, keepdims=True)


def accuracy(train, lab, test, truth, k=5):
    near = cKDTree(train).query(test, k)[1]
    ok = (lab[near].mean(1) > 0.5) == truth
    return ok.mean(), ok[truth == 0].mean(), ok[truth == 1].mean()                 # all, first condition, second condition


for tag, share, new in (("bal", 0.5, stretch), ("odd", 0.15, stretch), ("turn", 0.5, turn)):
    R = []
    rng = np.random.default_rng(2203)
    for rep in range(20):
        x, lx = labelled(300, 0.5, rng)
        y, ly = labelled(300, share, rng); y = new(y)
        test, lt = labelled(2000, share, rng); test = new(test)
        mix = lambda s: np.where(lx == 1, s / (lx == 1).sum(), (1 - s) / (lx == 0).sum())      # weights for a given mix
        maps = [x, bell_map(x, y), soft_map(x, y, 0.05), soft_map(x, y, 0.05, mix(share))]
        if tag == "odd": maps += [soft_map(x, y, 0.05, mix(0.30)), soft_map(x, y, 0.05, mix(0.05))]          # a wrong idea of the mix
        R.append([accuracy(z, lx, test, lt) for z in [new(x)] + maps])
        if rep == 0:
            for c in (0, 1):
                table(f"l22_{tag}_old{c}", x=x[lx == c, 0], y=x[lx == c, 1])
                table(f"l22_{tag}_moved{c}", x=maps[2][lx == c, 0], y=maps[2][lx == c, 1])
                table(f"l22_{tag}_new{c}", x=y[ly == c, 0], y=y[ly == c, 1])
    R = 100 * np.array(R)
    for k, t in enumerate(("ideal", "none", "bell", "soft", "known", "w30", "w05")[:R.shape[1]]):
        num.set(f"{tag}.{t}", R[:, k, 0].mean(), ".0f"); num.set(f"{tag}.{t}se", R[:, k, 0].std(ddof=1) / np.sqrt(20), ".1f")
        for c in (0, 1): num.set(f"{tag}.{t}.r{c}", R[:, k, 1 + c].mean(), ".0f")
        print(tag, t, R[:, k].mean(0).round(1), "se", (R[:, k].std(0, ddof=1) / np.sqrt(20)).round(1))
num.write()
