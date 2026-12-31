"""Lesson 17. When the totals differ, and when a few points should be left alone."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from scipy.optimize import linear_sum_assignment, linprog
from scipy.spatial.distance import cdist
from otutil import Numbers, mean_se, run_snippet, table

num = Numbers("l17")
print(run_snippet("unequal"))


def best(a, b, C):
    m, n = C.shape
    A = np.zeros((m + n, m * n))
    for i in range(m): A[i, i * n:(i + 1) * n] = 1
    for j in range(n): A[m + j, j::n] = 1
    r = linprog(C.ravel(), A_eq=A, b_eq=np.r_[a, b], method="highs")
    return r.fun, r.x.reshape(m, n)


# ---- the bakeries bake 12 trays for 10 orders: a fourth cafe that takes the surplus for nothing
C = np.array([[1, 3, 4, 0], [2, 8, 6, 0], [7, 9, 5, 0]], float)
v, P = best([5, 4, 3], [4, 3, 3, 2], C); print(v, P)
num.set("spare", v, ".0f")
v, P = best([6, 4, 2], [4, 3, 3, 2], C); print(v, P)
num.set("spareA", v, ".0f")
# ---- a penalty of lam for each tray not sent and each order not met: the bakeries again
C0 = np.array([[1, 3, 4], [2, 8, 6], [7, 9, 5]], float)
for lam in (1.0, 2.4, 3.0):
    big = np.zeros((4, 4)); big[:3, :3] = C0; big[:3, 3] = lam; big[3, :3] = lam
    v, P = best([5, 3, 2, 10], [4, 3, 3, 10], big)
    num.set(f"pen{str(lam).replace('.', '')}.sent", P[:3, :3].sum(), ".0f"); num.set(f"pen{str(lam).replace('.', '')}.cost", v, ".1f")
    print(lam, v, P.round(2).tolist())

# ---- estimating a shift when some of the points are strays
rng = np.random.default_rng(1701)
true = np.array([2.0, 0.5])


def shifts(rng, n=100, bad=8, lam=4.5**0.5):
    x = rng.standard_normal((n, 2)) * 0.6
    y = rng.standard_normal((n, 2)) * 0.6 + true                        # a fresh sample, not a moved copy
    x[:bad] = rng.standard_normal((bad, 2)) * 0.3 + [0.0, 5.0]          # strays on one side only
    D = cdist(x, y, "sqeuclidean")
    i, j = linear_sum_assignment(D)
    full = (y[j] - x[i]).mean(0)
    B = np.zeros((2 * n, 2 * n)); B[:n, :n] = D; B[:n, n:] = lam**2; B[n:, :n] = lam**2
    k, l = linear_sum_assignment(B)
    ok = (k < n) & (l < n)
    part = (y[l[ok]] - x[k[ok]]).mean(0)
    return x, y, j, k[ok], l[ok], full, part


x, y, j, ki, li, full, part = shifts(rng)
left = np.ones(100); left[ki] = 0
table("l17_full", x=x[:, 0], y=x[:, 1], u=y[j, 0], v=y[j, 1])
table("l17_part", x=x[ki, 0], y=x[ki, 1], u=y[li, 0], v=y[li, 1])
table("l17_left", x=x[left > 0, 0], y=x[left > 0, 1])
un = np.ones(100); un[li] = 0; table("l17_leftb", x=y[un > 0, 0], y=y[un > 0, 1])
rng = np.random.default_rng(1702)
BAD = 8                                                                 # the first eight points of p are the strays


def experiment(rng, copy=False):
    """Two samples: the second is fresh (or, if copy is true, the first one moved by `true`)."""
    p = rng.standard_normal((100, 2)) * 0.6
    q = p + true if copy else rng.standard_normal((100, 2)) * 0.6 + true
    p[:BAD] = rng.standard_normal((BAD, 2)) * 0.3 + [0.0, 5.0]
    return p, q


def matched(p, q, longest):
    """Average displacement when a journey longer than `longest` is never worth making; which points were used."""
    D = cdist(p, q, "sqeuclidean")
    n = len(p)
    if np.isinf(longest):
        k, l = linear_sum_assignment(D)
    else:
        B = np.zeros((2 * n, 2 * n)); B[:n, :n] = D; B[:n, n:] = B[n:, :n] = longest**2 / 2
        k, l = linear_sum_assignment(B)
        ok = (k < n) & (l < n); k, l = k[ok], l[ok]
    return (q[l] - p[k]).mean(0), k


def repeated(p, q, longest, times=8):
    """Match, move p by the average displacement found, and match again."""
    s = np.zeros(2)
    for _ in range(times):
        d, k = matched(p + s, q, longest)
        s = s + d
    return s, k


def summary(fn, longest, data):
    """Shift found, points matched, strays matched, and distance from the truth, one row for each experiment."""
    R = [fn(p, q, longest) for p, q in data]
    return np.array([[*s, len(k), np.sum(k < BAD), np.hypot(*(s - true))] for s, k in R])


data = [experiment(rng) for _ in range(200)]
copies = [experiment(np.random.default_rng([1703, k]), copy=True) for k in range(200)]
raw = {}
for tag, fn, longest, sets in (("full", matched, np.inf, data), ("long", matched, 4.0, data), ("short", matched, 3.0, data),
                               ("rep", repeated, 3.0, data), ("copy", repeated, 3.0, copies)):
    R = raw[tag] = summary(fn, longest, sets)
    for c, n in ((0, "x"), (1, "y")):
        m, se = mean_se(R[:, c]); num.set(f"{tag}.{n}", m, ".2f"); num.set(f"{tag}.{n}se", se, ".3f")
    num.set(f"{tag}.used", R[:, 2].mean(), ".1f"); num.set(f"{tag}.usedse", mean_se(R[:, 2])[1], ".2f")
    num.set(f"{tag}.bad", R[:, 3].mean(), ".1f"); num.set(f"{tag}.any", 100 * np.mean(R[:, 3] > 0), ".0f")
    num.set(f"{tag}.rms", np.sqrt(np.mean(R[:, 4]**2)), ".2f")
    print(tag, "mean shift", R[:, :2].mean(0).round(4), "matched", R[:, 2].mean(), "strays", R[:, 3].mean(), "experiments with a stray", np.sum(R[:, 3] > 0))
# ---- the same for a range of limits
some = data[:100]; num.set("lim.reps", len(some), "d")
limits = np.array([1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7])
cols = {}
for tag, fn in (("one", matched), ("rep", repeated)):
    S = [summary(fn, L, some) for L in limits]
    cols[f"{tag}good"] = [100 * np.mean(R[:, 2] - R[:, 3]) / 92 for R in S]; cols[f"{tag}bad"] = [100 * R[:, 3].mean() / 8 for R in S]
    cols[f"{tag}rms"] = [np.sqrt(np.nanmean(R[:, 4]**2)) for R in S]
    print(tag, np.round(cols[f"{tag}good"], 1), np.round(cols[f"{tag}bad"], 1), np.round(cols[f"{tag}rms"], 3))
table("l17_limit", L=limits, **cols)
num.write()
