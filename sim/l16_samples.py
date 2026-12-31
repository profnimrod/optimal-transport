"""Lesson 16. How transport distances behave when both sides are samples."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from otutil import Numbers, mean_se, run_snippet, table

num = Numbers("l16")
print(run_snippet("sliced"))


def W(x, y, r=1):
    D = cdist(x, y) if r == 1 else cdist(x, y, "sqeuclidean")
    i, j = linear_sum_assignment(D)
    return D[i, j].mean() if r == 1 else np.sqrt(D[i, j].mean())


# ---- two samples of size n from the SAME uniform distribution on the unit cube
rng = np.random.default_rng(1601)
ns = np.array([32, 64, 128, 256, 512, 1024, 2048])
cols, slope = {}, {}
for d in (1, 2, 3, 5, 10):
    m = []
    for n in ns:
        R = 2000 if d == 1 else max(4, int(3000 / n))
        v = []
        for _ in range(R):
            x, y = rng.random((n, d)), rng.random((n, d))
            v.append(np.mean(np.abs(np.sort(x[:, 0]) - np.sort(y[:, 0]))) if d == 1 else W(x, y))
        m.append(np.mean(v))
    cols[f"d{d}"] = m
    slope[d] = np.polyfit(np.log(ns[2:]), np.log(m[2:]), 1)[0]
    num.set(f"slope{d}", -slope[d], ".2f"); num.set(f"last{d}", m[-1], ".3f"); num.set(f"first{d}", m[0], ".3f")
table("l16_rates", n=ns, **cols)

# ---- a real difference against the noise floor: bell curves in ten dimensions, one shifted by 1
rng = np.random.default_rng(1602)
for n in (100, 1000):
    R = 40 if n == 100 else 12
    e0 = np.zeros(10); e0[0] = 1
    same = [W(rng.standard_normal((n, 10)), rng.standard_normal((n, 10)), 2) for _ in range(R)]
    diff = [W(rng.standard_normal((n, 10)), rng.standard_normal((n, 10)) + e0, 2) for _ in range(R)]
    for tag, v in (("same", same), ("diff", diff)):
        a, s = mean_se(v); num.set(f"ten.{tag}{n}", a, ".2f"); num.set(f"ten.{tag}{n}se", s, ".2f")

# ---- the same test by slices
def sliced(x, y, slices, rng):
    T = rng.standard_normal((slices, x.shape[1])); T /= np.linalg.norm(T, axis=1, keepdims=True)
    a, b = np.sort(x @ T.T, axis=0), np.sort(y @ T.T, axis=0)
    return np.sqrt(x.shape[1] * np.mean((a - b)**2))
rng = np.random.default_rng(1603)
for n in (100, 1000):
    same = [sliced(rng.standard_normal((n, 10)), rng.standard_normal((n, 10)), 200, rng) for _ in range(200)]
    diff = [sliced(rng.standard_normal((n, 10)), rng.standard_normal((n, 10)) + e0, 200, rng) for _ in range(200)]
    for tag, v in (("same", same), ("diff", diff)):
        a, s = mean_se(v); num.set(f"sl.{tag}{n}", a, ".2f")
# ---- a ring seen from one side
rng = np.random.default_rng(1604)
th = 2 * np.pi * rng.random(260)
R = np.c_[np.cos(th), np.sin(th)] * (1 + 0.05 * rng.standard_normal(260))[:, None]
B = rng.standard_normal((260, 2)) * 0.35 + [0.25, 0.1]
table("l16_clouds", x=R[:, 0], y=R[:, 1], u=B[:, 0], v=B[:, 1])
for k, a in enumerate((20, 80, 140)):
    t = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
    e = np.linspace(-1.6, 1.6, 24)
    big = np.random.default_rng(1605)
    th = 2 * np.pi * big.random(100000)
    RR = np.c_[np.cos(th), np.sin(th)] * (1 + 0.05 * big.standard_normal(100000))[:, None]
    BB = big.standard_normal((100000, 2)) * 0.35 + [0.25, 0.1]
    h1 = np.histogram(RR @ t, e, density=True)[0]; h2 = np.histogram(BB @ t, e, density=True)[0]
    table(f"l16_slice{k}", x=e, r=np.r_[h1, h1[-1]], b=np.r_[h2, h2[-1]])
num.write()
