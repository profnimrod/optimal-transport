"""Lesson 6. A distance between distributions, compared with measures of overlap."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from scipy.stats import norm
from otutil import Numbers, run_snippet, sci, table

num = Numbers("l06")
print(run_snippet("line_distance"))
for k, s in enumerate((0.1, 1.0, 10.0), start=1):
    num.set(f"bell.kl{k}", 1 / (2 * s * s), ".3g"); num.set(f"bell.tv{k}", 2 * norm.cdf(1 / (2 * s)) - 1, ".3f")
x = np.linspace(-1.2, 2.2, 341)
table("l06_narrow", x=x, a=norm.pdf(x, 0, 0.1), b=norm.pdf(x, 1, 0.1))
x = np.linspace(-35, 36, 285)
table("l06_wide", x=x, a=norm.pdf(x, 0, 10), b=norm.pdf(x, 1, 10))
d = np.linspace(0, 3, 121)
table("l06_blocks", d=d, tv=np.minimum(d, 1), w=d)
# n equally spaced points against the uniform distribution
for n in (4, 10, 100, 1000):
    u = (np.arange(400000) + 0.5) / 400000
    q = (np.floor(u * n) + 0.5) / n
    num.set(f"grid.w{n}", f"{np.mean(np.abs(u - q)):.5f}".rstrip("0"))
# two samples from one bell curve
rng = np.random.default_rng(601)
for n in (100, 10000):
    r = [np.mean(np.abs(np.sort(rng.standard_normal(n)) - np.sort(rng.standard_normal(n)))) for _ in range(400)]
    num.set(f"same.w{n}", np.mean(r), ".3f")
num.write()
