"""Lesson 3. Cumulative and quantile functions, and three ways to pair two bell curves."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from scipy.stats import norm
from otutil import Numbers, table

num = Numbers("l03")
t = np.linspace(0, 6, 241)
table("l03_exp", x=t, p=np.exp(-t), F=1 - np.exp(-t))
u = np.r_[np.linspace(0, 0.9, 60), np.linspace(0.91, 0.9975, 60)]
table("l03_expq", u=u, Q=-np.log(1 - u))
for z in (1, 2, 1.96):
    num.set(f"norm.in{str(z).replace('.', '')}", 100 * (2 * norm.cdf(z) - 1), ".1f")

rng = np.random.default_rng(301)
n = 400000
x = rng.standard_normal(n)
y_ind = 3 + 0.5 * rng.standard_normal(n)
y_ord, y_rev = 3 + 0.5 * x, 3 - 0.5 * x
for k, y in (("ind", y_ind), ("ord", y_ord), ("rev", y_rev)):
    num.set(f"pair.{k}", np.mean((x - y)**2), ".2f")
table("l03_pairs", x=x[:350], ind=y_ind[:350], ord=y_ord[:350], rev=y_rev[:350])
num.write()
