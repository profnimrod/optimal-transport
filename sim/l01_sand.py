"""Lesson 1. A pile and a hole: moving sand along a line."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import itertools

import numpy as np
from otutil import Numbers, grouped, hist, table

num = Numbers("l01")

# ---- The small example: six barrow-loads in cells 1 to 6
pile, hole = np.array([2, 3, 1, 0, 0, 0]), np.array([0, 0, 0, 1, 2, 3])
x = np.repeat(np.arange(1, 7), pile)
y = np.repeat(np.arange(1, 7), hole)
cross = np.cumsum(pile - hole)
num.set("small.cross", ",\\ ".join(map(str, cross[:-1])))
num.set("small.work", int(np.abs(cross).sum()), "d")
num.set("small.sqord", int(((x - y)**2).sum()), "d")
num.set("small.sqrev", int(((x - y[::-1])**2).sum()), "d")
table("l01_cross", x=np.arange(1, 6) + 0.5, n=cross[:-1])
all_d = [np.abs(x - y[list(p)]).sum() for p in itertools.permutations(range(6))]
all_s = [((x - y[list(p)])**2).sum() for p in itertools.permutations(range(6))]
num.set("small.dmin", int(min(all_d)), "d"); num.set("small.dmax", int(max(all_d)), "d")
num.set("small.smin", int(min(all_s)), "d"); num.set("small.smax", int(max(all_s)), "d")

# ---- A smooth pile and a smooth hole (area 1 each)
g = np.linspace(0, 10, 1001)
p = np.where(np.abs(g - 2.4) < 1.9, np.cos((g - 2.4) * np.pi / 3.8)**2, 0)
q = 0.55 * np.exp(-(g - 6.4)**2 / (2 * 0.45**2)) + 0.75 * np.exp(-(g - 8.3)**2 / (2 * 0.5**2))
dx = g[1] - g[0]
p /= p.sum() * dx; q /= q.sum() * dx
F, G = (np.cumsum(p) - p / 2) * dx, (np.cumsum(q) - q / 2) * dx                # up to the middle of each cell
table("l01_pile", x=g[::5], p=p[::5], q=-q[::5])
for name, f, H in (("p", p, F), ("q", -q, G)):              # the second quarter of each, with exact edges
    lo, hi = np.interp([0.25, 0.5], H, g); s = np.linspace(lo, hi, 121)
    table(f"l01_slice{name}", x=np.r_[lo, s, hi], y=np.r_[0, np.interp(s, g, f), 0])
cuts = np.array([0.25, 0.5, 0.75])
for k, c in enumerate(cuts, start=1):
    num.set(f"cut.p{k}", np.interp(c, F, g), ".3f"); num.set(f"cut.q{k}", np.interp(c, G, g), ".3f")
num.set("smooth.work", np.abs(F - G).sum() * dx, ".2f")
num.set("smooth.mean", (q * g).sum() * dx - (p * g).sum() * dx, ".2f")

# ---- 60 grains from each, matched at random, 20 000 times
u = (np.arange(60) + 0.5) / 60
a, b = np.interp(u, F, g), np.interp(u, G, g)
rng = np.random.default_rng(101)
sq = np.array([np.mean((a - b[rng.permutation(60)])**2) for _ in range(20000)])
hist("l01_random", sq, 60, 24.5, 30.5)
num.set("rand.best", np.mean((a - b)**2), ".2f"); num.set("rand.worst", np.mean((a - b[::-1])**2), ".2f")
num.set("rand.mean", sq.mean(), ".2f"); num.set("rand.min", sq.min(), ".2f"); num.set("rand.max", sq.max(), ".2f")
num.set("rand.dist", np.mean(np.abs(a - b)), ".2f")
num.write()
