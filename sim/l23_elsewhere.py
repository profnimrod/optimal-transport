"""Lesson 23. Transport in other fields: echoes, cells, colours and shapes."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import itertools

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from otutil import DATA, Numbers, mean_se, table

num = Numbers("l23")

# ---- echoes: the misfit between a recorded pulse and one that arrives at the wrong time
t = np.linspace(-6, 6, 4801); h = t[1] - t[0]
pulse = lambda s: (1 - 2 * (np.pi * 0.9 * (t - s))**2) * np.exp(-(np.pi * 0.9 * (t - s))**2)
power = lambda f: f**2 / (np.sum(f**2) * h)
S = np.linspace(-2.5, 2.5, 201)
ref = pulse(0.0)
u = (np.arange(20000) + 0.5) / 20000
Q = lambda f: np.interp(u, np.cumsum(power(f)) * h, t)
q0 = Q(ref)
l2 = np.array([np.sum((pulse(s) - ref)**2) * h for s in S]); l2 /= 2 * np.sum(ref**2) * h
w2 = np.array([np.mean((Q(pulse(s)) - q0)**2) for s in S])
table("l23_misfit", s=S, l2=l2, w2=w2)
table("l23_pulse", t=t[::12], a=ref[::12], b=pulse(1.5)[::12])
i = np.where((l2[1:-1] < l2[:-2]) & (l2[1:-1] < l2[2:]))[0] + 1
print("local minima of the ordinary misfit at", np.round(S[i], 3), np.round(l2[i], 3))
s0 = np.abs(S[i][np.abs(S[i]) > 0.1]).min()              # the delays above are 0.025 apart: find the false valley again on a finer grid
fine = np.linspace(s0 - 0.03, s0 + 0.03, 601)
num.set("echo.false", fine[np.argmin([np.sum((pulse(s) - ref)**2) for s in fine])], ".2f")
num.set("echo.w1", w2[np.argmin(np.abs(S - 1.5))], ".3f")

# ---- cells: two kinds on Monday; one kind triples before Wednesday
rng = np.random.default_rng(2301)


def cells(rng, n=150):
    a = rng.standard_normal((n, 2)) * 0.45 + [0, 0.8]
    b = rng.standard_normal((n, 2)) * 0.45 + [0, -0.8]
    a2 = rng.standard_normal((n, 2)) * 0.45 + [3, 1.5]
    b2 = rng.standard_normal((3 * n, 2)) * 0.45 + [3, -1.5]                  # three daughters for each
    return np.vstack([a, b]), np.vstack([a2, b2])


def plan(x, y, eps, rho_first=np.inf):
    D = cdist(x, y, "sqeuclidean"); K = np.exp(-D / eps)
    a, b = np.full(len(x), 1 / len(x)), np.full(len(y), 1 / len(y))
    v = np.ones(len(y)); w = 1.0 if np.isinf(rho_first) else rho_first / (rho_first + eps)
    for _ in range(3000):
        uu = (a / (K @ v))**w; v = b / (K.T @ uu)
    return uu[:, None] * K * v


R = []
for rep in range(20):
    x, y = cells(rng); n = 150
    P, U = plan(x, y, 0.3), plan(x, y, 0.3, 0.3)
    top = np.arange(len(y)) < n
    f = lambda P: P[:n][:, top].sum() / P[:n].sum()                     # share of A's descendants that are A-like
    grow = lambda P: P[n:].sum() / P[:n].sum()
    R.append([f(P), f(U), grow(P), grow(U)])
    if rep == 0:
        rr = np.random.default_rng(8)
        for tag, M in (("bal", P), ("unb", U)):
            pick = rr.choice(2 * n, 60, replace=False)
            dest = np.array([rr.choice(len(y), p=M[k] / M[k].sum()) for k in pick])
            table(f"l23_cells_{tag}", x=x[pick, 0], y=x[pick, 1], u=y[dest, 0], v=y[dest, 1])
        table("l23_monday", x=x[:, 0], y=x[:, 1]); table("l23_wednesday", x=y[:, 0], y=y[:, 1])
R = np.array(R)
for k, c in enumerate(("balfate", "unbfate")):
    num.set(f"cells.{c}", 100 * R[:, k].mean(), ".0f")
num.set("cells.balgrow", R[:, 2].mean(), ".1f"); num.set("cells.unbgrow", R[:, 3].mean(), ".1f")

# ---- colours: give one scene the colours of another
rng = np.random.default_rng(2302)
hh, ww = 150, 225
yy, xx = np.mgrid[0:hh, 0:ww] / hh


def scene(sky0, sky1, hills, sun):
    img = sky0 + (sky1 - sky0) * np.clip(yy / 0.65, 0, 1)[..., None]
    d = (xx - 1.05)**2 + (yy - 0.26)**2
    img = img + np.array(sun) * np.exp(-d / (2 * 0.09**2))[..., None]
    for lev, rough, sig, col in hills:
        r = gaussian_filter(rng.standard_normal(ww), sig, mode="wrap"); r = lev + rough * r / r.std()
        m = yy > r[None, :]
        img = np.where(m[..., None], np.array(col) + 0.12 * np.clip(yy - r[None, :], 0, 1)[..., None], img)
    n = gaussian_filter(rng.standard_normal((hh, ww)), 1.0); return np.clip(img + 0.015 * (n / n.std())[..., None], 0, 1)


A = lambda *v: np.array(v, float)
day = scene(A(.35, .58, .85), A(.75, .86, .95), [(0.50, .05, 16, (.45, .58, .62)), (0.68, .05, 9, (.28, .48, .30)), (0.86, .03, 6, (.12, .28, .14))], (.30, .25, .05))
eve = scene(A(.25, .16, .40), A(.98, .62, .35), [(0.52, .06, 18, (.50, .28, .38)), (0.70, .04, 8, (.28, .14, .26)), (0.88, .03, 5, (.10, .05, .14))], (.35, .30, .15))
k = 2000
cx, cy = day.reshape(-1, 3), eve.reshape(-1, 3)
x, y = cx[rng.choice(len(cx), k, replace=False)], cy[rng.choice(len(cy), k, replace=False)]
D = cdist(x, y, "sqeuclidean"); i, j = linear_sum_assignment(D)
dist, near = cKDTree(x).query(cx, 24)                                     # each pixel follows its neighbours
w = np.exp(-dist**2 / (2 * 0.04**2)) + 1e-12
move = ((y[j] - x)[near] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
out = np.clip(cx + move, 0, 1).reshape(day.shape)
for name, im in (("day", day), ("eve", eve), ("out", out)):
    Image.fromarray(np.round(255 * im).astype(np.uint8)).resize((3 * ww, 3 * hh), Image.NEAREST).save(DATA / f"l23_{name}.png")
num.set("col.w2", np.sqrt(D[i, j].mean()), ".2f")

# ---- a shape, its turned copy and its mirror image: matching by inside distances only
P = np.array([[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [2, 0.2], [1.2, 1.6]], float)
a = np.radians(70); T = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
order = np.array([4, 0, 6, 2, 5, 1, 3])
Y = (P @ T.T + [6, 1])[order]
Z = (P * [-1, 1] + [11, 0.3])[order]
dP = cdist(P, P)
for tag, B in (("turn", Y), ("mirror", Z)):
    dB = cdist(B, B)
    cost = {p: ((dP - dB[np.ix_(p, p)])**2).mean() for p in itertools.permutations(range(7))}
    best = min(cost, key=cost.get); vals = sorted(cost.values())
    print(tag, best, order[list(best)], vals[:3])
    num.set(f"gw.{tag}", f"{vals[0]:.2f}"); num.set(f"gw.{tag}2", vals[1], ".2f")
    table(f"l23_gw_{tag}", x=P[:, 0], y=P[:, 1], u=B[list(best), 0], v=B[list(best), 1])
num.set("gw.id", ((dP - cdist(Y, Y))**2).mean(), ".2f")
num.write()
