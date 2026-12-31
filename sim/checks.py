"""Independent checks of numbers and statements in the book.

Running a program twice shows that its answer can be repeated, not that it is right. Here nothing is taken from
the lesson programs. Each value is worked out again by another route (a formula, a full list of possibilities,
an integral to high precision). Lines marked "printed" compare it with the number that the book quotes.

    python sim/checks.py
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import itertools
import math
import re
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, linear_sum_assignment, minimize, minimize_scalar
from scipy.special import betaln, xlogy
from scipy.stats import norm, t as student

DATA = Path(__file__).resolve().parent.parent / "data"
BOOK = {k: v for f in DATA.glob("num_l*.tex") for k, v in re.findall(r"\\otset\{(.*?)\}\{(.*)\}", f.read_text())}
done = failed = 0


def check(lesson, what, got, want, tol=1e-9):
    """Two routes to the same number."""
    global done, failed
    ok = bool(np.all(np.abs(np.asarray(got, float) - np.asarray(want, float)) <= tol)); done += 1; failed += not ok
    show = np.array2string(np.asarray(got, float), precision=6, separator=", ", suppress_small=True)
    print(f"{'ok  ' if ok else 'FAIL'} {lesson:>2}  {what}: {show}")


def printed(lesson, key, value, what):
    """The number quoted in the book, against the value found here, to the last digit that is quoted."""
    text = BOOK[key].replace("\\,", ""); digits = len(text.split(".")[1]) if "." in text else 0
    check(lesson, f"{what} (printed {text})", value, float(text), 0.501 * 10**-digits)


# ---- 1, the smooth pile and the hole; the six loads
A = 1.9
pile = lambda x: (x - 2.4 + A + (A / np.pi) * np.sin((x - 2.4) * np.pi / A)) / (2 * A)                       # exact cumulative functions
w1, w2 = 0.55 * 0.45, 0.75 * 0.5
hole = lambda x: (w1 * norm.cdf(x, 6.4, 0.45) + w2 * norm.cdf(x, 8.3, 0.5)) / (w1 + w2)
for k, u in ((1, 0.25), (2, 0.5)):
    printed(1, f"l01.cut.p{k}", brentq(lambda x: pile(x) - u, 0.5, 4.3), f"position with {u} of the pile to its left")
    printed(1, f"l01.cut.q{k}", brentq(lambda x: hole(x) - u, 3, 11), f"position with {u} of the hole to its left")
printed(1, "l01.smooth.work", (w1 * 6.4 + w2 * 8.3) / (w1 + w2) - 2.4, "distance between the two means")
x, y = np.array([1, 1, 2, 2, 2, 3]), np.array([4, 5, 5, 6, 6, 6])
D = np.array([[abs(x - y[list(p)]).sum(), ((x - y[list(p)])**2).sum()] for p in itertools.permutations(range(6))])
check(1, "all 720 pairings: least and greatest distance, least and greatest square", [D[:, 0].min(), D[:, 0].max(), D[:, 1].min(), D[:, 1].max()], [21, 21, 75, 85])

# ---- 2, 4 and 17, every whole-number plan of the bakery problems
C = np.array([[1, 3, 4], [2, 8, 6], [7, 9, 5]])


def plans(a, b):
    """All 3 x 3 tables of whole numbers with row sums at most a and column sums b."""
    rows = lambda s: [(i, j, k) for i in range(s + 1) for j in range(s + 1 - i) for k in range(s + 1 - i - j)]
    return [np.array([r, s, t]) for r in rows(a[0]) for s in rows(a[1]) for t in [np.array(b) - r - s] if t.min() >= 0 and t.sum() <= a[2]]


for lesson, a, want in ((2, (5, 3, 2), (49, 30, 52, 1)), (17, (5, 4, 3), (317, 30, 60, 3)), (17, (6, 4, 2), (213, 29, 54, 3))):
    P = plans(a, (4, 3, 3)); c = np.array([(p * C).sum() for p in P])
    check(lesson, f"bakeries baking {a}: plans, least and greatest cost, number of best plans", [len(P), c.min(), c.max(), (c == c.min()).sum()], want)
check(4, "least cost when -2, -1, 0, 1 trays of baking move from B to A", [min((p * C).sum() for p in plans((5 + d, 3 - d, 2), (4, 3, 3))) for d in (-2, -1, 0, 1)], [33, 31, 30, 29])
T3 = np.array([[2, 1, 5], [6, 3, 4], [9, 6, 8]]); f, g = np.array([0, 2, 6]), np.array([2, 0, 2])
check(4, "answer 4.1: worst broken promise, income, and the unused journey 3 to 3 charged in full", [(f[:, None] + g - T3).max(), f.sum() + g.sum(), f[2] + g[2] - T3[2, 2]], [0, 12, 0])

# ---- 3 and 7, what averaging the destination costs
s, d = np.array([2, 2, 2, 5.0]), np.array([1, 3, 6, 8.0]); m = np.array([10 / 3] * 3 + [8])
check(7, "four pixels: plan = averaged map + lost spread", [np.mean((s - d)**2), np.mean((s - m)**2) + np.mean((d - m)**2)], [6.75, 6.75], 1e-12)

# ---- 5, the uniform and the exponential; a cost that is neither convex nor concave
printed(5, "l05.ue.w2sq", quad(lambda u: (u + np.log1p(-u))**2, 0, 1)[0], "uniform to exponential")
h = lambda d: min(d * d, 5)
check(5, "cost min(d^2, 5): in order, and with the common load left alone", [h(1) + h(1), h(0) + h(2)], [2, 4])

# ---- 6, evidence and success
P, Q = 0.01, 0.01 * np.exp(-501.0)
check(6, "rare event: divergence, and the chance of a right decision", [P * 501 + (1 - P) * np.log((1 - P) / (1 - Q)), (1 + P - Q) / 2], [5.0, 0.505], 1e-4)
check(6, "bell curves with an average evidence of 5: chance of a right decision", norm.cdf(np.sqrt(5 / 2)), 0.943, 5e-4)
for k, sd in ((1, 0.1), (2, 1.0), (3, 10.0)): printed(6, f"l06.bell.tv{k}", 2 * norm.cdf(0.5 / sd) - 1, f"total variation at standard deviation {sd}")
f = lambda T: 100 * (lambda u: 3 * u**2 - 2 * u**3)(np.clip((19 - T) / 2, 0, 1))
check(6, "smooth heater: change in output between 17.9 and 18.1 degrees", f(17.9) - f(18.1), 14.95)

# ---- 9, sand on a segment, wanted on two parallel ones: cost of a map with 2n strips
strips = lambda n: 1 + 2 * n * quad(lambda s: s * s, 0, 1 / (2 * n))[0]
check(9, "maps with 2 and 8 strips, against 1 + 1/12n^2", [strips(1), strips(4)], [1 + 1 / 12, 1.005208], 1e-6)

# ---- 10, bell curves; the bell curve and the ring
S1, S2 = np.diag([4.0, 1.0]), np.array([[2.0, 1], [1, 2]])
L1, L2 = np.linalg.cholesky(S1), np.linalg.cholesky(S2); R = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
turned = minimize_scalar(lambda a: -np.trace(L1 @ R(a) @ L2.T), bounds=(-np.pi, np.pi), method="bounded", options={"xatol": 1e-11})
check(10, "two ellipses: largest E[X.Y] when Y uses the same noise as X, turned by any angle, against the trace formula", -turned.fun, np.sqrt(10 + 2 * np.sqrt(12)), 1e-8)
printed(10, "l10.ring.exact", quad(lambda s: (s - 2**0.5)**2 * s * np.exp(-s * s / 2), 0, 40)[0], "bell curve to ring, squared")

# ---- 11, a busy shop that ends with a discount above the average
w, s = np.array([0, -17 / 3, -80 / 3]), np.array([0.0, 1.0, 10.0]); g = (np.arange(3000000) + 0.5) / 300000
check(11, "shares without discounts", np.bincount(np.argmin((g[:, None] - s)**2, 1)) / g.size, [0.05, 0.5, 0.45], 1e-5)
check(11, "shares with the discounts of answer 11.4, and the middle one above the mean", [*np.bincount(np.argmin((g[:, None] - s)**2 - w, 1)) / g.size, w[1] > w.mean()], [1 / 3] * 3 + [1], 1e-5)

# ---- 12, a broken promise that saves nothing; the certificate of the auction by hand
E = 1 - np.eye(3); f, g = np.array([0, -1, -2]), np.array([0, 1, 2])
check(12, "prices on a tree: worst broken promise, although the plan is already free", [(f[:, None] + g - E).max(), np.trace(E)], [1, 0])
price = np.array([2.2, 2.9, 0.6]); check(12, "auction by hand: income from the final prices, and the cost less n eps", [(T3 + price).min(1).sum() - price.sum(), 12 - 0.9], [11.4, 11.1])


# ---- 13 and 14, blurred plans
def blurred(C, a, b, eps, rounds=200000):
    f, g = np.zeros(len(a)), np.zeros(len(b)); low = lambda M, ax: -eps * np.logaddexp.reduce(-M / eps, axis=ax)
    for _ in range(rounds):
        f0 = f; f = eps * np.log(a) + low(C - g, 1); g = eps * np.log(b) + low(C - f[:, None], 0)
        if np.abs(f - f0).max() < 1e-13: break
    return np.exp((f[:, None] + g - C) / eps)


check(13, "'Try it' box: the corner, and how far one round is from it", [(19 - 73**0.5) / 6, (19 - 73**0.5) / 6 - 12 / 7], [1.743, 0.0284], 5e-4)
two = np.array([[0.0, 1.0], [1.0, 0.0]]); p, q = np.array([0.75, 0.25]), np.array([0.5, 0.5])
kl = lambda P, a, b: xlogy(P, P / np.outer(a, b)).sum()


def corner(a, b):
    """The blurred 2 x 2 plan from the quadratic P11 P22 = e^2 P12 P21, with no iteration at all."""
    u = brentq(lambda u: u * (1 - a[0] - b[0] + u) - math.e**2 * (a[0] - u) * (b[0] - u), max(0, a[0] + b[0] - 1), min(a[0], b[0]))
    return np.array([[u, a[0] - u], [b[0] - u, 1 - a[0] - b[0] + u]])


ot = lambda a, b: (corner(a, b) * two).sum() + kl(corner(a, b), a, b)
printed(14, "l14.one.p11", corner(p, q)[0, 0], "small problem: first entry"); printed(14, "l14.one.travel", (corner(p, q) * two).sum(), "small problem: travel cost")
printed(14, "l14.one.ot", ot(p, q), "small problem: blurred cost"); printed(14, "l14.one.div", ot(p, q) - ot(p, p) / 2 - ot(q, q) / 2, "small problem: divergence")
u1 = p / (1 + math.exp(-1)); c1 = np.array([u1[0] + u1[1] / math.e, u1[0] / math.e + u1[1]]); P1 = np.array([[u1[0], u1[0] / math.e], [u1[1] / math.e, u1[1]]]) * (q / c1)
check(14, "small problem, first round by hand: scalings, column sums, plan and row error", [*u1, *c1, *(q / c1), *P1.ravel(), abs(P1.sum(1) - p).sum()], [0.5483, 0.1828, 0.6155, 0.3845, 0.8123, 1.3005, 0.4454, 0.2623, 0.0546, 0.2377, 0.0846], 5.01e-5)
check(14, "q to itself: travel cost and blurred cost, against their formulas", [(corner(q, q) * two).sum(), ot(q, q)], [1 / (1 + math.e), np.log(2 / (1 + np.exp(-1)))], 1e-9)
low = minimize(lambda z: 1 + z[1]**2 - 2 * z[0] - 0.5 * np.log(1 - z[0]**2 / z[1]**2), [0.3, 0.8], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-13})
check(14, "lowest point of the blurred cost between bell curves, eps = 1", low.x[1], 0.5**0.5, 1e-5)
K, a, b = np.exp(-1000 * two), np.array([0.9, 0.1]), np.array([0.1, 0.9]); v = np.ones(2)
for _ in range(100): u = a / (K @ v); v = b / (K.T @ u)
P = blurred(1000 * two, a, b, 1.0)
check(14, "two closed roads: row error of the simple method, and of the one with prices; amount on the long road", [abs((u[:, None] * K * v).sum(1) - a).sum(), abs(P.sum(1) - a).sum(), P[0, 1]], [1.6, 0, 0.8], 1e-9)

# ---- 15, barycentres
bary = lambda eps, s: brentq(lambda v: 4 * v - eps - np.mean([(eps**2 + 16 * t * t * v)**0.5 for t in s]), 1e-6, 1)
check(15, "equal widths: the blur adds exactly eps/2", bary(0.01, (0.07, 0.07)), 0.07**2 + 0.005, 1e-12)
for z in ([(-0.5, -0.5), (0.5, 0.5)], [(-0.5, 0.5), (0.5, -0.5)]):
    z = np.array(z); c = [min(np.mean([((z[i] - r[j])**2).sum() for i, j in zip((0, 1), o)]) for o in ((0, 1), (1, 0))) for r in (np.array([(-1, 0), (1, 0)]), np.array([(0, -1), (0, 1)]))]
    check(15, "two averages: mean of the two squared distances (a quarter of 2 is the least)", np.mean(c), 0.5, 1e-12)

# ---- 16, samples and shadows
check(16, "a grain and a fair coin: W2, and the mean of W2 for samples of one", [np.sqrt(0.5 * 0 + 0.5 * 1), 0.5 * 0 + 0.5 * 1], [0.7071, 0.5], 1e-4)
W = lambda a, x, y: np.mean((np.sort(x @ [np.cos(a), np.sin(a)]) - np.sort(y @ [np.cos(a), np.sin(a)]))**2)
X, Y = np.array([(1, 1), (-1, -1.0)]), np.array([(1, -1), (-1, 1.0)])
check(16, "opposite corners: two shadows on the axes, one on the diagonal, and all directions", [W(0, X, Y), W(np.pi / 2, X, Y), W(np.pi / 4, X, Y)**0.5, (2 * quad(lambda a: W(a, X, Y), 0, np.pi, points=[np.pi / 4, np.pi / 2, 3 * np.pi / 4])[0] / np.pi)**0.5], [0, 0, 2**0.5, 1.2056], 1e-4)
check(16, "a shift in ten dimensions seen from 200 directions: relative spread of the distance", np.sqrt(2 * 9 / 12) / np.sqrt(200) / 2, 0.043, 5e-4)

# ---- 17, soft totals
one = lambda C, eps, rho, lin: minimize_scalar(lambda m: C * m + eps * (m * np.log(m) - lin * m) + 2 * rho * (m * np.log(m) - m + 1), bounds=(1e-9, 3), method="bounded", options={"xatol": 1e-11}).x
check(17, "one box: free journey, with and without the linear term; journeys of cost 2 rho and 6 rho", [one(0, 1, 1, 1), one(0, 1, 1, 0), one(2, 1e-6, 1, 1), one(6, 1e-6, 1, 1)], [1, 0.71653, np.exp(-1), np.exp(-3)], 1e-5)
check(17, "very large rho, totals 3 and 2.5: total carried", minimize_scalar(lambda m: m * np.log(m / 3) - m + m * np.log(m / 2.5) - m, bounds=(1, 4), method="bounded", options={"xatol": 1e-10}).x, 7.5**0.5, 1e-6)

# ---- 18, the energy of fading, with the time integral done by hand
lp, lq = (lambda x: norm.logpdf(x, -3, 0.6)), (lambda x: norm.logpdf(x, 3, 1.0))
gap = lambda x: norm.cdf(x, -3, 0.6) - norm.cdf(x, 3, 1.0) if x < 0 else norm.sf(x, 3, 1.0) - norm.sf(x, -3, 0.6)
inner = lambda x: quad(lambda t: 1 / ((1 - t) * np.exp(lp(x)) + t * np.exp(lq(x))), 0, 1, points=[1e-9, 1e-6, 1e-3, 1 - 1e-3, 1 - 1e-6, 1 - 1e-9], limit=400)[0]
hand = lambda x: (lq(x) - lp(x)) / (np.exp(lq(x)) - np.exp(lp(x)))
check(18, "time integral at x = -0.6: by hand, relative to adaptive integration", hand(-0.6) / inner(-0.6), 1, 1e-6)
cuts = (-15, -5, -3, -2, -1, 0, 1, 3, 6, 15); E = sum(quad(lambda x: gap(x)**2 * hand(x), a, b, epsabs=1e-9, epsrel=1e-11, limit=500)[0] for a, b in zip(cuts, cuts[1:]))
printed(18, "l18.mix.energy", E, "energy of fading"); printed(18, "l18.mix.ratio", E / 36.16, "the same, divided by the least energy")
r = minimize_scalar(lambda x: -gap(x) / (0.5 * np.exp(lp(x)) + 0.5 * np.exp(lq(x))), bounds=(-3, 2), method="bounded", options={"xatol": 1e-10})
printed(18, "l18.mix.vmax", -r.fun, "greatest speed half-way through"); printed(18, "l18.mix.where", r.x, "where it is reached")
clock = lambda t: 3 * t * t - 2 * t**3 + 0.1 * np.sin(4 * np.pi * t)
printed(18, "l18.wavy", quad(lambda t: (6 * t - 6 * t * t + 0.4 * np.pi * np.cos(4 * np.pi * t))**2, 0, 1)[0], "energy of the uneven clock")
check(18, "uneven clock at 0.20 and 0.25, and its first speed", [clock(0.2), clock(0.25), 0.4 * np.pi], [0.163, 0.156, 1.257], 5e-4)

# ---- 19, the variance of a finite number of grains
for n in (25, 200): printed(19, f"l19.n{n}", (1 - 1 / n**2) / 3 + 2 * (n - 1) / n * 0.2, f"variance of {n} grains at time 0.2")

# ---- 20, small batches and the slope of the sliced loss
z = np.linspace(-9, 9, 36001); below, above, dens = norm.logcdf(z), norm.logsf(z), norm.logpdf(z)
for m in (2, 10, 100):
    printed(20, f"l20.small.s{m}", np.mean([np.trapezoid(z * np.exp((k - 1) * below + (m - k) * above + dens - betaln(k, m - k + 1)), z)**2 for k in range(1, m + 1)]), f"best width with batches of {m}")
r = np.sort(np.random.default_rng(1).standard_normal((400000, 4, 2)), 2); s = 0.6; cost = lambda A, B: ((A - B)**2).mean(1)
val = cost(s * r[:, 0], r[:, 2]) - (cost(s * r[:, 0], s * r[:, 1]) + cost(r[:, 2], r[:, 3])) / 2
check(20, "independent batches of two: corrected loss at width 0.6, by simulation, against (s-1)^2/pi", val.mean(), (s - 1)**2 / np.pi, 4 * val.std() / 400000**0.5)
rng = np.random.default_rng(2); X, Y = rng.standard_normal((7, 2)), rng.standard_normal((7, 2)); T = rng.standard_normal((5, 2)); T /= np.linalg.norm(T, axis=1, keepdims=True)
loss = lambda X: 2 * np.mean((np.sort(X @ T.T, 0) - np.sort(Y @ T.T, 0))**2)
slope = np.zeros_like(X)
for t in T:
    i, j = np.argsort(X @ t), np.argsort(Y @ t); slope[i] += 4 / (5 * 7) * np.outer(X[i] @ t - Y[j] @ t, t)
e = 1e-6 * np.eye(14).reshape(14, 7, 2); check(20, "slope of the sliced loss, formula less finite difference (largest)", np.abs([(loss(X + d) - loss(X - d)) / 2e-6 for d in e] - slope.ravel()).max(), 0, 1e-8)

# ---- 21, the two moons and the two points
check(21, "total variance of the two moons", 1.15**2 * 0.75 + 4 * (9 / 16 - 1 / np.pi) + 2 * 0.07**2, 1.978, 5e-4)
check(21, "two steps: share of points within 0.1 of +1 or -1", 2 * norm.sf(np.arctanh(0.9)), 0.14, 5e-3)
check(21, "exercise 21.5: error of 0.5 - x at the start", quad(lambda x: norm.pdf(x) * np.mean([(0.5 - x - (y - x))**2 for y in (-1, 1)]), -9, 9)[0], 1.25, 1e-9)
rng = np.random.default_rng(21); a = np.pi * rng.random((2, 1500)); jitter = 0.07 * rng.standard_normal((2, 1500, 2))         # answer 21.7
one = np.c_[1.15 * (np.cos(a[0]) - 0.5), 2 * (np.sin(a[0]) - 0.25)] + jitter[0]                                             # upper moon only
other = rng.random(1500) < 0.5
both = np.c_[1.15 * np.where(other, np.cos(a[1]) - 0.5, 0.5 - np.cos(a[1])), 2 * np.where(other, np.sin(a[1]) - 0.25, 0.25 - np.sin(a[1]))] + jitter[1]
D = ((one[:, None] - both[None])**2).sum(-1); i, j = linear_sum_assignment(D)
check(21, "answer 21.7: spread of one moon, its coverage of both, and 1000 W2^2", [np.sqrt(one.var(0).sum()), np.mean(D.min(0) < 0.01), 1000 * D[i, j].mean()], [1.0, 0.5, 1500], [0.05, 0.03, 80])

# ---- 20, batches of ten: the best width from the published averages of ten ordered normal values (Harter, 1961)
harter = np.array([1.53875, 1.00136, 0.65606, 0.37576, 0.12267])
printed(20, "l20.small.s10", 2 * np.sum(harter**2) / 10, "batches of ten: best width, from a table of ordered normal values")

# ---- 22, tests in which every labelling is listed
before, after = np.array([51, 60, 44, 72, 55, 49, 64]), np.array([59, 63, 56, 71, 65, 56, 69]); change = after - before
signs = [abs(np.dot(s, change)) for s in itertools.product((1, -1), repeat=7)]
check(22, "seven patients: labellings at least as extreme, out of", [sum(v >= abs(change.sum()) for v in signs), len(signs)], [4, 128])
both = np.r_[before, after]; every = [abs(both.sum() - 2 * both[list(c)].sum()) for c in itertools.combinations(range(14), 7)]
printed(22, "l22.seven.ind", 100 * np.mean([v >= abs(change.sum()) for v in every]), "the same readings, wrongly taken as 14 independent ones, per cent"); check(22, "number of ways to divide them", len(every), 3432)
six = np.array([1, 2, 4, 5, 7, 9]); W1 = [np.abs(np.sort(six[list(c)]) - np.sort(np.delete(six, list(c)))).mean() for c in itertools.combinations(range(6), 3)]
check(22, "answer 22.3: W1, and divisions at least as far apart, of 20", [W1[0], sum(v >= W1[0] - 1e-12 for v in W1), len(W1)], [14 / 3, 2, 20], 1e-12)
check(22, "labellings: independent (power of ten), paired, clustered", [math.log10(math.comb(120, 60)), 2**10, math.comb(12, 6)], [35, 1024, 924], 0.05)

# ---- 23, the false valley of the wiggly pulse: its sum of squares is 1 - (1 - 2u^2 + u^4/3) exp(-u^2/2), with u = pi f s
printed(23, "l23.echo.false", math.sqrt(5 + math.sqrt(10)) / (0.9 * math.pi), "false valley of the sum of squares, from the formula")

# ---- 23, a pulse without wiggles
t = np.linspace(-12, 12, 240001); bump = lambda s: np.exp(-(t - s)**2 / 2)
check(23, "bell-shaped pulse: misfit at delays 1 and 3, relative to 1 - exp(-s^2/4)", [np.sum((bump(s) - bump(0))**2) / (2 * np.sum(bump(0)**2)) / (1 - np.exp(-s * s / 4)) for s in (1, 3)], [1, 1], 1e-9)

# ---- appendix D, standard errors
check("D", "chance that two runs differ by more than two standard errors", 2 * norm.sf(2**0.5), 0.157, 5e-4)
check("D", "standard errors needed with four runs", student.ppf(0.975, 3), 3.18, 5e-3)
print(f"\n{done} checks, {failed} failed")
raise SystemExit(failed > 0)
