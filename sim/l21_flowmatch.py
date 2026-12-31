"""Lesson 21. Flow matching: straight roads from noise to data, paired at random or by transport."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from otnet import F, Net, moons
from otutil import Numbers, mean_se, run_snippet, table

num = Numbers("l21")
print(run_snippet("tiny_flow"))

# ---- the exact flow from N(0,1) to two points, +1 and -1, when noise and data are paired at random
guess = lambda x, t: np.tanh(np.clip(t * x / (1 - t)**2, -40, 40))
wind = lambda x, t: (guess(x, t) - x) / (1 - t)
x0 = np.array([-2.2, -1.7, -1.3, -0.95, -0.65, -0.4, -0.2, -0.07, 0.07, 0.2, 0.4, 0.65, 0.95, 1.3, 1.7, 2.2])
N = 20000
x, rec, T = x0.copy(), [x0.copy()], [0.0]
for k in range(N - 1):
    t = k / N
    x = x + wind(x, t) / N
    if (k + 1) % 250 == 0:
        rec.append(x.copy()); T.append((k + 1) / N)
rec.append(np.sign(x0)); T.append(1.0)
rec = np.array(rec)
table("l21_bent", t=T, **{f"x{j}": rec[:, j] for j in range(len(x0))})
table("l21_straight", t=[0, 1], **{f"x{j}": [x0[j], np.sign(x0[j])] for j in range(len(x0))})
rng = np.random.default_rng(2101)
e = rng.standard_normal(26); s = np.where(rng.random(26) < 0.5, -1.0, 1.0)
table("l21_roads", x=e, y=s)
for n in (1, 2, 4):
    x = rng.standard_normal(200000)
    for k in range(n):
        x = x + wind(x, k / n) / n
    num.set(f"two.far{n}", 100 * np.mean(np.abs(np.abs(x) - 1) > 0.1), ".0f"); num.set(f"two.sd{n}", x.std(), ".2f")

# ---- the two moons: random pairs against pairs matched within each batch
B, ROUNDS, SEEDS = 256, 12000, 4


def feats(x, t):
    t = np.broadcast_to(t, (len(x), 1))
    return np.concatenate([x, t, t * t, np.sin(np.pi * t), np.cos(np.pi * t)], axis=1).astype(F)


def train(paired, seed):
    rng = np.random.default_rng(seed)
    net = Net([6, 128, 128, 128, 2], rng); last = []
    for k in range(ROUNDS):
        a, b = rng.standard_normal((B, 2)).astype(F), moons(B, rng)
        if paired:
            b = b[linear_sum_assignment(cdist(a, b, "sqeuclidean"))[1]]
        t = rng.random((B, 1)).astype(F)
        out = net.forward(feats((1 - t) * a + t * b, t)) - (b - a)
        if k >= ROUNDS - 2000:
            last.append(np.mean((out**2).sum(1)))
        net.step(net.backward(2 * out / B), 2e-3 * (1 - k / ROUNDS))
    return net, np.mean(last)


def drive(net, x, steps, keep=False):
    path, energy = [x], 0.0
    for k in range(steps):
        v = net.forward(feats(x, k / steps), average=True)
        energy = energy + (v**2).sum(1) / steps
        x = x + v / steps
        if keep: path.append(x)
    return (x, energy, np.array(path)) if keep else x


def W2sq(x, y):
    D = cdist(x, y, "sqeuclidean"); i, j = linear_sum_assignment(D)
    return D[i, j].mean()


# ---- four tests of 2000 generated points.  The first can be passed by repeating a single real point.
SEEN = moons(20000, np.random.default_rng(2150)); SEEN_TREE = cKDTree(SEEN)
s = np.linspace(0, np.pi, 2001)
ARCS = [cKDTree(np.c_[x, y] * [1.15, 2.0]) for x, y in ((np.cos(s) - 0.5, np.sin(s) - 0.25), (0.5 - np.cos(s), 0.25 - np.sin(s)))]


def tests(y):
    """Per cent close to the data, per cent of the data covered, per cent nearer the upper moon, spread."""
    near = SEEN_TREE.query(y)[0] < 0.1; covered = cKDTree(y).query(SEEN)[0] < 0.1
    return [100 * near.mean(), 100 * covered.mean(), 100 * np.mean(ARCS[0].query(y)[0] < ARCS[1].query(y)[0]), np.sqrt(y.var(0).sum())]


def note(tag, rows):
    for name, v, f in zip(("near", "cov", "up", "sd"), np.mean(rows, axis=0), (".1f", ".1f", ".0f", ".2f")): num.set(f"fool.{tag}.{name}", v, f)
    print(tag, np.mean(rows, axis=0).round(3), "se", (np.std(rows, axis=0, ddof=1) / np.sqrt(len(rows))).round(3) if len(rows) > 1 else "")


note("point", [tests(np.repeat(SEEN[:1], 2000, axis=0))])
note("real", [tests(moons(2000, np.random.default_rng([2151, k]))) for k in range(20)])
i = SEEN[:1500]; lazy = np.hypot(*(i - SEEN[0]).T) < 0.1
table("l21_cover_a", x=i[:, 0], y=i[:, 1], hit=lazy); table("l21_cover_p", x=SEEN[:1, 0], y=SEEN[:1, 1])

M = 2000
rng = np.random.default_rng(2110)
floor = [W2sq(moons(M, rng), moons(M, rng)) for _ in range(12)]
m, s = mean_se(floor); num.set("floor", 1000 * m, ".1f"); num.set("floorse", 1000 * s, ".1f")
STEPS = (1, 2, 4, 8, 16, 64)
res, runs = {}, []
for tag, paired in (("rand", False), ("ot", True)):
    W, bend, loss, told = [], [], [], {1: [], 8: [], 64: []}
    for seed in range(SEEDS):
        net, l = train(paired, 2120 + seed); loss.append(l)
        r = np.random.default_rng(2140 + seed)                       # the same noise and data for both kinds
        row = []
        for n in STEPS:
            row.append(np.mean([W2sq(drive(net, r.standard_normal((M, 2)), n), moons(M, r)) for _ in range(2)]))
        W.append(row); runs += [(int(paired), seed, n, v) for n, v in zip(STEPS, row)]
        for n in told:
            y = drive(net, np.random.default_rng([2152, seed]).standard_normal((2000, 2)), n); told[n].append(tests(y))
            if seed == 0 and n == 64 and not paired:
                table("l21_cover_b", x=i[:, 0], y=i[:, 1], hit=cKDTree(y).query(i)[0] < 0.1)
        z = r.standard_normal((4000, 2))
        x, energy, path = drive(net, z, 100, keep=True)
        bend.append(energy.mean() / ((x - z)**2).sum(1).mean() - 1)
        if seed == 0:
            pick = np.random.default_rng(5).choice(4000, 36, replace=False)
            table(f"l21_{tag}_paths", **{f"{c}{j}": path[::4, k, q] for j, k in enumerate(pick) for q, c in enumerate("xy")})
            q = np.random.default_rng(6).standard_normal((1500, 2))
            for n in (1, 2, 8):
                y = drive(net, q, n); table(f"l21_{tag}_{n}", x=y[:, 0], y=y[:, 1])
    res[tag] = np.array(W)
    for k, n in enumerate(STEPS):
        m, s = mean_se(1000 * res[tag][:, k]); num.set(f"{tag}.w{n}", m, ".0f" if m > 100 else ".1f"); num.set(f"{tag}.w{n}se", s, ".0f" if m > 100 else ".1f")
    m, s = mean_se(bend); num.set(f"{tag}.bend", 100 * m, ".1f"); num.set(f"{tag}.bendse", 100 * s, ".1f")
    m, s = mean_se(loss); num.set(f"{tag}.loss", m, ".2f")
    for n in told: note(f"{tag}{n}", told[n])
runs = np.array(runs); table("l21_runs", transport=runs[:, 0], seed=runs[:, 1], steps=runs[:, 2], score=runs[:, 3])     # every single run
for k, n in enumerate(STEPS):                                       # the same noise and data were used for both kinds
    m, s = mean_se(1000 * (res["rand"][:, k] - res["ot"][:, k])); num.set(f"diff{n}", m, ".1f"); num.set(f"diff{n}se", s, ".1f")
num.write()
