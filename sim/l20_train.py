"""Lesson 20. Training a generator with a transport distance."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import betaln
from scipy.stats import norm
from otnet import Net, moons
from otutil import Numbers, grouped, mean_se, run_snippet, table

num = Numbers("l20")
print(run_snippet("tiny_generator"))
# ---- the best critic for the pile and the hole of Lesson 1, and for two overlapping bells
g = np.linspace(-5, 6, 2201); dx = g[1] - g[0]
p, q = norm.pdf(g, -1, 0.8), 0.6 * norm.pdf(g, 1.5, 0.6) + 0.4 * norm.pdf(g, -2.8, 0.5)
D = np.cumsum(p - q) * dx
f = np.cumsum(-np.sign(np.where(np.abs(D) < 1e-6, 0, D))) * dx
f -= f[np.argmin(np.abs(g))]
table("l20_critic", x=g[::10], p=p[::10], q=q[::10], f=f[::10])
num.set("critic.gap", ((p - q) * f).sum() * dx, ".2f"); num.set("critic.w1", np.abs(D).sum() * dx, ".2f")

# ---- fitting the width of a bell curve with small batches: the best width is the average product of
#      matched order statistics, c_m = (1/m) sum_k (E z_(k))^2, with each average found by integration
z = np.linspace(-10, 10, 40001); below, above, dens = norm.logcdf(z), norm.logsf(z), norm.logpdf(z)
for m in (2, 10, 100, 1000):
    c = [(z * np.exp((k - 1) * below + (m - k) * above + dens - betaln(k, m - k + 1))).sum() * (z[1] - z[0]) for k in range(1, m + 1)]
    num.set(f"small.s{m}", np.mean(np.square(c)), ".3f"); print(m, np.mean(np.square(c)))
num.set("small.exact2", 1 / np.pi, ".3f")


# ---- a generator for the two moons, trained by the sliced distance
def sliced_slope(x, y, rng, slices=64):
    a = np.pi * (np.arange(slices) + rng.random()) / slices          # evenly spaced directions
    T = np.c_[np.cos(a), np.sin(a)]
    X, Y = x @ T.T, np.sort(y @ T.T, axis=0)
    i = np.argsort(X, axis=0)
    gap = np.empty_like(X)
    np.put_along_axis(gap, i, np.take_along_axis(X, i, 0) - Y, 0)
    return 2 * np.mean(gap**2), 4 * gap @ T / (slices * len(x))


def train(batch, steps, seed, snaps=()):
    rng = np.random.default_rng(seed)
    net = Net([2, 128, 128, 128, 2], rng); keep = {}
    for k in range(steps + 1):
        if k in snaps:
            keep[k] = net.forward(np.random.default_rng(77).standard_normal((1500, 2)), average=True)
        z = rng.standard_normal((batch, 2))
        _, d = sliced_slope(net.forward(z), moons(batch, rng), rng)
        net.step(net.backward(d), 1e-3 * (1 - k / (steps + 1)))
    return net, keep


SN = (0, 100, 1000, 12000)
net, keep = train(1000, 12000, 2002, SN)
for i, k in enumerate(SN):
    table(f"l20_gen{i}", x=keep[k][:, 0], y=keep[k][:, 1])
real = moons(1500, np.random.default_rng(78)); table("l20_real", x=real[:, 0], y=real[:, 1])


def score(gen, seed, n=5000, reps=20):
    """Squared sliced distance to fresh data, averaged over repeats, with its standard error."""
    r = np.random.default_rng(seed)
    return mean_se([sliced_slope(gen(n, r), moons(n, r), r)[0] for _ in range(reps)])


from_net = lambda net: (lambda n, r: net.forward(r.standard_normal((n, 2)), average=True))
m, s = score(from_net(net), 5); num.set("gen.score", 1000 * m, ".2f"); num.set("gen.se", 1000 * s, ".2f")
m, s = score(lambda n, r: moons(n, r), 6); num.set("real.score", 1000 * m, ".2f"); num.set("real.se", 1000 * s, ".2f")
for b in (10, 50):
    small, _ = train(b, 12000, 2003)
    m, s = score(from_net(small), 5); num.set(f"b{b}.score", 1000 * m, ".1f"); num.set(f"b{b}.se", 1000 * s, ".1f")
    x = small.forward(np.random.default_rng(77).standard_normal((1500, 2)), average=True)
    table(f"l20_small{b}", x=x[:, 0], y=x[:, 1])
    num.set(f"b{b}.sd", np.sqrt(x.var(0).sum()), ".2f")
tree = cKDTree(moons(50000, np.random.default_rng(79)))
stray = lambda x: 100 * np.mean(tree.query(x)[0] > 0.2)          # further than 0.2 from any real point
num.set("gen.stray", stray(net.forward(np.random.default_rng(80).standard_normal((20000, 2)), average=True)), ".0f")
num.set("real.stray", stray(moons(20000, np.random.default_rng(81))), ".1f")
x = net.forward(np.random.default_rng(77).standard_normal((1500, 2)), average=True)
num.set("gen.sd", np.sqrt(x.var(0).sum()), ".2f"); num.set("real.sd", np.sqrt(moons(200000, np.random.default_rng(82)).var(0).sum()), ".2f")
num.write()
