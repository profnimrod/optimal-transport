"""Lesson 18. Transport as a flow."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
from otutil import Numbers, run_snippet, table

num = Numbers("l18")
print(run_snippet("straight_flow"))
# ---- journeys of a few grains from the pile to the hole of Lesson 1, in space and time
g = np.linspace(0, 10, 20001); dx = g[1] - g[0]
p = np.where(np.abs(g - 2.4) < 1.9, np.cos((g - 2.4) * np.pi / 3.8)**2, 0)
q = 0.55 * np.exp(-(g - 6.4)**2 / (2 * 0.45**2)) + 0.75 * np.exp(-(g - 8.3)**2 / (2 * 0.5**2))
p /= p.sum() * dx; q /= q.sum() * dx
F, G = np.cumsum(p) * dx, np.cumsum(q) * dx
u = (np.arange(24) + 0.5) / 24
a, b = np.interp(u, F, g), np.interp(u, G, g)
t = np.linspace(0, 1, 61)
table("l18_straight", t=t, **{f"x{k}": a[k] + t * (b[k] - a[k]) for k in range(24)})
w = 3 * t**2 - 2 * t**3 + 0.10 * np.sin(4 * np.pi * t)               # the fraction h(t) of the journey completed
table("l18_wavy", t=t, **{f"x{k}": a[k] + w * (b[k] - a[k]) for k in range(24)})
tt = np.linspace(0, 1, 200001)
wd = 6 * tt - 6 * tt**2 + 0.10 * 4 * np.pi * np.cos(4 * np.pi * tt)
num.set("wavy", np.trapezoid(wd**2, tt), ".2f")
# ---- energy of the mixture path between the bell curves of Lesson 7.  At a given place the traffic F - G does
#      not depend on the time, and the time integral of 1/density can be done by hand.
p0, p1 = norm(-3, 0.6), norm(3, 1.0)
traffic = lambda x: np.where(x < 0, p0.cdf(x) - p1.cdf(x), p1.sf(x) - p0.sf(x))        # no cancellation in the tails


def fade(x):
    d = p1.logpdf(x) - p0.logpdf(x)                                    # (ln p1 - ln p0) / (p1 - p0), written safely
    return float(traffic(x)**2 / p0.pdf(x) * (1.0 if abs(d) < 1e-9 else d / np.expm1(d)))


cuts = (-15, -5, -3, -2, -1, 0, 1, 3, 6, 15)
E = sum(quad(fade, a, b, epsabs=1e-9, epsrel=1e-11, limit=500)[0] for a, b in zip(cuts, cuts[1:]))
num.set("mix.energy", E, ".0f"); num.set("mix.exact", 36 + 0.16, ".2f"); num.set("mix.ratio", E / 36.16, ".0f")
x = np.linspace(-12, 12, 240001); h = x[1] - x[0]; D2 = traffic(x)**2
print("energy", E, "ratio", E / 36.16, "on a fine grid in x", sum(fade(s) for s in x[::20]) * 20 * h)
for steps in (10, 100, 1000):                                          # what a uniform grid in time would have given
    s = (np.arange(steps) + 0.5) / steps
    v = np.mean([np.sum(D2 / ((1 - r) * p0.pdf(x) + r * p1.pdf(x))) * h for r in s]); num.set(f"grid{steps}", v, ".0f"); print(steps, v)
x = np.linspace(-6, 6.5, 6251); rho = (p0.pdf(x) + p1.pdf(x)) / 2; v = traffic(x) / rho
num.set("mix.vmax", v.max(), ".0f"); num.set("mix.where", x[np.argmax(v)], ".2f")
table("l18_fade", x=x[::25], rho=rho[::25], flux=traffic(x)[::25], v=v[::25])
num.write()
