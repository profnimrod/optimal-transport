"""Lesson 19. The heat equation as a roll downhill."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from scipy.special import erf
from otutil import Numbers, run_snippet, table

num = Numbers("l19")
print(run_snippet("falling_heat"))
# ---- one careful step at a time for a bell curve: s - s_k = tau / s
for k, tau in enumerate((0.5, 0.1, 0.01), start=1):
    s = 1.0
    for _ in range(int(round(1 / tau))):
        s = 0.5 * (s + np.sqrt(s * s + 4 * tau))
    num.set(f"jko.s{k}", s, ".4f")
num.set("jko.exact", np.sqrt(3), ".4f")


def run(x, times, V1=None, dt=5e-6):
    out, t = [], 0.0
    for T in times:
        while t < T - 1e-12:
            push = 1 / np.diff(x); v = np.zeros(len(x)); v[1:] += push; v[:-1] -= push
            if V1 is not None: v -= V1(x)
            x = x + dt * v; t += dt
        out.append(x.copy())
    return out


def dens(x, lo, hi, m):
    """Density of the grains, from the gaps, at m positions."""
    n = len(x); mid = 0.5 * (x[1:] + x[:-1]); d = 1 / (n * np.diff(x))
    z = np.linspace(lo, hi, m)
    return z, np.interp(z, mid, d, left=0, right=0)


# ---- two different errors: too few grains, and too long a time step
law = lambda n, t: (1 - 1 / n**2) / 3 + 2 * (n - 1) / n * t
even = lambda n: (np.arange(n) + 0.5) / n * 2 - 1
for n in (25, 50, 100, 200):
    num.set(f"n{n}", run(even(n), (0.2,), dt=5e-6)[0].var(), ".4f"); num.set(f"law{n}", law(n, 0.2), ".4f")
for k, dt in enumerate((4e-4, 2e-4, 1e-4, 5e-5), start=1):
    num.set(f"dt{k}", run(even(50), (0.2,), dt=dt)[0].var(), ".4f")

n = 200
x0 = (np.arange(n) + 0.5) / n * 2 - 1
T = (0.02, 0.2, 1.0)
R = run(x0.copy(), T, dt=1e-5)
f = lambda x, t: 0.25 * (erf((x + 1) / np.sqrt(4 * t)) - erf((x - 1) / np.sqrt(4 * t)))
cols = {}
for k, (r, t) in enumerate(zip(R, T)):
    z, d = dens(r, -4, 4, 161); cols[f"g{k}"] = d; cols[f"e{k}"] = f(z, t)
    num.set(f"heat.err{k}", np.abs(d - f(z, t))[np.abs(z) < 0.95 * r.max()].max(), ".3f")
table("l19_heat", x=z, **cols)

# ---- with a landscape, V = 2 (x^2 - 1)^2 + 0.4 x, started from one narrow block
V = lambda x: 2 * (x * x - 1)**2 + 0.4 * x
V1 = lambda x: 8 * x * (x * x - 1) + 0.4
x0 = 0.6 + ((np.arange(n) + 0.5) / n - 0.5) * 0.8
T = np.r_[0.0, np.geomspace(0.002, 12.0, 40)]
R = run(x0.copy(), T, V1, dt=5e-6)
E = [np.mean(V(r)) - np.sum(np.log(n * np.diff(r))) / n for r in R]
zz = np.linspace(-6, 6, 200001); Z = np.exp(-V(zz)).sum() * (zz[1] - zz[0])
table("l19_energy", t=np.maximum(T, 1e-3), e=E)
num.set("free.start", E[0], ".2f"); num.set("free.end", E[-1], ".2f"); num.set("free.min", -np.log(Z), ".2f")
z, d = dens(R[-1], -2.2, 2.2, 177); _, d0 = dens(R[0], -2.2, 2.2, 177); _, d1 = dens(R[20], -2.2, 2.2, 177)
num.set("mid.t", T[20], ".2f")
table("l19_well", x=z, v=V(z), start=d0, mid=d1, end=d, true=np.exp(-V(z)) / Z)
num.write()
