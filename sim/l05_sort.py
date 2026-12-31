"""Lesson 5. Sorting solves transport on a line."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from otutil import Numbers, run_snippet, table

num = Numbers("l05")
print(run_snippet("sort_match"))
# uniform to exponential, T(u) = -ln(1-u): E(T-U)^2 = 2 + 1/3 - 2 E[UT] with E[UT] = 3/4, which is 5/6
u = (np.arange(4000000) + 0.5) / 4000000
T = -np.log1p(-u)
num.set("ue.w2sq", np.mean((T - u)**2), ".3f"); num.set("ue.w1", np.mean(np.abs(T - u)), ".3f")
print("indep", np.mean(T**2) + 1 / 3 - 2 * 1 * 0.5, "ordered", 2 + 1 / 3 - 2 * np.mean(u * T))

# ---- the smooth pile and hole of Lesson 1
g = np.linspace(0, 10, 20001); dx = g[1] - g[0]
p = np.where(np.abs(g - 2.4) < 1.9, np.cos((g - 2.4) * np.pi / 3.8)**2, 0)
q = 0.55 * np.exp(-(g - 6.4)**2 / (2 * 0.45**2)) + 0.75 * np.exp(-(g - 8.3)**2 / (2 * 0.5**2))
p /= p.sum() * dx; q /= q.sum() * dx
F, G = np.cumsum(p) * dx, np.cumsum(q) * dx
keep = (g > 0.52) & (g < 4.28)
xs = g[keep][::40]
Tm = np.interp(np.interp(xs, g, F), G, g)
table("l05_map", x=xs, T=Tm)
table("l05_dens", x=g[::60], p=p[::60], q=q[::60], F=F[::60], G=G[::60])
num.set("sand.w1", np.abs(F - G).sum() * dx, ".2f")
v = (np.arange(200000) + 0.5) / 200000
num.set("sand.w2", np.sqrt(np.mean((np.interp(v, F, g) - np.interp(v, G, g))**2)), ".2f")
num.set("sand.gap", np.interp(0.4229, G, g), ".2f")
num.set("sand.left", 0.55 * 0.45 / (0.55 * 0.45 + 0.75 * 0.5), ".3f")

# ---- three costs, two pairs of points: x = 0, 1; y = 2, 5
for tag, h in (("sqrt", lambda d: d**0.5), ("one", lambda d: d), ("sq", lambda d: d**2)):
    num.set(f"cost.{tag}.ord", h(2.) + h(4.), ".3f"); num.set(f"cost.{tag}.cross", h(5.) + h(1.), ".3f")
num.write()
