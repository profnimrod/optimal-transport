"""Lesson 11. Dividing a city among shops of given capacity."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from otutil import DATA, Numbers, run_snippet

num = Numbers("l11")
print(run_snippet("city"))
rng = np.random.default_rng(1101)
m = 8
shops = np.array([[0.14, 0.18], [0.30, 0.35], [0.42, 0.20], [0.22, 0.62], [0.50, 0.52], [0.62, 0.36], [0.45, 0.85], [0.85, 0.78]])
cap = np.full(m, 1 / m)
N = 400
g = (np.arange(N) + 0.5) / N
X = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)
D = ((X[:, None, :] - shops)**2).sum(2)
near = np.argmin(D, axis=1)
s0 = np.bincount(near, minlength=m) / len(X)
w = np.zeros(m)
for step in range(1500):
    ch = np.argmin(D - w, axis=1)
    s = np.bincount(ch, minlength=m) / len(X)
    w += 0.15 * (cap - s)
w -= w[0]
print("shares", np.round(s, 4), "w", np.round(w, 4))
num.set("near.min", 100 * s0.min(), ".0f"); num.set("near.max", 100 * s0.max(), ".0f")
num.set("err", 100 * np.abs(s - cap).max(), ".2f")
i = np.arange(len(X))
num.set("near.msq", D[i, near].mean(), ".4f"); num.set("fair.msq", D[i, ch].mean(), ".4f")
num.set("near.d", np.sqrt(D[i, near]).mean(), ".3f"); num.set("fair.d", np.sqrt(D[i, ch]).mean(), ".3f")
num.set("income", (cap * w).sum() + (D - w).min(1).mean(), ".4f")
kbig, ksmall = int(np.argmax(s0)), int(np.argmin(s0))
num.set("wbig", w[kbig] - w.mean(), ".3f"); num.set("wsmall", w[ksmall] - w.mean(), ".3f")
num.set("kbig", kbig + 1, "d"); num.set("ksmall", ksmall + 1, "d")
moved = np.mean(near != ch); num.set("moved", 100 * moved, ".0f"); num.set("near.km", 10 * np.sqrt(D[i, near]).mean(), ".2f"); num.set("fair.km", 10 * np.sqrt(D[i, ch]).mean(), ".2f")


def cells(w, name):
    """Corners of the cells |x - y_j|^2 - w_j <= |x - y_k|^2 - w_k, by clipping the unit square."""
    with open(DATA / name, "w", newline="\n") as f:
        for j in range(m):
            P = [np.array(p, float) for p in ((0, 0), (1, 0), (1, 1), (0, 1))]
            for k in range(m):
                if k == j or not P:
                    continue
                n = 2 * (shops[k] - shops[j])
                c = (shops[k]**2).sum() - (shops[j]**2).sum() - w[k] + w[j]
                Q = []
                for a, b in zip(P, P[1:] + P[:1]):
                    fa, fb = n @ a - c, n @ b - c
                    if fa <= 0:
                        Q.append(a)
                    if fa * fb < 0:
                        Q.append(a + (b - a) * fa / (fa - fb))
                P = Q
            x, y = np.array([p[0] for p in P]), np.array([p[1] for p in P])
            area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
            pts = " -- ".join(f"(axis cs:{p[0]:.4f},{p[1]:.4f})" for p in P)
            cx, cy = shops[j]
            cr = x * np.roll(y, -1) - np.roll(x, -1) * y                 # centre of the cell, for its label
            u, v = [((c + np.roll(c, -1)) * cr).sum() / (3 * cr.sum()) for c in (x, y)]
            if np.hypot(u - cx, v - cy) < 0.07: u, v = cx, cy + 0.06                # keep the label clear of the shop
            f.write(rf"\otcell{{{j + 1}}}{{{100 * area:.1f}}}{{(axis cs:{cx},{cy})}}{{{pts} -- cycle}}{{(axis cs:{u:.3f},{v:.3f})}}" + "\n")


cells(np.zeros(m), "l11_near.tex"); cells(w, "l11_fair.tex")
num.write()
