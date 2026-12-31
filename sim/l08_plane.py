"""Lesson 8. A landscape and its gradient, and what a matrix does to a square."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread, so that the digits do not depend on the number of cores
import numpy as np
from otutil import Numbers, table

num = Numbers("l08")
g = np.linspace(-1.8, 1.8, 7)
gx, gy = [a.ravel() for a in np.meshgrid(g, g)]
# landscape phi = x^2/2 + y^2 : arrows are its gradient, drawn at a fifth of their length
table("l08_arrows", x=gx, y=gy, u=0.2 * gx, v=0.2 * 2 * gy)
A = np.array([[1.5, 0.5], [0.5, 1.0]])
num.set("det", np.linalg.det(A), ".2f")
w, V = np.linalg.eigh(A)
num.set("eig1", w[1], ".2f"); num.set("eig2", w[0], ".2f")
num.set("ang", np.degrees(np.arctan2(V[1, 1], V[0, 1])) % 180, ".0f")
rng = np.random.default_rng(801)
P = rng.random((900, 2)) * 2 - 1
table("l08_square", x=P[:, 0], y=P[:, 1], ax=(P @ A.T)[:, 0], ay=(P @ A.T)[:, 1])
num.write()
