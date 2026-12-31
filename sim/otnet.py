"""A small neural network in NumPy with Adam's rule, and the two-moons data. Written to be read."""
import numpy as np

F = np.float32


def moons(n, rng, noise=0.07):
    """Points on two interleaved half circles, scaled so that each coordinate has a spread of about 1."""
    a = np.pi * rng.random(n)
    up = rng.random(n) < 0.5
    x = np.where(up, np.cos(a), 1 - np.cos(a))
    y = np.where(up, np.sin(a), 0.5 - np.sin(a))
    return (np.c_[x - 0.5, y - 0.25] * [1.15, 2.0] + noise * rng.standard_normal((n, 2))).astype(F)


class Net:
    """Three hidden layers. forward returns the output; backward turns a slope for the output into slopes
    for the weights; step applies Adam's rule and keeps a running average of the weights."""

    def __init__(self, sizes, rng):
        self.W = [(rng.standard_normal(s) * np.sqrt(2 / s[0])).astype(F) for s in zip(sizes, sizes[1:])]
        self.W[-1] *= 0.3
        self.c = [np.zeros(n, F) for n in sizes[1:]]
        self.p = self.W + self.c
        self.m = [np.zeros_like(q) for q in self.p]
        self.v = [np.zeros_like(q) for q in self.p]
        self.avg = [q.copy() for q in self.p]
        self.k = 0

    def forward(self, z, average=False):
        p = self.avg if average else self.p
        L = len(self.W)
        h = [z.astype(F)]
        for i in range(L):
            z = h[-1] @ p[i] + p[L + i]
            h.append(np.maximum(z, 0) if i < L - 1 else z)
        if not average:
            self.h = h
        return h[-1]

    def backward(self, d):
        L, h = len(self.W), self.h
        gW, gc = [0] * L, [0] * L
        d = d.astype(F)
        for i in reversed(range(L)):
            gW[i], gc[i] = h[i].T @ d, d.sum(0)
            d = (d @ self.W[i].T) * (h[i] > 0)
        return gW + gc

    def step(self, g, rate, keep=0.999):
        self.k += 1
        for q, s, m, v, a in zip(self.p, g, self.m, self.v, self.avg):
            m += 0.1 * (s - m); v += 0.001 * (s * s - v)
            q -= F(rate) * (m / F(1 - 0.9**self.k)) / (np.sqrt(v / F(1 - 0.999**self.k)) + F(1e-8))
            a += F(1 - min(keep, self.k / (self.k + 10))) * (q - a)
