import numpy as np

rng = np.random.default_rng(21)

def moons(n):                                     # the data: two half circles
    a, up = np.pi * rng.random(n), rng.random(n) < 0.5
    x = np.where(up, np.cos(a), 1 - np.cos(a)) - 0.5
    y = np.where(up, np.sin(a), 0.5 - np.sin(a)) - 0.25
    return np.c_[1.15 * x, 2 * y] + 0.07 * rng.standard_normal((n, 2))

def inputs(x, t):                                # what the network sees: place and time
    return np.c_[x, t, t**2, np.sin(np.pi * t), np.cos(np.pi * t)]

sizes = [6, 128, 128, 128, 2]
W = [rng.standard_normal((m, n)) * np.sqrt(2 / m) for m, n in zip(sizes, sizes[1:])]
c = [np.zeros(n) for n in sizes[1:]]

def network(z):                                   # returns the values at every layer
    h = [z]
    for i in range(4):
        z = h[-1] @ W[i] + c[i]
        h.append(np.maximum(z, 0) if i < 3 else z)
    return h

params = W + c
m1, m2 = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
rounds = 10_000
for k in range(1, rounds + 1):
    x0, x1 = rng.standard_normal((256, 2)), moons(256)      # noise and data
    t = rng.random((256, 1))
    h = network(inputs((1 - t) * x0 + t * x1, t))         # a point on the straight road
    d = 2 * (h[4] - (x1 - x0)) / 256                        # should give its velocity
    gW, gc = [0] * 4, [0] * 4
    for i in (3, 2, 1, 0):                                  # slopes, layer by layer
        gW[i], gc[i] = h[i].T @ d, d.sum(0)
        d = (d @ W[i].T) * (h[i] > 0)
    rate = 2e-3 * (1 - k / rounds)
    for p, g, u, v in zip(params, gW + gc, m1, m2):         # Adam's rule
        u += 0.1 * (g - u)
        v += 0.001 * (g * g - v)
        p -= rate * u / (1 - 0.9**k) / (np.sqrt(v / (1 - 0.999**k)) + 1e-8)

def generate(n, steps):                          # start from noise and go with the wind
    x = rng.standard_normal((n, 2))
    for k in range(steps):
        x += network(inputs(x, np.full((n, 1), k / steps)))[4] / steps
    return x

real = moons(20_000)
def near(q):                                      # share of points close to real data
    return np.mean([np.sqrt(((real - p)**2).sum(1).min()) < 0.1 for p in q])
noise = rng.standard_normal((2000, 2))
print(f"close to the data: pure noise {100 * near(noise):.0f}%")
for steps in (1, 2, 5, 50):
    print(f"  after {steps:2d} steps {100 * near(generate(2000, steps)):.0f}%")
