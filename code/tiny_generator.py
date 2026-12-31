import numpy as np

rng = np.random.default_rng(20)

def data(n):                                      # a bent band of points
    s = 2 * rng.random(n) - 1
    return np.c_[2 * s, 1.5 * s**2 - 0.5] + 0.05 * rng.standard_normal((n, 2))

sizes = [2, 64, 64, 2]
W = [rng.standard_normal((m, n)) * np.sqrt(2 / m) for m, n in zip(sizes, sizes[1:])]
c = [np.zeros(n) for n in sizes[1:]]

def generator(z):                                 # noise in, points out
    h1 = np.maximum(z @ W[0] + c[0], 0)
    h2 = np.maximum(h1 @ W[1] + c[1], 0)
    return h1, h2, h2 @ W[2] + c[2]

def sliced_slope(x, y, slices=32):              # distance, and which way to move each x
    push, total = np.zeros_like(x), 0.0
    for t in rng.standard_normal((slices, 2)):
        t /= np.linalg.norm(t)
        i, j = np.argsort(x @ t), np.argsort(y @ t)
        gap = x[i] @ t - y[j] @ t                 # partners along this direction
        push[i] += np.outer(gap, t)
        total += np.mean(gap**2)
    return 2 * total / slices, 4 * push / (slices * len(x))

for k in range(3001):
    z = rng.standard_normal((500, 2))
    h1, h2, x = generator(z)
    loss, d2 = sliced_slope(x, data(500))
    if k % 1000 == 0:
        print(f"step {k}: squared sliced distance {loss:.4f}")
    d1 = (d2 @ W[2].T) * (h2 > 0)                # carry the slopes back, layer by layer
    d0 = (d1 @ W[1].T) * (h1 > 0)
    rate = 0.05 * (1 - k / 3001)
    for i, (a, d) in enumerate(((z, d0), (h1, d1), (h2, d2))):
        W[i] -= rate * a.T @ d
        c[i] -= rate * d.sum(0)
floor = sliced_slope(data(500), data(500))[0]
print(f"two sets of real points: {floor:.4f}")
