import numpy as np

n = 60
g = (np.arange(n) + 0.5) / n
X, Y = np.meshgrid(g, g)
r = np.hypot(X - 0.5, Y - 0.5)
ring = ((r > 0.24) & (r < 0.36)) * 1.0
dx, dy = abs(X - 0.5), abs(Y - 0.5)
bars = (np.minimum(dx, dy) < 0.07) & (np.maximum(dx, dy) < 0.38)
shapes = [p / p.sum() for p in (ring, bars * 1.0)]

eps = 0.002
k = np.exp(-(g[:, None] - g)**2 / eps)
blur = lambda P: k @ P @ k + 1e-300             # K, applied along rows and then columns

def average(shapes, weights, rounds=200):
    v = [np.ones((n, n)) for _ in shapes]
    for _ in range(rounds):
        back = [blur(p / blur(w)) for p, w in zip(shapes, v)]
        q = np.exp(sum(t * np.log(b) for t, b in zip(weights, back)))
        v = [q / b for b in back]                # every plan must end at the same q
    return q

q = average(shapes, [0.5, 0.5])
print("total sand:", round(q.sum(), 6))
print("spread: ring %.3f, cross %.3f, average %.3f" % tuple(
    np.sqrt((p * r**2).sum()) for p in (*shapes, q)))
