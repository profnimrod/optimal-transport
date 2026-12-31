import numpy as np

n = 200
x = (np.arange(n) + 0.5) / n * 2 - 1              # grains spread evenly over [-1, 1]
dt, steps = 1e-5, 20_000                          # up to time t = 0.2
for k in range(steps):
    push = 1 / np.diff(x)                         # neighbours repel: 1 / gap
    v = np.zeros(n)
    v[1:] += push                                 # pushed right by the left neighbour
    v[:-1] -= push                                # pushed left by the right neighbour
    x += dt * v

print(f"variance of the grains   {x.var():.4f}")
print(f"heat equation, v0 + 2t   {1 / 3 + 2 * 0.2:.4f}")
