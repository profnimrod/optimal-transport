import numpy as np

def sliced_W2(x, y, slices, rng):
    d = x.shape[1]
    total = 0.0
    for _ in range(slices):
        t = rng.standard_normal(d)
        t /= np.linalg.norm(t)                    # a random direction
        total += np.mean((np.sort(x @ t) - np.sort(y @ t))**2)
    return np.sqrt(d * total / slices)    # over all directions, a shift would be exact

rng = np.random.default_rng(16)
n, d = 20_000, 10
x = rng.standard_normal((n, d))
shift = np.zeros(d); shift[0] = 1.0
for name, y in (("same distribution", rng.standard_normal((n, d))),
                ("shifted by 1", rng.standard_normal((n, d)) + shift),
                ("stretched by 1.5", rng.standard_normal((n, d)) * 1.5)):
    print(f"{name:18s} {sliced_W2(x, y, 200, rng):.3f}")
print(f"true W2 for the stretch: 0.5 sqrt(10) = {0.5 * np.sqrt(d):.3f}")
