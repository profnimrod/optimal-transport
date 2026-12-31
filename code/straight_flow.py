import numpy as np

m0, s0, m1, s1 = 0.0, 1.0, 3.0, 0.5              # from N(0, 1) to N(3, 0.25)

def velocity(x, t):                              # the flow along the transport path
    m, s = (1 - t) * m0 + t * m1, (1 - t) * s0 + t * s1
    return (m1 - m0) + (s1 - s0) / s * (x - m)

rng = np.random.default_rng(18)
x0 = m0 + s0 * rng.standard_normal(200_000)
target = m1 + s1 / s0 * (x0 - m0)                # where the best map sends each grain
for steps in (1, 2, 10):
    x, dt, energy = x0.copy(), 1 / steps, 0.0
    for k in range(steps):
        v = velocity(x, k * dt)
        energy += np.mean(v**2) * dt
        x += v * dt
    worst = np.abs(x - target).max()
    print(f"{steps:2d} steps: mean {x.mean():.3f}  sd {x.std():.3f}  "
          f"energy {energy:.3f}  exact: {worst < 1e-12}")
print("squared distance", (m0 - m1)**2 + (s0 - s1)**2)
