import numpy as np

rng = np.random.default_rng(5)
n = 100_000
x = rng.random(n)                               # uniform between 0 and 1
y = rng.exponential(1.0, n)                     # exponential, mean 1

x, y = np.sort(x), np.sort(y)                   # put both in order, then pair them off
print(f"average distance            {np.mean(np.abs(x - y)):.3f}")
print(f"average squared distance    {np.mean((x - y)**2):.3f}   (theory 0.833)")
mix = y[rng.permutation(n)]                     # the same points, paired at random
print(f"the same, paired at random  {np.mean((x - mix)**2):.3f}   (theory 1.333)")
