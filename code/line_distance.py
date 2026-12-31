import numpy as np
from scipy.stats import wasserstein_distance

def W(x, y, r):                          # x and y: equally many points on a line
    return np.mean(np.abs(np.sort(x) - np.sort(y))**r) ** (1 / r)

x = np.zeros(100)
y = np.zeros(100); y[0] = 50.0           # one reading in a hundred has gone astray
print("W1 =", W(x, y, 1), "  W2 =", W(x, y, 2))
print("SciPy's W1 =", round(wasserstein_distance(x, y), 6))
