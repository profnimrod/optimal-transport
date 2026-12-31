import numpy as np

def softmin(M, eps, axis):                        # a smooth version of the minimum
    m = M.min(axis=axis, keepdims=True)
    return m.squeeze(axis) - eps * np.log(np.exp((m - M) / eps).sum(axis=axis))

def sinkhorn(a, b, C, eps, tol=1e-6):
    if min(a.min(), b.min()) <= 0:
        raise ValueError("remove the points that have no weight")
    f, g = np.zeros(len(a)), np.zeros(len(b))     # prices in place of scalings
    for rounds in range(1, 200_001):
        f = softmin(C - g, eps, axis=1) + eps * np.log(a)
        g = softmin(C - f[:, None], eps, axis=0) + eps * np.log(b)
        P = np.exp((f[:, None] + g - C) / eps)
        if np.abs(P.sum(1) - a).sum() < tol:      # are the rows right as well?
            return P, rounds
    raise RuntimeError("the rows are still wrong: use more rounds or a larger eps")

x = np.linspace(0, 1, 50)
a = np.full(50, 1 / 50)                           # even
b = (1 + x) / np.sum(1 + x)                       # rising to the right
C = (x[:, None] - x)**2
for eps in (0.1, 0.01, 0.001):
    P, rounds = sinkhorn(a, b, C, eps)
    print(f"eps = {eps}: travel cost {np.sum(P * C):.5f} after {rounds} rounds")
print(f"smallest entry of exp(-C/eps) at eps = 0.001: {np.exp(-C / 0.001).min()}")
