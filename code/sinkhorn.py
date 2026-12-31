import numpy as np

a = np.array([5., 3., 2.])                    # trays baked
b = np.array([4., 3., 3.])                    # trays ordered
C = np.array([[1., 3., 4.], [2., 8., 6.], [7., 9., 5.]])

def sinkhorn(a, b, C, eps, rounds=1000):
    K = np.exp(-C / eps)                      # cheap journeys get large weights
    v = np.ones(len(b))
    for _ in range(rounds):
        u = a / (K @ v)                       # make the rows add up
        v = b / (K.T @ u)                     # make the columns add up
    return u[:, None] * K * v

for eps in (5.0, 1.0, 0.25):
    P = sinkhorn(a, b, C, eps)
    error = np.abs(P.sum(1) - a).max()        # the columns are right by construction
    print(f"eps = {eps}: travel cost {np.sum(P * C):.2f}, row error {error:.6f}")
    print(np.round(P, 2))
