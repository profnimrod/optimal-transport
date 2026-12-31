import numpy as np

def sinkhorn_soft(a, b, C, eps, rho, tol=1e-10):
    K = np.exp(-C / eps)
    v = np.ones(len(b))
    power = rho / (rho + eps)                    # close to 1 when rho is large
    for _ in range(100_000):
        u = (a / (K @ v)) ** power
        old, v = v, (b / (K.T @ u)) ** power
        if np.abs(np.log(v / old)).max() < tol:  # have the scalings settled?
            return u[:, None] * K * v
    raise RuntimeError("the scalings have not settled: use more rounds")

x = np.array([0.0, 1.0, 2.0, 3.0])
a = np.array([1.0, 1.0, 1.0, 0.0]) + 1e-12
b = np.array([0.0, 1.0, 1.0, 0.5]) + 1e-12       # less is wanted than there is
C = (x[:, None] - x)**2
for rho in (0.1, 1.0, 10.0):
    P = sinkhorn_soft(a, b, C, 0.05, rho)
    sent, got = np.round(P.sum(1)[:3], 2), np.round(P.sum(0)[1:], 2)
    print(f"rho = {rho}: sent {sent}  received {got}  total {P.sum():.2f}")
