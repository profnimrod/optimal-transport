import numpy as np

def root(M):                              # square root of a covariance matrix
    w, V = np.linalg.eigh(M)
    if w.min() < -1e-9 * np.abs(w).max():
        raise ValueError("a covariance matrix cannot have a negative eigenvalue")
    return (V * np.sqrt(np.maximum(w, 0))) @ V.T      # removes rounding error only

def bell_map(S1, S2):                     # the best map is x -> m2 + A (x - m1)
    r = root(S1)
    ri = np.linalg.inv(r)
    return ri @ root(r @ S2 @ r) @ ri

m1, S1 = np.array([0, 0]), np.array([[4.0, 0.0], [0.0, 1.0]])
m2, S2 = np.array([3, 1]), np.array([[2.0, 1.0], [1.0, 2.0]])
A = bell_map(S1, S2)
r = root(S1)
W2sq = ((m1 - m2)**2).sum() + np.trace(S1 + S2 - 2 * root(r @ S2 @ r))
print("A =", np.round(A, 3).tolist())
print("A S1 A equals S2:", np.allclose(A @ S1 @ A, S2))
print(f"squared distance by formula {W2sq:.3f}")

rng = np.random.default_rng(10)
x = m1 + rng.standard_normal((1_000_000, 2)) @ r
y = m2 + (x - m1) @ A
print(f"average squared journey     {((x - y)**2).sum(1).mean():.3f}")
