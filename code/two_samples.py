import numpy as np

rng = np.random.default_rng(22)
x = rng.standard_normal((80, 5))                  # last month: 80 records of 5 readings
y = rng.standard_normal((80, 5))                  # this month
y[:, 0] *= 1.8                                    # one reading has become more erratic

T = rng.standard_normal((200, 5))                 # 200 fixed directions
T /= np.linalg.norm(T, axis=1, keepdims=True)

def distance(x, y):                               # squared sliced distance
    return 5 * np.mean((np.sort(x @ T.T, axis=0) - np.sort(y @ T.T, axis=0))**2)

seen = distance(x, y)
pool = np.vstack([x, y])
chance = []
for _ in range(999):                              # shuffle the labels and measure again
    p = rng.permutation(160)
    chance.append(distance(pool[p[:80]], pool[p[80:]]))
chance = np.array(chance)
print(f"distance seen {seen:.3f}; by chance {chance.mean():.3f} on average")
print(f"p-value {(1 + np.sum(chance >= seen)) / 1000:.3f}")
for j in range(5):                                # which reading has changed?
    gap = np.mean(np.abs(np.sort(x[:, j]) - np.sort(y[:, j])))
    print(f"  reading {j + 1}: W1 = {gap:.2f}")
