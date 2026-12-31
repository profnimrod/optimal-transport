import numpy as np
from scipy.optimize import linear_sum_assignment

def auction(C, eps):
    n = len(C)
    price = np.zeros(n)                       # what a taxi must pay for each caller
    owner = np.full(n, -1)                    # which taxi has each caller at present
    waiting, bids = list(range(n)), 0
    while waiting:
        i = waiting.pop()                     # a taxi without a caller makes a bid
        total = C[i] + price
        j = np.argmin(total)                  # its favourite caller
        second = np.partition(total, 1)[1] if n > 1 else total[j]      # the next best
        price[j] += second - total[j] + eps   # bid just enough to be indifferent
        if owner[j] >= 0:
            waiting.append(owner[j])          # the previous owner is outbid
        owner[j], bids = i, bids + 1
    return owner, price, bids

def report(C, eps):
    owner, price, bids = auction(C, eps)
    cost = C[owner, np.arange(len(C))].sum()
    income = (C + price).min(axis=1).sum() - price.sum()       # no pairing costs less
    print(f"  eps = {eps}: cost {cost}, at least {income:.1f}, bids {bids}")

taxis = np.array([[2, 1, 5], [6, 3, 4], [9, 6, 8]])
print("three taxis")
report(taxis, 0.3)
rng = np.random.default_rng(12)
C = rng.integers(1, 1001, (200, 200))         # whole-number costs from 1 to 1000
r, c = linear_sum_assignment(C)
print("two hundred, exact:", C[r, c].sum())
for eps in (50, 5, 0.5, 0.004):
    report(C, eps)
