import numpy as np

shops = np.array([[0.2, 0.2], [0.5, 0.4], [0.4, 0.7], [0.8, 0.8]])
capacity = np.array([0.25, 0.25, 0.25, 0.25])
g = (np.arange(200) + 0.5) / 200                       # customers on a fine grid
X = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)
D = ((X[:, None, :] - shops)**2).sum(2)                # squared distance to every shop

w = np.zeros(4)                                        # one discount for each shop
for step in range(301):
    choice = np.argmin(D - w, axis=1)                  # everyone takes the best offer
    count = np.bincount(choice, minlength=4)           # customers in each cell
    if step % 100 == 0:
        print(step, "customers", count, "discounts", np.round(w - w[0], 3))
    w += 0.3 * (capacity - count / len(X))             # too quiet: raise the discount
