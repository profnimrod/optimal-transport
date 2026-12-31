import numpy as np
from itertools import permutations
from scipy.optimize import linear_sum_assignment

C = np.array([[2, 1, 5],            # minutes from taxi (row) to caller (column)
              [6, 3, 4],
              [9, 6, 8]])
for p in permutations(range(3)):    # every way to pair three taxis with three callers
    print([j + 1 for j in p], "total", sum(C[i, p[i]] for i in range(3)))
rows, cols = linear_sum_assignment(C)    # the library routine, for comparison
print("best:", cols + 1, "total", C[rows, cols].sum())
