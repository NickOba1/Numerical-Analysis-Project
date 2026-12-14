import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from numlib import gauss_solve, solution_is_good, is_diagonally_dominant

# 1. load the data
matrix = pd.read_csv("data/6_overhead_matrix.csv", index_col=0)  # first column = row names
costs = pd.read_csv("data/6_overhead_direct_costs.csv")
A = matrix.to_numpy(dtype=float)                    # 3x3 matrix
b = costs["direct_cost_eur"].to_numpy(dtype=float)  # 3 direct costs
names = list(matrix.columns)                        # department names
print(matrix)
print(costs)
print(A.shape, b.shape)

# 2. solve with our own solver and check the answer
x = gauss_solve(A.copy(), b.copy())
for name, direct, true in zip(names, b, x):
    print(name, "direct:", direct, "true:", round(true, 2), "higher:", true > direct)
print("Puts back correctly:", solution_is_good(A, b, x))
print("Diagonally dominant:", is_diagonally_dominant(A))
print("Check only (NumPy):", np.allclose(x, np.linalg.solve(A, b)))

# 3. sensitivity: raise one direct cost at a time by 1%
others = []
for i, name in enumerate(names):
    new_b = b.copy()
    new_b[i] = new_b[i] * 1.01
    change = gauss_solve(A.copy(), new_b.copy()) - x   # new answer minus old
    print("\nRaise", name, "by 1%")
    for dept, euros, old in zip(names, change, x):
        print(f"  {dept}: +{euros:.2f} EUR (+{euros/old*100:.3f}%)")
    ripple = change.sum() - change[i]                  # effect on the other two only
    print(f"  Effect on the other two: {ripple:.2f} EUR")
    others.append(ripple)

# 4. tornado chart, largest effect on top
order = np.argsort(others)
plt.barh([names[i] for i in order], [others[i] for i in order])
plt.xlabel("Change in the other departments' true costs (EUR)")
plt.ylabel("Direct cost raised by 1%")
plt.title("How far a 1% booking error spreads")
plt.tight_layout()
plt.savefig("tornado_chart.png")
plt.show()