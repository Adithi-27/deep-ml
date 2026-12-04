import numpy as np
def solve_jacobi(A: np.ndarray, b: np.ndarray, n: int) -> list:
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x = np.zeros(len(b))
    D = np.diag(A) # extracts diagonals
    R = A - np.diagflat(D) # Remove diagonal elements
    for _ in range(n):
        x_new = (b-R@x)/D 
        x = x_new

    return np.round(x, 4)