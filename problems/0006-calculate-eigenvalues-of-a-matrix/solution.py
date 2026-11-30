import numpy as np
def calculate_eigenvalues(matrix: list[list[float|int]]) -> list[float]:
    A = np.array(matrix, dtype=float)

    # Extract elements
    a, b = A[0]
    c, d = A[1]

    # Calculate traces and determinant
    trace = a + d
    determinant = a*d-b*c
    #Discriminant
    discriminant = trace**2-4*determinant
    # Calculate calculate_eigenvalues
    sqrt_disc=np.sqrt(discriminant)
    lambda1 = (trace+sqrt_disc)/2
    lambda2 = (trace-sqrt_disc)/2
    return sorted([lambda1, lambda2], reverse=True)