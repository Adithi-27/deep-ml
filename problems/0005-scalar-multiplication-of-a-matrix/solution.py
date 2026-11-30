import numpy as np
def scalar_multiply(matrix: list[list[int|float]], scalar: int|float) -> list[list[int|float]]:
    rows = len(matrix)
    cols = len(matrix[0]) if rows>0 else 0
    result = []
    for i in range(rows):
        new_row = []
        for j in range(cols):
            new_row.append(matrix[i][j]*scalar)
        result.append(new_row)
    return result