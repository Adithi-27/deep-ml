import numpy as np

def reshape_matrix(a: list[list[int|float]], new_shape: tuple[int, int]) -> list[list[int|float]]:
    # Convert input into numpy array
    a_np = np.array(a)
    # calculate the number of the element
    total_elements = a_np.size
    rows, cols = new_shape
    # Check whether reshapaing is possible
    if total_elements != rows*cols:
        return []
    # Reshape reshape_matrix
    reshaped_matrix = np.reshape(a_np, new_shape)
    # Convert back to python list
    return reshaped_matrix.tolist()

