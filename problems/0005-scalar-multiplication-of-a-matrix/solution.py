import torch

def scalar_multiply(matrix, scalar) -> torch.Tensor:
    """
    Multiply each element of a 2D matrix by a scalar using PyTorch.
    Inputs can be Python lists, NumPy arrays, or torch Tensors.
    Returns a 2D tensor of the same shape.
    """
    # Convert input to tensor
    m_t = torch.as_tensor(matrix, dtype=torch.float)
    rows, cols = m_t.shape
    result = torch.empty(
        (rows,cols),
        dtype=m_t.dtype,
        device=m_t.device
    )
    for i in range(rows):
        for j in range(cols):
            result[i, j] = m_t[i, j] * scalar
    return result
