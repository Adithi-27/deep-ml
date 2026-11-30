import torch

def transpose_matrix(a) -> torch.Tensor:
    """
    Transpose a 2D matrix using PyTorch.
    
    Args:
        a: A 2D matrix (can be list, numpy array, or torch.Tensor)
    
    Returns:
        A transposed torch.Tensor
    """
    a_t = torch.as_tensor(a)
    rows, cols = a_t.shape

    # Create an emppty output tensor
    result = torch.empty(
        (cols, rows),
        dtype = a_t.dtype,
        device = a_t.device
    )

    for i in range(rows):
        for j in range(cols):
            result[j,i]=a_t[i,j]
    return result