
import torch

def matrix_dot_vector(a, b) -> torch.Tensor:
    """
    Compute the product of matrix a and vector b.
    Returns a 1-D tensor or tensor(-1) if dimensions mismatch.
    """
    a = torch.as_tensor(a)
    b = torch.as_tensor(b, dtype=a.dtype, device=a.device)

    # Check dimensions
    if a.ndim != 2 or b.ndim != 1:
        return torch.tensor(-1)

    # Check compatibility: (n, m) @ (m,) -> (n,)
    if a.shape[1] != b.shape[0]:
        return torch.tensor(-1)

    return torch.mv(a, b)
