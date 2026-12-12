import torch

def svd_2x2_singular_values(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute SVD of a 2x2 matrix using one Jacobi rotation.
    
    Args:
        A: A 2x2 torch tensor
    
    Returns:
        Tuple (U, S, Vt) where A ≈ U @ diag(S) @ Vt
    """
    A = torch.as_tensor(A, dtype=torch.float64)
    B = A.T @ A
    p, q, r = B[0,0], B[0,1], B[1,1]
    theta = 0.5 * torch.arctan2(2*q, p-r)
    c, s = torch.cos(theta), torch.sin(theta)
    V = torch.stack([torch.stack([c,-s]), torch.stack([s, c])])
    lam = torch.diagonal(V.T @ B @ V)
    order = torch.argsort(lam, descending=True)
    lam, V = lam[order], V[:, order]
    S = torch.sqrt(torch.clamp(lam, min=0))
    U = (A@V)/S
    return U.float(), S.float(), V.T.float()