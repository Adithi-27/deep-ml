import torch

def svd_2x2(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute SVD of a 2x2 matrix.
    
    Args:
        A: 2x2 torch tensor
    
    Returns:
        U: 2x2 orthogonal tensor (left singular vectors)
        s: 1D tensor of singular values
        V: 2x2 tensor (right singular vectors)
    """

    A = torch.as_tensor(A, dtype=torch.float64)
    B = A.T @ A 
    p, q, r = B[0,0], B[0, 1], B[1,1]
    theta = 0.5 * torch.arctan2(2*q, p-r)
    c, s = torch.cos(theta), torch.sin(theta)
    Vc = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])
    AV = A@Vc 
    s = torch.linalg.norm(AV, dim=0)
    order = torch.argsort(s, descending=True)
    s, Vc, AV = s[order], Vc[:, order], AV[:, order]
    eps = 1e-12
    u1 = AV[:,0]/s[0] if s[0]>eps else torch.tensor([1.0, 0.0], dtype=torch.float64)
    u2 = torch.stack([-u1[1], u1[0]])
    if s[1] > eps and torch.dot(u2, AV[:, 1]) < 0:
        u2 = -u2 
    U = torch.stack([u1, u2])
    return U,s,Vc.T
