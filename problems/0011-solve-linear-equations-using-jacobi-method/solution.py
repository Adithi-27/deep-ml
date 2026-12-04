import torch

def solve_jacobi(A, b, n) -> torch.Tensor:
    """
    Solve Ax = b using the Jacobi iterative method for n iterations.
    A: (m,m) tensor; b: (m,) tensor; n: number of iterations.
    Returns a 1-D tensor of length m, rounded to 4 decimals.
    """
    A_t = torch.as_tensor(A, dtype=torch.float)
    b_t = torch.as_tensor(b, dtype=torch.float)
    x = torch.diag(A)
    D = torch.diag(A)
    R = A - torch.diag(D)
    for _ in range(n):
        x_new = (b - R@x)/D 
        x = x_new
    return torch.round(x, decimals=1)
    
