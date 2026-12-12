import numpy as np

def svd_2x2_singular_values(A: np.ndarray) -> tuple:
    """
    Compute SVD of a 2x2 matrix using one Jacobi rotation.
    
    Args:
        A: A 2x2 numpy array
    
    Returns:
        Tuple (U, S, Vt) where A ≈ U @ diag(S) @ Vt
        - U: 2x2 orthogonal matrix
        - S: length-2 array of singular values
        - Vt: 2x2 orthogonal matrix (transpose of V)
    """
    A = np.array(A, dtype=float)
    B = A.T @ A
    p, q, r = B[0,0], B[0,1], B[1,1]
    theta = 0.5* np.arctan2(2*q, p-r)
    c, s = np.cos(theta), np.sin(theta)
    V = np.array([[c, -s], [s,c]])
    lam = np.diag(V.T@B@V)
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    S = np.sqrt(np.maximum(lam, 0))
    U = (A @ V) / S 
    return U, S, V.T