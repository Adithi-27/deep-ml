import numpy as np
import math

def svd_2x2(A: np.ndarray) -> tuple:
    """
    Compute SVD of a 2x2 matrix.
    
    Args:
        A: 2x2 numpy array
    
    Returns:
        U: 2x2 orthogonal matrix (left singular vectors)
        s: 1D array of singular values
        V: 2x2 matrix (right singular vectors)
    """
    A = np.array(A, dtype=float)
    B = A.T @ A 
    p, q, r = B[0,0], B[0, 1], B[1,1]
    theta = 0.5 * np.arctan2(2*q, p-r)
    c, s = np.cos(theta), np.sin(theta)
    Vc = np.array([[c, -s], [s, c]])
    AV = A@Vc 
    s = np.linalg.norm(AV, axis=0)
    order = np.argsort(s)[::-1]
    s, Vc, AV = s[order], Vc[:, order], AV[:, order]
    eps = 1e-12
    u1 = AV[:,0]/s[0] if s[0]>eps else np.array([1.0, 0.0])
    u2 = np.array([-u1[1], u1[0]])
    if s[1] > eps and np.dot(u2, AV[:, 1]) < 0:
        u2 = -u2 
    U = np.column_stack([u1, u2])
    return U,s,Vc.T




