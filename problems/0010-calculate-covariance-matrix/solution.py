import torch

def calculate_covariance_matrix(vectors) -> torch.Tensor:
    """
    Calculate the covariance matrix for given feature vectors using PyTorch.
    Input: 2D array-like of shape (n_features, n_observations).
    Returns a tensor of shape (n_features, n_features).
    """
    X = torch.as_tensor(vectors, dtype=torch.float)
    N = X.shape[1]
    Xc = X - X.mean(dim=1, keepdim=True)
    cov = Xc @ Xc.T/ (N-1)
    return torch.cov(X)
