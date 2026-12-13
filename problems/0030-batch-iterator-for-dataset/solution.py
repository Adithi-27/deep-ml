import torch
from torch.utils.data import TensorDataset, DataLoader

def batch_iterator(X, y=None, batch_size=64):
    """
    Batch iterator for a dataset represented as PyTorch tensors.

    Args:
        X: Tensor of shape (n_samples, n_features)
        y: Optional Tensor of shape (n_samples,)
        batch_size: Number of samples per batch

    Returns:
        List of Tensor batches (or [X_batch, y_batch] pairs if y is provided)
    """
    # Hint: Use DataLoader with shuffle=False to preserve sample order.
    X_t = torch.as_tensor(X)
    Dataset = TensorDataset(X_t) if y is None else TensorDataset(X_t, torch.as_tensor(y))
    loader = DataLoader(Dataset, batch_size=batch_size, shuffle=False)
    if y is None:
        return [xb for (xb, ) in loader]
    return [[xb, yb] for xb, yb in loader]




    