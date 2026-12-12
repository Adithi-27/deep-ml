import torch
from typing import Tuple

def shuffle_data(X, y, seed=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Randomly shuffle X and y together, maintaining the correspondence between samples.
    """
    X_t, y_t = torch.as_tensor(X), torch.as_tensor(y)
    rng = np.random.default_rng(seed)
    idx = torch.as_tensor(rng.permutation(X_t.shape[0]))
    return X_t[idx], y_t[idx]
    
