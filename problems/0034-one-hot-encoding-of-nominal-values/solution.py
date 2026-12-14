import torch
from typing import Optional
import torch.nn.functional as F

def to_categorical(x: torch.Tensor, n_col: Optional[int] = None) -> torch.Tensor:
    """
    Perform one-hot encoding on a 1D integer tensor `x`. If `n_col` is not provided, infer it from the max value in `x`.
    """
    x_t = torch.as_tensor(x, dtype=torch.long)
    n_col = int(x_t.max()) + 1 if n_col is None else n_col
    return F.one_hot(x_t, num_classes=n_col).float()
