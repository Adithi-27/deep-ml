import torch

def feature_scaling(data) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Standardize and Min-Max normalize input data using PyTorch.
    Input: Tensor or convertible of shape (m,n).
    Returns (standardized_data, normalized_data), both rounded to 4 decimals.
    """
    X = torch.as_tensor(data, dtype=torch.float)
    mean = X.mean(dim=0)
    std = X.std(dim=0, unbiased=False)
    max = X.max(dim=0).values 
    min = X.min(dim=0).values
    standardize = (X - mean)/ std 
    normalize = (X - min)/ (max - min)
    return torch.round(standardize, decimals=4), torch.round(normalize, decimals=4)
