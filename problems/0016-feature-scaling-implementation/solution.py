import numpy as np

def feature_scaling(data: np.ndarray) -> (np.ndarray, np.ndarray):
    X = np.array(data, dtype=float)
    mean, std = X.mean(axis=0), X.std(axis=0)
    max, min = X.max(axis=0), X.min(axis=0)
    standardized = (X - mean)/ std 
    normalized = (X - min) / (max - min)
    return np.round(standardized, decimals=4), np.round(normalized, decimals=4)