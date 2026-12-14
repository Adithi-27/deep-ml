import numpy as np

def to_categorical(x, n_col=None):
    if n_col is None:
        n_col = x.max() + 1
    out = np.zeros((x.shape[0], n_col))
    out[np.arange(x.shape[0]), x] = 1
    return out