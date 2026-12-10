import math
import numpy as np

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    X = np.array(features, dtype=float)
    y = np.array(labels, dtype= float)
    w = np.array(weights, dtype=float)
    z = X@w+bias
    p = 1 / (1 + np.exp(-z))
    mse = np.mean((p-y)**2)
    return np.round(p,4).tolist(), round(float(mse),4)