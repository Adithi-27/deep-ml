import numpy as np
def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):
    X = np.array(features, dtype=float)
    y = np.array(labels, dtype=float)
    w = np.array(initial_weights, dtype=float)
    b = float(initial_bias)
    m = len(y)
    mse_val = []
    for _ in range (epochs):
        z = X@w+b
        p = 1 / (1 + np.exp(-z))
        mse_val.append(round(float(np.mean((p-y)**2)), 4))
        delta = (2/m)*(p-y)*p*(1-p)
        w -= learning_rate * (X.T@delta)
        b -= learning_rate * delta.sum()
    return np.round(w,4).tolist(), round(float(b), 4), mse_val