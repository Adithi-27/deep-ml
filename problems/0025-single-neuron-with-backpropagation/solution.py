import torch
import torch.nn as nn

def train_neuron(features: torch.Tensor, labels: torch.Tensor, initial_weights: torch.Tensor, initial_bias: float, learning_rate: float, epochs: int) -> tuple[list[float], float, list[float]]:
    """
    Simulates a single neuron with sigmoid activation and trains it using
    backpropagation with MSE loss via SGD.

    Args:
        features: Input feature tensor of shape (n_samples, n_features)
        labels: Binary label tensor of shape (n_samples,)
        initial_weights: Initial weight tensor of shape (n_features,)
        initial_bias: Initial bias scalar
        learning_rate: Learning rate for SGD
        epochs: Number of training epochs

    Returns:
        Tuple of (updated_weights, updated_bias, mse_values) all rounded to 4 decimal places
    """
    X = torch.as_tensor(features, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.float64)
    w = torch.as_tensor(initial_weights, dtype=torch.float64).clone().requires_grad_(True)
    b = torch.tensor(float(initial_bias), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.SGD([w,b], lr=learning_rate)
    mse_values = []
    for _ in range(epochs):
        z = X@w+b 
        p = torch.sigmoid(z)
        loss = torch.mean((p-y)**2)
        mse_values.append(round(loss.item(), 4))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return [round(v,4) for v in w.tolist()], round(b.item(), 4), mse_values










