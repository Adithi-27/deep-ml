import torch

def linear_regression_gradient_descent(X, y, alpha, iterations) -> torch.Tensor:
    """
    Perform linear regression using gradient descent with PyTorch autograd.

    Args:
        X: Feature matrix (m, n) - can be tensor or array-like
        y: Target vector (m,) - can be tensor or array-like  
        alpha: Learning rate
        iterations: Number of gradient descent iterations
    
    Returns:
        Learned weights as a 1D tensor of shape (n,)
    """
    X_t = torch.as_tensor(X, dtype=torch.float32)
    y_t = torch.as_tensor(y, dtype=torch.float32).reshape(-1, 1)
    m, n = X_t.shape
    theta = torch.zeros((n, 1), requires_grad=True)
    
    for _ in range (iterations):
        loss = ((X_t@theta - y_t)**2).sum()/(2*m) 
        loss.backward() # autograd completes dl/theta
        with torch.no_grad(): # update with no.grads()
            theta -= alpha * theta.grad
        theta.grad.zero_() # set theta to zero / gradient accumulates
    return theta.detach().flatten() # detach-returns a plain tensor without gradient hist