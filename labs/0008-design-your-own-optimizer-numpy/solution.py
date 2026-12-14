# --- cell 1 ---
import numpy as np

def optimizer_step(param, grad, state, lr):
    '''
    Update a parameter using its gradient.
    
    Args:
        param: numpy array - current parameter values (any shape)
        grad: numpy array - gradient of loss w.r.t. param (same shape)
        state: dict - persists between calls, use to store any needed values
                      Example: state = {'step': 5, 'momentum': np.array([...])}
                      First call: state = {} (empty dict)
        lr: float - learning rate
    
    Returns:
        new_param: numpy array - updated parameter (must be same shape as param)
        state: dict - updated state dictionary
    '''
    # TODO: Implement your optimizer update rule
    # Hint: Think about gradient descent and how to use the gradient to update the parameter
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    weight_decay = 1e-4
    if len(state)==0:
        state = {"m" : np.zeros_like(param),
                 "v" : np.zeros_like(param),
                 "t" : 0}
    m = state["m"]
    v = state["v"]
    t = state["t"] + 1
    m = beta1*m+(1-beta1)*grad
    v = beta2*v+(1-beta2)*(grad**2)
    m_hat = m/(1-beta1**t)
    v_hat = v/(1-beta2**t)
    adam_update = m_hat/(np.sqrt(v_hat)+eps)
    new_param = param - lr * (adam_update + weight_decay*param)
    state = {"m":m,
             "v":v,
             "t":t}
    
    return new_param, state