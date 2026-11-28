import numpy as np

def cohere_layernorm(x, weight, eps: float = 1e-5):
    """Bias-less LayerNorm computed in float32.

    Args:
        x: numpy array of shape (..., D)
        weight: numpy array of shape (D,)
        eps: small constant for numerical stability
    Returns:
        numpy array of same shape and dtype as x
    """
    x = x.astype(np.float32)
    x_mean = np.mean(x, axis = -1, keepdims = True)
    x_var = np.var(x, axis = -1, keepdims = True)
    x_norm = (x - x_mean) / np.sqrt(x_var + eps)

    return weight * x_norm
