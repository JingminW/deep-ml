import numpy as np

def zero_init_rmsnorm(x, weight, eps=1e-5):
    """
    RMSNorm with (1 + weight) scaling, computed in float32 and cast back.

    Args:
        x: numpy array of shape (..., D)
        weight: numpy array of shape (D,)
        eps: small constant for numerical stability

    Returns:
        A nested Python list with the same shape as x.
    """
    rms = np.mean(x ** 2, axis = -1, keepdims = True)
    rms_norm = x / np.sqrt(rms + eps)

    return rms_norm * (1 + weight)
