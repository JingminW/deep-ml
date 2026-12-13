import numpy as np

def elu(x: float, alpha: float = 1.0) -> float:
    if x > 0:
        val = x
    else:
        val = alpha * np.expm1(x)

    return round(float(val), 4)