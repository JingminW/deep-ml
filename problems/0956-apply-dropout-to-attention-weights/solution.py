import numpy as np

def attention_dropout(attn_weights, values, dropout_rate, mask):
    """Apply dropout mask to attention weights and compute context vectors."""
    attn_weights = np.array(attn_weights)
    values = np.array(values)
    mask = np.array(mask)
    attn_weights = (attn_weights * mask) / (1 - dropout_rate)
    score = np.einsum("ld,dv->lv", attn_weights, values)
    return score
