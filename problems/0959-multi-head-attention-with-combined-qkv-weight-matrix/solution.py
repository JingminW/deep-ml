import numpy as np

def mha_combined_qkv(x, W_qkv, W_out, num_heads):
    """
    Multi-head causal self-attention using a single combined QKV weight matrix.

    Args:
        x: array of shape (batch, num_tokens, d_in)
        W_qkv: array of shape (d_in, 3 * d_out)
        W_out: array of shape (d_out, d_out)
        num_heads: int, number of attention heads (d_out % num_heads == 0)

    Returns:
        Nested list of shape (batch, num_tokens, d_out).
    """
    combined_QKV = np.einsum("bld,dq->blq", x, W_qkv)

    d_out = combined_QKV.shape[-1] // 3
    head_dim = d_out // num_heads
    batch, num_tokens, _ = combined_QKV.shape

    Q, K, V = np.split(combined_QKV, 3, axis = -1)
    Q = Q.reshape(batch, num_tokens, num_heads, head_dim).transpose(0, 2, 1, 3)
    K = K.reshape(batch, num_tokens, num_heads, head_dim).transpose(0, 2, 1, 3)
    V = V.reshape(batch, num_tokens, num_heads, head_dim).transpose(0, 2, 1, 3)

    scores = np.einsum("bhtd,bhsd->bhts", Q, K) / np.sqrt(head_dim)
    mask = np.ones((num_tokens, num_tokens)) * -np.inf
    mask = np.triu(mask, k = 1)[None, None, ...]
    scores = scores + mask

    scores = scores - np.max(scores, axis = -1, keepdims = True)
    exp_scores = np.exp(scores)
    attention = exp_scores / np.sum(exp_scores, axis = -1, keepdims = True)

    weights = np.einsum("bhts,bhsd->bhtd", attention, V)
    weights = weights.transpose(0, 2, 1, 3)
    weights = weights.reshape(batch, num_tokens, d_out)

    output = np.einsum("bld,dk->blk", weights, W_out)
    return output.tolist()


