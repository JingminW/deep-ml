import numpy as np

def layer_norm(x, gamma, beta, epsilon):
    x_mean = np.mean(x, axis = -1, keepdims = True)
    x_var = np.var(x, axis = -1, keepdims = True)
    x_norm = (x - x_mean) / np.sqrt(x_var + epsilon)

    return gamma * x_norm + beta


def self_attention(x, W_qkv, W_o):
    QKV = np.einsum("ld,dq->lq", x, W_qkv)
    Q, K, V = np.array_split(QKV, 3, axis = -1)
    d_k = K.shape[-1]

    scores = np.einsum("qd,kd->qk", Q, K) / np.sqrt(d_k)
    scores = scores - np.max(scores, axis = -1, keepdims = True)
    exp_scores = np.exp(scores)
    attention = exp_scores / np.sum(exp_scores, axis = -1, keepdims = True)

    weighted_sum = np.einsum("ld,dv->lv", attention, V)
    output = np.einsum("lv,vo->lo", weighted_sum, W_o)

    return output

def ffn(x, W1, W2):
    h = np.maximum(np.einsum("ld,df->lf", x, W1), 0)
    return np.einsum("lf,fd->ld", h, W2)

def parallel_transformer_block(X, gamma, beta, W_qkv, W_o, W1, W2, eps=1e-5):
    """
    Parallel transformer block: y = x + Attn(LN(x)) + FFN(LN(x)).
    Single-head self-attention, ReLU FFN, no biases.
    Returns a numpy array of shape (seq_len, d_model).
    """
    attention_block = self_attention(layer_norm(X, gamma, beta, eps), W_qkv, W_o)
    ff_block = ffn(layer_norm(X, gamma, beta, eps), W1, W2)

    return X + attention_block + ff_block

