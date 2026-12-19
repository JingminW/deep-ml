import numpy as np

def additive_attention(query, keys, W_q, W_k, v):
    """
    query: (d_q,), keys: (n, d_k), W_q: (d_a, d_q), W_k: (d_a, d_k), v: (d_a,)
    Returns (weights (n,), context (d_k,)).
    """
    q = query @ W_q.T    
    k = keys @ W_k.T            

    combined = np.tanh(q + k)   
    scores = combined @ v       

    scores = scores - np.max(scores)
    exp_scores = np.exp(scores)
    weights = exp_scores / np.sum(exp_scores)

    context = weights @ keys    

    return weights, context

